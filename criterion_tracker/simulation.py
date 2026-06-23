"""Drag simulator: simulates a user organizing images by a target attribute."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class DragEvent:
    step: int
    anchor_id: str
    anchor_label: str
    old_neighbor_ids: list[str]
    new_neighbor_ids: list[str]
    old_pos: np.ndarray
    new_pos: np.ndarray
    intent_mode: str = "ambiguous"   # toward | away | both | ambiguous
    geometry_summary: dict = field(default_factory=dict)


class DragSimulator:
    """
    Simulates a user dragging images on a 2D canvas to sort by target_attr.

    Strategy per step:
      1. Pick a random un-operated image as anchor
      2. Target position = centroid of same-class already-operated images
         (if none yet: pre-assigned quadrant for that class)
      3. old_neighbors = k-nearest to old pos (within threshold)
      4. new_neighbors = k-nearest to new pos (within threshold, excl. anchor)
    """

    def __init__(
        self,
        image_ids: list[str],
        labels: dict[str, str],        # image_id -> label value
        initial_positions: np.ndarray,  # (N, 2)
        seed: int = 42,
        k_neighbors: int = 3,
        noise_scale: float = 0.05,      # fraction of layout range
        with_noise_drags: bool = False,  # if True, every 3rd drag is random
        min_new_neighbor_purity: float | None = None,
        max_sampling_attempts: int = 64,
        all_labels: dict[str, dict[str, str]] | None = None,
        target_attr: str | None = None,
        require_target_dominance: bool = False,
        require_target_not_worse_than_old: bool = False,
    ):
        self.image_ids = list(image_ids)
        self.id_to_idx = {iid: i for i, iid in enumerate(self.image_ids)}
        self.labels = labels
        self.positions = initial_positions.copy().astype(np.float32)
        self.k = k_neighbors
        self.with_noise = with_noise_drags
        self.min_new_neighbor_purity = min_new_neighbor_purity
        self.max_sampling_attempts = max_sampling_attempts
        self.all_labels = all_labels or {}
        self.target_attr = target_attr
        self.require_target_dominance = require_target_dominance
        self.require_target_not_worse_than_old = require_target_not_worse_than_old
        self.rng = np.random.default_rng(seed)

        # Pre-assign regions per class
        unique_labels = sorted(set(labels.values()))
        n_classes = len(unique_labels)
        self.label_to_region = {}
        span_x = self.positions[:, 0].max() - self.positions[:, 0].min()
        span_y = self.positions[:, 1].max() - self.positions[:, 1].min()
        cx = self.positions[:, 0].mean()
        cy = self.positions[:, 1].mean()
        # Spread classes evenly in a circle
        for k, lbl in enumerate(unique_labels):
            angle = 2 * np.pi * k / n_classes
            r = 0.35 * max(span_x, span_y)
            self.label_to_region[lbl] = np.array(
                [cx + r * np.cos(angle), cy + r * np.sin(angle)], dtype=np.float32
            )

        # Noise scale in absolute units
        self._noise = noise_scale * max(span_x, span_y)

        self.operated_ids: list[str] = []
        self.step_count: int = 0

        # Distance threshold for neighbors: 60th percentile of all pairwise dists
        diffs = self.positions[:, None, :] - self.positions[None, :, :]  # (N,N,2)
        dists = np.linalg.norm(diffs, axis=-1)
        np.fill_diagonal(dists, np.inf)
        self._dist_threshold = float(np.percentile(dists[dists < np.inf], 60))

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.operated_ids = []
        self.step_count = 0

    def step(self) -> DragEvent:
        """Execute one drag and return the event."""
        self.step_count += 1

        # ── Select anchor ────────────────────────────────────────────────────
        un_operated = [iid for iid in self.image_ids if iid not in self.operated_ids]
        if not un_operated:
            un_operated = self.image_ids  # recycle if all operated

        event = self._sample_event(un_operated)

        # ── Move anchor after accepting sampled event ────────────────────────
        self.positions[self.id_to_idx[event.anchor_id]] = event.new_pos
        self.operated_ids.append(event.anchor_id)
        return event

    def _sample_event(self, candidate_anchor_ids: list[str]) -> DragEvent:
        best_event: DragEvent | None = None
        best_score = float("-inf")

        for _ in range(self.max_sampling_attempts):
            if self.with_noise and self.step_count % 3 == 0:
                anchor_id = str(self.rng.choice(candidate_anchor_ids))
                target_pos = self.positions[self.id_to_idx[anchor_id]] + \
                    self.rng.normal(0, self._noise * 5, 2).astype(np.float32)
            else:
                anchor_id = str(self.rng.choice(candidate_anchor_ids))
                target_pos = self._compute_target(anchor_id)

            old_pos = self.positions[self.id_to_idx[anchor_id]].copy()
            old_neighbors = self._find_k_nearest_to_point(
                old_pos, exclude_id=anchor_id, k=self.k)
            new_neighbors = self._find_k_nearest_to_point(
                target_pos, exclude_id=anchor_id, k=self.k)

            old_ids = [iid for iid, _ in old_neighbors]
            new_ids = [iid for iid, _ in new_neighbors]
            old_purity, old_counts = self._label_purity(old_ids)
            new_purity, new_counts = self._label_purity(new_ids)
            best_competing_attr, best_competing_new_purity = self._best_competing_purity(new_ids)
            target_dominance_margin = new_purity - best_competing_new_purity

            event = self._build_event(
                anchor_id=anchor_id,
                old_pos=old_pos,
                new_pos=target_pos,
                old_neighbors=old_neighbors,
                new_neighbors=new_neighbors,
                old_purity=old_purity,
                new_purity=new_purity,
                old_counts=old_counts,
                new_counts=new_counts,
                best_competing_attr=best_competing_attr,
                best_competing_new_purity=best_competing_new_purity,
                target_dominance_margin=target_dominance_margin,
            )

            accept = True
            if self.min_new_neighbor_purity is not None and new_purity < self.min_new_neighbor_purity:
                accept = False
            if self.require_target_dominance and target_dominance_margin <= 0:
                accept = False
            if self.require_target_not_worse_than_old and new_purity < old_purity:
                accept = False

            score = (
                (1.0 if accept else 0.0) * 100.0
                + new_purity * 10.0
                + target_dominance_margin
                - max(old_purity - new_purity, 0.0)
            )
            if score > best_score:
                best_score = score
                best_event = event

            if accept:
                return event

        assert best_event is not None
        return best_event

    def _build_event(
        self,
        anchor_id: str,
        old_pos: np.ndarray,
        new_pos: np.ndarray,
        old_neighbors: list[tuple[str, float]],
        new_neighbors: list[tuple[str, float]],
        old_purity: float,
        new_purity: float,
        old_counts: dict[str, int],
        new_counts: dict[str, int],
        best_competing_attr: str | None,
        best_competing_new_purity: float,
        target_dominance_margin: float,
    ) -> DragEvent:
        # Compute intent from pure geometry — no labels used
        old_nbr_pos = (
            np.array([self.positions[self.id_to_idx[nid]] for nid, _ in old_neighbors],
                     dtype=np.float32)
            if old_neighbors else np.empty((0, 2), dtype=np.float32)
        )
        new_nbr_pos = (
            np.array([self.positions[self.id_to_idx[nid]] for nid, _ in new_neighbors],
                     dtype=np.float32)
            if new_neighbors else np.empty((0, 2), dtype=np.float32)
        )
        positions_preview = self.positions.copy()
        positions_preview[self.id_to_idx[anchor_id]] = new_pos
        geometry_summary = self._compute_geometry_summary(
            positions=positions_preview,
            old_pos=old_pos,
            new_pos=new_pos,
            old_nbr_pos=old_nbr_pos,
            new_nbr_pos=new_nbr_pos,
        )
        geometry_summary["old_target_purity"] = round(old_purity, 3)
        geometry_summary["new_target_purity"] = round(new_purity, 3)
        geometry_summary["old_target_label_counts"] = old_counts
        geometry_summary["new_target_label_counts"] = new_counts
        geometry_summary["best_competing_attr"] = best_competing_attr
        geometry_summary["best_competing_new_purity"] = round(best_competing_new_purity, 3)
        geometry_summary["target_dominance_margin"] = round(target_dominance_margin, 3)
        intent = geometry_summary["legacy_intent_mode"]

        return DragEvent(
            step=self.step_count,
            anchor_id=anchor_id,
            anchor_label=self.labels.get(anchor_id, "?"),
            old_neighbor_ids=[iid for iid, _ in old_neighbors],
            new_neighbor_ids=[iid for iid, _ in new_neighbors],
            old_pos=old_pos,
            new_pos=new_pos,
            intent_mode=intent,
            geometry_summary=geometry_summary,
        )

    def _label_purity(self, neighbor_ids: list[str]) -> tuple[float, dict[str, int]]:
        if not neighbor_ids:
            return 0.0, {}
        counts: dict[str, int] = {}
        for iid in neighbor_ids:
            lbl = self.labels.get(iid, "?")
            counts[lbl] = counts.get(lbl, 0) + 1
        purity = max(counts.values()) / max(len(neighbor_ids), 1)
        return float(purity), counts

    def _best_competing_purity(self, neighbor_ids: list[str]) -> tuple[str | None, float]:
        if not neighbor_ids or not self.all_labels:
            return None, 0.0
        best_attr = None
        best_purity = 0.0
        for attr_name, attr_labels in self.all_labels.items():
            if attr_name == self.target_attr:
                continue
            counts: dict[str, int] = {}
            for iid in neighbor_ids:
                lbl = attr_labels.get(iid)
                if lbl is None:
                    continue
                counts[lbl] = counts.get(lbl, 0) + 1
            if not counts:
                continue
            purity = max(counts.values()) / max(len(neighbor_ids), 1)
            if purity > best_purity:
                best_purity = float(purity)
                best_attr = attr_name
        return best_attr, best_purity

    def _compute_target(self, anchor_id: str) -> np.ndarray:
        """Target position: centroid of same-class operated images + noise."""
        label = self.labels.get(anchor_id)
        same_class_operated = [
            iid for iid in self.operated_ids
            if self.labels.get(iid) == label
        ]
        if same_class_operated:
            idxs = [self.id_to_idx[iid] for iid in same_class_operated]
            centroid = self.positions[idxs].mean(axis=0)
        else:
            centroid = self.label_to_region[label]

        noise = self.rng.normal(0, self._noise, 2).astype(np.float32)
        return centroid + noise

    @staticmethod
    def _mean_pairwise_distance(positions: np.ndarray) -> float:
        if len(positions) < 2:
            return 0.0
        diffs = positions[:, None, :] - positions[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        tri = dists[np.triu_indices(len(positions), k=1)]
        if len(tri) == 0:
            return 0.0
        return float(tri.mean())

    @staticmethod
    def _mean_distance_to_point(point: np.ndarray, neighbors: np.ndarray) -> float:
        if len(neighbors) == 0:
            return 0.0
        return float(np.linalg.norm(neighbors - point, axis=1).mean())

    @classmethod
    def _compute_geometry_summary(
        cls,
        positions: np.ndarray,
        old_pos: np.ndarray,
        new_pos: np.ndarray,
        old_nbr_pos: np.ndarray,
        new_nbr_pos: np.ndarray,
        attach_threshold: float = 1.25,
        escape_threshold: float = 1.25,
        new_cluster_ratio_threshold: float = 0.90,
        min_cos: float = 0.5,
    ) -> dict:
        global_mean = cls._mean_pairwise_distance(positions)
        old_local_mean = cls._mean_distance_to_point(old_pos, old_nbr_pos)
        new_local_mean = cls._mean_distance_to_point(new_pos, new_nbr_pos)
        old_mean_after = cls._mean_distance_to_point(new_pos, old_nbr_pos)
        new_mean_before = cls._mean_distance_to_point(old_pos, new_nbr_pos)

        old_escape_ratio = (
            old_mean_after / max(old_local_mean, 1e-6)
            if len(old_nbr_pos) else 1.0
        )
        new_attach_ratio = (
            new_mean_before / max(new_local_mean, 1e-6)
            if len(new_nbr_pos) else 1.0
        )
        new_vs_global_ratio = (
            new_local_mean / max(global_mean, 1e-6)
            if global_mean > 0 else 1.0
        )

        displacement = new_pos - old_pos
        disp_norm = float(np.linalg.norm(displacement))
        toward_signal = False
        if len(new_nbr_pos) >= 1 and disp_norm >= 1e-6:
            new_centroid = new_nbr_pos.mean(axis=0)
            toward_vec = new_centroid - old_pos
            tn = float(np.linalg.norm(toward_vec))
            if tn > 1e-6:
                cos_t = float(np.dot(displacement, toward_vec)) / (disp_norm * tn)
                toward_signal = cos_t > min_cos

        away_signal = False
        if len(old_nbr_pos) >= 1 and disp_norm >= 1e-6:
            old_centroid = old_nbr_pos.mean(axis=0)
            away_vec = old_pos - old_centroid
            an = float(np.linalg.norm(away_vec))
            if an > 1e-6:
                cos_a = float(np.dot(displacement, away_vec)) / (disp_norm * an)
                away_signal = cos_a > min_cos

        joins_new_cluster = (
            len(new_nbr_pos) > 0
            and new_attach_ratio >= attach_threshold
            and new_vs_global_ratio <= new_cluster_ratio_threshold
            and toward_signal
        )
        escapes_old_cluster = (
            len(old_nbr_pos) > 0
            and old_escape_ratio >= escape_threshold
            and away_signal
        )

        if joins_new_cluster and escapes_old_cluster:
            interaction_mode = "both"
        elif joins_new_cluster:
            interaction_mode = "toward"
        elif escapes_old_cluster:
            interaction_mode = "away"
        else:
            interaction_mode = "sparse_placement"

        legacy_mode = (
            interaction_mode
            if interaction_mode in {"toward", "away", "both"}
            else "ambiguous"
        )

        return {
            "interaction_mode": interaction_mode,
            "legacy_intent_mode": legacy_mode,
            "global_mean_pairwise_distance": round(global_mean, 6),
            "old_local_mean_distance": round(old_local_mean, 6),
            "new_local_mean_distance": round(new_local_mean, 6),
            "old_escape_ratio": round(old_escape_ratio, 6),
            "new_attach_ratio": round(new_attach_ratio, 6),
            "new_vs_global_ratio": round(new_vs_global_ratio, 6),
            "joins_new_cluster": bool(joins_new_cluster),
            "escapes_old_cluster": bool(escapes_old_cluster),
        }

    @staticmethod
    def _compute_intent(
        old_pos: np.ndarray,
        new_pos: np.ndarray,
        old_nbr_pos: np.ndarray,
        new_nbr_pos: np.ndarray,
        min_cos: float = 0.5,
    ) -> str:
        """
        Derive drag intent from 2D geometry only — no labels.

        toward : displacement cosine-aligned with (new_centroid - old_pos)
        away   : displacement cosine-aligned with (old_pos - old_centroid)
        both   : both conditions hold
        ambiguous : neither
        """
        displacement = new_pos - old_pos
        disp_norm = float(np.linalg.norm(displacement))
        if disp_norm < 1e-6:
            return "ambiguous"

        toward_signal = False
        if len(new_nbr_pos) >= 1:
            new_centroid = new_nbr_pos.mean(axis=0)
            toward_vec = new_centroid - old_pos
            tn = float(np.linalg.norm(toward_vec))
            if tn > 1e-6:
                cos_t = float(np.dot(displacement, toward_vec)) / (disp_norm * tn)
                toward_signal = cos_t > min_cos

        away_signal = False
        if len(old_nbr_pos) >= 1:
            old_centroid = old_nbr_pos.mean(axis=0)
            away_vec = old_pos - old_centroid   # direction: anchor → away from old cluster
            an = float(np.linalg.norm(away_vec))
            if an > 1e-6:
                cos_a = float(np.dot(displacement, away_vec)) / (disp_norm * an)
                away_signal = cos_a > min_cos

        if toward_signal and away_signal:
            return "both"
        if toward_signal:
            return "toward"
        if away_signal:
            return "away"
        return "ambiguous"

    def _find_k_nearest_to_point(
        self, point: np.ndarray, exclude_id: str, k: int
    ) -> list[tuple[str, float]]:
        """Find k nearest image ids to a 2D point, excluding one id."""
        dists = np.linalg.norm(self.positions - point, axis=1)
        exclude_idx = self.id_to_idx.get(exclude_id)
        if exclude_idx is not None:
            dists[exclude_idx] = np.inf

        neighbors = []
        sorted_idxs = np.argsort(dists)
        for idx in sorted_idxs:
            d = float(dists[idx])
            if d > self._dist_threshold:
                break
            neighbors.append((self.image_ids[idx], d))
            if len(neighbors) >= k:
                break
        return neighbors
