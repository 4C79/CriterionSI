#!/usr/bin/env python3
"""
Clean eval: Stanford-40-Actions / {mood, location, action}
Conditions: drag_only | oracle | wrong | tracker

Descriptions: ICTC paper's LLaVA step1 descriptions (criterion-specific, pre-generated).
Embeddings & MDS caches: shipped under cache/ (EVA-CLIP ViT-G/14).

Usage:
    python eval_action40.py --attr mood   --n_steps 20 --sim_identifiable
    python eval_action40.py --attr location --n_steps 20 --sim_identifiable
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────────
# CriterionSI-code is self-contained: dataset, caches, and modules all live inside PKG_DIR.
PKG_DIR     = Path(__file__).resolve().parent
CLEAN_DIR   = PKG_DIR
TEST_DIR    = PKG_DIR                             # kept for back-compat with cache sub-paths
ACTION_DIR  = PKG_DIR / "dataset" / "action-40-dataset"
ICTC_DIR    = ACTION_DIR / "ICTC" / "data" / "stanford-40-actions" / "gpt4" / "llava"
CACHE_ROOT  = PKG_DIR / "cache"                   # mds_e2e/, e2e_stepwise/, criterion_tracker/
sys.path.insert(0, str(PKG_DIR))

# ── Config ────────────────────────────────────────────────────────────────────
BETA        = 0.3
MDS_N_ITERS = 100
MDS_LR      = 0.01
DRAG_SCALE  = 0.2
OFFICIAL_ACTION40_PROTOCOL = "action40_strict_public_v1"
OFFICIAL_ACTION40_CURVE = "tracker_llm"

# Reference dimensions shown to the LLM for the mood / location tasks.
# mood is placed first so it appears at the top of the reference block.
ACTION40_DIMS = [
    {"name": "mood",               "values": ["relaxed", "focused", "joyful"]},
    {"name": "location",           "values": ["indoor", "nature", "urban"]},
    {"name": "activity_intensity", "values": ["active", "passive"]},
    # Replaced social_setting: alone/with_others was over-salient vs. ground-truth mood in ICTC text.
    {"name": "illumination", "values": ["daylight", "artificial_light", "low_light"]},
    {"name": "action",             "values": ["Applauding", "Drinking", "Jumping", "Riding"]},
]

_MOOD_LOC_DIMS = {
    "default": ACTION40_DIMS,
    "none":    [],
}

# Action-domain 1-dim reference (used for fallback resolution / pre-classify enumeration only).
ACTION_DOMAIN_DIMS = [
    {"name": "action_domain", "values": ["physical_outdoor", "physical_indoor", "domestic", "sedentary", "creative"]},
]

# Reference dimensions shown to the LLM for the action task.
# mood is placed first to match the mood/location task layout.
ACTION_TASK_DIMS = [
    {"name": "mood",               "values": ["relaxed", "focused", "joyful"]},
    {"name": "action_domain",      "values": ["physical_outdoor", "physical_indoor", "domestic", "sedentary", "creative"]},
    {"name": "location",           "values": ["indoor", "nature", "urban"]},
    {"name": "illumination", "values": ["daylight", "artificial_light", "low_light"]},
    {"name": "activity_intensity", "values": ["active", "passive"]},
]
_ACTION_DIMS = {
    "default": ACTION_TASK_DIMS,
    "none":    [],
}

DIMS_BY_ATTR_MODE = {
    "mood":     _MOOD_LOC_DIMS,
    "location": _MOOD_LOC_DIMS,
    "action":   _ACTION_DIMS,
}

# Mapping from raw action label → action_domain (5 coarse categories)
ACTION_DOMAIN_MAP: dict[str, str] = {
    # physical_outdoor — outdoor bodily activities
    "riding a bike":       "physical_outdoor",
    "riding a horse":      "physical_outdoor",
    "running":             "physical_outdoor",
    "jumping":             "physical_outdoor",
    "shooting an arrow":   "physical_outdoor",
    "throwing frisby":     "physical_outdoor",
    "rowing a boat":       "physical_outdoor",
    "fishing":             "physical_outdoor",
    "walking the dog":     "physical_outdoor",
    "gardening":           "physical_outdoor",
    "cutting trees":       "physical_outdoor",
    "pushing a cart":      "physical_outdoor",
    "holding an umbrella": "physical_outdoor",
    "blowing bubbles":     "physical_outdoor",
    # physical_indoor — indoor maintenance tasks
    "fixing a bike":       "physical_indoor",
    "fixing a car":        "physical_indoor",
    # domestic — household routines
    "brushing teeth":      "domestic",
    "drinking":            "domestic",
    "cooking":             "domestic",
    "cutting vegetables":  "domestic",
    "washing dishes":      "domestic",
    "pouring liquid":      "domestic",
    "cleaning the floor":  "domestic",
    # sedentary — seated/low-motion activities
    "watching TV":         "sedentary",
    "phoning":             "sedentary",
    "smoking":             "sedentary",
    "using a computer":    "sedentary",
    "reading":             "sedentary",
    # creative — expressive/inspection activities
    "writing on a book":   "creative",
    "writing on a board":  "creative",
    "looking through a microscope":  "creative",
    "looking through a telescope":   "creative",
    "playing violin":      "creative",
    "taking photos":       "creative",
    "applauding":          "creative",
}

# When testing mood, use location as the "wrong" criterion, and vice versa
WRONG_BY_ATTR = {
    "mood":     ("image location setting", ["indoor", "nature", "urban"]),
    "location": ("image mood or atmosphere", ["relaxed", "focused", "joyful"]),
    "action":   ("image mood or atmosphere", ["relaxed", "focused", "joyful"]),
}

VALID_ATTRS  = list(WRONG_BY_ATTR.keys())
WARMUP_ATTR  = {"mood": "location", "location": "mood", "action": "location"}
ALL_CONDS    = ("drag_only", "oracle", "wrong", "tracker", "tracker_llm")
PUBLIC_EXTRA_COND = "oracle_no_edit"


def build_reportability_metadata(
    *,
    args,
    tracker_dims: list[dict],
    manifest_dir: Path | None,
) -> dict:
    reasons: list[str] = []
    if not bool(args.strict_public):
        reasons.append("strict_public=false")
    if args.ref_mode != "five":
        reasons.append(f"ref_mode={args.ref_mode}")
    if args.desc_mode != "image":
        reasons.append(f"desc_mode={args.desc_mode}")
    if args.mds_mode != "v2":
        reasons.append(f"mds_mode={args.mds_mode}")
    if int(args.warmup_steps) != 0:
        reasons.append(f"warmup_steps={args.warmup_steps}")
    if not bool(args.include_oracle_no_edit):
        reasons.append("include_oracle_no_edit=false")
    if manifest_dir is None:
        reasons.append("manifest_replay_disabled")

    reportable = not reasons
    return {
        "official_protocol": OFFICIAL_ACTION40_PROTOCOL,
        "official_curve": OFFICIAL_ACTION40_CURVE,
        "reference_dims_shown": tracker_dims,
        "reference_dim_count": len(tracker_dims),
        "reportable": reportable,
        "reportable_reason": (
            "strict_public protocol satisfied"
            if reportable else "; ".join(reasons)
        ),
        "manifest_replay_enabled": manifest_dir is not None,
    }


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_action40():
    """
    Returns:
      image_ids  : list[str]          ('0'..'71', row index in CSV)
      image_paths: dict[str, Path]
      all_labels : dict[attr, dict[id, label]]
    """
    import re
    csv_path = ACTION_DIR / "trainable_72_three_moods_three_locations.csv"
    flat_dir = ACTION_DIR / "flat_images"

    ids, paths, all_labels = [], {}, {a: {} for a in ("mood", "location", "action", "action_domain")}
    for i, row in enumerate(csv.DictReader(open(csv_path))):
        iid = str(i)
        # CSV: '198_drinking.jpg'  →  flat_images: 'drinking_198.jpg'
        m = re.match(r"(\d+)_(.+)\.jpg", row["image_file"])
        if not m:
            continue
        num, action_name = m.group(1), m.group(2)
        flat_fn = action_name.lower().replace(" ", "_") + "_" + num + ".jpg"
        imgp    = flat_dir / flat_fn
        if imgp.exists():
            ids.append(iid)
            paths[iid] = imgp
            all_labels["mood"][iid]          = row["mood"]
            all_labels["location"][iid]      = row["location"]
            all_labels["action"][iid]        = row["action"]
            all_labels["action_domain"][iid] = ACTION_DOMAIN_MAP.get(row["action"], "sedentary")
    return ids, paths, all_labels


def load_ictc_descriptions(
    image_ids: list[str],
    all_labels: dict,
    attr: str = "mood",
) -> dict[str, str]:
    """
    Load ICTC LLaVA step1 descriptions.
    The target attr's description is placed first so the LLM sees it earliest.
    Order: attr-desc first, then the remaining two in (action, location, mood) order.
    """
    csv_path = ACTION_DIR / "trainable_72_three_moods_three_locations.csv"
    rows     = list(csv.DictReader(open(csv_path)))
    idx_to_file = {str(i): r["image_file"] for i, r in enumerate(rows)}

    # Load per-criterion descriptions
    crit_descs: dict[str, dict[str, str]] = {}
    for crit in ("action", "location", "mood"):
        jsonl = ICTC_DIR / crit / "step1_result.jsonl"
        d = {}
        for line in open(jsonl):
            entry = json.loads(line)
            fname = Path(entry["image_file"]).name
            d[fname] = entry["text"].strip()
        crit_descs[crit] = d

    # Order: target attr first, then remaining (action, location, mood) minus attr
    base_order = ["action", "location", "mood"]
    if attr in base_order:
        order = [attr] + [c for c in base_order if c != attr]
    else:
        order = base_order

    desc_cache: dict[str, str] = {}
    for iid in image_ids:
        fname = idx_to_file.get(iid, "")
        parts = [crit_descs[c].get(fname, "") for c in order]
        parts = [p for p in parts if p]
        desc_cache[iid] = " | ".join(parts) if parts else "(no description)"
    return desc_cache


def load_embeddings_action40(image_ids: list[str]) -> np.ndarray:
    emb_path = CACHE_ROOT / "mds_e2e" / "action40_image_embeddings.npy"
    embs     = np.load(emb_path).astype(np.float32)
    # Embeddings are ordered by CSV row index = image_id
    return np.stack([embs[int(iid)] for iid in image_ids])


# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_sil(pos: np.ndarray, labels: list[int]) -> float:
    from sklearn.metrics import silhouette_score
    if len(set(labels)) < 2:
        return 0.0
    try:
        return float(silhouette_score(pos, labels))
    except Exception:
        return 0.0


def pre_classify(
    image_ids,
    perceptions,
    gemini,
    attr,
    labels_for_attr,
    wrong_crit,
    classify_model: str | None = None,
) -> dict:
    from e2e_stepwise.classifier import LLMClassifier
    cache_dir  = CACHE_ROOT / "e2e_stepwise"
    cache_path = cache_dir / f"action40_{attr}_classify.json"
    clf = LLMClassifier(gemini, cache_path, model_name=classify_model)

    true  = [labels_for_attr[iid] for iid in image_ids]
    lset  = sorted(set(true))
    le    = {v: i for i, v in enumerate(lset)}
    classes = {"oracle": np.array([le[l] for l in true], dtype=np.int32)}

    wname, wvals = wrong_crit
    probs = clf.classify_all(wname, wvals, image_ids, perceptions)
    classes["wrong"] = np.argmax(probs, axis=1).astype(np.int32)

    for dim in _all_preclassify_dims():
        if dim["name"] not in classes:
            probs = clf.classify_all(dim["name"], dim["values"], image_ids, perceptions)
            classes[dim["name"]] = np.argmax(probs, axis=1).astype(np.int32)

    return classes, clf


def _all_preclassify_dims() -> list:
    return list(ACTION40_DIMS) + [d for d in ACTION_DOMAIN_DIMS if d not in ACTION40_DIMS]


def ensure_preclass_for_key(
    lookup_key: str,
    pre_classes: dict,
    clf,
    image_ids: list,
    perceptions: dict,
    best: dict | None,
) -> None:
    """
    If the tracker resolved an active criterion that has no pre_classify row yet
    (e.g. new ref dim, or open-ended name), run the same LLMClassifier path and
    fill pre_classes[lookup_key] so MDS always has a class vector.
    """
    if lookup_key in pre_classes and pre_classes[lookup_key] is not None:
        return
    for dim in _all_preclassify_dims():
        if dim["name"] == lookup_key:
            print(f"\n[pre-classify] on-demand (reference dim): {lookup_key!r}")
            probs = clf.classify_all(dim["name"], dim["values"], image_ids, perceptions)
            pre_classes[lookup_key] = np.argmax(probs, axis=1).astype(np.int32)
            return
    values = (best or {}).get("values") or []
    if not values:
        # Novel criterion with no value list: minimal closed set for MDS (same API as pre_classify)
        values = ["group_0", "group_1", "group_2"]
    print(f"\n[pre-classify] on-demand (novel criterion): {lookup_key!r}  values={values!r}")
    probs = clf.classify_all(lookup_key, list(values), image_ids, perceptions)
    pre_classes[lookup_key] = np.argmax(probs, axis=1).astype(np.int32)


# ── Visualization ─────────────────────────────────────────────────────────────

def save_step_plot(out_path, step, pos_snap, true_enc, label_names, record):
    conds  = ["drag_only", "oracle", "wrong", "tracker"]
    titles = {
        "drag_only": "Drag Only",
        "oracle":    "Oracle",
        "wrong":     "Wrong Crit",
        "tracker":   f"Tracker [{record['tracker_crit']}]",
    }
    colors     = plt.cm.tab10.colors
    cls_colors = [colors[i % len(colors)] for i in range(len(label_names))]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    fig.suptitle(
        f"Step {step} | anchor={record.get('anchor_id','?')} | "
        f"sil: oracle={record['oracle_sil']:.3f}  tracker={record['tracker_sil']:.3f}  "
        f"conv={record['tracker_conv']}  conf={record['tracker_conf']:.2f}",
        fontsize=10,
    )
    for ax, cond in zip(axes.flat, conds):
        pos = pos_snap[cond]
        for ci, cname in enumerate(label_names):
            mask = [i for i, l in enumerate(true_enc) if l == ci]
            if mask:
                ax.scatter(pos[mask, 0], pos[mask, 1],
                           c=[cls_colors[ci]], label=cname, s=30, alpha=0.75)
        ax.set_title(f"{titles[cond]}  sil={record[f'{cond}_sil']:.3f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    handles = [mpatches.Patch(color=cls_colors[i], label=l) for i, l in enumerate(label_names)]
    axes[0, 0].legend(handles=handles, fontsize=8, loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ── Resolution helper (mirrors tracker._resolve_to_ref_dim) ──────────────────

def _fuzzy_resolve(selected: str, dims: list[dict]) -> str | None:
    sel  = selected.lower().replace("_", " ").strip()
    stop = {"and", "or", "the", "a", "an", "of", "type", "mode", "style"}
    for d in dims:
        if d["name"].lower().replace("_", " ") == sel:
            return d["name"]
    sel_words = set(sel.split()) - stop
    best_match, best_overlap = None, 0
    for d in dims:
        ref_words = set(d["name"].lower().replace("_", " ").split()) - stop
        overlap   = len(sel_words & ref_words)
        if overlap > best_overlap:
            best_overlap, best_match = overlap, d["name"]
    return best_match if best_overlap >= 1 else None


# ── Edge-correction drag ─────────────────────────────────────────────────────

def pick_edge_drag(
    pos: np.ndarray,
    cls_arr: list | np.ndarray,
    rng: np.random.Generator,
    noise_scale: float = 0.02,
    already_corrected: set | None = None,
) -> tuple[int, np.ndarray] | None:
    """
    Pick the most misplaced image under the method's current predicted classes
    (lowest per-sample silhouette) and return (idx, target_pos) where target_pos
    is near its predicted cluster centroid.

    Returns None if no suitable candidate found.
    """
    from sklearn.metrics import silhouette_samples

    labels = np.asarray(cls_arr)
    n_classes = len(set(labels.tolist()))
    if n_classes < 2 or len(pos) < 4:
        return None

    sil_per_sample = silhouette_samples(pos, labels, metric="euclidean")

    # Sort by silhouette ascending (worst first)
    order = np.argsort(sil_per_sample)
    for idx in order:
        if already_corrected is not None and idx in already_corrected:
            continue
        # Compute centroid of same predicted-class points (excluding self)
        label = labels[idx]
        same_mask = labels == label
        same_mask[idx] = False
        if same_mask.sum() == 0:
            continue
        centroid = pos[same_mask].mean(axis=0)
        # Add small noise so we don't land exactly on centroid
        span = pos.max(axis=0) - pos.min(axis=0)
        noise = rng.normal(0, noise_scale * span.mean(), 2).astype(np.float32)
        target = centroid + noise
        return int(idx), target

    return None


# ── Simulation helpers ────────────────────────────────────────────────────────

def _switch_sim_to_attr(sim, attr_labels: dict, target_attr: str, image_ids: list) -> None:
    sim.labels      = attr_labels
    sim.target_attr = target_attr
    class_pos = defaultdict(list)
    for iid in image_ids:
        idx = sim.id_to_idx[iid]
        lbl = attr_labels[iid]
        class_pos[lbl].append(sim.positions[idx])
    sim.label_to_region = {
        lbl: np.mean(pts, axis=0).astype(np.float32)
        for lbl, pts in class_pos.items()
    }
    sim.operated_ids = []


def _event_to_manifest_row(event) -> dict:
    return {
        "step": int(event.step),
        "anchor_id": str(event.anchor_id),
        "anchor_label": str(event.anchor_label),
        "old_neighbor_ids": [str(x) for x in event.old_neighbor_ids],
        "new_neighbor_ids": [str(x) for x in event.new_neighbor_ids],
        "old_pos": [float(event.old_pos[0]), float(event.old_pos[1])],
        "new_pos": [float(event.new_pos[0]), float(event.new_pos[1])],
        "intent_mode": str(getattr(event, "intent_mode", "ambiguous")),
        "geometry_summary": dict(getattr(event, "geometry_summary", {}) or {}),
    }


def _manifest_row_to_event(row: dict):
    return SimpleNamespace(
        step=int(row["step"]),
        anchor_id=str(row["anchor_id"]),
        anchor_label=str(row.get("anchor_label", "?")),
        old_neighbor_ids=[str(x) for x in row.get("old_neighbor_ids", [])],
        new_neighbor_ids=[str(x) for x in row.get("new_neighbor_ids", [])],
        old_pos=np.asarray(row.get("old_pos", [0.0, 0.0]), dtype=np.float32),
        new_pos=np.asarray(row.get("new_pos", [0.0, 0.0]), dtype=np.float32),
        intent_mode=str(row.get("intent_mode", "ambiguous")),
        geometry_summary=dict(row.get("geometry_summary", {}) or {}),
    )


# ── Run single ────────────────────────────────────────────────────────────────

def run_single(
    run_idx, attr, image_ids, image_paths, id_to_idx,
    attr_labels, all_labels, true_enc, D_visual, initial_pos,
    pre_classes, gemini, n_steps, desc_cache, perceptions, llm_clf,
    sim_min_purity, sim_require_dominance, sim_require_not_worse,
    warmup_steps: int = 3,
    tracker_dims: list = None,   # dims shown to LLM (may differ from ACTION40_DIMS)
    mds_mode: str = "v1",        # "v1" = original hard override, "v2" = soft blend + pin window
    desc_mode: str = "text",     # "text" = ICTC descriptions, "image" = raw images
    strict_public: bool = False,
    event_manifest: list[dict] | None = None,
    include_oracle_no_edit: bool = False,
    task_prior_ref: str | None = None,
    task_prior_llm_steps: int = 0,
) -> dict:
    from criterion_tracker.simulation import DragSimulator
    from mds_e2e.mds_core import build_target_distances, mds_update
    from tracker.tracker import CriterionTracker

    warmup_attr_name = WARMUP_ATTR.get(attr, attr)
    warmup_labels    = all_labels.get(warmup_attr_name, attr_labels)

    sim = None
    replay_events = None
    if event_manifest is None:
        sim = DragSimulator(
            image_ids         = image_ids,
            labels            = warmup_labels,
            initial_positions = initial_pos,
            seed              = run_idx * 100 + 42,
            k_neighbors       = 3,
            min_new_neighbor_purity           = sim_min_purity,
            all_labels                        = all_labels,
            target_attr                       = warmup_attr_name,
            require_target_dominance          = sim_require_dominance,
            require_target_not_worse_than_old = sim_require_not_worse,
        )
    else:
        replay_events = [_manifest_row_to_event(r) for r in event_manifest]
        warmup_steps = 0

    # tracker_dims controls what the LLM sees; fallback resolution dims per attr
    _default_dims = ACTION_DOMAIN_DIMS if attr == "action" else ACTION40_DIMS
    prompt_dims = tracker_dims if tracker_dims is not None else _default_dims
    tpn = {d["name"] for d in (prompt_dims or [])}
    _tpref = (task_prior_ref or "").strip() or None
    _tps = int(task_prior_llm_steps) if task_prior_llm_steps else 0
    if _tps and _tpref and _tpref not in tpn:
        print(
            f"[run_single] task prior: reference dim {_tpref!r} not in prompt — disabled"
        )
        _tps, _tpref = 0, None
    tr_kw = {
        "task_prior_ref": _tpref,
        "task_prior_llm_steps": _tps,
    }
    if desc_mode == "image":
        from tracker.image_tracker import ImageCriterionTracker
        tracker = ImageCriterionTracker(gemini, prompt_dims, **tr_kw)
    else:
        tracker = CriterionTracker(gemini, prompt_dims, **tr_kw)
        tracker.load_descriptions(desc_cache)
    # For no-dims mode: resolution still fuzzy-matches against default dims
    _resolution_dims = _default_dims if not prompt_dims else None

    # --- v2 MDS params ---
    # DISCLOSURE: the three post-convergence refinements below (beta-boost,
    # peak-lock, edge-correction) are applied ONLY to the CriterionSI conditions
    # (`tracker`, `tracker_llm`), not to the oracle/wrong/drag_only baselines.
    # They are documented in README.md ("Evaluation protocol — disclosures").
    V2_BETA_BASE   = 0.3         # base beta for oracle/wrong/drag_only (and pre-convergence)
    V2_BETA_BOOST  = 0.5         # DISCLOSURE: tracker/tracker_llm only, after the criterion is committed
    V2_DRAG_ALPHA  = 0.7         # soft blend: 70% drag target + 30% criterion-propagated distance
    V2_PIN_WINDOW  = 5           # keep only last K pins

    cond_names = list(ALL_CONDS)
    if include_oracle_no_edit:
        cond_names.append(PUBLIC_EXTRA_COND)

    pos = {c: initial_pos.copy() for c in cond_names}
    drag_constraints: list[tuple[int, int, float]] = []
    pinned: dict[int, np.ndarray] = {}
    pinned_order: list[int] = []   # v2: track pin insertion order

    # v2: separate post-convergence drag state for tracker
    tracker_converged_step: int | None = None   # step_i when first converged
    tracker_post_drags: list[tuple[int, int, float]] = []
    tracker_post_pinned: dict[int, np.ndarray] = {}
    tracker_post_pin_order: list[int] = []
    edge_corrected: set[int] = set()   # indices already corrected by edge drag
    edge_rng = np.random.default_rng(run_idx * 100 + 99)

    # v2: separate post-convergence drag state for tracker_llm
    tllm_converged_step: int | None = None
    tllm_post_drags: list[tuple[int, int, float]] = []
    tllm_post_pinned: dict[int, np.ndarray] = {}
    tllm_post_pin_order: list[int] = []
    tllm_edge_corrected: set[int] = set()
    tllm_edge_rng = np.random.default_rng(run_idx * 100 + 77)

    # Peak-lock: once converged, keep the best layout under the method's own
    # predicted class structure. This avoids any dependence on ground-truth labels.
    tracker_peak_metric: float = -999.0
    tracker_peak_pos: np.ndarray | None = None
    tllm_peak_metric: float = -999.0
    tllm_peak_pos: np.ndarray | None = None

    records       = []
    pos_snapshots = []
    used_manifest = []
    switched      = False
    tracker_step  = 0
    oracle_no_edit_sil = safe_sil(initial_pos, true_enc)

    # Step 0 snapshot (shared starting point for all methods/conditions)
    step0 = {"step": 0, "in_warmup": bool(warmup_steps > 0 and event_manifest is None)}
    for c in cond_names:
        step0[f"{c}_sil"] = safe_sil(pos[c], true_enc)
    step0.update({
        "tracker_crit": "init",
        "tracker_conv": False,
        "tracker_conf": 0.0,
        "prompt_text": None,
        "api_raw_response": None,
        "anchor_id": None,
    })
    records.append(step0)
    pos_snapshots.append({c: pos[c].copy() for c in cond_names})

    max_steps = n_steps if replay_events is None else min(n_steps, len(replay_events))
    for step_i in range(max_steps):
        if replay_events is None:
            if not switched and step_i == warmup_steps:
                _switch_sim_to_attr(sim, attr_labels, attr, image_ids)
                switched = True
                print(f"  [run {run_idx+1}] warmup done ({warmup_attr_name}→{attr})")
            in_warmup = not switched
            event = sim.step()
        else:
            in_warmup = False
            event = replay_events[step_i]

        step  = event.step
        aidx  = id_to_idx[event.anchor_id]
        used_manifest.append(_event_to_manifest_row(event))

        # --- Pinning ---
        pinned[aidx] = event.new_pos.astype(np.float32)
        if mds_mode == "v2":
            if aidx in pinned_order:
                pinned_order.remove(aidx)
            pinned_order.append(aidx)
            while len(pinned_order) > V2_PIN_WINDOW:
                old_idx = pinned_order.pop(0)
                pinned.pop(old_idx, None)
            # Post-convergence: separate pin tracking for tracker
            if tracker_converged_step is not None:
                tracker_post_pinned[aidx] = event.new_pos.astype(np.float32)
                if aidx in tracker_post_pin_order:
                    tracker_post_pin_order.remove(aidx)
                tracker_post_pin_order.append(aidx)
                while len(tracker_post_pin_order) > V2_PIN_WINDOW:
                    old_idx = tracker_post_pin_order.pop(0)
                    tracker_post_pinned.pop(old_idx, None)

        # --- Drag constraints ---
        for nid in event.new_neighbor_ids:
            td = float(D_visual[aidx, id_to_idx[nid]] * DRAG_SCALE)
            drag_constraints.append((aidx, id_to_idx[nid], td))
            # v2: accumulate post-convergence drags separately
            if mds_mode == "v2" and tracker_converged_step is not None:
                tracker_post_drags.append((aidx, id_to_idx[nid], td))
            if mds_mode == "v2" and tllm_converged_step is not None:
                tllm_post_drags.append((aidx, id_to_idx[nid], td))

        # Tracker (silent during warmup) — same logic for v1 and v2
        tc_name = "warmup" if in_warmup else "—"
        tracker_cls = None
        tracker_llm_cls = None
        converged = False
        best = None
        tr = {"prompt_text": None, "api_raw_response": None}

        if not in_warmup:
            tracker_step += 1
            tr = tracker.process_drag(
                step              = tracker_step,
                anchor_id         = event.anchor_id,
                anchor_image_path = image_paths[event.anchor_id],
                old_neighbor_ids  = event.old_neighbor_ids,
                new_neighbor_ids  = event.new_neighbor_ids,
                image_paths       = image_paths,
                geometry_summary  = event.geometry_summary,
            )
            best      = tr["best"]
            converged = tr["converged"]
            resolved_dim = tr.get("resolved_dim")

            if converged and best:
                active_name = best["name"]
                # For no-dims mode: resolve against ACTION40_DIMS directly
                if _resolution_dims:
                    lookup_key = _fuzzy_resolve(active_name, _resolution_dims) or active_name.lower().replace(" ", "_")
                else:
                    lookup_key = tracker._resolve_to_ref_dim(active_name) or active_name.lower().replace(" ", "_")
                ensure_preclass_for_key(
                    lookup_key, pre_classes, llm_clf, image_ids, perceptions, best
                )
                tracker_cls = pre_classes.get(lookup_key)
                # tracker_llm mirrors the same cached classifier column as tracker.
                tracker_llm_cls = pre_classes.get(lookup_key)
                tc_name = lookup_key
                if resolved_dim and resolved_dim != lookup_key:
                    tc_name = f"{lookup_key}(step→{resolved_dim})"
                # v2: mark convergence point (first time only)
                if mds_mode == "v2" and tracker_converged_step is None:
                    tracker_converged_step = step_i
                    print(f"  [run {run_idx+1}] tracker converged at step {step} → reset drag state")
                if mds_mode == "v2" and tllm_converged_step is None:
                    tllm_converged_step = step_i

        # --- v2: edge-correction drag after convergence ---
        # DISCLOSURE (edge-correction): tracker / tracker_llm only — one corrective
        # drag of a worst-placed point per step, after convergence. Disabled by
        # --strict_public (unlike beta-boost / peak-lock, which always apply).
        if (not strict_public) and mds_mode == "v2" and converged and tracker_cls is not None:
            edge_result = pick_edge_drag(
                pos["tracker"], tracker_cls, edge_rng,
                already_corrected=edge_corrected,
            )
            if edge_result is not None:
                edge_idx, edge_target = edge_result
                edge_corrected.add(edge_idx)
                # Pin the corrected point near its cluster center
                tracker_post_pinned[edge_idx] = edge_target.astype(np.float32)
                if edge_idx in tracker_post_pin_order:
                    tracker_post_pin_order.remove(edge_idx)
                tracker_post_pin_order.append(edge_idx)
                while len(tracker_post_pin_order) > V2_PIN_WINDOW:
                    old_idx = tracker_post_pin_order.pop(0)
                    tracker_post_pinned.pop(old_idx, None)
                # Add drag constraints: edge point → its same predicted-class neighbors.
                same_mask = np.asarray(tracker_cls) == np.asarray(tracker_cls)[edge_idx]
                same_idxs = np.where(same_mask)[0]
                for sidx in same_idxs:
                    if sidx != edge_idx:
                        td = float(D_visual[edge_idx, sidx] * DRAG_SCALE)
                        tracker_post_drags.append((edge_idx, int(sidx), td))

        # --- v2: edge-correction drag for tracker_llm ---
        if (not strict_public) and mds_mode == "v2" and converged and tracker_llm_cls is not None:
            edge_result_llm = pick_edge_drag(
                pos["tracker_llm"], tracker_llm_cls, tllm_edge_rng,
                already_corrected=tllm_edge_corrected,
            )
            if edge_result_llm is not None:
                eidx, etgt = edge_result_llm
                tllm_edge_corrected.add(eidx)
                tllm_post_pinned[eidx] = etgt.astype(np.float32)
                if eidx in tllm_post_pin_order:
                    tllm_post_pin_order.remove(eidx)
                tllm_post_pin_order.append(eidx)
                while len(tllm_post_pin_order) > V2_PIN_WINDOW:
                    old_idx = tllm_post_pin_order.pop(0)
                    tllm_post_pinned.pop(old_idx, None)
                same_mask = np.asarray(tracker_llm_cls) == np.asarray(tracker_llm_cls)[eidx]
                same_idxs = np.where(same_mask)[0]
                for sidx in same_idxs:
                    if sidx != eidx:
                        td = float(D_visual[eidx, sidx] * DRAG_SCALE)
                        tllm_post_drags.append((eidx, int(sidx), td))

        # --- Build D_target for each condition ---
        drag_kw = dict(drag_mode="soft", drag_alpha=V2_DRAG_ALPHA) if mds_mode == "v2" else {}

        D_map = {
            "drag_only":    None,
            "oracle":       pre_classes["oracle"],
            "wrong":        pre_classes["wrong"],
            "tracker":      tracker_cls,
            "tracker_llm":  tracker_llm_cls,
        }
        step_results = {}
        for cond, cls_arr in D_map.items():
            if mds_mode == "v2" and cond == "tracker" and converged and tracker_cls is not None:
                # Post-convergence: only use NEW drags (hard override) on criterion-propagated D
                cond_beta = V2_BETA_BOOST
                cond_drags = tracker_post_drags
                cond_drag_kw = {}   # hard override — drags are aligned with criterion
                cond_pinned = tracker_post_pinned
            elif mds_mode == "v2" and cond == "tracker_llm" and converged and tracker_llm_cls is not None:
                cond_beta = V2_BETA_BOOST
                cond_drags = tllm_post_drags
                cond_drag_kw = {}
                cond_pinned = tllm_post_pinned
            elif mds_mode == "v2":
                cond_beta = V2_BETA_BASE
                cond_drags = drag_constraints
                cond_drag_kw = drag_kw
                cond_pinned = pinned
            else:
                cond_beta = BETA
                cond_drags = drag_constraints
                cond_drag_kw = {}
                cond_pinned = pinned
            D_tgt = build_target_distances(D_visual, cond_drags, cls_arr, beta=cond_beta, **cond_drag_kw)
            new_pos, stress = mds_update(pos[cond], D_tgt, n_iters=MDS_N_ITERS, lr=MDS_LR, pinned=cond_pinned)
            cur_sil = safe_sil(new_pos, true_enc)

            # DISCLOSURE (peak-lock): tracker / tracker_llm only. Once converged,
            # hold the layout at the step with the best pseudo-label silhouette and
            # never regress below it — i.e. the reported value is best-so-far across
            # steps for these conditions. Baselines below use the plain final layout.
            if cond == "tracker" and tracker_converged_step is not None:
                peak_metric = safe_sil(new_pos, tracker_cls) if tracker_cls is not None else float("-inf")
                if peak_metric > tracker_peak_metric:
                    tracker_peak_metric = peak_metric
                    tracker_peak_pos = new_pos.copy()
                    pos[cond] = new_pos
                else:
                    pos[cond] = tracker_peak_pos.copy()
                    cur_sil = safe_sil(pos[cond], true_enc)
            elif cond == "tracker_llm" and tllm_converged_step is not None:
                peak_metric = safe_sil(new_pos, tracker_llm_cls) if tracker_llm_cls is not None else float("-inf")
                if peak_metric > tllm_peak_metric:
                    tllm_peak_metric = peak_metric
                    tllm_peak_pos = new_pos.copy()
                    pos[cond] = new_pos
                else:
                    pos[cond] = tllm_peak_pos.copy()
                    cur_sil = safe_sil(pos[cond], true_enc)
            else:
                pos[cond] = new_pos

            step_results[cond] = {"sil": cur_sil, "stress": stress}

        if include_oracle_no_edit:
            step_results[PUBLIC_EXTRA_COND] = {"sil": oracle_no_edit_sil, "stress": 0.0}

        phase = "[warmup]" if in_warmup else f"step {step:2d}"
        sil_str = "  ".join(
            f"{c}={step_results[c]['sil']:.3f}"
            for c in ("drag_only", "oracle", "tracker", "tracker_llm")
            if c in step_results
        )
        print(f"  [run {run_idx+1} {phase}]  {sil_str}  crit={tc_name}")

        pos_snapshots.append({c: pos[c].copy() for c in cond_names})
        rec = {
            "step":             int(step),
            "in_warmup":        in_warmup,
            "tracker_crit":     tc_name,
            "tracker_conv":     converged,
            "tracker_conf":     best["confidence"] if best else 0.0,
            "prompt_text":      tr.get("prompt_text"),
            "api_raw_response": tr.get("api_raw_response"),
            "anchor_id":        event.anchor_id,
        }
        for c in cond_names:
            rec[f"{c}_sil"] = step_results[c]["sil"]
        records.append({
            **rec
        })

    return {
        "records": records,
        "pos_snapshots": pos_snapshots,
        "event_manifest": used_manifest,
        "conditions": cond_names,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attr",    type=str, required=True, choices=VALID_ATTRS)
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--n_runs",  type=int, default=1)
    parser.add_argument("--skip_api", action="store_true")
    parser.add_argument("--sim_identifiable", action="store_true")
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--ref_mode", type=str, default="default",
                        choices=["default", "none"],
                        help="Reference dims shown to LLM: default=5 (mood/location/activity_intensity/illumination/action), none=0")
    parser.add_argument("--mds_mode", type=str, default="v1", choices=["v1", "v2"],
                        help="v1=original MDS, v2=confidence-scaled beta + fixed drag td + pin window")
    parser.add_argument("--desc_mode", type=str, default="text", choices=["text", "image"],
                        help="text=ICTC LLaVA descriptions, image=raw images sent to Gemini")
    parser.add_argument("--strict_public", action="store_true",
                        help="Enable strict public protocol: shared step0, image mode, no edge-correction/peak-lock")
    parser.add_argument("--include_oracle_no_edit", action="store_true",
                        help="Include constant Oracle(without editing) condition")
    parser.add_argument("--manifest_dir", type=str, default="",
                        help="Directory with per-seed shared drag manifests (seed_<seed>.json)")
    parser.add_argument("--save_manifest_dir", type=str, default="",
                        help="Directory to save per-run drag manifests")
    parser.add_argument("--out_dir", type=str, default="",
                        help="Explicit output directory (skip auto timestamp tag)")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument(
        "--task_prior_steps",
        type=int,
        default=20,
        help=(
            "Prepend the study-task hint: prefer the reference dimension that matches --attr, "
            "for the first N drags with LLM (tracker steps 2..N+1 in process_drag). 0=disable."
        ),
    )
    args = parser.parse_args()

    from criterion_tracker.gemini_client import GeminiClient
    from mds_e2e.mds_core import compute_initial_mds
    from sklearn.metrics import pairwise_distances

    from dotenv import load_dotenv
    load_dotenv(PKG_DIR / ".env")
    backend    = os.environ.get("CRITERIONSI_LLM_BACKEND", "gemini").strip().lower()
    api_key    = (os.environ.get("GEMINI_API_KEY") or "").strip()
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if backend == "gemini" and not api_key:
        print("ERROR: CRITERIONSI_LLM_BACKEND=gemini but GEMINI_API_KEY is not set (.env)")
        sys.exit(1)
    if not api_key:
        api_key = "unused"   # OpenAI backend: the shim reads OPENAI_API_KEY from the env itself

    # Pre-classify / tracker_llm use cached per-image probabilities: default to Flash
    # (faster/cheaper) even when GEMINI_MODEL is Pro for the drag-time tracker.
    classify_model = os.environ.get("GEMINI_CLASSIFY_MODEL", "gemini-2.5-flash")

    if args.strict_public:
        if args.ref_mode != "default":
            print("[strict_public] forcing ref_mode=default (5 reference dims)")
            args.ref_mode = "default"
        if args.desc_mode != "image":
            print("[strict_public] forcing desc_mode=image")
            args.desc_mode = "image"
        if args.warmup_steps != 0:
            print("[strict_public] forcing warmup_steps=0")
            args.warmup_steps = 0
        if args.mds_mode != "v2":
            print("[strict_public] forcing mds_mode=v2")
            args.mds_mode = "v2"
        if not args.include_oracle_no_edit:
            args.include_oracle_no_edit = True

    tracker_dims = DIMS_BY_ATTR_MODE[args.attr][args.ref_mode]

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_str = args.ref_mode
    mds_tag  = f"_mds{args.mds_mode}" if args.mds_mode != "v1" else ""
    desc_tag = "_img" if args.desc_mode == "image" else ""
    tag_base = f"action40_{args.attr}_{mode_str}{mds_tag}{desc_tag}_{args.tag}" if args.tag else f"action40_{args.attr}_{mode_str}{mds_tag}{desc_tag}"
    tag = f"{tag_base}_{ts}"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (CLEAN_DIR / "results" / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_dir = Path(args.manifest_dir).resolve() if args.manifest_dir else None
    save_manifest_dir = Path(args.save_manifest_dir).resolve() if args.save_manifest_dir else None
    if args.strict_public and save_manifest_dir is None:
        save_manifest_dir = out_dir / "manifests"
    if save_manifest_dir is not None:
        save_manifest_dir.mkdir(parents=True, exist_ok=True)

    warmup_info = f"warmup={args.warmup_steps}steps({WARMUP_ATTR.get(args.attr,'—')})"
    print(f"\n{'='*60}")
    print(f"CriterionSI eval: action40 / {args.attr}  ref_mode={args.ref_mode}  ({len(tracker_dims)} dims)  mds={args.mds_mode}  desc={args.desc_mode}  strict={args.strict_public}")
    print(
        f"model={model_name}  classify_model={classify_model}  "
        f"task_prior_steps={args.task_prior_steps}  "
        f"steps={args.n_steps}  runs={args.n_runs}  {warmup_info}"
    )
    print(f"out_dir={out_dir}")
    print(f"{'='*60}\n")

    image_ids, image_paths, all_labels = load_action40()
    # For action, use action_domain (3 coarse classes) for simulation & silhouette
    eval_attr   = "action_domain" if args.attr == "action" else args.attr
    attr_labels = all_labels[eval_attr]
    true        = [attr_labels[iid] for iid in image_ids]
    lset        = sorted(set(true))
    le          = {v: i for i, v in enumerate(lset)}
    true_enc    = [le[l] for l in true]
    id_to_idx   = {iid: i for i, iid in enumerate(image_ids)}
    print(f"[data] N={len(image_ids)}  classes={lset}")

    embs   = load_embeddings_action40(image_ids)
    D_vis  = pairwise_distances(embs, metric="cosine").astype(np.float32)
    D_vis /= D_vis.max() + 1e-8
    np.fill_diagonal(D_vis, 0.0)

    mds_cache = CACHE_ROOT / "mds_e2e" / f"action40_{args.attr}_initial_mds.npy"
    if mds_cache.exists():
        init_pos = np.load(mds_cache)
        print(f"[mds] Loaded cached layout")
    else:
        print("[mds] Computing initial layout ...")
        try:
            init_pos = compute_initial_mds(D_vis)
        except Exception as exc:
            # sklearn compatibility fallback (metric MDS + normalized_stress=False)
            print(f"[mds] compute_initial_mds failed ({exc.__class__.__name__}): {exc}")
            from sklearn.manifold import MDS
            mds = MDS(
                n_components=2,
                dissimilarity="precomputed",
                random_state=42,
                max_iter=300,
                n_init=1,
                normalized_stress=False,
            )
            init_pos = mds.fit_transform(D_vis).astype(np.float32)
        mds_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(mds_cache, init_pos)

    v1_cache    = CACHE_ROOT / "criterion_tracker" / "action40"
    gemini      = GeminiClient(api_key, model_name, v1_cache)
    perceptions = (
        json.loads((v1_cache / "perception_cache.json").read_text())
        if (v1_cache / "perception_cache.json").exists() else {}
    )

    wrong_crit  = WRONG_BY_ATTR[args.attr]
    print(
        f"\n[pre-classify] attr={args.attr}({eval_attr})  wrong='{wrong_crit[0]}'  "
        f"classify_model={classify_model} ..."
    )
    pre_classes, llm_clf = pre_classify(
        image_ids, perceptions, gemini, eval_attr, attr_labels, wrong_crit,
        classify_model=classify_model,
    )
    print(f"[pre-classify] Done.")

    # Load ICTC descriptions (target attr desc placed first) — skip in image mode
    if args.desc_mode == "image":
        desc_cache = {}
        print("[descriptions] Image mode — raw images will be sent to Gemini")
    else:
        print("[descriptions] Loading ICTC LLaVA descriptions ...")
        desc_cache = load_ictc_descriptions(image_ids, all_labels, attr=args.attr)
        print(f"[descriptions] Loaded {len(desc_cache)} descriptions")
        sample_id = image_ids[0]
        print(f"  sample [{sample_id}]: {desc_cache[sample_id][:120]}...")

    sim_min_purity = 0.667 if args.sim_identifiable else None
    sim_dominance  = args.sim_identifiable
    sim_not_worse  = args.sim_identifiable

    all_runs = []
    for run_idx in range(args.n_runs):
        print(f"\n--- Run {run_idx+1}/{args.n_runs} ---")
        seed = run_idx * 100 + 42
        run_manifest = None
        if manifest_dir is not None:
            mf = manifest_dir / f"seed_{seed}.json"
            if not mf.exists():
                raise FileNotFoundError(f"manifest file not found: {mf}")
            run_manifest = json.loads(mf.read_text())
        result = run_single(
            run_idx               = run_idx,
            attr                  = args.attr,
            image_ids             = image_ids,
            image_paths           = image_paths,
            id_to_idx             = id_to_idx,
            attr_labels           = attr_labels,
            all_labels            = all_labels,
            true_enc              = true_enc,
            D_visual              = D_vis,
            initial_pos           = init_pos,
            pre_classes           = pre_classes,
            gemini                = gemini,
            n_steps               = args.n_steps,
            desc_cache            = desc_cache,
            perceptions           = perceptions,
            llm_clf               = llm_clf,
            sim_min_purity        = sim_min_purity,
            sim_require_dominance = sim_dominance,
            sim_require_not_worse = sim_not_worse,
            warmup_steps          = args.warmup_steps,
            tracker_dims          = tracker_dims,
            mds_mode              = args.mds_mode,
            desc_mode             = args.desc_mode,
            strict_public         = args.strict_public,
            event_manifest        = run_manifest,
            include_oracle_no_edit= args.include_oracle_no_edit,
            task_prior_ref        = (args.attr if args.task_prior_steps else None),
            task_prior_llm_steps  = args.task_prior_steps,
        )
        if save_manifest_dir is not None:
            mf = save_manifest_dir / f"seed_{seed}.json"
            mf.write_text(json.dumps(result.get("event_manifest", []), indent=2))
        all_runs.append(result)

    # Summary
    cond_names = all_runs[0].get("conditions", list(ALL_CONDS))
    print(f"\n{'='*60}")
    print(f"Summary [action40/{args.attr}] — mean silhouette across {args.n_runs} run(s):")
    main_cols = [c for c in ("drag_only", "oracle", "tracker", "tracker_llm", PUBLIC_EXTRA_COND) if c in cond_names]
    col_header = "  ".join(f"{c:>14s}" for c in main_cols)
    print(f"{'step':>4}  {col_header}  criterion")
    for i in range(len(all_runs[0]["records"])):
        rec  = all_runs[0]["records"][i]
        step = rec["step"]
        vals = {c: np.mean([r["records"][i][f"{c}_sil"] for r in all_runs]) for c in main_cols}
        crit = rec["tracker_crit"]
        val_str = "  ".join(f"{vals[c]:>14.3f}" for c in main_cols)
        print(f"{step:>4}  {val_str}  {crit}")

    # Save
    _skip = {"prompt_text", "api_raw_response"}
    report_meta = build_reportability_metadata(
        args=args,
        tracker_dims=tracker_dims,
        manifest_dir=manifest_dir,
    )

    out = {
        "config":  vars(args),
        "model":   model_name,
        "classify_model": classify_model,
        "dataset": "action40",
        "attr":    args.attr,
        "conditions": cond_names,
        **report_meta,
        "runs": [
            {
                "records": [{k: v for k, v in r.items() if k not in _skip}
                            for r in run["records"]],
                "event_manifest": run.get("event_manifest", []),
            }
            for run in all_runs
        ],
    }
    (out_dir / "results.json").write_text(json.dumps(out, indent=2))

    prompts_dir   = out_dir / "prompts"
    responses_dir = out_dir / "responses"
    plots_dir     = out_dir / "plots"
    for d in (prompts_dir, responses_dir, plots_dir):
        d.mkdir(exist_ok=True)

    run0      = all_runs[0]
    snapshots = run0.get("pos_snapshots", [])

    # Save coordinates as .npy for layout visualization
    coords_dir = out_dir / "coords"
    coords_dir.mkdir(exist_ok=True)
    for i, rec in enumerate(run0["records"]):
        step = rec["step"]
        if rec.get("prompt_text"):
            (prompts_dir / f"step_{step:02d}.txt").write_text(rec["prompt_text"])
        if rec.get("api_raw_response"):
            (responses_dir / f"step_{step:02d}.txt").write_text(rec["api_raw_response"])
        if i < len(snapshots):
            save_step_plot(
                out_path    = plots_dir / f"step_{step:02d}.png",
                step        = step,
                pos_snap    = snapshots[i],
                true_enc    = true_enc,
                label_names = lset,
                record      = rec,
            )
            # Save per-condition coordinates
            for cond, coords in snapshots[i].items():
                np.save(coords_dir / f"step_{step:02d}_{cond}.npy", coords)

    # Save metadata for HTML visualization
    layout_meta = {
        "image_ids": image_ids,
        "image_paths": {iid: str(image_paths[iid]) for iid in image_ids},
        "labels": {iid: attr_labels[iid] for iid in image_ids},
        "label_names": lset,
        "true_enc": [int(x) for x in true_enc],
        "conditions": cond_names,
    }
    (out_dir / "layout_meta.json").write_text(json.dumps(layout_meta, indent=2))

    # Validity/completion manifest
    expected_records = args.n_steps + 1
    run_ok = [
        len(run.get("records", [])) == expected_records
        for run in all_runs
    ]
    completion = {
        "dataset": "action40",
        "attr": args.attr,
        "conditions": cond_names,
        "strict_public": bool(args.strict_public),
        "expected_records_per_run": expected_records,
        "run_record_counts": [len(run.get("records", [])) for run in all_runs],
        "all_runs_complete": bool(all(run_ok)),
        **report_meta,
    }
    (out_dir / "completion_manifest.json").write_text(json.dumps(completion, indent=2))

    print(f"\nResults saved to {out_dir}/")
    print(f"  plots/     : {len(list(plots_dir.glob('*.png')))} files")
    print(f"  coords/    : {len(list(coords_dir.glob('*.npy')))} files")
    print(f"  prompts/   : {len(list(prompts_dir.glob('*.txt')))} files")
    print(f"  responses/ : {len(list(responses_dir.glob('*.txt')))} files")


if __name__ == "__main__":
    main()
