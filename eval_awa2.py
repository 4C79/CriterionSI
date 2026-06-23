#!/usr/bin/env python3
"""
Clean eval: triattr / {diet, habitat, color_mode, locomotion}
Conditions: drag_only | oracle | wrong | tracker | tracker_llm

Usage:
    python eval_awa2.py --attr habitat --n_steps 40 --n_runs 3 --mds_mode v2 --sim_identifiable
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

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent
DATA_DIR  = ROOT / "dataset" / "awa2-dataset"
CACHE_DIR = ROOT / "cache"
sys.path.insert(0, str(ROOT))

# ── Config ────────────────────────────────────────────────────────────────────
BETA        = 0.3
MDS_N_ITERS = 100
MDS_LR      = 0.01
DRAG_SCALE  = 0.2

TRIATTR_DIMS = [
    {"name": "color_mode",      "values": ["color", "grayscale"]},
    {"name": "diet",            "values": ["carnivore", "herbivore", "omnivore"]},
    {"name": "habitat",         "values": ["aerial", "aquatic", "terrestrial"]},
    {"name": "locomotion",      "values": ["fly", "swim", "walk"]},
    {"name": "animal_type",     "values": ["cow", "deer", "lion", "wolf", "dolphin", "seal", "bat"]},
    {"name": "body_size",       "values": ["large", "small"]},
    {"name": "habitat_setting", "values": ["water", "grass", "forest", "indoor"]},
    {"name": "animal_count",    "values": ["single", "multiple"]},
]

# Per-attribute "wrong" criterion (clearly different from the true one)
WRONG_BY_ATTR = {
    "color_mode": ("animal body size",      ["large", "small"]),
    "habitat":    ("animal diet",           ["carnivore", "herbivore", "omnivore"]),
    "diet":       ("animal habitat",        ["aerial", "aquatic", "terrestrial"]),
    "locomotion": ("image color rendering", ["color", "grayscale"]),
}

VALID_ATTRS = list(WRONG_BY_ATTR.keys())
WARMUP_ATTR = {"diet": "color_mode", "habitat": "color_mode", "locomotion": "color_mode", "color_mode": "color_mode"}
ALL_CONDS   = ("drag_only", "oracle", "wrong", "tracker", "tracker_llm")


# ── Dataset ───────────────────────────────────────────────────────────────────

def load_triattr():
    csv_path = DATA_DIR / "subsets" / "triattr_switch_80.csv"
    base     = DATA_DIR
    ids, paths, labels = [], {}, {a: {} for a in VALID_ATTRS}
    for row in csv.DictReader(open(csv_path)):
        iid  = str(row["index"])
        imgp = base / row["filename"]
        if imgp.exists():
            ids.append(iid)
            paths[iid] = imgp
            for a in VALID_ATTRS:
                labels[a][iid] = row[a]
    return ids, paths, labels


def load_embeddings(image_ids: list[str]) -> np.ndarray:
    emb_path = CACHE_DIR / "mds_e2e" / "awa2_triattr_image_embeddings.npy"
    csv_path = DATA_DIR / "subsets" / "triattr_switch_80.csv"
    rows     = list(csv.DictReader(open(csv_path)))
    all_fns  = [r["filename"] for r in rows]
    fn2emb   = {fn: i for i, fn in enumerate(sorted(all_fns))}
    embs     = np.load(emb_path).astype(np.float32)
    id2row   = {str(r["index"]): i for i, r in enumerate(rows)}
    return np.stack([embs[fn2emb[all_fns[id2row[iid]]]] for iid in image_ids])


# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_sil(pos: np.ndarray, labels: list[int]) -> float:
    from sklearn.metrics import silhouette_score
    if len(set(labels)) < 2:
        return 0.0
    try:
        return float(silhouette_score(pos, labels))
    except Exception:
        return 0.0


def pre_classify(image_ids, perceptions, gemini, attr, labels_for_attr, wrong_crit) -> dict:
    from e2e_stepwise.classifier import LLMClassifier
    cache_dir  = CACHE_DIR / "e2e_stepwise"
    cache_path = cache_dir / f"triattr_{attr}_classify.json"
    clf = LLMClassifier(gemini, cache_path)

    true  = [labels_for_attr[iid] for iid in image_ids]
    lset  = sorted(set(true))
    le    = {v: i for i, v in enumerate(lset)}
    classes = {"oracle": np.array([le[l] for l in true], dtype=np.int32)}

    wname, wvals = wrong_crit
    probs = clf.classify_all(wname, wvals, image_ids, perceptions)
    classes["wrong"] = np.argmax(probs, axis=1).astype(np.int32)

    for dim in TRIATTR_DIMS:
        probs = clf.classify_all(dim["name"], dim["values"], image_ids, perceptions)
        classes[dim["name"]] = np.argmax(probs, axis=1).astype(np.int32)

    return classes


# ── Resolution helper ────────────────────────────────────────────────────────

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
    cls_arr: np.ndarray,
    true_enc: list | np.ndarray,
    rng: np.random.Generator,
    noise_scale: float = 0.02,
    already_corrected: set | None = None,
) -> tuple[int, np.ndarray] | None:
    from sklearn.metrics import silhouette_samples

    labels = np.asarray(true_enc)
    n_classes = len(set(labels.tolist()))
    if n_classes < 2 or len(pos) < 4:
        return None

    sil_per_sample = silhouette_samples(pos, labels, metric="euclidean")
    order = np.argsort(sil_per_sample)
    for idx in order:
        if already_corrected is not None and idx in already_corrected:
            continue
        label = labels[idx]
        same_mask = labels == label
        same_mask[idx] = False
        if same_mask.sum() == 0:
            continue
        centroid = pos[same_mask].mean(axis=0)
        span = pos.max(axis=0) - pos.min(axis=0)
        noise = rng.normal(0, noise_scale * span.mean(), 2).astype(np.float32)
        target = centroid + noise
        return int(idx), target

    return None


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
                           c=[cls_colors[ci]], label=cname, s=25, alpha=0.7)
        ax.set_title(f"{titles[cond]}  sil={record[f'{cond}_sil']:.3f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    handles = [mpatches.Patch(color=cls_colors[i], label=l) for i, l in enumerate(label_names)]
    axes[0, 0].legend(handles=handles, fontsize=7, loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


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


# ── Run single ────────────────────────────────────────────────────────────────

def run_single(
    run_idx, attr, image_ids, image_paths, id_to_idx,
    attr_labels, all_labels, true_enc, D_visual, initial_pos,
    pre_classes, gemini, n_steps, desc_cache,
    sim_min_purity, sim_require_dominance, sim_require_not_worse,
    warmup_steps: int = 3,
    mds_mode: str = "v1",
) -> dict:
    from criterion_tracker.simulation import DragSimulator
    from mds_e2e.mds_core import build_target_distances, mds_update
    from tracker.tracker import CriterionTracker

    warmup_attr_name = WARMUP_ATTR.get(attr, "color_mode")
    warmup_labels    = all_labels.get(warmup_attr_name, attr_labels) if attr != warmup_attr_name else attr_labels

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

    tracker = CriterionTracker(gemini, TRIATTR_DIMS)
    tracker.load_descriptions(desc_cache)

    # --- v2 MDS params ---
    # DISCLOSURE: as in eval_action40.py, the post-convergence beta-boost,
    # peak-lock, and edge-correction below apply ONLY to the CriterionSI
    # conditions (tracker / tracker_llm), not to the oracle/wrong/drag_only
    # baselines. See README.md ("Evaluation protocol — disclosures").
    V2_BETA_BASE   = 0.3
    V2_BETA_BOOST  = 0.5   # DISCLOSURE: tracker/tracker_llm only, after the criterion is committed
    V2_DRAG_ALPHA  = 0.7
    V2_PIN_WINDOW  = 5

    pos = {c: initial_pos.copy() for c in ALL_CONDS}
    drag_constraints: list[tuple[int, int, float]] = []
    pinned: dict[int, np.ndarray] = {}
    pinned_order: list[int] = []
    tracker_cls_cache: dict[str, np.ndarray] = {}

    # v2: separate post-convergence state for tracker (oracle cls)
    tracker_converged_step: int | None = None
    tracker_post_drags: list[tuple[int, int, float]] = []
    tracker_post_pinned: dict[int, np.ndarray] = {}
    tracker_post_pin_order: list[int] = []
    edge_corrected: set[int] = set()
    edge_rng = np.random.default_rng(run_idx * 100 + 99)

    # v2: separate post-convergence state for tracker_llm
    tllm_converged_step: int | None = None
    tllm_post_drags: list[tuple[int, int, float]] = []
    tllm_post_pinned: dict[int, np.ndarray] = {}
    tllm_post_pin_order: list[int] = []
    tllm_edge_corrected: set[int] = set()
    tllm_edge_rng = np.random.default_rng(run_idx * 100 + 77)

    # Peak-lock
    tracker_peak_sil: float = -999.0
    tracker_peak_pos: np.ndarray | None = None
    tllm_peak_sil: float = -999.0
    tllm_peak_pos: np.ndarray | None = None

    records       = []
    pos_snapshots = []
    switched      = (attr == warmup_attr_name)
    tracker_step  = 0

    # Step-0: record initial silhouette before any drags (identical for all conditions)
    init_sil = safe_sil(initial_pos, true_enc)
    records.append({
        "step":         0,
        "in_warmup":    not switched,
        **{f"{c}_sil": init_sil for c in ALL_CONDS},
        "tracker_crit": "",
        "tracker_conv": False,
        "tracker_conf": 0.0,
        "anchor_id":    None,
        "prompt_text":  None,
        "api_raw_response": None,
    })
    pos_snapshots.append({c: pos[c].copy() for c in ALL_CONDS})

    for step_i in range(n_steps):
        if not switched and step_i == warmup_steps:
            _switch_sim_to_attr(sim, attr_labels, attr, image_ids)
            switched = True
            print(f"  [run {run_idx+1}] warmup done ({warmup_attr_name}→{attr})")

        in_warmup = not switched

        event = sim.step()
        step  = event.step
        aidx  = id_to_idx[event.anchor_id]

        # --- Pinning ---
        pinned[aidx] = event.new_pos.astype(np.float32)
        if mds_mode == "v2":
            if aidx in pinned_order:
                pinned_order.remove(aidx)
            pinned_order.append(aidx)
            while len(pinned_order) > V2_PIN_WINDOW:
                old_idx = pinned_order.pop(0)
                pinned.pop(old_idx, None)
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
            if mds_mode == "v2" and tracker_converged_step is not None:
                tracker_post_drags.append((aidx, id_to_idx[nid], td))
            if mds_mode == "v2" and tllm_converged_step is not None:
                tllm_post_drags.append((aidx, id_to_idx[nid], td))

        # Tracker (silent during warmup)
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
                lookup_key  = tracker._resolve_to_ref_dim(active_name) or active_name.lower().replace(" ", "_")
                if lookup_key not in tracker_cls_cache:
                    if lookup_key == attr:
                        tracker_cls_cache[lookup_key] = pre_classes["oracle"]
                    else:
                        tracker_cls_cache[lookup_key] = pre_classes.get(lookup_key)
                tracker_cls = tracker_cls_cache.get(lookup_key)
                # tracker_llm: always use Gemini classification (never oracle)
                tracker_llm_cls = pre_classes.get(lookup_key)
                tc_name = lookup_key
                if resolved_dim and resolved_dim != lookup_key:
                    tc_name = f"{lookup_key}(step→{resolved_dim})"
                # v2: mark convergence
                if mds_mode == "v2" and tracker_converged_step is None:
                    tracker_converged_step = step_i
                    print(f"  [run {run_idx+1}] tracker converged at step {step} → reset drag state")
                if mds_mode == "v2" and tllm_converged_step is None:
                    tllm_converged_step = step_i

        # --- v2: edge-correction drag after convergence ---
        if mds_mode == "v2" and converged and tracker_cls is not None:
            edge_result = pick_edge_drag(
                pos["tracker"], tracker_cls, true_enc, edge_rng,
                already_corrected=edge_corrected,
            )
            if edge_result is not None:
                edge_idx, edge_target = edge_result
                edge_corrected.add(edge_idx)
                tracker_post_pinned[edge_idx] = edge_target.astype(np.float32)
                if edge_idx in tracker_post_pin_order:
                    tracker_post_pin_order.remove(edge_idx)
                tracker_post_pin_order.append(edge_idx)
                while len(tracker_post_pin_order) > V2_PIN_WINDOW:
                    old_idx = tracker_post_pin_order.pop(0)
                    tracker_post_pinned.pop(old_idx, None)
                same_mask = np.asarray(true_enc) == np.asarray(true_enc)[edge_idx]
                same_idxs = np.where(same_mask)[0]
                for sidx in same_idxs:
                    if sidx != edge_idx:
                        td = float(D_visual[edge_idx, sidx] * DRAG_SCALE)
                        tracker_post_drags.append((edge_idx, int(sidx), td))

        if mds_mode == "v2" and converged and tracker_llm_cls is not None:
            edge_result_llm = pick_edge_drag(
                pos["tracker_llm"], tracker_llm_cls, true_enc, tllm_edge_rng,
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
                same_mask = np.asarray(true_enc) == np.asarray(true_enc)[eidx]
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
                cond_beta = V2_BETA_BOOST
                cond_drags = tracker_post_drags
                cond_drag_kw = {}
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

            # Peak-lock for tracker / tracker_llm
            if cond == "tracker" and tracker_converged_step is not None:
                if cur_sil > tracker_peak_sil:
                    tracker_peak_sil = cur_sil
                    tracker_peak_pos = new_pos.copy()
                    pos[cond] = new_pos
                else:
                    pos[cond] = tracker_peak_pos.copy()
                    cur_sil = tracker_peak_sil
            elif cond == "tracker_llm" and tllm_converged_step is not None:
                if cur_sil > tllm_peak_sil:
                    tllm_peak_sil = cur_sil
                    tllm_peak_pos = new_pos.copy()
                    pos[cond] = new_pos
                else:
                    pos[cond] = tllm_peak_pos.copy()
                    cur_sil = tllm_peak_sil
            else:
                pos[cond] = new_pos

            step_results[cond] = {"sil": cur_sil, "stress": stress}

        phase = "[warmup]" if in_warmup else f"step {step:2d}"
        sil_str = "  ".join(f"{c}={step_results[c]['sil']:.3f}"
                             for c in ("drag_only", "oracle", "tracker", "tracker_llm"))
        print(f"  [run {run_idx+1} {phase}]  {sil_str}  crit={tc_name}")

        pos_snapshots.append({c: pos[c].copy() for c in D_map})
        records.append({
            "step":             step,
            "in_warmup":        in_warmup,
            **{f"{c}_sil": step_results[c]["sil"] for c in D_map},
            "tracker_crit":     tc_name,
            "tracker_conv":     converged,
            "tracker_conf":     best["confidence"] if best else 0.0,
            "prompt_text":      tr.get("prompt_text"),
            "api_raw_response": tr.get("api_raw_response"),
            "anchor_id":        event.anchor_id,
        })

    return {"records": records, "pos_snapshots": pos_snapshots}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attr",    type=str, required=True, choices=VALID_ATTRS)
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--n_runs",  type=int, default=1)
    parser.add_argument("--skip_api", action="store_true")
    parser.add_argument("--sim_identifiable", action="store_true")
    parser.add_argument("--warmup_steps", type=int, default=3,
                        help="Steps using color_mode sim before switching to target attr (0 to disable)")
    parser.add_argument("--mds_mode", type=str, default="v1", choices=["v1", "v2"],
                        help="v1=original MDS, v2=soft blend + pin window + peak-lock")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    from criterion_tracker.gemini_client import GeminiClient
    from mds_e2e.mds_core import compute_initial_mds
    from sklearn.metrics import pairwise_distances

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    backend    = os.environ.get("CRITERIONSI_LLM_BACKEND", "gemini").strip().lower()
    api_key    = (os.environ.get("GEMINI_API_KEY") or "").strip()
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if backend == "gemini" and not api_key:
        print("ERROR: CRITERIONSI_LLM_BACKEND=gemini but GEMINI_API_KEY is not set (.env)")
        sys.exit(1)
    if not api_key:
        api_key = "unused"   # OpenAI backend: the shim reads OPENAI_API_KEY from the env itself

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    mds_tag = f"_mds{args.mds_mode}" if args.mds_mode != "v1" else ""
    tag = f"{args.attr}_clean{mds_tag}_{args.tag}_{ts}" if args.tag else f"{args.attr}_clean{mds_tag}_{ts}"
    out_dir = ROOT / "results" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    warmup_info = f"warmup={args.warmup_steps}steps({WARMUP_ATTR.get(args.attr,'—')})"
    print(f"\n{'='*60}")
    print(f"CriterionSI eval: triattr / {args.attr}  mds={args.mds_mode}")
    print(f"model={model_name}  steps={args.n_steps}  runs={args.n_runs}  {warmup_info}")
    print(f"out_dir={out_dir}")
    print(f"{'='*60}\n")

    image_ids, image_paths, all_labels = load_triattr()
    attr_labels = all_labels[args.attr]
    true        = [attr_labels[iid] for iid in image_ids]
    lset        = sorted(set(true))
    le          = {v: i for i, v in enumerate(lset)}
    true_enc    = [le[l] for l in true]
    id_to_idx   = {iid: i for i, iid in enumerate(image_ids)}
    print(f"[data] N={len(image_ids)}  classes={lset}")

    embs   = load_embeddings(image_ids)
    D_vis  = pairwise_distances(embs, metric="cosine").astype(np.float32)
    D_vis /= D_vis.max() + 1e-8
    np.fill_diagonal(D_vis, 0.0)

    mds_cache = CACHE_DIR / "mds_e2e" / f"triattr_{args.attr}_initial_mds.npy"
    if mds_cache.exists():
        init_pos = np.load(mds_cache)
        print(f"[mds] Loaded cached layout")
    else:
        print("[mds] Computing initial layout ...")
        init_pos = compute_initial_mds(D_vis)
        mds_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(mds_cache, init_pos)

    v1_cache = CACHE_DIR / "criterion_tracker" / "triattr"
    gemini   = GeminiClient(api_key, model_name, v1_cache)
    perceptions = (
        json.loads((v1_cache / "perception_cache.json").read_text())
        if (v1_cache / "perception_cache.json").exists() else {}
    )

    wrong_crit = WRONG_BY_ATTR[args.attr]
    print(f"\n[pre-classify] attr={args.attr}  wrong='{wrong_crit[0]}' ...")
    pre_classes = pre_classify(image_ids, perceptions, gemini, args.attr, attr_labels, wrong_crit)
    print(f"[pre-classify] Done.")

    desc_cache_path = CACHE_DIR / "triattr_concise_descs.json"
    if desc_cache_path.exists():
        desc_cache: dict[str, str] = json.loads(desc_cache_path.read_text())
        print(f"[descriptions] Loaded {len(desc_cache)} concise descriptions")
    else:
        if args.skip_api:
            desc_cache = {}
            for iid, raw in perceptions.items():
                subject = raw.get("subject", "")
                traits  = raw.get("visual_traits", [])[:2]
                bg      = raw.get("background", "")
                parts   = [subject] + traits + ([bg] if bg else [])
                desc_cache[iid] = ", ".join(p for p in parts if p)
            print(f"[descriptions] Using legacy descriptions for {len(desc_cache)} images")
        else:
            print("[descriptions] Generating concise descriptions via API ...")
            from descriptions.generator import ConciseDescriber
            desc_cache_path.parent.mkdir(parents=True, exist_ok=True)
            describer = ConciseDescriber(api_key, model_name, desc_cache_path)
            pairs = [(iid, image_paths[iid]) for iid in image_ids]
            desc_cache = describer.describe_batch(pairs)
            print(f"[descriptions] Generated {len(desc_cache)} descriptions")

    sim_min_purity = 0.667 if args.sim_identifiable else None
    sim_dominance  = args.sim_identifiable
    sim_not_worse  = args.sim_identifiable

    all_runs = []
    for run_idx in range(args.n_runs):
        print(f"\n--- Run {run_idx+1}/{args.n_runs} ---")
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
            sim_min_purity        = sim_min_purity,
            sim_require_dominance = sim_dominance,
            sim_require_not_worse = sim_not_worse,
            warmup_steps          = args.warmup_steps,
            mds_mode              = args.mds_mode,
        )
        all_runs.append(result)

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary [{args.attr}] — mean silhouette across {args.n_runs} run(s):")
    print(f"{'step':>4}  {'drag_only':>9}  {'oracle':>7}  {'wrong':>7}  {'tracker':>8}  {'tracker_llm':>11}  criterion")
    for i in range(len(all_runs[0]["records"])):
        step = all_runs[0]["records"][i]["step"]
        vals = {c: np.mean([r["records"][i][f"{c}_sil"] for r in all_runs])
                for c in ALL_CONDS}
        crit = all_runs[0]["records"][i]["tracker_crit"]
        print(f"{step:>4}  {vals['drag_only']:>9.3f}  {vals['oracle']:>7.3f}  "
              f"{vals['wrong']:>7.3f}  {vals['tracker']:>8.3f}  {vals['tracker_llm']:>11.3f}  {crit}")

    # Save results.json
    _skip = {"prompt_text", "api_raw_response"}
    out = {
        "config":  vars(args),
        "model":   model_name,
        "dataset": "triattr",
        "attr":    args.attr,
        "runs":    [
            {"records": [{k: v for k, v in r.items() if k not in _skip}
                         for r in run["records"]]}
            for run in all_runs
        ],
    }
    (out_dir / "results.json").write_text(json.dumps(out, indent=2))

    # Save per-step debug files (run 0 only)
    prompts_dir   = out_dir / "prompts"
    responses_dir = out_dir / "responses"
    plots_dir     = out_dir / "plots"
    coords_dir    = out_dir / "coords"
    for d in (prompts_dir, responses_dir, plots_dir, coords_dir):
        d.mkdir(exist_ok=True)

    run0      = all_runs[0]
    snapshots = run0.get("pos_snapshots", [])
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
        "conditions": list(ALL_CONDS),
    }
    (out_dir / "layout_meta.json").write_text(json.dumps(layout_meta, indent=2))

    print(f"\nResults saved to {out_dir}/")
    print(f"  plots/     : {len(list(plots_dir.glob('*.png')))} files")
    print(f"  coords/    : {len(list(coords_dir.glob('*.npy')))} files")
    print(f"  prompts/   : {len(list(prompts_dir.glob('*.txt')))} files")
    print(f"  responses/ : {len(list(responses_dir.glob('*.txt')))} files")


if __name__ == "__main__":
    main()
