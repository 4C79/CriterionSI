<div align="center">

# Drag, Infer, Reproject:<br/>Grounding LLMs through Spatial Interaction for Image Clustering

**IEEE VIS 2026 — Short Papers**

<!-- Authors (reserved — fill in on publication):
Author One<sup>1</sup>, Author Two<sup>1</sup>, Author Three<sup>2</sup>
<sup>1</sup>Affiliation One &nbsp; <sup>2</sup>Affiliation Two -->

[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b)](#)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<!-- arXiv link is reserved above and will be filled in on publication. -->

</div>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="CriterionSI teaser">
</p>

> **CriterionSI** (Criterion-guided Semantic Interaction). An LLM-powered tracker
> infers the user's organizing criterion from incremental drag interactions (a→b),
> stabilizes it with a deterministic state machine (c), value-maps every image into
> that criterion, and reprojects the 2-D layout (d).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` in the repo root with your backend and key (Gemini by default,
matching the paper):

```bash
CRITERIONSI_LLM_BACKEND=gemini        # or: openai
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-2.5-pro
GEMINI_CLASSIFY_MODEL=gemini-2.5-flash
# OPENAI_API_KEY=your-key-here        # if CRITERIONSI_LLM_BACKEND=openai
# CRITERIONSI_OPENAI_MODEL=gpt-4o
```

`cache/` ships the offline data — EVA-CLIP embeddings, image perceptions, and value
mappings — so runs reproduce without recomputing embeddings or re-calling the LLM;
only uncached items hit the API. Value-mapping caches are **model-agnostic**: a
cached `(criterion, values, image)` classification is reused under either backend.

## Usage

### Bundled datasets

```bash
# Action40: --attr mood | location | action
python eval_action40.py --attr mood --ref_mode default --mds_mode v2 --desc_mode text \
  --n_steps 40 --n_runs 3 --sim_identifiable --warmup_steps 3 --tag run

# AwA2: --attr habitat | diet | locomotion | color_mode
python eval_awa2.py --attr habitat --mds_mode v2 \
  --n_steps 40 --n_runs 3 --sim_identifiable --warmup_steps 3 --tag run
```

Each run writes `results/<run>/` with `results.json` (per-step silhouettes),
`coords/`, `plots/`, and the `prompts/`+`responses/` used. Render the final layout:

```bash
python plot_layout.py results/<run>        # add --all for every condition
```

### A new dataset

Same flow — import labels, simulate drags, infer the criterion, value-map, reproject
— with two inputs you supply:

1. **Ground-truth labels** — a CSV of `image → class` (as Action40/AwA2 do; used by
   the simulator and the silhouette metric).
2. **A reference list** — candidate criterions, each with a **closed value set**,
   added to `DIMS_BY_ATTR_MODE` (mirror `ACTION40_DIMS`):

```python
ACTION40_DIMS = [
    {"name": "mood",     "values": ["relaxed", "focused", "joyful"]},
    {"name": "location", "values": ["indoor", "nature", "urban"]},
    # ...
]
```

The reference list is **required**: with an empty list (`--ref_mode none`) the
tracker never commits and the layout stays at the drag-only baseline. If a dataset
ships no candidate dimensions, sample ~5% of the images and ask the LLM to propose a
few, then curate them. Keep each value set small and mutually exclusive.

## Datasets

Bundled with their exact images and labels ([`dataset/README.md`](dataset/README.md)): a
72-image subset of [Stanford 40 Actions](http://vision.stanford.edu/Datasets/40actions.html)
and an 80-image triattr subset of [AwA2](https://cvml.ista.ac.at/AwA2/).

## Citation

If you find CriterionSI useful, please cite our paper:

```bibtex
@inproceedings{criterionsi2026,
  title     = {Drag, Infer, Reproject: Grounding LLMs through Spatial Interaction for Image Clustering},
  author    = {TODO: author list},
  booktitle = {IEEE Visualization Conference (VIS) — Short Papers},
  year      = {2026},
}
```

## License

Code is released under the [MIT License](LICENSE).
