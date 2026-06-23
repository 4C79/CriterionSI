# Datasets

This artifact bundles the **exact image subsets** used in the paper, together
with their labels, so the experiments are self-contained. The images come from
two public research datasets and remain under **their original licenses**; please
cite the original sources (below) and consult their terms before redistributing.

## 1. Stanford 40 Actions (Action40) — Mood / Location tasks

- **Paper:** B. Yao, X. Jiang, A. Khosla, A. L. Lin, L. Guibas, L. Fei-Fei,
  "Human Action Recognition by Learning Bases of Action Attributes and Parts,"
  ICCV 2011.
- **Source:** http://vision.stanford.edu/Datasets/40actions.html
- **Subset used:** a 72-image subset balanced across three Mood classes
  (*Joyful*, *Focused*, *Relaxed*) and three Location classes
  (*indoor*, *nature*, *urban*).
  - Images: `action-40-dataset/flat_images/`
  - Labels: [`action-40-dataset/trainable_72_three_moods_three_locations.csv`](action-40-dataset/trainable_72_three_moods_three_locations.csv)
    (columns: `image_file`, `action`, `mood`, `location`, ...).
- **Mood class definitions** follow IC\|TC: S. Kwon et al., "Image Clustering
  Conditioned on Text Criteria," arXiv:2310.18297, 2023. The step-1 LLaVA
  descriptions used by IC\|TC are under `action-40-dataset/ICTC/`.

## 2. Animals with Attributes 2 (AwA2) — triattr tasks (`eval_awa2.py`)

- **Paper:** Y. Xian, C. H. Lampert, B. Schiele, Z. Akata, "Zero-Shot
  Learning — A Comprehensive Evaluation of the Good, the Bad and the Ugly,"
  IEEE TPAMI, 2019.
- **Source:** https://cvml.ista.ac.at/AwA2/
- **Subset used:** 80 images across seven species, each rendered in **color** or
  **grayscale**, labelled on four axes: *habitat* (aerial/aquatic/terrestrial),
  *diet* (carnivore/herbivore/omnivore), *locomotion* (fly/swim/walk), and
  *color_mode* (color/grayscale).
  - Images: `awa2-dataset/derived/triattr_switch_80/{color,grayscale}/`
  - Labels: [`awa2-dataset/subsets/triattr_switch_80.csv`](awa2-dataset/subsets/triattr_switch_80.csv)
    (columns: `index, filename, animal, diet, habitat, locomotion, color_mode`);
    full species metadata in `awa2-dataset/metadata.csv`.
- AwA2 value mappings are the paper's **Gemini** classifications, reused as-is
  through the model-agnostic cache (no value-mapping API calls needed).

## Reproducing without re-running every LLM call

A full re-run reuses the shipped caches, so only value mappings for not-yet-cached
images hit the API — image embeddings and perceptions are never recomputed:

- `cache/mds_e2e/action40_image_embeddings.npy`, `cache/mds_e2e/awa2_triattr_image_embeddings.npy`
  — precomputed EVA-CLIP ViT-G/14 embeddings.
- `cache/criterion_tracker/{action40,triattr}/perception_cache.json` — cached image descriptions.
- `cache/e2e_stepwise/{action40_*,triattr_*}_classify.json` — cached value mappings
  (Action40 = gpt-4o, AwA2 = Gemini).

See `README.md` (Reproduction section).
