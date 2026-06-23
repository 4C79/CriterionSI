#!/usr/bin/env python3
"""
Generate EVA-CLIP image embeddings and Gemini perception cache for action-40 dataset.

Must run on a GPU node (for CLIP model).

Usage:
    python -m mds_e2e.gen_action40_embeddings
"""

from __future__ import annotations
import csv as csvmod
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR   = PROJECT_DIR / "cache" / "mds_e2e"
PERCEPTION_DIR = PROJECT_DIR / "cache" / "criterion_tracker" / "action40"

CSV_PATH  = PROJECT_DIR / "dataset" / "action-40-dataset" / "trainable_72_three_moods_three_locations.csv"
FLAT_DIR  = PROJECT_DIR / "dataset" / "action-40-dataset" / "flat_images"


def load_image_list() -> list[tuple[str, Path]]:
    """Returns list of (image_id, image_path) in CSV row order."""
    items = []
    for i, row in enumerate(csvmod.DictReader(open(CSV_PATH))):
        m = re.match(r"(\d+)_(.+)\.jpg", row["image_file"])
        if not m:
            continue
        num, action_name = m.group(1), m.group(2)
        flat_fn = action_name.lower().replace(" ", "_") + "_" + num + ".jpg"
        imgp = FLAT_DIR / flat_fn
        if imgp.exists():
            items.append((str(i), imgp))
        else:
            print(f"[warn] Missing: {flat_fn}")
    return items


def generate_clip_embeddings(items: list[tuple[str, Path]]):
    """Generate EVA-CLIP embeddings for all images."""
    emb_path = CACHE_DIR / "action40_image_embeddings.npy"
    if emb_path.exists():
        arr = np.load(emb_path)
        print(f"[clip] Loaded cached embeddings: {arr.shape}")
        return

    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[clip] Device: {device}")

    candidates = [
        ("EVA02-E-14-plus", "laion2b_s9b_b144k", "EVA-CLIP EVA02-E-14-plus"),
        ("EVA02-E-14",      "laion2b_s4b_b115k",  "EVA-CLIP EVA02-E-14"),
        ("ViT-bigG-14",     "laion2b_s39b_b160k", "ViT-bigG/14"),
        ("ViT-G-14",        "laion2b_s34b_b88k",  "ViT-G/14"),
        ("ViT-L-14-336",    "openai",             "ViT-L/14@336px"),
        ("ViT-L-14",        "openai",             "ViT-L/14"),
    ]

    model = preprocess = None
    for arch, pretrained, display in candidates:
        try:
            print(f"[clip] Trying {display} ...")
            model, _, preprocess = open_clip.create_model_and_transforms(
                arch, pretrained=pretrained, device=device
            )
            model.eval()
            print(f"[clip] Loaded: {display}")
            break
        except Exception as exc:
            print(f"[clip] Failed ({exc.__class__.__name__}: {str(exc)[:80]})")

    if model is None:
        print("[clip] ERROR: Could not load any CLIP model")
        sys.exit(1)

    print(f"[clip] Extracting embeddings for {len(items)} images ...")
    images = []
    for _, imgp in items:
        img = Image.open(imgp).convert("RGB")
        images.append(preprocess(img))

    batch = torch.stack(images).to(device)
    with torch.no_grad(), torch.cuda.amp.autocast():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)

    arr = feats.float().cpu().numpy()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, arr)
    print(f"[clip] Saved embeddings → {emb_path}  shape={arr.shape}")

    # Free GPU memory
    del model, batch, feats
    torch.cuda.empty_cache()


def generate_perception_cache(items: list[tuple[str, Path]], api_key: str,
                               model_name: str):
    """Generate Gemini perception cache for all images."""
    PERCEPTION_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = PERCEPTION_DIR / "perception_cache.json"

    existing = {}
    if cache_path.exists():
        existing = json.loads(cache_path.read_text())
    print(f"[perception] Existing: {len(existing)}, needed: {len(items)}")

    needed = [(iid, imgp) for iid, imgp in items if iid not in existing]
    if not needed:
        print("[perception] All cached, skipping")
        return

    from criterion_tracker.gemini_client import GeminiClient
    client = GeminiClient(api_key, model_name, PERCEPTION_DIR)

    for idx, (iid, imgp) in enumerate(needed):
        print(f"[perception] {idx+1}/{len(needed)}: {imgp.name}")
        client.describe_image(iid, imgp)

    print(f"[perception] Done. Total cached: {len(client._perception_cache)}")


def main():
    env_path = PROJECT_DIR / ".env"
    api_key, model_name = None, "gemini-2.5-flash"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":  api_key    = v.strip()
                if k.strip() == "GEMINI_MODEL":    model_name = v.strip()
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found"); sys.exit(1)

    items = load_image_list()
    print(f"[data] Found {len(items)} images")

    # Step 1: CLIP embeddings (GPU)
    generate_clip_embeddings(items)

    # Step 2: Gemini perception cache (API)
    generate_perception_cache(items, api_key, model_name)

    print("\n[done] All caches ready for action40 dataset")


if __name__ == "__main__":
    main()
