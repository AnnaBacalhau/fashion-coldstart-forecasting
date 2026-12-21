"""Step 5 - CLIP image embeddings (plongements d'images), computed once and cached.

CLIP (OpenAI, 2021) maps an image to a 512-number vector such that visually
and semantically similar garments get close vectors. We use the pre-trained
ViT-B-32 model as-is (no training), which runs on CPU.

The result is cached in data/processed/, so the slow part runs only once.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fashion_coldstart.config import PROCESSED_DIR, SEED

MODEL_NAME, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
CACHE_FILE = PROCESSED_DIR / f"clip_{MODEL_NAME}_{PRETRAINED}.parquet"


def compute_clip_embeddings(
    image_paths: pd.Series, images_dir: Path, batch_size: int = 64
) -> np.ndarray:
    """Embed every image; returns an array (n_images, 512), L2-normalised."""
    import open_clip
    import torch
    from PIL import Image

    torch.manual_seed(SEED)
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.eval()
    out = []
    paths = list(image_paths)
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch = torch.stack(
                [
                    preprocess(Image.open(images_dir / p).convert("RGB"))
                    for p in paths[start : start + batch_size]
                ]
            )
            feats = model.encode_image(batch)
            out.append((feats / feats.norm(dim=-1, keepdim=True)).numpy())
            print(f"  CLIP: {min(start + batch_size, len(paths))}/{len(paths)} images", flush=True)
    return np.vstack(out).astype(np.float32)


def load_or_compute(
    products: pd.DataFrame, images_dir: Path, cache: Path = CACHE_FILE
) -> np.ndarray:
    """Return embeddings aligned with `products`, computing only the missing ones."""
    cached = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
    missing = products.loc[~products["product_id"].isin(cached.index), ["product_id", "image_path"]]
    if len(missing):
        emb = compute_clip_embeddings(missing["image_path"], images_dir)
        new = pd.DataFrame(emb, index=missing["product_id"].to_numpy())
        new.columns = new.columns.astype(str)
        cached = pd.concat([cached, new])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(cache)
    return cached.loc[products["product_id"]].to_numpy(np.float32)
