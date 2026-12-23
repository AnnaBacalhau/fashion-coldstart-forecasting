"""Step 5 - CLIP image embeddings (plongements d'images), computed once and cached.

CLIP (OpenAI, 2021) maps an image to a 512-number vector such that visually
and semantically similar garments get close vectors. We use the pre-trained
ViT-B-32 model as-is (no training), which runs on CPU.

The result is cached in data/processed/, so the slow part runs only once.

The Visuelle photos are PNGs with a TRANSPARENT background. A plain
.convert("RGB") drops the transparency and paints the background black, so
CLIP would see every garment on a black square. `load_on_white` pastes the
garment on white first, like a shop packshot (and like the demo app shows).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from fashion_coldstart.config import PROCESSED_DIR, SEED

MODEL_NAME, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
# "_white" in the name: never reuse vectors computed on black backgrounds.
CACHE_FILE = PROCESSED_DIR / f"clip_{MODEL_NAME}_{PRETRAINED}_white.parquet"


def load_on_white(path):
    """Open an image and flatten any transparency onto a white background (RGB)."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        return Image.alpha_composite(bg, im).convert("RGB")


def compute_clip_embeddings(
    image_paths: pd.Series, images_dir: Path, batch_size: int = 64
) -> np.ndarray:
    """Embed every image; returns an array (n_images, 512), L2-normalised."""
    import open_clip
    import torch

    torch.manual_seed(SEED)
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model.eval()
    paths = list(image_paths)
    out = np.full((len(paths), model.visual.output_dim), np.nan, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            imgs, rows = [], []
            for i, p in enumerate(paths[start : start + batch_size], start=start):
                try:
                    imgs.append(preprocess(load_on_white(images_dir / p)))
                    rows.append(i)
                except OSError as err:  # corrupted file: leave NaN, filled later
                    print(f"  CLIP: cannot read {p} ({err}); embedding left empty", flush=True)
            if imgs:
                feats = model.encode_image(torch.stack(imgs))
                out[rows] = (feats / feats.norm(dim=-1, keepdim=True)).numpy()
            print(f"  CLIP: {min(start + batch_size, len(paths))}/{len(paths)} images", flush=True)
    return out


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
    emb = cached.loc[products["product_id"]].to_numpy(np.float32)
    return fill_missing(emb, products)


def fill_missing(emb: np.ndarray, products: pd.DataFrame) -> np.ndarray:
    """Unreadable images: use the mean embedding of the same category's other images.

    Not leakage: images are known before launch, no sales are involved.
    """
    emb = np.array(emb, dtype=np.float32, copy=True)  # writable copy
    bad = np.isnan(emb).any(axis=1)
    if bad.any():
        cats = products["category"].to_numpy()
        for i in np.where(bad)[0]:
            same = (cats == cats[i]) & ~bad
            m = emb[same].mean(axis=0) if same.any() else np.nanmean(emb, axis=0)
            emb[i] = m / np.linalg.norm(m)
        print(f"  CLIP: {int(bad.sum())} unreadable image(s) replaced by their category mean")
    return emb
