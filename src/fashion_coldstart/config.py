"""Project-wide settings: folder paths and the random seed.

Every script and notebook imports its paths from here, so the project
runs the same way on any machine, whatever the current working directory.
"""

import os
import random
from pathlib import Path

import numpy as np

# Repository root = two levels above this file (src/fashion_coldstart/config.py).
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"  # original Visuelle 2.0 files, never modified
INTERIM_DIR = DATA_DIR / "interim"  # cleaned / intermediate tables
PROCESSED_DIR = DATA_DIR / "processed"  # model-ready features (e.g. cached CLIP embeddings)
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# A single seed for the whole project, so every result can be reproduced.
SEED = 42

# Forecast horizon: the first 12 weeks after a product's launch.
HORIZON_WEEKS = 12


def set_seed(seed: int = SEED) -> None:
    """Fix the random seeds of Python and NumPy.

    Libraries added later (e.g. torch) will be seeded here too.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global seed, for libraries that use it
