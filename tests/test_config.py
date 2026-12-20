"""Tests for the project settings."""

import random

import numpy as np

from fashion_coldstart import config


def test_root_dir_contains_pyproject():
    # ROOT_DIR must point to the repository root, wherever pytest is launched from.
    assert (config.ROOT_DIR / "pyproject.toml").is_file()


def test_data_folders_live_under_data_dir():
    for folder in (config.RAW_DIR, config.INTERIM_DIR, config.PROCESSED_DIR):
        assert folder.parent == config.DATA_DIR


def test_set_seed_makes_random_draws_reproducible():
    config.set_seed(123)
    first = (random.random(), np.random.rand())  # noqa: NPY002
    config.set_seed(123)
    second = (random.random(), np.random.rand())  # noqa: NPY002
    assert first == second


def test_horizon_is_twelve_weeks():
    assert config.HORIZON_WEEKS == 12
