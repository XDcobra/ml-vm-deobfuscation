"""Shared fixtures: a tiny MOCK dataset (see ``mockgen.py``) generated into a temp directory."""
from __future__ import annotations

import pytest

from ml.tests import mockgen


@pytest.fixture(scope="session", autouse=True)
def _single_threaded_torch():
    """macOS: XGBoost, scikit-learn and PyTorch each ship their own OpenMP runtime. Once XGBoost
    has trained in a process, a multi-threaded torch op deadlocks. The training scripts never
    mix the two (classical and neural rungs are separate processes); the test process does."""
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)

SMALL_PROGRAMS = ["gcd", "factorial_rec", "sum_digits", "is_prime", "pow_mod", "collatz_len",
                  "digital_root", "isqrt_newton", "bit_reverse8", "fib_rec"]
SMALL_CONFIGS = ["plain", "J", "P", "J+F", "full"]


@pytest.fixture(scope="session")
def mock_root(tmp_path_factory):
    out = tmp_path_factory.mktemp("mock") / "dataset"
    return mockgen.generate(out, n_seeds=1, n_inputs=2, programs=SMALL_PROGRAMS,
                            configs=SMALL_CONFIGS)


@pytest.fixture(scope="session")
def mock_ds(mock_root):
    from ml.data.loader import Dataset
    return Dataset(mock_root)
