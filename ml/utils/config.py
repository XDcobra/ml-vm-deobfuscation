"""Paths, hyperparameter loading and device selection.

Hyperparameters live in ``ml/configs/defaults.yaml`` (ADR-017), never in code. Task-level
``config.py`` modules only expose views onto that file.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parent
DATASET_DIR = REPO_ROOT / "dataset"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "report" / "figures"
CACHE_DIR = ML_ROOT / ".cache"
CONFIG_FILE = ML_ROOT / "configs" / "defaults.yaml"

# Config ids of the dataset grid (docs/04).
# Original 5 passes + 6 new passes from the obfuscation expansion.
PASS_LETTERS = {
    "J": "junk", "O": "opaque", "F": "flatten", "E": "encode", "P": "permute",
    "L": "shuffle", "S": "subst", "N": "noise", "T": "transpose", "B": "bogus",
}
_ORIGINAL_PASSES = {"J", "O", "F", "E", "P"}
_ALL_PASSES = set(PASS_LETTERS)

CHAIN_CONFIGS = [
    "plain", "junk", "junk+opaque", "junk+opaque+flatten",
    "junk+opaque+flatten+encode", "full",
]
T2_ANCHORED = [
    "permute", "junk+permute", "opaque+permute", "flatten+permute", "encode+permute",
    "shuffle+permute", "subst+permute", "transpose+permute",
    "full", "full_extended",
]
T3_ANCHORED = [
    "junk", "junk+opaque", "junk+flatten", "junk+encode",
    "junk+opaque+encode", "junk+flatten+encode",
    "junk+bogus", "junk+noise", "junk+bogus+noise", "junk+permute",
    "full", "full_extended",
]


def config_passes(config: str) -> set[str]:
    """Pass letters contained in a config id (``full`` -> original five, ``plain`` -> none,
    ``full_extended`` -> all ten). A ``@variant`` suffix (``full@chain``) names a pass
    parameter variant and does not change the pass set."""
    config = config.split("@", 1)[0]
    if config == "plain":
        return set()
    if config == "full_extended":
        return _ALL_PASSES
    if config == "full":
        return _ORIGINAL_PASSES
    if config.startswith("full-"):
        return _ORIGINAL_PASSES - set(config[5:])
    by_name = {v: k for k, v in PASS_LETTERS.items()}
    parts = (by_name.get(p, p) for p in config.split("+"))
    return {p for p in parts if p in PASS_LETTERS}


def has_pass(config: str, letter: str) -> bool:
    return letter in config_passes(config)


def load_hparams(path: Path | str | None = None, smoke: bool = False) -> dict[str, Any]:
    """Load the YAML hyperparameters; ``smoke=True`` applies the ``smoke`` overrides."""
    with open(path or CONFIG_FILE, "r", encoding="utf-8") as fh:
        hp = yaml.safe_load(fh)
    hp = copy.deepcopy(hp)
    if smoke:
        s = hp["smoke"]
        for section in ("sequence", "seq2seq", "gnn"):
            hp[section]["max_epochs"] = s["max_epochs"]
            hp[section]["patience"] = s["patience"]
        hp["sequence"]["optimizer"]["warmup_steps"] = s["warmup_steps"]
        hp["seq2seq"]["optimizer"]["warmup_steps"] = s["warmup_steps"]
        hp["classical"]["random_forest"]["n_estimators"] = s["rf_trees"]
        hp["classical"]["xgboost"]["n_estimators"] = s["xgb_rounds"]
        hp["classical"]["xgboost"]["early_stopping_rounds"] = 10
    return hp


def get_device(name: str = "cpu"):
    """Resolve ``cpu|cuda|mps|auto`` to a ``torch.device``; fail loudly if unavailable."""
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested but MPS is not available")
    return torch.device(name)
