"""Experiment logging: every run directory records git sha, seeds, config, environment and
the dataset manifest hash (docs/06 reproducibility contract)."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .config import REPO_ROOT


def git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                           "numpy": np.__version__}
    for mod in ("sklearn", "xgboost", "torch", "torch_geometric"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional dependency
            env[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            env["cuda"] = torch.version.cuda
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return env


def manifest_hash(dataset_dir: Path | str) -> str | None:
    path = Path(dataset_dir) / "manifest.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh).get("content_sha256")


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, cls=_Encoder)
        fh.write("\n")


def run_dir(results_dir: Path | str, task: str, model: str, config: str, seed: int) -> Path:
    d = Path(results_dir) / task / model / config / f"seed={seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _visibility_level() -> str:
    from ml.data.visibility import current_level
    return current_level()


def save_run(results_dir, task: str, model: str, config: str, seed: int, *, metrics: dict,
             hparams: dict | None = None, dataset_dir=None, extra: dict | None = None,
             predictions: dict | None = None) -> Path:
    """Write ``config.json`` + ``metrics.json`` (+ ``predictions.npz``) for one run.

    Layout: ``<results>/<task>/<model>/<dataset config>/seed=<s>/``. ``ml.eval`` builds every
    table and figure from these files only.
    """
    d = run_dir(results_dir, task, model, config, seed)
    write_json(d / "config.json", {
        "task": task, "model": model, "dataset_config": config, "seed": seed,
        "hparams": hparams or {}, "git_sha": git_sha(), "environment": environment(),
        "dataset_manifest_sha256": manifest_hash(dataset_dir) if dataset_dir else None,
        "visibility": _visibility_level(),
        **(extra or {}),
    })
    write_json(d / "metrics.json", {**metrics, "task": task, "model": model, "config": config,
                                    "seed": seed})
    if predictions:
        np.savez_compressed(d / "predictions.npz", **predictions)
    print(f"[saved] {task}/{model}/{config}/seed={seed} "
          f"{metrics.get('headline_name', 'headline')}={metrics.get('headline')}")
    return d
