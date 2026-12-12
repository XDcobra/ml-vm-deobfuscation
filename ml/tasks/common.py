"""Shared plumbing for the task training scripts: CLI, dataset opening with split checks,
and a generic early-stopping training loop for the neural models."""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ml.data import visibility
from ml.data.loader import SPLITS, Build, Dataset, assert_disjoint_programs
from ml.utils.config import CACHE_DIR, DATASET_DIR, RESULTS_DIR, has_pass, load_hparams
from ml.utils.seeds import parse_seeds


def base_parser(description: str, default_seeds: str = "1,2,3") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dataset", default=str(DATASET_DIR), help="dataset root directory")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps | auto")
    ap.add_argument("--seeds", default=default_seeds, help="comma-separated training seeds")
    ap.add_argument("--configs", default=None,
                    help="comma-separated dataset configs (default: all applicable ones)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny budgets (few epochs / trees) for a CPU smoke run")
    ap.add_argument("--max-builds", type=int, default=None,
                    help="debug: cap the number of builds per split and config")
    ap.add_argument("--no-cache", action="store_true", help="do not cache behavior vectors")
    ap.add_argument("--hparams", default=None, help="alternative hyperparameter YAML")
    ap.add_argument("--visibility", default="L3",
                    help="attacker capability level (ml.data.visibility, ADR-032); default L3")
    ap.add_argument("--cross", default=None,
                    help="cross-config tests (ADR-035, E1): 'train>test1|test2;train2>test3'. Only the "
                         "named training configs run; each trained model is also scored on the test "
                         "programs of the listed configs")
    return ap


class Context:
    """Parsed arguments + opened dataset + hyperparameters."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        visibility.set_level(getattr(args, "visibility", visibility.FULL))
        self.ds = Dataset(args.dataset)
        self.hp = load_hparams(args.hparams, smoke=args.smoke)
        self.seeds = parse_seeds(args.seeds)
        self.results_dir = Path(args.results_dir)
        self.cache_dir = None if args.no_cache else CACHE_DIR
        self.hash = self.ds.content_hash

    def cross_tests(self) -> dict[str, list[str]]:
        """``--cross`` as {training config: [extra test configs]} (empty without the flag)."""
        out: dict[str, list[str]] = {}
        for part in filter(None, (self.args.cross or "").split(";")):
            train, _, tests = part.partition(">")
            out[train.strip()] = [t.strip() for t in tests.split("|") if t.strip()]
        return out

    def configs(self, letter: str | None = None) -> list[str]:
        """Dataset configs to run: requested ones (or all), restricted to those containing
        the pass ``letter`` the task depends on (T2: ``P``, T3: ``J``)."""
        present = self.ds.configs()
        wanted = self.args.configs.split(",") if self.args.configs else present
        if self.args.cross:
            wanted = list(self.cross_tests())
        missing = [c for c in wanted if c not in present]
        if missing:
            raise SystemExit(f"configs not in dataset: {missing} (available: {present})")
        return [c for c in wanted if letter is None or has_pass(c, letter)]

    def builds(self, configs: list[str]) -> dict[str, list[Build]]:
        """Builds per split for the given configs; asserts that splits share no function."""
        out = {}
        for s in SPLITS:
            bs = self.ds.builds(s, configs)
            if self.args.max_builds is not None:
                capped, seen = [], {}
                for b in bs:
                    k = (b.config, b.program)
                    seen[k] = seen.get(k, 0) + 1
                    if seen[k] <= self.args.max_builds:
                        capped.append(b)
                bs = capped
            out[s] = bs
        assert_disjoint_programs(out["train"], out["val"], out["test"])
        return out


# --------------------------------------------------------------------------------------
# neural training loop
# --------------------------------------------------------------------------------------

def to_device_if_fits(tensors, device, frac: float = 0.5) -> list:
    """Move training tensors to the GPU once if they fit in ``frac`` of the free memory.

    Numerics are unchanged; it only removes the host-to-device copy of every mini-batch, which
    left the GPU mostly idle. Tensors stay on the host when they would not fit."""
    tensors = list(tensors)
    if getattr(device, "type", str(device)) != "cuda":
        return tensors
    import torch
    need = sum(t.element_size() * t.nelement() for t in tensors)
    free, _ = torch.cuda.mem_get_info(device)
    if need > frac * free:
        print(f"[device] training tensors ({need / 2**30:.1f} GiB) kept on host", flush=True)
        return tensors
    return [t.to(device) for t in tensors]


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit_neural(model, n_train: int, loss_fn: Callable[[np.ndarray], "object"],
               evaluate: Callable[[], float], *, lr: float, weight_decay: float, grad_clip: float,
               warmup_steps: int, batch_size: int, max_epochs: int, patience: int, seed: int,
               schedule: str = "cosine", optimizer: str = "adamw", log_prefix: str = "") -> dict:
    """Train with early stopping on a validation score (higher is better).

    ``loss_fn(batch_indices)`` returns the loss tensor for one batch of training indices;
    ``evaluate()`` returns the validation score. The best state is restored at the end.
    """
    import torch

    opt_cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))
    total = max(1, steps_per_epoch * max_epochs)
    warmup = min(warmup_steps, max(1, total // 5))

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if schedule == "inv_sqrt":
            return math.sqrt(warmup / (step + 1))
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    rng = np.random.default_rng(seed)
    best, best_state, bad, history = -math.inf, None, 0, []
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        perm = rng.permutation(n_train)
        losses = []
        for i in range(0, n_train, batch_size):
            loss = loss_fn(perm[i:i + batch_size])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        model.eval()
        score = float(evaluate())
        if math.isnan(score):
            score = -math.inf
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else None,
                        "val_score": None if score == -math.inf else score})
        print(f"{log_prefix} epoch {epoch + 1:3d} loss {history[-1]['loss']:.4f} "
              f"val {score:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if score > best or best_state is None:
            best, bad = score, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"history": history, "best_val_score": None if best == -math.inf else best,
            "epochs_run": len(history), "train_seconds": time.time() - t0,
            "n_parameters": count_parameters(model)}


def batches(n: int, batch_size: int):
    for i in range(0, n, batch_size):
        yield np.arange(i, min(n, i + batch_size))
