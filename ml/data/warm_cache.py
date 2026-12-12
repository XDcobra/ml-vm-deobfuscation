"""Fill the behavior cache for many builds in parallel. Training scripts compute behavior
arrays build by build on one core; running this first (or alongside) lets them read the cache.

    python -m ml.data.warm_cache --dataset dataset/ --workers 24 [--configs a,b,...]
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

from ml.data import visibility
from ml.data.behavior import build_behavior
from ml.data.loader import Dataset
from ml.utils.config import CACHE_DIR, DATASET_DIR

_ds: Dataset | None = None


def _init(root: str, level: str) -> None:
    global _ds
    visibility.set_level(level)
    _ds = Dataset(root)


def _one(i: int) -> str:
    b = _ds._builds[i]
    build_behavior(b, CACHE_DIR, _ds.content_hash)
    return b.key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default=str(DATASET_DIR))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--configs", default=None)
    ap.add_argument("--visibility", default=visibility.FULL, help="capability level (ADR-032)")
    args = ap.parse_args()
    ds = Dataset(args.dataset)
    wanted = set(args.configs.split(",")) if args.configs else None
    idx = [i for i, b in enumerate(ds._builds) if wanted is None or b.config in wanted]
    # longest-running builds first so the pool does not end on a straggler
    idx.sort(key=lambda i: -sum(p.stat().st_size for p in ds._builds[i].trace_paths()))
    with Pool(args.workers, initializer=_init, initargs=(args.dataset, args.visibility)) as pool:
        for n, key in enumerate(pool.imap_unordered(_one, idx), 1):
            if n % 100 == 0 or n == len(idx):
                print(f"[warm] {n}/{len(idx)} {key}", flush=True)


if __name__ == "__main__":
    main()
