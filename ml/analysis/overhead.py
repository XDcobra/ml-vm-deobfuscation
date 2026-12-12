"""Runtime overhead per configuration: executed VM steps of every run relative to the same
program and input under ``plain`` (the protection's cost, to set against its effect).

    python -m ml.analysis.overhead --dataset dataset/

Writes ``<results-dir>/analysis/overhead.json`` with median / p90 / max ratio per config.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.data.behavior import build_behavior
from ml.tasks.common import Context, base_parser


def main() -> None:
    args = base_parser(__doc__.split("\n")[0]).parse_args()
    ctx = Context(args)
    lengths = {}
    for b in ctx.ds:
        lengths[(b.program, b.config, b.seed)] = np.array(
            [len(r) for r in build_behavior(b, ctx.cache_dir, ctx.hash).runs], dtype=np.float64)
    ratios = defaultdict(list)
    for (prog, cfg, seed), n in lengths.items():
        base = lengths.get((prog, "plain", 0))
        if base is not None and len(base) == len(n):
            ratios[cfg].extend((n / base).tolist())
    out = {c: {"median": float(np.median(r)), "p90": float(np.percentile(r, 90)),
               "max": float(np.max(r)), "n_runs": len(r)} for c, r in sorted(ratios.items())}
    path = Path(args.results_dir) / "analysis" / "overhead.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c, v in sorted(out.items(), key=lambda kv: kv[1]["median"]):
        print(f"{c:28s} x{v['median']:7.1f}  p90 x{v['p90']:7.1f}  max x{v['max']:7.1f}")


if __name__ == "__main__":
    main()
