"""T3 error attribution: for the random forest of the matched regime, break true positives,
false positives, and false negatives on the test programs down by the label field ``origin``
of the instruction (which pass emitted it). Answers which real code is mistaken for dummy code.

    python -m ml.analysis.t3_fp_origin --dataset dataset/ \
        --configs full,junk+opaque+flatten+encode,junk+opaque+encode,junk+flatten+encode

Writes ``<results-dir>/analysis/t3_fp_origin.json``.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ml.data.features import extract
from ml.eval.metrics import best_f1_threshold
from ml.models.classical import ClassicalModel
from ml.tasks.common import Context, base_parser
from ml.utils.seeds import set_seed


def origins(builds, table) -> np.ndarray:
    by_key = {b.key: b for b in builds}
    out = []
    for key, fid, ip in zip(table.meta["build"], table.meta["fid"], table.meta["ip"]):
        ins = by_key[key].labels.site(int(fid), int(ip))
        out.append(str(ins.get("origin", "?")) if ins else "?")
    return np.array(out)


def run_config(ctx: Context, config: str, seed: int) -> dict:
    builds = ctx.builds([config])
    sp = {s: extract(b, "t3", ctx.cache_dir, ctx.hash) for s, b in builds.items()}
    tr, va, te = sp["train"], sp["val"], sp["test"]
    set_seed(seed)
    model = ClassicalModel("random_forest", seed=seed, balance=True,
                           **ctx.hp["classical"]["random_forest"])
    model.fit(tr.X, tr.y["is_dummy"], va.X, va.y["is_dummy"])
    thr = best_f1_threshold(va.y["is_dummy"], model.positive_proba(va.X))
    pred = (model.positive_proba(te.X) >= thr).astype(int)
    y = te.y["is_dummy"]
    org = origins(builds["test"], te)
    rows = {}
    for o in sorted(set(org)):
        m = org == o
        rows[o] = {"sites": int(m.sum()), "dummy": int(y[m].sum()),
                   "tp": int(((pred == 1) & (y == 1) & m).sum()),
                   "fp": int(((pred == 1) & (y == 0) & m).sum()),
                   "fn": int(((pred == 0) & (y == 1) & m).sum())}
    n_fp = sum(r["fp"] for r in rows.values())
    for r in rows.values():
        r["fp_share"] = r["fp"] / n_fp if n_fp else 0.0
        neg = r["sites"] - r["dummy"]
        r["fp_rate"] = r["fp"] / neg if neg else 0.0
    print(f"[fp-origin] {config}: threshold {thr:.3f}, {n_fp} false positives; "
          + ", ".join(f"{o}={r['fp']}" for o, r in rows.items() if r["fp"]), flush=True)
    return {"config": config, "seed": seed, "threshold": float(thr), "n_test_sites": int(len(y)),
            "by_origin": rows}


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0], default_seeds="1")
    args = ap.parse_args()
    ctx = Context(args)
    seed = ctx.seeds[0]
    out = [run_config(ctx, c, seed) for c in ctx.configs("J")]
    path = Path(args.results_dir) / "analysis" / "t3_fp_origin.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
