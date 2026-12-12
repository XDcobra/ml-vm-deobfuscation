"""Leave-one-family-out evaluation (docs/06): the classical T2/T3 training of the matched
regime, repeated once per fold of ``lofo_folds`` (test = one family, val = the next one).

    python -m ml.analysis.lofo --dataset dataset/ --seeds 1

Writes ``<results-dir>/lofo/fold=<k>/<task>/<model>/<config>/seed=<s>/`` plus ``fold.json``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from ml.data.loader import Dataset, lofo_folds
from ml.tasks.common import Context, base_parser
from ml.tasks.t2_opcode import train_classical as t2
from ml.tasks.t3_dummy import train_classical as t3


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0], default_seeds="1")
    ap.add_argument("--t2-configs", default="permute,full")
    ap.add_argument("--t3-configs", default="junk,full")
    ap.add_argument("--folds", default=None, help="comma-separated fold indices (default: all)")
    args = ap.parse_args()
    base = Context(args)
    folds = lofo_folds(base.ds.root)
    with open(Path(base.ds.root) / "splits" / "families.json", encoding="utf-8") as fh:
        family = json.load(fh)
    wanted = {int(k) for k in args.folds.split(",")} if args.folds else set(range(len(folds)))
    for k, fold in enumerate(folds):
        if k not in wanted:
            continue
        ctx = copy.copy(base)
        ctx.ds = Dataset(base.ds.root, splits=fold)
        ctx.results_dir = Path(args.results_dir) / "lofo" / f"fold={k}"
        ctx.results_dir.mkdir(parents=True, exist_ok=True)
        meta = {"fold": k, "test_family": family[fold["test"][0]], **fold}
        (ctx.results_dir / "fold.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[lofo] fold {k}: test family {meta['test_family']} {fold['test']}", flush=True)
        for c in filter(None, args.t2_configs.split(",")):
            t2.run_config(ctx, c)
        for c in filter(None, args.t3_configs.split(",")):
            t3.run_config(ctx, c, "class_weight")


if __name__ == "__main__":
    main()
