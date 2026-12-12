"""T1 -- trace -> IR, non-neural rung.

  * ``baseline_identity``: emit one ``<unk-op>`` per source step (how much of the window is
    noise / how long is the reference);
  * ``pipeline_t2t3``: the template baseline of docs/05 -- a classical T3 model (noise
    detection) deletes steps, a classical T2 model renames the remaining opcodes, operands are
    filled from visible behavior by fixed templates. No learning of flattening / encoding.

Generalist regime: the two Random Forests are trained once on the training programs of all
configs and evaluated per config.

    python -m ml.tasks.t1_trace2ir.train_classical --dataset dataset/ --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np

from ml.data import behavior as bh
from ml.data.behavior import build_behavior
from ml.data.features import SEMANTIC_OPS, extract, t2_build_table, t3_build_table
from ml.data.tokenizer import UNK_OP, arity_token, const_token, func_token, slot_token
from ml.data.windows import T1Windows, t1_windows
from ml.models.classical import ClassicalModel
from ml.tasks.common import Context, base_parser
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


def step_tokens(op: str, r, i: int) -> list[str]:
    """Template: mnemonic + operands read off the visible behavior of step ``i``."""
    o = int(r.opnd[i])
    if op == "VM_IMM":
        v = r.pushed[i]
        if not np.isfinite(v):
            return [op, "<big>"]
        if r.X[i, bh.IDX["push_bool"]] > 0:
            return [op, const_token(bool(v > 0.5))]
        return [op, const_token(int(round(float(np.sign(v) * np.expm1(abs(v))))))]
    if op in ("VM_LDL", "VM_STL"):
        return [op, slot_token(max(o, 0))]
    if op in ("VM_GOTO", "VM_BRT", "VM_BRF"):
        return [op, "<back>" if (max(o, 0) & 0xFFFF) >= 0x8000 else "<fwd>"]
    if op == "VM_INVK":
        return [op, func_token(max(o, 0) >> 8), arity_token(max(o, 0) & 0xFF)]
    if op == "VM_BACK":
        return [op, arity_token(max(o, 0))]
    return [op]


def pipeline_predict(ctx: Context, builds, w: T1Windows, t2: ClassicalModel,
                     t3: ClassicalModel, window: int) -> list[list[str]]:
    by_key = {b.key: b for b in builds}
    preds: list[list[str]] = [[] for _ in range(len(w.targets))]
    for key in np.unique(w.meta["build"]):
        b = by_key[str(key)]
        bb = build_behavior(b, ctx.cache_dir, ctx.hash)
        tab2, tab3 = t2_build_table(b, bb), t3_build_table(b, bb)
        op_of = dict(zip(tab2.meta["byte"].tolist(),
                         [SEMANTIC_OPS[k] for k in t2.predict(tab2.X)])) if len(tab2) else {}
        noise = t3.positive_proba(tab3.X) >= 0.5 if len(tab3) else np.zeros(0, bool)
        noisy = {(f, a) for f, a, z in zip(tab3.meta["fid"].tolist(), tab3.meta["ip"].tolist(),
                                           noise.tolist()) if z} if len(tab3) else set()
        for wi in np.nonzero(w.meta["build"] == key)[0]:
            r = bb.runs[int(w.meta["run"][wi])]
            lo = int(w.meta["start"][wi])
            out: list[str] = []
            for i in range(lo, min(len(r), lo + window)):
                if (int(r.fid[i]), int(r.ip[i])) in noisy:
                    continue
                out.extend(step_tokens(op_of.get(int(r.phys_op[i]), UNK_OP), r, i))
            preds[wi] = out
    return preds


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--max-windows-per-run", type=int, default=None)
    args = ap.parse_args()
    ctx = Context(args)
    hp = ctx.hp["seq2seq"]
    configs = ctx.configs()
    builds = ctx.builds(configs)
    cap = args.max_windows_per_run or (8 if args.smoke else None)
    te = t1_windows(builds["test"], hp["src_window"], hp["stride"], cap, ctx.cache_dir, ctx.hash)
    if not len(te.targets):
        raise SystemExit("no test windows")
    groups = [(c, te.meta["config"] == c) for c in configs] + [("all", np.ones(len(te.targets), bool))]

    identity = [[UNK_OP] * int(m.sum()) for m in te.mask]
    for name, mask in groups:
        if mask.any():
            save_run(ctx.results_dir, C.TASK, "baseline_identity", name, 0,
                     metrics=C.result("baseline", identity, te, mask), dataset_dir=ctx.ds.root)

    tr2 = extract(builds["train"], "t2", ctx.cache_dir, ctx.hash)
    tr3 = extract(builds["train"], "t3", ctx.cache_dir, ctx.hash)
    rf_hp = dict(ctx.hp["classical"]["random_forest"])
    for seed in ctx.seeds:
        set_seed(seed)
        t2 = ClassicalModel("random_forest", seed=seed, **rf_hp).fit(tr2.X, tr2.y["semantic_op"])
        t3 = ClassicalModel("random_forest", seed=seed, **rf_hp).fit(tr3.X, tr3.y["is_noise"])
        preds = pipeline_predict(ctx, builds["test"], te, t2, t3, hp["src_window"])
        for name, mask in groups:
            if mask.any():
                save_run(ctx.results_dir, C.TASK, "pipeline_t2t3", name, seed,
                         metrics=C.result("classical", preds, te, mask, regime="generalist"),
                         hparams=rf_hp, dataset_dir=ctx.ds.root,
                         predictions=C.predictions(preds, te) if name == "all" else None)


if __name__ == "__main__":
    main()
