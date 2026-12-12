"""T2 -- opcode meaning, sequence rung: BiLSTM / Transformer / 1D-CNN over +-8-step contexts
of each ``(build, byte)``, logits averaged over up to 32 contexts. Matched regime per config.

    python -m ml.tasks.t2_opcode.train_neural --device cuda --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.data import behavior as bh
from ml.data.features import SEMANTIC_OPS
from ml.data.windows import T2Contexts, t2_contexts
from ml.eval.metrics import classification_metrics, per_group, t2_extra_metrics
from ml.models.sequence import ContextAveraging, make_sequence_model
from ml.tasks.common import Context, base_parser, batches, fit_neural, to_device_if_fits
from ml.utils.config import get_device
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


def _tensors(c: T2Contexts):
    return (torch.from_numpy(c.x), torch.from_numpy(c.rel), torch.from_numpy(c.flag),
            torch.from_numpy(c.ctx_mask))


@torch.no_grad()
def predict(model, c: T2Contexts, classes: np.ndarray, device, batch_size: int) -> np.ndarray:
    model.eval()
    ts = _tensors(c)
    out = []
    for idx in batches(len(c.y), batch_size):
        out.append(model(*(t[idx].to(device) for t in ts)).argmax(dim=-1).cpu().numpy())
    return classes[np.concatenate(out)] if out else np.zeros(0, dtype=np.int64)


def evaluate(c: T2Contexts, y_pred: np.ndarray) -> dict:
    m = classification_metrics(c.y, y_pred, labels=list(range(len(SEMANTIC_OPS))))
    m.update(t2_extra_metrics(c.y, y_pred, c.meta["exec_share"], c.meta["build"]))
    m["per_program"] = per_group(lambda a, b: classification_metrics(a, b)["macro_f1"],
                                 c.meta["program"], c.y, y_pred)
    return m


def run_config(ctx: Context, config: str, archs: list[str], device) -> None:
    hp = ctx.hp["sequence"]
    builds = ctx.builds([config])
    kw = dict(n_contexts=hp["t2"]["n_contexts"], context=hp["t2"]["context"],
              cache_dir=ctx.cache_dir, content_hash=ctx.hash)
    data = {s: t2_contexts(b, seed=0, **kw) for s, b in builds.items()}
    tr, va, te = data["train"], data["val"], data["test"]
    if not len(tr.y) or not len(te.y):
        print(f"[t2] config {config}: no train/test samples, skipped")
        return
    classes = np.unique(tr.y)                       # label vocabulary is fitted on train only
    y_idx = torch.from_numpy(np.searchsorted(classes, tr.y))
    counts = np.bincount(y_idx.numpy(), minlength=len(classes)).astype(np.float64)
    weight = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)
    *tr_t, y_idx = to_device_if_fits((*_tensors(tr), y_idx), device)
    val = va if len(va.y) else tr
    bs = hp["batch_size"]
    cross_data = {xc: t2_contexts(ctx.builds([xc])["test"], seed=0, **kw)
                  for xc in ctx.cross_tests().get(config, [])}
    for arch in archs:
        for seed in ctx.seeds:
            set_seed(seed)
            enc = make_sequence_model(arch, bh.DIM, len(classes), hp, per_step=False,
                                      max_len=2 * hp["t2"]["context"] + 1)
            model = ContextAveraging(enc).to(device)
            w = weight.to(device)

            def loss_fn(idx):
                logits = model(*(t[idx].to(device) for t in tr_t))
                return F.cross_entropy(logits, y_idx[idx].to(device), weight=w)

            def val_score():
                return classification_metrics(val.y, predict(model, val, classes, device, bs))["macro_f1"]

            o = hp["optimizer"]
            info = fit_neural(model, len(tr.y), loss_fn, val_score, lr=o["lr"],
                              weight_decay=o["weight_decay"], grad_clip=o["grad_clip"],
                              warmup_steps=o["warmup_steps"], batch_size=bs,
                              max_epochs=hp["max_epochs"], patience=hp["patience"], seed=seed,
                              log_prefix=f"[t2/{arch}/{config}/s{seed}]")
            preds = {s: predict(model, d, classes, device, bs)
                     for s, d in data.items() if len(d.y)}
            res = {s: evaluate(data[s], p) for s, p in preds.items()}
            cross = {}
            for xc, xd in cross_data.items():
                xp = predict(model, xd, classes, device, bs)
                m = evaluate(xd, xp)
                cross[xc] = {"headline": m[C.HEADLINE], "n": int(len(xd.y)),
                             "per_program": m["per_program"]}
                print(f"[t2/{arch}/{config}/s{seed}] cross {xc}: {m[C.HEADLINE]:.4f}", flush=True)
            save_run(ctx.results_dir, C.TASK, arch, config, seed,
                     metrics={"rung": "sequence", "headline_name": C.HEADLINE,
                              "headline": res["test"][C.HEADLINE], "class_names": SEMANTIC_OPS,
                              "per_program": res["test"]["per_program"], "n_train": len(tr.y),
                              "training": info, "cross": cross, **res},
                     hparams=hp, dataset_dir=ctx.ds.root, extra={"device": str(device)},
                     predictions={"y_true": te.y, "y_pred": preds["test"],
                                  "program": te.meta["program"], "build": te.meta["build"]})


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--archs", default="lstm,transformer,cnn")
    args = ap.parse_args()
    ctx = Context(args)
    device = get_device(args.device)
    configs = ctx.configs(C.REQUIRED_PASS)
    if not configs:
        raise SystemExit("no dataset config contains the permutation pass (P); nothing to do")
    print(f"T2 neural on {device}: configs={configs} seeds={ctx.seeds}")
    for config in configs:
        run_config(ctx, config, args.archs.split(","), device)


if __name__ == "__main__":
    main()
