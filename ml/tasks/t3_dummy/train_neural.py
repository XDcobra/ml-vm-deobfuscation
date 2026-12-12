"""T3 -- dummy detection, sequence rung: BiLSTM / Transformer sequence labeling over 128-step
trace windows (stride 64) with a per-step sigmoid head. Step scores are averaged per
instruction site before scoring, so sites are not weighted by execution count.

(The BiLSTM-CRF of docs/05 is implemented as a plain BiLSTM tagger; no CRF layer yet.)

    python -m ml.tasks.t3_dummy.train_neural --device cuda --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.data import behavior as bh
from ml.data.windows import T3Windows, t3_windows
from ml.eval.metrics import best_f1_threshold, classification_metrics, per_group, pr_auc, pr_curve
from ml.models.sequence import make_sequence_model
from ml.tasks.common import Context, base_parser, batches, fit_neural, to_device_if_fits
from ml.utils.config import get_device
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


@torch.no_grad()
def site_scores(model, w: T3Windows, device, batch_size: int) -> np.ndarray:
    """``[n_sites, 2]`` mean sigmoid score per instruction site (columns: dummy, noise)."""
    model.eval()
    n_sites = len(w.site_meta["build"])
    total = np.zeros((n_sites, 2))
    count = np.zeros(n_sites)
    x, rel, mask = torch.from_numpy(w.x), torch.from_numpy(w.rel), torch.from_numpy(w.mask)
    for idx in batches(len(w.x), batch_size):
        p = torch.sigmoid(model(x[idx].to(device), rel[idx].to(device), mask[idx].to(device)))
        p = p.cpu().numpy()
        s = w.site[idx]
        ok = s >= 0
        np.add.at(total, s[ok], p[ok])
        np.add.at(count, s[ok], 1)
    return total / np.maximum(count, 1)[:, None]


def score(w: dict[str, T3Windows], scores: dict[str, np.ndarray], col: int, label: str) -> dict:
    ref = "val" if "val" in scores and w["val"].site_meta[label].sum() > 0 else "train"
    thr = best_f1_threshold(w[ref].site_meta[label], scores[ref][:, col])
    out = {"threshold_fitted_on": ref}
    for s, sc in scores.items():
        y = w[s].site_meta[label]
        pred = (sc[:, col] >= thr).astype(int)
        m = classification_metrics(y, pred, sc[:, col], labels=[0, 1])
        m["threshold"] = thr
        m["per_program"] = per_group(lambda a, b: classification_metrics(a, b, labels=[0, 1])["f1"],
                                     w[s].site_meta["program"], y, pred)
        out[s] = m
    return out


def run_config(ctx: Context, config: str, archs: list[str], device) -> None:
    hp = ctx.hp["sequence"]
    builds = ctx.builds([config])
    win, stride = hp["t3"]["window"], hp["t3"]["stride"]
    data = {s: t3_windows(b, win, stride, ctx.cache_dir, ctx.hash) for s, b in builds.items()}
    data = {s: d for s, d in data.items() if len(d.x)}
    if "train" not in data or "test" not in data or data["train"].y_dummy.sum() == 0:
        print(f"[t3] config {config}: no usable train/test windows, skipped")
        return
    tr, te = data["train"], data["test"]
    x, rel, mask = torch.from_numpy(tr.x), torch.from_numpy(tr.rel), torch.from_numpy(tr.mask)
    y = torch.from_numpy(np.stack([tr.y_dummy, tr.y_noise], axis=-1))
    valid = tr.mask & (tr.site >= 0)
    pos = y.numpy()[valid].sum(axis=0)
    pos_weight = torch.tensor((valid.sum() - pos) / np.maximum(pos, 1.0), dtype=torch.float32)
    valid_t = torch.from_numpy(valid)
    x, rel, mask, y, valid_t = to_device_if_fits((x, rel, mask, y, valid_t), device)
    val_key = "val" if "val" in data else "train"
    bs = hp["batch_size"]
    cross_data = {xc: t3_windows(ctx.builds([xc])["test"], win, stride, ctx.cache_dir, ctx.hash)
                  for xc in ctx.cross_tests().get(config, [])}
    for arch in archs:
        for seed in ctx.seeds:
            set_seed(seed)
            model = make_sequence_model(arch, bh.DIM, 2, hp, per_step=True, max_len=win).to(device)
            pw = pos_weight.to(device)

            def loss_fn(idx):
                logits = model(x[idx].to(device), rel[idx].to(device), mask[idx].to(device))
                loss = F.binary_cross_entropy_with_logits(logits, y[idx].to(device),
                                                          pos_weight=pw, reduction="none")
                m = valid_t[idx].to(device).unsqueeze(-1).float()
                return (loss * m).sum() / (2 * m.sum().clamp(min=1.0))

            def val_score():
                sc = site_scores(model, data[val_key], device, bs)
                return pr_auc(data[val_key].site_meta["is_dummy"], sc[:, 0])

            o = hp["optimizer"]
            info = fit_neural(model, len(tr.x), loss_fn, val_score, lr=o["lr"],
                              weight_decay=o["weight_decay"], grad_clip=o["grad_clip"],
                              warmup_steps=o["warmup_steps"], batch_size=bs,
                              max_epochs=hp["max_epochs"], patience=hp["patience"], seed=seed,
                              log_prefix=f"[t3/{arch}/{config}/s{seed}]")
            scores = {s: site_scores(model, d, device, bs) for s, d in data.items()}
            variants = {lab: score(data, scores, col, lab) for col, lab in enumerate(C.LABELS)}
            main = variants["is_dummy"]
            y_te = te.site_meta["is_dummy"]
            cross = {}
            for xc, xd in cross_data.items():
                xsc = site_scores(model, xd, device, bs)
                cross[xc] = {}
                for col, lab in enumerate(C.LABELS):    # thresholds fitted on val of `config`
                    thr = variants[lab]["test"]["threshold"]
                    xs = xsc[:, col]
                    yx, px = xd.site_meta[lab], (xs >= thr).astype(int)
                    m = classification_metrics(yx, px, xs, labels=[0, 1])
                    rec = {f"{fld}={o}": float(px[(xd.site_meta[fld] == o) & (yx == 1)].mean())
                           for fld in ("origin", "dummy_kind")
                           for o in np.unique(xd.site_meta[fld][yx == 1])}
                    cross[xc][lab] = {"f1": m["f1"], "threshold": float(thr), "n": int(len(yx)),
                                      "recall_by": rec}
                    print(f"[t3/{arch}/{config}/s{seed}] cross {xc} {lab}: {m['f1']:.4f} {rec}",
                          flush=True)
            save_run(ctx.results_dir, C.TASK, arch, config, seed,
                     metrics={"rung": "sequence", "headline_name": C.HEADLINE,
                              "headline": main["test"]["f1"],
                              "per_program": main["test"]["per_program"],
                              "prevalence_test": float(y_te.mean()),
                              "pr_curve": pr_curve(y_te, scores["test"][:, 0]),
                              "n_train": int(len(tr.x)), "training": info, "cross": cross, **main,
                              "variants": variants},
                     hparams=hp, dataset_dir=ctx.ds.root, extra={"device": str(device)},
                     predictions={"y_true": y_te, "y_prob": scores["test"][:, 0],
                                  "program": te.site_meta["program"]})


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--archs", default="lstm,transformer")
    args = ap.parse_args()
    ctx = Context(args)
    device = get_device(args.device)
    configs = ctx.configs(C.REQUIRED_PASS)
    if not configs:
        raise SystemExit("no dataset config contains the junk pass (J); nothing to do")
    print(f"T3 neural on {device}: configs={configs} seeds={ctx.seeds}")
    for config in configs:
        run_config(ctx, config, args.archs.split(","), device)


if __name__ == "__main__":
    main()
