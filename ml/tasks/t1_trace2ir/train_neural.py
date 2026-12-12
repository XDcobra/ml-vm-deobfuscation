"""T1 -- trace -> IR, seq2seq rung: Transformer encoder-decoder and BiLSTM + attention.

Generalist regime (docs/05): one model per seed trained on the training programs of all
configs, evaluated per config. Early stopping on validation edit similarity (greedy decoding).
Decoding is greedy everywhere (beam search and the copy head are not implemented yet).

    python -m ml.tasks.t1_trace2ir.train_neural --device cuda --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.data import behavior as bh
from ml.data.tokenizer import IRTokenizer
from ml.data.windows import T1Windows, encode_targets, t1_windows
from ml.eval.metrics import sequence_metrics
from ml.models.seq2seq import make_seq2seq
from ml.tasks.common import Context, base_parser, batches, fit_neural, to_device_if_fits
from ml.utils.config import get_device
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


@torch.no_grad()
def decode(model, w: T1Windows, tok: IRTokenizer, device, batch_size: int, max_len: int,
           idx: np.ndarray | None = None) -> list[list[str]]:
    idx = np.arange(len(w.targets)) if idx is None else idx
    x, rel, mask = torch.from_numpy(w.x), torch.from_numpy(w.rel), torch.from_numpy(w.mask)
    out: list[list[str]] = []
    for b in batches(len(idx), batch_size):
        j = idx[b]
        ids = model.greedy_decode(x[j].to(device), rel[j].to(device), mask[j].to(device),
                                  tok.bos_id, tok.eos_id, max_len)
        out.extend(tok.decode(row) for row in ids.cpu().numpy())
    return out


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--archs", default="transformer,lstm")
    ap.add_argument("--max-windows-per-run", type=int, default=None)
    ap.add_argument("--val-windows", type=int, default=512,
                    help="validation windows decoded per epoch for early stopping")
    args = ap.parse_args()
    ctx = Context(args)
    device = get_device(args.device)
    hp = ctx.hp["seq2seq"]
    configs = ctx.configs()
    builds = ctx.builds(configs)
    cap = args.max_windows_per_run or (4 if args.smoke else None)
    data = {s: t1_windows(b, hp["src_window"], hp["stride"], cap, ctx.cache_dir, ctx.hash)
            for s, b in builds.items()}
    tr, va, te = data["train"], data["val"], data["test"]
    if not len(tr.targets) or not len(te.targets):
        raise SystemExit("no train/test windows")
    tok = IRTokenizer()
    max_tgt = min(hp["max_tgt_len"], max(len(t) for t in tr.targets))
    max_tgt = max(max_tgt, 8)
    y = torch.from_numpy(encode_targets(tr.targets, tok, max_tgt))
    x, rel, mask = torch.from_numpy(tr.x), torch.from_numpy(tr.rel), torch.from_numpy(tr.mask)
    x, rel, mask, y = to_device_if_fits((x, rel, mask, y), device)
    val = va if len(va.targets) else tr
    val_idx = np.random.default_rng(0).permutation(len(val.targets))[:args.val_windows]
    val_refs = [val.targets[i] for i in val_idx]
    bs = hp["batch_size"]
    groups = [(c, te.meta["config"] == c) for c in configs] + [("all", np.ones(len(te.targets), bool))]
    print(f"T1 neural on {device}: {len(tr.targets)} train / {len(val_idx)} val / "
          f"{len(te.targets)} test windows, max target length {max_tgt}")

    for arch in args.archs.split(","):
        for seed in ctx.seeds:
            set_seed(seed)
            model = make_seq2seq(arch, bh.DIM, len(tok), hp, tok.pad_id).to(device)

            def loss_fn(idx):
                tgt = y[idx].to(device)
                keep = int((tgt != tok.pad_id).sum(dim=1).max())   # trim batch padding
                tgt = tgt[:, :keep]
                logits = model(x[idx].to(device), rel[idx].to(device), mask[idx].to(device),
                               tgt[:, :-1])
                return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1),
                                       ignore_index=tok.pad_id,
                                       label_smoothing=hp["label_smoothing"])

            def val_score():
                preds = decode(model, val, tok, device, bs, max_tgt + 1, val_idx)
                return sequence_metrics(preds, val_refs)[C.HEADLINE]

            o = hp["optimizer"]
            info = fit_neural(model, len(tr.targets), loss_fn, val_score, lr=o["lr"],
                              weight_decay=o["weight_decay"], grad_clip=o["grad_clip"],
                              warmup_steps=o["warmup_steps"], batch_size=bs,
                              max_epochs=hp["max_epochs"], patience=hp["patience"], seed=seed,
                              schedule="inv_sqrt", log_prefix=f"[t1/{arch}/s{seed}]")
            preds = decode(model, te, tok, device, bs, max_tgt + 1)   # test scored once
            for name, m in groups:
                if m.any():
                    save_run(ctx.results_dir, C.TASK, arch, name, seed,
                             metrics=C.result("sequence", preds, te, m, regime="generalist",
                                              training=info, n_train=len(tr.targets),
                                              decoding="greedy"),
                             hparams=hp, dataset_dir=ctx.ds.root, extra={"device": str(device)},
                             predictions=C.predictions(preds, te) if name == "all" else None)


if __name__ == "__main__":
    main()
