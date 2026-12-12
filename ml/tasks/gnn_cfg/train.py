"""GNN on the CFG -- task G1: block-role node classification (body / dispatcher / noise),
one graph per ``(build, function)``.

The CFG-source ablation is built in: every architecture is trained and evaluated twice,
with the CFG from the labels sidecar (``labels``, supervised upper bound) and with the CFG
reconstructed from the traces alone (``trace``, attacker-realistic). Model names are
``<arch>_<cfg source>``. Generalist regime: trained on all configs, evaluated per config.

Not implemented yet: task G2 (deflattening as link prediction) and its dynamic-succession
baseline.

    python -m ml.tasks.gnn_cfg.train --device cuda --seeds 1,2,3
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from ml.data.graph_builder import CFG_SOURCES, NODE_DIM, ROLES, GraphSample, build_graphs, to_pyg
from ml.eval.metrics import classification_metrics, graph_metrics
from ml.models.graph import make_gnn
from ml.tasks.common import Context, base_parser, fit_neural
from ml.utils.config import get_device
from ml.utils.logging import save_run
from ml.utils.seeds import set_seed

from . import config as C


@torch.no_grad()
def predict(model, graphs: list, device) -> list[np.ndarray]:
    model.eval()
    return [model(g.x.to(device), g.edge_index.to(device)).argmax(dim=-1).cpu().numpy()
            for g in graphs]


def instruction_scores(preds: list[np.ndarray], samples: list[GraphSample]) -> dict:
    """Role metrics per executed instruction: each instruction takes its node's prediction.
    The same instructions are scored whichever CFG source built the nodes."""
    y_true, y_pred = [], []
    for p, s in zip(preds, samples):
        node = s.meta["inst_node"]
        y_true.append(s.meta["inst_role"])
        y_pred.append(np.where(node >= 0, np.asarray(p)[np.maximum(node, 0)], -1))
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    m = classification_metrics(y_true, y_pred, labels=list(range(len(ROLES))))
    m["n_instructions"] = int(len(y_true))
    m["unassigned_share"] = float(np.mean(y_pred < 0)) if len(y_pred) else float("nan")
    return m


def evaluate(preds: list[np.ndarray], samples: list[GraphSample]) -> dict:
    m = graph_metrics(preds, [s.y for s in samples])
    m["node_macro_f1"] = m["macro_f1"]
    m["instruction"] = instruction_scores(preds, samples)
    prog = np.array([s.meta["program"] for s in samples])
    m["per_program"] = {}
    for p in np.unique(prog):
        idx = np.nonzero(prog == p)[0]
        m["per_program"][str(p)] = instruction_scores([preds[i] for i in idx],
                                                      [samples[i] for i in idx])["macro_f1"]
    return m


def save(ctx, model_name, rung, seed, preds, samples, configs, **extra) -> None:
    cfg = np.array([s.meta["config"] for s in samples])
    for name, mask in [(c, cfg == c) for c in configs] + [("all", np.ones(len(samples), bool))]:
        idx = np.nonzero(mask)[0]
        if not len(idx):
            continue
        m = evaluate([preds[i] for i in idx], [samples[i] for i in idx])
        # node predictions of every test graph, for the deflattening analysis (ml.analysis.deflatten)
        pred_file = None if name != "all" else {
            "pred": np.concatenate([np.asarray(p) for p in preds]),
            "graph_len": np.array([len(p) for p in preds]),
            "build": np.array([s.meta["build"] for s in samples]),
            "func_id": np.array([s.meta["func_id"] for s in samples])}
        save_run(ctx.results_dir, C.TASK, model_name, name, seed,
                 metrics={"rung": rung, "headline_name": C.HEADLINE,
                          "headline": m["instruction"]["macro_f1"],
                          "per_program": m["per_program"], "class_names": ROLES, "test": m, **extra},
                 hparams=ctx.hp["gnn"], dataset_dir=ctx.ds.root, predictions=pred_file)


def main() -> None:
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--archs", default=",".join(C.ARCHS))
    ap.add_argument("--cfg-source", default="both", choices=("both",) + CFG_SOURCES)
    args = ap.parse_args()
    ctx = Context(args)
    device = get_device(args.device)
    hp = ctx.hp["gnn"]
    configs = ctx.configs()
    builds = ctx.builds(configs)
    sources = CFG_SOURCES if args.cfg_source == "both" else (args.cfg_source,)
    for source in sources:
        samples = {s: build_graphs(b, source, ctx.cache_dir, ctx.hash) for s, b in builds.items()}
        tr_s, va_s, te_s = samples["train"], samples["val"], samples["test"]
        if not tr_s or not te_s:
            print(f"[gnn] cfg source {source}: no train/test graphs, skipped")
            continue
        # feature normalization fitted on the training graphs only
        X = np.concatenate([s.x for s in tr_s])
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        for group in samples.values():
            for s in group:
                s.x = ((s.x - mu) / sd).astype(np.float32)
        tr, va, te = ([to_pyg(s) for s in g] for g in (tr_s, va_s, te_s))
        y_tr = np.concatenate([s.y for s in tr_s])
        counts = np.bincount(y_tr, minlength=len(ROLES)).astype(np.float64)
        weight = torch.tensor(np.where(counts > 0, counts.sum() / (np.maximum(counts, 1) * (counts > 0).sum()), 0.0),
                              dtype=torch.float32, device=device)
        extra = {"cfg_source": source, "regime": "generalist", "n_train_graphs": len(tr)}

        # baselines: majority role, uniform random role
        major = int(np.argmax(counts))
        rng = np.random.default_rng(0)
        present = np.nonzero(counts > 0)[0]
        save(ctx, f"baseline_majority_{source}", "baseline", 0,
             [np.full(len(s.y), major) for s in te_s], te_s, configs, **extra)
        save(ctx, f"baseline_random_{source}", "baseline", 0,
             [rng.choice(present, size=len(s.y)) for s in te_s], te_s, configs, **extra)

        val_graphs, val_samples = (va, va_s) if va else (tr, tr_s)
        for arch in args.archs.split(","):
            for seed in ctx.seeds:
                set_seed(seed)
                model = make_gnn(arch, NODE_DIM, len(ROLES), hp).to(device)

                def loss_fn(idx):
                    batch = next(iter(DataLoader([tr[i] for i in idx], batch_size=len(idx)))).to(device)
                    return F.cross_entropy(model(batch.x, batch.edge_index), batch.y, weight=weight)

                def val_score():
                    return instruction_scores(predict(model, val_graphs, device),
                                              val_samples)["macro_f1"]

                info = fit_neural(model, len(tr), loss_fn, val_score, lr=hp["lr"],
                                  weight_decay=hp["weight_decay"], grad_clip=0.0, warmup_steps=1,
                                  batch_size=hp["batch_size"], max_epochs=hp["max_epochs"],
                                  patience=hp["patience"], seed=seed, optimizer="adam",
                                  log_prefix=f"[gnn/{arch}/{source}/s{seed}]")
                save(ctx, f"{arch}_{source}", "graph", seed, predict(model, te, device), te_s,
                     configs, training=info, device=str(device), **extra)


if __name__ == "__main__":
    main()
