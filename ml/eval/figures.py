"""Matplotlib figures for the report, built only from saved run files (``results/``) and,
for the dataset descriptives, from ``dataset/``. File names follow docs/06_evaluation.md.

Every ``fig_*`` function returns the written path, or ``None`` if the data it needs is not
there (the caller logs it as skipped). Output is deterministic (fixed metadata, no dates).

No model is picked by its test score: wherever one model stands for a rung, it is the fixed
representative from :data:`REPRESENTATIVE`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml.utils.config import CHAIN_CONFIGS, T2_ANCHORED, T3_ANCHORED  # noqa: E402

# Categorical palette in fixed slot order; a rung always keeps its color.
SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#9a9992"
RUNG_COLOR = {"baseline": NEUTRAL, "classical": SERIES[0], "sequence": SERIES[1],
              "graph": SERIES[2]}
RUNG_ORDER = ["baseline", "classical", "sequence", "graph"]
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"])

HEADLINE_LABEL = {"t2_opcode": "macro-F1 (per build, byte)", "t3_dummy": "F1 (dummy class)",
                  "t1_trace2ir": "normalized edit similarity", "gnn_cfg": "block-role macro-F1 (per executed instruction)"}
TASK_TITLE = {"t2_opcode": "T2 opcode meaning", "t3_dummy": "T3 dummy detection",
              "t1_trace2ir": "T1 trace to IR", "gnn_cfg": "GNN block roles"}
# Fixed representative model per (task, rung) for cross-config curves.
REPRESENTATIVE = {
    ("t2_opcode", "baseline"): "baseline_frequency_rank", ("t2_opcode", "classical"): "random_forest",
    ("t2_opcode", "sequence"): "transformer",
    ("t3_dummy", "baseline"): "baseline_dataflow_rule", ("t3_dummy", "classical"): "random_forest",
    ("t3_dummy", "sequence"): "transformer",
    ("t1_trace2ir", "classical"): "pipeline_t2t3", ("t1_trace2ir", "sequence"): "transformer",
    ("gnn_cfg", "graph"): "graphsage_trace",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False, "legend.fontsize": 8,
    "pdf.fonttype": 42,
})


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None,
                                                     "Producer": None, "Creator": "ml.eval"})
    plt.close(fig)
    return path


def _get(agg: dict, task: str, model: str, config: str):
    return agg.get((task, model, config))


def _ref_config(agg: dict, task: str) -> str | None:
    cfgs = {c for (t, _, c) in agg if t == task}
    for c in ("full", "all"):
        if c in cfgs:
            return c
    return sorted(cfgs)[0] if cfgs else None


def _pretty(model: str) -> str:
    return model.replace("baseline_", "").replace("_", " ")


# ------------------------------------------------------------------ model ladder

def fig_ladder(agg: dict, task: str, out_dir: Path, name: str, config: str | None = None):
    """Bars per model (mean +- std over seeds) at one config, grouped baseline -> graph."""
    config = config or _ref_config(agg, task)
    rows = [(m, v) for (t, m, c), v in agg.items() if t == task and c == config]
    if not rows:
        return None
    rows.sort(key=lambda r: (RUNG_ORDER.index(r[1]["rung"]) if r[1]["rung"] in RUNG_ORDER else 9,
                             r[0]))
    fig, ax = plt.subplots(figsize=(max(4.5, 0.55 * len(rows) + 1.5), 3.4))
    xs = np.arange(len(rows))
    means = [0.0 if math.isnan(v["mean"]) else v["mean"] for _, v in rows]
    ax.bar(xs, means, width=0.62, color=[RUNG_COLOR.get(v["rung"], NEUTRAL) for _, v in rows],
           yerr=[0.0 if math.isnan(v["std"]) else v["std"] for _, v in rows],
           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    for x, m, (_, v) in zip(xs, means, rows):
        ax.text(x, m + v["std"] + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=7,
                color=INK2)
    ax.set_xticks(xs, [_pretty(m) for m, _ in rows], rotation=40, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(HEADLINE_LABEL[task])
    ax.set_title(f"{TASK_TITLE[task]}: model ladder on config '{config}' (test programs)")
    rungs = [r for r in RUNG_ORDER if any(v["rung"] == r for _, v in rows)]
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RUNG_COLOR[r]) for r in rungs],
              labels=rungs, ncols=len(rungs), loc="upper center", bbox_to_anchor=(0.5, -0.42))
    return _save(fig, out_dir, name)


# ------------------------------------------------------------------ T2 confusion

def fig_t2_confusion(runs: list[dict], out_dir: Path, model: str = "random_forest",
                     config: str | None = None, name: str = "fig_t2_confusion.pdf"):
    sel = [r for r in runs if r["task"] == "t2_opcode" and r["model"] == model
           and "confusion_matrix" in r.get("test", {})]
    if not sel:
        return None
    cfgs = {r["config"] for r in sel}
    config = config or ("full" if "full" in cfgs else sorted(cfgs)[0])
    sel = [r for r in sel if r["config"] == config]
    cm = np.sum([np.array(r["test"]["confusion_matrix"]) for r in sel], axis=0).astype(float)
    names = sel[0].get("class_names") or [str(x) for x in sel[0]["test"]["labels"]]
    keep = np.nonzero(cm.sum(axis=1) + cm.sum(axis=0) > 0)[0]
    cm = cm[np.ix_(keep, keep)]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = [names[i].replace("VM_", "") for i in keep]
    fig, ax = plt.subplots(figsize=(0.34 * len(keep) + 2.2, 0.34 * len(keep) + 1.8))
    im = ax.imshow(norm, cmap=SEQ_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(keep)), labels, rotation=90)
    ax.set_yticks(range(len(keep)), labels)
    ax.grid(False)
    for i in range(len(keep)):
        for j in range(len(keep)):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j]:.2f}".lstrip("0") if norm[i, j] < 1 else "1",
                        ha="center", va="center", fontsize=5.5,
                        color="#ffffff" if norm[i, j] > 0.55 else INK)
    ax.set_xlabel("predicted semantic op")
    ax.set_ylabel("true semantic op")
    ax.set_title(f"T2 confusion, {_pretty(model)} on '{config}' (row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="share of true class")
    return _save(fig, out_dir, name)


# ------------------------------------------------------------------ T3 PR curves

def fig_t3_pr(runs: list[dict], out_dir: Path, name: str = "fig_t3_pr.pdf"):
    sel = [r for r in runs if r["task"] == "t3_dummy" and r.get("pr_curve", {}).get("recall")]
    cfgs = [c for c in ("J", "full") if any(r["config"] == c for r in sel)]
    if not cfgs:
        return None
    models = ["baseline_dataflow_rule", "isolation_forest", "random_forest", "xgboost", "lstm",
              "transformer"]
    color = {m: ([NEUTRAL] + SERIES)[i] for i, m in enumerate(models)}
    fig, axes = plt.subplots(1, len(cfgs), figsize=(4.2 * len(cfgs), 3.6), sharey=True,
                             squeeze=False)
    for ax, cfg in zip(axes[0], cfgs):
        prev = None
        for m in models:
            rs = sorted((r for r in sel if r["config"] == cfg and r["model"] == m),
                        key=lambda r: r["seed"])
            if not rs:
                continue
            r = rs[0]
            prev = r.get("prevalence_test", prev)
            ap = r.get("test", {}).get("pr_auc")
            lab = _pretty(m) + (f" (AP {ap:.2f})" if ap is not None and not math.isnan(ap) else "")
            if m == "baseline_dataflow_rule":   # a rule has one operating point, not a curve
                t = r["test"]
                ax.plot([t["recall"]], [t["precision"]], "D", color=color[m], label=_pretty(m))
            else:
                ax.plot(r["pr_curve"]["recall"], r["pr_curve"]["precision"], color=color[m],
                        label=lab)
        if prev is not None:
            ax.axhline(prev, color=INK2, linestyle=":", linewidth=1)
            ax.text(0.99, prev + 0.012, f"chance = prevalence {prev:.2f}", fontsize=7, color=INK2,
                    ha="right")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("recall (dummy class)")
        ax.set_title(f"config '{cfg}'")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    axes[0][0].set_ylabel("precision")
    fig.suptitle("T3 dummy detection: precision-recall on test programs (first seed)", y=1.02)
    return _save(fig, out_dir, name)


# ------------------------------------------------------------------ ablations

def _curve(ax, agg, task, model, configs, label, color, marker="o"):
    pts = [(i, _get(agg, task, model, c)) for i, c in enumerate(configs)]
    pts = [(i, v) for i, v in pts if v is not None and not math.isnan(v["mean"])]
    if not pts:
        return False
    xs = [i for i, _ in pts]
    ax.errorbar(xs, [v["mean"] for _, v in pts], yerr=[v["std"] for _, v in pts], color=color,
                marker=marker, capsize=2, label=label, markeredgecolor=SURFACE,
                markeredgewidth=1.0)
    return True


_SHORT = {"junk": "J", "opaque": "O", "flatten": "F", "encode": "E", "permute": "P",
          "shuffle": "L", "subst": "S", "noise": "N", "transpose": "T", "bogus": "B"}


def short_config(config: str) -> str:
    """``junk+opaque+flatten`` -> ``J+O+F``; plain, full, full_extended and variants unchanged."""
    base, _, variant = config.partition("@")
    if base in ("plain", "full", "full_extended"):
        return config
    s = "+".join(_SHORT.get(p, p) for p in base.split("+"))
    return f"{s}@{variant}" if variant else s


def _config_axis(ax, configs, title, ylabel):
    ax.set_xticks(range(len(configs)), [short_config(c) for c in configs],
                  rotation=30, ha="right")
    ax.set_xlim(-0.4, len(configs) - 0.6)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("obfuscation config (passes enabled)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="lower left")


def fig_ablation_chain(agg: dict, out_dir: Path, name: str = "fig_ablation_chain.pdf"):
    """The centerpiece: attack success along the cumulative pass chain."""
    present = {c for (_, _, c) in agg}
    configs = [c for c in CHAIN_CONFIGS if c in present]
    if len(configs) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    # T1 only on windows with 1-16 original steps (ADR-030); configs with too few such
    # windows (plain, junk) have no point.
    series = [("t1_trace2ir", "transformer@len1-16", "T1 Transformer (windows w/ 1-16 orig. steps)",
               SERIES[1], "o"),
              ("t1_trace2ir", "pipeline_t2t3@len1-16", "T1 T2+T3 pipeline (same windows)", SERIES[0], "s"),
              ("t3_dummy", "random_forest", "T3 Random Forest (F1 dummy)", SERIES[3], "^"),
              ("gnn_cfg", "graphsage_trace", "GNN GraphSAGE, trace CFG (role macro-F1 per instr.)", SERIES[2], "D")]
    drawn = [_curve(ax, agg, t, m, configs, lab, col, mk) for t, m, lab, col, mk in series]
    if not any(drawn):
        plt.close(fig)
        return None
    _config_axis(ax, configs, "Pass ablation: attack success along the cumulative chain",
                 "attack success on test programs")
    return _save(fig, out_dir, name)


def fig_ablation_anchored(agg: dict, task: str, out_dir: Path, name: str):
    anchored = T2_ANCHORED if task == "t2_opcode" else T3_ANCHORED
    present = {c for (t, _, c) in agg if t == task}
    configs = [c for c in anchored if c in present]
    if len(configs) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    drawn = False
    for rung in ("baseline", "classical", "sequence"):
        m = REPRESENTATIVE.get((task, rung))
        if m:
            drawn |= _curve(ax, agg, task, m, configs, f"{rung}: {_pretty(m)}", RUNG_COLOR[rung])
    if not drawn:
        plt.close(fig)
        return None
    _config_axis(ax, configs, f"{TASK_TITLE[task]}: anchored pass ablation (matched training)",
                 HEADLINE_LABEL[task])
    return _save(fig, out_dir, name)


_ALL_PASS_NAMES = [
    "junk", "opaque", "flatten", "encode", "permute",
    "shuffle", "subst", "noise", "transpose", "bogus",
]


def pass_damage(agg: dict) -> dict:
    """Score on the anchor alone minus score on anchor+X (T2 anchor ``permute``, T3 anchor ``junk``)."""
    out: dict = {}
    for task, anchor, model in (("t2_opcode", "permute", "random_forest"),
                                ("t3_dummy", "junk", "random_forest")):
        base = _get(agg, task, model, anchor)
        if base is None:
            continue
        for pname in _ALL_PASS_NAMES:
            if pname == anchor:
                continue
            both = next((v for c in (f"{anchor}+{pname}", f"{pname}+{anchor}")
                         if (v := _get(agg, task, model, c)) is not None), None)
            if both is not None:
                out.setdefault(task, {})[pname] = {
                    "damage": base["mean"] - both["mean"],
                    "std": math.sqrt(base["std"] ** 2 + both["std"] ** 2)}
    return out


def fig_pass_damage(agg: dict, out_dir: Path, name: str = "fig_pass_damage.pdf"):
    dmg = pass_damage(agg)
    if not dmg:
        return None
    passes = [p for p in _ALL_PASS_NAMES if any(p in d for d in dmg.values())]
    fig, ax = plt.subplots(figsize=(max(5.2, 0.5 * len(passes) + 2), 3.3))
    tasks = [t for t in ("t2_opcode", "t3_dummy") if t in dmg]
    w = 0.36
    for k, task in enumerate(tasks):
        xs, ys, es = [], [], []
        for i, p in enumerate(passes):
            if p in dmg[task]:
                xs.append(i + (k - (len(tasks) - 1) / 2) * (w + 0.03))
                ys.append(dmg[task][p]["damage"])
                es.append(dmg[task][p]["std"])
        ax.bar(xs, ys, width=w, yerr=es, color=SERIES[k], label=TASK_TITLE[task] + " (Random Forest)",
               error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(passes)), passes, rotation=30, ha="right")
    ax.set_ylabel("drop in headline metric when the pass is added")
    ax.set_title("Pass damage: anchor alone minus anchor + pass")
    ax.legend()
    return _save(fig, out_dir, name)


def fig_feature_groups(runs: list[dict], out_dir: Path, name: str = "fig_feature_groups.pdf"):
    panels = []
    for task in ("t2_opcode", "t3_dummy"):
        rs = [r for r in runs if r["task"] == task and "feature_group_ablation" in r]
        if not rs:
            continue
        cfgs = {r["config"] for r in rs}
        cfg = "full" if "full" in cfgs else sorted(cfgs)[0]
        r = sorted((r for r in rs if r["config"] == cfg), key=lambda r: r["seed"])[0]
        panels.append((task, cfg, r["headline"], r["feature_group_ablation"]))
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.2), squeeze=False)
    for ax, (task, cfg, full, abl) in zip(axes[0], panels):
        groups = sorted(abl)
        drops = [full - abl[g] for g in groups]
        ax.bar(range(len(groups)), drops, width=0.6, color=SERIES[0])
        span = max(max(drops), 0.0) - min(min(drops), 0.0) or 1.0
        pad = 0.04 * span
        for i, d in enumerate(drops):
            ax.text(i, d + (pad if d >= 0 else -pad), f"{d:+.3f}", ha="center",
                    va="bottom" if d >= 0 else "top", fontsize=7, color=INK2)
        ax.set_ylim(min(min(drops), 0.0) - 0.15 * span, max(max(drops), 0.0) + 0.15 * span)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_xlabel("feature group removed")
        ax.set_title(f"{TASK_TITLE[task].split(' ')[0]} on '{cfg}' (RF, all = {full:.2f})")
    axes[0][0].set_ylabel("drop in headline metric")
    return _save(fig, out_dir, name)


def fig_gnn_cfg_source(agg: dict, out_dir: Path, name: str = "fig_gnn_cfg_source.pdf"):
    config = _ref_config(agg, "gnn_cfg")
    archs = sorted({m.rsplit("_", 1)[0] for (t, m, c) in agg
                    if t == "gnn_cfg" and c == config and m.rsplit("_", 1)[-1] in ("labels", "trace")})
    archs = [a for a in archs if not a.startswith("baseline_random")]
    if not archs:
        return None
    fig, ax = plt.subplots(figsize=(max(4.6, 1.3 * len(archs) + 1.5), 3.4))
    w = 0.36
    for k, (src, lab) in enumerate((("labels", "CFG from labels (upper bound)"),
                                    ("trace", "CFG from trace (attacker-realistic)"))):
        vals = [_get(agg, "gnn_cfg", f"{a}_{src}", config) for a in archs]
        xs = np.arange(len(archs)) + (k - 0.5) * (w + 0.03)
        ms = [v["mean"] if v else 0.0 for v in vals]
        ax.bar(xs, ms, width=w, yerr=[v["std"] if v else 0.0 for v in vals], color=SERIES[k],
               label=lab, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
        for x, m, v in zip(xs, ms, vals):
            if v:
                ax.text(x, m + v["std"] + 0.015, f"{m:.2f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(archs)), [_pretty(a) for a in archs])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(HEADLINE_LABEL["gnn_cfg"])
    ax.set_title(f"GNN: CFG-source ablation on config '{config}'")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    return _save(fig, out_dir, name)


# ------------------------------------------------------------------ dataset descriptives

def dataset_statistics(dataset_dir: Path | str) -> dict | None:
    """Trace lengths per config (from ``meta.json``) and static semantic-op / dummy counts per
    config (from ``labels.json``). Returns ``None`` if the dataset is absent."""
    root = Path(dataset_dir) / "data"
    if not root.is_dir():
        return None
    lengths: dict[str, list[int]] = {}
    ops: dict[str, dict[str, int]] = {}
    dummy: dict[str, list[int]] = {}
    for labels_path in sorted(root.glob("*/*/seed=*/labels.json")):
        cfg = labels_path.parent.parent.name
        with open(labels_path, "r", encoding="utf-8") as fh:
            lab = json.load(fh)
        funcs = lab.get("functions") or []
        funcs = list(funcs.values()) if isinstance(funcs, dict) else funcs
        instrs = [i for f in funcs for i in (f.get("instructions") or [])] or lab.get("instructions", [])
        d = dummy.setdefault(cfg, [0, 0])
        for ins in instrs:
            ops.setdefault(cfg, {})
            ops[cfg][ins["semantic_op"]] = ops[cfg].get(ins["semantic_op"], 0) + 1
            d[0] += bool(ins.get("is_dummy"))
            d[1] += 1
        for meta_path in sorted(labels_path.parent.glob("input=*/meta.json")):
            with open(meta_path, "r", encoding="utf-8") as fh:
                n = json.load(fh).get("n_steps")
            if n is not None:
                lengths.setdefault(cfg, []).append(int(n))
    if not ops and not lengths:
        return None
    return {"trace_lengths": lengths, "op_support": ops,
            "dummy_ratio": {c: (d[0] / d[1] if d[1] else 0.0) for c, d in dummy.items()}}


def _config_order(configs) -> list[str]:
    known = list(dict.fromkeys(CHAIN_CONFIGS[:-1] + ["opaque", "flatten", "encode", "permute",
                                                     "shuffle", "subst", "noise", "transpose", "bogus"]
                               + T2_ANCHORED[:-1] + T3_ANCHORED[:-1]
                               + ["full", "full_extended"]))
    return [c for c in known if c in configs] + sorted(c for c in configs if c not in known)


def fig_dataset_trace_lengths(stats: dict | None, out_dir: Path,
                              name: str = "fig_dataset_trace_lengths.pdf"):
    if not stats or not stats["trace_lengths"]:
        return None
    configs = _config_order(stats["trace_lengths"])
    fig, ax = plt.subplots(figsize=(max(5.0, 0.6 * len(configs) + 2), 3.4))
    bp = ax.boxplot([stats["trace_lengths"][c] for c in configs], widths=0.55, patch_artist=True,
                    medianprops={"color": INK, "linewidth": 1.4},
                    flierprops={"marker": ".", "markersize": 3, "markeredgecolor": NEUTRAL},
                    whiskerprops={"color": INK2}, capprops={"color": INK2})
    for box in bp["boxes"]:
        box.set(facecolor="#b7d3f6", edgecolor=SERIES[0])
    ax.set_xticks(range(1, len(configs) + 1), configs, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("steps per trace (log scale)")
    ax.set_title("Dataset: trace length per obfuscation config")
    return _save(fig, out_dir, name)


def fig_dataset_op_support(stats: dict | None, out_dir: Path,
                           name: str = "fig_dataset_op_support.pdf"):
    if not stats or not stats["op_support"]:
        return None
    cfgs = [c for c in ("plain", "full") if c in stats["op_support"]] or \
        _config_order(stats["op_support"])[:2]
    total = {}
    for c in cfgs:
        for op, n in stats["op_support"][c].items():
            total[op] = total.get(op, 0) + n
    ops = sorted(total, key=lambda o: -total[o])
    fig, ax = plt.subplots(figsize=(max(6.0, 0.36 * len(ops) + 1.5), 3.4))
    w = 0.8 / len(cfgs)
    for k, c in enumerate(cfgs):
        s = sum(stats["op_support"][c].values())
        ax.bar(np.arange(len(ops)) + (k - (len(cfgs) - 1) / 2) * w,
               [stats["op_support"][c].get(o, 0) / s for o in ops], width=w * 0.9,
               color=SERIES[k], label=f"config '{c}'")
    ax.set_xticks(range(len(ops)), [o.replace("VM_", "") for o in ops], rotation=60, ha="right")
    ax.set_ylabel("share of emitted instructions")
    ax.set_title("Dataset: semantic-op distribution (static instruction counts)")
    ax.legend()
    return _save(fig, out_dir, name)
