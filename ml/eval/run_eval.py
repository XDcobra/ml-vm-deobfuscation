"""Single evaluation entry point: load every saved run, aggregate over seeds, write all
figures and tables. Nothing here trains or touches test data again.

    python -m ml.eval.run_eval --results-dir results/ --output-dir report/figures/ \
        [--dataset dataset/]

Outputs (stable names, docs/06): ``fig_*.pdf``, ``results.json`` (every aggregated number),
``tab_summary.tex``, ``tab_per_program.tex``, ``tab_targets.tex``, ``results_macros.tex``.
Rebuilding from the same ``results/`` yields identical files.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ml.eval import analyses
from ml.eval import figures as fg
from ml.eval.metrics import mean_std
from ml.utils.config import DATASET_DIR, FIGURES_DIR, RESULTS_DIR
from ml.utils.logging import write_json

TASKS = ("t2_opcode", "t3_dummy", "t1_trace2ir", "gnn_cfg")
# Pre-registered targets (docs/06, ADR-018): (task, model, config, target)
TARGETS = [
    ("t2_opcode", "random_forest", "permute", 0.90), ("t2_opcode", "random_forest", "full", 0.75),
    ("t2_opcode", "transformer", "permute", 0.90), ("t2_opcode", "transformer", "full", 0.75),
    ("t3_dummy", "random_forest", "junk", 0.85), ("t3_dummy", "random_forest", "full", 0.70),
    ("t3_dummy", "transformer", "junk", 0.85), ("t3_dummy", "transformer", "full", 0.70),
    ("t1_trace2ir", "transformer", "permute", 0.80), ("t1_trace2ir", "transformer", "full", 0.55),
    ("gnn_cfg", "graphsage_labels", "full", 0.85), ("gnn_cfg", "graphsage_trace", "full", 0.75),
]


# Subdirectories that reuse task/model/config names under a different protocol and are aggregated
# separately (ml.eval.analyses / ml.eval.defender): leave-one-family-out, capability levels, and the
# per-experiment runs of ADR-035 (E1 template hold-out, E7 dose-response). Pooling them into the
# main results would silently mix protocols.
SEPARATE_GROUPS = {"lofo", "capability", "template_holdout", "dose"}


def load_runs(results_dir: Path | str) -> list[dict]:
    """All main-study ``metrics.json`` files below ``results_dir`` in a deterministic order."""
    runs = []
    for path in sorted(Path(results_dir).glob("**/seed=*/metrics.json")):
        if SEPARATE_GROUPS & set(path.relative_to(results_dir).parts):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            r = json.load(fh)
        if {"task", "model", "config", "seed"} <= r.keys() and r.get("headline") is not None:
            runs.append(r)
    return runs


def aggregate(runs: list[dict]) -> dict:
    """``(task, model, config) -> {mean, std, n_seeds, rung, headline_name, per_program}``."""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["task"], r["model"], r["config"]), []).append(r)
    agg = {}
    for key in sorted(groups):
        rs = groups[key]
        mean, std = mean_std([r["headline"] for r in rs])
        progs = sorted({p for r in rs for p in (r.get("per_program") or {})})
        prev = [r["prevalence_test"] for r in rs if r.get("prevalence_test") is not None]
        pr_auc = [r["test"]["pr_auc"] for r in rs if isinstance(r.get("test"), dict)
                  and r["test"].get("pr_auc") is not None]
        agg[key] = {"mean": mean, "std": std, "n_seeds": len(rs), "rung": rs[0].get("rung", "?"),
                    "pr_auc": mean_std(pr_auc)[0] if pr_auc else None,
                    "prevalence_test": prev[0] if prev else None,
                    "headline_name": rs[0].get("headline_name", "headline"),
                    "seeds": sorted(r["seed"] for r in rs),
                    "per_program": {p: mean_std([r["per_program"][p] for r in rs
                                                 if p in (r.get("per_program") or {})])[0]
                                    for p in progs}}
    agg.update(t1_length_matched(groups))
    return agg


T1_BUCKET, T1_MIN_WINDOWS = "1-16", 100


def t1_length_matched(groups: dict) -> dict:
    """T1 scores restricted to windows with 1-16 original steps (ADR-030).

    At a fixed 64-step window, obfuscated configs yield short targets and plain yields long
    ones, so whole-config scores mix difficulty with target length. Entries are added as model
    ``<model>@len1-16``, only where the bucket holds at least ``T1_MIN_WINDOWS`` windows."""
    out = {}
    for (task, model, config), rs in groups.items():
        if task != "t1_trace2ir":
            continue
        vals = [r["test"]["buckets"][T1_BUCKET] for r in rs
                if T1_BUCKET in (r.get("test", {}).get("buckets") or {})]
        if not vals or min(v["n"] for v in vals) < T1_MIN_WINDOWS:
            continue
        mean, std = mean_std([v["edit_similarity"] for v in vals])
        out[(task, f"{model}@len{T1_BUCKET}", config)] = {
            "mean": mean, "std": std, "n_seeds": len(vals), "rung": rs[0].get("rung", "?"),
            "prevalence_test": None, "headline_name": f"edit_similarity_len{T1_BUCKET}",
            "seeds": sorted(r["seed"] for r in rs), "per_program": {}, "n_windows": vals[0]["n"]}
    return out


def target_extra(agg: dict, task: str, model: str, config: str) -> tuple[str, bool | None]:
    """The additional requirement of a pre-registered target (docs/06, ADR-018), checked from the
    aggregated runs: T2 >= 0.15 above frequency-rank matching; T3 PR-AUC >= 2 x prevalence and
    F1 >= 0.10 above the dataflow rule; T1 above the T2+T3 pipeline on ``full`` (on the
    length-matched windows of ADR-030 when both have them); G1 the gap between CFG sources reported.
    Returns (cell text, met or None if not applicable)."""
    v = agg.get((task, model, config))
    if v is None:
        return "--", None
    if task == "t2_opcode":
        b = agg.get((task, "baseline_frequency_rank", config))
        if b is None:
            return "--", None
        ok = v["mean"] >= b["mean"] + 0.15
        return f"FR {b['mean']:.3f}: {'yes' if ok else 'no'}", ok
    if task == "t3_dummy":
        b = agg.get((task, "baseline_dataflow_rule", config))
        prev = v.get("prevalence_test")
        if b is None or v.get("pr_auc") is None or prev is None:
            return "--", None
        ok = v["pr_auc"] >= 2 * prev and v["mean"] >= b["mean"] + 0.10
        return (f"PR-AUC {v['pr_auc']:.2f} vs {prev:.2f}, rule {b['mean']:.3f}: "
                f"{'yes' if ok else 'no'}"), ok
    if task == "t1_trace2ir":
        if config != "full":
            return "n/a", None
        lm = f"@len{T1_BUCKET}"
        x, b = agg.get((task, model + lm, config)), agg.get((task, "pipeline_t2t3" + lm, config))
        if x is None or b is None:
            x, b = v, agg.get((task, "pipeline_t2t3", config))
        if b is None:
            return "--", None
        ok = x["mean"] > b["mean"]
        return f"pipeline {b['mean']:.3f} (vs {x['mean']:.3f}): {'yes' if ok else 'no'}", ok
    if task == "gnn_cfg":
        other = model.replace("_labels", "_trace") if model.endswith("_labels") else model.replace("_trace", "_labels")
        ok = (task, other, config) in agg
        return ("gap reported: yes" if ok else "gap reported: no"), ok
    return "--", None


def _fmt(v: float, std: float | None = None) -> str:
    if v is None or math.isnan(v):
        return "--"
    return f"{v:.3f}" if std is None or math.isnan(std) else f"{v:.3f} $\\pm$ {std:.3f}"


def _tex(s: str) -> str:
    return str(s).replace("_", r"\_")


def write_tables(agg: dict, out_dir: Path) -> list[Path]:
    paths = []
    lines = [r"\begin{tabular}{lllllr}", r"\toprule",
             r"Task & Rung & Model & Config & Headline (mean $\pm$ std) & Seeds \\", r"\midrule"]
    for (task, model, config), v in agg.items():
        lines.append(f"{_tex(task)} & {v['rung']} & {_tex(model)} & {_tex(config)} & "
                     f"{_fmt(v['mean'], v['std'])} & {v['n_seeds']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    paths.append(out_dir / "tab_summary.tex")
    paths[-1].write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Appendix: one row per (task, model, config) with the four test programs as columns, for
    # the headline models of each task (longtable: spans pages).
    keep = {"t2_opcode": ("random_forest", "transformer"),
            "t3_dummy": ("random_forest", "lstm", "transformer"),
            "t1_trace2ir": ("pipeline_t2t3", "lstm", "transformer"),
            "gnn_cfg": ("graphsage_labels", "graphsage_trace")}
    progs = sorted({p for v in agg.values() for p in v["per_program"]})
    lines = [r"\begin{longtable}{@{}lll" + "c" * len(progs) + "@{}}",
             r"\caption{Headline metric per test program (mean over seeds).}"
             r"\label{tab:app:per-program}\\", r"\toprule",
             "Task & Model & Config & " + " & ".join(r"\texttt{" + _tex(p).replace(r"\_", r"\_\allowbreak{}") + "}" for p in progs) + r" \\",
             r"\midrule", r"\endfirsthead", r"\toprule",
             "Task & Model & Config & " + " & ".join(r"\texttt{" + _tex(p).replace(r"\_", r"\_\allowbreak{}") + "}" for p in progs) + r" \\",
             r"\midrule", r"\endhead"]
    for (task, model, config), v in agg.items():
        if model not in keep.get(task, ()) or not v["per_program"]:
            continue
        lines.append(f"{_tex(task.split('_')[0].upper())} & {_tex(model)} & {_tex(fg.short_config(config))} & "
                     + " & ".join("--" if v["per_program"].get(p) is None or math.isnan(v["per_program"][p])
                                  else f"{v['per_program'][p]:.2f}" for p in progs) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    paths.append(out_dir / "tab_per_program.tex")
    paths[-1].write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [r"\begin{tabular}{lllrlll}", r"\toprule",
             r"Task & Model & Config & Target & Achieved & Met & Additional requirement \\", r"\midrule"]
    extra = []
    for task, model, config, target in TARGETS:
        v = agg.get((task, model, config))
        got = v["mean"] if v else float("nan")
        met = "--" if math.isnan(got) else ("yes" if got >= target else "no")
        txt, ok = target_extra(agg, task, model, config)
        if ok is not None:
            extra.append(ok)
        lines.append(f"{_tex(task)} & {_tex(model)} & {_tex(config)} & {target:.2f} & "
                     f"{_fmt(got, v['std'] if v else None)} & {met} & {txt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    paths.append(out_dir / "tab_targets.tex")
    paths[-1].write_text("\n".join(lines) + "\n", encoding="utf-8")
    met = [agg[(t, m, c)]["mean"] >= tg for t, m, c, tg in TARGETS if (t, m, c) in agg]
    target_macros = [f"\\newcommand{{\\ResTargetsMet}}{{{sum(met)}}}",
                     f"\\newcommand{{\\ResTargetsEvaluated}}{{{len(met)}}}",
                     f"\\newcommand{{\\ResTargetsExtraMet}}{{{sum(extra)}}}",
                     f"\\newcommand{{\\ResTargetsExtraEvaluated}}{{{len(extra)}}}"]

    def macro(task, model, config):
        letters = "".join(ch for ch in f"{task} {model} {config}".title()
                          if ch.isalpha()).replace("Full", "Full")
        digits = {"1": "One", "2": "Two", "3": "Three"}
        # task number only (t1_trace2ir -> One, not OneTwo)
        prefix = digits.get(task[1], "") if task[:1] == "t" and task[1:2].isdigit() else ""
        return "\\Res" + prefix + letters

    seen, lines = set(), ["% auto-generated by ml.eval.run_eval -- do not edit", *target_macros]
    for (task, model, config), v in agg.items():
        name = macro(task, model, config.replace("+", " plus "))
        if name in seen or math.isnan(v["mean"]):
            continue
        seen.add(name)
        lines.append(f"\\newcommand{{{name}}}{{{v['mean']:.2f}}}")
    for (task, model, config), v in agg.items():
        if v.get("prevalence_test") is None:
            continue
        name = macro(task, "prevalence", config.replace("+", " plus "))
        if name not in seen:
            seen.add(name)
            lines.append(f"\\newcommand{{{name}}}{{{v['prevalence_test']:.2f}}}")
    paths.append(out_dir / "results_macros.tex")
    paths[-1].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths


def run(results_dir: Path | str, output_dir: Path | str, dataset_dir: Path | str | None = None) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(results_dir)
    agg = aggregate(runs)
    stats = fg.dataset_statistics(dataset_dir) if dataset_dir else None
    jobs = {
        "fig_ladder_t2.pdf": lambda: fg.fig_ladder(agg, "t2_opcode", out, "fig_ladder_t2.pdf"),
        "fig_ladder_t3.pdf": lambda: fg.fig_ladder(agg, "t3_dummy", out, "fig_ladder_t3.pdf"),
        "fig_ladder_t1.pdf": lambda: fg.fig_ladder(agg, "t1_trace2ir", out, "fig_ladder_t1.pdf"),
        "fig_ladder_gnn.pdf": lambda: fg.fig_ladder(agg, "gnn_cfg", out, "fig_ladder_gnn.pdf"),
        "fig_t2_confusion.pdf": lambda: fg.fig_t2_confusion(runs, out),
        "fig_t3_pr.pdf": lambda: fg.fig_t3_pr(runs, out),
        "fig_ablation_chain.pdf": lambda: fg.fig_ablation_chain(agg, out),
        "fig_ablation_t2_anchored.pdf": lambda: fg.fig_ablation_anchored(
            agg, "t2_opcode", out, "fig_ablation_t2_anchored.pdf"),
        "fig_ablation_t3_anchored.pdf": lambda: fg.fig_ablation_anchored(
            agg, "t3_dummy", out, "fig_ablation_t3_anchored.pdf"),
        "fig_pass_damage.pdf": lambda: fg.fig_pass_damage(agg, out),
        "fig_feature_groups.pdf": lambda: fg.fig_feature_groups(runs, out),
        "fig_gnn_cfg_source.pdf": lambda: fg.fig_gnn_cfg_source(agg, out),
        "fig_dataset_trace_lengths.pdf": lambda: fg.fig_dataset_trace_lengths(stats, out),
        "fig_dataset_op_support.pdf": lambda: fg.fig_dataset_op_support(stats, out),
    }
    written, skipped = [], []
    for name, job in jobs.items():
        (written if job() is not None else skipped).append(name)
    tables = write_tables(agg, out) if agg else []
    extra_tables, extra_macros, extra_summary = analyses.write(results_dir, runs, out)
    n_lofo = len(list(Path(results_dir).glob("lofo/fold=*/*/*/*/seed=*/metrics.json")))
    extra_macros += [f"\\newcommand{{\\ResNumRuns}}{{{len(runs):,}}}".replace(",", r"\,"),
                     f"\\newcommand{{\\ResNumRunsLofo}}{{{n_lofo}}}"]
    tables += extra_tables
    if extra_macros:
        with open(out / "results_macros.tex", "a", encoding="utf-8") as fh:
            fh.write("% follow-up analyses (ml.eval.analyses)\n" + "\n".join(extra_macros) + "\n")
    summary = {
        "n_runs": len(runs),
        "results": [{"task": t, "model": m, "config": c, **v} for (t, m, c), v in agg.items()],
        "pass_damage": fg.pass_damage(agg),
        "targets": [{"task": t, "model": m, "config": c, "target": target,
                     "achieved": agg[(t, m, c)]["mean"] if (t, m, c) in agg else None}
                    for t, m, c, target in TARGETS],
        "dataset": {"dummy_ratio": stats["dummy_ratio"],
                    "trace_length_median": {c: sorted(v)[len(v) // 2]
                                            for c, v in stats["trace_lengths"].items()}}
        if stats else None,
        "figures_written": written, "figures_skipped_no_data": skipped,
        **extra_summary,
    }
    write_json(out / "results.json", summary)
    print(f"{len(runs)} runs -> {len(written)} figures, {len(tables)} tables in {out}")
    if skipped:
        print("skipped (no data): " + ", ".join(skipped))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--output-dir", default=str(FIGURES_DIR))
    ap.add_argument("--dataset", default=str(DATASET_DIR),
                    help="dataset root for the descriptive figures (skipped if absent)")
    args = ap.parse_args()
    run(args.results_dir, args.output_dir, args.dataset)


if __name__ == "__main__":
    main()
