"""Tables and LaTeX macros for the follow-up analyses: leave-one-family-out, cross-configuration
transfer, origin of T3 false positives, runtime overhead, and recovery of original code (T3
secondary label). Inputs are ``<results-dir>/lofo/`` and ``<results-dir>/analysis/``; the main
per-config runs are passed in for the original-code scores.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from ml.eval import defender, robustness
from ml.eval.metrics import mean_std

_SHORT = {"junk": "J", "opaque": "O", "flatten": "F", "encode": "E", "permute": "P",
          "shuffle": "L", "subst": "S", "noise": "N", "transpose": "T", "bogus": "B"}


def short(config: str) -> str:
    base, _, variant = config.partition("@")
    if base in ("plain", "full", "full_extended", "all"):
        s = base
    else:
        s = "+".join(_SHORT.get(p, p) for p in base.split("+"))
    s = s.replace("_", r"\_")
    return f"{s}@{variant}" if variant else s


def macro_name(task: str, model: str, config: str) -> str:
    """``\\Res<TaskNo><Words>``: letters of task, model and config, title-cased."""
    config = config.replace("+", " plus ").replace("@", " ")
    letters = "".join(ch for ch in f"{task} {model} {config}".title() if ch.isalpha())
    digits = {"1": "One", "2": "Two", "3": "Three"}
    prefix = digits.get(task[1], "") if task[:1] == "t" and task[1:2].isdigit() else ""
    return "\\Res" + prefix + letters


def _fmt(v, std=None, digits=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return f"{v:.{digits}f}" if std is None or math.isnan(std) else f"{v:.{digits}f} $\\pm$ {std:.{digits}f}"


def _table(path: Path, header: str, cols: str, rows: list[str]) -> Path:
    path.write_text("\n".join([rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header + r" \\",
                               r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n",
                    encoding="utf-8")
    return path


# ------------------------------------------------------------------ leave-one-family-out

def lofo(results_dir: Path) -> dict:
    """``(task, model, config) -> {mean, std, folds, evaluable, values}``. A T3 fold whose test
    family contains no dummy code at all has no positive class; it is reported as not
    evaluable instead of being averaged in with F1 = 0."""
    vals: dict[tuple, dict[int, float | None]] = defaultdict(dict)
    for path in sorted((results_dir / "lofo").glob("fold=*/*/*/*/seed=*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        fold = int(path.parts[-6].split("=")[1])
        ok = not (d["task"] == "t3_dummy" and not d.get("prevalence_test"))
        vals[(d["task"], d["model"], d["config"])][fold] = d["headline"] if ok else None
    out = {}
    for key, per_fold in sorted(vals.items()):
        good = [v for v in per_fold.values() if v is not None]
        mean, std = mean_std(good) if good else (float("nan"), float("nan"))
        out[key] = {"mean": mean, "std": std, "folds": len(per_fold), "evaluable": len(good),
                    "min": min(good) if good else float("nan"), "values": per_fold}
    return out


# ------------------------------------------------------------------ analysis files

def _load(results_dir: Path, name: str):
    p = results_dir / "analysis" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def original_code_f1(runs: list[dict]) -> dict:
    """``(model, config) -> mean F1 of the original-code class`` for the T3 secondary label
    (``is_noise``): how well an analyst separates original code from everything inserted."""
    acc: dict[tuple, list[float]] = defaultdict(list)
    for r in runs:
        if r["task"] != "t3_dummy":
            continue
        cm = (((r.get("variants") or {}).get("is_noise") or {}).get("test") or {}).get("confusion_matrix")
        if not cm or len(cm) != 2:
            continue
        (tn, fp), (fn, _tp) = cm
        p = tn / (tn + fn) if tn + fn else 0.0
        rc = tn / (tn + fp) if tn + fp else 0.0
        acc[(r["model"], r["config"])].append(2 * p * rc / (p + rc) if p + rc else 0.0)
    return {k: mean_std(v) for k, v in acc.items()}


T3_TRANSFER_COLS = ["junk", "junk+opaque", "junk+encode", "junk+opaque+encode",
                    "junk+opaque+flatten+encode", "full", "full@chain", "full_extended"]
T2_TRANSFER_COLS = ["permute", "opaque+permute", "encode+permute", "flatten+permute", "full",
                    "full@chain", "full_extended"]
ORIG_MODELS = ("random_forest", "xgboost", "lstm", "transformer")
ORIG_CONFIGS = ["junk", "junk+opaque", "junk+flatten", "junk+encode", "junk+opaque+encode",
                "junk+opaque+flatten", "junk+opaque+flatten+encode", "full", "full@chain",
                "full_extended"]



# ------------------------------------------------------------------ attacker capability levels

LEVELS = ["L0", "L1", "L2", "L3", "L3-raw", "L3-stackvals", "L3-locals"]
LEVEL_WORD = {"L0": "Zero", "L1": "One", "L2": "Two", "L3": "Three", "L3-raw": "Three No Raw",
              "L3-stackvals": "Three No Stackvals", "L3-locals": "Three No Locals"}
LEVEL_TEX = {"L0": "L0: opcode byte, ip", "L1": "L1: + operand bytes", "L2": "L2: + stack depth",
             "L3": "L3: + stack values, locals", "L3-raw": "L3 without operand bytes",
             "L3-stackvals": "L3 without stack values", "L3-locals": "L3 without locals"}
CAPABILITY_COLS = [("t2_opcode", "permute"), ("t2_opcode", "full"), ("t2_opcode", "full_extended"),
                   ("t3_dummy", "junk"), ("t3_dummy", "full"), ("t3_dummy", "full_extended")]


def capability(results_dir: Path) -> dict:
    """``(level, task, model, config) -> {mean, std, n}`` from ``<results>/capability/<level>/``."""
    vals: dict[tuple, list[float]] = defaultdict(list)
    for path in sorted((results_dir / "capability").glob("*/*/*/*/*/seed=*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        level = path.relative_to(results_dir / "capability").parts[0]
        vals[(level, d["task"], d["model"], d["config"])].append(d["headline"])
    out = {}
    for key, v in vals.items():
        mean, std = mean_std(v)
        out[key] = {"mean": mean, "std": std, "n": len(v)}
    return out


def native_pilot(results_dir: Path) -> dict:
    """Per config: run-level recovery scores (minimum over programs and inputs) and build-level
    handler scores (minimum over programs) of the native-trace pilot."""
    d = _load(results_dir, "native_pilot.json")
    if not d:
        return {}
    out = {}
    for cfg in sorted({r["config"] for r in d["runs"]}):
        runs = [r for r in d["runs"] if r["config"] == cfg]
        builds = [b for b in d["builds"] if b["config"] == cfg]
        e = {"runs": len(runs), "builds": len(builds), "vm_steps_max": max(r["vm_steps"] for r in runs),
             "segmentation_exact": sum(bool(r.get("segmentation_exact")) for r in runs) / len(runs),
             # native blocks per VM step from the first fetch on (Go start-up excluded)
             "native_blocks_per_step": sum(r["vm_blocks_per_step"] for r in runs) / len(runs)}
        for k in ("l0_opcode_acc", "l0_ip_acc", "l1_operand_acc"):
            v = [r[k] for r in runs if r.get(k) is not None]
            e[k + "_min"] = min(v) if v else float("nan")
        for k in ("handler_homogeneity", "handler_completeness", "dup_merged"):
            v = [b[k] for b in builds if b.get(k) is not None]
            e[k + "_min"] = min(v) if v else float("nan")
            e[k + "_mean"] = sum(v) / len(v) if v else float("nan")
        dup = [(b["duplicated_ops"], b["dup_merged"]) for b in builds if b.get("dup_merged") is not None]
        e["dup_total"] = sum(n for n, _ in dup)
        e["dup_merged_total"] = round(sum(n * f for n, f in dup))
        out[cfg] = e
    return out


def write(results_dir: Path | str, runs: list[dict], out_dir: Path) -> tuple[list[Path], list[str], dict]:
    results_dir = Path(results_dir)
    paths, macros, summary = [], [], {}

    def m(task, model, config, value, fmt="{:.2f}"):
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            macros.append(f"\\newcommand{{{macro_name(task, model, config)}}}{{{fmt.format(value)}}}")

    ds = _load(results_dir, "dataset.json")
    if ds:
        c = ds["counts"]
        for name, val in (("Configs", c["configs"]), ("Programs", c["functions"]),
                          ("InputsPerProgram", c["inputs_per_fn"]), ("Seeds", c["seeds"]),
                          ("Builds", f"{c['builds']:,}".replace(",", r"\,")),
                          ("Traces", f"{c['traces']:,}".replace(",", r"\,")),
                          ("StepsMillions", round(c["steps"] / 1e6)),
                          ("SizeGB", round(ds["size_bytes"] / 1e9)),
                          ("Skipped", ds["skipped"]), ("Hash", ds["content_sha256"][:8])):
            macros.append(f"\\newcommand{{\\ResDataset{name}}}{{{val}}}")
        summary["dataset_manifest"] = ds

    lf = lofo(results_dir)
    if lf:
        rows = []
        shown = {"t2_opcode": ("baseline_frequency_rank", "logistic_regression", "random_forest",
                               "xgboost", "random_forest_noprobes"),
                 "t3_dummy": ("baseline_dataflow_rule", "logistic_regression", "random_forest",
                              "xgboost", "random_forest_nodataflow")}
        for (task, model, config), v in sorted(lf.items(), key=lambda kv: (
                kv[0][0], kv[0][2] != "permute" and kv[0][2] != "junk",
                shown.get(kv[0][0], ()).index(kv[0][1]) if kv[0][1] in shown.get(kv[0][0], ()) else 99)):
            if model not in shown.get(task, ()):
                continue
            rows.append(f"{task.split('_')[0].upper()} & {short(config)} & {model.replace('_', ' ')} & "
                        f"{_fmt(v['mean'], v['std'])} & {_fmt(v['min'])} & {v['evaluable']}/{v['folds']} \\\\")
            m(task, f"lofo {model}", config, v["mean"])
            m(task, f"lofo min {model}", config, v["min"])
            m(task, f"lofo folds {model}", config, v["evaluable"], "{:d}")
        paths.append(_table(out_dir / "tab_lofo.tex",
                            r"Task & Config & Model & Mean $\pm$ std & Worst family & Folds",
                            "@{}lllccc@{}", rows))
        summary["lofo"] = {f"{t}|{mo}|{c}": v for (t, mo, c), v in lf.items()}

    for task, name, cols in (("t3_dummy", "transfer_t3.json", T3_TRANSFER_COLS),
                             ("t2_opcode", "transfer_t2.json", T2_TRANSFER_COLS)):
        tr = _load(results_dir, name)
        if not tr:
            continue
        mat = tr["matrix"]
        cols = [c for c in cols if any(c in row for row in mat.values())]
        rows = [f"{short(a)} & " + " & ".join(_fmt(mat[a].get(c), digits=2) for c in cols) + r" \\"
                for a in mat]
        for a, row in mat.items():
            for c, v in row.items():
                m(task, f"transfer {a} to", c, v)
        tag = "t3" if task == "t3_dummy" else "t2"
        paths.append(_table(out_dir / f"tab_transfer_{tag}.tex",
                            "Trained on & " + " & ".join(short(c) for c in cols),
                            "@{}l" + "c" * len(cols) + "@{}", rows))
        summary[f"transfer_{tag}"] = mat

    fpo = _load(results_dir, "t3_fp_origin.json")
    if fpo:
        rows = []
        for e in fpo:
            by = e["by_origin"]
            n = sum(r["fp"] for r in by.values())
            share = {o: (by[o]["fp"] / n if n and o in by else 0.0) for o in ("encode", "opaque", "orig")}
            other = 1.0 - sum(share.values()) if n else 0.0
            rows.append(f"{short(e['config'])} & {n} & " + " & ".join(
                f"{100 * share[o]:.0f}\\,\\%" for o in ("encode", "opaque", "orig")) +
                f" & {100 * other:.0f}\\,\\% \\\\")
            m("t3_dummy", "fp count", e["config"], n, "{:d}")
            for o in ("encode", "opaque", "orig"):
                m("t3_dummy", f"fp share {o}", e["config"], 100 * share[o], "{:.0f}")
        paths.append(_table(out_dir / "tab_fp_origin.tex",
                            r"Config & False positives & encode & opaque & original & other",
                            "@{}lccccc@{}", rows))
        summary["fp_origin"] = fpo

    dfl = _load(results_dir, "deflatten.json")
    if dfl:
        rows = []
        for c, by in dfl.items():
            model_runs = defaultdict(list)
            for name, v in by.items():
                if "/seed=" in name:
                    model_runs[name.split("/")[0]].append(v)
            cells = {"frequency": by.get("frequency"), "oracle": by.get("oracle")}
            for mo, vs in model_runs.items():
                cells[mo] = {k: mean_std([v[k] for v in vs])[0] for k in ("f1", "graph_accuracy")}
            mo = "graphsage_trace" if "graphsage_trace" in model_runs else next(iter(model_runs), None)
            row = [cells["frequency"], cells.get(mo) if mo else None, cells["oracle"]]
            rows.append(f"{short(c)} & " + " & ".join(
                f"{_fmt(x['f1'], digits=2)} ({_fmt(x['graph_accuracy'], digits=2)})" if x else "--"
                for x in row) + r" \\")
            for name, x in cells.items():
                if x:
                    m("gnn_cfg", f"deflatten {name}", c, x["f1"])
                    m("gnn_cfg", f"deflatten exact {name}", c, x["graph_accuracy"])
        paths.append(_table(out_dir / "tab_deflatten.tex",
                            r"Config & Frequency heuristic & GraphSAGE roles & True roles",
                            "@{}lccc@{}", rows))
        summary["deflatten"] = dfl

    ov = _load(results_dir, "overhead.json")
    if ov:
        rows = []
        for c, v in sorted(ov.items(), key=lambda kv: kv[1]["median"]):
            rows.append(f"{short(c)} & {v['median']:.1f} & {v['p90']:.1f} & {v['max']:.1f} \\\\")
            m("", "overhead", c, v["median"], "{:.0f}" if v["median"] >= 10 else "{:.1f}")
            m("", "overhead max", c, v["max"], "{:.0f}")
        paths.append(_table(out_dir / "tab_overhead.tex",
                            r"Config & Median & 90th pct. & Max", "@{}lrrr@{}", rows))
        summary["overhead"] = ov

    oc = original_code_f1(runs)
    if oc:
        cfgs = [c for c in ORIG_CONFIGS if any((mo, c) in oc for mo in ORIG_MODELS)]
        rows = []
        for c in cfgs:
            cells = [_fmt(*oc[(mo, c)]) if (mo, c) in oc else "--" for mo in ORIG_MODELS]
            rows.append(f"{short(c)} & " + " & ".join(cells) + r" \\")
        for (mo, c), (mean, _std) in oc.items():
            m("t3_dummy", f"orig {mo}", c, mean)
        paths.append(_table(out_dir / "tab_t3_original.tex",
                            r"Config & RF & XGBoost & LSTM & Transformer", "@{}lcccc@{}", rows))
        summary["original_code_f1"] = {f"{mo}|{c}": v for (mo, c), v in oc.items()}
    cap = capability(results_dir)
    if cap:
        rows = []
        for level in [l for l in LEVELS if any(k[0] == l for k in cap)]:
            cells = []
            for task, config in CAPABILITY_COLS:
                v = cap.get((level, task, "random_forest", config))
                cells.append(_fmt(v["mean"], digits=2) if v else "--")
                if v:
                    m(task, f"capability {LEVEL_WORD[level]} random forest", config, v["mean"])
            rows.append(f"{LEVEL_TEX[level]} & " + " & ".join(cells) + r" \\")
            if level == "L3":
                rows.append(r"\midrule")
        base = []
        for model, task, configs in (("baseline_frequency_rank", "t2_opcode", ("permute", "full", "full_extended")),
                                     ("baseline_dataflow_rule", "t3_dummy", ("junk", "full", "full_extended"))):
            for level in LEVELS:
                for config in configs:
                    v = cap.get((level, task, model, config))
                    if v:
                        m(task, f"capability {LEVEL_WORD[level]} {model}", config, v["mean"])
        nrows = []
        for level in [l for l in LEVELS if any(k[0] == l and k[2] == "transformer" for k in cap)]:
            cells = []
            for task, config in CAPABILITY_COLS:
                v = cap.get((level, task, "transformer", config))
                rf = cap.get((level, task, "random_forest", config))
                cells.append(_fmt(v["mean"], digits=2) if v else "--")
                if v:
                    m(task, f"capability {LEVEL_WORD[level]} transformer", config, v["mean"])
            nrows.append(f"{LEVEL_TEX[level]} & " + " & ".join(cells) + r" \\")
        if nrows:
            paths.append(_table(out_dir / "tab_capability_neural.tex",
                                r"Analyst view & \multicolumn{3}{c}{T2 (macro-F1)} & \multicolumn{3}{c}{T3 (F1)} \\"
                                "\n" + " & " + " & ".join(short(c) for _, c in CAPABILITY_COLS),
                                "@{}lcccccc@{}", nrows))
        paths.append(_table(out_dir / "tab_capability.tex",
                            r"Analyst view & \multicolumn{3}{c}{T2 (macro-F1)} & \multicolumn{3}{c}{T3 (F1)} \\"
                            "\n" + " & " + " & ".join(short(c) for _, c in CAPABILITY_COLS),
                            "@{}lcccccc@{}", rows))
        summary["capability"] = {"|".join(k): v for k, v in cap.items()}

    mech = _load(results_dir, "t2_mechanism.json")
    if mech:
        # (a) single passes at L0, from the capability runs
        cap_rows = []
        for cfg in ("permute", "junk+permute", "opaque+permute", "flatten+permute", "encode+permute",
                    "shuffle+permute", "subst+permute", "transpose+permute", "full", "full_extended"):
            v = cap.get(("L0", "t2_opcode", "random_forest", cfg)) if cap else None
            if v:
                cap_rows.append(f"{short(cfg)} & {_fmt(v['mean'], v['std'], digits=2)} \\\\")
                if ("t2_opcode", cfg) not in CAPABILITY_COLS:      # anchors are emitted above
                    m("t2_opcode", "capability Zero random forest", cfg, v["mean"])
        paths.append(_table(out_dir / "tab_t2_mechanism_passes.tex", r"Config & T2 macro-F1 at L0",
                            "@{}lc@{}", cap_rows))
        # (b) counterfactual aggregation
        rows = []
        for cfg in ("full", "full_extended"):
            cf = mech["counterfactual"].get(cfg)
            if not cf:
                continue
            cells = []
            for arm in ("observed", "original", "inserted"):
                a = cf[arm]
                cells.append(f"{_fmt(a['macro_f1'][0], digits=2)} & {_fmt(a['macro_f1_common'][0], digits=2)}")
                m("t2_opcode", f"mechanism {arm}", cfg, a["macro_f1"][0])
                m("t2_opcode", f"mechanism {arm} common", cfg, a["macro_f1_common"][0])
            rows.append(f"{short(cfg)} & " + " & ".join(cells) + r" \\")
            m("t2_opcode", "mechanism common bytes", cfg, cf["observed"]["common_bytes"], "{:d}")
        paths.append(_table(out_dir / "tab_t2_mechanism.tex",
                            r"& \multicolumn{2}{c}{All executions} & \multicolumn{2}{c}{Original code only} "
                            r"& \multicolumn{2}{c}{Inserted code only} \\" "\n"
                            r"Config & all bytes & common & all bytes & common & all bytes & common",
                            "@{}lcccccc@{}", rows))
        for cfg, fg in mech["feature_groups"].items():
            for g, (mean, _std) in fg.items():
                if g != "all":
                    word = {"G1": "frequency", "G2": "stack", "G3": "operands", "G4": "context",
                            "G5": "probes"}[g]
                    m("t2_opcode", f"mechanism drop {word}", cfg, mean)
        po = mech["per_operation"]
        if "permute" in po and "full" in po:
            rows = []
            ops = sorted(set(po["permute"]) | set(po["full"]),
                         key=lambda o: (-(po["full"].get(o, 0) - po["permute"].get(o, 0)), o))
            for o in ops:
                a, b = po["permute"].get(o), po["full"].get(o)
                rows.append(f"\\op{{{o.replace('_', r'\_')}}} & {_fmt(a, digits=2)} & {_fmt(b, digits=2)} \\\\")
            paths.append(_table(out_dir / "tab_t2_mechanism_ops.tex", r"Operation & \cfg{P} & \cfg{full}",
                                "@{}lcc@{}", rows))
        summary["t2_mechanism"] = mech

    nat = native_pilot(results_dir)
    if nat:
        rows = []
        for cfg in [c for c in ("plain", "permute", "full", "full_extended") if c in nat]:
            e = nat[cfg]
            merged = f"{e['dup_merged_total']}/{e['dup_total']}" if e["dup_total"] else "--"
            rows.append(f"{short(cfg)} & {e['vm_steps_max']:,} & {e['native_blocks_per_step']:.0f} & "
                        f"{e['segmentation_exact']:.2f} & {e['l0_opcode_acc_min']:.2f} & {e['l0_ip_acc_min']:.2f} & "
                        f"{e['l1_operand_acc_min']:.2f} & {e['handler_homogeneity_min']:.2f} & "
                        f"{e['handler_completeness_min']:.2f} & {merged} \\\\".replace(",", r"\,"))
            for k in ("segmentation_exact", "l0_opcode_acc_min", "l0_ip_acc_min", "l1_operand_acc_min",
                      "handler_homogeneity_min", "handler_completeness_min", "native_blocks_per_step"):
                m("native", k.replace("_", " "), cfg, e[k], "{:.0f}" if k == "native_blocks_per_step" else "{:.2f}")
            m("native", "dup total", cfg, e["dup_total"], "{:d}")
            m("native", "dup merged total", cfg, e["dup_merged_total"], "{:d}")
        paths.append(_table(out_dir / "tab_native_pilot.tex",
                            r"Config & Max steps & Blocks/step & Seg.\ exact & Opcode & ip & Operands & "
                            r"Hom. & Compl. & Dup.\ merged", "@{}lrrccccccc@{}", rows))
        summary["native_pilot"] = nat

    # defender-oriented experiments E1-E5 (ADR-035)
    d_paths, d_macros, d_summary = defender.write(results_dir, runs, cap, out_dir)
    paths += d_paths
    macros += d_macros
    summary.update(d_summary)

    # uncertainty over programs and builds (E10) and reference analysts (E11)
    r_paths, r_macros, r_summary = robustness.write(results_dir, runs, cap, out_dir)
    paths += r_paths
    macros += r_macros
    summary.update(r_summary)

    return paths, macros, summary
