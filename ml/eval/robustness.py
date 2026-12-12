"""Tables and macros for E10 (uncertainty over programs and builds) and E11 (reference analysts),
docs/11_defender_oriented_experiments.md.

E10 has two parts. (a) *Program level, every configuration*: from the per-program headline values
stored with every main-study run (mean over seeds), the mean over test programs, its exact
bootstrap interval over programs (all n^n ordered resamples of the n programs), the range of the
leave-one-program-out means, and paired contrasts between configurations (the difference per
program, resampled the same way). T3 programs without dummy code under a configuration have an
undefined F1 and are left out (a program counts as having dummy code when any T3 run of the
configuration scores it above zero; fib_rec receives no dummy code without stack noise or bogus
loops). (b) *Programs and builds, anchor configurations*: the hierarchical bootstrap of
``ml/analysis/uncertainty.py`` (``uncertainty_L3.json``).

E11 reads ``reference_analysts.json``; the Transformer columns of R1 and R4 come from the capability
runs (ADR-032 addendum) passed in as ``cap``.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from ml.eval.defender import _load, _Macros, _table, pm, sg, short
from ml.eval.metrics import mean_std

# (task, model) pairs of the program-level table; one headline model per task (appendix)
E10_MODELS = (("t2_opcode", "random_forest"), ("t3_dummy", "random_forest"),
              ("t1_trace2ir", "pipeline_t2t3"), ("gnn_cfg", "graphsage_trace"))
TASK_LABEL = {"t2_opcode": "T2", "t3_dummy": "T3", "t1_trace2ir": "T1", "gnn_cfg": "GNN"}
# paired contrasts (task, model, a, b): a - b, the pass comparisons the results chapter relies on
E10_CONTRASTS = (
    ("t2_opcode", "random_forest", "full", "permute"),
    ("t2_opcode", "random_forest", "opaque+permute", "permute"),
    ("t2_opcode", "random_forest", "full_extended", "full"),
    ("t2_opcode", "random_forest", "full@chain", "full"),
    ("t3_dummy", "random_forest", "junk+opaque", "junk"),
    ("t3_dummy", "random_forest", "junk+opaque+flatten+encode", "junk+opaque+flatten"),
    ("t3_dummy", "random_forest", "full_extended", "full"),
    ("t3_dummy", "random_forest", "full@chain", "full"),
    ("t1_trace2ir", "pipeline_t2t3", "junk+opaque+flatten+encode", "junk+opaque+flatten"),
    ("t1_trace2ir", "pipeline_t2t3", "full@chain", "full"),
    ("gnn_cfg", "graphsage_trace", "full@chain", "full"),
)
# hierarchical contrasts of uncertainty_L3.json -> (task, model) of the main study
E10_ANCHOR_TASK = {"t2": "t2_opcode", "t3": "t3_dummy"}
EQ = 0.005          # per-program differences below this count as equal


def per_program(runs: list[dict]) -> dict[tuple, dict]:
    """``(task, model, config) -> {pooled: (mean, std), programs: {p: mean over seeds}}``."""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["task"], r["model"], r["config"]), []).append(r)
    out = {}
    for k, rs in groups.items():
        progs = sorted({p for r in rs for p in (r.get("per_program") or {})})
        out[k] = {"pooled": mean_std([r["headline"] for r in rs]),
                  "programs": {p: mean_std([r["per_program"][p] for r in rs if p in (r.get("per_program") or {})])[0]
                               for p in progs},
                  "any_positive": {p: any((r.get("per_program") or {}).get(p, 0) > 0 for r in rs) for p in progs}}
    return out


def t3_defined(pp: dict[tuple, dict], config: str) -> set[str]:
    """Programs with dummy code under ``config``: scored above zero by any T3 model."""
    ok: set[str] = set()
    for (task, _, c), v in pp.items():
        if task == "t3_dummy" and c == config:
            ok |= {p for p, pos in v["any_positive"].items() if pos}
    return ok


def exact_boot(vals: list[float]) -> tuple[float, float]:
    """2.5/97.5 percentiles of the mean over all n^n ordered resamples of the n values."""
    v = np.asarray(vals, dtype=float)
    means = [v[list(ix)].mean() for ix in itertools.product(range(len(v)), repeat=len(v))]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def program_stats(vals: dict[str, float]) -> dict:
    v = list(vals.values())
    lopo = [float(np.mean([x for q, x in vals.items() if q != p])) for p in vals] if len(v) > 1 else v
    return {"n": len(v), "mean": float(np.mean(v)), "interval": exact_boot(v), "lopo": (min(lopo), max(lopo)),
            "min": min(v), "max": max(v)}


def _iv(x, d=3, signed=False) -> str:
    fmt = (lambda y: sg(y, d)) if signed else (lambda y: f"{y:.{d}f}")
    return f"[{fmt(x[0])}, {fmt(x[1])}]"


def e10(results_dir: Path, runs: list[dict], m: _Macros, out_dir: Path) -> tuple[list[Path], dict]:
    pp = per_program(runs)
    summary: dict = {"programs": {}, "contrasts": {}}
    rows = []
    n_zero = n_all = 0
    for task, model in E10_MODELS:
        for (t, mo, c), v in sorted(pp.items()):
            if (t, mo) != (task, model) or not v["programs"]:
                continue
            vals = dict(v["programs"])
            if task == "t3_dummy":
                ok = t3_defined(pp, c)
                vals = {p: x for p, x in vals.items() if p in ok}
            if not vals:
                continue
            s = program_stats(vals)
            summary["programs"][f"{task}/{model}/{c}"] = s
            n_all += 1
            n_zero += s["interval"][0] <= 0 <= s["interval"][1]
            rows.append(f"{TASK_LABEL[task]} & \\cfg{{{short(c)}}} & {pm(v['pooled'])} & {s['mean']:.3f} & "
                        f"{_iv(s['interval'])} & {_iv(s['lopo'])} & {s['n']} \\\\")
            base = ("unc prog", task, model, c)
            m((*base, "lo"), s["interval"][0], 2)
            m((*base, "hi"), s["interval"][1], 2)
    paths = []
    if rows:
        p = out_dir / "tab_e10_programs.tex"
        head = (r"Task & Config & Pooled (seeds) & Mean of programs & 95\,\% interval (programs) & "
                r"Leave one out & $n$")
        p.write_text("\n".join([r"\begin{longtable}{@{}llccccc@{}}",
                                r"\caption[Uncertainty over test programs]{Uncertainty over the test programs (E10): "
                                r"the pooled headline (mean $\pm$ std over seeds), the mean of the per-program "
                                r"values, its exact bootstrap interval over programs, the range of the "
                                r"leave-one-program-out means, and the number of programs. One headline model "
                                r"per task: random forest (T2, T3), T2+T3 pipeline (T1, all windows), GraphSAGE "
                                r"on the trace CFG (GNN).}\label{tab:app:e10}\\",
                                r"\toprule", head + r" \\", r"\midrule", r"\endfirsthead",
                                r"\toprule", head + r" \\", r"\midrule", r"\endhead",
                                *rows, r"\bottomrule", r"\end{longtable}"]) + "\n", encoding="utf-8")
        paths.append(p)
    m(("unc prog rows",), n_all, fmt="int")
    # paired contrasts, program level (+ hierarchical where the anchors have it)
    unc = _load(results_dir, "uncertainty_L3.json")
    hier = {}
    if unc:
        for tk, r in unc["tasks"].items():
            for k, x in r["contrasts"].items():
                a, b = k.split("-", 1)
                hier[(E10_ANCHOR_TASK[tk], "random_forest", a, b)] = x
    crow = []
    n_c = n_c_zero = 0
    order = [t for t, _ in E10_MODELS]
    keys = sorted(list(E10_CONTRASTS) + [k for k in hier if k not in E10_CONTRASTS],
                  key=lambda k: order.index(k[0]))
    for task, model, a, b in keys:
        va, vb = pp.get((task, model, a)), pp.get((task, model, b))
        if not va or not vb:
            continue
        progs = sorted(set(va["programs"]) & set(vb["programs"]))
        if task == "t3_dummy":
            progs = [p for p in progs if p in t3_defined(pp, a) and p in t3_defined(pp, b)]
        d = {p: va["programs"][p] - vb["programs"][p] for p in progs}
        delta = va["pooled"][0] - vb["pooled"][0]
        s = program_stats(d)
        same = sum(np.sign(x) == np.sign(delta) and abs(x) >= EQ for x in d.values())
        up = sum(x >= EQ for x in d.values())
        down = sum(x <= -EQ for x in d.values())
        h = hier.get((task, model, a, b))
        summary["contrasts"][f"{task}/{model}/{a}-{b}"] = {**s, "pooled_delta": delta, "same_sign": int(same),
                                                           "up": int(up), "down": int(down),
                                                           "hierarchical": h["hierarchical"] if h else None}
        n_c += 1
        n_c_zero += s["interval"][0] <= 0 <= s["interval"][1]
        base = ("unc contrast", task, a, "vs", b)
        m(base, delta, 2, fmt="signed")
        m((*base, "mean"), s["mean"], 3, fmt="signed")
        m((*base, "lo"), s["interval"][0], 3, fmt="signed")
        m((*base, "hi"), s["interval"][1], 3, fmt="signed")
        m((*base, "same"), same, fmt="int")
        m((*base, "up"), up, fmt="int")
        m((*base, "down"), down, fmt="int")
        m((*base, "n"), len(d), fmt="int")
        if h:
            m((*base, "hier lo"), h["hierarchical"][0], 2, fmt="signed")
            m((*base, "hier hi"), h["hierarchical"][1], 2, fmt="signed")
        crow.append(f"{TASK_LABEL[task]} & \\cfg{{{short(a)}}} $-$ \\cfg{{{short(b)}}} & {sg(delta)} & "
                    f"{sg(s['mean'])} {_iv(s['interval'], signed=True)} & {up}/{down}/{len(d) - up - down} & "
                    + (_iv(h["hierarchical"], signed=True) if h else "--") + r" \\")
    if crow:
        paths.append(_table(out_dir / "tab_e10_contrasts.tex",
                            r"Task & Contrast & Pooled $\Delta$ & Mean over programs [95\,\% interval] & Up/down/equal & "
                            r"95\,\% interval (programs, builds)", "@{}llcccc@{}", crow))
    m(("unc contrasts",), n_c, fmt="int")
    m(("unc contrasts zero",), n_c_zero, fmt="int")
    m(("unc prog rows zero",), n_zero, fmt="int")
    # anchors: hierarchical bootstrap over programs and builds
    if unc:
        arow = []
        widths = {"hierarchical": [], "builds_only": []}
        for tk, r in unc["tasks"].items():
            for c, x in r["configs"].items():
                base = ("unc anchor", tk, c)
                m((*base, "point"), x["point"], 3)
                for mode in ("hierarchical", "builds_only"):
                    m((*base, mode, "lo"), x[mode][0], 3)
                    m((*base, mode, "hi"), x[mode][1], 3)
                    widths[mode].append(x[mode][1] - x[mode][0])
                m((*base, "lopo lo"), x["lopo_range"][0], 3)
                m((*base, "lopo hi"), x["lopo_range"][1], 3)
                pv = x["per_program"].values()
                m((*base, "prog min"), min(pv), 3)
                m((*base, "prog max"), max(pv), 3)
                arow.append(f"{tk.upper()} & \\cfg{{{short(c)}}} & {x['point']:.3f} & {_iv(x['hierarchical'])} & "
                            f"{_iv(x['builds_only'])} & {_iv(x['lopo_range'])} & {min(pv):.3f}--{max(pv):.3f} \\\\")
        m(("unc anchor resamples",), unc["bootstrap_resamples"], fmt="int")
        m(("unc anchor width hier max",), max(widths["hierarchical"]), 2)
        m(("unc anchor width builds max",), max(widths["builds_only"]), 2)
        paths.append(_table(out_dir / "tab_e10_anchors.tex",
                            r"Task & Config & Pooled & Programs, builds & Builds only & Leave one out & Per program",
                            "@{}llccccc@{}", arow))
        summary["anchors"] = unc["tasks"]
    return paths, summary


# ------------------------------------------------------------------ E11 reference analysts

E11_KEYS = ("t2/permute", "t2/full", "t2/full_extended", "t3/junk", "t3/full", "t3/full_extended")


def _cap_tf(cap: dict, level: str, task: str, config: str):
    t = {"t2": "t2_opcode", "t3": "t3_dummy"}[task]
    v = cap.get((level, t, "transformer", config)) if cap else None
    return (v["mean"], v["std"]) if v else None


def e11(results_dir: Path, cap: dict, m: _Macros, out_dir: Path) -> list[Path]:
    ra = _load(results_dir, "reference_analysts.json")
    if not ra:
        return []
    A = ra["analysts"]
    rows = []
    for key in E11_KEYS:
        task, c = key.split("/")
        r1, r2, r3, r4 = (A[a][key] for a in ("R1", "R2", "R3", "R4"))
        base = ("ref", task, c)
        m((*base, "rone"), r1["score"][0], 3)
        m((*base, "rfour"), r4["score"][0], 3)
        m((*base, "rthree"), r3["score"][0], 3)
        m((*base, "rthree std"), r3["score"][1], 3)
        m((*base, "rthree cov"), r3["coverage"][0], fmt="pct")
        m((*base, "rthree adj"), r3["score_full_coverage"][0], 3)
        if task == "t2":
            m((*base, "rtwo ami"), r2["pooled"]["ami"][0], 3)
            m((*base, "rtwo hung"), r2["pooled"]["hungarian_macro_f1"][0], 3)
            m((*base, "rtwo k"), r2["pooled"]["k"], fmt="int")
            m((*base, "rtwo single ami"), r2["single_build"]["ami"][0], 3)
            r2c = (f"AMI {r2['pooled']['ami'][0]:.2f}; naming $\\le$ {r2['pooled']['hungarian_macro_f1'][0]:.2f}")
        else:
            m((*base, "rtwo rule"), r2["dataflow_rule_f1"], 3)
            m((*base, "rtwo iso auc"), r2["isolation_forest"]["roc_auc"][0], 3)
            m((*base, "rtwo iso f"), r2["isolation_forest"]["f1"][0], 3)
            m((*base, "rone auc"), r1["roc_auc"][0], 3)
            m((*base, "rfour auc"), r4["roc_auc"][0], 3)
            r2c = (f"rule {r2['dataflow_rule_f1']:.2f}; IF AUC {r2['isolation_forest']['roc_auc'][0]:.2f}")
        tf1, tf4 = _cap_tf(cap, "L3", task, c), _cap_tf(cap, "L0", task, c)
        if tf1:
            m((*base, "rone tf"), tf1[0], 3)
        if tf4:
            m((*base, "rfour tf"), tf4[0], 3)
        cell = lambda rf, tf: f"{rf:.2f}" + (f" / {tf[0]:.2f}" if tf else "")
        rows.append(f"{task.upper()} & \\cfg{{{short(c)}}} & {cell(r1['score'][0], tf1)} & {r2c} & "
                    f"{r3['score'][0]:.2f} $\\pm$ {r3['score'][1]:.2f} ({r3['coverage'][0] * 100:.0f}\\,\\%; "
                    f"{r3['score_full_coverage'][0]:.2f}) & {cell(r4['score'][0], tf4)} \\\\")
    sc = ra["scarce"]
    m(("ref scarce programs",), sc["programs"], fmt="int")
    m(("ref scarce inputs",), sc["inputs"], fmt="int")
    m(("ref scarce trace",), sc["trace_fraction"], fmt="pct")
    m(("ref draws",), len(ra["draws"]), fmt="int")
    return [_table(out_dir / "tab_e11_reference.tex",
                   r"Task & Config & R1 strongest & R2 no labels & R3 scarce data (coverage; adjusted) & R4 L0",
                   "@{}llcccc@{}", rows)]


def write(results_dir: Path | str, runs: list[dict], cap: dict, out_dir: Path) -> tuple[list[Path], list[str], dict]:
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    m = _Macros()
    paths, summary = e10(results_dir, runs, m, out_dir)
    paths += e11(results_dir, cap, m, out_dir)
    return paths, m.lines, {"e10": summary}
