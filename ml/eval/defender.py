"""Tables and LaTeX macros for the defender-oriented experiments E1-E8 (ADR-035, ADR-038,
docs/11_defender_oriented_experiments.md). Reads only the result JSONs in
``<results-dir>/analysis/`` (plus the capability and main-study runs passed in for the reference
columns); nothing is trained or recomputed here.

    E1  template_holdout_{L0,L3}.json, template_holdout_neural.json
    E1b novel_family_{L0,L3}.json, novel_family_h4.json
    E2  cross_build.json
    E3  attack_chain_{L0,L2,L3}.json, attack_chain_L3_w128.json
    E4  heuristics.json
    E5  interactions.json
    E6  native_stack_e6_full.json, native_stack_e6_e2e.json
    E7  dose_{L0,L3}.json, dose_neural.json
    E8  weak_attacker_{L0,L3}.json

Macro names are ``\\Res`` + title-cased words; digits are spelled out (``L3`` -> ``LThree``)
because TeX control words cannot contain digits.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ml.eval.metrics import mean_std

_DIGIT = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
          "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
_PASS = {"junk": "J", "opaque": "O", "flatten": "F", "encode": "E", "permute": "P",
         "shuffle": "L", "subst": "S", "noise": "N", "transpose": "T", "bogus": "B"}
# Template names in fold order (ml/analysis/template_holdout.py TEMPLATE_OPS; minivm/compiler/obfuscate).
TEMPLATES = {"opaque": ["sq_minus_x_even", "sq_mod4_ne2", "sq_plus_x_plus1_odd"],
             "encode": ["split_add", "affine"],
             "bogus": ["counter_sum", "counter_product", "conditional_step"]}
LEVEL_WORD = {"L0": "LZero", "L1": "LOne", "L2": "LTwo", "L3": "LThree"}


def name(*parts) -> str:
    """``\\Res`` + words of ``parts``: '+' -> Plus, '@' and '_' split words, digits spelled out."""
    out = []
    for part in parts:
        s = str(part).replace("+", " plus ").replace("@", " ").replace("_", " ").replace("-", " ")
        s = "".join(f" {_DIGIT[ch]} " if ch.isdigit() else ch for ch in s)
        for w in s.split():
            w = "".join(ch for ch in w if ch.isalpha())
            if w:
                out.append(w[0].upper() + w[1:])
    return "\\Res" + "".join(out)


def short(config: str) -> str:
    base, _, variant = config.partition("@")
    s = base if base in ("plain", "full", "full_extended") else "+".join(_PASS.get(p, p) for p in base.split("+"))
    return (f"{s}@{variant}" if variant else s).replace("_", r"\_")


def _nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def f(v, d=2) -> str:
    return "--" if _nan(v) else f"{v:.{d}f}"


def pm(ms, d=3) -> str:
    if ms is None or _nan(ms[0]):
        return "--"
    return f"{ms[0]:.{d}f} $\\pm$ {ms[1]:.{d}f}"


def sg(v, d=3) -> str:
    """Signed number for tables and text: '+0.051', '$-$0.051', '0.000'."""
    if _nan(v):
        return "--"
    r = round(v, d)
    if r == 0:
        return f"{0:.{d}f}"
    return f"+{r:.{d}f}" if r > 0 else f"$-${-r:.{d}f}"


def tt(s: str) -> str:
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def _table(path: Path, header: str, cols: str, rows: list[str]) -> Path:
    path.write_text("\n".join([rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header + r" \\",
                               r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n",
                    encoding="utf-8")
    return path


class _Macros:
    def __init__(self):
        self.lines: list[str] = []
        self.seen: set[str] = set()

    def __call__(self, parts, value, d=2, fmt=None):
        if _nan(value):
            return
        n = name(*parts)
        if n in self.seen:
            raise ValueError(f"duplicate macro {n}")
        self.seen.add(n)
        if fmt == "int":
            text = f"{int(value):,}".replace(",", r"\,")
        elif fmt == "signed":
            text = sg(value, d)
        elif fmt == "pct":
            text = f"{100 * value:.0f}"
        elif fmt == "str":
            text = str(value)
        else:
            text = f"{value:.{d}f}"
            if float(text) == 0:
                text = f"{0:.{d}f}"          # no '-0.00'
        self.lines.append(f"\\newcommand{{{n}}}{{{text}}}")


def _load(results_dir: Path, fname: str):
    p = results_dir / "analysis" / fname
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _range(m: _Macros, parts, values, d=2, fmt=None):
    vals = [v for v in values if not _nan(v)]
    if vals:
        m((*parts, "min"), min(vals), d, fmt)
        m((*parts, "max"), max(vals), d, fmt)


# ------------------------------------------------------------------ E1 template hold-out

def e1(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    rf = {lv: _load(results_dir, f"template_holdout_{lv}.json") for lv in ("L0", "L3")}
    nn = _load(results_dir, "template_holdout_neural.json")
    if not all(rf.values()) or not nn:
        return []
    groups = [("t2", "opaque+permute", "opaque"), ("t2", "encode+permute", "encode"),
              ("t3", "junk+opaque", "opaque"), ("t3", "junk+bogus", "bogus")]
    rows = []
    for task, cfg, pss in groups:
        if task == "t2" and cfg == "opaque+permute":
            rows.append(r"\multicolumn{8}{@{}l}{\emph{T2: macro-F1 over all operations}} \\")
        if task == "t3" and cfg == "junk+opaque":
            rows.append(r"\midrule")
            rows.append(r"\multicolumn{8}{@{}l}{\emph{T3: recall on the sites of the held-out pass}} \\")
        folds = sorted(rf["L0"][task][cfg]["folds"], key=int)
        for k in folds:
            cells = []
            for lv in ("L0", "L3"):
                fo = rf[lv][task][cfg]["folds"][k]
                no = nn[lv][task][cfg]["folds"][k]
                key = "score" if task == "t2" else "recall_heldout_pass"
                seen, unseen = fo["seen"][key][0], fo["unseen"][key][0]
                tf_gap = no["gap"][0] if task == "t2" else no["recall_gap"][0]
                cells += [f(seen), f(unseen), sg(tf_gap, 2)]
                base = ("holdout", task, cfg, "fold", k, lv)
                m((*base, "rf seen"), seen)
                m((*base, "rf unseen"), unseen)
                m((*base, "rf gap"), fo["gap"][0], 3, "signed")
                if "gap_matched" in fo:
                    m((*base, "rf gap matched"), fo["gap_matched"][0], 3, "signed")
                m((*base, "tf seen"), no["seen"]["score"][0])
                m((*base, "tf unseen"), no["unseen"]["score"][0])
                m((*base, "tf gap"), no["gap"][0], 3, "signed")
                if task == "t2":
                    m((*base, "rf template ops seen"), fo["seen"]["template_ops_f1"][0])
                    m((*base, "rf template ops unseen"), fo["unseen"]["template_ops_f1"][0])
                    for op in ("VM_TNE", "VM_TGT"):
                        for arm in ("seen", "unseen"):
                            v = (fo[arm].get("per_op") or {}).get(op)
                            m((*base, "rf", op.split("_")[1].lower(), arm), v)
                else:
                    m((*base, "tf recall seen"), no["seen"]["recall_heldout_pass"][0])
                    m((*base, "tf recall unseen"), no["unseen"]["recall_heldout_pass"][0])
                    m((*base, "rf score seen"), fo["seen"]["score"][0], 3)
                    m((*base, "rf score unseen"), fo["unseen"]["score"][0], 3)
                    for arm in ("seen", "unseen"):
                        m((*base, "rf auc", arm), fo[arm]["auc_heldout_vs_negative"][0], 3)
                        m((*base, "rf spec", arm), fo[arm]["specificity"][0])
                        m((*base, "rf recall val", arm), fo[arm].get("recall_heldout_val_programs", [None])[0], 3)
            rows.append(f"{short(cfg)} & {k}~{tt(TEMPLATES[pss][int(k)])} & " + " & ".join(cells) + r" \\")
    # summaries quoted in the text
    for task, cfg, _ in groups:
        for lv in ("L0", "L3"):
            folds = rf[lv][task][cfg]["folds"].values()
            nfolds = nn[lv][task][cfg]["folds"].values()
            _range(m, ("holdout", task, cfg, lv, "rf gap"), [fo["gap"][0] for fo in folds], 2)
            _range(m, ("holdout", task, cfg, lv, "tf gap"), [no["gap"][0] for no in nfolds], 2)
            if task == "t3":
                _range(m, ("holdout", task, cfg, lv, "rf recall unseen"),
                       [fo["unseen"]["recall_heldout_pass"][0] for fo in folds], 3)
                m(("holdout", task, cfg, lv, "rf auc shift max"),
                  max(abs(fo["seen"]["auc_heldout_vs_negative"][0] - fo["unseen"]["auc_heldout_vs_negative"][0])
                      for fo in folds), 3)
                _range(m, ("holdout", task, cfg, lv, "rf spec unseen"),
                       [fo["unseen"]["specificity"][0] for fo in folds], 2)
    return [_table(out_dir / "tab_e1_holdout.tex",
                   r"& & \multicolumn{3}{c}{L0} & \multicolumn{3}{c}{L3} \\"
                   r"\cmidrule(lr){3-5}\cmidrule(l){6-8}" "\n"
                   r"Config & Held-out template & RF seen & RF unseen & TF gap & RF seen & RF unseen & TF gap",
                   "@{}llcccccc@{}", rows)]


def e1b(results_dir: Path, cap: dict, m: _Macros, out_dir: Path) -> list[Path]:
    nf = {lv: _load(results_dir, f"novel_family_{lv}.json") for lv in ("L0", "L3")}
    h4 = _load(results_dir, "novel_family_h4.json")
    if not all(nf.values()):
        return []
    arms = ("unseen", "seen_mix", "reference")
    measures = [("T2 macro-F1", "t2", "score", 2), ("T2 F1 of the guard's operations", "t2", "template_ops_f1", 2),
                ("T3 recall on the opaque sites", "t3", "recall_heldout_pass", 3),
                ("T3 ROC-AUC, opaque vs.\\ original", "t3", "auc_heldout_vs_negative", 3)]
    rows = []
    for label, task, key, d in measures:
        for lv in ("L0", "L3"):
            vals = [nf[lv][task][a][key][0] for a in arms]
            rows.append(f"{label if lv == 'L0' else ''} & {lv} & " + " & ".join(f(v, d) for v in vals) + r" \\")
            for a, v in zip(arms, vals):
                m(("novel", task, key.replace("heldout", "").replace("vs negative", ""), lv, a), v, d)
    for lv in ("L0", "L3"):
        t2, t3 = nf[lv]["t2"], nf[lv]["t3"]
        for a in arms:
            m(("novel t2 other ops", lv, a), t2[a]["other_ops_f1"][0])
            m(("novel t3 f1", lv, a), t3[a]["score"][0], 3)
            m(("novel t3 spec", lv, a), t3[a]["specificity"][0], 2)
        m(("novel t2 gap reference", lv), t2["gap_reference"][0], 3, "signed")
        m(("novel t2 gap mix", lv), t2["gap_seen_mix"][0], 3, "signed")
        m(("novel t3 recall gap mix", lv), t3["recall_gap_seen_mix"][0], 3, "signed")
        m(("novel t3 gap mix", lv), t3["gap_seen_mix"][0], 3, "signed")
        _range(m, ("novel t3 recall unseen programs", lv),
               [v[0] for v in t3["unseen"]["recall_heldout_by_program"].values()], 2)
        _range(m, ("novel t3 recall unseen val programs", lv),
               [v[0] for v in t3["unseen"]["recall_heldout_val_by_program"].values()], 2)
        for op in ("VM_TLT", "VM_TGT", "VM_TNE"):
            m(("novel t2 reference", lv, op.split("_")[1].lower()), (t2["reference"].get("per_op") or {}).get(op))
    m(("novel t3 prevalence",), nf["L3"]["t3"]["unseen"]["prevalence"])
    m(("novel t3 all positive",), nf["L3"]["t3"]["unseen"]["all_positive_f1"])
    cov = nf["L3"]["coverage"]["junk+opaque@only3"]
    m(("novel programs without family",), sum(v == 0 for s in cov.values() for v in s.values()), fmt="int")
    _range(m, ("novel predicates per test build",), list(cov["test"].values()), fmt="int")
    if cap:
        for lv, w in (("L0", "Zero"), ("L3", "Three")):
            v = cap.get((lv, "t2_opcode", "random_forest", "permute"))
            if v:
                m(("novel permute reference", lv), v["mean"])
    if h4:
        h = h4["h4"]
        b = h["L0:varying"]["junk+opaque@only3"]["branch"]
        m(("novel hfour branches",), b["tp"], fmt="int")
        m(("novel hfour fp",), b["fp"], fmt="int")
        m(("novel hfour precision",), b["precision"], 3)
        m(("novel hfour recall",), b["recall"], 3)
        m(("novel hfour default recall plain",), h["L0:varying"]["junk+opaque"]["branch"]["recall"], 2)
        for cfg, tag in (("junk+opaque@only3", "new"), ("junk+opaque", "default")):
            s = h["L2:pops"][cfg]["opaque_sites"]
            m(("novel hfour sites recall", tag), s["recall"], 3)
            m(("novel hfour sites precision", tag), s["precision"], 3)
    return [_table(out_dir / "tab_e1b_novel.tex", r"Measure & Level & Unseen & Seen (mix) & Reference",
                   "@{}llccc@{}", rows)]


# ------------------------------------------------------------------ E2 cross-build alignment

def e2(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    d = _load(results_dir, "cross_build.json")
    if not d:
        return []
    res = d["results"]
    rows = []
    for cfg in ("junk", "full", "full_extended"):
        for lv in ("L1", "L2", "L3"):
            e = res[lv][cfg]["labels"]["is_dummy"]
            u2, u5 = e["2"]["unsupervised"], e["5"]["unsupervised"]
            od = e["5"].get("unsupervised_oracle_deflat")
            vals = [e["rf_base"][0], e["2"]["rf_with_alignment"][0], e["5"]["rf_with_alignment"][0],
                    u2["f1"], u5["f1"], u5["roc_auc"], od["f1"] if od else None]
            rows.append(f"{short(cfg) if lv == 'L1' else ''} & {lv} & " + " & ".join(f(v) for v in vals) + r" \\")
            base = ("cross", cfg, lv)
            for k, v in zip(("rf base", "rf align k2", "rf align k5", "unsup k2", "unsup k5", "auc k5",
                             "deflat k5"), vals):
                m((*base, k), v)
            m((*base, "unsup precision k5"), u5["precision"])
            if od:
                m((*base, "deflat auc k5"), od["roc_auc"])
            noise = res[lv][cfg]["labels"]["is_noise"]
            m((*base, "noise auc k5"), noise["5"]["unsupervised"]["roc_auc"])
        if cfg != "full_extended":
            rows.append(r"\midrule")
        e = res["L1"][cfg]["labels"]["is_dummy"]
        m(("cross", cfg, "prevalence"), e["prevalence"], 3)
        m(("cross", cfg, "all positive"), e["all_positive_f1"], 3)
        if cfg != "junk":
            n = res["L1"][cfg]["labels"]["is_noise"]
            m(("cross", cfg, "noise prevalence"), n["prevalence"], 3)
            m(("cross", cfg, "noise all positive"), n["all_positive_f1"], 3)
    # per-program mean match at k = 5 (share of the other builds that reproduce a site)
    for group, cfgs in (("junk", ("junk",)), ("obf", ("full", "full_extended"))):
        for cls in ("original", "dummy", "other_inserted"):
            vals = [p["mean_match"][cls] for lv in ("L1", "L2", "L3") for c in cfgs
                    for p in res[lv][c]["per_program"].values() if p["n"][cls] > 0]
            _range(m, ("cross match", group, cls), vals, fmt="pct")
    for cfg in ("full", "full_extended"):
        _range(m, ("cross", cfg, "noise auc"),
               [res[lv][cfg]["labels"]["is_noise"]["5"]["unsupervised"]["roc_auc"] for lv in ("L1", "L2", "L3")])
    _range(m, ("cross obf unsup f",), [res[lv][c]["labels"]["is_dummy"][k]["unsupervised"]["f1"]
                                        for lv in ("L1", "L2", "L3") for c in ("full", "full_extended")
                                        for k in ("2", "5")])
    _range(m, ("cross obf deflat",), [res[lv][c]["labels"]["is_dummy"]["5"]["unsupervised_oracle_deflat"]["f1"]
                                       for lv in ("L1", "L2", "L3") for c in ("full", "full_extended")])
    _range(m, ("cross obf deflat auc",), [res[lv][c]["labels"]["is_dummy"]["5"]["unsupervised_oracle_deflat"]["roc_auc"]
                                           for lv in ("L1", "L2", "L3") for c in ("full", "full_extended")])
    _range(m, ("cross obf rf delta",), [res[lv][c]["labels"]["is_dummy"][k]["rf_with_alignment"][0]
                                         - res[lv][c]["labels"]["is_dummy"]["rf_base"][0]
                                         for lv in ("L1", "L2", "L3") for c in ("full", "full_extended")
                                         for k in ("2", "5")], 2, "signed")
    return [_table(out_dir / "tab_e2_crossbuild.tex",
                   r"& & \multicolumn{3}{c}{Random forest} & \multicolumn{3}{c}{Alignment alone} & Oracle \\"
                   r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
                   r"Config & Level & $k{=}1$ & $k{=}2$ & $k{=}5$ & F1 $k{=}2$ & F1 $k{=}5$ & AUC $k{=}5$ & F1 $k{=}5$",
                   "@{}llccccccc@{}", rows)]


# ------------------------------------------------------------------ E3 attack chain

STAGES = ("removal", "naming", "collapse", "operands")


def e3(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    ch = {lv: _load(results_dir, f"attack_chain_{lv}.json") for lv in ("L0", "L2", "L3")}
    if not all(ch.values()):
        return []
    rows = []
    for lv in ("L0", "L2", "L3"):
        d = ch[lv]
        allpred = next(c for c in d["cells"] if all(c[s] in ("pred", "none", "template") for s in STAGES))
        oracle_rc = next(c for c in d["cells"] if c["removal"] == "oracle" and c["collapse"] == "oracle"
                         and c["naming"] == "pred" and c["operands"] == "template")
        for cfg in d["configs"]:
            at = d["attribution"][cfg]["edit"]
            no_span = all(at[x]["collapse"][0] == 0 for x in ("shapley", "knock_in", "knock_out"))
            sc = allpred["scores"][cfg]
            cells = [f(sc["edit"][0], 3)] + ["--" if s == "collapse" and no_span else f(at["shapley"][s][0], 3)
                                             for s in STAGES]
            rows.append(f"{lv if cfg == d['configs'][0] else ''} & {short(cfg)} & " + " & ".join(cells) + r" \\")
            base = ("chain", lv, cfg)
            m((*base, "all predicted"), sc["edit"][0], 3)
            m((*base, "all predicted mnemonic"), sc["mnemonic"][0], 3)
            m((*base, "oracle removal collapse"), oracle_rc["scores"][cfg]["edit"][0], 3)
            m((*base, "oracle removal collapse mnemonic"), oracle_rc["scores"][cfg]["mnemonic"][0], 3)
            for s in STAGES:
                if s == "collapse" and no_span:
                    continue
                for kind in ("shapley", "knock_in", "knock_out"):
                    m((*base, kind, s), at[kind][s][0], 3)
            m((*base, "windows"), d["n_windows_nonempty"][cfg], fmt="int")
        if lv != "L3":
            rows.append(r"\midrule")
        allo = next(c for c in d["cells"] if all(c[s] == "oracle" for s in STAGES))
        m(("chain", lv, "all oracle min"), min(v["edit"][0] for v in allo["scores"].values()), 3)
    obf = ("full", "full_extended")
    for lv in ("L0", "L2", "L3"):
        _range(m, ("chain", lv, "removal share"), [ch[lv]["attribution"][c]["edit"]["shapley"]["removal"][0] for c in obf], 2)
        _range(m, ("chain", lv, "collapse share"), [ch[lv]["attribution"][c]["edit"]["shapley"]["collapse"][0] for c in obf], 2)
        _range(m, ("chain", lv, "naming share"), [ch[lv]["attribution"][c]["edit"]["shapley"]["naming"][0] for c in obf], 2)
        for c in obf:
            re = ch[lv]["removal_errors"][c]
            m(("chain", lv, c, "signal removed"), re["signal_removed"][0], fmt="pct")
            m(("chain", lv, c, "noise kept per signal"), re["noise_kept_per_signal"][0], 2)
            m(("chain", lv, c, "noise kept rate pct"), 100 * re["noise_kept_rate"][0], 1)
            for o, v in re["removed_by_origin"].items():
                m(("chain", lv, c, "removed", o), 100 * v[0], 1)
            for o, v in re["kept_by_origin_per_signal"].items():
                m(("chain", lv, c, "kept", o), v[0], 3 if v[0] < 0.01 else 2)
        _range(m, ("chain", lv, "naming share easy"),
               [ch[lv]["attribution"][c]["edit"]["shapley"]["naming"][0] for c in ("permute", "junk")], 2)
    _range(m, ("chain naming share obf",), [ch[lv]["attribution"][c]["edit"]["shapley"]["naming"][0]
                                             for lv in ("L0", "L2", "L3") for c in obf], 2)
    for c in ("permute", "junk"):
        m(("chain L3", c, "signal removed"), ch["L3"]["removal_errors"][c]["signal_removed"][0], fmt="pct")
    oe = ch["L3"]["operand_errors"]["full_extended"]["slot"]
    m(("chain L3 slot errors",), oe["error_rate"], fmt="pct")
    sim = ch["L3"]["t1_target_vs_chain_target_edit_similarity"]
    m(("chain target similarity full extended",), sim["full_extended"], 3)
    w = _load(results_dir, "attack_chain_L3_w128.json")
    if w:
        allpred = next(c for c in w["cells"] if all(c[s] in ("pred", "none", "template") for s in STAGES))
        for c in obf:
            m(("chain wide", c, "all predicted"), allpred["scores"][c]["edit"][0], 3)
            m(("chain wide", c, "removal"), w["attribution"][c]["edit"]["shapley"]["removal"][0], 3)
        m(("chain wide window",), w["window"], fmt="int")
    return [_table(out_dir / "tab_e3_chain.tex",
                   r"& & & \multicolumn{4}{c}{Share of the gap (Shapley)} \\"
                   r"\cmidrule(l){4-7}" "\n"
                   r"Level & Config & All predicted & Removal & Naming & Collapse & Operands",
                   "@{}llccccc@{}", rows)]


# ------------------------------------------------------------------ E4 analyst heuristics

E4_CONFIGS = ("permute", "opaque+permute", "encode+permute", "flatten+permute", "full", "full_extended")


def e4(results_dir: Path, runs: list[dict], cap: dict, m: _Macros, out_dir: Path) -> list[Path]:
    d = _load(results_dir, "heuristics.json")
    if not d:
        return []
    main: dict[tuple, list[float]] = {}
    for r in runs:
        if r["task"] == "t2_opcode":
            main.setdefault((r["model"], r["config"]), []).append(r["headline"])
    mean = lambda k: mean_std(main[k])[0] if k in main else float("nan")

    def tf(lv, cfg):
        v = cap.get((lv, "t2_opcode", "transformer", cfg)) if cap else None
        if v:
            return v["mean"]
        return mean(("transformer", cfg)) if lv == "L3" else float("nan")

    rows = []
    for cfg in E4_CONFIGS:
        rf = {lv: d["rf_merged"][lv].get(cfg) for lv in ("L0", "L2", "L3")}
        rfm = {lv: (sum(v["macro_f1"]) / len(v["macro_f1"]) if v else float("nan")) for lv, v in rf.items()}
        vals = [mean(("baseline_frequency_rank", cfg)), d["h2"]["L0"][cfg]["macro_f1"], rfm["L0"],
                d["h3"][cfg]["macro_f1"], rfm["L3"], tf("L3", cfg)]
        rows.append(f"{short(cfg)} & " + " & ".join(f(v) for v in vals) + r" \\")
        base = ("heur", cfg)
        for k, v in zip(("freq rank", "htwo L0", "rf L0", "hthree", "rf L3", "tf L3"), vals):
            m((*base, k), v)
        m((*base, "htwo L2"), d["h2"]["L2"][cfg]["macro_f1"])
        m((*base, "rf L2"), rfm["L2"])
        m((*base, "tf L0"), tf("L0", cfg))
        m((*base, "hthree first"), d["h3_v1"][cfg]["test"]["macro_f1"])
        m((*base, "hthree cond"), d["h3_cond"][cfg]["macro_f1"])
    _range(m, ("heur htwo L0",), [d["h2"]["L0"][c]["macro_f1"] for c in E4_CONFIGS])
    _range(m, ("heur htwo all",), [d["h2"][lv][c]["macro_f1"] for lv in ("L0", "L2") for c in E4_CONFIGS])
    _range(m, ("heur hthree",), [d["h3"][c]["macro_f1"] for c in E4_CONFIGS])
    _range(m, ("heur hthree val",), [d["h3_val"][c]["macro_f1"] for c in E4_CONFIGS])
    _range(m, ("heur hthree first val",), [d["h3_v1"][c]["val"]["macro_f1"] for c in E4_CONFIGS])
    _range(m, ("heur rf L3",), [sum(d["rf_merged"]["L3"][c]["macro_f1"]) / 3 for c in E4_CONFIGS])
    # H4 constant-branch rule
    h4 = d["h4"]
    spec = [("opaque+permute", "L0:varying"), ("opaque+permute", "L0:varying+forward"),
            ("opaque+permute", "L2:pops"), ("full", "L0:varying"), ("full", "L2:pops"),
            ("full_extended", "L0:varying"), ("full_extended", "L2:pops")]
    rule_tex = {"L0:varying": "L0, constant", "L0:varying+forward": "L0, constant or forward-only",
                "L2:pops": "L2, constant, popped"}
    rows4 = []
    for cfg, rule in spec:
        e = h4[rule][cfg]
        b, bd = e["branch"], e["branch_deflat"]
        s, sd = e.get("opaque_sites"), e.get("opaque_sites_deflat")
        rows4.append(f"{short(cfg)} & {rule_tex[rule]} & {f(b['precision'])} & {f(b['recall'])} & {f(b['f1'])} & "
                     f"{f(bd['f1'])} & {f(s['f1']) if s else '--'} & {f(sd['f1']) if sd else '--'} \\\\")
        base = ("heur hfour", cfg, rule.replace(":", " "))
        for k, v in (("precision", b["precision"]), ("recall", b["recall"]), ("f", b["f1"]),
                     ("deflat f", bd["f1"])):
            m((*base, k), v)
        if s:
            for k, v in (("sites f", s["f1"]), ("sites recall", s["recall"]), ("sites precision", s["precision"]),
                         ("sites deflat f", sd["f1"])):
                m((*base, k), v)
            m((*base, "sites noise precision"), e["flagged_sites_is_noise_precision"], 3)
    e0 = h4["L0:varying"]["opaque+permute"]
    m(("heur original constant branches",), e0["flagged_sites_by_role"]["original"], fmt="int")
    m(("heur original branches",), e0["original_branch_sites"], fmt="int")
    m(("heur original constant share",), e0["original_constant_share"], fmt="pct")
    for cfg in ("flatten+permute", "full", "full_extended"):
        e = h4["L0:varying"][cfg]
        m(("heur dispatcher constant", cfg), e["flagged_sites_by_role"].get("dispatcher", 0), fmt="int")
        m(("heur dispatcher sites", cfg), e["candidate_sites_by_role"].get("dispatcher", 0), fmt="int")
    # op-identity audit (labels): builds in which an inserted operation is absent from the original code
    single = {"junk": "junk+permute", "opaque": "opaque+permute", "encode": "encode+permute",
              "flatten": "flatten+permute", "transpose": "transpose+permute", "subst": "subst+permute",
              "bogus": "junk+bogus"}
    for pss, cfg in single.items():
        a = d["op_identity"][cfg].get(pss)
        if not a:
            continue
        m(("heur leak", pss, "builds"), a["builds_with_leak"], fmt="int")
        m(("heur leak", pss, "of"), a["builds"], fmt="int")
        m(("heur leak", pss, "executed"), a["executed_share"], fmt="pct")
        m(("heur leak", pss, "static"), a["static_share"], fmt="pct")
    ob = d["op_identity"]["opaque+permute"]["opaque"]
    m(("heur leak opaque brt",), ob["leaking_ops"].get("VM_BRT", 0), fmt="int")
    m(("heur leak opaque drop",), ob["leaking_ops"].get("VM_DROP", 0), fmt="int")
    sx = d["op_identity"]["full_extended"]["subst"]
    m(("heur leak subst stacked builds",), sx["builds_with_leak"], fmt="int")
    m(("heur leak subst stacked of",), sx["builds"], fmt="int")
    m(("heur leak subst stacked executed",), sx["executed_share"], fmt="pct")
    return [_table(out_dir / "tab_e4_t2.tex",
                   r"& & \multicolumn{2}{c}{L0} & \multicolumn{3}{c}{L3} \\"
                   r"\cmidrule(lr){3-4}\cmidrule(l){5-7}" "\n"
                   r"Config & Frequency rank & Signature (H2) & RF & Value rule (H3) & RF & Transformer",
                   "@{}lcccccc@{}", rows),
            _table(out_dir / "tab_e4_h4.tex",
                   r"& & \multicolumn{4}{c}{Branches} & \multicolumn{2}{c}{Guard sites} \\"
                   r"\cmidrule(lr){3-6}\cmidrule(l){7-8}" "\n"
                   r"Config & View, rule & P & R & F1 & F1 deflat. & F1 & F1 deflat.",
                   "@{}llcccccc@{}", rows4)]


# ------------------------------------------------------------------ E5 pass interactions

def _contrast(i: dict) -> str:
    if i["kind"] == "placebo":
        return r"\cfg{P} $\times$ \{\cfg{O},\cfg{F},\cfg{E}\} $\mid$ \cfg{" + short(i["S"]) + "}"
    a = " $\\times$ ".join(r"\cfg{" + _PASS[p] + "}" for p in i["A"].split("x"))
    return f"{a} $\\times$ \\cfg{{{_PASS[i['B']]}}} $\\mid$ \\cfg{{{short(i['S'])}}}"


def _contrast_key(i: dict) -> tuple:
    if i["kind"] == "placebo":
        return ("placebo", i["S"])
    return (i["A"].replace("x", " "), i["B"], "given", i["S"])


def e5(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    d = _load(results_dir, "interactions.json")
    if not d:
        return []
    rows = []
    rf = d["t3/random_forest"]
    order = sorted(rf["interactions"], key=lambda i: ({"pair": 0, "three_way": 1, "placebo": 2}[i["kind"]],
                                                     len(i["S"]), i["S"], i["A"], i["B"]))
    for i in order:
        if i["kind"] == "placebo":
            continue
        eff = (f"{sg(i['effect_A'], 3)} / {sg(i['effect_B'], 3)}" if "effect_A" in i else "--")
        p = i["programs"]
        rows.append(f"{_contrast(i)} & {eff} & {sg(i['interaction'])} $\\pm$ {i['se']:.3f} & "
                    f"{sg(i['prev_std']['interaction'])} $\\pm$ {i['prev_std']['se']:.3f} & "
                    f"{sg(i['auc']['interaction'])} & {p['n_neg']}/{p['n_pos']} & {'yes' if i['robust'] else 'no'} \\\\")
    for model in ("random_forest", "transformer"):
        r = d[f"t3/{model}"]
        for i in r["interactions"]:
            base = ("inter t3", model, *_contrast_key(i))
            m((*base, "i"), i["interaction"], 3, "signed")
            m((*base, "se"), i["se"], 3)
            m((*base, "prev"), i["prev_std"]["interaction"], 3, "signed")
            m((*base, "auc"), i["auc"]["interaction"], 3, "signed")
            if "effect_A" in i:
                m((*base, "effect a"), i["effect_A"], 3, "signed")
                m((*base, "effect b"), i["effect_B"], 3, "signed")
        pairs = [i for i in r["interactions"] if i["kind"] != "placebo"]
        m(("inter t3", model, "robust"), sum(i["robust"] for i in pairs), fmt="int")
        m(("inter t3", model, "contrasts"), len(pairs), fmt="int")
        m(("inter t3", model, "significant"), sum(bool(i.get("significant")) for i in pairs), fmt="int")
        m(("inter t3", model, "replicate se"), max(i["se_replicate"] for i in pairs if i["kind"] == "pair"), 3)
        aucs = [a for c in r["t3_cells"].values() for a in [c.get("auc")] if not _nan(a)]
        _range(m, ("inter t3", model, "cell auc"), aucs, 3)
        _range(m, ("inter t3", model, "auc contrast"), [abs(i["auc"]["interaction"]) for i in pairs], 3)
    prev = rf["prevalence"]
    m(("inter prevalence junk",), prev["junk"], 3)
    m(("inter prevalence junk opaque",), prev["junk+opaque"], 3)
    m(("inter prevalence junk flatten",), prev["junk+flatten"], 3)
    _range(m, ("inter prevalence bogus noise",), [prev["junk+bogus"], prev["junk+noise"], prev["junk+bogus+noise"]])
    # full stack against the additive prediction
    rows2 = []
    for key, label in (("t2/random_forest", "T2, RF"), ("t2/transformer", "T2, Transformer"),
                       ("t3/random_forest", "T3, RF"), ("t3/transformer", "T3, Transformer")):
        fa = d[key]["full_additivity"]
        p = fa["programs"]
        ps = fa.get("prev_std")
        rows2.append(f"{label} & {fa['s_anchor']:.3f} $\\to$ {fa['s_full']:.3f} & {fa['additive_prediction']:.3f} & "
                     f"{sg(fa['deviation'])} $\\pm$ {fa['se']:.3f} & {fa['logit_additive_prediction']:.3f} & "
                     + (f"{sg(ps['interaction'])} $\\pm$ {ps['se']:.3f}" if ps else "--")
                     + f" & {p['n_neg']}/{p['n_pos']} \\\\")
        base = ("inter full", key.replace("/", " "))
        m((*base, "anchor"), fa["s_anchor"], 3)
        m((*base, "full"), fa["s_full"], 3)
        m((*base, "additive"), fa["additive_prediction"], 3)
        m((*base, "deviation"), fa["deviation"], 3, "signed")
        m((*base, "logit additive"), fa["logit_additive_prediction"], 3)
        if ps:
            m((*base, "prev"), ps["interaction"], 3, "signed")
            m((*base, "prev se"), ps["se"], 3)
    return [_table(out_dir / "tab_e5_pairs.tex",
                   r"Contrast & Main effects & $I$ (F1) & $I$ (std.\ prev.) & $\Delta$AUC & Programs $-$/$+$ & Robust",
                   "@{}lcccccc@{}", rows),
            _table(out_dir / "tab_e5_full.tex",
                   r"Task, model & Anchor $\to$ full & Additive & Deviation & Logit-add. & Dev., std.\ prev. & $-$/$+$",
                   "@{}lcccccc@{}", rows2)]


# ------------------------------------------------------------------ E6 native recovery of the VM state

E6_CONFIGS = ("plain", "permute", "full", "full_extended")
E6_BINARIES = {"leak": "pilot", "hard": "no copy"}
E6_FIELDS = ("depth_acc", "stack_exact_acc", "locals_exact_acc", "call_depth_acc")


def e6(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    full = _load(results_dir, "native_stack_e6_full.json")
    e2e = _load(results_dir, "native_stack_e6_e2e.json")
    if not full or not e2e:
        return []
    pc, runs = full["per_config"], full["runs"]
    rows = []
    for b, label in E6_BINARIES.items():
        for c in E6_CONFIGS:
            r = pc[f"{b}/{c}"]
            accs = " & ".join(f"{r[k]['min']:.3f}" for k in E6_FIELDS)
            rows.append(f"{label} & \\cfg{{{short(c)}}} & {r['runs']} & {r['vm_steps']:,} & "
                        f"{r['segmentation_exact']}/{r['runs']} & {accs} & "
                        f"{r['callret_events_match']}/{r['runs']} \\\\".replace(",", "{,}"))
    m(("native e6 runs",), len(runs), fmt="int")
    m(("native e6 runs per binary",), pc["leak/all"]["runs"], fmt="int")
    m(("native e6 steps",), pc["leak/all"]["vm_steps"], fmt="int")
    m(("native e6 calls",), pc["leak/all"]["calls"], fmt="int")
    m(("native e6 vm calls",), pc["leak/all"]["vm_calls"], fmt="int")
    m(("native e6 builds",), len({(r["program"], r["config"]) for r in runs}), fmt="int")
    m(("native e6 inputs",), len({r["input"] for r in runs}), fmt="int")
    m(("native e6 programs",), len({r["program"] for r in runs}), fmt="int")
    accs = [pc[k][f]["min"] for k in pc for f in (*E6_FIELDS, "top_acc", "slot_acc", "visible_step_match")]
    m(("native e6 min acc",), min(accs), 3)
    m(("native e6 seg exact",), sum(bool(r["segmentation_exact"]) for r in runs), fmt="int")
    m(("native e6 callret exact",), sum(bool(r["callret_events_match"]) for r in runs), fmt="int")
    m(("native e6 slot bytes",), full["layouts"]["leak"]["stride"], fmt="int")
    # native memory records per VM step over all runs of a binary (the median per run would be
    # dominated by the start-up records of the short plain/permute runs)
    for b in E6_BINARIES:
        m(("native e6 records per step", b), pc[f"{b}/all"]["records"] / pc[f"{b}/all"]["vm_steps"], 0)
    m(("native e6 records share hard",), pc["hard/all"]["records"] / pc["leak/all"]["records"], fmt="pct")
    # end to end: the L3 random forests on native-recovered and on dataset traces of the same builds
    cmp_total = cmp_same = 0
    for c, d in e2e["configs"].items():
        m(("native endtoend test builds", c), d["test_builds"], fmt="int")
        for task in ("t2", "t3"):
            if task not in d:
                continue
            for b in E6_BINARIES:
                x = d[task][b]
                cmp_total += 1
                cmp_same += bool(x["X_equal"] and x["decisions_identical"])
            vm = d[task]["vm"]
            if task == "t2":
                m(("native endtoend t2", c), vm["macro_f1"], 3)
            else:
                m(("native endtoend t3 dummy", c), vm["is_dummy_f1@0.5"], 3)
                m(("native endtoend t3 noise", c), vm["is_noise_f1@0.5"], 3)
            m(("native endtoend rows", task, c), d[task]["leak"]["rows"][0], fmt="int")
    m(("native endtoend comparisons",), cmp_total, fmt="int")
    m(("native endtoend identical",), cmp_same, fmt="int")
    m(("native endtoend train builds",), next(iter(e2e["configs"].values()))["train_builds"], fmt="int")
    return [_table(out_dir / "tab_e6_native.tex",
                   r"Binary & Config & Runs & VM steps & Seg.\ exact & Depth & Stack & Locals & Call depth & Call/ret.",
                   "@{}llrrcccccc@{}", rows)]


# ------------------------------------------------------------------ E7 dose-response

DOSE_SERIES = {"opaque+permute:opaque_prob": ("opaque perm", r"\cfg{O+P}"),
               "encode+permute:encode_prob": ("encode perm", r"\cfg{E+P}"),
               "junk+permute:junk_density": ("junk perm", r"\cfg{J+P}"),
               "junk:junk_density": ("junk", r"\cfg{J}"),
               "junk+opaque:opaque_prob": ("junk opaque", r"\cfg{J+O}"),
               "junk+bogus:bogus_density": ("junk bogus", r"\cfg{J+B}")}
DOSE_T3_KIND = {"junk:junk_density": (), "junk+opaque:opaque_prob": ("opaque", "dead_store"),
                "junk+bogus:bogus_density": ("bogus_loop", "dead_store")}


def _pct(v: float) -> str:
    return str(int(round(100 * v)))


def _view(row: dict | None, key: str):
    if row is None:
        return None
    v = (row.get("views") or {}).get(key)
    return v[0] if v else None


def e7(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    rf = {lv: _load(results_dir, f"dose_{lv}.json") for lv in ("L0", "L3")}
    nn = _load(results_dir, "dose_neural.json")
    if not all(rf.values()) or not nn:
        return []
    tf = {lv: nn["levels"][lv] for lv in ("L0", "L3")}

    def rows_of(src: dict, series: str) -> dict:
        return {r["value"]: r for r in src["series"][series]["rows"]}

    m(("dose pi ref",), rf["L0"]["pi_ref"], 3)
    t2_rows, t3_rows = [], []
    for series, (sname, label) in DOSE_SERIES.items():
        task = rf["L0"]["series"][series]["task"]
        cells = {(model, lv): rows_of(src[lv], series) for model, src in (("rf", rf), ("tf", tf))
                 for lv in ("L0", "L3")}
        for v, r in sorted(cells[("rf", "L0")].items()):
            dose = _pct(v)
            m(("dose", sname, dose, "steps"), r["steps_ratio_median"], 2)
            m(("dose", sname, dose, "size"), r["instructions_ratio_median"], 2)
            for (model, lv), cell in cells.items():
                row = cell.get(v)
                base = ("dose", sname, lv, model, dose)
                if task == "t2":
                    m((*base, "f"), _view(row, "macro_f1"), 3)
                    m((*base, "orig"), _view(row, "macro_f1_orig_bytes"), 3)
                    if model == "rf":
                        m((*base, "mixed"), _view(row, "share_mixed"), fmt="pct")
                        m((*base, "inserted only"), _view(row, "share_inserted_only"), fmt="pct")
                    m((*base, "orig step"), _view(row, "orig_step_accuracy"), 3)
                else:
                    m((*base, "f"), _view(row, "f1"), 3)
                    m((*base, "auc"), _view(row, "roc_auc"), 3)
                    m((*base, "rank"), _view(row, "f1_prev_std_best"), 3)
                    m((*base, "allpos"), _view(row, "all_positive_f1"), 3)
                    if model == "rf":
                        m((*base, "prev"), _view(row, "prevalence"), 2)
                        m((*base, "fpr"), _view(row, "fpr"), 3)
                        for kind in DOSE_T3_KIND[series]:
                            m((*base, "auc", kind), _view(row, f"auc_{kind}"), 3)
                            m((*base, "recall", kind), _view(row, f"recall_{kind}"), 2)
                            m((*base, "share", kind), _view(row, f"share_{kind}"), fmt="pct")
            if task == "t2":
                if v == 0 and series != "opaque+permute:opaque_prob":
                    continue
                pair = lambda model, lv: (f"{f(_view(cells[(model, lv)].get(v), 'macro_f1'), 3)} / "
                                          f"{f(_view(cells[(model, lv)].get(v), 'macro_f1_orig_bytes'), 3)}")
                t2_rows.append(f"{label if v else 'none'} & {f(v)} & $\\times${r['steps_ratio_median']:.2f} / "
                               f"$\\times${r['instructions_ratio_median']:.2f} & {pair('rf', 'L0')} & "
                               f"{pair('tf', 'L0')} & {pair('rf', 'L3')} & {pair('tf', 'L3')} \\\\")
            else:
                g = lambda model, lv, k: f(_view(cells[(model, lv)].get(v), k), 3)
                t3_rows.append(f"{label} & {f(v)} & $\\times${r['steps_ratio_median']:.2f} & "
                               f"{_view(r, 'prevalence'):.2f} & "
                               f"{g('rf', 'L0', 'f1')} / {g('rf', 'L0', 'roc_auc')} / {g('rf', 'L0', 'f1_prev_std_best')} & "
                               f"{g('tf', 'L0', 'f1')} / {g('tf', 'L0', 'roc_auc')} / {g('tf', 'L0', 'f1_prev_std_best')} & "
                               f"{g('rf', 'L3', 'f1')} / {g('rf', 'L3', 'roc_auc')} & "
                               f"{g('tf', 'L3', 'f1')} / {g('tf', 'L3', 'roc_auc')} \\\\")
        if task == "t2":
            t2_rows.append(r"\addlinespace")
        else:
            t3_rows.append(r"\addlinespace")
        # ranges over the doses > 0 of a series
        doses = [v for v in cells[("rf", "L0")] if v > 0]
        for (model, lv), cell in cells.items():
            key = "macro_f1" if task == "t2" else "roc_auc"
            _range(m, ("dose range", sname, lv, model, "auc" if task == "t3" else "f"),
                   [_view(cell.get(v), key) for v in doses], 3)
            if task == "t3":
                _range(m, ("dose range", sname, lv, model, "rank"),
                       [_view(cell.get(v), "f1_prev_std_best") for v in doses], 3)
                _range(m, ("dose range", sname, lv, model, "f"),
                       [_view(cell.get(v), "f1") for v in doses], 3)
        if task == "t3":
            for kind in DOSE_T3_KIND[series]:
                _range(m, ("dose range", sname, "L0 rf auc", kind),
                       [_view(cells[("rf", "L0")][v], f"auc_{kind}") for v in doses], 3)
            _range(m, ("dose range", sname, "prev"), [_view(cells[("rf", "L0")][v], "prevalence") for v in doses], 2)
            _range(m, ("dose range", sname, "allpos"),
                   [_view(cells[("rf", "L0")][v], "all_positive_f1") for v in doses], 2)
    # cells in which a T2 dose lowers the score against dose 0 by more than 0.05 (any model, level)
    drops = []
    for series, (sname, _) in DOSE_SERIES.items():
        if rf["L0"]["series"][series]["task"] != "t2":
            continue
        for model, src in (("rf", rf), ("tf", tf)):
            for lv in ("L0", "L3"):
                cell = rows_of(src[lv], series)
                for v, row in cell.items():
                    if v > 0:
                        drops.append(_view(row, "macro_f1") - _view(cell[0.0], "macro_f1"))
    m(("dose t2 cells",), len(drops), fmt="int")
    pp = rows_of(rf["L3"], "opaque+permute:opaque_prob")[0.0]["per_program"]
    m(("dose t2 programs",), len(pp), fmt="int")
    m(("dose t2 L3 ceiling programs",), sum(v >= 0.999 for v in pp.values()), fmt="int")
    m(("dose t3 programs",), len(rows_of(rf["L0"], "junk:junk_density")[0.3]["per_program"]), fmt="int")
    m(("dose t2 protective cells",), sum(d < -0.05 for d in drops), fmt="int")
    m(("dose t2 largest drop",), -min(drops), 3)
    return [_table(out_dir / "tab_e7_dose_t2.tex",
                   r"Pass & Dose & Steps / size & RF L0 & TF L0 & RF L3 & TF L3",
                   "@{}llccccc@{}", t2_rows[:-1]),
            _table(out_dir / "tab_e7_dose_t3.tex",
                   r"Series & Dose & Steps & $\pi$ & RF L0: F1 / AUC / rank & TF L0: F1 / AUC / rank & RF L3: F1 / AUC & TF L3: F1 / AUC",
                   "@{}llcccccc@{}", t3_rows[:-1])]


# ------------------------------------------------------------------ E8 weaker attackers

E8_TASKS = ("t2/permute", "t2/full", "t3/junk", "t3/full")


def _cov_cell(x: dict) -> str:
    return f"{x['score'][0]:.3f} / {x['coverage'][0]:.2f} / {x['score_full_coverage'][0]:.3f}"


def e8(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    w = {lv: _load(results_dir, f"weak_attacker_{lv}.json") for lv in ("L0", "L3")}
    if not all(w.values()):
        return []
    cl_rows, lc_rows, tr_rows = [], [], []
    for c in ("permute", "full"):
        for lv in ("L0", "L3"):
            d = w[lv]["clustering"][c]
            km, wd = d["pooled"]["kmeans"], d["pooled"]["ward"]
            pb = d["per_build"]["kmeans"]
            sup = w[lv]["inputs"][f"t2/{c}"]["mismatched"]["12"]["score"][0]
            base = ("weak cluster", c, lv)
            m((*base, "ami"), km["oracle_k"]["ami"][0], 3)
            m((*base, "ami sil"), km["silhouette_k"]["ami"][0], 3)
            m((*base, "k sil"), km["k_silhouette"], fmt="int")
            m((*base, "hungarian"), km["oracle_k"]["hungarian_macro_f1"][0], 3)
            m((*base, "hungarian ward"), wd["oracle_k"]["hungarian_macro_f1"][0], 3)
            m((*base, "majority"), km["oracle_k"]["majority_macro_f1"][0], 3)
            m((*base, "majority sil"), km["silhouette_k"]["majority_macro_f1"][0], 3)
            m((*base, "single ami"), pb["oracle_k"]["ami"][0], 3)
            m((*base, "single ami std"), pb["oracle_k"]["ami"][1], 3)
            m((*base, "supervised"), sup, 3)
            m((*base, "gap"), sup - km["oracle_k"]["hungarian_macro_f1"][0], 2)
            m((*base, "bytes"), d["n_bytes"], fmt="int")
            cl_rows.append(f"\\cfg{{{short(c)}}} & {lv} & {km['oracle_k']['ami'][0]:.3f} / "
                           f"{km['silhouette_k']['ami'][0]:.3f} ($k{{=}}{km['k_silhouette']}$) & "
                           f"{km['oracle_k']['hungarian_macro_f1'][0]:.3f} & "
                           f"{pb['oracle_k']['ami'][0]:.3f} $\\pm$ {pb['oracle_k']['ami'][1]:.3f} & {sup:.3f} \\\\")
    for t in E8_TASKS:
        task, c = t.split("/")
        for lv in ("L0", "L3"):
            pr = w[lv]["programs"][t]
            cells = []
            for n in ("2", "4", "8", "16"):
                x = pr[n]
                base = ("weak programs", task, c, lv, n)
                m(base, x["score"][0], 3)
                m((*base, "std"), x["score"][1], 3)
                if "roc_auc" in x:
                    m((*base, "auc"), x["roc_auc"][0], 3)
                cells.append(f"{x['score'][0]:.3f} $\\pm$ {x['score'][1]:.3f}"
                             + (f" ({x['roc_auc'][0]:.3f})" if "roc_auc" in x else ""))
            lc_rows.append(f"{task.upper()} \\cfg{{{short(c)}}} & {lv} & " + " & ".join(cells) + r" \\")
            inp, trc = w[lv]["inputs"][t], w[lv]["truncation"][t]
            for arm in ("mismatched", "matched"):
                for n, x in inp[arm].items():
                    base = ("weak inputs", task, c, lv, arm, n)
                    m(base, x["score"][0], 3)
                    m((*base, "cov"), x["coverage"][0], fmt="pct")
                    m((*base, "adj"), x["score_full_coverage"][0], 3)
                    if "roc_auc" in x:
                        m((*base, "auc"), x["roc_auc"][0], 3)
            for frac, x in trc.items():
                base = ("weak trunc", task, c, lv, _pct(float(frac)))
                m(base, x["score"][0], 3)
                m((*base, "cov"), x["coverage"][0], fmt="pct")
                m((*base, "adj"), x["score_full_coverage"][0], 3)
                if "roc_auc" in x:
                    m((*base, "auc"), x["roc_auc"][0], 3)
            mi = inp["mismatched"]
            tr_rows.append(f"{task.upper()} \\cfg{{{short(c)}}} & {lv} & {_cov_cell(mi['1'])} & {_cov_cell(mi['3'])} & "
                           f"{mi['12']['score'][0]:.3f} & {_cov_cell(trc['0.1'])} & {_cov_cell(trc['0.3'])} \\\\")
    # ranges quoted in the text: coverage of three inputs, spread over program draws below 16
    _range(m, ("weak inputs three cov",), [w[lv]["inputs"][t]["mismatched"]["3"]["coverage"][0]
                                           for lv in ("L0", "L3") for t in E8_TASKS], fmt="pct")
    _range(m, ("weak programs draw std t2",), [w[lv]["programs"][t][n]["score"][1] for lv in ("L0", "L3")
                                               for t in E8_TASKS[:2] for n in ("2", "4", "8")], 2)
    m(("weak draws",), len(w["L3"]["draws"]), fmt="int")
    m(("weak k true",), w["L3"]["clustering"]["permute"]["k_true"], fmt="int")
    return [_table(out_dir / "tab_e8_cluster.tex",
                   r"Config & Level & AMI pooled: oracle / silhouette $k$ & Hungarian F1 & AMI single build & Supervised",
                   "@{}llcccc@{}", cl_rows),
            _table(out_dir / "tab_e8_programs.tex",
                   r"Task, config & Level & 2 & 4 & 8 & 16", "@{}llcccc@{}", lc_rows),
            _table(out_dir / "tab_e8_trace.tex",
                   r"Task, config & Level & 1 input & 3 inputs & 12 & 10\,\% of run & 30\,\%",
                   "@{}llccccc@{}", tr_rows)]


# ------------------------------------------------------------------ E9 functional recovery

E9_CONFIGS = ["plain", "permute", "junk", "junk+opaque", "flatten", "junk+opaque+flatten",
              "junk+opaque+flatten+encode", "full", "full_extended"]


def _first(x):
    return x[0] if isinstance(x, list) else x


def e9(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    """E9 (docs/11, revision 5): correctness x cleanliness of the label-free arms, protocol
    ``heldout`` (observe 9 inputs, test 3), test and validation programs."""
    data = {sp: _load(results_dir, f"functional_L3{suffix}.json") for sp, suffix in (("test", ""), ("val", "_val"))}
    if not all(data.values()):
        return []
    x = data["test"]["clean_x"]
    rows: list[str] = []
    for sp, d in data.items():
        rows.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{'Test' if sp == 'test' else 'Validation'} programs}}}} \\")
        for c in E9_CONFIGS:
            C = d["configs"].get(c)
            if C is None:
                continue
            T = C["tradeoff"]
            ceil = _first(C["cells"]["removal=oracle,naming=oracle,operands=oracle"]["heldout"]["output_accuracy"])
            nv, r, v = T["sweep:0.5"]["heldout"], T["repair"]["heldout"], T["verify"]["heldout"]
            base = ("func", sp, c)
            m((*base, "ceiling"), ceil, 3)
            m((*base, "naive"), _first(nv["output_accuracy"]), 3)
            for arm, e in (("repair", r), ("verify", v)):
                m((*base, arm, "correct"), _first(e["output_accuracy"]), 3)
                m((*base, arm, "kept"), _first(e["inserted_kept"]), 3)
                m((*base, arm, "clean"), _first(e[f"clean_correct@{x}"]), 3)
                m((*base, arm, "purity"), _first(e.get("inserted_share_of_kept", float("nan"))), 2)
                m((*base, arm, "cleanpurity"), _first(e.get(f"clean_correct_purity@{x}", float("nan"))), 3)
                m((*base, arm, "cleansteps"), _first(e.get(f"clean_correct_steps@{x}", float("nan"))), 3)
                if "verified" in e:
                    m((*base, arm, "verified"), _first(e["verified"]), 2)
                q = e.get("trials_quantiles")
                if q:
                    m((*base, arm, "trials median"), q[0], fmt="int")
                    m((*base, arm, "trials max"), q[2], fmt="int")
                if "trials_at_limit" in e:
                    m((*base, arm, "at limit"), _first(e["trials_at_limit"]), 2)
            m((*base, "verify", "start repair"), _first(v["start_repair"]), 2)
            rq = r.get("trials_quantiles")
            rows.append(" & ".join([
                rf"\cfg{{{short(c)}}}", f"{ceil:.3f}", f"{_first(nv['output_accuracy']):.3f}",
                f"{_first(r['output_accuracy']):.3f}", f(_first(r.get('verified', float('nan'))), 2),
                f"{_first(r[f'clean_correct@{x}']):.3f}", f(rq[0], 0) if rq else "--",
                f"{_first(v['output_accuracy']):.3f}", f"{_first(v['inserted_kept']):.3f}",
                rf"\textbf{{{_first(v[f'clean_correct@{x}']):.3f}}}",
                f(_first(v.get('inserted_share_of_kept', float('nan'))), 2)]) + r" \\")
        m(("func", sp, "ir ok"), min(C2["ir_true_validation"]["ok"] / C2["ir_true_validation"]["n"]
                                     for C2 in d["configs"].values()), 3)
        m(("func", sp, "sanity failures"), sum(C2["oracle_all_sanity_failures"] for C2 in d["configs"].values()),
          fmt="int")
    m(("func clean x pct",), x, fmt="pct")
    return [_table(out_dir / "tab_e9_functional.tex",
                   r"Config & Ceiling & Naive & \multicolumn{4}{c}{Repair: correct, verified, clean-correct, rebuilds}"
                   r" & \multicolumn{4}{c}{Verifying attacker: correct, ins.\ kept, clean-correct, ins.\ share of kept}",
                   "@{}lcc cccc cccc@{}", rows)]


E9B_CONFIGS = ["junk+opaque+flatten", "junk+opaque+flatten+encode", "full", "full_extended"]


def e9_budget(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    """E9 revision 6 (ADR-044): the repair arm at caps 400..3200 rebuilds, protocol ``heldout``,
    test and validation programs: clean-correct at 5 % by site share and by purity, verified share,
    share still cut off at the cap."""
    data = {sp: _load(results_dir, f"functional_budget_L3{suffix}.json")
            for sp, suffix in (("test", ""), ("val", "_val"))}
    if not all(data.values()):
        return []
    caps = data["test"]["caps"]
    rows: list[str] = []
    for sp, d in data.items():
        rows.append(rf"\multicolumn{{{2 + 2 * len(caps)}}}{{@{{}}l}}{{\emph{{{'Test' if sp == 'test' else 'Validation'} programs}}}} \\")
        for c in E9B_CONFIGS:
            C = d["configs"].get(c)
            if C is None:
                continue
            cells = []
            for cap in caps:
                e = C["curve"][str(cap)]["heldout"]
                base = ("func budget", sp, c, str(cap))
                cc, pur = _first(e["clean_correct@0.05"]), _first(e["clean_correct_purity@0.05"])
                ver, cut = _first(e["verified"]), _first(e["trials_at_limit"])
                m((*base, "clean"), cc, 3)
                m((*base, "cleanpurity"), pur, 3)
                m((*base, "verified"), ver, 2)
                m((*base, "cut"), cut, 2)
                m((*base, "trials median"), e["trials_quantiles"][0], fmt="int")
                cells += [f"{cc:.3f} / {pur:.3f}", f"{ver:.2f} / {cut:.2f}"]
            seeds = ",".join(map(str, C["seeds"]))
            rows.append(" & ".join([rf"\cfg{{{short(c)}}}", seeds, *cells]) + r" \\")
    head = " & ".join(["Config", "Seeds"] + [rf"\multicolumn{{2}}{{c}}{{{cap}}}" for cap in caps])
    sub = " & ".join(["", ""] + [r"clean-corr.\ (site / purity)", "verified / cut off"] * len(caps))
    return [_table(out_dir / "tab_e9_budget.tex", head + r" \\ " + sub,
                   "@{}ll" + "cc" * len(caps) + "@{}", rows)]


def e9_verify(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    """E9 revision 7 (ADR-045): the verifying attacker at (repair cap : pruner budget per stage)
    points, protocol ``heldout``: clean-correct at 5 % by site share and by purity, share starting
    from a verified repair, share with a pruner stage or the repair cut off. Also the seed-1 repair
    curve of ``J+O+F+E`` (the base of the seed-1 comparison with ``full``)."""
    data = {sp: _load(results_dir, f"functional_budget_L3{suffix}_verify.json")
            for sp, suffix in (("test", ""), ("val", "_val"))}
    if not all(data.values()):
        return []
    pts = data["test"]["verify_points"]
    rows: list[str] = []
    for sp, d in data.items():
        rows.append(rf"\multicolumn{{{1 + 2 * len(pts)}}}{{@{{}}l}}{{\emph{{{'Test' if sp == 'test' else 'Validation'} programs}}}} \\")
        for c in ("junk+opaque+flatten", "junk+opaque+flatten+encode"):
            C = d["configs"][c]
            cells = []
            for pt in pts:
                e = C["verify_curve"][pt]["heldout"]
                base = ("func verify", sp, c, pt.replace(":", " "))
                cc, pur = _first(e["clean_correct@0.05"]), _first(e["clean_correct_purity@0.05"])
                st = _first(e["start_repair"])
                rs_pt = [r for r in C["records"] if r.get("arm") == "verify" and r["cap"] == pt
                         and r["proto"] == "heldout"]
                cut = float(np.mean([bool(r["at_limit"]) or bool(r["repair_at_limit"]) for r in rs_pt]))
                m((*base, "clean"), cc, 3)
                m((*base, "cleanpurity"), pur, 3)
                m((*base, "start repair"), st, 2)
                m((*base, "cut"), cut, 2)
                m((*base, "repair cut"), e["repair_at_limit"], 2)
                m((*base, "correct"), _first(e["output_accuracy"]), 3)
                cells += [f"{cc:.3f} / {pur:.3f}", f"{st:.2f} / {cut:.2f}"]
            rows.append(" & ".join([rf"\cfg{{{short(c)}}}", *cells]) + r" \\")
            # at the largest point: per-program purity clean-correct (decision rule) and where the pure
            # reconstructions come from (verified repair starts vs keep-all fallbacks)
            last = pts[-1]
            for p, v in C["verify_curve"][last]["heldout"]["per_program"].items():
                m(("func verify prog", sp, c, p, "cleanpurity"), v["clean_correct_purity@0.05"], 2)
            recs = [r for r in C["records"] if r.get("arm") == "verify" and r["cap"] == last
                    and r["proto"] == "heldout"]

            def pure(r):
                k = r["inserted_kept"] + r["needed"] - r["needed_removed"]
                return (r["inserted_kept"] / k if k else 0.0) <= 0.05
            for st in ("repair", "keep_all"):
                rs = [r for r in recs if r["start"] == st]
                m(("func verify count", sp, c, st), len(rs), fmt="int")
                m(("func verify count", sp, c, st, "pure"), sum(pure(r) for r in rs), fmt="int")
                m(("func verify count", sp, c, st, "pruner cut"), sum(bool(r["at_limit"]) for r in rs), fmt="int")
        # seed-1 repair curve of J+O+F+E (compared with full / full_extended, which have seed 1 only)
        recs = [r for r in d["configs"]["junk+opaque+flatten+encode"]["records"]
                if r.get("arm", "repair") == "repair" and r["seed"] == 1 and r["proto"] == "heldout"]
        for cap in d["caps"]:
            rs = [r for r in recs if r["cap"] == cap]
            v = sum(r["ok"] for r in rs if (r["inserted_kept"] / r["inserted"] if r["inserted"] else 0) <= 0.05) \
                / sum(r["n"] for r in rs)
            m(("func budget seed one", sp, "junk+opaque+flatten+encode", str(cap), "clean"), v, 3)
    head = " & ".join(["Config"] + [rf"\multicolumn{{2}}{{c}}{{{pt}}}" for pt in pts])
    sub = " & ".join([""] + [r"clean-corr.\ (site / purity)", "start verified / cut off"] * len(pts))
    return [_table(out_dir / "tab_e9_verify.tex", head + r" \\ " + sub, "@{}l" + "cc" * len(pts) + "@{}", rows)]


def e9_dse(results_dir: Path, m: _Macros, out_dir: Path) -> list[Path]:
    """E9 revision 8 (ADR-046): the verifying attacker with pruner stage 4 (dead-store elimination),
    arm ``verify_dse``, at the revision-7 points, protocol ``heldout``; plus the sensitivities
    reported next to the decision rule (purity at 1 % and 10 %, repair arm on verified
    reconstructions only)."""
    data = {sp: _load(results_dir, f"functional_budget_L3{suffix}_dse.json")
            for sp, suffix in (("test", ""), ("val", "_val"))}
    if not all(data.values()):
        return []
    pts = data["test"]["verify_points"]

    def share(r):
        return r["inserted_kept"] / r["inserted"] if r["inserted"] else 0.0

    def pur(r):
        k = r["inserted_kept"] + r["needed"] - r["needed_removed"]
        return r["inserted_kept"] / k if k else 0.0

    def cc(rs, f, x=0.05, seeds=(1, 2, 3), verified=False):
        return float(np.mean([sum(r["ok"] for r in rs if r["seed"] == s and f(r) <= x and (r["verified"] or not verified))
                              / sum(r["n"] for r in rs if r["seed"] == s) for s in seeds]))
    rows: list[str] = []
    for sp, d in data.items():
        rows.append(rf"\multicolumn{{{1 + 2 * len(pts)}}}{{@{{}}l}}{{\emph{{{'Test' if sp == 'test' else 'Validation'} programs}}}} \\")
        for c in ("junk+opaque+flatten", "junk+opaque+flatten+encode"):
            C = d["configs"][c]
            cells = []
            for pt in pts:
                rs = [r for r in C["records"] if r.get("arm") == "verify_dse" and r["cap"] == pt and r["proto"] == "heldout"]
                base = ("func dse", sp, c, pt.replace(":", " "))
                site, purity = cc(rs, share), cc(rs, pur)
                st = float(np.mean([r["start"] == "repair" for r in rs]))
                cut = float(np.mean([bool(r["at_limit"]) or bool(r["repair_at_limit"]) for r in rs]))
                m((*base, "clean"), site, 3)
                m((*base, "cleanpurity"), purity, 3)
                m((*base, "start repair"), st, 2)
                m((*base, "cut"), cut, 2)
                m((*base, "dse cut"), float(np.mean([bool(r["dse_at_limit"]) for r in rs])), 2)
                m((*base, "dse removed"), float(np.mean([r["dse_removed"] for r in rs])), 1)
                cells += [f"{site:.3f} / {purity:.3f}", f"{st:.2f} / {cut:.2f}"]
                if pt != pts[-1]:
                    continue
                m((*base, "cleanpurity one pct"), cc(rs, pur, 0.01), 3)
                m((*base, "cleanpurity ten pct"), cc(rs, pur, 0.10), 3)
                for p in sorted({r["program"] for r in rs}):
                    m(("func dse prog", sp, c, p, "cleanpurity"),
                      cc([r for r in rs if r["program"] == p], pur), 2)
                for st_ in ("repair", "keep_all"):
                    y = [r for r in rs if r["start"] == st_]
                    m(("func dse count", sp, c, st_), len(y), fmt="int")
                    m(("func dse count", sp, c, st_, "pure"), sum(pur(r) <= 0.05 for r in y), fmt="int")
                    m(("func dse count", sp, c, st_, "cut"), sum(bool(r["at_limit"]) for r in y), fmt="int")
            rows.append(" & ".join([rf"\cfg{{{short(c)}}}", *cells]) + r" \\")
            rr = [r for r in C["records"] if r.get("arm", "repair") == "repair" and r["cap"] == max(d["caps"])
                  and r["proto"] == "heldout"]
            m(("func dse repair verified only", sp, c, "clean"), cc(rr, share, verified=True), 3)
            y = [r for r in C["records"] if r.get("arm") == "verify_dse" and r["cap"] == pts[-1]
                 and r["proto"] == "heldout" and pur(r) <= 0.05]
            m(("func dse count", sp, c, "pure needed removed"), sum(r["needed_removed"] > 0 for r in y), fmt="int")
        # decision-rule ratios X(C) / B(C) for encode (J+O+F+E vs J+O+F), revision 8
        X, B = d["configs"]["junk+opaque+flatten+encode"]["records"], d["configs"]["junk+opaque+flatten"]["records"]
        dse_c = lambda R: [r for r in R if r.get("arm") == "verify_dse" and r["cap"] == pts[-1] and r["proto"] == "heldout"]
        rep_c = lambda R: [r for r in R if r.get("arm", "repair") == "repair" and r["cap"] == max(d["caps"])
                           and r["proto"] == "heldout"]
        for name, x, b in (("purity", cc(dse_c(X), pur), cc(dse_c(B), pur)),
                           ("purity one pct", cc(dse_c(X), pur, 0.01), cc(dse_c(B), pur, 0.01)),
                           ("purity ten pct", cc(dse_c(X), pur, 0.10), cc(dse_c(B), pur, 0.10)),
                           ("site", cc(rep_c(X), share), cc(rep_c(B), share)),
                           ("site verified only", cc(rep_c(X), share, verified=True),
                            cc(rep_c(B), share, verified=True)),
                           ("site one pct", cc(rep_c(X), share, 0.01), cc(rep_c(B), share, 0.01)),
                           ("site ten pct", cc(rep_c(X), share, 0.10), cc(rep_c(B), share, 0.10)),
                           ("site dse", cc(dse_c(X), share), cc(dse_c(B), share)),
                           ("site dse one pct", cc(dse_c(X), share, 0.01), cc(dse_c(B), share, 0.01))):
            m(("func dse ratio", sp, name), x / b if b else float("nan"), 2)
    head =" & ".join(["Config"] + [rf"\multicolumn{{2}}{{c}}{{{pt}}}" for pt in pts])
    sub = " & ".join([""] + [r"clean-corr.\ (site / purity)", "start verified / cut off"] * len(pts))
    return [_table(out_dir / "tab_e9_dse.tex", head + r" \\ " + sub, "@{}l" + "cc" * len(pts) + "@{}", rows)]


def write(results_dir: Path | str, runs: list[dict], cap: dict, out_dir: Path) -> tuple[list[Path], list[str], dict]:
    results_dir = Path(results_dir)
    m = _Macros()
    paths: list[Path] = []
    paths += e1(results_dir, m, out_dir)
    paths += e1b(results_dir, cap, m, out_dir)
    paths += e2(results_dir, m, out_dir)
    paths += e3(results_dir, m, out_dir)
    paths += e4(results_dir, runs, cap, m, out_dir)
    paths += e5(results_dir, m, out_dir)
    paths += e6(results_dir, m, out_dir)
    paths += e7(results_dir, m, out_dir)
    paths += e8(results_dir, m, out_dir)
    paths += e9(results_dir, m, out_dir)
    paths += e9_budget(results_dir, m, out_dir)
    paths += e9_verify(results_dir, m, out_dir)
    paths += e9_dse(results_dir, m, out_dir)
    return paths, m.lines, {"defender_tables": [p.name for p in paths]}
