"""E5 (ADR-035): do obfuscation passes reinforce or cancel each other?

From the existing results of the main study (no new runs). For every quadruple of configs
S, S+A, S+B, S+A+B present in a task's results (A, B single passes, S a pass set, ``@`` variants
excluded) the interaction is

    I(A, B | S) = s(S+A+B) - s(S+A) - s(S+B) + s(S)

where s is the mean headline over training seeds (T2 macro-F1, T3 dummy F1, T1 edit similarity on
the length-matched windows of ADR-030). I > 0 means the pair helps the *attacker* more (or hurts
less) than the two passes do separately; for a defender the sign to look for is I < 0 (the
combination protects more than the sum). Where the grid contains a full cube over S, the three-way
interaction is reported too, and a single pass against a block of passes (``block``) where the
single-pass decomposition is missing from the grid (e.g. permute x {opaque, flatten, encode} | junk).

Because the headlines are bounded and only 3-4 test programs exist, every contrast is reported on
several views (design revisions in docs/11, E5):

* ``f1``: raw scale, SE propagated from the seed standard errors (seed noise only);
* ``logit``: the same contrast on logit(score) (clip 1e-3, delta-method SE); additivity on this
  scale is multiplicative in the odds, so a pass cannot push a score past 1; cells >= 0.995 are
  flagged ``at_bound``;
* ``programs``: the contrast per test program (per-program headline, mean over seeds), restricted
  to programs with dummy sites in all cells (T3); the sign count across programs is the
  program-level test (with 3 programs, 3/3 is the strongest possible evidence, p = 0.25 two-sided);
* T3 only, recomputed from ``predictions.npz`` at the stored (val-fitted) threshold:
  ``prev_std`` = F1 with precision standardised to the dummy prevalence of the anchor config
  (removes base-rate changes between configs), and ``auc`` = ROC-AUC (threshold- and
  prevalence-free; separates ranking from threshold transfer).

A contrast is ``robust`` when it is seed-significant (|I| > 2 SE), has the same sign in every
evaluable program (at least 3), and keeps its sign on the logit and (T3) prevalence-standardised
scales. In addition: the full stack against the additive prediction from the anchor and its single
passes (raw and logit), and the marginal contribution of each pass along the cumulative chain.

    PYTHONPATH=. ml/.venv/bin/python -m ml.analysis.interactions > logs/e5/run.log

Writes ``<results-dir>/analysis/interactions.json``.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

from ml.eval.run_eval import T1_BUCKET, T1_MIN_WINDOWS
from ml.utils.config import CHAIN_CONFIGS, PASS_LETTERS, config_passes
from ml.utils.logging import write_json

# (task id, results subdir, model)
SOURCES = (
    ("t2", "t2_classical/t2_opcode", "random_forest"),
    ("t2", "t2_neural/t2_opcode", "transformer"),
    ("t3", "t3_classical/t3_dummy", "random_forest"),
    ("t3", "t3_neural/t3_dummy", "transformer"),
    ("t1", "t1_classical/t1_trace2ir", "pipeline_t2t3"),
    ("t1", "t1_neural/t1_trace2ir", "transformer"),
)
ANCHOR = {"t2": "permute", "t3": "junk", "t1": "plain"}
EPS = 1e-3          # logit clip
BOUND = 0.995       # cells at or above this are flagged as at the ceiling
PLACEBO = {"t3": "P"}   # pass whose configs feed identical model inputs (see placebo())


# ----------------------------------------------------------------------------- loading

def _counts(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[tp, fp, fn, tn]"""
    return np.array([(pred & (y == 1)).sum(), (pred & (y == 0)).sum(),
                     (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()], dtype=np.int64)


def _t3_extras(run: Path, m: dict) -> dict | None:
    f = run / "predictions.npz"
    if not f.exists():
        return None
    z = np.load(f)
    y, prob, prog = z["y_true"], z["y_prob"], z["program"]
    pred = prob >= m["test"]["threshold"]
    c = _counts(y, pred)
    f1 = 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)
    if abs(f1 - m["headline"]) > 1e-9:
        raise ValueError(f"{run}: F1 from predictions {f1} != headline {m['headline']}")
    diag = {}
    for p in np.unique(prog).tolist():
        k = prog == p
        if 0 < y[k].sum() < k.sum():
            pr, rc, _ = precision_recall_curve(y[k], prob[k])
            cp = _counts(y[k], pred[k])
            diag[p] = {"auc": float(roc_auc_score(y[k], prob[k])),
                       "recall": float(cp[0] / max(cp[0] + cp[2], 1)),
                       # diagnostic only (threshold chosen on test): separates ranking from
                       # threshold transfer; never a reported attack score
                       "f1_test_optimal": float(np.max(2 * pr * rc / np.maximum(pr + rc, 1e-12)))}
    return {"counts": c, "auc": float(roc_auc_score(y, prob)), "prev": float(y.mean()),
            "threshold": float(m["test"]["threshold"]), "diag": diag,
            "n_pos_program": {p: int(y[prog == p].sum()) for p in np.unique(prog).tolist()}}


def load(results: Path, task: str, sub: str, model: str) -> tuple[dict[frozenset, dict], dict]:
    """({pass set: cell}, {config: reason excluded}) for configs without an ``@`` variant."""
    out, excluded = {}, {}
    base = results / sub / model
    if not base.exists():
        return out, excluded
    for cdir in sorted(base.iterdir()):
        c = cdir.name
        if "@" in c or c == "all":
            continue
        vals, progs, extras = [], {}, []
        for run in sorted(cdir.glob("seed=*")):
            mf = run / "metrics.json"
            if not mf.exists():
                continue
            m = json.loads(mf.read_text())
            if task == "t1":          # ADR-030: across configs only the length-matched windows
                b = (m.get("test", {}).get("buckets") or {}).get(T1_BUCKET)
                if b is None or b["n"] < T1_MIN_WINDOWS:
                    excluded[c] = f"fewer than {T1_MIN_WINDOWS} windows with {T1_BUCKET} original steps"
                    vals = []
                    break
                vals.append(float(b["edit_similarity"]))
                continue          # per-program T1 scores are whole-config, not length-matched
            h = m.get("headline")
            if h is None or not np.isfinite(h):
                continue
            vals.append(float(h))
            for p, v in (m.get("per_program") or {}).items():
                progs.setdefault(p, []).append(float(v))
            if task == "t3":
                extras.append(_t3_extras(run, m))
        if not vals:
            continue
        cell = {"config": c, "values": vals, "programs": progs}
        if extras and all(e is not None for e in extras):
            cell["t3"] = extras
            cell["prev"] = extras[0]["prev"]
            cell["n_pos_program"] = extras[0]["n_pos_program"]
        key = frozenset(config_passes(c))
        if key in out:
            raise ValueError(f"{c} and {out[key]['config']} have the same pass set")
        out[key] = cell
    return out, excluded


# ----------------------------------------------------------------------------- statistics

def mean_se(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)


def logit(p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return float(np.log(p / (1 - p)))


def logit_se(p: float, se: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return se / (p * (1 - p))


def prev_std_f1(c: np.ndarray, pi: float) -> float:
    """F1 at the stored threshold with precision standardised to prevalence ``pi``."""
    tp, fp, fn, tn = (float(x) for x in c)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    if tpr == 0.0:
        return 0.0
    prec = pi * tpr / (pi * tpr + (1 - pi) * fpr)
    return 2 * prec * tpr / (prec + tpr)


def _contrast(terms: list[tuple[dict, int]], view) -> dict | None:
    """Signed sum of per-cell (mean, se) given by ``view(cell) -> list of per-seed values``."""
    ms = []
    for cell, sign in terms:
        v = view(cell)
        if v is None or len(v) == 0:
            return None
        ms.append((mean_se(v), sign))
    raw = sum(s * m for (m, _), s in ms)
    se = float(np.sqrt(sum((s * e) ** 2 for (_, e), s in ms)))
    lg = sum(s * logit(m) for (m, _), s in ms)
    lse = float(np.sqrt(sum((s * logit_se(m, e)) ** 2 for (m, e), s in ms)))
    return {"cells": [m for (m, _), _ in ms], "ses": [e for (_, e), _ in ms], "I": raw, "se": se,
            "significant": bool(se > 0 and abs(raw) > 2 * se),
            "logit_I": lg, "logit_se": lse,
            "logit_significant": bool(lse > 0 and abs(lg) > 2 * lse),
            "at_bound": bool(any(m >= BOUND for (m, _), _ in ms))}


def _sign(x: float) -> int:
    return int(np.sign(x))


def contrast(task: str, terms: list[tuple[dict, int]], pi_ref: float | None,
             rep_sd: float = 0.0) -> dict:
    cfgs = [c["config"] for c, _ in terms]
    row: dict = {"configs": cfgs, "signs": [s for _, s in terms]}
    main = _contrast(terms, lambda c: c["values"])
    # SE with every cell's noise at least the replicate SD measured on placebo pairs
    se_rep = float(np.sqrt(sum((s * max(e, rep_sd)) ** 2 for e, (_, s) in zip(main["ses"], terms))))
    row.update({"cells": main["cells"], "interaction": main["I"], "se": main["se"],
                "significant": main["significant"], "se_replicate": se_rep,
                "significant_replicate": bool(se_rep > 0 and abs(main["I"]) > 2 * se_rep),
                "logit_interaction": main["logit_I"],
                "logit_se": main["logit_se"], "logit_significant": main["logit_significant"],
                "at_bound": main["at_bound"]})
    # per test program; T3: only programs with dummy sites in every cell
    progs = set.intersection(*(set(c["programs"]) for c, _ in terms)) if terms[0][0]["programs"] else set()
    if task == "t3":
        progs = {p for p in progs if all(c.get("n_pos_program", {}).get(p, 0) > 0 for c, _ in terms)}
    per_prog = {p: float(sum(s * np.mean(c["programs"][p]) for c, s in terms)) for p in sorted(progs)}
    signs = [_sign(v) for v in per_prog.values()]
    row["programs"] = {"per_program": per_prog, "n": len(per_prog),
                       "n_pos": signs.count(1), "n_neg": signs.count(-1),
                       "consistent": bool(len(signs) >= 3 and all(s == _sign(main["I"]) for s in signs))}
    reasons = []
    if not main["significant"]:
        reasons.append("|I| <= 2 SE (seeds)")
    elif not row["significant_replicate"]:
        reasons.append("|I| <= 2 SE at the placebo-calibrated replicate SD")
    if not row["programs"]["consistent"]:
        reasons.append("sign differs across programs" if len(signs) >= 3 else "fewer than 3 programs")
    if _sign(main["logit_I"]) != _sign(main["I"]):
        reasons.append("sign flips on the logit scale")
    if task == "t3" and all("t3" in c for c, _ in terms):
        row["prevalence"] = [c["prev"] for c, _ in terms]
        ps = _contrast(terms, lambda c: [prev_std_f1(e["counts"], pi_ref) for e in c["t3"]])
        au = _contrast(terms, lambda c: [e["auc"] for e in c["t3"]])
        row["prev_std"] = {"pi_ref": pi_ref, "cells": ps["cells"], "interaction": ps["I"],
                           "se": ps["se"], "significant": ps["significant"]}
        row["auc"] = {"cells": au["cells"], "interaction": au["I"], "se": au["se"],
                      "significant": au["significant"]}
        if _sign(ps["I"]) != _sign(main["I"]) or not ps["significant"]:
            reasons.append("not significant with the same sign at standardised prevalence")
    row["robust"] = not reasons
    row["not_robust_because"] = reasons
    return row


def placebo(task: str, cells: dict[frozenset, dict]) -> dict | None:
    """Replicate noise from configs that differ only by a pass the task's inputs are invariant
    to (T3: permute -- behaviour vectors and first-appearance ids do not see the byte values;
    the deterministic random forest gives identical predictions). Any difference between such a
    pair is run-to-run noise; rep_sd = sqrt(mean(delta^2) / 2) is the implied per-cell SD."""
    if task not in PLACEBO:
        return None
    x, pairs = PLACEBO[task], []
    for k in sorted(cells, key=lambda k: (len(k), sorted(k))):
        if x in k or (k | {x}) not in cells:
            continue
        (m0, e0), (m1, e1) = mean_se(cells[k]["values"]), mean_se(cells[k | {x}]["values"])
        se = float(np.hypot(e0, e1))
        pairs.append({"configs": [cells[k]["config"], cells[k | {x}]["config"]], "delta": m1 - m0,
                      "se": se, "z": (m1 - m0) / se if se > 0 else 0.0})
    if not pairs:
        return None
    rep_sd = float(np.sqrt(np.mean([p["delta"] ** 2 for p in pairs]) / 2))
    return {"pass": PASS_LETTERS[x], "pairs": pairs, "rep_sd": rep_sd}


def interactions(task: str, cells: dict[frozenset, dict], pi_ref: float | None,
                 rep_sd: float = 0.0) -> list[dict]:
    rows = []
    for S in sorted(cells, key=lambda k: (len(k), sorted(k))):
        rest = sorted(set(PASS_LETTERS) - S)
        # pairs of single passes
        for a, b in combinations(rest, 2):
            keys = (S, S | {a}, S | {b}, S | {a, b})
            if all(k in cells for k in keys):
                row = contrast(task, [(cells[k], s) for k, s in zip(keys, (1, -1, -1, 1))], pi_ref,
                               rep_sd)
                m = [mean_se(cells[k]["values"])[0] for k in keys]
                rows.append({"kind": "pair", "S": cells[S]["config"], "A": PASS_LETTERS[a],
                             "B": PASS_LETTERS[b], "effect_A": m[1] - m[0], "effect_B": m[2] - m[0],
                             **row})
        # three-way over a complete cube
        for a, b, c in combinations(rest, 3):
            sub = [frozenset(x) for r in range(4) for x in combinations((a, b, c), r)]
            if all(S | x in cells for x in sub):
                terms = [(cells[S | x], (-1) ** (3 - len(x))) for x in sub]
                rows.append({"kind": "three_way", "S": cells[S]["config"],
                             "A": "x".join(PASS_LETTERS[x] for x in (a, b)), "B": PASS_LETTERS[c],
                             **contrast(task, terms, pi_ref, rep_sd)})
        # single pass against a block of passes, only where the grid has no decomposition
        for a in rest:
            for k in cells:
                B = k - S
                if not S < k or a in k or len(B) < 2:
                    continue
                keys = (S, S | {a}, k, k | {a})
                if not all(x in cells for x in keys):
                    continue
                if all(S | {a, b} in cells for b in B):
                    continue      # decomposable into single-pass quadruples (reported above)
                row = contrast(task, [(cells[x], s) for x, s in zip(keys, (1, -1, -1, 1))], pi_ref,
                               rep_sd)
                kind = "block"
                if a == PLACEBO.get(task):
                    kind = "placebo"
                    row["robust"] = False
                    row["not_robust_because"] = ["placebo: the task's inputs do not change with this pass"]
                rows.append({"kind": kind, "S": cells[S]["config"], "A": PASS_LETTERS[a],
                             "B": "+".join(PASS_LETTERS[x] for x in sorted(B)), **row})
    return rows


def additivity(task: str, cells: dict[frozenset, dict], anchor: str, pi_ref: float | None,
               rep_sd: float = 0.0) -> dict | None:
    """Full stack versus the additive prediction from anchor + single passes (raw and logit)."""
    A = frozenset(config_passes(anchor))
    full = frozenset(config_passes("full"))
    keys = [A] + [A | {x} for x in sorted(full - A)]
    if full not in cells or not all(k in cells for k in keys):
        return None
    # deviation = s(full) - s(A) - sum_X [s(A+X) - s(A)] = s(full) - sum_X s(A+X) + (n-1) s(A)
    n = len(keys) - 1
    terms = [(cells[full], 1)] + [(cells[k], -1) for k in keys[1:]] + [(cells[A], n - 1)]
    row = contrast(task, terms, pi_ref, rep_sd)
    m0 = mean_se(cells[A]["values"])[0]
    effects = {PASS_LETTERS[next(iter(k - A))]: mean_se(cells[k]["values"])[0] - m0 for k in keys[1:]}
    lg_effects = {PASS_LETTERS[next(iter(k - A))]: logit(mean_se(cells[k]["values"])[0]) - logit(m0)
                  for k in keys[1:]}
    mf = mean_se(cells[full]["values"])[0]
    pred_lg = logit(m0) + sum(lg_effects.values())
    return {"anchor": anchor, "s_anchor": m0, "effects": effects, "logit_effects": lg_effects,
            "additive_prediction": m0 + sum(effects.values()), "s_full": mf,
            "deviation": row["interaction"], "se": row["se"], "se_replicate": row["se_replicate"],
            "logit_additive_prediction": float(1 / (1 + np.exp(-pred_lg))),
            "logit_deviation": row["logit_interaction"], "logit_se": row["logit_se"],
            **{k: row[k] for k in ("programs", "prev_std", "auc", "robust", "not_robust_because",
                                   "at_bound") if k in row}}


def chain(cells: dict[frozenset, dict]) -> list[dict]:
    rows, prev = [], None
    for c in CHAIN_CONFIGS:
        k = frozenset(config_passes(c))
        if k not in cells:
            prev = None       # a gap: the next step is no longer a single-pass marginal
            continue
        m, e = mean_se(cells[k]["values"])
        rows.append({"config": c, "score": m, "se": e,
                     "marginal": None if prev is None else m - prev,
                     "logit_marginal": None if prev is None else logit(m) - logit(prev)})
        prev = m
    return rows


def _t3_cell_summary(cell: dict) -> dict:
    """Per-config diagnostics (mean over seeds): ROC-AUC, val-fitted thresholds, and per program
    AUC, recall at the stored threshold and the test-optimal F1 (diagnostic only)."""
    ex = cell["t3"]
    progs = sorted(set.intersection(*(set(e["diag"]) for e in ex)))
    return {"prevalence": cell["prev"], "auc": float(np.mean([e["auc"] for e in ex])),
            "thresholds": [e["threshold"] for e in ex],
            "per_program": {p: {k: float(np.mean([e["diag"][p][k] for e in ex]))
                                for k in ("auc", "recall", "f1_test_optimal")}
                            | {"f1": float(np.mean(cell["programs"][p]))} for p in progs}}


def _fmt(r: dict) -> str:
    s = (f"{r['interaction']:+.3f} (se {r['se']:.3f}){'*' if r['significant'] else ' '} "
         f"[rep se {r['se_replicate']:.3f}{'*' if r['significant_replicate'] else ''}] "
         f"logit {r['logit_interaction']:+.2f} (se {r['logit_se']:.2f})"
         f"{'*' if r['logit_significant'] else ' '}{' [bound]' if r['at_bound'] else ''} "
         f"programs +{r['programs']['n_pos']}/-{r['programs']['n_neg']} of {r['programs']['n']}")
    if "prev_std" in r:
        s += (f" | prev-std {r['prev_std']['interaction']:+.3f} (se {r['prev_std']['se']:.3f})"
              f" | AUC {r['auc']['interaction']:+.4f}")
    return s + (" ROBUST" if r["robust"] else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="ml/results")
    args = ap.parse_args()
    results = Path(args.results_dir)
    out: dict = {"_meta": {"logit_clip": EPS, "bound": BOUND, "t1_bucket": T1_BUCKET,
                           "t1_min_windows": T1_MIN_WINDOWS}}
    for task, sub, model in SOURCES:
        cells, excluded = load(results, task, sub, model)
        if not cells:
            continue
        anchor = ANCHOR[task]
        a_cell = cells.get(frozenset(config_passes(anchor)))
        pi_ref = a_cell.get("prev") if (task == "t3" and a_cell) else None
        pl = placebo(task, cells)
        rep_sd = pl["rep_sd"] if pl else 0.0
        entry = {"configs": sorted(v["config"] for v in cells.values()), "excluded": excluded,
                 "pi_ref": pi_ref, "placebo": pl,
                 "prevalence": {v["config"]: v["prev"] for v in cells.values() if "prev" in v},
                 "t3_cells": {v["config"]: _t3_cell_summary(v) for v in cells.values() if "t3" in v},
                 "interactions": interactions(task, cells, pi_ref, rep_sd),
                 "full_additivity": additivity(task, cells, anchor, pi_ref, rep_sd),
                 "chain": chain(cells)}
        out[f"{task}/{model}"] = entry
        for c, why in excluded.items():
            print(f"[e5] {task}/{model} excluded {c}: {why}", flush=True)
        if pl:
            for p in pl["pairs"]:
                print(f"[e5] {task}/{model} placebo {p['configs'][1]} - {p['configs'][0]}: "
                      f"{p['delta']:+.3f} (seed se {p['se']:.3f}, z {p['z']:+.1f})", flush=True)
            print(f"[e5] {task}/{model} replicate SD per cell {rep_sd:.3f}", flush=True)
        for r in entry["interactions"]:
            eff = (f" (effects {r['effect_A']:+.3f} / {r['effect_B']:+.3f})" if "effect_A" in r else "")
            print(f"[e5] {task}/{model} {r['kind']:9s} {r['A']}x{r['B']} | {r['S']}{eff}: {_fmt(r)}",
                  flush=True)
        fa = entry["full_additivity"]
        if fa:
            print(f"[e5] {task}/{model} full {fa['s_full']:.3f} vs additive {fa['additive_prediction']:.3f}"
                  f" (dev {fa['deviation']:+.3f}, se {fa['se']:.3f}); logit-additive "
                  f"{fa['logit_additive_prediction']:.3f} (logit dev {fa['logit_deviation']:+.2f}, se "
                  f"{fa['logit_se']:.2f}); programs +{fa['programs']['n_pos']}/-{fa['programs']['n_neg']}"
                  + (f"; prev-std dev {fa['prev_std']['interaction']:+.3f} (se {fa['prev_std']['se']:.3f})"
                     if "prev_std" in fa else ""), flush=True)
        for r in entry["chain"]:
            mg = "" if r["marginal"] is None else f" marginal {r['marginal']:+.3f}"
            print(f"[e5] {task}/{model} chain {r['config']}: {r['score']:.3f} (se {r['se']:.3f}){mg}",
                  flush=True)
    write_json(results / "analysis" / "interactions.json", out)


if __name__ == "__main__":
    main()
