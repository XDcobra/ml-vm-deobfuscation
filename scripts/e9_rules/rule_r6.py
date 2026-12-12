"""Apply the revision-6 decision rule (docs/11, E9 (6)) to functional_budget_L3{,_val}.json."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
S = {"test": json.loads((d / "functional_budget_L3.json").read_text()),
     "val": json.loads((d / "functional_budget_L3_val.json").read_text())}
CAPS = S["test"]["caps"]
C = max(CAPS)


def g(v):
    return v[0] if isinstance(v, list) and len(v) == 2 else v


def recs(sp, c, cap, proto, seeds=None):
    return [r for r in S[sp]["configs"][c]["records"]
            if r["cap"] == cap and r["proto"] == proto and (seeds is None or r["seed"] in seeds)]


def purity(r):
    kept = r["inserted_kept"] + r["needed"] - r["needed_removed"]
    return r["inserted_kept"] / kept if kept else 0.0


def share(r):
    return r["inserted_kept"] / r["inserted"] if r["inserted"] else 0.0


def cc(rs, meas, seeds):
    """mean over seeds of clean-correct@5% (site or purity), like aggregate_clean"""
    f = share if meas == "site" else purity
    vals = []
    for s in seeds:
        x = [r for r in rs if r["seed"] == s]
        vals.append(sum(r["ok"] for r in x if f(r) <= 0.05) / sum(r["n"] for r in x))
    return sum(vals) / len(vals)


def per_prog(rs, meas, seeds):
    f = share if meas == "site" else purity
    out = {}
    for p in sorted({r["program"] for r in rs}):
        v = []
        for s in seeds:
            x = [r for r in rs if r["seed"] == s and r["program"] == p]
            v.append(sum(r["ok"] for r in x if f(r) <= 0.05) / max(sum(r["n"] for r in x), 1))
        out[p] = sum(v) / len(v)
    return out


for proto in ("heldout", "few"):
    print(f"\n===== protocol {proto}")
    print(f"{'config':28s} {'sp':4s} " + " ".join(f"{c:>23d}" for c in CAPS))
    print(" " * 34 + "  (cc site / cc purity / verified / cut / median rebuilds)")
    for c in S["test"]["configs"]:
        for sp in S:
            seeds = S[sp]["configs"][c]["seeds"]
            row = []
            for cap in CAPS:
                rs = recs(sp, c, cap, proto)
                e = S[sp]["configs"][c]["curve"][str(cap)][proto]
                row.append(f"{cc(rs, 'site', seeds):.3f}/{cc(rs, 'pur', seeds):.3f}/{g(e['verified']):.2f}/"
                           f"{g(e['trials_at_limit']):.2f}/{e['trials_quantiles'][0]:.0f}")
            print(f"{c:28s} {sp:4s} " + " ".join(f"{x:>23s}" for x in row))
    print("\nDecision rule (revision 6), compared at the same cap, seeds common to both configs")
    for X, B, name in [("junk+opaque+flatten+encode", "junk+opaque+flatten", "E (primary)"),
                       ("full", "junk+opaque+flatten+encode", "P+ (full vs J+O+F+E), seed 1"),
                       ("full_extended", "full", "subst (full_extended vs full), seed 1")]:
        verdicts = {}
        for meas in ("site", "pur"):
            seeds = sorted(set(S["test"]["configs"][X]["seeds"]) & set(S["test"]["configs"][B]["seeds"]))
            v = {}
            for sp in S:
                ccx = {cap: cc(recs(sp, X, cap, proto), meas, seeds) for cap in CAPS}
                ccb = {cap: cc(recs(sp, B, cap, proto), meas, seeds) for cap in CAPS}
                ppx = per_prog(recs(sp, X, C, proto), meas, seeds)
                ppb = per_prog(recs(sp, B, C, proto), meas, seeds)
                v[sp] = dict(ccx=ccx, ccb=ccb, ppx=ppx, ppb=ppb)
            undefined = any(v[sp]["ccb"][C] < 0.10 for sp in S)
            deny = all(v[sp]["ccx"][C] <= 0.5 * v[sp]["ccb"][C] for sp in S) and \
                all(v[sp]["ppx"][p] < v[sp]["ppb"][p] for sp in S for p in v[sp]["ppb"] if v[sp]["ppb"][p] > 0) and \
                all(v[sp]["ccx"][C] - v[sp]["ccx"][C // 2] < 0.05 for sp in S)
            cost = all(abs(v[sp]["ccx"][C] - v[sp]["ccb"][C]) <= 0.10 for sp in S) and \
                not all(abs(v[sp]["ccx"][400] - v[sp]["ccb"][400]) <= 0.10 for sp in S)
            first = None
            for cap in CAPS:
                if all(abs(v[sp]["ccx"][cap] - v[sp]["ccb"][cap]) <= 0.10 for sp in S):
                    first = cap
                    break
            verdict = ("undefined (B<0.10)" if undefined else "DENIES up to C" if deny else
                       "RAISES COST" if cost else "partial, unresolved up to C")
            verdicts[meas] = verdict
            print(f"  {name:40s} [{meas:4s}] seeds {seeds}: " + "; ".join(
                f"{sp}: X {' '.join(f'{v[sp]['ccx'][c]:.3f}' for c in CAPS)} | B "
                f"{' '.join(f'{v[sp]['ccb'][c]:.3f}' for c in CAPS)}" for sp in S)
                  + f" -> {verdict} (first cap within 0.10: {first})")
            if meas == "site":
                for sp in S:
                    print(f"      {sp} per-program at C (B,X): " + str({p: (round(v[sp]['ppb'][p], 2), round(v[sp]['ppx'][p], 2)) for p in v[sp]['ppb']}))
        print(f"  => {name}: site={verdicts['site']} purity={verdicts['pur']}")
