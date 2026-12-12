"""Apply the revision-7 decision rule (docs/11, E9 (7)). Usage: python e9r7_rule.py <analysis dir>"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
V = {"test": json.loads((d / "functional_budget_L3_verify.json").read_text()),
     "val": json.loads((d / "functional_budget_L3_val_verify.json").read_text())}
R6 = {"test": json.loads((d / "functional_budget_L3.json").read_text()),
      "val": json.loads((d / "functional_budget_L3_val.json").read_text())}
CAPS = V["test"]["caps"]
PTS = V["test"]["verify_points"]


def share(r):
    return r["inserted_kept"] / r["inserted"] if r["inserted"] else 0.0


def purity(r):
    k = r["inserted_kept"] + r["needed"] - r["needed_removed"]
    return r["inserted_kept"] / k if k else 0.0


MEAS = {"site": share, "purity": purity}


def recs(src, sp, c, arm, pt):
    return [r for r in src[sp]["configs"][c]["records"]
            if r.get("arm", "repair") == arm and r["cap"] == pt and r["proto"] == "heldout"]


def cc(rs, f, seeds):
    v = []
    for s in seeds:
        x = [r for r in rs if r["seed"] == s]
        v.append(sum(r["ok"] for r in x if f(r) <= 0.05) / sum(r["n"] for r in x))
    return sum(v) / len(v)


def pp(rs, f, seeds):
    out = {}
    for p in sorted({r["program"] for r in rs}):
        v = []
        for s in seeds:
            x = [r for r in rs if r["seed"] == s and r["program"] == p]
            v.append(sum(r["ok"] for r in x if f(r) <= 0.05) / max(sum(r["n"] for r in x), 1))
        out[p] = sum(v) / len(v)
    return out


def cut(rs, arm):
    if arm == "repair":
        return sum(r["at_limit"] for r in rs) / len(rs)
    return sum(r["at_limit"] or r["repair_at_limit"] for r in rs) / len(rs)


def verdict(src, X, B, arm, pts, meas, seeds):
    f = MEAS[meas]
    C, C1, P0 = pts[-1], pts[-2], pts[0]
    v = {sp: {"x": {p: cc(recs(src, sp, X, arm, p), f, seeds) for p in pts},
              "b": {p: cc(recs(src, sp, B, arm, p), f, seeds) for p in pts},
              "ppx": pp(recs(src, sp, X, arm, C), f, seeds), "ppb": pp(recs(src, sp, B, arm, C), f, seeds),
              "cutx": cut(recs(src, sp, X, arm, C), arm)} for sp in ("test", "val")}
    S = ("test", "val")
    if any(v[sp]["b"][C] < 0.10 for sp in S):
        res = "undefined (B<0.10)"
    elif (all(v[sp]["x"][C] <= 0.5 * v[sp]["b"][C] for sp in S)
          and all(v[sp]["ppx"][p] < v[sp]["ppb"][p] for sp in S for p in v[sp]["ppb"] if v[sp]["ppb"][p] > 0)
          and all(v[sp]["x"][C] - v[sp]["x"][C1] < 0.05 for sp in S)
          and all(v[sp]["cutx"] <= 0.10 for sp in S)):
        res = "DENIES up to C"
    elif all(abs(v[sp]["x"][p] - v[sp]["b"][p]) <= 0.10 for sp in S for p in pts):
        res = "no effect"
    elif all(abs(v[sp]["x"][C] - v[sp]["b"][C]) <= 0.10 for sp in S) and \
            not all(abs(v[sp]["x"][P0] - v[sp]["b"][P0]) <= 0.10 for sp in S):
        res = "RAISES COST"
    elif any(v[sp]["x"][C] < v[sp]["b"][C] - 0.10 for sp in S):
        res = "partial" + (" unresolved" if any(v[sp]["cutx"] > 0.10 for sp in S) else "")
    else:
        res = "other (X above B?)"
    meanb = sum(v[sp]["b"][C] for sp in S) / 2
    return res, meanb, v


E = ("junk+opaque+flatten+encode", "junk+opaque+flatten")
print("Primary pair E (J+O+F+E vs J+O+F), heldout, seeds 1-3")
final = {}
for meas in ("site", "purity"):
    out = {}
    for arm, pts in (("repair", CAPS), ("verify", PTS)):
        res, meanb, v = verdict(V, *E, arm, pts, meas, [1, 2, 3])
        out[arm] = (res, meanb)
        print(f"  [{meas:6s}] {arm:6s} -> {res:22s} meanB(C)={meanb:.3f}")
        for sp in ("test", "val"):
            print(f"      {sp}: X " + " ".join(f"{v[sp]['x'][p]:.3f}" for p in pts) + " | B "
                  + " ".join(f"{v[sp]['b'][p]:.3f}" for p in pts) + f" | X cut at C {v[sp]['cutx']:.2f}"
                  + f" | per-prog (B,X) {{{', '.join(f'{k}: ({v[sp]['ppb'][k]:.2f},{v[sp]['ppx'][k]:.2f})' for k in v[sp]['ppb'])}}}")
    strong = max(out, key=lambda a: out[a][1])
    final[meas] = (strong, out[strong][0])
    print(f"  => {meas}: stronger attacker = {strong} -> {out[strong][0]}")
print(f"\nE overall: {final}")

print("\nSecondary pairs (repair arm, seed 1, revision-6 data)")
for X, B in (("full", "junk+opaque+flatten+encode"), ("full_extended", "full")):
    for meas in ("site", "purity"):
        res, meanb, v = verdict(R6, X, B, "repair", CAPS, meas, [1])
        print(f"  {X} vs {B} [{meas}] -> {res}; " + "; ".join(
            f"{sp}: X {' '.join(f'{v[sp]['x'][p]:.3f}' for p in CAPS)} | B {' '.join(f'{v[sp]['b'][p]:.3f}' for p in CAPS)} cutX {v[sp]['cutx']:.2f}"
            for sp in ("test", "val")))
# integrity: repair curve of the verify run equals revision 6
for sp in ("test", "val"):
    for c in E:
        a = V[sp]["configs"][c]["curve"]
        b = R6[sp]["configs"][c]["curve"]
        same = all({k: x for k, x in a[cap][p].items() if k != "per_program"} ==
                   {k: x for k, x in b[cap][p].items() if k != "per_program"} for cap in a for p in a[cap])
        print(f"integrity repair curve {sp} {c}: {'identical' if same else 'DIFFERENT'}")
