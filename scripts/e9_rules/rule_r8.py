"""Apply the revision-8 decision rule (docs/11, E9 (8)). Usage: python rule_r8.py <analysis dir>

Correction after the run (independent review of revision 8, A1): the pre-registered selection of
the attacker per measure (the defined arm with the higher B(C)) can hand the verdict to the arm that
does *worse* on X. The corrected verdict is the least favourable to the defender over every defined
arm ("denies" only if every defined arm gives it). Both are printed, at x = 5 % (the rule) and at
1 % / 10 % (sensitivity)."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
D = {"test": json.loads((d / "functional_budget_L3_dse.json").read_text()),
     "val": json.loads((d / "functional_budget_L3_val_dse.json").read_text())}
V7 = {"test": json.loads((d / "functional_budget_L3_verify.json").read_text()),
      "val": json.loads((d / "functional_budget_L3_val_verify.json").read_text())}
CAPS, PTS = D["test"]["caps"], D["test"]["verify_points"]
S = ("test", "val")


def share(r):
    return r["inserted_kept"] / r["inserted"] if r["inserted"] else 0.0


def purity(r):
    k = r["inserted_kept"] + r["needed"] - r["needed_removed"]
    return r["inserted_kept"] / k if k else 0.0


def recs(sp, c, arm, pt):
    return [r for r in D[sp]["configs"][c]["records"]
            if r.get("arm", "repair") == arm and r["cap"] == pt and r["proto"] == "heldout"]


def cc(rs, f, x=0.05, only_verified=False):  # noqa: D103
    v = []
    for s in (1, 2, 3):
        y = [r for r in rs if r["seed"] == s]
        v.append(sum(r["ok"] for r in y if f(r) <= x and (r["verified"] or not only_verified))
                 / sum(r["n"] for r in y))
    return sum(v) / len(v)


def pp(rs, f, x=0.05):
    out = {}
    for p in sorted({r["program"] for r in rs}):
        v = []
        for s in (1, 2, 3):
            y = [r for r in rs if r["seed"] == s and r["program"] == p]
            v.append(sum(r["ok"] for r in y if f(r) <= x) / max(sum(r["n"] for r in y), 1))
        out[p] = sum(v) / len(v)
    return out


def cut(rs):
    return sum(bool(r["at_limit"]) or bool(r.get("repair_at_limit", False)) for r in rs) / len(rs)


def verdict(X, B, arm, pts, f, x=0.05):
    C, C1, P0 = pts[-1], pts[-2], pts[0]
    v = {sp: {"x": {p: cc(recs(sp, X, arm, p), f, x) for p in pts}, "b": {p: cc(recs(sp, B, arm, p), f, x) for p in pts},
              "ppx": pp(recs(sp, X, arm, C), f, x), "ppb": pp(recs(sp, B, arm, C), f, x),
              "cutx": cut(recs(sp, X, arm, C))} for sp in S}
    if any(v[sp]["b"][C] < 0.10 for sp in S):
        res = "undefined"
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
    return res, sum(v[sp]["b"][C] for sp in S) / 2, v


X, B = "junk+opaque+flatten+encode", "junk+opaque+flatten"
print("Primary pair E (J+O+F+E vs J+O+F), heldout, seeds 1-3")
final = {}
for mn, f in (("site", share), ("purity", purity)):
    out = {}
    for arm, pts in (("repair", CAPS), ("verify", PTS), ("verify_dse", PTS)):
        res, mb, v = verdict(X, B, arm, pts, f)
        out[arm] = (res, mb)
        print(f"  [{mn:6s}] {arm:10s} -> {res:20s} meanB(C)={mb:.3f}")
        for sp in S:
            print(f"      {sp}: X " + " ".join(f"{v[sp]['x'][p]:.3f}" for p in pts) + " | B "
                  + " ".join(f"{v[sp]['b'][p]:.3f}" for p in pts) + f" | cutX(C) {v[sp]['cutx']:.3f} | per-prog (B,X) "
                  + ", ".join(f"{k}: ({v[sp]['ppb'][k]:.2f},{v[sp]['ppx'][k]:.2f})" for k in v[sp]["ppb"]))
    cands = {a: o for a, o in out.items() if a in ("repair", "verify_dse") and o[0] != "undefined"}
    strong = max(cands, key=lambda a: cands[a][1]) if cands else None
    final[mn] = (strong, cands[strong][0] if strong else "undefined")
    print(f"  => {mn}: stronger defined attacker = {strong} -> {final[mn][1]}")
print(f"\nE overall (pre-registered selection): {final}")

RANK = {"no effect": 0, "RAISES COST": 1, "partial": 2, "partial unresolved": 2, "DENIES up to C": 3}
print("\nCorrected selection (least favourable to the defender over the defined arms), by threshold")
for x in (0.01, 0.05, 0.10):
    for mn, f in (("site", share), ("purity", purity)):
        per = {}
        for arm, pts in (("repair", CAPS), ("verify_dse", PTS)):
            res, mb, v = verdict(X, B, arm, pts, f, x)
            per[arm] = (res, round(mb, 3), {sp: round(v[sp]["x"][pts[-1]] / v[sp]["b"][pts[-1]], 2)
                                            if v[sp]["b"][pts[-1]] else None for sp in S})
        defined = {a: o for a, o in per.items() if o[0] != "undefined"}
        old_sel = max(defined, key=lambda a: defined[a][1]) if defined else None
        corr = min(defined.values(), key=lambda o: RANK.get(o[0], 9))[0] if defined else "undefined"
        print(f"  x={x:.2f} {mn:6s}: per arm (verdict, meanB, X/B) {per} | pre-registered -> "
              f"{defined[old_sel][0] if old_sel else 'undefined'} ({old_sel}) | corrected -> {corr}")

print("\nSensitivity (not part of the rule)")
for sp in S:
    for c in (B, X):
        C = PTS[-1]
        rv = recs(sp, c, "verify_dse", C)
        print(f"  {sp} {c:28s} verify_dse purity cc@1% {cc(rv, purity, 0.01):.3f} @5% {cc(rv, purity):.3f} @10% {cc(rv, purity, 0.10):.3f}"
              f" | repair@3200 site cc {cc(recs(sp, c, 'repair', 3200), share):.3f} verified-only {cc(recs(sp, c, 'repair', 3200), share, only_verified=True):.3f}"
              f" | verify_dse site cc {cc(rv, share):.3f}")
        for pt in PTS:
            rv = recs(sp, c, "verify_dse", pt)
            st = {}
            for s in ("repair", "keep_all"):
                y = [r for r in rv if r["start"] == s]
                st[s] = (len(y), sum(purity(r) <= 0.05 for r in y), sum(share(r) <= 0.05 for r in y),
                         sum(bool(r["dse_at_limit"]) for r in y), sum(bool(r["at_limit"]) for r in y),
                         round(sum(r["dse_removed"] for r in y) / max(len(y), 1), 1))
            print(f"     {pt}: (n, pure, site-clean, dse cut, any-stage cut, mean dse removed) {st} cut(any) {cut(rv):.3f}")

print("\nIntegrity")
for sp in S:
    for c in (B, X):
        a = sorted((json.dumps(r, sort_keys=True) for r in D[sp]["configs"][c]["records"] if r.get("arm", "repair") in ("repair", "verify")))
        b = sorted((json.dumps(r, sort_keys=True) for r in V7[sp]["configs"][c]["records"]))
        print(f"  {sp} {c}: repair+verify records identical to revision 7: {a == b} ({len(a)} vs {len(b)})")
