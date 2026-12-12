"""Apply the pre-registered E9 decision rule (docs/11, E9, revision 5) to functional_L3{,_val}.json.
usage: python e9_rule.py <results/analysis dir> [protocol]"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
proto = sys.argv[2] if len(sys.argv) > 2 else "heldout"
S = {"test": json.loads((d / "functional_L3.json").read_text()),
     "val": json.loads((d / "functional_L3_val.json").read_text())}
for sp, j in S.items():
    assert j["repair"]["spans"] is True, f"{sp}: span move off"
ARMS = ("repair", "verify")
PAIRS = [("junk+opaque+flatten+encode", "junk+opaque+flatten", "E (pre-registered)"),
         ("junk", "plain", "J"), ("junk+opaque", "junk", "O"), ("junk+opaque+flatten", "junk+opaque", "F"),
         ("full", "junk+opaque+flatten+encode", "full vs J+O+F+E"), ("full_extended", "full", "subst"),
         ("flatten", "plain", "F alone"), ("permute", "plain", "P alone")]


def t(sp, c, arm):
    x = dict(S[sp]["configs"][c]["tradeoff"][arm][proto])
    for k, v in list(x.items()):
        if k != "trials_quantiles" and isinstance(v, list) and len(v) == 2:
            x[k] = v[0]
    return x


print(f"protocol {proto}\n")
print(f"{'config':28s} {'split':5s} {'arm':7s} {'cc@5%':>6s} {'ccPur':>6s} {'ccStp':>6s} {'out':>6s} "
      f"{'pur':>6s} {'verif':>6s} {'tr p50/p90/max':>16s} {'atLim':>6s}")
for c in S["test"]["configs"]:
    for sp in S:
        for arm in ARMS + ("sweep:keep_all", "sweep:0.5"):
            x = t(sp, c, arm)
            q = x.get("trials_quantiles")
            print(f"{c:28s} {sp:5s} {arm[:7]:7s} {x['clean_correct@0.05']:6.3f} "
                  f"{x.get('clean_correct_purity@0.05', float('nan')):6.3f} "
                  f"{x.get('clean_correct_steps@0.05', float('nan')):6.3f} {x['output_accuracy']:6.3f} "
                  f"{x.get('inserted_share_of_kept', float('nan')):6.3f} {x.get('verified', float('nan')):6.3f} "
                  f"{('/'.join(f'{v:.0f}' for v in q) if q else '-'):>16s} {x.get('trials_at_limit', float('nan')):6.3f}")
    print()

print("\nDecision rule")
for X, B, name in PAIRS:
    deny = {}
    cost = {}
    for meas in ("clean_correct@0.05", "clean_correct_purity@0.05"):
        dn = True
        within = True
        for sp in S:
            for arm in ARMS:
                bx, bb = t(sp, X, arm), t(sp, B, arm)
                if not bx[meas] <= 0.5 * bb[meas]:
                    dn = False
                if abs(bx[meas] - bb[meas]) > 0.10:
                    within = False
                if meas == "clean_correct@0.05":
                    for prog, pb in bb["per_program"].items():
                        if pb["clean_correct@0.05"] > 0 and not (
                                bx["per_program"][prog]["clean_correct@0.05"] < pb["clean_correct@0.05"]):
                            dn = False
        deny[meas] = dn
        med2 = all(t(sp, X, "repair")["trials_quantiles"][0] >= 2 * t(sp, B, "repair")["trials_quantiles"][0]
                   and t(sp, X, "repair")["trials_quantiles"][0] > t(sp, B, "repair")["trials_quantiles"][0]
                   for sp in S)
        cost[meas] = within and med2
    verdict = ("DENIES" if all(deny.values()) else "RAISES COST" if all(cost.values()) else
               "measure-dependent" if any(deny.values()) or any(cost.values()) else "no effect claimed")
    print(f"{name:22s} X={X:28s} B={B:28s} deny={deny} cost={cost} -> {verdict}")
    for sp in S:
        for arm in ARMS:
            bx, bb = t(sp, X, arm), t(sp, B, arm)
            pp = {p: (round(bb["per_program"][p]["clean_correct@0.05"], 2), round(v["clean_correct@0.05"], 2))
                  for p, v in bx["per_program"].items()}
            print(f"    {sp:4s} {arm:6s} cc {bb['clean_correct@0.05']:.3f}->{bx['clean_correct@0.05']:.3f} "
                  f"pur {bb['clean_correct_purity@0.05']:.3f}->{bx['clean_correct_purity@0.05']:.3f} "
                  f"med {bb['trials_quantiles'][0]:.0f}->{bx['trials_quantiles'][0]:.0f} per-prog(B,X) {pp}")
