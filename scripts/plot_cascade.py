"""Cascade cost-accuracy Pareto + game-market risk-coverage, from stored result JSONs.

Two panels for the deployment story (Section eval):
  (A) cost vs MCC -- the single judge, the round-robin council, and the cascade swept over its
      escalation threshold, on the thesis and complex sets. Cost is expected model calls per item
      (single = 1, council = 3, cascade = 1 + 3 * escalation_fraction).
  (B) risk-coverage for the stake-weighted market -- accuracy over the highest-confidence coverage
      fraction (abstaining on the low-stake tail).

Reads the newest results/<config>_<set>_*.json. Re-run after the full experiment to refresh.
Output: diagrams/fig_cascade_pareto.png
"""
import glob
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETS = ["thesis", "complex"]
COL = {"thesis": "#3E6DB5", "complex": "#7B5EA8"}


def latest(pattern):
    fs = [x for x in glob.glob(pattern) if "metrics" not in x]
    return sorted(fs)[-1] if fs else None


def load(path):
    obj = json.load(open(path))
    recs = {}
    for r in obj["results"]:
        v = r.get("verdict", {}) or {}
        label, pred = r.get("label"), v.get("verdict")
        if label not in ("correct", "incorrect") or pred not in ("correct", "incorrect"):
            continue
        try:
            conf = max(0.0, min(1.0, float(v.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0
        recs[r["id"]] = {"label": label, "pred": pred, "conf": conf}
    return recs


def mcc(recs):
    tp = fp = fn = tn = 0
    for r in recs:
        ti, pi = r["label"] == "incorrect", r["pred"] == "incorrect"
        if ti and pi:
            tp += 1
        elif pi:
            fp += 1
        elif ti:
            fn += 1
        else:
            tn += 1
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


def cascade_curve(base, council, council_calls=3.0):
    ids = [i for i in base if i in council]
    confs = sorted({base[i]["conf"] for i in ids})
    taus = [0.0] + [(a + b) / 2 for a, b in zip(confs, confs[1:])] + [1.01]
    pts = []
    for tau in taus:
        combined = [(council[i] if base[i]["conf"] < tau else base[i]) for i in ids]
        frac = sum(1 for i in ids if base[i]["conf"] < tau) / len(ids)
        pts.append((1.0 + frac * council_calls, mcc(combined)))
    # sort by cost so the line is monotone-ish on the x-axis
    return sorted(set(pts))


def risk_coverage(council):
    rs = sorted(council.values(), key=lambda r: -r["conf"])
    out = []
    for cov in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]:
        k = max(1, int(round(cov * len(rs))))
        acc = sum(1 for r in rs[:k] if r["pred"] == r["label"]) / k
        out.append((cov, acc))
    return out


fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0))

for s in SETS:
    fS, fRR, fGM = (latest(f"results/single_{s}_*[0-9Z].json"),
                    latest(f"results/round_robin_{s}_*[0-9Z].json"),
                    latest(f"results/game_market_{s}_*[0-9Z].json"))
    if not (fS and fRR and fGM):
        print(f"skip {s}: missing result file")
        continue
    S, RR, GM = load(fS), load(fRR), load(fGM)
    c = COL[s]
    # Panel A: cascade curve + endpoints
    curve = cascade_curve(S, RR)
    xs, ys = zip(*curve)
    axA.plot(xs, ys, "-", color=c, lw=1.6, alpha=0.85, label=f"cascade ({s})")
    axA.scatter([1.0], [mcc(list(S.values()))], color=c, marker="o", s=42, zorder=5)
    axA.scatter([3.0], [mcc(list(RR.values()))], color=c, marker="s", s=42, zorder=5)
    # Panel B: risk-coverage
    rc = risk_coverage(GM)
    xs2, ys2 = zip(*rc)
    axB.plot([x * 100 for x in xs2], ys2, "-o", color=c, lw=1.6, ms=4, label=s)

axA.set_xlabel("expected model calls / item")
axA.set_ylabel("MCC")
axA.set_title("(a) cascade cost vs accuracy", fontsize=10)
axA.grid(True, alpha=0.25)
axA.legend(fontsize=7, loc="lower right")
axA.annotate("single", (1.0, axA.get_ylim()[0]), fontsize=7, ha="center", va="bottom", color="#555")
axA.annotate("council", (3.0, axA.get_ylim()[0]), fontsize=7, ha="center", va="bottom", color="#555")

axB.set_xlabel("coverage (%)")
axB.set_ylabel("accuracy on covered")
axB.set_title("(b) market risk-coverage", fontsize=10)
axB.grid(True, alpha=0.25)
axB.legend(fontsize=7, loc="lower left")

fig.tight_layout()
fig.savefig("diagrams/fig_cascade_pareto.png", dpi=170, bbox_inches="tight")
print("wrote diagrams/fig_cascade_pareto.png")
