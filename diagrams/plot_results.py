"""
Generate all result diagrams for the SLM Council thesis experiment.
Run from repo root: python diagrams/plot_results.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = Path(__file__).parent
RESULTS = Path("results")

# ── Load data ──────────────────────────────────────────────────────────────────

# (display name, metrics-key, result-file prefix). Figures include whichever strategies actually
# have a result file in results/ (the LATEST one per prefix), so new runs appear automatically —
# including single_hq (less-quantized baseline) and the real fine-tuned model.
_REGISTRY = [
    ("Single",      "single",      "single_thesis"),
    ("Single-Q8",   "single_hq",   "single_hq_thesis"),
    ("Finetuned",   "finetuned",   "finetuned_thesis"),
    ("Round-Robin", "round_robin", "round_robin_thesis"),
    ("Game-Debate", "game_debate", "game_debate_thesis"),
    ("Game-Market", "game_market", "game_market_thesis"),
]

def _latest_result(prefix: str):
    cands = sorted(p for p in RESULTS.glob(f"{prefix}_*.json")
                   if not p.name.endswith(".metrics.json"))
    return cands[-1] if cands else None

with open(RESULTS / "metrics_thesis.json") as f:
    ALL_METRICS = json.load(f)

STRATEGIES: list[str] = []
METRICS_KEY: dict[str, str] = {}
STRATEGY_FILES: dict[str, str] = {}
RAW: dict[str, list] = {}
for _disp, _mkey, _prefix in _REGISTRY:
    _f = _latest_result(_prefix)
    if _f is None or _mkey not in ALL_METRICS:
        continue                       # strategy not run (yet) -> skip cleanly
    STRATEGIES.append(_disp)
    METRICS_KEY[_disp] = _mkey
    STRATEGY_FILES[_disp] = _f.name
    with open(_f) as fh:
        RAW[_disp] = json.load(fh)["results"]

DISPLAY_LABELS = {
    "Single":      "Single\n(Q4)",
    "Single-Q8":   "Single\n(Q8)",
    "Finetuned":   "Finetuned",
    "Round-Robin": "Round-Robin",
    "Game-Debate": "Game-Debate",
    "Game-Market": "Game-Market",
}

def dl(strategy: str) -> str:
    """Display label for a strategy key (falls back to the key itself)."""
    return DISPLAY_LABELS.get(strategy, strategy)

COLORS = {
    "Single":      "#4C72B0",
    "Single-Q8":   "#937860",
    "Finetuned":   "#8172B2",
    "Round-Robin": "#DD8452",
    "Game-Debate": "#55A868",
    "Game-Market": "#C44E52",
}
FAULT_LABELS = {
    "operator_flip":            "Operator\nFlip",
    "wrong_state_reference":    "Wrong\nState",
    "bound_change":             "Bound\nChange",
    "missing_time_bound":       "Missing\nTime-Bd",
    "missing_conjunct":         "Missing\nConjunct",
    "quantifier_swap":          "Quantifier\nSwap",
    "path_quantifier_nesting":  "Path-Q\nNesting",
    "negation":                 "Negation",
    "leadsto_imply":            "Leads-to\n→ Imply",
    "scope_quantifier_swap":    "Scope-Q\nSwap",
}


def N_ITEMS() -> int:
    """Eval-set size, read from the metrics (not hard-coded) so figures track the current run."""
    return next((m(s)["overall"]["n"] for s in STRATEGIES), 0)


def _fault_types() -> list[str]:
    """Fault types actually present in the results (FAULT_LABELS order first, then any extras),
    so figures adapt automatically when fault classes are added/removed."""
    present = set()
    for s in STRATEGIES:
        present |= set(m(s).get("by_fault_type", {}).keys())
    present.discard("none")
    present.discard("")
    ordered = [ft for ft in FAULT_LABELS if ft in present]
    ordered += [ft for ft in sorted(present) if ft not in FAULT_LABELS]
    return ordered


def flabel(ft: str) -> str:
    return FAULT_LABELS.get(ft, ft.replace("_", "\n"))

def _exact(correction: str | None, ground_truth: str | None) -> bool:
    """Return True iff correction exactly matches ground truth (strip + lowercase)."""
    if not correction or not ground_truth:
        return False
    return correction.strip().lower() == ground_truth.strip().lower()


def m(strategy: str) -> dict:
    return ALL_METRICS[METRICS_KEY[strategy]]

def save(fig, name: str):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")

# ── Figure 1 — RQ-B: Main classification metrics comparison ───────────────────

def _yerr(ov: dict, key: str, val: float):
    """Asymmetric error-bar halves from a Wilson *_ci95 entry, or None if absent."""
    ci = ov.get(f"{key}_ci95")
    if not ci or len(ci) != 2:
        return None
    return [max(0.0, val - ci[0]), max(0.0, ci[1] - val)]


def fig_main_metrics():
    # Accuracy + recall are gameable on the class skew, so we show the imbalance-robust companions
    # (balanced accuracy, specificity = recall on the correct class) right next to them. Error bars
    # are Wilson 95% CIs (descriptive small-n uncertainty) where the metric has one.
    metrics_order = ["accuracy", "balanced_accuracy", "recall_incorrect",
                     "specificity", "precision_incorrect", "f1_incorrect"]
    metric_labels = ["Accuracy", "Balanced\nAccuracy", "Recall\n(incorrect)",
                     "Specificity\n(correct)", "Precision\n(incorrect)", "F1\n(incorrect)"]

    x = np.arange(len(metrics_order))
    w = 0.14
    offsets = np.linspace(-(len(STRATEGIES)-1)/2, (len(STRATEGIES)-1)/2, len(STRATEGIES)) * w

    fig, ax = plt.subplots(figsize=(13, 5.8))
    for i, s in enumerate(STRATEGIES):
        ov = m(s)["overall"]
        vals = [ov.get(k, 0.0) for k in metrics_order]
        errs = [_yerr(ov, k, v) for k, v in zip(metrics_order, vals)]
        # build a 2xK yerr array (NaN where no CI -> no bar drawn)
        lo = [e[0] if e else 0.0 for e in errs]
        hi = [e[1] if e else 0.0 for e in errs]
        ax.bar(x + offsets[i], vals, w * 0.9, label=dl(s),
               color=COLORS[s], edgecolor="white", linewidth=0.5,
               yerr=[lo, hi], ecolor="#333", capsize=1.6, error_kw={"elinewidth": 0.7})

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    _vmin = min(m(s)["overall"].get(k, 0.0) for s in STRATEGIES for k in metrics_order)
    ax.set_ylim(min(0.4, _vmin - 0.05), 1.06)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(f"RQ-B — Klassifikationsmetriken aller Konfigurationen (n={N_ITEMS()} Items)\n"
                 "Fehlerbalken = Wilson-95%-KI; balanced acc. & specificity sind skew-robust",
                 fontsize=12, fontweight="bold")
    ax.axhline(1.0, color="grey", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9, ncol=2)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)

    for i, s in enumerate(STRATEGIES):
        vals = [m(s)["overall"].get(k, 0.0) for k in metrics_order]
        for j, v in enumerate(vals):
            ax.text(x[j] + offsets[i], v + 0.004, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6, rotation=90)

    plt.figtext(0.5, -0.02,
                "Single = base qwen3.5:9b Q4_K_M; Single-Q8 = same base, less quantized (Q8_0); "
                "Finetuned = QLoRA judge (Q4_K_M). MCC also in metrics_thesis.json.",
                ha="center", va="top", fontsize=7.5, color="#555")

    fig.tight_layout()
    save(fig, "fig1_main_metrics.png")


# ── Figure 2 — RQ-A: Recall by fault type ─────────────────────────────────────

def fig_recall_by_fault():
    fault_types = _fault_types()
    x = np.arange(len(fault_types))
    w = 0.8 / max(1, len(STRATEGIES))
    offsets = np.linspace(-(len(STRATEGIES)-1)/2, (len(STRATEGIES)-1)/2, len(STRATEGIES)) * w

    fig, ax = plt.subplots(figsize=(max(11, 1.3 * len(fault_types)), 5.8))
    for i, s in enumerate(STRATEGIES):
        bft = m(s)["by_fault_type"]
        vals = [bft.get(ft, {}).get("recall_incorrect", 0) for ft in fault_types]
        lo, hi = [], []
        for ft, v in zip(fault_types, vals):
            ci = bft.get(ft, {}).get("recall_incorrect_ci95")
            lo.append(max(0.0, v - ci[0]) if ci else 0.0)
            hi.append(max(0.0, ci[1] - v) if ci else 0.0)
        ax.bar(x + offsets[i], vals, w * 0.9, label=dl(s),
               color=COLORS[s], edgecolor="white", linewidth=0.5,
               yerr=[lo, hi], ecolor="#333", capsize=1.2, error_kw={"elinewidth": 0.6})

    # per-fault n (same for every strategy) annotated above the cluster -- exposes thin cells
    ref = m(STRATEGIES[0])["by_fault_type"] if STRATEGIES else {}
    xt = [f"{flabel(ft)}\n(n={ref.get(ft, {}).get('n', 0)})" for ft in fault_types]
    ax.set_xticks(x)
    ax.set_xticklabels(xt, fontsize=8.5)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Recall (incorrect)", fontsize=11)
    ax.set_title(f"RQ-A — Recall pro Fehlertyp (n={N_ITEMS()} Items; Fehlerbalken = Wilson-95%-KI)\n"
                 "kleine n -> breite KI: keine Einzelzellen-Aussagen bei n<5",
                 fontsize=12, fontweight="bold")
    ax.axhline(1.0, color="grey", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.9, ncol=2)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig2_recall_by_fault.png")


# ── Figure 3 — Recall & Accuracy by model complexity ─────────────────────────

def fig_by_model():
    models = ["fischer", "train-gate", "firewire"]
    _complex = {"fischer": "einfach", "train-gate": "mittel", "firewire": "komplex"}
    _bm0 = m(STRATEGIES[0])["by_model"] if STRATEGIES else {}
    model_labels = [f"{mod.title()}\n({_complex.get(mod, '')}, n={_bm0.get(mod, {}).get('n', 0)})"
                    for mod in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)

    for ax_idx, metric_key in enumerate(["recall_incorrect", "accuracy"]):
        ax = axes[ax_idx]
        x = np.arange(len(models))
        w = 0.15
        offsets = np.linspace(-(len(STRATEGIES)-1)/2, (len(STRATEGIES)-1)/2, len(STRATEGIES)) * w

        for i, s in enumerate(STRATEGIES):
            bm = m(s)["by_model"]
            vals = [bm.get(mod, {}).get(metric_key, 0) for mod in models]
            ax.bar(x + offsets[i], vals, w * 0.9, label=dl(s),
                   color=COLORS[s], edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(model_labels, fontsize=10)
        ax.set_ylim(0.0, 1.08)   # finetuned-with-reasoning drops to ~0.37 on FireWire; show it
        label = "Recall (incorrect)" if metric_key == "recall_incorrect" else "Accuracy"
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"{label} nach Modell-Komplexität", fontsize=11, fontweight="bold")
        ax.axhline(1.0, color="grey", linewidth=0.7, linestyle="--", alpha=0.6)
        if ax_idx == 1:
            ax.legend(loc="best", fontsize=8, framealpha=0.9)
        ax.yaxis.grid(True, alpha=0.35, linestyle="--")
        ax.set_axisbelow(True)

    fig.suptitle("RQ-A/B — Leistung nach UPPAAL-Modell-Komplexität", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_by_model_complexity.png")


# ── Figure 4 — RQ-C: Correction quality ──────────────────────────────────────

def fig_correction_quality():
    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(STRATEGIES))
    w = 0.35

    exact_vals, plaus_vals, detected_vals = [], [], []
    for s in STRATEGIES:
        cq = m(s)["correction_quality"]
        nd = cq["n_detected_faults"]
        grades = cq.get("grades", {})
        exact = grades.get("exact", 0)
        plaus = grades.get("plausible_different", 0)
        detected_vals.append(nd)
        exact_vals.append(exact)
        plaus_vals.append(plaus)

    bars_exact = ax.bar(x - w/2, exact_vals, w, label="Exakt korrekt",
                        color="#2ecc71", edgecolor="white")
    bars_plaus = ax.bar(x + w/2, plaus_vals, w, label="Plausibel (abweichend)",
                        color="#f39c12", edgecolor="white")

    # overlay total detected as step line
    ax.plot(x, detected_vals, "o--", color="#333", linewidth=1.5,
            label="Faults erkannt (gesamt)", zorder=5)

    for i, (e, p, nd) in enumerate(zip(exact_vals, plaus_vals, detected_vals)):
        ax.text(i - w/2, e + 0.4, str(e), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(i + w/2, p + 0.4, str(p), ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(i, nd + 1.2, str(nd), ha="center", va="bottom", fontsize=8, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels([dl(s) for s in STRATEGIES], fontsize=11)
    ax.set_ylabel("Anzahl Korrekturvorschläge", fontsize=11)
    ax.set_title("RQ-C — Qualität der Korrekturvorschläge\n(bei korrekt erkannten Fehlern)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, 95)
    fig.tight_layout()
    save(fig, "fig4_correction_quality.png")


# ── Figure 5 — Calibration (Brier / ECE) ─────────────────────────────────────

def fig_calibration():
    fig, ax = plt.subplots(figsize=(8, 4.5))

    brier = [m(s)["calibration"]["brier"] for s in STRATEGIES]
    ece   = [m(s)["calibration"]["ece"]   for s in STRATEGIES]

    x = np.arange(len(STRATEGIES))
    w = 0.35
    ax.bar(x - w/2, brier, w, label="Brier Score", color="#4C72B0", edgecolor="white")
    ax.bar(x + w/2, ece,   w, label="ECE",         color="#DD8452", edgecolor="white")

    for i, (b, e) in enumerate(zip(brier, ece)):
        ax.text(i - w/2, b + 0.001, f"{b:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + w/2, e + 0.001, f"{e:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([dl(s) for s in STRATEGIES], fontsize=11)
    ax.set_ylabel("Score (niedriger = besser)", fontsize=11)
    ax.set_title("Confidence-Kalibrierung aller Strategien\n(Brier Score & ECE — game_market nutzt gewichtetes Voting)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(0.22, max(brier + ece) * 1.15))  # finetuned Brier/ECE ~0.41 with reasoning
    fig.tight_layout()
    save(fig, "fig5_calibration.png")


# ── Figure 6 — Confusion matrices (all strategies, one row) ───────────────────

def fig_confusion_matrices():
    fig, axes = plt.subplots(1, len(STRATEGIES), figsize=(16, 3.8))

    for ax, s in zip(axes, STRATEGIES):
        conf = m(s)["overall"]["confusion"]
        tp, fp, fn, tn = conf["tp"], conf["fp"], conf["fn"], conf["tn"]
        matrix = np.array([[tn, fp], [fn, tp]])

        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=N_ITEMS() or 131)

        for i in range(2):
            for j in range(2):
                val = matrix[i, j]
                color = "white" if val > 40 else "black"
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=14, fontweight="bold", color=color)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred:\ncorrect", "Pred:\nincorrect"], fontsize=8.5)
        ax.set_yticklabels(["True:\ncorrect", "True:\nincorrect"], fontsize=8.5)
        ax.set_title(dl(s), fontsize=9, fontweight="bold",
                     color=COLORS[s], pad=6)

    fig.suptitle(f"Konfusionsmatrizen aller Strategien (n={N_ITEMS()})",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "fig6_confusion_matrices.png")


# ── Figure 7 — Precision-Recall trade-off scatter ─────────────────────────────

def fig_precision_recall():
    fig, ax = plt.subplots(figsize=(7, 6))

    for s in STRATEGIES:
        rec = m(s)["overall"]["recall_incorrect"]
        prec = m(s)["overall"]["precision_incorrect"]
        f1 = m(s)["overall"]["f1_incorrect"]
        ax.scatter(rec, prec, s=300, color=COLORS[s], zorder=5, edgecolors="white", linewidth=1.5)
        ax.annotate(f"  {dl(s)}\nF1={f1:.3f}", (rec, prec),
                    fontsize=9, va="center", color=COLORS[s])

    # iso-F1 curves
    f1_vals = [0.85, 0.90, 0.92, 0.94]
    rec_range = np.linspace(0.85, 1.0, 200)
    for fv in f1_vals:
        prec_curve = fv * rec_range / (2 * rec_range - fv)
        mask = prec_curve > 0
        ax.plot(rec_range[mask], prec_curve[mask], ":", color="grey",
                linewidth=0.8, alpha=0.6)
        idx = np.argmin(np.abs(rec_range - 0.87))
        ax.text(rec_range[idx], prec_curve[idx] + 0.002,
                f"F1={fv}", fontsize=7.5, color="grey", alpha=0.8)

    ax.set_xlabel("Recall (incorrect)", fontsize=12)
    ax.set_ylabel("Precision (incorrect)", fontsize=12)
    ax.set_title("Precision-Recall Trade-off\n(Klasse 'incorrect' — sicherheitskritische Leitmetrik)",
                 fontsize=12, fontweight="bold")
    ax.set_xlim(0.5, 1.02)   # finetuned-with-reasoning recall drops to ~0.54
    ax.set_ylim(0.82, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "fig7_precision_recall.png")


# ── Figure 8 — Fallback / parse-error rate ────────────────────────────────────

def fig_robustness():
    fig, ax = plt.subplots(figsize=(8, 4))

    fallback = [m(s)["robustness"]["n_fallback"] for s in STRATEGIES]
    n_total  = [m(s)["robustness"]["n"] for s in STRATEGIES]

    x = np.arange(len(STRATEGIES))
    bars = ax.bar(x, fallback, 0.5, color=[COLORS[s] for s in STRATEGIES],
                  edgecolor="white")

    for i, (fb, n) in enumerate(zip(fallback, n_total)):
        rate = fb / n if n else 0
        ax.text(i, fb + 0.04, f"{fb} ({rate:.1%})", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels([dl(s) for s in STRATEGIES], fontsize=11)
    ax.set_ylabel("Anzahl Fallback-Verdicts\n(JSON-Parse-Fehler)", fontsize=11)
    ax.set_title("Robustheit: Parse-Fehler & Fallbacks pro Strategie\n"
                 "(Fallback = 'incorrect', confidence=0.0 nach 2 Fehlversuchen)",
                 fontsize=11, fontweight="bold")
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(max(fallback, default=0) * 1.3 + 1.5, 5))  # fit configs with >5 fallbacks
    fig.tight_layout()
    save(fig, "fig8_robustness.png")


# ── Figure 9 — Correction Rate by Fault Type and Strategy ────────────────────

def fig_correction_rate_by_fault():
    """Fraction of detected faults that got an exact correction, per strategy × fault type."""
    fault_types = _fault_types()
    x = np.arange(len(fault_types))
    w = 0.15
    offsets = np.linspace(-(len(STRATEGIES) - 1) / 2, (len(STRATEGIES) - 1) / 2, len(STRATEGIES)) * w

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, s in enumerate(STRATEGIES):
        items = RAW[s]
        rates = []
        for ft in fault_types:
            detected = [
                r for r in items
                if r["fault_type"] == ft
                and r["label"] == "incorrect"
                and r["verdict"]["verdict"] == "incorrect"
                and r["verdict"]["confidence"] > 0.0  # exclude fallbacks
            ]
            if detected:
                exact_count = sum(
                    1 for r in detected
                    if _exact(r["verdict"]["correction"], r.get("ground_truth_tctl", ""))
                )
                rates.append(exact_count / len(detected))
            else:
                rates.append(0.0)
        ax.bar(x + offsets[i], rates, w * 0.9, label=dl(s),
               color=COLORS[s], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([flabel(f) for f in fault_types], fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Exakte Korrekturraten (exact / n_detected)", fontsize=11)
    ax.set_title(
        "RQ-C — Korrekturraten nach Fehlertyp und Strategie\n"
        "(Anteil korrekt erkannter Faults mit exaktem Korrekturvorschlag)",
        fontsize=12, fontweight="bold",
    )
    ax.axhline(1.0, color="grey", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig9_correction_rate_by_fault.png")


# ── Figure 10 — Correction Quality vs. Verdict Confidence ─────────────────────

def fig_correction_vs_confidence():
    """Scatter: confidence (X) vs. exact correction (Y) for each correctly-detected fault."""
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axhline(0.5, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)

    for s in STRATEGIES:
        items = RAW[s]
        # correctly detected faults, non-fallback
        subset = [
            r for r in items
            if r["label"] == "incorrect"
            and r["verdict"]["verdict"] == "incorrect"
            and r["verdict"]["confidence"] > 0.0
        ]
        if not subset:
            continue
        confidences = np.array([r["verdict"]["confidence"] for r in subset])
        is_exact = np.array([
            1 if _exact(r["verdict"]["correction"], r.get("ground_truth_tctl", "")) else 0
            for r in subset
        ], dtype=float)
        jitter = rng.uniform(-0.05, 0.05, size=len(is_exact))
        ax.scatter(
            confidences,
            is_exact + jitter,
            label=dl(s),
            color=COLORS[s],
            alpha=0.65,
            s=45,
            edgecolors="white",
            linewidths=0.4,
        )

    ax.set_xlabel("Verdict Confidence", fontsize=11)
    ax.set_ylabel("Exact Correction (1=yes, 0=no)", fontsize=11)
    ax.set_ylim(-0.2, 1.2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0 (nein)", "1 (ja)"], fontsize=10)
    ax.set_title(
        "RQ-C — Korrekturqualität vs. Konfidenz\n"
        "(korrekt erkannte Faults; Jitter ±0.05 zur Sichtbarkeit)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=9, framealpha=0.9)
    ax.xaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig10_correction_vs_confidence.png")


# ── Figure 11 — Multi-Strategy Correction Agreement ───────────────────────────

def fig_correction_agreement():
    """For each fault item: how many strategies agree on the same correction string?"""
    # Exclude "Single-Q8" from the agreement computation: it is the same base model as Single,
    # only less quantized — counting both would double-count one judge and inflate agreement.
    # The genuinely distinct strategies are single, finetuned, round_robin, game_debate,
    # game_market (Single-Q8 is a quantization control, not a separate strategy).
    AGREE_STRATEGIES = [s for s in STRATEGIES if s != "Single-Q8"]
    n_strat = len(AGREE_STRATEGIES)

    # Build per-item data: id -> list of (strategy, correction, is_exact)
    # Index RAW by item id
    all_ids: list[str] = [r["id"] for r in next(iter(RAW.values()))]

    per_item: dict[str, dict] = {}
    for item_id in all_ids:
        # find the entry in any strategy to get ground truth
        ref = next(r for r in next(iter(RAW.values())) if r["id"] == item_id)
        if ref["label"] != "incorrect":
            continue
        gt = ref.get("ground_truth_tctl", "")
        corrections_by_strat: dict[str, str | None] = {}
        for s in AGREE_STRATEGIES:
            r = next((x for x in RAW[s] if x["id"] == item_id), None)
            if r is None:
                continue
            if r["verdict"]["verdict"] == "incorrect":
                corrections_by_strat[s] = r["verdict"]["correction"]
        per_item[item_id] = {"gt": gt, "corrections": corrections_by_strat}

    # For each fault item: find the majority correction and count agreement
    agreement_counts: dict[int, list] = {k: [] for k in range(1, n_strat + 1)}

    for item_id, info in per_item.items():
        corrections = info["corrections"]
        if not corrections:
            continue
        # Find most common correction string (normalised for comparison only)
        correction_values = list(corrections.values())
        # Count how often each unique correction appears (normalised key, original value)
        freq: dict[str, list] = {}
        for c in correction_values:
            norm = (c or "").strip().lower()
            freq.setdefault(norm, []).append(c)
        best_norm = max(freq, key=lambda k: len(freq[k]))
        n_agree = len(freq[best_norm])
        # majority_correction: pick one representative (non-empty preferred)
        majority_correction = next((c for c in freq[best_norm] if c), None)
        gt_exact = _exact(majority_correction, info["gt"])
        agreement_counts[n_agree].append((item_id, gt_exact))

    # Build chart data
    agree_levels = list(range(1, n_strat + 1))
    counts = [len(agreement_counts[k]) for k in agree_levels]
    exact_pct = [
        (sum(1 for _, e in agreement_counts[k] if e) / len(agreement_counts[k]) * 100)
        if agreement_counts[k] else 0.0
        for k in agree_levels
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        agree_levels, counts, color="#4C72B0", edgecolor="white", linewidth=0.7, width=0.6,
    )
    for bar, k, pct in zip(bars, agree_levels, exact_pct):
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.5,
                f"{h}\n({pct:.0f}% exact)",
                ha="center", va="bottom", fontsize=9,
            )

    ax.set_xlabel("Anzahl Strategien mit identischem Korrekturvorschlag", fontsize=11)
    ax.set_ylabel("Anzahl Fault-Items", fontsize=11)
    ax.set_title(
        "RQ-C — Übereinstimmung der Korrekturvorschläge\n"
        "(Wie viele Strategien schlagen dieselbe Korrektur vor?)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xticks(agree_levels)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(counts, default=1) * 1.25 + 2)
    fig.tight_layout()
    save(fig, "fig11_correction_agreement.png")


# ── Figure 12 — RQ-C: Recommender lift (best-of-K vs. top-1) ──────────────────

def fig_bestofk_lift():
    """Exact-correction rate: the single best (top-1) proposal vs. the best of up to 3
    recommender alternatives. The gap is the value the recommender adds for RQ-C."""
    x = np.arange(len(STRATEGIES))
    w = 0.38
    top1 = [m(s)["correction_quality"].get("exact_rate", 0.0) for s in STRATEGIES]
    bok = [m(s)["correction_quality"].get("exact_rate_best_of_k", 0.0) for s in STRATEGIES]

    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar(x - w/2, top1, w, label="Top-1 (realisierbar im Einsatz)", color="#4C72B0", edgecolor="white")
    ax.bar(x + w/2, bok, w, label="Best-of-K (Orakel-Obergrenze, bis zu 3)", color="#2ecc71", edgecolor="white")
    for i, (t, b) in enumerate(zip(top1, bok)):
        ax.text(i - w/2, t + 0.01, f"{t:.2f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + w/2, b + 0.01, f"{b:.2f}", ha="center", va="bottom", fontsize=8.5)
        if b - t > 1e-9:
            ax.annotate(f"+{b - t:.2f}", (i + w/2, b + 0.05), ha="center", fontsize=8,
                        color="#2e7d32", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([dl(s) for s in STRATEGIES], fontsize=11)
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("Exakte Korrekturrate", fontsize=11)
    ax.set_title("RQ-C — Recommender-Lift: Top-1 (real) vs. Best-of-K (Orakel-Obergrenze)\n"
                 "Best-of-K wählt den besten Vorschlag GEGEN die Ground-Truth — im Einsatz nicht verfügbar",
                 fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig12_bestofk_lift.png")


# ── Figure 13 — Highlight localization (does evidence hit the real defect?) ───

def fig_fault_localization():
    """fault_localization_rate: among detected faultgen items, did a suspect/incorrect highlight
    on the candidate hit the actually-mutated token? Overall + by fault type."""
    fault_types = _fault_types()
    x = np.arange(len(fault_types))
    w = 0.15
    offsets = np.linspace(-(len(STRATEGIES)-1)/2, (len(STRATEGIES)-1)/2, len(STRATEGIES)) * w

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, s in enumerate(STRATEGIES):
        bft = m(s).get("highlight_localization", {}).get("by_fault_type", {})
        vals = [bft.get(ft, {}).get("rate", 0.0) for ft in fault_types]
        ax.bar(x + offsets[i], vals, w * 0.9, label=dl(s),
               color=COLORS[s], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([flabel(f) for f in fault_types], fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Fault-Localization-Rate", fontsize=11)
    ax.set_title("RQ-A — Fehler-Lokalisierung via Highlights\n"
                 "(trifft ein 'suspect'-Highlight das real mutierte Token? höher = besser)",
                 fontsize=12, fontweight="bold")
    ax.axhline(1.0, color="grey", linewidth=0.7, linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.35, linestyle="--")
    ax.set_axisbelow(True)

    # overall rate per strategy as a text strip below the title
    overall = "  ".join(
        f"{dl(s).replace(chr(10),' ')}: {m(s).get('highlight_localization',{}).get('fault_localization_rate',0):.2f}"
        for s in STRATEGIES)
    plt.figtext(0.5, -0.02, f"Gesamt (alle Fault-Typen):  {overall}",
                ha="center", va="top", fontsize=7.5, color="#555")
    fig.tight_layout()
    save(fig, "fig13_fault_localization.png")


# ── Run all ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating diagrams …")
    fig_main_metrics()
    fig_recall_by_fault()
    fig_by_model()
    fig_correction_quality()
    fig_calibration()
    fig_confusion_matrices()
    fig_precision_recall()
    fig_robustness()
    fig_correction_rate_by_fault()
    fig_correction_vs_confidence()
    fig_correction_agreement()
    fig_bestofk_lift()
    fig_fault_localization()
    print("Done.")
