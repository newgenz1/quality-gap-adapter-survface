"""Conditional decision-boundary slices for the frozen symmetric quality-gap adapter.

ANALYTICAL ILLUSTRATION of an already-fitted model.  Nothing is refitted and no
threshold is reselected: weights, preprocessor and operating thresholds are read
from frozen artefacts produced by earlier locked runs.

Purpose.  The adapter applies one scalar threshold tau to its own score, so the
manuscript states it is not a pair-specific adaptive-threshold algorithm.  This
figure shows the complementary fact: because quality features enter the score,
a fixed tau on the score corresponds to a quality-dependent threshold on cosine
similarity.  Panel (a) sweeps cosine similarity at several absolute
brightness-gap levels; panel (b) summarises the implied cosine threshold for
brightness gap and for pair-mean blur.

Feature construction while sweeping cosine similarity s:

  exact identities (L2-normalised D-dimensional embeddings; algebra, not fits)
      embedding_l2_distance  = sqrt(2 - 2 s)
      embedding_product_mean = s / D

  empirical, conditioned on s (rolling median over calibration rows in the slice)
      embedding_abs_diff_mean / _std / _max, embedding_product_std

  derived from the above and the slice's blur level
      similarity_x_log_pair_blur_mean = s * log1p(blur)
      l2_x_log_pair_blur_mean         = sqrt(2 - 2 s) * log1p(blur)

  held at the within-slice calibration median
      every remaining quality mean and absolute gap

Curves are drawn only over the 1st-99th percentile of cosine similarity actually
observed inside each slice.  Crossings are counted numerically; a slice with zero
or several crossings is reported as such and never forced into a single
"effective cosine threshold".
"""

from __future__ import annotations

import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.symmetric_quality_gap_exploratory import FIT_DIR, prepare_gap_rows  # noqa: E402

MODEL_PATH = ROOT / "research/outputs/mdpi_r1_13d_interaction_control_v1/15D_with_gaps_model.json"
THRESHOLD_CSV = ROOT / "research/outputs/mdpi_r1_13d_interaction_control_v1/frozen_thresholds.csv"
EMBEDDINGS = FIT_DIR / "test_embeddings.npy"
OUT = ROOT / "research/outputs/conditional_decision_boundary_r1_v1"

METHOD = "15D_with_gaps"
PRIMARY_TARGET = 0.01
TARGETS = (0.01, 0.005)
GRID = 4000
SUPPORT_PCT = (1.0, 99.0)
BAND_HALFWIDTH_PCT = 10.0
WINDOW_FRAC = 0.10
WINDOW_MIN = 150

PANEL_A_FEATURE = "pair_brightness_abs_gap"
PANEL_A_PCTS = (10.0, 25.0, 50.0, 75.0)
SUMMARY_SERIES = (
    ("pair_brightness_abs_gap", "absolute brightness gap  $|l_a-l_b|$"),
    ("pair_blur_mean", "pair-mean blur  $\\bar{b}$"),
)
SUMMARY_PCTS = (10.0, 25.0, 50.0, 75.0, 90.0)

EXACT_FROM_S = ("embedding_l2_distance", "embedding_product_mean")
EMPIRICAL_GIVEN_S = (
    "embedding_abs_diff_mean",
    "embedding_abs_diff_std",
    "embedding_abs_diff_max",
    "embedding_product_std",
)


def load_thresholds() -> dict[float, float]:
    out: dict[float, float] = {}
    with THRESHOLD_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["model"] == METHOD:
                out[float(row["target"])] = float(row["score_threshold"])
    missing = [t for t in TARGETS if t not in out]
    if missing:
        raise SystemExit(f"no frozen threshold for {METHOD} at {missing}")
    return out


def rolling_median(s_src: np.ndarray, y_src: np.ndarray, s_q: np.ndarray) -> np.ndarray:
    ok = np.isfinite(s_src) & np.isfinite(y_src)
    s_src, y_src = s_src[ok], y_src[ok]
    order = np.argsort(s_src)
    ss, yy = s_src[order], y_src[order]
    n = ss.size
    if n == 0:
        raise SystemExit("empty source for rolling median")
    width = min(n, max(WINDOW_MIN, int(WINDOW_FRAC * n)))
    half = width // 2
    centres = np.searchsorted(ss, s_q)
    out = np.empty(s_q.size, dtype=float)
    for i, c in enumerate(centres):
        lo = max(0, min(int(c) - half, n - width))
        out[i] = float(np.median(yy[lo:lo + width]))
    return out


def crossings(s_grid: np.ndarray, p: np.ndarray, tau: float) -> list[float]:
    d = p - tau
    idx = np.nonzero(np.diff(np.sign(d)) != 0)[0]
    hits = []
    for i in idx:
        d0, d1 = d[i], d[i + 1]
        hits.append(float(s_grid[i] if d1 == d0
                          else s_grid[i] + d0 / (d0 - d1) * (s_grid[i + 1] - s_grid[i])))
    return hits


class Slicer:
    def __init__(self, table, names, transforms, means, scales, weights, intercept, dim):
        self.t, self.names, self.tr = table, names, transforms
        self.mu, self.sd, self.w, self.b, self.dim = means, scales, weights, intercept, dim
        self.s_cal = table["similarity_score"]

    def curve(self, feature: str, pct: float):
        col = self.t[feature]
        value = float(np.nanpercentile(col, pct))
        lo, hi = np.nanpercentile(col, [max(0.0, pct - BAND_HALFWIDTH_PCT),
                                        min(100.0, pct + BAND_HALFWIDTH_PCT)])
        mask = np.isfinite(col) & (col >= lo) & (col <= hi)
        s_lo, s_hi = np.nanpercentile(self.s_cal[mask], list(SUPPORT_PCT))
        s = np.linspace(s_lo, s_hi, GRID)

        built: dict[str, np.ndarray] = {}
        for n in self.names:
            built[n] = np.full(GRID, float(np.nanmedian(self.t[n][mask])))
        built["similarity_score"] = s
        built["embedding_l2_distance"] = np.sqrt(np.clip(2.0 - 2.0 * s, 0.0, None))
        built["embedding_product_mean"] = s / self.dim
        for n in EMPIRICAL_GIVEN_S:
            built[n] = rolling_median(self.s_cal[mask], self.t[n][mask], s)
        built[feature] = np.full(GRID, value)
        blur = built["pair_blur_mean"][0]
        log_b = math.log1p(max(blur, 0.0))
        built["similarity_x_log_pair_blur_mean"] = s * log_b
        built["l2_x_log_pair_blur_mean"] = built["embedding_l2_distance"] * log_b

        raw = np.column_stack([built[n] for n in self.names])
        for j, n in enumerate(self.names):
            if self.tr[n] == "log1p":
                raw[:, j] = np.log1p(np.clip(raw[:, j], 0.0, None))
        z = (raw - self.mu) / self.sd
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ self.w + self.b, -50.0, 50.0)))
        return {"s": s, "p": p, "value": value, "band": (float(lo), float(hi)),
                "n": int(mask.sum()), "support": (float(s_lo), float(s_hi))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    pre = model["preprocessor"]
    names = pre["feature_names"]
    taus = load_thresholds()
    dim = int(np.load(EMBEDDINGS, mmap_mode="r").shape[1])

    rows = [r for r in prepare_gap_rows(FIT_DIR, "test", split_override="dev")
            if r.processed and not math.isnan(r.score)]
    table = {n: np.asarray([r.features.get(n, np.nan) for r in rows], float) for n in names}

    s_cal = table["similarity_score"]
    checks = {
        "embedding_dim": dim,
        "n_calibration_pairs": len(rows),
        "max_abs_err_l2_vs_sqrt_2_minus_2s":
            float(np.nanmax(np.abs(table["embedding_l2_distance"]
                                   - np.sqrt(np.clip(2 - 2 * s_cal, 0, None))))),
        "max_abs_err_product_mean_vs_s_over_dim":
            float(np.nanmax(np.abs(table["embedding_product_mean"] - s_cal / dim))),
    }
    print(json.dumps(checks, indent=2))

    sl = Slicer(table, names, pre["transforms"], np.asarray(pre["means"]),
                np.asarray(pre["scales"]), np.asarray(model["weights"]),
                float(model["intercept"]), dim)

    records: list[dict] = []

    plt.rcParams.update({
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=300)
    ramp = ["#0072BD", "#4DBEEE", "#D95319", "#A2142F"]

    # ---- panel (a) ----------------------------------------------------------
    for k, pct in enumerate(PANEL_A_PCTS):
        c = sl.curve(PANEL_A_FEATURE, pct)
        colour = ramp[k % len(ramp)]
        axA.plot(c["s"], c["p"], color=colour, lw=1.1,
                 label=f"|\u0394l| = {c['value']:.0f}  (p{pct:.0f})")
        for target in TARGETS:
            tau = taus[target]
            hits = crossings(c["s"], c["p"], tau)
            records.append({
                "panel": "a", "slice_feature": PANEL_A_FEATURE, "percentile": pct,
                "slice_value": round(c["value"], 4),
                "band_low": round(c["band"][0], 4), "band_high": round(c["band"][1], 4),
                "slice_pairs": c["n"], "development_fmr_target": target,
                "frozen_tau": tau,
                "cosine_support_low": round(c["support"][0], 6),
                "cosine_support_high": round(c["support"][1], 6),
                "n_crossings": len(hits),
                "cosine_crossing": round(hits[0], 6) if len(hits) == 1 else "",
                "all_crossings": ";".join(f"{h:.6f}" for h in hits),
                "p_min": round(float(c["p"].min()), 6),
                "p_max": round(float(c["p"].max()), 6),
            })
            if len(hits) == 1 and target == PRIMARY_TARGET:
                axA.plot(hits, [tau], "o", ms=4.5, color=colour,
                         mec="black", mew=0.7, zorder=6)

    axA.axhline(taus[PRIMARY_TARGET], color="#555555", ls="--", lw=0.8,
                label=rf"frozen $\tau$ = {taus[PRIMARY_TARGET]:.3f}")
    axA.set_xlabel(r"Cosine similarity, $s$")
    axA.set_ylabel(r"Adapter score, $p_{\mathrm{same}}$")
    axA.set_title("Conditional slices by brightness-gap profile", fontsize=10.5, pad=6)
    axA.legend(fontsize=8, loc="lower right", frameon=True, borderpad=0.4,
               handlelength=1.8, labelspacing=0.35)
    axA.set_ylim(0.0, 1.0)

    # ---- panel (b): only real crossings; gaps left as NaN -------------------
    tau = taus[PRIMARY_TARGET]
    series_style = [("#0072BD", "o"), ("#D95319", "s")]
    for (feature, label), (col, mk) in zip(SUMMARY_SERIES, series_style):
        xs, ys = [], []
        for pct in SUMMARY_PCTS:
            c = sl.curve(feature, pct)
            hits = crossings(c["s"], c["p"], tau)
            if feature != PANEL_A_FEATURE or pct not in PANEL_A_PCTS:
                records.append({
                    "panel": "b", "slice_feature": feature, "percentile": pct,
                    "slice_value": round(c["value"], 4),
                    "band_low": round(c["band"][0], 4), "band_high": round(c["band"][1], 4),
                    "slice_pairs": c["n"], "development_fmr_target": PRIMARY_TARGET,
                    "frozen_tau": tau,
                    "cosine_support_low": round(c["support"][0], 6),
                    "cosine_support_high": round(c["support"][1], 6),
                    "n_crossings": len(hits),
                    "cosine_crossing": round(hits[0], 6) if len(hits) == 1 else "",
                    "all_crossings": ";".join(f"{h:.6f}" for h in hits),
                    "p_min": round(float(c["p"].min()), 6),
                    "p_max": round(float(c["p"].max()), 6),
                })
            xs.append(pct)
            ys.append(hits[0] if len(hits) == 1 else float("nan"))
        short = ("Brightness-gap profile" if "brightness" in feature
                 else "Pair-mean blur profile")
        axB.plot(xs, ys, marker=mk, color=col, lw=1.1, ms=4.5, label=short)

    axB.set_xlabel("Quality percentile on calibration pairs")
    axB.set_ylabel(r"Cosine crossing, $s^{*}$")
    axB.set_title(r"Conditional cosine crossing, $s^{*}$", fontsize=10.5, pad=6)
    axB.set_xticks(list(SUMMARY_PCTS))
    axB.set_xlim(2, 98)
    axB.set_ylim(0.45, 0.68)
    axB.legend(fontsize=8, loc="lower right", frameon=True, borderpad=0.4,
               handlelength=1.8, labelspacing=0.35)

    fig.tight_layout(rect=(0, 0.085, 1, 1))
    for ax, tag in ((axA, "(a)"), (axB, "(b)")):
        box = ax.get_position()
        fig.text(box.x0 + box.width / 2, 0.018, tag,
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    png = OUT / "conditional_decision_boundary_r1.png"
    pdf = OUT / "conditional_decision_boundary_r1.pdf"
    fig.savefig(png); fig.savefig(pdf); plt.close(fig)

    with (OUT / "crossings.csv").open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        wtr.writeheader(); wtr.writerows(records)

    weight_rank = sorted(zip(names, model["weights"]), key=lambda t: -abs(t[1]))
    (OUT / "manifest.json").write_text(json.dumps({
        "analysis_id": "conditional_decision_boundary_r1_v1",
        "status": "analytical illustration of a frozen model; nothing refitted, no threshold reselected",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(MODEL_PATH),
        "threshold_source": str(THRESHOLD_CSV),
        "method": METHOD,
        "calibration_rows": str(FIT_DIR / "test_*"),
        "identity_checks": checks,
        "exact_from_cosine": list(EXACT_FROM_S),
        "empirical_conditional_on_cosine": list(EMPIRICAL_GIVEN_S),
        "panel_a_slice_feature": PANEL_A_FEATURE,
        "panel_a_percentiles": list(PANEL_A_PCTS),
        "panel_b_series": [f for f, _ in SUMMARY_SERIES],
        "panel_b_percentiles": list(SUMMARY_PCTS),
        "band_halfwidth_percentile_points": BAND_HALFWIDTH_PCT,
        "cosine_support_percentiles": list(SUPPORT_PCT),
        "standardized_weights_by_magnitude": [[n, round(v, 6)] for n, v in weight_rank],
        "outputs": [png.name, pdf.name, "crossings.csv"],
    }, indent=2), encoding="utf-8")

    print()
    for r in records:
        if r["development_fmr_target"] == PRIMARY_TARGET:
            print(f"[{r['panel']}] {r['slice_feature']:<26} p{r['percentile']:<4.0f} "
                  f"val={r['slice_value']:>9.2f}  cross={r['n_crossings']}  "
                  f"s*={r['cosine_crossing'] or '-'}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
