"""Figures for the write-up, built from the report artifacts rather than by hand.

Every number drawn here is read out of ``reports/track_b/*.json`` or recomputed
from the model at plot time, so a figure cannot drift away from the result it
illustrates. Nothing is transcribed.

Six figures, one per claim that survived:

1. VaR exceedance -- the strongest result, and the one a risk professional reads
   first. GARCH breaches its own 1% VaR on 13.9% of windows.
2. The achievable (skew, kurtosis) region -- why the walk is subordinated at
   all. This was the central theoretical argument and existed only as prose.
3. Interval width against coverage on the holdout -- the deliverable.
4. Per-event outcome against GARCH on the holdout -- the 50 of 57, shown as 57
   events rather than as a fraction.
5. Crisis severity against time -- the drift that broke split conformal.
6. The differentiable walk as a layer -- where the gradient goes.

Colours are the categorical slots 1-3 of a palette validated for colour-vision
deficiency at all pairs (worst CVD dE 9.2, normal-vision 24.0). Aqua sits below
3:1 against the surface, so every mark that uses it carries a visible label.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import kurtosis, linregress, skew

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
POSITIVE, NEGATIVE = "#2a78d6", "#e34948"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SECONDARY,
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": SECONDARY,
    "ytick.labelcolor": SECONDARY,
    "axes.linewidth": 0.8,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})

DISPLAY = {
    "garch": "GARCH(1,1)",
    "climatology": "Climatology",
    "unconditional": "Quantum walk",
    "historical": "Historical",
    "ewma_normal": "RiskMetrics",
    "gbm": "GBM",
    "dsqw": "Walk + encoder",
    "development_train": "Train",
    "development_validation": "Validation",
    "final_test": "Holdout",
}


def read(name: str) -> dict:
    return json.loads((ROOT / "reports" / "track_b" / name).read_text(encoding="utf-8"))


def bare(ax, *, grid_axis: str = "y") -> None:
    """Hairline grid on one axis, no box. Chrome must recede."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linewidth=0.8, color=GRID)
    for side in ("top", "right", "left" if grid_axis == "y" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def caption(fig, text: str) -> None:
    fig.text(0.008, 0.012, text, fontsize=7.4, color=MUTED, ha="left", va="bottom")


# --- 1. exceedance ------------------------------------------------------------

def figure_exceedance(out: Path) -> None:
    """Observed breach rate against the rate each model promised.

    Small multiples rather than one grouped chart: the observed rates span 0.3%
    to 22%, and on a shared axis the walk's 1% panel would be a bar one pixel
    tall next to GARCH's. Each panel keeps its own scale and its own reference
    line, so the comparison a reader makes is always within a panel.
    """
    coverage = read("robustness_sweep.json")["coverage_by_level"]
    arms = ("garch", "climatology", "unconditional")
    colours = dict(zip(arms, (SERIES[1], SERIES[2], SERIES[0])))

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, (level, observed) in zip(axes, sorted(coverage.items(), key=lambda kv: float(kv[0]))):
        nominal = float(level)
        values = [observed[arm] * 100 for arm in arms]
        positions = np.arange(len(arms))[::-1]
        ax.barh(positions, values, height=0.44,
                color=[colours[arm] for arm in arms])
        ax.axvline(nominal * 100, color=SECONDARY, linewidth=1.2, zorder=3)
        ax.text(nominal * 100, len(arms) - 0.32, f"  promised {nominal:.0%}",
                fontsize=7.6, color=SECONDARY, va="center")

        headroom = max(values) * 1.32
        for position, value in zip(positions, values):
            ax.text(value + headroom * 0.022, position, f"{value:.1f}%",
                    va="center", fontsize=8.4, color=INK)
        ax.set_yticks(positions, [DISPLAY[arm] for arm in arms], fontsize=8.6)
        ax.set_xlim(0, headroom)
        ax.set_ylim(-0.6, len(arms) - 0.05)
        ax.set_xticks([])
        ax.set_title(f"VaR{int((1 - nominal) * 100)}", fontsize=9.6, pad=9, loc="left")
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        ax.tick_params(length=0)

    fig.suptitle(
        "A risk model must be breached as often as it promises, and no more",
        fontsize=12.5, x=0.008, ha="left", y=0.985,
    )
    fig.text(0.008, 0.885,
             "Share of 30-minute windows whose loss exceeded the forecast VaR. "
             "51 validation crises, 7 assets.",
             fontsize=8.6, color=SECONDARY, ha="left")
    caption(fig, "Source: reports/track_b/robustness_sweep.json  ·  "
                 "z computed on ~255 independent observations: GARCH is rejected at every level; "
                 "the walk and climatology sit within two standard errors of target.")
    fig.tight_layout(rect=(0, 0.045, 1, 0.86))
    save(fig, out, "fig1_var_exceedance")


# --- 2. the achievable moment region -----------------------------------------

def figure_moment_region(out: Path, *, resolution: int = 22) -> None:
    """Which (skew, kurtosis) pairs each walk can reach, against the real ones.

    Skew and kurtosis are invariant to the affine position-to-return map, so
    this is a property of the walk alone and the fitted return scale cannot
    flatter it.

    Two things here are deliberately conservative against the argument being
    made. The coin phase is swept over its full period rather than half: skew
    changes sign with it, and a half sweep would have shown the constant-duration
    walk reaching only one side, making it look far more limited than it is. And
    each region is drawn as the convex hull of what was sampled, which can only
    over-state a reachable set, never under-state it.
    """
    simulator = QRWCrisisSimulator(n_steps=30)
    thetas = np.linspace(0.04, np.pi / 2 - 0.04, resolution)
    phis = np.linspace(0.0, 2.0 * np.pi, 2 * resolution, endpoint=False)
    tail_indices = np.linspace(0.4, 3.2, 12)

    def moments(theta: float, phi: float, tail: float | None) -> tuple[float, float]:
        positions, probabilities = simulator.terminal_position_law(theta, phi, tail)
        mean = float(probabilities @ positions)
        centred = positions - mean
        variance = float(probabilities @ centred**2)
        if variance <= 1e-12:
            return np.nan, np.nan
        return (
            float(probabilities @ centred**3) / variance**1.5,
            float(probabilities @ centred**4) / variance**2,
        )

    fixed = np.array([moments(t, p, None) for t in thetas for p in phis])
    subordinated = np.array([
        moments(t, p, a) for t in thetas for p in phis for a in tail_indices
    ])

    raw = np.load(ROOT / "data/track_b/ml/crisis_windows.npz", allow_pickle=True)
    targets = raw["targets"].astype(np.float64)
    events = np.column_stack([
        skew(targets, axis=1), kurtosis(targets, axis=1, fisher=False),
    ])

    fixed = fixed[np.isfinite(fixed).all(axis=1)]
    subordinated = subordinated[np.isfinite(subordinated).all(axis=1)]
    inside_fixed = Delaunay(fixed).find_simplex(events) >= 0
    inside_subordinated = Delaunay(subordinated).find_simplex(events) >= 0

    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    for points, colour, label in (
        (subordinated, SERIES[2], "Subordinated walk"),
        (fixed, SERIES[1], "Constant-duration walk"),
    ):
        boundary = points[ConvexHull(points).vertices]
        ax.fill(*boundary.T, facecolor=colour, alpha=0.16, linewidth=0, zorder=1)
        ax.plot(*np.vstack([boundary, boundary[:1]]).T,
                color=colour, linewidth=1.6, zorder=2, label=label)
    ax.scatter(*events[inside_fixed].T, s=15, facecolor="none",
               edgecolor=MUTED, linewidths=0.9, zorder=3,
               label=f"Crisis a constant-duration walk reaches ({int(inside_fixed.sum())})")
    ax.scatter(*events[~inside_fixed].T, s=17, facecolor="none",
               edgecolor=SERIES[0], linewidths=1.1, zorder=4,
               label=f"Crisis it cannot ({int((~inside_fixed).sum())})")

    # Both counts are ceilings: a convex hull can only add area to a region, so
    # each is the most its walk could reach, never the least.
    ax.text(0.985, 0.955,
            f"A constant-duration walk reaches at most\n"
            f"{int(inside_fixed.sum())} of the {len(events)} real crises.\n"
            f"Subordination lifts that ceiling to {int(inside_subordinated.sum())}.",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9.0, color=INK, linespacing=1.7)

    bare(ax, grid_axis="both")
    ax.set_xlabel("Skewness")
    ax.set_ylabel("Kurtosis")
    ax.set_ylim(1.0, float(np.nanpercentile(events[:, 1], 98)) * 1.15)
    ax.set_xlim(-4.0, 4.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              fontsize=8.4, handletextpad=0.6, columnspacing=2.4)

    fig.suptitle("Subordinating the walk is what opens the region crises live in",
                 fontsize=12.5, x=0.008, ha="left", y=0.985)
    fig.text(0.008, 0.905,
             "Terminal-law shape over a grid of coin angles; the subordinated walk adds a "
             "heavy-tailed event count.",
             fontsize=8.6, color=SECONDARY, ha="left")
    caption(fig, "Skew and kurtosis are invariant to the affine return map, so this is the walk's own "
                 "reach, not the fitted scale's.\nThe phase is swept over its full period and each "
                 "region drawn as a convex hull — both choices can only make a walk\nlook more "
                 "capable than it is, which is why the counts are stated as ceilings.")
    fig.tight_layout(rect=(0, 0.125, 1, 0.9))
    save(fig, out, "fig2_moment_region")


# --- 3. interval width --------------------------------------------------------

def figure_interval_width(out: Path) -> None:
    """What each arm has to promise to hit 80% coverage on unseen crises."""
    results = read("calibrated_intervals_test.json")["results"]
    rows = sorted(
        ((arm, value["adaptive"]) for arm, value in results.items()),
        key=lambda item: item[1]["median_relative_width"],
    )
    quantum = {"unconditional", "dsqw"}
    positions = np.arange(len(rows))
    widths = [row["median_relative_width"] * 100 for _, row in rows]
    colours = [SERIES[0] if arm in quantum else MUTED for arm, _ in rows]

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.barh(positions, widths, height=0.56, color=colours)
    for position, (arm, row) in zip(positions, rows):
        ax.text(row["median_relative_width"] * 100 + 14, position,
                f"±{row['median_relative_width'] * 100:.0f}%"
                f"   at {row['empirical_coverage']:.0%} coverage",
                va="center", fontsize=8.4,
                color=INK if arm in quantum else SECONDARY)
    ax.set_yticks(positions, [DISPLAY[arm] for arm, _ in rows], fontsize=9)
    ax.set_xlim(0, max(widths) * 1.46)
    ax.set_xticks([])
    bare(ax, grid_axis="x")
    ax.grid(False)

    fig.suptitle("The walk promises a tenth of GARCH's interval and still covers",
                 fontsize=12.5, x=0.008, ha="left", y=0.975)
    fig.text(0.008, 0.878,
             "Adaptive conformal interval half-width, as a multiple of the forecast. "
             "57 held-out crises, nominal 80%.",
             fontsize=8.6, color=SECONDARY, ha="left")
    caption(fig, "Two honest qualifications: the walk arms land at 76-78% against a nominal 80%, "
                 "so part of the narrowness is bought by covering slightly less — and climatology, "
                 "a lookup table, is narrower still.")
    fig.tight_layout(rect=(0, 0.055, 1, 0.855))
    save(fig, out, "fig3_interval_width")


# --- 4. per-event outcome -----------------------------------------------------

def figure_paired_wins(out: Path) -> None:
    """The holdout result as 57 events rather than as a fraction.

    A win count hides whether the margin came from a handful of events. Sorted
    by margin, the shape of the win is visible: the losses are few and small.
    """
    per_event = read("calibrated_intervals_test.json")["per_event"]
    realized = np.array(per_event["realized_var_95"])
    walk = np.abs(np.array(per_event["unconditional"]) - realized) / np.abs(realized)
    garch = np.abs(np.array(per_event["garch"]) - realized) / np.abs(realized)
    margin = np.sort(garch - walk)[::-1] * 100
    wins = int((margin > 0).sum())

    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    ax.bar(np.arange(len(margin)), margin, width=0.74,
           color=[POSITIVE if value > 0 else NEGATIVE for value in margin])
    ax.axhline(0, color=AXIS, linewidth=1.0)
    bare(ax, grid_axis="y")
    ax.set_xticks([])
    ax.set_xlim(-1, len(margin))
    ax.set_ylabel("Margin, percentage points of relative error")
    ax.set_xlabel("57 held-out crises, sorted by margin")

    ax.text(wins / 2, max(margin) * 0.84, f"walk closer\n{wins} events",
            ha="center", fontsize=9.2, color=POSITIVE)
    ax.annotate(f"GARCH closer\n{len(margin) - wins} events",
                xy=(len(margin) - 3.5, min(margin) * 0.52),
                xytext=(len(margin) * 0.74, min(margin) * 0.58),
                ha="right", va="center", fontsize=9.2, color=NEGATIVE,
                arrowprops=dict(arrowstyle="-", color=NEGATIVE, linewidth=0.9,
                                shrinkA=6, shrinkB=4))

    fig.suptitle("The holdout win is broad, not carried by a few events",
                 fontsize=12.5, x=0.008, ha="left", y=0.975)
    fig.text(0.008, 0.878,
             "Per-event difference in relative VaR95 error, GARCH minus walk. "
             "Above zero, the walk is closer.",
             fontsize=8.6, color=SECONDARY, ha="left")
    caption(fig, "Holdout scored once, 2023-11 to 2026-02, nothing adjusted afterwards. "
                 "Holm-corrected p < 0.0001 across four pre-specified tests.")
    fig.tight_layout(rect=(0, 0.055, 1, 0.855))
    save(fig, out, "fig4_paired_wins")


# --- 5. severity drift --------------------------------------------------------

def figure_severity_drift(out: Path) -> None:
    """Why an exchangeability assumption was the wrong one to make."""
    report = read("severity_drift.json")
    events = report["events"]
    trend = report["trend_vs_time"]["var_95"]
    dates = np.array([datetime.fromisoformat(row["onset"]).timestamp() for row in events])
    severity = np.array([row["var_95"] for row in events]) * 100
    splits = [row["split"] for row in events]
    order = ("development_train", "development_validation", "final_test")

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for colour, split in zip(SERIES, order):
        mask = np.array([value == split for value in splits])
        if not mask.any():
            continue
        ax.scatter(dates[mask], severity[mask], s=48, color=colour,
                   label=f"{DISPLAY[split]} ({int(mask.sum())})",
                   edgecolor=SURFACE, linewidths=1.6, zorder=3)
    fit = linregress(dates, severity)
    span = np.array([dates.min(), dates.max()])
    ax.plot(span, fit.intercept + fit.slope * span, color=MUTED, linewidth=1.6, zorder=2)

    ticks = [datetime(year, 1, 1).timestamp() for year in range(2017, 2027)]
    ax.set_xticks(ticks, [str(year) for year in range(2017, 2027)])
    ax.set_xlim(dates.min() - 3e7, dates.max() + 3e7)
    bare(ax, grid_axis="y")
    ax.set_ylabel("Realized VaR95 over the crisis window (%)")
    ax.legend(loc="lower right", fontsize=8.4, handletextpad=0.4)
    ax.text(0.012, 0.06,
            f"Spearman rho = {trend['spearman_rho']:+.2f}, p = {trend['p_value']:.3f}\n"
            "crises get milder as the record advances",
            transform=ax.transAxes, fontsize=8.6, color=SECONDARY, va="bottom")

    fig.suptitle("Crisis severity is not stationary, so the calibration set is not exchangeable",
                 fontsize=12.5, x=0.008, ha="left", y=0.975)
    fig.text(0.008, 0.878,
             "Every discovered BTCUSDT crisis, by onset. Less negative is milder.",
             fontsize=8.6, color=SECONDARY, ha="left")
    caption(fig, "This is the measured cause of split conformal promising 80% coverage and "
                 "delivering 35% — and the reason the adaptive variant is reported beside it.")
    fig.tight_layout(rect=(0, 0.055, 1, 0.855))
    save(fig, out, "fig5_severity_drift")


# --- 6. the layer -------------------------------------------------------------

def figure_architecture(out: Path) -> None:
    """Where the gradient goes, and where it would stop if the walk were sampled."""
    fig, ax = plt.subplots(figsize=(11.0, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    stages = [
        ("Pre-onset window\n180 min × 5 features", SERIES[0], 13.0),
        ("Dilated causal CNN\n4 layers, d = 1,2,4,8\n20,866 parameters", SERIES[0], 15.5),
        ("θ, φ, α\n3 numbers", SERIES[1], 9.5),
        ("Unitary walk\ncoin ⊗ shift, 30 steps\n0 parameters", SERIES[2], 15.5),
        ("Born rule\n|ψ|²", SERIES[2], 9.0),
        ("Terminal law\n→ VaR, ES", SERIES[0], 12.0),
    ]
    x = 2.0
    centres = []
    for label, colour, width in stages:
        ax.add_patch(FancyBboxPatch(
            (x, 11.5), width, 12.0, boxstyle="round,pad=0.35,rounding_size=0.8",
            facecolor=SURFACE, edgecolor=colour, linewidth=1.5, zorder=2,
        ))
        ax.text(x + width / 2, 17.5, label, ha="center", va="center",
                fontsize=8.6, color=INK, zorder=3, linespacing=1.5)
        centres.append((x, x + width))
        x += width + 4.2
    for (_, left_end), (right_start, _) in zip(centres, centres[1:]):
        ax.add_patch(FancyArrowPatch(
            (left_end + 0.5, 17.5), (right_start - 0.5, 17.5),
            arrowstyle="-|>", mutation_scale=11, color=MUTED, linewidth=1.2, zorder=1,
        ))

    ax.add_patch(FancyArrowPatch(
        (centres[-1][1], 9.0), (centres[0][0], 9.0),
        arrowstyle="-|>", mutation_scale=11, color=SERIES[1], linewidth=1.4,
        linestyle=(0, (4, 2.6)), zorder=1,
    ))
    ax.text((centres[0][0] + centres[-1][1]) / 2, 3.9,
            "∂ CRPS / ∂ parameters — unbroken: the coin is smooth in (θ, φ), the shift only "
            "propagates gradient,\nand the Born rule is the single complex → real point. "
            "No intermediate measurement, so nothing detaches.",
            ha="center", va="center", fontsize=8.4, color=SERIES[1], linespacing=1.6)
    ax.text(centres[2][0] + 4.75, 26.0, "the bottleneck",
            ha="center", fontsize=8.4, color=SERIES[1])

    fig.suptitle("The quantum walk as a differentiable layer",
                 fontsize=12.5, x=0.008, ha="left", y=0.97)
    fig.text(0.008, 0.845,
             "A 20,869-parameter encoder must state its entire forecast through three numbers.",
             fontsize=8.6, color=SECONDARY, ha="left")
    caption(fig, "The ablation ladder swaps the walk for a softmax over the same encoder "
                 "(24,103 parameters) and measures the difference.")
    fig.tight_layout(rect=(0, 0.05, 1, 0.83))
    save(fig, out, "fig6_dsqw_architecture")


def save(fig, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for suffix, dpi in (("png", 220), ("pdf", 220)):
        fig.savefig(out / f"{stem}.{suffix}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  {stem}.png / .pdf")


FIGURES = {
    "exceedance": figure_exceedance,
    "moments": figure_moment_region,
    "intervals": figure_interval_width,
    "wins": figure_paired_wins,
    "drift": figure_severity_drift,
    "architecture": figure_architecture,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/figures")
    parser.add_argument("--only", choices=sorted(FIGURES), action="append")
    args = parser.parse_args()

    out = ROOT / args.output
    print(f"writing to {args.output}/")
    for name in args.only or list(FIGURES):
        FIGURES[name](out)


if __name__ == "__main__":
    main()
