"""
Figures for the methodology paper.

Fig 1  the proposed protocol, as a pipeline diagram
Fig 2  disclosure against instrumentation coverage, all households
Fig 3  per-appliance shift from native to equalised coverage

Print journal: single-column width, 300 dpi, and every series carries marker and linestyle as
well as colour so identity survives greyscale printing. Palette is Okabe-Ito, validated at
deltaE 11.0 (deutan) and 25.8 for normal vision against a light surface.
"""

import glob
import os
import re
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
V3 = RESULTS / "sweep_v3"
FIGURES = ROOT / "figures"

COL_1, COL_2 = 3.31, 6.85
INTERVAL = "30min"

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#d9d9d9"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"

# One colour per household. Validated in this order: CVD separation deltaE 9.6 (protan),
# normal-vision 16.4. Two slots sit below 3:1 contrast, which the legend and Table 3 relieve.
# Markers and linestyles carry identity independently, for greyscale print.
H_COLOURS = ["#D55E00", "#CC79A7", "#0072B2", "#009E73", "#E69F00"]

# One style per household, ordered by native coverage so the legend reads bottom-up.
# Keyed to results/sweep_v3 by exact key. The earlier version globbed on a house name,
# which matched across datasets: "house_5" caught both UK-DALE h5 and REFIT h5.
HOUSEHOLDS = [
    ("UK-DALE h3", "ukdale-h03", H_COLOURS[0], "o", "-"),
    ("UK-DALE h4", "ukdale-h04", H_COLOURS[1], "^", "--"),
    ("iAWE Delhi", "iawe-delhi", H_COLOURS[2], "s", "-"),
    ("UK-DALE h2", "ukdale-h02", H_COLOURS[3], "D", "--"),
    ("UK-DALE h5", "ukdale-h05", H_COLOURS[4], "v", "-"),
]


def base_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5,
        "figure.dpi": 300, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    })


def save(fig, stem: str) -> Path:
    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / f"{stem}.pdf"
    for ext in ("pdf", "png", "tif", "eps"):
        fig.savefig(out.with_suffix("." + ext))
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- Fig 1

def figure_framework() -> Path:
    """The protocol as a pipeline: what enters, what is varied, what comes out."""
    base_style()
    fig, ax = plt.subplots(figsize=(COL_2 * 0.78, 3.5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=MUTED, size=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                color=INK, zorder=3, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, color=MUTED):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                     color=color, linewidth=0.9, zorder=1,
                                     shrinkA=1, shrinkB=1))

    # Inputs
    box(0.2, 7.9, 2.5, 1.0, "Aggregate\nmeter signal", fc="#f2f2f2")
    box(0.2, 6.4, 2.5, 1.0, "Submetered\nappliances", fc="#f2f2f2")

    # Stage 1: measure coverage
    box(3.3, 7.15, 2.6, 1.0, "(1) Metered\nfraction", fc="#fdf0e6", ec=ORANGE, bold=True)
    arrow(2.7, 8.4, 3.3, 7.9); arrow(2.7, 6.9, 3.3, 7.3)

    # Stage 2: interpolate coverage
    box(6.5, 7.15, 3.2, 1.0,
        "(2) Coverage sweep\n" + r"agg($\alpha$) = sub + $\alpha$(mains $-$ sub)",
        fc="#fdf0e6", ec=ORANGE, bold=True)
    arrow(5.9, 7.65, 6.5, 7.65)

    # Stage 3: two feature sets
    box(3.3, 4.6, 2.6, 0.95, "Meter features", fc="white")
    box(6.7, 4.6, 3.0, 0.95, "(3) Calendar-only\ncontrol", fc="#e8f2fb", ec=BLUE, bold=True)
    arrow(8.1, 7.15, 8.2, 5.55)
    arrow(7.6, 7.15, 4.6, 5.55)

    # Stage 4: estimation
    box(3.3, 2.9, 6.4, 0.95, "Gradient-boosted trees, folds grouped by calendar day")
    arrow(4.6, 4.6, 4.9, 3.85); arrow(8.2, 4.6, 8.0, 3.85)

    # Stage 5: output
    box(3.3, 1.2, 6.4, 1.0,
        "(4) Disclosure = meter $-$ calendar,\npaired bootstrap 95% CI",
        fc="#e6f5ef", ec=GREEN, bold=True)
    arrow(6.5, 2.9, 6.5, 2.2)

    # Validation note tied to the sweep
    ax.text(9.9, 6.85, r"validated: $\alpha$=1 reproduces the mains", ha="right", va="top",
            fontsize=6, color=ORANGE, style="italic")

    ax.text(0.2, 0.35, "Grey: inputs.  Orange: coverage control.  Blue: routine control.  "
                       "Green: reported quantity.",
            fontsize=6, color=MUTED)
    return save(fig, "fig1_framework")


# --------------------------------------------------------------------------- data

def sweep_table() -> pd.DataFrame:
    """Figure 4 data, read from sweep_v3 by exact key so no glob can cross two households."""
    rows = []
    for label, key, colour, marker, ls in HOUSEHOLDS:
        frac = (pd.read_csv(V3 / f"{key}__fractions.csv")
                .set_index("alpha")["metered_fraction"])
        for path in sorted(V3.glob(f"{key}__alpha*.csv")):
            alpha = float(path.stem.split("__alpha")[1])
            part = pd.read_csv(path)
            part = part[(part["interval"] == INTERVAL) & (~part["always_on"])]
            if part.empty or alpha not in frac.index:
                continue
            rows.append({
                "label": label, "colour": colour, "marker": marker, "ls": ls,
                "metered_fraction": float(frac[alpha]), "n": len(part),
                "disclosed": int(part["significant"].sum()),
                "lift": float(part["lift_over_clock"].median()),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Fig 2

def figure_dose(data: pd.DataFrame) -> Path:
    base_style()
    fig, ax = plt.subplots(figsize=(COL_2 * 0.62, 3.0))

    for label, _, colour, marker, ls in HOUSEHOLDS:
        part = data[data["label"] == label].sort_values("metered_fraction")
        if part.empty:
            continue
        # Fraction of measurable appliances disclosed: comparable across households of
        # different size, which the raw count is not.
        y = part["disclosed"] / part["n"]
        ax.plot(part["metered_fraction"], y, color=colour, marker=marker, ls=ls,
                ms=4, mew=0, lw=1.3, label=f"{label} (n={int(part['n'].iloc[0])})", zorder=3)
        native = part.iloc[0]
        ax.plot(native["metered_fraction"], native["disclosed"] / native["n"],
                marker=marker, ms=8, mfc="none", mec=colour, mew=1.2, zorder=4)

    ax.set_xlabel("Metered fraction of household load")
    ax.set_ylabel("Fraction of appliances disclosed")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.02, 1.05)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=6)
    # Upper-left is the only region free of both the curves and the legend.
    ax.text(0.02, 0.98, "hollow marker = dataset's own coverage", fontsize=6,
            color=MUTED, ha="left", va="top", transform=ax.transAxes)
    return save(fig, "fig2_dose_response")


# --------------------------------------------------------------------------- Fig 3

LABELS = {"air_conditioner_5": "air conditioner 2", "air_conditioner": "air conditioner 1",
          "fridge": "refrigerator", "laptop_computer": "laptop", "water_filter": "water filter",
          "dish_washer": "dishwasher", "laptop2": "laptop 2",
          "washing_machine": "washing machine"}


def figure_shift() -> Path:
    """Per-appliance move from native to equalised coverage, Delhi household."""
    base_style()
    nat = pd.read_csv(RESULTS / "alpha_delhi_1_1_partial.csv")
    eq = pd.read_csv(RESULTS / "alpha_delhi_1_0_partial.csv")
    sel = lambda d: d[(d["interval"] == INTERVAL) & (~d["always_on"])]  # noqa: E731
    merged = sel(nat).merge(sel(eq), on="appliance", suffixes=("_nat", "_eq"))
    merged = merged.sort_values("lift_over_clock_eq")

    fig, ax = plt.subplots(figsize=(COL_1 * 1.35, 0.30 * len(merged) + 0.9))
    for pos, (_, row) in enumerate(merged.iterrows()):
        a, b = row["lift_over_clock_nat"], row["lift_over_clock_eq"]
        ax.annotate("", xy=(b, pos), xytext=(a, pos),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.1,
                                    shrinkA=0, shrinkB=0))
        ax.plot(a, pos, "s", ms=4.5, color=BLUE, mfc="white", mew=1.1, zorder=3)
        ax.plot(b, pos, "s", ms=4.5, color=BLUE, mew=0, zorder=3)

    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_yticks(range(len(merged)))
    ax.set_yticklabels([LABELS.get(a, a.replace("_", " ")) for a in merged["appliance"]])
    ax.set_ylim(-0.7, len(merged) - 0.3)
    ax.set_xlabel("Disclosure (meter $-$ calendar), 1800 s blocks")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], color=BLUE, marker="s", ls="", ms=4.5, mfc="white",
                          mew=1.1, label="native coverage (0.226)"),
               plt.Line2D([], [], color=BLUE, marker="s", ls="", ms=4.5, mew=0,
                          label="equalised coverage (1.000)")]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=6)
    return save(fig, "fig3_coverage_shift")


def main() -> int:
    print("wrote", figure_framework())
    data = sweep_table()
    if data.empty:
        print("no sweep results found")
        return 1
    print(data.groupby("label")["n"].first().to_string())
    print("wrote", figure_dose(data))
    print("wrote", figure_shift())
    print("wrote", figure_coverage_distribution())
    print("wrote", figure_all_households())
    return 0


# --------------------------------------------------------------------------- Fig 2 (survey)

DATASET_STYLE = {
    # Validated trio: CVD separation deltaE 11.0 (deutan), normal-vision 25.8.
    "REFIT": {"color": "#D55E00", "marker": "o"},
    "UK-DALE": {"color": "#0072B2", "marker": "s"},
    "iAWE": {"color": "#009E73", "marker": "D"},
}


def figure_coverage_distribution() -> Path:
    """Metered fraction of every household surveyed, sorted.

    The point is the interleaving: REFIT households, all instrumented with exactly nine
    channels by one team, span nearly the whole range, so coverage cannot be controlled by
    choosing a dataset.
    """
    base_style()
    survey = pd.read_csv(RESULTS / "coverage_survey.csv")
    survey = survey.sort_values("metered_fraction_median").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(COL_2 * 0.66, 0.20 * len(survey) + 0.9))

    for pos, row in survey.iterrows():
        spec = DATASET_STYLE.get(row["dataset"], DATASET_STYLE["REFIT"])
        ax.plot([0, row["metered_fraction_median"]], [pos, pos],
                color=spec["color"], lw=0.8, zorder=1)
        ax.plot(row["metered_fraction_median"], pos, marker=spec["marker"], ms=4.5,
                color=spec["color"], mew=0, zorder=3)

    median = survey["metered_fraction_median"].median()
    ax.axvline(median, color=MUTED, lw=0.9, ls=":", zorder=2)
    ax.annotate(f"median {median:.3f}", xy=(median, len(survey) - 0.5),
                xytext=(3, 0), textcoords="offset points",
                fontsize=6, color=MUTED, va="top")

    ax.set_yticks(range(len(survey)))
    ax.set_yticklabels([f"{r.dataset} {r.house}".replace("house_", "h")
                        .replace("delhi_1", "Delhi") for r in survey.itertuples()], fontsize=6)
    ax.set_ylim(-0.8, len(survey) - 0.2)
    ax.set_xlim(0, 0.88)
    ax.set_xlabel("Metered fraction of household load")

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    handles = [plt.Line2D([], [], color=s["color"], marker=s["marker"], ls="", ms=4.5,
                          mew=0, label=name)
               for name, s in DATASET_STYLE.items()
               if name in set(survey["dataset"])]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=6.5)
    return save(fig, "fig2_coverage_distribution")


# --------------------------------------------------------------------------- Fig 3 (all 25)

def figure_all_households() -> Path:
    """Disclosure at each household's own coverage against disclosure at full coverage.

    Twenty-five dose-response curves on one axis would be unreadable, so this shows the
    endpoints: an arrow per household from its native coverage to equalised coverage. The
    claim is the direction. No household in the present set runs counter to it; the
    annotation for one is kept so that a reversal would show rather than be smoothed away.
    """
    base_style()
    d = pd.read_csv(RESULTS / "sweep_all_households.csv").sort_values("native")

    fig, ax = plt.subplots(figsize=(COL_2 * 0.66, 0.22 * len(d) + 1.0))
    for pos, row in enumerate(d.itertuples()):
        dataset = ("iAWE" if row.household.startswith("iAWE")
                   else "UK-DALE" if row.household.startswith("UK-DALE") else "REFIT")
        spec = DATASET_STYLE[dataset]
        forward = row.D_full >= row.D_nat
        ax.annotate("", xy=(row.D_full, pos), xytext=(row.D_nat, pos),
                    arrowprops=dict(arrowstyle="->", lw=1.0,
                                    color=spec["color"] if forward else "#000000",
                                    shrinkA=0, shrinkB=0))
        ax.plot(row.D_nat, pos, marker=spec["marker"], ms=4, color=spec["color"],
                mfc="white", mew=1.0, zorder=3)
        ax.plot(row.D_full, pos, marker=spec["marker"], ms=4, color=spec["color"],
                mew=0, zorder=3)
        if not forward:
            ax.annotate("counter-example", xy=(row.D_nat, pos), xytext=(8, 0),
                        textcoords="offset points", fontsize=5.5, color="#000000",
                        va="center")

    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([f"{r.household}  ({r.native:.3f})" for r in d.itertuples()],
                       fontsize=5.5)
    ax.set_ylim(-0.8, len(d) - 0.2)
    ax.set_xlabel("Disclosure D (meter $-$ calendar), 1800 s blocks")
    ax.set_ylabel("Household (native metered fraction)", fontsize=7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    handles = [plt.Line2D([], [], color=s["color"], marker=s["marker"], ls="", ms=4,
                          mew=0, label=n)
               for n, s in DATASET_STYLE.items()]
    handles += [
        plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=4, mfc="white", mew=1.0,
                   label="native coverage"),
        plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=4, mew=0,
                   label="full coverage"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=5.5)
    return save(fig, "fig3_all_households")

if __name__ == "__main__":
    raise SystemExit(main())
