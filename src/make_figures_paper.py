"""
Figures for the A+B revision, written to ./figures (the main figures/ folder is untouched).

Fig 1  protocol architecture, left to right, with the coverage correction and defence evaluation
Fig 6  undefended disclosure D and protection G, native -> full coverage, 8 households, budget 0.1

Palette: Okabe-Ito blue/orange, validated (dataviz validate_palette.js, light: all checks pass,
protan dE 21.9, normal 31.2). Native/full carried by open/filled markers as well as position.
"""

import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import make_figures_v2 as M  # noqa: E402  (house style: fonts, colours, save formats)

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, GRID = M.INK, M.MUTED, M.GRID
BLUE, ORANGE = M.BLUE, M.ORANGE


def save(fig, stem):
    for ext in ("pdf", "png", "tif", "eps"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    return OUT / f"{stem}.png"


# --------------------------------------------------------------------------- Fig 1
def figure_architecture():
    M.base_style()
    fig, ax = plt.subplots(figsize=(M.COL_2, 2.75))
    ax.set_xlim(0, 20); ax.set_ylim(0, 8.6); ax.axis("off")

    def stage(x, w, title, fc, ec, dashed=False):
        ax.add_patch(FancyBboxPatch((x, 0.5), w, 7.1, boxstyle="round,pad=0.05,rounding_size=0.25",
                                    facecolor=fc, edgecolor=ec, linewidth=0.9,
                                    linestyle=(0, (4, 2)) if dashed else "-", zorder=0))
        ax.text(x + w / 2, 7.95, title, ha="center", va="center", fontsize=7.2,
                fontweight="bold", color=INK)

    def box(x, y, w, text, h=1.25):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15",
                                    facecolor="white", edgecolor=MUTED, linewidth=0.7, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                color=INK, zorder=3)

    def arrow(x1, y1, x2, y2, tag=None, tx=0.0, ty=0.22):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                     color=MUTED, linewidth=0.8, zorder=1, shrinkA=0, shrinkB=0))
        if tag:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, tag, ha="center", va="center",
                    fontsize=6.2, color=MUTED, style="italic", zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    # stage containers: x, width
    stage(0.1, 3.1, "Inputs", "#f2f2f2", MUTED)
    stage(3.6, 3.9, "Coverage control", "#fdf0e6", ORANGE)
    stage(7.9, 3.7, "Routine control", "#e8f2fb", BLUE)
    stage(12.0, 3.6, "Estimation", "#e6f5ef", M.GREEN)
    stage(16.0, 3.9, "Sweep output", "#f3eef8", "#8e6bb3", dashed=True)

    # Inputs
    box(0.35, 5.0, 2.6, "Aggregate\nmeter signal")
    box(0.35, 2.2, 2.6, "Submetered\nappliances")
    # Coverage control
    box(3.85, 5.0, 3.4, "Metered\nfraction")
    box(3.85, 2.2, 3.4, "Coverage\nsweep")
    ax.text(5.55, 1.35, "endpoint validation at q = 1", ha="center", fontsize=5.8,
            color=ORANGE, style="italic")
    # Routine control
    box(8.15, 5.0, 3.2, "Meter\nfeatures")
    box(8.15, 2.2, 3.2, "Calendar-only\ncontrol")
    # Estimation
    box(12.25, 5.0, 3.1, "Gradient-boosted\ntrees")
    box(12.25, 2.2, 3.1, "Paired\nbootstrap")
    # Sweep output
    box(16.25, 5.0, 3.4, "Coverage\ncorrection")
    box(16.25, 2.2, 3.4, "Defence\nevaluation")

    arrow(2.95, 5.62, 3.85, 5.62)
    arrow(2.95, 2.82, 3.85, 2.82)
    arrow(2.95, 5.3, 3.85, 3.15)
    arrow(5.55, 5.0, 5.55, 3.45, tag="f", tx=0.3, ty=0.0)
    arrow(7.25, 2.82, 8.15, 5.3, tag="P(q)", tx=0.0, ty=0.0)
    arrow(11.35, 5.62, 12.25, 5.62, tag="F(k)", tx=0.0, ty=0.0)
    arrow(11.35, 2.82, 12.25, 5.3, tag="c(k)", tx=0.0, ty=0.0)
    arrow(13.8, 5.0, 13.8, 3.45, tag="BA", tx=0.35, ty=0.0)
    arrow(15.35, 2.82, 16.25, 5.3, tag=r"$D_a$", tx=0.0, ty=0.0)
    arrow(17.95, 5.0, 17.95, 3.45, tag=r"$s_{cov}$", tx=0.45, ty=0.0)
    ax.text(19.65, 0.85, "G(q)", ha="right", fontsize=6.2, color=MUTED, style="italic")
    ax.text(19.65, 6.5, r"$D_{ref}$", ha="right", fontsize=6.2, color=MUTED, style="italic")
    return save(fig, "fig1_architecture")


# --------------------------------------------------------------------------- Fig 6
def figure_defence():
    M.base_style()
    pt = pd.read_csv(ROOT / "results" / "defense_noclip" / "protection_table.csv")
    sw = pd.read_csv(ROOT / "results" / "sweep_all_households.csv").set_index("household")
    e = pt[pt.epsilon == 0.1]
    lab = {"iawe-delhi": "iAWE Delhi"}

    def label(k):
        if k in lab:
            return lab[k]
        fam, h = k.split("-h")
        return f"{'UK-DALE' if fam == 'ukdale' else 'REFIT'} h{int(h)}"

    rows = []
    for k, g in e.groupby("key"):
        nat, full = g[g.alpha == 1.0].iloc[0], g[g.alpha == 0.0].iloc[0]
        L = label(k)
        rows.append((nat.coverage, L, sw.D_nat[L], sw.D_full[L], nat.protection, full.protection))
    rows.sort()
    fig, axes = plt.subplots(1, 2, figsize=(M.COL_2, 2.8), sharey=True)
    ys = range(len(rows))
    for ax, (i0, i1), colour, title in [
            (axes[0], (2, 3), ORANGE, "Undefended disclosure D"),
            (axes[1], (4, 5), BLUE, "Protection G")]:
        for y, r in zip(ys, rows):
            ax.annotate("", xy=(r[i1], y), xytext=(r[i0], y),
                        arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.0,
                                        shrinkA=3, shrinkB=3, mutation_scale=7))
            ax.plot(r[i0], y, "o", ms=5, mfc="white", mec=colour, mew=1.2, zorder=3)
            ax.plot(r[i1], y, "o", ms=5, mfc=colour, mec="white", mew=0.8, zorder=3)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=0)
        ax.grid(axis="x"); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        ax.set_xlabel("median over measurable appliances")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(list(ys))
    axes[0].set_yticklabels([f"{r[1]}  ({r[0]:.3f})" for r in rows])
    axes[0].set_ylabel(r"household (native $f_{win}$)")
    h1, = axes[1].plot([], [], "o", ms=5, mfc="white", mec=INK, mew=1.2, ls="none",
                       label="native coverage (q = 1)")
    h2, = axes[1].plot([], [], "o", ms=5, mfc=INK, mec="white", ls="none",
                       label="full coverage (q = 0)")
    for ax in axes:
        ax.set_xlim(-0.13, 0.43)
    fig.legend(handles=[h1, h2], loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.99, 1.06))
    fig.tight_layout(w_pad=1.2)
    return save(fig, "fig6_defence_protection")


# --------------------------------------------------------------------------- Figs 3-5
def figures_relabelled():
    """Re-render Figs 3-5 from src/make_figures_v2.py with labels matched to the text
    ("native coverage", "full coverage") and the Fig 3 legend moved off the data."""
    src = (ROOT / "src" / "make_figures_v2.py").read_text(encoding="utf-8")
    patches = [
        ("\"hollow marker = dataset's own coverage\"", '"hollow marker = native coverage"'),
        ('label="equalised coverage (1.000)"', 'label="full coverage (1.000)"'),
        ('ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=5.5)',
         'ax.legend(handles=handles, frameon=False, loc="upper center", fontsize=5.5, '
         'ncol=5, bbox_to_anchor=(0.45, -0.07), columnspacing=1.0, handletextpad=0.3)'),
    ]
    for a, b in patches:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    ns = {"__file__": str(ROOT / "src" / "make_figures_v2.py"), "__name__": "relabel"}
    exec(compile(src, "make_figures_v2_relabelled", "exec"), ns)
    ns["FIGURES"] = OUT
    data = ns["sweep_table"]()
    return [ns["figure_dose"](data), ns["figure_shift"](), ns["figure_all_households"]()]


if __name__ == "__main__":
    # Figure 1 is drawn by make_fig1_architecture.py (hand-built vector diagram).
    print(figure_defence())
    print(figures_relabelled())
