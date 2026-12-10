"""
Part B analysis: does a Laplace meter defense's apparent protection depend on coverage?

For each subset household and privacy budget epsilon, protection at a coverage level is
    P(c) = D_baseline(c) - D_defended(c)
where D is the median lift-over-clock across non-always-on appliances at 30 min. The
baseline comes from results/sweep_v3/ (undefended), the defended run from results/defense/.

The question is whether P measured at the household's native (reported) coverage equals P
at full coverage. If not, a defense evaluated on a dataset at an unreported coverage gives a
protection figure that does not transfer, which is the coverage-controlled-benchmarking
point. The A-correction is then used to report protection at a common full-coverage scale.

Usage:  python defense_analyze.py [--noclip]
Outputs: results/defense/protection_table.csv and printed headline numbers.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V3 = ROOT / "results" / "sweep_v3"
DEF = ROOT / "results" / "defense"
INTERVAL = "30min"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
EPSILONS = [1.0, 0.3, 0.1]
SUBSET = ["refit-h12", "ukdale-h03", "refit-h08", "iawe-delhi",
          "refit-h03", "refit-h10", "refit-h21", "ukdale-h05"]

# --noclip: the standard (unclipped) Laplace mechanism at five budgets, results/defense_noclip
import sys  # noqa: E402
if "--noclip" in sys.argv:
    DEF = ROOT / "results" / "defense_noclip"
    EPSILONS = [10.0, 3.0, 1.0, 0.3, 0.1]


def D_of(path: Path) -> float | None:
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d = d[(d["interval"] == INTERVAL) & (~d["always_on"])]
    return float(d["lift_over_clock"].median()) if not d.empty else None


def main() -> int:
    rows = []
    for key in SUBSET:
        fracf = V3 / f"{key}__fractions.csv"
        if not fracf.exists():
            print(f"  {key}: no fractions, skipping")
            continue
        frac = pd.read_csv(fracf).set_index("alpha")["metered_fraction"]
        for a in ALPHAS:
            base = D_of(V3 / f"{key}__alpha{a:g}.csv")
            if base is None:
                continue
            for eps in EPSILONS:
                dfd = D_of(DEF / f"{key}__alpha{a:g}__eps{eps:g}.csv")
                if dfd is None:
                    continue
                rows.append({
                    "key": key, "alpha": a, "coverage": round(float(frac[a]), 3),
                    "epsilon": eps, "D_base": round(base, 4),
                    "D_def": round(dfd, 4), "protection": round(base - dfd, 4),
                })
    t = pd.DataFrame(rows)
    if t.empty:
        print("no defense results yet - run defense.py first")
        return 1
    t.to_csv(DEF / "protection_table.csv", index=False)

    print(f"{t['key'].nunique()} households, {len(t)} (coverage,epsilon) points\n")
    # Protection at native (coverage == min alpha-grid coverage, i.e. alpha=1) vs full (alpha=0).
    print("--- protection at native vs full coverage, per epsilon ---")
    for eps in EPSILONS:
        sub = t[t.epsilon == eps]
        nat = sub[sub.alpha == 1.0].set_index("key")["protection"]
        full = sub[sub.alpha == 0.0].set_index("key")["protection"]
        common = nat.index.intersection(full.index)
        if len(common) == 0:
            continue
        diff = (full[common] - nat[common]).abs()
        print(f"  eps={eps}: protection native mean {nat[common].mean():+.4f}, "
              f"full mean {full[common].mean():+.4f}; "
              f"mean |full-native| {diff.mean():.4f}, max {diff.max():.4f}")
    # Does protection correlate with coverage within households (is it coverage-dependent)?
    print("\n--- within-household correlation of protection with coverage ---")
    for eps in EPSILONS:
        cors = []
        for key in SUBSET:
            s = t[(t.key == key) & (t.epsilon == eps)]
            if len(s) >= 3 and s["coverage"].nunique() >= 3:
                cors.append(s["protection"].corr(s["coverage"]))
        cors = [c for c in cors if pd.notna(c)]
        if cors:
            print(f"  eps={eps}: mean Pearson(protection, coverage) = {np.mean(cors):+.3f} "
                  f"over {len(cors)} households  (|r|>0.3 in "
                  f"{sum(abs(c) > 0.3 for c in cors)})")
    # Headline: how wrong is a protection figure reported at an uncontrolled coverage?
    print("\n--- headline (Part B) ---")
    allnat = t[t.alpha == 1.0].set_index(["key", "epsilon"])["protection"]
    allfull = t[t.alpha == 0.0].set_index(["key", "epsilon"])["protection"]
    common = allnat.index.intersection(allfull.index)
    gap = (allfull[common] - allnat[common]).abs()
    print(f"  mean |protection(full) - protection(native)| = {gap.mean():.4f}")
    print(f"  max  |protection(full) - protection(native)| = {gap.max():.4f}")
    rel = (gap / allnat[common].abs().replace(0, np.nan)).dropna()
    if len(rel):
        print(f"  median relative misstatement at native coverage = {rel.median()*100:.0f}%")
    print(f"\nwrote {DEF / 'protection_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
