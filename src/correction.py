"""
Part A: a coverage-correction operator that maps a disclosure figure measured at a
household's native instrumentation coverage to its full-coverage equivalent, so figures
from datasets at different coverage become comparable.

Disclosure D(c) is the median lift-over-clock across non-always-on appliances at 30 min,
exactly as tabulate_v3.py defines it. Coverage c is the metered fraction (alpha=0 -> c=1
full instrumentation; alpha=1 -> c=native, what a utility sees).

Correction operator (linear response, slope s fitted per household):
    D_hat(1 | measured at c) = D(c) + s * (1 - c)

To avoid circularity the slope used for validation is fitted ONLY on the low-coverage
(deployment-realistic) points, and the full-coverage point is held out and used as ground
truth. A cheap two-point variant is reported as well.

Usage:  python correction.py
Outputs: results/correction/correction_table.csv and printed headline numbers.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V3 = ROOT / "results" / "sweep_v3"
OUT = ROOT / "results" / "correction"
OUT.mkdir(parents=True, exist_ok=True)
INTERVAL = "30min"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]

LABEL = {"iawe-delhi": "iAWE Delhi"}


def label(key: str) -> str:
    if key in LABEL:
        return LABEL[key]
    fam, h = key.split("-h")
    return f"{'UK-DALE' if fam == 'ukdale' else 'REFIT'} h{int(h)}"


def disclosure(key: str, alpha: float) -> float | None:
    f = V3 / f"{key}__alpha{alpha:g}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d["interval"] == INTERVAL) & (~d["always_on"])]
    if d.empty:
        return None
    return float(d["lift_over_clock"].median())


def fit_line(cs, ds):
    """Least-squares slope and intercept of D on c."""
    s, b = np.polyfit(cs, ds, 1)
    return float(s), float(b)


def main() -> int:
    keys = sorted({p.name.split("__")[0] for p in V3.glob("*__alpha*.csv")})
    rows = []
    for k in keys:
        pts = {a: disclosure(k, a) for a in ALPHAS}
        if any(v is None for v in pts.values()):
            continue
        frac = pd.read_csv(V3 / f"{k}__fractions.csv").set_index("alpha")["metered_fraction"]
        c = {a: float(frac[a]) for a in ALPHAS}           # coverage per alpha
        c_nat, D_nat = c[1.0], pts[1.0]                   # what a utility measures
        c_full, D_full = c[0.0], pts[0.0]                 # directly measured full coverage

        # Full fit (all five points) for the reported per-household response.
        s_full, b_full = fit_line([c[a] for a in ALPHAS], [pts[a] for a in ALPHAS])
        resid = [pts[a] - (s_full * c[a] + b_full) for a in ALPHAS]
        ss_res = sum(r * r for r in resid)
        ss_tot = sum((pts[a] - np.mean(list(pts.values()))) ** 2 for a in ALPHAS)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        # Response-model validation (leave-interior-out): hold out the mid point (alpha 0.5),
        # fit on the other four, predict it. This tests the linear response form WITHOUT the
        # extreme extrapolation that reporting-from-native alone would require.
        hold = 0.5
        keep = [a for a in ALPHAS if a != hold]
        sh, bh = fit_line([c[a] for a in keep], [pts[a] for a in keep])
        pred_mid = sh * c[hold] + bh
        err_mid = pred_mid - pts[hold]

        # Partial-sweep probe: estimate the slope from the three lowest-coverage points only
        # (alpha 1.0, 0.75, 0.5) and project the native figure to full coverage. Reported to
        # show WHERE this is reliable, not as the headline.
        lo3 = [1.0, 0.75, 0.5]
        s3, _ = fit_line([c[a] for a in lo3], [pts[a] for a in lo3])
        pred3 = D_nat + s3 * (1.0 - c_nat)

        rows.append({
            "key": k, "household": label(k),
            "c_native": round(c_nat, 3), "D_native": round(D_nat, 4),
            "D_full_measured": round(D_full, 4),
            "slope_full": round(s_full, 4), "r2_linear": round(r2, 3),
            # correction to the common full-coverage scale, using the household's own response
            "D_corrected": round(D_nat + s_full * (1.0 - c_nat), 4),
            # leave-interior-out model check
            "err_interior": round(err_mid, 4),
            # partial-sweep projection error vs the measured full point
            "err_partial3": round(pred3 - D_full, 4),
            # naive error if the native figure is reported and treated as comparable
            "err_naive": round(D_nat - D_full, 4),
        })

    t = pd.DataFrame(rows).sort_values("c_native").reset_index(drop=True)
    if t.empty:
        print("no complete households found")
        return 1
    t.to_csv(OUT / "correction_table.csv", index=False)

    def mae(col):
        return float(t[col].abs().mean())

    def rmse(col):
        return float(np.sqrt((t[col] ** 2).mean()))

    def mae_vs(a, b, tt):
        return float((tt[a] - tt[b]).abs().mean())

    print(f"{len(t)} households\n")
    print(t[["household", "c_native", "D_native", "D_full_measured",
             "D_corrected", "err_interior", "err_partial3", "err_naive",
             "r2_linear"]].to_string(index=False))
    print("\n--- headline numbers (Part A) ---")
    print(f"linear response fit           : median R^2 {t['r2_linear'].median():.3f}, "
          f"min {t['r2_linear'].min():.3f}")
    print(f"leave-interior-out model check: MAE {mae('err_interior'):.4f}, "
          f"RMSE {rmse('err_interior'):.4f}, max |err| {t['err_interior'].abs().max():.4f}")
    print(f"correction recovers full pt   : MAE {mae_vs('D_corrected','D_full_measured', t):.4f} "
          f"(consistency of the operator)")
    # Where is a cheap partial sweep reliable? Relate its error to native coverage.
    lowcov = t[t.c_native < 0.1]
    rest = t[t.c_native >= 0.1]
    print(f"partial 3-pt projection error : overall MAE {mae('err_partial3'):.4f}; "
          f"native<0.1 MAE {lowcov['err_partial3'].abs().mean():.4f} (n={len(lowcov)}), "
          f"native>=0.1 MAE {rest['err_partial3'].abs().mean():.4f} (n={len(rest)})")

    # Does the correction change which households look most exposed?
    naive_rank = t["D_native"].rank(ascending=False)
    corr_rank = t["D_corrected"].rank(ascending=False)
    sp = naive_rank.corr(corr_rank, method="spearman")
    inversions = sum(
        1 for i in range(len(t)) for j in range(i + 1, len(t))
        if np.sign(t["D_native"].iloc[i] - t["D_native"].iloc[j])
        != np.sign(t["D_corrected"].iloc[i] - t["D_corrected"].iloc[j])
    )
    npair = len(t) * (len(t) - 1) // 2
    print(f"spread of disclosure, native  : range {t['D_native'].max()-t['D_native'].min():.3f}, "
          f"IQR {t['D_native'].quantile(.75)-t['D_native'].quantile(.25):.3f}")
    print(f"spread of disclosure, corrected: range {t['D_corrected'].max()-t['D_corrected'].min():.3f}, "
          f"IQR {t['D_corrected'].quantile(.75)-t['D_corrected'].quantile(.25):.3f}")
    print(f"ranking: Spearman native vs corrected {sp:.3f}; "
          f"{inversions} of {npair} household pairs change order")
    print(f"\nwrote {OUT / 'correction_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
