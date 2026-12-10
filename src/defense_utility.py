"""
Utility cost of the Laplace meter defence, at every coverage level and privacy budget.

The defended readings are rebuilt exactly as privacy_curve.build_features makes them:
30-minute means of the coverage-interpolated aggregate, plus Laplace noise of scale
b = 2000 W / epsilon drawn with numpy default_rng(0), clipped at zero. No classifier is run.

Utility is measured against the undefended readings x at the same coverage:
  interval_nmae   mean |x_def - x| / mean x                     (per 30-minute reading)
  bias            (mean x_def - mean x) / mean x                (signed; systematic only when clipped)
  daily_err       median over complete days of |E_def - E| / E  (daily energy)
  billing_err     median over 30-day periods of |E_def - E| / E (billing-period energy)

Output: results/defense/utility.csv

Usage:  python defense_utility.py [--noclip]   (--noclip: results/defense_noclip/utility.csv)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from defense import SENSITIVITY_W, SUBSET
from privacy_curve import House
from sweep_all import ALPHAS, MAX_DAYS, households

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "defense" / "utility.csv"
EPSILONS = [10.0, 3.0, 1.0, 0.3, 0.1]
INTERVAL = "30min"
PER_DAY = 48


def defended(reads: pd.Series, b: float, clip: bool = True) -> pd.Series:
    """Identical to the noise branch of privacy_curve.build_features."""
    rng = np.random.default_rng(0)
    mask = reads.notna()
    out = reads.copy()
    noisy = out[mask] + rng.laplace(0.0, b, int(mask.sum()))
    out[mask] = noisy.clip(lower=0) if clip else noisy
    return out


def period_error(x: pd.Series, xd: pd.Series, rule: str, need: int) -> float:
    ok = x.notna()
    grp_x = x[ok].resample(rule)
    n = grp_x.count()
    ex, ed = grp_x.sum(), xd[ok].resample(rule).sum()
    keep = (n >= need) & (ex > 0)
    if not keep.any():
        return float("nan")
    return float(((ed[keep] - ex[keep]).abs() / ex[keep]).median())


def main() -> int:
    import sys
    clip = "--noclip" not in sys.argv
    out_csv = OUT if clip else ROOT / "results" / "defense_noclip" / "utility.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    jobs = households()
    rows = []
    for key in SUBSET:
        house = jobs[key][0]()
        end = house.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
        house = House(house.dataset, house.house_id,
                      house.aggregate.loc[:end], house.appliances.loc[:end])
        base = house.aggregate
        metered = house.appliances.sum(axis=1, min_count=1).reindex(base.index)
        residual = base - metered
        for alpha in ALPHAS:
            mixed = (metered + alpha * residual).dropna()
            if mixed.empty:
                continue
            x = mixed.resample(INTERVAL).mean()
            mean_x = float(x.mean())
            for eps in EPSILONS:
                b = SENSITIVITY_W / eps
                xd = defended(x, b, clip)
                ok = x.notna()
                rows.append({
                    "key": key, "alpha": alpha, "epsilon": eps, "noise_b_W": b,
                    "mean_read_W": round(mean_x, 1),
                    "interval_nmae": float((xd[ok] - x[ok]).abs().mean() / mean_x),
                    "bias": float((xd[ok].mean() - x[ok].mean()) / mean_x),
                    "daily_err": period_error(x, xd, "1D", PER_DAY),
                    "billing_err": period_error(x, xd, "30D", int(0.9 * 30 * PER_DAY)),
                })
        print(f"  {key} done", flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("wrote", out_csv, len(rows), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
