"""
Empirical test of the detectability argument in the proposed methodology.

The argument is that the aggregate reading seen by the adversary is

    x(k, a) = P_a(k) + S_a(k) + a R(k)

where S_a is the summed power of the other submetered appliances and R the unmetered
residual. Separating "appliance a in use" from "not in use" is a two-class problem whose
Fisher discriminability is

    d_a(a) = mu_a / sqrt( Var(S_a) + a^2 Var(R) + 2 a Cov(S_a, R) )

Differentiating in a gives d d/d a proportional to -( a Var(R) + Cov(S_a, R) ), so
detectability falls as coverage falls whenever that bracket is positive, and the rate is set
by Var(R) relative to Var(S_a). Three predictions follow, and this script tests them:

  P1  households with larger Var(R)/Var(S) should show a steeper coverage response
  P2  the response can reverse where Cov(S, R) is sufficiently negative
  P3  the reversal should be visible in the one household that contradicts the trend

Usage:  python theory_check.py
"""

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from loaders import REFIT_ROOT, load_iawe_house, load_refit_house, load_ukdale_house

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GRID = "1min"
MAX_DAYS = 365


def stats(house, label: str) -> dict:
    agg = house.aggregate
    sub = house.appliances.sum(axis=1, min_count=1).reindex(agg.index)
    end = agg.index.min() + pd.Timedelta(days=MAX_DAYS)
    agg, sub = agg.loc[:end], sub.loc[:end]

    resid = agg - sub
    ok = agg.notna() & sub.notna() & (agg > 0)
    s, r = sub[ok], resid[ok]
    if len(s) < 100:
        return {}

    var_s, var_r = float(s.var()), float(r.var())
    cov = float(np.cov(s.to_numpy(), r.to_numpy())[0, 1])
    return {
        "household": label,
        "sd_submetered": round(float(s.std()), 1),
        "sd_residual": round(float(r.std()), 1),
        "var_ratio": round(var_r / var_s, 3) if var_s > 0 else np.nan,
        "cov_S_R": round(cov, 1),
        "corr_S_R": round(cov / (s.std() * r.std()), 3) if s.std() * r.std() > 0 else np.nan,
    }


def main() -> int:
    rows = []
    jobs = [("iAWE Delhi", lambda: load_iawe_house(resample=GRID))]
    for h in ["house_2", "house_3", "house_4", "house_5"]:
        jobs.append((f"UK-DALE {h.replace('house_', 'h')}",
                     lambda h=h: load_ukdale_house(h, resample=GRID)))
    for n in sorted(int(p.stem.replace("House", "")) for p in REFIT_ROOT.glob("House*.csv")):
        jobs.append((f"REFIT h{n}", lambda n=n: load_refit_house(n, resample=GRID)))

    for label, loader in jobs:
        try:
            h = loader()
            s = stats(h, label)
            if s:
                rows.append(s)
                print(f"  {label}: var_ratio {s['var_ratio']}  corr(S,R) {s['corr_S_R']}",
                      flush=True)
            del h
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            print(f"  {label}: FAILED {exc}", flush=True)

    frame = pd.DataFrame(rows)
    sweep = pd.read_csv(RESULTS / "sweep_all_households.csv")
    sweep["household"] = sweep["household"].str.replace("iAWE/delhi_1", "iAWE Delhi")
    sweep["household"] = sweep["household"].str.replace("UK/", "UK-DALE ")
    merged = frame.merge(sweep[["household", "native", "slope", "D_nat", "D_full"]],
                         on="household", how="inner")
    merged.to_csv(RESULTS / "theory_check.csv", index=False)

    print()
    print(merged.to_string(index=False))
    if len(merged) >= 4:
        print()
        print("P1  Spearman(var_ratio, slope)  = %.3f" %
              merged["var_ratio"].corr(merged["slope"], method="spearman"))
        print("    Spearman(corr_S_R, slope)   = %.3f" %
              merged["corr_S_R"].corr(merged["slope"], method="spearman"))
        rev = merged[merged["slope"] < 0]
        print()
        print("P2/P3  households with a reversed response:")
        print(rev[["household", "var_ratio", "corr_S_R", "slope"]].to_string(index=False)
              if not rev.empty else "    none in this sample")
    print(f"\nwrote {RESULTS / 'theory_check.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
