"""
Clipped-residual check for Section 3.3 (current pipeline, sweep_v3 settings, T = 1800 s).

Builds the q = 1 reconstruction with the residual clipped at zero, R+ = max(P_agg - P_met, 0),
measures how far its mean overshoots the true aggregate, runs the protocol on it, and compares
per-appliance disclosure with the signed-residual sweep at q = 1 (results/sweep_v3/<key>__alpha1.csv).
Output: results/clip_check/<key>__clipped.csv and summary.csv
Usage:  python clip_check.py [key ...]   (default iawe-delhi)
"""
import sys
from pathlib import Path

import pandas as pd

from privacy_curve import House, sweep
from sweep_all import MAX_DAYS, households

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "clip_check"
OUT.mkdir(parents=True, exist_ok=True)
V3 = ROOT / "results" / "sweep_v3"


def main(keys):
    jobs, rows = households(), []
    for key in keys:
        h = jobs[key][0]()
        end = h.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
        h = House(h.dataset, h.house_id, h.aggregate.loc[:end], h.appliances.loc[:end])
        base = h.aggregate
        metered = h.appliances.sum(axis=1, min_count=1).reindex(base.index)
        signed = (metered + (base - metered)).dropna()
        clipped = (metered + (base - metered).clip(lower=0)).dropna()
        out = OUT / f"{key}__clipped.csv"
        if not out.exists():
            sweep(House(h.dataset, f"{key}_clipped", clipped, h.appliances), intervals=["30min"],
                  checkpoint=out)
        c = pd.read_csv(out); c = c[(c.interval == "30min") & (~c.always_on)]
        s = pd.read_csv(V3 / f"{key}__alpha1.csv"); s = s[(s.interval == "30min") & (~s.always_on)]
        m = c.merge(s, on="appliance", suffixes=("_clip", "_signed"))
        m["D_diff"] = m.lift_over_clock_clip - m.lift_over_clock_signed
        m[["appliance", "lift_over_clock_signed", "lift_over_clock_clip", "D_diff",
           "significant_signed", "significant_clip"]].to_csv(OUT / f"{key}__compare.csv", index=False)
        idx = signed.index.intersection(clipped.index)
        rows.append({
            "key": key,
            "agg_mean_true_W": float(base.loc[idx].mean()),
            "agg_mean_clipped_W": float(clipped.loc[idx].mean()),
            "overshoot_pct": float(100 * (clipped.loc[idx].mean() / base.loc[idx].mean() - 1)),
            "share_samples_clipped": float(((base - metered) < 0).loc[idx].mean()),
            "n_appliances": len(m),
            "max_abs_D_diff": float(m.D_diff.abs().max()),
            "disclosed_signed": int(m.significant_signed.sum()),
            "disclosed_clipped": int(m.significant_clip.sum()),
            "changed": ";".join(m[m.significant_signed != m.significant_clip].appliance),
        })
        print(rows[-1], flush=True)
        print(m[["appliance", "lift_over_clock_signed", "lift_over_clock_clip",
                 "significant_signed", "significant_clip"]].round(4).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["iawe-delhi"])
