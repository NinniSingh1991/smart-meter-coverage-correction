"""
Endpoint check for the coverage interpolation with the current pipeline (sweep_v3 settings).

For each household: run the protocol directly on the true aggregate (MAX_DAYS window), and compare
with the sweep output at q = 1 (results/sweep_v3/<key>__alpha1.csv): aggregate means, metered
fraction, per-appliance disclosure and the set of disclosed appliances.
Output: results/endpoint_check/<key>__direct.csv and summary.csv
Usage:  python endpoint_check.py [key ...]   (default iawe-delhi ukdale-h02)
"""
import sys
from pathlib import Path
import pandas as pd
from privacy_curve import House, sweep
from sweep_all import MAX_DAYS, households

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "endpoint_check"
OUT.mkdir(parents=True, exist_ok=True)
V3 = ROOT / "results" / "sweep_v3"


def main(keys):
    jobs, rows = households(), []
    for key in keys:
        h = jobs[key][0]()
        end = h.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
        h = House(h.dataset, h.house_id, h.aggregate.loc[:end], h.appliances.loc[:end])
        metered = h.appliances.sum(axis=1, min_count=1).reindex(h.aggregate.index)
        mixed = (metered + 1.0 * (h.aggregate - metered)).dropna()   # q = 1, exactly as the sweep
        out = OUT / f"{key}__direct.csv"
        if not out.exists():
            sweep(House(h.dataset, f"{key}_direct", h.aggregate, h.appliances), intervals=["30min"],
                  checkpoint=out)
        d = pd.read_csv(out); d = d[(d.interval == "30min") & (~d.always_on)]
        s = pd.read_csv(V3 / f"{key}__alpha1.csv"); s = s[(s.interval == "30min") & (~s.always_on)]
        m = d.merge(s, on="appliance", suffixes=("_dir", "_sw"))
        rows.append({"key": key, "agg_mean_true_W": round(float(h.aggregate.mean()), 1),
                     "agg_mean_q1_W": round(float(mixed.mean()), 1),
                     "n_appliances": len(m),
                     "max_abs_D_diff": round(float((m.lift_over_clock_dir - m.lift_over_clock_sw).abs().max()), 4),
                     "disclosed_direct": int(m.significant_dir.sum()), "disclosed_q1": int(m.significant_sw.sum()),
                     "same_disclosed_set": set(m[m.significant_dir].appliance) == set(m[m.significant_sw].appliance)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["iawe-delhi", "ukdale-h02"])
