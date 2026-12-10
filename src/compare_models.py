"""
Comparative analysis across estimators.

The protocol treats the classifier as an instrument rather than a contribution, so the
conclusion should not depend on which one is used. This runs the protocol at each household's
own coverage and at full coverage with three estimators of different inductive bias, and reports
whether the direction of the coverage effect is preserved.

Usage:  python compare_models.py
"""

import gc
from pathlib import Path

import numpy as np
import pandas as pd

import privacy_curve as pc
from loaders import load_iawe_house, load_refit_house, load_ukdale_house

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INTERVAL = "30min"
MODELS = ["gbt", "logreg", "rf"]

HOUSEHOLDS = [
    ("iAWE Delhi", lambda: load_iawe_house(resample="6s")),
    ("UK-DALE h2", lambda: load_ukdale_house("house_2", resample="6s")),
    ("REFIT h1", lambda: load_refit_house(1, resample="8s")),
]


def assess(house, model: str, alpha: float) -> dict:
    base = house.aggregate
    metered = house.appliances.sum(axis=1, min_count=1).reindex(base.index)
    mixed = (metered + alpha * (base - metered)).dropna()
    sub = pc.House(house.dataset, house.house_id, mixed, house.appliances)
    frame = pc.sweep(sub, intervals=[INTERVAL], kind=model)
    frame = frame[~frame["always_on"]]
    if frame.empty:
        return {"n": 0, "disclosed": 0, "median_D": np.nan, "median_BA": np.nan}
    return {"n": len(frame),
            "disclosed": int(frame["significant"].sum()),
            "median_D": round(float(frame["lift_over_clock"].median()), 3),
            "median_BA": round(float(frame["balanced_accuracy"].median()), 3)}


MAX_DAYS = 365    # same window as survey_coverage.py and sweep_all.py, so the tables compare


def cap(house):
    """Truncate to the first MAX_DAYS. Without this the REFIT records, which run to about
    two years, would be assessed over a longer window than the sweep of Section 4.5."""
    end = house.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
    return pc.House(house.dataset, house.house_id,
                    house.aggregate.loc[:end], house.appliances.loc[:end])


def main() -> int:
    rows = []
    for name, loader in HOUSEHOLDS:
        print(f"loading {name} ...", flush=True)
        house = cap(loader())
        for model in MODELS:
            nat = assess(house, model, 1.0)
            full = assess(house, model, 0.0)
            rows.append({
                "household": name, "model": model,
                "n": nat["n"],
                "disclosed_native": nat["disclosed"], "disclosed_full": full["disclosed"],
                "D_native": nat["median_D"], "D_full": full["median_D"],
                "BA_native": nat["median_BA"], "BA_full": full["median_BA"],
                "direction_holds": bool(full["median_D"] >= nat["median_D"]),
            })
            print(f"  {name} {model}: {nat['disclosed']}->{full['disclosed']} "
                  f"D {nat['median_D']}->{full['median_D']}", flush=True)
        del house
        gc.collect()

    frame = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    frame.to_csv(RESULTS / "model_comparison.csv", index=False)
    print()
    print(frame.to_string(index=False))
    print(f"\ndirection preserved in {frame.direction_holds.sum()}/{len(frame)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
