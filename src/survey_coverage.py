"""
Measure instrumentation coverage for every household we hold.

This is the empirical claim the expanded paper rests on: how much of a household's load the
public NILM datasets actually submeter, and how widely that varies. Nothing in the literature
reports it, so it has to be measured.

Memory note. UK-DALE house 1 spans 4.3 years across 54 channels; at the 6 s analysis grid that
is far too large to hold. Metered fraction is a ratio and is stable under resampling, so the
survey runs on a 1-minute grid and caps each household at MAX_DAYS. Both choices are recorded
in the output so the numbers can be reproduced.

Usage:  python survey_coverage.py
"""

import gc
from pathlib import Path

import pandas as pd

from loaders import load_iawe_house, load_refit_house, load_ukdale_house

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "ukdale"

GRID = "1min"     # coarser than the analysis grid; a ratio is robust to this
MAX_DAYS = 365    # cap so a multi-year record does not dominate memory or the estimate


def describe(house) -> dict:
    """Coverage and scale for one household."""
    agg = house.aggregate
    app = house.appliances

    end = agg.index.min() + pd.Timedelta(days=MAX_DAYS)
    agg = agg.loc[:end]
    app = app.loc[:end]

    total = app.sum(axis=1, min_count=1).reindex(agg.index)
    ok = agg.notna() & total.notna() & (agg > 0)
    a, t = agg[ok], total[ok]
    ratio = (t / a).replace([float("inf"), float("-inf")], pd.NA).dropna()

    return {
        "dataset": house.dataset,
        "house": house.house_id,
        "appliances": app.shape[1],
        "days": int((agg.index.max() - agg.index.min()).days),
        "aggregate_mean_w": round(float(a.mean()), 1),
        "submetered_mean_w": round(float(t.mean()), 1),
        "unmetered_mean_w": round(float((a - t).mean()), 1),
        "metered_fraction_median": round(float(ratio.median()), 3),
        "metered_fraction_mean": round(float(ratio.mean()), 3),
    }


def main() -> int:
    rows = []

    try:
        h = load_iawe_house(resample=GRID)
        rows.append(describe(h))
        print(f"  iAWE/{h.house_id}: done", flush=True)
        del h
        gc.collect()
    except Exception as exc:  # noqa: BLE001 - report and continue with the rest
        print(f"  iAWE: FAILED {exc}", flush=True)

    for path in sorted(DATA.glob("house_*")):
        if not (path / "labels.dat").exists():
            continue
        try:
            h = load_ukdale_house(path.name, resample=GRID)
            rows.append(describe(h))
            print(f"  UK-DALE/{path.name}: done", flush=True)
            del h
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            print(f"  UK-DALE/{path.name}: FAILED {exc}", flush=True)

    refit_dir = ROOT / "data" / "REFITPowerData111215"
    if refit_dir.exists():
        numbers = sorted(int(p.stem.replace("House", ""))
                         for p in refit_dir.glob("House*.csv"))
        for number in numbers:
            try:
                h = load_refit_house(number, resample=GRID)
                rows.append(describe(h))
                print(f"  REFIT/house_{number}: done", flush=True)
                del h
                gc.collect()
            except Exception as exc:  # noqa: BLE001
                print(f"  REFIT/house_{number}: FAILED {exc}", flush=True)

    if not rows:
        print("no households loaded")
        return 1

    frame = pd.DataFrame(rows).sort_values("metered_fraction_median", ascending=False)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "coverage_survey.csv"
    frame.to_csv(out, index=False)

    print()
    print(f"Instrumentation coverage, {GRID} grid, first {MAX_DAYS} days of each record")
    print(frame.to_string(index=False))
    print()
    med = frame["metered_fraction_median"]
    print(f"households: {len(frame)}")
    print(f"metered fraction: min {med.min():.3f}, median {med.median():.3f}, "
          f"max {med.max():.3f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
