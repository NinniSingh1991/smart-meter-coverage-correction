"""
Regenerate the coverage sweep for all 25 households with one pipeline, in one run.

The previous table mixed result files written weeks apart, before and after the label-rule,
deduplication and signed-residual corrections, and one row was assembled from a filename
glob that matched both UK-DALE house 5 and REFIT house 5. Everything here is written to a
fresh directory under an unambiguous key, so no glob can cross two households and no stale
file can be picked up.

Each household and coverage level is checkpointed, so an interrupted run resumes.

Usage:  python sweep_all.py [key ...]        default: all 25
"""

import gc
import sys
import time
from pathlib import Path

import pandas as pd

from loaders import REFIT_ROOT, load_iawe_house, load_refit_house, load_ukdale_house
from privacy_curve import House, load_mix, sweep

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "sweep_v3"

INTERVALS = ["30min"]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
MAX_DAYS = 365


def households() -> dict:
    """Unambiguous key -> (loader, grid). Keys never share a prefix across datasets."""
    jobs = {"iawe-delhi": (lambda: load_iawe_house(resample="6s"), "6s")}
    for n in (2, 3, 4, 5):
        jobs[f"ukdale-h{n:02d}"] = (
            lambda n=n: load_ukdale_house(f"house_{n}", resample="6s"), "6s")
    for p in sorted(REFIT_ROOT.glob("House*.csv")):
        n = int(p.stem.replace("House", ""))
        jobs[f"refit-h{n:02d}"] = (lambda n=n: load_refit_house(n, resample="8s"), "8s")
    # No key may be a prefix of another: that is the defect this rerun exists to
    # undo, and zero padding makes it structurally impossible.
    assert not [(a, b) for a in jobs for b in jobs if a != b and b.startswith(a)]
    return jobs


def run(key: str, loader) -> None:
    done = [OUT / f"{key}__alpha{a:g}.csv" for a in ALPHAS]
    if all(p.exists() for p in done):
        print(f"  {key}: already complete", flush=True)
        return

    started = time.time()
    house = loader()
    end = house.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
    house = House(house.dataset, house.house_id,
                  house.aggregate.loc[:end], house.appliances.loc[:end])

    base = house.aggregate
    metered = house.appliances.sum(axis=1, min_count=1).reindex(base.index)
    residual = base - metered          # signed, per Section 3.5

    fractions = {}
    for alpha in ALPHAS:
        out = OUT / f"{key}__alpha{alpha:g}.csv"
        mixed = (metered + alpha * residual).dropna()
        if mixed.empty:
            continue
        frac = float((metered / mixed).replace([float("inf"), float("-inf")],
                                               pd.NA).dropna().median())
        fractions[alpha] = frac
        if out.exists():
            continue
        sub = House(house.dataset, f"{key}_a{alpha:g}", mixed, house.appliances)
        print(f"  {key} alpha={alpha:g}: metered fraction {frac:.3f}", flush=True)
        sweep(sub, intervals=INTERVALS, checkpoint=out)

    if fractions:
        pd.DataFrame([{"key": key, "alpha": a, "metered_fraction": f}
                      for a, f in fractions.items()]).to_csv(
            OUT / f"{key}__fractions.csv", index=False)
    load_mix(house).to_csv(OUT / f"{key}__loadmix.csv", index=False)
    print(f"  {key}: {time.time() - started:.0f}s", flush=True)
    del house
    gc.collect()


def main(argv: list[str]) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = households()
    keys = argv or list(jobs)
    print(f"sweeping {len(keys)} households into {OUT}", flush=True)
    for k in keys:
        if k not in jobs:
            print(f"  {k}: unknown key", flush=True)
            continue
        try:
            run(k, jobs[k][0])
        except Exception as exc:  # noqa: BLE001 - one bad household must not stop the rest
            print(f"  {k}: FAILED {exc}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
