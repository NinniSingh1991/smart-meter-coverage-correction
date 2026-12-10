"""
Part B: evaluate a Laplace (differential-privacy) meter defense UNDER the coverage sweep,
to show that a defense's apparent protection depends on instrumentation coverage.

For a subset of households spanning native coverage, the coverage interpolation of
sweep_all.py is reused exactly (aggregate = metered_sum + alpha * residual), and at each
coverage level the reported interval reading is perturbed by a Laplace mechanism with scale
b = sensitivity / epsilon. The undefended baseline is the existing results/sweep_v3/ run.

Protection is then  lift(no defense) - lift(defense)  at each coverage, computed in
defense_analyze.py.

Usage:  python defense.py [--eps=10,3,...] [--noclip] [key ...]
        default: clipped, eps 1, 0.3, 0.1, 8-household subset, results/defense
"""

import sys
import time
from pathlib import Path

import pandas as pd

from privacy_curve import House, sweep
from sweep_all import ALPHAS, MAX_DAYS, households

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "defense"
OUT.mkdir(parents=True, exist_ok=True)
INTERVALS = ["30min"]

# Event-level sensitivity: the contribution of one large appliance to an interval mean.
SENSITIVITY_W = 2000.0
# Privacy budgets: weak -> strong. Laplace scale b = SENSITIVITY_W / epsilon.
EPSILONS = [1.0, 0.3, 0.1]
# Clip noisy readings at zero (frozen 2026-12-04 runs). --noclip writes to results/defense_noclip.
CLIP = True

# Eight households spanning native coverage 0.004 -> 0.734 (from results/correction).
SUBSET = ["refit-h12", "ukdale-h03", "refit-h08", "iawe-delhi",
          "refit-h03", "refit-h10", "refit-h21", "ukdale-h05"]


def run(key: str, loader) -> None:
    started = time.time()
    house = loader()
    end = house.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
    house = House(house.dataset, house.house_id,
                  house.aggregate.loc[:end], house.appliances.loc[:end])
    base = house.aggregate
    metered = house.appliances.sum(axis=1, min_count=1).reindex(base.index)
    residual = base - metered

    noise_rows = []
    for alpha in ALPHAS:
        mixed = (metered + alpha * residual).dropna()
        if mixed.empty:
            continue
        for eps in EPSILONS:
            out = OUT / f"{key}__alpha{alpha:g}__eps{eps:g}.csv"
            b = SENSITIVITY_W / eps
            reads_std = float(mixed.resample(INTERVALS[0]).mean().std())
            noise_rows.append({"key": key, "alpha": alpha, "epsilon": eps,
                               "noise_b_W": b, "reads_std_W": round(reads_std, 1),
                               "noise_to_signal": round(b / reads_std, 3) if reads_std else None})
            if out.exists():
                continue
            sub = House(house.dataset, f"{key}_a{alpha:g}_e{eps:g}", mixed, house.appliances)
            print(f"  {key} alpha={alpha:g} eps={eps:g} (b={b:.0f}W, "
                  f"n/s={b/reads_std:.2f})", flush=True)
            sweep(sub, intervals=INTERVALS, checkpoint=out, noise_b=b, noise_seed=0,
                  noise_clip=CLIP)

    if noise_rows:
        f = OUT / f"{key}__noise.csv"
        new = pd.DataFrame(noise_rows)
        if f.exists():  # keep rows for budgets not run this time
            old = pd.read_csv(f)
            new = pd.concat([old[~old["epsilon"].isin(new["epsilon"])], new], ignore_index=True)
        new.sort_values(["alpha", "epsilon"]).to_csv(f, index=False)
    print(f"  {key}: {time.time() - started:.0f}s", flush=True)


def main(argv: list[str]) -> int:
    global EPSILONS, CLIP, OUT
    while argv and argv[0].startswith("--"):
        flag = argv.pop(0)
        if flag.startswith("--eps="):  # e.g. --eps=10,3,1,0.3,0.1
            EPSILONS = [float(e) for e in flag.split("=", 1)[1].split(",")]
        elif flag == "--noclip":  # standard (unbiased) Laplace mechanism, separate folder
            CLIP = False
            OUT = ROOT / "results" / "defense_noclip"
            OUT.mkdir(parents=True, exist_ok=True)
        else:
            print(f"unknown flag {flag}", flush=True)
            return 2
    jobs = households()
    keys = argv or SUBSET
    print(f"defense sweep: {len(keys)} households x {len(ALPHAS)} coverage x "
          f"{len(EPSILONS)} epsilon into {OUT}", flush=True)
    for k in keys:
        if k not in jobs:
            print(f"  {k}: unknown key", flush=True)
            continue
        try:
            run(k, jobs[k][0])
        except Exception as exc:  # noqa: BLE001
            print(f"  {k}: FAILED {exc}", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
