"""
Build the sweep table from results/sweep_v3/ and recompute every headline number.

Reads only the v3 directory, by exact key, so nothing from the earlier mixed-vintage
files can leak in. Refuses to write unless all 25 households are present, because the
aggregate claims are meaningless on a partial set.

Usage:  python tabulate_v3.py [--write]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V3 = ROOT / "results" / "sweep_v3"
RESULTS = ROOT / "results"
INTERVAL = "30min"
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]

LABEL = {"iawe-delhi": "iAWE Delhi"}


def label(key: str) -> str:
    if key in LABEL:
        return LABEL[key]
    fam, h = key.split("-h")
    return f"{'UK-DALE' if fam == 'ukdale' else 'REFIT'} h{int(h)}"


def point(key: str, alpha: float) -> dict | None:
    f = V3 / f"{key}__alpha{alpha:g}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d["interval"] == INTERVAL) & (~d["always_on"])]
    if d.empty:
        return None
    return {"alpha": alpha, "n": len(d),
            "disclosed": int(d["significant"].sum()),
            "D": float(d["lift_over_clock"].median())}


def main() -> int:
    keys = sorted({p.name.split("__")[0] for p in V3.glob("*__alpha*.csv")})
    rows, incomplete = [], []
    for k in keys:
        pts = [p for p in (point(k, a) for a in ALPHAS) if p]
        if len(pts) < len(ALPHAS):
            incomplete.append(k)
            continue
        frac = pd.read_csv(V3 / f"{k}__fractions.csv").set_index("alpha")["metered_fraction"]
        nat = next(p for p in pts if p["alpha"] == 1.0)
        full = next(p for p in pts if p["alpha"] == 0.0)

        xs = [float(frac[p["alpha"]]) for p in pts]
        ys = [p["D"] for p in pts]
        slope = float(np.polyfit(xs, ys, 1)[0])

        by_cov = sorted(pts, key=lambda p: -p["alpha"])      # coverage rising
        counts = [p["disclosed"] for p in by_cov]
        ds = [p["D"] for p in by_cov]
        rows.append({
            "household": label(k), "native": round(float(frac[1.0]), 3), "n": nat["n"],
            "disc_nat": nat["disclosed"], "disc_full": full["disclosed"],
            "D_nat": round(nat["D"], 3), "D_full": round(full["D"], 3),
            "cnt_mono": all(b >= a for a, b in zip(counts, counts[1:])),
            "D_mono": all(b >= a for a, b in zip(ds, ds[1:])),
            "full_ge_nat": full["D"] >= nat["D"],
            "slope": round(slope, 6), "delta": round(full["D"] - nat["D"], 3),
        })

    new = pd.DataFrame(rows).sort_values("native").reset_index(drop=True)
    print(f"{len(new)} households tabulated"
          + (f"; incomplete: {incomplete}" if incomplete else ""))
    if new.empty:
        return 1

    # the invariant that would have caught the old table
    bad = new[(new.disc_nat > new.n) | (new.disc_full > new.n)]
    if not bad.empty:
        print("IMPOSSIBLE ROWS:")
        print(bad.to_string(index=False))

    print()
    print(new.to_string(index=False))
    pos = new[new.slope > 0].slope
    print()
    print("headline numbers on this set")
    print(f"  disclosure higher at full coverage : {int((new.D_full > new.D_nat).sum())} of {len(new)}")
    print(f"  appliance count higher at full     : {int((new.disc_full > new.disc_nat).sum())} of {len(new)}")
    print(f"  households that reverse            : {int((new.D_full < new.D_nat).sum())}")
    print(f"  monotone in count                  : {int(new.cnt_mono.sum())} of {len(new)}")
    print(f"  monotone in disclosure             : {int(new.D_mono.sum())} of {len(new)}")
    if len(pos):
        print(f"  positive slopes                    : {len(pos)}, "
              f"range {pos.min():.4f} to {pos.max():.4f}, ratio {pos.max()/pos.min():.1f}")
    print(f"  largest movements (disc_nat -> disc_full):")
    for r in new.assign(gain=new.disc_full - new.disc_nat).nlargest(4, "gain").itertuples():
        print(f"    {r.household:12} {r.disc_nat} -> {r.disc_full} of {r.n}   "
              f"D {r.D_nat:+.3f} -> {r.D_full:+.3f}")

    if "--write" in sys.argv:
        if len(new) < 25:
            print("\nrefusing to write: only "
                  f"{len(new)} of 25 households are complete")
            return 1
        new.to_csv(RESULTS / "sweep_all_households.csv", index=False)
        print(f"\nwrote {RESULTS / 'sweep_all_households.csv'} from sweep_v3 only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
