"""
Rebuild the 25-household sweep table from the per-household result files.

The existing sweep_all_households.csv was assembled ad hoc and its UK-DALE house 5 row
does not match that household's own files. UK-DALE has a house_5 and REFIT has a house_5,
so any glob on "house_5" matches both. This rebuilds every row from an exact filename and
prints a diff against the old table, so the extent of the damage is visible rather than
assumed.

Usage:  python rebuild_sweep.py [--write]
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INTERVAL = "30min"
ALPHAS = ["0", "0.25", "0.5", "0.75", "1"]


def label(stem: str) -> str:
    if stem == "delhi_1":
        return "iAWE Delhi"
    if stem.startswith("refit_house_"):
        return f"REFIT h{stem.rsplit('_', 1)[1]}"
    return f"UK-DALE h{stem.rsplit('_', 1)[1]}"


def point(stem: str, alpha: str) -> dict | None:
    """One sweep point: exact filename, no globbing."""
    path = RESULTS / f"alpha_{stem}_{alpha}_partial.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d = d[(d["interval"] == INTERVAL) & (~d["always_on"])]
    if d.empty:
        return None
    return {"alpha": float(alpha), "n": len(d),
            "disclosed": int(d["significant"].sum()),
            "D": float(d["lift_over_clock"].median()),
            "phi": float(d["metered_fraction"].iloc[0])
            if "metered_fraction" in d.columns else np.nan}


def main() -> int:
    stems = sorted({re.match(r"alpha_(.+)_(?:0|1|0\.25|0\.5|0\.75)_partial\.csv$", p.name).group(1)
                    for p in RESULTS.glob("alpha_*_partial.csv")})
    rows = []
    for stem in stems:
        pts = [p for p in (point(stem, a) for a in ALPHAS) if p]
        if len(pts) < 2:
            print(f"  {label(stem)}: only {len(pts)} sweep points, skipped")
            continue
        pts.sort(key=lambda p: p["alpha"])
        nat = next(p for p in pts if p["alpha"] == 1.0)
        full = next(p for p in pts if p["alpha"] == 0.0)

        # coverage at each sweep point, for the slope
        frac = RESULTS / f"fractions_{stem}.csv"
        if frac.exists():
            f = pd.read_csv(frac).set_index("alpha")["metered_fraction"].to_dict()
            xs = [f.get(p["alpha"], np.nan) for p in pts]
        else:
            xs = [p["phi"] for p in pts]
        ys = [p["D"] for p in pts]
        ok = [(x, y) for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y)]
        slope = np.polyfit([x for x, _ in ok], [y for _, y in ok], 1)[0] if len(ok) > 2 else np.nan

        # monotone as coverage rises, i.e. as alpha falls
        by_cov = sorted(pts, key=lambda p: -p["alpha"])
        counts = [p["disclosed"] for p in by_cov]
        ds = [p["D"] for p in by_cov]
        rows.append({
            "household": label(stem),
            "native": round(next((x for x, p in zip(xs, pts) if p["alpha"] == 1.0), np.nan), 3),
            "n": nat["n"],
            "disc_nat": nat["disclosed"], "disc_full": full["disclosed"],
            "D_nat": round(nat["D"], 3), "D_full": round(full["D"], 3),
            "cnt_mono": all(b >= a for a, b in zip(counts, counts[1:])),
            "D_mono": all(b >= a for a, b in zip(ds, ds[1:])),
            "full_ge_nat": full["D"] >= nat["D"],
            "slope": round(float(slope), 6),
            "delta": round(full["D"] - nat["D"], 3),
        })

    new = pd.DataFrame(rows)
    old = pd.read_csv(RESULTS / "sweep_all_households.csv")
    print(f"rebuilt {len(new)} households\n")

    merged = old.merge(new, on="household", suffixes=("_old", "_new"))
    bad = []
    for c in ["native", "n", "disc_nat", "disc_full", "D_nat", "D_full", "slope"]:
        for r in merged.itertuples():
            a, b = getattr(r, f"{c}_old"), getattr(r, f"{c}_new")
            if pd.isna(a) and pd.isna(b):
                continue
            if abs(float(a) - float(b)) > (0.002 if isinstance(b, float) else 0):
                bad.append((r.household, c, a, b))
    if bad:
        print("DISCREPANCIES between the stored table and the household files:")
        for h, c, a, b in sorted(bad):
            print(f"  {h:12} {c:10} stored={a}  actual={b}")
    else:
        print("stored table agrees with every household file")

    print()
    print("recomputed headline numbers")
    print("  D higher at full coverage :", int((new.D_full > new.D_nat).sum()), "of", len(new))
    print("  count higher at full      :", int((new.disc_full > new.disc_nat).sum()), "of", len(new))
    print("  monotone in count         :", int(new.cnt_mono.sum()), "of", len(new))
    print("  monotone in D             :", int(new.D_mono.sum()), "of", len(new))
    pos = new[new.slope > 0].slope
    if len(pos):
        print(f"  positive slopes           : {len(pos)}, ratio {pos.max()/pos.min():.1f}")

    if "--write" in sys.argv:
        new.to_csv(RESULTS / "sweep_all_households.csv", index=False)
        print("\nwrote corrected sweep_all_households.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
