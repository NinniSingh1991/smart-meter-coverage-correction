"""
Why ablation A3 (unrecorded blocks treated as unused) changes no value (Section 5.5).

A3 differs from the protocol only on 30-min blocks in which an appliance channel has no submeter
record. Such a block can change a score only if the aggregate has a reading for it, because blocks
without an aggregate reading are dropped from the features. This counts, per household and
channel, the unrecorded blocks and how many of them have an aggregate reading.
Output: results/gap_check.csv
Usage:  python gap_check.py
"""
from pathlib import Path

import pandas as pd

import privacy_curve as pc
from ablation import HOUSEHOLDS, INTERVAL, cap

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    rows = []
    for name, loader in HOUSEHOLDS:
        house = cap(loader())
        reads = house.aggregate.resample(INTERVAL).mean()
        on = pd.DataFrame({n: c > pc.on_threshold(c) for n, c in house.appliances.items()},
                          index=house.appliances.index)
        duty = on.resample(INTERVAL).mean()           # the blocks A3 can relabel
        has_read = reads.reindex(duty.index).notna()
        for a in duty.columns:
            gap = duty[a].isna()
            rows.append({"household": name, "appliance": a, "blocks": len(duty),
                         "unrecorded": int(gap.sum()),
                         "unrecorded_with_aggregate": int((gap & has_read).sum())})
        print(name, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "gap_check.csv", index=False)
    print(out.groupby("household")[["blocks", "unrecorded", "unrecorded_with_aggregate"]].max())


if __name__ == "__main__":
    main()
