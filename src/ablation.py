"""
Ablation of the protocol's design decisions, and full performance metrics.

Four components are removed one at a time and the effect on the reported result is measured.
Each corresponds to a decision that, taken the other way, inflates the apparent disclosure:

  A1  no routine control          score against chance instead of the calendar
  A2  random cross-validation     instead of folds grouped by calendar day
  A3  gaps treated as OFF         instead of held as unknown and dropped
  A4  block-occupancy labels      appliance must fill half the block, not 60 s of it

The baseline is the full protocol. Metrics reported for both conditions are balanced accuracy,
Matthews correlation and F1, so the ablation is not read off a single number.

Usage:  python ablation.py
"""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GroupKFold, KFold

import privacy_curve as pc
from loaders import load_iawe_house, load_refit_house, load_ukdale_house

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
INTERVAL = "30min"
DETECT_BA = 0.60      # threshold conventional practice uses to call an appliance detectable


def labels_variant(appliances: pd.DataFrame, interval: str, *,
                   gaps_as_off: bool, half_block: bool) -> pd.DataFrame:
    """Usage labels under the baseline rule or one of the ablated rules."""
    on = pd.DataFrame(
        {name: col > pc.on_threshold(col) for name, col in appliances.items()},
        index=appliances.index,
    )
    duty = on.resample(interval).mean()
    window_s = pd.Timedelta(interval).total_seconds()

    if half_block:                       # A4: appliance must occupy half the block
        used = duty >= 0.5
    else:                                # baseline: 60 s of activity is enough
        used = duty * window_s >= min(pc.MIN_ON_SECONDS, 0.5 * window_s)

    if gaps_as_off:                      # A3: unlogged blocks become negatives
        return used.fillna(False).astype(float)
    return used.where(duty.notna()).astype(float)


def score(features: pd.DataFrame, labels: pd.Series, *, grouped: bool) -> dict | None:
    """Cross-validated metrics under grouped or random folds."""
    frame = features.join(labels.rename("y"), how="inner")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
    if frame.empty:
        return None
    y = frame.pop("y").astype(int)
    days = frame.index.normalize()
    minority = int(min(y.sum(), len(y) - y.sum()))
    if minority < pc.MIN_MINORITY:
        return None

    n = min(5, minority, days.nunique() if grouped else len(y))
    if n < 2:
        return None
    splitter = (GroupKFold(n_splits=n).split(frame, y, groups=days) if grouped
                else KFold(n_splits=n, shuffle=True, random_state=0).split(frame, y))

    truth, pred = [], []
    for tr, te in splitter:
        if y.iloc[tr].nunique() < 2:
            continue
        clf = pc._model("gbt")
        clf.fit(frame.iloc[tr], y.iloc[tr])
        truth.append(y.iloc[te].to_numpy())
        pred.append(clf.predict(frame.iloc[te]))
    if not truth:
        return None
    truth, pred = np.concatenate(truth), np.concatenate(pred)
    return {"ba": balanced_accuracy_score(truth, pred),
            "mcc": matthews_corrcoef(truth, pred),
            "f1": f1_score(truth, pred, zero_division=0)}


def run(house, variant: str) -> dict:
    """One variant on one household at the native meter signal."""
    gaps_as_off = (variant == "A3")
    half_block = (variant == "A4")
    grouped = (variant != "A2")
    use_control = (variant != "A1")

    features = pc.build_features(house.aggregate, INTERVAL)
    features = features[features["read"].notna()]
    clock = features[pc.CLOCK_FEATURES]
    labels = labels_variant(house.appliances, INTERVAL,
                            gaps_as_off=gaps_as_off, half_block=half_block)
    labels, _ = pc.dedupe_labels(labels)

    duty = {n: float((c > pc.on_threshold(c)).mean()) for n, c in house.appliances.items()}

    rows = []
    for a in labels.columns:
        if duty.get(a, 0) >= pc.ALWAYS_ON_DUTY:
            continue
        meter = score(features, labels[a], grouped=grouped)
        if meter is None:
            continue
        row = {"appliance": a, **{f"meter_{k}": v for k, v in meter.items()}}
        if use_control:
            ctrl = score(clock, labels[a], grouped=grouped)
            if ctrl is None:
                continue
            row.update({f"clock_{k}": v for k, v in ctrl.items()})
            row["D"] = meter["ba"] - ctrl["ba"]
        rows.append(row)

    if not rows:
        return {"variant": variant, "measurable": 0, "reported": 0,
                "median_meter_ba": np.nan, "median_D": np.nan}

    d = pd.DataFrame(rows)
    reported = (int((d["meter_ba"] > DETECT_BA).sum()) if not use_control
                else int((d["D"] > 0).sum()))
    return {"variant": variant,
            "measurable": len(d),
            "reported": reported,
            "median_meter_ba": round(float(d["meter_ba"].median()), 3),
            "median_meter_mcc": round(float(d["meter_mcc"].median()), 3),
            "median_meter_f1": round(float(d["meter_f1"].median()), 3),
            "median_D": (round(float(d["D"].median()), 3) if use_control else np.nan)}


HOUSEHOLDS = [
    ("iAWE Delhi", lambda: load_iawe_house(resample="6s")),
    ("UK-DALE h2", lambda: load_ukdale_house("house_2", resample="6s")),
    ("REFIT h1", lambda: load_refit_house(1, resample="8s")),
]
VARIANTS = ["baseline", "A1", "A2", "A3", "A4"]


MAX_DAYS = 365    # same window as survey_coverage.py and sweep_all.py, so the tables compare


def cap(house):
    """Truncate to the first MAX_DAYS. Without this the REFIT records, which run to about
    two years, would be assessed over a longer window than the sweep of Section 4.5."""
    end = house.aggregate.index.min() + pd.Timedelta(days=MAX_DAYS)
    return pc.House(house.dataset, house.house_id,
                    house.aggregate.loc[:end], house.appliances.loc[:end])


def main() -> int:
    out = []
    for name, loader in HOUSEHOLDS:
        print(f"loading {name} ...", flush=True)
        house = cap(loader())
        for v in VARIANTS:
            res = run(house, v)
            res["household"] = name
            out.append(res)
            print(f"  {name} {v}: measurable={res['measurable']} "
                  f"reported={res['reported']} BA={res['median_meter_ba']} "
                  f"D={res['median_D']}", flush=True)
        del house
        gc.collect()

    frame = pd.DataFrame(out)[["household", "variant", "measurable", "reported",
                               "median_meter_ba", "median_meter_mcc",
                               "median_meter_f1", "median_D"]]
    RESULTS.mkdir(exist_ok=True)
    frame.to_csv(RESULTS / "ablation.csv", index=False)
    print()
    print(frame.to_string(index=False))
    print(f"\nwrote {RESULTS / 'ablation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
