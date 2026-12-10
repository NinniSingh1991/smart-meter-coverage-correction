"""
Recoverability of appliance state from aggregate smart meter readings, as a function of
the meter's reporting interval.

Threat model. A utility receives ONE aggregate reading per reporting interval (energy over
the interval, equivalently mean power). It does not see within-interval detail. So features
are built from the *sequence* of interval readings, never from sub-interval samples. This is
what makes the interval sweep meaningful: coarsening the interval genuinely destroys
information rather than just changing the feature count.

Ground truth for appliance state comes from the submeter channels, so no separate occupancy
labelling is needed. See PROTOCOL.md section 3.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Reporting intervals to sweep. 15 min is the value India's RDSS rollout actually uses and
# is the one the paper is anchored to.
INTERVALS = ["1s", "10s", "1min", "5min", "15min", "30min", "60min"]
DEPLOYMENT_INTERVAL = "15min"

# Number of neighbouring intervals visible to the adversary on each side.
CONTEXT = 4

# An appliance counts as USED in a window if it drew power for at least this long.
#
# The question a utility can answer is "was the kettle used during this window", not "was it
# on for most of it". An earlier version required the appliance to occupy half the window,
# which silently deleted every short high-contrast load: a kettle runs two to three minutes
# and can never fill half of fifteen, so every window was labelled OFF and the appliance was
# dropped for having no minority class. That removed precisely the appliances the study is
# about. The floor is halved for windows shorter than twice this, so the rule stays
# meaningful at fine intervals.
MIN_ON_SECONDS = 60.0

# Appliances on this much of the time carry no usable signal: detecting them amounts to
# detecting whole-house downtime rather than any behaviour of the occupants.
ALWAYS_ON_DUTY = 0.95

# Minimum labelled windows of the minority class for a result to be reportable.
#
# Raised from 30 after the first real run. With five folds, 30 positives leaves about six
# per fold, and the resulting estimates were pure noise: several ultra-rare appliances came
# back with large negative lift, meaning the meter model scored below a classifier that
# never sees the meter. That is not a finding, it is variance. 100 leaves about 20 per fold.
MIN_MINORITY = 100

# Cohen's kappa above which two appliances' usage labels carry the same information.
#
# UK-DALE house 5 has a NAS, a Sky box and an Atom PC whose raw power traces are essentially
# uncorrelated (r about 0.02 to 0.09) but whose 15-minute usage labels agree at 1.0000 and
# 0.9998. All three idle permanently, so their apparent on/off tracks house power state
# rather than anything the occupants did. Scoring them separately counts one measurement
# three times and inflates any median taken across appliances.
#
# Kappa rather than raw agreement, because raw agreement cannot distinguish "identical
# information" from "both almost never used". A first version keyed on raw agreement merged
# the toaster with the playstation and the modem at 60 minutes: all three are near-constant
# zeros, so they agreed 99.9% of the time by construction while sharing nothing. Kappa
# discounts the agreement expected from the marginals, and lands near 0 for that case while
# staying at 1.0 for the genuine duplicates.
DUPLICATE_KAPPA = 0.99

# Resamples for the paired bootstrap confidence interval on lift.
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0

# Features derivable from the calendar alone, with no meter access whatsoever.
#
# These exist so we can run the control condition. Household routines are periodic, so a
# classifier given time-of-day can predict appliance state without reading the meter at all.
# Reporting raw accuracy would then measure the regularity of the occupants' habits and
# call it a privacy leak. The quantity the paper reports is the LIFT of meter-based
# inference over this clock-only baseline.
CLOCK_FEATURES = ["tod_sin", "tod_cos", "weekend"]


@dataclass
class House:
    """One household: an aggregate channel and a set of submetered appliance channels.

    Both are power in watts on a DatetimeIndex at the dataset's native rate.
    """

    dataset: str
    house_id: str
    aggregate: pd.Series
    appliances: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.aggregate.index, pd.DatetimeIndex):
            raise TypeError(f"{self.label}: aggregate needs a DatetimeIndex")
        if not isinstance(self.appliances.index, pd.DatetimeIndex):
            raise TypeError(f"{self.label}: appliances need a DatetimeIndex")

    @property
    def label(self) -> str:
        return f"{self.dataset}/{self.house_id}"


def on_threshold(power: pd.Series) -> float:
    """Watts above which an appliance counts as drawing power.

    Scaled to the appliance so a 2 kW AC and a 15 W router are treated sensibly, with a
    floor that keeps submeter noise from reading as ON.
    """
    return max(10.0, 0.05 * float(power.quantile(0.99)))


def build_labels(appliances: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Whether each appliance was used at all within each interval, from the submeters."""
    on = pd.DataFrame(
        {name: col > on_threshold(col) for name, col in appliances.items()},
        index=appliances.index,
    )
    duty = on.resample(interval).mean()
    window_s = pd.Timedelta(interval).total_seconds()
    floor_s = min(MIN_ON_SECONDS, 0.5 * window_s)
    used = duty * window_s >= floor_s

    # A window the submeter never logged is unknown, not OFF. Comparing NaN yields False,
    # which would assert the appliance was idle during every logging gap. Since the
    # aggregate is usually missing across the same gaps, those windows are trivially
    # separable and would be scored as a privacy leak. Keep them NaN so they are dropped.
    # Cast explicitly: .where() on a boolean frame yields object dtype holding
    # True/False/nan, which scikit-learn rejects as an unsupported target type.
    return used.where(duty.notna()).astype(float)


def build_features(aggregate: pd.Series, interval: str,
                   noise_b: float = 0.0, noise_seed: int = 0,
                   noise_clip: bool = True) -> pd.DataFrame:
    """What the utility can compute from its own meter reads, and nothing more.

    noise_b > 0 applies a Laplace privacy mechanism to each reported interval reading, with
    scale noise_b watts (b = sensitivity / epsilon). With noise_clip (the default, used for the
    frozen 2026-12-04 results) negatives are clamped to zero; noise_clip=False reports the
    unbiased noisy reading, the standard Laplace mechanism. noise_b = 0 is the undefended meter.
    """
    reads = aggregate.resample(interval).mean()
    if noise_b > 0:
        rng = np.random.default_rng(noise_seed)
        mask = reads.notna()
        reads = reads.copy()
        noisy = reads[mask] + rng.laplace(0.0, noise_b, int(mask.sum()))
        reads[mask] = noisy.clip(lower=0) if noise_clip else noisy

    feats = {"read": reads, "delta": reads.diff(), "delta_next": reads.diff(-1)}
    for lag in range(1, CONTEXT + 1):
        feats[f"lag_{lag}"] = reads.shift(lag)
        feats[f"lead_{lag}"] = reads.shift(-lag)

    span = 2 * CONTEXT + 1
    roll = reads.rolling(span, center=True, min_periods=1)
    feats["roll_mean"] = roll.mean()
    feats["roll_std"] = roll.std()
    feats["roll_min"] = roll.min()
    feats["roll_max"] = roll.max()
    feats["above_roll"] = reads - roll.median()

    # Time of day as a circle, so 23:50 and 00:10 are close together.
    minutes = reads.index.hour * 60 + reads.index.minute
    feats["tod_sin"] = np.sin(2 * np.pi * minutes / 1440)
    feats["tod_cos"] = np.cos(2 * np.pi * minutes / 1440)
    feats["weekend"] = (reads.index.dayofweek >= 5).astype(int)

    return pd.DataFrame(feats, index=reads.index)


def _model(kind: str):
    if kind == "gbt":
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0
        )
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=0
        )
    raise ValueError(f"unknown model {kind!r}")


def evaluate(
    features: pd.DataFrame, labels: pd.Series, kind: str = "gbt", n_splits: int = 5
) -> dict | None:
    """Cross-validated recoverability, grouped by calendar day.

    Splitting by day rather than by window is deliberate. Adjacent windows are strongly
    autocorrelated, so a random split leaks the test set into training and inflates the
    score. That is precisely the defect documented for intrusion-detection benchmarks, and
    a reviewer would be right to look for it here.
    """
    frame = features.join(labels.rename("y"), how="inner")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"])
    if frame.empty:
        return None

    y = frame.pop("y").astype(int)
    days = frame.index.normalize()

    minority = int(min(y.sum(), len(y) - y.sum()))
    if minority < MIN_MINORITY:
        return None

    usable = min(n_splits, minority, days.nunique())
    if usable < 2:
        return None

    truth, pred = [], []
    for train_idx, test_idx in GroupKFold(n_splits=usable).split(frame, y, groups=days):
        y_train = y.iloc[train_idx]
        if y_train.nunique() < 2:
            continue
        clf = _model(kind)
        X_train = frame.iloc[train_idx]
        X_test = frame.iloc[test_idx]
        if kind == "logreg":
            X_train, X_test = X_train.fillna(0.0), X_test.fillna(0.0)
        clf.fit(X_train, y_train)
        truth.append(y.iloc[test_idx].to_numpy())
        pred.append(clf.predict(X_test))

    if not truth:
        return None

    truth = np.concatenate(truth)
    pred = np.concatenate(pred)
    return {
        "balanced_accuracy": balanced_accuracy_score(truth, pred),
        "mcc": matthews_corrcoef(truth, pred),
        "f1": f1_score(truth, pred, zero_division=0),
        "n_windows": int(len(truth)),
        "prevalence": float(truth.mean()),
        # Kept for the paired bootstrap in sweep(), stripped before the results table.
        "_truth": truth,
        "_pred": pred,
    }


def _balanced_accuracy(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Balanced accuracy for one or many bootstrap resamples at once.

    `truth` and `pred` may be 1-D (one sample) or 2-D (rows are resamples). sklearn's
    version is far too slow to call a few thousand times per appliance.
    """
    pos = truth == 1
    neg = ~pos
    n_pos = pos.sum(axis=-1)
    n_neg = neg.sum(axis=-1)
    tpr = np.where(n_pos > 0, (pos & (pred == 1)).sum(axis=-1) / np.maximum(n_pos, 1), 0.5)
    tnr = np.where(n_neg > 0, (neg & (pred == 0)).sum(axis=-1) / np.maximum(n_neg, 1), 0.5)
    return 0.5 * (tpr + tnr)


def lift_interval(
    truth: np.ndarray, pred_meter: np.ndarray, pred_clock: np.ndarray, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for meter accuracy minus clock accuracy.

    Paired: each resample draws the same windows for both conditions, so the interval
    reflects uncertainty in the difference rather than in the two scores separately. An
    interval straddling zero means the meter bought nothing over the calendar.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(truth)
    idx = rng.integers(0, n, size=(BOOTSTRAP, n))
    diffs = _balanced_accuracy(truth[idx], pred_meter[idx]) - _balanced_accuracy(
        truth[idx], pred_clock[idx]
    )
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def dedupe_labels(labels: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Drop appliances whose usage labels duplicate one already kept.

    Returns the reduced frame and a map from the kept appliance to what it absorbed, so the
    merge is reported rather than silently applied.
    """
    kept: list[str] = []
    merged: dict[str, list[str]] = {}
    for name in labels.columns:
        for other in kept:
            both = labels[[name, other]].dropna()
            if both.empty:
                continue
            a, b = both[name], both[other]
            # Undefined when either side never varies; such a channel is dropped later by
            # the support filter anyway, so treat it as not-a-duplicate here.
            if a.nunique() < 2 or b.nunique() < 2:
                continue
            if cohen_kappa_score(a.astype(int), b.astype(int)) >= DUPLICATE_KAPPA:
                merged.setdefault(other, []).append(name)
                break
        else:
            kept.append(name)
    return labels[kept], merged


def native_rate(house: House) -> pd.Timedelta:
    """Coarser of the aggregate and submeter sampling periods, as the median gap.

    Median rather than mode or mean, so logging outages do not distort it.
    """
    gaps = [
        house.aggregate.index.to_series().diff().median(),
        house.appliances.index.to_series().diff().median(),
    ]
    return max(g for g in gaps if pd.notna(g))


def sweep(house: House, intervals=INTERVALS, kind: str = "gbt",
          checkpoint=None, noise_b: float = 0.0, noise_seed: int = 0,
          noise_clip: bool = True) -> pd.DataFrame:
    """Recoverability for every appliance at every reporting interval.

    Intervals finer than the dataset's own sampling period are skipped: resampling to them
    would upsample into empty windows and report a spuriously low score rather than a real
    measurement.
    """
    native = native_rate(house)
    duty = {
        name: float((col > on_threshold(col)).mean())
        for name, col in house.appliances.items()
    }
    rows = []
    for interval in intervals:
        if pd.Timedelta(interval) < native:
            print(f"  {house.label} @ {interval:>6}: skipped, finer than native {native}")
            continue
        features = build_features(house.aggregate, interval, noise_b=noise_b, noise_seed=noise_seed,
                                  noise_clip=noise_clip)
        # Windows the meter itself never reported carry no evidence either way.
        features = features[features["read"].notna()]
        clock = features[CLOCK_FEATURES]
        labels = build_labels(house.appliances, interval)

        labels, merged = dedupe_labels(labels)
        for keeper, absorbed in merged.items():
            print(f"    merged into {keeper}: {', '.join(absorbed)}", flush=True)

        for appliance in labels.columns:
            scores = evaluate(features, labels[appliance], kind=kind)
            if scores is None:
                continue
            control = evaluate(clock, labels[appliance], kind=kind)
            if control is None:
                continue

            truth = scores.pop("_truth")
            pred_meter = scores.pop("_pred")
            clock_truth = control["_truth"]
            pred_clock = control["_pred"]

            # Both conditions run over the same rows and the same folds, so the two
            # prediction vectors line up. Check rather than assume: a silent misalignment
            # would produce a plausible-looking but meaningless interval.
            if len(truth) != len(clock_truth) or not np.array_equal(truth, clock_truth):
                print(f"    {appliance}: condition mismatch, skipping CI", flush=True)
                lo = hi = np.nan
            else:
                lo, hi = lift_interval(truth, pred_meter, pred_clock)

            clock_ba = control["balanced_accuracy"]
            lift = scores["balanced_accuracy"] - clock_ba
            rows.append(
                {
                    "dataset": house.dataset,
                    "house": house.house_id,
                    "interval": interval,
                    "appliance": appliance,
                    "model": kind,
                    **scores,
                    "balanced_accuracy_clock": clock_ba,
                    "lift_over_clock": lift,
                    "lift_lo": lo,
                    "lift_hi": hi,
                    # A leak we can actually claim: the interval excludes zero.
                    "significant": bool(lo > 0) if np.isfinite(lo) else False,
                    "duty_cycle": duty[appliance],
                    "always_on": duty[appliance] >= ALWAYS_ON_DUTY,
                }
            )
        # Checkpoint after every interval. Long sweeps have been interrupted, and losing an
        # hour of completed levels because the write only happens at the end is avoidable.
        if checkpoint is not None:
            pd.DataFrame(rows).to_csv(checkpoint, index=False)

        measured = sum(r["interval"] == interval for r in rows)
        print(
            f"  {house.label} @ {interval:>6}: "
            f"{measured}/{len(labels.columns)} appliances measured",
            flush=True,
        )
    return pd.DataFrame(rows)


def load_mix(house: House) -> pd.DataFrame:
    """Descriptors that explain why one household's curve sits where it does.

    Duty cycle, typical ON power, and contrast against the household baseline. Contrast is
    the quantity that should predict recoverability: an appliance that barely moves the
    aggregate needle is hard to see at any interval.
    """
    baseline = float(house.aggregate.quantile(0.05))
    rows = []
    for name, power in house.appliances.items():
        thresh = on_threshold(power)
        on = power > thresh
        on_power = float(power[on].mean()) if on.any() else 0.0
        rows.append(
            {
                "dataset": house.dataset,
                "house": house.house_id,
                "appliance": name,
                "duty_cycle": float(on.mean()),
                "mean_on_power_w": on_power,
                "baseline_w": baseline,
                "contrast_ratio": on_power / baseline if baseline > 0 else np.nan,
                "on_threshold_w": thresh,
            }
        )
    return pd.DataFrame(rows)


def restrict(house: House, start: str, end: str) -> House:
    """Cut a household to a calendar window.

    Used for the matched-window control. iAWE covers 67 summer days while UK-DALE house 2
    spans 234 days across seasons, and a shorter, more uniform record makes household
    routines look more regular, which raises the clock baseline. Since both were recorded in
    2013, the British household can be cut to iAWE's exact window, so any remaining
    difference cannot be attributed to record length or season.
    """
    lo, hi = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    aggregate = house.aggregate.loc[lo:hi]
    appliances = house.appliances.loc[lo:hi]
    if aggregate.empty:
        raise ValueError(f"{house.label}: no data in {start}..{end}")
    return House(house.dataset, f"{house.house_id}_matched", aggregate, appliances)
