"""
Dataset loaders. Each returns a `House`, so the analysis code never learns which dataset
it is looking at.

UK-DALE stores whitespace-separated `.dat` files of unix timestamp and power, one file per
metered channel, with `labels.dat` mapping channel numbers to appliance names.
"""

from pathlib import Path

import pandas as pd

from privacy_curve import House

DATA = Path(__file__).resolve().parent.parent / "data"

# UK-DALE mains.dat carries extra electrical columns beyond active power. Names follow the
# dataset documentation; we only use active power.
MAINS_COLUMNS = ["timestamp", "active_power", "apparent_power", "voltage"]

# Channels that are not appliances, or that carry no usable signal.
SKIP_APPLIANCES = {"aggregate", "mains"}


def _read_channel(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read one whitespace-separated UK-DALE channel file."""
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=columns,
        engine="c",
    )
    if columns is None:
        frame.columns = ["timestamp", "power"][: frame.shape[1]]
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
    return frame.set_index("timestamp").sort_index()


def _read_labels(path: Path) -> dict[int, str]:
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            labels[int(parts[0])] = parts[1].strip()
    return labels


def load_ukdale_house(house_id: str, root: Path | None = None,
                      resample: str = "6s") -> House:
    """Load one UK-DALE household.

    Channels are sampled at slightly different instants, so everything is resampled onto a
    shared grid before being combined. Without that the appliance frame would be mostly NaN
    from timestamp misalignment rather than from missing data.
    """
    root = (root or DATA / "ukdale") / house_id
    labels = _read_labels(root / "labels.dat")

    mains_path = root / "mains.dat"
    if mains_path.exists():
        mains = _read_channel(mains_path, MAINS_COLUMNS)
        aggregate = mains["active_power"]
    else:
        # Fall back to whichever channel labels.dat calls the aggregate.
        agg_channel = next(n for n, name in labels.items() if name in SKIP_APPLIANCES)
        aggregate = _read_channel(root / f"channel_{agg_channel}.dat")["power"]

    aggregate = aggregate.resample(resample).mean().dropna()

    appliances = {}
    for number, name in sorted(labels.items()):
        if name in SKIP_APPLIANCES:
            continue
        path = root / f"channel_{number}.dat"
        if not path.exists() or path.stat().st_size == 0:
            continue
        series = _read_channel(path)["power"].resample(resample).mean()
        # Distinct channels can share an appliance name (two fridges, several lamps).
        key = name if name not in appliances else f"{name}_{number}"
        appliances[key] = series

    frame = pd.DataFrame(appliances)

    # Restrict to the span where aggregate and submeters overlap, so coverage gaps in one
    # do not masquerade as OFF periods in the other.
    start = max(aggregate.index.min(), frame.index.min())
    end = min(aggregate.index.max(), frame.index.max())
    aggregate = aggregate.loc[start:end]
    frame = frame.loc[start:end].reindex(aggregate.index).interpolate(limit=5)

    return House("UK-DALE", house_id, aggregate, frame.dropna(axis=1, how="all"))


# --- iAWE (India) -----------------------------------------------------------------
#
# 12 channels: two mains and ten submetered appliances, 1 Hz, Delhi, summer 2013.
# Exported from MySQL, so nulls appear as the literal two characters backslash-N.
IAWE_ROOT = Path(__file__).resolve().parent.parent / "electricity" / "electricity"
IAWE_NULL = "\\N"

# Channels 1 and 2 are both labelled "mains". Which one plays the utility meter is decided
# by coverage at load time rather than assumed; see load_iawe_house.
IAWE_MAINS = (1, 2)


def _read_iawe_channel(path: Path, resample: str) -> pd.Series:
    """One iAWE channel as watts on a DatetimeIndex, resampled to a shared grid.

    Only timestamp and W are read. The other columns (VAR, VA, f, V, PF, A) are real
    measurements but a utility meter reporting interval energy does not expose them, and
    reading them would multiply memory for nothing.
    """
    frame = pd.read_csv(
        path,
        usecols=["timestamp", "W"],
        na_values=[IAWE_NULL],
        dtype={"timestamp": "int64"},
    )
    power = pd.to_numeric(frame["W"], errors="coerce")
    power.index = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
    # Duplicate timestamps appear in a few channels; keep the first.
    power = power[~power.index.duplicated(keep="first")].sort_index()
    return power.resample(resample).mean()


def load_iawe_house(root: Path | None = None, resample: str = "6s") -> House:
    """Load the iAWE household.

    Resampled to UK-DALE's 6 s native grid by default so both datasets go through an
    identical pipeline and any difference in the interval curve cannot be an artefact of
    one being processed at a finer base rate than the other.
    """
    root = root or IAWE_ROOT
    labels = _read_labels(root / "labels.dat")

    mains = {}
    for number in IAWE_MAINS:
        path = root / f"{number}.csv"
        if path.exists():
            mains[number] = _read_iawe_channel(path, resample)

    if not mains:
        raise FileNotFoundError(f"no mains channel found under {root}")

    # Pick the mains channel with the most real coverage. Channel 1 reads zero across the
    # opening of the record, so choosing by file size or by number would be wrong.
    def coverage(series: pd.Series) -> float:
        return float((series.notna() & (series > 0)).mean())

    best = max(mains, key=lambda n: coverage(mains[n]))
    aggregate = mains[best].dropna()
    print(f"  iAWE mains: using channel {best} "
          f"({', '.join(f'ch{n} coverage {coverage(s):.3f}' for n, s in mains.items())})")

    appliances = {}
    for number, name in sorted(labels.items()):
        if number in IAWE_MAINS:
            continue
        path = root / f"{number}.csv"
        if not path.exists():
            continue
        key = name.replace(" ", "_")
        # Two air conditioners share a label; keep them distinct.
        if key in appliances:
            key = f"{key}_{number}"
        appliances[key] = _read_iawe_channel(path, resample)

    frame = pd.DataFrame(appliances)

    start = max(aggregate.index.min(), frame.index.min())
    end = min(aggregate.index.max(), frame.index.max())
    aggregate = aggregate.loc[start:end]
    frame = frame.loc[start:end].reindex(aggregate.index).interpolate(limit=5)

    return House("iAWE", "delhi_1", aggregate, frame.dropna(axis=1, how="all"))


# --- REFIT (20 UK households) -----------------------------------------------------
#
# CSV files carry no header. Columns are: unix timestamp, aggregate, then nine appliance
# channels. Appliance names come from MetaData_Tables.xlsx, one sheet per house.
#
# Note for the coverage argument: REFIT's own metadata records how many appliances each
# household OWNS (15 to 35) against the nine it submeters, so a low metered fraction here is
# documented by the dataset itself rather than inferred by us.
REFIT_ROOT = DATA / "REFITPowerData111215"
REFIT_META = DATA / "MetaData_Tables.xlsx"
REFIT_COLUMNS = ["timestamp", "aggregate"] + [f"appliance_{i}" for i in range(1, 10)]


def refit_appliance_names(house_number: int) -> dict[int, str]:
    """Appliance names for one REFIT house, from the metadata workbook."""
    try:
        sheet = pd.read_excel(REFIT_META, sheet_name=f"House {house_number}", header=None)
    except Exception:  # noqa: BLE001 - fall back to generic names
        return {}
    names = {}
    for _, row in sheet.iterrows():
        try:
            number = int(row.iloc[0])
        except (ValueError, TypeError):
            continue
        label = str(row.iloc[1]).strip()
        if 1 <= number <= 9 and label and label.lower() != "nan":
            names[number] = label.replace(" ", "_").replace("(", "").replace(")", "")
    return names


def load_refit_house(house_number: int, root: Path | None = None,
                     resample: str = "1min") -> House:
    """Load one REFIT household.

    Resampled on read: the raw files hold about 7.6 million 8-second rows each, and the
    survey only needs a ratio, so carrying the native resolution would cost memory for no
    gain.
    """
    root = root or REFIT_ROOT
    path = root / f"House{house_number}.csv"
    frame = pd.read_csv(path, header=None, names=REFIT_COLUMNS,
                        usecols=range(len(REFIT_COLUMNS)),
                        dtype={"timestamp": "int64"}, low_memory=False)
    frame.index = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()

    aggregate = pd.to_numeric(frame["aggregate"], errors="coerce")
    aggregate = aggregate.resample(resample).mean().dropna()

    names = refit_appliance_names(house_number)
    appliances = {}
    for i in range(1, 10):
        col = pd.to_numeric(frame[f"appliance_{i}"], errors="coerce")
        series = col.resample(resample).mean()
        if series.notna().sum() == 0:
            continue
        appliances[names.get(i, f"appliance_{i}")] = series

    table = pd.DataFrame(appliances)
    start = max(aggregate.index.min(), table.index.min())
    end = min(aggregate.index.max(), table.index.max())
    aggregate = aggregate.loc[start:end]
    table = table.loc[start:end].reindex(aggregate.index).interpolate(limit=5)

    return House("REFIT", f"house_{house_number}", aggregate,
                 table.dropna(axis=1, how="all"))
