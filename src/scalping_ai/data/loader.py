"""MT5-compatible OHLCV + Spread data loader, normalizer, and integrity validator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scalping_ai.config import InstrumentSpec

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean OHLCV+Spread DataFrame with a strictly monotonic UTC DatetimeIndex."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Market DataFrame must have a DatetimeIndex.")

    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    out = out[~out.index.duplicated(keep="last")].sort_index()

    for col in REQUIRED_COLUMNS:
        if col not in out.columns:
            raise ValueError(f"Missing required OHLCV column '{col}'. Found: {list(out.columns)}")
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "spread" not in out.columns:
        out["spread"] = np.nan
    else:
        out["spread"] = pd.to_numeric(out["spread"], errors="coerce").clip(lower=0.0)

    out = out.dropna(subset=["open", "high", "low", "close"])
    out["volume"] = out["volume"].fillna(1.0).clip(lower=1.0)

    # Enforce OHLC envelope integrity
    out["high"] = np.maximum(out["high"], np.maximum(out["open"], out["close"]))
    out["low"] = np.minimum(out["low"], np.minimum(out["open"], out["close"]))

    return out[["open", "high", "low", "close", "volume", "spread"]]


def load_market_data(
    path: Path,
    instrument: InstrumentSpec | None = None,
    spread_in_points: bool | None = None,
) -> pd.DataFrame:
    """Load Parquet, standard CSV, or raw MetaTrader 5 tab-delimited bar export CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Market data file not found: {path}")

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        return validate_ohlcv(df)

    # Sniff separator (MT5 exports use '\t', standard CSV uses ',')
    with path.open("r", encoding="utf-8-sig") as fh:
        header_line = fh.readline()
    sep = "\t" if "\t" in header_line else ","
    df = pd.read_csv(path, sep=sep)

    # Normalize column headers (strip MT5 angle brackets <DATE>, <OPEN>, etc.)
    cleaned_cols = {c: c.strip().strip("<>").lower() for c in df.columns}
    df = df.rename(columns=cleaned_cols)

    # Handle MT5 <DATE> + <TIME> columns
    if "date" in df.columns and "time" in df.columns:
        ts = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str),
            utc=True,
            errors="coerce",
        )
        df = df.assign(timestamp=ts).dropna(subset=["timestamp"]).set_index("timestamp")
        is_mt5_export = True
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")
        is_mt5_export = False
    elif "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.set_index("datetime")
        is_mt5_export = False
    else:
        raise ValueError(
            f"Could not find timestamp columns in {path}. Columns: {list(df.columns)}"
        )

    # Map tickvol -> volume if MT5 export
    if "volume" not in df.columns and "tickvol" in df.columns or "tickvol" in df.columns and (df["volume"].fillna(0) == 0).all():
        df["volume"] = df["tickvol"]

    # Convert MT5 integer spread (in points) to price units
    use_points = spread_in_points if spread_in_points is not None else is_mt5_export
    if use_points and "spread" in df.columns and instrument is not None:
        df["spread"] = pd.to_numeric(df["spread"], errors="coerce") * instrument.point

    return validate_ohlcv(df)


def save_market_data(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = validate_ohlcv(df)
    if path.suffix.lower() == ".parquet":
        clean.to_parquet(path)
    else:
        clean.to_csv(path, index_label="timestamp")
    return path
