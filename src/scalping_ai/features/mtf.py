"""Strictly causal Multi-Timeframe (MTF) confluence features (M15 / H1 -> M1 / M5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPS = 1e-12


def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _compute_htf_atr(htf: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = htf["close"].shift(1)
    tr = pd.concat(
        [
            htf["high"] - htf["low"],
            (htf["high"] - prev_close).abs(),
            (htf["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return _wilder_ema(tr, period)


def _compute_htf_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder_ema(gain, period)
    avg_loss = _wilder_ema(loss, period)
    rs = avg_gain / (avg_loss + _EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def build_mtf_confluence_features(
    df: pd.DataFrame,
    base_ribbon_align: pd.Series,
    mtf_rules: list[str] | None = None,
) -> pd.DataFrame:
    """Resample M1/M5 OHLCV to higher timeframes with strict right-labeled causality.

    Using `closed="left", label="right"` guarantees that a higher-timeframe bucket
    `[t0, t1)` is stamped at `t1` (its completion time). When forward-filled onto
    the base timeframe index via `reindex(df.index, method="ffill")`, bar `t` ONLY
    ever sees higher-timeframe candles whose constituent bars are strictly `< t`
    (zero look-ahead bias, even on HTF boundary candles).
    """
    rules = mtf_rules or ["15min", "60min"]
    base_close = df["close"].astype(np.float64)
    feats: dict[str, pd.Series] = {}
    trend_dirs: list[pd.Series] = []

    for rule in rules:
        tag = rule.lower().replace(" ", "")
        htf = (
            df[["open", "high", "low", "close", "volume"]]
            .resample(rule, closed="left", label="right")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna(subset=["open", "high", "low", "close"])
        )

        # Adapt EMA/ATR warmup gracefully if live MT5 buffer has ~200 bars
        n_htf = len(htf)
        fast_span = min(13, max(4, n_htf // 6))
        slow_span = min(34, max(8, n_htf // 3))
        atr_period = min(14, max(4, n_htf // 8))
        rsi_period = min(14, max(4, n_htf // 8))

        htf_close = htf["close"].astype(np.float64)
        ema_fast = htf_close.ewm(span=fast_span, adjust=False).mean()
        ema_slow = htf_close.ewm(span=slow_span, adjust=False).mean()
        htf_atr = _compute_htf_atr(htf, period=atr_period).clip(lower=_EPS)
        htf_rsi = (_compute_htf_rsi(htf_close, period=rsi_period) - 50.0) / 50.0

        htf_trend_dir = np.sign(ema_fast - ema_slow)
        htf_ema_spread = (ema_fast - ema_slow) / htf_atr
        htf_ema_slope = (ema_fast - ema_fast.shift(2)) / htf_atr

        # Strictly causal forward-fill onto base index (fill early warmup with 0.0)
        aligned_ema_fast = ema_fast.reindex(df.index, method="ffill")
        aligned_atr = htf_atr.reindex(df.index, method="ffill").clip(lower=_EPS)
        aligned_trend = htf_trend_dir.reindex(df.index, method="ffill").fillna(0.0)
        aligned_spread = htf_ema_spread.reindex(df.index, method="ffill").fillna(0.0)
        aligned_slope = htf_ema_slope.reindex(df.index, method="ffill").fillna(0.0)
        aligned_rsi = htf_rsi.reindex(df.index, method="ffill").fillna(0.0)
        aligned_dist = ((base_close - aligned_ema_fast) / aligned_atr).fillna(0.0)

        feats[f"mtf_{tag}_trend_dir"] = aligned_trend
        feats[f"mtf_{tag}_ema_spread"] = aligned_spread
        feats[f"mtf_{tag}_ema_slope"] = aligned_slope
        feats[f"mtf_{tag}_dist_ema_atr"] = aligned_dist
        feats[f"mtf_{tag}_rsi"] = aligned_rsi
        trend_dirs.append(aligned_trend)

    # Composite MTF confluence score in [-1, +1] combining base ribbon + all HTF trends
    if trend_dirs:
        stack = pd.concat([base_ribbon_align.fillna(0.0), *trend_dirs], axis=1)
        feats["mtf_confluence_score"] = stack.mean(axis=1)
    else:
        feats["mtf_confluence_score"] = base_ribbon_align.fillna(0.0)

    return pd.DataFrame(feats, index=df.index)
