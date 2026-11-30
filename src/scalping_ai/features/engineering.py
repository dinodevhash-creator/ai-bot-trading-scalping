"""Strictly causal (zero look-ahead) scalping feature engineering for M1/M5 multi-asset trading."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scalping_ai.config import FeatureConfig, InstrumentSpec

_EPS = 1e-12


def _wilder_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Strictly causal Wilder ATR."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return _wilder_ema(tr, period)


def compute_rsi(close: pd.Series, period: int = 9) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = _wilder_ema(gain, period)
    avg_loss = _wilder_ema(loss, period)
    rs = avg_gain / (avg_loss + _EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def build_scalping_features(
    df: pd.DataFrame,
    cfg: FeatureConfig,
    instrument: InstrumentSpec | None = None,
    default_spread_price: float = 0.0,
) -> pd.DataFrame:
    """Compute strictly causal scalping features; every value at bar `t` uses only `0..t`.

    All features are scale-invariant so the pipeline generalizes across Gold, FX Majors,
    Crypto, and Equity Indices.
    """
    close = df["close"].astype(np.float64)
    open_ = df["open"].astype(np.float64)
    high = df["high"].astype(np.float64)
    low = df["low"].astype(np.float64)
    vol = df["volume"].astype(np.float64)

    spread = (
        df["spread"].astype(np.float64).fillna(default_spread_price)
        if "spread" in df.columns
        else pd.Series(default_spread_price, index=df.index, dtype=np.float64)
    )

    atr = compute_atr(df, cfg.atr_period)
    atr_safe = atr.clip(lower=_EPS)
    atr_slow = compute_atr(df, max(cfg.atr_period * 3, 42)).clip(lower=_EPS)

    feats: dict[str, pd.Series] = {}

    # 1. Multi-horizon returns & ATR-normalized momentum
    log_close = np.log(close.clip(lower=_EPS))
    for lag in cfg.return_lags:
        feats[f"log_ret_{lag}"] = log_close.diff(lag)
        feats[f"atr_ret_{lag}"] = (close - close.shift(lag)) / atr_safe

    # 2. EMA Ribbon structure, alignment & causal slopes
    ema_fast = close.ewm(span=cfg.ema_fast, adjust=False).mean()
    ema_mid = close.ewm(span=cfg.ema_mid, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.ema_slow, adjust=False).mean()
    ema_trend = close.ewm(span=cfg.ema_trend, adjust=False).mean()

    feats["dist_ema_fast_atr"] = (close - ema_fast) / atr_safe
    feats["dist_ema_mid_atr"] = (close - ema_mid) / atr_safe
    feats["dist_ema_slow_atr"] = (close - ema_slow) / atr_safe
    feats["dist_ema_trend_atr"] = (close - ema_trend) / atr_safe

    feats["ema_fast_mid_spread"] = (ema_fast - ema_mid) / atr_safe
    feats["ema_mid_slow_spread"] = (ema_mid - ema_slow) / atr_safe
    feats["ema_slow_trend_spread"] = (ema_slow - ema_trend) / atr_safe
    feats["ema_fast_slope"] = (ema_fast - ema_fast.shift(3)) / atr_safe
    feats["ema_mid_slope"] = (ema_mid - ema_mid.shift(5)) / atr_safe

    # Ribbon alignment score in [-1, 1]
    feats["ema_ribbon_align"] = (
        np.sign(ema_fast - ema_mid) + np.sign(ema_mid - ema_slow) + np.sign(ema_slow - ema_trend)
    ) / 3.0

    # 3. Candle microstructure & orderflow proxies
    bar_range = (high - low).clip(lower=_EPS)
    body = close - open_
    upper_wick = high - np.maximum(open_, close)
    lower_wick = np.minimum(open_, close) - low

    feats["bar_range_atr"] = bar_range / atr_safe
    feats["body_to_range"] = body / bar_range
    feats["body_atr"] = body / atr_safe
    feats["upper_wick_ratio"] = upper_wick / bar_range
    feats["lower_wick_ratio"] = lower_wick / bar_range
    feats["wick_imbalance"] = (lower_wick - upper_wick) / bar_range
    feats["close_pos_in_bar"] = (close - low) / bar_range

    # Rolling microstructure: Kaufman Efficiency Ratio (trend purity over 10 bars)
    net_move_10 = (close - close.shift(10)).abs()
    sum_move_10 = close.diff().abs().rolling(10, min_periods=10).sum().clip(lower=_EPS)
    feats["efficiency_ratio_10"] = net_move_10 / sum_move_10

    # Consecutive directional pressure (rolling mean of body sign)
    feats["bull_bar_ratio_8"] = (body > 0).astype(np.float64).rolling(8, min_periods=8).mean()

    # 4. Rolling VWAP & Bollinger squeeze/reversion metrics
    typical = (high + low + close) / 3.0
    pv = (typical * vol).rolling(cfg.vwap_window, min_periods=cfg.vwap_window).sum()
    v_sum = vol.rolling(cfg.vwap_window, min_periods=cfg.vwap_window).sum().clip(lower=_EPS)
    rolling_vwap = pv / v_sum
    feats["dist_vwap_atr"] = (close - rolling_vwap) / atr_safe

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std().clip(lower=_EPS)
    feats["bb_zscore_20"] = (close - bb_mid) / bb_std
    feats["bb_bandwidth_atr"] = (4.0 * bb_std) / atr_safe

    # Breakout proximity to 20-bar high/low
    roll_high_20 = high.rolling(20, min_periods=20).max()
    roll_low_20 = low.rolling(20, min_periods=20).min()
    feats["dist_high20_atr"] = (roll_high_20 - close) / atr_safe
    feats["dist_low20_atr"] = (close - roll_low_20) / atr_safe

    # 5. Oscillators (RSI, Stochastic, MACD)
    rsi = compute_rsi(close, cfg.rsi_period)
    feats["rsi"] = (rsi - 50.0) / 50.0
    feats["rsi_slope"] = (rsi - rsi.shift(3)) / 50.0

    stoch_low = low.rolling(cfg.stoch_period, min_periods=cfg.stoch_period).min()
    stoch_high = high.rolling(cfg.stoch_period, min_periods=cfg.stoch_period).max()
    stoch_k = (close - stoch_low) / (stoch_high - stoch_low).clip(lower=_EPS)
    stoch_d = stoch_k.rolling(3, min_periods=3).mean()
    feats["stoch_k"] = stoch_k - 0.5
    feats["stoch_kd_diff"] = stoch_k - stoch_d

    macd_fast = close.ewm(span=12, adjust=False).mean()
    macd_slow = close.ewm(span=26, adjust=False).mean()
    macd_line = macd_fast - macd_slow
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    feats["macd_hist_atr"] = (macd_line - macd_sig) / atr_safe

    # 6. Volatility & Tick-Volume Imbalance
    feats["atr_pct_price"] = atr / close.clip(lower=_EPS)
    feats["atr_expansion_ratio"] = atr / atr_slow

    vol_mean = vol.rolling(cfg.vol_zscore_window, min_periods=cfg.vol_zscore_window).mean()
    vol_std = vol.rolling(cfg.vol_zscore_window, min_periods=cfg.vol_zscore_window).std().clip(lower=_EPS)
    feats["volume_zscore"] = (vol - vol_mean) / vol_std

    signed_vol = vol * np.sign(body)
    sv_sum = signed_vol.rolling(10, min_periods=10).sum()
    v10_sum = vol.rolling(10, min_periods=10).sum().clip(lower=_EPS)
    feats["signed_vol_imbalance_10"] = sv_sum / v10_sum

    # 7. Broker spread microstructure (crucial for Exness/Headway scalping quality)
    feats["spread_to_atr"] = spread / atr_safe
    if instrument is not None and instrument.pip_size > 0:
        feats["spread_pips"] = spread / instrument.pip_size
    else:
        feats["spread_pips"] = spread

    # 8. Cyclical session / time-of-day encodings (UTC)
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute
    angle = 2.0 * np.pi * minute_of_day / 1440.0
    feats["tod_sin"] = pd.Series(np.sin(angle), index=idx, dtype=np.float64)
    feats["tod_cos"] = pd.Series(np.cos(angle), index=idx, dtype=np.float64)
    feats["is_london_ny_overlap"] = pd.Series(
        ((idx.hour >= 12) & (idx.hour < 16)).astype(np.float64),
        index=idx,
    )

    out = pd.DataFrame(feats, index=df.index)
    if cfg.enable_mtf_confluence:
        from scalping_ai.features.mtf import build_mtf_confluence_features

        mtf_df = build_mtf_confluence_features(
            df=df,
            base_ribbon_align=out["ema_ribbon_align"],
            mtf_rules=cfg.mtf_rules,
        )
        out = pd.concat([out, mtf_df], axis=1)

    # Auxiliary non-feature columns used downstream by regime/labeling/backtest
    out["__atr__"] = atr
    out["__spread__"] = spread
    return out


def get_feature_columns(feat_df: pd.DataFrame) -> list[str]:
    """Return model input feature columns (excluding internal `__*__` helper columns)."""
    return [c for c in feat_df.columns if not (c.startswith("__") and c.endswith("__"))]
