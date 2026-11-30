"""Strictly causal market regime classifier for filtering low-edge scalping environments."""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd

from scalping_ai.config import RegimeConfig
from scalping_ai.features.engineering import _EPS, _wilder_ema, compute_atr


class MarketRegime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    VOLATILITY_SPIKE = "VOLATILITY_SPIKE"
    LOW_LIQUIDITY = "LOW_LIQUIDITY"


def compute_adx_di(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Causal Wilder ADX, +DI, and -DI."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    atr = compute_atr(df, period).clip(lower=_EPS)
    plus_di = 100.0 * _wilder_ema(plus_dm, period) / atr
    minus_di = 100.0 * _wilder_ema(minus_dm, period) / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + _EPS)
    adx = _wilder_ema(dx, period)
    return adx, plus_di, minus_di


def detect_market_regime(df: pd.DataFrame, cfg: RegimeConfig) -> pd.DataFrame:
    """Classify each bar causally into a MarketRegime and emit `regime_tradeable` boolean mask."""
    adx, plus_di, minus_di = compute_adx_di(df, cfg.adx_period)
    atr = compute_atr(df, cfg.adx_period)

    # Causal rolling z-score of bar range to detect sudden news/volatility spikes
    bar_range = (df["high"] - df["low"]).astype(np.float64)
    range_mean = bar_range.rolling(60, min_periods=20).mean()
    range_std = bar_range.rolling(60, min_periods=20).std().clip(lower=_EPS)
    vol_z = (bar_range - range_mean) / range_std

    # Causal rolling ATR quantile rank over last 120 bars
    atr_rank = atr.rolling(120, min_periods=30).rank(pct=True)

    regimes = np.full(len(df), MarketRegime.RANGING.value, dtype=object)
    tradeable = np.ones(len(df), dtype=bool)

    adx_arr = adx.to_numpy()
    pdi_arr = plus_di.to_numpy()
    mdi_arr = minus_di.to_numpy()
    vol_z_arr = vol_z.to_numpy()
    atr_rank_arr = atr_rank.to_numpy()

    for i in range(len(df)):
        if np.isnan(adx_arr[i]) or np.isnan(atr_rank_arr[i]):
            regimes[i] = MarketRegime.LOW_LIQUIDITY.value
            tradeable[i] = False
            continue

        if vol_z_arr[i] >= cfg.vol_spike_zscore:
            regimes[i] = MarketRegime.VOLATILITY_SPIKE.value
            tradeable[i] = not cfg.block_vol_spike_entries
        elif atr_rank_arr[i] < cfg.min_atr_percentile:
            regimes[i] = MarketRegime.LOW_LIQUIDITY.value
            tradeable[i] = not cfg.block_dead_session
        elif adx_arr[i] >= cfg.trend_adx_threshold:
            if pdi_arr[i] >= mdi_arr[i]:
                regimes[i] = MarketRegime.TRENDING_UP.value
            else:
                regimes[i] = MarketRegime.TRENDING_DOWN.value
            tradeable[i] = True
        else:
            regimes[i] = MarketRegime.RANGING.value
            tradeable[i] = cfg.allow_ranging_mean_reversion

    return pd.DataFrame(
        {
            "adx": adx,
            "plus_di": plus_di,
            "minus_di": minus_di,
            "vol_zscore": vol_z,
            "atr_pct_rank": atr_rank,
            "regime": regimes,
            "regime_tradeable": tradeable,
        },
        index=df.index,
    )
