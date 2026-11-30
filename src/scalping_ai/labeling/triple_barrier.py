"""Cost-aware Triple-Barrier labeling (Lopez de Prado) tailored for Exness & Headway scalping."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import LabelingConfig


def generate_triple_barrier_labels(
    df: pd.DataFrame,
    atr: pd.Series,
    cfg: LabelingConfig,
    broker: BrokerAdapter | None = None,
    symbol: str | None = None,
) -> pd.Series:
    """Create 3-class labels {-1: SELL, 0: FLAT, +1: BUY} accounting for broker round-turn friction.

    A bar is labeled +1 (BUY) only if a realistic long trade (including spread, slippage, and
    commission) hits its TP barrier strictly before its SL barrier within `max_holding_bars`,
    AND the opposite short trade does not simultaneously succeed. This eliminates noisy mid-price
    labels that fail in live Exness/Headway execution.
    """
    n = len(df)
    labels = np.zeros(n, dtype=np.int8)

    closes = df["close"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    atr_arr = atr.to_numpy(dtype=np.float64)
    spreads = (
        df["spread"].to_numpy(dtype=np.float64)
        if "spread" in df.columns
        else np.zeros(n, dtype=np.float64)
    )

    horizon = cfg.max_holding_bars

    for i in range(n - horizon - 1):
        a = atr_arr[i]
        if not np.isfinite(a) or a <= 0:
            continue

        entry_mid = closes[i]
        tp_dist = cfg.tp_atr_multiplier * a
        sl_dist = cfg.sl_atr_multiplier * a

        # Exact round-turn broker friction in price units
        cost_price = 0.0
        if cfg.include_broker_costs_in_label and broker is not None and symbol is not None:
            obs_sp = spreads[i] if np.isfinite(spreads[i]) else None
            cost_info = broker.estimate_round_turn_cost(
                symbol=symbol,
                price=entry_mid,
                observed_spread_price=obs_sp,
            )
            cost_price = cost_info.total_cost_price

        # Skip bars where broker costs destroy risk-reward edge
        net_tp = tp_dist - cost_price
        net_sl = sl_dist + cost_price
        if net_tp <= 0 or (net_tp / max(net_sl, 1e-12)) < cfg.min_net_rr_ratio:
            labels[i] = 0
            continue

        # Long barriers in mid-price coordinates (conservative: must clear cost to hit TP)
        long_tp = entry_mid + tp_dist + cost_price
        long_sl = entry_mid - sl_dist + cost_price

        # Short barriers in mid-price coordinates
        short_tp = entry_mid - tp_dist - cost_price
        short_sl = entry_mid + sl_dist - cost_price

        long_outcome = 0  # +1 win, -1 loss, 0 timeout
        short_outcome = 0

        for j in range(i + 1, i + 1 + horizon):
            hi = highs[j]
            lo = lows[j]

            if long_outcome == 0:
                hit_sl = lo <= long_sl
                hit_tp = hi >= long_tp
                if hit_sl and hit_tp:
                    long_outcome = -1  # Conservative tie-breaker
                elif hit_sl:
                    long_outcome = -1
                elif hit_tp:
                    long_outcome = 1

            if short_outcome == 0:
                hit_sl = hi >= short_sl
                hit_tp = lo <= short_tp
                if hit_sl and hit_tp or hit_sl:
                    short_outcome = -1
                elif hit_tp:
                    short_outcome = 1

            if long_outcome != 0 and short_outcome != 0:
                break

        if long_outcome == 1 and short_outcome != 1:
            labels[i] = 1
        elif short_outcome == 1 and long_outcome != 1:
            labels[i] = -1
        else:
            labels[i] = 0

    return pd.Series(labels, index=df.index, name="label", dtype=np.int8)
