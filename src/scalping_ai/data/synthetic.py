"""Realistic regime-switching intraday OHLCV + Spread generator for offline testing & benchmarking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scalping_ai.config import InstrumentSpec

_BASE_PRICES: dict[str, tuple[float, float]] = {
    # (initial_price, base_m5_bar_volatility_price)
    "XAUUSD": (2650.0, 1.85),
    "EURUSD": (1.0850, 0.00055),
    "GBPUSD": (1.2720, 0.00075),
    "USDJPY": (152.50, 0.075),
    "BTCUSD": (92000.0, 135.0),
    "US30": (43500.0, 28.0),
    "NAS100": (20800.0, 18.5),
}

_TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15}


def generate_realistic_scalping_data(
    instrument: InstrumentSpec,
    timeframe: str = "M5",
    n_bars: int = 4500,
    typical_spread_pips: float = 0.8,
    seed: int = 42,
    start_utc: str = "2026-01-05 00:00:00",
) -> pd.DataFrame:
    """Generate intraday OHLCV+Spread series with session volatility, micro-trends & spread spikes.

    Includes subtle, realistic microstructure dynamics (momentum persistence in trending regimes,
    mean-reversion in ranging regimes, session liquidity cycles, and rollover spread widening)
    so the ML pipeline, feature causality checks, and Exness vs Headway cost backtests can be
    validated end-to-end before plugging in exported MT5 historical data.
    """
    rng = np.random.default_rng(seed)
    tf_min = _TF_MINUTES.get(timeframe.upper(), 5)
    scale_tf = np.sqrt(tf_min / 5.0)

    base_price, base_sigma = _BASE_PRICES.get(instrument.symbol, (100.0, 0.25))
    sigma_bar = base_sigma * scale_tf

    # Build weekday trading timestamps (or 24/7 for crypto)
    raw_idx = pd.date_range(start=start_utc, periods=int(n_bars * 1.55), freq=f"{tf_min}min", tz="UTC")
    if not instrument.is_24_7:
        valid_mask = (raw_idx.weekday < 5) | ((raw_idx.weekday == 6) & (raw_idx.hour >= 22))
        idx = raw_idx[valid_mask][:n_bars]
    else:
        idx = raw_idx[:n_bars]
    n = len(idx)

    # Hidden Markov-like market regimes: 0=range, 1=bull trend, -1=bear trend, 2=vol shock
    regimes = np.zeros(n, dtype=np.int8)
    state = 0
    for i in range(n):
        u = rng.random()
        if state == 0:
            if u < 0.025:
                state = 1
            elif u < 0.050:
                state = -1
            elif u < 0.056:
                state = 2
        elif state in (1, -1):
            if u < 0.055:
                state = 0
            elif u < 0.062:
                state = -state
        else:  # vol shock dissipates quickly
            if u < 0.30:
                state = 0
        regimes[i] = state

    opens = np.empty(n, dtype=np.float64)
    highs = np.empty(n, dtype=np.float64)
    lows = np.empty(n, dtype=np.float64)
    closes = np.empty(n, dtype=np.float64)
    volumes = np.empty(n, dtype=np.float64)
    spreads = np.empty(n, dtype=np.float64)

    price = base_price
    ema_anchor = base_price
    prev_ret = 0.0
    hours = idx.hour.to_numpy()

    for i in range(n):
        h = int(hours[i])
        # Session liquidity multiplier (London 7-16 UTC, NY 12-20 UTC)
        if 12 <= h < 16:
            sess_vol = 1.35
            spread_mult = 0.85
        elif (7 <= h < 12) or (16 <= h < 20):
            sess_vol = 1.10
            spread_mult = 1.00
        elif h == 21 and not instrument.is_24_7:
            sess_vol = 0.65
            spread_mult = 2.60  # Rollover spread widening
        else:
            sess_vol = 0.65
            spread_mult = 1.25

        reg = int(regimes[i])
        vol = sigma_bar * sess_vol * (2.4 if reg == 2 else 1.0)

        # Microstructure drift: trend continuation vs range mean reversion
        if reg == 1:
            drift = 0.24 * vol + 0.18 * prev_ret
        elif reg == -1:
            drift = -0.24 * vol + 0.18 * prev_ret
        elif reg == 0:
            drift = -0.14 * (price - ema_anchor) - 0.12 * prev_ret
        else:
            drift = 0.0

        noise = rng.normal(0.0, vol)
        ret = drift + noise

        o = price
        c = max(instrument.point * 10, o + ret)
        upper_wick = abs(rng.normal(0.0, vol * 0.55))
        lower_wick = abs(rng.normal(0.0, vol * 0.55))
        hi = max(o, c) + upper_wick
        lo = max(instrument.point * 5, min(o, c) - lower_wick)

        # Tick volume correlates with session + absolute move
        tick_vol = max(15.0, (120.0 * sess_vol) * (1.0 + abs(ret) / max(vol, 1e-9)) * rng.uniform(0.75, 1.35))

        # Dynamic spread in price units
        sp_pips = max(
            0.05,
            typical_spread_pips * spread_mult * (1.5 if reg == 2 else 1.0) * rng.uniform(0.8, 1.25),
        )
        sp_price = sp_pips * instrument.pip_size

        opens[i] = round(o, instrument.digits)
        highs[i] = round(hi, instrument.digits)
        lows[i] = round(lo, instrument.digits)
        closes[i] = round(c, instrument.digits)
        volumes[i] = round(tick_vol, 1)
        spreads[i] = round(sp_price, instrument.digits + 1)

        ema_anchor = 0.94 * ema_anchor + 0.06 * c
        prev_ret = c - o
        price = c

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "spread": spreads,
        },
        index=idx,
    )
