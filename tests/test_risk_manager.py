"""Unit tests for strict scalping RiskManager: lot sizing, spread guard, daily/total DD circuit breakers, cooldown."""

from datetime import UTC, datetime, timedelta

from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import load_broker_profile, load_instruments, load_strategy_config
from scalping_ai.risk.manager import RiskManager


def _make_rm(profile_name: str = "exness_raw", equity: float = 1000.0) -> RiskManager:
    instruments = load_instruments()
    prof = load_broker_profile(profile_name)
    adapter = BrokerAdapter(prof, instruments)
    guard = SessionAndNewsGuard(prof)
    strat = load_strategy_config()
    return RiskManager(strat.risk, adapter, guard, initial_equity=equity)


def test_dynamic_lot_sizing_and_spread_rejection():
    rm = _make_rm("exness_raw", equity=10000.0)
    ts = datetime(2026, 3, 4, 13, 0, tzinfo=UTC)  # London-NY overlap

    # Valid spread (0.7 pips = 0.07 price on XAUUSD), ATR=2.0
    ok = rm.evaluate_entry(
        symbol="XAUUSD",
        ts=ts,
        equity=10000.0,
        price=2650.0,
        spread_price=0.07,
        atr_price=2.0,
        sl_atr_mult=1.0,
        tp_atr_mult=1.6,
    )
    assert ok.approved
    # Risk 0.5% of $10,000 = $50; SL=20 pips ($200/lot) + $7 comm = $207/lot -> ~0.24 lots
    assert 0.20 <= ok.lot_size <= 0.25

    # Wide spread (3.0 pips = 0.30 price) -> rejected!
    wide = rm.evaluate_entry(
        symbol="XAUUSD",
        ts=ts,
        equity=10000.0,
        price=2650.0,
        spread_price=0.30,
        atr_price=2.0,
        sl_atr_mult=1.0,
        tp_atr_mult=1.6,
    )
    assert not wide.approved
    assert "spread_too_wide" in wide.reason


def test_daily_drawdown_circuit_breaker_and_next_day_reset():
    rm = _make_rm("headway_pro", equity=1000.0)
    day1 = datetime(2026, 3, 4, 14, 0, tzinfo=UTC)

    # First tick establishes day_start_equity = 1000
    rm.on_new_bar(day1, equity=1000.0)
    # Lose 3.0% (> max_daily_loss_pct 2.5%)
    res = rm.evaluate_entry(
        symbol="EURUSD",
        ts=day1 + timedelta(minutes=5),
        equity=970.0,
        price=1.0850,
        spread_price=0.00002,
        atr_price=0.0006,
        sl_atr_mult=1.0,
        tp_atr_mult=1.6,
    )
    assert not res.approved
    assert res.reason == "max_daily_loss_circuit_breaker"

    # Next trading day resets daily halt (total DD 3% < 8%)
    day2 = datetime(2026, 3, 5, 14, 0, tzinfo=UTC)
    res_next = rm.evaluate_entry(
        symbol="EURUSD",
        ts=day2,
        equity=970.0,
        price=1.0850,
        spread_price=0.00002,
        atr_price=0.0006,
        sl_atr_mult=1.0,
        tp_atr_mult=1.6,
    )
    assert res_next.approved


def test_consecutive_loss_cooldown():
    rm = _make_rm("exness_raw", equity=5000.0)
    ts = datetime(2026, 3, 4, 14, 0, tzinfo=UTC)

    for _ in range(rm.cfg.max_consecutive_losses):
        rm.on_trade_closed(-10.0)

    assert rm.state.cooldown_bars_remaining == rm.cfg.cooldown_bars_after_loss_streak
    blocked = rm.evaluate_entry(
        symbol="XAUUSD",
        ts=ts,
        equity=4960.0,
        price=2650.0,
        spread_price=0.07,
        atr_price=2.0,
        sl_atr_mult=1.0,
        tp_atr_mult=1.6,
    )
    assert not blocked.approved
    assert blocked.reason.startswith("loss_streak_cooldown")
