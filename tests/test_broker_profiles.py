"""Tests for Exness & Headway broker profiles, cost calculations, symbol mapping, and HMR/news guards."""

from datetime import UTC, datetime

import pytest

from scalping_ai.brokers.news_filter import NewsEvent, SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import load_broker_profile, load_instruments


def test_exness_and_headway_symbol_mapping():
    instruments = load_instruments()

    ex_std = BrokerAdapter(load_broker_profile("exness_standard"), instruments)
    assert ex_std.to_broker_symbol("XAUUSD") == "XAUUSDm"
    assert ex_std.to_broker_symbol("NAS100") == "USTECm"
    assert ex_std.to_canonical_symbol("XAUUSDm") == "XAUUSD"
    assert ex_std.to_canonical_symbol("USTECm") == "NAS100"

    hw_cent = BrokerAdapter(load_broker_profile("headway_cent"), instruments)
    assert hw_cent.to_broker_symbol("EURUSD") == "EURUSDc"
    assert hw_cent.to_canonical_symbol("EURUSDc") == "EURUSD"


def test_round_turn_cost_exness_raw_vs_headway_pro():
    instruments = load_instruments()
    ex_raw = BrokerAdapter(load_broker_profile("exness_raw"), instruments)
    hw_pro = BrokerAdapter(load_broker_profile("headway_pro"), instruments)

    c_ex = ex_raw.estimate_round_turn_cost("XAUUSD", price=2650.0)
    c_hw = hw_pro.estimate_round_turn_cost("XAUUSD", price=2650.0)

    # Exness Raw: $7/lot on XAUUSD ($10/pip) -> 0.70 pips commission equivalent
    assert c_ex.commission_equiv_pips == pytest.approx(0.7, rel=1e-4)
    # Headway Pro: $3/lot on XAUUSD ($10/pip) -> 0.30 pips commission equivalent
    assert c_hw.commission_equiv_pips == pytest.approx(0.3, rel=1e-4)
    assert c_ex.total_cost_pips > 0
    assert c_hw.total_cost_pips > 0


def test_cent_account_pnl_and_usdjpy_dynamic_pip_value():
    instruments = load_instruments()
    hw_cent = BrokerAdapter(load_broker_profile("headway_cent"), instruments)
    ex_raw = BrokerAdapter(load_broker_profile("exness_raw"), instruments)

    # 10 pips on 1.00 lot EURUSD: Standard=$100, Cent (0.01x)=$1.00
    gross_cent, comm_cent, net_cent = hw_cent.calculate_pnl_usd(
        symbol="EURUSD", direction=1, entry_price=1.1000, exit_price=1.1010, lots=1.0
    )
    assert comm_cent == 0.0
    assert gross_cent == pytest.approx(1.0, rel=1e-4)
    assert net_cent == pytest.approx(1.0, rel=1e-4)

    # USDJPY at 150.00 -> 1 pip = (0.01 * 100,000) / 150 = $6.6667 per standard lot
    jpy_inst = ex_raw.get_instrument("USDJPY")
    assert jpy_inst.pip_value_usd(price=150.0, contract_multiplier=1.0) == pytest.approx(
        1000.0 / 150.0, rel=1e-4
    )


def test_exness_hmr_news_and_rollover_blackout():
    instruments = load_instruments()
    ex_prof = load_broker_profile("exness_raw")
    nfp_event = NewsEvent(
        timestamp_utc=datetime(2026, 3, 6, 13, 30, tzinfo=UTC),
        currency="USD",
        impact="HIGH",
        title="US Non-Farm Payrolls",
    )
    guard = SessionAndNewsGuard(ex_prof, news_events=[nfp_event])
    xau = instruments["XAUUSD"]

    # 10 minutes before NFP -> blocked by Exness 15m HMR window
    ok, reason = guard.can_trade_timestamp(datetime(2026, 3, 6, 13, 20, tzinfo=UTC), xau)
    assert not ok
    assert "high_impact_news_hmr" in reason

    # 10 minutes after NFP -> allowed again (after 5m window)
    ok_after, _ = guard.can_trade_timestamp(datetime(2026, 3, 6, 13, 40, tzinfo=UTC), xau)
    assert ok_after

    # Daily rollover 21:15 UTC -> blocked
    ok_roll, reason_roll = guard.can_trade_timestamp(
        datetime(2026, 3, 4, 21, 15, tzinfo=UTC), xau
    )
    assert not ok_roll
    assert reason_roll == "daily_rollover_spread_blackout"

    # BTCUSD trades 24/7 (not blocked by weekend or FX session)
    btc = instruments["BTCUSD"]
    ok_btc, _ = guard.can_trade_timestamp(datetime(2026, 3, 7, 10, 0, tzinfo=UTC), btc)
    assert ok_btc
