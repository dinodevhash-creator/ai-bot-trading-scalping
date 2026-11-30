"""Tests for advanced trading features: MTF confluence causality, Optuna tuning, News Calendar, Correlation Guard, Dynamic Risk Scaling, SQLite Journal, and Telegram Alerts."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scalping_ai.bridge.server import create_app
from scalping_ai.brokers.calendar import EconomicCalendarSync, parse_forexfactory_json
from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import (
    RuntimeSettings,
    load_broker_profile,
    load_instruments,
    load_strategy_config,
)
from scalping_ai.data.synthetic import generate_realistic_scalping_data
from scalping_ai.features.engineering import build_scalping_features, get_feature_columns
from scalping_ai.labeling.triple_barrier import generate_triple_barrier_labels
from scalping_ai.models.ensemble import HybridScalpingEnsemble
from scalping_ai.models.registry import save_model_artifact
from scalping_ai.models.tuner import tune_hybrid_ensemble
from scalping_ai.notifications.telegram import TelegramNotifier
from scalping_ai.risk.correlation import ActivePosition, CorrelationExposureGuard
from scalping_ai.risk.manager import RiskManager
from scalping_ai.storage.journal import TradeJournal


def test_mtf_confluence_strict_causality_on_htf_boundaries():
    instruments = load_instruments()
    strat = load_strategy_config()
    strat.features.enable_mtf_confluence = True
    strat.features.mtf_rules = ["15min", "60min"]
    inst = instruments["XAUUSD"]

    df_orig = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=480, seed=55)

    # Test multiple cutoffs including exact 15m and 60m boundaries (indices divisible by 3 & 12)
    for cutoff in (276, 277, 279, 288):
        df_pert = df_orig.copy()
        df_pert.iloc[cutoff + 1 :, df_pert.columns.get_loc("close")] *= 1.45
        df_pert.iloc[cutoff + 1 :, df_pert.columns.get_loc("high")] *= 1.65
        df_pert.iloc[cutoff + 1 :, df_pert.columns.get_loc("low")] *= 0.65

        f_orig = build_scalping_features(df_orig, strat.features, instrument=inst)
        f_pert = build_scalping_features(df_pert, strat.features, instrument=inst)
        cols = get_feature_columns(f_orig)

        assert "mtf_15min_trend_dir" in cols
        assert "mtf_60min_trend_dir" in cols
        assert "mtf_confluence_score" in cols

        pd.testing.assert_frame_equal(
            f_orig.iloc[: cutoff + 1][cols],
            f_pert.iloc[: cutoff + 1][cols],
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )


def test_correlation_guard_and_dynamic_risk_scaling():
    guard_corr = CorrelationExposureGuard(max_correlated_positions=2)

    # BUY EURUSD + BUY GBPUSD -> both are USD:-1
    existing = [
        ActivePosition(symbol="EURUSD", direction=1),
        ActivePosition(symbol="GBPUSD", direction=1),
    ]
    # BUY XAUUSD (also USD:-1) -> 3rd USD-short position -> BLOCKED!
    ok_xau, reason_xau = guard_corr.check_new_position("XAUUSD", 1, existing)
    assert not ok_xau
    assert "correlation_exposure_limit:USD:-" in reason_xau

    # SELL USDJPY is ALSO USD:-1 -> BLOCKED!
    ok_jpy, reason_jpy = guard_corr.check_new_position("USDJPY", -1, existing)
    assert not ok_jpy
    assert "correlation_exposure_limit:USD:-" in reason_jpy

    # SELL XAUUSD (USD:+1) and BUY BTCUSD (CRYPTO:+1) -> ALLOWED!
    assert guard_corr.check_new_position("XAUUSD", -1, existing)[0]
    assert guard_corr.check_new_position("BTCUSD", 1, existing)[0]

    # Dynamic equity-curve risk scaling inside RiskManager
    instruments = load_instruments()
    prof = load_broker_profile("exness_raw")
    adapter = BrokerAdapter(prof, instruments)
    news_guard = SessionAndNewsGuard(prof)
    strat = load_strategy_config()
    rm = RiskManager(strat.risk, adapter, news_guard, initial_equity=10000.0)

    # At peak -> 1.0x
    assert rm.compute_dynamic_risk_multiplier(10000.0) == pytest.approx(1.0)
    # 3 consecutive wins near peak -> boost 1.15x
    for _ in range(3):
        rm.on_trade_closed(25.0)
    assert rm.compute_dynamic_risk_multiplier(10075.0) == pytest.approx(1.15)
    # Tier-1 drawdown (2.5% from peak 10000) -> 0.75x
    assert rm.compute_dynamic_risk_multiplier(9750.0) == pytest.approx(0.75)
    # Tier-2 drawdown (5.0% from peak 10000) -> 0.50x
    assert rm.compute_dynamic_risk_multiplier(9500.0) == pytest.approx(0.50)


def test_economic_calendar_parser_cache_and_custom_merge(tmp_path: Path):
    now = datetime(2026, 4, 3, 12, 0, tzinfo=UTC)
    sample_ff = [
        {
            "title": "Non-Farm Employment Change",
            "country": "USD",
            "date": (now + timedelta(hours=1, minutes=30)).isoformat(),
            "impact": "High",
        },
        {
            "title": "Minor Bond Auction",
            "country": "EUR",
            "date": (now + timedelta(hours=2)).isoformat(),
            "impact": "Low",
        },
    ]
    parsed = parse_forexfactory_json(sample_ff, high_impact_only=True)
    assert len(parsed) == 1
    assert parsed[0].currency == "USD"

    import json

    cache_file = tmp_path / "news_calendar.json"
    custom_file = tmp_path / "custom_news_events.json"
    custom_file.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "timestamp_utc": (now + timedelta(hours=3)).isoformat(),
                        "currency": "ALL",
                        "impact": "HIGH",
                        "title": "Broker Maintenance",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cal = EconomicCalendarSync(cache_path=cache_file, custom_events_path=custom_file)
    cal.save_cache(parsed)
    loaded = cal.load_cache()
    assert len(loaded) == 2

    upcoming = cal.get_upcoming_events(now_utc=now, horizon_hours=24)
    assert len(upcoming) == 2


def test_optuna_auto_tuner_runs_cleanly(tmp_path: Path):
    instruments = load_instruments()
    strat = load_strategy_config()
    strat.model.n_splits = 2
    inst = instruments["EURUSD"]
    adapter = BrokerAdapter(load_broker_profile("headway_pro"), instruments)

    df = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=600, typical_spread_pips=0.2, seed=19)
    feat = build_scalping_features(df, strat.features, instrument=inst)
    labels = generate_triple_barrier_labels(df, feat["__atr__"], strat.labeling, adapter, "EURUSD")

    report = tmp_path / "tuning.json"
    tuned_cfg, result = tune_hybrid_ensemble(
        X_train=feat[get_feature_columns(feat)],
        y_train=labels,
        base_cfg=strat.model,
        symbol="EURUSD",
        timeframe="M5",
        broker_profile="headway_pro",
        n_trials=3,
        report_path=report,
    )
    assert report.exists()
    assert result.n_trials == 3
    assert 0.30 <= tuned_cfg.lgbm_weight <= 0.75
    assert np.isfinite(result.best_score)


def test_sqlite_journal_telegram_disabled_and_bridge_endpoints(tmp_path: Path):
    # Verify TelegramNotifier gracefully no-ops when unconfigured
    notifier = TelegramNotifier()
    assert not notifier.enabled
    assert notifier.send_message("hello") is False

    # Verify SQLite TradeJournal persistence & summary analytics
    db_path = tmp_path / "journal.db"
    journal = TradeJournal(db_path)
    journal.record_signal(
        broker_profile="exness_raw",
        canonical_symbol="XAUUSD",
        broker_symbol="XAUUSD",
        timeframe="M5",
        action="BUY",
        confidence=0.68,
        prob_buy=0.68,
        prob_sell=0.12,
        prob_flat=0.20,
        regime="TRENDING_UP",
        spread_pips=0.7,
        lot_size=0.10,
        sl_price=2648.0,
        tp_price=2654.0,
        reason="approved",
        latency_ms=14.2,
    )
    journal.record_trade("exness_raw", "XAUUSD", "XAUUSD", 24.5, "TP")
    journal.record_trade("exness_raw", "XAUUSD", "XAUUSD", -10.0, "SL")

    stats = journal.get_performance_summary(broker_profile="exness_raw")
    assert stats.total_signals_evaluated == 1
    assert stats.approved_entries == 1
    assert stats.total_closed_trades == 2
    assert stats.win_rate_pct == pytest.approx(50.0)
    assert stats.net_pnl == pytest.approx(14.5)
    assert stats.profit_factor == pytest.approx(2.45)

    # Verify new FastAPI endpoints (/news/upcoming and /journal/stats) + open_positions payload
    instruments = load_instruments()
    strat = load_strategy_config()
    strat.model.n_splits = 2
    strat.model.lgbm_params["n_estimators"] = 30
    strat.model.xgb_params["n_estimators"] = 30
    inst = instruments["XAUUSD"]
    ex_prof = load_broker_profile("exness_raw")
    adapter = BrokerAdapter(ex_prof, instruments)

    df = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=650, typical_spread_pips=0.7, seed=11)
    feat = build_scalping_features(df, strat.features, instrument=inst)
    labels = generate_triple_barrier_labels(df, feat["__atr__"], strat.labeling, adapter, "XAUUSD")
    ens = HybridScalpingEnsemble(strat.model)
    ens.fit(feat[get_feature_columns(feat)], labels)

    models_dir = tmp_path / "models"
    save_model_artifact(ens, models_dir, "XAUUSD", "M5", "exness_raw")

    settings = RuntimeSettings(
        scalping_broker_profile="exness_raw",
        scalping_bridge_token="adv_test_token",
        scalping_data_dir=tmp_path / "data",
        scalping_models_dir=models_dir,
        scalping_reports_dir=tmp_path / "reports",
        scalping_journal_db=tmp_path / "bridge_journal.db",
    )
    app = create_app(settings)
    client = TestClient(app)
    hdr = {"Authorization": "Bearer adv_test_token"}

    assert client.get("/news/upcoming", headers=hdr).status_code == 200
    assert client.get("/journal/stats", headers=hdr).status_code == 200
