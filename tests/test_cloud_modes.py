"""Tests for 100% Windows-free Cloud Trading modes: MetaApi Auto-Trade & Free Signal-Only Feeds."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from scalping_ai.bridge.server import BridgeState
from scalping_ai.cloud.free_feeds import FreeMarketFeedClient
from scalping_ai.cloud.metaapi_client import (
    AccountSnapshot,
    MetaApiCloudClient,
    OrderExecutionResult,
)
from scalping_ai.cloud.runner import CloudScalpingWorker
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


def test_parsers_for_metaapi_binance_and_twelvedata():
    meta_raw = [
        {
            "time": "2026-03-04T13:00:00.000Z",
            "open": 2650.0,
            "high": 2652.0,
            "low": 2649.5,
            "close": 2651.5,
            "tickVolume": 120,
            "spread": 8,
        }
    ]
    df_meta = MetaApiCloudClient.parse_metaapi_candles(meta_raw, point=0.01)
    assert len(df_meta) == 1
    assert df_meta["spread"].iloc[0] == pytest.approx(0.08)

    binance_raw = [
        [1772629200000, "92000.0", "92100.0", "91950.0", "92080.0", "14.5", 1772629499999]
    ]
    df_bin = FreeMarketFeedClient.parse_binance_klines(binance_raw, spread_price=12.0)
    assert len(df_bin) == 1
    assert df_bin["close"].iloc[0] == 92080.0

    kraken_raw = {
        "error": [],
        "result": {
            "XXBTZUSD": [
                [1772629200, "92000.0", "92120.0", "91940.0", "92090.0", "92040.0", "12.4", 45],
                [1772629500, "92090.0", "92150.0", "92010.0", "92110.0", "92080.0", "5.1", 18],
            ],
            "last": 1772629200,
        },
    }
    df_krak = FreeMarketFeedClient.parse_kraken_ohlc(kraken_raw, spread_price=10.0)
    assert len(df_krak) == 1  # Drops rightmost forming bar
    assert df_krak["close"].iloc[0] == 92090.0

    td_raw = {
        "status": "ok",
        "values": [
            {
                "datetime": "2026-03-04 13:00:00",
                "open": "1.0850",
                "high": "1.0860",
                "low": "1.0848",
                "close": "1.0858",
                "volume": "500",
            }
        ],
    }
    df_td = FreeMarketFeedClient.parse_twelvedata_response(td_raw, spread_price=0.00002)
    assert len(df_td) == 1
    assert df_td["close"].iloc[0] == pytest.approx(1.0858)


@pytest.mark.anyio
async def test_cloud_worker_metaapi_and_signal_only_modes(tmp_path: Path):
    instruments = load_instruments()
    strat = load_strategy_config()
    strat.model.n_splits = 2
    strat.model.lgbm_params["n_estimators"] = 25
    strat.model.xgb_params["n_estimators"] = 25
    inst = instruments["XAUUSD"]

    adapter = __import__("scalping_ai.brokers.profile", fromlist=["BrokerAdapter"]).BrokerAdapter(
        load_broker_profile("exness_raw"), instruments
    )
    df = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=550, typical_spread_pips=0.7, seed=9)
    feat = build_scalping_features(df, strat.features, instrument=inst)
    labels = generate_triple_barrier_labels(df, feat["__atr__"], strat.labeling, adapter, "XAUUSD")
    ens = HybridScalpingEnsemble(strat.model)
    ens.fit(feat[get_feature_columns(feat)], labels)

    models_dir = tmp_path / "models"
    save_model_artifact(ens, models_dir, "XAUUSD", "M5", "exness_raw")

    # 1. Test MetaApi mode with mocked async MetaApi client
    settings_meta = RuntimeSettings(
        scalping_broker_profile="exness_raw",
        cloud_execution_mode="metaapi",
        cloud_symbols="XAUUSD",
        cloud_timeframe="M5",
        cloud_dry_run=True,
        metaapi_token="fake_token",
        metaapi_account_id="fake_acc",
        scalping_data_dir=tmp_path / "data",
        scalping_models_dir=models_dir,
        scalping_reports_dir=tmp_path / "reports",
        scalping_journal_db=tmp_path / "cloud_meta.db",
    )
    state_meta = BridgeState(settings_meta)
    mock_meta = MetaApiCloudClient("fake_token", "fake_acc")
    last_close = float(df["close"].iloc[-1])
    mock_meta.get_account_snapshot = AsyncMock(
        return_value=AccountSnapshot(equity=2000.0, balance=2000.0, currency="USD", open_positions=[])
    )
    mock_meta.get_current_price = AsyncMock(return_value=(last_close, round(last_close + 0.07, 2)))
    mock_meta.get_candles = AsyncMock(return_value=df.iloc[-220:])
    mock_meta.place_market_order = AsyncMock(
        return_value=OrderExecutionResult(True, "DRY_RUN", "simulated", dry_run=True)
    )

    worker_meta = CloudScalpingWorker(state_meta, metaapi_client=mock_meta)
    res1 = await worker_meta.process_symbol_once("XAUUSD")
    assert res1["symbol"] == "XAUUSD"
    assert res1["action"] in {"BUY", "SELL", "HOLD"}

    # Second call on the exact same bar timestamp must deduplicate cleanly
    res_dup = await worker_meta.process_symbol_once("XAUUSD")
    assert res_dup["status"] == "already_processed_bar"

    # Paused state must skip immediately
    state_meta.set_paused(True, source="test")
    res_paused = await worker_meta.process_symbol_once("XAUUSD")
    assert res_paused["status"] == "paused"

    # 2. Test Signal-Only mode with mocked free feed
    settings_sig = RuntimeSettings(
        scalping_broker_profile="headway_pro",
        cloud_execution_mode="signal_only",
        cloud_symbols="XAUUSD",
        cloud_timeframe="M5",
        scalping_data_dir=tmp_path / "data",
        scalping_models_dir=models_dir,
        scalping_reports_dir=tmp_path / "reports",
        scalping_journal_db=tmp_path / "cloud_sig.db",
    )
    state_sig = BridgeState(settings_sig)
    state_sig.strategy_cfg.risk.enforce_session_filter = False
    mock_free = FreeMarketFeedClient(twelvedata_api_key="fake_td_key")
    mock_free.fetch_candles_and_quote = AsyncMock(
        return_value=(df.iloc[-220:], last_close, round(last_close + 0.08, 2))
    )
    worker_sig = CloudScalpingWorker(state_sig, free_feed_client=mock_free)
    res_sig = await worker_sig.process_symbol_once("XAUUSD")
    assert res_sig["action"] in {"BUY", "SELL", "HOLD"}
    assert state_sig.journal.get_performance_summary().total_signals_evaluated == 1
