"""End-to-end integration tests: MT5 CSV loader, training, backtester, and FastAPI MT5 Bridge."""

from pathlib import Path

from fastapi.testclient import TestClient

from scalping_ai.backtest.engine import ScalpingBacktester
from scalping_ai.bridge.server import create_app
from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import (
    RuntimeSettings,
    load_broker_profile,
    load_instruments,
    load_strategy_config,
)
from scalping_ai.data.loader import load_market_data
from scalping_ai.data.synthetic import generate_realistic_scalping_data
from scalping_ai.features.engineering import build_scalping_features, get_feature_columns
from scalping_ai.features.regime import detect_market_regime
from scalping_ai.labeling.triple_barrier import generate_triple_barrier_labels
from scalping_ai.models.ensemble import HybridScalpingEnsemble
from scalping_ai.models.registry import load_model_artifact, save_model_artifact


def test_mt5_tab_csv_loader(tmp_path: Path):
    instruments = load_instruments()
    xau = instruments["XAUUSD"]
    csv_file = tmp_path / "XAUUSD_M5_MT5.csv"
    csv_file.write_text(
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
        "2026.01.05\t08:00:00\t2650.10\t2651.20\t2649.80\t2650.90\t145\t0\t12\n"
        "2026.01.05\t08:05:00\t2650.90\t2652.00\t2650.50\t2651.80\t210\t0\t10\n",
        encoding="utf-8",
    )
    df = load_market_data(csv_file, instrument=xau)
    assert len(df) == 2
    assert df["volume"].iloc[0] == 145.0
    # 12 points * 0.01 point size = 0.12 price
    assert abs(df["spread"].iloc[0] - 0.12) < 1e-9


def test_end_to_end_train_backtest_and_bridge_api(tmp_path: Path):
    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    # Keep tree count small in unit test for speed
    strat_cfg.model.n_splits = 3
    strat_cfg.model.lgbm_params["n_estimators"] = 40
    strat_cfg.model.xgb_params["n_estimators"] = 40

    ex_prof = load_broker_profile("exness_raw")
    adapter = BrokerAdapter(ex_prof, instruments)
    guard = SessionAndNewsGuard(ex_prof)
    inst = instruments["XAUUSD"]

    df = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=900, typical_spread_pips=0.7, seed=7)
    train_df = df.iloc[:650]
    feat_tr = build_scalping_features(train_df, strat_cfg.features, instrument=inst)
    labels_tr = generate_triple_barrier_labels(train_df, feat_tr["__atr__"], strat_cfg.labeling, adapter, "XAUUSD")

    ensemble = HybridScalpingEnsemble(strat_cfg.model)
    summary = ensemble.fit(feat_tr[get_feature_columns(feat_tr)], labels_tr)
    assert summary.n_samples > 400
    assert len(summary.folds) == 3

    models_dir = tmp_path / "models"
    art_path = save_model_artifact(ensemble, models_dir, "XAUUSD", "M5", "exness_raw")
    loaded = load_model_artifact(art_path)
    assert loaded.feature_names == ensemble.feature_names

    # Backtest on OOS slice
    feat_all = build_scalping_features(df, strat_cfg.features, instrument=inst)
    reg_all = detect_market_regime(df, strat_cfg.regime)
    oos_feat = feat_all.iloc[650:]
    valid = oos_feat[loaded.feature_names].notna().all(axis=1)
    oos_sigs = loaded.ensemble.predict_signals(oos_feat.loc[valid])

    bt = ScalpingBacktester(strat_cfg, adapter, guard, initial_equity=1000.0)
    bt_res = bt.run("XAUUSD", df.iloc[650:].loc[valid], oos_sigs, oos_feat.loc[valid, "__atr__"], reg_all.iloc[650:].loc[valid])
    assert bt_res.metrics.final_equity > 0
    assert len(bt_res.equity_curve) == int(valid.sum())

    # Test FastAPI MT5 Bridge serving BOTH Exness Raw & Headway Pro simultaneously
    settings = RuntimeSettings(
        scalping_broker_profile="exness_raw",
        scalping_bridge_token="unit_test_secret_token",
        scalping_models_dir=models_dir,
        scalping_data_dir=tmp_path / "data",
        scalping_reports_dir=tmp_path / "reports",
        scalping_journal_db=tmp_path / "test_journal.db",
    )
    app = create_app(settings)
    client = TestClient(app)

    # 1. Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert "XAUUSD_M5_exness_raw.joblib" in h.json()["available_models"]

    # 2. Unauthorized rejected
    candles_slice = df.iloc[-200:]
    candles_payload = [
        {
            "timestamp": int(ts.timestamp()),
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "volume": float(row.volume),
            "spread_points": 8,
        }
        for ts, row in candles_slice.iterrows()
    ]
    last_close = float(candles_slice["close"].iloc[-1])
    req_body = {
        "broker_profile": "headway_pro",
        "broker_symbol": "XAUUSD",
        "timeframe": "M5",
        "bid": last_close,
        "ask": round(last_close + 0.08, 2),
        "equity": 2500.0,
        "open_positions_total": 0,
        "open_positions_symbol": 0,
        "candles": candles_payload,
    }
    unauth = client.post("/predict", json=req_body)
    assert unauth.status_code == 401

    # 3. Authorized Headway Pro request succeeds
    auth_hdr = {"Authorization": "Bearer unit_test_secret_token"}
    resp = client.post("/predict", json=req_body, headers=auth_hdr)
    assert resp.status_code == 200
    body = resp.json()
    assert body["broker_profile"] == "headway_pro"
    assert body["canonical_symbol"] == "XAUUSD"
    assert body["action"] in {"BUY", "SELL", "HOLD"}
    assert body["latency_ms"] >= 0.0

    # 4. Trade closed report updates risk manager state
    rep = client.post(
        "/trade/report",
        json={"broker_profile": "headway_pro", "broker_symbol": "XAUUSD", "net_pnl": -12.5},
        headers=auth_hdr,
    )
    assert rep.status_code == 200
    assert rep.json()["consecutive_losses"] == 1
