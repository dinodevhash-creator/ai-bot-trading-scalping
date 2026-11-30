"""Tests for Mobile HP controls: Interactive Telegram Bot commands, Mobile Web Dashboard, Pause/Resume & Risk endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from scalping_ai.bridge.server import create_app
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


def _setup_test_app(tmp_path: Path) -> tuple[TestClient, object, dict[str, str], list[dict]]:
    instruments = load_instruments()
    strat = load_strategy_config()
    strat.model.n_splits = 2
    strat.model.lgbm_params["n_estimators"] = 25
    strat.model.xgb_params["n_estimators"] = 25

    inst = instruments["XAUUSD"]
    adapter = __import__("scalping_ai.brokers.profile", fromlist=["BrokerAdapter"]).BrokerAdapter(
        load_broker_profile("exness_raw"), instruments
    )
    df = generate_realistic_scalping_data(inst, timeframe="M5", n_bars=550, typical_spread_pips=0.7, seed=31)
    feat = build_scalping_features(df, strat.features, instrument=inst)
    labels = generate_triple_barrier_labels(df, feat["__atr__"], strat.labeling, adapter, "XAUUSD")
    ens = HybridScalpingEnsemble(strat.model)
    ens.fit(feat[get_feature_columns(feat)], labels)

    models_dir = tmp_path / "models"
    save_model_artifact(ens, models_dir, "XAUUSD", "M5", "exness_raw")

    settings = RuntimeSettings(
        scalping_broker_profile="exness_raw",
        scalping_bridge_token="mobile_secret_123",
        telegram_bot_token="123456:TEST_TOKEN",
        telegram_chat_id="99887766",
        scalping_data_dir=tmp_path / "data",
        scalping_models_dir=models_dir,
        scalping_reports_dir=tmp_path / "reports",
        scalping_journal_db=tmp_path / "mobile_journal.db",
    )
    app = create_app(settings, enable_telegram_polling=False)
    client = TestClient(app)
    hdr = {"Authorization": "Bearer mobile_secret_123"}

    candles = [
        {
            "timestamp": int(ts.timestamp()),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": float(r.volume),
            "spread_points": 7,
        }
        for ts, r in df.iloc[-180:].iterrows()
    ]
    return client, app, hdr, candles


def test_mobile_dashboard_and_pause_resume_risk_controls(tmp_path: Path):
    client, _app, hdr, candles = _setup_test_app(tmp_path)

    # 1. Dashboard HTML loads cleanly
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "Scalping AI" in dash.text

    # 2. Dashboard state requires Bearer auth
    assert client.get("/api/dashboard/state").status_code == 401
    st = client.get("/api/dashboard/state", headers=hdr)
    assert st.status_code == 200
    assert st.json()["status"]["paused"] is False

    # 3. Pause from mobile dashboard -> /predict immediately returns HOLD (paused_by_user_mobile)
    assert client.post("/api/control/pause", headers=hdr).json()["paused"] is True
    last_c = candles[-1]["close"]
    pred_paused = client.post(
        "/predict",
        headers=hdr,
        json={
            "broker_profile": "exness_raw",
            "broker_symbol": "XAUUSD",
            "timeframe": "M5",
            "bid": last_c,
            "ask": round(last_c + 0.07, 2),
            "equity": 1000.0,
            "candles": candles,
        },
    )
    assert pred_paused.status_code == 200
    assert pred_paused.json()["action"] == "HOLD"
    assert pred_paused.json()["reason"] == "paused_by_user_mobile"

    # 4. Resume + update risk percentage with safety bounds
    assert client.post("/api/control/resume", headers=hdr).json()["paused"] is False
    risk_ok = client.post("/api/control/risk", headers=hdr, json={"risk_per_trade_pct": 0.75})
    assert risk_ok.status_code == 200
    assert risk_ok.json()["risk_per_trade_pct"] == 0.75
    # Out-of-bounds risk (10%) rejected by validation
    assert client.post("/api/control/risk", headers=hdr, json={"risk_per_trade_pct": 10.0}).status_code == 422


def test_telegram_command_controller_authorization_and_commands(tmp_path: Path):
    _client, app, _hdr, _candles = _setup_test_app(tmp_path)
    ctrl = app.state.telegram_controller

    # Unauthorized chat_id MUST be ignored
    assert ctrl.handle_command("/pause", chat_id="111111") is None
    assert app.state.bridge_state.paused is False

    # Authorized chat_id controls bot cleanly
    assert "Scalping AI Mobile Controller" in (ctrl.handle_command("/help", "99887766") or "")
    assert "PAUSED" in (ctrl.handle_command("/pause", "99887766") or "")
    assert app.state.bridge_state.paused is True

    assert "ACTIVE" in (ctrl.handle_command("/resume", "99887766") or "")
    assert app.state.bridge_state.paused is False

    assert "diperbarui menjadi <b>0.35%</b>" in (ctrl.handle_command("/risk 0.35", "99887766") or "")
    assert app.state.bridge_state.strategy_cfg.risk.risk_per_trade_pct == 0.35
    assert "Ditolak" in (ctrl.handle_command("/risk 25", "99887766") or "")
    assert "Performa Live" in (ctrl.handle_command("/stats", "99887766") or "")
    assert "Status Bot" in (ctrl.handle_command("/status", "99887766") or "")
