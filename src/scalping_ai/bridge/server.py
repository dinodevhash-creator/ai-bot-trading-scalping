"""FastAPI AI Signal & Risk Server for Exness & Headway MetaTrader 5 Expert Advisors."""

from __future__ import annotations

import hmac
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, status
from loguru import logger
from pydantic import BaseModel, Field

from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import (
    RuntimeSettings,
    load_broker_profile,
    load_instruments,
    load_strategy_config,
)
from scalping_ai.features.engineering import build_scalping_features
from scalping_ai.features.regime import detect_market_regime
from scalping_ai.models.registry import ModelArtifact, load_model_artifact, model_artifact_path
from scalping_ai.risk.manager import RiskManager


class CandleBar(BaseModel):
    timestamp: str | int  # ISO-8601 UTC string or UNIX epoch seconds from MT5
    open: float
    high: float
    low: float
    close: float
    volume: float = 1.0
    spread_points: float | None = None


class PredictRequest(BaseModel):
    broker_profile: str | None = Field(
        default=None,
        description="Optional override, e.g. 'exness_raw' or 'headway_pro' so one server serves both brokers.",
    )
    broker_symbol: str = Field(..., examples=["XAUUSD", "XAUUSDm", "EURUSDc"])
    timeframe: str = Field(default="M5", examples=["M1", "M5"])
    bid: float
    ask: float
    equity: float = Field(..., gt=0)
    open_positions_total: int = Field(default=0, ge=0)
    open_positions_symbol: int = Field(default=0, ge=0)
    candles: list[CandleBar] = Field(..., min_length=160)


class PredictResponse(BaseModel):
    action: Literal["BUY", "SELL", "HOLD"]
    canonical_symbol: str
    broker_symbol: str
    broker_profile: str
    timeframe: str
    confidence: float
    prob_buy: float
    prob_sell: float
    prob_flat: float
    regime: str
    lot_size: float
    sl_price: float
    tp_price: float
    sl_points: int
    tp_points: int
    breakeven_trigger_points: int
    trailing_distance_points: int
    reason: str
    latency_ms: float


class TradeClosedReport(BaseModel):
    broker_profile: str | None = None
    broker_symbol: str
    net_pnl: float
    exit_reason: str = "CLOSED"


class BridgeState:
    """Holds cached broker adapters, per-broker risk managers, and loaded ML model artifacts."""

    def __init__(self, settings: RuntimeSettings, config_dir: Path | None = None) -> None:
        self.settings = settings
        self.config_dir = config_dir
        self.instruments = load_instruments(config_dir)
        self.strategy_cfg = load_strategy_config(config_dir)
        self._adapters: dict[str, BrokerAdapter] = {}
        self._guards: dict[str, SessionAndNewsGuard] = {}
        self._risk_managers: dict[str, RiskManager] = {}
        self._models: dict[tuple[str, str, str], ModelArtifact] = {}

    def get_broker_stack(
        self, profile_name: str, equity_seed: float = 1000.0
    ) -> tuple[BrokerAdapter, SessionAndNewsGuard, RiskManager]:
        if profile_name not in self._adapters:
            prof = load_broker_profile(profile_name, self.config_dir)
            adapter = BrokerAdapter(prof, self.instruments)
            guard = SessionAndNewsGuard(prof)
            rm = RiskManager(
                cfg=self.strategy_cfg.risk,
                broker=adapter,
                guard=guard,
                initial_equity=equity_seed,
            )
            self._adapters[profile_name] = adapter
            self._guards[profile_name] = guard
            self._risk_managers[profile_name] = rm
        return (
            self._adapters[profile_name],
            self._guards[profile_name],
            self._risk_managers[profile_name],
        )

    def get_model(self, symbol: str, timeframe: str, profile_name: str) -> ModelArtifact:
        key = (symbol.upper(), timeframe.upper(), profile_name)
        if key in self._models:
            return self._models[key]

        exact = model_artifact_path(self.settings.scalping_models_dir, symbol, timeframe, profile_name)
        if exact.exists():
            art = load_model_artifact(exact)
            self._models[key] = art
            return art

        # Fallback: find any trained model for the same symbol & timeframe
        pattern = f"{symbol.upper()}_{timeframe.upper()}_*.joblib"
        candidates = sorted(self.settings.scalping_models_dir.glob(pattern))
        if candidates:
            art = load_model_artifact(candidates[0])
            self._models[key] = art
            return art

        raise FileNotFoundError(
            f"No trained model found for {symbol} {timeframe} (profile={profile_name}) in "
            f"{self.settings.scalping_models_dir}. Run `scalping-ai train` first."
        )


def _candles_to_df(candles: list[CandleBar], point: float, fallback_spread: float) -> pd.DataFrame:
    rows = []
    timestamps = []
    for bar in candles:
        if isinstance(bar.timestamp, (int, float)):
            ts = pd.to_datetime(bar.timestamp, unit="s", utc=True)
        else:
            ts = pd.to_datetime(bar.timestamp, utc=True)
        timestamps.append(ts)
        sp = (bar.spread_points * point) if bar.spread_points is not None else fallback_spread
        rows.append(
            {
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": max(bar.volume, 1.0),
                "spread": max(sp, 0.0),
            }
        )
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(timestamps))
    return df[~df.index.duplicated(keep="last")].sort_index()


def create_app(
    settings: RuntimeSettings | None = None,
    config_dir: Path | None = None,
) -> FastAPI:
    runtime = settings or RuntimeSettings()
    state = BridgeState(settings=runtime, config_dir=config_dir)

    app = FastAPI(
        title="Scalping AI MT5 Bridge (Exness & Headway)",
        version="0.1.0",
        description="Low-latency Hybrid ML Signal & Risk Gate Server for Exness and Headway MT5.",
    )
    app.state.bridge_state = state

    def verify_bearer(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {runtime.scalping_bridge_token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer token.",
            )

    @app.get("/health")
    def health() -> dict:
        available_models = (
            sorted(p.name for p in runtime.scalping_models_dir.glob("*.joblib"))
            if runtime.scalping_models_dir.exists()
            else []
        )
        return {
            "status": "ok",
            "default_broker_profile": runtime.scalping_broker_profile,
            "available_models": available_models,
            "server_time_utc": datetime.now(UTC).isoformat(),
        }

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_bearer)])
    def predict(req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        profile_name = req.broker_profile or runtime.scalping_broker_profile
        try:
            adapter, _, risk_mgr = state.get_broker_stack(profile_name, equity_seed=req.equity)
            canon_symbol = adapter.to_canonical_symbol(req.broker_symbol)
            inst = adapter.get_instrument(canon_symbol)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            artifact = state.get_model(canon_symbol, req.timeframe, profile_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        live_spread = max(req.ask - req.bid, 0.0)
        df = _candles_to_df(req.candles, point=inst.point, fallback_spread=live_spread)

        feat_df = build_scalping_features(
            df=df,
            cfg=state.strategy_cfg.features,
            instrument=inst,
            default_spread_price=live_spread,
        )
        regime_df = detect_market_regime(df, state.strategy_cfg.regime)

        last_feat = feat_df.iloc[[-1]]
        last_regime = str(regime_df["regime"].iloc[-1])
        last_regime_ok = bool(regime_df["regime_tradeable"].iloc[-1])
        last_atr = float(feat_df["__atr__"].iloc[-1])

        if last_feat[artifact.feature_names].isna().any(axis=None):
            elapsed = (time.perf_counter() - t0) * 1000.0
            return PredictResponse(
                action="HOLD",
                canonical_symbol=canon_symbol,
                broker_symbol=req.broker_symbol,
                broker_profile=profile_name,
                timeframe=req.timeframe.upper(),
                confidence=0.0,
                prob_buy=0.0,
                prob_sell=0.0,
                prob_flat=1.0,
                regime=last_regime,
                lot_size=0.0,
                sl_price=0.0,
                tp_price=0.0,
                sl_points=0,
                tp_points=0,
                breakeven_trigger_points=0,
                trailing_distance_points=0,
                reason="insufficient_warmup_features",
                latency_ms=round(elapsed, 2),
            )

        sig_df = artifact.ensemble.predict_signals(last_feat)
        raw_sig = int(sig_df["signal"].iloc[0])
        conf = float(sig_df["confidence"].iloc[0])
        p_buy = float(sig_df["prob_buy"].iloc[0])
        p_sell = float(sig_df["prob_sell"].iloc[0])
        p_flat = float(sig_df["prob_flat"].iloc[0])

        now_ts = df.index[-1].to_pydatetime()
        mid_price = 0.5 * (req.bid + req.ask)

        action: Literal["BUY", "SELL", "HOLD"] = "HOLD"
        reason = "no_high_confidence_signal"
        lots = 0.0
        sl_price = 0.0
        tp_price = 0.0
        sl_points = 0
        tp_points = 0
        be_points = 0
        trail_points = 0

        if raw_sig != 0:
            check = risk_mgr.evaluate_entry(
                symbol=canon_symbol,
                ts=now_ts,
                equity=req.equity,
                price=mid_price,
                spread_price=live_spread,
                atr_price=last_atr,
                sl_atr_mult=state.strategy_cfg.labeling.sl_atr_multiplier,
                tp_atr_mult=state.strategy_cfg.labeling.tp_atr_multiplier,
                regime_tradeable=last_regime_ok,
                open_positions_total=req.open_positions_total,
                open_positions_symbol=req.open_positions_symbol,
            )
            if check.approved:
                action = "BUY" if raw_sig == 1 else "SELL"
                reason = "approved"
                lots = check.lot_size
                entry_ref = req.ask if raw_sig == 1 else req.bid
                sl_price = round(
                    entry_ref - check.sl_distance_price
                    if raw_sig == 1
                    else entry_ref + check.sl_distance_price,
                    inst.digits,
                )
                tp_price = round(
                    entry_ref + check.tp_distance_price
                    if raw_sig == 1
                    else entry_ref - check.tp_distance_price,
                    inst.digits,
                )
                sl_points = round(check.sl_distance_price / inst.point)
                tp_points = round(check.tp_distance_price / inst.point)
                be_points = round(
                    (check.sl_distance_price * state.strategy_cfg.risk.breakeven_trigger_r)
                    / inst.point
                )
                trail_points = round(
                    (last_atr * state.strategy_cfg.risk.trailing_atr_multiplier) / inst.point
                )
            else:
                reason = check.reason

        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "MT5 Bridge | profile={} sym={}({}) tf={} action={} conf={:.3f} reg={} reason={} lat={:.1f}ms",
            profile_name,
            canon_symbol,
            req.broker_symbol,
            req.timeframe,
            action,
            conf,
            last_regime,
            reason,
            elapsed,
        )
        return PredictResponse(
            action=action,
            canonical_symbol=canon_symbol,
            broker_symbol=req.broker_symbol,
            broker_profile=profile_name,
            timeframe=req.timeframe.upper(),
            confidence=round(conf, 4),
            prob_buy=round(p_buy, 4),
            prob_sell=round(p_sell, 4),
            prob_flat=round(p_flat, 4),
            regime=last_regime,
            lot_size=lots,
            sl_price=sl_price,
            tp_price=tp_price,
            sl_points=sl_points,
            tp_points=tp_points,
            breakeven_trigger_points=be_points,
            trailing_distance_points=trail_points,
            reason=reason,
            latency_ms=round(elapsed, 2),
        )

    @app.post("/trade/report", dependencies=[Depends(verify_bearer)])
    def report_trade(rep: TradeClosedReport) -> dict:
        profile_name = rep.broker_profile or runtime.scalping_broker_profile
        _, _, risk_mgr = state.get_broker_stack(profile_name)
        risk_mgr.on_trade_closed(rep.net_pnl)
        return {
            "status": "recorded",
            "broker_profile": profile_name,
            "consecutive_losses": risk_mgr.state.consecutive_losses,
            "cooldown_bars_remaining": risk_mgr.state.cooldown_bars_remaining,
        }

    return app
