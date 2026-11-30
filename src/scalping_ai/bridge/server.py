"""FastAPI AI Signal, Mobile Dashboard, Telegram Controller & Risk Server for Exness & Headway MT5."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel, Field

from scalping_ai.bridge.dashboard import MOBILE_DASHBOARD_HTML
from scalping_ai.brokers.calendar import EconomicCalendarSync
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
from scalping_ai.notifications.telegram import TelegramNotifier
from scalping_ai.notifications.telegram_bot import TelegramCommandController
from scalping_ai.risk.correlation import ActivePosition
from scalping_ai.risk.manager import RiskManager
from scalping_ai.storage.journal import TradeJournal


class CandleBar(BaseModel):
    timestamp: str | int  # ISO-8601 UTC string or UNIX epoch seconds from MT5
    open: float
    high: float
    low: float
    close: float
    volume: float = 1.0
    spread_points: float | None = None


class OpenPositionInfo(BaseModel):
    symbol: str
    direction: Literal[-1, 1]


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
    open_positions: list[OpenPositionInfo] = Field(
        default_factory=list,
        description="Optional active positions list for live portfolio correlation exposure checks.",
    )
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
    risk_multiplier: float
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


class RiskUpdateRequest(BaseModel):
    risk_per_trade_pct: float = Field(..., ge=0.10, le=2.00)


_ALERT_BLOCK_PREFIXES = (
    "max_daily_loss",
    "max_total_drawdown",
    "correlation_exposure_limit",
    "high_impact_news_hmr",
)


class BridgeState:
    """Holds cached broker adapters, news calendar, risk managers, journal, notifier, mobile state, and ML models."""

    def __init__(self, settings: RuntimeSettings, config_dir: Path | None = None) -> None:
        self.settings = settings
        self.config_dir = config_dir
        self.instruments = load_instruments(config_dir)
        self.strategy_cfg = load_strategy_config(config_dir)
        self.paused: bool = False
        self.calendar = EconomicCalendarSync(
            cache_path=settings.scalping_data_dir / "news_calendar.json",
            feed_url=settings.scalping_news_feed_url,
            custom_events_path=settings.scalping_data_dir / "custom_news_events.json",
            ttl_minutes=settings.scalping_news_cache_ttl_minutes,
        )
        self.journal = TradeJournal(settings.scalping_journal_db)
        self.notifier = TelegramNotifier(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
        )
        self._adapters: dict[str, BrokerAdapter] = {}
        self._guards: dict[str, SessionAndNewsGuard] = {}
        self._risk_managers: dict[str, RiskManager] = {}
        self._models: dict[tuple[str, str, str], ModelArtifact] = {}

    def set_paused(self, paused: bool, source: str = "api") -> None:
        self.paused = paused
        logger.warning("Trading state changed -> paused={} (source={})", paused, source)

    def set_risk_per_trade_pct(self, new_pct: float) -> None:
        clamped = round(max(0.10, min(2.00, new_pct)), 3)
        self.strategy_cfg.risk.risk_per_trade_pct = clamped
        for rm in self._risk_managers.values():
            rm.cfg.risk_per_trade_pct = clamped
        logger.info("Updated risk_per_trade_pct -> {:.2f}%", clamped)

    def get_status_snapshot(self) -> dict[str, Any]:
        available_models = (
            sorted(p.name for p in self.settings.scalping_models_dir.glob("*.joblib"))
            if self.settings.scalping_models_dir.exists()
            else []
        )
        cached_news = len(self.calendar.get_events(allow_remote_refresh=False))
        return {
            "status": "ok",
            "paused": self.paused,
            "default_broker_profile": self.settings.scalping_broker_profile,
            "risk_per_trade_pct": self.strategy_cfg.risk.risk_per_trade_pct,
            "cloud_execution_mode": self.settings.cloud_execution_mode,
            "cloud_symbols": self.settings.get_cloud_symbol_list(),
            "cloud_dry_run": self.settings.cloud_dry_run,
            "available_models": available_models,
            "telegram_enabled": self.notifier.enabled,
            "cached_high_impact_news": cached_news,
            "server_time_utc": datetime.now(UTC).isoformat(),
        }

    def get_broker_stack(
        self, profile_name: str, equity_seed: float = 1000.0
    ) -> tuple[BrokerAdapter, SessionAndNewsGuard, RiskManager]:
        events = self.calendar.get_events(allow_remote_refresh=False)
        if profile_name not in self._adapters:
            prof = load_broker_profile(profile_name, self.config_dir)
            adapter = BrokerAdapter(prof, self.instruments)
            guard = SessionAndNewsGuard(prof, news_events=events)
            rm = RiskManager(
                cfg=self.strategy_cfg.risk,
                broker=adapter,
                guard=guard,
                initial_equity=equity_seed,
            )
            self._adapters[profile_name] = adapter
            self._guards[profile_name] = guard
            self._risk_managers[profile_name] = rm
        else:
            self._guards[profile_name].news_events = events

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
    enable_telegram_polling: bool = True,
    enable_cloud_worker: bool = True,
) -> FastAPI:
    from scalping_ai.cloud.runner import CloudScalpingWorker

    runtime = settings or RuntimeSettings()
    state = BridgeState(settings=runtime, config_dir=config_dir)
    tg_controller = TelegramCommandController(state)
    cloud_worker = CloudScalpingWorker(state)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        tasks: list[asyncio.Task[None]] = []
        if enable_telegram_polling and tg_controller.enabled:
            tasks.append(asyncio.create_task(tg_controller.run_forever()))
        if enable_cloud_worker and cloud_worker.enabled:
            tasks.append(asyncio.create_task(cloud_worker.run_forever()))
        try:
            yield
        finally:
            tg_controller.stop()
            cloud_worker.stop()
            for task in tasks:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(
        title="Scalping AI MT5 Bridge (Exness & Headway)",
        version="0.4.0",
        description="Windows-Free Cloud Trading, Mobile Control Dashboard, Telegram Bot & MT5 Bridge Server.",
        lifespan=lifespan,
    )
    app.state.bridge_state = state
    app.state.telegram_controller = tg_controller
    app.state.cloud_worker = cloud_worker

    def verify_bearer(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {runtime.scalping_bridge_token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer token.",
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return state.get_status_snapshot()

    @app.get("/dashboard", response_class=HTMLResponse)
    def mobile_dashboard() -> HTMLResponse:
        return HTMLResponse(content=MOBILE_DASHBOARD_HTML)

    @app.get("/api/dashboard/state", dependencies=[Depends(verify_bearer)])
    def dashboard_state() -> dict[str, Any]:
        upcoming = state.calendar.get_upcoming_events(horizon_hours=24)
        return {
            "status": state.get_status_snapshot(),
            "stats": state.journal.get_performance_summary().to_dict(),
            "recent_signals": state.journal.get_recent_signals(limit=10),
            "recent_trades": state.journal.get_recent_trades(limit=10),
            "upcoming_news": [
                {
                    "timestamp_utc": e.timestamp_utc.isoformat(),
                    "currency": e.currency,
                    "impact": e.impact,
                    "title": e.title,
                }
                for e in upcoming
            ],
        }

    @app.post("/api/control/pause", dependencies=[Depends(verify_bearer)])
    def control_pause() -> dict[str, Any]:
        state.set_paused(True, source="mobile_dashboard")
        return {"paused": True}

    @app.post("/api/control/resume", dependencies=[Depends(verify_bearer)])
    def control_resume() -> dict[str, Any]:
        state.set_paused(False, source="mobile_dashboard")
        return {"paused": False}

    @app.post("/api/control/risk", dependencies=[Depends(verify_bearer)])
    def control_risk(req: RiskUpdateRequest) -> dict[str, Any]:
        state.set_risk_per_trade_pct(req.risk_per_trade_pct)
        return {"risk_per_trade_pct": state.strategy_cfg.risk.risk_per_trade_pct}

    @app.post("/api/news/sync", dependencies=[Depends(verify_bearer)])
    def control_sync_news() -> dict[str, Any]:
        try:
            events = state.calendar.sync_from_web()
        except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
            raise HTTPException(status_code=502, detail=f"News sync failed: {exc}") from exc
        return {"synced_events": len(events)}

    @app.get("/news/upcoming", dependencies=[Depends(verify_bearer)])
    def upcoming_news(hours: int = Query(default=24, ge=1, le=168)) -> dict[str, Any]:
        events = state.calendar.get_upcoming_events(horizon_hours=hours)
        return {
            "horizon_hours": hours,
            "count": len(events),
            "events": [
                {
                    "timestamp_utc": e.timestamp_utc.isoformat(),
                    "currency": e.currency,
                    "impact": e.impact,
                    "title": e.title,
                }
                for e in events
            ],
        }

    @app.get("/journal/stats", dependencies=[Depends(verify_bearer)])
    def journal_stats(
        broker_profile: str | None = Query(default=None),
        symbol: str | None = Query(default=None),
    ) -> dict[str, Any]:
        summary = state.journal.get_performance_summary(
            broker_profile=broker_profile,
            symbol=symbol,
        )
        return summary.to_dict()

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_bearer)])
    def predict(req: PredictRequest, background_tasks: BackgroundTasks) -> PredictResponse:
        t0 = time.perf_counter()
        profile_name = req.broker_profile or runtime.scalping_broker_profile
        try:
            adapter, _, risk_mgr = state.get_broker_stack(profile_name, equity_seed=req.equity)
            canon_symbol = adapter.to_canonical_symbol(req.broker_symbol)
            inst = adapter.get_instrument(canon_symbol)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        live_spread = max(req.ask - req.bid, 0.0)
        spread_pips = live_spread / inst.pip_size if inst.pip_size > 0 else 0.0

        # Mobile emergency pause guard (returns HOLD immediately without stopping MT5 trailing)
        if state.paused:
            elapsed = (time.perf_counter() - t0) * 1000.0
            state.journal.record_signal(
                broker_profile=profile_name,
                canonical_symbol=canon_symbol,
                broker_symbol=req.broker_symbol,
                timeframe=req.timeframe.upper(),
                action="HOLD",
                confidence=0.0,
                prob_buy=0.0,
                prob_sell=0.0,
                prob_flat=1.0,
                regime="PAUSED",
                spread_pips=round(spread_pips, 3),
                lot_size=0.0,
                sl_price=0.0,
                tp_price=0.0,
                reason="paused_by_user_mobile",
                latency_ms=round(elapsed, 2),
            )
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
                regime="PAUSED",
                lot_size=0.0,
                risk_multiplier=1.0,
                sl_price=0.0,
                tp_price=0.0,
                sl_points=0,
                tp_points=0,
                breakeven_trigger_points=0,
                trailing_distance_points=0,
                reason="paused_by_user_mobile",
                latency_ms=round(elapsed, 2),
            )

        try:
            artifact = state.get_model(canon_symbol, req.timeframe, profile_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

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

        missing_cols = [c for c in artifact.feature_names if c not in last_feat.columns]
        if missing_cols or last_feat[artifact.feature_names].isna().any(axis=None):
            elapsed = (time.perf_counter() - t0) * 1000.0
            reason = f"missing_features:{missing_cols}" if missing_cols else "insufficient_warmup_features"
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
                risk_multiplier=1.0,
                sl_price=0.0,
                tp_price=0.0,
                sl_points=0,
                tp_points=0,
                breakeven_trigger_points=0,
                trailing_distance_points=0,
                reason=reason,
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
        risk_mult = 1.0
        sl_price = 0.0
        tp_price = 0.0
        sl_points = 0
        tp_points = 0
        be_points = 0
        trail_points = 0

        if raw_sig != 0:
            active_pos_list = [
                ActivePosition(symbol=p.symbol, direction=p.direction) for p in req.open_positions
            ]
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
                candidate_direction=raw_sig,
                active_positions=active_pos_list,
            )
            if check.approved:
                action = "BUY" if raw_sig == 1 else "SELL"
                reason = "approved"
                lots = check.lot_size
                risk_mult = check.risk_multiplier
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

        state.journal.record_signal(
            broker_profile=profile_name,
            canonical_symbol=canon_symbol,
            broker_symbol=req.broker_symbol,
            timeframe=req.timeframe.upper(),
            action=action,
            confidence=round(conf, 4),
            prob_buy=round(p_buy, 4),
            prob_sell=round(p_sell, 4),
            prob_flat=round(p_flat, 4),
            regime=last_regime,
            spread_pips=round(spread_pips, 3),
            lot_size=lots,
            sl_price=sl_price,
            tp_price=tp_price,
            reason=reason,
            latency_ms=round(elapsed, 2),
        )

        if state.notifier.enabled:
            if action in {"BUY", "SELL"}:
                background_tasks.add_task(
                    state.notifier.notify_signal,
                    action,
                    canon_symbol,
                    profile_name,
                    req.timeframe.upper(),
                    conf,
                    last_regime,
                    lots,
                    sl_price,
                    tp_price,
                    elapsed,
                )
            elif reason.startswith(_ALERT_BLOCK_PREFIXES):
                background_tasks.add_task(
                    state.notifier.notify_risk_alert,
                    profile_name,
                    canon_symbol,
                    reason,
                )

        logger.info(
            "MT5 Bridge | profile={} sym={}({}) tf={} action={} conf={:.3f} reg={} rmult={:.2f} reason={} lat={:.1f}ms",
            profile_name,
            canon_symbol,
            req.broker_symbol,
            req.timeframe,
            action,
            conf,
            last_regime,
            risk_mult,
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
            risk_multiplier=round(risk_mult, 3),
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
    def report_trade(rep: TradeClosedReport, background_tasks: BackgroundTasks) -> dict[str, Any]:
        profile_name = rep.broker_profile or runtime.scalping_broker_profile
        adapter, _, risk_mgr = state.get_broker_stack(profile_name)
        canon_symbol = adapter.to_canonical_symbol(rep.broker_symbol)
        risk_mgr.on_trade_closed(rep.net_pnl)

        state.journal.record_trade(
            broker_profile=profile_name,
            canonical_symbol=canon_symbol,
            broker_symbol=rep.broker_symbol,
            net_pnl=rep.net_pnl,
            exit_reason=rep.exit_reason,
        )
        if state.notifier.enabled:
            background_tasks.add_task(
                state.notifier.notify_trade_closed,
                canon_symbol,
                profile_name,
                rep.net_pnl,
                rep.exit_reason,
                risk_mgr.state.consecutive_losses,
            )

        return {
            "status": "recorded",
            "broker_profile": profile_name,
            "canonical_symbol": canon_symbol,
            "consecutive_losses": risk_mgr.state.consecutive_losses,
            "consecutive_wins": risk_mgr.state.consecutive_wins,
            "cooldown_bars_remaining": risk_mgr.state.cooldown_bars_remaining,
        }

    return app
