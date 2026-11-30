"""Unified 100% Windows-free Cloud Trading & Signal Worker (MetaApi Auto-Trade + Free Telegram Signals)."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

import httpx
import pandas as pd
from loguru import logger

from scalping_ai.cloud.free_feeds import FreeMarketFeedClient
from scalping_ai.cloud.metaapi_client import MetaApiCloudClient
from scalping_ai.data.synthetic import generate_realistic_scalping_data
from scalping_ai.features.engineering import build_scalping_features, get_feature_columns
from scalping_ai.features.regime import detect_market_regime
from scalping_ai.labeling.triple_barrier import generate_triple_barrier_labels
from scalping_ai.models.ensemble import HybridScalpingEnsemble
from scalping_ai.models.registry import save_model_artifact
from scalping_ai.risk.correlation import ActivePosition

if TYPE_CHECKING:
    from scalping_ai.bridge.server import BridgeState


class CloudScalpingWorker:
    """Background worker that runs scalping AI in the cloud without Windows or desktop MT5.

    Supports two modes controlled by `CLOUD_EXECUTION_MODE`:
      - `metaapi`: Connects directly to Exness/Headway MT5 via MetaApi.cloud, evaluates signals,
        and executes BUY/SELL + SL/TP orders automatically (respecting `CLOUD_DRY_RUN`).
      - `signal_only`: Uses free market feeds (Binance BTCUSD / TwelveData FX & Gold) and sends
        actionable Entry/SL/TP/Lot cards to Telegram HP for 1-tap execution in MT5 Mobile App.
    """

    def __init__(
        self,
        state: BridgeState,
        metaapi_client: MetaApiCloudClient | None = None,
        free_feed_client: FreeMarketFeedClient | None = None,
    ) -> None:
        self.state = state
        self.settings = state.settings
        self.mode = self.settings.cloud_execution_mode.strip().lower()
        self.symbols = self.settings.get_cloud_symbol_list()
        self.timeframe = self.settings.cloud_timeframe.upper()
        self.poll_interval = max(5, self.settings.cloud_poll_interval_seconds)

        self.metaapi = metaapi_client or MetaApiCloudClient(
            token=self.settings.metaapi_token,
            account_id=self.settings.metaapi_account_id,
            region=self.settings.metaapi_region,
        )
        self.free_feeds = free_feed_client or FreeMarketFeedClient(
            twelvedata_api_key=self.settings.twelvedata_api_key,
        )

        self._last_processed_bar: dict[str, pd.Timestamp] = {}
        self._stop_event = asyncio.Event()

    @property
    def enabled(self) -> bool:
        return self.mode in {"metaapi", "signal_only"} and bool(self.symbols)

    async def ensure_model_ready(self, canonical_symbol: str) -> bool:
        """Load existing model or auto-bootstrap train if CLOUD_AUTO_TRAIN_IF_MISSING=true."""
        profile_name = self.settings.scalping_broker_profile
        try:
            self.state.get_model(canonical_symbol, self.timeframe, profile_name)
        except FileNotFoundError:
            if not self.settings.cloud_auto_train_if_missing:
                logger.warning(
                    "No model found for {} {} ({}); skipping until trained or CLOUD_AUTO_TRAIN_IF_MISSING=true.",
                    canonical_symbol,
                    self.timeframe,
                    profile_name,
                )
                return False
        else:
            return True

        adapter, _, _ = self.state.get_broker_stack(profile_name)
        inst = adapter.get_instrument(canonical_symbol)
        cost = adapter.get_cost_spec(canonical_symbol)
        broker_sym = adapter.to_broker_symbol(canonical_symbol)

        df_train: pd.DataFrame | None = None
        if self.mode == "metaapi" and self.metaapi.configured:
            try:
                df_train = await self.metaapi.get_candles(
                    broker_symbol=broker_sym,
                    timeframe=self.timeframe,
                    limit=1000,
                    point=inst.point,
                )
            except (httpx.HTTPError, ValueError, OSError) as exc:
                logger.warning("MetaApi bootstrap candles failed for {}: {}", canonical_symbol, exc)

        if df_train is None or len(df_train) < 350:
            logger.info(
                "Auto-bootstrapping initial model for {} {} ({}) using synthetic baseline (replace with real broker training when ready).",
                canonical_symbol,
                self.timeframe,
                profile_name,
            )
            df_train = generate_realistic_scalping_data(
                instrument=inst,
                timeframe=self.timeframe,
                n_bars=1800,
                typical_spread_pips=cost.typical_spread_pips,
                seed=42,
            )

        feat_df = build_scalping_features(
            df_train,
            cfg=self.state.strategy_cfg.features,
            instrument=inst,
            default_spread_price=cost.typical_spread_pips * inst.pip_size,
        )
        labels = generate_triple_barrier_labels(
            df=df_train,
            atr=feat_df["__atr__"],
            cfg=self.state.strategy_cfg.labeling,
            broker=adapter,
            symbol=canonical_symbol,
        )
        ens = HybridScalpingEnsemble(self.state.strategy_cfg.model)
        ens.fit(feat_df[get_feature_columns(feat_df)], labels)
        save_model_artifact(
            ens,
            models_dir=self.settings.scalping_models_dir,
            symbol=canonical_symbol,
            timeframe=self.timeframe,
            broker_profile=profile_name,
        )
        # Keep peak memory low on 512 MB free cloud containers (Render/Koyeb)
        import gc

        del df_train, feat_df, labels, ens
        gc.collect()
        logger.info("Auto-bootstrapped model saved for {} {}", canonical_symbol, self.timeframe)
        return True

    async def process_symbol_once(self, canonical_symbol: str) -> dict[str, Any]:
        """Evaluate one symbol on its latest closed bar and execute or notify Telegram HP."""
        t0 = time.perf_counter()
        profile_name = self.settings.scalping_broker_profile
        adapter, guard, risk_mgr = self.state.get_broker_stack(
            profile_name, equity_seed=self.settings.cloud_signal_equity_usd
        )
        inst = adapter.get_instrument(canonical_symbol)
        cost = adapter.get_cost_spec(canonical_symbol)
        broker_sym = adapter.to_broker_symbol(canonical_symbol)

        if self.state.paused:
            return {"symbol": canonical_symbol, "status": "paused"}

        # In signal_only mode, avoid burning TwelveData free daily quota during weekends or dead sessions
        if self.mode == "signal_only" and not inst.is_24_7:
            from datetime import UTC, datetime

            now_utc = datetime.now(UTC)
            sess_ok, sess_reason = guard.can_trade_timestamp(
                ts=now_utc,
                instrument=inst,
                enforce_session=self.state.strategy_cfg.risk.enforce_session_filter,
                enforce_hmr=False,
            )
            if not sess_ok:
                return {"symbol": canonical_symbol, "status": f"skipped_{sess_reason}"}

        ready = await self.ensure_model_ready(canonical_symbol)
        if not ready:
            return {"symbol": canonical_symbol, "status": "model_missing"}

        artifact = self.state.get_model(canonical_symbol, self.timeframe, profile_name)

        # Fetch live candles, quote & account positions based on mode
        open_positions: list[ActivePosition] = []
        equity = self.settings.cloud_signal_equity_usd

        if self.mode == "metaapi":
            if not self.metaapi.configured:
                return {"symbol": canonical_symbol, "status": "metaapi_unconfigured"}
            acc = await self.metaapi.get_account_snapshot()
            equity = acc.equity
            open_positions = acc.open_positions
            bid, ask = await self.metaapi.get_current_price(broker_sym)
            df = await self.metaapi.get_candles(
                broker_symbol=broker_sym,
                timeframe=self.timeframe,
                limit=220,
                point=inst.point,
            )
        else:
            typical_sp = cost.typical_spread_pips * inst.pip_size
            df, bid, ask = await self.free_feeds.fetch_candles_and_quote(
                canonical_symbol=canonical_symbol,
                timeframe=self.timeframe,
                limit=220,
                fallback_spread_price=typical_sp,
            )

        last_ts = df.index[-1]
        if self._last_processed_bar.get(canonical_symbol) == last_ts:
            return {"symbol": canonical_symbol, "status": "already_processed_bar"}
        self._last_processed_bar[canonical_symbol] = last_ts

        live_spread = max(ask - bid, 0.0)
        spread_pips = live_spread / inst.pip_size if inst.pip_size > 0 else 0.0
        feat_df = build_scalping_features(
            df=df,
            cfg=self.state.strategy_cfg.features,
            instrument=inst,
            default_spread_price=live_spread,
        )
        regime_df = detect_market_regime(df, self.state.strategy_cfg.regime)

        last_feat = feat_df.iloc[[-1]]
        last_regime = str(regime_df["regime"].iloc[-1])
        last_regime_ok = bool(regime_df["regime_tradeable"].iloc[-1])
        last_atr = float(feat_df["__atr__"].iloc[-1])

        if last_feat[artifact.feature_names].isna().any(axis=None):
            return {"symbol": canonical_symbol, "status": "warmup_incomplete"}

        sig_df = artifact.ensemble.predict_signals(last_feat)
        raw_sig = int(sig_df["signal"].iloc[0])
        conf = float(sig_df["confidence"].iloc[0])
        p_buy = float(sig_df["prob_buy"].iloc[0])
        p_sell = float(sig_df["prob_sell"].iloc[0])
        p_flat = float(sig_df["prob_flat"].iloc[0])

        action = "HOLD"
        reason = "no_high_confidence_signal"
        lots = 0.0
        sl_price = 0.0
        tp_price = 0.0
        exec_note = ""

        if raw_sig != 0:
            pos_sym = sum(
                1 for p in open_positions if adapter.to_canonical_symbol(p.symbol) == canonical_symbol
            )
            check = risk_mgr.evaluate_entry(
                symbol=canonical_symbol,
                ts=last_ts.to_pydatetime(),
                equity=equity,
                price=0.5 * (bid + ask),
                spread_price=live_spread,
                atr_price=last_atr,
                sl_atr_mult=self.state.strategy_cfg.labeling.sl_atr_multiplier,
                tp_atr_mult=self.state.strategy_cfg.labeling.tp_atr_multiplier,
                regime_tradeable=last_regime_ok,
                open_positions_total=len(open_positions),
                open_positions_symbol=pos_sym,
                candidate_direction=raw_sig,
                active_positions=open_positions,
            )
            if check.approved:
                action = "BUY" if raw_sig == 1 else "SELL"
                reason = "approved"
                lots = check.lot_size
                entry_ref = ask if raw_sig == 1 else bid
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

                if self.mode == "metaapi":
                    res = await self.metaapi.place_market_order(
                        broker_symbol=broker_sym,
                        action=action,
                        volume=lots,
                        stop_loss=sl_price,
                        take_profit=tp_price,
                        comment=f"ScalpAI_{conf:.2f}",
                        dry_run=self.settings.cloud_dry_run,
                    )
                    exec_note = f"MetaApi: {res.message}"
                    reason = "executed_dry_run" if res.dry_run else ("executed_live" if res.success else f"exec_failed:{res.message}")
                else:
                    exec_note = "Signal-Only (eksekusi manual di MT5 HP / Exness / Headway App)"
                    reason = "signal_sent_hp"
            else:
                reason = check.reason

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.state.journal.record_signal(
            broker_profile=profile_name,
            canonical_symbol=canonical_symbol,
            broker_symbol=broker_sym,
            timeframe=self.timeframe,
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
            latency_ms=elapsed_ms,
        )

        if action in {"BUY", "SELL"} and self.state.notifier.enabled:
            icon = "🟢" if action == "BUY" else "🔴"
            entry_hint = ask if action == "BUY" else bid
            msg = (
                f"{icon} <b>SCALPING AI ({self.mode.upper()}): {action} {canonical_symbol}</b> ({self.timeframe})\n"
                f"Broker Profile: <code>{profile_name}</code>\n"
                f"Entry ~ <code>{entry_hint}</code> | SL: <code>{sl_price}</code> | TP: <code>{tp_price}</code>\n"
                f"Rekomendasi Lot: <b>{lots:.2f}</b> | Conf: <b>{conf * 100:.1f}%</b> | Regime: <code>{last_regime}</code>\n"
                f"Status: <i>{exec_note}</i>"
            )
            self.state.notifier.send_message(msg)

        logger.info(
            "CloudWorker [{}] | sym={} tf={} action={} conf={:.3f} reason={} lat={}ms",
            self.mode,
            canonical_symbol,
            self.timeframe,
            action,
            conf,
            reason,
            elapsed_ms,
        )
        return {
            "symbol": canonical_symbol,
            "action": action,
            "confidence": conf,
            "lot_size": lots,
            "sl_price": sl_price,
            "tp_price": tp_price,
            "reason": reason,
        }

    async def run_forever(self) -> None:
        if not self.enabled:
            return
        logger.info(
            "CloudScalpingWorker started | mode={} symbols={} tf={} poll={}s dry_run={}",
            self.mode,
            self.symbols,
            self.timeframe,
            self.poll_interval,
            self.settings.cloud_dry_run,
        )
        # Initial high-impact news sync for Exness/Headway HMR protection
        await asyncio.to_thread(self.state.calendar.get_events, True)

        while not self._stop_event.is_set():
            for sym in self.symbols:
                if self._stop_event.is_set():
                    break
                try:
                    await self.process_symbol_once(sym)
                except asyncio.CancelledError:
                    return
                except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
                    logger.warning("CloudWorker error on {}: {}", sym, exc)

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval)
            except TimeoutError:
                continue

    def stop(self) -> None:
        self._stop_event.set()
