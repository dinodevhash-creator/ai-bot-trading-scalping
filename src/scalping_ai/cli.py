"""Unified CLI (`scalping-ai`) for environment verification, tuning, training, news sync, journal analytics, backtesting, broker comparison, and MT5 bridge serving."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from scalping_ai.backtest.engine import ScalpingBacktester
from scalping_ai.brokers.calendar import EconomicCalendarSync
from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import (
    RuntimeSettings,
    list_broker_profiles,
    load_broker_profile,
    load_instruments,
    load_strategy_config,
)
from scalping_ai.data.loader import load_market_data, save_market_data
from scalping_ai.data.synthetic import generate_realistic_scalping_data
from scalping_ai.features.engineering import build_scalping_features, get_feature_columns
from scalping_ai.features.regime import detect_market_regime
from scalping_ai.labeling.triple_barrier import generate_triple_barrier_labels
from scalping_ai.models.ensemble import HybridScalpingEnsemble
from scalping_ai.models.registry import (
    load_model_artifact,
    model_artifact_path,
    save_model_artifact,
)
from scalping_ai.models.tuner import tune_hybrid_ensemble
from scalping_ai.storage.journal import TradeJournal

app = typer.Typer(
    name="scalping-ai",
    help="AI Scalping Trading Engine & MT5 Bridge for Exness and Headway Brokers",
    no_args_is_help=True,
)
console = Console()


def _load_cached_news(settings: RuntimeSettings):
    cal = EconomicCalendarSync(
        cache_path=settings.scalping_data_dir / "news_calendar.json",
        feed_url=settings.scalping_news_feed_url,
        custom_events_path=settings.scalping_data_dir / "custom_news_events.json",
        ttl_minutes=settings.scalping_news_cache_ttl_minutes,
    )
    return cal.get_events(allow_remote_refresh=False)


@app.command()
def doctor() -> None:
    """Verify Python ML libraries, Exness & Headway broker configs, news cache, and directories."""
    import lightgbm
    import numpy
    import optuna
    import pandas
    import sklearn
    import xgboost

    settings = RuntimeSettings()
    instruments = load_instruments()
    profiles = list_broker_profiles()
    cached_news = len(_load_cached_news(settings))

    table = Table(title="Scalping AI Environment Health Check (Exness & Headway)")
    table.add_column("Component", style="cyan")
    table.add_column("Status / Details", style="green")

    table.add_row(
        "ML Stack",
        f"LightGBM {lightgbm.__version__} | XGBoost {xgboost.__version__} | scikit-learn {sklearn.__version__}",
    )
    table.add_row(
        "Data & Tuning",
        f"NumPy {numpy.__version__} | Pandas {pandas.__version__} | Optuna {optuna.__version__}",
    )
    table.add_row("Broker Profiles", ", ".join(profiles))
    table.add_row("Supported Instruments", ", ".join(sorted(instruments.keys())))
    table.add_row("Cached High-Impact News", f"{cached_news} events")
    table.add_row("Telegram Alerts", "ENABLED" if (settings.telegram_bot_token and settings.telegram_chat_id) else "disabled (set TELEGRAM_* in .env)")
    table.add_row("Journal DB", str(settings.scalping_journal_db))
    table.add_row("Models Directory", str(settings.scalping_models_dir))
    console.print(table)


@app.command("sync-news")
def sync_news(
    horizon_hours: int = typer.Option(72, help="Show upcoming high-impact events within N hours"),
) -> None:
    """Fetch weekly High-Impact economic calendar (ForexFactory JSON) for Exness/Headway HMR protection."""
    settings = RuntimeSettings()
    cal = EconomicCalendarSync(
        cache_path=settings.scalping_data_dir / "news_calendar.json",
        feed_url=settings.scalping_news_feed_url,
        custom_events_path=settings.scalping_data_dir / "custom_news_events.json",
        ttl_minutes=settings.scalping_news_cache_ttl_minutes,
    )
    try:
        events = cal.sync_from_web()
        console.print(f"[green]Synced {len(events)} high-impact events -> {cal.cache_path}[/green]")
    except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
        console.print(f"[yellow]Remote sync unavailable ({exc}); reading local cache instead.[/yellow]")
        events = cal.load_cache()

    upcoming = cal.get_upcoming_events(horizon_hours=horizon_hours)
    table = Table(title=f"Upcoming High-Impact News ({len(upcoming)} in next {horizon_hours}h)")
    table.add_column("UTC Time", style="cyan")
    table.add_column("CCY", style="bold yellow")
    table.add_column("Event Title")
    for ev in upcoming[:20]:
        table.add_row(ev.timestamp_utc.strftime("%Y-%m-%d %H:%M UTC"), ev.currency, ev.title)
    console.print(table)


@app.command("journal-stats")
def journal_stats(
    broker_profile: str | None = typer.Option(None, help="Filter by broker profile"),
    symbol: str | None = typer.Option(None, help="Filter by canonical symbol"),
) -> None:
    """Display live signal & trade performance metrics from the SQLite trading journal."""
    settings = RuntimeSettings()
    journal = TradeJournal(settings.scalping_journal_db)
    s = journal.get_performance_summary(broker_profile=broker_profile, symbol=symbol)

    table = Table(title="Live SQLite Trading Journal Analytics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Signals Evaluated", str(s.total_signals_evaluated))
    table.add_row("Approved Entries", str(s.approved_entries))
    table.add_row("Risk/Regime/HMR Blocks", str(s.blocked_signals))
    table.add_row("Closed Trades (W/L)", f"{s.total_closed_trades} ({s.wins}W / {s.losses}L)")
    table.add_row("Live Win Rate", f"{s.win_rate_pct:.2f}%")
    table.add_row("Live Profit Factor", f"{s.profit_factor:.3f}")
    table.add_row("Live Net PnL", f"{s.net_pnl:+.2f}")
    table.add_row("Avg Inference Latency", f"{s.avg_latency_ms:.2f} ms")
    table.add_row("Top Block Reasons", json.dumps(s.top_block_reasons))
    console.print(table)


@app.command("init-sample-data")
def init_sample_data(
    symbols: list[str] = typer.Option(
        ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "BTCUSD", "US30", "NAS100"],
        help="Instruments to generate sample data for.",
    ),
    timeframe: str = typer.Option("M5", help="Timeframe: M1 or M5"),
    bars: int = typer.Option(4500, help="Number of historical bars to generate"),
    broker_profile: str = typer.Option("exness_raw", help="Typical spread profile seed"),
) -> None:
    """Generate realistic multi-asset M1/M5 OHLCV+Spread parquet datasets for testing & benchmarking."""
    settings = RuntimeSettings()
    instruments = load_instruments()
    profile = load_broker_profile(broker_profile)
    adapter = BrokerAdapter(profile, instruments)

    for idx, sym in enumerate(symbols):
        sym_u = sym.upper()
        inst = instruments[sym_u]
        cost = adapter.get_cost_spec(sym_u)
        df = generate_realistic_scalping_data(
            instrument=inst,
            timeframe=timeframe.upper(),
            n_bars=bars,
            typical_spread_pips=cost.typical_spread_pips,
            seed=42 + idx * 17,
        )
        out_path = settings.scalping_data_dir / f"{sym_u}_{timeframe.upper()}.parquet"
        save_market_data(df, out_path)
        console.print(f"[green]Saved[/green] {sym_u} ({timeframe.upper()}, {len(df)} bars) -> {out_path}")


@app.command()
def tune(
    symbol: str = typer.Option("XAUUSD"),
    timeframe: str = typer.Option("M5"),
    broker_profile: str = typer.Option("exness_raw"),
    trials: int = typer.Option(20, help="Number of Optuna optimization trials"),
    train_ratio: float = typer.Option(0.75, help="Training split ratio (OOS untouched)"),
    data_path: Path | None = typer.Option(None),
    save_best_model: bool = typer.Option(True, help="Fit & save tuned model artifact immediately"),
) -> None:
    """Auto-tune LightGBM/XGBoost hyperparameters & signal thresholds with Optuna Purged Walk-Forward CV."""
    settings = RuntimeSettings()
    sym = symbol.upper()
    tf = timeframe.upper()

    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    profile = load_broker_profile(broker_profile)
    adapter = BrokerAdapter(profile, instruments)
    inst = adapter.get_instrument(sym)

    src_path = data_path or (settings.scalping_data_dir / f"{sym}_{tf}.parquet")
    df = load_market_data(src_path, instrument=inst)
    train_df = df.iloc[: int(len(df) * train_ratio)]

    cost_spec = adapter.get_cost_spec(sym)
    feat_df = build_scalping_features(
        train_df,
        cfg=strat_cfg.features,
        instrument=inst,
        default_spread_price=cost_spec.typical_spread_pips * inst.pip_size,
    )
    labels = generate_triple_barrier_labels(
        df=train_df,
        atr=feat_df["__atr__"],
        cfg=strat_cfg.labeling,
        broker=adapter,
        symbol=sym,
    )
    feature_cols = get_feature_columns(feat_df)

    console.print(
        f"[cyan]Running Optuna Auto-Tuning[/cyan] | {sym} {tf} ({broker_profile}) | "
        f"trials={trials} | features={len(feature_cols)}"
    )
    report_path = settings.scalping_reports_dir / f"tuning_{sym}_{tf}_{broker_profile}.json"
    tuned_cfg, res = tune_hybrid_ensemble(
        X_train=feat_df[feature_cols],
        y_train=labels,
        base_cfg=strat_cfg.model,
        symbol=sym,
        timeframe=tf,
        broker_profile=broker_profile,
        n_trials=trials,
        report_path=report_path,
    )

    table = Table(title=f"Optuna Auto-Tuning Result — {sym} {tf} ({broker_profile})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Best Objective Score", f"{res.best_score:.4f}")
    table.add_row("Best OOF Precision", f"{res.best_oof_precision * 100:.2f}%")
    table.add_row("Best OOF Log-Loss", f"{res.best_oof_log_loss:.4f}")
    table.add_row("Best OOF Fired Signals", str(res.best_oof_fired_signals))
    table.add_row("Tuned Threshold / Edge", f"{tuned_cfg.probability_threshold:.3f} / {tuned_cfg.min_prob_edge_over_opposite:.3f}")
    table.add_row("LGBM / XGB Weight", f"{tuned_cfg.lgbm_weight:.2f} / {tuned_cfg.xgb_weight:.2f}")
    table.add_row("Tuning Report", str(report_path))
    console.print(table)

    if save_best_model:
        ens = HybridScalpingEnsemble(tuned_cfg)
        ens.fit(feat_df[feature_cols], labels)
        art_path = save_model_artifact(ens, settings.scalping_models_dir, sym, tf, broker_profile)
        console.print(f"[bold green]Saved tuned production model -> {art_path}[/bold green]")


@app.command()
def train(
    symbol: str = typer.Option("XAUUSD", help="Canonical symbol, e.g. XAUUSD, EURUSD, BTCUSD, US30"),
    timeframe: str = typer.Option("M5", help="Timeframe: M1 or M5"),
    broker_profile: str = typer.Option("exness_raw", help="Broker profile used for cost-aware labeling"),
    data_path: Path | None = typer.Option(None, help="Optional path to MT5 CSV or Parquet file"),
    train_ratio: float = typer.Option(0.75, help="Fraction of data used for training (rest held out for OOS backtest)"),
) -> None:
    """Train Hybrid LightGBM + XGBoost scalping ensemble with MTF Confluence & Purged Walk-Forward CV."""
    settings = RuntimeSettings()
    sym = symbol.upper()
    tf = timeframe.upper()

    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    profile = load_broker_profile(broker_profile)
    adapter = BrokerAdapter(profile, instruments)
    inst = adapter.get_instrument(sym)

    src_path = data_path or (settings.scalping_data_dir / f"{sym}_{tf}.parquet")
    df = load_market_data(src_path, instrument=inst)

    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx]

    console.print(
        f"[cyan]Training[/cyan] {sym} {tf} | profile={broker_profile} | "
        f"train_bars={len(train_df)} (OOS reserved={len(df) - len(train_df)})"
    )

    cost_spec = adapter.get_cost_spec(sym)
    feat_df = build_scalping_features(
        train_df,
        cfg=strat_cfg.features,
        instrument=inst,
        default_spread_price=cost_spec.typical_spread_pips * inst.pip_size,
    )
    labels = generate_triple_barrier_labels(
        df=train_df,
        atr=feat_df["__atr__"],
        cfg=strat_cfg.labeling,
        broker=adapter,
        symbol=sym,
    )

    feature_cols = get_feature_columns(feat_df)
    ensemble = HybridScalpingEnsemble(strat_cfg.model)
    summary = ensemble.fit(feat_df[feature_cols], labels)

    art_path = save_model_artifact(
        ensemble=ensemble,
        models_dir=settings.scalping_models_dir,
        symbol=sym,
        timeframe=tf,
        broker_profile=broker_profile,
    )

    table = Table(title=f"Purged Walk-Forward CV Summary — {sym} {tf} ({broker_profile})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Valid Training Samples", str(summary.n_samples))
    table.add_row("Features (incl. MTF)", str(summary.n_features))
    table.add_row("Label Distribution", str(summary.class_distribution))
    table.add_row("OOF Log-Loss", f"{summary.oof_log_loss:.4f}")
    table.add_row("OOF Fired Signals", f"{summary.oof_fired_signals} ({summary.oof_signal_coverage * 100:.1f}% coverage)")
    table.add_row("OOF Directional Precision", f"{summary.oof_directional_precision * 100:.2f}%")
    table.add_row("Artifact Path", str(art_path))
    console.print(table)


@app.command()
def backtest(
    symbol: str = typer.Option("XAUUSD"),
    timeframe: str = typer.Option("M5"),
    broker_profile: str = typer.Option("exness_raw"),
    model_broker_profile: str | None = typer.Option(None, help="Profile name of trained model if different"),
    data_path: Path | None = typer.Option(None),
    equity: float = typer.Option(1000.0, help="Initial account equity in account currency"),
    oos_start_ratio: float = typer.Option(0.75, help="Evaluate strictly on out-of-sample slice [oos_start_ratio:]"),
) -> None:
    """Run realistic out-of-sample backtest with exact Exness/Headway spread, slippage, news HMR & commission."""
    settings = RuntimeSettings()
    sym = symbol.upper()
    tf = timeframe.upper()

    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    profile = load_broker_profile(broker_profile)
    adapter = BrokerAdapter(profile, instruments)
    guard = SessionAndNewsGuard(profile, news_events=_load_cached_news(settings))
    inst = adapter.get_instrument(sym)

    src_path = data_path or (settings.scalping_data_dir / f"{sym}_{tf}.parquet")
    df = load_market_data(src_path, instrument=inst)

    m_prof = model_broker_profile or broker_profile
    art_path = model_artifact_path(settings.scalping_models_dir, sym, tf, m_prof)
    artifact = load_model_artifact(art_path)

    cost_spec = adapter.get_cost_spec(sym)
    feat_df = build_scalping_features(
        df,
        cfg=strat_cfg.features,
        instrument=inst,
        default_spread_price=cost_spec.typical_spread_pips * inst.pip_size,
    )
    regime_df = detect_market_regime(df, strat_cfg.regime)

    oos_idx = int(len(df) * oos_start_ratio)
    oos_df = df.iloc[oos_idx:]
    oos_feat = feat_df.iloc[oos_idx:]
    oos_regime = regime_df.iloc[oos_idx:]

    valid_mask = oos_feat[artifact.feature_names].notna().all(axis=1)
    oos_sigs = artifact.ensemble.predict_signals(oos_feat.loc[valid_mask])

    bt = ScalpingBacktester(strat_cfg, adapter, guard, initial_equity=equity)
    result = bt.run(
        symbol=sym,
        df=oos_df.loc[valid_mask],
        signals=oos_sigs,
        atr=oos_feat.loc[valid_mask, "__atr__"],
        regime_df=oos_regime.loc[valid_mask],
    )

    m = result.metrics
    table = Table(title=f"OOS Backtest Report — {sym} {tf} on {broker_profile}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Initial -> Final Equity", f"{m.initial_equity:.2f} -> {m.final_equity:.2f} ({m.net_return_pct:+.2f}%)")
    table.add_row("Total Trades (W/L)", f"{m.total_trades} ({m.wins}W / {m.losses}L)")
    table.add_row("Win Rate", f"{m.win_rate_pct:.2f}%")
    table.add_row("Profit Factor", f"{m.profit_factor:.3f}")
    table.add_row("Expectancy / Trade", f"{m.expectancy_usd:+.3f} ({m.avg_r_multiple:+.3f} R)")
    table.add_row("Max Drawdown", f"{m.max_drawdown_pct:.2f}%")
    table.add_row("Sharpe / Sortino", f"{m.sharpe_ratio:.2f} / {m.sortino_ratio:.2f}")
    table.add_row("Total Commission", f"{m.total_commission_usd:.2f}")
    table.add_row("Avg Hold Bars", f"{m.avg_holding_bars:.1f}")
    table.add_row("Risk/Spread Blocks", json.dumps(m.blocked_reasons))
    console.print(table)

    settings.scalping_reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.scalping_reports_dir / f"backtest_{sym}_{tf}_{broker_profile}.json"
    report_path.write_text(json.dumps(m.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved JSON report -> {report_path}[/dim]")


@app.command("compare-brokers")
def compare_brokers(
    symbol: str = typer.Option("XAUUSD"),
    timeframe: str = typer.Option("M5"),
    model_broker_profile: str = typer.Option("exness_raw", help="Trained model artifact profile to evaluate"),
    equity: float = typer.Option(1000.0),
    oos_start_ratio: float = typer.Option(0.75),
) -> None:
    """Compare identical OOS scalping signals across all Exness & Headway account profiles."""
    settings = RuntimeSettings()
    sym = symbol.upper()
    tf = timeframe.upper()
    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    inst = instruments[sym]
    cached_news = _load_cached_news(settings)

    df = load_market_data(settings.scalping_data_dir / f"{sym}_{tf}.parquet", instrument=inst)
    art = load_model_artifact(
        model_artifact_path(settings.scalping_models_dir, sym, tf, model_broker_profile)
    )

    table = Table(title=f"Exness vs Headway Execution Comparison — {sym} {tf} (OOS)")
    table.add_column("Broker Profile", style="cyan")
    table.add_column("Spread (pips)")
    table.add_column("Comm/Lot")
    table.add_column("Trades")
    table.add_column("WinRate%")
    table.add_column("PF")
    table.add_column("Net Ret%")
    table.add_column("MaxDD%")
    table.add_column("Comm Paid")

    oos_idx = int(len(df) * oos_start_ratio)

    for prof_name in list_broker_profiles():
        prof = load_broker_profile(prof_name)
        adapter = BrokerAdapter(prof, instruments)
        guard = SessionAndNewsGuard(prof, news_events=cached_news)
        cost = adapter.get_cost_spec(sym)

        df_broker = df.copy()
        base_spread_mean = max(float(df["spread"].median()), inst.point)
        target_spread = cost.typical_spread_pips * inst.pip_size
        df_broker["spread"] = (df["spread"] / base_spread_mean) * target_spread

        feat_df = build_scalping_features(
            df_broker,
            cfg=strat_cfg.features,
            instrument=inst,
            default_spread_price=target_spread,
        )
        regime_df = detect_market_regime(df_broker, strat_cfg.regime)

        oos_df = df_broker.iloc[oos_idx:]
        oos_feat = feat_df.iloc[oos_idx:]
        oos_reg = regime_df.iloc[oos_idx:]
        valid = oos_feat[art.feature_names].notna().all(axis=1)
        sigs = art.ensemble.predict_signals(oos_feat.loc[valid])

        bt = ScalpingBacktester(strat_cfg, adapter, guard, initial_equity=equity)
        res = bt.run(
            symbol=sym,
            df=oos_df.loc[valid],
            signals=sigs,
            atr=oos_feat.loc[valid, "__atr__"],
            regime_df=oos_reg.loc[valid],
        )
        m = res.metrics
        table.add_row(
            prof_name,
            f"{cost.typical_spread_pips:.2f}",
            f"${cost.commission_round_turn_usd:.1f}",
            str(m.total_trades),
            f"{m.win_rate_pct:.1f}%",
            f"{m.profit_factor:.2f}",
            f"{m.net_return_pct:+.2f}%",
            f"{m.max_drawdown_pct:.2f}%",
            f"{m.total_commission_usd:.2f}",
        )

    console.print(table)


@app.command("scan-once")
def scan_once(
    symbols: str | None = typer.Option(None, help="Comma-separated symbols, e.g. BTCUSD,XAUUSD,EURUSD"),
    timeframe: str | None = typer.Option(None, help="M1 or M5"),
    broker_profile: str | None = typer.Option(None, help="exness_raw | headway_pro | headway_cent ..."),
    equity: float | None = typer.Option(None, help="Reference account equity for lot sizing"),
    send_heartbeat: bool = typer.Option(False, help="Send Telegram heartbeat even when all symbols HOLD"),
) -> None:
    """Run one cloud signal scan cycle (ideal for 100% free GitHub Actions cron with zero credit card)."""
    import asyncio

    from scalping_ai.bridge.server import BridgeState
    from scalping_ai.cloud.runner import CloudScalpingWorker

    settings = RuntimeSettings()
    settings.cloud_execution_mode = "signal_only"
    settings.cloud_auto_train_if_missing = True
    if symbols:
        settings.cloud_symbols = symbols
    if timeframe:
        settings.cloud_timeframe = timeframe.upper()
    if broker_profile:
        settings.scalping_broker_profile = broker_profile
    if equity is not None and equity > 0:
        settings.cloud_signal_equity_usd = equity

    state = BridgeState(settings)
    # Refresh economic calendar cache for Exness/Headway HMR protection
    state.calendar.get_events(allow_remote_refresh=True)
    worker = CloudScalpingWorker(state)

    async def _run_all() -> list[dict]:
        results = []
        for sym in worker.symbols:
            try:
                res = await worker.process_symbol_once(sym)
            except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
                res = {"symbol": sym, "action": "ERROR", "reason": str(exc)}
            results.append(res)
        return results

    results = asyncio.run(_run_all())

    table = Table(title=f"Cloud Signal Scan ({settings.scalping_broker_profile} | {settings.cloud_timeframe})")
    table.add_column("Symbol", style="cyan")
    table.add_column("Action", style="bold")
    table.add_column("Confidence")
    table.add_column("Lot")
    table.add_column("SL / TP")
    table.add_column("Status / Reason")

    fired = 0
    for r in results:
        act = str(r.get("action") or r.get("status", "SKIP"))
        if act in {"BUY", "SELL"}:
            fired += 1
        conf = f"{float(r['confidence']) * 100:.1f}%" if "confidence" in r else "-"
        lot = f"{float(r['lot_size']):.2f}" if r.get("lot_size") else "-"
        sl_tp = f"{r['sl_price']} / {r['tp_price']}" if r.get("sl_price") else "-"
        reason = str(r.get("reason") or r.get("status", ""))
        table.add_row(str(r.get("symbol", "")), act, conf, lot, sl_tp, reason)
    console.print(table)

    if send_heartbeat and fired == 0 and state.notifier.enabled:
        summary_lines = [
            f"• <b>{r.get('symbol')}</b>: <code>{r.get('action') or r.get('status')}</code> ({r.get('reason') or r.get('status')})"
            for r in results
        ]
        state.notifier.send_message(
            f"💓 <b>Scalping AI Scan Selesai ({settings.cloud_timeframe})</b>\n"
            + "\n".join(summary_lines)
        )


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Host interface to bind"),
    port: int | None = typer.Option(None, help="Port to listen on"),
    broker_profile: str | None = typer.Option(None, help="Default broker profile"),
) -> None:
    """Start the FastAPI MT5 Bridge Server for Exness & Headway Expert Advisors."""
    from scalping_ai.bridge.server import create_app

    settings = RuntimeSettings()
    if broker_profile:
        settings.scalping_broker_profile = broker_profile
    bind_host = host or settings.scalping_bridge_host
    bind_port = port or settings.scalping_bridge_port
    console.print(
        f"[bold green]Starting Scalping AI MT5 Bridge[/bold green] on "
        f"http://{bind_host}:{bind_port} (default profile: {settings.scalping_broker_profile})"
    )
    uvicorn.run(create_app(settings), host=bind_host, port=bind_port, log_level="info")


if __name__ == "__main__":
    app()
