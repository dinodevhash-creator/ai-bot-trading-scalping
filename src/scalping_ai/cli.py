"""Unified CLI (`scalping-ai`) for environment verification, training, backtesting, broker comparison, and MT5 bridge serving."""

from __future__ import annotations

import json
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from scalping_ai.backtest.engine import ScalpingBacktester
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

app = typer.Typer(
    name="scalping-ai",
    help="AI Scalping Trading Engine & MT5 Bridge for Exness and Headway Brokers",
    no_args_is_help=True,
)
console = Console()


@app.command()
def doctor() -> None:
    """Verify Python ML libraries, Exness & Headway broker configs, and workspace directories."""
    import lightgbm
    import numpy
    import optuna
    import pandas
    import sklearn
    import xgboost

    settings = RuntimeSettings()
    instruments = load_instruments()
    profiles = list_broker_profiles()

    table = Table(title="Scalping AI Environment Health Check (Exness & Headway)")
    table.add_column("Component", style="cyan")
    table.add_column("Status / Details", style="green")

    table.add_row("ML Stack", f"LightGBM {lightgbm.__version__} | XGBoost {xgboost.__version__} | scikit-learn {sklearn.__version__}")
    table.add_row("Data & Tuning", f"NumPy {numpy.__version__} | Pandas {pandas.__version__} | Optuna {optuna.__version__}")
    table.add_row("Broker Profiles", ", ".join(profiles))
    table.add_row("Supported Instruments", ", ".join(sorted(instruments.keys())))
    table.add_row("Data Directory", str(settings.scalping_data_dir))
    table.add_row("Models Directory", str(settings.scalping_models_dir))
    table.add_row("Reports Directory", str(settings.scalping_reports_dir))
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
def train(
    symbol: str = typer.Option("XAUUSD", help="Canonical symbol, e.g. XAUUSD, EURUSD, BTCUSD, US30"),
    timeframe: str = typer.Option("M5", help="Timeframe: M1 or M5"),
    broker_profile: str = typer.Option("exness_raw", help="Broker profile used for cost-aware labeling"),
    data_path: Path | None = typer.Option(None, help="Optional path to MT5 CSV or Parquet file"),
    train_ratio: float = typer.Option(0.75, help="Fraction of data used for training (rest held out for OOS backtest)"),
) -> None:
    """Train Hybrid LightGBM + XGBoost scalping ensemble with Purged Walk-Forward CV."""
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
    table.add_row("Features", str(summary.n_features))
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
    """Run realistic out-of-sample backtest with exact Exness/Headway spread, slippage & commission."""
    settings = RuntimeSettings()
    sym = symbol.upper()
    tf = timeframe.upper()

    instruments = load_instruments()
    strat_cfg = load_strategy_config()
    profile = load_broker_profile(broker_profile)
    adapter = BrokerAdapter(profile, instruments)
    guard = SessionAndNewsGuard(profile)
    inst = adapter.get_instrument(sym)

    src_path = data_path or (settings.scalping_data_dir / f"{sym}_{tf}.parquet")
    df = load_market_data(src_path, instrument=inst)

    m_prof = model_broker_profile or broker_profile
    art_path = model_artifact_path(settings.scalping_models_dir, sym, tf, m_prof)
    artifact = load_model_artifact(art_path)

    # Compute causal features on full data (strictly causal) then slice OOS window for zero warm-up loss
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
        guard = SessionAndNewsGuard(prof)
        cost = adapter.get_cost_spec(sym)

        # Simulate each broker's realistic spread profile on the same underlying market prices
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
