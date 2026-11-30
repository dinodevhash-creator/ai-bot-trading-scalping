"""Typed configuration models and YAML loaders for Scalping AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def get_project_root() -> Path:
    """Resolve the repository root containing `configs/`."""
    here = Path(__file__).resolve()
    for parent in (here.parent.parent.parent, Path.cwd()):
        if (parent / "configs").is_dir():
            return parent
    return Path.cwd()


class InstrumentSpec(BaseModel):
    symbol: str = ""
    asset_class: str
    digits: int
    point: float
    pip_size: float
    contract_size: float
    min_lot: float = 0.01
    max_lot: float = 100.0
    lot_step: float = 0.01
    quote_currency: str = "USD"
    pip_value_per_std_lot_usd: float = 10.0
    max_spread_pips_scalp: float = 2.5
    max_spread_to_atr_ratio: float = 0.25
    active_sessions_utc: list[tuple[int, int]] = Field(default_factory=lambda: [(7, 20)])
    is_24_7: bool = False

    def pip_value_usd(self, price: float, contract_multiplier: float = 1.0) -> float:
        """Compute USD value of 1 pip for 1.00 account lot (supports Cent multiplier)."""
        if self.quote_currency == "USD":
            base = self.pip_size * self.contract_size
        elif self.quote_currency == "JPY" and price > 0:
            # For USDJPY: 1 pip (0.01 JPY) * 100,000 / USDJPY_price
            base = (self.pip_size * self.contract_size) / price
        else:
            base = self.pip_value_per_std_lot_usd
        return base * contract_multiplier


class BrokerCostSpec(BaseModel):
    typical_spread_pips: float
    max_allowed_spread_pips: float
    commission_round_turn_usd: float = 0.0
    slippage_pips: float = 0.2


class HMRProtectionConfig(BaseModel):
    enabled: bool = True
    news_before_minutes: int = 15
    news_after_minutes: int = 5
    friday_close_blackout_utc_hour: int = 20
    monday_open_blackout_utc_minutes: int = 30
    daily_rollover_blackout_utc: tuple[int, int] = (21, 22)


class BrokerProfileConfig(BaseModel):
    profile_name: str = ""
    broker: str
    account_type: str
    platform: str = "mt5"
    account_currency: str = "USD"
    contract_multiplier: float = 1.0
    stop_level_points: int = 0
    margin_call_pct: float = 30.0
    stop_out_pct: float = 0.0
    max_leverage: int = 2000
    swap_free_extended: bool = True
    hmr_protection: HMRProtectionConfig = Field(default_factory=HMRProtectionConfig)
    symbol_map: dict[str, str] = Field(default_factory=dict)
    costs: dict[str, BrokerCostSpec] = Field(default_factory=dict)


class FeatureConfig(BaseModel):
    ema_fast: int = 8
    ema_mid: int = 21
    ema_slow: int = 55
    ema_trend: int = 144
    atr_period: int = 14
    rsi_period: int = 9
    stoch_period: int = 14
    vwap_window: int = 48
    vol_zscore_window: int = 30
    return_lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 5, 8, 13])
    min_history_bars: int = 160
    enable_mtf_confluence: bool = True
    mtf_rules: list[str] = Field(default_factory=lambda: ["15min", "60min"])


class RegimeConfig(BaseModel):
    adx_period: int = 14
    trend_adx_threshold: float = 22.0
    chop_adx_threshold: float = 14.0
    vol_spike_zscore: float = 3.2
    min_atr_percentile: float = 0.15
    allow_ranging_mean_reversion: bool = True
    block_vol_spike_entries: bool = True
    block_dead_session: bool = True


class LabelingConfig(BaseModel):
    tp_atr_multiplier: float = 1.65
    sl_atr_multiplier: float = 1.05
    max_holding_bars: int = 18
    include_broker_costs_in_label: bool = True
    min_net_rr_ratio: float = 1.15


class ModelConfig(BaseModel):
    n_splits: int = 5
    embargo_bars: int = 24
    lgbm_weight: float = 0.55
    xgb_weight: float = 0.45
    probability_threshold: float = 0.54
    min_prob_edge_over_opposite: float = 0.14
    calibrate_probabilities: bool = True
    random_state: int = 42
    lgbm_params: dict[str, Any] = Field(default_factory=dict)
    xgb_params: dict[str, Any] = Field(default_factory=dict)


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = 0.50
    max_daily_loss_pct: float = 2.50
    max_total_drawdown_pct: float = 8.00
    max_open_positions_total: int = 3
    max_open_positions_per_symbol: int = 1
    max_correlated_positions: int = 2
    enforce_correlation_guard: bool = True
    enable_dynamic_risk_scaling: bool = True
    dd_scale_tier1_pct: float = 2.0
    dd_scale_tier1_mult: float = 0.75
    dd_scale_tier2_pct: float = 4.0
    dd_scale_tier2_mult: float = 0.50
    win_streak_boost_min_wins: int = 3
    win_streak_boost_mult: float = 1.15
    max_consecutive_losses: int = 4
    cooldown_bars_after_loss_streak: int = 12
    breakeven_trigger_r: float = 0.90
    breakeven_lock_r: float = 0.10
    trailing_start_r: float = 1.20
    trailing_atr_multiplier: float = 0.85
    max_slippage_pips: float = 1.0
    enforce_session_filter: bool = True
    enforce_news_hmr_filter: bool = True


class StrategyMetaConfig(BaseModel):
    name: str = "hybrid_scalp_v2"
    supported_timeframes: list[str] = Field(default_factory=lambda: ["M1", "M5"])
    default_timeframe: str = "M5"


class StrategyConfig(BaseModel):
    strategy: StrategyMetaConfig = Field(default_factory=StrategyMetaConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    regime: RegimeConfig = Field(default_factory=RegimeConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    scalping_broker_profile: str = "exness_raw"
    scalping_bridge_host: str = "127.0.0.1"
    scalping_bridge_port: int = 8765
    scalping_bridge_token: str = "change_me_to_a_strong_random_token"
    scalping_news_feed_url: str = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    scalping_news_cache_ttl_minutes: int = 60
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Windows-Free Cloud Trading Mode: "off" | "signal_only" | "metaapi"
    cloud_execution_mode: str = "off"
    cloud_symbols: str = "XAUUSD,EURUSD,BTCUSD"
    cloud_timeframe: str = "M5"
    cloud_poll_interval_seconds: int = 20
    cloud_dry_run: bool = True
    cloud_signal_equity_usd: float = 1000.0
    cloud_auto_train_if_missing: bool = False

    # MetaApi Cloud MT5 (for 100% Windows-free auto-trading on Exness & Headway)
    metaapi_token: str = ""
    metaapi_account_id: str = ""
    metaapi_region: str = "new-york"

    # Free market data key for signal_only FX/Gold/Indices (BTCUSD uses free public Binance)
    twelvedata_api_key: str = ""

    scalping_data_dir: Path = Field(default_factory=lambda: get_project_root() / "data")
    scalping_models_dir: Path = Field(default_factory=lambda: get_project_root() / "models")
    scalping_reports_dir: Path = Field(default_factory=lambda: get_project_root() / "reports")
    scalping_journal_db: Path = Field(
        default_factory=lambda: get_project_root() / "data" / "trading_journal.db"
    )

    def get_cloud_symbol_list(self) -> list[str]:
        return [s.strip().upper() for s in self.cloud_symbols.split(",") if s.strip()]


def load_instruments(config_dir: Path | None = None) -> dict[str, InstrumentSpec]:
    root = config_dir or (get_project_root() / "configs")
    raw = yaml.safe_load((root / "instruments.yaml").read_text(encoding="utf-8"))
    out: dict[str, InstrumentSpec] = {}
    for sym, spec in raw["instruments"].items():
        out[sym.upper()] = InstrumentSpec(symbol=sym.upper(), **spec)
    return out


def load_broker_profile(profile_name: str, config_dir: Path | None = None) -> BrokerProfileConfig:
    root = config_dir or (get_project_root() / "configs")
    path = root / "brokers" / f"{profile_name}.yaml"
    if not path.exists():
        available = list_broker_profiles(root)
        raise FileNotFoundError(
            f"Broker profile '{profile_name}' not found at {path}. Available: {available}"
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return BrokerProfileConfig(profile_name=profile_name, **raw)


def list_broker_profiles(config_dir: Path | None = None) -> list[str]:
    root = config_dir or (get_project_root() / "configs")
    return sorted(p.stem for p in (root / "brokers").glob("*.yaml"))


def load_strategy_config(config_dir: Path | None = None) -> StrategyConfig:
    root = config_dir or (get_project_root() / "configs")
    raw = yaml.safe_load((root / "scalping_strategy.yaml").read_text(encoding="utf-8"))
    return StrategyConfig(**raw)
