"""Strict Scalping Risk Engine for Exness & Headway (Dynamic Risk Scaling, Correlation Guard, Circuit Breakers)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime

from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import RiskConfig
from scalping_ai.risk.correlation import ActivePosition, CorrelationExposureGuard


@dataclass
class RiskState:
    peak_equity: float
    day_start_equity: float
    current_day: date | None = None
    consecutive_losses: int = 0
    consecutive_wins: int = 0
    cooldown_bars_remaining: int = 0
    daily_halted: bool = False
    total_dd_halted: bool = False
    open_positions_by_symbol: dict[str, int] = field(default_factory=dict)

    @property
    def total_open_positions(self) -> int:
        return sum(self.open_positions_by_symbol.values())


@dataclass(frozen=True)
class RiskCheckResult:
    approved: bool
    reason: str
    lot_size: float = 0.0
    sl_distance_price: float = 0.0
    tp_distance_price: float = 0.0
    risk_multiplier: float = 1.0


class RiskManager:
    """Enforces account protection, correlation caps, dynamic equity-curve risk scaling, and lot sizing."""

    def __init__(
        self,
        cfg: RiskConfig,
        broker: BrokerAdapter,
        guard: SessionAndNewsGuard,
        initial_equity: float = 1000.0,
    ) -> None:
        self.cfg = cfg
        self.broker = broker
        self.guard = guard
        self.correlation_guard = CorrelationExposureGuard(cfg.max_correlated_positions)
        self.state = RiskState(
            peak_equity=initial_equity,
            day_start_equity=initial_equity,
        )

    def on_new_bar(self, ts: datetime, equity: float) -> None:
        bar_day = ts.date()
        if self.state.current_day != bar_day:
            self.state.current_day = bar_day
            self.state.day_start_equity = equity
            self.state.daily_halted = False

        self.state.peak_equity = max(self.state.peak_equity, equity)

        if self.state.cooldown_bars_remaining > 0:
            self.state.cooldown_bars_remaining -= 1

        # Evaluate equity drawdowns
        if self.state.day_start_equity > 0:
            daily_dd_pct = ((self.state.day_start_equity - equity) / self.state.day_start_equity) * 100.0
            if daily_dd_pct >= self.cfg.max_daily_loss_pct:
                self.state.daily_halted = True

        if self.state.peak_equity > 0:
            total_dd_pct = ((self.state.peak_equity - equity) / self.state.peak_equity) * 100.0
            if total_dd_pct >= self.cfg.max_total_drawdown_pct:
                self.state.total_dd_halted = True

    def on_trade_closed(self, net_pnl: float) -> None:
        if net_pnl < 0:
            self.state.consecutive_wins = 0
            self.state.consecutive_losses += 1
            if self.state.consecutive_losses >= self.cfg.max_consecutive_losses:
                self.state.cooldown_bars_remaining = self.cfg.cooldown_bars_after_loss_streak
                self.state.consecutive_losses = 0
        else:
            self.state.consecutive_losses = 0
            self.state.consecutive_wins += 1

    def compute_dynamic_risk_multiplier(self, equity: float) -> float:
        """Scale risk down during equity drawdowns and modestly boost on healthy win streaks."""
        if not self.cfg.enable_dynamic_risk_scaling or self.state.peak_equity <= 0:
            return 1.0

        dd_pct = max(0.0, ((self.state.peak_equity - equity) / self.state.peak_equity) * 100.0)
        if dd_pct >= self.cfg.dd_scale_tier2_pct:
            return self.cfg.dd_scale_tier2_mult
        if dd_pct >= self.cfg.dd_scale_tier1_pct:
            return self.cfg.dd_scale_tier1_mult

        if dd_pct < 0.5 and self.state.consecutive_wins >= self.cfg.win_streak_boost_min_wins:
            return self.cfg.win_streak_boost_mult

        return 1.0

    def calculate_lot_size(
        self,
        symbol: str,
        equity: float,
        price: float,
        sl_distance_price: float,
        risk_multiplier: float = 1.0,
    ) -> float:
        """Compute exact broker lot size matching scaled risk_per_trade_pct after commission & Cent scaling."""
        inst = self.broker.get_instrument(symbol)
        cost = self.broker.get_cost_spec(symbol)

        if equity <= 0 or sl_distance_price <= 0 or risk_multiplier <= 0:
            return 0.0

        effective_risk_pct = self.cfg.risk_per_trade_pct * risk_multiplier
        risk_amount = equity * (effective_risk_pct / 100.0)
        sl_pips = sl_distance_price / inst.pip_size
        pip_val = inst.pip_value_usd(
            price=price,
            contract_multiplier=self.broker.profile.contract_multiplier,
        )
        comm_per_lot = cost.commission_round_turn_usd * self.broker.profile.contract_multiplier
        loss_per_lot = sl_pips * pip_val + comm_per_lot
        if loss_per_lot <= 0:
            return 0.0

        raw_lots = risk_amount / loss_per_lot
        stepped = math.floor(raw_lots / inst.lot_step) * inst.lot_step
        stepped = round(stepped, 4)

        if stepped < inst.min_lot:
            min_lot_risk_pct = ((inst.min_lot * loss_per_lot) / equity) * 100.0
            if min_lot_risk_pct <= effective_risk_pct * 2.0:
                return inst.min_lot
            return 0.0

        return min(stepped, inst.max_lot)

    def evaluate_entry(
        self,
        symbol: str,
        ts: datetime,
        equity: float,
        price: float,
        spread_price: float,
        atr_price: float,
        sl_atr_mult: float,
        tp_atr_mult: float,
        regime_tradeable: bool = True,
        open_positions_total: int | None = None,
        open_positions_symbol: int | None = None,
        candidate_direction: int | None = None,
        active_positions: list[ActivePosition] | None = None,
    ) -> RiskCheckResult:
        """Run complete pre-trade risk gate before allowing a scalping entry."""
        self.on_new_bar(ts, equity)
        inst = self.broker.get_instrument(symbol)

        if self.state.total_dd_halted:
            return RiskCheckResult(False, "max_total_drawdown_circuit_breaker")
        if self.state.daily_halted:
            return RiskCheckResult(False, "max_daily_loss_circuit_breaker")
        if self.state.cooldown_bars_remaining > 0:
            return RiskCheckResult(
                False, f"loss_streak_cooldown:{self.state.cooldown_bars_remaining}bars"
            )
        if not regime_tradeable:
            return RiskCheckResult(False, "unfavorable_market_regime")

        # Session & Exness HMR / Rollover / News filter
        time_ok, time_reason = self.guard.can_trade_timestamp(
            ts=ts,
            instrument=inst,
            enforce_session=self.cfg.enforce_session_filter,
            enforce_hmr=self.cfg.enforce_news_hmr_filter,
        )
        if not time_ok:
            return RiskCheckResult(False, time_reason)

        # Exposure caps
        canon = self.broker.to_canonical_symbol(symbol)
        pos_total = (
            open_positions_total
            if open_positions_total is not None
            else self.state.total_open_positions
        )
        pos_sym = (
            open_positions_symbol
            if open_positions_symbol is not None
            else self.state.open_positions_by_symbol.get(canon, 0)
        )
        if pos_total >= self.cfg.max_open_positions_total:
            return RiskCheckResult(False, "max_open_positions_total_reached")
        if pos_sym >= self.cfg.max_open_positions_per_symbol:
            return RiskCheckResult(False, "max_open_positions_symbol_reached")

        # Portfolio correlation & currency directional exposure guard
        if (
            self.cfg.enforce_correlation_guard
            and candidate_direction is not None
            and active_positions
        ):
            normalized_active = [
                ActivePosition(
                    symbol=self.broker.to_canonical_symbol(p.symbol),
                    direction=p.direction,
                )
                for p in active_positions
            ]
            corr_ok, corr_reason = self.correlation_guard.check_new_position(
                candidate_symbol=canon,
                candidate_direction=candidate_direction,
                open_positions=normalized_active,
            )
            if not corr_ok:
                return RiskCheckResult(False, corr_reason)

        # Spread & Spread-to-ATR efficiency filter
        if atr_price <= 0:
            return RiskCheckResult(False, "invalid_atr")
        sp_ok, sp_reason = self.broker.check_spread_acceptable(
            symbol=canon,
            spread_price=spread_price,
            atr_price=atr_price,
        )
        if not sp_ok:
            return RiskCheckResult(False, sp_reason)

        # Compute SL/TP distances respecting broker stop_level_points
        min_stop_dist = max(self.broker.profile.stop_level_points * inst.point, inst.pip_size * 0.5)
        sl_dist = max(sl_atr_mult * atr_price, min_stop_dist)
        tp_dist = max(tp_atr_mult * atr_price, min_stop_dist * 1.2)

        risk_mult = self.compute_dynamic_risk_multiplier(equity)
        lots = self.calculate_lot_size(
            symbol=canon,
            equity=equity,
            price=price,
            sl_distance_price=sl_dist,
            risk_multiplier=risk_mult,
        )
        if lots <= 0:
            return RiskCheckResult(False, "insufficient_equity_for_min_lot")

        return RiskCheckResult(
            approved=True,
            reason="approved",
            lot_size=lots,
            sl_distance_price=sl_dist,
            tp_distance_price=tp_dist,
            risk_multiplier=risk_mult,
        )
