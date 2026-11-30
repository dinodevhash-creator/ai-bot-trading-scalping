"""Strict Scalping Risk Engine for Exness & Headway (Dynamic Lot Sizing, DD Circuit Breakers, Cooldown)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime

from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import RiskConfig


@dataclass
class RiskState:
    peak_equity: float
    day_start_equity: float
    current_day: date | None = None
    consecutive_losses: int = 0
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


class RiskManager:
    """Enforces account protection, spread/HMR guards, and broker-accurate position sizing."""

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
            self.state.consecutive_losses += 1
            if self.state.consecutive_losses >= self.cfg.max_consecutive_losses:
                self.state.cooldown_bars_remaining = self.cfg.cooldown_bars_after_loss_streak
                self.state.consecutive_losses = 0
        else:
            self.state.consecutive_losses = 0

    def calculate_lot_size(
        self,
        symbol: str,
        equity: float,
        price: float,
        sl_distance_price: float,
    ) -> float:
        """Compute exact broker lot size matching risk_per_trade_pct after commission & Cent scaling."""
        inst = self.broker.get_instrument(symbol)
        cost = self.broker.get_cost_spec(symbol)

        if equity <= 0 or sl_distance_price <= 0:
            return 0.0

        risk_amount = equity * (self.cfg.risk_per_trade_pct / 100.0)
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
            # Allow min_lot only if actual risk stays <= 2x target risk_per_trade_pct
            min_lot_risk_pct = ((inst.min_lot * loss_per_lot) / equity) * 100.0
            if min_lot_risk_pct <= self.cfg.risk_per_trade_pct * 2.0:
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

        lots = self.calculate_lot_size(
            symbol=canon,
            equity=equity,
            price=price,
            sl_distance_price=sl_dist,
        )
        if lots <= 0:
            return RiskCheckResult(False, "insufficient_equity_for_min_lot")

        return RiskCheckResult(
            approved=True,
            reason="approved",
            lot_size=lots,
            sl_distance_price=sl_dist,
            tp_distance_price=tp_dist,
        )
