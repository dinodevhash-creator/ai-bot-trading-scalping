"""Event-driven scalping backtester with Bid/Ask spread, slippage, commission, BE/trailing, and zero look-ahead."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from scalping_ai.brokers.news_filter import SessionAndNewsGuard
from scalping_ai.brokers.profile import BrokerAdapter
from scalping_ai.config import StrategyConfig
from scalping_ai.risk.manager import RiskManager


@dataclass
class TradeRecord:
    symbol: str
    broker_profile: str
    direction: int  # +1 BUY, -1 SELL
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    sl_price: float
    tp_price: float
    lots: float
    gross_pnl_usd: float
    commission_usd: float
    net_pnl_usd: float
    r_multiple: float
    holding_bars: int
    exit_reason: str
    confidence: float
    regime: str


@dataclass
class BacktestMetrics:
    symbol: str
    broker_profile: str
    initial_equity: float
    final_equity: float
    net_profit_usd: float
    net_return_pct: float
    total_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    profit_factor: float
    expectancy_usd: float
    avg_r_multiple: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    total_commission_usd: float
    avg_holding_bars: float
    blocked_reasons: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BacktestResult:
    metrics: BacktestMetrics
    trades: list[TradeRecord]
    equity_curve: pd.Series


class ScalpingBacktester:
    """Simulates realistic Exness/Headway execution on next-bar open with Bid/Ask spread & slippage."""

    def __init__(
        self,
        strategy_cfg: StrategyConfig,
        broker: BrokerAdapter,
        guard: SessionAndNewsGuard,
        initial_equity: float = 1000.0,
    ) -> None:
        self.cfg = strategy_cfg
        self.broker = broker
        self.guard = guard
        self.initial_equity = initial_equity

    def run(
        self,
        symbol: str,
        df: pd.DataFrame,
        signals: pd.DataFrame,
        atr: pd.Series,
        regime_df: pd.DataFrame,
    ) -> BacktestResult:
        """Run bar-by-bar realistic simulation.

        `signals` must be aligned to `df.index` with columns `signal` (-1/0/+1) and `confidence`.
        A signal formed at close of bar `i` enters at open of bar `i + 1` (zero look-ahead).
        """
        canon = self.broker.to_canonical_symbol(symbol)
        inst = self.broker.get_instrument(canon)
        cost = self.broker.get_cost_spec(canon)
        risk_mgr = RiskManager(
            cfg=self.cfg.risk,
            broker=self.broker,
            guard=self.guard,
            initial_equity=self.initial_equity,
        )

        # Align everything cleanly
        common_idx = df.index.intersection(signals.index).intersection(atr.index).intersection(regime_df.index)
        ohlc = df.loc[common_idx]
        sigs = signals.loc[common_idx]
        atr_s = atr.loc[common_idx]
        reg = regime_df.loc[common_idx]

        n = len(ohlc)
        opens = ohlc["open"].to_numpy(dtype=np.float64)
        highs = ohlc["high"].to_numpy(dtype=np.float64)
        lows = ohlc["low"].to_numpy(dtype=np.float64)
        closes = ohlc["close"].to_numpy(dtype=np.float64)
        spreads = (
            ohlc["spread"].to_numpy(dtype=np.float64)
            if "spread" in ohlc.columns
            else np.full(n, cost.typical_spread_pips * inst.pip_size)
        )
        sig_arr = sigs["signal"].to_numpy(dtype=np.int8)
        conf_arr = sigs["confidence"].to_numpy(dtype=np.float64)
        atr_arr = atr_s.to_numpy(dtype=np.float64)
        reg_names = reg["regime"].to_numpy()
        reg_ok = reg["regime_tradeable"].to_numpy(dtype=bool)
        timestamps = ohlc.index

        slippage_price = cost.slippage_pips * inst.pip_size
        default_spread = cost.typical_spread_pips * inst.pip_size

        equity = self.initial_equity
        equity_series = np.full(n, equity, dtype=np.float64)
        trades: list[TradeRecord] = []
        blocked_counts: dict[str, int] = {}

        # Active single position state per symbol
        pos: dict[str, Any] | None = None

        for i in range(n):
            ts = timestamps[i].to_pydatetime()
            sp = spreads[i] if np.isfinite(spreads[i]) and spreads[i] >= 0 else default_spread
            half_sp = 0.5 * sp
            cur_atr = atr_arr[i] if np.isfinite(atr_arr[i]) else 0.0

            # 1. Manage open position on current bar i
            if pos is not None:
                direction = pos["direction"]
                exit_price: float | None = None
                exit_reason = ""

                # Convert mid highs/lows to executable exit prices (Long exits on Bid, Short on Ask)
                if direction == 1:
                    exec_low = lows[i] - half_sp
                    exec_high = highs[i] - half_sp
                    hit_sl = exec_low <= pos["sl"]
                    hit_tp = exec_high >= pos["tp"]
                    if hit_sl and hit_tp:
                        exit_price = pos["sl"] - slippage_price
                        exit_reason = "SL_TIE"
                    elif hit_sl:
                        exit_price = pos["sl"] - slippage_price
                        exit_reason = "SL"
                    elif hit_tp:
                        exit_price = pos["tp"]
                        exit_reason = "TP"
                else:
                    exec_high = highs[i] + half_sp
                    exec_low = lows[i] + half_sp
                    hit_sl = exec_high >= pos["sl"]
                    hit_tp = exec_low <= pos["tp"]
                    if hit_sl and hit_tp:
                        exit_price = pos["sl"] + slippage_price
                        exit_reason = "SL_TIE"
                    elif hit_sl:
                        exit_price = pos["sl"] + slippage_price
                        exit_reason = "SL"
                    elif hit_tp:
                        exit_price = pos["tp"]
                        exit_reason = "TP"

                bars_held = i - pos["entry_idx"]
                if exit_price is None and bars_held >= self.cfg.labeling.max_holding_bars:
                    exit_price = (closes[i] - half_sp - slippage_price) if direction == 1 else (closes[i] + half_sp + slippage_price)
                    exit_reason = "TIME_STOP"

                if exit_price is not None:
                    gross, comm, net = self.broker.calculate_pnl_usd(
                        symbol=canon,
                        direction=direction,
                        entry_price=pos["entry_price"],
                        exit_price=exit_price,
                        lots=pos["lots"],
                    )
                    equity += net
                    r_mult = (
                        ((exit_price - pos["entry_price"]) * direction) / max(pos["init_risk_price"], 1e-12)
                    )
                    trades.append(
                        TradeRecord(
                            symbol=canon,
                            broker_profile=self.broker.profile.profile_name,
                            direction=direction,
                            entry_time=pos["entry_time"],
                            exit_time=ts,
                            entry_price=round(pos["entry_price"], inst.digits),
                            exit_price=round(exit_price, inst.digits),
                            sl_price=round(pos["sl"], inst.digits),
                            tp_price=round(pos["tp"], inst.digits),
                            lots=pos["lots"],
                            gross_pnl_usd=round(gross, 4),
                            commission_usd=round(comm, 4),
                            net_pnl_usd=round(net, 4),
                            r_multiple=round(r_mult, 3),
                            holding_bars=bars_held,
                            exit_reason=exit_reason,
                            confidence=round(pos["confidence"], 4),
                            regime=pos["regime"],
                        )
                    )
                    risk_mgr.on_trade_closed(net)
                    pos = None
                else:
                    # Update Breakeven & ATR Trailing stop at bar close (applies from next bar)
                    r_dist = pos["init_risk_price"]
                    if direction == 1:
                        fav_move = (closes[i] - half_sp) - pos["entry_price"]
                        if fav_move >= self.cfg.risk.breakeven_trigger_r * r_dist:
                            be_sl = pos["entry_price"] + self.cfg.risk.breakeven_lock_r * r_dist
                            pos["sl"] = max(pos["sl"], be_sl)
                        if fav_move >= self.cfg.risk.trailing_start_r * r_dist and cur_atr > 0:
                            trail_sl = (closes[i] - half_sp) - self.cfg.risk.trailing_atr_multiplier * cur_atr
                            pos["sl"] = max(pos["sl"], trail_sl)
                    else:
                        fav_move = pos["entry_price"] - (closes[i] + half_sp)
                        if fav_move >= self.cfg.risk.breakeven_trigger_r * r_dist:
                            be_sl = pos["entry_price"] - self.cfg.risk.breakeven_lock_r * r_dist
                            pos["sl"] = min(pos["sl"], be_sl)
                        if fav_move >= self.cfg.risk.trailing_start_r * r_dist and cur_atr > 0:
                            trail_sl = (closes[i] + half_sp) + self.cfg.risk.trailing_atr_multiplier * cur_atr
                            pos["sl"] = min(pos["sl"], trail_sl)

            # 2. Evaluate new entry from PREVIOUS bar signal (i - 1) executing at CURRENT bar open (i)
            if pos is None and i > 0 and sig_arr[i - 1] != 0:
                prev_atr = atr_arr[i - 1]
                prev_reg_ok = bool(reg_ok[i - 1])
                decision = risk_mgr.evaluate_entry(
                    symbol=canon,
                    ts=ts,
                    equity=equity,
                    price=opens[i],
                    spread_price=sp,
                    atr_price=float(prev_atr) if np.isfinite(prev_atr) else 0.0,
                    sl_atr_mult=self.cfg.labeling.sl_atr_multiplier,
                    tp_atr_mult=self.cfg.labeling.tp_atr_multiplier,
                    regime_tradeable=prev_reg_ok,
                    open_positions_total=0,
                    open_positions_symbol=0,
                )
                if decision.approved:
                    direction = int(sig_arr[i - 1])
                    if direction == 1:
                        entry_px = opens[i] + half_sp + slippage_price
                        sl_px = entry_px - decision.sl_distance_price
                        tp_px = entry_px + decision.tp_distance_price
                    else:
                        entry_px = opens[i] - half_sp - slippage_price
                        sl_px = entry_px + decision.sl_distance_price
                        tp_px = entry_px - decision.tp_distance_price

                    pos = {
                        "direction": direction,
                        "entry_idx": i,
                        "entry_time": ts,
                        "entry_price": entry_px,
                        "sl": sl_px,
                        "tp": tp_px,
                        "init_risk_price": decision.sl_distance_price,
                        "lots": decision.lot_size,
                        "confidence": float(conf_arr[i - 1]),
                        "regime": str(reg_names[i - 1]),
                    }
                else:
                    key = decision.reason.split(":")[0]
                    blocked_counts[key] = blocked_counts.get(key, 0) + 1
            else:
                risk_mgr.on_new_bar(ts, equity)

            equity_series[i] = equity

        eq_s = pd.Series(equity_series, index=timestamps, name="equity")
        metrics = self._compute_metrics(
            symbol=canon,
            equity_curve=eq_s,
            trades=trades,
            blocked_reasons=blocked_counts,
        )
        return BacktestResult(metrics=metrics, trades=trades, equity_curve=eq_s)

    def _compute_metrics(
        self,
        symbol: str,
        equity_curve: pd.Series,
        trades: list[TradeRecord],
        blocked_reasons: dict[str, int],
    ) -> BacktestMetrics:
        final_eq = float(equity_curve.iloc[-1]) if len(equity_curve) > 0 else self.initial_equity
        net_profit = final_eq - self.initial_equity
        net_ret_pct = (net_profit / self.initial_equity) * 100.0 if self.initial_equity > 0 else 0.0

        # Max drawdown %
        running_max = equity_curve.cummax().clip(lower=1e-9)
        dd_pct = ((running_max - equity_curve) / running_max) * 100.0
        max_dd_pct = float(dd_pct.max()) if len(dd_pct) > 0 else 0.0

        n_trades = len(trades)
        if n_trades == 0:
            return BacktestMetrics(
                symbol=symbol,
                broker_profile=self.broker.profile.profile_name,
                initial_equity=self.initial_equity,
                final_equity=round(final_eq, 2),
                net_profit_usd=round(net_profit, 2),
                net_return_pct=round(net_ret_pct, 2),
                total_trades=0,
                wins=0,
                losses=0,
                win_rate_pct=0.0,
                profit_factor=0.0,
                expectancy_usd=0.0,
                avg_r_multiple=0.0,
                max_drawdown_pct=round(max_dd_pct, 2),
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                total_commission_usd=0.0,
                avg_holding_bars=0.0,
                blocked_reasons=blocked_reasons,
            )

        pnls = np.array([t.net_pnl_usd for t in trades], dtype=np.float64)
        rs = np.array([t.r_multiple for t in trades], dtype=np.float64)
        wins = int((pnls > 0).sum())
        losses = int((pnls <= 0).sum())
        win_rate = (wins / n_trades) * 100.0

        gross_win = float(pnls[pnls > 0].sum())
        gross_loss = float(abs(pnls[pnls < 0].sum()))
        profit_factor = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        expectancy = float(pnls.mean())
        avg_r = float(rs.mean())
        total_comm = float(sum(t.commission_usd for t in trades))
        avg_hold = float(np.mean([t.holding_bars for t in trades]))

        # Trade-return Sharpe & Sortino (annualized assuming ~252 trading days)
        std_pnl = float(pnls.std(ddof=1)) if n_trades > 1 else 0.0
        sharpe = (expectancy / std_pnl) * np.sqrt(min(n_trades, 252)) if std_pnl > 1e-9 else 0.0
        downside = pnls[pnls < 0]
        down_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
        sortino = (expectancy / down_std) * np.sqrt(min(n_trades, 252)) if down_std > 1e-9 else 0.0

        return BacktestMetrics(
            symbol=symbol,
            broker_profile=self.broker.profile.profile_name,
            initial_equity=self.initial_equity,
            final_equity=round(final_eq, 2),
            net_profit_usd=round(net_profit, 2),
            net_return_pct=round(net_ret_pct, 2),
            total_trades=n_trades,
            wins=wins,
            losses=losses,
            win_rate_pct=round(win_rate, 2),
            profit_factor=round(profit_factor, 3),
            expectancy_usd=round(expectancy, 3),
            avg_r_multiple=round(avg_r, 3),
            max_drawdown_pct=round(max_dd_pct, 2),
            sharpe_ratio=round(sharpe, 3),
            sortino_ratio=round(sortino, 3),
            total_commission_usd=round(total_comm, 2),
            avg_holding_bars=round(avg_hold, 2),
            blocked_reasons=blocked_reasons,
        )
