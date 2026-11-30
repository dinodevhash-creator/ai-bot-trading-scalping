"""Thread-safe SQLite WAL trade & signal journal for auditing live Exness/Headway AI accuracy."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class JournalPerformanceSummary:
    total_signals_evaluated: int
    approved_entries: int
    blocked_signals: int
    total_closed_trades: int
    wins: int
    losses: int
    win_rate_pct: float
    net_pnl: float
    profit_factor: float
    avg_latency_ms: float
    top_block_reasons: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TradeJournal:
    """Persists every AI signal decision and closed MT5 trade into a local SQLite database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    broker_profile TEXT NOT NULL,
                    canonical_symbol TEXT NOT NULL,
                    broker_symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_buy REAL NOT NULL,
                    prob_sell REAL NOT NULL,
                    prob_flat REAL NOT NULL,
                    regime TEXT NOT NULL,
                    spread_pips REAL NOT NULL,
                    lot_size REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    reason TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    broker_profile TEXT NOT NULL,
                    canonical_symbol TEXT NOT NULL,
                    broker_symbol TEXT NOT NULL,
                    net_pnl REAL NOT NULL,
                    exit_reason TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_signals_profile_sym
                    ON signals (broker_profile, canonical_symbol, timestamp_utc);
                CREATE INDEX IF NOT EXISTS idx_trades_profile_sym
                    ON trades (broker_profile, canonical_symbol, timestamp_utc);
                """
            )

    def record_signal(
        self,
        broker_profile: str,
        canonical_symbol: str,
        broker_symbol: str,
        timeframe: str,
        action: str,
        confidence: float,
        prob_buy: float,
        prob_sell: float,
        prob_flat: float,
        regime: str,
        spread_pips: float,
        lot_size: float,
        sl_price: float,
        tp_price: float,
        reason: str,
        latency_ms: float,
        timestamp_utc: datetime | None = None,
    ) -> int:
        ts = (timestamp_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signals (
                    timestamp_utc, broker_profile, canonical_symbol, broker_symbol, timeframe,
                    action, confidence, prob_buy, prob_sell, prob_flat, regime,
                    spread_pips, lot_size, sl_price, tp_price, reason, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    broker_profile,
                    canonical_symbol,
                    broker_symbol,
                    timeframe,
                    action,
                    confidence,
                    prob_buy,
                    prob_sell,
                    prob_flat,
                    regime,
                    spread_pips,
                    lot_size,
                    sl_price,
                    tp_price,
                    reason,
                    latency_ms,
                ),
            )
            return int(cur.lastrowid or 0)

    def record_trade(
        self,
        broker_profile: str,
        canonical_symbol: str,
        broker_symbol: str,
        net_pnl: float,
        exit_reason: str = "CLOSED",
        timestamp_utc: datetime | None = None,
    ) -> int:
        ts = (timestamp_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    timestamp_utc, broker_profile, canonical_symbol, broker_symbol,
                    net_pnl, exit_reason
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, broker_profile, canonical_symbol, broker_symbol, net_pnl, exit_reason),
            )
            return int(cur.lastrowid or 0)

    def get_performance_summary(
        self,
        broker_profile: str | None = None,
        symbol: str | None = None,
    ) -> JournalPerformanceSummary:
        where_clauses: list[str] = []
        params: list[Any] = []
        if broker_profile:
            where_clauses.append("broker_profile = ?")
            params.append(broker_profile)
        if symbol:
            where_clauses.append("canonical_symbol = ?")
            params.append(symbol.upper())
        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._connect() as conn:
            sig_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN action IN ('BUY', 'SELL') THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN action = 'HOLD' AND reason != 'no_high_confidence_signal' THEN 1 ELSE 0 END) AS blocked,
                    AVG(latency_ms) AS avg_lat
                FROM signals{where_sql}
                """,
                params,
            ).fetchone()

            block_rows = conn.execute(
                f"""
                SELECT reason, COUNT(*) AS cnt
                FROM signals
                {where_sql + (' AND ' if where_sql else ' WHERE ')}action = 'HOLD' AND reason != 'no_high_confidence_signal'
                GROUP BY reason
                ORDER BY cnt DESC
                LIMIT 8
                """,
                params,
            ).fetchall()

            tr_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_trades,
                    SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN net_pnl <= 0 THEN 1 ELSE 0 END) AS losses,
                    COALESCE(SUM(net_pnl), 0.0) AS net_pnl,
                    COALESCE(SUM(CASE WHEN net_pnl > 0 THEN net_pnl ELSE 0.0 END), 0.0) AS gross_win,
                    COALESCE(SUM(CASE WHEN net_pnl < 0 THEN ABS(net_pnl) ELSE 0.0 END), 0.0) AS gross_loss
                FROM trades{where_sql}
                """,
                params,
            ).fetchone()

        total_trades = int(tr_row["total_trades"] or 0)
        wins = int(tr_row["wins"] or 0)
        losses = int(tr_row["losses"] or 0)
        win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
        gross_win = float(tr_row["gross_win"] or 0.0)
        gross_loss = float(tr_row["gross_loss"] or 0.0)
        pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

        return JournalPerformanceSummary(
            total_signals_evaluated=int(sig_row["total"] or 0),
            approved_entries=int(sig_row["approved"] or 0),
            blocked_signals=int(sig_row["blocked"] or 0),
            total_closed_trades=total_trades,
            wins=wins,
            losses=losses,
            win_rate_pct=round(win_rate, 2),
            net_pnl=round(float(tr_row["net_pnl"] or 0.0), 4),
            profit_factor=round(pf, 3),
            avg_latency_ms=round(float(sig_row["avg_lat"] or 0.0), 2),
            top_block_reasons={str(r["reason"]): int(r["cnt"]) for r in block_rows},
        )

    def get_recent_signals(self, limit: int = 10) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp_utc, broker_profile, canonical_symbol, timeframe,
                       action, confidence, regime, spread_pips, lot_size,
                       sl_price, tp_price, reason, latency_ms
                FROM signals
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_trades(self, limit: int = 10) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 100))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp_utc, broker_profile, canonical_symbol, broker_symbol,
                       net_pnl, exit_reason
                FROM trades
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]
