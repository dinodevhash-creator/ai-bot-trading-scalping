"""Session, Rollover, High-Impact News & Exness HMR (Higher Margin Requirement) Filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from scalping_ai.config import BrokerProfileConfig, InstrumentSpec


@dataclass(frozen=True)
class NewsEvent:
    timestamp_utc: datetime
    currency: str
    impact: str  # "HIGH", "MEDIUM", "LOW"
    title: str


class SessionAndNewsGuard:
    """Blocks scalping entries during illiquid rollovers, weekend gaps, and Exness/Headway news windows."""

    def __init__(
        self,
        profile: BrokerProfileConfig,
        news_events: list[NewsEvent] | None = None,
    ) -> None:
        self.profile = profile
        self.news_events = news_events or []

    @staticmethod
    def _ensure_utc(ts: datetime) -> datetime:
        if ts.tzinfo is None:
            return ts.replace(tzinfo=UTC)
        return ts.astimezone(UTC)

    def is_in_active_session(self, ts: datetime, instrument: InstrumentSpec) -> bool:
        if instrument.is_24_7:
            return True
        utc_ts = self._ensure_utc(ts)
        hour = utc_ts.hour
        for start_h, end_h in instrument.active_sessions_utc:
            if start_h <= hour < end_h:
                return True
        return False

    def is_in_hmr_or_rollover_blackout(
        self,
        ts: datetime,
        instrument: InstrumentSpec,
    ) -> tuple[bool, str]:
        hmr = self.profile.hmr_protection
        if not hmr.enabled:
            return False, "ok"

        utc_ts = self._ensure_utc(ts)
        weekday = utc_ts.weekday()  # Mon=0 .. Sun=6
        hour = utc_ts.hour

        if not instrument.is_24_7:
            # Weekend close protection (Exness HMR drops leverage before Friday close)
            if weekday == 4 and hour >= hmr.friday_close_blackout_utc_hour:
                return True, "friday_hmr_close_blackout"
            if weekday == 5 or (weekday == 6 and hour < 22):
                return True, "weekend_closed"
            if weekday == 0 and hour == 0 and utc_ts.minute < hmr.monday_open_blackout_utc_minutes:
                return True, "monday_open_spread_blackout"

            # Daily FX/Gold rollover spread spike (21:00-22:00 UTC)
            roll_start, roll_end = hmr.daily_rollover_blackout_utc
            if roll_start <= hour < roll_end:
                return True, "daily_rollover_spread_blackout"

        # High-impact news blackout (Exness HMR: 15m before to 5m after)
        relevant_ccys = self._extract_relevant_currencies(instrument.symbol)
        before = timedelta(minutes=hmr.news_before_minutes)
        after = timedelta(minutes=hmr.news_after_minutes)

        for event in self.news_events:
            if event.impact.upper() != "HIGH":
                continue
            if event.currency.upper() not in relevant_ccys and event.currency.upper() != "ALL":
                continue
            ev_ts = self._ensure_utc(event.timestamp_utc)
            if (ev_ts - before) <= utc_ts <= (ev_ts + after):
                return True, f"high_impact_news_hmr:{event.currency}:{event.title}"

        return False, "ok"

    def can_trade_timestamp(
        self,
        ts: datetime,
        instrument: InstrumentSpec,
        enforce_session: bool = True,
        enforce_hmr: bool = True,
    ) -> tuple[bool, str]:
        if enforce_hmr:
            blocked, reason = self.is_in_hmr_or_rollover_blackout(ts, instrument)
            if blocked:
                return False, reason
        if enforce_session and not self.is_in_active_session(ts, instrument):
            return False, "outside_active_scalping_session"
        return True, "ok"

    @staticmethod
    def _extract_relevant_currencies(symbol: str) -> set[str]:
        s = symbol.upper()
        if s in {"XAUUSD", "BTCUSD", "US30", "NAS100"}:
            return {"USD"}
        if len(s) >= 6:
            return {s[:3], s[3:6]}
        return {"USD"}
