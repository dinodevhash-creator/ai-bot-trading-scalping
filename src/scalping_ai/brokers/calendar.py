"""Automatic High-Impact Economic News Calendar fetcher & cache for Exness HMR / Headway spread guard."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from scalping_ai.brokers.news_filter import NewsEvent

DEFAULT_FF_FEED_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


def _parse_iso_utc(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def parse_forexfactory_json(payload: list[dict[str, Any]], high_impact_only: bool = True) -> list[NewsEvent]:
    """Parse ForexFactory public weekly JSON feed into normalized UTC NewsEvent objects."""
    events: list[NewsEvent] = []
    for item in payload:
        impact = str(item.get("impact", "")).strip().upper()
        if high_impact_only and impact != "HIGH":
            continue
        currency = str(item.get("country") or item.get("currency") or "").strip().upper()
        title = str(item.get("title", "Economic Release")).strip()
        ts = _parse_iso_utc(str(item.get("date") or item.get("timestamp_utc") or ""))
        if ts is None or not currency:
            continue
        events.append(
            NewsEvent(
                timestamp_utc=ts,
                currency=currency,
                impact=impact or "HIGH",
                title=title,
            )
        )
    events.sort(key=lambda e: e.timestamp_utc)
    return events


class EconomicCalendarSync:
    """Fetches, caches, and merges high-impact economic news events for HMR & news blackouts."""

    def __init__(
        self,
        cache_path: Path,
        feed_url: str = DEFAULT_FF_FEED_URL,
        custom_events_path: Path | None = None,
        ttl_minutes: int = 60,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.feed_url = feed_url
        self.custom_events_path = Path(custom_events_path) if custom_events_path else None
        self.ttl = timedelta(minutes=ttl_minutes)
        self._last_loaded_utc: datetime | None = None
        self._cached_events: list[NewsEvent] = []

    def sync_from_web(self, timeout_seconds: float = 8.0) -> list[NewsEvent]:
        """Download fresh ForexFactory weekly JSON and persist to local cache."""
        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            resp = client.get(self.feed_url)
            resp.raise_for_status()
            raw = resp.json()

        if not isinstance(raw, list):
            raise TypeError(f"Unexpected news calendar payload type: {type(raw)}")

        events = parse_forexfactory_json(raw, high_impact_only=True)
        self.save_cache(events)
        self._cached_events = self._merge_custom_events(events)
        self._last_loaded_utc = datetime.now(UTC)
        logger.info("Synced {} high-impact economic news events from {}", len(events), self.feed_url)
        return self._cached_events

    def save_cache(self, events: list[NewsEvent]) -> Path:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            "synced_at_utc": datetime.now(UTC).isoformat(),
            "events": [
                {
                    "timestamp_utc": e.timestamp_utc.astimezone(UTC).isoformat(),
                    "currency": e.currency,
                    "impact": e.impact,
                    "title": e.title,
                }
                for e in events
            ],
        }
        self.cache_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        return self.cache_path

    def load_cache(self) -> list[NewsEvent]:
        if not self.cache_path.exists():
            return self._merge_custom_events([])
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read news cache {}: {}", self.cache_path, exc)
            return self._merge_custom_events([])

        items = raw.get("events", raw) if isinstance(raw, dict) else raw
        events = parse_forexfactory_json(items, high_impact_only=True) if isinstance(items, list) else []
        self._cached_events = self._merge_custom_events(events)
        self._last_loaded_utc = datetime.now(UTC)
        return self._cached_events

    def get_events(self, allow_remote_refresh: bool = False) -> list[NewsEvent]:
        """Return merged cached + custom high-impact news events, optionally refreshing if TTL expired."""
        now = datetime.now(UTC)
        stale = self._last_loaded_utc is None or (now - self._last_loaded_utc) >= self.ttl

        if not stale:
            return self._cached_events

        if allow_remote_refresh:
            try:
                return self.sync_from_web()
            except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
                logger.warning("Remote news calendar sync failed ({}); using local cache.", exc)

        return self.load_cache()

    def get_upcoming_events(
        self,
        now_utc: datetime | None = None,
        horizon_hours: int = 24,
        allow_remote_refresh: bool = False,
    ) -> list[NewsEvent]:
        ref = now_utc.astimezone(UTC) if now_utc else datetime.now(UTC)
        end = ref + timedelta(hours=horizon_hours)
        events = self.get_events(allow_remote_refresh=allow_remote_refresh)
        return [e for e in events if ref <= e.timestamp_utc <= end]

    def _merge_custom_events(self, base: list[NewsEvent]) -> list[NewsEvent]:
        merged = list(base)
        if self.custom_events_path and self.custom_events_path.exists():
            try:
                raw = json.loads(self.custom_events_path.read_text(encoding="utf-8"))
                items = raw.get("events", raw) if isinstance(raw, dict) else raw
                if isinstance(items, list):
                    merged.extend(parse_forexfactory_json(items, high_impact_only=False))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse custom news file {}: {}", self.custom_events_path, exc)

        # Deduplicate by (timestamp, currency, title)
        seen: set[tuple[datetime, str, str]] = set()
        unique: list[NewsEvent] = []
        for ev in sorted(merged, key=lambda e: e.timestamp_utc):
            key = (ev.timestamp_utc, ev.currency, ev.title)
            if key not in seen:
                seen.add(key)
                unique.append(ev)
        return unique
