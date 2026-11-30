"""Free public market data feeds for 100% Windows-free Signal-Only Telegram HP mode."""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

_TWELVEDATA_MAP: dict[str, str] = {
    "XAUUSD": "XAU/USD",
    "EURUSD": "EUR/USD",
    "GBPUSD": "GBP/USD",
    "USDJPY": "USD/JPY",
    "BTCUSD": "BTC/USD",
    "US30": "DJI",
    "NAS100": "NDX",
}

_BINANCE_INTERVAL = {"M1": "1m", "M5": "5m", "M15": "15m"}
_TWELVE_INTERVAL = {"M1": "1min", "M5": "5min", "M15": "15min"}


class FreeMarketFeedClient:
    """Fetches live M1/M5 OHLCV + Bid/Ask from Binance (BTCUSD, zero key) and TwelveData (FX/Gold/Indices)."""

    def __init__(self, twelvedata_api_key: str = "", timeout_seconds: float = 10.0) -> None:
        self.twelvedata_api_key = twelvedata_api_key.strip()
        self.timeout_seconds = timeout_seconds

    async def fetch_candles_and_quote(
        self,
        canonical_symbol: str,
        timeframe: str = "M5",
        limit: int = 220,
        fallback_spread_price: float = 0.0,
    ) -> tuple[pd.DataFrame, float, float]:
        """Return (ohlcv_df, bid, ask) for the requested symbol without MetaApi or Windows."""
        sym = canonical_symbol.upper()
        if sym == "BTCUSD":
            return await self._fetch_binance_btcusd(timeframe=timeframe, limit=limit)
        if not self.twelvedata_api_key:
            raise ValueError(
                f"TWELVEDATA_API_KEY is required in signal_only mode for {sym} "
                "(BTCUSD works without any API key via Binance)."
            )
        return await self._fetch_twelvedata(
            canonical_symbol=sym,
            timeframe=timeframe,
            limit=limit,
            fallback_spread_price=fallback_spread_price,
        )

    async def _fetch_binance_btcusd(
        self, timeframe: str, limit: int
    ) -> tuple[pd.DataFrame, float, float]:
        interval = _BINANCE_INTERVAL.get(timeframe.upper(), "5m")
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            klines_resp = await client.get(
                "https://api.binance.com/api/v3/klines",
                params={"symbol": "BTCUSDT", "interval": interval, "limit": limit + 1},
            )
            klines_resp.raise_for_status()
            klines = klines_resp.json()

            ticker_resp = await client.get(
                "https://api.binance.com/api/v3/ticker/bookTicker",
                params={"symbol": "BTCUSDT"},
            )
            ticker_resp.raise_for_status()
            ticker = ticker_resp.json()

        bid = float(ticker["bidPrice"])
        ask = float(ticker["askPrice"])
        spread = max(ask - bid, 0.0)
        # Drop the still-forming rightmost kline to avoid repainting
        closed_klines = klines[:-1] if len(klines) > 1 else klines
        df = self.parse_binance_klines(closed_klines, spread_price=spread)
        return df, bid, ask

    @staticmethod
    def parse_binance_klines(raw: list[list[Any]], spread_price: float = 0.0) -> pd.DataFrame:
        rows = []
        timestamps = []
        for k in raw:
            timestamps.append(pd.to_datetime(int(k[0]), unit="ms", utc=True))
            rows.append(
                {
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": max(float(k[5]), 1.0),
                    "spread": max(spread_price, 0.0),
                }
            )
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(timestamps))
        return df[~df.index.duplicated(keep="last")].sort_index()

    async def _fetch_twelvedata(
        self,
        canonical_symbol: str,
        timeframe: str,
        limit: int,
        fallback_spread_price: float,
    ) -> tuple[pd.DataFrame, float, float]:
        td_sym = _TWELVEDATA_MAP.get(canonical_symbol, canonical_symbol)
        interval = _TWELVE_INTERVAL.get(timeframe.upper(), "5min")
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.get(
                "https://api.twelvedata.com/time_series",
                params={
                    "symbol": td_sym,
                    "interval": interval,
                    "outputsize": limit,
                    "apikey": self.twelvedata_api_key,
                    "timezone": "UTC",
                    "order": "ASC",
                },
            )
            resp.raise_for_status()
            payload = resp.json()

        df = self.parse_twelvedata_response(payload, spread_price=fallback_spread_price)
        last_close = float(df["close"].iloc[-1])
        half_sp = 0.5 * max(fallback_spread_price, 0.0)
        return df, last_close - half_sp, last_close + half_sp

    @staticmethod
    def parse_twelvedata_response(payload: dict[str, Any], spread_price: float = 0.0) -> pd.DataFrame:
        if payload.get("status") == "error":
            raise ValueError(f"TwelveData error: {payload.get('message', 'unknown')}")
        values = payload.get("values") or []
        if not values:
            raise ValueError("TwelveData returned empty values.")

        rows = []
        timestamps = []
        for item in values:
            timestamps.append(pd.to_datetime(item["datetime"], utc=True))
            rows.append(
                {
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    "volume": max(float(item.get("volume", 1.0) or 1.0), 1.0),
                    "spread": max(spread_price, 0.0),
                }
            )
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(timestamps))
        return df[~df.index.duplicated(keep="last")].sort_index()
