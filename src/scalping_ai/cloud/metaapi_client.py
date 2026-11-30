"""Async MetaApi Cloud REST client for 100% Windows-free Exness & Headway MT5 execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
import pandas as pd

from scalping_ai.risk.correlation import ActivePosition

_METAAPI_TF_MAP = {
    "M1": "1m",
    "M5": "5m",
    "M15": "15m",
    "H1": "1h",
}


@dataclass(frozen=True)
class AccountSnapshot:
    equity: float
    balance: float
    currency: str
    open_positions: list[ActivePosition]


@dataclass(frozen=True)
class OrderExecutionResult:
    success: bool
    order_id: str
    message: str
    dry_run: bool = False


class MetaApiCloudClient:
    """Connects directly to Exness/Headway MT5 via MetaApi.cloud REST APIs (no Windows needed)."""

    def __init__(
        self,
        token: str,
        account_id: str,
        region: str = "new-york",
        timeout_seconds: float = 12.0,
    ) -> None:
        self.token = token.strip()
        self.account_id = account_id.strip()
        self.region = region.strip() or "new-york"
        self.timeout_seconds = timeout_seconds

        self.trading_base = f"https://mt-client-api-v1.{self.region}.agiliumtrade.ai"
        self.market_base = f"https://mt-market-data-client-api-v1.{self.region}.agiliumtrade.ai"

    @property
    def configured(self) -> bool:
        return bool(self.token and self.account_id)

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "auth-token": self.token,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    async def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch live equity, balance, currency, and open MT5 positions."""
        async with httpx.AsyncClient(timeout=self.timeout_seconds, headers=self._headers) as client:
            acc_resp = await client.get(
                f"{self.trading_base}/users/current/accounts/{self.account_id}/account-information"
            )
            acc_resp.raise_for_status()
            acc = acc_resp.json()

            pos_resp = await client.get(
                f"{self.trading_base}/users/current/accounts/{self.account_id}/positions"
            )
            pos_resp.raise_for_status()
            raw_positions = pos_resp.json()

        open_positions: list[ActivePosition] = []
        for pos in raw_positions if isinstance(raw_positions, list) else []:
            sym = str(pos.get("symbol", "")).strip()
            ptype = str(pos.get("type", "")).upper()
            if not sym:
                continue
            direction = 1 if "BUY" in ptype else -1
            open_positions.append(ActivePosition(symbol=sym, direction=direction))

        return AccountSnapshot(
            equity=float(acc.get("equity", acc.get("balance", 0.0))),
            balance=float(acc.get("balance", 0.0)),
            currency=str(acc.get("currency", "USD")),
            open_positions=open_positions,
        )

    async def get_current_price(self, broker_symbol: str) -> tuple[float, float]:
        """Return live (bid, ask) directly from the connected Exness/Headway MT5 account."""
        url = (
            f"{self.trading_base}/users/current/accounts/{self.account_id}"
            f"/symbols/{broker_symbol}/current-price"
        )
        async with httpx.AsyncClient(timeout=self.timeout_seconds, headers=self._headers) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
        return float(data["bid"]), float(data["ask"])

    async def get_candles(
        self,
        broker_symbol: str,
        timeframe: str = "M5",
        limit: int = 220,
        point: float = 0.01,
    ) -> pd.DataFrame:
        """Fetch recent closed OHLCV+Spread bars from MetaApi historical market data endpoint."""
        tf_slug = _METAAPI_TF_MAP.get(timeframe.upper(), "5m")
        url = (
            f"{self.market_base}/users/current/accounts/{self.account_id}"
            f"/historical-market-data/symbols/{broker_symbol}/timeframes/{tf_slug}/candles"
        )
        async with httpx.AsyncClient(timeout=self.timeout_seconds, headers=self._headers) as client:
            resp = await client.get(url, params={"limit": limit})
            resp.raise_for_status()
            raw = resp.json()

        return self.parse_metaapi_candles(raw, point=point)

    @staticmethod
    def parse_metaapi_candles(raw: list[dict[str, Any]], point: float = 0.01) -> pd.DataFrame:
        """Convert MetaApi candle JSON array into normalized UTC OHLCV+Spread DataFrame."""
        if not raw:
            raise ValueError("MetaApi returned an empty candles array.")

        rows = []
        timestamps = []
        for item in raw:
            ts = pd.to_datetime(item["time"], utc=True)
            timestamps.append(ts)
            sp_pts = float(item.get("spread", 0.0) or 0.0)
            rows.append(
                {
                    "open": float(item["open"]),
                    "high": float(item["high"]),
                    "low": float(item["low"]),
                    "close": float(item["close"]),
                    "volume": max(float(item.get("tickVolume", item.get("volume", 1.0)) or 1.0), 1.0),
                    "spread": max(sp_pts * point, 0.0),
                }
            )
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(timestamps))
        return df[~df.index.duplicated(keep="last")].sort_index()

    async def place_market_order(
        self,
        broker_symbol: str,
        action: str,
        volume: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "ScalpAI_Cloud",
        dry_run: bool = True,
    ) -> OrderExecutionResult:
        """Execute a market BUY/SELL order with SL/TP on Exness/Headway MT5 via MetaApi."""
        action_u = action.upper()
        if action_u not in {"BUY", "SELL"}:
            return OrderExecutionResult(False, "", f"Invalid action '{action}'", dry_run=dry_run)

        if dry_run:
            return OrderExecutionResult(
                success=True,
                order_id="DRY_RUN",
                message=f"DRY_RUN simulated {action_u} {volume:.2f} {broker_symbol} SL={stop_loss} TP={take_profit}",
                dry_run=True,
            )

        action_type = "ORDER_TYPE_BUY" if action_u == "BUY" else "ORDER_TYPE_SELL"
        payload = {
            "actionType": action_type,
            "symbol": broker_symbol,
            "volume": round(volume, 2),
            "stopLoss": stop_loss,
            "takeProfit": take_profit,
            "comment": comment[:31],
        }
        url = f"{self.trading_base}/users/current/accounts/{self.account_id}/trade"
        async with httpx.AsyncClient(timeout=self.timeout_seconds, headers=self._headers) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        string_code = str(data.get("stringCode", "UNKNOWN"))
        order_id = str(data.get("orderId") or data.get("positionId") or "")
        ok = string_code in {"TRADE_RETCODE_DONE", "TRADE_RETCODE_PLACED"} or bool(order_id)
        return OrderExecutionResult(
            success=ok,
            order_id=order_id,
            message=f"{string_code}: {data.get('message', '')}".strip(": "),
            dry_run=False,
        )
