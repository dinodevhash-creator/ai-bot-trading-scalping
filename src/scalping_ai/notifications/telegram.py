"""Real-time Telegram Bot alerts for scalping signals, trade closures, and risk circuit breakers."""

from __future__ import annotations

import httpx
from loguru import logger


class TelegramNotifier:
    """Sends formatted Telegram messages when configured; safely no-ops when disabled."""

    def __init__(
        self,
        bot_token: str = "",
        chat_id: str = "",
        timeout_seconds: float = 4.0,
    ) -> None:
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()
        self.timeout_seconds = timeout_seconds

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def send_message(self, text: str, parse_mode: str = "HTML") -> bool:
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
            return True
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("Telegram alert dispatch failed: {}", exc)
            return False

    def notify_signal(
        self,
        action: str,
        symbol: str,
        broker_profile: str,
        timeframe: str,
        confidence: float,
        regime: str,
        lot_size: float,
        sl_price: float,
        tp_price: float,
        latency_ms: float,
    ) -> bool:
        icon = "🟢" if action == "BUY" else "🔴"
        msg = (
            f"{icon} <b>SCALPING AI SIGNAL: {action} {symbol}</b> ({timeframe})\n"
            f"Broker: <code>{broker_profile}</code>\n"
            f"Confidence: <b>{confidence * 100:.1f}%</b> | Regime: <code>{regime}</code>\n"
            f"Lot: <b>{lot_size:.2f}</b> | SL: <code>{sl_price}</code> | TP: <code>{tp_price}</code>\n"
            f"Latency: {latency_ms:.1f} ms"
        )
        return self.send_message(msg)

    def notify_trade_closed(
        self,
        symbol: str,
        broker_profile: str,
        net_pnl: float,
        exit_reason: str,
        consecutive_losses: int,
    ) -> bool:
        icon = "✅" if net_pnl >= 0 else "❌"
        msg = (
            f"{icon} <b>TRADE CLOSED: {symbol}</b>\n"
            f"Broker: <code>{broker_profile}</code> | Exit: <code>{exit_reason}</code>\n"
            f"Net PnL: <b>{net_pnl:+.2f}</b> | Loss Streak: {consecutive_losses}"
        )
        return self.send_message(msg)

    def notify_risk_alert(self, broker_profile: str, symbol: str, reason: str) -> bool:
        msg = (
            f"⚠️ <b>RISK GUARD TRIGGERED</b>\n"
            f"Broker: <code>{broker_profile}</code> | Symbol: <b>{symbol}</b>\n"
            f"Reason: <code>{reason}</code>"
        )
        return self.send_message(msg)
