"""Interactive Telegram Bot command controller for managing Scalping AI from a mobile phone."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import httpx
from loguru import logger

if TYPE_CHECKING:
    from scalping_ai.bridge.server import BridgeState


class TelegramCommandController:
    """Long-polling Telegram command handler restricted strictly to the authorized TELEGRAM_CHAT_ID."""

    def __init__(self, state: BridgeState, poll_timeout: int = 20) -> None:
        self.state = state
        self.bot_token = state.notifier.bot_token
        self.allowed_chat_id = state.notifier.chat_id
        self.poll_timeout = poll_timeout
        self._offset = 0
        self._stop_event = asyncio.Event()

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.allowed_chat_id)

    def handle_command(self, text: str, chat_id: str) -> str | None:
        """Process a single Telegram text command synchronously and return HTML reply text."""
        if str(chat_id).strip() != self.allowed_chat_id:
            logger.warning("Ignored unauthorized Telegram command from chat_id={}", chat_id)
            return None

        cleaned = text.strip()
        if not cleaned.startswith("/"):
            return None

        parts = cleaned.split()
        cmd = parts[0].split("@")[0].lower()
        args = parts[1:]

        if cmd in {"/start", "/help"}:
            return (
                "🤖 <b>Scalping AI Mobile Controller (Exness & Headway)</b>\n\n"
                "/status — Status bot, broker aktif & model\n"
                "/pause — Jeda entry baru seketika (darurat)\n"
                "/resume — Aktifkan kembali entry baru\n"
                "/stats — Statistik Win Rate, PF & Net PnL live\n"
                "/signals — 5 sinyal terakhir yang dievaluasi\n"
                "/news — Jadwal berita High-Impact (HMR 24 jam)\n"
                "/risk [0.1-2.0] — Lihat / ubah % risiko per trade"
            )

        if cmd == "/status":
            snap = self.state.get_status_snapshot()
            badge = "⏸️ PAUSED" if snap["paused"] else "🟢 ACTIVE"
            models_str = ", ".join(snap["available_models"]) or "(belum ada model)"
            return (
                f"<b>Status Bot:</b> {badge}\n"
                f"<b>Broker Default:</b> <code>{snap['default_broker_profile']}</code>\n"
                f"<b>Risk / Trade:</b> <b>{snap['risk_per_trade_pct']:.2f}%</b>\n"
                f"<b>Cached News HMR:</b> {snap['cached_high_impact_news']} events\n"
                f"<b>Models:</b> <code>{models_str}</code>"
            )

        if cmd == "/pause":
            self.state.set_paused(True, source="telegram")
            return (
                "⏸️ <b>Trading DIJEDA (PAUSED)</b>\n"
                "Semua sinyal entry baru dari MT5 akan dibalas <code>HOLD</code>.\n"
                "Posisi yang sudah terbuka tetap dikelola SL/TP & Trailing Stop di MT5.\n"
                "Ketik /resume untuk mengaktifkan kembali."
            )

        if cmd == "/resume":
            self.state.set_paused(False, source="telegram")
            return "🟢 <b>Trading DIAKTIFKAN KEMBALI (ACTIVE)</b>\nBot siap memproses sinyal scalping baru."

        if cmd == "/stats":
            s = self.state.journal.get_performance_summary()
            return (
                "📊 <b>Performa Live Trading Journal</b>\n"
                f"Sinyal Dievaluasi: <b>{s.total_signals_evaluated}</b> (Approved: {s.approved_entries})\n"
                f"Diblokir Risk/HMR: <b>{s.blocked_signals}</b>\n"
                f"Trade Selesai: <b>{s.total_closed_trades}</b> ({s.wins}W / {s.losses}L)\n"
                f"Win Rate: <b>{s.win_rate_pct:.1f}%</b> | PF: <b>{s.profit_factor:.2f}</b>\n"
                f"Net PnL: <b>{s.net_pnl:+.2f}</b>\n"
                f"Avg Latency: <code>{s.avg_latency_ms:.1f} ms</code>"
            )

        if cmd == "/signals":
            rows = self.state.journal.get_recent_signals(limit=5)
            if not rows:
                return "📭 Belum ada sinyal yang tercatat di journal."
            lines = ["📡 <b>5 Sinyal Terakhir</b>"]
            for r in rows:
                ts_short = str(r["timestamp_utc"])[11:19]
                lines.append(
                    f"• <code>{ts_short}Z</code> <b>{r['canonical_symbol']}</b> "
                    f"<b>{r['action']}</b> ({r['confidence'] * 100:.0f}%) "
                    f"| <code>{r['reason']}</code>"
                )
            return "\n".join(lines)

        if cmd == "/news":
            events = self.state.calendar.get_upcoming_events(horizon_hours=24)
            if not events:
                return "🗓️ Tidak ada berita High-Impact dalam 24 jam ke depan (atau belum sync)."
            lines = [f"🗓️ <b>Berita High-Impact 24 Jam ({len(events)})</b>"]
            for ev in events[:8]:
                lines.append(
                    f"• <code>{ev.timestamp_utc.strftime('%d/%m %H:%M UTC')}</code> "
                    f"<b>[{ev.currency}]</b> {ev.title}"
                )
            return "\n".join(lines)

        if cmd == "/risk":
            if not args:
                cur = self.state.strategy_cfg.risk.risk_per_trade_pct
                return (
                    f"⚖️ <b>Risk per Trade saat ini:</b> <b>{cur:.2f}%</b>\n"
                    "Untuk mengubah ketik: <code>/risk 0.5</code> (batas aman: 0.10% – 2.00%)."
                )
            try:
                new_pct = float(args[0])
            except ValueError:
                return "❌ Format salah. Contoh: <code>/risk 0.5</code>"
            if not (0.10 <= new_pct <= 2.00):
                return "❌ Ditolak demi keamanan: risk per trade harus antara <b>0.10%</b> dan <b>2.00%</b>."
            self.state.set_risk_per_trade_pct(new_pct)
            return f"✅ Risk per trade diperbarui menjadi <b>{new_pct:.2f}%</b> untuk semua entry berikutnya."

        return "❓ Perintah tidak dikenal. Ketik /help untuk melihat daftar perintah."

    async def _send_reply(self, client: httpx.AsyncClient, chat_id: str, html_text: str) -> None:
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        await client.post(
            url,
            json={
                "chat_id": chat_id,
                "text": html_text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
        )

    async def run_forever(self) -> None:
        """Background polling loop started by FastAPI lifespan when Telegram credentials exist."""
        if not self.enabled:
            return
        logger.info("Telegram mobile command controller started (authorized chat_id={})", self.allowed_chat_id)
        url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"

        async with httpx.AsyncClient(timeout=self.poll_timeout + 10.0) as client:
            while not self._stop_event.is_set():
                try:
                    resp = await client.get(
                        url,
                        params={
                            "offset": self._offset,
                            "timeout": self.poll_timeout,
                            "allowed_updates": '["message"]',
                        },
                    )
                    resp.raise_for_status()
                    data: dict[str, Any] = resp.json()
                    for upd in data.get("result", []):
                        self._offset = max(self._offset, int(upd.get("update_id", 0)) + 1)
                        msg = upd.get("message") or {}
                        text = msg.get("text")
                        chat_id = str((msg.get("chat") or {}).get("id", ""))
                        if not text or not chat_id:
                            continue
                        reply = self.handle_command(text, chat_id)
                        if reply:
                            await self._send_reply(client, chat_id, reply)
                except asyncio.CancelledError:
                    break
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    logger.warning("Telegram polling error (retrying in 5s): {}", exc)
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=5.0)
                    except TimeoutError:
                        continue

    def stop(self) -> None:
        self._stop_event.set()
