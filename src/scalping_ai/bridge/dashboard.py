"""Self-contained Mobile-First Web Dashboard HTML for controlling Scalping AI from a smartphone browser."""

MOBILE_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <meta name="theme-color" content="#0b1120" />
  <title>Scalping AI — Mobile Control</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #111827;
      --card-2: #1e293b;
      --border: #1f2937;
      --text: #f8fafc;
      --muted: #94a3b8;
      --green: #10b981;
      --red: #ef4444;
      --amber: #f59e0b;
      --blue: #38bdf8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 14px;
      max-width: 560px;
      margin: 0 auto;
      line-height: 1.45;
    }
    .header {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 14px;
    }
    .title { font-size: 1.1rem; font-weight: 700; letter-spacing: -0.01em; }
    .subtitle { font-size: 0.78rem; color: var(--muted); }
    .badge {
      padding: 6px 12px; border-radius: 999px; font-weight: 700;
      font-size: 0.78rem; letter-spacing: 0.04em;
    }
    .badge-active { background: rgba(16,185,129,0.16); color: var(--green); border: 1px solid rgba(16,185,129,0.4); }
    .badge-paused { background: rgba(245,158,11,0.16); color: var(--amber); border: 1px solid rgba(245,158,11,0.4); }

    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 14px; margin-bottom: 12px;
    }
    .card-title {
      font-size: 0.82rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.05em; color: var(--muted); margin-bottom: 10px;
      display: flex; justify-content: space-between; align-items: center;
    }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .kpi {
      background: var(--card-2); border-radius: 10px; padding: 11px;
    }
    .kpi-label { font-size: 0.72rem; color: var(--muted); }
    .kpi-val { font-size: 1.25rem; font-weight: 700; margin-top: 2px; }
    .pos { color: var(--green); }
    .neg { color: var(--red); }

    .btn {
      width: 100%; border: none; border-radius: 11px; padding: 13px 16px;
      font-size: 0.92rem; font-weight: 700; cursor: pointer;
      transition: opacity 0.15s, transform 0.1s;
    }
    .btn:active { transform: scale(0.98); }
    .btn-pause { background: var(--amber); color: #0b1120; }
    .btn-resume { background: var(--green); color: #0b1120; }
    .btn-secondary {
      background: var(--card-2); color: var(--text); border: 1px solid #334155;
      padding: 9px 12px; font-size: 0.8rem; width: auto;
    }
    .risk-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 8px; }
    .risk-btn {
      background: var(--card-2); color: var(--text); border: 1px solid #334155;
      border-radius: 9px; padding: 10px 4px; font-weight: 700; font-size: 0.82rem; cursor: pointer;
    }
    .risk-btn.active { border-color: var(--blue); background: rgba(56,189,248,0.18); color: var(--blue); }

    .list-item {
      padding: 9px 0; border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center; gap: 8px;
      font-size: 0.83rem;
    }
    .list-item:last-child { border-bottom: none; }
    .pill {
      padding: 2px 7px; border-radius: 6px; font-size: 0.72rem; font-weight: 700;
    }
    .pill-buy { background: rgba(16,185,129,0.2); color: var(--green); }
    .pill-sell { background: rgba(239,68,68,0.2); color: var(--red); }
    .pill-hold { background: rgba(148,163,184,0.16); color: var(--muted); }

    input {
      width: 100%; background: var(--card-2); border: 1px solid #334155;
      color: var(--text); border-radius: 10px; padding: 12px; font-size: 0.92rem;
      margin-bottom: 10px;
    }
    .hidden { display: none; }
    .toast {
      position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%);
      background: #1e293b; border: 1px solid #475569; color: #f8fafc;
      padding: 10px 16px; border-radius: 999px; font-size: 0.82rem; font-weight: 600;
      box-shadow: 0 8px 24px rgba(0,0,0,0.5); z-index: 99;
    }
  </style>
</head>
<body>
  <div id="loginView" class="card">
    <div class="title" style="margin-bottom:4px;">Scalping AI — Mobile Control</div>
    <div class="subtitle" style="margin-bottom:14px;">Exness &amp; Headway MT5 Bridge</div>
    <input id="tokenInput" type="password" placeholder="Masukkan SCALPING_BRIDGE_TOKEN" autocomplete="off" />
    <button class="btn btn-resume" onclick="login()">Masuk ke Dashboard</button>
    <div id="loginErr" style="color:var(--red);font-size:0.8rem;margin-top:8px;"></div>
  </div>

  <div id="appView" class="hidden">
    <div class="header">
      <div>
        <div class="title">Scalping AI Control</div>
        <div class="subtitle" id="brokerLine">Exness &amp; Headway</div>
      </div>
      <span id="statusBadge" class="badge badge-active">ACTIVE</span>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Kontrol Cepat</span>
        <button class="btn btn-secondary" onclick="refreshAll()">Refresh</button>
      </div>
      <button id="toggleBtn" class="btn btn-pause" onclick="togglePause()">Jeda Trading (Pause)</button>
      <div style="margin-top:12px;">
        <div class="subtitle">Risk per Trade (<span id="riskVal">0.50%</span>)</div>
        <div class="risk-row">
          <button class="risk-btn" data-risk="0.25" onclick="setRisk(0.25)">0.25%</button>
          <button class="risk-btn" data-risk="0.5" onclick="setRisk(0.5)">0.50%</button>
          <button class="risk-btn" data-risk="0.75" onclick="setRisk(0.75)">0.75%</button>
          <button class="risk-btn" data-risk="1.0" onclick="setRisk(1.0)">1.00%</button>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Performa Live Journal</span></div>
      <div class="grid-2">
        <div class="kpi"><div class="kpi-label">Live Net PnL</div><div class="kpi-val" id="kpiPnl">0.00</div></div>
        <div class="kpi"><div class="kpi-label">Win Rate</div><div class="kpi-val" id="kpiWr">0.0%</div></div>
        <div class="kpi"><div class="kpi-label">Profit Factor</div><div class="kpi-val" id="kpiPf">0.00</div></div>
        <div class="kpi"><div class="kpi-label">Avg Latency</div><div class="kpi-val" id="kpiLat">0 ms</div></div>
      </div>
      <div class="subtitle" id="kpiSub" style="margin-top:8px;"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Berita High-Impact (HMR 24 Jam)</span>
        <button class="btn btn-secondary" onclick="syncNews()">Sync Berita</button>
      </div>
      <div id="newsList"><div class="subtitle">Memuat...</div></div>
    </div>

    <div class="card">
      <div class="card-title"><span>Sinyal AI Terbaru</span></div>
      <div id="signalsList"><div class="subtitle">Belum ada sinyal.</div></div>
    </div>

    <div class="card">
      <div class="card-title"><span>Trade Selesai Terbaru</span></div>
      <div id="tradesList"><div class="subtitle">Belum ada trade selesai.</div></div>
    </div>

    <button class="btn btn-secondary" style="width:100%;margin-bottom:24px;" onclick="logout()">Keluar (Lock)</button>
  </div>

  <div id="toast" class="toast hidden"></div>

  <script>
    let isPaused = false;
    let pollTimer = null;

    function getToken() { return sessionStorage.getItem("scalping_token") || ""; }
    function toast(msg) {
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.classList.remove("hidden");
      setTimeout(() => el.classList.add("hidden"), 2400);
    }

    async function api(path, method = "GET", body = null) {
      const opts = {
        method,
        headers: { "Authorization": "Bearer " + getToken(), "Content-Type": "application/json" }
      };
      if (body !== null) opts.body = JSON.stringify(body);
      const res = await fetch(path, opts);
      if (res.status === 401) { logout(); throw new Error("Token tidak valid"); }
      if (!res.ok) { const t = await res.text(); throw new Error(t || "Request gagal"); }
      return res.json();
    }

    async function login() {
      const tok = document.getElementById("tokenInput").value.trim();
      if (!tok) return;
      sessionStorage.setItem("scalping_token", tok);
      document.getElementById("loginErr").textContent = "";
      try {
        await refreshAll();
        document.getElementById("loginView").classList.add("hidden");
        document.getElementById("appView").classList.remove("hidden");
        if (pollTimer) clearInterval(pollTimer);
        pollTimer = setInterval(refreshAll, 10000);
      } catch (e) {
        document.getElementById("loginErr").textContent = "Login gagal: " + e.message;
      }
    }

    function logout() {
      sessionStorage.removeItem("scalping_token");
      if (pollTimer) clearInterval(pollTimer);
      document.getElementById("appView").classList.add("hidden");
      document.getElementById("loginView").classList.remove("hidden");
    }

    async function refreshAll() {
      const data = await api("/api/dashboard/state");
      isPaused = !!data.status.paused;

      document.getElementById("brokerLine").textContent =
        "Profile: " + data.status.default_broker_profile + " • Models: " + data.status.available_models.length;

      const badge = document.getElementById("statusBadge");
      const btn = document.getElementById("toggleBtn");
      if (isPaused) {
        badge.textContent = "PAUSED"; badge.className = "badge badge-paused";
        btn.textContent = "Aktifkan Trading (Resume)"; btn.className = "btn btn-resume";
      } else {
        badge.textContent = "ACTIVE"; badge.className = "badge badge-active";
        btn.textContent = "Jeda Trading (Pause)"; btn.className = "btn btn-pause";
      }

      const curRisk = Number(data.status.risk_per_trade_pct);
      document.getElementById("riskVal").textContent = curRisk.toFixed(2) + "%";
      document.querySelectorAll(".risk-btn").forEach(b => {
        b.classList.toggle("active", Math.abs(Number(b.dataset.risk) - curRisk) < 0.01);
      });

      const s = data.stats;
      const pnlEl = document.getElementById("kpiPnl");
      pnlEl.textContent = (s.net_pnl >= 0 ? "+" : "") + Number(s.net_pnl).toFixed(2);
      pnlEl.className = "kpi-val " + (s.net_pnl >= 0 ? "pos" : "neg");
      document.getElementById("kpiWr").textContent = Number(s.win_rate_pct).toFixed(1) + "%";
      document.getElementById("kpiPf").textContent = Number(s.profit_factor).toFixed(2);
      document.getElementById("kpiLat").textContent = Number(s.avg_latency_ms).toFixed(1) + " ms";
      document.getElementById("kpiSub").textContent =
        `Sinyal: ${s.total_signals_evaluated} (Approved: ${s.approved_entries}, Blocked: ${s.blocked_signals}) • Closed: ${s.total_closed_trades} (${s.wins}W/${s.losses}L)`;

      const newsEl = document.getElementById("newsList");
      if (!data.upcoming_news.length) {
        newsEl.innerHTML = '<div class="subtitle">Tidak ada berita High-Impact dalam 24 jam.</div>';
      } else {
        newsEl.innerHTML = data.upcoming_news.slice(0, 6).map(e =>
          `<div class="list-item"><div><b>[${e.currency}]</b> ${e.title}</div><div class="subtitle">${e.timestamp_utc.slice(5,16).replace("T"," ")}Z</div></div>`
        ).join("");
      }

      const sigEl = document.getElementById("signalsList");
      if (!data.recent_signals.length) {
        sigEl.innerHTML = '<div class="subtitle">Belum ada sinyal terekam.</div>';
      } else {
        sigEl.innerHTML = data.recent_signals.map(r => {
          const cls = r.action === "BUY" ? "pill-buy" : (r.action === "SELL" ? "pill-sell" : "pill-hold");
          return `<div class="list-item">
            <div><span class="pill ${cls}">${r.action}</span> <b>${r.canonical_symbol}</b> <span class="subtitle">${r.timeframe} • ${(r.confidence*100).toFixed(0)}%</span>
            <div class="subtitle">${r.reason} • ${r.regime}</div></div>
            <div class="subtitle">${String(r.timestamp_utc).slice(11,19)}Z</div>
          </div>`;
        }).join("");
      }

      const trEl = document.getElementById("tradesList");
      if (!data.recent_trades.length) {
        trEl.innerHTML = '<div class="subtitle">Belum ada trade selesai.</div>';
      } else {
        trEl.innerHTML = data.recent_trades.map(t => {
          const c = t.net_pnl >= 0 ? "pos" : "neg";
          return `<div class="list-item">
            <div><b>${t.canonical_symbol}</b> <span class="subtitle">(${t.broker_profile}) • ${t.exit_reason}</span></div>
            <div class="${c}" style="font-weight:700;">${t.net_pnl >= 0 ? "+" : ""}${Number(t.net_pnl).toFixed(2)}</div>
          </div>`;
        }).join("");
      }
    }

    async function togglePause() {
      const endpoint = isPaused ? "/api/control/resume" : "/api/control/pause";
      await api(endpoint, "POST");
      toast(isPaused ? "Trading diaktifkan kembali!" : "Trading dijeda (PAUSED)");
      await refreshAll();
    }

    async function setRisk(pct) {
      await api("/api/control/risk", "POST", { risk_per_trade_pct: pct });
      toast("Risk per trade diubah ke " + pct.toFixed(2) + "%");
      await refreshAll();
    }

    async function syncNews() {
      try {
        const res = await api("/api/news/sync", "POST");
        toast("Berita disinkronkan: " + res.synced_events + " events");
        await refreshAll();
      } catch (e) {
        toast("Gagal sync berita: " + e.message);
      }
    }

    if (getToken()) {
      document.getElementById("tokenInput").value = getToken();
      login();
    }
  </script>
</body>
</html>
"""
