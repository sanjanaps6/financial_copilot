"""
client_app.py  ·  Thin Streamlit client for the FastAPI backend.
================================================================
No business logic lives here — every action is an HTTP call to the API, which
owns parsing, ML, persistence, and RAG. Charts are rebuilt client-side from the
/transactions feed using the shared presentation helpers in modules/.

Run the API first:   uvicorn backend.app.main:app --reload
Then this client:    streamlit run frontend/client_app.py
"""

import os
import sys
import pathlib

import pandas as pd
import requests
import streamlit as st

# make the shared core importable regardless of CWD
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from modules.data_processor import process_data          # noqa: E402
from modules import visualizations as viz                 # noqa: E402
import plotly.graph_objects as go                          # noqa: E402

API = os.environ.get("API_BASE", "http://localhost:8000")
ACCENT = "#34d399"

st.set_page_config(page_title="Financial Copilot", page_icon="📊", layout="wide")

# ── custom logo (clean fintech mark, not an emoji) ───────────────────────────
LOGO = """
<svg width="{s}" height="{s}" viewBox="0 0 46 46" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="1" y="1" width="44" height="44" rx="12" fill="url(#lg)"/>
  <rect x="11" y="25" width="5.4" height="9"  rx="2.2" fill="#04130d" opacity="0.9"/>
  <rect x="20.3" y="18" width="5.4" height="16" rx="2.2" fill="#04130d" opacity="0.9"/>
  <rect x="29.6" y="12" width="5.4" height="22" rx="2.2" fill="#04130d" opacity="0.9"/>
  <defs><linearGradient id="lg" x1="0" y1="0" x2="46" y2="46" gradientUnits="userSpaceOnUse">
    <stop stop-color="#34d399"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs>
</svg>
"""

CSS = """
<style>
  #MainMenu, footer, header {visibility:hidden;}
  .stApp {background: radial-gradient(1200px 700px at 50% -12%, #10241f 0%, #0b0f14 55%);}
  .block-container {padding-top: 2.4rem; max-width: 1250px;}
  section[data-testid="stSidebar"] {background:#0d1117; border-right:1px solid rgba(255,255,255,0.06);}

  h1,h2,h3 {letter-spacing:-0.02em;}
  .brand {display:flex; align-items:center; gap:.7rem; margin-bottom:.2rem;}
  .brand-title {font-size:1.9rem; font-weight:800;
    background:linear-gradient(90deg,#34d399,#22d3ee); -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;}
  .brand-sub {color:#9aa4b2; font-size:.9rem; margin:-.2rem 0 1.2rem;}

  /* cards / bordered containers */
  div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(22,27,34,0.7); border:1px solid rgba(255,255,255,0.07) !important;
    border-radius:16px !important; padding:1.2rem 1.3rem !important;}

  /* KPI cards */
  .kpi-row {display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:.4rem 0 1rem;}
  .kpi {background:rgba(22,27,34,0.7); border:1px solid rgba(255,255,255,0.07);
        border-radius:16px; padding:1rem 1.1rem;}
  .kpi .l {color:#9aa4b2; font-size:.78rem; text-transform:uppercase; letter-spacing:.04em;}
  .kpi .v {font-size:1.7rem; font-weight:800; margin-top:.2rem;}
  .kpi .v.accent {background:linear-gradient(90deg,#34d399,#22d3ee);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
  .chip {display:inline-block; background:rgba(52,211,153,0.12); color:#34d399;
    border:1px solid rgba(52,211,153,0.25); border-radius:999px; padding:.15rem .6rem;
    font-size:.8rem; margin-right:.4rem;}

  /* inputs + buttons */
  div[data-baseweb="input"] > div, .stTextArea textarea {
    border-radius:10px !important; border:1px solid rgba(255,255,255,0.12) !important;
    background:#0e131a !important;}
  div[data-baseweb="input"] > div:focus-within, .stTextArea textarea:focus {
    border-color:#34d399 !important; box-shadow:0 0 0 2px rgba(52,211,153,0.18) !important;}
  .stButton > button {border:0; border-radius:10px; font-weight:700; color:#04110c;
    background:linear-gradient(90deg,#34d399,#22d3ee);}
  .stButton > button:hover {filter:brightness(1.08);}
  .stButton > button[kind="secondary"] {background:#1a2029; color:#e6edf3;
    border:1px solid rgba(255,255,255,0.12);}
  .stTabs [data-baseweb="tab-list"] {gap:1.6rem;}
  .stTabs [aria-selected="true"] {color:#34d399 !important;}
  .stTabs [data-baseweb="tab-highlight"] {background:#34d399 !important;}
  .anom-row {display:flex; justify-content:space-between; align-items:center;
    padding:.55rem .8rem; border:1px solid rgba(255,255,255,0.06); border-radius:10px;
    background:rgba(255,255,255,0.02); margin-bottom:.5rem;}

  /* sidebar: minimal header + chat thread */
  .sb-head {display:flex; align-items:center; gap:.6rem; padding:.2rem 0 .1rem;}
  .sb-head .nm {font-weight:700; font-size:1rem; letter-spacing:-0.01em;}
  .sb-user {color:#7d8794; font-size:.78rem; margin:.1rem 0 .2rem 2.4rem;}
  section[data-testid="stSidebar"] .stButton > button {font-size:.82rem; padding:.35rem 0;}
  .sb-label {color:#7d8794; font-size:.72rem; text-transform:uppercase;
    letter-spacing:.08em; margin:.2rem 0 .5rem;}
  .msg {padding:.6rem .75rem; border-radius:12px; margin-bottom:.5rem; font-size:.87rem;
    line-height:1.45; max-width:92%;}
  .msg.u {background:rgba(52,211,153,0.12); border:1px solid rgba(52,211,153,0.2);
    margin-left:auto; color:#d7f5ea; border-bottom-right-radius:4px;}
  .msg.a {background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.07);
    color:#c7d0db; border-bottom-left-radius:4px;}
  .msg .who {font-size:.66rem; text-transform:uppercase; letter-spacing:.06em;
    color:#7d8794; margin-bottom:.2rem;}
  .thread-empty {color:#5c6570; font-size:.82rem; text-align:center; padding:1.2rem .5rem;
    border:1px dashed rgba(255,255,255,0.09); border-radius:12px;}
</style>
"""


def _auth_headers():
    tok = st.session_state.get("token")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _api(method, path, **kw):
    return requests.request(method, f"{API}{path}", headers=_auth_headers(), timeout=120, **kw)


st.markdown(CSS, unsafe_allow_html=True)

# ── Auth gate ────────────────────────────────────────────────────────────────
if "token" not in st.session_state:
    st.session_state.token = None

if not st.session_state.token:
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        with st.container(border=True):
            st.markdown(f'<div style="text-align:center">{LOGO.format(s=54)}</div>',
                        unsafe_allow_html=True)
            st.markdown('<div class="brand-title" style="text-align:center">Financial Copilot</div>',
                        unsafe_allow_html=True)
            st.markdown('<div class="brand-sub" style="text-align:center">'
                        'Private, local AI analysis of your finances</div>', unsafe_allow_html=True)
            tab_login, tab_register = st.tabs(["Log in", "Register"])
            for tab, is_register in [(tab_login, False), (tab_register, True)]:
                with tab:
                    u = st.text_input("Username", key=f"u_{is_register}", placeholder="your username")
                    p = st.text_input("Password", type="password", key=f"p_{is_register}",
                                      placeholder="••••••••")
                    if st.button("Create account" if is_register else "Log in",
                                 key=f"btn_{is_register}", use_container_width=True):
                        try:
                            if is_register:
                                r = _api("POST", "/auth/register", json={"username": u, "password": p})
                                if r.status_code != 201:
                                    st.error(r.json().get("detail", "Registration failed")); st.stop()
                            r = _api("POST", "/auth/login", data={"username": u, "password": p})
                            if r.status_code == 200:
                                st.session_state.token = r.json()["access_token"]; st.rerun()
                            else:
                                st.error("Invalid credentials")
                        except requests.RequestException:
                            st.error(f"Cannot reach the API at {API}. Is it running?")
    st.stop()

# ── Authenticated ────────────────────────────────────────────────────────────
me = _api("GET", "/auth/me")
if me.status_code != 200:
    st.session_state.token = None; st.rerun()
username = me.json()["username"]

with st.sidebar:
    st.markdown(
        f'<div class="sb-head">{LOGO.format(s=30)}<span class="nm">Financial Copilot</span></div>'
        f'<div class="sb-user">Signed in as {username}</div>',
        unsafe_allow_html=True,
    )
    if st.button("Log out", use_container_width=True, type="secondary"):
        st.session_state.token = None
        st.rerun()

    st.divider()

    # ── Scope by year: pick one, several, or all ─────────────────────────
    st.markdown('<div class="sb-label">Years</div>', unsafe_allow_html=True)
    years_all = _api("GET", "/years").json() or []
    sel_years = st.multiselect("Years", years_all, default=years_all,
                               label_visibility="collapsed")

    def _params():
        # only send a filter when it's a real subset
        return {"years": sel_years} if sel_years and len(sel_years) < len(years_all) else {}

    st.divider()
    st.markdown('<div class="sb-label">Assistant</div>', unsafe_allow_html=True)
    agent_mode = st.toggle("🤖 Agent mode", value=True,
                           help="The assistant calls tools (metrics, anomalies, "
                                "compare, forecast) to reason in steps. Turn off "
                                "for simple retrieval-based answers.")

    # conversation thread — persisted server-side per user (survives refresh)
    _hist_resp = _api("GET", "/messages")
    history = _hist_resp.json() if _hist_resp.status_code == 200 else []
    if _hist_resp.status_code != 200:
        st.caption("⚠️ Couldn't load chat history — the server may need a restart.")
    MODE_BADGE = {
        "tool_call": ('<span style="color:#34d399;font-size:.68rem;'
                     'font-weight:700;">🤖 AGENT · used tools</span>'),
        "direct":   ('<span style="color:#60a5fa;font-size:.68rem;'
                     'font-weight:700;">🤖 AGENT · direct</span>'),
        "fallback": ('<span style="color:#fbbf24;font-size:.68rem;'
                     'font-weight:700;">↩️ FALLBACK · retrieval</span>'),
        "rag":      ('<span style="color:#a78bfa;font-size:.68rem;'
                     'font-weight:700;">🔎 RETRIEVAL</span>'),
    }
    if history:
        thread = []
        for msg in history:
            role = "u" if msg["role"] == "user" else "a"
            who = "You" if role == "u" else "Copilot"
            badge = ""
            if role == "a" and msg.get("mode"):
                badge_html = MODE_BADGE.get(msg["mode"], "")
                tools = msg.get("tools_used")
                if tools:
                    badge_html += (f'<span style="color:#7d8794;font-size:.68rem;">'
                                   f' · {tools}</span>')
                badge = "<br>" + badge_html
            thread.append(
                f'<div class="msg {role}"><div class="who">{who}</div>'
                f'{msg["content"]}{badge}</div>'
            )
        st.markdown("".join(thread), unsafe_allow_html=True)
    else:
        st.markdown('<div class="thread-empty">Ask a question about your finances to start.</div>',
                    unsafe_allow_html=True)

    q = st.chat_input("Message Copilot…")
    if q:
        with st.spinner("Thinking…"):
            _api("POST", "/chat", json={"question": q, "years": sel_years,
                                        "use_agent": agent_mode})
        st.rerun()   # history is refetched and rendered

    if history:
        if st.button("Clear conversation", use_container_width=True, type="secondary"):
            _api("DELETE", "/messages")
            st.rerun()

    st.divider()
    with st.expander("⚙️ Manage data"):
        st.caption("Danger zone — permanently deletes all your uploaded data.")
        if st.button("Delete all my data", use_container_width=True, type="secondary"):
            _api("DELETE", "/uploads/all")
            st.session_state.chat = []
            st.rerun()

# header
st.markdown(f'<div class="brand">{LOGO.format(s=42)}'
            f'<span class="brand-title">Financial Copilot</span></div>', unsafe_allow_html=True)
st.markdown('<div class="brand-sub">Your transactions, tracked over time — fully on your machine.</div>',
            unsafe_allow_html=True)

# upload
with st.container(border=True):
    up = st.file_uploader("Upload statements (CSV / Excel / PDF)",
                          type=["csv", "xlsx", "xls", "pdf"], accept_multiple_files=True)
    if up and st.button("Process upload"):
        files = [("files", (f.name, f.getvalue(), "application/octet-stream")) for f in up]
        with st.spinner("Uploading & analysing…"):
            r = _api("POST", "/uploads", files=files)
        if r.status_code == 201:
            res = r.json()
            st.success(f"Added {res['added']} new transaction(s). Total on file: {res['total']}.")
        else:
            st.error(r.json().get("detail", "Upload failed"))

# scope banner
if sel_years and len(sel_years) < len(years_all):
    st.markdown(f'<span class="chip">Viewing: {", ".join(str(y) for y in sel_years)}</span>',
                unsafe_allow_html=True)

# metrics (scoped)
m = _api("GET", "/metrics", params=_params()).json()
st.markdown(f"""
<div class="kpi-row">
  <div class="kpi"><div class="l">Transactions</div><div class="v">{m['num_transactions']:,}</div></div>
  <div class="kpi"><div class="l">Total income</div><div class="v accent">Rs {m['total_income']:,.0f}</div></div>
  <div class="kpi"><div class="l">Total expenses</div><div class="v">Rs {m['total_expenses']:,.0f}</div></div>
  <div class="kpi"><div class="l">Savings rate</div><div class="v accent">{m['savings_rate']:.1f}%</div></div>
</div>
""", unsafe_allow_html=True)
st.markdown(f'<span class="chip">Top: {m.get("top_expense_category") or "—"}</span>'
            f'<span class="chip">Active anomalies: {m["anomaly_count"]}</span>', unsafe_allow_html=True)

# fetch transactions once (scoped), rebuild frames for charts
txns = _api("GET", "/transactions", params=_params()).json()
PLOT = {"displayModeBar": False}

tab_overview, tab_forecast, tab_anom, tab_hist = st.tabs(
    ["📊 Overview", "🔮 Forecast", "⚠️ Anomalies", "🗂️ History"])

with tab_overview:
    if not txns:
        st.info("Upload a statement to see your dashboard.")
    else:
        cdf = pd.DataFrame([{
            "date": t["date"], "category": t["category"], "amount": t["amount"],
            "transaction_type": t["transaction_type"], "is_anomaly": t["is_anomaly"],
            "anomaly_score": t["anomaly_score"],
        } for t in txns])
        cdf["date"] = pd.to_datetime(cdf["date"])
        res = process_data(cdf)
        monthly, cats, dfx = res["monthly"], res["category_summary"], res["df"]
        years_in_view = sorted(dfx["date"].dt.year.unique())
        multi_year = len(years_in_view) > 1

        c1, c2 = st.columns([1.4, 1])
        if multi_year:
            # aggregate by YEAR so the axis stays readable across many years
            yr = dfx.assign(year=dfx["date"].dt.year)
            piv = (yr.groupby(["year", "transaction_type"])["abs_amount"].sum()
                     .unstack(fill_value=0))
            inc = piv.get("Income", pd.Series(0, index=piv.index))
            exp = piv.get("Expense", pd.Series(0, index=piv.index))
            bar = go.Figure()
            bar.add_bar(x=piv.index.astype(str), y=inc, name="Income", marker_color="#34d399")
            bar.add_bar(x=piv.index.astype(str), y=exp, name="Expenses", marker_color="#f87171")
            bar.update_layout(barmode="group", title="Income vs Expenses by Year",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c7d0db", height=360, margin=dict(t=48, l=8, r=8, b=8))
            c1.plotly_chart(bar, use_container_width=True, config=PLOT)
            c2.plotly_chart(viz.savings_rate_gauge(m["savings_rate"]), use_container_width=True, config=PLOT)
            net = (inc - exp)
            line = go.Figure(go.Scatter(x=piv.index.astype(str), y=net, mode="lines+markers",
                                        line=dict(color="#22d3ee", width=3), name="Net savings"))
            line.update_layout(title="Net Savings by Year", paper_bgcolor="rgba(0,0,0,0)",
                               plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d0db", height=320,
                               margin=dict(t=48, l=8, r=8, b=8))
            st.plotly_chart(line, use_container_width=True, config=PLOT)

            # ── Year-over-year expense overlay (Jan–Dec, one line per year) ──
            exp_only = dfx[dfx["transaction_type"] == "Expense"].copy()
            exp_only["yr"] = exp_only["date"].dt.year
            exp_only["mon"] = exp_only["date"].dt.month
            MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            yoy = go.Figure()
            palette = ["#34d399","#22d3ee","#a78bfa","#f472b6","#fbbf24","#60a5fa","#f87171"]
            for i, y in enumerate(years_in_view):
                s = (exp_only[exp_only["yr"] == y].groupby("mon")["abs_amount"].sum()
                     .reindex(range(1, 13)))
                yoy.add_scatter(x=MONTHS, y=s.values, mode="lines+markers", name=str(y),
                                line=dict(width=2.5, color=palette[i % len(palette)]),
                                connectgaps=True)
            yoy.update_layout(title="Monthly Expenses — Year over Year",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#c7d0db", height=360, margin=dict(t=48, l=8, r=8, b=8),
                              hovermode="x unified")
            st.plotly_chart(yoy, use_container_width=True, config=PLOT)
            st.caption("Each line is a year — spot recurring seasonal patterns "
                       "(e.g. a December spending spike).")
        else:
            c1.plotly_chart(viz.income_vs_expense_chart(monthly), use_container_width=True, config=PLOT)
            c2.plotly_chart(viz.savings_rate_gauge(m["savings_rate"]), use_container_width=True, config=PLOT)
            st.plotly_chart(viz.trend_line_chart(monthly), use_container_width=True, config=PLOT)

        c3, c4 = st.columns(2)
        c3.plotly_chart(viz.category_donut_chart(cats), use_container_width=True, config=PLOT)
        c4.plotly_chart(viz.top_categories_bar(cats), use_container_width=True, config=PLOT)
        st.plotly_chart(viz.anomaly_scatter_chart(dfx), use_container_width=True, config=PLOT)
        st.plotly_chart(viz.spending_heatmap(dfx), use_container_width=True, config=PLOT)

with tab_forecast:
    fc = _api("GET", "/forecast", params={**_params(), "horizon": 3}).json()
    if not fc.get("history"):
        st.info("Upload a few months of data to see a forecast.")
    else:
        st.markdown(f'<span class="chip">Next month ≈ Rs {fc["next_month_total"]:,.0f}</span>'
                    f'<span class="chip">Method: {fc["method"]}</span>', unsafe_allow_html=True)

        hist = fc["history"]; fut = fc["forecast"]
        fig = go.Figure()
        fig.add_scatter(x=[h["month"] for h in hist], y=[h["expense"] for h in hist],
                        mode="lines+markers", name="Actual",
                        line=dict(color="#34d399", width=2.5))
        # connect the last actual point to the forecast for a continuous line
        bridge_x = ([hist[-1]["month"]] + [f["month"] for f in fut])
        bridge_y = ([hist[-1]["expense"]] + [f["expense"] for f in fut])
        fig.add_scatter(x=bridge_x, y=bridge_y, mode="lines+markers", name="Forecast",
                        line=dict(color="#22d3ee", width=2.5, dash="dash"))
        fig.update_layout(title="Monthly Expenses — Actual vs Forecast",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#c7d0db", height=380, hovermode="x unified",
                          margin=dict(t=48, l=8, r=8, b=8))
        st.plotly_chart(fig, use_container_width=True, config=PLOT)

        st.markdown("**Predicted next month by category**")
        cats = fc["by_category_next"]
        if cats:
            cbar = go.Figure(go.Bar(
                x=[c["predicted"] for c in cats][::-1],
                y=[c["category"] for c in cats][::-1],
                orientation="h", marker_color="#34d399"))
            cbar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#c7d0db", height=max(220, 34*len(cats)),
                               margin=dict(t=10, l=8, r=8, b=8))
            st.plotly_chart(cbar, use_container_width=True, config=PLOT)
        st.caption("Forecast blends a linear trend with a recent seasonal average; "
                   "it is indicative, not financial advice.")

with tab_anom:
    anoms = _api("GET", "/anomalies", params=_params()).json()
    if not anoms:
        st.write("None flagged.")
    for a in anoms:
        col = st.columns([4, 1])
        col[0].markdown(
            f'<div class="anom-row"><span>{a["date"][:10]} · <b>{a["category"]}</b> · '
            f'Rs {a["amount"]:,.0f}</span><span style="color:#9aa4b2">{a["anomaly_reason"]}</span></div>',
            unsafe_allow_html=True)
        if col[1].button("Not anomaly", key=f"dis_{a['txn_id']}", type="secondary",
                         use_container_width=True):
            _api("POST", f"/anomalies/{a['txn_id']}/dismiss"); st.rerun()

with tab_hist:
    hist = _api("GET", "/uploads").json()
    if not hist:
        st.write("No uploads yet.")
    for h in hist:
        st.markdown(
            f'<div class="anom-row"><span>🗂️ {h["filenames"]}</span>'
            f'<span style="color:#9aa4b2">{h["uploaded_at"][:19].replace("T"," ")} · '
            f'+{h["num_new"]} (total {h["num_total"]})</span></div>', unsafe_allow_html=True)
