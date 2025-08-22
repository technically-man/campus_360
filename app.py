# Campus360 — Persona-Smart Market & Placement Intelligence (Live)
# Streamlit app: NewsAPI + RapidAPI JSearch + HuggingFace AI
# Features: persona UX, hyper-local student view, sentiment & trends,
# forecasts, risks & predictions, drill-down detail, saved topics, auto-refresh.

import os
import re
import time
from datetime import datetime, timedelta
from collections import Counter, defaultdict

import numpy as np
import altair as alt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

# -----------------------------
# Config & Env
# -----------------------------
st.set_page_config(page_title="Campus360", layout="wide")
load_dotenv()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY", "")
HF_TOKEN     = os.getenv("HF_TOKEN", "")

# Persona color psychology / theme
THEMES = {
    "Student":  {"primary": "#2ECC71", "secondary": "#1ABC9C", "bg": "#F4FBF7"},
    "Startup":  {"primary": "#E67E22", "secondary": "#F39C12", "bg": "#FFF7EF"},
    "Investor": {"primary": "#2980B9", "secondary": "#2C3E50", "bg": "#F2F7FC"},
}

# Session state boot
if "persona" not in st.session_state: st.session_state.persona = "Student"
if "onboarded" not in st.session_state: st.session_state.onboarded = False
if "page" not in st.session_state: st.session_state.page = "home"   # "home" | "detail"
if "detail_ctx" not in st.session_state: st.session_state.detail_ctx = {}
if "saved_topics" not in st.session_state: st.session_state.saved_topics = []  # list of {"topic":..., "ts":...}
if "last_auto_refresh" not in st.session_state: st.session_state.last_auto_refresh = 0.0

# -----------------------------
# Utility & Theming
# -----------------------------
def apply_theme(persona: str):
    t = THEMES.get(persona, THEMES["Student"])
    st.markdown(
        f"""
        <style>
        :root {{
          --primary: {t['primary']};
          --secondary: {t['secondary']};
          --bg: {t['bg']};
        }}
        .persona-header {{
          background: var(--bg);
          padding: 14px 18px; border-radius: 16px; margin-bottom: 12px;
          border: 1px solid rgba(0,0,0,0.05);
        }}
        .pill {{
          display:inline-block; padding:4px 10px; border-radius:999px; 
          background: var(--primary); color:#fff; font-size:12px;
        }}
        .kpi-card {{
          border: 1px solid rgba(0,0,0,0.06); border-radius: 14px; padding: 14px; background: #fff;
          box-shadow: 0 1px 2px rgba(0,0,0,0.04);
        }}
        a, .link {{ color: var(--primary) !important; }}
        </style>
        """,
        unsafe_allow_html=True
    )

def kpi(label, value):
    st.markdown(
        f"<div class='kpi-card'><div style='font-size:13px;opacity:.7'>{label}</div>"
        f"<div style='font-size:26px;font-weight:700'>{value}</div></div>",
        unsafe_allow_html=True
    )

def clean_fallback(msg="Currently no live data for this section. Please check back soon."):
    st.info(msg)

def add_saved_topic(topic: str):
    topic = (topic or "").strip()
    if not topic: return
    if not any(t["topic"].lower() == topic.lower() for t in st.session_state.saved_topics):
        st.session_state.saved_topics.insert(0, {"topic": topic, "ts": time.time()})

# -----------------------------
# Auto-Refresh (when Live is ON)
# -----------------------------
def maybe_auto_refresh(live_on: bool, interval_sec: int, enabled: bool):
    """
    If Live + AutoRefresh enabled: re-run app every interval (non-blocking).
    """
    if not (live_on and enabled):
        return
    now = time.time()
    last = st.session_state.last_auto_refresh or 0.0
    if now - last >= interval_sec:
        st.session_state.last_auto_refresh = now
        st.experimental_rerun()

# -----------------------------
# Providers
# -----------------------------
def _safe_get(url, headers=None, params=None, timeout=15):
    try:
        r = requests.get(url, headers=headers or {}, params=params or {}, timeout=timeout)
        if r.status_code == 200:
            ct = r.headers.get("content-type", "")
            return True, (r.json() if "application/json" in ct else r.text), r.status_code
        return False, {"error": r.text, "status": r.status_code}, r.status_code
    except requests.RequestException as e:
        return False, {"error": str(e)}, 0

def fetch_news_newsapi(query, from_days=7, lang="en", max_items=30, sort="publishedAt"):
    if not NEWSAPI_KEY:
        return []
    from_date = (datetime.utcnow() - timedelta(days=from_days)).strftime("%Y-%m-%d")
    url = "https://newsapi.org/v2/everything"
    ok, payload, _ = _safe_get(
        url,
        headers={"X-Api-Key": NEWSAPI_KEY},
        params={
            "q": query,
            "from": from_date,
            "language": lang,
            "sortBy": sort,
            "pageSize": max_items,
        },
    )
    if not ok or not isinstance(payload, dict):
        return []
    arts = payload.get("articles", []) or []
    out = []
    for a in arts:
        out.append({
            "title": a.get("title"),
            "source": (a.get("source") or {}).get("name"),
            "publishedAt": a.get("publishedAt"),
            "url": a.get("url"),
            "urlToImage": a.get("urlToImage"),
            "description": a.get("description") or "",
            "content": a.get("content") or "",
        })
    return out

def fetch_jobs_jsearch(query, location="India", pages=1):
    if not RAPIDAPI_KEY:
        return []
    url = "https://jsearch.p.rapidapi.com/search"
    headers = {
        "X-RapidAPI-Key": RAPIDAPI_KEY,
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com"
    }
    ok, payload, _ = _safe_get(
        url, headers=headers,
        params={"query": f"{query} in {location}", "page": "1", "num_pages": str(pages)}
    )
    if not ok or not isinstance(payload, dict):
        return []
    data = payload.get("data", []) or []
    out = []
    for j in data:
        out.append({
            "employer_name": j.get("employer_name"),
            "job_title": j.get("job_title"),
            "job_city": j.get("job_city"),
            "job_country": j.get("job_country"),
            "job_posted": j.get("job_posted_at_datetime_utc"),
            "job_apply_link": j.get("job_apply_link"),
            "job_description": j.get("job_description") or "",
        })
    return out

# -----------------------------
# AI Layer
# -----------------------------
def ai_summary(text: str, persona: str):
    if not HF_TOKEN or not text.strip():
        return ""
    try:
        url = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        prompt = f"Summarize into concise bullets for persona '{persona}' with sections: Trends, Risks, Opportunities:\n{text[:4000]}"
        resp = requests.post(url, headers=headers, json={"inputs": prompt}, timeout=30)
        if resp.status_code == 200:
            j = resp.json()
            if isinstance(j, list) and j and isinstance(j[0], dict):
                return j[0].get("summary_text", "").strip()
    except Exception:
        pass
    return ""

def ai_risks_predictions(text: str, persona: str):
    if not HF_TOKEN or not text.strip():
        return "", ""
    try:
        url = "https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        risks_prompt = f"Extract the top 3 concrete RISKS for a '{persona}' from the following market context. Use short bullet points:\n{text[:3500]}"
        preds_prompt = f"Predict 3 likely short-term developments (next 1-4 weeks) for a '{persona}' given this context. Use short bullet points:\n{text[:3500]}"
        r = requests.post(url, headers=headers, json={"inputs": risks_prompt}, timeout=30)
        p = requests.post(url, headers=headers, json={"inputs": preds_prompt}, timeout=30)
        risks = ""
        preds = ""
        if r.status_code == 200:
            jr = r.json()
            risks = (jr[0].get("summary_text", "").strip() if isinstance(jr, list) and jr else "")
        if p.status_code == 200:
            jp = p.json()
            preds = (jp[0].get("summary_text", "").strip() if isinstance(jp, list) and jp else "")
        return risks, preds
    except Exception:
        return "", ""

# -----------------------------
# Lightweight NLP helpers
# -----------------------------
STOPWORDS = set("""
a an and are as at be by for from has have in is it its of on or that the to with your you we our
""".split())

NEG_WORDS = set("""
layoff layoffs lawsuit fraud downturn ban recall breach fine loss deficit decline scandal delay risk risked risks
""".split())

POS_WORDS = set("""
growth funding hire hiring partnership expansion grant award profit record surge bullish tailwind
""".split())

def word_tokens(text):
    text = re.sub(r"[^A-Za-z0-9 ]+", " ", text).lower()
    return [w for w in text.split() if len(w) >= 3 and w not in STOPWORDS]

def article_sentiment(a):
    text = ((a.get("title") or "") + " " + (a.get("description") or "") + " " + (a.get("content") or "")).lower()
    s = 0
    s += sum(1 for w in POS_WORDS if w in text)
    s -= sum(1 for w in NEG_WORDS if w in text)
    return np.sign(s)  # -1, 0, 1

def trending_terms(articles, topn=8):
    words = []
    for a in articles:
        words += word_tokens((a.get("title") or "") + " " + (a.get("description") or ""))
    common = Counter(words).most_common(topn)
    return [w for w, _ in common]

def naive_sentiment_score(articles):
    scores = [article_sentiment(a) for a in articles]
    return int(np.sum(scores))

def sentiment_by_day(articles):
    rows = []
    for a in articles:
        ts = a.get("publishedAt")
        if not ts: 
            continue
        date = ts[:10]
        rows.append({"date": date, "s": article_sentiment(a)})
    if not rows:
        return pd.DataFrame(columns=["date","avg_sentiment"])
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    g = df.groupby("date")["s"].mean().reset_index().rename(columns={"s":"avg_sentiment"})
    return g.sort_values("date")

def trend_dataframe(articles):
    counts = defaultdict(int)
    for a in articles:
        ts = a.get("publishedAt")
        if not ts: 
            continue
        d = ts[:10]
        counts[d] += 1
    if not counts:
        return pd.DataFrame(columns=["date","count"])
    df = pd.DataFrame([{"date": k, "count": v} for k, v in counts.items()])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")

def forecast_counts(df_counts, days_ahead=7):
    if df_counts.empty or len(df_counts) < 2:
        return pd.DataFrame(columns=["date","pred"])
    df = df_counts.copy().reset_index(drop=True)
    df["x"] = range(len(df))
    x = df["x"].values
    y = df["count"].values
    try:
        slope, intercept = np.polyfit(x, y, 1)
        future = []
        last_x = x[-1]
        for i in range(1, days_ahead+1):
            future_date = df["date"].iloc[-1] + timedelta(days=i)
            pred = max(0, slope * (last_x + i) + intercept)
            future.append({"date": future_date, "pred": float(pred)})
        return pd.DataFrame(future)
    except Exception:
        return pd.DataFrame(columns=["date","pred"])

# -----------------------------
# Charts
# -----------------------------
def line_chart_counts(df_counts, title="Mentions over time"):
    if df_counts.empty: 
        return st.caption("No trend data yet.")
    c = alt.Chart(df_counts).mark_line(point=True).encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("count:Q", title="Article mentions"),
        tooltip=["date:T","count:Q"]
    ).properties(title=title, height=260)
    st.altair_chart(c, use_container_width=True)

def line_chart_forecast(df_forecast, title="Next 7-day projection"):
    if df_forecast.empty:
        return st.caption("No projection available.")
    c = alt.Chart(df_forecast).mark_line(point=True).encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("pred:Q", title="Projected mentions"),
        tooltip=["date:T","pred:Q"]
    ).properties(title=title, height=260)
    st.altair_chart(c, use_container_width=True)

def line_chart_sentiment(df_s, title="Average sentiment over time (-1..+1)"):
    if df_s.empty:
        return st.caption("No sentiment series yet.")
    c = alt.Chart(df_s).mark_line(point=True).encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("avg_sentiment:Q", title="Avg sentiment"),
        tooltip=["date:T","avg_sentiment:Q"]
    ).properties(title=title, height=260)
    st.altair_chart(c, use_container_width=True)

def bar_chart_jobs(df_jobs, title="Current live jobs (by city)"):
    if df_jobs.empty:
        return st.caption("No job distribution available.")
    agg = df_jobs.groupby("job_city").size().reset_index(name="jobs").sort_values("jobs", ascending=False).head(10)
    c = alt.Chart(agg).mark_bar().encode(
        x=alt.X("jobs:Q", title="Jobs"),
        y=alt.Y("job_city:N", sort="-x", title="City"),
        tooltip=["job_city","jobs"]
    ).properties(title=title, height=300)
    st.altair_chart(c, use_container_width=True)

# -----------------------------
# Detail Page
# -----------------------------
def render_detail_page():
    ctx = st.session_state.detail_ctx or {}
    persona = st.session_state.persona
    apply_theme(persona)

    st.markdown(f"<div class='persona-header'><h2>🔎 Topic Details</h2><div class='pill'>{persona}</div></div>", unsafe_allow_html=True)

    query = ctx.get("query", "")
    articles = ctx.get("articles", [])
    if not query:
        st.warning("No topic selected.")
        if st.button("← Back"):
            st.session_state.page = "home"; st.experimental_rerun()
        return

    # Save topic shortcut
    topbar = st.columns([3,1])
    with topbar[0]:
        st.subheader(f"Topic: {query}")
    with topbar[1]:
        if st.button("⭐ Save topic"):
            add_saved_topic(query)
            st.success("Saved!")

    df_counts = trend_dataframe(articles)
    df_sent = sentiment_by_day(articles)
    df_forecast = forecast_counts(df_counts)

    # KPIs
    c1, c2, c3 = st.columns(3)
    with c1: kpi("Articles analyzed", len(articles))
    with c2: kpi("Naive trend score", naive_sentiment_score(articles))
    with c3: kpi("Top terms", ", ".join(trending_terms(articles, topn=3)) or "—")

    # Charts
    st.markdown("### 📈 Trendlines")
    line_chart_counts(df_counts, "Daily mentions")
    line_chart_sentiment(df_sent, "Average sentiment over time")
    line_chart_forecast(df_forecast, "Projected mentions (7 days)")

    # AI sections
    st.markdown("### 🤖 AI Brief")
    joined = "\n".join([f"- {a.get('title')}: {a.get('description','')}" for a in articles[:12]])
    brief = ai_summary(joined, persona=persona.lower())
    if brief: st.write(brief)
    else: clean_fallback("AI brief is unavailable at the moment.")

    st.markdown("### ⚠️ Risks & 🔮 Predictions")
    risks, preds = ai_risks_predictions(joined, persona=persona.lower())
    if not risks or not preds:
        # Fallback based on sentiment slope
        slope = 0.0
        if not df_counts.empty and len(df_counts) >= 2:
            x = np.arange(len(df_counts))
            y = df_counts["count"].values
            try:
                slope, _ = np.polyfit(x, y, 1)
            except Exception:
                slope = 0.0
        # naive text rules
        neg = naive_sentiment_score(articles) < 0
        if not risks:
            risks = "- Potential negative press/volume dip.\n- Policy or supply constraints.\n- Competitor momentum outpacing this topic."
            if neg: risks = "- Elevated negative sentiment in recent coverage.\n- Watch for regulatory or demand headwinds.\n- Reputation risks from recent events."
        if not preds:
            preds = "- Modest activity continuation near-term.\n- If hiring accelerates, demand may follow.\n- Expect short-term volatility around key announcements."
            if slope > 0: preds = "- Upward interest trajectory likely to continue.\n- Increased hiring/posts expected in near-term.\n- More mainstream coverage to follow."
    colrp1, colrp2 = st.columns(2)
    with colrp1:
        st.markdown("**Risks**")
        st.write(risks)
    with colrp2:
        st.markdown("**Predictions (1–4 weeks)**")
        st.write(preds)

    # Hiring signals
    st.markdown("### 💼 Hiring as a signal")
    jobs = fetch_jobs_jsearch(query=query, location="India")
    if jobs:
        dfj = pd.DataFrame(jobs)
        st.dataframe(dfj[["employer_name","job_title","job_city","job_country","job_apply_link"]].head(25), use_container_width=True)
        bar_chart_jobs(dfj)
    else:
        clean_fallback("No live hiring signals for this topic right now.")

    st.markdown("### 🔗 Sources")
    if articles:
        for a in articles[:20]:
            st.markdown(f"- [{a.get('title')}]({a.get('url')}) — _{a.get('source','')} • {str(a.get('publishedAt'))[:10]}_")
    else:
        clean_fallback("No source links to display.")

    st.divider()
    if st.button("← Back to dashboard"):
        st.session_state.page = "home"
        st.experimental_rerun()

# -----------------------------
# Home Dashboards
# -----------------------------
def student_dashboard(live_on: bool, auto_enabled: bool, interval_sec: int):
    apply_theme("Student")

    maybe_auto_refresh(live_on, interval_sec, auto_enabled)

    st.markdown("<div class='persona-header'><h2>🎓 Student Dashboard</h2>"
                "<div class='pill'>Hyper-local Placement Intelligence</div></div>", unsafe_allow_html=True)

    # Controls
    colq1, colq2, colq3 = st.columns([2,1,1])
    with colq1:
        q = st.text_input("Search topic (news/jobs)", placeholder="e.g., data science internships, AI jobs, EV policy", key="stu_q")
    with colq2:
        college = st.text_input("College (optional for hyper-local)", placeholder="e.g., NSUT", key="stu_college")
    with colq3:
        loc = st.text_input("Region/City", value="Delhi NCR", key="stu_loc")

    # Saved topics quick open
    if st.session_state.saved_topics:
        st.caption("⭐ Saved topics")
        cols = st.columns(min(5, len(st.session_state.saved_topics)))
        for i, t in enumerate(st.session_state.saved_topics[:5]):
            label = t["topic"]
            if cols[i].button(label, key=f"stu_saved_{i}"):
                arts = fetch_news_newsapi(label, from_days=10, max_items=30)
                st.session_state.detail_ctx = {"query": label, "articles": arts}
                st.session_state.page = "detail"
                st.experimental_rerun()

    # Live News
    st.subheader("📰 Live News")
    query_news = q or "campus placements"
    if college:
        query_news += f" {college}"

    arts = fetch_news_newsapi(query_news, from_days=10, max_items=30)
    if arts:
        # Trend chips
        st.caption("Trending terms")
        chips = trending_terms(arts, topn=8)
        if chips:
            chcols = st.columns(min(8, len(chips)))
            for i, t in enumerate(chips[:8]):
                if chcols[i].button(f"#{t}", key=f"stu_chip_{i}"):
                    related = fetch_news_newsapi(t, from_days=10, max_items=30)
                    st.session_state.detail_ctx = {"query": t, "articles": related}
                    st.session_state.page = "detail"
                    st.experimental_rerun()

        # list + open detail
        for idx, a in enumerate(arts[:12]):
            st.markdown(f"**{a['title']}**  \n_{a['source']} • {str(a['publishedAt'])[:10]}_")
            st.write(a["description"] or "")
            c1, c2, c3 = st.columns([1,1,6])
            with c1:
                if st.button("Details →", key=f"stu_open_{idx}"):
                    st.session_state.detail_ctx = {"query": query_news, "articles": arts}
                    st.session_state.page = "detail"
                    st.experimental_rerun()
            with c2:
                if st.button("Save ⭐", key=f"stu_save_{idx}"):
                    add_saved_topic(query_news)
                    st.toast("Topic saved!", icon="✅")
            with c3:
                st.caption(a["url"])
            st.divider()
    else:
        clean_fallback("No live headlines right now. Try another query or check back soon.")

    # Jobs
    st.subheader("💼 Live Jobs")
    jq = q or "internship software"
    jobs = fetch_jobs_jsearch(jq, location=loc or "India")
    if jobs:
        dfj = pd.DataFrame(jobs)
        st.dataframe(dfj[["employer_name","job_title","job_city","job_country","job_apply_link"]].head(25), use_container_width=True)
        bar_chart_jobs(dfj, title="Live internships/jobs by city")
    else:
        clean_fallback("No live jobs right now. Try a different search or check again later.")

    # Risks & Predictions snapshot for Students
    st.subheader("⚠️ Risks & 🔮 Predictions (student view)")
    joined = "\n".join([f"- {a.get('title')} {a.get('description','')}" for a in arts[:10]])
    risks, preds = ai_risks_predictions(joined, persona="student")
    if risks or preds:
        c1, c2 = st.columns(2)
        with c1: st.markdown("**Risks**"); st.write(risks or "- No immediate risks detected.")
        with c2: st.markdown("**Predictions (1–4 weeks)**"); st.write(preds or "- Stable near-term outlook.")
    else:
        clean_fallback("Insights are unavailable at the moment.")

def startup_dashboard(live_on: bool, auto_enabled: bool, interval_sec: int):
    apply_theme("Startup")

    maybe_auto_refresh(live_on, interval_sec, auto_enabled)

    st.markdown("<div class='persona-header'><h2>🚀 Startup Dashboard</h2>"
                "<div class='pill'>Founder Signal Board</div></div>", unsafe_allow_html=True)

    colq1, colq2 = st.columns([2,1])
    with colq1:
        q = st.text_input("Search market topic", placeholder="e.g., EV charging India, UPI regulation, ONDC growth", key="start_q")
    with colq2:
        loc = st.text_input("Region/City", value="India", key="start_loc")

    # Saved topics
    if st.session_state.saved_topics:
        st.caption("⭐ Saved topics")
        cols = st.columns(min(5, len(st.session_state.saved_topics)))
        for i, t in enumerate(st.session_state.saved_topics[:5]):
            label = t["topic"]
            if cols[i].button(label, key=f"start_saved_{i}"):
                arts = fetch_news_newsapi(label, from_days=14, max_items=40)
                st.session_state.detail_ctx = {"query": label, "articles": arts}
                st.session_state.page = "detail"
                st.experimental_rerun()

    # Industry Watch
    st.subheader("📰 Industry Watch")
    query_news = q or "startup India funding"
    arts = fetch_news_newsapi(query_news, from_days=14, max_items=40)
    if arts:
        chips = trending_terms(arts, topn=8)
        st.caption("Trending terms")
        if chips:
            chcols = st.columns(min(8, len(chips)))
            for i, t in enumerate(chips[:8]):
                if chcols[i].button(f"#{t}", key=f"start_chip_{i}"):
                    related = fetch_news_newsapi(t, from_days=14, max_items=40)
                    st.session_state.detail_ctx = {"query": t, "articles": related}
                    st.session_state.page = "detail"
                    st.experimental_rerun()

        for idx, a in enumerate(arts[:12]):
            st.markdown(f"**{a['title']}**  \n_{a['source']} • {str(a['publishedAt'])[:10]}_")
            st.write(a["description"] or "")
            c1, c2, c3 = st.columns([1,1,6])
            with c1:
                if st.button("Details →", key=f"start_open_{idx}"):
                    st.session_state.detail_ctx = {"query": query_news, "articles": arts}
                    st.session_state.page = "detail"
                    st.experimental_rerun()
            with c2:
                if st.button("Save ⭐", key=f"start_save_{idx}"):
                    add_saved_topic(query_news)
                    st.toast("Topic saved!", icon="✅")
            with c3:
                st.caption(a["url"])
            st.divider()
    else:
        clean_fallback()

    # Hiring as market proxy
    st.subheader("📈 Hiring as Market Proxy")
    jq = q or "product manager"
    jobs = fetch_jobs_jsearch(jq, location=loc or "India")
    if jobs:
        dfj = pd.DataFrame(jobs)
        st.dataframe(dfj[["employer_name","job_title","job_city","job_country","job_apply_link"]].head(25), use_container_width=True)
        bar_chart_jobs(dfj, title="Live roles by city")
    else:
        clean_fallback()

    # Risks & Predictions snapshot for Startups
    st.subheader("⚠️ Risks & 🔮 Predictions (startup view)")
    joined = "\n".join([f"- {a.get('title')} {a.get('description','')}" for a in arts[:10]])
    risks, preds = ai_risks_predictions(joined, persona="startup founder")
    if risks or preds:
        c1, c2 = st.columns(2)
        with c1: st.markdown("**Risks**"); st.write(risks or "- No immediate risks detected.")
        with c2: st.markdown("**Predictions (1–4 weeks)**"); st.write(preds or "- Stable near-term outlook.")
    else:
        clean_fallback("Insights are unavailable at the moment.")

def investor_dashboard(live_on: bool, auto_enabled: bool, interval_sec: int):
    apply_theme("Investor")

    maybe_auto_refresh(live_on, interval_sec, auto_enabled)

    st.markdown("<div class='persona-header'><h2>💼 Investor Dashboard</h2>"
                "<div class='pill'>Deal Flow & Signals</div></div>", unsafe_allow_html=True)

    colq1, colq2 = st.columns([2,1])
    with colq1:
        q = st.text_input("Search theme / sector", placeholder="e.g., EV market India, fintech adoption, renewable policy", key="inv_q")
    with colq2:
        loc = st.text_input("Region/City", value="India", key="inv_loc")

    if st.session_state.saved_topics:
        st.caption("⭐ Saved topics")
        cols = st.columns(min(5, len(st.session_state.saved_topics)))
        for i, t in enumerate(st.session_state.saved_topics[:5]):
            label = t["topic"]
            if cols[i].button(label, key=f"inv_saved_{i}"):
                arts = fetch_news_newsapi(label, from_days=21, max_items=50)
                st.session_state.detail_ctx = {"query": label, "articles": arts}
                st.session_state.page = "detail"
                st.experimental_rerun()

    st.subheader("📰 Macro & Thematic News")
    query_news = q or "EV market India"
    arts = fetch_news_newsapi(query_news, from_days=21, max_items=50)
    if arts:
        chips = trending_terms(arts, topn=8)
        st.caption("Trending terms")
        if chips:
            chcols = st.columns(min(8, len(chips)))
            for i, t in enumerate(chips[:8]):
                if chcols[i].button(f"#{t}", key=f"inv_chip_{i}"):
                    related = fetch_news_newsapi(t, from_days=21, max_items=50)
                    st.session_state.detail_ctx = {"query": t, "articles": related}
                    st.session_state.page = "detail"
                    st.experimental_rerun()

        dfc = trend_dataframe(arts)
        line_chart_counts(dfc, "Mentions (macro/thematic)")
        for idx, a in enumerate(arts[:10]):
            st.markdown(f"**{a['title']}**  \n_{a['source']} • {str(a['publishedAt'])[:10]}_")
            st.write(a["description"] or "")
            c1, c2, c3 = st.columns([1,1,6])
            with c1:
                if st.button("Details →", key=f"inv_open_{idx}"):
                    st.session_state.detail_ctx = {"query": query_news, "articles": arts}
                    st.session_state.page = "detail"
                    st.experimental_rerun()
            with c2:
                if st.button("Save ⭐", key=f"inv_save_{idx}"):
                    add_saved_topic(query_news)
                    st.toast("Topic saved!", icon="✅")
            with c3:
                st.caption(a["url"])
            st.divider()
    else:
        clean_fallback()

    st.subheader("💼 Hiring as a Proxy (Deal Flow)")
    jq = q or "machine learning"
    jobs = fetch_jobs_jsearch(jq, location=loc or "India")
    if jobs:
        dfj = pd.DataFrame(jobs)
        bar_chart_jobs(dfj, title="Live tech demand (proxy)")
        st.dataframe(dfj[["employer_name","job_title","job_city","job_country","job_apply_link"]].head(25), use_container_width=True)
    else:
        clean_fallback()

    # Risks & Predictions snapshot for Investors
    st.subheader("⚠️ Risks & 🔮 Predictions (investor view)")
    joined = "\n".join([f"- {a.get('title')} {a.get('description','')}" for a in arts[:10]])
    risks, preds = ai_risks_predictions(joined, persona="investor")
    if risks or preds:
        c1, c2 = st.columns(2)
        with c1: st.markdown("**Risks**"); st.write(risks or "- No immediate risks detected.")
        with c2: st.markdown("**Predictions (1–4 weeks)**"); st.write(preds or "- Stable near-term outlook.")
    else:
        clean_fallback("Insights are unavailable at the moment.")

# -----------------------------
# Onboarding & Routing
# -----------------------------
def render_home(live_on: bool, auto_enabled: bool, interval_sec: int):
    # Sidebar controls
    persona = st.sidebar.radio("Persona", ["Student","Startup","Investor"], index=["Student","Startup","Investor"].index(st.session_state.persona))
    st.session_state.persona = persona

    st.sidebar.markdown("---")
    live_toggle = st.sidebar.toggle("🔴 Live insights", value=True)
    auto_refresh = st.sidebar.checkbox("Auto-refresh (60s)", value=False)
    st.sidebar.caption("Live mode pulls fresh data. Auto-refresh updates automatically.")

    # Make auto-refresh functional
    maybe_auto_refresh(live_toggle, 60, auto_refresh)

    # Saved topics list (sidebar)
    if st.session_state.saved_topics:
        st.sidebar.markdown("### ⭐ Saved topics")
        for i, t in enumerate(st.session_state.saved_topics[:10]):
            label = t["topic"]
            if st.sidebar.button(label, key=f"sidebar_saved_{i}"):
                arts = fetch_news_newsapi(label, from_days=14, max_items=40)
                st.session_state.detail_ctx = {"query": label, "articles": arts}
                st.session_state.page = "detail"
                st.experimental_rerun()

    if not st.session_state.onboarded:
        apply_theme(persona)
        st.title("👋 Welcome to Campus360")
        if persona == "Student":
            st.info("Track placements (via jobs/news), alumni skills (via trends), and demand. Hyper-localize with your college name.")
        elif persona == "Startup":
            st.info("Monitor market shifts, competitor signals, and hiring as a proxy for demand.")
        else:
            st.info("Scan macro themes, hiring signals, and trendlines with drill-down analysis.")
        st.caption("Don’t worry — you can switch personas later.")
        if st.button("Continue →", type="primary"):
            st.session_state.onboarded = True
            st.experimental_rerun()
        return

    if persona == "Student":
        student_dashboard(live_toggle, auto_refresh, interval_sec)
    elif persona == "Startup":
        startup_dashboard(live_toggle, auto_refresh, interval_sec)
    else:
        investor_dashboard(live_toggle, auto_refresh, interval_sec)

# -----------------------------
# App entry
# -----------------------------
if st.session_state.page == "home":
    render_home(live_on=True, auto_enabled=False, interval_sec=60)
else:
    render_detail_page()
