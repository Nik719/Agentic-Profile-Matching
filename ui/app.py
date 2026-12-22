"""Streamlit UI for the matching API. Layout and session state only: every HTTP call goes through
client.py. Needs API_URL and API_KEY in the environment; never the OpenRouter or Cohere keys.

    API_URL=http://localhost:8000 API_KEY=... streamlit run ui/app.py
"""
import os

import pandas as pd
import streamlit as st

from client import ApiClient, ApiError

SPINNER = "Working... a turn can take 1-2 minutes on the free tier."
MODES = ["hybrid", "semantic", "hybrid_rerank"]

st.set_page_config(page_title="Agentic Profile Matching", layout="wide")

API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "")
if not API_KEY:
    st.error("API_KEY is not set for the UI. Set it to the same value as the API's API_KEY.")
    st.stop()

try:
    client = ApiClient(API_URL, API_KEY)
except ApiError as error:
    st.error(error.message)
    st.stop()


def call(fn, *args, **kwargs):
    """Runs one API call; on failure shows a clear message (never a traceback) and returns None."""
    try:
        return fn(*args, **kwargs)
    except ApiError as error:
        st.error(error.message)
    except Exception as error:  # last resort: still no traceback in the page
        st.error(f"Unexpected error in the UI ({type(error).__name__}).")
    return None


@st.cache_data(ttl=300, show_spinner=False)
def sample_jds():
    return client.sample_jds()


def reset_session():
    for key in ("session_id", "requirements", "candidates", "history"):
        st.session_state.pop(key, None)


def store_result(data):
    st.session_state.requirements = data["requirements"]
    st.session_state.candidates = data["candidates"]


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("API")
    st.caption(API_URL)
    health = call(client.health)
    if health:
        st.success(f"Up: {health['indexed_resumes']} resumes indexed")
    if st.session_state.get("session_id"):
        st.caption(f"Session {st.session_state.session_id[:6]}…")

screening, explorer = st.tabs(["Screening", "Retrieval explorer"])

# ---------------------------------------------------------------- screening

with screening:
    jds = call(sample_jds) or []
    by_name = {jd["name"]: jd["text"] for jd in jds}

    def load_sample():
        name = st.session_state.sample_choice
        if name in by_name:
            st.session_state.jd_text = by_name[name]

    st.selectbox("Sample job description", ["(none)"] + list(by_name), key="sample_choice",
                 on_change=load_sample)
    jd_text = st.text_area("Job description", key="jd_text", height=220,
                           placeholder="Paste a job description or pick a sample above.")

    run_col, new_col, _ = st.columns([1, 1, 4])
    run = run_col.button("Run", type="primary", disabled=not jd_text.strip())
    if new_col.button("New session", disabled="session_id" not in st.session_state):
        if call(client.delete_session, st.session_state.session_id) is not None:
            reset_session()
            st.rerun()

    if run:
        if "session_id" in st.session_state:  # replacing a session frees its slot on the API
            call(client.delete_session, st.session_state.session_id)
            reset_session()
        with st.spinner(SPINNER):
            data = call(client.create_session, jd_text)
        if data:
            st.session_state.session_id = data["session_id"]
            st.session_state.history = []
            store_result(data)

    if "session_id" in st.session_state:
        req = st.session_state.requirements
        st.subheader("Requirements")
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Must-have**\n\n" + (", ".join(req["must_have_skills"]) or "none"))
        c2.markdown("**Nice-to-have**\n\n" + (", ".join(req["nice_to_have_skills"]) or "none"))
        c3.markdown(f"**Minimum experience**\n\n{req['min_years_experience']} years")

        candidates = st.session_state.candidates
        st.subheader(f"Candidates ({len(candidates)})")
        st.dataframe(pd.DataFrame([{
            "Rank": i,
            "Candidate": c["name"],
            "Score": c["score"],
            "Matched skills": ", ".join(c["matched_skills"]),
            "Verdict": (c.get("recommendation") or {}).get("recommendation") or "",
            "Confidence": (c.get("recommendation") or {}).get("confidence") or "",
        } for i, c in enumerate(candidates, start=1)]), hide_index=True, width="stretch")
        st.caption("Final verdicts are given for the top 5 candidates only.")

        for i, c in enumerate(candidates, start=1):
            with st.expander(f"{i}. {c['name']} ({c['score']}/100)"):
                st.markdown(c.get("report") or "_No report._")
                verdict = c.get("recommendation")
                if verdict:
                    st.markdown(f"**Verdict:** {verdict.get('recommendation')} "
                                f"(confidence: {verdict.get('confidence')})")
                    st.markdown(verdict.get("justification") or "")

        st.subheader("Follow-up")
        st.caption("Compare candidates, ask why one ranked higher, request interview questions, "
                   "or change the requirements (e.g. \"only 3+ years needed\").")
        for entry in st.session_state.history:
            with st.chat_message(entry["role"]):
                if entry.get("intent"):
                    st.caption(f"intent: {entry['intent']}")
                st.markdown(entry["content"])

        message = st.chat_input("Ask a follow-up question")
        if message:
            with st.chat_message("user"):
                st.markdown(message)
            with st.spinner(SPINNER):
                data = call(client.send_message, st.session_state.session_id, message)
            if data:
                st.session_state.history += [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": data["reply"], "intent": data["intent"]},
                ]
                store_result(data)
                st.rerun()

# ---------------------------------------------------------------- retrieval explorer

with explorer:
    st.caption("Runs retrieval and scoring only (POST /match): no LLM call.")
    with st.form("match"):
        query = st.text_area("Query", height=120, placeholder="e.g. Python backend developer with AWS")
        c1, c2, c3 = st.columns(3)
        mode = c1.selectbox("Mode", MODES)
        top_k = c2.slider("top_k", 1, 20, 10)
        min_years = c3.number_input("Minimum years", min_value=0, max_value=60, value=0, step=1)
        skills = st.text_input("Must-have skills (comma-separated, optional)")
        submitted = st.form_submit_button("Search", type="primary")

    if submitted:
        if not query.strip():
            st.error("Enter a query.")
        else:
            must_have = [s.strip() for s in skills.split(",") if s.strip()]
            with st.spinner("Searching..."):
                matches = call(client.match, query, mode=mode, top_k=top_k, min_years=int(min_years),
                               must_have_skills=must_have)
            if matches is not None:
                if not matches:
                    st.info("No candidates matched (the minimum years may filter everyone out).")
                else:
                    st.dataframe(pd.DataFrame([{
                        "Rank": i,
                        "Candidate": m["candidate_name"],
                        "hybrid score": m["match_score"],
                        "semantic_score": m.get("semantic_score"),
                        "keyword_score": m.get("keyword_score"),
                        "rerank_score": m.get("rerank_score"),
                        "Matched skills": ", ".join(m["matched_skills"]),
                        "Resume": m["resume_path"],
                    } for i, m in enumerate(matches, start=1)]), hide_index=True, width="stretch",
                        column_config={
                            "semantic_score": st.column_config.NumberColumn(format="%.1f"),
                            "keyword_score": st.column_config.NumberColumn(format="%.0f"),
                            "rerank_score": st.column_config.NumberColumn(format="%.3f"),
                        })
                    st.caption(
                        "Rows are in rank order. In hybrid_rerank mode the order follows rerank_score "
                        "(a cross-encoder over the top 15 hybrid results); the hybrid score is shown "
                        "for comparison. hybrid score = 0.6 × semantic + 0.4 × keyword when must-have "
                        "skills are given; without them, or in semantic mode, it is the semantic score.")
