"""Web UI for the Talent Market Scout agent (Streamlit).

Run locally:   streamlit run streamlit_app.py
Deployed on:   Streamlit Community Cloud. Keys come from the app's Secrets, never from the code.
"""
import json
import os
import sys
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

KEY_NAMES = ["GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"]


def load_secrets_into_env():
    """Copy keys from Streamlit Secrets (cloud) or from the environment (local)."""
    for name in KEY_NAMES:
        if os.environ.get(name):
            continue
        try:
            if name in st.secrets:
                os.environ[name] = str(st.secrets[name])
        except Exception:
            pass  # no secrets file on this machine; the environment is used instead


load_secrets_into_env()
os.environ.setdefault("LLM_PROVIDER", "google" if os.environ.get("GOOGLE_API_KEY") else "anthropic")
os.environ.setdefault("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(page_title="Talent Market Scout", page_icon="📊", layout="wide")
st.title("Talent Market Scout")
st.caption(
    "Enter a role and a location. If the request is unclear, the agent asks you a question first. "
    "It then fetches real job postings from Adzuna and writes a market brief."
)

# Check keys before importing the agent (the LLM client is created at import time).
llm_key = "GOOGLE_API_KEY" if os.environ["LLM_PROVIDER"] == "google" else "ANTHROPIC_API_KEY"
missing = [k for k in (llm_key, "ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not os.environ.get(k)]
if missing:
    st.error(
        "Missing keys: " + ", ".join(missing) + ". "
        "Add them in the app's Secrets (Streamlit Cloud) or in a .env file (local)."
    )
    st.stop()

import scout_agent as sa  # noqa: E402
from langgraph.types import Command  # noqa: E402

COUNTRIES = {
    "India (Adzuna: in)": "in",
    "United States (Adzuna: us)": "us",
    "United Kingdom (Adzuna: gb)": "gb",
}

for key, default in (("thread_id", None), ("questions", None), ("brief", None)):
    st.session_state.setdefault(key, default)


def handle(result):
    """Store either the pause questions or the finished brief."""
    if "__interrupt__" in result:
        st.session_state.questions = result["__interrupt__"][0].value["questions"]
        st.session_state.brief = None
    else:
        st.session_state.brief = result["brief"]
        st.session_state.questions = None


with st.form("request"):
    role = st.text_input("Role", placeholder="e.g. Data Analyst", key="role")
    location = st.text_input("Location", placeholder="e.g. Bangalore", key="location")
    country_label = st.selectbox("Job market", list(COUNTRIES), key="country")
    details = st.text_input("Optional details", placeholder="e.g. Senior, remote, INR", key="details")
    submitted = st.form_submit_button("Build market brief")

if submitted:
    if not role.strip() or not location.strip():
        st.warning("Please enter both a role and a location.")
    else:
        sa.ADZUNA_COUNTRY = COUNTRIES[country_label]
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.questions = None
        st.session_state.brief = None
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Searching postings and analysing the market..."):
            result = sa.graph.invoke(
                {"role": role.strip(), "location": location.strip(), "details": details.strip()},
                config,
            )
        handle(result)

if st.session_state.questions:
    st.info("The request needs a bit more detail before I search. Answer in one line.")
    for i, question in enumerate(st.session_state.questions, 1):
        st.write(f"{i}. {question}")
    with st.form("clarify"):
        answer = st.text_input("Your answer", placeholder="e.g. Software engineer; whole state of Texas, full-time", key="answer")
        continued = st.form_submit_button("Continue")
    if continued:
        if not answer.strip():
            st.warning("Please type an answer before continuing.")
        else:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            with st.spinner("Searching postings and analysing the market..."):
                result = sa.graph.invoke(Command(resume=answer.strip()), config)
            handle(result)

if st.session_state.brief:
    brief = st.session_state.brief
    st.markdown(sa.to_markdown(brief))
    left, right = st.columns(2)
    left.download_button(
        "Download brief.json", json.dumps(brief, indent=2, ensure_ascii=False),
        file_name="brief.json", mime="application/json",
    )
    right.download_button(
        "Download brief.md", sa.to_markdown(brief),
        file_name="brief.md", mime="text/markdown",
    )

st.divider()
st.caption(
    "Uses a free Adzuna test key (limited calls) and a Gemini key. Each request calls both APIs."
)
