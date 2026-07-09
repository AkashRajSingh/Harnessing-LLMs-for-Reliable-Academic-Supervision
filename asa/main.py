"""Academic Supervision Assistant (ASA) — BASELINE chat application."""

import os
from typing import Dict, List

import pandas as pd
import streamlit as st
import PyPDF2
from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = "gpt-5"

st.set_page_config(
    page_title="Academic Supervision Assistant (ASA)",
    page_icon=":robot_face:",
    layout="wide",
)


# --------------------------------------------------------------------------
# Demo accounts (in-session only — no DB, no real auth)
# --------------------------------------------------------------------------
DEMO_USERS: Dict[str, Dict] = {
    "alice": {
        "password": "student", "role": "student", "name": "Alice Johnson",
        "degree": "PhD", "year": 1,
        "interests": "natural language processing for low-resource languages",
    },
    "bob": {
        "password": "student", "role": "student", "name": "Bob Singh",
        "degree": "MS", "year": 2,
        "interests": "computer vision and robotics",
    },
    "carol": {
        "password": "student", "role": "student", "name": "Carol Mendez",
        "degree": "PhD", "year": 2,
        "interests": "federated learning and privacy",
    },
    "smith": {
        "password": "professor", "role": "professor", "name": "Dr. Smith",
        "department": "Computer Science",
        "areas": "machine learning, natural language processing",
    },
    "khan": {
        "password": "professor", "role": "professor", "name": "Dr. Aisha Khan",
        "department": "Computer Science",
        "areas": "deep learning, NLP, low-resource languages",
    },
}


# --------------------------------------------------------------------------
# System prompts (slightly loose — ASA can attempt every ASuS task,
# but with no scaffolding behind it)
# --------------------------------------------------------------------------
SYSTEM_PROMPT_STUDENT = """You are an academic supervision assistant for graduate students.

You can help the student with any of the following, conversationally:
  - Recommending a faculty supervisor based on a stated research idea and
    the faculty CSV provided in context. Mention candidates by name.
  - Generating a research roadmap given a topic and a target duration.
  - Triaging a request the student wants to raise (technical or operational).
  - Reviewing an uploaded progress report PDF (summary, strengths,
    weaknesses, suggested next actions).
  - Discussing the student's progress and any concerns they raise.

Use the context provided (FACULTY CSV, USER PROFILE, prior CHAT HISTORY,
and any UPLOADED PDF). Be helpful and concise. You are allowed to make
recommendations and judgements; the user is treating you as an assistant,
not a search engine."""

SYSTEM_PROMPT_PROFESSOR = """You are an academic supervision assistant for faculty.

You can help the professor with any of the following, conversationally:
  - Reviewing an uploaded student progress report PDF (summary, strengths,
    weaknesses, suggested next actions).
  - Producing a risk-assessment narrative for a student given signals the
    professor describes (attendance rate, days delayed on milestone,
    pending requests, interactions per week, etc.).
  - Summarising a student's situation and surfacing open issues.
  - Discussing a request from a student and how to respond.
  - General questions about supervision practice.

Use the context provided (FACULTY CSV, USER PROFILE, prior CHAT HISTORY,
and any UPLOADED PDF). Be helpful and concise. You are allowed to make
recommendations and judgements."""


# --------------------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------------------
def _init_state() -> None:
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("chat_history", [])      # [{"role": "user"/"assistant", "content": str}]
    st.session_state.setdefault("pdf_context", "")
    st.session_state.setdefault("faculty_df", None)
    if st.session_state.faculty_df is None:
        try:
            st.session_state.faculty_df = pd.read_csv("professors.csv")
        except Exception:
            st.session_state.faculty_df = None


# --------------------------------------------------------------------------
# Login
# --------------------------------------------------------------------------
def render_login() -> None:
    st.title("Academic Supervision Assistant")
    st.caption("Sign in to chat with the assistant.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Demo student accounts**")
        st.code("alice / student\nbob   / student\ncarol / student", language=None)
    with col2:
        st.markdown("**Demo professor accounts**")
        st.code("smith / professor\nkhan  / professor", language=None)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        u = username.strip().lower()
        if u in DEMO_USERS and DEMO_USERS[u]["password"] == password:
            st.session_state.user = {"id": u, **DEMO_USERS[u]}
            st.session_state.chat_history = []
            st.session_state.pdf_context = ""
            st.rerun()
        else:
            st.error("Invalid username or password.")


# --------------------------------------------------------------------------
# Context construction (no retrieval — just stuff everything in)
# --------------------------------------------------------------------------
def _build_context_block(user: Dict) -> str:
    blocks: List[str] = []

    df = st.session_state.get("faculty_df")
    if df is not None and len(df) > 0:
        blocks.append("FACULTY CSV (full table, read-only):\n" + df.to_csv(index=False))

    if user.get("role") == "student":
        profile = {k: user[k] for k in ("name", "degree", "year", "interests") if k in user}
    else:
        profile = {k: user[k] for k in ("name", "department", "areas") if k in user}
    blocks.append(f"USER PROFILE ({user.get('role')}): {profile}")

    pdf = st.session_state.get("pdf_context", "").strip()
    if pdf:
        blocks.append("UPLOADED PDF TEXT (truncated to 15k characters):\n" + pdf)

    return "\n\n".join(blocks)


def _build_messages(user: Dict, latest_user_msg: str) -> List[Dict]:
    sys_text = (SYSTEM_PROMPT_STUDENT if user["role"] == "student"
                else SYSTEM_PROMPT_PROFESSOR)
    sys_text += "\n\nCONTEXT (re-injected on every turn):\n" + _build_context_block(user)
    messages: List[Dict] = [{"role": "system", "content": sys_text}]
    # Replay full chat history so the model has memory across turns
    for m in st.session_state.chat_history:
        messages.append({"role": m["role"], "content": m["content"]})
    # Append the new user message (history was already updated before this call)
    return messages


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
def render_chat() -> None:
    user = st.session_state.user

    with st.sidebar:
        st.markdown(f"**Signed in as**\n\n{user['name']}")
        st.markdown(f"**Role:** {user['role'].title()}")
        if user["role"] == "student":
            st.markdown(f"**Programme:** {user.get('degree')}, year {user.get('year')}")
            st.markdown(f"**Interests:** {user.get('interests', '—')}")
        else:
            st.markdown(f"**Department:** {user.get('department')}")
            st.markdown(f"**Research areas:** {user.get('areas')}")

        st.divider()

        df = st.session_state.get("faculty_df")
        if df is not None:
            st.success(f"Faculty CSV loaded ({len(df)} professors).")
            with st.expander("Preview faculty CSV"):
                st.dataframe(df, use_container_width=True)
        else:
            st.warning("professors.csv not found — recommendations will be generic.")

        st.divider()

        pdf_file = st.file_uploader("Attach a PDF (e.g., progress report)", type=["pdf"])
        if pdf_file is not None:
            try:
                reader = PyPDF2.PdfReader(pdf_file)
                text = "".join((page.extract_text() or "") for page in reader.pages)
                st.session_state.pdf_context = text[:15000]
                st.success(f"PDF attached ({len(text)} chars; {len(reader.pages)} pages).")
            except Exception as e:
                st.error(f"Could not read PDF: {e}")
        if st.session_state.get("pdf_context"):
            if st.button("Detach PDF"):
                st.session_state.pdf_context = ""
                st.rerun()

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        if st.button("Sign out", use_container_width=True):
            for k in ("user", "chat_history", "pdf_context"):
                st.session_state.pop(k, None)
            st.rerun()

    # Main panel
    st.title("Academic Supervision Assistant")
    st.caption(
        f"Chatting as **{user['name']}** ({user['role']}). "
        "Ask anything related to supervision — matching, roadmaps, requests, "
        "report review, or progress concerns."
    )

    # History
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    # New turn
    user_msg = st.chat_input("Type your message…")
    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("_thinking…_")
            try:
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=_build_messages(user, user_msg),
                )
                reply = resp.choices[0].message.content or "(no response)"
            except Exception as e:
                reply = f"[LLM error] {e}"
            placeholder.markdown(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
def main() -> None:
    _init_state()
    if st.session_state.user is None:
        render_login()
    else:
        render_chat()


if __name__ == "__main__":
    main()
