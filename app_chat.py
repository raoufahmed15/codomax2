# ──────────────────────────────────────────────────────────────
# AI Tutor Chat — Streamlit edition          (Key Objective 4)
# LLM APIs & Application Development · milestone deliverable
#
# Features: user input, streamed AI responses, full chat history,
# custom instructions (system prompt), model/temperature/max_tokens
# controls, history capping, error handling, session cost estimate.
#
# Setup
#   pip install streamlit openai python-dotenv
#   create a .env file next to this script:
#       GROQ_API_KEY=gsk_...your-key...
# Run
#   streamlit run app_chat.py   →  http://localhost:8501
# ──────────────────────────────────────────────────────────────
import os

import streamlit as st
from dotenv import load_dotenv
from openai import (APIConnectionError, AuthenticationError,
                    BadRequestError, OpenAI, RateLimitError)
from streamlit.errors import StreamlitSecretNotFoundError

st.set_page_config(page_title="AI Tutor Chat", page_icon="💬")
load_dotenv()                                   # reads .env → environment variables
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except StreamlitSecretNotFoundError:
        api_key = None

if not api_key:
    st.error("Set `GROQ_API_KEY` in Streamlit Cloud under Manage app > Settings > Secrets.")
    st.stop()

client = OpenAI(
    api_key=api_key,                            # never hardcode keys
    base_url="https://api.groq.com/openai/v1",  # Groq speaks the OpenAI dialect
)

# Verified Groq prices per 1M tokens (Dec 2026) — check console.groq.com/docs/models
PRICES = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

st.title("AI Tutor Chat")
st.caption("LLM APIs & Application Development · milestone app")

# ── Sidebar: custom instructions + parameters ───────────────────
with st.sidebar:
    st.header("Settings")
    system_prompt = st.text_area(
        "Custom instructions (system prompt)",
        "You are a friendly tutor. Keep answers short and clear.",
    )
    model = st.selectbox(
        "Model",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        help="70B = flagship quality · 8B = fastest & cheapest",
    )
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.number_input("Max tokens (cost brake)", 50, 2000, 400, step=50)
    cap_history = st.checkbox("Send only the last 10 turns (saves tokens)", value=True)

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.usage = {"tin": 0, "tout": 0}
        st.rerun()

    usage = st.session_state.setdefault("usage", {"tin": 0, "tout": 0})
    st.divider()
    st.markdown(f"**Tokens** — input {usage['tin']:,} · output {usage['tout']:,}")
    if model in PRICES:
        pin, pout = PRICES[model]
        cost = usage["tin"] / 1e6 * pin + usage["tout"] / 1e6 * pout
        st.metric("Session cost (estimate)", f"${cost:.4f}")

# ── Session state = the chat history that survives reruns ───────
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:              # redraw all bubbles
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ── User input → API call with streaming ────────────────────────
prompt = st.chat_input("Ask me anything…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = (st.session_state.messages[-10:]
               if cap_history else st.session_state.messages)
    api_messages = [{"role": "system", "content": system_prompt}] + history

    usage_box = {}

    def delta_stream():
        """Yield content deltas; capture the usage chunk at stream end."""
        for chunk in stream:
            u = getattr(chunk, "usage", None)
            if u:
                usage_box["tin"] = u.prompt_tokens
                usage_box["tout"] = u.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    with st.chat_message("assistant"):
        reply = None
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            reply = st.write_stream(delta_stream())   # tokens appear live
        except RateLimitError:
            st.error("429 — rate limited. Wait a moment and try again "
                     "(the free tier allows ~30 requests/min).")
        except AuthenticationError:
            st.error("401 — invalid API key. Check GROQ_API_KEY in your .env file.")
        except APIConnectionError:
            st.error("Network error — cannot reach api.groq.com. Check your connection.")
        except BadRequestError as e:
            st.error(f"400 — bad request: {e}")

    if reply:
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.usage["tin"] += usage_box.get("tin", 0)
        st.session_state.usage["tout"] += usage_box.get("tout", 0)
        st.rerun()
