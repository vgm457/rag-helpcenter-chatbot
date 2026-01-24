import os

import requests
import streamlit as st

# Config
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

st.set_page_config(page_title="RAG Helpcenter Chatbot", page_icon="💬", layout="centered")
st.title("💬 Helpcenter Chatbot")


# Sidebar
with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API base URL", API_BASE_URL)
    st.caption("Example: http://localhost:8000")
    if api_url != API_BASE_URL:
        API_BASE_URL = api_url
        CHAT_ENDPOINT = f"{API_BASE_URL}/chat"
        HEALTH_ENDPOINT = f"{API_BASE_URL}/health"

    if st.button("Check API health"):
        try:
            r = requests.get(HEALTH_ENDPOINT, timeout=5)
            st.success(f"Healthy ✅ ({r.status_code})")
        except Exception as e:
            st.error(f"Health check failed: {e}")

# Session state chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Optional: render sources under assistant messages
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f"- [{s['title']} — {s['section_heading']}]({s['url']}) "
                    )

# User input
user_text = st.chat_input("Ask a question about the help center docs…")


def call_chat_api(question: str):
    payload = {"question": question}
    r = requests.post(CHAT_ENDPOINT, json=payload, timeout=60)
    return r


if user_text:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = call_chat_api(user_text)
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data.get("answer", "")
                    sources = data.get("sources", [])
                    st.markdown(answer if answer else "_(empty answer)_")
                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.markdown(
                                    f"- [{s['title']} — {s['section_heading']}]({s['url']}) "
                                    f"(score: {s.get('score', 0):.3f})"
                                )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                else:
                    # Handle AppError JSON
                    try:
                        err = resp.json().get("error", {})
                        msg = f"**Error ({resp.status_code})**: {err.get('code', '')} — {err.get('message', '')}"
                        details = err.get("details")
                        if details:
                            msg += f"\n\nDetails: `{details}`"
                    except Exception:
                        msg = f"**Error ({resp.status_code})**: {resp.text}"

                    st.markdown(msg)
                    st.session_state.messages.append({"role": "assistant", "content": msg})
            except Exception as e:
                msg = f"**Request failed**: {e}"
                st.markdown(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})
