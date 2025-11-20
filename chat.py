from dotenv import load_dotenv
import streamlit as st
import os
import logging
import time
import google.generativeai as genai
from typing import Generator, List, Dict, Any

# ---------- Configuration & logging ----------
load_dotenv()
logging.basicConfig(level=logging.INFO)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    logging.warning("GOOGLE_API_KEY not found in environment. The app will show an error in UI.")
else:
    genai.configure(api_key=GOOGLE_API_KEY)

# ---------- Helpers ----------

def _ensure_session():
    """Ensure we have a model/chat & history in Streamlit session state."""
    if "model_name" not in st.session_state:
        st.session_state.model_name = "gemini-2.5-flash"
    if "model_obj" not in st.session_state and GOOGLE_API_KEY:
        st.session_state.model_obj = genai.GenerativeModel(st.session_state.model_name)
    if "chat" not in st.session_state and GOOGLE_API_KEY:
        # start_chat returns a chat object we can reuse; keep history in session_state for persistence
        try:
            st.session_state.chat = st.session_state.model_obj.start_chat(history=[])
        except Exception as e:
            logging.exception("Failed to start chat: %s", e)
            st.session_state.chat = None
    if "history" not in st.session_state:
        st.session_state.history = []  # list of {"role": "user"/"assistant", "text": str}


def stream_gemini_response(chat, prompt: str) -> Generator[str, None, None]:
    """
    Sends a message to Gemini chat and streams back text chunks as they arrive.
    This generator yields partial strings (chunks of assistant output).
    If streaming isn't supported or an error occurs, it falls back to a single response.
    """
    try:
        # send_message(..., stream=True) is expected to return an iterator over events/chunks.
        stream = chat.send_message(prompt, stream=True)
        for chunk in stream:
            # some chunk objects expose `.text`, others may expose `content` — handle robustly
            text = getattr(chunk, "text", None) or getattr(chunk, "content", None) or str(chunk)
            yield text
    except Exception:
        # Fallback: non-streaming single response
        try:
            resp = chat.send_message(prompt, stream=False)
            text = getattr(resp, "text", None) or getattr(resp, "content", None) or str(resp)
            yield text
        except Exception as e:
            logging.exception("Error getting response from Gemini: %s", e)
            yield "(Error contacting Gemini API - see logs)"


# ---------- Streamlit UI ----------

st.set_page_config(page_title="Gemini Q&A (Streamlit)", layout="wide")
st.title("Gemini Q&A — Streamlit Demo")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    st.markdown("Make sure `GOOGLE_API_KEY` is set in your `.env` file.")
    model_name = st.text_input("Model name", value=st.session_state.get("model_name", "gemini-2.5-flash"))
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
    clear_history_btn = st.button("Clear chat history")

if clear_history_btn:
    st.session_state.history = []
    # restart chat object to clear server-side history if needed
    if "model_obj" in st.session_state:
        try:
            st.session_state.chat = st.session_state.model_obj.start_chat(history=[])
        except Exception:
            st.session_state.chat = None

# Show warning in UI if API key is missing
if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found. Create a `.env` with GOOGLE_API_KEY and restart the app.")
    st.stop()

# Update model if user changed it
if model_name != st.session_state.get("model_name"):
    st.session_state.model_name = model_name
    st.session_state.model_obj = genai.GenerativeModel(model_name)
    st.session_state.chat = st.session_state.model_obj.start_chat(history=st.session_state.get("history", []))

_ensure_session()

# Main input area
col1, col2 = st.columns([3, 1])
with col1:
    user_input = st.text_area("Ask a question", height=120)
    submit = st.button("Send")
with col2:
    st.write("\n")
    st.write("\n")
    st.write("Controls")
    st.write(f"Model: **{st.session_state.model_name}**")
    st.write(f"Temperate: **{temperature}**")

# Display chat history
st.subheader("Chat")
chat_container = st.container()


def _render_history():
    with chat_container:
        for msg in st.session_state.history:
            role = msg.get("role")
            text = msg.get("text")
            if role == "user":
                st.markdown(f"**You:** {text}")
            else:
                st.markdown(f"**Assistant:** {text}")

_render_history()

# When the user submits a question
if submit and user_input:
    # append the user message to history and show immediately
    st.session_state.history.append({"role": "user", "text": user_input})
    # show placeholder for streaming assistant response
    assistant_placeholder = chat_container.empty()

    # Ensure chat object exists
    if not st.session_state.get("chat"):
        st.session_state.chat = st.session_state.model_obj.start_chat(history=st.session_state.get("history", []))

    # Stream response and update UI as chunks arrive
    partial_response = ""
    try:
        for chunk in stream_gemini_response(st.session_state.chat, user_input):
            # Concatenate partial chunks and update the placeholder
            partial_response += chunk
            assistant_placeholder.markdown(f"**Assistant:** {partial_response}")
            # small sleep to keep UI responsive for very fast streams
            time.sleep(0.01)
    except Exception as e:
        logging.exception("Streaming error: %s", e)
        assistant_placeholder.markdown("**Assistant:** (error while streaming response)")

    # Save final assistant reply to history
    st.session_state.history.append({"role": "assistant", "text": partial_response})

    # Rerender full history (keeps formatting consistent)
    _render_history()

# Footer / usage hints
st.markdown("---")
st.caption("Tips: use the Clear chat history button to reset. Keep your API key secret.")

# Run instructions printed to logs (helpful while developing)
logging.info("Streamlit Gemini Q&A app is ready.")
