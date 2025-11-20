# streamlit.py
# Streamlit front-end that sends a stable X-User-ID header each session so rate-limiter works.
# Uses st.cache_data for backend responses and provides small UI + TTS.

import streamlit as st
import requests
import os
import json
import uuid
from datetime import datetime
from typing import Optional

# Page config
st.set_page_config(page_title="Mental Health Assistant", layout="centered")
st.title("🧠 Mental Health Assistant (Streamlit)")
st.caption("Supportive AI insights — not medical advice.")

# Backend URL from env or default
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000/assess")

# Ensure we have a stable user id per browser session
if "user_id" not in st.session_state:
    # You can compose this from user info if you have auth; for local dev use a uuid
    st.session_state.user_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []

# UI Inputs
st.subheader("How are you feeling today?")
user_text = st.text_area("Describe your thoughts / feelings (confidential)", height=180, placeholder="I've been feeling anxious and tired...")

col1, col2 = st.columns([1,1])
with col1:
    analyze_btn = st.button("✨ Get Assessment")
with col2:
    clear_btn = st.button("🧹 Clear")

# Clear
if clear_btn:
    st.session_state.last_result = None
    st.rerun()

# cached call to backend
@st.cache_data(ttl=300)
def call_backend_cached(url: str, payload: dict, headers: dict, timeout: int = 20):
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        return resp.status_code, resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"text": resp.text}
    except Exception as e:
        return 520, {"error": str(e)}

# Handle analysis
if analyze_btn:
    if not user_text.strip():
        st.warning("Please write something before requesting an assessment.")
    else:
        # Build payload and headers
        payload = {"text": user_text}
        headers = {
            "Content-Type": "application/json",
            # Stable session header for rate-limiter (Option 1)
            "X-User-ID": st.session_state.user_id
        }

        with st.spinner("Contacting AI therapist..."):
            status, data = call_backend_cached(BACKEND_URL, payload, headers, timeout=25)

        if status == 200:
            result = data.get("result") or data.get("response") or data
            st.session_state.history.append({
                "ts": datetime.utcnow().isoformat() if "datetime" in globals() else str(datetime.now()),
                "input": user_text,
                "response": result
            })
            st.success("Assessment received.")
            st.subheader("💬 Assessment")
            st.write(result)
            st.session_state.last_result = result
        else:
            st.error(f"Backend error ({status}): {json.dumps(data)}")

# Show last result (persisted)
if st.session_state.get("last_result"):
    st.markdown("---")
    st.subheader("Last assessment")
    st.write(st.session_state.last_result)

# History viewer & exports
st.markdown("---")
st.subheader("📝 Recent assessments")
if st.session_state.history:
    for idx, item in enumerate(reversed(st.session_state.history[-10:]), 1):
        with st.expander(f"Entry #{idx}"):
            st.write("You:", item["input"])
            st.write("Assistant:", item["response"])
    st.download_button("📥 Download history JSON", data=json.dumps(st.session_state.history, indent=2), file_name="history.json", mime="application/json")
else:
    st.info("No assessments yet. Write something and press Get Assessment.")

# TTS (gTTS) optional playback for last result
try:
    from gtts import gTTS
    import io
    if st.session_state.get("last_result"):
        if st.button("🔊 Listen to last assessment"):
            try:
                tts = gTTS(str(st.session_state.last_result))
                buf = io.BytesIO()
                tts.write_to_fp(buf)
                st.audio(buf.getvalue(), format='audio/mp3')
            except Exception as e:
                st.error(f"TTS failed: {e}")
except Exception:
    # gTTS not installed — ignore
    pass

# Small note
st.markdown("---")
st.caption("This tool is for supportive conversation. For emergencies contact local services.")