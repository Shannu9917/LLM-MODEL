import streamlit as st
import requests

st.set_page_config(page_title="Mental Health Assessment")

# Prevent multiple calls
if "last_output" not in st.session_state:
    st.session_state.last_output = None

st.title("🧠 Mental Health Assessment Assistant")

text = st.text_area("Describe your feeling:", height=200)

if st.button("Submit"):
    if not text.strip():
        st.error("Please enter something.")
    else:
        try:
            with st.spinner("Thinking..."):
                res = requests.post("http://127.0.0.1:8000/assess",
                                    json={"text": text},
                                    timeout=20)
                st.session_state.last_output = res.json()
        except Exception as e:
            st.error(f"Error: {e}")

if st.session_state.last_output:
    st.subheader("Result:")
    st.write(st.session_state.last_output)