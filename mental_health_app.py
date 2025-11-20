import streamlit as st
import requests
import json
import os
from datetime import datetime, timedelta

# Optional / heavy dependencies will be imported lazily with fallbacks
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from gtts import gTTS
    import io
except Exception:
    gTTS = None
    io = None

# Transformer (sentiment)
try:
    from transformers import pipeline
    transformer_sentiment = pipeline('sentiment-analysis')
except Exception:
    transformer_sentiment = None

# Database libs
try:
    from pymongo import MongoClient
except Exception:
    MongoClient = None

try:
    from sqlalchemy import create_engine, MetaData, Table, Column, Integer, Text, DateTime
except Exception:
    create_engine = None

# Auth libs
try:
    import jwt
    from passlib.context import CryptContext
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
except Exception:
    jwt = None
    pwd_context = None

# Plotly for nicer charts
try:
    import plotly.graph_objects as go
except Exception:
    go = None

# -------------------------------------------------------------
# App configuration
# -------------------------------------------------------------
st.set_page_config(page_title="Advanced Mental Health Assistant", layout="wide")

APP_TITLE = "🧠 Advanced Mental Health Assistant"
BACKEND_URL = os.getenv('BACKEND_URL', 'http://127.0.0.1:8000/assess')
MONGO_URI = os.getenv('MONGO_URI')
POSTGRES_URL = os.getenv('POSTGRES_URL')
JWT_SECRET = os.getenv('JWT_SECRET', 'change_this_secret')

st.title(APP_TITLE)
st.caption("Supportive AI assistant for emotional check-ins. This is not medical advice.")

# -------------------------------------------------------------
# Session state defaults
# -------------------------------------------------------------
if 'history' not in st.session_state:
    st.session_state.history = []
if 'last_result' not in st.session_state:
    st.session_state.last_result = None
if 'user' not in st.session_state:
    st.session_state.user = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'dark' not in st.session_state:
    st.session_state.dark = False

# -------------------------------------------------------------
# Custom CSS / Theme + Responsive tweaks
# -------------------------------------------------------------
CUSTOM_CSS = """
<style>
:root{--accent:#7c3aed;--bg:#0f172a;--card:#0b1220}
[data-testid='stApp'] { font-family: Inter, sans-serif; }
.header { display:flex; align-items:center; gap:12px; }
.card { background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-radius:12px; padding:16px; box-shadow: 0 6px 18px rgba(2,6,23,0.6); }
.animated-gradient { background: linear-gradient(270deg, #1e293b, #0f172a, #0b1220); background-size: 600% 600%; animation: Gradient 10s ease infinite; }
@keyframes Gradient { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@media (max-width: 600px) { .card { padding:12px; border-radius:8px } }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Dark-mode toggle (persisted) – purely cosmetic
with st.sidebar:
    st.header("Preferences")
    if st.button("🌙 Toggle Dark Mode"):
        st.session_state.dark = not st.session_state.dark
    st.write(" ")
    st.markdown("**Data storage**")
    st.write(f"MongoDB URI set: {'Yes' if MONGO_URI else 'No'}")
    st.write(f"Postgres URL set: {'Yes' if POSTGRES_URL else 'No'}")

if st.session_state.dark:
    st.markdown("<div class='animated-gradient' style='padding:12px;border-radius:10px'> </div>", unsafe_allow_html=True)

# -------------------------------------------------------------
# Authentication (simple signup/login using in-memory or DB)
# -------------------------------------------------------------
st.markdown('---')
st.subheader('🔐 User Authentication')
col1, col2 = st.columns(2)
with col1:
    su_user = st.text_input('Sign up - username', key='su_user')
    su_pass = st.text_input('Sign up - password', type='password', key='su_pass')
    if st.button('Sign up'):
        if not su_user or not su_pass:
            st.error('Provide username and password')
        else:
            # very small in-memory user store; recommend DB in production
            if 'users' not in st.session_state:
                st.session_state.users = {}
            if su_user in st.session_state.users:
                st.warning('User exists')
            else:
                if pwd_context:
                    hashed = pwd_context.hash(su_pass)
                else:
                    # fallback simple hash
                    import hashlib
                    hashed = hashlib.sha256((su_pass + 'static_salt').encode()).hexdigest()
                st.session_state.users[su_user] = {'password': hashed}
                st.success('User created (in-memory).')
with col2:
    li_user = st.text_input('Login - username', key='li_user')
    li_pass = st.text_input('Login - password', type='password', key='li_pass')
    if st.button('Login'):
        userrec = st.session_state.get('users', {}).get(li_user)
        if not userrec:
            st.error('User not found')
        else:
            ok = False
            if pwd_context:
                ok = pwd_context.verify(li_pass, userrec['password'])
            else:
                import hashlib
                ok = hashlib.sha256((li_pass + 'static_salt').encode()).hexdigest() == userrec['password']
            if ok:
                st.session_state.user = li_user
                # issue a token (in-memory)
                if jwt:
                    token = jwt.encode({'sub': li_user, 'exp': datetime.utcnow() + timedelta(days=1)}, JWT_SECRET, algorithm='HS256')
                    st.session_state.token = token
                st.success(f'Logged in as {li_user}')
            else:
                st.error('Invalid credentials')

if st.session_state.user:
    st.info(f"Signed in as **{st.session_state.user}**")

# -------------------------------------------------------------
# Main layout: two columns — left input/chat, right dashboard
# -------------------------------------------------------------
left, right = st.columns([2, 1])

with left:
    st.header('💬 Chat / One-shot Assessment')
    mode = st.radio('Mode', ['One-shot Assessment', 'Chatbot (multi-turn)'])

    if mode == 'One-shot Assessment':
        user_input = st.text_area('Describe how you feel', height=180, key='one_text')
        submit = st.button('Analyze', key='analyze')
        if submit:
            if not user_input.strip():
                st.error('Please write something')
            else:
                with st.spinner('Contacting backend...'):
                    try:
                        r = requests.post(BACKEND_URL, json={'text': user_input}, timeout=20)
                        res = r.json()
                    except Exception as e:
                        res = {'error': str(e)}
                st.session_state.last_result = res
                st.session_state.history.append({'timestamp': datetime.utcnow().isoformat(), 'input': user_input, 'response': res, 'user': st.session_state.user})
                st.rerun()

        if st.session_state.last_result:
            st.subheader('📝 Assessment Result')
            st.write(st.session_state.last_result)
            # TTS if available
            if gTTS and io:
                try:
                    tts = gTTS(json.dumps(st.session_state.last_result), lang='en')
                    buf = io.BytesIO()
                    tts.write_to_fp(buf)
                    st.audio(buf.getvalue(), format='audio/mp3')
                except Exception:
                    pass

    else:  # Chatbot mode
        st.subheader('🤖 Chatbot')
        chat_input = st.text_input('Say something to the assistant', key='chat_input')
        if st.button('Send', key='chat_send') and chat_input:
            # push to chat history
            st.session_state.chat_history.append({'role': 'user', 'text': chat_input})
            # call backend or external provider for multi-turn reply
            try:
                # if backend supports multi-turn, send history
                r = requests.post(BACKEND_URL, json={'chat_history': st.session_state.chat_history}, timeout=25)
                reply = r.json()
            except Exception as e:
                reply = {'error': str(e)}
            st.session_state.chat_history.append({'role': 'assistant', 'text': reply})
            # save summary to history
            st.session_state.history.append({'timestamp': datetime.utcnow().isoformat(), 'input': chat_input, 'response': reply, 'user': st.session_state.user})
            st.rerun()

        # render chat turns
        for turn in st.session_state.chat_history[-10:]:
            if turn['role'] == 'user':
                st.markdown(f"**You:** {turn['text']}")
            else:
                st.markdown(f"**Assistant:** {turn['text']}")

with right:
    st.header('📊 Dashboard Analytics')
    st.write('Quick stats and visualizations from your session')

    if st.session_state.history:
        texts = [h['input'] for h in st.session_state.history]
        counts = len(texts)
        avg_words = sum(len(t.split()) for t in texts) / counts
        st.metric('Total assessments', counts)
        st.metric('Avg words per input', f"{avg_words:.1f}")

        # top words
        from collections import Counter
        words = Counter(' '.join(texts).lower().split())
        top = words.most_common(8)
        st.write('Top words used:')
        st.write(top)

        # transformer sentiment over time
        if transformer_sentiment:
            try:
                sent_scores = []
                for h in st.session_state.history:
                    s = transformer_sentiment(h['input'][:512])
                    if isinstance(s, list) and s:
                        lab = s[0].get('label', '')
                        sc = s[0].get('score', 0)
                        val = sc if lab.lower().startswith('pos') else -sc
                    else:
                        val = 0
                    sent_scores.append(val)
                if go:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(y=sent_scores, mode='lines+markers', name='Sentiment'))
                    fig.update_layout(title='Transformer Sentiment Over Time', yaxis_title='Score')
                    st.plotly_chart(fig, use_container_width=True)
                elif plt:
                    fig, ax = plt.subplots()
                    ax.plot(sent_scores)
                    ax.set_title('Transformer Sentiment Over Time')
                    st.pyplot(fig)
            except Exception:
                st.write('Transformer sentiment failed (see logs)')
        else:
            st.info('Transformer not installed — install `transformers` to enable advanced sentiment charts')

    else:
        st.info('No history yet — submit an assessment to populate analytics')

    # DB save widgets (dry-run unless env vars set)
    st.markdown('---')
    st.subheader('📦 Persist Data')
    db_choice = st.selectbox('Save history to', ['None', 'MongoDB', 'PostgreSQL'])
    if st.button('Save now'):
        if db_choice == 'MongoDB' and MONGO_URI and MongoClient:
            try:
                client = MongoClient(MONGO_URI)
                db = client.get_database('mental_app')
                coll = db.get_collection('assessments')
                for h in st.session_state.history:
                    coll.insert_one(h)
                st.success('Saved to MongoDB')
            except Exception as e:
                st.error(f'Mongo save error: {e}')
        elif db_choice == 'PostgreSQL' and POSTGRES_URL and create_engine:
            try:
                engine = create_engine(POSTGRES_URL)
                meta = MetaData()
                assessments = Table('assessments', meta,
                                    Column('id', Integer, primary_key=True),
                                    Column('input_text', Text),
                                    Column('response', Text),
                                    Column('created_at', DateTime))
                meta.create_all(engine)
                with engine.connect() as conn:
                    for h in st.session_state.history:
                        conn.execute(assessments.insert().values(input_text=h['input'], response=json.dumps(h['response']), created_at=datetime.utcnow()))
                st.success('Saved to Postgres')
            except Exception as e:
                st.error(f'Postgres save error: {e}')
        else:
            st.warning('DB not configured or missing libraries')

# -------------------------------------------------------------
# History viewer + exports
# -------------------------------------------------------------
st.markdown('---')
st.subheader('📝 Recent assessments & export')
for h in reversed(st.session_state.history[-10:]):
    with st.expander(h.get('timestamp', '')):
        st.write('User:', h.get('user'))
        st.write('Input:', h.get('input'))
        st.write('Response:')
        st.write(h.get('response'))

if st.session_state.history:
    st.download_button('📥 Download history JSON', data=json.dumps(st.session_state.history, indent=2), file_name='history.json', mime='application/json')

# -------------------------------------------------------------
# Final notes and guidance
# -------------------------------------------------------------
st.markdown('---')
st.caption("""
Notes:
- Many features are optional and require extra packages (transformers, pymongo, sqlalchemy, passlib, pyjwt).
- For production, replace in-memory user store with a secure DB and rotate JWT secrets.
- Ensure BACKEND_URL points to your assessment service that can handle one-shot and multi-turn requests.
""")
