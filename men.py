# men.py
# Advanced Mental Health Backend (FastAPI) — rate limit keyed by X-User-ID header (Option 1)
# - No Mongo
# - Redis optional (not required)
# - Retry, timeout, rate-limiter with Stable key
# - Automatic IP extraction fallback

import os
import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import List, Optional, Dict, Callable

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Rate limiter (slowapi)
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

# LLM client (groq)
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ----------------------------
# Config
# ----------------------------
GROQ_KEY = os.getenv("GROQ_API_KEY")
DEFAULT_RATE = os.getenv("RATE_LIMIT", "5/minute")
GROQ_TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "20"))  # seconds
GROQ_RETRIES = int(os.getenv("GROQ_RETRIES", "3"))
MEMORY_TURNS = int(os.getenv("MEMORY_TURNS", "20"))

# ----------------------------
# Logging
# ----------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("men_backend")

# ----------------------------
# Groq client
# ----------------------------
if not GROQ_KEY:
    logger.warning("GROQ_API_KEY not set — backend will fail when calling LLM.")
groq_client = Groq(api_key=GROQ_KEY) if GROQ_KEY else None

# ----------------------------
# Optional: Redis (example only). Not required.
# ----------------------------
try:
    import redis as redis_lib
    REDIS_URL = os.getenv("REDIS_URL")
    redis_client = redis_lib.from_url(REDIS_URL, decode_responses=True) if REDIS_URL else None
except Exception:
    redis_client = None

# ----------------------------
# Rate limiter key function (Option 1: prefer X-User-ID header)
# ----------------------------
def extract_client_ip_from_request(request: Request) -> str:
    """
    Robust IP extraction:
    1) X-Forwarded-For header (first item)
    2) X-Real-IP
    3) request.client.host fallback
    """
    # Try X-User-IP headers first (if proxies set them)
    xff = request.headers.get("X-Forwarded-For")
    if xff:
        # X-Forwarded-For can contain a list of IPs, take first
        return xff.split(",")[0].strip()

    xr = request.headers.get("X-Real-IP")
    if xr:
        return xr.strip()

    # Fallback to request.client
    try:
        host = request.client.host
        return host or "unknown"
    except Exception:
        return "unknown"


def rate_limit_key(request: Request) -> str:
    """
    Return a consistent key used by rate limiter:
    1) X-User-ID header if present (from Streamlit)
    2) Otherwise the IP from extract_client_ip_from_request()
    """
    hdr = request.headers.get("X-User-ID")
    if hdr:
        return f"user:{hdr}"
    ip = extract_client_ip_from_request(request)
    return f"ip:{ip}"


# ----------------------------
# SlowAPI limiter configured to use rate_limit_key
# ----------------------------
limiter = Limiter(key_func=rate_limit_key, default_limits=[DEFAULT_RATE])

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="Mental Health Backend (men.py)")
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate-limit exception handler
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"error": "Rate limit exceeded. Try again later."})

# ----------------------------
# In-memory conversation store
# ----------------------------
memory_store: Dict[str, List[Dict]] = {}

def mem_push(user_id: str, role: str, text: str):
    conv = memory_store.setdefault(user_id, [])
    conv.append({
        "role": role,
        "text": text,
        "ts": datetime.now(timezone.utc).isoformat()
    })
    if len(conv) > MEMORY_TURNS:
        conv[:] = conv[-MEMORY_TURNS:]

# ----------------------------
# Pydantic models
# ----------------------------
class ChatMessage(BaseModel):
    role: str
    text: str

class RequestData(BaseModel):
    text: Optional[str] = None
    chat_history: Optional[List[ChatMessage]] = None
    user_id: Optional[str] = None

# ----------------------------
# Groq call with retry and timeout
# ----------------------------
async def call_groq(user_message: str) -> str:
    if not groq_client:
        raise HTTPException(status_code=500, detail="Groq client not configured")

    def blocking_call():
        return groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a supportive mental health assistant."},
                {"role": "user", "content": user_message},
            ],
        )

    for attempt in range(GROQ_RETRIES):
        try:
            resp = await asyncio.wait_for(asyncio.to_thread(blocking_call), timeout=GROQ_TIMEOUT)
            return resp.choices[0].message.content
        except asyncio.TimeoutError:
            logger.warning("Groq timeout (attempt %d/%d)", attempt + 1, GROQ_RETRIES)
            if attempt < GROQ_RETRIES - 1:
                await asyncio.sleep(1.0)
                continue
            raise HTTPException(status_code=504, detail="LLM timeout")
        except Exception as e:
            logger.warning("Groq call error (attempt %d/%d): %s", attempt + 1, GROQ_RETRIES, e)
            if attempt < GROQ_RETRIES - 1:
                await asyncio.sleep(0.5)
                continue
            raise HTTPException(status_code=500, detail=f"LLM error: {e}")

# ----------------------------
# Logging middleware
# ----------------------------
@app.middleware("http")
async def log_req(request: Request, call_next):
    client = extract_client_ip_from_request(request)
    logger.info("Request from %s -> %s %s", client, request.method, request.url.path)
    return await call_next(request)

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
async def root():
    return {"status": "backend OK"}

@app.post("/assess")
@limiter.limit(DEFAULT_RATE)
async def assess(request: Request, data: RequestData):
    # Determine message
    if data.text:
        user_message = data.text
    elif data.chat_history and len(data.chat_history) > 0:
        user_message = data.chat_history[-1].text
    else:
        raise HTTPException(status_code=400, detail="Provide 'text' or 'chat_history'")

    # Determine user id: prefer explicit user_id -> X-User-ID header -> fallback ip
    user_id = data.user_id or request.headers.get("X-User-ID") or extract_client_ip_from_request(request)
    # Normalize user_id so it's safe for memory keys
    if not user_id:
        user_id = "unknown"

    # Save user message
    mem_push(user_id, "user", user_message)

    # Optionally check redis cache (if configured)
    cache_key = f"assess:{user_id}:{hash(user_message)}"
    if redis_client:
        try:
            cached = redis_client.get(cache_key)
            if cached:
                logger.info("Returning cached reply from Redis for key %s", cache_key)
                reply = cached
                mem_push(user_id, "assistant", reply)
                return {"result": reply, "user_id": user_id, "time": datetime.now(timezone.utc).isoformat()}
        except Exception:
            logger.exception("Redis get failed")

    # Call LLM
    reply = await call_groq(user_message)

    # Save reply
    mem_push(user_id, "assistant", reply)

    # Optionally set cache
    if redis_client:
        try:
            redis_client.setex(cache_key, 300, reply)
        except Exception:
            logger.exception("Redis set failed")

    return {"result": reply, "user_id": user_id, "time": datetime.now(timezone.utc).isoformat()}

@app.get("/history/{user_id}")
async def history(user_id: str, limit: int = 50):
    return memory_store.get(user_id, [])[-limit:]

# ----------------------------
# Startup
# ----------------------------
@app.on_event("startup")
async def startup_event():
    logger.info("men.py backend starting. Redis=%s", bool(redis_client))