from fastapi import FastAPI, Request
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Rate limiter
limiter = Limiter(key_func=get_remote_address, default_limits=["5/minute"])

# Pydantic model
class RequestData(BaseModel):
    text: str

app = FastAPI()

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "backend OK"}

@app.post("/assess")
@limiter.limit("5/minute")
async def assess(data: RequestData, request: Request):
    text = data.text

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a helpful mental health assistant."},
            {"role": "user", "content": text},
        ]
    )

    # IMPORTANT: match Streamlit’s expected key
    return {"assessment": response.choices[0].message.content}