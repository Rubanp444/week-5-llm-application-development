import hmac
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm import ensure_token_limit, get_daily_usage, stream_openai
from app.memory import Conversation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM Application Service", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins,
                   allow_credentials=True, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type", "X-API-Key"])


class SessionCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=100)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class SessionResponse(BaseModel):
    session_id: str
    title: str


sessions: dict[str, Conversation] = {}
session_titles: dict[str, str] = {}


def get_llm_client(settings: Settings = Depends(get_settings)) -> AsyncOpenAI:
    if not settings.openai_api_key:
        raise HTTPException(status_code=502, detail="LLM provider is not configured")
    return AsyncOpenAI(api_key=settings.openai_api_key)


def verify_api_key(x_api_key: str | None = Header(default=None),
                   settings: Settings = Depends(get_settings)) -> None:
    if not x_api_key:
        raise HTTPException(status_code=401, detail="API key is required")
    if not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=403, detail="Invalid API key")


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, error: HTTPException):
    return JSONResponse(status_code=error.status_code,
                        content={"error": {"status": error.status_code, "message": error.detail}})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/sessions", response_model=SessionResponse, dependencies=[Depends(verify_api_key)])
async def create_session(payload: SessionCreate) -> SessionResponse:
    session_id = str(uuid.uuid4())
    sessions[session_id] = Conversation()
    session_titles[session_id] = payload.title
    return SessionResponse(session_id=session_id, title=payload.title)


@app.post("/sessions/{session_id}/chat", dependencies=[Depends(verify_api_key)])
async def chat(session_id: str, payload: ChatRequest,
               client: AsyncOpenAI = Depends(get_llm_client),
               settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    conversation = sessions.get(session_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if len(payload.message) > 2000:
        raise HTTPException(status_code=413, detail="Message must not exceed 2000 characters")
    conversation.add("user", payload.message)
    messages = conversation.fit_budget()
    try:
        ensure_token_limit(messages, settings.max_input_tokens, settings.openai_model)
    except ValueError as error:
        conversation.messages.pop()
        raise HTTPException(status_code=413, detail=str(error)) from error
    try:
        response = await client.chat.completions.create(
            model=settings.openai_model, messages=messages, max_tokens=1000)
    except Exception as error:
        logger.exception("LLM request failed")
        raise HTTPException(status_code=502, detail="LLM request failed") from error
    answer = response.choices[0].message.content or ""
    conversation.add("assistant", answer)
    return {"session_id": session_id, "answer": answer}


@app.get("/sessions/{session_id}/messages", dependencies=[Depends(verify_api_key)])
async def get_messages(session_id: str) -> dict[str, Any]:
    conversation = sessions.get(session_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": conversation.messages,
            "summary": conversation.summary}


@app.post("/chat/stream", dependencies=[Depends(verify_api_key)])
async def chat_stream(payload: ChatRequest):
    if len(payload.message) > 2000:
        raise HTTPException(status_code=413, detail="Message must not exceed 2000 characters")

    async def event_stream() -> AsyncIterator[str]:
        try:
            for chunk in stream_openai(payload.message):
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"
        except Exception:
            logger.exception("Streaming request failed")
            yield 'event: error\ndata: {"message":"Streaming failed"}\n\n'

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/usage", dependencies=[Depends(verify_api_key)])
async def usage() -> dict[str, Any]:
    return get_daily_usage()
