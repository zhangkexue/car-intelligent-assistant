#!/usr/bin/env python3
"""
FastAPI wrapper for Car Intelligent Assistant debug UI.
"""

from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import json as _json

from main import CarAssistant


ROOT_DIR = Path(__file__).parent
STATIC_DIR = ROOT_DIR / "static"
DEBUG_HTML = STATIC_DIR / "debug.html"
ALLOWED_PARAM_KEYS = {"model", "base_url", "temperature", "max_tokens"}
CHAT_TIMEOUT_SECONDS = 90

app = FastAPI(title="Car Assistant Debug API", version="1.0.0")
EXECUTOR = ThreadPoolExecutor(max_workers=4)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class MessageItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    agent_params: dict[str, Any] = Field(default_factory=dict)
    history: list[MessageItem] = Field(default_factory=list)


class ChatResponse(BaseModel):
    assistant_reply: str
    used_params: dict[str, Any]
    meta: dict[str, Any] = Field(default_factory=dict)


def _filter_agent_params(agent_params: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in agent_params.items():
        if key in ALLOWED_PARAM_KEYS and value is not None:
            clean[key] = value
    return clean


@app.get("/")
def debug_page() -> FileResponse:
    if not DEBUG_HTML.exists():
        raise HTTPException(status_code=404, detail="debug.html not found")
    return FileResponse(DEBUG_HTML)


@app.get("/api/health")
def health() -> dict[str, Any]:
    assistant = CarAssistant()
    model = assistant.llm.model
    ollama_error = ""
    model_available = False
    try:
        models_resp = assistant.llm.client.list()
        if hasattr(models_resp, 'models'):
            model_names = [m.model for m in models_resp.models]
        elif isinstance(models_resp, dict):
            model_items = models_resp.get("models", [])
            model_names = [m.get("name", "") if isinstance(m, dict) else getattr(m, "model", "") for m in model_items]
        else:
            model_names = []
        model_available = any(name == model or name.startswith(f"{model}:") for name in model_names)
    except Exception as exc:  # pragma: no cover - runtime diagnostic path
        ollama_error = str(exc)

    return {
        "ok": True,
        "ollama_available": assistant.llm.is_available(),
        "model": model,
        "model_available": model_available,
        "ollama_error": ollama_error,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    used_params = _filter_agent_params(payload.agent_params)
    assistant = CarAssistant(llm_overrides=used_params)

    if payload.history:
        assistant.brain.conversation_history = [
            {"role": item.role, "content": item.content}
            for item in payload.history[-10:]
            if item.role in {"user", "assistant"} and item.content
        ]

    try:
        future = EXECUTOR.submit(assistant.process_with_debug, payload.message)
        reply, debug_timing = future.result(timeout=CHAT_TIMEOUT_SECONDS)
    except FuturesTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                f"chat timeout after {CHAT_TIMEOUT_SECONDS}s, "
                "please run `ollama serve` and ensure model exists via `ollama list`"
            ),
        ) from exc
    except Exception as exc:  # pragma: no cover - runtime error path
        raise HTTPException(status_code=500, detail=f"chat failed: {exc}") from exc

    return ChatResponse(
        assistant_reply=reply,
        used_params=used_params,
        meta={
            "history_count": len(payload.history),
            "debug_timing": debug_timing,
        },
    )


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest):
    """SSE streaming endpoint for chat with token-by-token output."""
    used_params = _filter_agent_params(payload.agent_params)
    assistant = CarAssistant(llm_overrides=used_params)

    if payload.history:
        assistant.brain.conversation_history = [
            {"role": item.role, "content": item.content}
            for item in payload.history[-10:]
            if item.role in {"user", "assistant"} and item.content
        ]

    def event_generator():
        try:
            for event_type, data in assistant.process_stream(payload.message):
                event_data = _json.dumps({"type": event_type, "data": data}, ensure_ascii=False)
                yield f"data: {event_data}\n\n"
        except Exception as exc:
            error_data = _json.dumps({"type": "error", "data": {"message": str(exc)}}, ensure_ascii=False)
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

