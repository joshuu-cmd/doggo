import sys
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chat_service import question_model, respond_to_prompt
from .gemini_service import ai_model_enabled, GeminiError
from .web_search import WebSearchError

app = FastAPI(title="Doggo AI Studio")
DIST_DIR = Path(__file__).resolve().parents[2] / "dist"


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    prompt: str
    avoid_responses: list[str] = Field(default_factory=list)
    user_name: str | None = None
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=40,
    )


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "python": sys.version.split()[0],
        "trained_intents": len(question_model.entries),
        "model_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "model_enabled": ai_model_enabled(),
        "web_search_configured": bool(os.environ.get("TAVILY_API_KEY")),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        return respond_to_prompt(
            request.prompt.strip(),
            request.avoid_responses,
            request.user_name,
            [turn.model_dump() for turn in request.conversation_history],
        )
    except WebSearchError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except GeminiError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/train")
def train():
    count = question_model.train()
    return {"trained_intents": count, "status": "trained"}


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="web")
