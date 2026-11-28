import sys
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chat_service import question_model, respond_to_prompt
from .web_search import WebSearchError

app = FastAPI(title="Doggo AI Studio")
DIST_DIR = Path(__file__).resolve().parents[2] / "dist"


class ChatRequest(BaseModel):
    prompt: str
    avoid_responses: list[str] = Field(default_factory=list)
    user_name: str | None = None


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "python": sys.version.split()[0],
        "trained_intents": len(question_model.entries),
        "web_search_configured": bool(os.environ.get("TAVILY_API_KEY")),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        return respond_to_prompt(
            request.prompt.strip(),
            request.avoid_responses,
            request.user_name,
        )
    except WebSearchError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/train")
def train():
    count = question_model.train()
    return {"trained_intents": count, "status": "trained"}


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="web")
