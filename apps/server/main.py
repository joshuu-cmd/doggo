import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model import CommonQuestionModel

app = FastAPI(title="Doggo AI Studio")
DIST_DIR = Path(__file__).resolve().parents[2] / "dist"
question_model = CommonQuestionModel()


class ChatRequest(BaseModel):
    prompt: str
    avoid_responses: list[str] = Field(default_factory=list)


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "python": sys.version.split()[0],
        "trained_intents": len(question_model.entries),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    prompt = request.prompt.strip()
    response, confidence, intent = question_model.answer(prompt, request.avoid_responses)
    return {"response": response, "confidence": round(confidence, 3), "intent": intent}


@app.post("/api/train")
def train():
    count = question_model.train()
    return {"trained_intents": count, "status": "trained"}


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="web")
