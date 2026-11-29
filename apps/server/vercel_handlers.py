import json
import os
from http.server import BaseHTTPRequestHandler

from .chat_service import question_model, respond_to_prompt
from .gemini_service import ai_model_enabled, GeminiError
from .web_search import WebSearchError


class JsonHandler(BaseHTTPRequestHandler):
    def respond(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            return None


class HealthHandler(JsonHandler):
    def do_GET(self):
        import sys

        self.respond(
            200,
            {
                "status": "online",
                "python": sys.version.split()[0],
                "trained_intents": len(question_model.entries),
                "model_configured": bool(os.environ.get("GEMINI_API_KEY")),
                "model_enabled": ai_model_enabled(),
                "web_search_configured": bool(os.environ.get("TAVILY_API_KEY")),
            },
        )


class ChatHandler(JsonHandler):
    def do_POST(self):
        payload = self.read_json()
        if not isinstance(payload, dict) or not isinstance(payload.get("prompt"), str):
            self.respond(400, {"error": "A string prompt is required."})
            return

        avoid_responses = payload.get("avoid_responses", [])
        if not isinstance(avoid_responses, list) or not all(
            isinstance(response, str) for response in avoid_responses
        ):
            self.respond(400, {"error": "avoid_responses must be a list of strings."})
            return

        user_name = payload.get("user_name")
        if user_name is not None and not isinstance(user_name, str):
            self.respond(400, {"error": "user_name must be a string."})
            return

        conversation_history = payload.get("conversation_history", [])
        if (
            not isinstance(conversation_history, list)
            or len(conversation_history) > 40
            or not all(
                isinstance(turn, dict)
                and isinstance(turn.get("role"), str)
                and turn.get("role") in {"user", "assistant"}
                and isinstance(turn.get("content"), str)
                and len(turn["content"]) <= 4000
                for turn in conversation_history
            )
        ):
            self.respond(
                400,
                {"error": "conversation_history must contain up to 40 valid chat messages."},
            )
            return

        try:
            self.respond(
                200,
                respond_to_prompt(
                    payload["prompt"],
                    avoid_responses[-8:],
                    user_name,
                    conversation_history,
                ),
            )
        except WebSearchError as error:
            self.respond(503, {"response": str(error), "intent": "web_search_error"})
        except GeminiError as error:
            self.respond(503, {"response": str(error), "intent": "model_error"})


class TrainHandler(JsonHandler):
    def do_POST(self):
        count = question_model.train()
        self.respond(200, {"trained_intents": count, "status": "trained"})
