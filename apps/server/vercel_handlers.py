import json
from http.server import BaseHTTPRequestHandler

from .model import CommonQuestionModel

question_model = CommonQuestionModel()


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

        response, confidence, intent = question_model.answer(
            payload["prompt"], avoid_responses[-8:]
        )
        self.respond(
            200,
            {"response": response, "confidence": round(confidence, 3), "intent": intent},
        )


class TrainHandler(JsonHandler):
    def do_POST(self):
        count = question_model.train()
        self.respond(200, {"trained_intents": count, "status": "trained"})
