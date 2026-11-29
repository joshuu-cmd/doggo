import json
import os
import unittest
from unittest.mock import patch

from apps.server.gemini_service import GeminiError, generate_reply


class GeminiServiceTests(unittest.TestCase):
    def test_sends_conversation_and_search_context_to_gemini(self):
        response_body = json.dumps({
            "candidates": [{
                "content": {
                    "parts": [{"text": "A multiplexer selects an input; a decoder activates an output."}],
                    "role": "model",
                },
            }],
        }).encode()

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return response_body

        history = [
            {"role": "user", "content": "What is a multiplexer?"},
            {"role": "assistant", "content": "It selects one input."},
        ]
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "test-model"},
        ), patch(
            "apps.server.gemini_service.urlopen",
            return_value=FakeResponse(),
        ) as open_url:
            answer = generate_reply(
                "Differentiate it from a decoder.",
                history,
                user_name="Sam",
                web_context="Search result: A decoder maps binary inputs to outputs.",
            )

        self.assertIn("decoder", answer)
        request = open_url.call_args.args[0]
        payload = json.loads(request.data)
        self.assertTrue(request.full_url.endswith("/test-model:generateContent"))
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(payload["contents"][-3]["role"], "user")
        self.assertEqual(payload["contents"][-2]["role"], "model")
        self.assertIn("Sam", payload["systemInstruction"]["parts"][0]["text"])
        self.assertIn(
            "Search result",
            payload["systemInstruction"]["parts"][0]["text"],
        )

    def test_requires_an_api_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(GeminiError, "GEMINI_API_KEY"):
                generate_reply("Hello", [])


if __name__ == "__main__":
    unittest.main()
