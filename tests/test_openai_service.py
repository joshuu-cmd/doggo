import json
import os
import unittest
from unittest.mock import patch

from apps.server.openai_service import OpenAIError, generate_reply


class OpenAIServiceTests(unittest.TestCase):
    def test_sends_conversation_and_search_context_to_openai(self):
        response_body = json.dumps({
            "output_text": "A multiplexer selects an input; a decoder activates an output.",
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
            {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "test-model"},
        ), patch(
            "apps.server.openai_service.urlopen",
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
        self.assertEqual(payload["model"], "test-model")
        self.assertFalse(payload["store"])
        self.assertEqual(payload["input"][-3]["role"], "user")
        self.assertIn("Sam", payload["input"][0]["content"])
        self.assertIn("Search result", payload["input"][1]["content"])

    def test_requires_an_api_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(OpenAIError, "OPENAI_API_KEY"):
                generate_reply("Hello", [])


if __name__ == "__main__":
    unittest.main()
