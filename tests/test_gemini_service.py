import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from apps.server.gemini_service import GeminiError, generate_reply


def response_with_text(text):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({
                "candidates": [{
                    "content": {"parts": [{"text": text}]},
                }],
            }).encode()

    return FakeResponse()


def http_error(status):
    return HTTPError("https://example.test", status, "Unavailable", {}, None)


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
            {"GEMINI_API_KEY": "test-key"},
            clear=True,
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
        self.assertTrue(request.full_url.endswith("/gemini-flash-latest:generateContent"))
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

    def test_retries_503_then_uses_fallback_model(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "primary-model"},
            clear=True,
        ), patch(
            "apps.server.gemini_service.urlopen",
            side_effect=[
                http_error(503),
                http_error(503),
                http_error(503),
                response_with_text("Fallback reply"),
            ],
        ) as open_url, patch("apps.server.gemini_service.time.sleep") as sleep:
            answer = generate_reply("Hello", [])

        self.assertEqual(answer, "Fallback reply")
        requested_models = [
            call.args[0].full_url.rsplit("/", 1)[-1].removesuffix(":generateContent")
            for call in open_url.call_args_list
        ]
        self.assertEqual(
            requested_models,
            [
                "primary-model",
                "primary-model",
                "primary-model",
                "gemini-flash-latest",
            ],
        )
        self.assertEqual(sleep.call_count, 2)

    def test_skips_unavailable_fallback_and_tries_next_model(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "primary-model"},
            clear=True,
        ), patch(
            "apps.server.gemini_service.urlopen",
            side_effect=[
                http_error(503),
                http_error(503),
                http_error(503),
                http_error(404),
                response_with_text("Second fallback reply"),
            ],
        ) as open_url, patch("apps.server.gemini_service.time.sleep"):
            answer = generate_reply("Hello", [])

        self.assertEqual(answer, "Second fallback reply")
        self.assertTrue(
            open_url.call_args_list[-2].args[0].full_url.endswith(
                "/gemini-flash-latest:generateContent"
            )
        )
        self.assertTrue(
            open_url.call_args_list[-1].args[0].full_url.endswith(
                "/gemini-3-flash-preview:generateContent"
            )
        )


if __name__ == "__main__":
    unittest.main()
