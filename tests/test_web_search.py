import os
import unittest
from unittest.mock import patch

from apps.server.chat_service import respond_to_prompt
from apps.server.web_search import (
    format_search_answer,
    should_search,
    summarize_results,
)


class WebSearchTests(unittest.TestCase):
    def test_prefers_sentences_relevant_to_the_search_query(self):
        response = summarize_results(
            "how do honeybees communicate",
            [
                {
                    "content": (
                        "Honeybees communicate the location of food through the waggle dance. "
                        "The dance conveys direction and distance to other bees in the hive."
                    )
                },
                {
                    "content": (
                        "A honeybee colony contains a queen, workers, and drones. "
                        "Worker bees perform many jobs throughout their lives."
                    )
                },
            ],
        )

        self.assertIn("Here’s a quick summary:", response)
        self.assertIn("waggle dance", response)
        self.assertNotIn("queen, workers, and drones", response)

    def test_handles_results_without_useful_snippets(self):
        response = summarize_results("weather today", [{"title": "Forecast"}])

        self.assertEqual(
            response,
            "I couldn't find useful details in the search results.",
        )

    def test_does_not_search_for_a_bedtime_statement(self):
        self.assertFalse(should_search("I'm going to sleep", "unknown"))

        with patch.dict(os.environ, {"AI_MODEL_ENABLED": "true"}), patch(
            "apps.server.chat_service.generate_reply",
            return_value="Sleep well!",
        ):
            response = respond_to_prompt("I'm going to sleep")
        self.assertEqual(response["intent"], "bedtime")
        self.assertEqual(response["response"], "Sleep well!")

    def test_searches_unknown_information_requests(self):
        self.assertTrue(should_search("Who is the current president?", "unknown"))
        self.assertTrue(should_search("Tell me about the latest space mission", "unknown"))

    def test_formats_plain_list_answers_into_markdown(self):
        answer = (
            "Refraction has many applications in optics. "
            "Eyeglasses bend light to correct vision. "
            "Cameras use lenses to focus light. "
            "Microscopes magnify small objects."
        )

        formatted = format_search_answer(
            "What are the applications of refraction?", answer
        )

        self.assertIn("**Key applications**", formatted)
        self.assertIn("- Eyeglasses bend light", formatted)
        self.assertIn("- Microscopes magnify", formatted)

    def test_preserves_answers_that_are_already_structured(self):
        answer = "Common uses:\n\n- Eyeglasses\n- Cameras"

        self.assertEqual(
            format_search_answer("What are the applications?", answer),
            answer,
        )

    def test_formats_comparisons_and_searches_even_when_a_term_is_known(self):
        answer = (
            "A multiplexer selects one of several inputs. "
            "A decoder activates an output based on a binary input code. "
            "MUXes route data, while decoders translate encoded inputs."
        )

        self.assertTrue(
            should_search(
                "Differentiate a multiplexer and a decoder",
                "multiplexer",
            )
        )
        formatted = format_search_answer(
            "Differentiate a multiplexer and a decoder", answer
        )
        self.assertIn("**Comparison**", formatted)
        self.assertIn("- A decoder activates", formatted)


if __name__ == "__main__":
    unittest.main()
