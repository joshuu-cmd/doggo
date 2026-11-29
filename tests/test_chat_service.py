import os
import unittest
from unittest.mock import patch

from apps.server.chat_service import respond_to_prompt


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self):
        enabled = patch.dict(os.environ, {"AI_MODEL_ENABLED": "true"})
        enabled.start()
        self.addCleanup(enabled.stop)

    def test_routes_poem_requests_directly_to_ai_generation(self):
        history = [{"role": "user", "content": "I like dogs."}]
        with patch(
            "apps.server.chat_service.generate_reply",
            return_value="A short poem about a dog.",
        ) as generate, patch(
            "apps.server.chat_service.question_model.answer"
        ) as answer, patch(
            "apps.server.chat_service.search_web"
        ) as search:
            response = respond_to_prompt(
                "Generate a simple poem",
                user_name="Sam",
                conversation_history=history,
            )

        self.assertEqual(response["intent"], "creative_generation")
        self.assertEqual(response["response"], "A short poem about a dog.")
        generate.assert_called_once_with(
            "Generate a simple poem",
            history,
            user_name="Sam",
        )
        answer.assert_not_called()
        search.assert_not_called()

    def test_acknowledges_user_wellbeing_follow_up(self):
        history = [
            {
                "role": "assistant",
                "content": "Pretty good, thanks! What about you?",
            }
        ]
        with patch(
            "apps.server.chat_service.generate_reply",
            return_value="Glad to hear you're doing well!",
        ) as generate:
            response = respond_to_prompt("I'm fine", conversation_history=history)

        self.assertEqual(response["intent"], "wellbeing_update")
        self.assertIn("Glad to hear", response["response"])
        generate.assert_called_once_with(
            "I'm fine",
            history,
            user_name=None,
            web_context=None,
        )

    def test_recalls_previous_user_statement(self):
        response = respond_to_prompt(
            "What did I say earlier?",
            conversation_history=[
                {"role": "user", "content": "I like hiking."},
                {"role": "assistant", "content": "That sounds fun!"},
            ],
        )

        self.assertEqual(response["intent"], "conversation_recall")
        self.assertIn("I like hiking.", response["response"])

    def test_recalls_previous_question(self):
        response = respond_to_prompt(
            "What was my previous question?",
            conversation_history=[
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "I'm doing well."},
            ],
        )

        self.assertIn("How are you?", response["response"])

    def test_recalls_a_statement_by_topic(self):
        response = respond_to_prompt(
            "What did I say about my dog?",
            conversation_history=[
                {"role": "user", "content": "I adopted a dog named Miso."},
                {"role": "assistant", "content": "Miso is a cute name."},
                {"role": "user", "content": "Good night!"},
            ],
        )

        self.assertIn("I adopted a dog named Miso.", response["response"])

    def test_logic_gate_question_uses_its_trained_answer(self):
        with patch(
            "apps.server.chat_service.generate_reply",
            return_value="A logic gate performs a Boolean operation.",
        ):
            response = respond_to_prompt("What is a logic gate?")

        self.assertEqual(response["intent"], "logic_gates")
        self.assertEqual(response["response"], "A logic gate performs a Boolean operation.")

    def test_searches_a_correction_using_the_previous_question(self):
        with patch(
            "apps.server.chat_service.search_web",
            return_value=("A nebula is a cloud of gas and dust.", []),
        ) as search, patch(
            "apps.server.chat_service.generate_reply",
            return_value="A nebula is a cloud of gas and dust.",
        ) as generate:
            history = [
                {"role": "user", "content": "What is a nebula?"},
                {"role": "assistant", "content": "Today is Saturday."},
            ]
            response = respond_to_prompt(
                "I mean a nebula",
                conversation_history=history,
            )

        self.assertEqual(response["intent"], "web_search")
        search.assert_called_once_with(
            "What is a nebula? I mean a nebula"
        )
        generate.assert_called_once_with(
            "I mean a nebula",
            history,
            user_name=None,
            web_context="A nebula is a cloud of gas and dust.",
        )

    def test_routes_comparisons_to_search_instead_of_one_term_definition(self):
        for prompt in (
            "Differentiate a multiplexer and a decoder",
            "Differentiate a multiplexer and a flip-flop",
        ):
            with self.subTest(prompt=prompt), patch(
                "apps.server.chat_service.search_web",
                return_value=("Here is the comparison.", []),
            ) as search, patch(
                "apps.server.chat_service.generate_reply",
                return_value="Here is the comparison.",
            ):
                response = respond_to_prompt(prompt)

            self.assertEqual(response["intent"], "web_search")
            search.assert_called_once_with(prompt)

    def test_answers_common_digital_electronics_topics(self):
        cases = {
            "What is a multiplexer?": "multiplexer",
            "What is a demultiplexer?": "demultiplexer",
            "Explain a demultplexer": "demultiplexer",
            "What is a flip flop?": "flip_flop",
            "Name the types of adders": "adder_types",
            "Explain a half adder": "half_adder",
            "What does a full adder do?": "full_adder",
            "Name binary subtractor types": "subtractor_types",
            "Explain a half subtractor": "half_subtractor",
            "What is a full subtractor?": "full_subtractor",
            "Name digital logic components": "digital_electronics",
        }
        for prompt, expected_intent in cases.items():
            with self.subTest(prompt=prompt):
                with patch(
                    "apps.server.chat_service.generate_reply",
                    return_value="A generated explanation.",
                ):
                    response = respond_to_prompt(prompt)
                self.assertEqual(response["intent"], expected_intent)
                self.assertEqual(response["response"], "A generated explanation.")


class LocalModeTests(unittest.TestCase):
    def test_uses_trained_answer_without_calling_ai(self):
        with patch.dict(os.environ, {"AI_MODEL_ENABLED": "false"}), patch(
            "apps.server.chat_service.generate_reply",
            side_effect=AssertionError("AI model must stay disabled"),
        ):
            response = respond_to_prompt("What is a logic gate?")

        self.assertEqual(response["intent"], "logic_gates")
        self.assertTrue(response["response"])

    def test_returns_search_results_without_calling_ai(self):
        sources = [{"title": "Search result", "url": "https://example.com"}]
        with patch.dict(os.environ, {"AI_MODEL_ENABLED": "false"}), patch(
            "apps.server.chat_service.search_web",
            return_value=("A result from web search.", sources),
        ) as search, patch(
            "apps.server.chat_service.generate_reply",
            side_effect=AssertionError("AI model must stay disabled"),
        ):
            response = respond_to_prompt("Who is the current president?")

        self.assertEqual(response["intent"], "web_search")
        self.assertEqual(response["response"], "A result from web search.")
        self.assertEqual(response["sources"], sources)
        search.assert_called_once_with("Who is the current president?")


if __name__ == "__main__":
    unittest.main()
