import unittest
from unittest.mock import patch

from apps.server.chat_service import respond_to_prompt


class ConversationMemoryTests(unittest.TestCase):
    def test_acknowledges_user_wellbeing_follow_up(self):
        response = respond_to_prompt(
            "I'm fine",
            conversation_history=[
                {
                    "role": "assistant",
                    "content": "Pretty good, thanks! What about you?",
                }
            ],
        )

        self.assertEqual(response["intent"], "wellbeing_update")
        self.assertIn("Glad to hear", response["response"])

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
        response = respond_to_prompt("What is a logic gate?")

        self.assertEqual(response["intent"], "logic_gates")
        self.assertIn("Boolean operation", response["response"])

    def test_searches_a_correction_using_the_previous_question(self):
        with patch(
            "apps.server.chat_service.search_web",
            return_value=("A nebula is a cloud of gas and dust.", []),
        ) as search:
            response = respond_to_prompt(
                "I mean a nebula",
                conversation_history=[
                    {"role": "user", "content": "What is a nebula?"},
                    {"role": "assistant", "content": "Today is Saturday."},
                ],
            )

        self.assertEqual(response["intent"], "web_search")
        search.assert_called_once_with(
            "What is a nebula? I mean a nebula"
        )

    def test_routes_comparisons_to_search_instead_of_one_term_definition(self):
        for prompt in (
            "Differentiate a multiplexer and a decoder",
            "Differentiate a multiplexer and a flip-flop",
        ):
            with self.subTest(prompt=prompt), patch(
                "apps.server.chat_service.search_web",
                return_value=("Here is the comparison.", []),
            ) as search:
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
                response = respond_to_prompt(prompt)
                self.assertEqual(response["intent"], expected_intent)
                self.assertTrue(response["response"])


if __name__ == "__main__":
    unittest.main()
