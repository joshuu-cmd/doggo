import unittest
from unittest.mock import patch

from apps.server.chat_service import question_model, respond_to_prompt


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

    def test_logic_gate_question_is_not_misclassified_as_the_date(self):
        _, _, intent = question_model.answer("What is a logic gate?")
        self.assertNotEqual(intent, "live_date")

        with patch(
            "apps.server.chat_service.search_web",
            return_value=("A logic gate processes binary inputs.", []),
        ) as search:
            response = respond_to_prompt("What is a logic gate?")

        self.assertEqual(response["intent"], "web_search")
        search.assert_called_once_with("What is a logic gate?")

    def test_searches_a_correction_using_the_previous_question(self):
        with patch(
            "apps.server.chat_service.search_web",
            return_value=("A logic gate processes binary inputs.", []),
        ) as search:
            response = respond_to_prompt(
                "I mean a logic gate",
                conversation_history=[
                    {"role": "user", "content": "What is a logic gate?"},
                    {"role": "assistant", "content": "Today is Saturday."},
                ],
            )

        self.assertEqual(response["intent"], "web_search")
        search.assert_called_once_with(
            "What is a logic gate? I mean a logic gate"
        )


if __name__ == "__main__":
    unittest.main()
