import unittest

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


if __name__ == "__main__":
    unittest.main()
