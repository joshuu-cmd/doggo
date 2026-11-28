import unittest

from apps.server.web_search import summarize_results


class SummarizeResultsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
