from .model import CommonQuestionModel
from .web_search import WebSearchError, search_web, should_search

question_model = CommonQuestionModel()


def respond_to_prompt(prompt: str, avoid_responses: list[str] | None = None) -> dict:
    response, confidence, intent = question_model.answer(prompt, avoid_responses)
    if should_search(prompt, intent):
        response, sources = search_web(prompt)
        return {
            "response": response,
            "confidence": 1.0,
            "intent": "web_search",
            "sources": sources,
        }
    return {"response": response, "confidence": round(confidence, 3), "intent": intent}
