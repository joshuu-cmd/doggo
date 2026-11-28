import re

from .model import CommonQuestionModel
from .web_search import WebSearchError, search_web, should_search

question_model = CommonQuestionModel()
NAME_PATTERN = re.compile(
    r"\b(?:my name is|my name's|you can call me|call me|i go by|"
    r"i am called|i'm called|i am|i'm|benim adim|benim ismim|adim|ismim)"
    r"\s+([^\W\d_][\w'’-]{0,30})",
    re.IGNORECASE,
)
NOT_NAMES = {
    "a", "an", "the", "hi", "hello", "hey", "good", "well", "great", "fine",
    "okay", "ok", "tired", "busy", "happy", "sad", "excited", "sorry", "ready",
    "here", "there", "back", "just", "not", "no", "doing", "going", "working",
    "studying", "learning", "trying", "feeling", "looking", "thinking", "currently",
    "american", "canadian", "british", "turkish",
}


def extract_user_name(prompt: str) -> str | None:
    match = NAME_PATTERN.search(prompt)
    if not match:
        return None
    name = match.group(1).strip("'-’").title()
    if not name or name.casefold() in NOT_NAMES:
        return None
    return name


def clean_user_name(name: str | None) -> str | None:
    if not name:
        return None
    name = name.strip()
    if not 1 <= len(name) <= 32 or any(
        not (character.isalpha() or character in "'’-")
        for character in name
    ):
        return None
    return name


def respond_to_prompt(
    prompt: str,
    avoid_responses: list[str] | None = None,
    user_name: str | None = None,
) -> dict:
    user_name = clean_user_name(user_name)
    shared_name = extract_user_name(prompt)
    if shared_name:
        return {
            "response": f"Nice to meet you, {shared_name}! I'll remember your name during this chat.",
            "confidence": 1.0,
            "intent": "name_shared",
            "user_name": shared_name,
        }

    response, confidence, intent = question_model.answer(prompt, avoid_responses)
    if intent == "user_name_question":
        if user_name:
            response = f"You told me your name is {user_name}."
        else:
            response = "You haven't told me your name yet. What should I call you?"
        return {
            "response": response,
            "confidence": 1.0,
            "intent": intent,
            "user_name": user_name,
        }

    if should_search(prompt, intent):
        response, sources = search_web(prompt)
        return {
            "response": response,
            "confidence": 1.0,
            "intent": "web_search",
            "sources": sources,
            "user_name": user_name,
        }
    if user_name and intent == "greeting":
        response = f"{response.rstrip('!?.,')}, {user_name}!"
    elif user_name and intent == "how_are_you":
        response = re.sub(r"\?$", f", {user_name}?", response)
    elif user_name and intent == "thanks":
        response = f"{response.rstrip('!?.,')}, {user_name}!"
    return {
        "response": response,
        "confidence": round(confidence, 3),
        "intent": intent,
        "user_name": user_name,
    }
