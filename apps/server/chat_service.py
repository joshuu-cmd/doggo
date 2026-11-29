import re

from .model import CommonQuestionModel, normalize
from .gemini_service import ai_model_enabled, generate_reply
from .web_search import search_web, should_search

question_model = CommonQuestionModel()
RECALL_USER = re.compile(
    r"\b(?:what did i (?:just )?(?:say|tell you)|what was my (?:last|previous) "
    r"(?:message|statement)|repeat my (?:last|previous) message)\b"
)
RECALL_QUESTION = re.compile(
    r"\b(?:what was my (?:last|previous) question|what did i (?:just )?ask)\b"
)
RECALL_ASSISTANT = re.compile(
    r"\b(?:what did you (?:just )?(?:say|tell me|find)|what was your "
    r"(?:last|previous) (?:answer|response|message)|repeat your "
    r"(?:last|previous) answer)\b"
)
SUMMARIZE_CONVERSATION = re.compile(
    r"\b(?:summarize|recap) (?:our|this) conversation|what have we talked about\b"
)
CORRECTION_PATTERN = re.compile(
    r"^(?:i mean|i meant|no i mean|no i meant|what i meant was|i was asking about)\b"
)
CREATIVE_REQUEST = re.compile(
    r"\b(?:write|compose|generate|create|draft)\b.{0,80}\b"
    r"(?:poem|poetry|story|song|lyrics|haiku|rhyme|fiction|script|joke)\b"
)
QUESTION_START = re.compile(r"^(who|what|when|where|why|how|which|whose)\b")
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


def clean_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    if not isinstance(history, list):
        return []
    return [
        {"role": turn["role"], "content": turn["content"][:4000]}
        for turn in history[-40:]
        if isinstance(turn, dict)
        and isinstance(turn.get("role"), str)
        and turn.get("role") in {"user", "assistant"}
        and isinstance(turn.get("content"), str)
    ]


def recall_from_history(
    prompt: str,
    history: list[dict[str, str]],
) -> str | None:
    prompt = normalize(prompt)
    if not (
        RECALL_USER.search(prompt)
        or RECALL_QUESTION.search(prompt)
        or RECALL_ASSISTANT.search(prompt)
        or SUMMARIZE_CONVERSATION.search(prompt)
    ):
        return None

    user_turns = [turn["content"] for turn in history if turn["role"] == "user"]
    assistant_turns = [turn["content"] for turn in history if turn["role"] == "assistant"]

    def most_relevant(turns: list[str]) -> str | None:
        topic_match = re.search(r"\babout (.+)$", prompt)
        if not topic_match:
            return None
        ignored = {
            "a", "an", "and", "about", "did", "do", "i", "me", "my", "say",
            "tell", "the", "to", "you",
        }
        topic_terms = set(topic_match.group(1).split()) - ignored
        if not topic_terms:
            return None
        ranked = [
            (len(topic_terms & set(normalize(turn).split())), index, turn)
            for index, turn in enumerate(turns)
        ]
        score, _, turn = max(ranked, default=(0, 0, ""))
        return turn if score else None

    if SUMMARIZE_CONVERSATION.search(prompt):
        if not user_turns:
            return "There isn't anything earlier in this chat to recap yet."
        points = list(dict.fromkeys(user_turns[-5:]))
        return "So far, you've mentioned:\n\n" + "\n".join(
            f"- {point}" for point in points
        )

    if RECALL_QUESTION.search(prompt):
        questions = [turn for turn in user_turns if "?" in turn]
        previous = questions[-1] if questions else None
        if previous:
            return f"Your previous question was: “{previous}”"
        return "I don't see an earlier question in this chat."

    if RECALL_ASSISTANT.search(prompt):
        previous = most_relevant(assistant_turns) or (
            assistant_turns[-1] if assistant_turns else None
        )
        if previous:
            return f"I said: “{previous}”"
        return "I haven't replied earlier in this chat yet."

    previous = most_relevant(user_turns) or (user_turns[-1] if user_turns else None)
    if previous:
        return f"Earlier, you said: “{previous}”"
    return "You haven't said anything earlier in this chat yet."


def correction_search_query(
    prompt: str,
    history: list[dict[str, str]],
) -> str | None:
    if not CORRECTION_PATTERN.search(normalize(prompt)):
        return None
    previous_question = next(
        (
            turn["content"]
            for turn in reversed(history)
            if turn["role"] == "user"
            and (
                turn["content"].strip().endswith("?")
                or QUESTION_START.search(normalize(turn["content"]))
            )
        ),
        None,
    )
    if not previous_question:
        return None
    return f"{previous_question} {prompt}"[:500]


def respond_to_prompt(
    prompt: str,
    avoid_responses: list[str] | None = None,
    user_name: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
) -> dict:
    user_name = clean_user_name(user_name)
    conversation_history = clean_history(conversation_history)
    shared_name = extract_user_name(prompt)
    if shared_name:
        return {
            "response": f"Nice to meet you, {shared_name}! I'll remember your name during this chat.",
            "confidence": 1.0,
            "intent": "name_shared",
            "user_name": shared_name,
        }

    recalled_response = recall_from_history(prompt, conversation_history)
    if recalled_response:
        return {
            "response": recalled_response,
            "confidence": 1.0,
            "intent": "conversation_recall",
            "user_name": user_name,
        }

    use_ai_model = ai_model_enabled()
    if use_ai_model and CREATIVE_REQUEST.search(normalize(prompt)):
        response = generate_reply(
            prompt,
            conversation_history,
            user_name=user_name,
        )
        return {
            "response": response,
            "confidence": 1.0,
            "intent": "creative_generation",
            "sources": [],
            "user_name": user_name,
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

    if intent in {"empty", "live_time", "live_date", "arithmetic", "unit_conversion"}:
        return {
            "response": response,
            "confidence": round(confidence, 3),
            "intent": intent,
            "user_name": user_name,
        }

    web_context = None
    sources = []
    corrected_query = (
        correction_search_query(prompt, conversation_history)
        if intent == "unknown"
        else None
    )
    if corrected_query:
        web_context, sources = search_web(corrected_query)
    elif should_search(prompt, intent):
        web_context, sources = search_web(prompt)

    if not use_ai_model:
        return {
            "response": web_context or response,
            "confidence": round(confidence, 3),
            "intent": "web_search" if web_context else intent,
            "sources": sources,
            "user_name": user_name,
        }

    response = generate_reply(
        prompt,
        conversation_history,
        user_name=user_name,
        web_context=web_context,
    )
    return {
        "response": response,
        "confidence": round(confidence, 3),
        "intent": "web_search" if web_context else intent,
        "sources": sources,
        "user_name": user_name,
    }
