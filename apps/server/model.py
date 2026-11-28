import json
import random
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    substitutions = (
        (r"\bwhat['’]?s\b", "what is"),
        (r"\bwho['’]?s\b", "who is"),
        (r"\bhow['’]?s\b", "how is"),
        (r"\bit['’]?s\b", "it is"),
        (r"\bi['’]?m\b", "i am"),
        (r"\byou['’]?re\b", "you are"),
        (r"\bur\b", "your"),
        (r"\bu\b", "you"),
        (r"\br\b", "are"),
        (r"\bpls\b", "please"),
        (r"\bplz\b", "please"),
        (r"\bthx\b", "thanks"),
        (r"\bgud\b", "good"),
    )
    for pattern, replacement in substitutions:
        text = re.sub(pattern, replacement, text)
    replacements = str.maketrans({"ı": "i", "İ": "i", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
                                  "ş": "s", "Ş": "s", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"})
    text = text.translate(replacements)
    return " ".join(re.findall(r"[a-z0-9]+", text))


def token_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    shortest = min(len(left), len(right))
    if shortest < 3:
        return 0.0

    distances = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i in range(len(left) + 1):
        distances[i][0] = i
    for j in range(len(right) + 1):
        distances[0][j] = j
    for i in range(1, len(left) + 1):
        for j in range(1, len(right) + 1):
            cost = 0 if left[i - 1] == right[j - 1] else 1
            distances[i][j] = min(
                distances[i - 1][j] + 1,
                distances[i][j - 1] + 1,
                distances[i - 1][j - 1] + cost,
            )
            if (
                i > 1
                and j > 1
                and left[i - 1] == right[j - 2]
                and left[i - 2] == right[j - 1]
            ):
                distances[i][j] = min(
                    distances[i][j], distances[i - 2][j - 2] + cost
                )

    distance = distances[-1][-1]
    if distance == 1:
        return 0.9
    if distance == 2 and shortest >= 7:
        return 0.8
    return 0.0


def has_fuzzy_token(text: str, words: tuple[str, ...]) -> bool:
    return any(token_similarity(token, word) >= 0.74 for token in text.split() for word in words)


def question_similarity(text: str, example: str) -> float:
    if text == example:
        return 1.0
    text_words = text.split()
    example_words = example.split()
    if not text_words or not example_words:
        return 0.0

    function_words = {
        "a", "an", "the", "is", "are", "am", "i", "you", "we", "it", "of",
        "to", "do", "does", "can", "what", "who", "how", "please", "me", "my",
        "your", "today", "tell", "could", "would", "should",
    }

    def weight(word: str) -> float:
        if word in function_words:
            return 0.15
        if word.isdigit():
            return 2.0
        return 1.0

    text_weight = sum(weight(word) for word in text_words)
    example_weight = sum(weight(word) for word in example_words)
    text_coverage = sum(
        weight(word) * max(token_similarity(word, candidate) for candidate in example_words)
        for word in text_words
    ) / text_weight
    example_coverage = sum(
        weight(word) * max(token_similarity(word, candidate) for candidate in text_words)
        for word in example_words
    ) / example_weight
    if text_coverage + example_coverage:
        token_score = 2 * text_coverage * example_coverage / (text_coverage + example_coverage)
    else:
        token_score = 0.0

    return token_score * 0.95


class CommonQuestionModel:
    arithmetic_expression = re.compile(
        r"^\s*(?:(?:what(?:['’]s| is)|calculate|compute|solve)\s+)?"
        r"(-?\d+(?:\.\d+)?)\s*"
        r"(\+|-|\*|/|×|x|plus|minus|times|multiplied by|divided by)\s*"
        r"(-?\d+(?:\.\d+)?)\s*[?!.]*\s*$",
        re.IGNORECASE,
    )

    def __init__(self, data_path: Optional[Path] = None) -> None:
        self.data_path = data_path or Path(__file__).with_name("training_data.json")
        self.entries = []
        self.last_responses = {}
        self.train()

    def train(self) -> int:
        with self.data_path.open("r", encoding="utf-8") as source:
            data = json.load(source)

        self.entries = []
        for entry in data:
            examples = [normalize(example) for example in entry["examples"]]
            examples.append(normalize(entry["intent"].replace("_", " ")))
            responses = entry.get("responses", [entry["response"]])
            if (
                not isinstance(responses, list)
                or not responses
                or not all(isinstance(response, str) for response in responses)
            ):
                raise ValueError(f"Intent {entry['intent']!r} must have one or more text responses.")
            self.entries.append({
                "intent": entry["intent"],
                "examples": examples,
                "responses": responses,
            })
        return len(self.entries)

    def choose_response(
        self,
        intent: str,
        responses: list[str],
        avoid_responses: Optional[list[str]] = None,
    ) -> str:
        previous = self.last_responses.get(intent)
        avoided = set(avoid_responses or [])
        choices = [
            response for response in responses
            if response != previous and response not in avoided
        ]
        if not choices:
            choices = [response for response in responses if response not in avoided] or responses
        response = random.choice(choices)
        self.last_responses[intent] = response
        return response

    def answer(
        self, prompt: str, avoid_responses: Optional[list[str]] = None
    ) -> tuple[str, float, str]:
        text = normalize(prompt)
        if not text:
            return "Please enter a question.", 0.0, "empty"

        arithmetic = self.arithmetic_expression.fullmatch(prompt)
        if arithmetic:
            left = float(arithmetic.group(1))
            operator = arithmetic.group(2).lower()
            right = float(arithmetic.group(3))
            if operator in {"/", "divided by"} and right == 0:
                return "Division by zero isn't defined.", 1.0, "arithmetic"
            operation = {
                "+": lambda: left + right,
                "plus": lambda: left + right,
                "-": lambda: left - right,
                "minus": lambda: left - right,
                "*": lambda: left * right,
                "x": lambda: left * right,
                "×": lambda: left * right,
                "times": lambda: left * right,
                "/": lambda: left / right,
                "divided by": lambda: left / right,
            }[operator]
            result = operation()
            return f"{left:g} {operator} {right:g} = {result:g}.", 1.0, "arithmetic"

        now = datetime.now().astimezone()
        if (
            text in {"time", "the time", "current time", "what time", "what time is it",
                     "what is the time", "tell me the time", "whats the time",
                     "whats the current time", "saat kac"}
            or re.search(r"\b(what time|current time|tell me the time|saat kac)\b", text)
            or (
                has_fuzzy_token(text, ("time",))
                and (
                    len(text.split()) <= 2
                    or max(
                        question_similarity(text, normalize(example))
                        for example in ("what time is it", "what is the time", "tell me the time")
                    ) >= 0.50
                )
            )
        ):
            time = now.strftime("%I:%M %p")
            return self.choose_response("live_time", [
                f"It's {time} in your server's local time ({now.tzname()}).",
                f"The time is {time} where the server is running ({now.tzname()}).",
                f"Right now, it's {time} in the server's timezone ({now.tzname()}).",
            ], avoid_responses), 1.0, "live_time"
        if (
            text in {"date", "the date", "today", "today date", "current date", "what date",
                     "what date is it", "what date is today", "what is the date",
                     "what is the date today", "what day is today", "what day is it",
                     "today s date", "what is today", "whats the date", "whats todays date",
                     "bugunun tarihi", "hangi gun"}
            or re.search(
                r"\b(what (?:is )?(?:the )?date|current date|what date|today s date|"
                r"what day is (?:it|today)|what is today|bugunun tarihi|hangi gun)\b",
                text,
            )
            or (
                has_fuzzy_token(text, ("today", "day"))
                and (
                    len(text.split()) <= 2
                    or max(
                        question_similarity(text, normalize(example))
                        for example in ("what is the date", "what date is today", "what day is today")
                    ) >= 0.50
                )
            )
        ):
            date = now.strftime("%A, %B %d, %Y")
            return self.choose_response("live_date", [
                f"Today is {date}.",
                f"It's {date} today.",
                f"The date today is {date}.",
            ], avoid_responses), 1.0, "live_date"

        celsius_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(celsius|c)\b", text)
        if celsius_match:
            value = float(celsius_match.group(1))
            fahrenheit = value * 9 / 5 + 32
            return self.choose_response("temperature_conversion", [
                f"{value:g}°C is {fahrenheit:g}°F.",
                f"That’s {fahrenheit:g}°F in Fahrenheit.",
                f"{value:g} degrees Celsius converts to {fahrenheit:g} degrees Fahrenheit.",
            ], avoid_responses), 1.0, "temperature_conversion"
        fahrenheit_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(fahrenheit|f)\b", text)
        if fahrenheit_match:
            value = float(fahrenheit_match.group(1))
            celsius = (value - 32) * 5 / 9
            return self.choose_response("temperature_conversion", [
                f"{value:g}°F is {celsius:g}°C.",
                f"That’s {celsius:g}°C in Celsius.",
                f"{value:g} degrees Fahrenheit converts to {celsius:g} degrees Celsius.",
            ], avoid_responses), 1.0, "temperature_conversion"

        conversions = (
            (r"(\d+(?:\.\d+)?)\s*(km|kilometers)\b", 0.621371, "km", "miles"),
            (r"(\d+(?:\.\d+)?)\s*(miles|mi)\b", 1.609344, "mile", "kilometers"),
            (r"(\d+(?:\.\d+)?)\s*(kg|kilograms)\b", 2.20462, "kg", "pounds"),
            (r"(\d+(?:\.\d+)?)\s*(lb|lbs|pounds)\b", 0.453592, "lb", "kilograms"),
        )
        for pattern, factor, source_unit, target_unit in conversions:
            match = re.search(pattern, text)
            if match:
                value = float(match.group(1))
                result = value * factor
                return self.choose_response("unit_conversion", [
                    f"{value:g} {source_unit} is about {result:.2f} {target_unit}.",
                    f"That comes to approximately {result:.2f} {target_unit}.",
                    f"{value:g} {source_unit} converts to roughly {result:.2f} {target_unit}.",
                ], avoid_responses), 1.0, "unit_conversion"

        best_entry = None
        best_score = 0.0
        for entry in self.entries:
            scores = []
            for example in entry["examples"]:
                if len(example) >= 4 and re.search(rf"\b{re.escape(example)}\b", text):
                    scores.append(0.92)
                elif len(text) >= 4 and re.search(rf"\b{re.escape(text)}\b", example):
                    scores.append(0.92)
                else:
                    scores.append(question_similarity(text, example))
            score = max(scores)
            if score > best_score or (score == best_score and score == 1.0):
                best_entry = entry
                best_score = score

        if best_entry is not None and best_score >= 0.64:
            return self.choose_response(
                best_entry["intent"], best_entry["responses"], avoid_responses
            ), best_score, best_entry["intent"]
        return (
            self.choose_response("unknown", [
                "I’m not quite sure about that one yet. Could you try asking another way?",
                "I don't know that one just yet. Give me a little more detail and I'll try to help.",
                "I'm still learning about that. Try a greeting, a common question, or a unit conversion.",
            ], avoid_responses),
            best_score,
            "unknown",
        )
