import json
import re
import unicodedata
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from typing import Optional


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    replacements = str.maketrans({"ı": "i", "İ": "i", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
                                  "ş": "s", "Ş": "s", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"})
    text = text.translate(replacements)
    return " ".join(re.findall(r"[a-z0-9]+", text))


class CommonQuestionModel:
    def __init__(self, data_path: Optional[Path] = None) -> None:
        self.data_path = data_path or Path(__file__).with_name("training_data.json")
        self.entries = []
        self.train()

    def train(self) -> int:
        with self.data_path.open("r", encoding="utf-8") as source:
            data = json.load(source)

        self.entries = []
        for entry in data:
            examples = [normalize(example) for example in entry["examples"]]
            examples.append(normalize(entry["intent"].replace("_", " ")))
            self.entries.append({"intent": entry["intent"], "examples": examples, "response": entry["response"]})
        return len(self.entries)

    def answer(self, prompt: str) -> tuple[str, float, str]:
        text = normalize(prompt)
        if not text:
            return "Please enter a question.", 0.0, "empty"

        now = datetime.now().astimezone()
        if (
            text in {"time", "the time", "current time", "what time", "what time is it",
                     "what is the time", "tell me the time", "whats the time",
                     "whats the current time", "saat kac"}
            or re.search(r"\b(what time|current time|tell me the time|saat kac)\b", text)
        ):
            return f"It is {now.strftime('%I:%M %p')} in your server's local timezone ({now.tzname()}).", 1.0, "live_time"
        if (
            text in {"date", "the date", "today", "today date", "current date", "what date",
                     "what date is it", "what date is today", "today s date", "what day is today",
                     "bugunun tarihi", "hangi gun"}
            or re.search(r"\b(what date|current date|today s date|what day is today|bugunun tarihi|hangi gun)\b", text)
        ):
            return f"Today is {now.strftime('%A, %B %d, %Y')}.", 1.0, "live_date"

        celsius_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(celsius|c)\b", text)
        if celsius_match:
            value = float(celsius_match.group(1))
            fahrenheit = value * 9 / 5 + 32
            return f"{value:g} degrees Celsius is {fahrenheit:g} degrees Fahrenheit.", 1.0, "temperature_conversion"
        fahrenheit_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:degrees?\s*)?(fahrenheit|f)\b", text)
        if fahrenheit_match:
            value = float(fahrenheit_match.group(1))
            celsius = (value - 32) * 5 / 9
            return f"{value:g} degrees Fahrenheit is {celsius:g} degrees Celsius.", 1.0, "temperature_conversion"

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
                return f"{value:g} {source_unit} is approximately {result:.2f} {target_unit}.", 1.0, "unit_conversion"

        best_entry = None
        best_score = 0.0
        for entry in self.entries:
            scores = []
            for example in entry["examples"]:
                if text == example:
                    scores.append(1.0)
                elif len(example) >= 4 and re.search(rf"\b{re.escape(example)}\b", text):
                    scores.append(0.92)
                elif len(text) >= 4 and re.search(rf"\b{re.escape(text)}\b", example):
                    scores.append(0.92)
                else:
                    scores.append(SequenceMatcher(None, text, example).ratio())
            score = max(scores)
            if score > best_score or (score == best_score and score == 1.0):
                best_entry = entry
                best_score = score

        if best_entry is not None and best_score >= 0.58:
            return best_entry["response"], best_score, best_entry["intent"]
        return (
            "I’m not sure how to answer that yet. Try asking a common question or greeting.",
            best_score,
            "unknown",
        )
