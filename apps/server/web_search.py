import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .model import normalize

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
SEARCH_TRIGGER = re.compile(
    r"\b(search|browse|look up|find online|on the web|online|latest|recent|"
    r"current events|news|breaking)\b"
)
INFORMATION_REQUEST = re.compile(
    r"^\s*(who|what|when|where|why|how|which|whose)\b|"
    r"\b(tell me about|explain|define|describe|give me (information|details) about)\b"
)
LIST_REQUEST = re.compile(
    r"\b(applications?|uses|examples?|types|kinds|ways|components|features|"
    r"advantages|disadvantages|causes|effects|steps|reasons)\b"
)
COMPARISON_REQUEST = re.compile(
    r"\b(differentiate|compare|contrast|differences? between|versus|vs)\b"
)


class WebSearchError(Exception):
    pass


def summarize_results(query: str, results: list) -> str:
    query_terms = set(normalize(query).split()) - {
        "a", "an", "and", "are", "for", "how", "is", "of", "on", "the", "to",
        "what", "when", "where", "which", "who", "why",
    }
    candidates = []
    seen = set()

    for result_index, item in enumerate(results[:5]):
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            continue
        content = re.sub(r"\s+", " ", item["content"]).strip()
        for sentence_index, sentence in enumerate(re.split(r"(?<=[.!?])\s+", content)):
            sentence = sentence.strip()
            normalized = normalize(sentence)
            if len(sentence) < 30 or normalized in seen:
                continue
            seen.add(normalized)
            sentence_terms = set(normalized.split())
            score = len(query_terms & sentence_terms) / max(len(query_terms), 1)
            candidates.append((score, result_index, sentence_index, sentence))

    if not candidates:
        return "I couldn't find useful details in the search results."

    ranked = sorted(candidates, key=lambda candidate: (-candidate[0], candidate[1], candidate[2]))
    best_score = ranked[0][0]
    relevant = (
        [candidate for candidate in ranked if candidate[0] >= best_score * 0.75]
        if best_score
        else ranked[:3]
    )
    selected = []
    total_length = 0
    for _, _, _, sentence in relevant:
        if len(selected) == 3:
            break
        if total_length + len(sentence) > 650:
            continue
        selected.append(sentence)
        total_length += len(sentence)

    if not selected:
        return "I couldn't find a concise summary in the search results."
    return "Here’s a quick summary:\n\n" + " ".join(selected)


def format_search_answer(query: str, answer: str) -> str:
    normalized_query = normalize(query)
    is_comparison = bool(COMPARISON_REQUEST.search(normalized_query))
    if not LIST_REQUEST.search(normalized_query) and not is_comparison:
        return answer
    if re.search(r"(?m)^\s*(?:#{1,3}\s|[-*]\s|\d+[.)]\s)", answer):
        return answer

    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n", answer) if paragraph.strip()]
    if not paragraphs:
        return answer

    if len(paragraphs) == 1:
        sentences = re.split(r"(?<=[.!?])\s+", paragraphs[0])
        if len(sentences) < 3:
            return answer
        introduction = sentences[0]
        points = sentences[1:]
    else:
        introduction = paragraphs[0]
        points = [
            sentence
            for paragraph in paragraphs[1:]
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph)
        ]

    if not points:
        return answer

    if is_comparison:
        heading = "Comparison"
    elif re.search(r"\b(applications?|uses?)\b", normalized_query):
        heading = "Key applications"
    elif re.search(r"\b(types?|kinds?)\b", normalized_query):
        heading = "Common types"
    elif re.search(r"\bexamples?\b", normalized_query):
        heading = "Examples"
    elif re.search(r"\bcomponents?\b", normalized_query):
        heading = "Common components"
    else:
        heading = "Key points"
    return f"{introduction}\n\n**{heading}**\n\n" + "\n".join(
        f"- {point.strip()}" for point in points if point.strip()
    )


def should_search(prompt: str, intent: str) -> bool:
    normalized = normalize(prompt)
    if COMPARISON_REQUEST.search(normalized):
        return True
    if intent in {"live_time", "live_date"}:
        return False
    if SEARCH_TRIGGER.search(normalized):
        return True
    if intent == "weather":
        return True
    if intent != "unknown":
        return False
    return bool(
        INFORMATION_REQUEST.search(normalized)
        or prompt.strip().endswith("?")
    )


def search_web(query: str) -> tuple[str, list[dict[str, str]]]:
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise WebSearchError(
            "Web search is not configured yet. Add TAVILY_API_KEY in Vercel's Environment Variables."
        )

    query = query.strip()
    if not query:
        raise WebSearchError("Enter a question to search for.")
    if len(query) > 500:
        raise WebSearchError("That search is too long. Please shorten it to 500 characters or fewer.")

    request_body = json.dumps({
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "include_answer": "basic",
        "max_results": 5,
        "topic": "news" if re.search(r"\b(news|breaking)\b", normalize(query)) else "general",
    }).encode("utf-8")
    request = Request(
        TAVILY_SEARCH_URL,
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=15) as result:
            data = json.loads(result.read().decode("utf-8"))
    except HTTPError as error:
        if error.code in {401, 403}:
            raise WebSearchError(
                "Tavily rejected the search key. Check the TAVILY_API_KEY environment variable."
            ) from error
        raise WebSearchError(f"Web search failed with status {error.code}. Please try again.") from error
    except (TimeoutError, URLError) as error:
        raise WebSearchError("The web search service could not be reached. Please try again.") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WebSearchError("The web search service returned an unreadable response.") from error

    if not isinstance(data, dict):
        raise WebSearchError("The web search service returned an invalid response.")

    answer = data.get("answer")
    raw_results = data.get("results", [])
    sources = []
    if isinstance(raw_results, list):
        for item in raw_results[:5]:
            if (
                isinstance(item, dict)
                and isinstance(item.get("url"), str)
                and item["url"].startswith(("https://", "http://"))
            ):
                sources.append({
                    "title": str(item.get("title") or item["url"]),
                    "url": item["url"],
                })

    if isinstance(answer, str) and answer.strip():
        response = answer.strip()
    else:
        response = summarize_results(query, raw_results if isinstance(raw_results, list) else [])

    return format_search_answer(query, response), sources
