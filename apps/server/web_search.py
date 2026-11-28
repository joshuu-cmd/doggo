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


class WebSearchError(Exception):
    pass


def should_search(prompt: str, intent: str) -> bool:
    if intent in {"live_time", "live_date"}:
        return False
    return intent in {"unknown", "weather"} or bool(SEARCH_TRIGGER.search(normalize(prompt)))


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
        snippets = [
            str(item.get("content", "")).strip()
            for item in raw_results[:3]
            if isinstance(item, dict) and item.get("content")
        ] if isinstance(raw_results, list) else []
        if not snippets:
            return "I couldn't find useful web results for that query.", sources
        response = "Here's what I found:\n\n" + "\n\n".join(snippets)

    return response, sources
