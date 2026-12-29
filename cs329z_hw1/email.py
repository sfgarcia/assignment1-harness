import json
from typing import Callable

from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.types import Email, LMCallable

MAX_SEARCHES = 3


def email_qa(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:
    prompt = """Answer the question based on the emails provided.
Return JSON: {"answer": string or null, "support": [email ids]}.
Use null if no answer was found. Support must contain only IDs of emails
returned by search. If there is not enough evidence, instead return a new
search query as JSON: {"query": "search terms"}."""

    query = question
    searched_terms: set[frozenset[str]] = set()
    found_ids = set()
    result = {"answer": None, "support": []}

    for attempt in range(MAX_SEARCHES):
        terms = frozenset(tokenize(query))
        if terms in searched_terms:
            break
        searched_terms.add(terms)
        emails = search(query, 5)
        found_ids.update(email["id"] for email in emails)
        contexts = [
            {key: email.get(key) for key in ("id", "from", "to", "date", "subject", "body")}
            for email in emails
        ]
        prompt += "\nEmails found:\n" + json.dumps(contexts, ensure_ascii=False)
        if attempt == MAX_SEARCHES - 1:
            prompt += (
                "\nNo searches remain. Return the final answer with supporting email IDs, "
                "or return a null answer if the emails do not establish it."
            )
        response = lm([
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ])

        try:
            parsed = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            break
        if not isinstance(parsed, dict):
            break

        answer = parsed.get("answer")
        support = parsed.get("support")
        result = {
            "answer": answer if isinstance(answer, str) else None,
            "support": [item for item in support if isinstance(item, str) and item in found_ids]
            if isinstance(support, list) else [],
        }
        query = parsed.get("query")
        if not isinstance(query, str) or not query.strip():
            break

    return result
