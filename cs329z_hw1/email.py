from typing import Callable
import json
from cs329z_hw1.types import Email, LMCallable


def email_qa(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:
    search_results = search(question, 5)
    emails_content = ""
    for email in search_results:
        context = {key: email.get(key) for key in ("from", "to", "date", "subject", "body")}
        emails_content += f"""
            {email.get("id")}:

            {json.dumps(context, ensure_ascii=False)}
        """

    PROMPT = f"""
        Answer the question I'll ask based on the emails provided:

        {emails_content}

        The answer should be in this format (JSON):

        {{"answer": str | None, "support": list[str]}}
        - ``answer`` is None when no answer was found.
        - ``support`` is a list of email ids, each the id of an email that
            ``search`` returned during this call. It may be empty.

        If you don't have enough evidence to answer the question, return
        a new search query to find more emails in this format (JSON):

        {{"query": str}}
    """
    response = lm([
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": question,}
    ])

    result = {"answer": None, "support": []}
    try:
        parsed = json.loads(response)
        result["answer"] = parsed.get("answer")
        result["support"] = parsed.get("support", [])
    except (json.JSONDecodeError, TypeError):
        pass

    print(parsed)

    if query := parsed.get("query"):
        search_results= search(query, 5)
        emails_content = ""
        for email in search_results:
            context = {key: email.get(key) for key in ("from", "to", "date", "subject", "body")}
            emails_content += f"""
                {email.get("id")}:
    
                {json.dumps(context, ensure_ascii=False)}
            """
        PROMPT += f"""
            More emails found:

            {emails_content}
        """
        response = lm([
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": question,}
        ])
        try:
            parsed = json.loads(response)
            result["answer"] = parsed.get("answer")
            result["support"] = parsed.get("support", [])
        except (json.JSONDecodeError, TypeError):
            pass

    return result