import json

from cs329z_hw1.types import Email, LMCallable


PROMPT = """
    Create a daily digest of the emails provided. The digest must be at least 300 words long.

    For each urgent email it contains the name of the company, project or
    site that email is about; it contains no term listed for the
    ignore emails.
"""


def daily_digest(emails: list[Email], lm: LMCallable) -> str:
    if not emails:
        return ""

    email_prompt = ""
    for i, email in enumerate(emails):
        context = {key: email.get(key) for key in ("from", "to", "date", "subject", "body")}
        email_prompt += f"""
            <email_{i}_context> {json.dumps(context, ensure_ascii=False)}
        """

    print(email_prompt)
    response = lm([
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": email_prompt},
    ])

    return response