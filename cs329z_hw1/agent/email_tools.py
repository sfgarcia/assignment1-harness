"""Read-only access to the course email archive."""

from functools import cached_property

from cs329z_hw1 import data
from cs329z_hw1.bm25 import BM25Index, bm25_build, bm25_search
from cs329z_hw1.types import Email


class EmailTools:
    @cached_property
    def emails(self) -> list[Email]:
        return data.load_emails()

    @cached_property
    def index(self) -> BM25Index:
        return bm25_build([data.email_text(email) for email in self.emails])

    @cached_property
    def by_id(self) -> dict[str, Email]:
        return {email["id"]: email for email in self.emails}

    def search_emails(self, query: str, k: int = 5) -> list[dict]:
        results = []
        for position, _ in bm25_search(self.index, query, k):
            email = self.emails[position]
            results.append({
                "id": email["id"],
                "subject": email["subject"],
                "date": email["date"],
                "snippet": email["body"][:400],
            })
        return results

    def read_email(self, email_id: str) -> Email:
        return self.by_id[email_id].copy()
