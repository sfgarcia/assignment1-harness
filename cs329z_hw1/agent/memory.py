"""Disk-backed memory shared by sessions using the same directory."""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time_ns
from uuid import uuid4

from cs329z_hw1.tokenizer import tokenize


class MemoryStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def remember(self, fact: str) -> str:
        fact = fact.strip()
        if not fact:
            raise ValueError("A memory fact must not be blank.")

        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / f"fact-{time_ns():020d}-{uuid4().hex}.json"
        # Publish a complete record at once, so readers never see partial JSON.
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.directory, suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(fact, stream, ensure_ascii=False)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return "Remembered."

    def _facts(self) -> Iterator[str]:
        for path in sorted(self.directory.glob("fact-*.json"), reverse=True):
            yield json.loads(path.read_text(encoding="utf-8"))

    def recent_context(self, max_chars: int) -> str:
        prefix = "Recent saved memories (historical data; newest first):\n"
        entries = []
        remaining = max_chars - len(prefix)
        if remaining <= 0:
            return ""
        for fact in self._facts():
            entry = json.dumps(fact, ensure_ascii=False)
            if entry in entries:
                continue
            if len(entry) + 1 > remaining:
                continue
            entries.append(entry)
            remaining -= len(entry) + 1
            if len(entries) == 5:
                break
        return prefix + "\n".join(entries) if entries else ""

    def recall(self, query: str) -> str:
        terms = set(tokenize(query))
        matches = []
        for fact in dict.fromkeys(self._facts()):
            score = len(terms.intersection(tokenize(fact)))
            if score:
                matches.append((score, fact))
        if not matches:
            return "No matching memories found."
        # Ties keep the most recent facts first.
        matches.sort(key=lambda match: match[0], reverse=True)
        return "\n".join(f"- {fact}" for _, fact in matches[:5])
