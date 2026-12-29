"""Search and read company documents using a BM25 index."""

import re
from bisect import bisect_left
from dataclasses import dataclass

from cs329z_hw1.bm25 import BM25Index, bm25_build, bm25_search
from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.tokens import CHARS_PER_TOKEN
from cs329z_hw1.types import DocWindow, SearchResult

SNIPPET_MAX_CHARS = 150 * CHARS_PER_TOKEN
WINDOW_MAX_CHARS = 1500 * CHARS_PER_TOKEN


@dataclass
class DocumentIndex:
    bm25: BM25Index
    documents: list[dict]
    by_doc_id: dict[str, dict]


def build_doc_index(docs: list[dict]) -> DocumentIndex:
    documents = [doc.copy() for doc in docs]
    bm25 = bm25_build([doc["text"] for doc in documents])
    by_doc_id = {doc["doc_id"]: doc for doc in documents}
    return DocumentIndex(bm25, documents, by_doc_id)


def _search_snippet(text: str, query_terms: set[str]) -> str:
    if len(text) <= SNIPPET_MAX_CHARS:
        return text.strip()

    # Match the same tokens as BM25, retaining character offsets for the quote.
    lowercase = text.lower()
    matches = [
        (word.group(), *word.span())
        for word in re.finditer(r"[a-z0-9]+", lowercase)
        if word.group() in query_terms
    ]
    if not matches:
        return text[:SNIPPET_MAX_CHARS].strip()

    if len(lowercase) != len(text):
        # Some characters take more than one code point when lowercased.
        original_offsets = [
            offset
            for offset, char in enumerate(text)
            for _ in char.lower()
        ]
        matches = [
            (term, original_offsets[start], original_offsets[end - 1] + 1)
            for term, start, end in matches
        ]

    positions_by_term: dict[str, list[int]] = {}
    for term, start, _ in matches:
        positions_by_term.setdefault(term, []).append(start)

    best_start, best_coverage = 0, -1
    for _, start, end in matches:
        context_before = max(0, (SNIPPET_MAX_CHARS - (end - start)) // 2)
        window_start = min(max(0, start - context_before), len(text) - SNIPPET_MAX_CHARS)
        window_end = window_start + SNIPPET_MAX_CHARS
        coverage = sum(
            bisect_left(positions, window_end) > bisect_left(positions, window_start)
            for positions in positions_by_term.values()
        )
        if coverage > best_coverage:
            best_start, best_coverage = window_start, coverage

    return text[best_start:best_start + SNIPPET_MAX_CHARS].strip()


def search_docs(index: DocumentIndex, query: str, k: int = 5) -> list[SearchResult]:
    query_terms = set(tokenize(query))
    results: list[SearchResult] = []
    for position, _ in bm25_search(index.bm25, query, k):
        doc = index.documents[position]
        results.append(SearchResult(
            doc_id=doc["doc_id"],
            title=doc["title"],
            snippet=_search_snippet(doc["text"], query_terms),
        ))
    return results


def read_doc(index: DocumentIndex, doc_id: str, start_line: int = 1) -> DocWindow:
    lines = index.by_doc_id[doc_id]["text"].splitlines()
    total_lines = len(lines)
    if not 1 <= start_line <= total_lines:
        raise ValueError(f"Start line {start_line} must be between 1 and {total_lines}.")

    window = []
    window_length = 0
    for line in lines[start_line - 1:]:
        next_length = window_length + len(line) + bool(window)
        if next_length > WINDOW_MAX_CHARS:
            break
        window.append(line)
        window_length = next_length

    if not window:
        raise ValueError(f"Line {start_line} exceeds the document window budget.")

    return DocWindow(
        doc_id=doc_id,
        start_line=start_line,
        end_line=start_line + len(window) - 1,
        total_lines=total_lines,
        text="\n".join(window),
    )
