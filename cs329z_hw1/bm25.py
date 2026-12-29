import math
from dataclasses import dataclass
from heapq import nsmallest

from cs329z_hw1.tokenizer import tokenize


@dataclass
class BM25Index:
    """Term frequencies and document lengths for BM25 scoring."""

    postings: dict[str, dict[int, int]]
    document_lengths: list[int]
    n_documents: int
    avg_length: float


def bm25_build(docs: list[str]) -> BM25Index:
    postings = {}
    document_lengths = []
    n_documents = len(docs)
    for i, doc in enumerate(docs):
        tokens = tokenize(doc)
        document_lengths.append(len(tokens))
        for token in tokens:
            if token not in postings:
                postings[token] = {}
            if i not in postings[token]:
                postings[token][i] = 1
            else:
                postings[token][i] += 1
    avg_length = sum(document_lengths) / n_documents if n_documents else 0.0

    return BM25Index(postings, document_lengths, n_documents, avg_length)


def bm25_search(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    if k <= 0:
        return []

    k1 = 1.5
    b = 0.75
    scores = {}
    query_tokens = dict.fromkeys(tokenize(query))
    N = index.n_documents
    lengths = index.document_lengths
    avg_length = index.avg_length

    for token in query_tokens:
        matches = index.postings.get(token)
        if not matches:
            continue
        n = len(matches)
        idf = math.log((N - n + 0.5) / (n + 0.5) + 1)
        for doc_id, freq in matches.items():
            normalization = k1 * (1 - b + b * lengths[doc_id] / avg_length)
            contribution = (idf * freq * (k1 + 1)) / (freq + normalization)
            scores[doc_id] = contribution + scores.get(doc_id, 0)

    return nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))
