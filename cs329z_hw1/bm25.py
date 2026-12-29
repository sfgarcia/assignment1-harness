import math
from dataclasses import dataclass

from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.tokens import count_tokens
from cs329z_hw1.types import DocWindow, SearchResult


@dataclass
class BM25Index:
    """Term frequencies and document lengths for BM25 scoring."""

    postings: dict[str, dict[int, int]]
    document_lengths: list[int]
    n_documents: int
    avg_length: float

@dataclass
class DocumentIndex:
    bm25: BM25Index
    documents: list[dict]
    by_doc_id: dict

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
    k1 = 1.5
    b = 0.75
    scores = {}
    query_tokens = set(tokenize(query))
    N = index.n_documents

    for token in query_tokens:
        matches = index.postings.get(token, {})
        n = len(matches)
        for doc_id, freq in matches.items():
            idf = math.log((N - n + 0.5) / (n + 0.5) + 1)
            f = freq
            contribution = (idf * f * (k1 + 1)) / (f + k1 * (1 - b + b * index.document_lengths[doc_id] / index.avg_length))
            scores[doc_id] = contribution + scores.get(doc_id, 0)

    ordered = sorted(scores.items(), key=lambda par: (-par[1], par[0]))
    return ordered[:k]

def build_doc_index(docs: list[dict]) -> DocumentIndex:
    bm25 = bm25_build([doc["text"] for doc in docs])
    by_doc_id = {doc["doc_id"]: doc for doc in docs}
    return DocumentIndex(bm25, docs, by_doc_id)

def search_docs(index: DocumentIndex, query: str, k: int = 5) -> list[SearchResult]:
    search = bm25_search(index.bm25, query, k)
    docs: list[SearchResult] = []
    for i, score in search[:k]:
        doc = index.documents[i]
        doc = SearchResult(doc_id=doc["doc_id"], title=doc["title"], snippet=doc["text"][:100])
        docs.append(doc)
    return docs

def read_doc(index: DocumentIndex, doc_id: str, start_line: int = 1) -> DocWindow:
    doc: str = index.by_doc_id[doc_id]["text"]
    lines = doc.splitlines()
    if not 1 <= start_line <= len(lines):
        raise ValueError(f"Start line {start_line} is outside of allowed bounds 1 and {len(lines)}")

    end_line = start_line
    choosen_text = "\n".join(lines[start_line - 1:end_line])
    candidate_text = choosen_text

    while count_tokens(candidate_text) <= 1500 and end_line < len(lines) + 1:
        choosen_text = candidate_text
        end_line += 1
        candidate_text = "\n".join(lines[start_line - 1:end_line])

    return DocWindow(doc_id=doc_id, start_line=start_line, end_line=end_line - 1, total_lines=len(lines), text=choosen_text)