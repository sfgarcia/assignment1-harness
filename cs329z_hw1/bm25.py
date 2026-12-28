import math
from dataclasses import dataclass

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

if __name__ == "__main__":
    docs = ["Gato negro gato", "Perro negro", "Perro blanco", ""]
    expected_index = {
        "gato": {0: 2},
        "negro": {0: 1, 1: 1},
        "perro": {1: 1, 2: 1},
        "blanco": {2: 1},
    }
    resultado = bm25_build(docs)
    assert isinstance(resultado, BM25Index), "Debe retornar un BM25Index"
    assert resultado.postings == expected_index, f"Indice incorrecto: {resultado.postings}"
    assert resultado.document_lengths == [3, 2, 2, 0], f"Largos incorrectos: {resultado.document_lengths}"
    assert resultado.n_documents == 4, f"Total incorrecto: {resultado.n_documents}"
    assert resultado.avg_length == 1.75, f"Promedio incorrecto: {resultado.avg_length}"
    print("Caso con cuatro documentos: OK")

    vacio = bm25_build([])
    assert isinstance(vacio, BM25Index), "La lista vacia debe retornar un BM25Index"
    assert vacio.postings == {}, f"Indice vacio incorrecto: {vacio.postings}"
    assert vacio.document_lengths == [], f"Largos vacios incorrectos: {vacio.document_lengths}"
    assert vacio.n_documents == 0, f"Total vacio incorrecto: {vacio.n_documents}"
    assert vacio.avg_length == 0, f"Promedio vacio incorrecto: {vacio.avg_length}"
    print("Caso sin documentos: OK")
