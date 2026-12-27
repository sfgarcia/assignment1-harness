from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.types import BM25Info
import math

def bm25_build(docs: list[str]):
    index = {}
    document_length = []
    n_documents = len(docs)
    for i, doc in enumerate(docs):
        tokens = tokenize(doc)
        document_length.append(len(tokens))
        for token in tokens:
            if token not in index:
                index[token] = {}
            if i not in index[token]:
                index[token][i] = 1
            else:
                index[token][i] += 1
    avg_length = sum(document_length) / len(document_length) if len(document_length) > 0 else 0

    return BM25Info(index, document_length, n_documents, avg_length)

def bm25_search(index: BM25Info, query: str, k: int) -> list[tuple[int, float]]:
    k1 = 1.5
    b = 0.75
    scores = {}
    query_tokens = set(tokenize(query))
    N = index.n_documents

    for token in query_tokens:
        n = len(index.index[token]) if token in index.index else 0
        for doc_id, freq in index.index.get(token, {}).items():
            idf = math.log((N - n + 0.5) / (n + 0.5) + 1)
            f = freq
            contribution = (idf * f * (k1 + 1)) / (f + k1 * (1 - b + b * index.document_length[doc_id] / index.avg_length))
            scores[doc_id] = contribution + scores.get(doc_id, 0)

    ordered = sorted(scores.items(), key=lambda par: (-par[1], par[0]))
    return ordered[:k]

def bm25_search_back(index: BM25Info, query: str, k: int) -> list[tuple[int, float]]:
    k1 = 1.5
    b = 0.75
    scores = []
    query_tokens = set(tokenize(query))
    for i in range(len(index.document_length)):
        score = 0
        for token in query_tokens:
            N = index.n_documents
            n = len(index.index[token]) if token in index.index else 0
            idf = math.log((N - n + 0.5) / (n + 0.5) + 1)
            f = index.index.get(token, {}).get(i, 0)
            score += (idf * f * (k1 + 1)) / (f + k1 * (1 - b + b * index.document_length[i] / index.avg_length))

        if score > 0:
            scores.append((i, score))

    scores.sort(key=lambda par: (-par[1], par[0]))
    return scores[:k]

if __name__ == "__main__":
    docs = ["Gato negro gato", "Perro negro", "Perro blanco", ""]
    expected_index = {
        "gato": {0: 2},
        "negro": {0: 1, 1: 1},
        "perro": {1: 1, 2: 1},
        "blanco": {2: 1},
    }
    resultado = bm25_build(docs)
    assert isinstance(resultado, BM25Info), "Debe retornar un BM25Info"
    assert resultado.index == expected_index, f"Indice incorrecto: {resultado.index}"
    assert resultado.document_length == [3, 2, 2, 0], f"Largos incorrectos: {resultado.document_length}"
    assert resultado.n_documents == 4, f"Total incorrecto: {resultado.n_documents}"
    assert resultado.avg_length == 1.75, f"Promedio incorrecto: {resultado.avg_length}"
    print("Caso con cuatro documentos: OK")

    vacio = bm25_build([])
    assert isinstance(vacio, BM25Info), "La lista vacia debe retornar un BM25Info"
    assert vacio.index == {}, f"Indice vacio incorrecto: {vacio.index}"
    assert vacio.document_length == [], f"Largos vacios incorrectos: {vacio.document_length}"
    assert vacio.n_documents == 0, f"Total vacio incorrecto: {vacio.n_documents}"
    assert vacio.avg_length == 0, f"Promedio vacio incorrecto: {vacio.avg_length}"
    print("Caso sin documentos: OK")
