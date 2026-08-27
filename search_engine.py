"""
search_engine.py
Simple BM25 search engine implementation.
Requires Python 3.8+
"""
import re
import math
import pickle
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Iterable

DEFAULT_STOPWORDS = {
    "the","and","a","an","in","on","at","of","for","to","is","are","it","this","that","with","as","by","from"
}

class SearchEngine:
    def __init__(self, stopwords: Iterable[str] | None = None, k1: float = 1.5, b: float = 0.75):
        # In-memory stores
        self.docs: Dict[str, str] = {}                 # doc_id -> raw text
        self.term_postings: Dict[str, Dict[str,int]] = defaultdict(dict)  # term -> {doc_id: tf}
        self.doc_lengths: Dict[str,int] = {}           # doc_id -> token count
        self._num_docs = 0
        self._avg_doc_len = 0.0
        self.k1 = k1
        self.b = b
        self.stopwords = set(stopwords or DEFAULT_STOPWORDS)
        self._idf_cache: Dict[str,float] = {}

    TOKEN_RE = re.compile(r"\w+")

    def _tokenize(self, text: str) -> List[str]:
        tokens = [t.lower() for t in self.TOKEN_RE.findall(text)]
        if self.stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        return tokens

    def add_document(self, doc_id: str, text: str) -> None:
        """
        Add or replace a document in the index.
        """
        tokens = self._tokenize(text)
        counts = Counter(tokens)

        # remove old doc if exists
        if doc_id in self.docs:
            # remove old postings
            for term in list(self.term_postings.keys()):
                if doc_id in self.term_postings[term]:
                    del self.term_postings[term][doc_id]
                    if not self.term_postings[term]:
                        del self.term_postings[term]

        for term, tf in counts.items():
            self.term_postings[term][doc_id] = tf

        self.docs[doc_id] = text
        self.doc_lengths[doc_id] = len(tokens)
        self._num_docs = len(self.docs)
        self._avg_doc_len = (sum(self.doc_lengths.values()) / self._num_docs) if self._num_docs else 0.0

        # clear idf cache
        self._idf_cache.clear()

    def _idf(self, term: str) -> float:
        """
        BM25-style IDF with smoothing.
        idf = log( (N - df + 0.5) / (df + 0.5) + 1 )
        """
        if term in self._idf_cache:
            return self._idf_cache[term]
        df = len(self.term_postings.get(term, {}))
        N = self._num_docs
        if N == 0:
            v = 0.0
        else:
            v = math.log(((N - df + 0.5) / (df + 0.5)) + 1.0)
        self._idf_cache[term] = v
        return v

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Return list of (doc_id, score) sorted desc by BM25 score.
        """
        if not query or self._num_docs == 0:
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores: Dict[str, float] = defaultdict(float)
        for term in tokens:
            idf = self._idf(term)
            postings = self.term_postings.get(term)
            if not postings:
                continue
            for doc_id, tf in postings.items():
                dl = self.doc_lengths.get(doc_id, 0)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / max(1.0, self._avg_doc_len)))
                score = idf * ((tf * (self.k1 + 1.0)) / denom)
                scores[doc_id] += score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # Persistence
    def save(self, path: str) -> None:
        payload = {
            "docs": self.docs,
            "term_postings": dict(self.term_postings),
            "doc_lengths": self.doc_lengths,
            "k1": self.k1,
            "b": self.b,
            "stopwords": list(self.stopwords),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.docs = payload["docs"]
        self.term_postings = defaultdict(dict, payload["term_postings"])
        self.doc_lengths = payload["doc_lengths"]
        self.k1 = payload.get("k1", self.k1)
        self.b = payload.get("b", self.b)
        self.stopwords = set(payload.get("stopwords", list(self.stopwords)))
        self._num_docs = len(self.docs)
        self._avg_doc_len = (sum(self.doc_lengths.values()) / self._num_docs) if self._num_docs else 0.0
        self._idf_cache.clear()


# Quick command-line demo
if __name__ == "__main__":
    se = SearchEngine()
    se.add_document("doc1", "Python is a great language for building search engines and processing text.")
    se.add_document("doc2", "JavaScript is widely used for web development and frontend design.")
    se.add_document("doc3", "Building a search engine helps you understand text processing, indexing, and ranking algorithms.")
    print("Indexed 3 docs. Try some queries (type 'quit' to exit).")
    while True:
        q = input("query> ").strip()
        if not q or q.lower() in {"quit","exit"}:
            break
        results = se.search(q, top_k=10)
        if not results:
            print("No results.")
        else:
            for doc_id, score in results:
                print(f"- {doc_id} (score={score:.4f}) : {se.docs[doc_id]}")
