"""
search_engine.py
Improved BM25 search engine with stemming, metadata support, and PageRank combination.
Requires Python 3.8+ (typing uses | for unions) and NLTK for stemming (pip install nltk).
"""
import re
import math
import pickle
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Iterable, Optional

# Porter stemmer from nltk (install with `pip install nltk`)
try:
    from nltk.stem.porter import PorterStemmer
except Exception:  # pragma: no cover - best-effort import
    PorterStemmer = None

DEFAULT_STOPWORDS = {
    "the","and","a","an","in","on","at","of","for","to","is","are","it","this","that","with","as","by","from"
}


class SearchEngine:
    """
    SearchEngine with BM25 first-stage retrieval, optional stemming, and the ability
    to combine BM25 scores with a stored PageRank score (or any numeric page score)
    kept in document metadata.

    Data model changes (backwards compatible when loading old pickles):
    - self.docs: Dict[str, Dict] where value = {"text": str, "meta": dict}
      previously this was doc_id -> raw text.

    add_document signature updated to: add_document(doc_id: str, text: str, metadata: dict | None = None)
    """

    TOKEN_RE = re.compile(r"\w+")

    def __init__(self, stopwords: Iterable[str] | None = None, k1: float = 1.5, b: float = 0.75, use_stemming: bool = True, page_rank_weight: float = 1.0):
        # In-memory stores
        # docs: doc_id -> {"text": ..., "meta": {...}}
        self.docs: Dict[str, Dict] = {}
        self.term_postings: Dict[str, Dict[str,int]] = defaultdict(dict)  # term -> {doc_id: tf}
        self.doc_lengths: Dict[str,int] = {}           # doc_id -> token count
        self._num_docs = 0
        self._avg_doc_len = 0.0
        self.k1 = k1
        self.b = b
        self.stopwords = set(stopwords or DEFAULT_STOPWORDS)
        self._idf_cache: Dict[str,float] = {}

        # Stemming
        self.use_stemming = use_stemming and (PorterStemmer is not None)
        self.stemmer = PorterStemmer() if self.use_stemming else None

        # Weight given to normalized page score (e.g., PageRank) when combining with BM25
        # final_score = bm25_score + page_rank_weight * (page_score / max_page_score)
        self.page_rank_weight = float(page_rank_weight)

    def _tokenize(self, text: str) -> List[str]:
        tokens = [t.lower() for t in self.TOKEN_RE.findall(text)]
        if self.stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        if self.use_stemming and self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        return tokens

    def add_document(self, doc_id: str, text: str, metadata: Dict | None = None) -> None:
        """
        Add or replace a document in the index. metadata is an arbitrary dict stored
        with the document (useful keys: title, url, outlinks (list), page_rank (float)).
        """
        meta = metadata or {}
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

        # store structured doc
        self.docs[doc_id] = {"text": text, "meta": meta}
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
        Return list of (doc_id, score) sorted desc by combined score (BM25 + page_score).
        """
        if not query or self._num_docs == 0:
            return []

        qtokens = self._tokenize(query)
        if not qtokens:
            return []

        scores: Dict[str, float] = defaultdict(float)
        for term in qtokens:
            idf = self._idf(term)
            postings = self.term_postings.get(term)
            if not postings:
                continue
            for doc_id, tf in postings.items():
                dl = self.doc_lengths.get(doc_id, 0)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / max(1.0, self._avg_doc_len)))
                score = idf * ((tf * (self.k1 + 1.0)) / denom)
                scores[doc_id] += score

        if not scores:
            return []

        # Combine with page rank / page score if present
        # Collect page scores
        page_scores = {doc_id: (self.docs[doc_id]["meta"].get("page_rank") if self.docs[doc_id]["meta"] else None) for doc_id in scores.keys()}
        # Normalize page scores
        numeric_scores = {d: s for d, s in page_scores.items() if isinstance(s, (int, float))}
        max_pr = max(numeric_scores.values()) if numeric_scores else 0.0

        final_scores: Dict[str, float] = {}
        for doc_id, bm25 in scores.items():
            final = bm25
            pr = page_scores.get(doc_id)
            if isinstance(pr, (int, float)) and max_pr > 0:
                final += self.page_rank_weight * (pr / max_pr)

            # small boost if terms appear in title
            title = self.docs[doc_id]["meta"].get("title") if self.docs[doc_id]["meta"] else None
            if title:
                title_tokens = set(self._tokenize(title))
                match_count = len(title_tokens.intersection(qtokens))
                if match_count:
                    final *= (1.0 + 0.1 * match_count)

            final_scores[doc_id] = final

        ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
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
            "use_stemming": self.use_stemming,
            "page_rank_weight": self.page_rank_weight,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)

        # If the payload is from the older format where docs were raw text,
        # detect and convert to new structured format.
        raw_docs = payload.get("docs")
        if raw_docs and isinstance(next(iter(raw_docs.values())), str):
            # Old format: docs: doc_id -> text
            converted = {doc_id: {"text": text, "meta": {}} for doc_id, text in raw_docs.items()}
            self.docs = converted
        else:
            self.docs = raw_docs or {}

        self.term_postings = defaultdict(dict, payload.get("term_postings", {}))
        self.doc_lengths = payload.get("doc_lengths", {})
        self.k1 = payload.get("k1", self.k1)
        self.b = payload.get("b", self.b)
        self.stopwords = set(payload.get("stopwords", list(self.stopwords)))
        self.use_stemming = payload.get("use_stemming", self.use_stemming)
        if self.use_stemming and PorterStemmer is not None:
            self.stemmer = PorterStemmer()
        self.page_rank_weight = payload.get("page_rank_weight", self.page_rank_weight)
        self._num_docs = len(self.docs)
        self._avg_doc_len = (sum(self.doc_lengths.values()) / self._num_docs) if self._num_docs else 0.0
        self._idf_cache.clear()

    # Helper to bulk-update page ranks (dict doc_id -> float) and store in meta
    def set_page_ranks(self, pr_map: Dict[str, float]) -> None:
        for doc_id, pr in pr_map.items():
            if doc_id in self.docs:
                meta = self.docs[doc_id].setdefault("meta", {})
                meta["page_rank"] = float(pr)

        # No index structure changes, but clear caches in case
        self._idf_cache.clear()
