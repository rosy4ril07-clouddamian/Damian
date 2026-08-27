"""
api.py
Minimal FastAPI wrapper around the SearchEngine.
Run: uvicorn api:app --reload
"""
from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import List
import uvicorn

from search_engine import SearchEngine

INDEX_PATH = "index.pickle"
engine = SearchEngine()
try:
    engine.load(INDEX_PATH)
    print(f"Loaded index from {INDEX_PATH} ({len(engine.docs)} docs).")
except Exception:
    print("No index found at", INDEX_PATH, "- start crawler first and create the index.")

app = FastAPI(title="Matrix Search API")

class Result(BaseModel):
    doc_id: str
    score: float
    snippet: str

@app.get("/search", response_model=List[Result])
def search(q: str = Query(..., min_length=1), top_k: int = 10):
    results = engine.search(q, top_k=top_k)
    out = []
    for doc_id, score in results:
        text = engine.docs.get(doc_id, "")
        snippet = text[:300].replace("\n"," ").strip()
        out.append(Result(doc_id=doc_id, score=score, snippet=snippet))
    return out

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
