# Matrix Search — powered by your code

This repo now includes a small search engine built from your original implementation.

Files added:
- search_engine.py  (BM25-based index & search)
- crawler.py        (simple crawler to fetch pages and build an index)
- api.py            (FastAPI endpoint /search)
- requirements.txt  (Python dependencies)

Quickstart
1. Create a venv and install dependencies:
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt

2. Crawl and build an index (example):
   python crawler.py https://example.com --max 50 --out index.pickle

3. Run the API:
   uvicorn api:app --reload --port 8000

4. Query:
   http://localhost:8000/search?q=your+query

Notes
- This is a small-scale engine for documents you index; it is not a distributed web-scale search like Google.
- To add an LLM-powered answerer (RAG) or semantic embeddings, we can extend the API next.
