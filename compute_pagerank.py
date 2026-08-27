"""
compute_pagerank.py

Compute PageRank from a SearchEngine pickle index that includes outlinks in the document metadata.
Usage:
    python compute_pagerank.py --index matrix_index.pkl --output matrix_index_with_pr.pkl --iterations 20 --damping 0.85

The script expects that each document's metadata (search_engine.docs[doc_id]["meta"]) contains an "outlinks" key with a list of URLs (doc_ids).
"""
import argparse
import pickle
from collections import defaultdict


def compute_pagerank_from_index(index_path: str, output_path: str, iterations: int = 20, damping: float = 0.85):
    with open(index_path, "rb") as f:
        payload = pickle.load(f)

    # payload is expected to follow SearchEngine.save structure
    docs = payload.get("docs", {})
    # Build adjacency list from docs meta.outlinks
    outlinks = {}
    nodes = list(docs.keys())
    for doc_id, docval in docs.items():
        meta = docval.get("meta", {}) if isinstance(docval, dict) else {}
        ol = meta.get("outlinks") if meta else None
        if ol:
            # keep only links that are within our indexed set
            outlinks[doc_id] = [u for u in ol if u in docs]
        else:
            outlinks[doc_id] = []

    N = len(nodes)
    if N == 0:
        print("No documents found in index.")
        return

    # Initialize PR
    pr = {n: 1.0 / N for n in nodes}

    for it in range(iterations):
        new_pr = {}
        sink_pr = sum(pr[n] for n in nodes if not outlinks.get(n))
        for node in nodes:
            rank = (1.0 - damping) / N
            rank += damping * sink_pr / N
            # Sum contributions from in-links
            contrib = 0.0
            for other in nodes:
                if node in outlinks.get(other, []):
                    L = len(outlinks.get(other, []))
                    if L > 0:
                        contrib += pr[other] / L
            rank += damping * contrib
            new_pr[node] = rank
        pr = new_pr
        print(f"Iteration {it+1}/{iterations} done")

    # Attach page_rank to docs' metadata
    for doc_id, score in pr.items():
        if isinstance(docs.get(doc_id), dict):
            meta = docs[doc_id].setdefault("meta", {})
            meta["page_rank"] = float(score)

    # Save back the payload (keeping other fields intact)
    payload["docs"] = docs
    with open(output_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Saved index with PageRank to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, help="Path to input index pickle")
    parser.add_argument("--output", required=True, help="Path to output index pickle with page_rank")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--damping", type=float, default=0.85)
    args = parser.parse_args()
    compute_pagerank_from_index(args.index, args.output, iterations=args.iterations, damping=args.damping)
