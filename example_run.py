# example_run.py
# Small helper to run matrix crawler programmatically and save the index.

from search_engine import SearchEngine
from matrix_crawler import MatrixCrawler


def run_example():
    se = SearchEngine(stopwords=None)
    seeds = ["https://example.com"]
    crawler = MatrixCrawler(seeds=seeds, indexer=se, user_agent="matrix/0.1 (+https://your-matrix-site.example/contact)", per_domain_delay=1.0, max_pages=50, max_depth=1)
    crawler.run(save_index="matrix_index.pkl")


if __name__ == "__main__":
    run_example()
