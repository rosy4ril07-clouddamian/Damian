"""
crawler.py
Very small crawler that fetches text from pages and indexes them using SearchEngine.
Be polite: this is for small sites. Do not crawl large sites without obeying robots.txt and rate limits.
"""
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urldefrag, urlparse
import time
import argparse

from search_engine import SearchEngine


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    # remove scripts/styles
    for tag in soup(["script","style","noscript"]):
        tag.decompose()
    text = soup.get_text(separator=" ")
    return " ".join(text.split())


def crawl(seed_urls, max_pages=100, delay=0.5, save_path="index.pickle"):
    engine = SearchEngine()
    seen = set()
    queue = list(seed_urls)
    while queue and len(seen) < max_pages:
        url = queue.pop(0)
        url = urldefrag(url)[0]  # remove fragment
        if url in seen:
            continue
        try:
            resp = requests.get(url, timeout=8, headers={"User-Agent":"MatrixSearchBot/0.1"})
            if resp.status_code != 200 or 'text/html' not in resp.headers.get('Content-Type',''):
                continue
            html = resp.text
            text = extract_text(html)
            doc_id = url
            engine.add_document(doc_id, text)
            seen.add(url)
            print(f"Indexed: {url} ({len(text.split())} tokens)")
            # enqueue same-domain links
            soup = BeautifulSoup(html, "html.parser")
            base = urlparse(url).netloc
            for a in soup.find_all("a", href=True):
                href = urljoin(url, a["href"])
                href = urldefrag(href)[0]
                if href.startswith("mailto:") or href.startswith("tel:"):
                    continue
                p = urlparse(href)
                # stay in same domain (optional); comment out to crawl across domains
                if p.netloc and p.netloc != base:
                    continue
                if href not in seen and href not in queue:
                    queue.append(href)
            time.sleep(delay)
        except Exception as e:
            print("Error fetching", url, e)
    engine.save(save_path)
    print(f"Saved index to {save_path} with {len(seen)} docs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="+", help="Seed URL(s) to start crawling")
    parser.add_argument("--max", type=int, default=50, help="Max pages to index")
    parser.add_argument("--out", default="index.pickle", help="Index output file")
    args = parser.parse_args()
    crawl(args.seeds, max_pages=args.max, save_path=args.out)
