#!/usr/bin/env python3
"""
matrix_crawler.py

Polite, simple web crawler called "matrix":
- obeys robots.txt
- per-domain rate limiting
- depth-limited BFS
- extracts title and visible text
- deduplicates by normalized URL
- calls a provided indexer.add_document(doc_id, text) (and will create one if none provided)

Dependencies:
    pip install requests beautifulsoup4

Usage:
    python -m matrix_crawler --seeds https://example.com --max-pages 200 --max-depth 2 --save-index matrix_index.pkl
"""
import time
import logging
import argparse
from collections import deque
from urllib.parse import urlparse, urljoin, urldefrag
from typing import Tuple, Optional

import requests
from bs4 import BeautifulSoup
from urllib import robotparser

# Lazy import SearchEngine at runtime so the module can be inspected without having
# the search engine available. If not present and the user does not request an
# internal indexer, the crawler will still run but will not index.
try:
    from search_engine import SearchEngine
except Exception:  # pragma: no cover - best-effort import
    SearchEngine = None

logger = logging.getLogger("matrix.crawler")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    scheme = parsed.scheme.lower() or "http"
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    if netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]
    normalized = f"{scheme}://{netloc}{path}"
    if parsed.query:
        normalized += "?" + parsed.query
    return normalized


def text_from_html(html: str) -> Tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "svg", "iframe"]):
        tag.decompose()
    for tag in soup.select("[aria-hidden=true], [hidden]"):
        tag.decompose()
    title = ""
    title_tag = soup.find("title")
    if title_tag and title_tag.string:
        title = title_tag.string.strip()
    texts = []
    for elem in soup.find_all(string=True):
        s = elem.strip()
        if not s:
            continue
        texts.append(s)
    body_text = " ".join(texts)
    combined = (title + "\n" + body_text).strip()
    return combined, title


class MatrixCrawler:
    """
    Polite single-process crawler named "matrix".
    indexer: object with add_document(doc_id, text) method (optional). If not
    provided and SearchEngine is importable, an internal SearchEngine(stopwords=None)
    instance will be created so pages are indexed by default.
    """

    def __init__(
        self,
        seeds,
        indexer: Optional[object] = None,
        user_agent: str = "matrix/0.1 (+https://example.com/contact)",
        per_domain_delay: float = 1.0,
        max_pages: int = 500,
        max_depth: int = 2,
        allowed_schemes=("http", "https"),
    ):
        self.seeds = list(seeds)
        self.indexer = indexer
        # If no indexer passed and SearchEngine is available, create one so
        # the crawler will actually call add_document by default.
        if self.indexer is None and SearchEngine is not None:
            logger.info("No indexer provided — creating internal SearchEngine(stopwords=None)")
            self.indexer = SearchEngine(stopwords=None)
            self._internal_indexer = True
        else:
            self._internal_indexer = False

        self.user_agent = user_agent
        self.per_domain_delay = float(per_domain_delay)
        self.max_pages = int(max_pages)
        self.max_depth = int(max_depth)
        self.allowed_schemes = set(allowed_schemes)

        self.visited = set()
        self.to_visit = deque((s, 0) for s in self.seeds)

        self.robots_cache = {}
        self.last_access = {}
        self.pages_crawled = 0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": self.user_agent})

    def _get_robots(self, parsed):
        domain = parsed.netloc.lower()
        if domain in self.robots_cache:
            return self.robots_cache[domain]
        rp = robotparser.RobotFileParser()
        robots_url = f"{parsed.scheme}://{domain}/robots.txt"
        try:
            rp.set_url(robots_url)
            rp.read()
        except Exception:
            logger.debug("Could not read robots.txt %s", robots_url)
        self.robots_cache[domain] = rp
        return rp

    def _wait_if_needed(self, parsed):
        domain = parsed.netloc.lower()
        last = self.last_access.get(domain)
        if last:
            elapsed = time.time() - last
            if elapsed < self.per_domain_delay:
                to_sleep = self.per_domain_delay - elapsed
                logger.debug("Sleeping %.2fs for domain %s", to_sleep, domain)
                time.sleep(to_sleep)
        self.last_access[domain] = time.time()

    def fetch(self, url: str) -> Tuple[Optional[str], Optional[str]]:
        try:
            parsed = urlparse(url)
            if parsed.scheme not in self.allowed_schemes:
                logger.debug("Skipping non-http(s) URL: %s", url)
                return None, None
            rp = self._get_robots(parsed)
            try:
                can_fetch = True if rp is None else rp.can_fetch(self.user_agent, url)
            except Exception:
                can_fetch = True
            if rp and not can_fetch:
                logger.info("Blocked by robots.txt: %s", url)
                return None, None
            self._wait_if_needed(parsed)
            resp = self.session.get(url, timeout=10, allow_redirects=True)
        except requests.RequestException as e:
            logger.debug("Request failed for %s : %s", url, e)
            return None, None

        if resp.status_code != 200:
            logger.debug("Non-200 status %d for %s", resp.status_code, url)
            return None, None

        content_type = resp.headers.get("Content-Type", "")
        if "text/html" not in content_type:
            logger.debug("Skipping non-html content %s (%s)", url, content_type)
            return None, None

        final_url = resp.url
        try:
            html = resp.text
        except Exception:
            logger.debug("Failed to decode response text for %s", url)
            return None, None

        return final_url, html

    def extract_links(self, html: str, base_url: str):
        soup = BeautifulSoup(html, "html.parser")
        links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith("mailto:") or href.startswith("tel:"):
                continue
            joined = urljoin(base_url, href)
            normalized = normalize_url(joined)
            links.add(normalized)
        return links

    def _doc_id_for_url(self, url: str) -> str:
        return url

    def run(self, save_index: Optional[str] = None):
        logger.info("Starting matrix crawl with seeds: %s", self.seeds)
        while self.to_visit and self.pages_crawled < self.max_pages:
            url, depth = self.to_visit.popleft()
            url = normalize_url(url)
            if url in self.visited:
                continue
            if depth > self.max_depth:
                continue

            logger.info("Crawling (depth=%d) %s", depth, url)
            final_url, html = self.fetch(url)
            if not final_url or not html:
                self.visited.add(url)
                continue
            final_url = normalize_url(final_url)
            if final_url in self.visited:
                self.visited.add(url)
                continue

            text, title = text_from_html(html)
            if not text or len(text) < 20:
                logger.debug("Page too short or empty: %s", final_url)
            else:
                doc_id = self._doc_id_for_url(final_url)
                if self.indexer:
                    try:
                        # Ensure add_document exists on the indexer
                        if not hasattr(self.indexer, "add_document"):
                            logger.warning("Provided indexer has no add_document method; skipping indexing for %s", doc_id)
                        else:
                            self.indexer.add_document(doc_id, text)
                            logger.info("Indexed %s (len=%d)", doc_id, len(text))
                    except Exception as e:
                        logger.exception("Indexing failed for %s: %s", doc_id, e)

            self.visited.add(final_url)
            self.visited.add(url)
            self.pages_crawled += 1

            if depth < self.max_depth:
                links = self.extract_links(html, final_url)
                for link in links:
                    if link not in self.visited:
                        self.to_visit.append((link, depth + 1))

        logger.info("Matrix crawl finished. Pages crawled=%d visited=%d", self.pages_crawled, len(self.visited))

        # If user requested saving the index and an indexer exists with save()
        if save_index and self.indexer:
            if hasattr(self.indexer, "save"):
                try:
                    self.indexer.save(save_index)
                    logger.info("Saved index to %s", save_index)
                except Exception:
                    logger.exception("Failed to save index to %s", save_index)
            else:
                logger.warning("Index save requested but indexer has no save() method")


def main():
    parser = argparse.ArgumentParser(description="Run the matrix crawler")
    parser.add_argument("--seeds", required=True, help="Comma-separated seed URLs")
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum pages to crawl")
    parser.add_argument("--max-depth", type=int, default=1, help="Maximum crawl depth")
    parser.add_argument("--delay", type=float, default=1.0, help="Per-domain delay in seconds")
    parser.add_argument("--save-index", default=None, help="Path to save the SearchEngine index (pickle) after crawl")
    args = parser.parse_args()

    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]

    # If SearchEngine is available and the user asked to save index, ensure we
    # create an indexer so results get stored. Otherwise, the crawler will run
    # and index only if the user passed a custom indexer programmatically.
    indexer = None
    if SearchEngine is not None:
        indexer = SearchEngine(stopwords=None)

    crawler = MatrixCrawler(seeds=seeds, indexer=indexer, user_agent="matrix/0.1 (+https://your-matrix-site.example/contact)", per_domain_delay=args.delay, max_pages=args.max_pages, max_depth=args.max_depth)
    crawler.run(save_index=args.save_index)


if __name__ == "__main__":
    main()
