from dataclasses import dataclass
from pathlib import Path

import httpx

from app.core.utils import normalize_url


@dataclass
class FetchResult:
    """
    Result of fetching and caching an HTML page.

    Attributes:
        url: Original URL as provided.
        normalized_url: Cleaned URL (tracking params removed).
        html_path: Path to cached HTML file on disk.
    """

    url: str
    normalized_url: str
    html_path: Path


def fetch_html(url: str, out_dir: Path, timeout_s: float = 20.0) -> FetchResult:
    """
    Fetch HTML from a URL and cache it locally.
    If the file already exists in cache, returns immediately without making an HTTP request.

    Args:
        url: URL to fetch (will be normalized before requesting).
        out_dir: Directory to store cached HTML files.
        timeout_s: Request timeout in seconds (default: 20.0).

    Returns:
        FetchResult with original URL, normalized URL, and path to cached HTML.

    Raises:
        httpx.HTTPStatusError: If the request fails (non-2xx status).
        httpx.TimeoutException: If the request exceeds timeout_s.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    normalized = normalize_url(url)

    # stable filename from normalized url path
    safe_name = normalized.replace("https://", "").replace("http://", "").replace("/", "_")
    html_path = out_dir / f"{safe_name}.html"

    if html_path.exists():
        return FetchResult(url=url, normalized_url=normalized, html_path=html_path)

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0; +https://example.com/bot)"
    }
    with httpx.Client(timeout=timeout_s, follow_redirects=True, headers=headers) as client:
        r = client.get(normalized)
        r.raise_for_status()
        html_path.write_text(r.text, encoding="utf-8")

    return FetchResult(url=url, normalized_url=normalized, html_path=html_path)
