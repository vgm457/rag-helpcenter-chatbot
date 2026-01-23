from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx

from app.core.utils import normalize_url


@dataclass
class FetchResult:
    url: str
    normalized_url: str
    html_path: Path


def fetch_html(url: str, out_dir: Path, timeout_s: float = 20.0) -> FetchResult:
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
