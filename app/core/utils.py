import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_TRACKING_KEYS = {
    "_gl", "_ga", "_ga_YBVHZJ5VPC", "_ga_N6F0VDRT9W",
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid"
}


def normalize_url(url: str) -> str:
    """
    Remove tracking query params while keeping essential ones.
    """
    p = urlparse(url)
    q = [(k, v) for (k, v) in parse_qsl(p.query, keep_blank_values=True) if k not in _TRACKING_KEYS]
    clean_query = urlencode(q, doseq=True)
    # drop fragment too (often unnecessary for content identity)
    return urlunparse((p.scheme, p.netloc, p.path, p.params, clean_query, ""))


def slugify(text: str, max_len: int = 80) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:max_len] if len(text) > max_len else text
