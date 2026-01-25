import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

_TRACKING_KEYS = {
    "_gl", "_ga", "_ga_YBVHZJ5VPC", "_ga_N6F0VDRT9W",
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid"
}


def normalize_url(url: str) -> str:
    """
    Normalize a URL by removing common tracking query parameters.
    Preserves essential query parameters and drops URL fragments.

    Args:
        url: Input URL to normalize.

    Returns:
        The normalized URL string.
    """
    p = urlparse(url)
    q = [(k, v) for (k, v) in parse_qsl(p.query, keep_blank_values=True) if k not in _TRACKING_KEYS]
    clean_query = urlencode(q, doseq=True)
    # drop fragment too (often unnecessary for content identity)
    return urlunparse((p.scheme, p.netloc, p.path, p.params, clean_query, ""))


def slugify(text: str, max_len: int = 80) -> str:
    """
    Convert text into a URL-safe slug.

    Lowercases input, replaces non-alphanumeric characters with hyphens,
    and truncates the result to a maximum length.

    Args:
        text: Input text to convert.
        max_len: Maximum length of the generated slug.

    Returns:
        URL-safe slug string.
    """
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:max_len] if len(text) > max_len else text
