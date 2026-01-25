import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from bs4 import BeautifulSoup, NavigableString, Tag

logger = logging.getLogger(__name__)


@dataclass
class Section:
    """
    A section extracted from a help center article.

    Attributes:
        heading: Section heading text (e.g., H2/H3 content).
        level: Heading level (2 for H2, 3 for H3).
        text: Section content as markdown-ish plain text.
    """

    heading: str
    level: int
    text: str


@dataclass
class ParsedArticle:
    """
    Structured representation of a parsed help center article.

    Attributes:
        url: Canonical article URL.
        title: Article title (from H1 or <title> tag).
        sections: List of sections with headings and content.
    """

    url: str
    title: str
    sections: List[Section]


def _get_main_content_node(soup: BeautifulSoup) -> Tag:
    """
    Extract the main content container from help center HTML.

    Tries common selectors for Zendesk/Help Center pages, falls back to <body>.
    """
    # Most robust first
    for selector in [
        "article",
        "main",
        "div.article-body",
        "div.article-content",
        "div#main-content",
    ]:
        node = soup.select_one(selector)
        if isinstance(node, Tag):
            return node
    return soup.body if soup.body else soup


def _extract_title(soup: BeautifulSoup) -> str:
    """Extract article title from H1 tag, falling back to <title> tag."""
    h1 = soup.find(["h1"])
    if h1 and h1.get_text(strip=True):
        return h1.get_text(" ", strip=True)
    if soup.title and soup.title.get_text(strip=True):
        return soup.title.get_text(" ", strip=True)
    return "Untitled"


def _as_markdownish_text(nodes: List[Tag]) -> str:
    """
    Convert HTML nodes to readable plain text with structure preservation.

    Preserves:
      - Paragraphs (separated by blank lines)
      - Lists (bullet format)
      - Code blocks (wrapped in backticks)
      - Blockquotes (prefixed with >)

    Args:
        nodes: List of BeautifulSoup Tag elements.

    Returns:
        Formatted plain text with markdown-like structure.
    """
    lines: List[str] = []

    def handle_node(n: Tag) -> None:
        name = n.name.lower()

        if name in {"p"}:
            txt = n.get_text(" ", strip=True)
            if txt:
                lines.append(txt)
                lines.append("")  # blank line

        elif name in {"ul", "ol"}:
            items = n.find_all("li", recursive=False) or n.find_all("li")
            for li in items:
                li_txt = li.get_text(" ", strip=True)
                if li_txt:
                    lines.append(f"- {li_txt}")
            lines.append("")

        elif name in {"pre", "code"}:
            txt = n.get_text("\n", strip=True)
            if txt:
                lines.append(f"`{txt}`")
                lines.append("")

        elif name in {"blockquote"}:
            txt = n.get_text(" ", strip=True)
            if txt:
                lines.append(f"> {txt}")
                lines.append("")

        else:
            # default: treat as paragraph-ish
            txt = n.get_text(" ", strip=True)
            if txt:
                lines.append(txt)
                lines.append("")

    for n in nodes:
        if isinstance(n, Tag):
            handle_node(n)

    # Cleanup extra blank lines
    out = "\n".join(lines).strip()
    out = "\n\n".join([blk.strip() for blk in out.split("\n\n") if blk.strip()])
    return out


def parse_help_center_article(html_path: Path, url: str) -> ParsedArticle:
    """
    Parse a help center HTML file into structured sections.

    Extracts title, sections (based on H2/H3 headings), and content while
    preserving formatting like lists, code blocks, and paragraphs.

    Args:
        html_path: Path to cached HTML file.
        url: Canonical article URL (for metadata).

    Returns:
        ParsedArticle with title and structured sections.

    Notes:
        - Logs warnings if no sections found or content is suspiciously short
        - Adds "Overview" section for content before first heading
        - Skips navigation elements (script, style, nav tags)
    """
    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    title = _extract_title(soup)
    main = _get_main_content_node(soup)

    # Build sections based on headings (H2 and H3)
    headings = main.find_all(["h2", "h3"])

    sections: List[Section] = []
    if not headings:
        # Fallback: whole article as one section
        text = main.get_text("\n", strip=True)
        sections.append(Section(heading="Content", level=2, text=text))

        if len(sections) == 0:
            logger.warning(f"No sections extracted from {url}")
        total_text = sum(len(s.text) for s in sections)
        if total_text < 100:
            logger.warning(f"Suspiciously short content ({total_text} chars) from {url}")

        return ParsedArticle(url=url, title=title, sections=sections)

    # Collect content between headings
    for _, h in enumerate(headings):
        heading_txt = h.get_text(" ", strip=True)
        level = 2 if h.name.lower() == "h2" else 3

        # Everything until the next heading
        content_nodes: List[Tag] = []
        for sib in h.next_siblings:
            if isinstance(sib, NavigableString):
                continue
            if isinstance(sib, Tag) and sib.name and sib.name.lower() in {"h2", "h3"}:
                break
            if isinstance(sib, Tag):
                # Skip noisy elements
                if sib.name.lower() in {"script", "style", "nav"}:
                    continue
                content_nodes.append(sib)

        text = _as_markdownish_text(content_nodes)
        if text:
            sections.append(Section(heading=heading_txt, level=level, text=text))

    # Add intro (content before first heading) as a section
    first_h = headings[0]
    intro_nodes: List[Tag] = []
    for child in list(first_h.previous_siblings):
        if isinstance(child, Tag) and child.name and child.name.lower() not in {"script", "style", "nav"}:
            intro_nodes.append(child)
    intro_nodes = list(reversed(intro_nodes))
    intro_text = _as_markdownish_text(intro_nodes)
    if intro_text:
        sections.insert(0, Section(heading="Overview", level=2, text=intro_text))

    return ParsedArticle(url=url, title=title, sections=sections)


def article_to_json(article: ParsedArticle) -> Dict[str, Any]:
    """
    Convert ParsedArticle to JSON-serializable dictionary.

    Args:
        article: Parsed article object.

    Returns:
        Dictionary with url, title, and sections (as list of dicts).
    """
    return {
        "url": article.url,
        "title": article.title,
        "sections": [asdict(s) for s in article.sections],
    }
