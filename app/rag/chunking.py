from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class Chunk:
    """
    A retrievable text unit produced from a parsed Help Center article.

    Attributes:
        chunk_id: Stable identifier for the chunk (deterministic across runs).
        url: Canonical URL of the source article.
        title: Article title.
        section_heading: Section heading (e.g. H2/H3 title) that the chunk belongs to.
        text: Chunk text content.
    """

    chunk_id: str
    url: str
    title: str
    section_heading: str
    text: str


def _stable_id(url: str, section_heading: str, idx: int) -> str:
    """
    Create a short stable chunk id based on (url, section heading, chunk index).

    This ensures that re-running chunking with the same inputs produces the same ids,
    which is important for consistent upserts into a vector DB later.
    """
    raw = f"{url}::{section_heading}::{idx}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _split_into_blocks(text: str) -> List[str]:
    """
    Split a section into paragraph-like blocks.

    We split by blank lines, which tends to preserve:
    - paragraphs
    - bullet lists (often separated by blank lines)
    - numbered steps (also usually separated by blank lines)

    This helps avoid splitting in the middle of sentences/words.
    """
    return [b.strip() for b in text.split("\n\n") if b.strip()]


def _merge_small_tail(chunks: List[str], min_chars: int) -> List[str]:
    """
    Merge a very small last chunk into the previous chunk.
    This prevents "tiny tail" chunks that are often low-value and can confuse retrieval.

    Args:
        chunks: List of chunk texts.
        min_chars: Minimum acceptable size for the last chunk.

    Returns:
        Potentially modified list where the last chunk was merged if too small.
    """
    if len(chunks) >= 2 and len(chunks[-1]) < min_chars:
        chunks[-2] = (chunks[-2] + "\n\n" + chunks[-1]).strip()
        chunks.pop()
    return chunks


def _hard_split_long_block(block: str, target_chars: int) -> List[str]:
    """
    Hard-split an unusually long block into multiple pieces.

    This is a fallback; most help-center content won't trigger it.
    We try to avoid splitting words by backtracking to whitespace.

    Args:
        block: A single paragraph-like block that is longer than target_chars.
        target_chars: Target chunk size.

    Returns:
        A list of split pieces, each <= target_chars (approximately).
    """
    pieces: List[str] = []
    start = 0

    while start < len(block):
        end = min(len(block), start + target_chars)

        # Avoid cutting words when possible by moving end left to a whitespace.
        if end < len(block):
            ws = block.rfind(" ", start, end)
            # Do not backtrack too aggressively; only if we find whitespace reasonably near the end.
            if ws > start + 50:
                end = ws

        piece = block[start:end].strip()
        if piece:
            pieces.append(piece)

        start = end

    return pieces


def chunk_sections(
    url: str,
    title: str,
    sections: List[Dict[str, Any]],
    target_chars: int = 1200,
    overlap_blocks: int = 1,
    min_chunk_chars: int = 300,
) -> List[Chunk]:
    """
    Chunk a parsed article into retrievable units (chunks), preserving boundaries.

    Strategy:
      1) For each section, split text into "blocks" using blank lines.
      2) Pack blocks into chunks up to `target_chars` (boundary-aware).
      3) Add overlap by carrying over the last `overlap_blocks` blocks from the previous chunk.
      4) Merge very small trailing chunks into the previous one.

    Args:
        url: Canonical article URL.
        title: Article title.
        sections: Parsed sections, each with at least {"heading": ..., "text": ...}.
        target_chars: Approximate maximum characters per chunk.
        overlap_blocks: Number of blocks to repeat at the beginning of the next chunk.
        min_chunk_chars: If the last chunk is smaller than this, merge into previous.

    Returns:
        A list of Chunk objects.
    """
    out: List[Chunk] = []

    for sec in sections:
        heading = sec.get("heading", "").strip() or "Section"
        text = (sec.get("text") or "").strip()
        if not text:
            continue

        blocks = _split_into_blocks(text)

        packed_texts: List[str] = []  # chunk texts for this section
        cur_blocks: List[str] = []
        cur_len = 0

        def flush_current() -> None:
            """Flush current collected blocks into a single chunk text."""
            nonlocal cur_blocks, cur_len
            if cur_blocks:
                packed_texts.append("\n\n".join(cur_blocks).strip())
                cur_blocks = []
                cur_len = 0

        for b in blocks:
            # Approx cost of adding this block to the current chunk.
            add_len = len(b) + (2 if cur_blocks else 0)  # +2 for "\n\n"

            # If adding would overflow and we have something already, flush current chunk first.
            if cur_blocks and (cur_len + add_len) > target_chars:
                flush_current()

                # Overlap: carry over last N blocks from the previous chunk text.
                if overlap_blocks > 0 and packed_texts:
                    prev_blocks = _split_into_blocks(packed_texts[-1])
                    carry = prev_blocks[-overlap_blocks:]
                    cur_blocks = carry.copy()
                    cur_len = len("\n\n".join(cur_blocks))

            # If a single block is huge, split it.
            if len(b) > target_chars:
                flush_current()
                for piece in _hard_split_long_block(b, target_chars):
                    packed_texts.append(piece)
                continue

            # Normal case: add the block.
            cur_blocks.append(b)
            cur_len += add_len

        flush_current()

        # Merge tiny tail chunk into previous chunk to avoid low-value fragments.
        packed_texts = _merge_small_tail(packed_texts, min_chunk_chars)

        # Convert to Chunk objects with stable ids.
        for idx, chunk_text in enumerate(packed_texts):
            chunk_id = _stable_id(url, heading, idx)
            out.append(Chunk(chunk_id, url, title, heading, chunk_text))

    return out


def _read_parsed_article(path: Path) -> Dict[str, Any]:
    """
    Read parsed article JSON produced by the parser step.

    Expected shape:
      {
        "url": "...",
        "title": "...",
        "sections": [{"heading": "...", "text": "...", ...}, ...]
      }
    """
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """
    CLI entrypoint to chunk an already-parsed article JSON into JSONL chunks.

    Example:
      python -m app.rag.chunking --parsed data/processed/create_multi-language_forms.json
    """
    parser = argparse.ArgumentParser(description="Chunk a parsed help-center article JSON into JSONL chunks.")
    parser.add_argument("--parsed", type=str, required=True, help="Path to parsed article JSON.")
    parser.add_argument("--out", type=str, default=None, help="Output JSONL path. Defaults next to parsed file.")
    parser.add_argument("--target_chars", type=int, default=1200, help="Approx max characters per chunk.")
    parser.add_argument("--overlap_blocks", type=int, default=1, help="Number of blocks to overlap between chunks.")
    parser.add_argument("--min_chunk_chars", type=int, default=300, help="Merge last chunk if smaller than this.")

    args = parser.parse_args()

    parsed_path = Path(args.parsed)
    doc = _read_parsed_article(parsed_path)

    url = doc["url"]
    title = doc["title"]
    sections = doc["sections"]

    chunks = chunk_sections(
        url=url,
        title=title,
        sections=sections,
        target_chars=args.target_chars,
        overlap_blocks=args.overlap_blocks,
        min_chunk_chars=args.min_chunk_chars,
    )

    out_path = Path(args.out) if args.out else parsed_path.with_name(parsed_path.stem + "_chunks.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    print(f"[OK] Wrote {len(chunks)} chunks to: {out_path}")


if __name__ == "__main__":
    main()
