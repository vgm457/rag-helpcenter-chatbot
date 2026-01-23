from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List

from app.core.config import settings
from app.rag.chunking import chunk_sections
from app.rag.fetch import fetch_html
from app.rag.parse import article_to_json, parse_help_center_article


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(urls: List[str]) -> None:
    for url in urls:
        fr = fetch_html(url, settings.data_raw_dir)

        article = parse_help_center_article(fr.html_path, url=fr.normalized_url)
        parsed_path = settings.data_processed_dir / f"{article.title.lower().replace(' ', '_')}.json"
        write_json(parsed_path, article_to_json(article))

        chunks = chunk_sections(
            url=article.url,
            title=article.title,
            sections=article_to_json(article)["sections"]
        )
        chunks_path = settings.data_processed_dir / f"{article.title.lower().replace(' ', '_')}_chunks.jsonl"
        write_jsonl(chunks_path, [asdict(c) for c in chunks])

        print(f"[OK] {article.title}")
        print(f"  raw_html:   {fr.html_path}")
        print(f"  parsed:     {parsed_path}")
        print(f"  chunks:     {chunks_path} ({len(chunks)} chunks)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--urls", nargs="+", required=True)
    args = parser.parse_args()
    main(args.urls)
