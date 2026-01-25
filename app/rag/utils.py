import json
import re
from pathlib import Path
from typing import Any, Dict, List


def write_json(path: Path, obj) -> None:
    """
    Write an object to disk as pretty-printed JSON.

    Creates parent directories if they do not exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write a list of dictionaries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries. Ignores empty lines."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_citations(text: str) -> str:
    """
    Normalize adjacent citation markers in generated text.
    Converts patterns like "[1][2]" into "[1,2]".
    """
    return re.sub(r"\]\s*\[", ",", text)
