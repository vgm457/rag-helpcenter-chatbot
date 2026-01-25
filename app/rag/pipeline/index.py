import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.rag.adapters.embeddings import embed_texts
from app.rag.adapters.pinecone_store import ensure_index, upsert_vectors
from app.rag.utils import read_jsonl, write_jsonl


def default_embeddings_path(chunks_path: Path) -> Path:
    """Return the default embeddings JSONL path for a given chunks JSONL file."""
    return chunks_path.with_name(chunks_path.stem + "_embeddings.jsonl")


def cmd_embed(args: argparse.Namespace) -> None:
    """Generate embeddings from chunks JSONL and write an embeddings JSONL cache."""
    chunks_path = Path(args.chunks)
    out_path = Path(args.out) if args.out else default_embeddings_path(chunks_path)

    chunks = read_jsonl(chunks_path)
    texts = [c["text"] for c in chunks]

    vectors = embed_texts(texts, batch_size=args.batch_size)

    rows: List[Dict[str, Any]] = []
    for c, v in zip(chunks, vectors):
        rows.append(
            {
                "id": c["chunk_id"],
                "values": v,
                "metadata": {
                    "url": c["url"],
                    "title": c["title"],
                    "section_heading": c["section_heading"],
                    "text": c["text"],
                },
            }
        )

    write_jsonl(out_path, rows)
    print(f"[OK] Wrote embeddings for {len(rows)} chunks to: {out_path}")


def cmd_upsert(args: argparse.Namespace) -> None:
    """Read embeddings JSONL and upsert vectors into Pinecone."""
    embeddings_path = Path(args.embeddings)
    rows = read_jsonl(embeddings_path)
    if not rows:
        raise RuntimeError("No rows found in embeddings file.")

    dim = len(rows[0]["values"])
    ensure_index(dimension=dim)

    items: List[Tuple[str, List[float], Dict[str, Any]]] = [
        (r["id"], r["values"], r.get("metadata", {})) for r in rows
    ]

    upsert_vectors(items, namespace=args.namespace, batch_size=args.batch_size)
    print(f"[OK] Upserted {len(items)} vectors from {embeddings_path} into Pinecone.")


def cmd_all(args: argparse.Namespace) -> None:
    """Embed chunks (cache embeddings) and then upsert to Pinecone."""
    chunks_path = Path(args.chunks)
    out_path = Path(args.out) if args.out else default_embeddings_path(chunks_path)

    # embed first (and cache)
    embed_ns = argparse.Namespace(chunks=str(chunks_path), out=str(out_path), batch_size=args.batch_size)
    cmd_embed(embed_ns)

    # then upsert from cache
    upsert_ns = argparse.Namespace(embeddings=str(out_path),
                                   namespace=args.namespace,
                                   batch_size=args.upsert_batch_size)
    cmd_upsert(upsert_ns)


def main() -> None:
    """CLI entrypoint for embedding/upsert utilities (embed, upsert, all)."""
    parser = argparse.ArgumentParser(description="Indexing utilities (embed / upsert / all).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_embed = sub.add_parser("embed", help="Generate embeddings cache from chunks JSONL (no Pinecone).")
    p_embed.add_argument("--chunks", required=True, help="Path to *_chunks.jsonl")
    p_embed.add_argument("--out", default=None, help="Output embeddings JSONL path (default: next to chunks file)")
    p_embed.add_argument("--batch_size", type=int, default=64)
    p_embed.set_defaults(func=cmd_embed)

    p_upsert = sub.add_parser("upsert", help="Upsert cached embeddings JSONL into Pinecone.")
    p_upsert.add_argument("--embeddings", required=True, help="Path to *_embeddings.jsonl")
    p_upsert.add_argument("--namespace", default=None)
    p_upsert.add_argument("--batch_size", type=int, default=100)
    p_upsert.set_defaults(func=cmd_upsert)

    p_all = sub.add_parser("all", help="Embed chunks and upsert to Pinecone (also caches embeddings).")
    p_all.add_argument("--chunks", required=True, help="Path to *_chunks.jsonl")
    p_all.add_argument("--out", default=None, help="Embeddings cache path (default: next to chunks file)")
    p_all.add_argument("--namespace", default=None)
    p_all.add_argument("--batch_size", type=int, default=64, help="Embedding batch size")
    p_all.add_argument("--upsert_batch_size", type=int, default=100, help="Pinecone upsert batch size")
    p_all.set_defaults(func=cmd_all)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
