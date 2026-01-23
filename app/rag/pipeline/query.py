from __future__ import annotations

import argparse

from app.rag.adapters.embeddings import embed_texts
from app.rag.adapters.pinecone_store import query_filtered


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Pinecone with an embedded question.")
    parser.add_argument("--q", required=True, help="User question")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.40)
    args = parser.parse_args()

    q_vec = embed_texts([args.q])[0]
    matches = query_filtered(q_vec, top_k=10, final_k=args.top_k, exclude_section_headings={"Related articles"})

    if not matches:
        print("No matches.")
        return

    top1 = matches[0]["score"]
    if top1 < args.threshold:
        print(f"[LOW CONFIDENCE] top1_score={top1:.4f} < threshold={args.threshold}")
        print("I couldn't find this in the docs (based on similarity threshold).")
        return

    print("\n=== Retrieved Chunks ===")
    for i, m in enumerate(matches, 1):
        md = m["metadata"]
        print(f"\n{i}) score={m['score']:.4f} | section={md.get('section_heading')} | title={md.get('title')}")
        print(f"   url={md.get('url')}")
        snippet = (md.get("text") or "")[:250].replace("\n", " ")
        print(f"   text={snippet}...")


if __name__ == "__main__":
    main()
