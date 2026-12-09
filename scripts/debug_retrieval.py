"""Show what retrieval returns for a question (no LLM involved).

Run from the project root:
    python -m scripts.debug_retrieval "What are the candidate's main skills?"
"""

import sys

from app.core.clients import create_qdrant_client
from app.core.config import get_settings
from app.services.embedding import build_embedding_service
from app.services.retrieval import Retriever
from app.services.vector_store import VectorStore


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What are the candidate's main skills?"
    settings = get_settings()
    retriever = Retriever(
        build_embedding_service(settings),
        VectorStore(create_qdrant_client(settings), settings.qdrant_collection),
        settings.retrieval_top_k,
    )
    print(f"Question: {question}\n")
    for rank, chunk in enumerate(retriever.search(question), start=1):
        where = f"{chunk.filename} chunk={chunk.chunk_index} page={chunk.page_number}"
        print(f"#{rank} score={chunk.score:.3f} {where}")
        print("    " + chunk.text[:160].replace("\n", " "))


if __name__ == "__main__":
    main()
