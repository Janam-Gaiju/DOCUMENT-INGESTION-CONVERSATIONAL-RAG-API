"""Custom RAG pipeline (no RetrievalQAChain / LangChain).

history -> standalone query -> embed -> top-k search -> bounded context
-> prompt -> LLM -> answer + sources -> persist turn
"""

import logging
import uuid
from dataclasses import dataclass

from app.core.exceptions import ExternalServiceError
from app.schemas.chat import ChatMessage, SourceRef
from app.services.llm import LLMService
from app.services.memory import ChatMemory
from app.services.prompts import (
    NOT_FOUND_MESSAGE,
    RAG_SYSTEM,
    REWRITE_SYSTEM,
    build_rag_prompt,
    build_rewrite_prompt,
)
from app.services.retrieval import Retriever
from app.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

MAX_REWRITE_CHARS = 500


@dataclass(frozen=True)
class RagResult:
    answer: str
    sources: list[SourceRef]
    standalone_query: str


def build_context(chunks: list[RetrievedChunk], max_chars: int) -> tuple[str, list[RetrievedChunk]]:
    """Number chunks and stop before exceeding the character budget."""
    blocks: list[str] = []
    used: list[RetrievedChunk] = []
    total = 0
    for chunk in chunks:
        page = f", page {chunk.page_number}" if chunk.page_number is not None else ""
        block = f"[{len(used) + 1}] (source: {chunk.filename}{page})\n{chunk.text}"
        if used and total + len(block) > max_chars:
            break
        blocks.append(block[:max_chars])
        used.append(chunk)
        total += len(block)
    return "\n\n".join(blocks), used


class RagService:
    def __init__(
        self,
        llm: LLMService,
        retriever: Retriever,
        memory: ChatMemory,
        history_window: int,
        max_context_chars: int,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._memory = memory
        self._window = history_window
        self._max_context = max_context_chars

    def answer(self, session_id: str, message: str) -> RagResult:
        history = self._memory.get_history(session_id, self._window)
        query = self._standalone_query(message, history)

        chunks = self._retriever.search(query)
        logger.info(
            "Retrieval query=%r hits=%s",
            query,
            [(c.filename, c.chunk_index, round(c.score, 3)) for c in chunks],
        )
        if not chunks:
            return self._finish(session_id, message, NOT_FOUND_MESSAGE, [], query)

        context, used = build_context(chunks, self._max_context)
        prompt = build_rag_prompt(message, context, history)
        answer = self._llm.generate(prompt, system=RAG_SYSTEM)

        if answer.startswith(NOT_FOUND_MESSAGE):
            return self._finish(session_id, message, NOT_FOUND_MESSAGE, [], query)
        return self._finish(session_id, message, answer, used, query)

    def _standalone_query(self, message: str, history: list[ChatMessage]) -> str:
        """Resolve follow-ups ('what about its price?') using history; never fail the turn."""
        if not history:
            return message
        try:
            rewritten = (
                self._llm.generate(build_rewrite_prompt(message, history), system=REWRITE_SYSTEM)
                .strip()
                .strip('"')
            )
        except ExternalServiceError:
            logger.warning("Query rewrite failed; using the original question")
            return message
        return rewritten if 0 < len(rewritten) <= MAX_REWRITE_CHARS else message

    def _finish(
        self,
        session_id: str,
        message: str,
        answer: str,
        used: list[RetrievedChunk],
        query: str,
    ) -> RagResult:
        self._memory.append(
            session_id,
            [
                ChatMessage(role="user", content=message),
                ChatMessage(role="assistant", content=answer),
            ],
        )
        sources = [
            SourceRef(
                document_id=uuid.UUID(c.document_id),
                filename=c.filename,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                score=round(c.score, 4),
            )
            for c in used
        ]
        return RagResult(answer=answer, sources=sources, standalone_query=query)
