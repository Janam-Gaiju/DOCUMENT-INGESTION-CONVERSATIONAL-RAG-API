"""Conversational RAG API."""

from typing import Annotated

from fastapi import APIRouter, Path, Response, status

from app.core.dependencies import Chat, Memory
from app.schemas.chat import SESSION_ID_PATTERN, ChatRequest, ChatResponse, HistoryResponse

router = APIRouter()

SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, service: Chat) -> ChatResponse:
    """Document Q&A with session memory, plus LLM-assisted interview booking."""
    result = service.handle(body.session_id, body.message)
    return ChatResponse(
        session_id=body.session_id,
        answer=result.answer,
        intent=result.intent,
        sources=result.sources,
        booking=result.booking,
    )


@router.get("/chat/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: SessionId, memory: Memory) -> HistoryResponse:
    return HistoryResponse(session_id=session_id, messages=memory.get_history(session_id))


@router.delete("/chat/history/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(session_id: SessionId, memory: Memory) -> Response:
    memory.clear(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
