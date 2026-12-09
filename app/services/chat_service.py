"""Chat orchestrator: booking workflow first, otherwise document RAG."""

from dataclasses import dataclass
from typing import Literal

from app.schemas.booking import BookingStatus
from app.schemas.chat import ChatMessage, SourceRef
from app.services.booking_service import BookingService
from app.services.memory import ChatMemory
from app.services.rag_service import RagService

BOOKING_REMINDER = "\n\n(Your interview booking is still in progress.)"


@dataclass(frozen=True)
class ChatResult:
    answer: str
    intent: Literal["rag", "booking"]
    sources: list[SourceRef]
    booking: BookingStatus | None


class ChatService:
    def __init__(self, rag: RagService, booking: BookingService, memory: ChatMemory) -> None:
        self._rag = rag
        self._booking = booking
        self._memory = memory

    def handle(self, session_id: str, message: str) -> ChatResult:
        turn = self._booking.handle(session_id, message)
        if turn is not None:
            self._memory.append(
                session_id,
                [
                    ChatMessage(role="user", content=message),
                    ChatMessage(role="assistant", content=turn.reply),
                ],
            )
            return ChatResult(turn.reply, "booking", [], turn.status)

        result = self._rag.answer(session_id, message)
        answer = result.answer
        if self._booking.has_active_draft(session_id):
            answer += BOOKING_REMINDER
        return ChatResult(answer, "rag", result.sources, None)
