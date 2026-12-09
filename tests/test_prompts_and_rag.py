import uuid

import fakeredis

from app.schemas.chat import ChatMessage
from app.services.memory import ChatMemory
from app.services.prompts import NOT_FOUND_MESSAGE, build_rag_prompt, build_rewrite_prompt
from app.services.rag_service import RagService, build_context
from app.services.vector_store import RetrievedChunk

DOC = str(uuid.uuid4())


def chunk(i: int, text: str = "Refunds take 14 days.", page: int | None = 2) -> RetrievedChunk:
    return RetrievedChunk(DOC, "policy.pdf", i, page, text, 0.9)


class StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    def search(self, query: str) -> list[RetrievedChunk]:
        self.queries.append(query)
        return self.chunks


class ScriptedLLM:
    def __init__(
        self, answer: str = "Refunds take 14 days. [1]", rewrite: str = "refund time?"
    ) -> None:
        self.answer, self.rewrite = answer, rewrite
        self.calls: list[str] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append(prompt)
        return self.rewrite if "Follow-up question" in prompt else self.answer


def make_service(llm: ScriptedLLM, retriever: StubRetriever) -> tuple[RagService, ChatMemory]:
    memory = ChatMemory(fakeredis.FakeRedis(decode_responses=True), 60, 50)
    return RagService(llm, retriever, memory, 10, 6000), memory  # type: ignore[arg-type]


def test_prompt_marks_context_as_untrusted_data_and_includes_history() -> None:
    prompt = build_rag_prompt("Q?", "ctx", [ChatMessage(role="user", content="earlier")])
    assert "<context>\nctx\n</context>" in prompt
    assert "User: earlier" in prompt


def test_rewrite_prompt_contains_history_and_question() -> None:
    prompt = build_rewrite_prompt("and its price?", [ChatMessage(role="user", content="phones")])
    assert "phones" in prompt and "and its price?" in prompt


def test_build_context_respects_budget_and_numbers_blocks() -> None:
    chunks = [chunk(i, "x" * 100) for i in range(5)]
    context, used = build_context(chunks, max_chars=250)
    assert 1 <= len(used) < 5
    assert context.startswith("[1] (source: policy.pdf, page 2)")


def test_answer_returns_sources_and_saves_turn() -> None:
    svc, memory = make_service(ScriptedLLM(), StubRetriever([chunk(0), chunk(1)]))
    result = svc.answer("s1", "How long do refunds take?")
    assert result.answer.startswith("Refunds take")
    assert [s.chunk_index for s in result.sources] == [0, 1]
    assert [m.role for m in memory.get_history("s1")] == ["user", "assistant"]


def test_follow_up_is_rewritten_using_history() -> None:
    llm = ScriptedLLM(rewrite="How long do refunds take for phones?")
    retriever = StubRetriever([chunk(0)])
    svc, _ = make_service(llm, retriever)
    svc.answer("s1", "Tell me about refunds")
    svc.answer("s1", "how long does it take?")
    assert retriever.queries == [
        "Tell me about refunds",
        "How long do refunds take for phones?",
    ]
    assert "Tell me about refunds" in llm.calls[-1]  # history reached the final prompt


def test_not_found_has_no_sources() -> None:
    svc, _ = make_service(ScriptedLLM(answer=NOT_FOUND_MESSAGE), StubRetriever([chunk(0)]))
    result = svc.answer("s1", "capital of Mars?")
    assert result.answer == NOT_FOUND_MESSAGE and result.sources == []


def test_no_retrieved_chunks_skips_llm() -> None:
    llm = ScriptedLLM()
    svc, _ = make_service(llm, StubRetriever([]))
    result = svc.answer("s1", "anything")
    assert result.answer == NOT_FOUND_MESSAGE
    assert llm.calls == []


def test_sessions_are_isolated() -> None:
    svc, memory = make_service(ScriptedLLM(), StubRetriever([chunk(0)]))
    svc.answer("a", "hello")
    assert memory.get_history("b") == []
    assert len(memory.get_history("a")) == 2


def test_memory_caps_stored_history() -> None:
    memory = ChatMemory(fakeredis.FakeRedis(decode_responses=True), 60, 4)
    for i in range(5):
        memory.append("s", [ChatMessage(role="user", content=f"m{i}")])
    assert [m.content for m in memory.get_history("s")] == ["m1", "m2", "m3", "m4"]


def test_memory_ttl_is_set() -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    ChatMemory(redis, 120, 10).append("s", [ChatMessage(role="user", content="hi")])
    assert 0 < redis.ttl("chat:s") <= 120
