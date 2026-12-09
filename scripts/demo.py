"""End-to-end demo against a running server.

python scripts/demo.py            # default http://127.0.0.1:8000
python scripts/demo.py http://host:8000
"""

import sys
import uuid
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_policy.txt"


def show(title: str, payload: object) -> None:
    print(f"\n=== {title} ===\n{payload}")


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=60) as c:
        show("Readiness", c.get("/health/ready").json())

        for strategy in ("fixed", "recursive"):
            with SAMPLE.open("rb") as f:
                r = c.post(
                    "/api/v1/documents/upload",
                    files={"file": (f"policy_{strategy}.txt", f, "text/plain")},
                    data={
                        "chunking_strategy": strategy,
                        "chunk_size": "200",
                        "chunk_overlap": "40",
                    },
                )
            body = r.json()
            show(
                f"Upload ({strategy})",
                f"status={body.get('status')} chunks={body.get('chunk_count')}\n"
                + "\n".join(repr(p["text"]) for p in body.get("chunk_preview", [])),
            )

        session = f"demo-{uuid.uuid4().hex[:8]}"
        for msg in ("How long do refunds take?", "And what about shipping?"):
            r = c.post("/api/v1/chat", json={"session_id": session, "message": msg}).json()
            show(f"Chat: {msg}", f"{r['answer']}\nsources={[s['filename'] for s in r['sources']]}")
        show("Redis history", c.get(f"/api/v1/chat/history/{session}").json())

        booking = f"book-{uuid.uuid4().hex[:8]}"
        email = f"demo-{uuid.uuid4().hex[:6]}@example.com"
        for msg in (
            "I want to book an interview",
            f"My name is Demo User and my email is {email}",
            "on 2030-01-15 at 2pm",
            "yes",
        ):
            r = c.post("/api/v1/chat", json={"session_id": booking, "message": msg}).json()
            show(
                f"Booking: {msg}",
                f"{r['answer']}\nstate={r['booking']['state'] if r['booking'] else None}",
            )


if __name__ == "__main__":
    main()
