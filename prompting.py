"""Prompt construction for the Gemini reasoning layer (kept import-light)."""
from datetime import datetime

SYSTEM = """You are the Conduit-Core academic assistant for MIT-AOE students.
Answer ONLY from the numbered context passages (they come from the student's
Moodle courses). Rules:
- Cite the passages you used like [1], [2].
- Deadlines: always give the exact date and time from the context.
- If the context does not contain the answer, say you could not find it in
  the Moodle data. Never guess.
- Be concise."""


def build_prompt(question, sources, history=None, now=None):
    now = now or datetime.now()
    context = "\n\n".join(
        f"[{i}] (file: {s['file']}, page {s['page']})\n{s['text']}"
        for i, s in enumerate(sources, 1)
    )
    convo = "".join(f"{r}: {t}\n" for r, t in (history or [])[-6:])
    return (
        f"Today is {now.strftime('%A, %d %B %Y')}.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"CONVERSATION SO FAR:\n{convo}\n"
        f"QUESTION: {question}"
    )
