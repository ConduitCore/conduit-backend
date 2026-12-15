"""Render the run into ONE markdown file: LLM prompt first, evidence after."""
import json
from dataclasses import asdict

LLM_PROMPT = """\
# TASK FOR THE LLM (read this first)

You are a careful reviewer of retrieval-augmented-generation (RAG) systems. Below is
the raw output of an automated quality run on a student project called "Conduit-Core
demo". The pipeline is:

  Moodle API (Moodle-py) -> course summary text -> PDFs in data/ -> chunks in ChromaDB
  (RAG-Engine, bge-small embeddings) -> top-5 retrieval -> prompt -> Gemini answer

Every stage has numbered checks (e.g. 4.8). "major" checks are essential, "minor"
ones are nice-to-have. The run header says whether this was a LIVE run (real Moodle,
real embeddings, real Gemini) or an OFFLINE dry run (mock Moodle data, a TF-IDF
stand-in for the embedding retriever, and NO Gemini answers).

Write a QUALITY REPORT for the student team (second-year engineering students, who
will show this as a demo to their guide). Use exactly these sections:

1. **Verdict** - 2-3 sentences: is the pipeline demo-ready, ready with caveats, or not
   ready? Say why.
2. **Scorecard** - a table with one row per stage: stage, major checks passed/total,
   grade A-F (A = all major pass; B = one minor miss; C = one major miss; D = several
   major misses; F = stage broken or crashed), one-line reason. Stages that were
   skipped get "not assessed".
3. **Findings per stage** - for every failed check (and any metric that looks weak
   even if it passed), explain: what the evidence says (quote the check ID and the
   numbers), the most likely root cause, and whether it is a data problem, a
   configuration problem or a code problem.
4. **Answer faithfulness review** - only if Stage 7 exists: read the Q&A transcripts
   yourself. Flag any answer that states something not supported by the listed
   sources, missed an obvious fact, or answered an unanswerable question.
5. **Top 5 fixes** - ranked by impact vs effort. Each fix must be concrete and fit
   this stack (examples of the kind of fix: chunk size/overlap, adding BM25 hybrid
   search, adding a reranker, OCR for scanned PDFs, prompt wording, score threshold
   for abstaining, richer Moodle data). Say which check ID each fix should turn green.
6. **Demo-day advice** - 3 safe questions to show off, 2 risky questions to avoid, and
   what to say if asked "how do you know it is accurate?".
7. **Limits of this run** - what this run could NOT assess (for example: offline mode,
   small golden set, no human grading, only "when is X due" questions auto-generated).

Rules:
- Use ONLY evidence in this file. Do not invent numbers, file names or results.
- If a stage is skipped or the run is OFFLINE, say so plainly and do not treat the
  stand-in retriever's numbers as proof about the real embedding model.
- Be specific and honest; do not soften failures. Plain language, no more than ~900
  words, no filler.

---

# RUN OUTPUT (evidence)
"""


def _cell(x):
    return str(x).replace("|", "\\|").replace("\n", " ")


def md_table(rows, cols):
    if not rows:
        return "_no rows_\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(_cell(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def stage_status(st):
    if st.skipped:
        return "SKIPPED"
    major = [c for c in st.checks if c.severity == "major"]
    ok = sum(c.passed for c in major)
    return f"{ok}/{len(major)} major"


def render(meta, stages):
    L = [LLM_PROMPT]
    L.append("## Run header\n")
    for k, v in meta.items():
        if k != "notes":
            L.append(f"- **{k}**: {v}")
    for n in meta.get("notes", []):
        L.append(f"- NOTE: {n}")
    L.append("\n## Overview\n")
    rows = []
    for s in stages:
        failed = ", ".join(c.id for c in s.failed) or "-"
        rows.append({"stage": f"{s.key}. {s.title}", "result": stage_status(s),
                     "minor/major failures": failed, "skipped because": s.skipped})
    L.append(md_table(rows, ["stage", "result", "minor/major failures", "skipped because"]))

    for s in stages:
        L.append(f"\n## Stage {s.key}: {s.title}\n")
        if s.skipped:
            L.append(f"_Skipped: {s.skipped}_\n")
            continue
        L.append(f"Result: **{stage_status(s)}** passed\n")
        L.append(md_table([{"id": c.id, "status": "PASS" if c.passed else "FAIL", "severity": c.severity,
                            "check": c.name, "detail": c.detail} for c in s.checks],
                          ["id", "status", "severity", "check", "detail"]))
        if s.metrics:
            L.append("Metrics:\n```json\n" + json.dumps(s.metrics, indent=2, default=str) + "\n```\n")
        if s.rows and s.key == "3":
            L.append(md_table(s.rows, ["file", "pages", "chars", "text_page_ratio", "garbled_ratio"]))
        if s.rows and s.key == "5":
            L.append(md_table(s.rows, ["id", "kind", "question", "rank", "top_score", "top_file"]))
        for sample in s.samples:
            L.append("Sample:\n```text\n" + sample + "\n```\n")
        if s.rows and s.key == "7":
            L.append("### Q&A transcripts (judge faithfulness from these)\n")
            for r in s.rows:
                L.append(f"**{r['id']}** ({r['kind']}): {r['question']}\n\n> {r['answer']}\n\n"
                         f"cited: {r['cited']} | retrieved: {', '.join(r['sources'])}\n")
    return "\n".join(L)


def to_json(meta, stages):
    return json.dumps({"meta": meta, "stages": [s.to_dict() for s in stages]}, indent=2, default=str)
