"""Run the pipeline stage by stage, check content quality, write ONE report file.

    uv run python -m quality.run_quality            # offline dry run (mock Moodle, no Gemini)
    uv run python -m quality.run_quality --live     # real Moodle + RAG-Engine + Gemini
Output: quality/reports/quality_run_<mode>_<timestamp>.md (+ .json)
"""
import argparse
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "libs" / "Moodle-py" / "src"))

from dotenv import load_dotenv  # noqa: E402

from quality import checks, golden, offline, report  # noqa: E402

load_dotenv(ROOT / ".env")


def guarded(key, title, fn):
    try:
        return fn()
    except Exception as exc:  # a broken stage must not kill the whole report
        print(f"  ! stage {key} crashed: {exc}", file=sys.stderr)
        return checks.crashed_stage(key, title, exc)


def prompt_cases(goldens, retrieved, build_prompt):
    cases = []
    history = [("Student" if i % 2 == 0 else "Assistant", f"history-msg-{i}") for i in range(8)]
    for n, g in enumerate(goldens[:3]):
        h = history if n == 2 else None
        srcs = retrieved.get(g["id"], [])
        cases.append({"question": g["question"], "sources": srcs, "history": h,
                      "prompt": build_prompt(g["question"], srcs, h)})
    return cases


def run_pipeline(*, live, data_dir, chunks_fn, retrieve_fn, raw, goldens, answer_fn, log, fmt_ts, sm):
    """Stages 1-7 given already-prepared pieces. Returns the list of Stage objects."""
    from prompting import SYSTEM, build_prompt

    stages = []
    stages.append(guarded("1", "Moodle fetch (Moodle-py)", lambda: checks.check_moodle(raw, time.time())))
    texts = {c["id"]: sm.build_course_text(c, raw["assignments"][c["id"]], raw["contents"][c["id"]])
             for c in raw["courses"]}
    stages.append(guarded("2", "Course summary text (before PDF)",
                          lambda: checks.check_summary_texts(raw, texts, fmt_ts)))
    stages.append(guarded("3", "PDF files in data/",
                          lambda: checks.check_pdfs(data_dir, [c["id"] for c in raw["courses"]])))
    pdf_names = [p.name for p in sorted(Path(data_dir).glob("*.pdf"))]
    log("  indexing / reading chunks...")
    stages.append(guarded("4", "Chunks in the vector index",
                          lambda: checks.check_chunks(chunks_fn(), pdf_names, raw, fmt_ts)))
    log("  retrieval...")
    res = guarded("5", "Retrieval (RAG-Engine top-K)", lambda: checks.check_retrieval(goldens, retrieve_fn, 5))
    if isinstance(res, tuple):
        st5, retrieved = res
    else:
        st5, retrieved = res, {}
    stages.append(st5)
    stages.append(guarded("6", "Prompt sent to Gemini",
                          lambda: checks.check_prompts(prompt_cases(goldens, retrieved, build_prompt), SYSTEM)))
    if answer_fn is None:
        stages.append(checks.skipped_stage("7", "Gemini answers",
                                           "offline dry run has no Gemini access; run with --live"))
    else:
        log("  asking Gemini...")

        def stage7():
            recs = []
            for g in goldens:
                t0 = time.time()
                try:
                    ans, srcs = answer_fn(g["question"])
                    recs.append({"golden": g, "answer": ans, "sources": srcs, "latency": time.time() - t0})
                except Exception as exc:
                    recs.append({"golden": g, "answer": "", "sources": [], "error": f"{type(exc).__name__}: {exc}"})
            return checks.check_answers(recs)

        stages.append(guarded("7", "Gemini answers", stage7))
    return stages


def run_offline(workdir, log=print):
    os.environ.setdefault("MOODLE_URL", "http://moodle.test/webservice/rest/server.php")
    os.environ.setdefault("MOODLE_TOKEN", "offline-token")
    import sync_moodle as sm

    data, chroma = Path(workdir) / "data", Path(workdir) / "chroma_db"
    raw = offline.fixture_raw()
    with mock.patch.object(sm, "DATA_DIR", data), mock.patch.object(sm, "CHROMA_DIR", chroma), \
            mock.patch.object(sm.requests, "get", offline.fake_get):
        log("Writing data/ with the real sync_moodle code (HTTP faked)...")
        sm.write_data(raw, "offline-token", True, log=lambda *_: None)
        index = {}

        def chunks():
            index["i"] = offline.OfflineIndex(offline.chunk_pdfs(data))
            return index["i"].chunks

        goldens = golden.generate(raw, sm.fmt_ts, extra=offline.FIXTURE_GOLDEN)
        stages = run_pipeline(live=False, data_dir=data, chunks_fn=chunks,
                              retrieve_fn=lambda q: index["i"].retrieve(q), raw=raw, goldens=goldens,
                              answer_fn=None, log=log, fmt_ts=sm.fmt_ts, sm=sm)
    meta_notes = ["OFFLINE DRY RUN: Moodle data is a built-in mock (3 courses, 5 assignments, 2 lecture PDFs).",
                  "Stages 1-3 and the PDF download/writing code are the real code. Stage 4-5 use a word-window "
                  "chunker and a TF-IDF retriever as a STAND-IN for RAG-Engine/bge-small, so their numbers say "
                  "nothing about the real embedding model.",
                  "Stage 7 (Gemini) was not run."]
    return stages, goldens, meta_notes


def run_live(args, log=print):
    import core
    import sync_moodle as sm

    moodle = sm.client.MoodleClient()
    log("Fetching from Moodle...")
    raw = sm.fetch_raw(moodle, log)
    log("Writing data/ ...")
    sm.write_data(raw, moodle.token, not args.no_files, log)
    core.reset_index()
    t0 = time.time()
    core.get_pipeline()  # builds the index (first run downloads the embedding model)
    log(f"  index ready in {time.time() - t0:.0f}s")

    def chunks():
        import chromadb
        from rag_engine.core.config import CHROMA_DIR, COLLECTION_NAME
        col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION_NAME)
        got = col.get(include=["documents", "metadatas"])
        return [{"text": d, "file": (m or {}).get("file_name"), "page": (m or {}).get("page_number")}
                for d, m in zip(got["documents"], got["metadatas"])]

    extra = golden.load_custom(args.golden) if args.golden else []
    goldens = golden.generate(raw, sm.fmt_ts, args.max_questions, extra)

    def answer(q):
        time.sleep(args.delay)  # stay inside free-tier rate limits
        return core.ask(q)

    stages = run_pipeline(live=True, data_dir=sm.DATA_DIR, chunks_fn=chunks, retrieve_fn=core.retrieve,
                          raw=raw, goldens=goldens, answer_fn=None if args.no_answers else answer,
                          log=log, fmt_ts=sm.fmt_ts, sm=sm)
    notes = ["LIVE RUN: real Moodle data, real RAG-Engine embeddings, real Gemini "
             f"({core.MODEL}). Golden questions were auto-generated from the fetched assignments "
             "('when is X due') plus two unanswerable questions"
             + (f" plus {len(extra)} custom questions." if extra else ".")]
    if args.no_answers:
        notes.append("Gemini answers were disabled with --no-answers.")
    return stages, goldens, notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use real Moodle, embeddings and Gemini")
    ap.add_argument("--out", default=str(ROOT / "quality" / "reports"))
    ap.add_argument("--max-questions", type=int, default=12)
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between Gemini calls")
    ap.add_argument("--golden", help="JSON file with extra custom questions")
    ap.add_argument("--no-files", action="store_true", help="live: skip downloading course PDFs")
    ap.add_argument("--no-answers", action="store_true", help="live: skip the Gemini stage")
    args = ap.parse_args(argv)

    start = time.time()
    log = lambda *a: print(*a, file=sys.stderr)
    log(f"Quality run ({'LIVE' if args.live else 'OFFLINE'}) ...")
    if args.live:
        stages, goldens, notes = run_live(args, log)
    else:
        tmp = tempfile.mkdtemp(prefix="conduit_quality_")
        try:
            stages, goldens, notes = run_offline(tmp, log)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    meta = {"mode": "LIVE" if args.live else "OFFLINE DRY RUN",
            "started": datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S"),
            "duration_s": round(time.time() - start, 1),
            "golden_questions": f"{len(goldens)} ({sum(g['kind'] == 'answerable' for g in goldens)} answerable, "
                                f"{sum(g['kind'] != 'answerable' for g in goldens)} unanswerable)",
            "python": platform.python_version(), "notes": notes}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"quality_run_{'live' if args.live else 'offline'}_{datetime.now():%Y%m%d_%H%M%S}"
    (out / f"{stem}.md").write_text(report.render(meta, stages), encoding="utf-8")
    (out / f"{stem}.json").write_text(report.to_json(meta, stages), encoding="utf-8")
    log(f"Wrote {out / (stem + '.md')}")
    for s in stages:
        log(f"  stage {s.key}: {report.stage_status(s)}  failed={[c.id for c in s.failed]}")
    return out / f"{stem}.md", stages


if __name__ == "__main__":
    main()
