"""Tests for the quality harness: good data passes, bad data is caught."""
import pymupdf
import pytest

import sync_moodle as sm
from quality import checks, golden, offline, report, run_quality

RAW = offline.fixture_raw()
FMT = sm.fmt_ts


def failed_ids(stage):
    return {c.id for c in stage.failed}


# ---------- stage 1 ----------
def test_moodle_clean_fixture_passes():
    assert not checks.check_moodle(RAW, now_ts=1797000000).failed


def test_moodle_detects_errors_and_missing_fields():
    raw = {"info": {"error": "x"}, "courses": [{"id": 1}],
           "assignments": {1: {"error": "timeout"}},
           "contents": {1: {"exception": "boom"}}}
    assert {"1.1", "1.3", "1.4", "1.5"} <= failed_ids(checks.check_moodle(raw))


def test_moodle_flags_missing_due_dates_and_names():
    raw = {"info": {"userid": 1}, "courses": [{"id": 1, "fullname": "C"}],
           "assignments": {1: {"courses": [{"assignments": [{"name": "", "duedate": 0}, {"name": "B", "duedate": 0}]}]}},
           "contents": {1: []}}
    assert {"1.6", "1.7"} <= failed_ids(checks.check_moodle(raw))


# ---------- stage 2 ----------
def texts():
    return {c["id"]: sm.build_course_text(c, RAW["assignments"][c["id"]], RAW["contents"][c["id"]])
            for c in RAW["courses"]}


def test_summary_texts_clean_fixture_passes():
    assert not checks.check_summary_texts(RAW, texts(), FMT).failed


def test_summary_texts_catch_html_missing_names_and_dates():
    t = texts()
    t[101] = "<p>short</p> &amp; None"
    ids = failed_ids(checks.check_summary_texts(RAW, t, FMT))
    assert {"2.2", "2.3", "2.4", "2.5", "2.6"} <= ids


# ---------- stage 3 ----------
def test_pdf_checks_catch_scanned_and_corrupt_files(tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(tmp_path / "101_DS__scan.pdf"))  # a page with no text = scanned image
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    st = checks.check_pdfs(tmp_path, [101])
    assert {"3.2", "3.3", "3.5"} <= failed_ids(st)


def test_pdf_checks_catch_garbled_text(tmp_path):
    sm.write_pdf(tmp_path / "101_DS__course_summary.pdf", "?????? " * 80)
    assert "3.4" in failed_ids(checks.check_pdfs(tmp_path, [101]))


def test_pdf_checks_empty_dir(tmp_path):
    assert "3.1" in failed_ids(checks.check_pdfs(tmp_path))


# ---------- stage 4 ----------
def chunk(text, file="a.pdf", page=1):
    return {"text": text, "file": file, "page": page}


def test_chunk_checks_catch_problems():
    good = "word " * 60
    chunks = [chunk(good), chunk(good), chunk(""), chunk("tiny"), chunk("x" * 5000, page=None)]
    st = checks.check_chunks(chunks, ["a.pdf", "never_indexed.pdf"], RAW, FMT)
    assert {"4.2", "4.5", "4.6", "4.7", "4.8"} <= failed_ids(st)


def test_chunk_checks_empty_index():
    assert "4.1" in failed_ids(checks.check_chunks([], [], RAW, FMT))


def test_chunk_integrity_detects_split_assignment():
    a = RAW["assignments"][101]["courses"][0]["assignments"][0]
    chunks = [chunk("only the name: " + a["name"]), chunk("only the date " + FMT(a["duedate"]))]
    assert "4.8" in failed_ids(checks.check_chunks(chunks, ["a.pdf"], {"assignments": {101: RAW["assignments"][101]}}, FMT))


# ---------- stage 5 ----------
GOLD = [{"id": "q1", "kind": "answerable", "question": "when due?", "evidence": ["alpha", "beta"], "answer_contains": []},
        {"id": "q2", "kind": "unanswerable", "question": "menu?", "evidence": [], "answer_contains": []}]


def test_retrieval_hit_rank_and_mrr():
    hits = [{"text": "nothing", "score": .1, "file": "f", "page": 1},
            {"text": "Alpha and BETA here", "score": .2, "file": "f", "page": 1}]
    st, got = checks.check_retrieval(GOLD, lambda q: hits, k=5)
    assert st.metrics["hit_at_k"] == 1.0 and st.metrics["mrr"] == 0.5
    assert st.rows[0]["rank"] == 2 and len(got["q1"]) == 2


def test_retrieval_miss_and_empty_are_flagged():
    st, _ = checks.check_retrieval(GOLD, lambda q: [], k=5)
    assert {"5.1", "5.2"} <= failed_ids(st)
    st, _ = checks.check_retrieval(GOLD, lambda q: [{"text": "irrelevant", "score": 0, "file": "f", "page": 1}], k=5)
    assert "5.2" in failed_ids(st)


def test_retrieval_flags_duplicates_in_top_k():
    dup = [{"text": "same", "score": 1, "file": "f", "page": 1}] * 2
    st, _ = checks.check_retrieval(GOLD, lambda q: dup, k=5)
    assert "5.5" in failed_ids(st)


def test_retrieval_exception_is_recorded_not_raised():
    def boom(q):
        raise RuntimeError("chroma down")

    st, _ = checks.check_retrieval(GOLD, boom, k=5)
    assert any("chroma down" in c.detail for c in st.failed)


# ---------- stage 6 ----------
def case(prompt, sources=None, question="q?", history=None):
    return {"question": question, "sources": sources or [], "history": history, "prompt": prompt}


def test_prompt_checks_pass_on_real_builder():
    from prompting import SYSTEM, build_prompt
    srcs = [{"text": "T1", "file": "a", "page": 1}, {"text": "T2", "file": "b", "page": 2}]
    hist = [("Student", f"msg-{i}") for i in range(9)]
    st = checks.check_prompts([case(build_prompt("q?", srcs, hist), srcs, "q?", hist)], SYSTEM)
    assert not st.failed


def test_prompt_checks_catch_missing_passage_date_and_oversize():
    from prompting import SYSTEM
    srcs = [{"text": "T1", "file": "a", "page": 1}]
    st = checks.check_prompts([case("QUESTION: other " + "x" * 40000, srcs)], SYSTEM)
    assert {"6.1", "6.2", "6.3", "6.4", "6.5"} <= failed_ids(st)
    assert "6.7" in failed_ids(checks.check_prompts([], "be nice"))


# ---------- stage 7 ----------
def rec(gid, kind, answer, srcs, evidence=(), contains=()):
    return {"golden": {"id": gid, "kind": kind, "question": "q", "evidence": list(evidence),
                       "answer_contains": list(contains)},
            "answer": answer, "sources": srcs, "latency": 1.0}


SRC = [{"text": "Assignment 2 is due 22 Dec 2026, 11:59 PM", "file": "f", "page": 1}]


def test_answers_good_cases_pass():
    st = checks.check_answers([
        rec("a", "answerable", "It is due 22 Dec 2026, 11:59 PM [1].", SRC, ["Assignment 2", "22 Dec 2026"], ["22 Dec 2026"]),
        rec("b", "unanswerable", "I could not find that in the Moodle data.", SRC)])
    assert not st.failed


def test_answers_catch_wrong_uncited_invented_and_unabstained():
    st = checks.check_answers([
        rec("a", "answerable", "Probably 25 December 2026.", SRC, ["Assignment 2", "22 Dec 2026"], ["22 Dec 2026"]),
        rec("b", "unanswerable", "It is Canberra [3].", SRC)])
    assert {"7.2", "7.3", "7.4", "7.5", "7.6", "7.7"} <= failed_ids(st)


def test_answers_date_normalisation_accepts_long_month_names():
    st = checks.check_answers([rec("a", "answerable", "Due 22 December 2026 [1]", SRC, ["22 Dec 2026"], ["22 Dec 2026"])])
    assert "7.7" not in failed_ids(st)


def test_answers_record_errors():
    st = checks.check_answers([{"golden": {"id": "a", "kind": "answerable", "question": "q", "evidence": [],
                                           "answer_contains": []}, "answer": "", "sources": [], "error": "429"}])
    assert "7.1" in failed_ids(st)


# ---------- golden questions ----------
def test_golden_generation_from_raw_data():
    g = golden.generate(RAW, FMT, max_questions=12, extra=offline.FIXTURE_GOLDEN)
    ans = [x for x in g if x["kind"] == "answerable"]
    assert len(ans) == 7 and len(g) == 9
    first = ans[0]
    assert first["evidence"] == ["Assignment 1: Singly Linked List", FMT(RAW["assignments"][101]["courses"][0]["assignments"][0]["duedate"])]
    assert first["answer_contains"][0] in first["evidence"]


def test_golden_respects_question_budget():
    assert len(golden.generate(RAW, FMT, max_questions=4)) == 4


def test_golden_loads_custom_file(tmp_path):
    p = tmp_path / "g.json"
    p.write_text('[{"id": "x", "kind": "answerable", "question": "q"}]')
    assert golden.load_custom(p)[0]["evidence"] == []


# ---------- end-to-end offline run + report ----------
@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    stages, goldens, notes = run_quality.run_offline(tmp_path_factory.mktemp("q"), log=lambda *_: None)
    return stages, goldens, notes


def test_offline_run_has_all_seven_stages_and_clean_major_checks(offline_run):
    stages, _, _ = offline_run
    assert [s.key for s in stages] == list("1234567")
    assert stages[6].skipped
    for s in stages[:6]:
        assert not s.major_failed, (s.key, [(c.id, c.detail) for c in s.major_failed])


def test_report_contains_prompt_stages_and_offline_warning(offline_run):
    stages, goldens, notes = offline_run
    meta = {"mode": "OFFLINE DRY RUN", "notes": notes}
    md = report.render(meta, stages)
    assert md.startswith("# TASK FOR THE LLM")
    assert "Use ONLY evidence in this file" in md
    assert "STAND-IN" in md
    for s in stages:
        assert f"## Stage {s.key}:" in md
    assert "Skipped" in md


def test_report_json_round_trips(offline_run):
    import json
    stages, _, notes = offline_run
    data = json.loads(report.to_json({"mode": "x", "notes": notes}, stages))
    assert len(data["stages"]) == 7


def test_crashing_stage_is_reported_not_raised():
    st = run_quality.guarded("4", "Chunks", lambda: (_ for _ in ()).throw(ValueError("db locked")))
    assert st.failed[0].id == "4.crash" and "db locked" in st.failed[0].detail


# ---------- live-mode code path, driven with fakes ----------
def test_live_path_end_to_end_with_fakes(tmp_path, monkeypatch):
    import sys
    import types
    from argparse import Namespace

    data = tmp_path / "data"
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr(sm, "CHROMA_DIR", tmp_path / "chroma_db")
    monkeypatch.setattr(sm.requests, "get", offline.fake_get)

    class FakeMoodle:
        token = "t"

        def call(self, fn, params=None):
            return RAW["info"]

    monkeypatch.setattr(sm.client, "MoodleClient", FakeMoodle)
    monkeypatch.setattr(sm.course_api, "get_enrolled_courses", lambda m, uid: RAW["courses"])
    monkeypatch.setattr(sm.course_api, "get_course_contents", lambda m, cid: RAW["contents"][cid])
    monkeypatch.setattr(sm.assign_api, "get_assignments_for_course", lambda m, cid: RAW["assignments"][cid])

    idx = {}

    class FakeCore(types.ModuleType):
        MODEL = "fake-gemini"

        def reset_index(self):
            idx.clear()

        def get_pipeline(self):
            idx["i"] = offline.OfflineIndex(offline.chunk_pdfs(data))

        def retrieve(self, q):
            return idx["i"].retrieve(q)

        def ask(self, q):
            srcs = self.retrieve(q)
            if "cafeteria" in q or "Australia" in q:
                return "I could not find that in the Moodle data.", srcs
            return srcs[0]["text"] + " [1]", srcs

    fake_chroma = types.ModuleType("chromadb")

    class _Col:
        def get(self, include=None):
            ch = idx["i"].chunks
            return {"documents": [c["text"] for c in ch],
                    "metadatas": [{"file_name": c["file"], "page_number": c["page"]} for c in ch]}

    fake_chroma.PersistentClient = lambda path: types.SimpleNamespace(get_collection=lambda name: _Col())
    fake_cfg = types.ModuleType("rag_engine.core.config")
    fake_cfg.CHROMA_DIR, fake_cfg.COLLECTION_NAME = tmp_path, "c"
    for name, mod in {"core": FakeCore("core"), "chromadb": fake_chroma,
                      "rag_engine.core": types.ModuleType("rag_engine.core"),
                      "rag_engine.core.config": fake_cfg}.items():
        monkeypatch.setitem(sys.modules, name, mod)

    args = Namespace(no_files=False, golden=None, max_questions=12, delay=0, no_answers=False)
    stages, goldens, notes = run_quality.run_live(args, log=lambda *_: None)

    assert [s.key for s in stages] == list("1234567")
    assert not stages[6].skipped
    for s in stages[:4] + stages[5:]:
        assert not s.major_failed, (s.key, [(c.id, c.detail) for c in s.major_failed])
    assert not stages[6].major_failed, [(c.id, c.detail) for c in stages[6].failed]
    assert "LIVE RUN" in notes[0]


def test_live_no_answers_flag_skips_stage_7(tmp_path, monkeypatch):
    stages = run_quality.run_pipeline(
        live=True, data_dir=tmp_path, chunks_fn=lambda: [], retrieve_fn=lambda q: [], raw=RAW,
        goldens=[], answer_fn=None, log=lambda *_: None, fmt_ts=FMT, sm=sm)
    assert stages[6].skipped
