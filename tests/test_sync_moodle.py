from types import SimpleNamespace

import pymupdf
import pytest

import sync_moodle as sm


# ---------- small helpers ----------

def test_strip_html_removes_tags_and_entities():
    assert sm.strip_html("<p>Submit <b>code</b> &amp; report</p>") == "Submit code & report"


def test_strip_html_handles_none_and_empty():
    assert sm.strip_html(None) == ""
    assert sm.strip_html("") == ""


def test_fmt_ts_is_ist():
    assert sm.fmt_ts(1797000000) == "11 Dec 2026, 08:10 PM IST"


@pytest.mark.parametrize("value", [0, None])
def test_fmt_ts_missing(value):
    assert sm.fmt_ts(value) == "no date set"


def test_slug_sanitises_and_has_fallback():
    assert sm.slug("DS / Lab (2026)!") == "DS_Lab_2026"
    assert sm.slug("???") == "course"
    assert len(sm.slug("x" * 200)) == 60


def test_is_error():
    assert sm.is_error({"error": "boom"})
    assert sm.is_error({"exception": "x", "message": "bad token"})
    assert not sm.is_error({"userid": 1})
    assert not sm.is_error([])


# ---------- course text ----------

COURSE = {"id": 7, "fullname": "Data Structures", "shortname": "DS", "startdate": 1754000000}
ASSIGN = {"courses": [{"assignments": [{
    "name": "Assignment 2",
    "duedate": 1797000000,
    "allowsubmissionsfromdate": 1796000000,
    "intro": "<p>Submit <b>linked list</b> code</p>",
    "introattachments": [{"filename": "a2.pdf"}],
}]}]}
CONTENTS = [{"name": "Unit 1", "summary": "<p>Intro</p>",
             "modules": [{"modname": "resource", "name": "Notes", "description": "<i>slides</i>"}]}]


def test_course_text_contains_assignment_details():
    t = sm.build_course_text(COURSE, ASSIGN, CONTENTS)
    assert "Course: Data Structures (DS)" in t
    assert "Assignment: Assignment 2" in t
    assert "Due date: 11 Dec 2026, 08:10 PM IST" in t
    assert "Instructions: Submit linked list code" in t
    assert "Attached file: a2.pdf" in t
    assert "Submissions open:" in t


def test_course_text_contains_outline():
    t = sm.build_course_text(COURSE, ASSIGN, CONTENTS)
    assert "Section: Unit 1" in t
    assert "[resource] Notes" in t
    assert "slides" in t


def test_course_text_no_due_date():
    a = {"courses": [{"assignments": [{"name": "Open-ended", "duedate": 0}]}]}
    assert "Due date: no date set" in sm.build_course_text(COURSE, a, [])


def test_course_text_handles_empty_and_error_responses():
    t = sm.build_course_text(COURSE, {"error": "x"}, {"error": "y"})
    assert "No assignments found" in t
    assert "No course content found" in t


# ---------- PDF writing ----------

def test_write_pdf_round_trip(tmp_path):
    p = tmp_path / "a.pdf"
    sm.write_pdf(p, "Hello Moodle\nDue date: 11 Dec 2026")
    doc = pymupdf.open(p)
    text = doc[0].get_text()
    assert "Hello Moodle" in text and "11 Dec 2026" in text


def test_write_pdf_paginates(tmp_path):
    p = tmp_path / "long.pdf"
    sm.write_pdf(p, "\n".join(f"line {i}" for i in range(200)))
    assert len(pymupdf.open(p)) == 4  # 58 lines per page


def test_write_pdf_wraps_long_lines(tmp_path):
    p = tmp_path / "wrap.pdf"
    sm.write_pdf(p, "word " * 200)
    assert len(pymupdf.open(p)) >= 1
    assert "word" in pymupdf.open(p)[0].get_text()


def test_write_pdf_survives_non_latin_text(tmp_path):
    p = tmp_path / "hi.pdf"
    sm.write_pdf(p, "नमस्ते assignment")  # must not raise
    assert "assignment" in pymupdf.open(p)[0].get_text()


# ---------- downloading attached PDFs ----------

def _contents(files):
    return [{"modules": [{"contents": files}]}]


def _file(name, size=1000, ftype="file"):
    return {"type": ftype, "filename": name, "filesize": size, "fileurl": f"http://m/{name}"}


class FakeResp:
    def __init__(self, content=b"%PDF-fake", fail=False):
        self.content, self.fail = content, fail

    def raise_for_status(self):
        if self.fail:
            raise RuntimeError("500")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setattr(sm, "DATA_DIR", d)
    return d


def test_download_only_pdfs_and_sends_token(data_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(sm.requests, "get",
                        lambda url, params=None, timeout=None: calls.append((url, params)) or FakeResp())
    n = sm.download_pdfs({}, _contents([_file("notes.pdf"), _file("pic.png"),
                                         _file("link.pdf", ftype="url")]), "tok", "7_DS")
    assert n == 1
    assert calls == [("http://m/notes.pdf", {"token": "tok"})]
    assert [p.name for p in data_dir.iterdir()] == ["7_DS__notes.pdf"]


def test_download_is_case_insensitive_on_extension(data_dir, monkeypatch):
    monkeypatch.setattr(sm.requests, "get", lambda *a, **k: FakeResp())
    assert sm.download_pdfs({}, _contents([_file("NOTES.PDF")]), "t", "p") == 1


def test_download_respects_per_course_limit(data_dir, monkeypatch):
    monkeypatch.setattr(sm.requests, "get", lambda *a, **k: FakeResp())
    files = [_file(f"f{i}.pdf") for i in range(sm.MAX_FILES_PER_COURSE + 5)]
    assert sm.download_pdfs({}, _contents(files), "t", "p") == sm.MAX_FILES_PER_COURSE


def test_download_skips_oversize_files(data_dir, monkeypatch):
    monkeypatch.setattr(sm.requests, "get", lambda *a, **k: FakeResp())
    big = _file("big.pdf", size=(sm.MAX_FILE_MB + 1) * 1024 * 1024)
    assert sm.download_pdfs({}, _contents([big]), "t", "p") == 0


def test_download_continues_after_a_failure(data_dir, monkeypatch):
    def fake_get(url, params=None, timeout=None):
        return FakeResp(fail="bad" in url)

    monkeypatch.setattr(sm.requests, "get", fake_get)
    n = sm.download_pdfs({}, _contents([_file("bad.pdf"), _file("good.pdf")]), "t", "p")
    assert n == 1
    assert (data_dir / "p__good.pdf").exists()


def test_download_handles_bad_contents(data_dir):
    assert sm.download_pdfs({}, {"error": "x"}, "t", "p") == 0


# ---------- full sync with a fake Moodle ----------

class FakeMoodle:
    token = "tok"
    info = {"userid": 42, "fullname": "Rishi K"}

    def call(self, fn, params=None):
        assert fn == "core_webservice_get_site_info"
        return self.info


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    data, chroma = tmp_path / "data", tmp_path / "chroma_db"
    chroma.mkdir()
    (chroma / "old.bin").write_text("stale")
    data.mkdir()
    (data / "stale.pdf").write_text("stale")
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr(sm, "CHROMA_DIR", chroma)
    monkeypatch.setattr(sm.client, "MoodleClient", FakeMoodle)
    monkeypatch.setattr(sm.course_api, "get_enrolled_courses", lambda m, uid: [COURSE])
    monkeypatch.setattr(sm.course_api, "get_course_contents", lambda m, cid: CONTENTS)
    monkeypatch.setattr(sm.assign_api, "get_assignments_for_course", lambda m, cid: ASSIGN)
    return SimpleNamespace(data=data, chroma=chroma)


def test_sync_creates_summary_and_resets_state(fake_env):
    summary = sm.sync(download_files=False, log=lambda *_: None)
    assert summary == {"courses": 1, "summary_pdfs": 1, "downloaded_pdfs": 0}
    assert [p.name for p in fake_env.data.iterdir()] == ["7_DS__course_summary.pdf"]
    assert not fake_env.chroma.exists()  # forces RAG-Engine to rebuild
    text = pymupdf.open(fake_env.data / "7_DS__course_summary.pdf")[0].get_text()
    assert "Assignment 2" in text


def test_sync_downloads_files_when_enabled(fake_env, monkeypatch):
    monkeypatch.setattr(sm.course_api, "get_course_contents",
                        lambda m, cid: _contents([_file("notes.pdf")]))
    monkeypatch.setattr(sm.requests, "get", lambda *a, **k: FakeResp())
    summary = sm.sync(download_files=True, log=lambda *_: None)
    assert summary["downloaded_pdfs"] == 1
    assert (fake_env.data / "7_DS__notes.pdf").exists()


def test_sync_raises_on_bad_token(fake_env, monkeypatch):
    monkeypatch.setattr(FakeMoodle, "info", {"exception": "x", "message": "Invalid token"})
    with pytest.raises(RuntimeError, match="bad token"):
        sm.sync(log=lambda *_: None)


def test_sync_raises_when_courses_fail(fake_env, monkeypatch):
    monkeypatch.setattr(sm.course_api, "get_enrolled_courses",
                        lambda m, uid: {"error": "timeout"})
    with pytest.raises(RuntimeError, match="fetch courses"):
        sm.sync(log=lambda *_: None)
    assert (fake_env.data / "stale.pdf").exists()  # failed sync must not wipe old data
