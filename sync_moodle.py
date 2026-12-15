"""Pull data from Moodle (via Moodle-py) and write it into data/ as PDFs,
which is the only input format RAG-Engine understands.

Per course we create:
  * one summary PDF  (course info + assignments + due dates + content outline)
  * every PDF file attached to the course (lecture notes, handouts...)
"""
import html
import re
import shutil
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pymupdf
import requests
from dotenv import load_dotenv

load_dotenv()  # must run before moodlepy is imported (it reads env at import)

from moodlepy import client  # noqa: E402
from moodlepy.api import assignments as assign_api  # noqa: E402
from moodlepy.api import courses as course_api  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
IST = timezone(timedelta(hours=5, minutes=30))
MAX_FILES_PER_COURSE = 10
MAX_FILE_MB = 25


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fmt_ts(ts) -> str:
    if not ts:
        return "no date set"
    return datetime.fromtimestamp(int(ts), tz=IST).strftime("%d %b %Y, %I:%M %p IST")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:60] or "course"


def is_error(resp) -> bool:
    return isinstance(resp, dict) and ("error" in resp or "exception" in resp)


def build_course_text(course: dict, assignments: dict, contents: list) -> str:
    out = [
        f"Course: {course.get('fullname', '')} ({course.get('shortname', '')})",
        f"Course ID: {course.get('id')}",
        f"Course start date: {fmt_ts(course.get('startdate'))}",
        f"Course end date: {fmt_ts(course.get('enddate'))}",
        "",
        "ASSIGNMENTS",
        "-----------",
    ]
    items = []
    if isinstance(assignments, dict):
        for c in assignments.get("courses", []):
            items.extend(c.get("assignments", []))
    if not items:
        out.append("No assignments found for this course.")
    for a in items:
        out.append(f"Assignment: {a.get('name')}")
        out.append(f"  Due date: {fmt_ts(a.get('duedate'))}")
        if a.get("allowsubmissionsfromdate"):
            out.append(f"  Submissions open: {fmt_ts(a.get('allowsubmissionsfromdate'))}")
        intro = strip_html(a.get("intro", ""))
        if intro:
            out.append(f"  Instructions: {intro}")
        for f in a.get("introattachments", []) or []:
            out.append(f"  Attached file: {f.get('filename')}")
        out.append("")

    out += ["COURSE CONTENT OUTLINE", "----------------------"]
    if not isinstance(contents, list) or not contents:
        out.append("No course content found.")
    else:
        for sec in contents:
            out.append(f"Section: {sec.get('name', '')}")
            summary = strip_html(sec.get("summary", ""))
            if summary:
                out.append(f"  {summary}")
            for m in sec.get("modules", []) or []:
                out.append(f"  - [{m.get('modname')}] {m.get('name')}")
                desc = strip_html(m.get("description", ""))
                if desc:
                    out.append(f"      {desc}")
            out.append("")
    return "\n".join(out)


def write_pdf(path: Path, text: str) -> None:
    lines = []
    for para in text.splitlines():
        lines.extend(textwrap.wrap(para, 95, subsequent_indent="    ") or [""])
    doc = pymupdf.open()
    per_page = 58
    for i in range(0, max(len(lines), 1), per_page):
        page = doc.new_page()
        y = 50
        for ln in lines[i : i + per_page]:
            ln = ln.encode("latin-1", "replace").decode("latin-1")
            page.insert_text((50, y), ln, fontsize=10)
            y += 12.5
    doc.save(str(path))
    doc.close()


def download_pdfs(course: dict, contents: list, token: str, prefix: str) -> int:
    count = 0
    if not isinstance(contents, list):
        return 0
    for sec in contents:
        for m in sec.get("modules", []) or []:
            for f in m.get("contents", []) or []:
                name = f.get("filename", "")
                if f.get("type") != "file" or not name.lower().endswith(".pdf"):
                    continue
                if count >= MAX_FILES_PER_COURSE:
                    return count
                if (f.get("filesize") or 0) > MAX_FILE_MB * 1024 * 1024:
                    continue
                try:
                    r = requests.get(f["fileurl"], params={"token": token}, timeout=60)
                    r.raise_for_status()
                    (DATA_DIR / f"{prefix}__{slug(name)}").write_bytes(r.content)
                    count += 1
                except Exception as exc:  # keep going, one bad file shouldn't stop the demo
                    print(f"  ! skipped {name}: {exc}")
    return count


def fetch_raw(moodle, log=print) -> dict:
    """Call Moodle and return everything we need, without touching the disk."""
    info = moodle.call("core_webservice_get_site_info")
    if is_error(info) or "userid" not in info:
        raise RuntimeError(f"Could not reach Moodle / bad token: {info}")
    log(f"Logged in as {info.get('fullname')} (user id {info['userid']})")

    courses = course_api.get_enrolled_courses(moodle, info["userid"])
    if is_error(courses) or not isinstance(courses, list):
        raise RuntimeError(f"Could not fetch courses: {courses}")
    log(f"Found {len(courses)} enrolled courses")

    assignments, contents = {}, {}
    for c in courses:
        log(f"- {c.get('fullname')}")
        assignments[c["id"]] = assign_api.get_assignments_for_course(moodle, c["id"])
        contents[c["id"]] = course_api.get_course_contents(moodle, c["id"])
    return {"info": info, "courses": courses, "assignments": assignments, "contents": contents}


def write_data(raw: dict, token: str, download_files: bool = True, log=print) -> dict:
    """Write PDFs into data/ and reset the index (only after Moodle succeeded)."""
    shutil.rmtree(DATA_DIR, ignore_errors=True)
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)
    DATA_DIR.mkdir(parents=True)

    summary = {"courses": 0, "summary_pdfs": 0, "downloaded_pdfs": 0}
    for c in raw["courses"]:
        cid = c["id"]
        prefix = f"{cid}_{slug(c.get('shortname', ''))}"
        contents = raw["contents"][cid]
        write_pdf(DATA_DIR / f"{prefix}__course_summary.pdf",
                  build_course_text(c, raw["assignments"][cid], contents))
        summary["courses"] += 1
        summary["summary_pdfs"] += 1
        if download_files:
            summary["downloaded_pdfs"] += download_pdfs(c, contents, token, prefix)
    return summary


def sync(download_files: bool = True, log=print) -> dict:
    moodle = client.MoodleClient()
    raw = fetch_raw(moodle, log)  # fetch everything first: a failure never wipes old data
    summary = write_data(raw, moodle.token, download_files, log)
    log(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    import sys

    sync(download_files="--no-files" not in sys.argv)
