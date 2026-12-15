"""Content-quality checks for every pipeline stage.

Each check_* function returns a Stage holding Check results. Nothing here
asserts: failures are recorded so the runner can write a full report.
Stages:  1 Moodle fetch -> 2 summary text -> 3 PDFs -> 4 chunks
         -> 5 retrieval -> 6 prompt -> 7 answers
"""
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

HTML_RE = re.compile(r"<[^>]+>")
ENTITY_RE = re.compile(r"&(?:amp|lt|gt|nbsp|quot|#\d+);")
JUNK_RE = re.compile(r"\b(None|nan|null|undefined)\b")
DATE_RE = re.compile(r"\b(\d{1,2}) ([A-Za-z]{3,9}) (\d{4})\b")
CITE_RE = re.compile(r"\[(\d+)\]")
ABSTAIN_PHRASES = ("could not find", "couldn't find", "can't find", "cannot find",
                   "not found", "no information", "don't have", "do not have",
                   "not mentioned", "not in the moodle", "unable to find")


@dataclass
class Check:
    id: str
    name: str
    passed: bool
    detail: str = ""
    severity: str = "major"  # major | minor


@dataclass
class Stage:
    key: str
    title: str
    checks: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    samples: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    skipped: str = ""

    def add(self, id, name, passed, detail="", severity="major"):
        self.checks.append(Check(id, name, bool(passed), str(detail), severity))

    @property
    def failed(self):
        return [c for c in self.checks if not c.passed]

    @property
    def major_failed(self):
        return [c for c in self.failed if c.severity == "major"]

    def to_dict(self):
        return asdict(self)


def skipped_stage(key, title, why):
    return Stage(key, title, skipped=why)


def crashed_stage(key, title, exc):
    st = Stage(key, title)
    st.add(f"{key}.crash", "stage ran without crashing", False, f"{type(exc).__name__}: {exc}")
    return st


def _items(resp):
    if not isinstance(resp, dict):
        return []
    return [a for c in resp.get("courses", []) for a in c.get("assignments", [])]


def _is_err(resp):
    return isinstance(resp, dict) and ("error" in resp or "exception" in resp)


def _norm_date(m):
    return (int(m.group(1)), m.group(2)[:3].lower(), int(m.group(3)))


def dates_in(text):
    return {_norm_date(m) for m in DATE_RE.finditer(text or "")}


def _short(items, n=5):
    items = list(items)
    return ", ".join(map(str, items[:n])) + (f" (+{len(items) - n} more)" if len(items) > n else "")


# ------------------------------------------------------------------ stage 1
def check_moodle(raw, now_ts=None):
    st = Stage("1", "Moodle fetch (Moodle-py)")
    info, courses = raw.get("info"), raw.get("courses")
    st.add("1.1", "site info returned a user id", isinstance(info, dict) and "userid" in info and not _is_err(info))
    st.add("1.2", "at least one enrolled course", isinstance(courses, list) and len(courses) > 0,
           f"{len(courses or [])} courses")
    bad = [c for c in courses or [] if not (isinstance(c, dict) and c.get("id") and c.get("fullname"))]
    st.add("1.3", "every course has id and fullname", not bad, f"{len(bad)} incomplete")
    errs = [cid for cid, r in {**raw.get("assignments", {})}.items() if _is_err(r)]
    errs += [cid for cid, r in raw.get("contents", {}).items() if _is_err(r)]
    st.add("1.4", "no API error responses for assignments/contents", not errs, f"courses with errors: {_short(errs)}")

    items = [a for r in raw.get("assignments", {}).values() for a in _items(r)]
    st.add("1.5", "assignments were found", len(items) > 0, f"{len(items)} assignments")
    st.add("1.6", "every assignment has a name", all(a.get("name") for a in items))
    with_due = [a for a in items if a.get("duedate")]
    ratio = len(with_due) / len(items) if items else 0
    st.add("1.7", "at least 80% of assignments have a due date", ratio >= 0.8, f"{ratio:.0%}")
    if now_ts and with_due:
        implausible = [a["name"] for a in with_due
                       if not (now_ts - 3 * 365 * 86400 < a["duedate"] < now_ts + 3 * 365 * 86400)]
        st.add("1.8", "due dates are within +-3 years of today", not implausible,
               f"implausible: {_short(implausible)}", "minor")

    files = [f for secs in raw.get("contents", {}).values() if isinstance(secs, list)
             for s in secs for m in s.get("modules", []) or [] for f in m.get("contents", []) or []
             if f.get("type") == "file"]
    st.metrics = {
        "courses": len(courses or []), "assignments": len(items),
        "assignments_with_due_date": len(with_due), "file_attachments": len(files),
        "pdf_attachments": sum(f.get("filename", "").lower().endswith(".pdf") for f in files),
    }
    return st


# ------------------------------------------------------------------ stage 2
def check_summary_texts(raw, texts, fmt_ts):
    st = Stage("2", "Course summary text (before PDF)")
    st.add("2.1", "every course produced a non-empty summary",
           all(texts.get(c["id"], "").strip() for c in raw["courses"]))
    st.add("2.2", "summary is at least 200 characters",
           all(len(texts.get(c["id"], "")) >= 200 for c in raw["courses"]),
           _short(f"{cid}:{len(t)}" for cid, t in texts.items()))
    missing_names, missing_due = [], []
    for c in raw["courses"]:
        t = texts.get(c["id"], "")
        for a in _items(raw["assignments"].get(c["id"])):
            if a.get("name") and a["name"] not in t:
                missing_names.append(a["name"])
            if a.get("duedate") and fmt_ts(a["duedate"]) not in t:
                missing_due.append(a["name"])
    st.add("2.3", "every assignment name appears in its course text", not missing_names, _short(missing_names))
    st.add("2.4", "every due date is written out in IST", not missing_due, _short(missing_due))
    alltext = "\n".join(texts.values())
    st.add("2.5", "no leftover HTML tags or entities", not (HTML_RE.search(alltext) or ENTITY_RE.search(alltext)))
    junk = sorted(set(JUNK_RE.findall(alltext)))
    st.add("2.6", "no stray None/nan/null values", not junk, _short(junk), "minor")
    first = next(iter(texts.values()), "")
    st.samples = [first[:900]]
    st.metrics = {"texts": len(texts), "total_chars": len(alltext)}
    return st


# ------------------------------------------------------------------ stage 3
def check_pdfs(data_dir, course_ids=None):
    st = Stage("3", "PDF files in data/")
    files = sorted(Path(data_dir).glob("*.pdf"))
    st.add("3.1", "at least one PDF exists", bool(files), f"{len(files)} PDFs")
    unreadable, scanned, garbled = [], [], []
    for f in files:
        try:
            doc = pymupdf.open(f)
            pages = [p.get_text("text") for p in doc]
            doc.close()
        except Exception as exc:
            unreadable.append(f"{f.name}: {exc}")
            continue
        chars = sum(len(p) for p in pages)
        with_text = sum(len(p.strip()) >= 30 for p in pages)
        ratio = with_text / len(pages) if pages else 0
        bad = sum(p.count("?") + p.count("\ufffd") for p in pages) / chars if chars else 0
        if ratio < 0.9:
            scanned.append(f.name)
        if bad > 0.02:
            garbled.append(f.name)
        st.rows.append({"file": f.name, "pages": len(pages), "chars": chars,
                        "text_page_ratio": round(ratio, 2), "garbled_ratio": round(bad, 3)})
    st.add("3.2", "all PDFs open without error", not unreadable, _short(unreadable))
    st.add("3.3", "every PDF has extractable text on >=90% of pages (not scanned images)",
           not scanned, f"image-only/near-empty: {_short(scanned)}")
    st.add("3.4", "no garbled text (<2% '?' or replacement chars)", not garbled, _short(garbled), "minor")
    if course_ids is not None:
        missing = [cid for cid in course_ids if not any(f.name.startswith(f"{cid}_") and
                                                        f.name.endswith("__course_summary.pdf") for f in files)]
        st.add("3.5", "every course has a summary PDF", not missing, f"missing: {_short(missing)}")
    st.metrics = {"pdfs": len(files), "pages": sum(r["pages"] for r in st.rows)}
    return st


# ------------------------------------------------------------------ stage 4
def check_chunks(chunks, pdf_names, raw, fmt_ts):
    st = Stage("4", "Chunks in the vector index")
    n = len(chunks)
    st.add("4.1", "index contains chunks", n > 0, f"{n} chunks")
    if not n:
        return st
    texts = [c["text"] for c in chunks]
    lens = [len(t) for t in texts]
    st.add("4.2", "no empty chunks", all(t.strip() for t in texts))
    tiny = sum(l < 80 for l in lens)
    st.add("4.3", "at most 10% of chunks are tiny (<80 chars)", tiny / n <= 0.10, f"{tiny}/{n}", "minor")
    huge = sum(l > 4000 for l in lens)
    st.add("4.4", "no oversized chunks (>4000 chars, ~1000 tokens)", huge == 0, f"{huge} oversized", "minor")
    dups = n - len(set(t.strip() for t in texts))
    st.add("4.5", "at most 2% exact-duplicate chunks", dups / n <= 0.02, f"{dups} duplicates")
    nometa = [c for c in chunks if c.get("file") in (None, "?", "") or c.get("page") in (None, "?", "")]
    st.add("4.6", "every chunk has file and page metadata", not nometa, f"{len(nometa)} missing")
    covered = {c["file"] for c in chunks}
    uncovered = [p for p in pdf_names if p not in covered]
    st.add("4.7", "every PDF contributed at least one chunk", not uncovered, _short(uncovered))

    total = intact = 0
    broken = []
    for cid, resp in raw.get("assignments", {}).items():
        for a in _items(resp):
            if not (a.get("name") and a.get("duedate")):
                continue
            total += 1
            due = fmt_ts(a["duedate"])
            if any(a["name"] in t and due in t for t in texts):
                intact += 1
            else:
                broken.append(a["name"])
    if total:
        st.add("4.8", ">=90% of assignments keep name and due date in one chunk (not split apart)",
               intact / total >= 0.9, f"{intact}/{total}; split: {_short(broken)}")
    per_file = {}
    for c in chunks:
        per_file[c["file"]] = per_file.get(c["file"], 0) + 1
    st.metrics = {"chunks": n, "chars_min": min(lens), "chars_median": int(statistics.median(lens)),
                  "chars_max": max(lens), "tiny": tiny, "duplicates": dups, "chunks_per_file": per_file}
    st.samples = [f"[{c['file']} p{c['page']}] {c['text'][:300]}" for c in chunks[:2]]
    return st


# ------------------------------------------------------------------ stage 5
def evidence_rank(sources, evidence):
    for i, s in enumerate(sources, 1):
        low = s["text"].lower()
        if all(e.lower() in low for e in evidence):
            return i
    return None


def check_retrieval(goldens, retrieve, k=5):
    st = Stage("5", "Retrieval (RAG-Engine top-K)")
    retrieved, ans_hits, rr, top1 = {}, 0, [], 0
    ans_scores, unans_scores, dup_queries, empty = [], [], 0, 0
    n_ans = 0
    for g in goldens:
        try:
            srcs = retrieve(g["question"])
        except Exception as exc:
            srcs = []
            st.add(f"5.err.{g['id']}", "retrieval call succeeded", False, f"{type(exc).__name__}: {exc}")
        retrieved[g["id"]] = srcs
        empty += not srcs
        texts = [s["text"].strip() for s in srcs]
        dup_queries += len(texts) != len(set(texts))
        top = srcs[0] if srcs else None
        score = top.get("score") if top else None
        row = {"id": g["id"], "kind": g["kind"], "question": g["question"], "rank": "", "top_score": score,
               "top_file": top["file"] if top else ""}
        if g["kind"] == "answerable":
            n_ans += 1
            r = evidence_rank(srcs, g["evidence"])
            row["rank"] = r or f"miss(top{k})"
            ans_hits += bool(r)
            rr.append(1 / r if r else 0)
            top1 += r == 1
            if score is not None:
                ans_scores.append(score)
        elif score is not None:
            unans_scores.append(score)
        st.rows.append(row)
    st.add("5.1", "every query returned results", empty == 0, f"{empty} empty")
    if n_ans:
        st.add("5.2", f"hit@{k} >= 80% (evidence in top-{k} passages)", ans_hits / n_ans >= 0.8,
               f"{ans_hits}/{n_ans} = {ans_hits / n_ans:.0%}")
        st.add("5.3", "MRR >= 0.6", statistics.mean(rr) >= 0.6, f"MRR={statistics.mean(rr):.2f}", "minor")
        st.add("5.4", "top-1 passage is relevant for >= 50% of queries", top1 / n_ans >= 0.5,
               f"{top1}/{n_ans}", "minor")
    st.add("5.5", "top-K has no duplicate passages for >= 90% of queries",
           dup_queries <= 0.1 * max(len(goldens), 1), f"{dup_queries} queries with duplicates", "minor")
    if ans_scores and unans_scores:
        a, u = statistics.mean(ans_scores), statistics.mean(unans_scores)
        st.add("5.6", "answerable queries score higher than unanswerable ones", a > u,
               f"mean top score answerable={a:.3f} vs unanswerable={u:.3f}", "minor")
    st.metrics = {"k": k, "answerable": n_ans, "hit_at_k": round(ans_hits / n_ans, 3) if n_ans else None,
                  "mrr": round(statistics.mean(rr), 3) if rr else None}
    return st, retrieved


# ------------------------------------------------------------------ stage 6
def check_prompts(cases, system, max_chars=30000):
    """cases: list of dicts question/sources/history/prompt."""
    st = Stage("6", "Prompt sent to Gemini")
    st.add("6.0", "prompts were built", bool(cases), f"{len(cases)} sampled")
    for name, test in {
        "6.1": ("every retrieved passage is in the prompt", lambda c: all(s["text"] in c["prompt"] for s in c["sources"])),
        "6.2": ("passages are numbered [1]..[n] in order",
                lambda c: [int(m) for m in re.findall(r"^\[(\d+)\] \(file:", c["prompt"], re.M)] == list(range(1, len(c["sources"]) + 1))),
        "6.3": ("question is in the prompt", lambda c: f"QUESTION: {c['question']}" in c["prompt"]),
        "6.4": ("today's date is in the prompt", lambda c: bool(re.search(r"Today is \w+, \d{1,2} \w+ \d{4}", c["prompt"]))),
        "6.5": (f"prompt is under {max_chars} characters", lambda c: len(c["prompt"]) <= max_chars),
        "6.6": ("only the last 6 history messages are included",
                lambda c: not c.get("history") or all(t not in c["prompt"] for _, t in c["history"][:-6])),
    }.items():
        label, fn = test
        bad = [c["question"][:50] for c in cases if not fn(c)]
        st.add(name, label, not bad, _short(bad))
    st.add("6.7", "system prompt forbids guessing and requires citations",
           all(w in system for w in ("ONLY", "Cite", "Never guess")))
    if cases:
        st.metrics = {"avg_prompt_chars": int(statistics.mean(len(c["prompt"]) for c in cases)),
                      "max_prompt_chars": max(len(c["prompt"]) for c in cases)}
        st.samples = [cases[0]["prompt"][:1500]]
    return st


# ------------------------------------------------------------------ stage 7
def check_answers(records):
    """records: dict(golden, answer, sources, latency, error)."""
    st = Stage("7", "Gemini answers")
    ok = [r for r in records if not r.get("error") and (r.get("answer") or "").strip()]
    st.add("7.1", "every question produced an answer", len(ok) == len(records),
           _short(f"{r['golden']['id']}: {r.get('error') or 'empty'}" for r in records if r not in ok))
    ans = [r for r in ok if r["golden"]["kind"] == "answerable"]
    unans = [r for r in ok if r["golden"]["kind"] != "answerable"]

    def frac(rs, fn):
        return sum(fn(r) for r in rs) / len(rs) if rs else 1.0

    has_facts = lambda r: all(s.lower() in r["answer"].lower() for s in r["golden"].get("answer_contains", []))
    st.add("7.2", "answerable: answer contains the expected facts (>=80%)", frac(ans, has_facts) >= 0.8,
           f"{frac(ans, has_facts):.0%}; wrong: {_short(r['golden']['id'] for r in ans if not has_facts(r))}")
    cited = lambda r: bool(CITE_RE.search(r["answer"]))
    st.add("7.3", "answerable: answer cites sources like [1] (>=90%)", frac(ans, cited) >= 0.9, f"{frac(ans, cited):.0%}")
    valid = lambda r: all(1 <= int(n) <= len(r["sources"]) for n in CITE_RE.findall(r["answer"]))
    st.add("7.4", "citation numbers point to real passages", frac(ok, valid) == 1.0,
           _short(r["golden"]["id"] for r in ok if not valid(r)))

    def supported(r):
        idx = [int(n) for n in CITE_RE.findall(r["answer"]) if 1 <= int(n) <= len(r["sources"])]
        return any(all(e.lower() in r["sources"][i - 1]["text"].lower() for e in r["golden"]["evidence"]) for i in idx)

    st.add("7.5", "answerable: a cited passage actually contains the evidence (>=80%)",
           frac(ans, supported) >= 0.8, f"{frac(ans, supported):.0%}")
    abst = lambda r: any(p in r["answer"].lower() for p in ABSTAIN_PHRASES)
    st.add("7.6", "unanswerable: assistant says it could not find the answer", frac(unans, abst) == 1.0,
           f"{frac(unans, abst):.0%}; answered anyway: {_short(r['golden']['id'] for r in unans if not abst(r))}")

    def invented(r):
        ctx = set()
        for s in r["sources"]:
            ctx |= dates_in(s["text"])
        return dates_in(r["answer"]) - ctx

    inv = {r["golden"]["id"]: sorted(invented(r)) for r in ok if invented(r)}
    st.add("7.7", "no dates in answers that are missing from the retrieved context", not inv, _short(inv.items()))
    lat = sorted(r["latency"] for r in ok if r.get("latency") is not None)
    if lat:
        p95 = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        st.add("7.8", "p95 latency under 10 s", p95 < 10, f"p95={p95:.1f}s median={statistics.median(lat):.1f}s", "minor")
        st.metrics = {"latency_median_s": round(statistics.median(lat), 2), "latency_p95_s": round(p95, 2)}
    for r in records:
        st.rows.append({"id": r["golden"]["id"], "kind": r["golden"]["kind"], "question": r["golden"]["question"],
                        "answer": (r.get("answer") or r.get("error") or "")[:700],
                        "cited": sorted(set(CITE_RE.findall(r.get("answer") or ""))),
                        "sources": [f"{s['file']} p{s['page']}" for s in r.get("sources", [])]})
    return st
