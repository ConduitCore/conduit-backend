"""Offline stand-ins so the quality run works without Moodle, Hugging Face or Gemini.

* FIXTURE_RAW   : realistic Moodle API responses (3 courses, assignments, lecture PDFs)
* fake_get      : serves the lecture PDFs, so the REAL download code runs
* OfflineIndex  : word-window chunker + TF-IDF retriever that imitates RAG-Engine's
                  interface. It is NOT the real embedding model; it only lets stages
                  1-6 run anywhere. Live mode uses the real thing.
"""
import math
import re
import textwrap
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pymupdf

IST = timezone(timedelta(hours=5, minutes=30))


def _ts(y, m, d, hh=23, mm=59):
    return int(datetime(y, m, d, hh, mm, tzinfo=IST).timestamp())


LECTURES = {
    "linked_lists.pdf": [
        "Linked lists store elements in nodes. Each node of a singly linked list holds a data field and a pointer to the next node. The list is accessed through a head pointer, and the last node points to NULL. Unlike arrays, linked lists do not need contiguous memory and can grow or shrink at run time.",
        "Inserting a node at the head of a singly linked list takes O(1) time: create the node, point its next field to the current head, and move the head pointer to the new node. Inserting at the tail takes O(n) time unless a tail pointer is maintained.",
        "Deleting a node requires the address of the previous node. Searching for a value is linear and takes O(n) time because nodes must be visited one by one starting from the head pointer.",
        "A doubly linked list adds a previous pointer to every node, which allows traversal in both directions and makes deletion of a known node O(1), at the cost of extra memory for the second pointer.",
        "A circular linked list connects the last node back to the first node. It is useful for round-robin scheduling and for buffers that wrap around.",
    ],
    "normalization.pdf": [
        "Normalization is the process of organising a relational schema to reduce redundancy and avoid update anomalies. A relation is in First Normal Form (1NF) when every attribute holds only atomic values and there are no repeating groups.",
        "A relation is in Second Normal Form (2NF) if it is in 1NF and every non-key attribute depends on the whole of the primary key, so no partial dependencies remain.",
        "A relation is in Third Normal Form (3NF) if it is in 2NF and no non-key attribute depends transitively on the primary key.",
        "Boyce-Codd Normal Form (BCNF) is stricter than 3NF: for every non-trivial functional dependency X -> Y, X must be a superkey of the relation.",
        "Decomposition into BCNF must be lossless-join, but it may not preserve all functional dependencies, which is why 3NF is sometimes preferred in practice.",
    ],
}


def lecture_pdf_bytes(name):
    doc = pymupdf.open()
    lines = []
    for para in LECTURES[name]:
        lines += textwrap.wrap(para, 95) + [""]
    for i in range(0, len(lines), 30):
        page = doc.new_page()
        y = 60
        for ln in lines[i:i + 30]:
            page.insert_text((50, y), ln, fontsize=10)
            y += 14
    data = doc.tobytes()
    doc.close()
    return data


def _file(name, data):
    return {"type": "file", "filename": name, "filesize": len(data),
            "fileurl": f"http://moodle.test/pluginfile.php/{name}"}


def fixture_raw():
    ll, nm = lecture_pdf_bytes("linked_lists.pdf"), lecture_pdf_bytes("normalization.pdf")
    courses = [
        {"id": 101, "fullname": "Data Structures", "shortname": "DS", "startdate": _ts(2026, 8, 1, 9, 0)},
        {"id": 102, "fullname": "Database Management Systems", "shortname": "DBMS", "startdate": _ts(2026, 8, 1, 9, 0)},
        {"id": 103, "fullname": "Operating Systems", "shortname": "OS", "startdate": _ts(2026, 8, 1, 9, 0)},
    ]
    a = lambda i, n, due, intro: {"id": i, "name": n, "duedate": due, "intro": intro,
                                  "allowsubmissionsfromdate": _ts(2026, 11, 20, 9, 0), "introattachments": []}
    assignments = {
        101: {"courses": [{"assignments": [
            a(1, "Assignment 1: Singly Linked List", _ts(2026, 12, 22), "<p>Implement insert, delete and search on a <b>singly linked list</b> in C.</p>"),
            a(2, "Assignment 2: Stack using Linked List", _ts(2026, 12, 29), "<p>Build a stack using a linked list &amp; test push/pop.</p>")]}]},
        102: {"courses": [{"assignments": [
            a(3, "ER Diagram Mini Project", _ts(2026, 12, 24), "<p>Draw an ER diagram for a library system.</p>"),
            a(4, "Normalization Worksheet", _ts(2027, 1, 5), "<p>Normalize the given relation up to BCNF.</p>")]}]},
        103: {"courses": [{"assignments": [
            a(5, "Process Scheduling Simulator", _ts(2027, 1, 10), "<p>Simulate FCFS, SJF and Round Robin and compare waiting time.</p>")]}]},
    }
    contents = {
        101: [{"name": "Unit 1: Linked Lists", "summary": "<p>Pointers and nodes</p>",
               "modules": [{"modname": "resource", "name": "Linked list lecture notes", "description": "",
                            "contents": [_file("linked_lists.pdf", ll)]}]}],
        102: [{"name": "Unit 2: Normalization", "summary": "",
               "modules": [{"modname": "resource", "name": "Normalization notes", "description": "",
                            "contents": [_file("normalization.pdf", nm)]}]}],
        103: [{"name": "Unit 1: Scheduling", "summary": "<p>CPU scheduling algorithms</p>",
               "modules": [{"modname": "forum", "name": "Announcements", "description": "", "contents": []}]}],
    }
    return {"info": {"userid": 7, "fullname": "Demo Student"}, "courses": courses,
            "assignments": assignments, "contents": contents}


FIXTURE_GOLDEN = [
    {"id": "ds-head-insert", "kind": "answerable",
     "question": "What is the time complexity of inserting a node at the head of a singly linked list?",
     "evidence": ["head", "O(1)"], "answer_contains": ["O(1)"]},
    {"id": "dbms-bcnf", "kind": "answerable", "question": "When is a relation in BCNF?",
     "evidence": ["Boyce-Codd", "superkey"], "answer_contains": ["superkey"]},
]


class _Resp:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass


def fake_get(url, params=None, timeout=None):
    return _Resp(lecture_pdf_bytes(url.rsplit("/", 1)[-1]))


# ---------------- stand-in chunker + retriever ----------------
WORDS, OVERLAP = 350, 50  # roughly 512 tokens


def chunk_pdfs(data_dir):
    chunks = []
    for f in sorted(Path(data_dir).glob("*.pdf")):
        doc = pymupdf.open(f)
        for pno, page in enumerate(doc, 1):
            words = page.get_text("text").split()
            if not words:
                continue
            step = WORDS - OVERLAP
            for i in range(0, max(len(words) - OVERLAP, 1), step):
                chunks.append({"text": " ".join(words[i:i + WORDS]), "file": f.name, "page": pno})
        doc.close()
    return chunks


def _tok(t):
    return re.findall(r"[a-z0-9]+", t.lower())


class OfflineIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.docs = [Counter(_tok(c["text"])) for c in chunks]
        df = Counter(w for d in self.docs for w in d)
        n = len(chunks)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.norms = [math.sqrt(sum((tf * self.idf[w]) ** 2 for w, tf in d.items())) or 1 for d in self.docs]

    def retrieve(self, query, k=5):
        q = Counter(_tok(query))
        qn = math.sqrt(sum((tf * self.idf.get(w, 0)) ** 2 for w, tf in q.items())) or 1
        scored = []
        for c, d, n in zip(self.chunks, self.docs, self.norms):
            dot = sum(tf * self.idf.get(w, 0) * d.get(w, 0) * self.idf.get(w, 0) for w, tf in q.items())
            scored.append((dot / (qn * n), c))
        scored.sort(key=lambda x: -x[0])
        return [{**c, "score": round(s, 4)} for s, c in scored[:k]]
