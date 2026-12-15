"""Full-text reading: find a free, legal copy of a paper and extract its text.

Where copies come from:
- arXiv (always free)
- OpenAlex's open-access locations for the DOI (repositories, preprint servers,
  PubMed Central, open journals), which include Unpaywall's data
- Semantic Scholar's open-access PDF link, as a fallback

Only direct PDF links are tried. Sites that refuse automated downloads (many
publishers return 403) are skipped, not worked around. Texts are stored in the
`fulltext` table of rdta.sqlite, trimmed of the reference list and capped in
length so a paper fits comfortably in one request.
"""
from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

UA = "Mozilla/5.0 (edgehunt academic research; full-text reader)"
MAX_PDF_BYTES = 25_000_000
MAX_CHARS = 60_000          # roughly 15k tokens: intro, data, method, results, conclusion
MIN_CHARS = 4_000           # less than this = scanned/blocked/landing page

SCHEMA = """
CREATE TABLE IF NOT EXISTS fulltext (
    paper_key  TEXT PRIMARY KEY,
    status     TEXT NOT NULL,      -- ok | none_found | failed
    source_url TEXT,
    chars      INTEGER,
    text       TEXT,
    tried      TEXT,               -- JSON list of URLs attempted
    fetched_at TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_table(db: sqlite3.Connection):
    db.executescript(SCHEMA)
    db.commit()


def _get(url: str, timeout: int = 60, max_bytes: int | None = None) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = r.headers.get("Content-Type", "")
        data = r.read(max_bytes + 1 if max_bytes else -1)
    if max_bytes and len(data) > max_bytes:
        raise ValueError("file too large")
    return data, ctype


# ----------------------------------------------------------------------------- finding copies

def arxiv_id(url: str, source_id: str = "") -> str | None:
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", url or "")
    if m:
        return m.group(1)
    if source_id and re.match(r"^\d{4}\.\d{4,5}", source_id):
        return re.sub(r"v\d+$", "", source_id)
    return None


def openalex_pdf_urls(doi: str) -> list[str]:
    params = {"select": "open_access,best_oa_location,locations"}
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    url = (f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi)}?" +
           urllib.parse.urlencode(params))
    w = json.loads(_get(url, timeout=30)[0])
    urls = []
    locs = [w.get("best_oa_location") or {}] + (w.get("locations") or [])
    for loc in locs:
        if loc and loc.get("is_oa") and loc.get("pdf_url"):
            urls.append(loc["pdf_url"])
    oa = (w.get("open_access") or {}).get("oa_url")
    if oa and oa.lower().endswith(".pdf"):
        urls.append(oa)
    return list(dict.fromkeys(urls))


def s2_pdf_urls(doi: str) -> list[str]:
    url = (f"https://api.semanticscholar.org/graph/v1/paper/DOI:{urllib.parse.quote(doi)}"
           "?fields=openAccessPdf")
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    with urllib.request.urlopen(req, timeout=30) as r:
        p = json.loads(r.read())
    u = (p.get("openAccessPdf") or {}).get("url")
    return [u] if u else []


def candidate_urls(paper: sqlite3.Row) -> list[str]:
    urls = []
    aid = arxiv_id(paper["url"] or "")
    if aid:
        urls.append(f"https://arxiv.org/pdf/{aid}")
    doi = (paper["doi"] or "").strip()
    if doi and not doi.lower().startswith("10.48550/arxiv"):
        for finder in (openalex_pdf_urls, s2_pdf_urls):
            try:
                urls += finder(doi)
            except Exception:
                pass
    return list(dict.fromkeys(urls))


# ----------------------------------------------------------------------------- text

def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for p in reader.pages[:80]:
        try:
            pages.append(p.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)


def clean_text(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)          # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # drop the reference list: cut at the last References/Bibliography heading past 40% of the text
    for m in reversed(list(re.finditer(r"\n\s*(references|bibliography|literature cited)\s*\n",
                                       text, flags=re.I))):
        if m.start() > 0.4 * len(text):
            text = text[: m.start()]
            break
    if len(text) > MAX_CHARS:                         # keep the start and the end (conclusions)
        head = int(MAX_CHARS * 0.8)
        text = text[:head] + "\n\n[... middle of paper omitted for length ...]\n\n" + \
            text[-(MAX_CHARS - head):]
    return text.strip()


def fetch_one(db: sqlite3.Connection, paper: sqlite3.Row, verbose: bool = True) -> str:
    """Try every free copy of one paper; store the result. Returns the status."""
    tried, status, src, text = [], "none_found", None, None
    for url in candidate_urls(paper):
        tried.append(url)
        try:
            data, ctype = _get(url, max_bytes=MAX_PDF_BYTES)
            if not data.startswith(b"%PDF"):
                status = "failed"
                continue
            t = clean_text(pdf_to_text(data))
            if len(t) < MIN_CHARS:
                status = "failed"
                continue
            status, src, text = "ok", url, t
            break
        except Exception:
            status = "failed"
        time.sleep(1)
    db.execute("INSERT OR REPLACE INTO fulltext (paper_key,status,source_url,chars,text,tried,fetched_at) "
               "VALUES (?,?,?,?,?,?,?)",
               (paper["key"], status, src, len(text) if text else 0, text, json.dumps(tried), _now()))
    db.commit()
    if verbose:
        tag = (f"ok ({len(text):,} chars)" if status == "ok" else
               {"failed": "no usable copy", "none_found": "no free copy listed"}[status])
        print(f"  {tag:<22} {paper['title'][:80]}")
    return status


# papers whose skip reason says the abstract lacked the detail needed
ABSTRACT_LIMITED = ("only the abstract", "abstract gives no", "abstract does not", "abstract reports no",
                    "abstract discloses no", "abstract gives only", "abstract omits", "not given in the abstract",
                    "abstract alone")


def candidates(db: sqlite3.Connection, min_triage: float = 5, limit: int = 60) -> list[sqlite3.Row]:
    """Papers worth a full-text attempt, best first: unread papers scoring min_triage+,
    and papers skipped because the abstract lacked detail. Skips ones already tried."""
    ensure_table(db)
    like = " OR ".join("LOWER(p.note) LIKE ?" for _ in ABSTRACT_LIMITED)
    q = f"""SELECT p.* FROM papers p LEFT JOIN fulltext f ON f.paper_key = p.key
            WHERE f.paper_key IS NULL AND p.triage >= ? AND
                  (p.status = 'new' OR (p.status = 'screened_out' AND ({like})))
            ORDER BY p.triage DESC, p.relevance DESC LIMIT ?"""
    return db.execute(q, (min_triage, *[f"%{s}%" for s in ABSTRACT_LIMITED], limit)).fetchall()


def fetch_many(db: sqlite3.Connection, min_triage: float = 5, limit: int = 60,
               requeue: bool = True, verbose: bool = True) -> dict:
    """Fetch full texts for the best candidates. Papers skipped for lack of detail
    that now have a full text go back to 'new' so they get read again."""
    rows = candidates(db, min_triage, limit)
    counts = {"ok": 0, "failed": 0, "none_found": 0, "requeued": 0}
    for p in rows:
        st = fetch_one(db, p, verbose)
        counts[st] += 1
        if st == "ok" and requeue and p["status"] == "screened_out":
            db.execute("UPDATE papers SET status='new', note=? WHERE key=?",
                       ("re-queued: full text found (previous skip was for missing detail in the abstract)",
                        p["key"]))
            db.commit()
            counts["requeued"] += 1
    return counts


def get_text(db: sqlite3.Connection, key: str) -> str | None:
    try:
        r = db.execute("SELECT text FROM fulltext WHERE paper_key=? AND status='ok'", (key,)).fetchone()
    except sqlite3.OperationalError:
        return None
    return r[0] if r else None
