"""Stage 1 of the agent: find academic papers and rank them.

Sources (all free):
- arXiv            no key needed
- OpenAlex         works without a key; a free key gives a private budget
                   (set OPENALEX_API_KEY, or OPENALEX_MAILTO for the polite pool)
- Semantic Scholar works without a key but is rate-limited; set S2_API_KEY for more
- Crossref         no key needed; only works that carry an abstract (SSRN and many journals)

Papers are stored in the same SQLite file as the trial registry, so one file
holds everything the agent has ever read and tested.

Ranking is deliberately steered. Fourteen gold ideas built on price patterns,
session timing and news reactions have already failed (see seed_prior_gold.py),
so papers that use information beyond gold's own price, or slower horizons,
rank higher; pure price-forecasting papers (LSTM, ARIMA, candlesticks) rank lower.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

UA = "edgehunt-research/0.1 (academic paper search)"

# ----------------------------------------------------------------------------- model


@dataclass
class Paper:
    title: str
    abstract: str = ""
    year: int | None = None
    authors: list[str] = field(default_factory=list)
    venue: str = ""
    doi: str = ""
    url: str = ""
    citations: int | None = None
    source: str = ""
    source_id: str = ""

    @property
    def key(self) -> str:
        """Stable identity across sources: DOI if known, otherwise the normalised title."""
        if self.doi:
            return "doi:" + self.doi.lower().removeprefix("https://doi.org/")
        return "title:" + normalise_title(self.title)


def normalise_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


# ----------------------------------------------------------------------------- http


def _get(url: str, headers: dict | None = None, tries: int = 4, timeout: int = 30) -> bytes:
    """GET with polite backoff on 429/5xx."""
    h = {"User-Agent": UA, **(headers or {})}
    delay = 2.0
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
        except urllib.error.URLError:
            if attempt < tries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("unreachable")


# ----------------------------------------------------------------------------- sources


def search_arxiv(query: str, n: int = 25) -> list[Paper]:
    """arXiv full-text-ish search, restricted to quantitative finance and economics."""
    words = [w for w in query.lower().split() if len(w) > 2]
    anchor = "gold" if "gold" in words else words[0]
    rest = [w for w in words if w != anchor]
    q = f"all:{anchor}"
    if rest:
        q += " AND (" + " OR ".join(f"all:{w}" for w in rest) + ")"
    q += " AND (cat:q-fin.* OR cat:econ.*)"
    url = ("https://export.arxiv.org/api/query?" +
           urllib.parse.urlencode({"search_query": q, "start": 0, "max_results": n,
                                   "sortBy": "relevance"}))
    root = ET.fromstring(_get(url))
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    out = []
    for e in root.findall("a:entry", ns):
        aid = (e.findtext("a:id", "", ns) or "").rsplit("/abs/", 1)[-1]
        doi = e.findtext("x:doi", "", ns) or ""
        out.append(Paper(
            title=" ".join((e.findtext("a:title", "", ns) or "").split()),
            abstract=" ".join((e.findtext("a:summary", "", ns) or "").split()),
            year=int((e.findtext("a:published", "", ns) or "0")[:4] or 0) or None,
            authors=[a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
            venue="arXiv", doi=doi, url=f"https://arxiv.org/abs/{aid}",
            source="arxiv", source_id=aid))
    return out


def _openalex_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def search_openalex(query: str, n: int = 25) -> list[Paper]:
    params = {"search": query, "per-page": min(n, 200),
              "filter": "type:article|preprint,has_abstract:true",
              "select": "id,doi,title,publication_year,authorships,primary_location,"
                        "cited_by_count,abstract_inverted_index"}
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    elif os.environ.get("OPENALEX_MAILTO"):
        params["mailto"] = os.environ["OPENALEX_MAILTO"]
    data = json.loads(_get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
    out = []
    for w in data.get("results", []):
        loc = w.get("primary_location") or {}
        src = (loc.get("source") or {}).get("display_name") or ""
        out.append(Paper(
            title=w.get("title") or "", abstract=_openalex_abstract(w.get("abstract_inverted_index")),
            year=w.get("publication_year"),
            authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships", [])],
            venue=src, doi=(w.get("doi") or "").removeprefix("https://doi.org/"),
            url=loc.get("landing_page_url") or w.get("doi") or w.get("id", ""),
            citations=w.get("cited_by_count"), source="openalex", source_id=w.get("id", "")))
    return out


def search_semantic_scholar(query: str, n: int = 25) -> list[Paper]:
    params = {"query": query, "limit": min(n, 100),
              "fields": "title,abstract,year,authors,venue,externalIds,citationCount,url"}
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    data = json.loads(_get("https://api.semanticscholar.org/graph/v1/paper/search?" +
                           urllib.parse.urlencode(params), headers))
    out = []
    for p in data.get("data", []) or []:
        ids = p.get("externalIds") or {}
        out.append(Paper(
            title=p.get("title") or "", abstract=p.get("abstract") or "", year=p.get("year"),
            authors=[a.get("name", "") for a in p.get("authors") or []], venue=p.get("venue") or "",
            doi=ids.get("DOI") or "", url=p.get("url") or "", citations=p.get("citationCount"),
            source="semantic_scholar", source_id=p.get("paperId", "")))
    return out


def search_crossref(query: str, n: int = 25) -> list[Paper]:
    """Crossref works that carry an abstract (most SSRN working papers and many journals do).
    No key needed; used when OpenAlex / Semantic Scholar are rate-limited."""
    params = {"query.bibliographic": query, "rows": min(n, 100),
              "filter": "has-abstract:true,from-pub-date:2000",
              "select": "DOI,title,abstract,issued,container-title,author,is-referenced-by-count,URL,type"}
    data = json.loads(_get("https://api.crossref.org/works?" + urllib.parse.urlencode(params)))
    out = []
    for w in data.get("message", {}).get("items", []):
        if w.get("type") not in ("journal-article", "posted-content", "report", "proceedings-article"):
            continue
        doi = w.get("DOI") or ""
        year = ((w.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        venue = (w.get("container-title") or [""])[0] or ("SSRN" if doi.startswith("10.2139/") else "")
        out.append(Paper(
            title=" ".join(((w.get("title") or [""])[0]).split()),
            abstract=" ".join(re.sub(r"<[^>]+>", " ", w.get("abstract") or "").split()),
            year=year, authors=[f"{a.get('given', '')} {a.get('family', '')}".strip()
                                for a in (w.get("author") or [])],
            venue=venue, doi=doi, url=w.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            citations=w.get("is-referenced-by-count"), source="crossref", source_id=doi))
    return out


SOURCES = {"arxiv": search_arxiv, "openalex": search_openalex,
           "semantic_scholar": search_semantic_scholar, "crossref": search_crossref}


# ----------------------------------------------------------------------------- ranking

# Steer: reward information beyond gold's own price and economically motivated horizons.
BOOST = {
    r"real (interest )?rate|real yield|tips|inflation.?indexed": 2.0,
    r"\bdollar\b|usd index|dxy|exchange rate": 1.2,
    r"\betf\b|fund flow|holdings|\bgld\b": 1.5,
    r"commitments of traders|\bcot\b|positioning|speculator|hedger|open interest": 2.0,
    r"implied volatility|option|\bgvz\b|variance risk premium|skew": 1.5,
    r"central bank|reserve|monetary policy|fomc": 1.0,
    r"inflation|breakeven|expectation": 1.0,
    r"term structure|basis|lease rate|futures curve|carry|backwardation|contango": 1.5,
    r"safe.?haven|flight.?to.?quality|risk aversion|\bvix\b|uncertainty|geopolitic": 0.3,
    # signs the paper actually predicts returns or tests a trading rule
    r"out.?of.?sample": 2.0,
    r"predict\w* .{0,40}returns?|returns? predictab|forecast\w* .{0,25}returns": 1.5,
    r"trading (rule|strateg|signal)|market timing|excess returns?|sharpe|profitab": 1.5,
    r"after (transaction )?costs|transaction costs": 0.8,
    r"anomal|mispricing|inefficien": 0.6,
}
# Penalise what has already failed or what rarely transfers to a real edge.
PENALTY = {
    r"\blstm\b|neural network|deep learning|transformer|machine learning|random forest|xgboost": -1.5,
    r"\barima\b|\bgarch\b(?!.*option)|wavelet|hybrid model|decomposition": -1.0,
    r"candlestick|chart pattern|fibonacci|elliott|support and resistance": -2.0,
    r"cryptocurrenc|bitcoin|crypto": -2.5,
    r"price prediction|predicting (the )?gold price|gold price forecasting": -1.0,
    r"gold standard|bretton woods|\b1[89]\d\d\s*[-–]\s*1[89]\d\d\b|classical era": -3.0,
    r"multifractal|fractal|chaos|visibility graph|entropy|log.?periodic": -1.0,
    # explanatory econometrics: describes the price, rarely predicts it
    r"cointegrat|\bs?var\b|\bvecm\b|n?ardl|granger|quantile.on.quantile|wavelet coherence": -1.5,
    r"spillover|connectedness|co.?movement|nexus|dynamic (linkage|relationship)|determinants of": -1.5,
    r"theoretical (model|framework)|descriptive|literature review|\breview of\b|conceptual": -1.5,
    r"hedge and (a )?safe haven|safe haven (and|or) hedge|hedging (effectiveness|ratio)|portfolio diversif": -1.0,
}
GOLD = r"\bgold\b|xau|bullion|precious metal"


def relevance(p: Paper) -> float:
    text = f"{p.title} {p.abstract}".lower()
    gold_in_title = bool(re.search(GOLD, p.title.lower()))
    if not gold_in_title and len(re.findall(GOLD, text)) < 2:
        return -5.0   # gold is only mentioned in passing
    s = 1.0 + 1.0 * gold_in_title
    s += sum(w for pat, w in BOOST.items() if re.search(pat, text))
    s += sum(w for pat, w in PENALTY.items() if re.search(pat, text))
    if not p.abstract:
        s -= 1.5
    if p.citations:
        s += min(1.5, 0.35 * (p.citations ** 0.5) / 3)
    if p.year and p.year >= 2015:
        s += 0.3
    return round(s, 2)


# ----------------------------------------------------------------------------- store

PAPER_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    key        TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    abstract   TEXT, year INTEGER, authors TEXT, venue TEXT, doi TEXT, url TEXT,
    citations  INTEGER, sources TEXT, queries TEXT,
    relevance  REAL,
    status     TEXT NOT NULL DEFAULT 'new',  -- new | screened_out | extracted | error | duplicate
    note       TEXT,
    added_at   TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS ideas (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_key     TEXT REFERENCES papers(key),
    name          TEXT, family TEXT, timeframe TEXT, direction TEXT,
    spec_json     TEXT,
    status        TEXT NOT NULL DEFAULT 'proposed', -- proposed | duplicate | needs_data | queued | tested | dropped
    note          TEXT,
    hypothesis_id INTEGER,        -- links to hypotheses.id once tested
    created_at    TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PaperStore:
    def __init__(self, path: str = "rdta.sqlite"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(PAPER_SCHEMA)
        self.db.commit()

    def upsert(self, p: Paper, query: str) -> bool:
        """Insert or merge. Returns True if the paper is new."""
        row = self.db.execute("SELECT * FROM papers WHERE key=?", (p.key,)).fetchone()
        if row is None:  # same paper under another DOI, version or source
            twin = self.find_twin(p.title)
            if twin is not None:
                row = self.db.execute("SELECT * FROM papers WHERE key=?", (twin,)).fetchone()
        if row is None:
            self.db.execute(
                """INSERT INTO papers (key,title,abstract,year,authors,venue,doi,url,citations,
                   sources,queries,relevance,added_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (p.key, p.title, p.abstract, p.year, json.dumps(p.authors), p.venue, p.doi, p.url,
                 p.citations, json.dumps([p.source]), json.dumps([query]), relevance(p), _now(), _now()))
            self._remember(p.key, p.title)
            return True
        sources = sorted(set(json.loads(row["sources"]) + [p.source]))
        queries = sorted(set(json.loads(row["queries"]) + [query]))
        abstract = row["abstract"] if len(row["abstract"] or "") >= len(p.abstract) else p.abstract
        cites = max(row["citations"] or 0, p.citations or 0) or None
        merged = Paper(title=row["title"], abstract=abstract, year=row["year"] or p.year,
                       citations=cites)
        self.db.execute(
            """UPDATE papers SET abstract=?, doi=COALESCE(NULLIF(doi,''),?), citations=?, sources=?,
               queries=?, relevance=?, updated_at=? WHERE key=?""",
            (abstract, p.doi, cites, json.dumps(sources), json.dumps(queries),
             relevance(merged) + 0.2 * (len(queries) - 1), _now(), row["key"]))
        return False

    def find_twin(self, title: str, threshold: float = 0.9) -> str | None:
        """Key of an already-stored paper with a near-identical title, if any.
        Catches preprint/journal versions, repository DOIs and typos."""
        import difflib
        t = normalise_title(title)
        if len(t) < 15:
            return None
        if not hasattr(self, "_titles"):
            self._titles = {k: normalise_title(tt) for k, tt in
                            self.db.execute("SELECT key, title FROM papers")}
        for k, other in self._titles.items():
            if abs(len(other) - len(t)) > 0.15 * len(t):
                continue
            if difflib.SequenceMatcher(None, t, other).ratio() >= threshold:
                return k
        return None

    def _remember(self, key: str, title: str):
        if hasattr(self, "_titles"):
            self._titles[key] = normalise_title(title)

    def rerank(self) -> int:
        """Recompute relevance for unread papers (after changing the ranking rules)."""
        n = 0
        for r in self.db.execute("SELECT * FROM papers WHERE status IN ('new','error')").fetchall():
            p = Paper(title=r["title"], abstract=r["abstract"] or "", year=r["year"],
                      citations=r["citations"])
            extra = 0.2 * (len(json.loads(r["queries"] or "[]")) - 1)
            self.db.execute("UPDATE papers SET relevance=? WHERE key=?", (relevance(p) + extra, r["key"]))
            n += 1
        self.db.commit()
        return n

    def dedupe(self) -> int:
        """Mark unread papers that are near-identical to another stored paper as
        'duplicate', keeping the one already read, else the one with the longest abstract."""
        import difflib
        rows = self.db.execute("SELECT key, title, status, LENGTH(COALESCE(abstract,'')) AS alen "
                               "FROM papers ORDER BY (status!='new') DESC, alen DESC").fetchall()
        kept: list[tuple[str, str]] = []
        n = 0
        for r in rows:
            t = normalise_title(r["title"])
            twin = None
            if len(t) >= 15:
                for k, other in kept:
                    if abs(len(other) - len(t)) <= 0.15 * len(t) and \
                            difflib.SequenceMatcher(None, t, other).ratio() >= 0.9:
                        twin = k
                        break
            if twin and r["status"] in ("new", "error"):
                self.db.execute("UPDATE papers SET status='duplicate', note=? WHERE key=?",
                                (f"same paper as {twin}", r["key"]))
                n += 1
            elif not twin:
                kept.append((r["key"], t))
        self.db.commit()
        return n

    def commit(self):
        self.db.commit()

    def top(self, n: int = 20, statuses: tuple = ("new", "error"), min_relevance: float = 2.0,
            min_triage: float | None = None):
        """Best unread papers. Papers that hit an API error last time are retried.
        With min_triage, only papers Claude's quick screen scored at least that high,
        best triage score first."""
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(papers)")}
        ph = ",".join("?" * len(statuses))
        if min_triage is not None and "triage" in cols:
            q = (f"SELECT * FROM papers WHERE status IN ({ph}) AND triage>=? "
                 "ORDER BY triage DESC, relevance DESC LIMIT ?")
            return self.db.execute(q, (*statuses, min_triage, n)).fetchall()
        q = f"SELECT * FROM papers WHERE status IN ({ph}) AND relevance>=? ORDER BY relevance DESC LIMIT ?"
        return self.db.execute(q, (*statuses, min_relevance, n)).fetchall()

    def set_status(self, key: str, status: str, note: str = ""):
        self.db.execute("UPDATE papers SET status=?, note=?, updated_at=? WHERE key=?",
                        (status, note, _now(), key))
        self.db.commit()

    def add_idea(self, paper_key: str, spec: dict, status: str, note: str = "") -> int:
        cur = self.db.execute(
            """INSERT INTO ideas (paper_key,name,family,timeframe,direction,spec_json,status,note,created_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (paper_key, spec.get("name"), spec.get("family"), spec.get("timeframe"),
             spec.get("direction"), json.dumps(spec), status, note, _now()))
        self.db.commit()
        return int(cur.lastrowid)

    def ideas(self, status: str | None = None):
        q = "SELECT i.*, p.title AS paper_title, p.url AS paper_url FROM ideas i LEFT JOIN papers p ON p.key=i.paper_key"
        if status:
            return self.db.execute(q + " WHERE i.status=? ORDER BY i.id", (status,)).fetchall()
        return self.db.execute(q + " ORDER BY i.id").fetchall()

    def counts(self) -> dict:
        p = dict(self.db.execute("SELECT status, COUNT(*) FROM papers GROUP BY status").fetchall())
        i = dict(self.db.execute("SELECT status, COUNT(*) FROM ideas GROUP BY status").fetchall())
        return {"papers": p, "ideas": i}


def search_all(store: PaperStore, queries: list[str], per_query: int = 25,
               sources: list[str] | None = None, verbose: bool = True) -> dict:
    """Run every query on every source; failures on one source don't stop the rest."""
    stats = {"new": 0, "seen": 0, "errors": []}
    for q in queries:
        for name in sources or list(SOURCES):
            try:
                found = SOURCES[name](q, per_query)
            except Exception as e:  # network trouble, rate limits: note it and move on
                stats["errors"].append(f"{name} / '{q}': {type(e).__name__}: {e}")
                if verbose:
                    print(f"  [warn] {name} failed on '{q}': {e}")
                continue
            new = sum(store.upsert(p, q) for p in found if p.title)
            stats["new"] += new
            stats["seen"] += len(found) - new
            if verbose:
                print(f"  {name:<17} {len(found):>3} results, {new:>3} new   '{q}'")
            if name == "arxiv":
                time.sleep(3)   # arXiv asks for one request every 3 seconds
            else:
                time.sleep(1)
        store.commit()
    return stats
