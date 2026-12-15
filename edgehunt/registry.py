"""SQLite trial registry.

Two jobs:
1. Remember every idea ever tested, so the agent doesn't retest it.
2. Count trials and record their out-of-sample Sharpes, which feed the
   Deflated Sharpe Ratio. The more ideas you try, the higher the bar.

Nothing is ever deleted from here. Deleting failures would make the
statistics lie.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np

COUNTED = ("rejected", "candidate", "holdout_failed", "validated", "prior_rejected", "real_small",
           "validated_seen", "inconclusive", "confirmed", "fresh_failed")      # last four: 20 Nov 2026 tiers

SCHEMA = """
CREATE TABLE IF NOT EXISTS hypotheses (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint  TEXT UNIQUE NOT NULL,
    name         TEXT NOT NULL,
    family       TEXT, market TEXT, timeframe TEXT,
    description  TEXT, mechanism TEXT, source TEXT,
    spec_json    TEXT,
    status       TEXT NOT NULL DEFAULT 'running',
    failed_stage TEXT,
    reason       TEXT,
    oos_sr       REAL,      -- per-bar out-of-sample Sharpe (feeds DSR)
    oos_n        INTEGER,
    metrics_json TEXT,
    created_at   TEXT, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS holdout_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    hypothesis_id INTEGER NOT NULL REFERENCES hypotheses(id),
    accessed_at   TEXT,
    passed        INTEGER,
    metrics_json  TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DuplicateHypothesis(Exception):
    pass


class Registry:
    def __init__(self, path: str = "registry.sqlite"):
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ----- identity -----
    @staticmethod
    def fingerprint(spec: dict) -> str:
        """Same family + market + timeframe + direction + parameter names = same idea.
        Different parameter *values* don't make it a new idea."""
        key = {
            "family": str(spec.get("family", "")).strip().lower(),
            "market": str(spec.get("market", "")).strip().lower(),
            "timeframe": str(spec.get("timeframe", "")).strip().lower(),
            "direction": str(spec.get("direction", "")).strip().lower(),
            "params": sorted(spec.get("grid", {}).keys()),
        }
        if spec.get("variant"):          # set when Alex approves an idea flagged as a possible duplicate
            key["variant"] = str(spec["variant"])
        return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]

    def find(self, spec: dict):
        return self.db.execute("SELECT * FROM hypotheses WHERE fingerprint=?",
                               (self.fingerprint(spec),)).fetchone()

    def similar(self, description: str, threshold: float = 0.85) -> list[sqlite3.Row]:
        """Cheap text-similarity check for near-duplicate ideas. Swap for
        embeddings once the LLM stage is plugged in."""
        rows = self.db.execute("SELECT * FROM hypotheses WHERE description IS NOT NULL").fetchall()
        d = description.lower()
        return [r for r in rows
                if difflib.SequenceMatcher(None, d, r["description"].lower()).ratio() >= threshold]

    # ----- lifecycle -----
    def register(self, spec: dict) -> int:
        existing = self.find(spec)
        if existing is not None:
            if existing["status"] == "error":   # code bug last time: allow a retry
                self.db.execute("DELETE FROM hypotheses WHERE id=?", (existing["id"],))
            else:
                raise DuplicateHypothesis(
                    f"already tested as #{existing['id']} '{existing['name']}' "
                    f"-> {existing['status']} ({existing['reason']})")
        cur = self.db.execute(
            """INSERT INTO hypotheses (fingerprint, name, family, market, timeframe,
               description, mechanism, source, spec_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (self.fingerprint(spec), spec["name"], spec.get("family"), spec.get("market"),
             spec.get("timeframe"), spec.get("description"), spec.get("mechanism"),
             spec.get("source"), json.dumps(spec, default=str), _now()))
        self.db.commit()
        return int(cur.lastrowid)

    def import_prior(self, name: str, family: str, market: str, timeframe: str,
                     description: str, reason: str, source: str, n_configs: int = 1,
                     direction: str = "", oos_ann_sharpe: float | None = None,
                     bars_per_year: float | None = None) -> int | None:
        """Record an idea that was tested outside edgehunt (e.g. in the lab
        project) so it counts as a trial and the agent won't rediscover it.
        Returns the new id, or None if it is already recorded."""
        spec = {"name": name, "family": family, "market": market, "timeframe": timeframe,
                "direction": direction, "description": description, "source": source,
                "grid": {"_prior": None}, "n_configs": n_configs}
        if self.find(spec) is not None:
            return None
        hid = self.register(spec)
        oos_sr = (oos_ann_sharpe / bars_per_year ** 0.5
                  if oos_ann_sharpe is not None and bars_per_year else None)
        self.finish(hid, "prior_rejected", reason, "prior", oos_sr=oos_sr,
                    metrics={"n_configs": n_configs, "imported": True,
                             **({"oos_ann_sharpe": oos_ann_sharpe} if oos_ann_sharpe is not None else {})})
        return hid

    def finish(self, hid: int, status: str, reason: str = "", failed_stage: str | None = None,
               oos_sr: float | None = None, oos_n: int | None = None, metrics: dict | None = None):
        self.db.execute(
            """UPDATE hypotheses SET status=?, reason=?, failed_stage=?, oos_sr=?, oos_n=?,
               metrics_json=?, finished_at=? WHERE id=?""",
            (status, reason, failed_stage, oos_sr, oos_n,
             json.dumps(metrics or {}, default=float), _now(), hid))
        self.db.commit()

    def get(self, hid: int):
        return self.db.execute("SELECT * FROM hypotheses WHERE id=?", (hid,)).fetchone()

    # ----- statistics inputs -----
    def trial_stats(self, exclude_id: int | None = None, annualised: bool = False) -> tuple[int, list[float]]:
        """(number of completed trials, their out-of-sample Sharpes).

        Per-bar Sharpes from different bar sizes aren't comparable, so with
        annualised=True each trial's annualised Sharpe is returned instead
        (taken from its stored metrics)."""
        q = (f"SELECT id, oos_sr, metrics_json FROM hypotheses "
             f"WHERE status IN ({','.join('?' * len(COUNTED))})")
        rows = [r for r in self.db.execute(q, COUNTED) if r["id"] != exclude_id]
        if not annualised:
            return len(rows), [r["oos_sr"] for r in rows if r["oos_sr"] is not None]
        srs = []
        for r in rows:
            m = json.loads(r["metrics_json"] or "{}")
            if m.get("oos_ann_sharpe") is not None:
                srs.append(float(m["oos_ann_sharpe"]))
        return len(rows), srs

    def trial_families(self, exclude_id: int | None = None) -> set[str]:
        """Distinct signal families among completed trials. Close variants of one idea share a family,
        so this is the number of genuinely different ideas tried (used as the effective trial count)."""
        q = (f"SELECT id, family, name FROM hypotheses WHERE status IN ({','.join('?' * len(COUNTED))})")
        out = set()
        for r in self.db.execute(q, COUNTED):
            if r["id"] != exclude_id:
                out.add(" ".join(str(r["family"] or r["name"] or "").lower().split()))
        return out

    # ----- holdout -----
    def holdout_accesses(self, hid: int | None = None) -> int:
        if hid is None:
            return self.db.execute("SELECT COUNT(*) FROM holdout_log").fetchone()[0]
        return self.db.execute("SELECT COUNT(*) FROM holdout_log WHERE hypothesis_id=?",
                               (hid,)).fetchone()[0]

    def log_holdout(self, hid: int, passed: bool, metrics: dict):
        self.db.execute("INSERT INTO holdout_log (hypothesis_id, accessed_at, passed, metrics_json) "
                        "VALUES (?,?,?,?)", (hid, _now(), int(passed), json.dumps(metrics, default=float)))
        self.db.commit()

    # ----- reporting -----
    def summary(self) -> list[dict]:
        rows = self.db.execute("SELECT id, name, status, failed_stage, reason, oos_sr "
                               "FROM hypotheses ORDER BY id").fetchall()
        return [dict(r) for r in rows]
