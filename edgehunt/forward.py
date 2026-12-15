"""Paper forward tests for strategies that passed (20 Nov 2026).

A forward test runs a passed strategy, frozen, on bars that did not exist when it passed: its
parameters, its code (by SHA-256) and its pass rule are fixed the moment it starts. Nothing is
traded. It moves forward only when new data arrives (prepare_nq.py, the multi build, or
edgehunt.fresh.build_fresh for long futures).

Rule, fixed in advance for every test:
  * planned length 365 days of new data;
  * "behind expectations" while the forward Sharpe is significantly below the research Sharpe
    (z = (forward SR - research SR) x sqrt(years) < -1.96), checked once 3 months have passed;
  * at the end: "in line with research" if forward Sharpe > 0 and z >= -1.96, else "below research".
  * Editing the strategy file invalidates the test (code changed).
A year is short: a forward test mainly catches strategies that are broken or decayed, not proof
of an edge. That proof is the research battery plus the holdout.

You can also choose to forward test any tested strategy that has code and frozen parameters
(21 Nov 2026), for example a real-but-small one: `python3 forward.py --start ID --universe long`
or the button on the Tests page. Same frozen rule. It is marked "chosen by you", keeps its
research verdict, and never counts as a pass: a good forward year is weak evidence on its own.

This is separate from the EMA forward test in lab/forward/, which this code never reads.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .holdout import PASSED, long_extended, pinned_split, strategy_returns, window_metrics

PLANNED_DAYS = 365
MIN_DAYS_FOR_TRACK = 91
Z_BAD = -1.96

SCHEMA = """
CREATE TABLE IF NOT EXISTS forward_tests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    hypothesis_id INTEGER UNIQUE NOT NULL,
    tier          TEXT,
    started_at    TEXT,
    start_after   TEXT,          -- only bars after this timestamp count
    params_json   TEXT,
    code_sha      TEXT,
    research_sharpe REAL,
    planned_days  INTEGER,
    rule_json     TEXT,
    status        TEXT,          -- waiting, on track, behind expectations, in line with research,
                                 -- below research, code changed, stopped by you
    updated_at    TEXT,
    metrics_json  TEXT,
    curve_json    TEXT
);
"""
RULE = {"planned_days": PLANNED_DAYS, "min_days_for_track": MIN_DAYS_FOR_TRACK, "z_bad": Z_BAD,
        "end_pass": "forward Sharpe > 0 and z >= -1.96"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_schema(db):
    db.executescript(SCHEMA)
    cols = {r[1] for r in db.execute("PRAGMA table_info(forward_tests)")}
    if "chosen" not in cols:                       # 21 Nov 2026: started by Alex, not by a pass
        db.execute("ALTER TABLE forward_tests ADD COLUMN chosen INTEGER DEFAULT 0")
    db.commit()


DONE = ("in line with research", "below research", "code changed", "stopped by you")


def code_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _frame(U, uname: str, tf: str):
    if uname == "long":
        X, _ = long_extended(tf)
        return X
    if uname == "gold":
        from .runner import bars_for
        return bars_for(tf)
    return U.load(tf)


def _module(idea_id: int, uname: str):
    import importlib
    import sys
    sub = "strategies" if uname == "gold" else f"strategies_{uname}"
    name = f"{sub}.idea_{idea_id:04d}"
    if name in sys.modules:
        del sys.modules[name]
    return importlib.import_module(name)


def _hyp(row, mod):
    from .pipeline import Hypothesis
    spec = json.loads(row["spec_json"])
    return Hypothesis(name=row["name"], family=row["family"], market=row["market"], timeframe=row["timeframe"],
                      direction=spec.get("direction", ""), description=row["description"] or "",
                      mechanism=row["mechanism"] or "", source=row["source"] or "", signal_fn=mod.signal,
                      grid=mod.GRID, variant=str(spec.get("variant", "") or ""))


def _begin(reg, uname: str, U, row, chosen: bool) -> dict:
    idea = reg.db.execute("SELECT id FROM ideas WHERE hypothesis_id=?", (row["id"],)).fetchone()
    m = json.loads(row["metrics_json"] or "{}")
    params = m.get("params") or m.get("final_params")
    if idea is None or params is None:
        return {"ok": False, "error": f"#{row['id']} has no strategy code or frozen parameters to run."}
    try:
        mod = _module(idea["id"], uname)
    except ImportError:
        return {"ok": False, "error": f"The strategy file for #{row['id']} (idea {idea['id']}) is missing."}
    df = _frame(U, uname, row["timeframe"])
    reg.db.execute(
        "INSERT INTO forward_tests (hypothesis_id, tier, started_at, start_after, params_json, code_sha, "
        "research_sharpe, planned_days, rule_json, status, updated_at, chosen) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (row["id"], row["status"], _now(), df.index[-1].isoformat(), json.dumps(params), code_sha(mod.__file__),
         m.get("oos_ann_sharpe"), PLANNED_DAYS, json.dumps(RULE), "waiting for new data", _now(), int(chosen)))
    reg.db.commit()
    return {"ok": True, "id": row["id"], "after": df.index[-1].isoformat()}


def start_new(reg, uname: str, U, verbose: bool = True) -> list[int]:
    """Start a forward test for every passed strategy that has none yet."""
    ensure_schema(reg.db)
    started = []
    q = f"SELECT * FROM hypotheses WHERE status IN ({','.join('?' * len(PASSED))})"
    for row in reg.db.execute(q, PASSED).fetchall():
        if reg.db.execute("SELECT 1 FROM forward_tests WHERE hypothesis_id=?", (row["id"],)).fetchone():
            continue
        r = _begin(reg, uname, U, row, chosen=False)
        if r["ok"]:
            started.append(row["id"])
            if verbose:
                print(f"[{uname}] forward test started for #{row['id']} {row['name'][:60]} after {r['after'][:10]}")
    return started


def start_chosen(reg, uname: str, U, hid: int) -> dict:
    """Alex chose to forward test #hid, whatever its verdict. Counts only bars after today's data."""
    ensure_schema(reg.db)
    row = reg.get(hid)
    if row is None:
        return {"ok": False, "error": f"No test #{hid} in {uname}."}
    if row["status"] == "prior_rejected":
        return {"ok": False, "error": f"#{hid} was tested before edgehunt existed and has no code here."}
    old = reg.db.execute("SELECT status FROM forward_tests WHERE hypothesis_id=?", (hid,)).fetchone()
    if old and old["status"] != "stopped by you":
        return {"ok": False, "error": f"#{hid} already has a forward test ({old['status']})."}
    if old:                                     # restarting after a stop: a new, later start
        reg.db.execute("DELETE FROM forward_tests WHERE hypothesis_id=?", (hid,))
    return _begin(reg, uname, U, row, chosen=True)


def stop(reg, hid: int) -> dict:
    ensure_schema(reg.db)
    cur = reg.db.execute("UPDATE forward_tests SET status='stopped by you', updated_at=? WHERE hypothesis_id=? "
                         "AND status NOT IN ('in line with research', 'below research')", (_now(), hid))
    reg.db.commit()
    return {"ok": bool(cur.rowcount)} if cur.rowcount else {"ok": False, "error": f"No running forward test for #{hid}."}


def update(reg, uname: str, U, verbose: bool = True) -> list[dict]:
    from .runner import make_evaluator
    ensure_schema(reg.db)
    out = []
    for ft in reg.db.execute(f"SELECT * FROM forward_tests WHERE status NOT IN ({','.join('?' * len(DONE))})",
                             DONE).fetchall():
        row = reg.get(ft["hypothesis_id"])
        idea = reg.db.execute("SELECT id FROM ideas WHERE hypothesis_id=?", (row["id"],)).fetchone()
        mod = _module(idea["id"], uname)
        if code_sha(mod.__file__) != ft["code_sha"]:
            reg.db.execute("UPDATE forward_tests SET status='code changed', updated_at=? WHERE id=?", (_now(), ft["id"]))
            reg.db.commit()
            continue
        tf = row["timeframe"]
        df = _frame(U, uname, tf)
        ev = make_evaluator(pinned_split(df, uname, tf), reg, None if uname == "gold" else U, 100)
        r, _, _ = strategy_returns(ev, _hyp(row, mod), json.loads(ft["params_json"]))
        after = pd.Timestamp(ft["start_after"])
        fr = r[r.index > after]
        status, m, curve = "waiting for new data", {}, []
        if len(fr) > 2:
            m = window_metrics(fr, ev.bpy, ft["research_sharpe"] or 0.0)
            days = (fr.index[-1] - after).days
            z = (m["ann_sharpe"] - (ft["research_sharpe"] or 0.0)) * np.sqrt(max(m["years"], 1e-9))
            m.update(days=days, z=float(z))
            if days >= ft["planned_days"]:
                status = "in line with research" if (m["ann_sharpe"] > 0 and z >= Z_BAD) else "below research"
            elif days >= MIN_DAYS_FOR_TRACK and z < Z_BAD:
                status = "behind expectations"
            else:
                status = "on track" if days >= MIN_DAYS_FOR_TRACK else "running"
            eq = fr.cumsum()
            step = max(1, len(eq) // 150)
            curve = [[t.date().isoformat(), round(float(v), 5)] for t, v in eq.iloc[::step].items()]
            if curve[-1][0] != eq.index[-1].date().isoformat():
                curve.append([eq.index[-1].date().isoformat(), round(float(eq.iloc[-1]), 5)])
        reg.db.execute("UPDATE forward_tests SET status=?, updated_at=?, metrics_json=?, curve_json=? WHERE id=?",
                       (status, _now(), json.dumps(m, default=float), json.dumps(curve), ft["id"]))
        reg.db.commit()
        out.append({"id": row["id"], "status": status, **m})
        if verbose:
            print(f"[{uname}] forward #{row['id']}: {status}" + (f", Sharpe {m['ann_sharpe']:.2f} over {m['days']} days" if m else ""))
    return out
