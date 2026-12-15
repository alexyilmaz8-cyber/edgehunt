"""Holdout tiers, fresh-data confirmation, fixed-checkpoint re-checks and paper-overlap flags.

Added 20 Nov 2026. Why, in short:

* The long-futures holdout (mid-2015 to Mar 2024) is no longer clean. Its outcome is written into
  the paper-reading prompt ("trend decayed after 2015"), one idea (#18) has already used it, and
  papers published after 2015 often used data from inside it. So a pass there is labelled
  "passed the seen holdout" (status validated_seen) and is checked automatically on the fresh,
  never-used data from April 2024 (data/fresh, see fresh.py). A fresh pass is "confirmed".
* The NQ, multi-market and gold holdouts are about 3 years. A strategy with a true Sharpe of 1.0
  fails a 3-year look about a third of the time from noise alone. So a failed look with a
  positive holdout Sharpe is "inconclusive", not "failed", and is looked at again at two fixed
  checkpoints (12 and 24 months of extra data). Re-checks use a stricter bar (PSR >= 0.975 instead
  of 0.90). Simulated (power_sim in the README): false passes for a no-edge idea go from 10.0% to
  about 10.6%, while a true Sharpe-1.0 edge passes 75% of the time instead of 68%.
* Holdout windows are pinned to dates (holdout_windows.json). Before this the cut was "the last
  20% of rows", so refreshing a data file would have moved old holdout bars into research.

Nothing here spends a look that was already spent, and nothing touches lab/forward/.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .backtest import asset_returns, held_matrix, net_returns
from .data import DataSplit
from .stats import annualise, probabilistic_sharpe, sharpe

PIN_FILE = "holdout_windows.json"
HOLDOUT_FRAC = 0.2
FIRST_PSR = 0.90          # unchanged first-look bar
RECHECK_PSR = 0.975       # stricter bar at each re-check
MIN_RETENTION = 0.50      # holdout Sharpe / research Sharpe, every look
CHECKPOINT_DAYS = (365, 730)
FRESH_MIN_COVERAGE = 0.60  # share of the strategy's recent gross exposure in markets with fresh data
SHORT_YEARS = 5.0          # a holdout shorter than this can be inconclusive

# status -> plain label, shared with the Research OS bridge
LABELS = {
    "confirmed": "confirmed on fresh data",
    "validated": "passed the holdout",
    "validated_seen": "passed the seen holdout",
    "inconclusive": "holdout inconclusive",
    "holdout_failed": "holdout failed",
    "fresh_failed": "failed fresh data",
}
NEW_STATUSES = ("validated_seen", "inconclusive", "confirmed", "fresh_failed")
PASSED = ("confirmed", "validated", "validated_seen")
SEEN = {"long"}            # universes whose holdout has been seen

SCHEMA = """
CREATE TABLE IF NOT EXISTS holdout_rechecks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    hypothesis_id INTEGER NOT NULL,
    kind          TEXT NOT NULL,        -- 'fresh' (first fresh look), 'holdout' or 'fresh' re-check
    checkpoint    INTEGER NOT NULL,     -- 0 = first fresh look, 1 and 2 = re-checks
    accessed_at   TEXT,
    passed        INTEGER,
    metrics_json  TEXT,
    UNIQUE (hypothesis_id, kind, checkpoint)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_schema(db):
    db.executescript(SCHEMA)
    db.commit()


# ------------------------------------------------------------------------------- pinned windows
def _pins(path: str = PIN_FILE) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def pinned_split(df: pd.DataFrame, universe: str, timeframe: str, path: str = PIN_FILE) -> DataSplit:
    """Research/holdout split with the holdout start pinned to a date. The first call for a
    universe and bar size pins it where the old 20%-of-rows rule put it, so existing results are
    unchanged; data added later extends the holdout instead of moving the cut."""
    key = f"{universe}:{timeframe}"
    pins = _pins(path)
    if key not in pins:
        cut = int(len(df) * (1 - HOLDOUT_FRAC))
        pins[key] = {"start": df.index[cut].isoformat(), "end": df.index[-1].isoformat(),
                     "pinned_at": _now(), "rule": "last 20% of rows when pinned"}
        with open(path, "w") as f:
            json.dump(pins, f, indent=1)
    start = pd.Timestamp(pins[key]["start"])
    idx = df.index
    if idx.tz is not None and start.tzinfo is None:
        start = start.tz_localize(idx.tz)
    elif idx.tz is None and start.tzinfo is not None:
        start = start.tz_convert(None)
    cut = int(idx.searchsorted(start))
    if not 0 < cut < len(df):
        raise ValueError(f"pinned holdout start {start} is outside the data for {key}")
    return DataSplit(full=df, cut=cut)


def pin_end(universe: str, timeframe: str, path: str = PIN_FILE) -> pd.Timestamp | None:
    p = _pins(path).get(f"{universe}:{timeframe}")
    return pd.Timestamp(p["end"]) if p else None


# ------------------------------------------------------------------------------- fresh data (long)
FRESH_DIR = "data/fresh"


def long_extended(timeframe: str) -> tuple[pd.DataFrame, pd.Timestamp]:
    """The long universe with the fresh April-2024-onwards data spliced on after the last
    pysystemtrade day. Prices are chained from fresh returns; markets with no fresh contract are
    empty after the splice (they then hold nothing). Returns (frame, first fresh bar)."""
    from .universe import LONG_DIR, LONG_NAMES, _weekly
    P = pd.read_csv(os.path.join(LONG_DIR, "universe_d1.csv"), index_col=0, parse_dates=True)
    P.index = P.index.tz_localize("UTC")
    names = [m for m in LONG_NAMES if m in P.columns]
    good = P[names].notna().mean(axis=1) >= 0.5
    splice = P.index[good.values][-1]
    F = pd.read_csv(os.path.join(FRESH_DIR, "prices_d1.csv"), index_col=0, parse_dates=True)
    F.index = F.index.tz_localize("UTC")
    FC = pd.read_csv(os.path.join(FRESH_DIR, "carry_d1.csv"), index_col=0, parse_dates=True)
    FC.index = FC.index.tz_localize("UTC")
    FR = F.pct_change(fill_method=None)
    FR = FR[FR.index > splice]
    new = pd.DataFrame(np.nan, index=FR.index, columns=P.columns)
    for m in F.columns:
        if m not in P.columns:
            continue
        last = P[m].loc[:splice].dropna()
        if last.empty:
            continue
        new[m] = last.iloc[-1] * (1 + FR[m].fillna(0)).cumprod()
        new.loc[FR[m].isna().cumprod().astype(bool), m] = np.nan     # no data yet at the start
        if f"{m}_carry" in P.columns and m in FC.columns:
            new[f"{m}_carry"] = FC[m].reindex(FR.index)
    X = pd.concat([P.loc[:splice], new])
    from .auxdata import join_aux, load_aux
    from .longaux import join_long_aux
    aux = load_aux()
    X = join_aux(X, aux.drop(columns=[c for c in ("silver_close",) if c in aux.columns]))
    X = join_long_aux(X)
    first = FR.index[0]
    if timeframe == "1w":
        X = _weekly(X)
        first = X.index[X.index >= first][0]          # first week made only of fresh days
    elif timeframe != "1d":
        raise ValueError(f"long universe supports 1d and 1w, not {timeframe}")
    return X, first


def fresh_markets() -> list[str]:
    try:
        return list(pd.read_csv(os.path.join(FRESH_DIR, "prices_d1.csv"), nrows=1, index_col=0).columns)
    except FileNotFoundError:
        return []


# ------------------------------------------------------------------------------- one look
def strategy_returns(ev, h, params: dict) -> tuple[pd.Series, np.ndarray, list[str]]:
    full = ev.split.full
    held, assets = held_matrix(full, h.signal_fn(full, **params), ev.assets_map, ev.max_abs)
    r = net_returns(held, asset_returns(full, assets, ev.assets_map), ev.cost_fn(full, assets))
    return pd.Series(r, index=full.index), held, assets


def window_metrics(r: pd.Series, bpy: float, research_sr: float) -> dict:
    x = r.to_numpy(dtype=float)
    sr = annualise(sharpe(x), bpy) if len(x) > 2 else 0.0
    eq = np.cumsum(x)
    dd = float(np.max(np.maximum.accumulate(eq) - eq)) if len(x) else 0.0
    return {"bars": int(len(x)), "years": round(len(x) / bpy, 2), "ann_sharpe": float(sr),
            "psr": float(probabilistic_sharpe(x, 0.0)) if len(x) > 2 else 0.0,
            "retention": float(sr / research_sr) if research_sr else 0.0,
            "max_dd": dd, "start": r.index[0].isoformat() if len(r) else None,
            "end": r.index[-1].isoformat() if len(r) else None}


def passes(m: dict, bar: float) -> bool:
    return m["psr"] >= bar and m["retention"] >= MIN_RETENTION


def first_look_status(universe: str, m: dict, passed: bool) -> str:
    """Status after the one holdout look (the pass rule itself is unchanged)."""
    if passed:
        return "validated_seen" if universe in SEEN else "validated"
    years = m.get("holdout_years") or (m.get("holdout_bars", 0) / max(m.get("bpy", 252), 1))
    if universe not in SEEN and years < SHORT_YEARS and m.get("holdout_ann_sharpe", 0) > 0:
        return "inconclusive"
    return "holdout_failed"


# ------------------------------------------------------------------------------- fresh look (long)
def coverage(held: np.ndarray, rets: np.ndarray, assets: list[str], idx: pd.DatetimeIndex,
             before: pd.Timestamp, have: set) -> float:
    """Share of the strategy's risk over the 3 years before `before` that sits in markets with
    fresh data. Risk = |position| x the market's trailing volatility, so a large notional
    position in a quiet short-dated bond does not swamp the measure."""
    vol = pd.DataFrame(rets).rolling(60, min_periods=20).std().to_numpy()
    risk = np.nan_to_num(np.abs(held) * vol)
    mask = (idx < before) & (idx >= before - pd.Timedelta(days=3 * 365))
    g = risk[mask]
    tot = g.sum()
    if tot <= 0:
        return 0.0
    keep = np.array([a in have for a in assets])
    return float(g[:, keep].sum() / tot)


def fresh_look(reg, hid: int, h, params: dict, research_sr: float, make_ev, timeframe: str,
               checkpoint: int = 0, verbose: bool = True) -> dict:
    """First fresh look (checkpoint 0) or a fresh re-check (1, 2) for a long-universe idea."""
    ensure_schema(reg.db)
    done = reg.db.execute("SELECT 1 FROM holdout_rechecks WHERE hypothesis_id=? AND kind='fresh' "
                          "AND checkpoint=?", (hid, checkpoint)).fetchone()
    if done:
        raise PermissionError(f"fresh look {checkpoint} already used for #{hid}")
    X, first = long_extended(timeframe)
    ev = make_ev(X, first)
    r, held, assets = strategy_returns(ev, h, params)
    rets = asset_returns(X, assets, ev.assets_map)
    cov = coverage(held, rets, assets, X.index, first, set(fresh_markets()))
    if cov < FRESH_MIN_COVERAGE:           # decided before any fresh result is computed
        note = (f"only {cov:.0%} of its recent risk is in markets with fresh data; "
                "not enough to judge, so no look is spent")
        if verbose:
            print(f"  fresh look not possible for #{hid}: {note}")
        return {"status": "no_fresh_coverage", "metrics": {"coverage": round(cov, 3), "note": note}}
    m = window_metrics(r[r.index >= first], ev.bpy, research_sr)
    m.update(coverage=round(cov, 3), checkpoint=checkpoint, bar=FIRST_PSR if checkpoint == 0 else RECHECK_PSR)
    ok = passes(m, m["bar"])
    reg.db.execute("INSERT INTO holdout_rechecks (hypothesis_id, kind, checkpoint, accessed_at, passed, "
                   "metrics_json) VALUES (?,?,?,?,?,?)",
                   (hid, "fresh", checkpoint, _now(), int(ok), json.dumps(m, default=float)))
    reg.db.commit()
    if ok:
        status = "confirmed"
    elif checkpoint == 0 and m["ann_sharpe"] <= 0:
        status = "fresh_failed"
    elif checkpoint >= len(CHECKPOINT_DAYS):
        status = "fresh_failed"
    else:
        status = "validated_seen"          # fresh result inconclusive: re-checked later
    _set_status(reg, hid, status, m, "fresh")
    if verbose:
        print(f"  fresh look {checkpoint}: Sharpe {m['ann_sharpe']:.2f} over {m['years']} yrs, "
              f"PSR {m['psr']:.3f}, retention {m['retention']:.2f}, coverage {cov:.0%} -> {LABELS.get(status, status)}")
    return {"status": status, "metrics": m}


def _set_status(reg, hid: int, status: str, m: dict, kind: str):
    row = reg.get(hid)
    metrics = json.loads(row["metrics_json"] or "{}")
    metrics.setdefault("looks", []).append({"kind": kind, **m})
    reason = {
        "confirmed": "passed the seen holdout and fresh data; paper trade next",
        "validated": "passed the holdout; paper trade next",
        "validated_seen": "passed the seen holdout; fresh data inconclusive, re-checked at fixed checkpoints",
        "inconclusive": "holdout inconclusive; re-checked at fixed checkpoints with a stricter bar",
        "fresh_failed": "passed the seen holdout, failed fresh data",
        "holdout_failed": "holdout failed after its re-checks",
    }.get(status, row["reason"])
    reason = f"{reason} (Sharpe {m['ann_sharpe']:.2f}, PSR {m['psr']:.2f}, retention {m['retention']:.2f})"
    reg.finish(hid, status, reason, None if status in PASSED else kind,
               oos_sr=row["oos_sr"], oos_n=row["oos_n"], metrics=metrics)


# ------------------------------------------------------------------------------- re-checks
def due_checkpoint(look_end: pd.Timestamp, data_end: pd.Timestamp, done: set) -> int | None:
    for k, days in enumerate(CHECKPOINT_DAYS, start=1):
        if k in done:
            continue
        return k if data_end >= look_end + pd.Timedelta(days=days) else None
    return None


def holdout_recheck(reg, hid: int, h, params: dict, research_sr: float, ev, checkpoint: int,
                    verbose: bool = True) -> dict:
    """Re-check an inconclusive short-holdout idea on the whole holdout so far (pinned start to
    the newest bar), at the stricter bar."""
    ensure_schema(reg.db)
    r, _, _ = strategy_returns(ev, h, params)
    m = window_metrics(r.iloc[ev.split.cut:], ev.bpy, research_sr)
    m.update(checkpoint=checkpoint, bar=RECHECK_PSR)
    ok = passes(m, RECHECK_PSR)
    reg.db.execute("INSERT INTO holdout_rechecks (hypothesis_id, kind, checkpoint, accessed_at, passed, "
                   "metrics_json) VALUES (?,?,?,?,?,?)",
                   (hid, "holdout", checkpoint, _now(), int(ok), json.dumps(m, default=float)))
    reg.db.commit()
    status = "validated" if ok else ("holdout_failed" if checkpoint >= len(CHECKPOINT_DAYS) else "inconclusive")
    _set_status(reg, hid, status, m, "holdout")
    if verbose:
        print(f"  holdout re-check {checkpoint}: Sharpe {m['ann_sharpe']:.2f} over {m['years']} yrs, "
              f"PSR {m['psr']:.3f} (bar {RECHECK_PSR}) -> {LABELS.get(status, status)}")
    return {"status": status, "metrics": m}


# ------------------------------------------------------------------------------- paper overlap
def paper_overlap(paper_year, holdout_start: pd.Timestamp | None, fresh_start: pd.Timestamp | None = None) -> list[str]:
    """Which locked periods the source paper's own data may reach into. A paper's sample usually
    ends a year or more before it is published, so a paper published after the year a period
    starts may have used data from inside it. A pass is then weaker evidence."""
    out = []
    try:
        y = int(paper_year)
    except (TypeError, ValueError):
        return out
    if holdout_start is not None and y > pd.Timestamp(holdout_start).year:
        out.append("holdout")
    if fresh_start is not None and y > pd.Timestamp(fresh_start).year:
        out.append("fresh")
    return out
