"""Pre-registered combination of the weak-but-real NQ effects (combo_nq_v1).

    python3 combo_nq.py --selftest     # plumbing check on unrelated, already-failed ideas
    python3 combo_nq.py --register     # freeze this file's hash (once)
    python3 combo_nq.py                # research period only; applies the research gate
    python3 combo_nq.py --holdout      # the ONE look at the locked holdout (only if the gate
                                       # passed; logged; refuses a second time)

The design below was frozen on 12 Nov 2026 before the combination was run on any period.
Changing a single line changes the file hash, and both the research run and the holdout look are
refused unless the hash matches the registered one (prereg/combo_nq_v1.json). Nothing new is
fitted: no extra grid, no optimiser, no in-sample weights.

DESIGN (combo_nq_v1)
Components: every idea tested on the NQ track up to 12 Nov 2026 (ideas #1-#52) whose own test gave
  a circular-shift permutation p <= 0.05 AND a positive walk-forward Sharpe after costs. The
  registry gives eight; the script checks the list below against the registry and stops if they
  differ. They are grouped into five sleeves by the market concept they trade:
    end_of_day_momentum   #2  last-half-hour momentum in large-move, short-gamma regimes (30m)
                          #43 first-to-last half-hour momentum on thin-opening-volume days (30m)
                          #46 penultimate-half-hour momentum into the final half hour (30m)
    european_open_drift   #1  long around the European open when implied vol is elevated (1h)
    reversal              #40 range-asymmetry contrarian, next session (30m)
                          #47 fade of jump-sized overnight gaps (30m)
    nq_spx_spread         #44 NQ-minus-S&P spread return predicts the next hours (1h)
    yield_gap             #18 proxy yield-gap valuation timing (1d)
Component returns: exactly what the tester computed, after costs, each component paying its own
  costs (no credit for positions that offset each other inside the book).
  - research period: the walk-forward out-of-sample returns (6 folds; in each fold the settings
    are the ones that did best on the earlier folds only)
  - holdout: the settings of the last walk-forward fold, frozen (the tester's own holdout rule)
  Bar returns are summed into one return per trading session (18:00 -> 17:00 New York).
Weights: equal risk, causal, nothing fitted.
  - sigma of a component on day t = standard deviation of all its daily returns up to day t-1
    (at least 252 sessions; before that the component is out)
  - inside a sleeve, weight proportional to 1/sigma, summing to 1
  - sigma of a sleeve = standard deviation of all the sleeve's daily returns up to day t-1 (at
    least 126 sessions); across sleeves, weight proportional to 1/sigma, summing to 1
  So the book's NQ position is never above 100% of capital. No leverage, no volatility target.
  The small turnover from weights drifting is not charged.
Periods: research = sessions before the earliest component's holdout start; holdout = sessions
  after the latest component's holdout start (the boundary session is in neither).
Beta-hedged series: book return minus beta x NQ daily return, beta estimated on research only.
  Diagnostic, no hedging cost charged.

PASS RULE (fixed in advance)
  1. Research gate: research-period Sharpe of the book >= 1.0 after costs. If not, the verdict
     is FAIL and the holdout is NOT opened (it stays unseen for these ideas).
  2. Holdout, the tester's standard rule: probabilistic Sharpe (true Sharpe > 0) >= 0.90 AND
     holdout Sharpe >= 50% of the research Sharpe.
  3. The beta-hedged holdout series must also have probabilistic Sharpe >= 0.90.
  PASS = 1 and 2 and 3. Anything else is a fail. A pass means forward paper trading next.

CAVEATS RECORDED IN ADVANCE
  - The components were chosen BECAUSE they did well on the research period, so the research
    Sharpe of the book is biased upward. Only the holdout is a test.
  - The 0.05 threshold and the grouping into sleeves were decided after seeing each component's
    own result (not the combination's).
  - The holdout is about 3.2 years: a true Sharpe of 1.0 clears the 0.90 probability bar only
    about 70% of the time, and less with condition 3 on top.
  - Known about the holdout before this was written: NQ buy-and-hold Sharpe 0.94, overnight
    returns +14.9% a year against +3.7% in regular hours. That favours the long-only
    European-open sleeve, which is why condition 3 exists.
  - The combination is recorded as one more trial in the NQ registry whatever the outcome.
"""
import argparse
import hashlib
import importlib
import json
import os
import sqlite3
import sys
from datetime import datetime

import numpy as np
import pandas as pd

SLEEVES = {
    "end_of_day_momentum": [2, 43, 46],
    "european_open_drift": [1],
    "reversal": [40, 47],
    "nq_spx_spread": [44],
    "yield_gap": [18],
}
SELFTEST_SLEEVES = {"daily": [12, 14], "intraday_30m": [41, 52], "intraday_1h": [45]}   # unrelated, already failed
MAX_IDEA_ID = 52
P_MAX = 0.05
MIN_DAYS_COMPONENT = 252
MIN_DAYS_SLEEVE = 126
GATE_SHARPE = 1.0
MIN_PSR = 0.90
MIN_RETENTION = 0.50
DB = "rdta_nq.sqlite"
PREREG = "prereg/combo_nq_v1.json"
LOOKS = "prereg/combo_nq_looks.jsonl"
RESEARCH_OUT = "prereg/combo_nq_v1_research.json"
NAME = "combo_nq_v1: equal-risk combination of the 8 NQ ideas with permutation p <= 0.05"


def file_hash() -> str:
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def selected_from_registry() -> dict:
    """{idea id: final walk-forward settings} for every tested idea meeting the selection rule."""
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    out = {}
    q = ("SELECT i.id, h.metrics_json FROM ideas i JOIN hypotheses h ON h.id = i.hypothesis_id "
         "WHERE i.status = 'tested' AND i.id <= ?")
    for iid, mj in db.execute(q, (MAX_IDEA_ID,)):
        m = json.loads(mj or "{}")
        if m.get("perm_p") is not None and m["perm_p"] <= P_MAX and m.get("oos_ann_sharpe", 0) > 0:
            out[iid] = m["final_params"]
    return out


def component(idea_id: int, with_holdout: bool, expect_params: dict | None):
    """Daily net returns of one idea: walk-forward out-of-sample in research and, only when
    asked, the frozen last-fold settings on the holdout. Returns (research, holdout or None,
    first holdout session date)."""
    from edgehunt.backtest import asset_returns, held_matrix, net_returns
    from edgehunt.data import split_holdout
    from edgehunt.nq import ASSETS, load_nq, nq_costs, session_date
    from edgehunt.validation import walk_forward

    mod = importlib.import_module(f"strategies_nq.idea_{idea_id:04d}")
    df = load_nq(mod.TIMEFRAME)
    split = split_holdout(df, 0.2)
    K = nq_costs()

    def cost(d, assets):
        k = K[assets].reindex(K.index.union(d.index)).ffill()
        return k.reindex(d.index).bfill().to_numpy(dtype=float)

    def sessions(idx):
        return idx.tz_localize(None).normalize() if mod.TIMEFRAME in ("1d", "1w") else session_date(idx)

    wf = walk_forward(split.research, mod.signal, mod.GRID, cost, 6, assets_map=ASSETS, max_abs=1.0)
    params = wf.fold_params[-1]
    if expect_params is not None and {k: float(v) for k, v in params.items()} != \
            {k: float(v) for k, v in expect_params.items()}:
        sys.exit(f"idea #{idea_id}: last-fold settings {params} differ from the registry's {expect_params}")
    res = pd.Series(wf.oos_ret, index=sessions(wf.oos_index)).groupby(level=0).sum()
    ho_start = sessions(pd.DatetimeIndex([split.holdout_start]))[0]
    ho = None
    if with_holdout:
        full, cut = split.full, split.cut
        held, assets = held_matrix(full, mod.signal(full, **params), ASSETS, 1.0)
        net = net_returns(held[cut:], asset_returns(full, assets, ASSETS)[cut:], cost(full, assets)[cut:])
        ho = pd.Series(net, index=sessions(full.index[cut:])).groupby(level=0).sum()
    return res, ho, ho_start


def build_book(R: pd.DataFrame, sleeves: dict) -> tuple[pd.Series, pd.DataFrame]:
    """Equal-risk book from a frame of component daily returns (NaN before a component starts).
    Every weight on day t uses returns up to day t-1 only."""
    S = {}
    for name, ids in sleeves.items():
        r = R[ids]
        sig = r.expanding(MIN_DAYS_COMPONENT).std().shift(1)
        inv = (1.0 / sig).where(sig > 0)
        w = inv.div(inv.sum(axis=1), axis=0)
        S[name] = (w * r).sum(axis=1, min_count=1).where(w.notna().any(axis=1))
    S = pd.DataFrame(S)
    sig = S.expanding(MIN_DAYS_SLEEVE).std().shift(1)
    inv = (1.0 / sig).where(sig > 0)
    W = inv.div(inv.sum(axis=1), axis=0)
    book = (W * S).sum(axis=1, min_count=1).where(W.notna().any(axis=1))
    return book.dropna(), S


def stats(r: pd.Series) -> dict:
    from edgehunt.stats import probabilistic_sharpe
    r = r.dropna()
    if len(r) < 30 or r.std() == 0:
        return {"sharpe": float("nan"), "psr": float("nan"), "days": int(len(r))}
    eq = r.cumsum()
    return {"sharpe": round(float(r.mean() / r.std() * np.sqrt(252)), 2),
            "ret_pa": round(float(r.mean() * 252 * 100), 2), "vol_pa": round(float(r.std() * np.sqrt(252) * 100), 2),
            "max_dd": round(float((eq.cummax() - eq).max() * 100), 2),
            "psr": round(float(probabilistic_sharpe(r.to_numpy(), 0.0)), 3),
            "years": round(len(r) / 252, 1), "days": int(len(r))}


def run(sleeves: dict, with_holdout: bool, expect: dict | None) -> dict:
    from edgehunt.nq import load_nq
    ids = [i for v in sleeves.values() for i in v]
    res, ho, starts = {}, {}, {}
    for i in ids:
        res[i], ho[i], starts[i] = component(i, with_holdout, None if expect is None else expect[i])
        print(f"  component #{i}: {len(res[i])} research sessions from {res[i].index[0].date()}")
    res_end, ho_begin = min(starts.values()), max(starts.values())
    R = pd.DataFrame(res)
    if with_holdout:
        R = pd.concat([R, pd.DataFrame(ho)]).groupby(level=0).sum(min_count=1)
    R = R.sort_index()
    book, S = build_book(R, sleeves)
    d = load_nq("1d")["close"].pct_change()
    nq = pd.Series(d.to_numpy(), index=d.index.tz_localize(None)).reindex(book.index).fillna(0.0)
    in_res = book.index < res_end
    beta = float(np.cov(book[in_res], nq[in_res])[0, 1] / np.var(nq[in_res], ddof=1))
    hedged = book - beta * nq
    out = {"beta_to_nq": round(beta, 3), "research_end": str(res_end.date()),
           "holdout_start": str(ho_begin.date()),
           "research": {"book": stats(book[in_res]), "book_beta_hedged": stats(hedged[in_res]),
                        "nq_buy_and_hold": stats(nq[in_res]),
                        **{f"sleeve {n}": stats(S[n].reindex(book.index)[in_res]) for n in sleeves}},
           "sleeve_correlations_research": S.reindex(book.index)[in_res].corr().round(2).to_dict()}
    if with_holdout:
        in_ho = book.index > ho_begin
        out["holdout"] = {"book": stats(book[in_ho]), "book_beta_hedged": stats(hedged[in_ho]),
                          "nq_buy_and_hold": stats(nq[in_ho]),
                          **{f"sleeve {n}": stats(S[n].reindex(book.index)[in_ho]) for n in sleeves}}
    return out


def show(out: dict):
    for period in ("research", "holdout"):
        if period not in out:
            continue
        print(f"\n{period.upper()}  ({out['research_end'] if period == 'research' else out['holdout_start']})")
        for k, s in out[period].items():
            print(f"  {k:<28} Sharpe {s['sharpe']:+.2f}  PSR {s['psr']:.3f}  return {s.get('ret_pa', float('nan')):+.2f}%/yr  "
                  f"vol {s.get('vol_pa', float('nan')):.2f}%  max DD {s.get('max_dd', float('nan')):.2f}%  {s.get('years', 0)} yrs")
    print(f"\nbeta of the book to NQ (research): {out['beta_to_nq']}")
    c = pd.DataFrame(out["sleeve_correlations_research"])
    print("sleeve correlations (research):\n" + c.to_string())


def record(status: str, reason: str, out: dict, stage: str | None, holdout_passed: bool | None):
    """One counted trial in the NQ registry (and the holdout look, if one was taken)."""
    from edgehunt.registry import DuplicateHypothesis, Registry
    reg = Registry(DB)
    spec = {"name": NAME, "family": "signal combination", "market": "NQ", "timeframe": "1d",
            "direction": "long-short", "description": "equal-risk combination of ideas "
            + ", ".join(f"#{i}" for v in SLEEVES.values() for i in v) + " in five concept sleeves",
            "mechanism": "diversification across weak, distinct intraday and daily effects",
            "source": "combo_nq.py " + file_hash()[:12], "grid": {"_combo_v1": None}}
    try:
        hid = reg.register(spec)
    except DuplicateHypothesis:
        hid = reg.find(spec)["id"]
    sr = out["research"]["book"]["sharpe"]
    metrics = {"oos_ann_sharpe": sr, "n_configs": 1, "combo": out}
    days = out["research"]["book"]["days"]
    reg.finish(hid, status, reason, stage, oos_sr=sr / np.sqrt(252), oos_n=days, metrics=metrics)
    if holdout_passed is not None:
        reg.log_holdout(hid, holdout_passed, out["holdout"])
    return hid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        # Runs both code paths, including the holdout arithmetic, on ideas that are not part of
        # the combination, and prints no performance figure.
        out = run(SELFTEST_SLEEVES, with_holdout=True, expect=None)
        b, h = out["research"]["book"], out["holdout"]["book"]
        assert np.isfinite(b["sharpe"]) and b["days"] > 1500 and np.isfinite(h["sharpe"]) and h["days"] > 500
        print(f"selftest ok: {b['days']} research and {h['days']} holdout sessions, both code paths run "
              f"(no results of the unrelated test ideas are shown)")
        return
    if a.register:
        if os.path.exists(PREREG):
            sys.exit(f"{PREREG} already exists")
        os.makedirs("prereg", exist_ok=True)
        json.dump({"name": "combo_nq_v1", "sha256": file_hash(), "registered": datetime.now().isoformat()},
                  open(PREREG, "w"), indent=1)
        print("registered", file_hash())
        return
    if not os.path.exists(PREREG):
        sys.exit("not registered yet: python3 combo_nq.py --register")
    if json.load(open(PREREG))["sha256"] != file_hash():
        sys.exit("combo_nq.py changed since registration: refused")
    sel = selected_from_registry()
    ids = sorted(i for v in SLEEVES.values() for i in v)
    if sorted(sel) != ids:
        sys.exit(f"selection rule gives {sorted(sel)} but the frozen list is {ids}")
    looked = os.path.exists(LOOKS) and len(open(LOOKS).read().strip()) > 0
    if a.holdout and looked:
        sys.exit("the holdout look has already been taken (see " + LOOKS + "): refused")

    out = run(SLEEVES, with_holdout=a.holdout, expect=sel)
    show(out)
    sr = out["research"]["book"]["sharpe"]
    gate = sr >= GATE_SHARPE
    if not a.holdout:
        json.dump({"when": datetime.now().isoformat(), "sha256": file_hash(), "results": out},
                  open(RESEARCH_OUT, "w"), indent=1)
        if gate:
            print(f"\nResearch gate PASSED (Sharpe {sr:.2f} >= {GATE_SHARPE}). The holdout has not been "
                  f"opened: python3 combo_nq.py --holdout takes the one look.")
        else:
            reason = (f"research Sharpe {sr:.2f} < {GATE_SHARPE} (gate); holdout not opened")
            record("rejected", reason, out, "performance", None)
            print(f"\nVerdict: FAIL at the research gate ({reason}). Recorded as a trial.")
        return
    if not gate:
        sys.exit(f"research gate not passed (Sharpe {sr:.2f}): the holdout stays closed")
    h, hh = out["holdout"]["book"], out["holdout"]["book_beta_hedged"]
    retention = h["sharpe"] / sr if sr else 0.0
    c2 = h["psr"] >= MIN_PSR and retention >= MIN_RETENTION
    c3 = hh["psr"] >= MIN_PSR
    passed = bool(c2 and c3)
    verdict = "PASS" if passed else "FAIL"
    reason = (f"holdout Sharpe {h['sharpe']:.2f} (PSR {h['psr']:.3f}, retention {retention:.2f}); "
              f"beta-hedged holdout Sharpe {hh['sharpe']:.2f} (PSR {hh['psr']:.3f})")
    with open(LOOKS, "a") as fh:
        fh.write(json.dumps({"when": datetime.now().isoformat(), "sha256": file_hash(),
                             "verdict": verdict, "reason": reason, "results": out}) + "\n")
    record("validated" if passed else "holdout_failed", reason, out, None if passed else "holdout", passed)
    print(f"\nVerdict: {verdict}. {reason}")
    print("Condition 2 (PSR >= 0.90 and retention >= 0.5): " + ("met" if c2 else "not met")
          + "; condition 3 (beta-hedged PSR >= 0.90): " + ("met" if c3 else "not met"))


if __name__ == "__main__":
    main()
