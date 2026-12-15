"""Proves the tester works on NQ-shaped intraday data before it is used on the real thing.

Scenario A - random-walk 15-minute bars on the real session clock (no edge anywhere): every
             strategy must fail, and a strategy that peeks one bar ahead must be caught.
Scenario B - the same, with a planted effect: the last half hour of the cash session drifts in
             the direction of the first half hour. The matching rule should pass research and
             the holdout; unrelated rules should still fail.
Then counts how often no-edge data wrongly passes (false positives).

Run:  python3 run_demo_nq.py
"""
import os
import tempfile

import numpy as np
import pandas as pd

from edgehunt import Criteria, Evaluator, Hypothesis, Registry, split_holdout
from edgehunt.nq import ASSETS, COST_POINTS, assemble, synthetic_base

DAYS = 252 * 8


def frame(seed: int, edge: float = 0.0, tf: str = "30m"):
    b, a = synthetic_base(DAYS, seed, edge)
    costs = pd.DataFrame({"nq": COST_POINTS["nq"] / b["close"], "spx": COST_POINTS["spx"] / b["spx_close"]})
    return assemble(b, a, tf), costs


def first_last(df, min_move):
    """Long/short the last half hour in the direction of the first half hour (30m bars)."""
    r = df["close"].pct_change()
    first = r.where(df["et_min"] == 570).groupby(df["session"]).transform("first")
    sig = np.sign(first).where(first.abs() >= min_move, 0.0)
    return pd.DataFrame({"nq": sig.where(df["et_min"] == 900, 0.0).fillna(0.0)})


def overnight_long(df, start_min):
    """Long from the cash close to the next 09:30 open."""
    on = (df["et_min"] >= start_min) | (df["et_min"] < 540)
    return pd.DataFrame({"nq": on.astype(float)})


def trend(df, lookback):
    sig = np.sign(df["close"] / df["close"].shift(int(lookback)) - 1)
    return pd.DataFrame({"nq": sig.fillna(0.0)})


def reversal(df, lookback):
    return -trend(df, lookback)


def peek(df, lookback):
    """Cheats: trades on the next bar's return."""
    return pd.DataFrame({"nq": np.sign(df["close"].shift(-1) / df["close"] - 1).fillna(0.0)})


TESTS = [
    ("first half hour -> last half hour", "intraday momentum", first_last, {"min_move": [0.0, 0.0005, 0.001]}),
    ("overnight long", "overnight premium", overnight_long, {"start_min": [930, 960]}),
    ("intraday trend", "trend", trend, {"lookback": [46, 230, 920]}),
    ("intraday reversal", "reversal", reversal, {"lookback": [2, 8, 46]}),
    ("peeks one bar ahead", "cheat", peek, {"lookback": [1]}),
]


def run(df, costs, tests, db, n_perm=500, verbose=True):
    ev = Evaluator(split_holdout(df, 0.2), Registry(db), criteria=Criteria(), n_perm=n_perm,
                   assets_map=dict(ASSETS), max_abs=1.0, market="SYN", cost_frame=costs)
    out = {}
    for name, fam, fn, grid in tests:
        h = Hypothesis(name=name, family=fam, market="SYN", timeframe="30m", direction="long-short",
                       description=name, mechanism="demo", source="demo", signal_fn=fn, grid=grid)
        res = ev.evaluate(h, verbose=verbose)
        final = res["status"]
        if final == "candidate":
            final = "validated" if ev.holdout(res["id"], h, verbose=verbose)["passed"] else "holdout_failed"
        out[name] = (final, res.get("stage"))
    return out


if __name__ == "__main__":
    tmp = tempfile.mkdtemp()
    print("=== Scenario A: no edge ===")
    df, costs = frame(1)
    a = run(df, costs, TESTS, os.path.join(tmp, "a.sqlite"))
    print("\n=== Scenario B: planted first->last half hour effect ===")
    df, costs = frame(1, edge=0.6)
    b = run(df, costs, TESTS[:4], os.path.join(tmp, "b.sqlite"))
    print("\n=== False positives on no-edge data ===")
    passes = n = 0
    for seed in range(2, 14):
        df, costs = frame(seed)
        r = run(df, costs, TESTS[:4], os.path.join(tmp, f"f{seed}.sqlite"), n_perm=200, verbose=False)
        n += len(r)
        passes += sum(v[0] in ("candidate", "validated") for v in r.values())
    print(f"{passes} of {n} no-edge tests passed (should be 0)")
    ok = (all(v[0] == "rejected" for v in a.values()) and a["peeks one bar ahead"][1] == "lookahead"
          and b["first half hour -> last half hour"][0] == "validated"
          and all(b[k][0] == "rejected" for k in list(b)[1:]) and passes == 0)
    print("\nDEMO " + ("OK: the tester rejects noise, catches the cheat and finds the planted edge"
                       if ok else "FAILED: look at the output above"))
