"""Proves the multi-market tester works before using it on real data.

Scenario A - 21 independent random walks (no edge anywhere): every strategy must
             fail, and a strategy that peeks one day ahead must be caught.
Scenario B - same markets, each with a slowly drifting expected return (a planted
             trend). Time-series momentum should pass research and the holdout.
Also measures how often the tester wrongly passes trend/reversal strategies on
no-edge data (false positives).

Run:  python3 run_demo_multi.py
"""
import os
import tempfile

import numpy as np
import pandas as pd

from edgehunt import Criteria, Evaluator, Hypothesis, Registry, split_holdout
from edgehunt.universe import ASSET_CLASS, COST_BPS, MULTI_MARKETS

ASSETS = {m: m for m in MULTI_MARKETS}
BPS = {m: COST_BPS[ASSET_CLASS[m]] for m in MULTI_MARKETS}
VOL = {"FX": 0.09, "COM": 0.25, "EQ": 0.18, "BOND": 0.05}


def make_universe(trend: float = 0.0, n: int = 252 * 16, seed: int = 1) -> pd.DataFrame:
    """Daily total-return indices. `trend` = strength of a persistent drift (AR(1), ~3-month
    half-life) as a multiple of each market's daily vol."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n, tz="UTC")
    cols = {}
    phi = 0.5 ** (1 / 63)
    for m in MULTI_MARKETS:
        sd = VOL[ASSET_CLASS[m]] / np.sqrt(252)
        e = rng.normal(0, sd, n)
        mu = np.zeros(n)
        z = rng.normal(0, 1, n) * np.sqrt(1 - phi ** 2)
        for t in range(1, n):
            mu[t] = phi * mu[t - 1] + z[t]
        r = e + trend * sd * mu
        cols[m] = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame(cols, index=idx)


def inv_vol(df, window=60):
    R = df[MULTI_MARKETS].pct_change()
    vol = R.rolling(window).std() * np.sqrt(252)
    return (0.10 / np.sqrt(len(MULTI_MARKETS))) / vol


def tsmom(df, lookback):
    sig = np.sign(df[MULTI_MARKETS] / df[MULTI_MARKETS].shift(lookback) - 1)
    return (sig * inv_vol(df)).clip(-3, 3).fillna(0.0)


def xs_momentum(df, lookback):
    ret = df[MULTI_MARKETS] / df[MULTI_MARKETS].shift(lookback) - 1
    rank = ret.rank(axis=1, pct=True)
    sig = (rank > 0.7).astype(float) - (rank < 0.3).astype(float)
    return (sig * inv_vol(df)).clip(-3, 3).fillna(0.0)


def reversal(df, lookback):
    return -tsmom(df, lookback)


def random_book(df, seed):
    rng = np.random.default_rng(10_000 + seed)
    sig = np.sign(rng.standard_normal((len(df) // 20 + 1, len(MULTI_MARKETS))))
    sig = np.repeat(sig, 20, axis=0)[: len(df)]
    return (pd.DataFrame(sig, index=df.index, columns=MULTI_MARKETS) * inv_vol(df)).clip(-3, 3).fillna(0)


def leaky(df, lookback):
    """BUG on purpose: uses tomorrow's return."""
    nxt = np.sign(df[MULTI_MARKETS].pct_change().shift(-1))
    return (nxt * inv_vol(df)).clip(-3, 3).fillna(0.0)


def hyps():
    c = dict(market="MULTI21", timeframe="1d", direction="long-short", source="demo")
    return [
        Hypothesis("Random book", "random", description="random signs", mechanism="none",
                   signal_fn=random_book, grid={"seed": list(range(10))}, **c),
        Hypothesis("TS momentum", "time-series momentum", description="sign of trailing return",
                   mechanism="trend", signal_fn=tsmom, grid={"lookback": [21, 63, 126, 252]}, **c),
        Hypothesis("XS momentum", "cross-sectional momentum", description="long winners short losers",
                   mechanism="relative strength", signal_fn=xs_momentum,
                   grid={"lookback": [63, 126, 252]}, **c),
        Hypothesis("Reversal", "time-series reversal", description="fade trailing return",
                   mechanism="overreaction", signal_fn=reversal, grid={"lookback": [5, 10, 21]}, **c),
        Hypothesis("Leaky", "leaky", description="peeks", mechanism="bug", signal_fn=leaky,
                   grid={"lookback": [1, 2]}, **c),
    ]


def evaluator(df, db, n_perm=500):
    return Evaluator(split_holdout(df, 0.2), Registry(db), criteria=Criteria(), n_perm=n_perm,
                     assets_map=ASSETS, asset_bps=BPS, max_abs=3.0, market="MULTI21")


def scenario(title, df):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    db = os.path.join(tempfile.mkdtemp(), "m.sqlite")
    ev = evaluator(df, db)
    for h in hyps():
        res = ev.evaluate(h)
        if res["status"] == "candidate":
            ev.holdout(res["id"], h)


def false_positives(n_worlds=12):
    passes = tested = 0
    for s in range(n_worlds):
        df = make_universe(0.0, seed=200 + s)
        for h in [x for x in hyps() if x.name in ("TS momentum", "XS momentum", "Reversal")]:
            db = os.path.join(tempfile.mkdtemp(), "m.sqlite")
            res = evaluator(df, db, n_perm=300).evaluate(h, verbose=False)
            tested += 1
            if res["status"] == "error":
                raise SystemExit(f"evaluation error: {res['reason']}")
            passes += res["status"] == "candidate"
    print(f"\nfalse positives: {passes}/{tested} no-edge strategies reached candidate status")


if __name__ == "__main__":
    scenario("SCENARIO A: 21 random walks, no edge", make_universe(0.0))
    scenario("SCENARIO B: planted slow trend in every market", make_universe(0.09, seed=7))
    false_positives()
