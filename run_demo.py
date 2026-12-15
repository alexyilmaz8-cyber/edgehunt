"""Proves the harness works before any real money-shaped hopes go near it.

Scenario A - pure random walk (no edge exists).
    Every strategy should be rejected, and the lookahead bug must be caught.
Scenario B - same, but with a small amount of momentum planted in returns.
    The momentum strategy should pass research AND the locked holdout.

Run:  python run_demo.py
"""
import os

import numpy as np
import pandas as pd

from edgehunt import Criteria, Evaluator, Hypothesis, Registry, split_holdout

BPY = 252          # daily bars
COST_BPS = 1.0     # per unit of position change


# ------------------------------------------------------------------ synthetic data
def make_prices(n=252 * 25, phi=0.0, vol=0.01, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n) * vol
    r = np.empty(n)
    r[0] = e[0]
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]     # phi > 0 plants momentum
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2000-01-03", periods=n, tz="UTC")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)


# ------------------------------------------------------------------ signal functions
def random_signal(df, seed, hold):
    """Pure noise: random long/short, flipping every `hold` bars."""
    # offset keeps these seeds clear of the ones used to generate the demo prices
    z = np.random.default_rng(10_000 + seed).standard_normal(len(df) // hold + 1)
    return pd.Series(np.repeat(np.sign(z), hold)[: len(df)], index=df.index)


def sma_cross(df, fast, slow):
    c = df["close"]
    return np.sign(c.rolling(fast).mean() - c.rolling(slow).mean()).fillna(0)


def momentum(df, lookback):
    return np.sign(df["close"].pct_change(lookback)).fillna(0)


def mean_reversion(df, lookback, z):
    c = df["close"]
    zs = (c - c.rolling(lookback).mean()) / c.rolling(lookback).std()
    return (-np.sign(zs) * (zs.abs() > z)).fillna(0)


def leaky_signal(df, lookback):
    """BUG on purpose: uses tomorrow's return. Must be caught."""
    return np.sign(df["close"].pct_change(lookback).shift(-1)).fillna(0)


def hyps(market):
    common = dict(market=market, timeframe="1d", direction="long-short", source="demo")
    return [
        Hypothesis("Random noise", "random", description="random long/short positions",
                   mechanism="none (negative control)", signal_fn=random_signal,
                   grid={"seed": list(range(20)), "hold": [1, 5, 20]}, **common),
        Hypothesis("SMA crossover", "trend sma cross",
                   description="long when fast SMA above slow SMA, else short",
                   mechanism="slow diffusion of information", signal_fn=sma_cross,
                   grid={"fast": [5, 10, 20], "slow": [50, 100, 200]}, **common),
        Hypothesis("Short-term momentum", "time-series momentum",
                   description="sign of the trailing N-day return",
                   mechanism="underreaction to news", signal_fn=momentum,
                   grid={"lookback": [1, 2, 3, 5]}, **common),
        Hypothesis("Z-score reversion", "mean reversion zscore",
                   description="fade moves beyond z standard deviations from rolling mean",
                   mechanism="liquidity provision", signal_fn=mean_reversion,
                   grid={"lookback": [10, 20, 50], "z": [1.0, 1.5, 2.0]}, **common),
        Hypothesis("Leaky momentum", "leaky momentum",
                   description="momentum with an accidental future peek",
                   mechanism="bug", signal_fn=leaky_signal,
                   grid={"lookback": [1, 5]}, **common),
    ]


def scenario(title, df, db, market):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    if os.path.exists(db):
        os.remove(db)
    split = split_holdout(df, 0.2)
    print(split.describe())
    reg = Registry(db)
    ev = Evaluator(split, reg, cost_bps=COST_BPS, bars_per_year=BPY, criteria=Criteria(),
                   n_perm=1000)
    hs = hyps(market)
    results = [ev.evaluate(h) for h in hs]

    print("\n-- re-submitting an already tested idea --")
    ev.evaluate(hs[1])

    for res, h in zip(results, hs):
        if res["status"] == "candidate":
            ev.holdout(res["id"], h)
            try:
                ev.holdout(res["id"], h)
            except PermissionError as e:
                print(f"[blocked] second holdout look refused: {e}")

    print("\n-- registry --")
    for row in reg.summary():
        sr = "" if row["oos_sr"] is None else f"{row['oos_sr'] * np.sqrt(BPY):6.2f}"
        print(f"#{row['id']:<3}{row['name']:<22}{row['status']:<16}{sr:>7}  {row['failed_stage'] or ''}")
    return reg


if __name__ == "__main__":
    scenario("SCENARIO A: random walk, no edge exists", make_prices(phi=0.0), "demo_null.sqlite", "SYNTH-NULL")
    scenario("SCENARIO B: momentum planted (phi=0.08)", make_prices(phi=0.08, seed=7), "demo_edge.sqlite", "SYNTH-EDGE")
