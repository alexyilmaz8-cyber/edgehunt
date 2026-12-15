"""Pre-registered signal combination (combo_v1), judged on fresh data nobody has seen.

    python3 combo.py               # research (1980-2015) + seen holdout (2015-2024) only
    python3 combo.py --fresh       # the ONE look at Apr 2024 - Oct 2026 (logged; refuses twice)

The design below was frozen on 3 Nov 2026, before any of it was run on any period. Changing a
single line changes the file hash, and the fresh look is refused unless the hash matches the
registered one (prereg/combo_v1.json). Nothing is fitted: no grid, no optimiser, no
in-sample weights. Forecast scaling is causal (expanding mean of past |forecast|).

DESIGN (combo_v1)
Universe: the 26 markets with clean fresh data (equity indices sp500 nasdaq nikkei; FX gbp jpy
  cad chf aud eur; metals gold silver copper plat pallad; energy crude_w heatoil gasoiline;
  ags corn soybean soyoil soymeal coffee; bonds us2 us5 us10 us20).
Sleeves, each a per-market forecast capped at +-20 (average |forecast| scaled to 10):
  1. trend: mean of three EWMA crossovers (16/64, 32/128, 64/256 days) on log price, divided by
     daily return volatility
  2. carry: 60-day EWMA of annualised carry divided by annualised volatility. Bond carry =
     Treasury yield minus 3-month T-bill (10y yield for us10/us20, 2y for us2/us5), lagged a day.
  3. basis-momentum: 63-day change in the 20-day EWMA of carry, divided by annualised vol
Combined forecast = equal-weight mean of the three (of those available).
Position = forecast/10 x (class risk budget / n markets in class) x 0.10 / annualised vol;
  6 classes with equal risk; the book is rescaled to 10% vol with trailing 256-day realised vol
  of the unscaled book (lagged; clipped 0.5-5); |position| <= 3; rebalanced weekly (Fridays).
Costs: per market per day (pysystemtrade estimates; fresh period uses each market's March 2024
  cost) charged on every change in position.
Volatility: 35-day EWMA of daily returns, x sqrt(256).

PASS RULE (fixed in advance): fresh-period Sharpe >= 0.5 net of costs AND probabilistic Sharpe
  (SR > 0) >= 0.90 AND research-period Sharpe >= 0.8. Anything else is a fail.
Caveat recorded in advance: trend and carry were chosen knowing they did best on 1980-2015 and
  that trend+carry did poorly on 2015-2024, so only the fresh period is an unbiased test, and
  2.6 years is short: a true Sharpe of 0.5 fails the PSR bar about half the time.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

MARKETS = {
    "Equity": ["sp500", "nasdaq", "nikkei"],
    "FX": ["gbp", "jpy", "cad", "chf", "aud", "eur"],
    "Metals": ["gold", "silver", "copper", "plat", "pallad"],
    "Energy": ["crude_w", "heatoil", "gasoiline"],
    "Ags": ["corn", "soybean", "soyoil", "soymeal", "coffee"],
    "Bond": ["us2", "us5", "us10", "us20"],
}
ALL = [m for v in MARKETS.values() for m in v]
CLASS = {m: c for c, v in MARKETS.items() for m in v}
BOND_YIELD = {"us2": "DGS2", "us5": "DGS2", "us10": "DGS10", "us20": "DGS10"}
SPLICE = pd.Timestamp("2024-03-28")      # last pysystemtrade day; fresh returns after it
RESEARCH_END = pd.Timestamp("2015-05-22")
FRESH_START = pd.Timestamp("2024-04-01")
VOL_TARGET = 0.10
PREREG = "prereg/combo_v1.json"
LOOKS = "prereg/fresh_looks.jsonl"


# ------------------------------------------------------------------------------- data
def _fred(sid: str) -> pd.Series:
    d = pd.read_csv(f"data/aux/fred_{sid}.csv")
    s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0]))
    return s.dropna()


def load(include_fresh: bool):
    from edgehunt.universe import load_long, long_costs
    L = load_long(with_aux=False)
    L.index = L.index.tz_localize(None)
    K = long_costs()
    K.index = K.index.tz_localize(None)
    R = L[ALL].pct_change().loc[:SPLICE]
    C = L[[f"{m}_carry" for m in ALL]].rename(columns=lambda c: c[:-6]).loc[:SPLICE]
    cost = K[ALL].loc[:SPLICE]
    if include_fresh:
        P = pd.read_csv("data/fresh/prices_d1.csv", index_col=0, parse_dates=True)[ALL]
        FC = pd.read_csv("data/fresh/carry_d1.csv", index_col=0, parse_dates=True)
        FR = P.pct_change().loc[SPLICE + pd.Timedelta(days=1):]
        R = pd.concat([R, FR])
        C = pd.concat([C, FC.reindex(columns=ALL).loc[FR.index[0]:]])
        cost = pd.concat([cost, pd.DataFrame([cost.iloc[-1].values] * len(FR), index=FR.index,
                                             columns=ALL)])
    R = R.sort_index()
    C = C.reindex(R.index)
    cost = cost.reindex(R.index).ffill()
    tb = _fred("DTB3")
    for m, sid in BOND_YIELD.items():          # bond carry: yield minus bill, lagged one day
        y = _fred(sid)
        spread = ((y - tb.reindex(y.index).ffill()) / 100).reindex(R.index.union(y.index)).ffill()
        C[m] = spread.reindex(R.index).shift(1)
    return R, C, cost


# ------------------------------------------------------------------------------- signals
def _scale(raw: pd.DataFrame) -> pd.DataFrame:
    """Scale so the average |forecast| is 10, using only past values (pooled across markets)."""
    a = raw.abs().stack()
    mean_abs = a.groupby(level=0).mean().expanding(min_periods=256).mean().shift(1)
    return raw.mul(10 / mean_abs, axis=0).clip(-20, 20)


def forecasts(R: pd.DataFrame, C: pd.DataFrame) -> dict:
    vol_d = R.ewm(span=35, min_periods=35).std()
    vol_a = vol_d * np.sqrt(256)
    logp = np.log1p(R.fillna(0)).cumsum().where(R.notna().cumsum() > 0)
    tr = []
    for f, s in ((16, 64), (32, 128), (64, 256)):
        raw = (logp.ewm(span=f, min_periods=s).mean() - logp.ewm(span=s, min_periods=s).mean()) / vol_d
        tr.append(_scale(raw))
    trend = sum(t.fillna(0) for t in tr) / 3
    trend = trend.where(tr[-1].notna())
    fresh_c = C.ffill(limit=10).notna()          # no stale carry: drop after 10 days without data
    carry = _scale((C.ewm(span=60, min_periods=20).mean() / vol_a).where(fresh_c))
    c20 = C.ewm(span=20, min_periods=20).mean().where(fresh_c)
    basis = _scale((c20 - c20.shift(63)) / vol_a)
    return {"trend": trend, "carry": carry, "basis_mom": basis, "vol_a": vol_a}


def positions(fc: pd.DataFrame, vol_a: pd.DataFrame) -> pd.DataFrame:
    live = fc.notna() & vol_a.notna()
    n_class = pd.DataFrame({c: live[v].sum(axis=1) for c, v in MARKETS.items()})
    n_cls_live = (n_class > 0).sum(axis=1).replace(0, np.nan)
    w = pd.DataFrame({m: 1 / n_cls_live / n_class[CLASS[m]].replace(0, np.nan) for m in ALL})
    pos = (fc / 10) * w * VOL_TARGET / vol_a
    return pos.where(live, 0).fillna(0)


def book(R, pos_raw, cost, weekly=True):
    """Scale to 10% vol on trailing realised vol, rebalance weekly, cap, and net costs."""
    gross_unscaled = (pos_raw.shift(1) * R).sum(axis=1)
    rv = gross_unscaled.rolling(256, min_periods=128).std().shift(1) * np.sqrt(256)
    k = (VOL_TARGET / rv).clip(0.5, 5).fillna(1.0)
    pos = pos_raw.mul(k, axis=0).clip(-3, 3)
    if weekly:
        fri = pos.index.dayofweek == 4
        pos = pos.where(pd.Series(fri, index=pos.index), np.nan).ffill().fillna(0)
    held = pos.shift(1).fillna(0)                       # decided at close t, held t -> t+1
    gross = (held * R.fillna(0)).sum(axis=1)
    tc = (pos.diff().abs().fillna(pos.abs()) * cost / 1e4).sum(axis=1).shift(1).fillna(0)
    return gross - tc, pos


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20 or r.std() == 0:
        return {}
    sr_d = r.mean() / r.std()
    n = len(r)
    sk, ku = r.skew(), r.kurt() + 3
    from scipy.stats import norm
    psr = norm.cdf(sr_d * np.sqrt(n - 1) / np.sqrt(1 - sk * sr_d + (ku - 1) / 4 * sr_d ** 2))
    eq = r.cumsum()
    return {"sharpe": round(sr_d * np.sqrt(256), 2), "ret_pa": round(r.mean() * 256 * 100, 1),
            "vol_pa": round(r.std() * np.sqrt(256) * 100, 1),
            "max_dd": round((eq.cummax() - eq).max() * 100, 1), "psr": round(float(psr), 3),
            "years": round(n / 256, 1)}


# ------------------------------------------------------------------------------- run
def run(include_fresh: bool):
    R, C, cost = load(include_fresh)
    F = forecasts(R, C)
    sleeves = ("trend", "carry", "basis_mom")
    comb = sum(F[s].fillna(0) for s in sleeves) / sum(F[s].notna().astype(float) for s in sleeves).replace(0, np.nan)
    out = {}
    for name, fc in [("combo", comb)] + [(s, F[s]) for s in sleeves]:
        net, pos = book(R, positions(fc, F["vol_a"]), cost)
        out[name] = (net, pos)
    rp_fc = pd.DataFrame(10.0, index=R.index, columns=ALL).where(F["vol_a"].notna())
    out["long_only_equal_risk"] = book(R, positions(rp_fc, F["vol_a"]), cost)
    periods = {"research 1980-2015": (None, RESEARCH_END),
               "seen holdout 2015-2024": (RESEARCH_END + pd.Timedelta(days=1), SPLICE)}
    if include_fresh:
        periods["FRESH Apr 2024 - Oct 2026"] = (FRESH_START, None)
    res = {}
    for name, (net, _) in out.items():
        res[name] = {p: stats(net.loc[a:b]) for p, (a, b) in periods.items()}
    net = {k: v[0] for k, v in out.items()}
    corr = pd.DataFrame({s: net[s] for s in sleeves}).loc[:RESEARCH_END].corr().round(2)
    return res, corr, out


def file_hash() -> str:
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--register", action="store_true", help="freeze this file's hash (once)")
    a = ap.parse_args()
    os.makedirs("prereg", exist_ok=True)
    if a.register:
        if os.path.exists(PREREG):
            sys.exit(f"{PREREG} already exists; combo_v1 is frozen")
        json.dump({"name": "combo_v1", "sha256": file_hash(), "registered": datetime.now().isoformat()},
                  open(PREREG, "w"), indent=1)
        print("registered", file_hash()[:16])
        return
    if a.fresh:
        reg = json.load(open(PREREG))
        if reg["sha256"] != file_hash():
            sys.exit("combo.py changed since registration: the fresh look is refused")
        if os.path.exists(LOOKS) and open(LOOKS).read().strip():
            sys.exit("the fresh period has already been looked at for combo_v1; see " + LOOKS)
    res, corr, _ = run(a.fresh)
    for name, per in res.items():
        print(f"\n{name}")
        for p, s in per.items():
            print(f"  {p:<26} " + "  ".join(f"{k} {v}" for k, v in s.items()))
    print("\nsleeve return correlations (research period)\n", corr)
    if a.fresh:
        f = res["combo"]["FRESH Apr 2024 - Oct 2026"]
        r = res["combo"]["research 1980-2015"]
        ok = f["sharpe"] >= 0.5 and f["psr"] >= 0.90 and r["sharpe"] >= 0.8
        verdict = "PASS" if ok else "FAIL"
        with open(LOOKS, "a") as fh:
            fh.write(json.dumps({"when": datetime.now().isoformat(), "sha256": file_hash(),
                                 "verdict": verdict, "results": res}) + "\n")
        print(f"\ncombo_v1 fresh verdict: {verdict}")


if __name__ == "__main__":
    main()
