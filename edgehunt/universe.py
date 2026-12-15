"""Research universes: what can be traded, at what cost, on what data.

- "gold": XAUUSD (plus silver for 1d/1w spreads), the original track
- "nq": Nasdaq 100 futures, 15-minute to weekly bars, with the S&P 500 as a second leg (nq.py)
- "multi": 21 liquid markets, daily, Jan 2010 - Oct 2026, from the tsmom project:
      FX   eurusd gbpusd usdjpy audusd usdcad usdchf nzdusd     (spot, 17:00 NY close)
      COM  xauusd xagusd bcousd                                 (spot / CFD; WTI excluded, data ends 2023)
      EQ   nq spxusd grxeur ukxgbp jpxjpy frxeur auxaud hkxhkd  (NQ futures back-adjusted; index CFDs)
      BOND us2y us5y us10y                                      (US Treasury excess-return proxies
                                                                  built from FRED yields: carry over
                                                                  T-bills minus duration x yield change)
  Each market is stored as a total-return index (starts at 100) so a strategy sees
  prices and the backtester's pct_change gives the market's daily return.

Costs are one-way, per unit of notional traded, deliberately a bit above futures
reality (the tsmom study's assumptions): FX and bonds 0.5 bp, equity 1 bp, commodities 2 bp.
Spot FX and index CFDs carry no interest-rate carry or dividends, so FX carry and
equity yield strategies cannot be tested on this data.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

CLASSES = {
    "FX": ["eurusd", "gbpusd", "usdjpy", "audusd", "usdcad", "usdchf", "nzdusd"],
    "COM": ["xauusd", "xagusd", "bcousd"],      # WTI dropped: its file stops in late 2023
    "EQ": ["nq", "spxusd", "grxeur", "ukxgbp", "jpxjpy", "frxeur", "auxaud", "hkxhkd"],
    "BOND": ["us2y", "us5y", "us10y"],
}
ASSET_CLASS = {a: c for c, lst in CLASSES.items() for a in lst}
COST_BPS = {"FX": 0.5, "COM": 2.0, "EQ": 1.0, "BOND": 0.5}       # one-way, per unit notional
MULTI_MARKETS = [a for lst in CLASSES.values() for a in lst]
BOND_SPEC = {"us2y": (2, 1.9, 4.5), "us5y": (5, 4.6, 25.0), "us10y": (10, 8.5, 85.0)}  # maturity, duration, convexity

DESCRIPTIONS = {
    "eurusd": "EUR/USD", "gbpusd": "GBP/USD", "usdjpy": "USD/JPY", "audusd": "AUD/USD",
    "usdcad": "USD/CAD", "usdchf": "USD/CHF", "nzdusd": "NZD/USD",
    "xauusd": "gold", "xagusd": "silver", "bcousd": "Brent crude",
    "nq": "Nasdaq 100 futures", "spxusd": "S&P 500", "grxeur": "DAX", "ukxgbp": "FTSE 100",
    "jpxjpy": "Nikkei 225", "frxeur": "CAC 40", "auxaud": "ASX 200", "hkxhkd": "Hang Seng",
    "us2y": "US 2y Treasury", "us5y": "US 5y Treasury", "us10y": "US 10y Treasury",
}

MULTI_PATH = "data/multi/universe_d1.csv"


def _bond_returns(src: str, mat: int, D: float, C: float) -> pd.Series:
    rd = lambda f: pd.to_numeric(pd.read_csv(os.path.join(src, f), index_col=0, parse_dates=True)
                                 .iloc[:, 0], errors="coerce")
    y = rd(f"fred_DGS{mat}.csv").dropna() / 100
    tb = rd("fred_DTB3.csv").reindex(y.index).ffill() / 100
    dt = y.index.to_series().diff().dt.days.fillna(1) / 365.25
    dy = y.diff()
    return ((y.shift(1) - tb.shift(1)) * dt - D * dy + 0.5 * C * dy ** 2).dropna()


def build_multi(src: str, out: str = MULTI_PATH, start: str = "2010-01-04") -> pd.DataFrame:
    """Build the multi-market daily total-return indices from the tsmom data folder."""
    rets = {}
    for a in MULTI_MARKETS:
        if ASSET_CLASS[a] == "BOND":
            rets[a] = _bond_returns(src, *BOND_SPEC[a])
            continue
        x = pd.read_csv(os.path.join(src, f"{a}_d1.csv"), index_col=0, parse_dates=True)
        c = pd.to_numeric(x["c"], errors="coerce")
        c = c[c > 0]
        r = c.pct_change()
        r[r.abs() > 0.4] = np.nan                       # bad ticks (e.g. the negative-oil day)
        rets[a] = r
    R = pd.DataFrame(rets).sort_index()
    R = R[(R.index >= start) & (R.index.dayofweek < 5)].dropna(how="all")
    # total-return index per market: NaN before the market starts, flat over its missing days
    started = R.notna().cummax()
    P = 100 * (1 + R.fillna(0.0)).cumprod()
    P = P.where(started)
    first_valid = P.apply(lambda s: s.first_valid_index())
    for a in P.columns:                                  # rebase each series to 100 at its start
        P[a] = P[a] / P.loc[first_valid[a], a] * 100
    P.index.name = "time"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    P.to_csv(out, float_format="%.6f")
    return P


def load_multi(path: str = MULTI_PATH, with_aux: bool = True) -> pd.DataFrame:
    P = pd.read_csv(path, index_col=0, parse_dates=True)
    P.index = P.index.tz_localize("UTC")
    if with_aux:
        from .auxdata import join_aux, load_aux
        aux = load_aux().drop(columns=[c for c in ("silver_close",) if c in load_aux().columns])
        P = join_aux(P, aux)
    return P


def multi_cost_points() -> dict:
    """Not used: multi-market costs are in basis points (see COST_BPS)."""
    return {}


def multi_cost_bps(asset: str) -> float:
    return COST_BPS[ASSET_CLASS[asset]]


# =============================================================================== universes

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Universe:
    name: str
    market: str                     # registry label
    db: str                         # default database file
    timeframes: tuple
    assets_map: dict | None         # asset -> price column (None = gold/silver default)
    asset_bps: dict | None          # one-way cost in bp per asset (multi)
    cost_points: float              # $/oz per side (gold track)
    max_abs: float                  # largest position per asset, as a fraction of capital
    load: Callable                  # load(timeframe) -> DataFrame
    data_spec: str = ""             # what a signal function receives/returns (code generation)
    extract_brief: str = ""         # system prompt for reading papers
    data_catalogue: str = ""
    triage_brief: str = ""
    queries: list = field(default_factory=list)
    cost_frame: Callable | None = None   # () -> DataFrame of per-day, per-market one-way costs
    synthetic: Callable | None = None    # (timeframe) -> random data shaped like load(); code checks


def _weekly(df: pd.DataFrame) -> pd.DataFrame:
    w = df.resample("W-FRI").last().dropna(how="all")
    return w[w.index <= df.index[-1]]          # drop a final week the data hasn't finished


def _load_multi(timeframe: str) -> pd.DataFrame:
    d = load_multi()
    if timeframe == "1d":
        return d
    if timeframe == "1w":
        return _weekly(d)
    raise ValueError(f"multi universe supports 1d and 1w, not {timeframe}")


_MKT_LIST = "\n".join(f"  {c:<5}" + ", ".join(f"{a} ({DESCRIPTIONS[a]})" for a in lst)
                      for c, lst in CLASSES.items())

MULTI_DATA_SPEC = f"""The signal function receives `df`, a wide pandas DataFrame with one row per trading day
(index = date of the 17:00 New York close, 00:00 UTC) or, for TIMEFRAME "1w", one row per week
(Friday close). Columns:

1. One column per tradeable market, holding that market's TOTAL-RETURN INDEX (100 at its first
   day; NaN before the market's data starts; unchanged on its holidays). Use these as prices:
   returns are pct_change(), trends are ratios of index levels. 21 markets:
{_MKT_LIST}
   Bond columns are excess returns of constant-maturity Treasuries (carry over T-bills minus
   duration x yield change). FX columns are spot rates (no interest-rate carry); equity columns
   are price indices (no dividends).

2. Macro columns, already lagged so the value on a row was public at that row's close:
   real_yield_10y, breakeven_10y, ust10y, ust2y, tbill3m, fed_funds (all %), dollar_broad
   (trade-weighted USD index), vix, gvz, ads (real-time business conditions), cpi (US CPI NSA),
   cot_mm_net, cot_pm_net, cot_swap_net, cot_small_net, cot_oi (COMEX GOLD positioning only).

The function returns a pandas DataFrame indexed exactly like df whose columns are any subset of
the 21 market names. Each value is the position in that market as a fraction of capital (1.0 =
notional equal to 100% of capital, -0.5 = short half of capital), between -3 and 3. Size
positions so the whole portfolio runs at roughly 10% annual volatility, e.g. scale each market by
the inverse of its trailing volatility (bonds and FX are much less volatile than equities and
commodities). Markets with no data yet must get 0. The position decided at row t is held from the
close of row t to the close of row t+1: the backtester does that shift, do not shift yourself.
Return NaN-free output (0 during warm-up). Costs, one-way per unit of notional traded: FX and
bonds 0.5 bp, equity indices 1 bp, commodities 2 bp."""

MULTI_CATALOGUE = f"""AVAILABLE NOW (daily, Jan 2010 - Oct 2026; weekly bars can be built from them)
- Total-return indices for 21 markets:
{_MKT_LIST}
  (spot FX without carry; equity price indices without dividends; Treasury excess-return proxies)
- FRED, lagged one day: 10y TIPS real yield, 10y breakeven, 10y and 2y Treasury yields, 3m T-bill,
  fed funds, broad trade-weighted dollar, VIX, GVZ; US CPI (NSA, from the 20th of the next month);
  Philadelphia Fed ADS business conditions in real time; CFTC COT for COMEX gold only
- Positions can be held in any of the 21 markets, long or short, sized as a fraction of capital

OBTAINABLE FREE (needs a download step)
- Other FRED series, including monthly foreign short-term interest rates (could build FX carry
  approximately), US macro releases with their publication lags

UNAVAILABLE
- Futures curves, roll yields and term structure (so commodity carry/basis cannot be measured),
  equity valuation ratios and dividend yields, options data other than VIX/GVZ, individual stocks,
  crypto, intraday data for these markets, news/sentiment feeds, anything paid"""

MULTI_EXTRACT = """You are the research analyst inside an automated system that tests trading ideas on a
universe of 21 liquid markets (7 FX pairs, gold, silver, Brent, 8 equity indices, 3 US Treasury
proxies), daily from 2010, with strict statistics: walk-forward optimisation, deflated Sharpe ratio
adjusted for every idea ever tried, probability of backtest overfitting, permutation tests, a locked
holdout, realistic costs, and a check that no signal uses future data.

Your job: read one paper and propose hypotheses this system can test on THIS universe. Be a
sceptical expert, not a salesperson.

Rules for a good hypothesis:
1. A precise, mechanical portfolio rule: what is computed for each market, from which data, at what
   time, how positions are sized (e.g. inverse-volatility to ~10% portfolio vol) and when they are
   rebalanced. Another programmer must be able to code it from your description alone.
2. Causal: only information public at decision time; name any look-ahead trap in lookahead_risks.
3. An economic reason it should work (risk premium, hedging pressure, slow-moving capital,
   behavioural under/over-reaction, structural flows) stated in mechanism.
4. Build from the paper's IDEA, not its exact recipe. First name the underlying economic insight
   (in `mechanism`), then design the rule you, as an expert, would use to harvest that insight on
   this data: choose the signal construction, horizons, smoothing, sizing and filters yourself,
   informed by the paper but not limited to its settings. Expose the choices that matter as up to
   4 free parameters with 3-6 values each, spanning a wide sensible range rather than only the
   paper's values (a structural choice, e.g. two signal constructions, may be coded 0/1/2). At most
   150 combinations in total. All values are fixed now, before any results: walk-forward picks
   among them out-of-sample, and the deflated Sharpe, PBO and plateau tests punish settings that
   only work by luck. End `description` with one sentence giving the paper's original rule.
5. Equities and gold rose strongly over 2010-2026, so a long-biased rule can look good by riding
   that. Prefer long-short, market-neutral or trend designs, or say it must be judged against an
   equal-risk buy-and-hold portfolio.
6. Costs are 0.5-2 bp per trade; rules that rebalance daily need a large edge per trade. Weekly or
   monthly rebalancing suits this system better.
7. The insight must come from the paper; the implementation can be yours. Cross-sectional ideas (rank markets, long the top, short
   the bottom) are testable here when they use data this system has; ideas needing futures curves,
   carry, valuation ratios or stock-level data are not. It is fine and expected to return none.
8. Compare against ideas already tested or proposed. "duplicate" = the same rule as one listed (same
   signal construction; at most different parameter values). A different construction of an insight
   already tested = "variant_of_tested": name it in `overlaps_with` and say what differs. Do not hold
   back a variant because its family was tried before: the system counts variants of one family as one try.

Report evidence honestly: sample period, markets, in- vs out-of-sample, costs. Mark priority "high"
only for a clear mechanism, out-of-sample evidence, available data and no overlap with what failed.

In the JSON, `family` is a short lowercase name of the signal family, `timeframe` is the rebalancing
frequency ("1d" or "1w"), and `direction` describes the book (use "long-short" for most portfolio
rules).

Data the system has:
"""

MULTI_TRIAGE = """You screen academic papers for a system that looks for tradeable edges in a universe of 21
liquid markets: FX majors, gold, silver, Brent crude, 8 equity indices (S&P 500, Nasdaq 100, DAX,
FTSE, Nikkei, CAC, ASX, Hang Seng) and US Treasuries, using daily data from 2010. It can hold any of
these long or short. It has their prices and US macro data, but no futures curves, carry, valuation
ratios, options, stock-level or sentiment data. You see only titles and abstracts. Score each paper
0-10 for how likely it contains a mechanical trading rule this system could test and that could
have an edge.

High (7-10): tests time-series or cross-sectional strategies across futures, currencies, equity
indices or bonds (trend, momentum, reversal, volatility timing, risk parity tweaks, macro predictors,
seasonality, cross-asset signals) with out-of-sample or long-sample evidence and costs.
Medium (4-6): predictive evidence for these asset classes but in-sample only, or a single market of
the universe, or needs a small amount of extra free data.
Low (0-3): individual stocks, crypto, options strategies, pure ML price forecasting, theoretical or
descriptive studies, emerging-market-only, needs futures curves/carry/valuation data, or
hedging/allocation advice without a signal.

Be strict: most papers score 3 or below. One short reason per paper."""

MULTI_QUERIES = [
    "time series momentum futures out-of-sample",
    "trend following managed futures performance",
    "cross-sectional momentum commodities currencies equity indices",
    "time series momentum volatility scaling",
    "momentum crashes managed futures",
    "short-term reversal futures markets",
    "cross-asset momentum predictability",
    "volatility managed portfolios asset classes",
    "risk parity trend following",
    "equity index futures return predictability",
    "currency momentum returns",
    "bond futures momentum returns",
    "global asset allocation macroeconomic predictors returns",
    "turn of the month effect futures",
    "seasonality across asset classes",
    "time series momentum in commodity futures",
    "dual momentum absolute relative",
    "trend following signal speed blending",
    "factor investing across asset classes value momentum",
    "drawdown control trend following",
]


def _load_long(timeframe: str) -> pd.DataFrame:
    d = load_long()
    if timeframe == "1d":
        return d
    if timeframe == "1w":
        return _weekly(d)
    raise ValueError(f"long universe supports 1d and 1w, not {timeframe}")


def get_universe(name: str) -> Universe:
    if name == "nq":
        from . import nq
        return Universe(
            name="nq", market="NQ", db="rdta_nq.sqlite", timeframes=nq.TIMEFRAMES,
            assets_map=dict(nq.ASSETS), asset_bps=None, cost_points=0.0, max_abs=1.0,
            load=nq.load_nq, data_spec=nq.DATA_SPEC, extract_brief=nq.EXTRACT,
            data_catalogue=nq.CATALOGUE, triage_brief=nq.TRIAGE, queries=nq.QUERIES,
            cost_frame=nq.nq_costs, synthetic=nq.synthetic_nq)
    if name == "long":
        assets = {m: m for m in LONG_NAMES}
        u = Universe(
            name="long", market="LONG54", db="rdta_long.sqlite", timeframes=("1d", "1w"),
            assets_map=assets, asset_bps=None, cost_points=0.0, max_abs=3.0, load=_load_long,
            data_spec=LONG_DATA_SPEC, extract_brief=LONG_EXTRACT, data_catalogue=LONG_CATALOGUE,
            triage_brief=LONG_TRIAGE, queries=LONG_QUERIES, cost_frame=long_costs)
        return u
    if name == "multi":
        assets = {m: m for m in MULTI_MARKETS}
        return Universe(
            name="multi", market="MULTI21", db="rdta_multi.sqlite", timeframes=("1d", "1w"),
            assets_map=assets, asset_bps={m: multi_cost_bps(m) for m in MULTI_MARKETS},
            cost_points=0.0, max_abs=3.0, load=_load_multi, data_spec=MULTI_DATA_SPEC,
            extract_brief=MULTI_EXTRACT, data_catalogue=MULTI_CATALOGUE,
            triage_brief=MULTI_TRIAGE, queries=MULTI_QUERIES)
    if name == "gold":
        from .runner import bars_for
        return Universe(
            name="gold", market="XAUUSD", db="rdta.sqlite", timeframes=("1h", "4h", "1d", "1w"),
            assets_map=None, asset_bps=None, cost_points=0.15, max_abs=1.0, load=bars_for)
    raise ValueError(f"unknown universe {name!r}: use 'gold', 'multi', 'long' or 'nq'")


# =============================================================================== long universe

LONG_MARKETS = {
    "Equity": ["SP500", "FTSE100", "HANG", "NASDAQ", "DAX", "CAC", "NIKKEI", "EUROSTX", "AEX", "SMI",
               "MSCISING"],
    "Bond": ["US10", "US20", "US5", "US2", "GILT", "BUND", "BOBL", "SHATZ", "JGB", "BTP", "OAT", "CAD10"],
    "FX": ["GBP", "JPY", "CAD", "CHF", "AUD", "EUR", "NZD", "MXP"],
    "Metals": ["GOLD", "SILVER", "COPPER", "PLAT", "PALLAD"],
    "OilGas": ["CRUDE_W", "BRENT_W", "HEATOIL", "GASOILINE", "GAS_US"],
    "Ags": ["CORN", "WHEAT", "SOYBEAN", "SOYOIL", "SOYMEAL", "SUGAR11", "COTTON2", "COCOA", "COFFEE",
            "LIVECOW", "LEANHOG", "FEEDCOW"],
    "Vol": ["VIX"],
}
LONG_CLASS = {m.lower(): c for c, lst in LONG_MARKETS.items() for m in lst}
LONG_NAMES = list(LONG_CLASS)
LONG_DIR = "data/long"
LONG_START = "1980-01-02"
COST_FLOOR_BPS = 0.5       # never assume less than this one-way
PRE_2000_MULT = 2.0        # pit-trading era: double the modern cost estimate


def _daily_last(path: str, cols: list[str]) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=["DATETIME", *cols])
    t = pd.to_datetime(d.pop("DATETIME"))
    d.index = t.dt.normalize()
    d = d.groupby(level=0).last()
    return d[d.index.dayofweek < 5]


def _months(code) -> float:
    """Contract code YYYYMMDD (DD often 00) -> months since year 0."""
    try:
        c = int(float(code))
    except (TypeError, ValueError):
        return np.nan
    return (c // 10000) * 12 + (c // 100) % 100


def build_long(src: str, out_dir: str = LONG_DIR, start: str = LONG_START) -> dict:
    """Build the long-history futures universe from pysystemtrade's data/futures folder.

    For each market:
      return_t = (adjusted_t - adjusted_{t-1}) / actual_price_{t-1}
        (back-adjusted prices give the right price CHANGE across rolls; the actual
         current-contract price gives the right percentage)
      index    = 100 * cumulative (1 + return): a futures excess-return index
      carry_t  = annualised roll yield, (price - other_contract_price) / price / years
                 between the two contracts (positive = backwardation = pays to be long),
                 using two prices both observed at t (no look-ahead)
      cost_t   = one-way cost per unit of notional: (spread + commission / point size) /
                 price, floored at 0.5 bp, doubled before 2000 (pit trading)"""
    ic = pd.read_csv(os.path.join(src, "csvconfig/instrumentconfig.csv")).set_index("Instrument")
    sc = pd.read_csv(os.path.join(src, "csvconfig/spreadcosts.csv")).set_index("Instrument")
    idx_cols, carry_cols, cost_cols, report = {}, {}, {}, {}
    for cls, lst in LONG_MARKETS.items():
        for m in lst:
            adj = _daily_last(os.path.join(src, "adjusted_prices_csv", f"{m}.csv"), ["price"])["price"]
            mp = _daily_last(os.path.join(src, "multiple_prices_csv", f"{m}.csv"),
                             ["PRICE", "PRICE_CONTRACT", "CARRY", "CARRY_CONTRACT"])
            px = mp["PRICE"].reindex(adj.index).ffill()
            prev_px = px.shift(1)
            r = adj.diff() / prev_px
            r[(prev_px <= 0) | (r.abs() > 0.4)] = np.nan     # negative-price day / bad ticks
            r = r[r.index >= start]
            name = m.lower()
            started = r.notna().cummax()
            idx_cols[name] = (100 * (1 + r.fillna(0.0)).cumprod()).where(started)
            # carry: roll yield between the priced contract and the carry contract
            dm = mp["CARRY_CONTRACT"].map(_months) - mp["PRICE_CONTRACT"].map(_months)
            car = (mp["PRICE"] - mp["CARRY"]) / mp["PRICE"] / (dm / 12.0)
            car[(dm == 0) | (mp["PRICE"] <= 0)] = np.nan
            carry_cols[f"{name}_carry"] = car.reindex(r.index).ffill(limit=5)
            pts = float(sc.SpreadCost.get(m, 0.0)) + float(ic.PerBlock.get(m, 0.0)) / float(ic.Pointsize.get(m, 1.0))
            c = (pts / px.reindex(r.index)).clip(lower=COST_FLOOR_BPS / 1e4)
            c[c.index < "2000-01-01"] *= PRE_2000_MULT
            cost_cols[name] = c.clip(upper=0.01)               # cap at 100 bp for tiny early prices
            report[name] = (str(r.first_valid_index().date()), round(float(c.median() * 1e4), 2))
    I = pd.DataFrame(idx_cols).sort_index()
    I = I[I.index.dayofweek < 5].dropna(how="all")
    for a in I.columns:                                       # rebase to 100 at each start
        fv = I[a].first_valid_index()
        I[a] = I[a] / I.loc[fv, a] * 100
    C = pd.DataFrame(carry_cols).reindex(I.index)
    K = pd.DataFrame(cost_cols).reindex(I.index).ffill().bfill()
    os.makedirs(out_dir, exist_ok=True)
    I.join(C).to_csv(os.path.join(out_dir, "universe_d1.csv"), index_label="time", float_format="%.8g")
    K.to_csv(os.path.join(out_dir, "costs_d1.csv"), index_label="time", float_format="%.6g")
    return report


def load_long(with_aux: bool = True) -> pd.DataFrame:
    P = pd.read_csv(os.path.join(LONG_DIR, "universe_d1.csv"), index_col=0, parse_dates=True)
    P.index = P.index.tz_localize("UTC")
    if with_aux:
        from .auxdata import join_aux, load_aux
        aux = load_aux()
        P = join_aux(P, aux.drop(columns=[c for c in ("silver_close",) if c in aux.columns]))
        from .longaux import join_long_aux
        P = join_long_aux(P)
    return P


def long_costs() -> pd.DataFrame:
    K = pd.read_csv(os.path.join(LONG_DIR, "costs_d1.csv"), index_col=0, parse_dates=True)
    K.index = K.index.tz_localize("UTC")
    return K


_LONG_LIST = "\n".join(f"  {c:<7}" + ", ".join(m.lower() for m in lst) for c, lst in LONG_MARKETS.items())

from .longaux import COT_MARKETS  # noqa: E402

LONG_DATA_SPEC = f"""The signal function receives `df`, a wide pandas DataFrame with one row per trading day
(index = date, 00:00 UTC) or, for TIMEFRAME "1w", one row per week (Friday). Data runs from
Jan 1980 to Mar 2024; each market's columns are NaN before its data starts.

1. One column per futures market (54), holding its EXCESS-RETURN INDEX (100 at its first day,
   built from back-adjusted continuous futures; returns = pct_change()). Markets by class:
{_LONG_LIST}
2. For each market a column "<market>_carry": the annualised roll yield between the traded
   contract and the next contract on the curve, observed at that row's close (positive =
   backwardation, i.e. it pays to be long; negative = contango). E.g. gold_carry, us10_carry.
   It is noisy day to day; smoothing over weeks is normal.
3. US macro columns, already lagged so each value was public at that row's close (NaN before
   each series starts): real_yield_10y (2003+), breakeven_10y (2003+), ust10y, ust2y, tbill3m,
   fed_funds, dollar_broad (2006+), vix (1990+), gvz (2008+), ads (2008+), cpi,
   cot_mm_net / cot_pm_net / cot_swap_net / cot_small_net / cot_oi (COMEX gold only, 2006+),
   baa_yield, aaa_yield, credit_spread (= baa - aaa; Moody's seasoned corporate yields, 1986+),
   unemployment (US unemployment rate, 1948+, usable from the 15th of the following month).
4. CFTC positioning (legacy Commitments of Traders, weekly from Oct 1992, twice monthly 1986-92),
   already lagged so each value was public at that row's close (reports are as of Tuesday,
   published Friday, usable here from the following Tuesday). For each of these 37 markets:
   {", ".join(COT_MARKETS)}
   columns "<market>_cot_comm" (commercial = hedger net position / open interest),
   "<market>_cot_spec" (non-commercial = large speculator net / open interest),
   "<market>_cot_small" (non-reportable small traders net / open interest), each in [-1, 1],
   and "<market>_cot_oi" (open interest, contracts). NaN where a market has no report yet
   (most start 1986; nasdaq 1996, nzd 1999, mxp 1995, leanhog 1996, vix 2004, eur 1999). The
   other 17 markets (non-US equity indices and bonds, brent) have no COT data.

The function returns a pandas DataFrame indexed exactly like df whose columns are any subset of
the 54 market names. Each value is the position in that market as a fraction of capital
(1.0 = notional equal to 100% of capital), between -3 and 3. Size positions so the portfolio runs
at roughly 10% annual volatility, e.g. scale each market by the inverse of its trailing
volatility (short bonds and FX are far less volatile than commodities or VIX). Markets with no
data yet must get 0. The position decided at row t is held from the close of row t to the close
of row t+1: the backtester does that shift, do not shift yourself. Return NaN-free output.
Costs are charged per market per day from the exchange spread and commission (0.5-2 bp for
financial futures, 2-30 bp for metals, energy, agricultural and VIX; doubled before 2000)."""

LONG_CATALOGUE = f"""AVAILABLE NOW (daily, Jan 1980 - Mar 2024; weekly bars can be built from them)
- Excess-return indices for 54 futures (back-adjusted, from pysystemtrade):
{_LONG_LIST}
- Annualised roll yield ("carry") for every market, from the two nearest contracts on its curve,
  so commodity, bond, FX and equity-index carry and term-structure strategies ARE testable
- US macro from FRED (lagged for publication): Treasury yields, T-bill, fed funds, VIX (1990+),
  Moody's BAA/AAA corporate yields and the credit spread (1986+), unemployment rate (1948+),
  CPI, real-time ADS business conditions (2008+)
- CFTC Commitments of Traders for 37 of the markets (all US-listed ones), 1986+: commercial
  (hedger), large-speculator and small-trader net positions as a share of open interest, and
  open interest, so hedging-pressure, positioning, crowding and flow ideas ARE testable
- Positions can be held in any of the 54 futures, long or short, sized as a fraction of capital

OBTAINABLE FREE (needs a download step)
- other FRED series

UNAVAILABLE
- Deeper futures curves (only two contracts), equity valuation ratios, options data other than
  VIX futures, individual stocks, intraday data, news/sentiment, anything paid, any data after
  March 2024"""

LONG_EXTRACT = (MULTI_EXTRACT
    .replace("""universe of 21 liquid markets (7 FX pairs, gold, silver, Brent, 8 equity indices, 3 US Treasury
proxies), daily from 2010,""", """universe of 54 liquid futures (11 equity indices, 12 government bonds, 8 currencies, 5 metals,
5 energy, 12 agricultural, VIX), daily from 1980 to March 2024, including each market's roll
yield (carry),""")
    .replace("""5. Equities and gold rose strongly over 2010-2026, so a long-biased rule can look good by riding
   that.""", """5. Bonds rallied for most of 1980-2020 and equities rose, so a long-biased rule can look good by
   riding that.""")
    .replace("""Cross-sectional ideas (rank markets, long the top, short
   the bottom) are testable here when they use data this system has; ideas needing futures curves,
   carry, valuation ratios or stock-level data are not.""", """Cross-sectional ideas (rank markets, long the top, short
   the bottom) and carry / term-structure ideas are testable here; ideas needing deeper curves,
   valuation ratios or stock-level data are not.""")
    + """
Some ideas were already tested on a SHORTER, different dataset (21 markets, 2010-2026) and are
listed as tested. They may be re-proposed here, because 44 years of data can reveal a modest
edge that 13 years cannot: mark them "variant_of_tested" and say so.

TREND IS EXHAUSTED HERE: about ten time-series trend / momentum variants (single and multi
horizon, carry-filtered, vol-scaled, reversal-damped, per-class risk budgets) have been tested on
these 54 futures. They earn a Sharpe of about 1.0-1.15 on 1980-2015 but cannot clear the
multiple-testing bar, and trend decayed after 2015. Do NOT propose further trend-following or
time-series momentum variants (mark any as variant_of_tested and skip them). Prefer mechanisms
that are economically different: value / long-horizon reversal, basis-momentum and term-structure
changes, seasonality, calendar effects, VIX futures basis, short-term reversal, cross-asset
predictors, or risk premia that trend does not capture.

""")

LONG_TRIAGE = (MULTI_TRIAGE
    .replace("""a universe of 21
liquid markets: FX majors, gold, silver, Brent crude, 8 equity indices (S&P 500, Nasdaq 100, DAX,
FTSE, Nikkei, CAC, ASX, Hang Seng) and US Treasuries, using daily data from 2010.""", """a universe of 54
liquid futures (equity indices, government bonds, currencies, metals, energy, agricultural, VIX)
with daily data from 1980 to 2024, including each market's roll yield (carry).""")
    .replace("""It has their prices and US macro data, but no futures curves, carry, valuation
ratios, options, stock-level or sentiment data.""", """It has their prices, roll yields, CFTC trader positioning (hedgers, speculators, small
traders) for the 37 US-listed markets from 1986, US macro data including credit spreads and
unemployment, but no deeper curves, valuation ratios, options (other than VIX futures),
stock-level or sentiment data.""")
    .replace("""(trend, momentum, reversal, volatility timing, risk parity tweaks, macro predictors,
seasonality, cross-asset signals)""", """(trend, momentum, carry, term structure, basis-momentum, reversal, volatility timing,
risk parity tweaks, macro predictors, seasonality, cross-asset signals)""")
    .replace("""needs futures curves/carry/valuation data,""", """needs valuation or deep-curve data,"""))

# Guard: every .replace() above must have matched, or the long brief silently describes the
# wrong data (this happened once: the brief claimed carry was unavailable).
for _must in ("54 liquid futures", "Bonds rallied", "carry / term-structure ideas are testable",
              "TREND IS EXHAUSTED"):
    assert _must in LONG_EXTRACT, f"LONG_EXTRACT is missing {_must!r}"
for _must in ("54\nliquid futures", "CFTC trader positioning"):
    assert _must in LONG_TRIAGE, f"LONG_TRIAGE is missing {_must!r}"

LONG_QUERIES = MULTI_QUERIES + [
    "commodity futures carry roll yield returns",
    "carry across asset classes futures",
    "bond futures carry strategy",
    "currency carry trade futures returns",
    "basis momentum commodity futures",
    "term structure slope commodity futures returns",
    "value and momentum everywhere futures",
    "century of evidence trend following",
    "managed futures replication",
    "commodity futures momentum and term structure double sort",
    # positioning (CFTC COT) and macro-credit data added 3 Nov 2026
    "hedging pressure commodity futures returns",
    "commitments of traders hedgers speculators futures returns",
    "speculative positions predict futures returns",
    "trader positions currency futures returns",
    "open interest growth commodity returns",
    "speculator crowding futures reversal",
    "commercial hedgers net position predict",
    "COT report trading strategy",
    "credit spread predicts asset returns",
    "default spread time-varying risk premia futures",
    "unemployment rate stock bond return predictability",
    "business cycle commodity futures returns",
]
