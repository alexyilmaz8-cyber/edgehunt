"""NQ track: Nasdaq 100 E-mini futures from 15-minute to weekly bars, with the S&P 500 as a
second tradeable leg and daily volatility / rates / positioning columns.

Price files come from prepare_nq.py (data/nq/nq_15m.csv, data/nq/spx_15m.csv). Daily series live
in data/nq/aux and are rebuilt with

    python3 -c "from edgehunt.nq import build_aux; build_aux()"

Timing rules, applied once here so strategy code cannot get them wrong:
- A trading session runs 18:00 -> 17:00 New York time and is named by the date of its 17:00
  close (Sunday 18:00 belongs to Monday).
- Every daily column on a bar of session S holds the latest value that was public BEFORE session
  S opened: FRED market series (VIX, VXN, yields) dated before S; the ADS index as first
  published, released before S; CFTC positioning from the second business day after its release.
- The FOMC columns come from the Federal Reserve's published meeting calendar, which is known
  about a year ahead (scheduled meetings only; the March 2020 emergency cuts are not flagged).
"""
from __future__ import annotations

import os
import urllib.request
from functools import lru_cache

import numpy as np
import pandas as pd

NQ_DIR = "data/nq"
NQ_AUX = os.path.join(NQ_DIR, "aux")
NY = "America/New_York"
TIMEFRAMES = ("15m", "30m", "1h", "4h", "1d", "1w")
ASSETS = {"nq": "close", "spx": "spx_close"}
COST_POINTS = {"nq": 0.5, "spx": 0.25}      # index points per side (1.0 / 0.5 round trip)

FRED = {
    "vix": ("VIXCLS", "CBOE VIX: S&P 500 30-day implied volatility"),
    "vxn": ("VXNCLS", "CBOE VXN: Nasdaq 100 30-day implied volatility"),
    "vix3m": ("VXVCLS", "CBOE 3-month S&P 500 implied volatility (vix / vix3m > 1 = inverted term structure)"),
    "ust10y": ("DGS10", "10-year Treasury yield, %"),
    "ust2y": ("DGS2", "2-year Treasury yield, %"),
    "tbill3m": ("DTB3", "3-month T-bill rate, %"),
    "real_yield_10y": ("DFII10", "10-year TIPS real yield, %"),
}
CBOE = {      # free daily index histories from cboe.com (close of the day before the session)
    "skew": ("SKEW", "CBOE SKEW index: price of S&P 500 tail risk from out-of-the-money options (about 100-170)"),
    "vvix": ("VVIX", "CBOE VVIX: implied volatility of VIX options (volatility of volatility)"),
    "vix9d": ("VIX9D", "CBOE 9-day S&P 500 implied volatility, from 2011 (vix9d / vix > 1 = near-term stress)"),
}
COT = {"nq": "nasdaq", "spx": "sp500", "vix": "vix"}
COT_FIELDS = ("spec", "comm", "small", "oi")
DAILY_DOC = "\n".join(
    [f"  {k:<16}{d} (last close before the session)" for k, (_, d) in {**FRED, **CBOE}.items()] + [
        "  ads             Philadelphia Fed ADS business conditions index, real-time value as first published",
        "  nq_cot_spec / nq_cot_comm / nq_cot_small   CFTC legacy report, Nasdaq 100 futures: large "
        "speculator / commercial (hedger, dealer) / small trader net position as a share of open "
        "interest, in [-1, 1]; weekly, as of Tuesday, usable here from the following Tuesday",
        "  nq_cot_oi       Nasdaq 100 futures open interest, contracts",
        "  spx_cot_spec / spx_cot_comm / spx_cot_small / spx_cot_oi   the same for S&P 500 futures",
        "  vix_cot_spec    large speculator net position in VIX futures / open interest",
        "  fomc            1 on the session of a scheduled FOMC announcement (14:00 or 14:15 New York), else 0",
        "  fomc_next       trading sessions until the next scheduled FOMC announcement (0 on the day)",
    ])

FOMC = """2010-06-23 2010-08-10 2010-09-21 2010-11-03 2010-12-14
2011-01-26 2011-03-15 2011-04-27 2011-06-22 2011-08-09 2011-09-21 2011-11-02 2011-12-13
2012-01-25 2012-03-13 2012-04-25 2012-06-20 2012-08-01 2012-09-13 2012-10-24 2012-12-12
2013-01-30 2013-03-20 2013-05-01 2013-06-19 2013-07-31 2013-09-18 2013-10-30 2013-12-18
2014-01-29 2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17
2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()


# ----------------------------------------------------------------------------- daily series

def build_aux(src_long: str = "data/long/cot_legacy.csv", src_ads: str = "data/aux/ads_realtime.csv",
              verbose: bool = True):
    """Download the FRED series and copy index-futures positioning and ADS into data/nq/aux.
    (Positioning comes from the long track's CFTC file: refresh that first with
    `from edgehunt.longaux import download_cot; download_cot()`.)"""
    os.makedirs(NQ_AUX, exist_ok=True)
    for name, (sid, _) in FRED.items():
        try:
            req = urllib.request.Request(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
                                         headers={"User-Agent": "edgehunt-research/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            with open(os.path.join(NQ_AUX, f"fred_{sid}.csv"), "wb") as f:
                f.write(data)
            if verbose:
                print(f"  FRED {sid:<8} -> {name}")
        except Exception as e:
            if verbose:
                print(f"  [warn] FRED {sid} failed: {e}")
    for name, (sym, _) in CBOE.items():
        try:
            req = urllib.request.Request(
                f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv",
                headers={"User-Agent": "Mozilla/5.0 (edgehunt-research)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            with open(os.path.join(NQ_AUX, f"cboe_{sym}.csv"), "wb") as f:
                f.write(data)
            if verbose:
                print(f"  CBOE {sym:<8} -> {name}")
        except Exception as e:
            if verbose:
                print(f"  [warn] CBOE {sym} failed: {e}")
    if os.path.exists(src_long):
        c = pd.read_csv(src_long)
        c = c[c.market.isin(COT.values())]
        c.to_csv(os.path.join(NQ_AUX, "cot_index.csv"), index=False)
        if verbose:
            print(f"  COT: {len(c)} reports, to {c.report_date.max()}")
    if os.path.exists(src_ads):
        pd.read_csv(src_ads).to_csv(os.path.join(NQ_AUX, "ads_realtime.csv"), index=False)


def _align(values: pd.Series, avail: pd.DatetimeIndex, days: pd.DatetimeIndex, limit: int) -> np.ndarray:
    """Latest value whose availability date is on or before each day (carried at most `limit` rows)."""
    s = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(avail)).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(days.union(s.index)).ffill(limit=limit).reindex(days).to_numpy()


def _fomc_columns(days: pd.DatetimeIndex, dates) -> dict:
    f = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    is_f = days.isin(f)
    pos = np.arange(len(days), dtype=float)
    nxt = np.where(is_f, pos, np.nan)
    nxt = pd.Series(nxt).bfill().to_numpy() - pos             # sessions until the next flagged one
    # after the last flagged session in the data, count business days to the next calendar date
    tail = np.isnan(nxt)
    if tail.any():
        future = f[f > days[-1]]
        for i in np.flatnonzero(tail):
            nxt[i] = np.busday_count(days[i].date(), future[0].date()) if len(future) else 99.0
    return {"fomc": is_f.astype(float), "fomc_next": nxt.astype(float)}


def daily_aux(days: pd.DatetimeIndex, aux_dir: str = NQ_AUX) -> pd.DataFrame:
    """Daily columns for the given session dates (naive, sorted), each known before the session."""
    one = pd.Timedelta(days=1)
    bday = pd.offsets.BDay(1)
    cols = {}
    for name, (sid, _) in FRED.items():
        p = os.path.join(aux_dir, f"fred_{sid}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
            s.index = pd.to_datetime(d.iloc[:, 0])
            s = s.dropna()
            cols[name] = _align(s, s.index + one, days, limit=7)        # dated strictly before S
    for name, (sym, _) in CBOE.items():
        p = os.path.join(aux_dir, f"cboe_{sym}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            s = pd.to_numeric(d.iloc[:, -1], errors="coerce")           # last column = the close
            s.index = pd.to_datetime(d.iloc[:, 0], format="%m/%d/%Y")
            s = s.dropna()
            cols[name] = _align(s, s.index + one, days, limit=7)
    p = os.path.join(aux_dir, "ads_realtime.csv")
    if os.path.exists(p):
        a = pd.read_csv(p)
        s = pd.Series(pd.to_numeric(a["ads"], errors="coerce").values,
                      index=pd.to_datetime(a["vintage_date"])).dropna()
        cols["ads"] = _align(s, s.index + one, days, limit=21)
    p = os.path.join(aux_dir, "cot_index.csv")
    if os.path.exists(p):
        cot = pd.read_csv(p, parse_dates=["report_date", "release_date"])
        for short, market in COT.items():
            g = cot[cot.market == market]
            avail = pd.DatetimeIndex(g["release_date"] + 2 * bday)
            for f in (COT_FIELDS if short != "vix" else ("spec",)):
                cols[f"{short}_cot_{f}"] = _align(g[f], avail, days, limit=30)
    cols.update(_fomc_columns(days, FOMC))
    return pd.DataFrame(cols, index=days).astype(float)


# ----------------------------------------------------------------------------- bars

def session_date(idx_utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Trading-session date (naive) of each bar start: sessions open at 18:00 New York."""
    ny = idx_utc.tz_convert(NY).tz_localize(None)
    return (ny + pd.Timedelta(hours=6)).normalize()


_RULE = {"15m": (15, 0), "30m": (30, 0), "1h": (60, 0), "4h": (240, 120)}   # minutes, clock offset


def _intraday(b: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Aggregate 15-minute bars on the New York clock. 4h bars start 18, 22, 02, 06, 10, 14."""
    minutes, off = _RULE[tf]
    local = b.index.tz_convert(NY).tz_localize(None)
    mins = (local.hour * 60 + local.minute).to_numpy()
    into = (mins - off) % minutes                          # minutes since this bar's start
    start = b.index - pd.to_timedelta(into, unit="m")      # bar start, UTC
    if tf != "15m":
        b = b.groupby(start).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                  "volume": "sum", "spx_close": "last"})
        b.index = pd.DatetimeIndex(b.index, tz="UTC") if b.index.tz is None else b.index
    out = b[["open", "high", "low", "close", "volume", "spx_close"]].astype(float).copy()
    loc = out.index.tz_convert(NY).tz_localize(None)
    out["et_min"] = (loc.hour * 60 + loc.minute).to_numpy(dtype=float)
    out["dow"] = loc.dayofweek.to_numpy(dtype=float)
    sd = session_date(out.index)
    out["session"] = pd.factorize(sd, sort=True)[0].astype(float)
    out["rth"] = ((out["et_min"] >= 570) & (out["et_min"] < 960)).astype(float)
    out.index.name = "time"
    return out


def _daily(b: pd.DataFrame) -> pd.DataFrame:
    """One row per session (18:00 -> 17:00 New York), indexed by the session date, with the
    regular-hours (09:30-16:00) open, high, low, close and volume as extra columns."""
    sd = session_date(b.index)
    local = b.index.tz_convert(NY).tz_localize(None)
    mins = (local.hour * 60 + local.minute).to_numpy()
    d = b.groupby(sd).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                           "volume": "sum", "spx_close": "last"})
    rth = (mins >= 570) & (mins < 960)
    r = b[rth].groupby(sd[rth]).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                     "volume": "sum"})
    r.columns = ["rth_open", "rth_high", "rth_low", "rth_close", "rth_volume"]
    d = d.join(r)
    counts = pd.Series(1, index=sd).groupby(level=0).sum()
    d = d[(counts >= max(3, int(0.25 * counts.median()))).reindex(d.index).to_numpy()]
    d = d[d.index.dayofweek < 5]
    last = local[-1]
    if not (last.hour == 16 and last.minute >= 45):        # data stops mid-session: drop that day
        d = d.iloc[:-1]
    d.index = pd.DatetimeIndex(d.index).tz_localize("UTC")
    d.index.name = "time"
    return d.astype(float)


def _weekly(d: pd.DataFrame) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
           "spx_close": "last", "rth_close": "last", "fomc": "max"}
    agg.update({c: "last" for c in d.columns if c not in agg and not c.startswith("rth_")})
    w = d.resample("W-FRI").agg(agg).dropna(subset=["close"])
    return w[w.index <= d.index[-1]]                         # drop a week the data has not finished


def assemble(b15: pd.DataFrame, aux: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Build the frame a strategy sees. `b15`: 15-minute bars (open, high, low, close, volume,
    spx_close; UTC index). `aux`: daily columns indexed by naive session date."""
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"nq universe supports {TIMEFRAMES}, not {timeframe!r}")
    if timeframe in _RULE:
        f = _intraday(b15, timeframe)
        a = aux.reindex(session_date(f.index))
        a.index = f.index
        return pd.concat([f, a], axis=1).astype(float)
    d = _daily(b15)
    a = aux.reindex(d.index.tz_localize(None))
    a.index = d.index
    d = pd.concat([d, a], axis=1).astype(float)
    return d if timeframe == "1d" else _weekly(d)


@lru_cache(maxsize=1)
def _raw() -> pd.DataFrame:
    rd = lambda n: pd.read_csv(os.path.join(NQ_DIR, n), index_col=0, parse_dates=True)
    nq, spx = rd("nq_15m.csv"), rd("spx_15m.csv")["close"]
    nq = nq[nq.index <= spx.index[-1]]                       # stop where both markets have data
    nq["spx_close"] = spx.reindex(nq.index.union(spx.index)).ffill().reindex(nq.index)
    return nq.astype(float)


@lru_cache(maxsize=8)
def _load(timeframe: str) -> pd.DataFrame:
    b = _raw()
    days = pd.DatetimeIndex(np.unique(session_date(b.index)))
    return assemble(b.drop(columns=["px"]), daily_aux(days), timeframe)


def load_nq(timeframe: str) -> pd.DataFrame:
    return _load(timeframe).copy()


def nq_costs() -> pd.DataFrame:
    """One-way cost per unit of position change, as a fraction of the REAL price at each bar:
    NQ 0.5 index points over the unadjusted futures price, S&P 0.25 points over its price."""
    b = _raw()
    return pd.DataFrame({"nq": COST_POINTS["nq"] / b["px"],
                         "spx": COST_POINTS["spx"] / b["spx_close"].bfill()}, index=b.index)


# ----------------------------------------------------------------------------- synthetic data

_SYN_DAYS = {"15m": 300, "30m": 400, "1h": 600, "4h": 900, "1d": 1500, "1w": 3000}


def synthetic_base(n_days: int, seed: int = 0, edge: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random-walk 15-minute bars on the real session clock, plus random daily columns.
    `edge` > 0 plants a known effect for the tester's own checks: each session's last half hour
    (15:30-16:00 New York) drifts in the direction of the first half hour (09:30-10:00)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-06", periods=n_days)
    k = np.arange(92)
    naive = (days.values[:, None] - np.timedelta64(6, "h") + (k * 15).astype("timedelta64[m]")[None, :]).ravel()
    idx = pd.DatetimeIndex(naive).tz_localize(NY, ambiguous="NaT", nonexistent="NaT")
    keep = ~idx.isna()
    idx = idx[keep].tz_convert("UTC")
    n = len(idx)
    mins = np.tile((18 * 60 + k * 15) % 1440, n_days)[keep]
    rth = (mins >= 570) & (mins < 960)
    sd = 0.0012 * np.where(rth, 1.6, 0.7)
    r = rng.normal(0, 1, n) * sd
    if edge:
        day_id = np.repeat(np.arange(n_days), 92)[keep]
        first = pd.Series(np.where((mins >= 570) & (mins < 600), r, 0.0)).groupby(day_id).transform("sum").to_numpy()
        r = r + np.where((mins >= 930) & (mins < 960), edge * np.sign(first) * sd, 0.0)
    c = 4000 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    spx = 2000 * np.exp(np.cumsum(0.9 * r / 1.2 + rng.normal(0, 0.0004, n)))
    b = pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0003, n))),
                      "low": np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0003, n))), "close": c,
                      "volume": np.round(800 * np.where(rth, 9.0, 1.0) * np.exp(rng.normal(0, 0.5, n))),
                      "spx_close": spx}, index=idx)
    m = n_days
    aux = {}
    for name, base in (("vix", 18.0), ("vxn", 22.0), ("vix3m", 20.0), ("skew", 130.0), ("vvix", 90.0),
                       ("vix9d", 17.0)):
        spike = np.zeros(m)                                   # fast mean-reverting part: vol spikes
        e = rng.normal(0, 0.07, m)
        for i in range(1, m):
            spike[i] = 0.9 * spike[i - 1] + e[i]
        aux[name] = base * np.exp(np.cumsum(rng.normal(0, 0.03, m)) * 0.3 + spike)
    for name in ("ust10y", "ust2y", "tbill3m", "real_yield_10y", "ads"):
        aux[name] = 1.5 + np.cumsum(rng.normal(0, 0.03, m))
    t = np.arange(m)
    for short in COT:
        spec = np.clip(0.2 * np.sin(t / 40 + len(short)) + rng.normal(0, 0.05, m), -1, 1)
        aux[f"{short}_cot_spec"] = spec
        if short != "vix":
            aux[f"{short}_cot_comm"] = np.clip(-spec + rng.normal(0, 0.05, m), -1, 1)
            aux[f"{short}_cot_small"] = np.clip(rng.normal(0, 0.05, m), -1, 1)
            aux[f"{short}_cot_oi"] = 2e5 * np.exp(np.cumsum(rng.normal(0, 0.01, m)))
    a = pd.DataFrame(aux, index=days)
    a.iloc[:20, :] = np.nan                                  # series that start late
    for c2, v in _fomc_columns(days, days[29::30]).items():
        a[c2] = v
    return b, a.astype(float)


def synthetic_nq(timeframe: str, seed: int = 0) -> pd.DataFrame:
    b, a = synthetic_base(_SYN_DAYS[timeframe], seed)
    return assemble(b, a, timeframe)


# ----------------------------------------------------------------------------- briefs

DATA_SPEC = f"""The signal function receives `df`, a pandas DataFrame of Nasdaq 100 E-mini futures (NQ) bars,
sorted by time, with a DatetimeIndex in UTC. All columns are floats.

TIMEFRAME is one of {TIMEFRAMES}:
  "15m", "30m", "1h"  intraday bars labelled by their START time. The market trades from Sunday
                      18:00 to Friday 17:00 New York time with a daily break 17:00-18:00, so there
                      are about 92 / 46 / 23 bars per session. A bar in which nothing traded is
                      absent (rare, early years overnight).
  "4h"                bars on the New York clock starting 18:00, 22:00, 02:00, 06:00, 10:00, 14:00
                      (the 14:00 bar ends at the 17:00 close).
  "1d"                one row per trading session (18:00 the evening before -> 17:00 New York);
                      the index is the session date (00:00 UTC on that date).
  "1w"                weeks ending Friday, built from the daily rows.

Columns on every timeframe:
  open, high, low, close   NQ price over the bar, continuous contract with the quarterly rolls
                           removed by ratio adjustment (so close.pct_change() is the true
                           return; early-year levels are not the quoted ones)
  volume                   NQ contracts traded in the bar
  spx_close                S&P 500 index (CFD) price at the bar's close, from Nov 2010 (NaN before)
Intraday timeframes also have:
  et_min    minutes after midnight, New York time, at the bar's START (570 = 09:30, 900 = 15:00).
            The bar CLOSES at et_min + its length.
  dow       day of week in New York at the bar's start (0 = Monday ... 6 = Sunday)
  session   id of the trading session (increases by 1 each session; all bars from 18:00 to the
            next 17:00 share it). Use df.groupby('session') for per-session calculations.
  rth       1 if the bar starts inside regular cash hours 09:30-16:00 New York, else 0
"1d" also has (and "1w" keeps rth_close):
  rth_open, rth_high, rth_low, rth_close, rth_volume   the 09:30-16:00 part of the session
  (rth_close is the 16:00 cash close; close is the 17:00 futures close)
Daily columns, constant over a session and already lagged so the value was public BEFORE the
session opened (NaN before a series starts):
{DAILY_DOC}

The function returns a pandas DataFrame indexed exactly like df with a column "nq" and, only if
the rule trades the S&P 500 too (for example NQ against S&P), a column "spx". Each value is the
position as a fraction of capital, between -1 and 1 (1 = fully long, -1 = fully short, 0 = flat).
Timing: the position on row t is decided with data up to and including bar t's close and is held
from that close until the close of row t+1. The backtester applies that shift: do not shift the
output yourself. Example on "30m" bars: to be long from 15:30 to 16:00 New York, put 1 on the
rows with et_min == 900 (that bar closes at 15:30) and 0 on the rows with et_min == 930. A
position left on the last bar of a session is carried through the 17:00-18:00 break (and the
weekend) into the next bar.

Period boundaries: find the start of a new session, week or month by comparing a row with the
PREVIOUS row (for example df.index.month != previous row's month marks the first row of a month;
dow == 4 marks Fridays). Never place a decision on "the last row of a week / month / session":
which row that is depends on data that has not arrived yet, and it fails the look-ahead check.

Costs are charged on every change in position: NQ 0.5 index points per side (1 point round
trip, about 0.3 basis points at 2026 prices and 3-5 basis points in 2010-2012), S&P 0.25 points
per side. Return NaN-free output (0 = flat during warm-up). The frame has up to 400,000 rows:
use vectorised pandas / numpy and groupby transforms (cumsum, cummax, shift, first), never a
Python loop over rows or groupby().apply with a Python function."""

CATALOGUE = f"""AVAILABLE NOW
- Nasdaq 100 E-mini futures (NQ), June 2010 to October 2026, tested on 15m, 30m, 1h, 4h, 1d or 1w
  bars: open, high, low, close and VOLUME, nearly 24 hours a day (overnight and regular hours),
  rolls removed
- S&P 500 index price on the same bars (from Nov 2010), also tradeable, so NQ-versus-S&P
  relative-value and lead-lag rules are testable. No S&P volume.
- Time-of-day, day-of-week and session columns; regular-hours open/high/low/close/volume per day
- Daily, known before each session opens: VIX, VXN (Nasdaq implied vol), 3-month VIX and 9-day
  VIX (term structure slope at both ends), CBOE SKEW (option-implied tail risk), VVIX, 10y and 2y Treasury yields, 3m T-bill, 10y real yield, real-time ADS business
  conditions, CFTC positioning (large speculators / commercials / small traders, and open
  interest) for Nasdaq 100 and S&P 500 futures and speculator positioning in VIX futures (weekly)
- Scheduled FOMC announcement days (flag and sessions-until-next)
- Calendar facts a rule can compute itself: day of month, turn of month, month, option-expiry
  week (third Friday), quarter ends
- Positions: NQ and/or S&P 500, each between -1 and +1 of capital

OBTAINABLE FREE (needs a download step)
- Other FRED daily/weekly/monthly series (with publication lags); other CBOE index histories
  (put/call-implied indices, VIX of other horizons); scheduled US macro release dates (CPI,
  payrolls)

UNAVAILABLE
- Tick data, order book, order-flow imbalance, bid/ask quotes; option chains, dealer gamma or
  option volumes before 2021 (too short to test); single-stock prices, earnings or fundamentals;
  ETF flows; news or social-media sentiment; analyst data; anything paid"""

EXTRACT = f"""You are the research analyst inside an automated system that tests trading ideas on Nasdaq 100
E-mini futures (NQ), with the S&P 500 as an optional second leg, from June 2010 to October 2026 on
bars from 15 minutes to 1 week. It applies strict statistics: walk-forward optimisation, deflated
Sharpe ratio adjusted for every idea ever tried, probability of backtest overfitting, permutation
tests, a locked holdout (mid-2023 onward), realistic costs and a check that no signal uses future
data.

Your job: read one paper and propose hypotheses this system can test on NQ. Most of the literature
studies the S&P 500, SPY, ES futures or stock indices in general; an idea about US equity indices
or index futures transfers to NQ. Be a sceptical expert, not a salesperson.

Rules for a good hypothesis:
1. A precise, mechanical rule: what is computed, from which columns, at which time of day, and
   what position (between -1 and +1 in NQ, optionally also in the S&P 500) is held until when.
   Another programmer must be able to code it from your description alone.
2. Causal: only information public at decision time. Daily columns are already lagged; a rule
   decided at a bar's close may use that bar and earlier bars only. Name any look-ahead trap in
   `lookahead_risks` (typical ones: using the day's own close, high, low or volume before the day
   has ended; using the 16:00 close for a decision made at 15:30).
3. An economic reason it should work and persist (risk premium, hedging or rebalancing flows,
   dealer inventory, slow-moving capital, liquidity provision, behavioural under/over-reaction)
   stated in `mechanism`. "The model found it" is not a reason.
4. Build from the paper's IDEA, not its exact recipe. First name the underlying economic insight
   (in `mechanism`), then design the rule you, as an expert, would use to harvest that insight on
   this data: choose the signal construction, horizons, time of day, smoothing, sizing and filters
   yourself, informed by the paper but not limited to its settings. Expose the choices that matter
   as up to 4 free parameters with 3-6 values each, spanning a wide sensible range rather than only
   the paper's values (a structural choice may be coded 0/1/2). At most 150 combinations in total,
   and at most 48 for "15m" or "30m" rules (they are slow to test). All values are fixed now,
   before any results: walk-forward picks among them out-of-sample, and the deflated Sharpe, PBO
   and plateau tests punish settings that only work by luck. End `signal_rule` with one sentence
   giving the paper's original rule.
5. NQ rose about 17% a year over 2010-2026 (buy-and-hold Sharpe about 0.9), so any rule that is
   long most of the time looks good just by riding that. Prefer rules that are long and short,
   that are in the market only part of the time for a stated reason, or that trade NQ against the
   S&P 500. Say in `priority_reason` whether the rule must be judged against buy-and-hold.
6. COSTS ARE THE BINDING CONSTRAINT INTRADAY. A round trip costs 1 NQ point. Earlier work on this
   data found real but tiny gross effects (under 1 point per trade) that all died after costs.
   Prefer rules that trade at most a few times a day, hold for at least 30-60 minutes, and target
   moves that are large relative to 1 point. Fades and reversals within the day have been a weak
   area on NQ: propose one only with a clearly different mechanism.
7. The insight must come from the paper; the implementation can be yours. If the paper only
   describes or explains (volatility forecasting with no return signal, correlations, market
   microstructure needing order-book data, option pricing), mark it not relevant. It is fine and
   expected to return no hypotheses.
8. Compare against the list of ideas already tested or proposed. "duplicate" = the same rule as one
   listed (same signal construction; at most different parameter values). A different construction
   of an insight already tested (another opening-range or intraday-momentum design) is
   "variant_of_tested": name it in `overlaps_with` and say what differs. Do not hold back a variant
   because its family was tried before: the system counts variants of one family as one try.

In the JSON, `family` is a short lowercase name of the signal family, `timeframe` is the bar size
the rule is decided on, exactly one of "15m", "30m", "1h", "4h", "1d", "1w" (use the coarsest bar
that can express the rule), and `direction` describes the book. Parameter values must be numbers.

Report evidence honestly: sample period, market, in- vs out-of-sample, costs. Mark priority
"high" only for a clear mechanism, out-of-sample evidence, available data and no overlap with what
failed.

DAILY TIMING IS EXHAUSTED HERE (12 Nov 2026): 28 rules decided on daily bars have been tested on
NQ, built on implied volatility and variance premia, the VIX term structure, SKEW, FOMC and
calendar effects, futures positioning, yields, stock-bond correlation and trend. The long-or-flat
ones only reproduce buy-and-hold (Sharpe about 0.9) and the long-short ones earn less. Do NOT
propose another rule decided on "1d" or "1w" bars unless its insight is absent from the tested
list. This system's unused strength is its INTRADAY data: bars from 15 minutes up, with volume,
around the clock, for NQ and the S&P 500. Prefer rules decided on "15m", "30m", "1h" or "4h" bars
that use time of day, the structure of the trading day (Asian, European and US hours, the
open, lunch, the close, the overnight session), volume, intraday volatility, or NQ against the
S&P 500 within the day, while respecting rule 6. A daily column (for example VIX) may be used to
switch an intraday rule on or off.

Data the system has:
"""

TRIAGE = """You screen academic papers for a system that looks for tradeable edges in Nasdaq 100 futures (NQ)
and the S&P 500, on bars from 15 minutes to 1 week, 2010-2026. It has NQ prices and volume around
the clock, S&P 500 prices, VIX / VXN / 3-month VIX, Treasury yields, CFTC futures positioning and
FOMC dates. It has no tick or order-book data, no option chains, no single-stock or fundamental
data and no news or sentiment feeds. You see only titles and abstracts. Score each paper 0-10 for
how likely it contains a signal that PREDICTS future returns of a US equity index or index
futures and could become a mechanical trading rule on this data.

High (7-10): tests return predictability or a trading rule for the S&P 500, Nasdaq 100, SPY, QQQ,
E-mini futures or equity index futures generally, intraday or daily/weekly, with an identifiable
predictor this system has (time of day, overnight vs intraday returns, earlier-in-the-day returns,
volume, implied volatility and its term structure, variance risk premium proxies, yields,
positioning, FOMC and calendar effects, cross-index lead-lag), ideally out-of-sample and with
costs.
Medium (4-6): a predictive relationship for equity indices that is in-sample only, or about
volatility rather than returns but usable for timing, or for international indices or other
futures with a mechanism that should carry over.
Low (0-3): individual stocks or cross-sectional stock anomalies, crypto, pure machine-learning
price forecasting with no economic mechanism, option pricing or strategies needing option chains,
order-book or tick microstructure, corporate finance, theoretical or descriptive studies,
portfolio allocation without a timing signal, emerging markets only.

Rules decided once a day or once a week from daily data (implied volatility, variance premium,
calendar, FOMC, positioning, yields, trend) have already been covered extensively: score such
papers at most 5. Give 6 or more only to papers whose predictor or mechanism works WITHIN the day
or across trading sessions (time of day, opening / closing / overnight periods, earlier returns of
the same day, volume, intraday volatility, cross-index moves within the day).

Be strict: most papers score 3 or below. One short reason per paper."""

QUERIES = [
    "intraday momentum stock index first half hour last half hour",
    "market intraday momentum S&P 500 ETF",
    "intraday momentum index futures hedging demand gamma",
    "overnight returns intraday returns stock index",
    "overnight drift equity index futures",
    "intraday return predictability equity index futures",
    "intraday seasonality stock index returns time of day",
    "end of day returns stock index rebalancing",
    "S&P 500 futures intraday trading strategy",
    "Nasdaq 100 futures trading strategy",
    "opening range breakout index futures",
    "intraday trend following index futures profitability",
    "variance risk premium stock return predictability",
    "VIX term structure equity return predictability",
    "implied volatility predicts stock index returns",
    "volatility managed portfolios equity index",
    "realized volatility timing stock market returns",
    "pre-FOMC announcement drift",
    "FOMC cycle stock returns",
    "macroeconomic announcement premium stock index",
    "turn of the month effect stock index futures",
    "option expiration week stock index returns",
    "day of the week effect index futures",
    "stock index futures commitments of traders returns",
    "speculator positioning equity index futures predictability",
    "short-term reversal equity index returns",
    "stock index return predictability out-of-sample",
    "stock bond correlation equity timing signal",
    "treasury yield changes predict stock index returns",
    "Nasdaq S&P 500 lead-lag relative value",
    "trading volume return predictability index futures",
    "weekend effect Monday returns index futures",
    "leveraged ETF rebalancing end of day momentum",
    "tug of war overnight versus intraday expected returns",
    "market closing auction returns index",
    "equity index mean reversion daily returns",
]

# second search (12 Nov 2026): intraday mechanisms not yet in the registry
INTRADAY_QUERIES = [
    "intraday periodicity stock returns same time of day continuation",
    "intraday return seasonality index futures half hour",
    "hourly returns Nasdaq futures intraday seasonality",
    "trading volume intraday return predictability stock index futures",
    "volume weighted intraday momentum index futures",
    "abnormal overnight volume futures predicts daytime returns",
    "bulk volume classification order imbalance futures return predictability",
    "volume synchronized probability of informed trading index futures returns",
    "European market open US equity index futures returns",
    "Asian trading session returns predict US stock market open",
    "global trading sessions return spillover equity index futures intraday",
    "24-hour trading equity index futures session returns decomposition",
    "European close effect US stock returns intraday",
    "lunch time afternoon returns stock index intraday pattern",
    "last hour of trading returns S&P 500 informed trading",
    "intraday volatility regime momentum reversal stock index futures",
    "intraday time series momentum futures 30 minute",
    "intraday trend persistence realized volatility index futures",
    "intraday jumps stock index futures post-jump drift",
    "intraday overreaction large price moves index futures reversal",
    "Nasdaq 100 S&P 500 futures intraday spread pairs trading",
    "high frequency lead-lag S&P 500 Nasdaq futures",
    "index futures intraday pairs trading cointegration",
    "option expiration day intraday stock index returns",
    "triple witching intraday index futures returns",
    "month-end quarter-end intraday returns rebalancing index futures",
    "macroeconomic news announcement intraday drift index futures",
    "pre-market futures return regular session continuation reversal",
    "weekend gap Monday open index futures returns",
    "intraday range breakout volatility contraction index futures",
    "closing auction imbalance end of day price pressure index",
    "intraday liquidity provision reversal returns E-mini",
    "overnight risk premium equity futures clientele",
    "intraday risk-return tradeoff realized variance stock index",
]
QUERIES = QUERIES + INTRADAY_QUERIES
