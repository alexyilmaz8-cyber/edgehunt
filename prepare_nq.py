"""Build the NQ track's price data from the raw 1-minute files.

    python3 prepare_nq.py                # uses ../nq_1m.csv and ../histdata_idx/spxusd
    python3 prepare_nq.py --check        # only print the checks on the files already built

Writes data/nq/nq_15m.csv and data/nq/spx_15m.csv (15-minute bars, UTC, labelled by bar start).

NQ (Databento NQ.v.0, continuous front contract, NOT back-adjusted): each quarterly roll shows as
a jump at the first bar of a UTC day. The roll in each Mar/Jun/Sep/Dec is taken as the largest
such jump on days 5-22 (same rule as ../nq_backadjust.py), and removed by RATIO adjustment:
every earlier price is multiplied by new/old. Percentage returns are then right in every year
(the additive adjustment used elsewhere in my research folder inflates early prices about 3x, which shrinks
early percentage returns). The unadjusted close is kept as `px` so costs in index points can be
turned into a fraction of the real price.

S&P 500 (HistData SPXUSD CFD): New York local time with daylight saving up to 2018; from 2019 the
file clock follows the European daylight-saving dates instead (see build_spx). research/data.py
treats every year as New York time, so its S&P bars are one hour early in those weeks from 2019.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

OUT = "data/nq"
ROLL_MONTHS = (3, 6, 9, 12)


def build_nq(src: str) -> pd.DataFrame:
    b = pd.read_csv(src)
    b["ts_event"] = pd.to_datetime(b["ts_event"], format="%Y-%m-%d %H:%M:%S%z", utc=True)
    b = b.drop_duplicates("ts_event").sort_values("ts_event").reset_index(drop=True)
    b = b[(b.high >= b.low) & (b.close > 0)].reset_index(drop=True)
    t = b["ts_event"]
    day = t.dt.normalize()
    first = day.ne(day.shift(1)).to_numpy()                      # first bar of each UTC day
    near = (t - t.shift(1)).dt.total_seconds().le(1800).to_numpy()   # not a weekend/holiday reopen
    cand = first & near & t.dt.month.isin(ROLL_MONTHS).to_numpy() & (t.dt.day >= 5).to_numpy() \
        & (t.dt.day <= 22).to_numpy()
    jump = (b.open - b.close.shift(1)).to_numpy()
    pos = np.flatnonzero(cand)
    key = (t.dt.year * 100 + t.dt.month).to_numpy()[pos]
    rolls = []
    for k in np.unique(key):
        pp = pos[key == k]
        rolls.append(int(pp[np.abs(jump[pp]).argmax()]))
    f = np.ones(len(b))
    print("NQ rolls removed (date, jump in points, jump %):")
    for p in rolls:
        ratio = b.open.iat[p] / b.close.iat[p - 1]
        f[:p] *= ratio
        print(f"  {t.iat[p].date()}  {jump[p]:+8.2f}  {100 * (ratio - 1):+.3f}%")
    out = pd.DataFrame({"open": b.open * f, "high": b.high * f, "low": b.low * f,
                        "close": b.close * f, "volume": b.volume.astype(float),
                        "px": b.close.astype(float)})
    out.index = pd.DatetimeIndex(t)
    r = out.resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "px": "last"})
    r = r.dropna(subset=["close"])
    r.index.name = "time"
    print(f"NQ: {len(b):,} 1-min bars -> {len(r):,} 15-min bars, {r.index[0]} -> {r.index[-1]}; "
          f"{len(rolls)} rolls; first adjusted close {r.close.iat[0]:.2f} (raw {r.px.iat[0]:.2f})")
    return r


def build_spx(folder: str) -> pd.DataFrame:
    parts = []
    for fn in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        d = pd.read_csv(fn, sep=";", header=None, names=["t", "open", "high", "low", "close", "v"])
        naive = pd.to_datetime(d.t, format="%Y%m%d %H%M%S")
        ny = naive.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        # From 2019 the HistData index clock changes on the EUROPEAN daylight-saving dates (it is
        # UTC-5 / UTC-4, i.e. Helsinki time minus 7 hours), so in the 3-4 weeks a year when the US
        # and Europe disagree it is one hour away from New York time. Found by lagged correlation
        # with Databento NQ (true UTC): those weeks correlate 0.9 at a 1-hour lag and 0.0 at lag 0.
        eu = (naive + pd.Timedelta(hours=7)).dt.tz_localize(
            "Europe/Helsinki", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        ts = ny.where(naive.dt.year < 2019, eu)
        ok = ts.notna().to_numpy()
        d = d[ok].drop(columns=["t", "v"])
        d.index = pd.DatetimeIndex(ts[ok])
        parts.append(d)
    b = pd.concat(parts)
    b = b[~b.index.duplicated(keep="first")].sort_index()
    b = b[(b.high >= b.low) & (b.close > 0)]
    r = b.resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna(subset=["close"])
    r.index.name = "time"
    print(f"SPX: {len(b):,} 1-min bars -> {len(r):,} 15-min bars, {r.index[0]} -> {r.index[-1]}")
    return r


def check(nq: pd.DataFrame, spx: pd.DataFrame):
    """Clock check: NQ and S&P 15-minute returns must line up at lag 0 in summer and winter."""
    j = pd.DataFrame({"nq": nq.close, "spx": spx.close}).dropna()
    gap = j.index.to_series().diff().dt.total_seconds().fillna(900) == 900
    r = np.log(j).diff()[gap.to_numpy()].dropna()
    for name, m in (("winter (Dec-Feb)", [12, 1, 2]), ("summer (Jun-Aug)", [6, 7, 8]),
                    ("DST-change months (Mar, Oct, Nov)", [3, 10, 11])):
        x = r[r.index.month.isin(m)]
        cs = {k: x["nq"].corr(x["spx"].shift(k)) for k in (-4, -1, 0, 1, 4)}
        print(f"  {name:<34} same bar {cs[0]:+.3f} | SPX 15 min earlier/later {cs[1]:+.3f}/{cs[-1]:+.3f}"
              f" | 1 hour earlier/later {cs[4]:+.3f}/{cs[-4]:+.3f}  (n={len(x):,})")
    wk = r.index.tz_localize(None).to_period("W")
    worst = r.groupby(wk).apply(lambda x: x["nq"].corr(x["spx"]) if len(x) > 100 else np.nan).dropna()
    print(f"  weekly same-bar correlation: min {worst.min():.2f} (week of {worst.idxmin().start_time.date()}), "
          f"{int((worst < 0.6).sum())} of {len(worst)} weeks below 0.6")
    ret = nq.close.pct_change()
    print(f"  NQ largest 15-min moves: {ret.min():+.2%} on {ret.idxmin()}, {ret.max():+.2%} on {ret.idxmax()}")
    yr = nq.close.resample("YE").last().pct_change().dropna()
    print("  NQ calendar-year returns (ratio-adjusted futures, i.e. excess of financing): "
          + ", ".join(f"{d.year} {v:+.0%}" for d, v in yr.items()))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rd = lambda p: pd.read_csv(p, index_col=0, parse_dates=True)
    if "--check" not in sys.argv:
        if "--spx-only" not in sys.argv:
            build_nq("../nq_1m.csv").to_csv(f"{OUT}/nq_15m.csv", float_format="%.6g")
        if "--nq-only" not in sys.argv:
            build_spx("../histdata_idx/spxusd").to_csv(f"{OUT}/spx_15m.csv", float_format="%.6g")
    check(rd(f"{OUT}/nq_15m.csv"), rd(f"{OUT}/spx_15m.csv"))
