"""Data loading and the research / holdout split.

The holdout is the most recent slice of history. The research loop only ever
sees `split.research`. Holdout bars are reachable solely through
`Evaluator.holdout()`, which logs every access to the registry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED = ["open", "high", "low", "close"]


def load_csv(path: str, time_col: str = "time") -> pd.DataFrame:
    """Load OHLC(V) bars from CSV. Column names are case-insensitive."""
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    time_col = time_col.lower()
    if time_col not in df.columns:
        raise ValueError(f"time column '{time_col}' not found; columns are {list(df.columns)}")
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df = df.set_index(time_col).sort_index()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[~df.index.duplicated(keep="first")]
    return df.dropna(subset=["close"])


def load_lab_cache(path: str) -> pd.DataFrame:
    """Load 1-minute bars from the lab project's cache (lab/cache/xauusd_m1.npz).

    Use this rather than reading raw HistData files: HistData labels its clock
    "EST, no DST" but it actually moves with daylight saving, and lab/data.py
    corrects that per year (verified by lab.checks). The cache's `t` column is
    already UTC minutes since 1970. Prices are bid quotes, so the spread must
    be charged through the cost model."""
    import numpy as np
    z = np.load(path)
    idx = pd.to_datetime(z["t"].astype("int64") * 60, unit="s", utc=True)
    df = pd.DataFrame({"open": z["o"], "high": z["h"], "low": z["l"], "close": z["c"]}, index=idx)
    return df[~df.index.duplicated(keep="first")].sort_index()


def resample_ohlc(df: pd.DataFrame, rule: str = "1h") -> pd.DataFrame:
    """Aggregate to a bigger bar size. Bars are labelled by their start time;
    periods with no trades (weekends, daily break) are dropped, not filled."""
    out = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"})
    return out.dropna(subset=["close"])


def daily_bars(df: pd.DataFrame, close_hour_et: int = 17) -> pd.DataFrame:
    """Daily bars for metals/FX trading days, which run 18:00 ET to 17:00 ET.

    Each bar is labelled with the date of its 17:00 ET close, so 'the close of
    day t' is the last price before the daily break, the convention papers use
    for COMEX/spot gold. Works from any intraday bar size."""
    ny = df.index.tz_convert("America/New_York")
    # shift so the 18:00 ET reopen becomes midnight: everything up to 17:00 ET lands on that date
    day = (ny + pd.Timedelta(hours=24 - (close_hour_et + 1))).normalize().tz_localize(None)
    out = df.groupby(day).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    out.index = pd.DatetimeIndex(out.index).tz_localize("UTC")   # date label only
    out.index.name = "time"
    # drop stub sessions (e.g. a few hours on a holiday or the Sunday open on its own)
    counts = pd.Series(1, index=df.index).groupby(day).sum().values
    out = out[counts >= max(3, int(0.25 * np.median(counts)))]
    # the data may stop mid-session: drop a final day whose last bar isn't the pre-close bar
    if not (close_hour_et - 1 <= ny[-1].hour < close_hour_et):
        out = out.iloc[:-1]
    return out


def sanity_report(df: pd.DataFrame) -> dict:
    """Quick checks to run on any new dataset before trusting it."""
    r = df["close"].pct_change().dropna()
    gaps = df.index.to_series().diff().dropna()
    typical = gaps.mode().iloc[0]
    return {
        "start": str(df.index[0]), "end": str(df.index[-1]), "bars": len(df),
        "typical_bar": str(typical),
        "gaps_over_3_days": int((gaps > pd.Timedelta(days=3)).sum()),
        "bad_ohlc_rows": int(((df["high"] < df[["open", "close"]].max(axis=1)) |
                              (df["low"] > df[["open", "close"]].min(axis=1))).sum()),
        "abs_moves_over_5pct": int((r.abs() > 0.05).sum()),
        "price_min": float(df["close"].min()), "price_max": float(df["close"].max()),
    }


@dataclass(frozen=True)
class DataSplit:
    full: pd.DataFrame
    cut: int  # first holdout row

    @property
    def research(self) -> pd.DataFrame:
        return self.full.iloc[: self.cut]

    @property
    def holdout_start(self) -> pd.Timestamp:
        return self.full.index[self.cut]

    def describe(self) -> str:
        r, f = self.research, self.full
        return (f"research: {r.index[0]} -> {r.index[-1]} ({len(r)} bars) | "
                f"holdout: {self.holdout_start} -> {f.index[-1]} ({len(f) - self.cut} bars, locked)")


def split_holdout(df: pd.DataFrame, holdout_frac: float = 0.2) -> DataSplit:
    if not 0.05 <= holdout_frac <= 0.5:
        raise ValueError("holdout_frac should be between 0.05 and 0.5")
    return DataSplit(full=df, cut=int(len(df) * (1 - holdout_frac)))
