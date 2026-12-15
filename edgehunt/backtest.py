"""Causal, vectorised backtester.

A strategy is a *signal function*:  signal_fn(df, **params) -> pd.Series of
target positions in [-1, 1], indexed like df. The position decided on bar t
is held from the close of bar t to the close of bar t+1 (we shift by one bar
here, so a signal function can never trade on the bar it was computed from).

The LLM agent only ever writes signal functions. This file, the cost model and
the data split are fixed infrastructure the agent cannot edit.
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np
import pandas as pd

SignalFn = Callable[..., pd.Series]


class LookaheadError(Exception):
    """Raised when a signal function's past values change once future bars are added."""


# Tradeable assets: name -> price column. A signal may return a Series (gold only)
# or a DataFrame with any of these as columns (e.g. a gold/silver spread).
ASSETS = {"gold": "close", "silver": "silver_close"}
# default per-side cost in $/oz for assets other than gold (gold's is set by the caller)
DEFAULT_COST_POINTS = {"silver": 0.015}


def bar_returns(df: pd.DataFrame) -> pd.Series:
    return df["close"].pct_change().fillna(0.0)


def position_frame(df: pd.DataFrame, out, assets_map: dict | None = None) -> pd.DataFrame:
    """Normalise a signal's output to a DataFrame of target positions, one column per asset.
    `assets_map` (asset -> price column) defines what may be traded; default: gold/silver."""
    amap = ASSETS if assets_map is None else assets_map
    if isinstance(out, pd.DataFrame):
        bad = [c for c in out.columns if c not in amap]
        if bad:
            raise ValueError(f"unknown asset column(s) {bad}; allowed {list(amap)}")
        if not len(out.columns):
            raise ValueError("signal returned an empty DataFrame")
        f = out.reindex(df.index)
    else:
        if "gold" not in amap:
            raise ValueError("a Series signal means gold only; this universe needs a DataFrame "
                             f"with columns from {list(amap)[:5]}...")
        f = pd.DataFrame({"gold": pd.Series(out, index=df.index)})
    return f.astype(float)


def held_matrix(df: pd.DataFrame, out, assets_map: dict | None = None,
                max_abs: float = 1.0) -> tuple[np.ndarray, list[str]]:
    """Positions actually held (shifted one bar, clipped to +-max_abs) as a (bars x assets) array."""
    f = position_frame(df, out, assets_map)
    f = f.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-max_abs, max_abs)
    return f.shift(1).fillna(0.0).to_numpy(), list(f.columns)


def asset_returns(df: pd.DataFrame, assets: list[str], assets_map: dict | None = None) -> np.ndarray:
    amap = ASSETS if assets_map is None else assets_map
    cols = []
    for a in assets:
        if amap[a] not in df.columns:
            raise ValueError(f"no price data for {a} (column '{amap[a]}') at this bar size")
        cols.append(df[amap[a]].astype(float).pct_change().fillna(0.0).to_numpy())
    return np.column_stack(cols)


def asset_costs(df: pd.DataFrame, assets: list[str], cost_bps: float = 0.0,
                gold_cost_points: float = 0.0, other_points: dict | None = None,
                assets_map: dict | None = None, asset_bps: dict | None = None) -> np.ndarray:
    """(bars x assets) cost per unit of position change, as a fraction of each asset's price.
    Price-unit costs (cost points) and/or per-asset basis-point costs."""
    amap = ASSETS if assets_map is None else assets_map
    pts = {**DEFAULT_COST_POINTS, **(other_points or {}), "gold": gold_cost_points}
    cols = []
    for a in assets:
        px = df[amap[a]].astype(float).ffill().bfill().to_numpy()
        bps = (asset_bps or {}).get(a, cost_bps)
        per_px = pts.get(a, 0.0) / px if (a in pts and amap is ASSETS) else np.zeros(len(px))
        cols.append(np.full(len(px), bps / 1e4) + per_px)
    return np.column_stack(cols)


def held_positions(df: pd.DataFrame, position: pd.Series) -> pd.Series:
    pos = pd.Series(position, index=df.index).astype(float)
    pos = pos.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)
    return pos.shift(1).fillna(0.0)


def cost_fraction(df: pd.DataFrame, cost_bps: float = 0.0, cost_points: float = 0.0) -> np.ndarray:
    """Cost per unit of position change, as a fraction of price, for every bar.

    cost_bps    - percentage-style cost (e.g. equity commissions)
    cost_points - cost in price units per side (e.g. 0.20 = $0.20 per ounce for
                  gold: half the spread plus one side of commission). Converted
                  using each bar's price, so it is heavier when price was lower.
    A round trip (flat -> long -> flat) is two units of change, so pays twice."""
    return cost_bps / 1e4 + cost_points / df["close"].values.astype(float)


def net_returns(held: np.ndarray, bar_ret: np.ndarray, cost) -> np.ndarray:
    """Strategy returns after costs. `held` is already shifted. `cost` is a
    fraction of price per unit of position change: a scalar or a per-bar array
    from cost_fraction(). With (bars x assets) arrays, legs are summed."""
    held = np.asarray(held, dtype=float)
    ret = np.asarray(bar_ret, dtype=float)
    if held.ndim == 1:
        turnover = np.abs(np.diff(held, prepend=0.0))
        return held * ret - turnover * cost
    turnover = np.abs(np.diff(held, axis=0, prepend=np.zeros((1, held.shape[1]))))
    return (held * ret - turnover * np.asarray(cost, dtype=float)).sum(axis=1)


def run(df: pd.DataFrame, signal_fn: SignalFn, params: dict,
        cost_bps: float = 0.0, cost_points: float = 0.0) -> pd.DataFrame:
    """Full backtest of one configuration. Returns per-bar position and net return."""
    held = held_positions(df, signal_fn(df, **params))
    ret = net_returns(held.values, bar_returns(df).values, cost_fraction(df, cost_bps, cost_points))
    return pd.DataFrame({"position": held, "net_ret": ret}, index=df.index)


def count_trades(held: np.ndarray) -> int:
    """Number of bars on which any position changes."""
    h = np.asarray(held, dtype=float)
    if h.ndim == 1:
        return int(np.count_nonzero(np.diff(h, prepend=0.0)))
    d = np.diff(h, axis=0, prepend=np.zeros((1, h.shape[1])))
    return int(np.count_nonzero(np.any(d != 0, axis=1)))


def _scramble_after(df: pd.DataFrame, k: int, rng) -> pd.DataFrame:
    """Same data up to row k-1; wild, unrelated data from row k on."""
    out = df.copy()
    n = len(df) - k
    if n <= 0:
        return out
    if "close" not in df.columns:                 # wide multi-market data: scramble every column
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            v = df[col].iloc[k:].to_numpy(dtype=float)
            if np.nanmin(df[col].to_numpy(dtype=float)) > 0:
                new = v * rng.choice([0.3, 3.0]) * np.exp(np.cumsum(rng.normal(0, 0.08, n)))
            else:
                new = v * rng.choice([0.3, 3.0]) + rng.normal(0, 1, n)
            out.iloc[k:, out.columns.get_loc(col)] = new
        return out
    base = float(df["close"].iloc[k - 1])
    path = base * np.exp(np.cumsum(rng.normal(0, 0.08, n)))     # ~8x normal daily vol
    jump = rng.choice([0.5, 2.0])                                # and a level shift
    c = path * jump
    o = np.r_[base * jump, c[:-1]]
    out.iloc[k:, out.columns.get_loc("close")] = c
    out.iloc[k:, out.columns.get_loc("open")] = o
    out.iloc[k:, out.columns.get_loc("high")] = np.maximum(o, c) * 1.05
    out.iloc[k:, out.columns.get_loc("low")] = np.minimum(o, c) * 0.95
    for col in df.columns:
        if col not in ("open", "high", "low", "close") and pd.api.types.is_numeric_dtype(df[col]):
            v = df[col].iloc[k:].to_numpy(dtype=float)
            if np.nanmin(df[col].to_numpy(dtype=float)) > 0:   # prices/indices stay positive
                new = v * rng.choice([0.3, 3.0]) * np.exp(rng.normal(0, 0.3, n))
            else:
                new = v * rng.choice([0.3, 3.0]) + rng.normal(0, 1, n)
            out.iloc[k:, out.columns.get_loc(col)] = new
    return out


def check_no_lookahead(df: pd.DataFrame, signal_fn: SignalFn, params: dict,
                       cuts=(0.5, 0.65, 0.8, 0.95), n_scramble: int = 40,
                       atol: float = 1e-9, seed: int = 0, assets_map: dict | None = None) -> None:
    """Two tests that the signal at row t uses nothing after row t.

    1. Truncation: compute on the full data and on data cut at several points;
       shared rows must be identical.
    2. Scrambling: at n_scramble cut points, replace everything after the cut with
       wild random prices (and scramble any extra columns). Every row before the
       cut must be unchanged. This catches one-bar peeks (shift(-1)) that only
       matter on the rare rows where a rule fires, and full-sample statistics."""
    pf = lambda d, o: position_frame(d, o, assets_map)
    full = pf(df, signal_fn(df, **params))

    def compare(other: pd.DataFrame, k: int, how: str):
        if list(other.columns) != list(full.columns):
            raise LookaheadError(f"asset columns change when data after bar {k} is {how}")
        a, b = full.iloc[:k].to_numpy(), other.iloc[:k].to_numpy()
        same = np.isclose(a, b, atol=atol, equal_nan=True).all(axis=1)
        if not same.all():
            first = df.index[:k][~same][0]
            raise LookaheadError(f"signal at {first} changes when data after bar {k} is "
                                 f"{how} (params={params})")

    for frac in cuts:
        k = int(len(df) * frac)
        part = pf(df.iloc[:k], signal_fn(df.iloc[:k], **params))
        compare(part, k, "added")

    rng = np.random.default_rng(seed)
    lo, hi = int(0.2 * len(df)), len(df) - 1
    if hi > lo:
        for k in np.unique(rng.integers(lo, hi, size=n_scramble)):
            alt = pf(df, signal_fn(_scramble_after(df, int(k), rng), **params))
            compare(alt, int(k), "replaced with random data")


# ---------- parameter grids ----------

def expand_grid(grid: dict) -> tuple[list[dict], list[tuple[int, ...]]]:
    """Cartesian product of a {name: [values]} grid. Also returns each config's
    index position in the grid, used to find neighbours for the plateau check."""
    if not grid:
        return [{}], [()]
    names = list(grid)
    idx_ranges = [range(len(grid[n])) for n in names]
    configs, coords = [], []
    for coord in itertools.product(*idx_ranges):
        configs.append({n: grid[n][i] for n, i in zip(names, coord)})
        coords.append(coord)
    return configs, coords


def grid_neighbours(coords: list[tuple[int, ...]], i: int) -> list[int]:
    """Configs one grid step away from config i in exactly one parameter."""
    c = np.array(coords[i])
    out = []
    for j, other in enumerate(coords):
        d = np.abs(np.array(other) - c)
        if d.sum() == 1:
            out.append(j)
    return out
