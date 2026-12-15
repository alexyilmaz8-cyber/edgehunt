"""Walk-forward optimisation and the parameter-plateau check."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import (SignalFn, asset_returns, expand_grid, grid_neighbours,
                       held_matrix, net_returns)
from .stats import sharpe, sharpe_cols


@dataclass
class WalkForwardResult:
    oos_index: pd.Index
    oos_held: np.ndarray          # positions actually held out-of-sample
    oos_ret: np.ndarray           # net returns out-of-sample
    oos_bar_ret: np.ndarray       # underlying market returns over the same bars
    fold_params: list[dict]       # parameters chosen for each fold
    configs: list[dict]
    coords: list[tuple]
    R: np.ndarray                 # (research bars x configs) net returns, for PBO
    H: list                       # per config: (research bars x assets) held positions
    meta: dict = field(default_factory=dict)


def walk_forward(df: pd.DataFrame, signal_fn: SignalFn, grid: dict, cost,
                 n_folds: int = 6, train_folds: int | None = None,
                 assets_map: dict | None = None, max_abs: float = 1.0) -> WalkForwardResult:
    """Split research data into n_folds+1 equal chunks. For fold k, pick the
    config with the best net Sharpe on the training chunks, then trade it on
    chunk k+1. Out-of-sample results are the concatenated test chunks.

    train_folds=None -> anchored (expanding) window; an int -> rolling window
    of that many chunks. `cost` is either a per-bar array (gold only) or a
    function cost(df, assets) -> (bars x assets) array for multi-asset signals."""
    configs, coords = expand_grid(grid)

    # Signals are causal (checked separately), so computing each config once on
    # the whole research set and slicing is equivalent to recomputing per fold.
    # Configs may trade different subsets of markets (e.g. a parameter that includes or excludes
    # one market): align them on the union, holding zero in markets a config does not trade.
    raw = [held_matrix(df, signal_fn(df, **c), assets_map, max_abs) for c in configs]
    assets = []
    for _, a in raw:
        assets += [x for x in a if x not in assets]
    H = []
    for h, a in raw:
        if a == assets:
            H.append(h)
            continue
        full = np.zeros((len(df), len(assets)))
        h2 = np.asarray(h, dtype=float).reshape(len(df), -1)
        for j, x in enumerate(a):
            full[:, assets.index(x)] = h2[:, j]
        H.append(full if len(assets) > 1 or h2.ndim > 1 else full[:, 0])
    r = asset_returns(df, assets, assets_map)
    if callable(cost):
        cost_arr = np.asarray(cost(df, assets), dtype=float)
    else:
        cost_arr = np.broadcast_to(np.asarray(cost, dtype=float).reshape(len(df), -1)
                                   if np.ndim(cost) else np.asarray(cost, dtype=float), r.shape)
    R = np.column_stack([net_returns(h, r, cost_arr) for h in H])

    edges = np.linspace(0, len(df), n_folds + 2).astype(int)
    oos_idx, chosen = [], []
    for k in range(1, n_folds + 1):
        start = 0 if train_folds is None else edges[max(0, k - train_folds)]
        tr = slice(start, edges[k])
        te = slice(edges[k], edges[k + 1])
        best = int(np.argmax(sharpe_cols(R[tr])))
        chosen.append(best)
        oos_idx.append((te, best))

    oos_held = np.concatenate([H[j][te] for te, j in oos_idx])
    oos_ret = np.concatenate([R[te, j] for te, j in oos_idx])
    oos_bar = np.concatenate([r[te] for te, _ in oos_idx])
    oos_cost = np.concatenate([cost_arr[te] for te, _ in oos_idx])
    index = df.index[edges[1]:edges[-1]]
    return WalkForwardResult(index, oos_held, oos_ret, oos_bar,
                             [configs[j] for j in chosen], configs, coords, R, H,
                             meta={"param_stability": _stability(chosen), "oos_cost": oos_cost,
                                   "assets": assets})


def _stability(chosen: list[int]) -> float:
    """Share of folds that picked the most common config (1.0 = always the same)."""
    return Counter(chosen).most_common(1)[0][1] / len(chosen)


def plateau_score(R: np.ndarray, coords: list[tuple]) -> float:
    """How much of the best config's Sharpe survives one grid step away.
    Average neighbour Sharpe / best Sharpe. Near 1 = broad plateau (good),
    near 0 or negative = isolated spike (overfit). 1.0 if nothing was optimised."""
    if R.shape[1] == 1:
        return 1.0
    srs = sharpe_cols(R)
    best = int(np.argmax(srs))
    if srs[best] <= 0:
        return 0.0
    nb = grid_neighbours(coords, best)
    if not nb:
        return 1.0
    return float(np.mean(srs[nb]) / srs[best])
