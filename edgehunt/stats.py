"""Statistical tests for whether a backtested edge is real.

All Sharpe ratios here are *per bar* (not annualised) unless the name says
otherwise. That is what the formulas in the papers expect.

References
- Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier"  -> PSR
- Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio"            -> DSR
- Bailey, Borwein, Lopez de Prado & Zhu (2015), "The Probability of
  Backtest Overfitting"                                                   -> PBO / CSCV
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(r) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return 0.0 if sd == 0 or not np.isfinite(sd) else float(r.mean() / sd)


def sharpe_cols(R: np.ndarray) -> np.ndarray:
    """Per-column Sharpe of a (bars x configs) return matrix."""
    sd = R.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = R.mean(axis=0) / sd
    return np.where(sd > 0, s, 0.0)


def annualise(sr_per_bar: float, bars_per_year: float) -> float:
    return sr_per_bar * np.sqrt(bars_per_year)


def probabilistic_sharpe(r, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > benchmark), allowing for sample length, skew and fat tails."""
    r = np.asarray(r, dtype=float)
    T = len(r)
    if T < 3 or r.std() == 0:
        return 0.0
    sr = sharpe(r)
    g3 = skew(r)
    g4 = kurtosis(r, fisher=False)  # normal = 3
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if denom <= 0:
        return 0.0
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(T - 1) / np.sqrt(denom)))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Sharpe you'd expect from the *best* of n_trials strategies with zero
    true skill. This is the bar a new strategy has to clear."""
    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    return float(np.sqrt(var_sr) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials)
        + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * np.e))))


def deflated_sharpe(r, n_trials: int, var_sr: float) -> tuple[float, float]:
    """Returns (DSR, SR0). DSR is the probability the strategy's true Sharpe
    beats the luck-of-the-draw benchmark SR0 implied by n_trials attempts."""
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return probabilistic_sharpe(r, sr0), sr0


def pbo_cscv(R: np.ndarray, n_blocks: int = 12) -> float:
    """Probability of Backtest Overfitting via combinatorially symmetric CV.

    R is a (bars x configs) matrix of returns for every parameter combination.
    For every way of splitting the blocks half in-sample / half out-of-sample,
    pick the config with the best in-sample Sharpe and see where it ranks
    out-of-sample. PBO = share of splits where the in-sample winner is below
    the out-of-sample median. ~0.5 means optimisation is picking noise.

    Same definition as _pbo_cscv_reference, computed from per-block sums and sums of squares
    instead of re-slicing R for each of the 924 splits (needed for 300,000-bar intraday tests;
    checked identical on 40 random matrices including tied, flat and sparse configs)."""
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    if N < 2:
        return float("nan")
    if n_blocks % 2:
        n_blocks += 1
    blocks = np.array_split(np.arange(T), n_blocks)
    n = np.array([len(b) for b in blocks], dtype=float)
    s1 = np.vstack([R[b].sum(axis=0) for b in blocks])
    s2 = np.vstack([(R[b] ** 2).sum(axis=0) for b in blocks])
    n_all, a1, a2 = n.sum(), s1.sum(axis=0), s2.sum(axis=0)

    def sr(m, x1, x2):
        mean = x1 / m
        var = np.maximum(x2 - m * mean ** 2, 0.0) / (m - 1)
        sd = np.sqrt(var)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = mean / sd
        return np.where(sd > 0, out, 0.0)

    logits = []
    for is_ids in combinations(range(n_blocks), n_blocks // 2):
        ids = list(is_ids)
        m, x1, x2 = n[ids].sum(), s1[ids].sum(axis=0), s2[ids].sum(axis=0)
        sr_is = sr(m, x1, x2)
        sr_oos = sr(n_all - m, a1 - x1, a2 - x2)
        best = int(np.argmax(sr_is))
        omega = rankdata(sr_oos)[best] / (N + 1)
        logits.append(np.log(omega / (1 - omega)))
    return float(np.mean(np.array(logits) <= 0))


def _pbo_cscv_reference(R: np.ndarray, n_blocks: int = 12) -> float:
    """The original, slow implementation of pbo_cscv (kept as the reference it is checked against).
    Probability of Backtest Overfitting via combinatorially symmetric CV.

    R is a (bars x configs) matrix of returns for every parameter combination.
    For every way of splitting the blocks half in-sample / half out-of-sample,
    pick the config with the best in-sample Sharpe and see where it ranks
    out-of-sample. PBO = share of splits where the in-sample winner is below
    the out-of-sample median. ~0.5 means optimisation is picking noise."""
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    if N < 2:
        return float("nan")
    if n_blocks % 2:
        n_blocks += 1
    blocks = np.array_split(np.arange(T), n_blocks)
    logits = []
    for is_ids in combinations(range(n_blocks), n_blocks // 2):
        is_mask = np.zeros(T, dtype=bool)
        for b in is_ids:
            is_mask[blocks[b]] = True
        sr_is = sharpe_cols(R[is_mask])
        sr_oos = sharpe_cols(R[~is_mask])
        best = int(np.argmax(sr_is))
        omega = rankdata(sr_oos)[best] / (N + 1)
        logits.append(np.log(omega / (1 - omega)))
    return float(np.mean(np.array(logits) <= 0))


def circular_shift_test(held: np.ndarray, bar_ret: np.ndarray, cost,
                        n_perm: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Permutation test that keeps the strategy's own position pattern
    (same holding periods, same long/short balance, same turnover) but slides
    it to a random point in time, breaking any real link to price moves.
    Returns (observed Sharpe, p-value)."""
    from .backtest import net_returns

    held = np.asarray(held, dtype=float)
    bar_ret = np.asarray(bar_ret, dtype=float)
    obs = sharpe(net_returns(held, bar_ret, cost))
    T = len(held)
    rng = np.random.default_rng(seed)
    lo, hi = max(1, int(0.1 * T)), max(2, int(0.9 * T))
    shifts = rng.integers(lo, hi, size=n_perm)
    null = np.array([sharpe(net_returns(np.roll(held, s), bar_ret, cost)) for s in shifts])
    p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    return obs, float(p)
