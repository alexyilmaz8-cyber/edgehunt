"""The evaluator: takes one hypothesis, runs every check, logs the verdict."""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .backtest import (LookaheadError, asset_costs, asset_returns, check_no_lookahead,
                       cost_fraction, count_trades, expand_grid, held_matrix, net_returns)
from .data import DataSplit
from .registry import DuplicateHypothesis, Registry
from .stats import (annualise, circular_shift_test, deflated_sharpe, pbo_cscv,
                    probabilistic_sharpe, sharpe)
from .validation import plateau_score, walk_forward


@dataclass
class Hypothesis:
    """What the LLM stage will produce for each idea it pulls from a paper."""
    name: str
    family: str                 # e.g. "time-series momentum"
    market: str                 # e.g. "XAUUSD"
    timeframe: str              # e.g. "1h"
    direction: str              # "long-short", "long-only", ...
    description: str            # the rule in plain words
    mechanism: str              # WHY it should work (required on purpose)
    source: str                 # paper / URL
    signal_fn: Callable[..., pd.Series]
    grid: dict = field(default_factory=dict)   # keep it small: <= 3-4 params
    variant: str = ""           # set when a flagged possible duplicate was approved for testing

    def spec(self) -> dict:
        try:
            code = inspect.getsource(self.signal_fn)
        except (OSError, TypeError):
            code = None
        return {"name": self.name, "family": self.family, "market": self.market,
                "timeframe": self.timeframe, "direction": self.direction,
                "description": self.description, "mechanism": self.mechanism,
                "source": self.source, "grid": self.grid, "code": code,
                **({"variant": self.variant} if self.variant else {})}


@dataclass
class Criteria:
    min_oos_bars: int = 500
    min_trades: int = 30
    max_params: int = 4
    min_ann_sharpe: float = 1.0      # out-of-sample, after costs
    min_dsr: float = 0.95            # deflated Sharpe probability
    max_pbo: float = 0.30            # probability of backtest overfitting...
    pbo_waiver_breadth: float = 0.50  # ...ignored when the median config keeps >= this share of
                                      # the best config's Sharpe (selection then barely matters)
    max_perm_p: float = 0.05         # circular-shift permutation p-value
    min_plateau: float = 0.50        # neighbour Sharpe / best Sharpe
    holdout_min_psr: float = 0.90    # P(true Sharpe > 0) on the holdout
    holdout_min_retention: float = 0.50   # holdout Sharpe / walk-forward Sharpe


class Evaluator:
    def __init__(self, split: DataSplit, registry: Registry, cost_bps: float = 0.0,
                 bars_per_year: float | None = None, criteria: Criteria | None = None,
                 n_folds: int = 6, n_perm: int = 2000, pbo_blocks: int = 12, seed: int = 0,
                 cost_points: float = 0.0, assets_map: dict | None = None,
                 asset_bps: dict | None = None, max_abs: float = 1.0, market: str = "XAUUSD",
                 cost_frame: pd.DataFrame | None = None):
        if cost_bps <= 0 and cost_points <= 0 and not asset_bps and cost_frame is None:
            raise ValueError("set cost_bps, cost_points or asset_bps: zero-cost backtests are fiction")
        self.split, self.reg = split, registry
        self.cost_bps, self.cost_points = cost_bps, cost_points
        self.assets_map, self.asset_bps, self.max_abs, self.market = assets_map, asset_bps, max_abs, market
        self.cost_frame = cost_frame
        self.bpy = bars_per_year or estimate_bars_per_year(split.research)
        if "close" in split.full.columns:                                   # gold track, per bar
            self.cost_full = cost_fraction(split.full, cost_bps, cost_points)
            self.cost_research = self.cost_full[: split.cut]
        self.c = criteria or Criteria()
        self.n_folds, self.n_perm, self.pbo_blocks, self.seed = n_folds, n_perm, pbo_blocks, seed

    def cost_fn(self, df: pd.DataFrame, assets: list[str]) -> np.ndarray:
        """(bars x assets) cost fractions: gold at cost_points, others at their defaults,
        or a per-market, per-day cost table when the universe supplies one."""
        if self.cost_frame is not None:
            k = self.cost_frame[assets].reindex(self.cost_frame.index.union(df.index)).ffill()
            return k.reindex(df.index).bfill().to_numpy(dtype=float)
        return asset_costs(df, assets, self.cost_bps, self.cost_points,
                           assets_map=self.assets_map, asset_bps=self.asset_bps)

    # ------------------------------------------------------------------ research
    def evaluate(self, h: Hypothesis, verbose: bool = True) -> dict:
        spec = h.spec()
        try:
            hid = self.reg.register(spec)
        except DuplicateHypothesis as e:
            out = {"name": h.name, "status": "skipped", "reason": str(e)}
            if verbose:
                print(f"[skip] {h.name}: {e}")
            return out

        df = self.split.research
        try:
            if len(h.grid) > self.c.max_params:
                return self._reject(hid, h, "design", f"{len(h.grid)} free parameters "
                                    f"(max {self.c.max_params})", {}, verbose)
            configs, _ = expand_grid(h.grid)
            for cfg in (configs[0], configs[-1]):
                check_no_lookahead(df, h.signal_fn, cfg, assets_map=self.assets_map)

            wf = walk_forward(df, h.signal_fn, h.grid, self.cost_fn, self.n_folds,
                              assets_map=self.assets_map, max_abs=self.max_abs)
            m = self._research_metrics(hid, wf)
        except LookaheadError as e:
            return self._reject(hid, h, "lookahead", str(e), {}, verbose)
        except Exception as e:  # bug in the signal code: don't count it as a trial
            self.reg.finish(hid, "error", f"{type(e).__name__}: {e}", "code")
            if verbose:
                print(f"[error] {h.name}: {type(e).__name__}: {e}")
            return {"id": hid, "name": h.name, "status": "error", "reason": str(e)}

        failures = self._failures(m)
        if failures and all(st == "performance" for st, _ in failures):
            # Every significance, sample and overfitting check passed; only the 1.0 Sharpe floor failed.
            # The edge is real but too small to trade alone: keep it as a building block for combinations.
            reason = f"real but small: {failures[0][1]}; passed the luck, permutation and overfitting checks"
            self.reg.finish(hid, "real_small", reason, "size", oos_sr=m["oos_sr"], oos_n=m["oos_bars"], metrics=m)
            if verbose:
                print(f"[REAL, SMALL] #{hid} {h.name}  {self._fmt(m)}")
            return {"id": hid, "name": h.name, "status": "real_small", "stage": "size",
                    "reason": reason, "metrics": m}
        if failures:
            stage, reason = failures[0][0], "; ".join(f for _, f in failures)
            return self._reject(hid, h, stage, reason, m, verbose)

        self.reg.finish(hid, "candidate", "passed research stage; holdout not yet run",
                        oos_sr=m["oos_sr"], oos_n=m["oos_bars"], metrics=m)
        if verbose:
            print(f"[CANDIDATE] #{hid} {h.name}  {self._fmt(m)}")
        return {"id": hid, "name": h.name, "status": "candidate", "metrics": m}

    def _research_metrics(self, hid: int, wf) -> dict:
        r = wf.oos_ret
        sr = sharpe(r)
        prev_n, prev_ann = self.reg.trial_stats(exclude_id=hid, annualised=True)
        n_trials = prev_n + 1
        # Luck benchmark (deflated Sharpe), changed 19 Nov 2026 after the false-negative audit:
        #  - the spread of Sharpes under "no skill" is the sampling variance of a per-bar Sharpe, 1/T.
        #    The old version used the spread across all past trials, which measures how different the
        #    strategies really are (real edges and real losers), and included this candidate's own
        #    Sharpe, so a stronger strategy raised its own bar. That set the bar 2-3x too high.
        #  - close variants of one idea count once: the effective number of tries is the number of
        #    distinct signal families tried (this one included).
        fams = self.reg.trial_families(exclude_id=hid)
        row = self.reg.get(hid)
        this_fam = " ".join(str((row["family"] if row is not None else "") or "").lower().split())
        n_eff = len(fams | {this_fam}) if this_fam else len(fams) + 1
        var_sr = 1.0 / len(r)
        dsr, sr0 = deflated_sharpe(r, n_eff, var_sr)
        # the old benchmark, kept for comparison in the record only
        all_srs = [x / np.sqrt(self.bpy) for x in prev_ann] + [sr]
        var_old = max(np.var(all_srs, ddof=1) if len(all_srs) > 1 else 0.0, 1.0 / len(r))
        dsr_old, sr0_old = deflated_sharpe(r, n_trials, var_old)
        _, perm_p = circular_shift_test(wf.oos_held, wf.oos_bar_ret, wf.meta["oos_cost"],
                                        self.n_perm, self.seed)
        pbo = pbo_cscv(wf.R, self.pbo_blocks) if wf.R.shape[1] > 1 else float("nan")
        return {
            "oos_bars": len(r),
            "oos_sr": sr,
            "oos_ann_sharpe": annualise(sr, self.bpy),
            "oos_ann_return": float(np.mean(r) * self.bpy),
            "oos_max_dd": _max_drawdown(r),
            "trades": count_trades(wf.oos_held),
            "psr_vs_zero": probabilistic_sharpe(r, 0.0),
            "n_trials": n_trials,
            "n_effective_trials": n_eff,
            "sr0_ann": annualise(sr0, self.bpy),
            "dsr": dsr,
            "dsr_old_method": dsr_old,
            "sr0_ann_old_method": annualise(sr0_old, self.bpy),
            "pbo": pbo,
            "breadth": _breadth(wf.R),
            "perm_p": perm_p,
            "plateau": plateau_score(wf.R, wf.coords),
            "param_stability": wf.meta["param_stability"],
            "n_configs": len(wf.configs),
            "final_params": wf.fold_params[-1],
            "fold_params": wf.fold_params,
        }

    def _failures(self, m: dict) -> list[tuple[str, str]]:
        c, f = self.c, []
        if m["oos_bars"] < c.min_oos_bars:
            f.append(("sample", f"only {m['oos_bars']} out-of-sample bars"))
        if m["trades"] < c.min_trades:
            f.append(("sample", f"only {m['trades']} trades"))
        if m["oos_ann_sharpe"] < c.min_ann_sharpe:
            f.append(("performance", f"OOS Sharpe {m['oos_ann_sharpe']:.2f} < {c.min_ann_sharpe}"))
        if m["dsr"] < c.min_dsr:
            f.append(("deflated_sharpe", f"DSR {m['dsr']:.3f} < {c.min_dsr} "
                      f"(luck benchmark {m['sr0_ann']:.2f} after {m['n_trials']} trials)"))
        if m["perm_p"] > c.max_perm_p:
            f.append(("permutation", f"permutation p={m['perm_p']:.3f}"))
        if np.isfinite(m["pbo"]) and m["pbo"] > c.max_pbo and m["breadth"] < c.pbo_waiver_breadth:
            f.append(("overfitting", f"PBO {m['pbo']:.2f} > {c.max_pbo} "
                                     f"(median setting keeps {m['breadth']:.0%} of the best)"))
        if m["plateau"] < c.min_plateau:
            f.append(("overfitting", f"parameter plateau {m['plateau']:.2f} < {c.min_plateau}"))
        return f

    def _reject(self, hid, h, stage, reason, m, verbose) -> dict:
        self.reg.finish(hid, "rejected", reason, stage, oos_sr=m.get("oos_sr"),
                        oos_n=m.get("oos_bars"), metrics=m)
        if verbose:
            print(f"[reject] #{hid} {h.name}  stage={stage}: {reason}")
        return {"id": hid, "name": h.name, "status": "rejected", "stage": stage,
                "reason": reason, "metrics": m}

    # ------------------------------------------------------------------ holdout
    def holdout(self, hid: int, h: Hypothesis, verbose: bool = True, universe: str = "gold") -> dict:
        """One look, ever, per candidate. Uses the parameters chosen in the final
        walk-forward fold, frozen; no re-optimising on the holdout. The pass rule is unchanged;
        what a pass or a miss is called depends on the holdout (see holdout.py, 20 Nov 2026)."""
        from .holdout import LABELS, first_look_status
        import json
        row = self.reg.get(hid)
        if row is None or row["status"] != "candidate":
            raise PermissionError(f"#{hid} is not a candidate (status={row and row['status']})")
        if self.reg.holdout_accesses(hid):
            raise PermissionError(f"holdout already used for #{hid}")
        rm = json.loads(row["metrics_json"])
        params = rm["final_params"]

        full, cut = self.split.full, self.split.cut
        held, assets = held_matrix(full, h.signal_fn(full, **params), self.assets_map, self.max_abs)
        r = net_returns(held[cut:], asset_returns(full, assets, self.assets_map)[cut:],
                        self.cost_fn(full, assets)[cut:])
        held = held[cut:]
        sr_ann = annualise(sharpe(r), self.bpy)
        m = {"holdout_bars": len(r), "holdout_ann_sharpe": sr_ann,
             "holdout_psr": probabilistic_sharpe(r, 0.0),
             "retention": sr_ann / rm["oos_ann_sharpe"] if rm["oos_ann_sharpe"] else 0.0,
             "holdout_max_dd": _max_drawdown(r), "params": params,
             "total_holdout_looks": self.reg.holdout_accesses() + 1,
             "holdout_years": round(len(r) / self.bpy, 2), "bpy": self.bpy,
             "holdout_start": full.index[cut].isoformat(), "holdout_end": full.index[-1].isoformat()}
        passed = (m["holdout_psr"] >= self.c.holdout_min_psr
                  and m["retention"] >= self.c.holdout_min_retention)
        self.reg.log_holdout(hid, passed, m)
        merged = {**rm, **m}
        status = first_look_status(universe, m, passed)
        detail = (f"holdout Sharpe {sr_ann:.2f} over {m['holdout_years']} yrs, PSR {m['holdout_psr']:.2f}, "
                  f"retention {m['retention']:.2f}")
        reason = {
            "validated": "passed research and holdout; paper trade next",
            "validated_seen": "passed research and the seen holdout; fresh-data look next",
            "inconclusive": f"holdout inconclusive ({detail}); re-checked at fixed checkpoints",
        }.get(status, detail)
        self.reg.finish(hid, status, reason, None if status in ("validated", "validated_seen") else "holdout",
                        oos_sr=row["oos_sr"], oos_n=row["oos_n"], metrics=merged)
        if verbose:
            print(f"[{LABELS.get(status, status)}] #{hid} {h.name}  holdout Sharpe {sr_ann:.2f}, "
                  f"PSR {m['holdout_psr']:.3f}, retention {m['retention']:.2f}, "
                  f"holdout looks so far: {m['total_holdout_looks']}")
        return {"id": hid, "passed": passed, "status": status, "metrics": m}

    @staticmethod
    def _fmt(m: dict) -> str:
        return (f"Sharpe {m['oos_ann_sharpe']:.2f} | DSR {m['dsr']:.3f} | "
                f"PBO {m['pbo']:.2f} | perm p {m['perm_p']:.3f} | plateau {m['plateau']:.2f}")


def _breadth(R: np.ndarray) -> float:
    """Median config's research Sharpe as a share of the best config's (0 if the best is <= 0).
    High breadth = nearly every parameter setting works, so picking the best one was not the
    source of the result and PBO (which measures selection luck) is not informative."""
    from .stats import sharpe_cols
    srs = sharpe_cols(np.asarray(R, dtype=float))
    best = float(np.max(srs)) if srs.size else 0.0
    if srs.size < 2 or best <= 0:
        return 0.0
    return float(np.median(srs) / best)


def estimate_bars_per_year(df: pd.DataFrame) -> float:
    """Bars per year measured from the data itself (handles weekends,
    daily breaks and holidays without hard-coding a session calendar)."""
    years = (df.index[-1] - df.index[0]).total_seconds() / (365.25 * 86400)
    return float(len(df) / years) if years > 0 else float("nan")


def _max_drawdown(r: np.ndarray) -> float:
    eq = np.cumsum(np.asarray(r, dtype=float))   # additive, fine for comparison
    return float(np.max(np.maximum.accumulate(eq) - eq)) if len(eq) else 0.0
