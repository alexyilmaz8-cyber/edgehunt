"""Stage 3b: run one idea's strategy module through the fixed test battery."""
from __future__ import annotations

import json

import numpy as np

from .auxdata import AUX_DIR, join_aux, weekly_bars
from .data import daily_bars, load_csv, resample_ohlc, split_holdout  # noqa: F401  (split_holdout kept for callers)
from .holdout import fresh_look, pinned_split
from .pipeline import Criteria, Evaluator, Hypothesis
from .registry import Registry
from .stats import sharpe

DATA = "data/xauusd_1h.csv"
COST_POINTS = 0.15          # $ per oz per side, $0.30 round trip (same as the lab project)
HOLDOUT_FRAC = 0.2


def bars_for(timeframe: str, data_path: str = DATA, aux_dir: str = AUX_DIR):
    h1 = load_csv(data_path)
    if timeframe == "1h":
        return h1
    if timeframe == "4h":
        return resample_ohlc(h1, "4h")
    d = join_aux(daily_bars(h1), aux_dir=aux_dir)
    if timeframe == "1d":
        return d
    if timeframe == "1w":
        return weekly_bars(d)
    raise ValueError(f"unsupported timeframe {timeframe}")


def make_evaluator(split, reg, universe=None, n_perm: int = 2000) -> Evaluator:
    if universe is None or universe.name == "gold":
        return Evaluator(split, reg, cost_points=COST_POINTS, criteria=Criteria(), n_perm=n_perm)
    return Evaluator(split, reg, criteria=Criteria(), n_perm=n_perm, assets_map=universe.assets_map,
                     asset_bps=universe.asset_bps, max_abs=universe.max_abs, market=universe.market,
                     cost_frame=universe.cost_frame() if universe.cost_frame else None)


def test_idea(db_path: str, idea_id: int, mod, holdout: bool = True, n_perm: int = 2000,
              data_path: str = DATA, verbose: bool = True, universe=None) -> dict:
    """Evaluate, run the holdout if it passes research, and record the verdict
    against the idea. Returns {'final': ..., 'metrics': ..., 'hypothesis_id': ...}."""
    reg = Registry(db_path)
    db = reg.db
    row = db.execute("SELECT * FROM ideas WHERE id=?", (idea_id,)).fetchone()
    spec = json.loads(row["spec_json"])

    uname = "gold" if universe is None else universe.name
    df = bars_for(mod.TIMEFRAME, data_path) if uname == "gold" else universe.load(mod.TIMEFRAME)
    split = pinned_split(df, uname, mod.TIMEFRAME)          # holdout start pinned to a date (20 Nov 2026)
    ev = make_evaluator(split, reg, universe, n_perm)
    market = "XAUUSD" if uname == "gold" else universe.market
    if verbose:
        print(f"  {split.describe()}")
        print(f"  bars/year {ev.bpy:.0f}, {int(np.prod([len(v) for v in mod.GRID.values()]))} configs, "
              f"{reg.trial_stats()[0]} prior trials")

    h = Hypothesis(name=spec["name"], family=spec["family"], market=market,
                   timeframe=mod.TIMEFRAME, direction=spec["direction"],
                   description=spec["signal_rule"], mechanism=spec["mechanism"],
                   source=spec.get("source", ""), signal_fn=mod.signal, grid=mod.GRID,
                   variant=str(spec.get("variant", "") or ""))
    res = ev.evaluate(h, verbose=verbose)
    m = res.get("metrics") or {}
    if verbose and m:
        if "close" in df.columns:
            r_bh = df["close"].pct_change().fillna(0).values[: split.cut]
            bh = f"buy-and-hold research Sharpe {sharpe(r_bh) * np.sqrt(ev.bpy):+.2f}"
        else:   # equal-risk long-only benchmark across the universe
            R = df[list(universe.assets_map)].pct_change().iloc[: split.cut]
            vol = R.rolling(60).std().shift(1)
            w = (1 / vol).div((1 / vol).notna().sum(axis=1), axis=0)
            r_bh = (w * R).sum(axis=1).fillna(0).values
            bh = f"equal-risk long-only research Sharpe {sharpe(r_bh) * np.sqrt(ev.bpy):+.2f}"
        print(f"  OOS Sharpe {m['oos_ann_sharpe']:+.2f}, return {m['oos_ann_return']:+.1%}/yr, "
              f"max DD {m['oos_max_dd']:.1%}, {m['trades']} position changes; {bh}")

    final = res["status"]
    if final == "candidate" and holdout:
        if verbose:
            print("  passed research -> one look at the locked holdout")
        ho = ev.holdout(res["id"], h, verbose=verbose, universe=uname)
        final = ho["status"]
        m = {**m, **ho["metrics"]}
        if final == "validated_seen":         # seen holdout: check once on never-used fresh data
            if verbose:
                print("  passed the seen holdout -> one look at the fresh data (Apr 2024 onwards)")
            try:
                fl = fresh_look(reg, res["id"], h, ho["metrics"]["params"], m["oos_ann_sharpe"],
                                lambda X, first: make_evaluator(pinned_split(X, uname, mod.TIMEFRAME),
                                                                reg, universe, n_perm),
                                mod.TIMEFRAME, verbose=verbose)
                final = fl["status"] if fl["status"] != "no_fresh_coverage" else final
                m = {**m, "fresh": fl["metrics"]}
            except Exception as e:      # the fresh look is a bonus check; never lose the result
                if verbose:
                    print(f"  fresh look failed to run: {type(e).__name__}: {e}")

    # a registry match is only a *possible* duplicate: Alex reviews it (review.py) instead of it being dropped
    idea_status = {"skipped": "review", "error": "test_error"}.get(final, "tested")
    db.execute("UPDATE ideas SET status=?, hypothesis_id=?, note=? WHERE id=?",
               (idea_status, res.get("id"), f"{final}: {res.get('reason', '')}"[:500], idea_id))
    db.commit()
    return {"final": final, "metrics": m, "hypothesis_id": res.get("id"),
            "reason": res.get("reason", ""), "stage": res.get("stage")}
