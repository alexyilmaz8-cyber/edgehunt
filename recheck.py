"""Fixed-checkpoint re-checks for ideas the holdout or fresh data could not decide (20 Nov 2026).

    python3 recheck.py              # run every re-check that is due, in all four markets
    python3 recheck.py --list       # show what is waiting and when its next checkpoint is

An idea is re-checked only when 12 (then 24) more months of data exist beyond its first look,
on the whole window from the pinned start to the newest bar, at the stricter bar (PSR >= 0.975,
retention >= 0.5). Two re-checks at most. Each is logged once in holdout_rechecks and never
repeated. Data only grows when you refresh the data files (prepare_nq.py, the multi build, or
edgehunt.fresh.build_fresh for long futures), so most nights nothing is due.

night.py calls this at the end of every run. It uses no Claude calls.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys

import pandas as pd

from edgehunt.holdout import (CHECKPOINT_DAYS, ensure_schema, fresh_look, holdout_recheck, long_extended,
                              pinned_split, due_checkpoint, LABELS)
from edgehunt.pipeline import Hypothesis
from edgehunt.registry import Registry
from edgehunt.runner import bars_for, make_evaluator
from edgehunt.universe import get_universe

MARKETS = ("long", "multi", "nq", "gold")


def _module(idea_id: int, uname: str):
    sub = "strategies" if uname == "gold" else f"strategies_{uname}"
    name = f"{sub}.idea_{idea_id:04d}"
    if name in sys.modules:
        del sys.modules[name]
    return importlib.import_module(name)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_convert(None) if t.tzinfo is not None else t


def waiting(reg) -> list[dict]:
    """Ideas with a re-check still possible: inconclusive holdouts, and seen-holdout passes whose
    fresh look was inconclusive."""
    ensure_schema(reg.db)
    out = []
    for r in reg.db.execute("SELECT * FROM hypotheses WHERE status IN ('inconclusive', 'validated_seen')"):
        kind = "holdout" if r["status"] == "inconclusive" else "fresh"
        looks = reg.db.execute("SELECT checkpoint, metrics_json FROM holdout_rechecks WHERE hypothesis_id=? "
                               "AND kind=? ORDER BY checkpoint", (r["id"], kind)).fetchall()
        if kind == "fresh" and not any(lk["checkpoint"] == 0 for lk in looks):
            first_end = None                     # first fresh look not taken (e.g. too little coverage)
        elif kind == "fresh":
            first_end = json.loads([lk for lk in looks if lk["checkpoint"] == 0][0]["metrics_json"]).get("end")
        else:
            h = reg.db.execute("SELECT metrics_json FROM holdout_log WHERE hypothesis_id=? ORDER BY id LIMIT 1",
                               (r["id"],)).fetchone()
            first_end = json.loads(h["metrics_json"]).get("holdout_end") if h else None
        done = {lk["checkpoint"] for lk in looks if lk["checkpoint"] > 0}
        nxt = None
        if first_end:
            for k, d in enumerate(CHECKPOINT_DAYS, start=1):
                if k not in done:
                    nxt = (k, (_ts(first_end) + pd.Timedelta(days=d)).date().isoformat())
                    break
        out.append({"id": r["id"], "name": r["name"], "status": r["status"], "kind": kind,
                    "timeframe": r["timeframe"], "first_end": first_end, "done": sorted(done), "next": nxt})
    return out


def run(uname: str, verbose: bool = True) -> list[dict]:
    U = get_universe(uname)
    reg = Registry(U.db)
    results = []
    for w in waiting(reg):
        if not w["first_end"] or not w["next"]:
            continue
        idea = reg.db.execute("SELECT id FROM ideas WHERE hypothesis_id=?", (w["id"],)).fetchone()
        if idea is None:
            continue                              # imported trial: no code to re-run
        row = reg.get(w["id"])
        m = json.loads(row["metrics_json"] or "{}")
        params = m.get("params") or m.get("final_params")
        if params is None:
            continue
        mod = _module(idea["id"], uname)
        spec = json.loads(row["spec_json"])
        h = Hypothesis(name=row["name"], family=row["family"], market=row["market"], timeframe=row["timeframe"],
                       direction=spec.get("direction", ""), description=row["description"] or "",
                       mechanism=row["mechanism"] or "", source=row["source"] or "", signal_fn=mod.signal,
                       grid=mod.GRID, variant=str(spec.get("variant", "") or ""))
        tf = row["timeframe"]
        if w["kind"] == "fresh":
            X, _ = long_extended(tf)
            data_end = X.index[-1]
        else:
            df = bars_for(tf) if uname == "gold" else U.load(tf)
            data_end = df.index[-1]
        k = due_checkpoint(_ts(w["first_end"]), _ts(data_end), set(w["done"]))
        if k is None:
            continue
        if verbose:
            print(f"[{uname}] #{w['id']} {row['name'][:70]}: {w['kind']} re-check {k}")
        if w["kind"] == "fresh":
            res = fresh_look(reg, w["id"], h, params, m["oos_ann_sharpe"],
                             lambda X, first: make_evaluator(pinned_split(X, uname, tf), reg, U, 200),
                             tf, checkpoint=k, verbose=verbose)
        else:
            ev = make_evaluator(pinned_split(df, uname, tf), reg, None if uname == "gold" else U, 200)
            res = holdout_recheck(reg, w["id"], h, params, m["oos_ann_sharpe"], ev, k, verbose=verbose)
        results.append({"market": uname, "id": w["id"], "kind": w["kind"], "checkpoint": k, "status": res["status"]})
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--universe", choices=MARKETS)
    a = ap.parse_args()
    for u in ([a.universe] if a.universe else MARKETS):
        try:
            if a.list:
                for w in waiting(Registry(get_universe(u).db)):
                    nxt = f"checkpoint {w['next'][0]} once data reaches {w['next'][1]}" if w["next"] else "no more checkpoints"
                    print(f"[{u}] #{w['id']} {w['name'][:60]}  {LABELS.get(w['status'])}  ({w['kind']}): {nxt}")
            else:
                for r in run(u):
                    print(f"[{u}] #{r['id']} {r['kind']} re-check {r['checkpoint']} -> {LABELS.get(r['status'], r['status'])}")
        except FileNotFoundError as e:
            print(f"[{u}] skipped: {e}")


if __name__ == "__main__":
    main()
