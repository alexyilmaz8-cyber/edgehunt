"""Paper forward tests for passed strategies. See edgehunt/forward.py for the fixed rule.

    python3 forward.py              # start tests for new passes, then update every running test
    python3 forward.py --list       # show every forward test and where it stands
    python3 forward.py --start 65 --universe long   # forward test a strategy you choose
    python3 forward.py --stop 65 --universe long

night.py runs this at the end of every run; it uses no Claude calls. It never reads lab/forward/
(the EMA forward test).
"""
from __future__ import annotations

import argparse
import json

from edgehunt.forward import ensure_schema, start_chosen, start_new, stop, update
from edgehunt.registry import Registry
from edgehunt.universe import get_universe

MARKETS = ("long", "multi", "nq", "gold")


def run_all(verbose: bool = True):
    for u in MARKETS:
        try:
            U = get_universe(u)
            reg = Registry(U.db)
            start_new(reg, u, U, verbose)
            update(reg, u, U, verbose)
        except FileNotFoundError as e:
            if verbose:
                print(f"[{u}] skipped: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--start", type=int, metavar="ID", help="forward test this strategy (your choice)")
    ap.add_argument("--stop", type=int, metavar="ID")
    ap.add_argument("--universe", choices=MARKETS)
    ap.add_argument("--json", action="store_true", help="print one JSON line (for the Trading OS button)")
    a = ap.parse_args()
    if a.start is not None or a.stop is not None:
        if not a.universe:
            ap.error("--universe is needed with --start or --stop")
        U = get_universe(a.universe)
        reg = Registry(U.db)
        if a.start is not None:
            r = start_chosen(reg, a.universe, U, a.start)
            if r["ok"]:
                update(reg, a.universe, U, verbose=False)
        else:
            r = stop(reg, a.stop)
        print(json.dumps(r) if a.json else (f"ok: {r}" if r["ok"] else r["error"]))
        return
    if not a.list:
        run_all()
        return
    for u in MARKETS:
        reg = Registry(get_universe(u).db)
        ensure_schema(reg.db)
        for ft in reg.db.execute("SELECT f.*, h.name FROM forward_tests f JOIN hypotheses h ON h.id=f.hypothesis_id"):
            m = json.loads(ft["metrics_json"] or "{}")
            fig = f", Sharpe {m['ann_sharpe']:.2f} over {m['days']} days" if m else ""
            print(f"[{u}] #{ft['hypothesis_id']} {ft['name'][:60]}: {ft['status']}{fig}")


if __name__ == "__main__":
    main()
