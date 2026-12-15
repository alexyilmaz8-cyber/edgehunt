"""Stage 3: test one proposed idea with the full, fixed test battery.

    python3 run_idea.py 1                 # uses strategies/idea_0001.py
    python3 run_idea.py 7 --generate      # have Claude write strategies/idea_0007.py first

The strategy file holds only TIMEFRAME, GRID and signal(df, **params). Everything
else is fixed infrastructure: data, costs, holdout split, walk-forward, deflated
Sharpe (counting every trial in the registry), PBO, permutation test, parameter
plateau, look-ahead checks, and a single holdout look for anything that passes.
"""
import argparse
import importlib
import json
import os
import sys

from edgehunt.papers import PaperStore
from edgehunt.runner import test_idea


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("idea_id", type=int)
    ap.add_argument("--universe", choices=["gold", "multi", "long", "nq"], default="gold")
    ap.add_argument("--db", default=None)
    ap.add_argument("--generate", action="store_true", help="have Claude write the strategy file")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--no-holdout", action="store_true", help="stop after the research stage")
    a = ap.parse_args()
    from edgehunt.universe import get_universe
    uni = get_universe(a.universe)
    a.db = a.db or uni.db
    store = PaperStore(a.db)
    row = store.db.execute("SELECT * FROM ideas WHERE id=?", (a.idea_id,)).fetchone()
    if row is None:
        sys.exit(f"no idea #{a.idea_id}")
    if row["status"] != "proposed":
        sys.exit(f"idea #{a.idea_id} has status '{row['status']}', not 'proposed'")
    spec = json.loads(row["spec_json"])
    from loop import strategy_module
    modname = strategy_module(a.idea_id, uni)
    path = modname.replace(".", "/") + ".py"

    if a.generate:
        from loop import write_strategy  # shared with the loop
        from edgehunt.extract import ClaudeCodeCLI
        if not write_strategy(store, ClaudeCodeCLI(), a.idea_id, spec, uni):
            sys.exit("code generation failed; see the idea's note (--list in extract_ideas.py)")
    if not os.path.exists(path):
        sys.exit(f"{path} not found; write it by hand or pass --generate")

    mod = importlib.import_module(modname)
    print(f"idea #{a.idea_id}: {spec['name']}")
    out = test_idea(a.db, a.idea_id, mod, holdout=not a.no_holdout, n_perm=a.n_perm, universe=uni)
    print(f"\nidea #{a.idea_id} -> {out['final']}")


if __name__ == "__main__":
    main()
