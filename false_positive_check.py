"""How often does the harness wrongly pass a strategy on data with no edge?
Each run uses a fresh registry (n_trials=1), the easiest possible bar."""
import os, tempfile
from edgehunt import Evaluator, Registry, split_holdout
from run_demo import make_prices, hyps, BPY, COST_BPS

N = 40
passes = 0
tested = 0
for s in range(N):
    df = make_prices(phi=0.0, seed=100 + s)
    for h in [x for x in hyps("NULL") if x.name in ("SMA crossover", "Short-term momentum")]:
        db = os.path.join(tempfile.mkdtemp(), "r.sqlite")
        ev = Evaluator(split_holdout(df, 0.2), Registry(db), COST_BPS, BPY, n_perm=300)
        res = ev.evaluate(h, verbose=False)
        tested += 1
        if res["status"] == "error":
            raise SystemExit(f"evaluation error on {h.name}: {res['reason']}")
        if res["status"] == "candidate":
            passes += 1
            print("false candidate:", s, h.name, ev._fmt(res["metrics"]))
print(f"{passes}/{tested} null strategies reached candidate status")
