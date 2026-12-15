"""Seed the long-history registry (rdta_long.sqlite) with what has already been tried.

    python3 seed_prior_long.py

1. Every trial from the multi-market track (rdta_multi.sqlite: 7 tsmom priors + tested ideas).
   Different universe and dates (2010-2026), but overlapping markets and years, so they count
   towards the trial total and the deflated Sharpe bar. Their market label stays MULTI21, so
   an idea may be re-tested on the long data (Claude marks it variant_of_tested).
2. The dry run done while building this universe (3 Nov 2026): 12-month trend + 4-week carry,
   weekly, inverse-vol, all 54 futures. It passed research (OOS Sharpe 1.26, DSR 1.00,
   permutation p 0.002, PBO 0.00 on 1980-2015) and FAILED the locked holdout (2015-2024 Sharpe
   0.26, retention 0.21). It used up a holdout look, so it is recorded as a real LONG54 trial
   with its holdout look logged: the agent must not get a fresh holdout test of the same idea.
Safe to run more than once.
"""
import json
import sqlite3
import sys

from edgehunt import Registry
from edgehunt.registry import COUNTED

DRY_RUN = {
    "name": "Trend (12m) + carry (4w), weekly, all 54 futures [dry run]",
    "family": "trend plus carry blend",
    "market": "LONG54", "timeframe": "1w", "direction": "long-short",
    "description": "per market: (1-w) * sign(52-week return) + w * sign(4-week mean roll yield); "
                   "inverse 26-week vol sizing to ~10% portfolio vol; grid lookback 26/52 weeks, "
                   "carry weight 0/0.5",
    "mechanism": "trend: slow diffusion of information and hedging flows; carry: compensation "
                 "for hedging pressure / inventory risk",
    "source": "built-in dry run while validating the long universe (3 Nov 2026)",
    "grid": {"lookback_weeks": [26, 52], "carry_weight": [0.0, 0.5]},
}
DRY_METRICS = {"oos_ann_sharpe": 1.26, "dsr": 1.0, "perm_p": 0.002, "pbo": 0.0, "plateau": 0.79,
               "final_params": {"lookback_weeks": 52, "carry_weight": 0.5},
               "holdout_ann_sharpe": 0.26, "holdout_psr": 0.776, "retention": 0.21}

if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else "rdta_long.sqlite"
    src = sys.argv[2] if len(sys.argv) > 2 else "rdta_multi.sqlite"
    reg = Registry(db)

    added = 0
    m = sqlite3.connect(src)
    m.row_factory = sqlite3.Row
    q = f"SELECT * FROM hypotheses WHERE status IN ({','.join('?' * len(COUNTED))}) ORDER BY id"
    for r in m.execute(q, COUNTED):
        met = json.loads(r["metrics_json"] or "{}")
        hid = reg.import_prior(
            r["name"], r["family"] or "", "MULTI21", r["timeframe"] or "",
            r["description"] or "",
            f"tested on the 21-market 2010-2026 set: {r['status']}: {(r['reason'] or '')[:300]}",
            r["source"] or "rdta_multi.sqlite",
            direction=json.loads(r["spec_json"] or "{}").get("direction", ""),
            oos_ann_sharpe=met.get("oos_ann_sharpe"))
        added += hid is not None

    if reg.find(DRY_RUN) is None:
        hid = reg.register(DRY_RUN)
        reg.finish(hid, "holdout_failed",
                   "passed research 1980-2015 (OOS Sharpe 1.26, DSR 1.00) but holdout 2015-2024 "
                   "Sharpe 0.26, PSR 0.78, retention 0.21", "holdout",
                   oos_sr=1.26 / 52 ** 0.5, oos_n=1584, metrics=DRY_METRICS)
        reg.log_holdout(hid, False, DRY_METRICS)
        added += 1

    n, srs = reg.trial_stats(annualised=True)
    print(f"added {added}; long registry counts {n} trials, {reg.holdout_accesses()} holdout look(s)")
