"""Re-score every past trial under the luck benchmark fixed on 19 Nov 2026. Writes a separate table,
`rescore_20261119`, in each registry; the original verdicts in `hypotheses` are not changed.

    python3 rescore.py              # all four registries; prints what changes

How: each trial's stored out-of-sample Sharpe, bar count and probability-of-skill (PSR vs zero) give
back the exact standard error the original test used (it includes the skew and fat-tail adjustment).
The new benchmark is then recomputed the way pipeline.py now does it: the chance spread 1/T, and the
number of distinct signal families tried up to and including that trial. Every other check (trades,
permutation, PBO, plateau, the 1.0 floor) keeps its stored result.

A trial that would now pass research shows as 'candidate (awaiting holdout)'. Its one holdout look is
NOT taken here: that is Alex's decision, because a look can never be undone.
"""
import json
import sqlite3

import numpy as np
from scipy.stats import norm

from edgehunt.pipeline import Criteria
from edgehunt.stats import expected_max_sharpe

DBS = {"nq": "rdta_nq.sqlite", "long": "rdta_long.sqlite", "multi": "rdta_multi.sqlite", "gold": "rdta.sqlite"}
COUNTED = ("rejected", "candidate", "holdout_failed", "validated", "prior_rejected", "real_small",
           "validated_seen", "inconclusive", "confirmed", "fresh_failed")
TABLE = "rescore_20261119"


def fam(r):
    return " ".join(str(r["family"] or r["name"] or "").lower().split())


def rescore(db):
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    crit = Criteria()
    rows = c.execute("SELECT * FROM hypotheses ORDER BY id").fetchall()
    c.execute(f"DROP TABLE IF EXISTS {TABLE}")
    c.execute(f"""CREATE TABLE {TABLE} (hypothesis_id INTEGER PRIMARY KEY, name TEXT, old_status TEXT,
                 old_dsr REAL, old_bar_ann REAL, n_trials INTEGER, n_families INTEGER,
                 new_bar_ann REAL, new_dsr REAL, new_status TEXT, other_failures TEXT, note TEXT)""")
    seen, out = set(), []
    for r in rows:
        m = json.loads(r["metrics_json"] or "{}")
        counted = r["status"] in COUNTED
        if counted:
            seen.add(fam(r))
        if r["status"] not in ("rejected", "candidate", "holdout_failed", "validated", "validated_seen",
                               "inconclusive", "confirmed", "fresh_failed") or m.get("imported"):
            continue
        need = ("oos_sr", "oos_bars", "psr_vs_zero", "oos_ann_sharpe")
        if any(m.get(k) is None for k in need):
            continue
        sr, T = float(m["oos_sr"]), int(m["oos_bars"])
        z0 = norm.ppf(min(max(m["psr_vs_zero"], 1e-12), 1 - 1e-12))
        if sr == 0 or abs(z0) < 1e-6:
            continue
        sd = sr * np.sqrt(T - 1) / z0                      # sqrt of the skew/kurtosis-adjusted denominator
        if not np.isfinite(sd) or sd <= 0:
            continue
        n_fam = len(seen)                                  # families tried up to and including this one
        sr0 = expected_max_sharpe(n_fam, 1.0 / T)
        dsr = float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / sd))
        ann = m["oos_ann_sharpe"] / sr if sr else 0       # sqrt(bars per year)
        other = []
        if T < crit.min_oos_bars or (m.get("trades") or 0) < crit.min_trades:
            other.append("sample")
        if m.get("perm_p", 0) > crit.max_perm_p:
            other.append(f"permutation p={m['perm_p']:.3f}")
        pbo, br = m.get("pbo"), m.get("breadth", 0)
        if pbo is not None and np.isfinite(pbo) and pbo > crit.max_pbo and br < crit.pbo_waiver_breadth:
            other.append(f"PBO {pbo:.2f}")
        if m.get("plateau", 1) < crit.min_plateau:
            other.append(f"plateau {m['plateau']:.2f}")
        luck_ok = dsr >= crit.min_dsr
        size_ok = m["oos_ann_sharpe"] >= crit.min_ann_sharpe
        if r["status"] in ("holdout_failed", "validated", "validated_seen", "inconclusive", "confirmed", "fresh_failed"):
            new = r["status"]                              # its holdout look is already spent
            note = "holdout already used; verdict stands"
        elif luck_ok and not other and size_ok:
            new = "candidate (awaiting holdout)"
            note = "passes research under the fixed benchmark; one holdout look is Alex's call"
        elif luck_ok and not other:
            new = "real_small"
            note = "real but below the 1.0 floor: kept as a building block"
        else:
            new = "rejected"
            note = ""
        c.execute(f"INSERT INTO {TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (r["id"], r["name"], r["status"], m.get("dsr"), m.get("sr0_ann"), m.get("n_trials"), n_fam,
                   sr0 * ann, dsr, new, "; ".join(other), note))
        out.append((r["id"], r["name"], r["status"], m["oos_ann_sharpe"], m.get("dsr"), dsr, new, other))
    c.commit()
    return out


if __name__ == "__main__":
    for u, db in DBS.items():
        res = rescore(db)
        changed = [x for x in res if x[6] not in ("rejected", x[2])]
        print(f"[{u}] {len(res)} trials re-scored; {len(changed)} change verdict")
        for hid, name, old, s, d0, d1, new, other in changed:
            print(f"   #{hid} {name[:60]}: OOS Sharpe {s:+.2f}, DSR {d0:.2f} -> {d1:.2f}: {old} -> {new}")
