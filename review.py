"""Ideas waiting for Alex: possible duplicates and code that an independent review flagged.

    python3 review.py                         # list everything waiting, all markets
    python3 review.py --universe long         # one market
    python3 review.py --show 15 --universe nq # the idea next to the one it may duplicate
    python3 review.py --approve 15 --universe nq   # test it (counted as its own idea)
    python3 review.py --drop 15 --universe nq      # it really is a duplicate; do not test

Added 19 Nov 2026 after the false-negative audit: possible duplicates used to be dropped
automatically, and 2 of the 6 dropped were different rules. Nothing is tested or dropped from
here without you.
"""
import argparse
import json
import sqlite3

DBS = {"nq": "rdta_nq.sqlite", "long": "rdta_long.sqlite", "multi": "rdta_multi.sqlite", "gold": "rdta.sqlite"}


def rows(db):
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    return c, c.execute("SELECT id, status, note, spec_json FROM ideas WHERE status='review' ORDER BY id").fetchall()


def matched(c, spec, note):
    """The tested idea or proposal this one may duplicate, by name from the note or by family."""
    name = None
    if "'" in (note or ""):
        name = note.split("'")[1]
    q = c.execute("SELECT name, description, family, reason FROM hypotheses WHERE name=? OR family=? LIMIT 1",
                  (name or "", spec.get("family", ""))).fetchone()
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", choices=list(DBS))
    ap.add_argument("--show", type=int)
    ap.add_argument("--approve", type=int)
    ap.add_argument("--drop", type=int)
    a = ap.parse_args()
    unis = [a.universe] if a.universe else list(DBS)
    if (a.show or a.approve or a.drop) and not a.universe:
        raise SystemExit("say which market: --universe nq|long|multi|gold")
    for u in unis:
        c, rs = rows(DBS[u])
        if a.approve or a.drop:
            iid = a.approve or a.drop
            r = c.execute("SELECT spec_json, status FROM ideas WHERE id=?", (iid,)).fetchone()
            if not r or r["status"] != "review":
                raise SystemExit(f"idea #{iid} in {u} is not waiting for review")
            if a.approve:
                spec = json.loads(r["spec_json"])
                spec["variant"] = f"idea-{iid}"       # its own fingerprint: tested as a separate idea
                c.execute("UPDATE ideas SET status='proposed', spec_json=?, note=? WHERE id=?",
                          (json.dumps(spec), "approved by Alex after review", iid))
                print(f"idea #{iid} approved: the next run will code and test it")
            else:
                c.execute("UPDATE ideas SET status='duplicate', note=? WHERE id=?",
                          ("confirmed duplicate by Alex after review", iid))
                print(f"idea #{iid} dropped as a duplicate")
            c.commit()
            return
        for r in rs:
            spec = json.loads(r["spec_json"])
            if a.show and r["id"] != a.show:
                continue
            print(f"[{u}] idea #{r['id']}: {spec.get('name')}  ({spec.get('timeframe')}, {spec.get('direction')})")
            print(f"    why waiting: {r['note']}")
            if a.show:
                print(f"\n    THIS RULE:\n    {spec.get('signal_rule')}\n")
                m = matched(c, spec, r["note"])
                if m:
                    print(f"    MAY DUPLICATE: {m['name']} [{m['family']}]\n    {m['description']}\n    result: {m['reason']}")
        if not rs and not a.show:
            print(f"[{u}] nothing waiting")


if __name__ == "__main__":
    main()
