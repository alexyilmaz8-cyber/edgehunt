"""The RDTA research loop: search -> screen -> read -> code -> test -> record, repeated.

    python3 loop.py                    # run until a strategy is validated or ideas run out
    python3 loop.py --max-tests 5      # stop after testing 5 ideas
    python3 loop.py --search           # also run a fresh paper search first

Each cycle:
  1. quick-screen any unscored papers (Claude Haiku, 25 abstracts per request)
  2. fetch free full texts (arXiv, open-access repositories) for the best candidates, and
     re-queue papers previously skipped because the abstract lacked detail
  3. fully read the best unread papers scoring 6+ (Claude Sonnet), full text where found
     -> proposed ideas
  4. for each proposed idea: Claude writes strategies/idea_NNNN.py, the code is checked
     (imports, fixed parameters, no look-ahead), then the full test battery runs
     (if the code turns out to use future data on the real series, no result is computed and
     Claude rewrites the file once with the error in hand)
  5. every verdict is recorded; failures raise the bar for the next idea

It stops when an idea passes research AND the locked holdout, when there is nothing
left to read or test, or at --max-tests. A validated idea is a reason to paper trade,
not to trade real money.

Everything runs through Claude Code on your plan by default (--backend api for a key).
A log of every run is appended to loop_log.txt.
"""
import argparse
import importlib
import json
import os
import sys
import time
from datetime import datetime

from edgehunt.codegen import file_header, generate
from edgehunt.extract import ClaudeCodeCLI, extract, triage_papers
from edgehunt.fulltext import fetch_many
from edgehunt.papers import PaperStore
from edgehunt.registry import Registry
from edgehunt.runner import test_idea

LOG = "loop_log.txt"


def log(msg: str):
    line = f"{datetime.now():%Y-%m-%d %H:%M} {msg}"
    print(line)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def strategy_module(idea_id: int, universe=None) -> str:
    sub = "strategies" if universe is None or universe.name == "gold" else f"strategies_{universe.name}"
    return f"{sub}.idea_{idea_id:04d}"


def write_strategy(store: PaperStore, client, idea_id: int, spec: dict, universe=None,
                   feedback: dict | None = None) -> bool:
    """Have Claude write and check the idea's strategy file. Records failures on the idea."""
    res = generate(client, spec, universe=universe, feedback=feedback)
    if not res["ok"]:
        # code that still differs from the rule after review goes to Alex, not to the bin
        status = "unsupported" if not res["supported"] else ("review" if res.get("mismatch") else "codegen_failed")
        store.db.execute("UPDATE ideas SET status=?, note=? WHERE id=?",
                         (status, res["error"][:500], idea_id))
        store.db.commit()
        if status == "review" and res.get("code"):          # keep the code for Alex to read
            folder = strategy_module(idea_id, universe).split(".")[0]
            os.makedirs(folder, exist_ok=True)
            with open(f"{folder}/idea_{idea_id:04d}_review.py", "w") as f:
                f.write(f"# NOT TESTED: an independent review found differences from the rule.\n"
                        f"# {res['error'][:900]}\n\n" + res["code"].rstrip() + "\n")
        log(f"  idea #{idea_id} {status}: {res['error'][:160]}")
        return False
    folder = strategy_module(idea_id, universe).split(".")[0]
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(f"{folder}/__init__.py"):
        open(f"{folder}/__init__.py", "w").close()
    path = f"{folder}/idea_{idea_id:04d}.py"
    with open(path, "w") as f:
        f.write(file_header(idea_id, spec, res) + res["code"].rstrip() + "\n")
    log(f"  wrote {path}" + (f" ({len(res['deviations'])} choices noted)" if res["deviations"] else ""))
    return True


def proposed_ideas(store: PaperStore) -> list:
    return store.db.execute("SELECT * FROM ideas WHERE status='proposed' ORDER BY "
                            "CASE json_extract(spec_json,'$.priority') WHEN 'high' THEN 0 "
                            "WHEN 'medium' THEN 1 ELSE 2 END, id").fetchall()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", choices=["gold", "multi", "long", "nq"], default="gold",
                    help="gold = XAUUSD; multi = 21 markets 2010-2026; long = 54 futures 1980-2024 with carry; "
                         "nq = Nasdaq 100 futures 15m-1w with the S&P 500 as a second leg")
    ap.add_argument("--db", default=None, help="default: rdta.sqlite (gold) / rdta_multi.sqlite (multi)")
    ap.add_argument("--backend", choices=["cli", "api"], default="cli")
    ap.add_argument("--papers-per-cycle", type=int, default=5)
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--min-triage", type=float, default=6)
    ap.add_argument("--search", action="store_true", help="run find_papers' default search first")
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--no-fulltext", action="store_true", help="read abstracts only")
    a = ap.parse_args()
    from edgehunt.universe import get_universe
    uni = get_universe(a.universe)
    a.db = a.db or uni.db
    global LOG
    LOG = "loop_log.txt" if uni.name == "gold" else f"loop_log_{uni.name}.txt"

    if a.backend == "cli":
        client = ClaudeCodeCLI()
    else:
        import anthropic
        client = anthropic.Anthropic()
    store = PaperStore(a.db)
    reg = Registry(a.db)
    log(f"=== loop start [{uni.name}]: {reg.trial_stats()[0]} trials in registry")

    if a.search:
        from edgehunt.papers import search_all
        from find_papers import GOLD_QUERIES
        st = search_all(store, uni.queries or GOLD_QUERIES, 25, verbose=False)
        log(f"search: {st['new']} new papers ({len(st['errors'])} source errors); "
            f"re-ranked {store.rerank()}, {store.dedupe()} duplicates")

    tests = 0
    try:
        tests = _cycles(a, uni, client, store, reg)
    except RuntimeError as e:
        if "limit" not in str(e).lower():
            raise
        log(f"stopped: Claude usage limit reached ({str(e)[-80:]}). Rerun later; nothing is lost.")
    c = store.counts()
    log(f"=== loop end: {reg.trial_stats()[0]} trials in registry; ideas {c['ideas']}")


def _cycles(a, uni, client, store, reg) -> int:
    tests = 0
    retried = set()
    while tests < a.max_tests:
        n = triage_papers(store, client, verbose=False, universe=uni)
        if n:
            log(f"screened {n} new papers")

        ideas = proposed_ideas(store)
        if not ideas and not a.no_fulltext:
            ft = fetch_many(store.db, a.min_triage, a.papers_per_cycle * 2, verbose=False)
            if ft["ok"] or ft["failed"] or ft["none_found"]:
                log(f"full text: {ft['ok']} found, {ft['failed'] + ft['none_found']} without a free copy"
                    + (f", {ft['requeued']} skipped papers re-queued" if ft["requeued"] else ""))
        if not ideas:
            before = store.db.execute("SELECT COUNT(*) FROM ideas").fetchone()[0]
            res = extract(store, reg, client, a.papers_per_cycle, min_triage=a.min_triage, verbose=False,
                          universe=uni)
            read = len({r["paper"] for r in res})
            added = store.db.execute("SELECT COUNT(*) FROM ideas").fetchone()[0] - before
            log(f"read {read} papers -> {added} ideas")
            if read == 0:
                log("nothing left scoring 6+ to read: run with --search, or lower --min-triage")
                break
            continue

        idea = ideas[0]
        spec = json.loads(idea["spec_json"])
        log(f"idea #{idea['id']}: {spec['name']} [{spec['timeframe']}, {spec['priority']}]")
        if not write_strategy(store, client, idea["id"], spec, uni):
            continue
        mod_name = strategy_module(idea["id"], uni)
        if mod_name in sys.modules:
            del sys.modules[mod_name]
        mod = importlib.import_module(mod_name)
        try:
            out = test_idea(a.db, idea["id"], mod, n_perm=a.n_perm, verbose=True, universe=uni)
        except Exception as e:
            store.db.execute("UPDATE ideas SET status='test_error', note=? WHERE id=?",
                             (f"{type(e).__name__}: {e}"[:500], idea["id"]))
            store.db.commit()
            log(f"  test error: {type(e).__name__}: {e}")
            continue
        if out.get("stage") == "lookahead" and idea["id"] not in retried:
            # The code used future data on the real series. No performance was computed, so this
            # is a coding fault, not a result: un-count the trial and let Claude fix the file once.
            retried.add(idea["id"])
            log(f"  look-ahead on real data ({out['reason'][:110]}); regenerating the code once")
            reg.finish(out["hypothesis_id"], "error", "look-ahead on real data: " + out["reason"], "code")
            store.db.execute("UPDATE ideas SET status='proposed', hypothesis_id=NULL, note=? WHERE id=?",
                             ("code regenerated after a look-ahead failure on real data", idea["id"]))
            store.db.commit()
            with open(mod.__file__) as f:
                fb = {"error": out["reason"], "code": f.read()}
            if not write_strategy(store, client, idea["id"], spec, uni, feedback=fb):
                continue
            del sys.modules[mod_name]
            importlib.invalidate_caches()
            mod = importlib.import_module(mod_name)
            try:
                out = test_idea(a.db, idea["id"], mod, n_perm=a.n_perm, verbose=True, universe=uni)
            except Exception as e:
                store.db.execute("UPDATE ideas SET status='test_error', note=? WHERE id=?",
                                 (f"{type(e).__name__}: {e}"[:500], idea["id"]))
                store.db.commit()
                log(f"  test error: {type(e).__name__}: {e}")
                continue
        tests += 1
        m = out["metrics"]
        sr = f"OOS Sharpe {m['oos_ann_sharpe']:+.2f}, DSR {m['dsr']:.3f}" if m else ""
        log(f"  -> {out['final']}  {sr}  {out['reason'][:120]}")
        if out["final"] in ("validated", "confirmed"):
            log(f"*** idea #{idea['id']} {out['final'].upper()}. Next: forward paper trading, not real money.")
            break
        if out["final"] in ("validated_seen", "inconclusive"):
            log(f"*** idea #{idea['id']} {out['final']}: kept for re-checks at fixed checkpoints")
        time.sleep(1)
    return tests


if __name__ == "__main__":
    main()
