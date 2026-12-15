"""The nightly research run: search, score locally, then spend the night's tests where the papers point.

    python3 night.py                    # what launchd runs at 23:00
    python3 night.py --dry-run          # search and score, print the plan, test nothing
    python3 night.py --tests 5 --no-search

Each night:
  1. Search. A market's paper search runs when its last search is a week old or it has nothing left to read
     (free: arXiv, OpenAlex, Semantic Scholar).
  2. Score new abstracts on this Mac with Ollama (gemma4 by default). If Ollama is not running, Claude Haiku
     scores them instead and the log says so.
  3. Route. Every edgehunt market scores a paper against its own brief, so a paper about, say, commodity
     carry ranks high in the 54-futures universe and low for NQ. The night's tests go to the markets with the
     most unread papers scoring 6+, one test at a time. NQ has been searched hardest, so it counts at a
     quarter weight and only gets a test when the other markets are short of papers.
  4. Run edgehunt's own loop (read in full, write the code, test) for each market's share, with Claude on your
     plan. A Claude usage limit stops the night cleanly; nothing is lost.

Everything is written where edgehunt already writes: the registries, the strategy folders and the loop logs,
plus one line per night in night_log.txt. It never touches ../lab/forward/ (the EMA paper forward test) or the
pipeline/ folder, and a validated idea only ever means paper trading, which is Alex's call.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)                       # edgehunt resolves its data and strategy folders from here
sys.path.insert(0, str(HERE))

STATE = HERE / "night_state.json"
NIGHT_LOG = HERE / "night_log.txt"
LOCK = HERE / ".night.lock"
ORDER = ("long", "multi", "gold", "nq")          # "new markets" first; NQ last
WEIGHT = {"nq": 0.25}
SEARCH_EVERY_DAYS = 7


STOP = {"asked": False, "phase": "prep"}


class Stopped(BaseException):          # BaseException: library code that catches Exception cannot swallow it
    pass


def _stop(signum, frame):
    """Stop button / SIGTERM. Before any test starts (search, scoring) stop at once: those steps save as they
    go. Once tests are running, finish the test in hand so no half-written result is left, and start no more."""
    if STOP["asked"]:
        return
    STOP["asked"] = True
    if STOP["phase"] == "prep":
        nlog("stop asked: stopping now (no test had started)")
        raise Stopped()
    nlog("stop asked: finishing the current test, then ending the run")


def nlog(msg: str):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M} {msg}"
    print(line, flush=True)
    with open(NIGHT_LOG, "a") as f:
        f.write(line + "\n")


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(s: dict):
    STATE.write_text(json.dumps(s, indent=1))


def shortlist(store, min_triage: float) -> int:
    """Unread papers scoring min_triage or more, plus ideas already written and waiting for a test."""
    n = store.db.execute("SELECT COUNT(*) FROM papers WHERE status IN ('new','error') AND triage >= ?",
                         (min_triage,)).fetchone()[0]          # 'error' = a read that failed; edgehunt retries it
    try:
        n += store.db.execute("SELECT COUNT(*) FROM ideas WHERE status='proposed'").fetchone()[0]
    except Exception:
        pass
    return n


def allocate(sizes: dict, total: int) -> dict:
    """One test at a time to the market with the most weighted papers per test already given."""
    alloc = {k: 0 for k in sizes}
    for _ in range(total):
        best = max((k for k in sizes if sizes[k] > alloc[k]),
                   key=lambda k: (sizes[k] * WEIGHT.get(k, 1.0) / (alloc[k] + 1), -ORDER.index(k)), default=None)
        if best is None:
            break
        alloc[best] += 1
    return {k: v for k, v in alloc.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", type=int, default=5, help="tests per night across all markets (default 5)")
    ap.add_argument("--local-model", default=os.environ.get("EDGEHUNT_LOCAL_MODEL", "none"),
                    help="score abstracts with this Ollama model (e.g. gemma4); 'none' (default) scores with Claude")
    ap.add_argument("--score-model", default="claude-sonnet-5-5",
                    help="Claude model that scores abstracts when no local model is used (default Sonnet: quality first)")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="stop starting new tests once tonight's Claude calls reach this notional API cost "
                         "(see usage_log.csv); --tests stays the upper limit")
    ap.add_argument("--min-triage", type=float, default=6)
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="search and score only; print the plan")
    ap.add_argument("--trigger", default="schedule", choices=["schedule", "manual"],
                    help="who started the run; 'manual' when started from Research OS or by hand")
    ap.add_argument("--hours", type=float, default=5, help="stop starting new tests after this many hours")
    ap.add_argument("--score-minutes", type=float, default=45,
                    help="stop local scoring after this many minutes in total; unscored abstracts wait for the next night")
    ap.add_argument("--score-cap", type=int, default=None,
                    help="most abstracts scored per market per night, best-ranked first (default 40 local, 150 Claude)")
    a = ap.parse_args()

    signal.signal(signal.SIGTERM, _stop)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another night run is already going; leaving it alone")
        return
    try:
        run(a)
    except Stopped:
        nlog("=== night end: stopped before any test")
        return
    if not STOP["asked"]:
        after_checks()


def after_checks():
    """Re-checks that are due and the paper forward tests (20 Nov 2026). No Claude calls; quick
    unless new data has arrived. A failure here never affects the night's results."""
    try:
        _refresh_fresh()
        import recheck
        done = [r for u in recheck.MARKETS for r in _safe(recheck.run, u)]
        import forward
        forward.run_all(verbose=False)
        nlog(f"checks: {len(done)} re-checks due and run; forward tests updated")
        for r in done:
            nlog(f"[{r['market']}] re-check #{r['id']} ({r['kind']} {r['checkpoint']}): {r['status']}")
    except Exception as e:                       # noqa: BLE001
        nlog(f"checks: skipped ({type(e).__name__}: {str(e)[:150]})")


def _refresh_fresh():
    """Weekly: rebuild data/fresh (long futures after Mar 2024) so forward tests and fresh re-checks
    on long futures can move. Free (public daily prices). Keeps the old files if the download fails."""
    p = HERE / "data" / "fresh" / "prices_d1.csv"
    if p.exists() and time.time() - p.stat().st_mtime < 6 * 86400:
        return
    try:
        from edgehunt.fresh import build_fresh
        build_fresh(verbose=False)
        nlog("checks: fresh long-futures data refreshed")
    except Exception as e:                       # noqa: BLE001
        nlog(f"checks: fresh data not refreshed ({type(e).__name__}: {str(e)[:120]})")


def _safe(fn, u):
    try:
        return fn(u, verbose=False)
    except FileNotFoundError:
        return []


def run(a):

    from edgehunt.local_llm import pick_model
    local = None if a.local_model.lower() in ("none", "haiku", "claude") else pick_model(a.local_model)
    triage_model = f"ollama:{local}" if local else a.score_model
    started = time.time()
    nlog(f"=== night start ({a.trigger}{', score only' if a.dry_run else ''}): {a.tests} tests; abstracts scored by "
         + (f"{local} on this Mac" if local else a.score_model + ("" if a.local_model.lower() in ("none", "haiku", "claude")
                                                                else f" ({a.local_model} not found in Ollama, or Ollama not running)")))

    import functools
    import loop
    from edgehunt.extract import triage_papers
    from edgehunt.local_llm import HybridClient, LocalModelError
    from edgehunt.papers import PaperStore, search_all
    from edgehunt.registry import Registry
    from edgehunt.universe import get_universe
    from find_papers import GOLD_QUERIES

    client = HybridClient()
    # loop.py scores any abstracts it meets with its own default model; point it at the night's choice too.
    batch = 5 if local else 25
    cap = a.score_cap or (40 if local else 150)
    loop.triage_papers = functools.partial(triage_papers, model=triage_model, batch=batch, limit=cap)
    state = load_state()
    sizes, unis = {}, {}
    for key in ORDER:
        uni = get_universe(key)
        unis[key] = uni
        client.market = key
        if STOP["asked"]:
            continue
        store = PaperStore(uni.db)
        last = state.get("searched", {}).get(key)
        stale = not last or (time.time() - last) > SEARCH_EVERY_DAYS * 86400
        if not a.no_search and (stale or shortlist(store, a.min_triage) == 0):
            nlog(f"[{key}] searching for new papers (arXiv, OpenAlex, Semantic Scholar)")
            st = search_all(store, uni.queries or GOLD_QUERIES, 25, verbose=False)
            store.rerank(); store.dedupe()
            state.setdefault("searched", {})[key] = time.time()
            save_state(state)
            nlog(f"[{key}] search: {st['new']} new papers ({len(st['errors'])} source errors)")
        if local and time.time() - started > a.score_minutes * 60:
            nlog(f"[{key}] local scoring skipped: the {a.score_minutes:.0f}-minute scoring budget is used up")
            sizes[key] = shortlist(store, a.min_triage)
            store.db.close()
            continue
        waiting = store.db.execute("SELECT COUNT(*) FROM papers WHERE status IN ('new','error') AND triage IS NULL").fetchone()[0]
        if waiting:
            nlog(f"[{key}] scoring up to {min(waiting, cap) if cap else waiting} of {waiting} unscored abstracts")
        try:
            n = triage_papers(store, client, batch=batch, limit=cap, model=triage_model, verbose=False, universe=uni)
        except LocalModelError as e:
            nlog(f"[{key}] local scoring failed ({e}); falling back to {a.score_model} for this market")
            n = triage_papers(store, client, model=a.score_model, verbose=False, universe=uni)
        left = store.db.execute("SELECT COUNT(*) FROM papers WHERE status IN ('new','error') AND triage IS NULL").fetchone()[0]
        if n:
            nlog(f"[{key}] scored {n} new abstracts with {local or a.score_model}")
        if left:
            nlog(f"[{key}] {left} abstracts left to score; the best-ranked go first on the next run")
        sizes[key] = shortlist(store, a.min_triage)
        store.db.close()

    plan = allocate(sizes, a.tests)
    nlog("shortlist " + ", ".join(f"{k} {sizes[k]}" for k in ORDER)
         + " | plan " + (", ".join(f"{k} {v}" for k, v in plan.items()) or "nothing to test"))
    if a.dry_run or not plan:
        nlog("=== night end: " + ("dry run, no tests" if a.dry_run else "no unread papers scoring 6+ in any market"))
        return

    STOP["phase"] = "test"
    done, scored_spend = 0, client.spent
    stop = False
    for key, k in plan.items():
        if stop:
            break
        uni = unis[key]
        client.market = key
        loop.LOG = "loop_log.txt" if uni.name == "gold" else f"loop_log_{uni.name}.txt"
        store, reg = PaperStore(uni.db), Registry(uni.db)
        loop.log(f"=== loop start [{key}] (night run): {reg.trial_stats()[0]} trials in registry")
        got = 0
        try:
            while got < k:
                if STOP["asked"]:
                    stop = True
                    break
                if time.time() - started > a.hours * 3600:
                    nlog(f"time budget of {a.hours} h used; stopping")
                    stop = True
                    break
                if a.budget_usd is not None and client.spent >= a.budget_usd:
                    nlog(f"usage budget reached: ${client.spent:.2f} of ${a.budget_usd:.2f} (notional); stopping")
                    stop = True
                    break
                args = argparse.Namespace(universe=key, db=uni.db, backend="cli", papers_per_cycle=5, max_tests=1,
                                          min_triage=a.min_triage, search=False, n_perm=2000, no_fulltext=False)
                n = loop._cycles(args, uni, client, store, reg)
                if client.limit_hit:
                    raise RuntimeError("Claude usage limit reached while reading papers")
                if not n:
                    break                      # nothing left to read for this market
                got += n
        except RuntimeError as e:
            if "limit" in str(e).lower():
                loop.log(f"stopped: Claude usage limit reached ({str(e)[-80:]}). Rerun later; nothing is lost.")
                nlog(f"[{key}] stopped: Claude usage limit reached; ending the night")
                stop = True
            else:
                nlog(f"[{key}] error: {str(e)[:200]}")
        finally:
            done += got
            nlog(f"[{key}] tested {got} of {k}")
            c = store.counts()
            loop.log(f"=== loop end: {reg.trial_stats()[0]} trials in registry; ideas {c['ideas']}")
    test_spend = client.spent - scored_spend
    nlog(f"usage: ${client.spent:.2f} notional over {client.calls} Claude calls (scoring ${scored_spend:.2f}, "
         f"testing ${test_spend:.2f}" + (f", ${test_spend / done:.2f} per test" if done else "") + ")")
    nlog(f"=== night end: {done} tests in {(time.time() - started) / 60:.0f} min")


if __name__ == "__main__":
    main()
