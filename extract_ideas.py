"""Stage 2: have Claude read the top-ranked papers and propose testable gold hypotheses.

    python3 extract_ideas.py --n 10          # quick-screen new papers, then read the 10 best

Two passes: Claude Haiku first skims every new paper's abstract (25 per request) and
scores it 0-10 for containing a usable predictive signal for gold. Only papers scoring
6+ get the full read by Sonnet, best first. --no-triage reads by keyword rank instead.

By default this runs through Claude Code (`claude -p`) signed in with your Claude
plan, so it uses your normal subscription allowance and costs nothing extra.
Install Claude Code and run `claude` once to sign in first.
To use a paid API key instead:  pip3 install anthropic; export ANTHROPIC_API_KEY=...;
    python3 extract_ideas.py --n 10 --backend api

    python3 extract_ideas.py --list          # show every idea so far
    python3 extract_ideas.py --show 7        # full detail of idea #7
    python3 extract_ideas.py --dry-run       # print the prompt for the top paper, no API call

Each paper is one request. Ideas land in rdta.sqlite (table `ideas`) as:
    proposed    data on disk, ready for the coding stage
    needs_data  needs a free download first (FRED, CFTC, GLD holdings)
    duplicate   same as something already tested or proposed
    dropped     needs unavailable data, or too many parameters
"""
import argparse
import json
import textwrap

from edgehunt.extract import (DEFAULT_MODEL, TRIAGE_MODEL, build_prompt, extract, known_ideas,
                              triage_papers)
from edgehunt.papers import PaperStore
from edgehunt.registry import Registry


def list_ideas(store: PaperStore):
    rows = store.ideas()
    if not rows:
        print("no ideas yet")
        return
    order = {"high": 0, "medium": 1, "low": 2}
    rows = sorted(rows, key=lambda r: (r["status"] not in ("proposed", "needs_data"),
                                       order.get(json.loads(r["spec_json"])["priority"], 3), r["id"]))
    for r in rows:
        s = json.loads(r["spec_json"])
        print(f"#{r['id']:<4}{r['status']:<12}{s['priority']:<8}{s['name']}  [{s['timeframe']}, {s['direction']}]")
        if r["note"]:
            print(f"      {r['note'][:140]}")


def show_idea(store: PaperStore, iid: int):
    r = store.db.execute("SELECT * FROM ideas WHERE id=?", (iid,)).fetchone()
    if r is None:
        print(f"no idea #{iid}")
        return
    s = json.loads(r["spec_json"])
    print(f"idea #{iid}: {s['name']}   status: {r['status']}   {r['note'] or ''}")
    print(f"paper: {s['paper_title']}\n       {s['source']}\n")
    for k in ("family", "timeframe", "direction", "holding_period", "priority"):
        print(f"{k:<16}{s[k]}")
    print("parameters      " + ", ".join(f"{p['name']}={p['values']}" for p in s["parameters"]))
    print("data            " + f"{s['data_status']}: " + "; ".join(s["data_needed"]))
    for k in ("signal_rule", "mechanism", "evidence", "lookahead_risks", "priority_reason"):
        print(f"\n{k}:\n" + textwrap.indent(textwrap.fill(s[k], 96), "  "))
    print(f"\noverlaps with: {s['overlaps_with']}  ({s['novelty']})")


def show_triage(store: PaperStore, n: int = 30):
    rows = store.db.execute("SELECT triage, title, triage_note FROM papers WHERE triage IS NOT NULL "
                            "AND status IN ('new','error') ORDER BY triage DESC LIMIT ?", (n,)).fetchall()
    dist = store.db.execute("SELECT CAST(triage AS INT), COUNT(*) FROM papers WHERE triage IS NOT NULL "
                            "GROUP BY 1 ORDER BY 1 DESC").fetchall()
    print("score distribution: " + "  ".join(f"{s}:{c}" for s, c in dist))
    for r in rows:
        print(f"[{r[0]:.0f}] {r[1][:100]}\n     {r[2][:150]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="rdta.sqlite")
    ap.add_argument("--n", type=int, default=10, help="papers to read")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--backend", choices=["cli", "api"], default="cli",
                    help="cli = Claude Code on your plan (free); api = paid API key")
    ap.add_argument("--min-relevance", type=float, default=2.0)
    ap.add_argument("--min-triage", type=float, default=6, help="quick-screen score needed for a full read")
    ap.add_argument("--no-triage", action="store_true", help="skip the quick screen")
    ap.add_argument("--triage-only", action="store_true", help="just run the quick screen")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--show", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    store = PaperStore(a.db)
    if a.list:
        return list_ideas(store)
    if a.show:
        return show_idea(store, a.show)
    if a.dry_run:
        top = store.top(1, min_relevance=a.min_relevance)
        if not top:
            return print("no unread papers; run find_papers.py first")
        from edgehunt.extract import SYSTEM
        print("=== SYSTEM ===\n" + SYSTEM + "\n\n=== USER ===\n" + build_prompt(top[0], known_ideas(store.db)))
        return

    if a.backend == "cli":
        from edgehunt.extract import ClaudeCodeCLI
        client = ClaudeCodeCLI()
    else:
        import anthropic  # only needed for the paid API route
        client = anthropic.Anthropic()
    reg = Registry(a.db)
    if not a.no_triage:
        print(f"quick-screening unread papers with {TRIAGE_MODEL} ...")
        n = triage_papers(store, client)
        print(f"scored {n} papers\n")
        if a.triage_only:
            return show_triage(store)
    print(f"reading up to {a.n} papers with {a.model} via {'Claude Code (your plan)' if a.backend == 'cli' else 'the API'} ...\n")
    extract(store, reg, client, a.n, a.model, a.min_relevance,
            min_triage=None if a.no_triage else a.min_triage)
    print()
    list_ideas(store)


if __name__ == "__main__":
    main()
