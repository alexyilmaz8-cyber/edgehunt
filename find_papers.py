"""Stage 1: search academic papers on gold and rank them.

    python3 find_papers.py                 # run the default gold queries on all sources
    python3 find_papers.py --top 30        # just show the current ranking
    python3 find_papers.py --query "gold futures basis"   # add your own search

Results are stored in rdta.sqlite (table `papers`). Rerunning is safe: papers
already stored are merged, not duplicated.

Optional, for higher rate limits (both free):
    export OPENALEX_API_KEY=...     # or OPENALEX_MAILTO=you@example.com
    export S2_API_KEY=...
"""
import argparse
import json
import textwrap

from edgehunt.papers import PaperStore, search_all

# Aimed at information beyond gold's own price and at slower horizons, because
# price-pattern, session-timing and news-reaction ideas have already failed.
GOLD_QUERIES = [
    "gold returns real interest rates predictability",
    "gold price TIPS yields",
    "gold US dollar exchange rate returns",
    "gold ETF flows returns",
    "gold futures commitments of traders speculators",
    "gold futures hedging pressure",
    "gold implied volatility return predictability",
    "gold variance risk premium",
    "gold futures term structure basis",
    "gold lease rate",
    "gold safe haven stock market",
    "gold inflation hedge expectations",
    "central bank gold purchases price",
    "gold return predictability out-of-sample",
    "gold trading strategy profitability",
    "precious metals momentum reversal",
    "gold seasonality anomaly",
    "gold silver ratio mean reversion",
    # aimed squarely at papers that forecast returns or test trading rules
    "predicting gold returns out-of-sample",
    "gold excess returns predictors",
    "gold futures returns predictability",
    "gold market timing strategy",
    "precious metals return predictability economic variables",
    # commodity-wide studies whose signals work commodity by commodity (gold included)
    "commodity futures hedging pressure returns",
    "commitments of traders speculative positions predict futures returns",
    "commodity futures basis momentum",
    "commodity futures term structure carry returns",
    "commodity futures time series momentum volatility",
    "managed money positioning commodity returns",
    "commodity return predictability macroeconomic variables",
    "metals futures returns predictability",
]


def show(store: PaperStore, n: int):
    rows = store.top(n, min_relevance=-99)
    print(f"\nTop {len(rows)} unread papers (higher score = more promising for gold, "
          f"beyond-price information preferred)\n")
    for i, r in enumerate(rows, 1):
        src = ",".join(json.loads(r["sources"]))
        cites = "" if r["citations"] is None else f", {r['citations']} cites"
        print(f"{i:>3}. [{r['relevance']:+.1f}] {r['title']}")
        print(f"       {r['year'] or '?'}{cites}, {r['venue'] or src}  {r['url']}")
        if r["abstract"]:
            print(textwrap.indent(textwrap.shorten(r["abstract"], 230), "       "))
    c = store.counts()
    print(f"\nstored: {c['papers']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", choices=["gold", "multi", "long", "nq"], default="gold")
    ap.add_argument("--db", default=None, help="default: the universe's database")
    ap.add_argument("--query", action="append", help="extra search (repeatable); skips the defaults")
    ap.add_argument("--sources", default="arxiv,openalex,semantic_scholar,crossref")
    ap.add_argument("--per-query", type=int, default=25)
    ap.add_argument("--top", type=int, default=25, help="how many to show")
    ap.add_argument("--show-only", action="store_true", help="don't search, just show the ranking")
    ap.add_argument("--rerank", action="store_true", help="with --show-only: re-score and de-duplicate first")
    a = ap.parse_args()

    from edgehunt.universe import get_universe
    uni = get_universe(a.universe)
    store = PaperStore(a.db or uni.db)
    if not a.show_only:
        queries = a.query or (uni.queries if uni.name != "gold" else GOLD_QUERIES)
        print(f"searching {len(queries)} queries on {a.sources} ...")
        st = search_all(store, queries, a.per_query, a.sources.split(","))
        print(f"\n{st['new']} new papers, {st['seen']} already stored, {len(st['errors'])} source errors")
    if not a.show_only or a.rerank:
        print(f"re-ranked {store.rerank()} unread papers; marked {store.dedupe()} duplicates")
    show(store, a.top)


if __name__ == "__main__":
    main()
