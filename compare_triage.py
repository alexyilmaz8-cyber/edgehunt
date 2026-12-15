"""How well does the local model score abstracts compared with Claude? Read-only.

    python3 compare_triage.py                       # 60 NQ papers, gemma4
    python3 compare_triage.py --universe long --n 100 --model gemma4

It takes papers Claude Haiku already scored (not the local model's own scores), scores them again with the
local model, and prints how often the two agree. Nothing is written to any registry; the result goes to
triage_compare.csv so you can check it against a stronger Claude yourself.

What matters for the night run is the shortlist (score 6 or more): a paper the local model misses is a paper
Claude never reads, and a paper it wrongly passes costs one Claude read before being dropped.
"""
import argparse
import csv
import random
import sqlite3
import time

from edgehunt.extract import TRIAGE_SCHEMA, TRIAGE_SYSTEM
from edgehunt.local_llm import LocalModelError, ollama_ask, pick_model
from edgehunt.universe import get_universe


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="nq", choices=["nq", "long", "multi", "gold"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--model", default="gemma4")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    model = pick_model(a.model)
    if not model:
        raise SystemExit(f"No {a.model} model found in Ollama. Start Ollama and `ollama pull {a.model}`.")
    uni = get_universe(a.universe)
    db = sqlite3.connect(f"file:{uni.db}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    rows = db.execute("SELECT rowid, title, abstract, triage FROM papers WHERE triage IS NOT NULL "
                      "AND (triage_note IS NULL OR triage_note NOT LIKE '[local:%')").fetchall()
    hi = [r for r in rows if r["triage"] >= 6]
    lo = [r for r in rows if r["triage"] < 6]
    random.seed(a.seed)
    k = min(len(hi), a.n // 2)                    # half from Claude's shortlist, so misses are measurable
    sample = random.sample(hi, k) + random.sample(lo, min(len(lo), a.n - k))
    local = {}
    print(f"Scoring {len(sample)} abstracts with {model}, {a.batch} at a time. The first batch also loads the model.")
    for i in range(0, len(sample), a.batch):
        chunk = sample[i:i + a.batch]
        t0 = time.time()
        listing = "\n\n".join(f"[{r['rowid']}] {r['title']}\n{(r['abstract'] or '(no abstract)')[:1500]}" for r in chunk)
        try:
            out = ollama_ask(model, f"Score these {len(chunk)} papers. Use the number in brackets as the id.\n\n{listing}",
                             uni.triage_brief or TRIAGE_SYSTEM, TRIAGE_SCHEMA)
        except LocalModelError as e:
            print(f"  batch skipped: {e}")
            continue
        for sc in out.get("scores", []):
            try:
                local[int(sc["id"])] = int(round(float(sc["score"])))
            except (KeyError, TypeError, ValueError):
                pass
        print(f"  scored {min(i + a.batch, len(sample))}/{len(sample)}  ({time.time() - t0:.0f} s)")
    pairs = [(r, local[r["rowid"]]) for r in sample if r["rowid"] in local]
    if not pairs:
        raise SystemExit("The local model returned no usable scores.")
    c = [r["triage"] for r, _ in pairs]
    l = [s for _, s in pairs]
    both = sum(1 for x, y in zip(c, l) if x >= 6 and y >= 6)
    claude_hi = sum(1 for x in c if x >= 6)
    local_hi = sum(1 for y in l if y >= 6)
    print(f"\n{model} vs Claude Haiku on {len(pairs)} {a.universe} abstracts")
    print(f"  rank agreement (Spearman):        {spearman(c, l):.2f}")
    print(f"  within 1 point:                   {sum(abs(x - y) <= 1 for x, y in zip(c, l)) / len(pairs):.0%}")
    print(f"  Claude's shortlist kept (6+):     {both}/{claude_hi}" + (f" = {both / claude_hi:.0%}" if claude_hi else ""))
    print(f"  local shortlist that Claude also had: {both}/{local_hi}" + (f" = {both / local_hi:.0%}" if local_hi else ""))
    with open("triage_compare.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rowid", "title", "claude_haiku", model])
        for r, s in pairs:
            w.writerow([r["rowid"], r["title"], r["triage"], s])
    print("  written: triage_compare.csv")


if __name__ == "__main__":
    main()
