# edgehunt

**A research pipeline whose job is to prove trading ideas wrong.**

edgehunt takes trading ideas from academic papers, turns each one into a fixed,
testable rule, and runs it through a battery of statistical checks. It answers one
question: *is this edge probably real, or did the backtest just get lucky?* Every
idea ever tested is logged permanently, so the bar rises as more ideas are tried.

Most ideas fail. That is the point.

---

## Why it exists

Backtests lie in predictable ways:

- **Overfitting**: try enough parameter settings and one will look brilliant by chance.
- **Look-ahead bias**: the rule quietly uses information that wasn't available at the time.
- **Multiple testing**: the 50th idea you try is judged as if it were the first.
- **Costs**: an edge smaller than the spread and commission is not an edge.

edgehunt is built to catch each of these before a result is trusted.

## How an idea is judged

| Stage | Check | Default bar |
|---|---|---|
| Design | Free parameters | at most 4 (AI-extracted ideas: at most 3, fixed in advance) |
| Look-ahead | Signal values unchanged when future bars are added | must pass |
| Walk-forward | Parameters picked on past data only, traded on the next chunk | 6 folds |
| Sample | Out-of-sample bars / trades | 500 / 30 |
| Performance | Out-of-sample annualised Sharpe, after costs | 1.0 |
| Deflated Sharpe | Probability the Sharpe beats the best-of-N-trials luck benchmark | 0.95 |
| Permutation | Same position pattern slid to random dates | p ≤ 0.05 |
| Overfitting | Probability of Backtest Overfitting (CSCV) | ≤ 0.30 (waived when the median setting keeps ≥ half the Sharpe) |
| Stability | Neighbouring parameters keep at least half the Sharpe | ≥ 0.50 |
| Holdout | **One** look at the locked final 20%, parameters frozen | PSR 0.90, keeps 50% of Sharpe |

All thresholds live in `Criteria` in `edgehunt/pipeline.py`. Tightening them is
fine; loosening them after seeing results is how backtests start lying.

## Proof the tests work

Both of these run on synthetic data in a few minutes, with no private data needed.

```bash
python run_demo.py              # two synthetic markets
python false_positive_check.py  # 80 strategies with no real edge
```

- **`run_demo.py`**: in a market with no edge, every idea is rejected. In a market with
  a planted momentum effect, the momentum rule is found, passes its single holdout
  look, and a second holdout look is refused. A deliberately "leaky" rule that peeks
  at future data is caught at the look-ahead stage in both markets.
- **`false_positive_check.py`**: **0 of 80** no-edge strategies reached candidate status.

## The research loop

1. **Find papers** (`find_papers.py`): searches arXiv, OpenAlex, Semantic Scholar and
   Crossref, ranked towards ideas the registry hasn't tried yet.
2. **Extract hypotheses** (`extract_ideas.py`): a cheap model screens abstracts
   for a usable predictive signal, and a stronger model fully reads only the most promising. Each idea
   must come back as a mechanical, look-ahead-free rule with an economic reason, at
   most three parameters fixed in advance, and an honest account of the paper's
   evidence. Duplicates of anything already tested are flagged.
3. **Write and test** (`run_idea.py`, `loop.py`): the strategy code is written *before*
   any result is seen, then judged by the battery above.

### Safeguards on AI-written code

- Generated strategy files may only define `TIMEFRAME`, `GRID` and `signal(df, **params)`.
- Before it runs, the code is statically checked: numpy, pandas and math imports only,
  and no file, network, process or dynamic-code access.
- They must keep exactly the idea's pre-set parameter values.
- The testing core (`edgehunt/`) is off-limits to the AI stages; they can only hold an
  idea back, never push one forward.

## Results so far

On Nasdaq-100 futures (NQ, intraday bars), the registry holds **78 trials**:
**48 paper-derived ideas**, 29 earlier results from a separate pipeline counted as
prior trials so the deflated Sharpe stays honest, and one pre-registered combination.

The most informative result: an equal-risk combination of the best ideas passed the
research gate (Sharpe 1.13) but **failed its single holdout look** (Sharpe 0.61,
PSR 0.875 against a 0.90 bar). It was recorded as a failure and not re-tried with
tweaks.

The clearest lesson across the work: on NQ, **trading costs were the binding
constraint**. One reversal idea had a statistically strong gross edge (t = 3.23) but
earned +0.68 points per trade against a 1-point round-trip cost.

## Data

Market data is **not included**. The scripts expect licensed data (Databento NQ
futures, HistData CFDs and FX) that can't be redistributed. `prepare_nq.py` and
`prepare_xauusd.py` show how the hourly and 30-minute files were built. The
synthetic demos above need no data.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py
python false_positive_check.py
```

`docs/DESIGN_NOTES.md` has the full working notes: every track (gold, NQ,
multi-asset, long futures), the holdout tiers and the forward-test design.

## Layout

```
edgehunt/          testing core: backtester, statistics, registry, holdout, validation
strategies*/       AI-written strategy files, one per tested idea
prereg/            pre-registered combinations, frozen before their holdout look
find_papers.py     stage 1: paper search
extract_ideas.py   stage 2: hypothesis extraction
run_idea.py        stage 3: test one idea
loop.py, night.py  run the loop end to end
run_demo*.py       synthetic demonstrations
```

## How this was built

I designed the research process, the pass/fail rules and the safeguards, and I
review every result. The code was written with Claude Code as the implementation
engine. I'm improving my own Python so I can write more of it myself.

## Disclaimer

Research and education only. Nothing here is financial advice or a recommendation to
trade. No strategy in this repository has been traded live.

## Licence

MIT, see `LICENSE`.

**Alex Yilmaz**, BSc Economics, University of York
