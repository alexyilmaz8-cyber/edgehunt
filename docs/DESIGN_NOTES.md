# edgehunt

The testing core of the RDTA research agent: a backtester, a set of statistical
tests and a permanent trial registry. Its only job is to say **"this edge is
probably real"** or **"no, and here's why"**, and to remember every failure so
the bar rises as more ideas are tried.

The LLM stages (paper search, hypothesis extraction, code writing) come next and
plug into this. They are deliberately not allowed to touch anything here.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py              # two synthetic scenarios, ~10 seconds
python false_positive_check.py  # 80 no-edge tests, should report 0 passes
```

## How a hypothesis is judged

| Stage | Check | Default bar |
|---|---|---|
| Design | Free parameters | at most 4 |
| Lookahead | Signal values unchanged when future bars are added | must pass |
| Walk-forward | Parameters picked on past data only, traded on the next chunk | 6 folds |
| Sample | Out-of-sample bars / trades | 500 / 30 |
| Performance | Out-of-sample annualised Sharpe, after costs | 1.0 |
| Deflated Sharpe | Probability the Sharpe beats the best-of-N-trials luck benchmark | 0.95 |
| Permutation | Same position pattern slid to random dates | p at most 0.05 |
| Overfitting | Probability of Backtest Overfitting (CSCV) | at most 0.30 |
| Overfitting | Neighbouring parameters keep at least half the Sharpe | 0.50 |
| Holdout | One look at the locked last 20%, frozen parameters | PSR 0.90, keeps 50% of Sharpe |

All thresholds live in `Criteria` in `edgehunt/pipeline.py`. Tighten them
freely; loosening them after seeing results is how backtests start lying.

## XAUUSD

Lives in this folder, next to `lab`. Data comes from the lab
project's verified 1-minute cache (it corrects HistData's daylight-saving clock
problem), resampled to 1-hour bars:

```bash
pip3 install numpy pandas scipy
python3 prepare_xauusd.py ../lab/cache/xauusd_m1.npz   # rebuilds data/xauusd_1h.csv + report
python3 seed_prior_gold.py rdta.sqlite                  # already done; safe to rerun
```

Data (built 2 Nov 2026): 87,098 hourly bars, 2012-01-02 to 2026-10-01, about 5,910
bars a year. All long gaps are market holidays. Largest hourly move: -5.7% on
29 Jan 2026 (the sell-off from about $5,500), which is real.

Costs: $0.15 per ounce per side ($0.30 round trip), matching the lab project, so
results are comparable. That is 1.9 bp per round trip at 2012 prices and 0.7 bp
at 2026 prices.

**The holdout is not blind.** Research is 2012-01 to 2023-10; the locked holdout
is 2023-10 to 2026-10. But the lab project already used 2022-2026 as its
out-of-sample period across 1,526 configurations, so this history has been
looked at. Gold also rose 115% in the holdout (buy-and-hold Sharpe 1.36, versus
0.20 in research), so anything long-biased will look good there. Treat a
holdout pass as necessary but not sufficient: the real final test is forward
paper trading on data that arrives after October 2026.

`rdta.sqlite` starts with 11 prior results from `lab` and `ifvg_b2b.py` (ICT
setups, session drift, London fix, intraday and time-series momentum, day of
week), counted as trials. Other gold studies in my wider research folder (the `ema_*` scripts,
`newsrev`, `tsmom`, `fastalpha`) should be added with `Registry.import_prior()`
once their results are summarised.

```python
from edgehunt import load_csv, split_holdout, Registry, Evaluator
ev = Evaluator(split_holdout(load_csv("data/xauusd_1h.csv")), Registry("rdta.sqlite"),
               cost_points=0.15)          # bars per year is measured automatically
```

## The research agent

Stage 1, find papers (free, no key needed):
```bash
python3 find_papers.py              # gold queries on arXiv, OpenAlex, Semantic Scholar and Crossref
python3 find_papers.py --show-only --top 40
```
Papers are ranked toward ideas the registry hasn't tried: real yields, the dollar,
ETF flows, futures positioning (COT), implied volatility, term structure, safe-haven
demand. Price-forecasting papers (LSTM, ARIMA, candlesticks), crypto and gold-standard
history rank lower. The ranking only decides reading order; Claude decides relevance.

Stage 2, turn papers into testable hypotheses. By default this runs through Claude
Code signed in with your Claude plan, so it uses your normal allowance at no extra cost:
```bash
claude                                # once, to install/sign in (see claude.com/product/claude-code)
python3 extract_ideas.py --dry-run    # see exactly what Claude will be asked
python3 extract_ideas.py --n 10       # read the 10 best unread papers
python3 extract_ideas.py --list
python3 extract_ideas.py --show 3
```
Paid alternative: `pip3 install anthropic`, `export ANTHROPIC_API_KEY=...`, add
`--backend api`. About $0.02 a paper on Sonnet, under $0.001 on Haiku (`--model claude-haiku-5-5`).

`extract_ideas.py` works in two passes. First Claude Haiku skims every new abstract (25 per
request) and scores it 0-10 for containing a usable predictive signal for gold; most gold
papers explain the price rather than predict it, so most score low. Then Sonnet fully reads
only papers scoring 6+, best first. `--triage-only` shows the scores without the full read.

Each request runs with all tools off, no MCP servers and in an empty temporary folder,
so Claude only reads the paper and answers.

Claude must give a mechanical, look-ahead-free rule, an economic reason, at most 3
parameters with values fixed in advance, and an honest account of the paper's evidence.
It sees every idea already tested or proposed and must flag overlaps. Our own checks
can only hold an idea back, never push it forward: same fingerprint or near-identical
family name = duplicate; unavailable data or more than 3 parameters = dropped; free
but not yet downloaded data (FRED, CFTC COT, GLD holdings) = needs_data.

Stage 3, test an idea. Claude writes `strategies/idea_NNNN.py` (only `TIMEFRAME`, `GRID`
and `signal(df, **params)`) from the idea's rule before any result is seen. Generated code
is rejected unless it uses only numpy/pandas/math, has no file/network/system access, keeps
exactly the idea's pre-set parameter values, runs on every grid corner with positions in
[-1, 1], and passes the look-ahead checks. Claude gets one retry with the error.
```bash
python3 run_idea.py 7 --generate   # write the strategy file, then run the full test battery
python3 run_idea.py 1              # test a strategy file that already exists
```

Look-ahead checks (on synthetic data at generation time, and on real data in every test):
the signal is recomputed with the data cut at 4 points, and again with everything after
40 random cut points replaced by wild random prices; no earlier value may change.

Extra daily inputs for 1d/1w rules (`edgehunt/auxdata.py`): silver; from FRED the 10y real
yield, breakeven inflation, 2y/10y yields, T-bill, fed funds, broad dollar index, VIX and GVZ
(lagged one trading day for publication); and the Philadelphia Fed ADS business conditions
index in real time: for every published version since Dec 2008, the latest value it showed,
used from the day after release, so later revisions never leak in; and CFTC Commitments of
Traders for COMEX gold from 2006 (managed money, producers/merchants, swap dealers and small
traders, net long as a share of open interest); and US CPI (not seasonally adjusted, so never
revised), each month used only from the 20th of the following month. COT positions are as of Tuesday and published
Friday, so each report is used from the next trading day; reports delayed by the 2013 and
2018-19 government shutdowns are only used from their actual catch-up dates. Refresh with
```bash
python3 -c "from edgehunt.auxdata import download_fred; download_fred()"
python3 -c "from edgehunt.auxdata import download_cot; download_cot()"
pip3 install openpyxl && python3 -c "from edgehunt.auxdata import download_ads; download_ads()"   # ~170 MB
```

Positions: a strategy returns a gold position, or for 1d/1w rules a table with `gold` and
`silver` columns (each between -1 and 1), so gold/silver spreads can be tested. Each leg
earns its own returns and pays its own costs ($0.30/oz round trip gold, $0.03/oz silver).

## Multi-market track (21 markets)

A second research track with its own database (`rdta_multi.sqlite`), strategy folder
(`strategies_multi/`) and log (`loop_log_multi.txt`). Same tests, same rules.

Universe (`edgehunt/universe.py`), daily Jan 2010 - Oct 2026, built from the tsmom data:
7 FX majors, gold, silver, Brent, 8 equity indices (Nasdaq 100 futures, S&P 500, DAX, FTSE,
Nikkei, CAC, ASX, Hang Seng) and US 2y/5y/10y Treasury excess-return proxies. WTI is excluded
(its data stops in late 2023). Each market is a total-return index; strategies return a table
of positions (fraction of capital, -3 to 3 per market), aiming at about 10% portfolio
volatility. Costs one-way per unit traded: FX and bonds 0.5 bp, equities 1 bp, commodities
2 bp. Spot FX has no carry and index CFDs no dividends, so carry/yield ideas can't be tested.
Research Jan 2010 - Jun 2023; locked holdout Jun 2023 - Oct 2026. The tsmom study already
looked at 2016-2026, so for trend-following ideas the holdout is not blind.

```bash
python3 seed_prior_multi.py                     # once: 7 tsmom results as prior trials
python3 run_demo_multi.py                       # synthetic check: 0/36 false positives
python3 loop.py --universe multi --search       # search, screen, read, code, test
python3 run_idea.py 3 --universe multi --generate
```

First run (3 Nov 2026): 26 queries -> 817 papers; quick screen 84 scoring 6+; free full text
for 42 of those; 15 papers read -> 13 ideas; 10 tested, all rejected. Out-of-sample Sharpes:
panic-gated 12m trend +0.40, constant-risk momentum +0.34, tanh EMA trend +0.31, network
momentum +0.17, seasonality-gated trend +0.07, weekly reversal -0.04, logistic model-selection
trend -0.23, cross-sectional seasonality -0.26, 1-month cross-sectional momentum -0.35,
1-month trend with dispersion filter -0.53. Trend variants cluster at +0.3 to +0.4, the same
as plain trend in the tsmom study: none adds to it. 69 papers scoring 6+ still unread,
2 ideas still queued (#11, #13).

PBO change (both tracks): PBO is only used to reject when the result depends on picking the
right parameter setting, i.e. the median setting keeps less than half of the best setting's
Sharpe. When nearly every setting works, PBO comes out high just because the "best" is a
coin toss between near-equals (found on synthetic multi-market data, where a real planted
cross-sectional momentum edge was rejected on PBO alone). Deflated Sharpe, permutation test,
plateau and holdout are unchanged.

## Long-history futures track (54 futures, 1980-2024)

Third track: own database `rdta_long.sqlite`, strategies in `strategies_long/`, log
`loop_log_long.txt`. Built from Robert Carver's open-source pysystemtrade data
(github.com/robcarver17/pysystemtrade, `data/futures`, GPL, research-grade, ends March 2024):

- 54 futures: 11 equity indices (S&P 500 1982, FTSE 1984, Hang Seng 1986, ...), 12 government
  bonds (US 20y 1978, US 10y 1982, Gilt 1983, ...), 8 currencies (from 1972-77), gold, silver,
  platinum, palladium, copper, 5 energy, 12 agricultural, VIX.
- Returns: back-adjusted price change / actual contract price, i.e. futures excess returns.
  Checked against FRED spot FX: monthly correlation 0.99 for yen, sterling, Swiss franc, and the
  futures-minus-spot gap matches the interest-rate differential in sign and size.
- Carry: `<market>_carry` = annualised roll yield between the two nearest contracts, observed
  at the close (so commodity, bond, FX and index carry strategies are testable here).
- Costs: per market per day from pysystemtrade's spread and commission estimates, floored at
  0.5 bp, doubled before 2000. Median one-way: 0.5-2 bp financials, 2-10 bp most commodities,
  27-30 bp palladium and cocoa, 14 bp VIX.
- Research Jan 1980 - May 2015; locked holdout May 2015 - Mar 2024 (9 years).

Build / rebuild:
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/robcarver17/pysystemtrade
cd pysystemtrade && git sparse-checkout set data/futures/adjusted_prices_csv data/futures/multiple_prices_csv data/futures/csvconfig
python3 -c "from edgehunt.universe import build_long; build_long('../pysystemtrade/data/futures')"
python3 seed_prior_long.py
python3 loop.py --universe long
```

Holdout honesty: a dry run while building this track (12-month trend + carry, all 54 futures)
passed research (1980-2015 OOS Sharpe 1.26, DSR 1.00, permutation p 0.002) and failed the
holdout (2015-2024 Sharpe 0.26). That look is recorded as a real trial with its holdout look
logged, so the agent cannot get a fresh holdout test of the same idea. It also means the
holdout is no longer blind for trend-following: we now know trend did poorly in 2015-2024.

First loop run (3 Nov 2026), 10 ideas tested, 0 passed (OOS = walk-forward 1980-2015):

| # | idea | OOS Sharpe | DSR | verdict |
|---|------|-----------:|----:|---------|
| 19 | Moskowitz-Ooi-Pedersen TSMOM re-test | 1.02 | 0.83 | DSR too low |
| 20 | cross-sectional carry + 12m momentum | 0.48 | 0.03 | rejected |
| 21 | TSMOM with long-horizon reversal damping | 1.00 | 0.76 | DSR too low |
| 22 | dynamic cross-sectional momentum | 0.33 | 0.00 | rejected |
| 23 | cross-sectional 1-month momentum | -0.25 | 0.00 | rejected |
| 24 | cross-sectional carry only | 0.46 | 0.02 | rejected |
| 25 | bond-only carry + trend timing | 0.68 | 0.16 | rejected |
| 26 | carry-agreement filtered 12m TSMOM | 1.15 | 0.88 | DSR too low |
| 27 | multi-horizon trend, equal risk per class | 1.03 | 0.65 | DSR too low |
| 28 | 4-sleeve carry/momentum | 0.90 | 0.35 | rejected |

Trend-following reliably earns a Sharpe of about 1.0-1.15 over 1980-2015 (long-only equal-risk:
0.58), but after 28 counted trials the luck benchmark is 0.97, so no variant clears the deflated
Sharpe. Cross-sectional ideas and carry on its own are weak. Ideas #13 and #14 (Lempérière-style
EMA trend) are still queued; the run stopped when the Claude plan's 5-hour limit was reached.
The loop now stops cleanly on that limit; rerun `python3 loop.py --universe long` later.

Second run (3 Nov 2026, non-trend only): trend was declared exhausted in the extraction brief,
239 trend/momentum papers were parked (paper status `parked_trend`, reversible) and ideas #13-14
deferred. 10 non-trend ideas tested, 0 passed:

| # | idea | OOS Sharpe | DSR |
|---|------|-----------:|----:|
| 29 | variance-managed FX carry | 0.23 | 0.00 |
| 30 | FX carry-change (basis-momentum proxy) | 0.33 | 0.00 |
| 31 | variance-managed equity index basket | 0.65 | 0.04 |
| 32 | equity index 1-month contrarian, up-market gated | 0.47 | 0.00 |
| 33 | bond long-horizon reversal (value proxy) | -0.12 | 0.00 |
| 34 | equity index turn-of-month | 0.42 | 0.00 |
| 35 | per-market volatility-managed long exposure | 0.88 | 0.36 |
| 36 | US-led equity index lead-lag | 0.35 | 0.00 |
| 37 | bond 1-month reversal | 0.18 | 0.00 |
| 38 | bond safe-haven timing on equity stress | 0.36 | 0.00 |

None beat equal-risk buy-and-hold (0.58) by much except vol-managed long exposure, which is
mostly that same beta. Trend remains the strongest family on this data, and it is unproven.

Third run (3 Nov 2026, **concept mode**): the agent now extracts each paper's economic insight and
designs its own rule for it (up to 4 parameters, 3-6 values each spanning a wide range, at most 150
combinations, all fixed before results; walk-forward chooses, DSR/PBO/plateau police the choice).
Novelty is judged by insight, so a new implementation of a tested insight is a duplicate. 8 ideas
tested, 0 passed:

| # | idea | configs | OOS Sharpe |
|---|------|--------:|-----------:|
| 39 | bonds: long low-vol, short high-vol duration | 24 | -0.69 |
| 40 | commodity value (sector- and carry/momentum-neutral reversal) | 36 | -0.29 |
| 41 | VIX basis carry, S&P-hedged | 96 | -0.76 |
| 42 | commodity term-structure terciles, smoothed roll yield | 60 | 0.40 |
| 43 | commodity tail risk timing of S&P 500 | 48 | -0.09 |
| 44 | FX carry crowding reversal | 36 | 0.16 |
| 45 | FX long-horizon reversal + carry | 60 | 0.17 |
| 47 | dollar carry (FX basket vs USD on average roll yield) | 16 | 0.47 |

Also fixed: the long extraction brief had claimed carry was unavailable (a silent `.replace`
miss; now guarded by asserts), and walk-forward now accepts configs that trade different subsets
of markets (positions aligned on the union, zero where not traded).

Positioning + credit data (3 Nov 2026): added CFTC legacy COT for 37 US-listed markets (1986+;
hedger / large-speculator / small-trader net as a share of open interest, open interest; used from
the 2nd trading day after scheduled release) and Moody's BAA/AAA, credit spread, unemployment
(`edgehunt/longaux.py`, `data/long/cot_legacy.csv`, `data/long/fred_long.csv`). Data check on
report dates: weekly price change vs change in speculator net position, median correlation +0.42;
vs hedger net, -0.43 (as expected). 207 new papers found, 49 old positioning papers re-screened.
8 ideas tested, 0 passed:

| # | idea | OOS Sharpe |
|---|------|-----------:|
| 48 | FX carry gated by trailing global equity return | 0.32 |
| 49 | commodity basis-momentum proxy (change in roll yield) | 0.60 |
| 50 | FX large-speculator positioning change | -0.06 |
| 51 | contrarian to commercial-hedger flow, 37 markets | -0.62 |
| 52 | hedging-pressure level vs own history | -0.42 |
| 53 | FX positioning extremes, contrarian | -0.30 |
| 54 | aggregate commodity basis timing | -0.33 |
| 55 | commodity momentum on carry-stripped returns | 0.50 |

Published positioning does not predict returns here once the release lag is respected (pooled
correlation of hedger position with the next 4 weeks' return about -0.03). Registry: 54 counted
trials; luck benchmark now 1.09.

## NQ track (Nasdaq 100 futures, 15-minute to weekly, with the S&P 500)

Fourth track: database `rdta_nq.sqlite`, strategies in `strategies_nq/`, log `loop_log_nq.txt`,
code in `edgehunt/nq.py`. Same tests and thresholds as every other track.

```bash
python3 prepare_nq.py                                     # ../nq_1m.csv + ../histdata_idx/spxusd -> data/nq/*.csv
python3 -c "from edgehunt.nq import build_aux; build_aux()"   # FRED, CBOE, positioning -> data/nq/aux
python3 seed_prior_nq.py                                  # once: 29 earlier NQ results as counted trials
python3 run_demo_nq.py                                    # synthetic check (a few minutes)
python3 verify_nq.py                                      # independent re-check of the tester from the raw file
python3 loop.py --universe nq                             # search with --search; screen, read, code, test
```

Data (built 11 Nov 2026):
- **NQ**: Databento `NQ.v.0` 1-minute bars, 7 Jun 2010 - 9 Oct 2026, resampled to 15m / 30m / 1h /
  4h (New York clock) / 1d (18:00 -> 17:00 session) / 1w, with volume. The 66 quarterly rolls
  are removed by **ratio** adjustment, so percentage returns are right in every year. Check:
  calendar-year returns match the Nasdaq 100 less financing (2022 -34%, 2023 +47%, 2020 +47%).
  The additive adjustment used elsewhere in my research folder (`nq_backadjust.py`, `tsmom/data/nq_d1.csv`)
  puts the June 2010 price at about 5,600 instead of 1,820, which shrinks early-year percentage
  returns about three-fold; the `nq` column of the multi-market track inherits that.
- **S&P 500**: HistData SPXUSD CFD on the same bars from Nov 2010, a second tradeable leg.
  Clock fix: from 2019 the HistData index files change clocks on the *European* daylight-saving
  dates, so for 3-4 weeks a year they are one hour away from New York time. Found by lagged
  correlation with NQ (0.9 at a one-hour lag and 0.0 at lag zero in 28 weeks, all from 2019);
  after the fix the weekly same-bar correlation is fine everywhere. `research/data.py` and the
  pipeline's S&P / NSX / UK100 loaders still treat every year as New York time.
- **Daily columns**, each known before the session opens: VIX, VXN, 3-month and 9-day VIX, CBOE
  SKEW, VVIX, 10y / 2y / 3m Treasury yields, 10y real yield, real-time ADS, CFTC positioning for
  Nasdaq 100, S&P 500 and VIX futures (usable from the second business day after release),
  scheduled FOMC days and sessions-until-next-FOMC.
- **Costs**: NQ 0.5 index points per side (1 point round trip, as in the pipeline), S&P 0.25
  points per side, converted with the real (unadjusted) price at each bar: about 0.3 bp a round
  trip now, 3-5 bp in 2010-12.
- Research 7 Jun 2010 - early Jul 2023; locked holdout Jul 2023 - Oct 2026. Buy-and-hold Sharpe
  in research: 0.88.

**The holdout is not blind.** The pipeline used 2019 onward as its out-of-sample period for many
NQ ideas, and while checking the data I printed overnight versus regular-hours returns and the
buy-and-hold Sharpe for the holdout years (overnight +14.9% a year, regular hours +3.7%,
buy-and-hold 0.94). No strategy has been run on it: 0 holdout looks are logged.

Prior trials: 29 rows from `pipeline/LEDGER.csv` and `pipeline/CONTEXT.md` (opening-range and
gap breakouts, noise-boundary and first/last half-hour momentum, VWAP trend, gap fade, value area,
dealer gamma, range-forecast levels, overnight drift, pre/post-FOMC, round numbers, news fades,
NDX-vs-SPX relative strength, ...). Each counts as one trial whatever its number of settings, as
on the gold track; the pipeline's own deflated Sharpe counted all ~16,000 settings, which is
stricter. The 12-EMA New York open strategy is listed as protected so no variant is proposed.

Tester checks on this track:
- `run_demo_nq.py`: on random-walk bars with the real session clock, 0 of 48 no-edge tests pass,
  a one-bar peek is caught, and a planted first-half-hour -> last-half-hour effect is found and
  validated.
- `verify_nq.py`: idea #1 with fixed settings rebuilt from the raw 15-minute file with plain
  loops: 669 of 669 trades match, net return +0.4534 versus the tester's +0.4518 (the difference
  is compounding within a trade).

First loop run (11 Nov 2026): 36 queries plus 15 title searches -> 1,327 papers (arXiv, OpenAlex,
Semantic Scholar; the last two rate-limited from the cloud address, 44 source errors). Quick
screen: 71 scoring 6+, 25 scoring 7+. All 71 read (free full text for 20): 42 screened out, mostly
as repeats of intraday ideas already in the registry; 29 papers -> 37 ideas; 2 duplicates,
2 need a download, **33 tested, 0 passed**. No idea reached the holdout. Out-of-sample =
walk-forward inside 2010-2023, after costs:

| # | idea | bars | book | settings | OOS Sharpe | DSR | perm. p |
|---|------|------|------|---------:|-----------:|----:|--------:|
| 30 | Macro-regime composite long/short NQ | 1d | long-short | 144 | +0.93 | 0.62 | 0.052 |
| 4 | Implied-over-realized vol premium timing of NQ | 1d | long-flat | 36 | +0.92 | 0.69 | 0.053 |
| 1 | European-open window long, only when implied vol is elevated | 1h | long-flat | 108 | +0.89 | 0.82 | 0.000 |
| 20 | Forecast-variance-scaled long exposure to NQ (volatility timing) | 1d | long-flat | 36 | +0.88 | 0.71 | 0.081 |
| 7 | Priced-tail-fear (SKEW percentile) long-flat NQ | 1d | long-flat | 64 | +0.84 | 0.59 | 0.132 |
| 36 | Stock-bond correlation trend regime timing, long-flat NQ | 1d | long-flat | 36 | +0.82 | 0.48 | 0.369 |
| 26 | Blended IV-RV stress shock de-risking, long-flat/short NQ | 1d | long-flat | 24 | +0.77 | 0.49 | 0.362 |
| 37 | Stock-bond correlation sign flip, long-short NQ vs S&P tilt | 1d | long-short | 24 | +0.75 | 0.39 | 0.370 |
| 13 | FOMC even-week NQ minus S&P relative tilt | 1d | long-short | 8 | +0.60 | 0.37 | 0.052 |
| 17 | Volatility-scaled TSMOM long-short NQ with trend-agreement filter | 1d | long-short | 24 | +0.56 | 0.32 | 0.706 |
| 12 | FOMC even-week long, odd-week flat/short NQ | 1d | long-flat | 54 | +0.55 | 0.25 | 0.491 |
| 24 | Candle-body-and-volume-weighted MACD trend, long-short NQ | 1d | long-short | 54 | +0.55 | 0.24 | 0.569 |
| 14 | Turn-of-month window long vs rest-of-month flat/short NQ | 1d | long-flat | 32 | +0.53 | 0.25 | 0.440 |
| 29 | Unrealized-gain-gated risk-return tradeoff, long NQ scaled by implied variance | 1d | long-flat | 24 | +0.46 | 0.13 | 0.961 |
| 25 | Downside-semivariance VRP proxy, long-flat/short NQ | 1d | long-short | 54 | +0.43 | 0.14 | 0.387 |
| 10 | Prior-month-return continuation excluding quarter starts, NQ vs S&P relative | 1d | long-short | 16 | +0.42 | 0.11 | 0.066 |
| 2 | Last-half-hour momentum in large-move, short-gamma regimes | 30m | long-short | 24 | +0.40 | 0.22 | 0.015 |
| 31 | Relative VIX spike contrarian long-flat NQ | 1d | long-flat | 128 | +0.34 | 0.05 | 0.764 |
| 3 | Next-day reversal of the last-half-hour move | 1d | long-short | 16 | +0.28 | 0.08 | 0.148 |
| 9 | Quarter-first-month return carry-forward, long-short NQ | 1d | long-short | 60 | +0.25 | 0.03 | 0.452 |
| 16 | NQ-minus-S&P relative time-series momentum | 1d | long-short | 36 | +0.20 | 0.05 | 0.341 |
| 18 | Proxy yield-gap valuation timing, long-short NQ | 1d | long-short | 48 | +0.16 | 0.04 | 0.015 |
| 11 | VRP scaled by rolling return-variance beta, NQ | 1d | long-short | 81 | +0.16 | 0.03 | 0.848 |
| 32 | FOMC press-conference day high-beta tilt: long NQ, short S&P | 1d | long-short | 24 | +0.11 | 0.01 | 0.323 |
| 19 | Volatility-state-gated return forecast, mean-variance sized long-short NQ | 1w | long-short | 48 | +0.06 | 0.02 | 0.935 |
| 28 | Intraday-return tail risk premium predicts next-day NQ direction | 1d | long-short | 54 | +0.05 | 0.00 | 0.945 |
| 8 | VIX term-structure residual vs level-conditional norm, long-short NQ | 1d | long-short | 81 | +0.05 | 0.00 | 0.276 |
| 23 | Overnight long only after weak regular session (RTH reversal into the night) | 30m | long-flat | 36 | -0.01 | 0.00 | 0.810 |
| 6 | COT extreme positioning, weekly long-short NQ | 1d | long-short | 72 | -0.04 | 0.00 | 0.595 |
| 5 | Implied-vs-realized vol spread, long-short NQ vs S&P | 1d | long-short | 27 | -0.05 | 0.00 | 0.522 |
| 33 | Post-FOMC long NQ after elevated pre-meeting tail-risk proxy | 1d | long-flat | 48 | -0.05 | 0.00 | 0.858 |
| 27 | Overnight-return z-score sets regular-session direction (one trade a day) | 30m | long-short | 48 | -0.24 | 0.00 | 0.589 |
| 22 | Speculator-minus-hedger weekly position flow, long-short NQ | 1d | long-short | 48 | -0.28 | 0.00 | 0.814 |

What it says:
- Nothing beats simply holding NQ (0.88). The seven results at 0.77-0.93 are almost all
  long-or-flat timing rules, i.e. mostly the same beta with different days off. Only #30 is
  long-short, and its permutation p is 0.052 with 144 settings.
- The one result whose timing is clearly not luck is #1 (permutation p under 0.001, PBO 0.00):
  being long around the European open on high-VIX days. It is the overnight drift the pipeline
  already found real in 2010-18 and gone from 2019, it earns a Sharpe of 0.89 rather than the
  paper's 1.6, and it does not clear the multiple-testing bar (DSR 0.82, needs 0.95).
- Positioning (COT) carries no signal on NQ (#6, #22), as on the 54-futures track.
- Calendar effects (FOMC cycle, turn of month, quarter seasonality) earn 0.25-0.60, less than
  buy-and-hold.
- 28 of the 33 ideas came out as daily rules (4 intraday, 1 weekly). The intraday literature on equity indices is
  dominated by ideas already in the registry (intraday momentum, opening ranges, overnight
  drift), so the reader marked those papers as repeats. The 15m-4h data is barely used yet.
- Registry: 62 counted trials (29 prior + 33), 0 passes, luck benchmark 0.84.

Second run (12 Nov 2026, **intraday**): the first run barely used the intraday bars, so the search
was repeated with 34 queries on intraday mechanisms (`INTRADAY_QUERIES` in `edgehunt/nq.py`: time of
day, sessions, volume, intraday volatility, jumps, NQ against the S&P within the day, expiry and
month-end days). OpenAlex and Semantic Scholar were rate-limited almost throughout (63 source
errors), so Crossref was added as a fourth source (works with an abstract only, which covers most
SSRN working papers) and run on all 70 queries. Store: 2,702 papers (1,375 new). The extraction
brief now declares daily timing exhausted and asks for rules decided on 15m-4h bars; the screen
caps daily-data papers at 5. 371 unread papers with intraday wording that had scored below 6 were
screened again with the new brief. 40 more papers scored 6+ and all were read (free full text for
only 5, so most were read from the abstract): 26 screened out, 14 papers -> 15 ideas,
**15 tested, 0 passed**:

| # | idea | bars | settings | OOS Sharpe | DSR | perm. p | before costs* |
|---|------|------|---------:|-----------:|----:|--------:|--------------:|
| 39 | Residual normal-divergence (non-Gaussianity) premium, next-session NQ | 15m | 48 | +0.70 | 0.35 | 0.102 | +0.90 |
| 47 | Jump-significant overnight gap fade, 2-hour hold | 30m | 36 | +0.50 | 0.08 | 0.035 | +0.61 |
| 40 | Range-asymmetry contrarian next-session NQ | 30m | 36 | +0.48 | 0.13 | 0.025 | +0.66 |
| 46 | Penultimate-half-hour momentum into the final half hour, high-volume/vol gated | 30m | 48 | +0.46 | 0.09 | 0.001 | +0.82 |
| 43 | Thin-opening-volume gated first-to-last half-hour momentum | 30m | 24 | +0.42 | 0.03 | 0.009 | +0.63 |
| 45 | FOMC-day price-pressure reversal, volume-gated fade of the announcement-window return | 1h | 48 | +0.33 | 0.04 | 0.054 | +0.48 |
| 38 | Implied-vol band breach fade, high-VXN regime | 30m | 36 | +0.27 | 0.03 | 0.068 | +0.60 |
| 49 | Vol-shock overnight pressure reversal: long regular session after VIX jump and weak overnight | 30m | 36 | +0.24 | 0.02 | 0.186 | +0.52 |
| 44 | Winsorised NQ-minus-S&P spread return predicts next-hours direction in high-VIX regimes | 1h | 54 | +0.21 | 0.01 | 0.013 | +0.78 |
| 51 | Prior-day return reversal, regime-asymmetric, intraday-stopped session trade | 30m | 36 | +0.20 | 0.01 | 0.152 | +0.40 |
| 48 | Morning volatility-surprise switch between afternoon fade and follow | 30m | 36 | +0.05 | 0.00 | 0.180 | +0.72 |
| 50 | High-volume opening-bar continuation gated by price impact per unit volume | 30m | 48 | -0.12 | 0.00 | 0.569 | +0.31 |
| 42 | Smooth-information gated first-to-last half-hour momentum | 30m | 48 | -0.25 | 0.00 | 0.078 | +0.17 |
| 52 | Late pre-open window return continuation into the first US hours | 30m | 36 | -0.33 | 0.00 | 0.673 | +0.14 |
| 41 | Overnight-gap component predicts last-half-hour NQ return | 30m | 27 | -0.45 | 0.00 | 0.114 | +0.28 |

\* Diagnostic only, not a test: Sharpe of the last walk-forward fold's settings over the whole
research period with costs set to zero. It is in-sample and therefore flattering.

What it says:
- The intraday ideas are weaker than the daily ones, not stronger. Best after costs is 0.70.
- It is not only costs. With costs removed and settings chosen with hindsight, the best is still
  0.90 and most sit at 0.3-0.8: the effects these papers describe are small on NQ.
- Five rules have timing that is unlikely to be luck (permutation p under 0.05): #46 and #43
  (momentum into the final half hour), #44 (NQ-minus-S&P spread), #40 and #47 (overnight / range
  reversals). Each is real-looking but worth a Sharpe of only 0.2-0.5, far below the bar.
  End-of-day momentum is the most consistent of them (#46: p 0.001, 0.82 before costs, 0.46 after).
- Registry: 77 counted trials (29 prior + 48), 0 passes, 0 holdout looks, luck benchmark 0.87.

Still queued: #34 macro-announcement days (needs CPI and payrolls release dates), #35 Taylor-rule
gap (needs CPIAUCSL). Nothing scoring 6+ is unread. 2,591 lower-scored papers remain:
`python3 loop.py --universe nq --min-triage 5`.

Changes to shared code made for this track (all tracks get them):
- `stats.pbo_cscv` computes the same number from per-block sums instead of re-slicing the return
  matrix 924 times (0.1 s instead of 30 s on 150,000 bars). The old version is kept as
  `_pbo_cscv_reference`; the two agree exactly on 40 random matrices with tied, flat and sparse
  settings.
- `loop.py`: if generated code fails the look-ahead check on the **real** data, no performance
  has been computed, so the row is treated as a coding error (not a counted trial) and Claude
  rewrites the file once with the error in hand; a second failure stays a rejection. This
  happened once (#6: a weekly decision placed on "the last row of the week", which moves when
  more data arrives). It is the one case where a registry row is changed after the fact.
- `papers.py`: Crossref is a fourth search source (`--sources crossref`), no key needed.
- `Universe.synthetic`: a universe can supply its own random data for the code checks.
- The code-writing brief asks for a DataFrame on universes with more than one tradeable leg.

## NQ signal combination (combo_nq_v1, 12 Nov 2026)

After 48 single NQ ideas failed, the weak-but-real ones were combined into one pre-registered
book, the same approach as combo_v1 on the futures track.

- Design (`combo_nq.py`, frozen as `prereg/combo_nq_v1.json`, sha256 536ee356..., copy in
  `prereg/combo_nq_v1_frozen.py`). Components: every tested NQ idea with permutation p <= 0.05 and
  a positive walk-forward Sharpe, which the registry gives as eight, in five concept sleeves:
  end-of-day momentum (#2, #43, #46), European-open drift (#1), reversal (#40, #47), NQ-minus-S&P
  spread (#44), yield gap (#18). Component returns are the tester's own (walk-forward
  out-of-sample in research, last-fold settings frozen on the holdout), each paying its own costs.
  Equal risk inside each sleeve and across sleeves, from the standard deviation of past returns
  only; weights sum to 1, so no leverage. Nothing new is fitted.
- Pass rule set in advance: (1) research Sharpe >= 1.0, otherwise the holdout is not opened;
  (2) holdout PSR >= 0.90 and holdout Sharpe >= 50% of research; (3) the NQ-beta-hedged holdout
  series also has PSR >= 0.90.
- Caveats written into the file before running: the components were chosen because they did well
  in research, so the research figure is biased upward and only the holdout is a test; the 0.05
  threshold and the sleeve grouping were decided after seeing each component's own result; the
  holdout is 3.3 years, so a true Sharpe of 1.0 clears the bar only about 70% of the time.
- `python3 combo_nq.py --selftest` checks both code paths on unrelated failed ideas and prints no
  result. The single holdout look is logged in `prereg/combo_nq_looks.jsonl` and in the registry's
  holdout log; the script refuses a second one.

| | research 2013-2023 (biased) | **holdout Jul 2023 - Oct 2026** |
|---|---:|---:|
| combination | 1.13 | **0.61** (PSR 0.875) |
| combination, NQ beta removed | 1.17 | 0.69 (PSR 0.906) |
| end-of-day momentum | 0.73 | -0.67 |
| European-open drift | 0.95 | -0.17 |
| reversal | 0.66 | 1.15 |
| NQ-minus-S&P spread | 0.18 | 0.94 |
| yield gap | 0.19 | -0.78 |
| NQ buy-and-hold | 0.82 | 0.94 |

Verdict: **FAIL**, narrowly. The book stayed positive on unseen data with no market exposure
(beta to NQ -0.004; sleeve correlations all within +-0.13), and it kept 54% of its research Sharpe,
but a PSR of 0.875 is under the 0.90 bar. The rule is not relaxed after the fact.

What it shows:
- Decay is visible where it was expected. The two sleeves with the best research record and the
  best-known papers behind them, end-of-day momentum and the European-open drift, both lost money
  on the holdout. The two that held up, reversal and the NQ-minus-S&P spread, were the weaker
  ones in research.
- Diversification did its job: three of five sleeves lost and the book still made 0.61.
- In money terms the unlevered book is small: +0.64% a year at 1.05% volatility on the holdout.
- Dropping the sleeves that failed and re-testing on the same holdout would be choosing with
  hindsight. The holdout is now spent for these eight ideas; the only unbiased evidence left is
  data that arrives after October 2026.
- Registry: 78 counted trials, 0 passes, 1 holdout look.

## The loop

```bash
python3 loop.py                  # read -> code -> test -> record until something validates
python3 loop.py --max-tests 5    # or stop after 5 tests
python3 loop.py --search         # fresh paper search first
python3 loop.py --universe nq    # another track: gold (default), multi, long, nq
```
Each cycle screens new papers, reads the best few, writes and checks code for each
proposed idea, runs the full test and records the verdict. It stops at the first idea that
passes research and the locked holdout, or when nothing scoring 6+ is left to read.
Everything is logged to `loop_log.txt`. A validated idea means paper trading next.

Results so far (registry: 20 trials, 0 passes):
- Idea #1, next-day reversal after an abnormal daily move (FMPM 2021): rejected. OOS
  Sharpe -0.33, DSR 0.002, permutation p 0.77. No reversal even before costs; it worked in
  2014-15 (inside the paper's sample) and lost every year from 2020.
- Idea #2, gold-silver Kalman spread reversion (preprint): rejected. OOS Sharpe -0.45, PBO 0.57,
  best settings unstable across folds.
- Idea #3, ADS business-conditions timing (Heliyon 2019), real-time data, sign fixed in advance:
  rejected. OOS Sharpe -0.22, permutation p 0.79.
- Idea #4, January-long / July-short seasonal (arXiv 2020): rejected. OOS Sharpe +0.79 but only
  20 trades; deflated Sharpe 0.02.
- Idea #5, COT-positioning-adjusted volatility-managed long gold (J. Behavioral Finance 2022):
  rejected. OOS Sharpe +0.29, DSR 0.02.
- Idea #6, scale down gold when its inflation-adjusted price is stretched ("The Golden
  Variable?", J. Investing 2020): rejected. OOS Sharpe +0.54, DSR 0.09.

Search on 3 Nov 2026 (26 queries incl. commodity-wide): 883 papers stored, 49 fully read,
2 testable ideas. 33 of the 49 were skipped mainly because the abstract alone did not give a
codeable rule. Full-text reading was then added: free copies were found for 19 of 40 such
papers (the rest are behind publishers that block automated downloads, or have no free copy).
Re-reading the 19 in full gave 1 idea (#7, GLD ETF flow momentum), waiting on GLD holdings
data, which has to be downloaded by hand from spdrgoldshares.com. Its evidence is weak
(in-sample VAR, 2021-2025, Shanghai gold, no costs).

Full text (`edgehunt/fulltext.py`): free copies come from arXiv and the open-access locations
OpenAlex lists for each DOI (repositories, PubMed Central, open journals), with Semantic
Scholar as a fallback. Only direct PDF links are used; publishers that refuse automated
downloads are skipped. Text is trimmed of references and capped at about 60,000 characters.
The loop fetches full texts before each reading round and re-queues papers that were skipped
because the abstract lacked detail. Needs `pip3 install pypdf`.

Not built yet: a GLD holdings loader (needs a hand-downloaded file), forward paper trading
for anything that validates, and positions in assets other than gold and silver.

## Using it on real data (general)

```python
from edgehunt import load_csv, split_holdout, Registry, Evaluator, Hypothesis

df = load_csv("xauusd_1h.csv")           # columns: time, open, high, low, close
split = split_holdout(df, 0.2)           # last 20% locked away
ev = Evaluator(split, Registry("rdta.sqlite"),
               cost_bps=2.0,             # set from your broker's real spread + commission
               bars_per_year=24 * 252)   # match your bar size

def my_signal(df, lookback):             # return target position in [-1, 1] per bar
    return np.sign(df["close"].pct_change(lookback)).fillna(0)

h = Hypothesis(name="...", family="...", market="XAUUSD", timeframe="1h",
               direction="long-short", description="...", mechanism="...",
               source="paper URL", signal_fn=my_signal, grid={"lookback": [6, 12, 24]})
res = ev.evaluate(h)
if res["status"] == "candidate":
    ev.holdout(res["id"], h)             # one look, ever
```

## Files

- `edgehunt/data.py` loads bars and makes the research / locked-holdout split
- `edgehunt/backtest.py` is the causal backtester (positions act on the next bar), cost model and lookahead check
- `edgehunt/validation.py` does walk-forward optimisation and the parameter-plateau score
- `edgehunt/stats.py` holds the Sharpe, PSR, Deflated Sharpe, PBO and permutation tests
- `edgehunt/registry.py` is the SQLite log of every idea, its verdict and its out-of-sample Sharpe
- `edgehunt/pipeline.py` has `Hypothesis`, `Criteria` and the `Evaluator` that ties it all together
- `edgehunt/papers.py` searches arXiv / OpenAlex / Semantic Scholar, ranks and stores papers
- `edgehunt/extract.py` has Claude screen abstracts and turn papers into structured hypotheses
- `edgehunt/codegen.py` has Claude write a strategy file, then checks it before it is trusted
- `edgehunt/auxdata.py` downloads FRED series and aligns silver/FRED data to gold's daily close
- `edgehunt/runner.py` runs one idea through the test battery and records the verdict
- `edgehunt/universe.py` defines the tracks (gold, multi, long, nq); `edgehunt/nq.py` builds the NQ track's bars, daily columns, costs and briefs
- `prepare_nq.py`, `seed_prior_nq.py`, `run_demo_nq.py`, `verify_nq.py` build, seed and check the NQ track
- `combo_nq.py` is the pre-registered NQ signal combination (`prereg/combo_nq_v1*.json|py`)
- `loop.py` runs every stage repeatedly; `run_idea.py` tests a single idea

## Rules the agent must never break

1. Never delete or edit registry rows. Failures are what make the statistics honest.
2. Never re-run the holdout. The code refuses, and you shouldn't work around it.
3. Never change `cost_bps`, the split or `Criteria` in response to a result.
4. A "validated" strategy goes to paper trading next, not straight to real money.

## Signal combination with a fresh holdout (combo_v1, 4 Nov 2026)

After 100 single ideas failed, the approach changed to combining weak, low-correlation signals into
one pre-registered portfolio, judged on data nobody had seen.

- Fresh data (`edgehunt/fresh.py`, `data/fresh/`): Apr 2024 - Nov 2026, after pysystemtrade's
  history ends. Each market holds ONE deferred futures contract listed by early 2024 and still
  trading (exact excess return, no roll), from Yahoo; carry from the next contract. US bonds use
  Treasury ETFs minus T-bill. 26 markets kept (brent, US natgas, cotton, sugar dropped: their
  deferred contracts track the front month poorly). Overlap check Jan-Mar 2024: daily return
  correlation with pysystemtrade 0.80-0.98.
- Design (`combo.py`, frozen as `prereg/combo_v1.json`, sha256 da5252eb..., copy in
  `prereg/combo_v1_frozen.py`): equal-weight trend (EWMA 16/64, 32/128, 64/256) + carry +
  basis-momentum forecasts, equal risk per asset class, 10% vol target, weekly rebalancing, no
  fitted parameters. Look-ahead check: truncating or scrambling data after 5 dates changes no
  earlier position. Pass rule set in advance: fresh Sharpe >= 0.5, PSR >= 0.90, research >= 0.8.
- The single fresh look is logged in `prereg/fresh_looks.jsonl`; the script refuses a second one.

| | 1980-2015 | 2015-2024 (seen) | **fresh 2024-26** |
|---|---:|---:|---:|
| combination | 0.94 | 0.57 | **0.36** (PSR 0.71) |
| trend | 0.82 | 0.60 | 0.27 |
| carry | 0.93 | 0.21 | 0.07 |
| basis-momentum | 0.21 | 0.37 | 0.16 |
| long-only equal risk | 0.63 | 0.33 | 0.79 |

Verdict: **FAIL**. The combination stayed positive on unseen data and beat every one of its own
sleeves, but 0.36 over 2.6 years is well short of the bar, and plain equal-risk buy-and-hold did
better in the fresh period (a strong period for metals and equities).

## Changes on 19 Nov 2026: fewer real edges thrown away

An audit (planted-edge simulation through the real `Evaluator`, 840 + 400 runs) found the battery
almost never passed a fake edge but rejected most real ones: against the Long futures trial history,
a strategy with a true Sharpe of 1.0 passed 2% of the time. Changes, all with backups in
`backups/2026-11-19-before-audit-fixes/`:

1. **Luck benchmark** (`pipeline.py`, `_research_metrics`): the deflated Sharpe now uses the
   chance spread of a Sharpe estimate (1/T) and counts distinct signal families as the number of
   tries. The old version used the spread across all past trials, which measures how different the
   strategies really are and included the candidate's own Sharpe, so a stronger strategy raised its
   own bar. Both values are stored (`dsr`, `dsr_old_method`).
2. **`real_small` verdict**: every significance, sample and overfitting check passed but the OOS
   Sharpe is under 1.0. Counted as a trial; kept as a building block for combinations; no holdout look.
3. **Possible duplicates go to review** (`extract.triage`, `runner`): they are no longer dropped.
   `python3 review.py` lists them; `--approve ID` tests it as its own idea, `--drop ID` confirms the
   duplicate. The reading prompts no longer tell Claude to call every variant of a tested family a duplicate.
4. **Independent spec-vs-code check** (`codegen.spec_check`): a fresh Claude call compares each
   generated strategy with its rule before it is tested; differences go back for one rewrite, and
   code that still differs is saved as `idea_NNNN_review.py` and waits for review.
5. **Re-scored past trials** (`rescore.py` -> table `rescore_20261119`; `hypotheses` unchanged).
   Long futures #19, #21, #26, #27 now pass research and await their one holdout look (Alex's call);
   #28 is real but small. 239 parked trend papers re-opened; deferred trend ideas 13 and 14 re-proposed;
   6 earlier "duplicates" moved to review.

After the change, against the same Long futures history: true Sharpe 1.0 is validated 50% of the time
(was 2%) and kept as real-but-small or better 98% of the time; 0 of 200 no-edge strategies passed.

## Changes on 20 Nov 2026: holdout tiers, re-checks and forward tests

Why: the Long futures holdout (Jun 2015 to Mar 2024) is no longer clean. Its outcome is written
into the reading prompt ("trend decayed after 2015"), #18 and combo_v1 have used it, and papers
published after 2015 often used data from inside it. The NQ, multi-market and gold holdouts are
about 3 years, so a strategy with a true Sharpe of 1.0 fails one look about a third of the time
from noise alone. Backups in `backups/2026-11-20-before-holdout-tiers/`. Code in `edgehunt/holdout.py`.

1. **Pinned holdout windows** (`holdout_windows.json`). The research/holdout cut used to be "the
   last 20% of rows", so refreshing a data file would have moved old holdout bars into research.
   Each market and bar size is now pinned to the date the 20% rule gave when pinned (identical to
   every split used so far; NQ pins itself on its next test). New data extends the holdout.
2. **Tiers.** The pass rule is unchanged (PSR >= 0.90, retention >= 0.5); what a result is called changes.
   * Long futures pass -> `validated_seen` ("passed the seen holdout"), then one automatic look at the
     fresh data (Apr 2024 onwards, `data/fresh`). Pass -> `confirmed`. Fresh Sharpe <= 0 ->
     `fresh_failed`. In between -> stays `validated_seen` and is re-checked. If under 60% of the
     strategy's recent risk is in markets with fresh data, no look is spent.
   * NQ, multi-market, gold: pass -> `validated`; a miss with a positive holdout Sharpe ->
     `inconclusive`; holdout Sharpe <= 0 -> `holdout_failed` (a true Sharpe-1 edge does that ~4% of the time).
   * All new statuses count as trials for the luck benchmark.
3. **Fixed-checkpoint re-checks** (`recheck.py`, table `holdout_rechecks`, run at the end of every
   night). Two at most, once 12 and 24 months of new data exist after the first look, on the whole
   window so far, at PSR >= 0.975. Simulated: false passes for a no-edge idea 10.0% -> 10.6%; a true
   Sharpe-1.0 edge on a 3-year holdout passes 75% of the time instead of 68%.
4. **Paper-overlap flag** (Research OS): a test whose source paper was published after its holdout
   (or the fresh period) began is marked; its pass is weaker evidence. Nothing is rejected for it.
5. **Paper forward tests** (`forward.py`, `edgehunt/forward.py`, table `forward_tests`, run at the
   end of every night). Every passed strategy is frozen (parameters, code SHA-256, rule) and run on
   bars that did not exist when it passed, for 365 days of new data. "Behind expectations" once 3
   months in if z = (forward SR - research SR) x sqrt(years) < -1.96; at the end "in line with
   research" if Sharpe > 0 and z >= -1.96. Editing the strategy file marks it "code changed".
   Separate from the EMA forward test in `lab/forward/`, which none of this reads.

Not changed: the four Long futures ideas awaiting their holdout look (#19, #21, #26, #27; still
Alex's call), #18, and the pre-registered combos (combo_nq_v1 keeps its own fixed rule).
Limits: data only grows when it is refreshed (prepare_nq.py, the multi build, `build_fresh()`).
The fresh contracts in `fresh.py` are Dec 2026 futures, so fresh data stops at their expiry
unless the contracts are rolled forward.

## 21 Nov 2026: forward tests you choose

Any tested strategy with code and frozen parameters can be forward tested by choice, not only
passes: `python3 forward.py --start ID --universe MARKET` (or "Forward test this" on a test's row
in Trading OS), and `--stop ID` to stop it. Same frozen rule as automatic forward tests; marked
"chosen by you"; the strategy keeps its research verdict and never becomes a pass this way.
night.py now also rebuilds `data/fresh` once a week (free daily prices), so long-futures forward
tests and fresh re-checks can move. The fresh futures contracts are Dec 2026; they need rolling
before they expire or long-futures forward tests stop moving.

## 8 Dec 2026: fresh data rolls its contracts

Every weekly rebuild of `data/fresh` since 25 Nov failed (HTTP 404): Yahoo drops a futures contract
once it expires, and the Dec 2026 Brent, heating oil, gasoline and natural gas contracts (and Jan 2027
Brent) had expired, so the long-futures forward tests and fresh re-checks were stuck at 3 Nov.
`edgehunt/fresh.py` now:
- never re-downloads or revises saved days; each refresh only appends days before today;
- holds, per market, the first contract in its cycle whose roll date has not passed (`CYCLE`: a little
  before last trade or first notice), and continues the series from it by chaining daily returns,
  so a roll adds no price jump and each day is still one contract's own excess return;
- takes carry from the later contract that trades most alongside the held one;
- keeps a market's saved rows and carries on if that market cannot be fetched, instead of failing all.
Rolls and the contract held per market are in `data/fresh/sources.json`. Bonds still use Treasury ETFs.
First run 8 Dec: 23 new days (to 7 Dec) for every market; saved history unchanged. Nikkei has no
liquid later contract on Yahoo, so its carry is empty from 4 Nov. Backup: `backups/2026-12-08-before-fresh-roll/`.
