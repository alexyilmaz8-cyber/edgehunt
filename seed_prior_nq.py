"""Record the NQ ideas already tested elsewhere in my research folder as counted trials in the NQ database,
so the agent does not rediscover them and the deflated-Sharpe bar starts at the right height.

    python3 seed_prior_nq.py            # writes rdta_nq.sqlite

Source: pipeline/LEDGER.csv and pipeline/CONTEXT.md (Oct-Nov 2026), research/ batches 1-3.
Each idea counts as ONE trial here, however many configurations it had (same convention as the
gold track). The pipeline's own deflated Sharpe used every configuration (about 16,000), which is
stricter. Most of these were measured in R per trade, not as a Sharpe ratio, so they raise the
trial count but do not enter the variance of trial Sharpes.

The 12-EMA New York open strategy is in paper forward test and is PROTECTED: it is listed so the
agent never proposes a variant of it.
"""
import sys

from edgehunt import Registry

SRC = "earlier strategy pipeline ledger (Oct-Nov 2026, private)"

PRIOR = [
    # name, family, timeframe, description, result, configs
    ("12-EMA New York open trend entry (PROTECTED, in paper forward test)", "ema open trend entry", "5m",
     "enter with the 5-minute 12 EMA direction at the 09:30 open, trail stop",
     "prior candidate, in paper forward test since 2026-10-19; do NOT propose filters, exits or variants", 162),
    ("EMA-open with range-forecast filter / exit / stop", "ema open range filter", "5m",
     "HAR range forecast used as filter, exit or stop for the EMA open entry", "no improvement", 20),
    ("EMA-open with wider trailing stop", "ema open trail", "5m", "trail width variants", "no improvement", 8),
    ("5-minute opening range breakout (Zarattini-Aziz)", "opening range breakout", "5m",
     "break of the first 5-minute range, held to the close or a target", "rejected in batch 1", 12),
    ("Noise-boundary intraday momentum (Zarattini-Aziz-Barbon)", "noise boundary momentum", "1m",
     "trade when price leaves the band open +- average absolute move for that time of day",
     "best of batch 1 (a lead), did not clear the multiple-testing bar", 12),
    ("VWAP trend", "vwap trend", "1m", "long above / short below session VWAP", "rejected in batch 1", 12),
    ("Market intraday momentum (first half hour -> last half hour)", "first last half hour momentum", "30m",
     "Gao-Han-Li-Zhou: sign of the first half-hour return traded in the last half hour",
     "rejected in batch 1", 12),
    ("Crabel stretch breakout", "crabel stretch", "5m", "breakout of open +- stretch", "rejected in batch 1", 12),
    ("Initial balance breakout", "initial balance breakout", "5m", "break of the first hour's range",
     "rejected in batch 1", 12),
    ("Opening gap fade", "gap fade", "5m", "fade the overnight gap back to the prior close", "no edge", 12),
    ("Pre-FOMC drift", "pre-fomc drift", "1d", "long into scheduled FOMC announcements",
     "rejected in batch 1 (too few trades, drift gone after 2015)", 12),
    ("Gap-and-go / modular breakout entry model (families F02 F05 F07 F08)", "gap and go breakout", "1m",
     "modular entry model: gap, range and level breakouts with sweep, retest and trend switches",
     "14,160 configurations; finalists pass 5/6 audits but none clears the deflated Sharpe; "
     "sweep-and-reverse blocks were consistently harmful", 14160),
    ("HAR range forecast level breakouts and fades", "range forecast levels", "5m",
     "forecast the day's range (HAR), trade breaks of or fades at the forecast levels",
     "early breakout a borderline lead; fading the levels lost in every setting", 90),
    ("Value area / 80% rule / VAL reclaim", "value area", "5m", "prior-day value area entries",
     "value-area breakout duplicates gap-and-go; VAL reclaim no edge", 1213),
    ("Dealer gamma levels and regime (walls, zero-gamma flip)", "dealer gamma", "5m",
     "gamma walls as support/resistance, flip-level crossings, gamma regime as a direction signal",
     "gamma regime predicts range, not direction; data only from 2021", 36),
    ("Time-series momentum, NQ within a 22-market trend portfolio", "time-series momentum", "1d",
     "sign of past 1-12 month return, volatility scaled", "Sharpe about 0.4, a diversifier only", 60),
    ("Round-number magnet and break", "round number", "1m", "continuation after repeated touches of a 50-point level",
     "negative in sample and out of sample; fails cost, delay and random-direction tests", 81),
    ("Post-FOMC statement drift", "post-fomc drift", "5m", "continue the first 5-minute move after 14:00 on FOMC days",
     "t below 1.2 at every horizon, 8 events a year", 3),
    ("EURUSD -> NQ one-minute lead-lag", "fx equity lead lag", "1m", "trade NQ in the direction of the trailing EURUSD move",
     "best t 1.33, negative after costs", 6),
    ("Midday liquidity-trough mean reversion", "midday reversion", "1m", "fade a 10-point drift between 12:00 and 13:30",
     "gross negative at every horizon", 4),
    ("Volume and range climax fade", "volume climax fade", "1m", "fade bars with volume z>3 and range z>2",
     "hit rate 50%, negative after costs", 3),
    ("Failed-breakout reversal (Turtle Soup) off prior-N-day high/low", "failed breakout reversal", "1m",
     "fade a break of the prior N-session extreme that fails within 30 minutes",
     "real gross effect (t 3.2) of 0.7 points a trade, below the 1-point cost", 9),
    ("NDX vs SPX intraday relative strength continuation", "ndx spx relative strength", "30m",
     "sign of Nasdaq-minus-S&P relative return at 10:30 traded in NQ to the close",
     "+0.20R a trade but deflated Sharpe 0.07; Monte Carlo drawdown 4.5x the limit; edge sits in a few huge days", 27),
    ("News spike reversal at 08:30 and FOMC", "news spike reversal", "1m", "fade the release spike after N quiet bars",
     "-0.14R a trade, fails the random-direction control", 13),
    ("Opening range breakout by ex-ante volatility state", "orb volatility state", "5m",
     "ORB variants split by overnight range / ATR and other volatility terciles",
     "0/22 pass; best top-minus-bottom t 2.6 but Holm p 0.22", 22),
    ("Overnight drift: long 16:00 -> 09:30 and the 02:00-03:00 European-open hour", "overnight drift", "1h",
     "Boyarchenko-Larsen-Whelan: hold NQ overnight, unconditionally or by closing order-imbalance proxy / prior day return",
     "02-03 ET drift real in 2010-18 (t 3.3) and gone from 2019; long overnight +3.4 points net (t 2.2, Holm 0.12) "
     "is the long-beta overnight premium, lost 13 points a night in 2022", 8),
    ("Opening range 30-minute breakout with 2-minute EMA pullback entry", "orb pullback", "1m",
     "first 10-minute close outside the 09:30-10:00 range, enter on a pullback to the 2-minute EMA20",
     "-0.22R a trade; gross about zero", 25),
    ("01:00 New York 15-minute range breakout", "asia range breakout", "5m", "break of the 01:00-01:15 range, 0.5R target",
     "-0.03R a trade at 1 point cost", 13),
    ("Asia-range inducement sweep (LIT) on NQ", "liquidity sweep inducement", "5m",
     "sweep of an untaken pivot during the European morning, entry on the fair-value gap",
     "about zero on NQ", 24),
]

if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else "rdta_nq.sqlite"
    reg = Registry(db)
    added = 0
    for name, fam, tf, desc, reason, n in PRIOR:
        hid = reg.import_prior(name, fam, "NQ", tf, desc, reason, SRC, n_configs=n, direction="long-short")
        added += hid is not None
    print(f"added {added} prior NQ results; registry counts {reg.trial_stats()[0]} trials")
