"""Record gold ideas already tested in the lab project (and ifvg_b2b.py) as
counted trials, so the agent doesn't retest them and the Deflated Sharpe bar
reflects how much searching has really been done on this data.

    python seed_prior_gold.py rdta.sqlite

Safe to run more than once: entries already present are skipped.
Source: lab/README.md, lab/out/edges.txt, lab/out/finalists.txt (data 2012-01 to 2026-09,
costs $0.30/oz round trip, in-sample 2012-2021, out-of-sample 2022-2026).
"""
import sys

from edgehunt import Registry

SWEEP = ("part of the lab 1,526-configuration sweep (5 setups x 5 biases x sessions x vol "
         "regime x exits): best in-sample t about 1.4 vs about 3.8 expected from luck; "
         "no in-sample leader held up 2022-2026 (OOS avg R -0.07 to +0.04)")

PRIOR = [
    # name, family, timeframe, direction, description, reason, source
    ("Fair value gap entries", "ict fair value gap", "5m-4h", "long-short",
     "limit entry at FVG edge, structural stop, R-multiple or setup target", SWEEP, "lab sweep"),
    ("Inverse FVG entries", "ict inverse fair value gap", "5m-4h", "long-short",
     "entry on inverted FVG with bias filters", SWEEP, "lab sweep"),
    ("Liquidity sweep entries", "ict liquidity sweep", "5m-4h", "long-short",
     "fade sweeps of prior-day, Asia range, London killzone or swing levels", SWEEP, "lab sweep"),
    ("Candle range theory", "candle range theory", "5m-4h", "long-short",
     "CRT range sweep and reclaim, targeting the opposite side of the range", SWEEP, "lab sweep"),
    ("Opening range breakout", "opening range breakout", "5m-4h", "long-short",
     "break of a session opening range; IS leaders were London short ORBs",
     SWEEP + "; best (London short ORB) IS +0.12R -> OOS 0.00R, fails at $0.50 spread", "lab sweep"),
    ("IFVG + FVG back-to-back", "ifvg fvg back to back", "15m", "long-short",
     "Alex's discretionary setup: opposite FVG on the inversion candle, OB zone, limit at zone "
     "edge, stop outside zone, 2R target",
     "about 0R before costs across all stop-buffer / RR combinations 2012-2026; Aug-Sep 2026 "
     "hot streak not predictive", "ifvg_b2b.py"),
    ("Asian-hours drift", "session drift asia", "1h", "long-only",
     "long gold 18:00-03:00 ET (gold rises in Asian hours, falls in Western hours)",
     "effect is present (t 5) but mostly in the first 3 minutes after the 18:00 ET reopen as bid "
     "quotes recover from the reopen spread; untradeable; the rest (+0.5-1 bp/hour) is below costs",
     "CBS 2019 thesis; World Gold Council H1-2026; lab edges"),
    ("London AM fix dip", "london fix", "5m", "short-only",
     "short around the LBMA AM auction 10:25-10:40 London",
     "real and persistent (-0.7 bp, t -4.9 since 2015) but far below costs",
     "Caminschi & Heaney 2013; Abrantes-Metz & Metz 2014; lab edges"),
    ("Intraday momentum", "intraday momentum", "30m", "long-short",
     "first half hour (and overnight) return predicts the last COMEX half hour",
     "weak in gold (t up to 2.5 IS, inconsistent OOS); does not pay after costs",
     "Gao, Han, Li & Zhou 2018; lab edges"),
    ("Time-series momentum", "time-series momentum", "1d", "long-short",
     "sign of past 5-250 day return, next day",
     "positive Sharpe but below buy-and-hold in both periods (OOS 0.26-0.83 vs B&H 0.91); "
     "no edge beyond being long gold", "Moskowitz, Ooi & Pedersen 2012; lab edges"),
    ("Day-of-week effect", "day of week seasonality", "1d", "long-short",
     "trade gold by weekday", "no weekday significant (all |t| < 1.7) and signs flip between periods",
     "lab edges"),
    # ---- added from newsrev/ and tsmom/ ----
    ("News spike reversal", "news spike fade against trend", "1m", "long-short",
     "after a big move at a scheduled release (>= 0.5 daily ATR within 60 min) against the prior "
     "trend, fade it; 70-config grid of trend filters x entries x exits plus a pre-declared primary",
     "negative everywhere: primary -0.20R/trade (t -3.1) at $0.40 costs, 3/15 years positive; "
     "full grid negative 2012-21; fading every big spike also loses (-0.19R); following the news "
     "instead is about 0R", "newsrev/xau_results.txt, xau_bignews.txt"),
    ("News spike reversal: entry timing", "news spike fade entry timing", "1m", "long-short",
     "refined entries for the news fade: RSI oversold/divergence, anchored VWAP, retests, "
     "higher-low, sweeps, limit orders (about 20 variants)",
     "0/8 indicator entries positive 2012-21; every timing variant negative after costs; random "
     "entry -0.07R vs hindsight-perfect +7.1R, so the reversal exists but can't be timed",
     "newsrev/xau_indicators.txt, xau_entries.txt"),
    ("Vol-scaled 12-month TSMOM", "time-series momentum vol scaled", "1mo", "long-short",
     "Moskowitz-Ooi-Pedersen: sign of past 12-month return, sized to target vol, monthly rebalance",
     "gold alone Sharpe +0.42 (t 1.6) vs buy-and-hold +0.63; long 66% of months, so mostly beta; "
     "only useful as a diversifier inside a multi-asset portfolio",
     "MOP 2012; Kim, Tse & Wald 2016; tsmom/FINDINGS.md"),
]

# Studies in my wider research folder that are NOT gold and so are not recorded here:
#   ema_* (NQ 12-EMA open strategy), fastalpha (NQ), lab NQ results.

if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else "rdta.sqlite"
    reg = Registry(db)
    added = 0
    for name, fam, tf, direction, desc, reason, src in PRIOR:
        hid = reg.import_prior(name, fam, "XAUUSD", tf, desc, reason, src, direction=direction)
        if hid is not None:
            added += 1
    n, _ = reg.trial_stats()
    print(f"added {added} prior gold results; registry now counts {n} trials")
