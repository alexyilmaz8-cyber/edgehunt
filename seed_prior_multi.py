"""Record the trend-following ideas already tested in the tsmom project as counted trials
in the multi-market database, so the agent doesn't retest them and the deflated Sharpe
bar starts at the right height.

    python3 seed_prior_multi.py            # writes rdta_multi.sqlite

Source: tsmom/FINDINGS.md (22 markets, 2005-2026, daily; IS 2005-2015, OOS 2016-2026;
costs 0.5-2 bp one-way). Sharpes are net, portfolio level, 10% vol target where stated.
Note: those OOS years overlap this system's locked holdout (Jul 2023 - Oct 2026), so for
trend-following ideas the holdout is not blind.
"""
import sys

from edgehunt import Registry

SRC = "tsmom/FINDINGS.md (Oct 2026)"

PRIOR = [
    # name, family, timeframe, description, reason, OOS annual Sharpe, configs
    ("MOP 12-month time-series momentum", "time-series momentum", "1mo",
     "Moskowitz-Ooi-Pedersen: sign of past 12-month return per market, vol-scaled, monthly",
     "net Sharpe +0.35 (paper ~1.2); with 10% portfolio vol target +0.52 (IS 0.64 / OOS 0.40); "
     "k x h grid all +0.3 to +0.5; vol-scaled buy-and-hold did better (+0.51)", 0.40, 20),
    ("HOP 1/3/12-month trend blend", "trend blend multi horizon", "1mo",
     "Hurst-Ooi-Pedersen equal blend of 1, 3 and 12 month signals",
     "OOS Sharpe about 0.1 on its own", 0.10, 1),
    ("Baltas-Kosowski TREND with Yang-Zhang vol", "trend t-statistic signal", "1mo",
     "continuous TREND signal (t-stat of past returns), range-based volatility",
     "OOS Sharpe +0.35", 0.35, 1),
    ("EWMA crossover trend", "ewma crossover trend", "1d",
     "Levine-Pedersen exponentially weighted moving-average crossovers",
     "OOS Sharpe about 0.1 on its own", 0.10, 3),
    ("Blend of HOP + BK + EWMAC", "trend signal blend", "1d",
     "equal blend of the three trend signals, 10% portfolio vol",
     "Sharpe +0.46 (OOS 0.35); doubling costs cuts about 0.05", 0.35, 1),
    ("Equal-risk buy-and-hold", "risk parity long only", "1mo",
     "every market long, scaled to equal volatility (control strategy)",
     "Sharpe +0.46 to +0.51 at 10% vol; a benchmark, not an edge", 0.46, 1),
    ("50/50 TSMOM + equal-risk buy-and-hold", "trend plus risk parity mix", "1mo",
     "half MOP time-series momentum, half vol-scaled buy-and-hold",
     "Sharpe +0.67 (IS 0.69 / OOS 0.65), max DD -16%; best and most stable result, but below 1.0",
     0.65, 1),
]

if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else "rdta_multi.sqlite"
    reg = Registry(db)
    added = 0
    for name, fam, tf, desc, reason, sr, n in PRIOR:
        hid = reg.import_prior(name, fam, "MULTI21", tf, desc, reason, SRC, n_configs=n,
                               direction="long-short", oos_ann_sharpe=sr)
        added += hid is not None
    n, srs = reg.trial_stats(annualised=True)
    print(f"added {added} prior multi-market results; registry counts {n} trials, "
          f"annual Sharpes {srs}")
