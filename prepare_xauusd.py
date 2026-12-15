"""Build the XAUUSD research dataset from the lab project's verified cache.

    python prepare_xauusd.py ../lab/cache/xauusd_m1.npz     # build data/xauusd_1h.csv + report
    python prepare_xauusd.py data/xauusd_1h.csv             # report only

Writes data/xauusd_1h.csv and prints a data-quality report, the research /
holdout split, and how gold itself behaved in each part (so a strategy that
merely rides the trend is easy to spot).
"""
import os
import sys

import numpy as np

from edgehunt import load_csv, load_lab_cache, resample_ohlc, sanity_report, split_holdout
from edgehunt.pipeline import estimate_bars_per_year
from edgehunt.stats import sharpe

COST_POINTS = 0.15   # $ per oz per side = $0.30 round trip (lab default: $0.25 spread + $0.05 comm)
BAR = "1h"
HOLDOUT_FRAC = 0.2


def main(src: str):
    if src.endswith(".npz"):
        m1 = load_lab_cache(src)
        print(f"loaded {len(m1):,} one-minute bars from {src}")
        df = resample_ohlc(m1, BAR)
        os.makedirs("data", exist_ok=True)
        out = os.path.join("data", f"xauusd_{BAR}.csv")
        df.to_csv(out, index_label="time", float_format="%.3f")
        print(f"wrote {out} ({len(df):,} bars)\n")
    else:
        df = load_csv(src)

    print("data quality")
    for k, v in sanity_report(df).items():
        print(f"  {k:<22}{v}")

    split = split_holdout(df, HOLDOUT_FRAC)
    bpy = estimate_bars_per_year(split.research)
    print(f"\n{split.describe()}")
    print(f"bars per year (measured): {bpy:,.0f}")

    first, last = df["close"].iloc[0], df["close"].iloc[-1]
    rt_bps = lambda p: 2 * COST_POINTS / p * 1e4
    print(f"round-trip cost: {rt_bps(first):.1f} bp at ${first:,.0f} -> {rt_bps(last):.1f} bp at ${last:,.0f}")

    r = df["close"].pct_change().fillna(0).values
    for name, seg in [("research", r[: split.cut]), ("holdout", r[split.cut:])]:
        print(f"buy-and-hold gold, {name}: Sharpe {sharpe(seg) * np.sqrt(bpy):.2f}, "
              f"return {np.exp(np.log1p(seg).sum()) - 1:+.0%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
