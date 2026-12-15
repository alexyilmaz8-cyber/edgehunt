# NOT TESTED: an independent review found differences from the rule.
# code differs from the rule: Timing of the comparison: the spec's default applies the EMA up to t-1 and compares it with p(t-1). The code compares the t-1 EMA with the current month-end close p(t). This changes the signal, and so the sign, in some months.; The code clips each market's position to +/-3. The rule has no cap. Low-vol markets would be capped, so they are sized differently from sign(s)/sigma with equal-risk scaling.; Sizing uses sigma divided by the price level, which is a relative vol. The spec defines sigma as the EMA of absolute monthly price differences, and the position is sign(s)/sigma. The code's scaling by 1/|price| changes the relative weights across markets and over time, and a price near zero on an additive back-adjusted index would distort it.

"""Lemperiere et al., "Two centuries of trend following" (arXiv 1404.3274).

Rule: at each month-end build monthly closes p of each market's excess-return index.
EMA (alpha=1/n, excluding the current close) of past monthly closes; sigma = EMA (same
decay) of absolute monthly price changes. s = (p - EMA)/sigma. Position = sign(s)/sigma,
scaled to equal risk per market (inverse vol; book target ~10% annual vol, no
correlation adjustment), held fixed through the month. Long-short on all markets.
"""
import numpy as np
import pandas as pd
import math

TIMEFRAME = '1w'

GRID = {'n_months': [2, 3, 5, 7, 10]}


def signal(df, n_months=3):
    mk = ['sp500','ftse100','hang','nasdaq','dax','cac','nikkei','eurostx','aex','smi','mscising',
          'us10','us20','us5','us2','gilt','bund','bobl','shatz','jgb','btp','oat','cad10',
          'gbp','jpy','cad','chf','aud','eur','nzd','mxp','gold','silver','copper','plat','pallad',
          'crude_w','brent_w','heatoil','gasoiline','gas_us','corn','wheat','soybean','soyoil',
          'soymeal','sugar11','cotton2','cocoa','coffee','livecow','leanhog','feedcow','vix']
    mk = [c for c in mk if c in df.columns]
    px = df[mk]
    idx = df.index
    # causal month-end flag: the next weekly row (date + 7 days) falls in a new month
    nxt = idx + pd.Timedelta(days=7)
    is_me = np.asarray((nxt.year * 12 + nxt.month) != (idx.year * 12 + idx.month))
    m = px[is_me]
    alpha = 1.0 / n_months
    ema = m.ewm(alpha=alpha, adjust=False, min_periods=n_months).mean().shift(1)
    sig = m.diff().abs().ewm(alpha=alpha, adjust=False, min_periods=n_months).mean()
    s = (m - ema) / sig.replace(0, np.nan)
    sig_ret = (sig / m.abs().replace(0, np.nan)) * math.sqrt(12)
    valid = s.notna() & sig_ret.notna() & (sig_ret > 0)
    n_act = valid.sum(axis=1).clip(lower=1)
    per_mkt = 0.10 / np.sqrt(n_act)
    pos = np.sign(s).where(valid, 0.0).mul(per_mkt, axis=0) / sig_ret.where(valid)
    pos = pos.clip(-3, 3).fillna(0.0)
    out = pos.reindex(idx).ffill().fillna(0.0)
    return out
