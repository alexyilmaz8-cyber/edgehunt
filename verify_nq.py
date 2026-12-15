"""Independent re-check of the NQ tester, from the raw 15-minute file with plain loops.

Takes one tested rule with fixed settings (idea #1: long NQ 00:00 -> 03:00 New York on sessions
when VIX is above 1.15x its median of the previous 60 sessions) and rebuilds every trade without
using edgehunt's bar building, daily-column alignment, position shift or cost code. The trade
list must match the backtester's positions and its net return must agree.

    python3 verify_nq.py
"""
import importlib

import numpy as np
import pandas as pd

from edgehunt.backtest import asset_returns, held_matrix, net_returns
from edgehunt.data import split_holdout
from edgehunt.nq import ASSETS, load_nq, nq_costs

P = dict(E_entry_hour_ET=0, H_hold_hours=3, L_median_lookback_sessions=60, M_vix_multiple=1.15)

# ---- the tester's version (research period only)
df = split_holdout(load_nq("1h"), 0.2).research
mod = importlib.import_module("strategies_nq.idea_0001")
held, assets = held_matrix(df, mod.signal(df, **P), ASSETS, 1.0)
K = nq_costs()[assets]
cost = K.reindex(K.index.union(df.index)).ffill().reindex(df.index).bfill().to_numpy()
net = net_returns(held, asset_returns(df, assets, ASSETS), cost)
h = held[:, 0]
entries = df.index[(h == 1) & (np.r_[0, h[:-1]] == 0)]
print(f"tester:      {len(entries)} trades, net return sum {net.sum():+.4f}, "
      f"research {df.index[0].date()} -> {df.index[-1].date()}")

# ---- independent version: raw files, plain loops
raw = pd.read_csv("data/nq/nq_15m.csv", index_col=0, parse_dates=True)
raw = raw[raw.index <= df.index[-1] + pd.Timedelta(minutes=45)]
ny = raw.index.tz_convert("America/New_York")
vix = pd.read_csv("data/nq/aux/fred_VIXCLS.csv")
vix = pd.Series(pd.to_numeric(vix.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(vix.iloc[:, 0])).dropna()
close, px = raw["close"].to_numpy(), raw["px"].to_numpy()
by_day = {}
for i, t in enumerate(ny):                       # New York calendar date -> rows
    by_day.setdefault(t.date(), []).append(i)

# sessions in order (a session is named by the date of its 17:00 close), with the VIX known before it
sessions = sorted({(t + pd.Timedelta(hours=6)).date() for t in ny})
vix_before = []
for s in sessions:
    v = vix[vix.index < pd.Timestamp(s)]
    v = v[v.index >= pd.Timestamp(s) - pd.Timedelta(days=7)]
    vix_before.append(float(v.iloc[-1]) if len(v) else np.nan)

total, n, mismatched = 0.0, 0, 0
my_entries = []
for j, s in enumerate(sessions):
    if j < 60 or np.isnan(vix_before[j]) or any(np.isnan(vix_before[j - 60:j])):
        continue
    if not vix_before[j] > 1.15 * float(np.median(vix_before[j - 60:j])):
        continue
    rows = by_day.get(s, [])
    # buy at the last price before 00:00, sell at the last price before 03:00 (same calendar day)
    before = [i for i in by_day.get((pd.Timestamp(s) - pd.Timedelta(days=1)).date(), []) if ny[i].hour == 23]
    during = [i for i in rows if ny[i].hour < 3]
    if not before or not during:
        continue
    b, e = before[-1], during[-1]
    total += close[e] / close[b] - 1 - 0.5 / px[b] - 0.5 / px[e]
    n += 1
    my_entries.append(raw.index[b])
print(f"independent: {n} trades, net return sum {total:+.4f}")
a = {t.floor("h") + pd.Timedelta(hours=1) for t in my_entries}     # bought at 00:00 = start of the first bar held
b = {t for t in entries}
print(f"entry hours in both: {len(a & b)}, only tester: {len(b - a)}, only independent: {len(a - b)}")
ok = len(a ^ b) <= 0.01 * len(b) and abs(total - net.sum()) < 0.01 * max(1.0, abs(net.sum())) + 0.01
print("VERIFY " + ("OK" if ok else "MISMATCH"))
