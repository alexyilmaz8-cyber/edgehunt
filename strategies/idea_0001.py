"""Idea #1: gold next-day reversal after an abnormal daily return.

Source: "Gold and oil prices: abnormal returns, momentum and contrarian effects",
Financial Markets and Portfolio Management (2021), https://doi.org/10.1007/s11408-021-00380-w

Rule (as specified by the extraction stage, written before any results were seen):
at the 17:00 ET close of day t, if today's log return is more than k times the
rolling standard deviation of the previous `vol_window` daily returns (ending at
t-1), go short for one day; if it is more than k sigma below, go long for one day;
otherwise flat. The backtester applies the position from the close of t to the
close of t+1.
"""
import numpy as np
import pandas as pd

TIMEFRAME = "1d"
GRID = {"k": [1.5, 2.0, 2.5, 3.0], "vol_window": [20, 60, 120]}


def signal(df: pd.DataFrame, k: float, vol_window: int) -> pd.Series:
    r = np.log(df["close"]).diff()
    sigma = r.rolling(vol_window).std().shift(1)      # ends at t-1: today's move excluded
    pos = pd.Series(0.0, index=df.index)
    pos[r > k * sigma] = -1.0
    pos[r < -k * sigma] = 1.0
    return pos
