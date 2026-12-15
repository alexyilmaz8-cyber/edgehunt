"""Extra daily inputs beyond gold's own prices, aligned so signals stay causal.

Sources (all free):
- FRED (St. Louis Fed) CSV downloads, no key needed
- silver daily closes from the tsmom project (17:00 New York close, same as gold)

Timing rules, applied once here so strategy code can't get them wrong:
- FRED series are shifted by one trading day. H.15 yields, the dollar index and
  breakevens are published the next business day, so the value for day d is only
  used from the close of day d+1. (VIX/GVZ are known at d's close, but are shifted
  too for simplicity; this only makes signals slightly slower, never prescient.)
- Silver closes at the same 17:00 ET daily break as gold, so it is used same-day.
- Values are forward-filled at most 5 trading days across holidays/missing data.

Columns this adds to gold daily bars (NaN before a series starts):
"""
from __future__ import annotations

import os
import urllib.request

import pandas as pd

FRED = {
    "real_yield_10y": ("DFII10", "10-year TIPS real yield, %"),
    "breakeven_10y": ("T10YIE", "10-year breakeven inflation, %"),
    "ust10y": ("DGS10", "10-year Treasury yield, %"),
    "ust2y": ("DGS2", "2-year Treasury yield, %"),
    "tbill3m": ("DTB3", "3-month T-bill rate, %"),
    "fed_funds": ("DFF", "effective fed funds rate, %"),
    "dollar_broad": ("DTWEXBGS", "broad trade-weighted US dollar index"),
    "vix": ("VIXCLS", "CBOE VIX, S&P 500 implied vol"),
    "gvz": ("GVZCLS", "CBOE GVZ, gold implied vol (from 2008)"),
}
SAME_DAY = {"silver_close": "XAGUSD daily close at 17:00 ET"}
# real-time (never revised) series keyed by their release date; used from the next trading day
REALTIME = {"ads": "Philadelphia Fed ADS business conditions index, real-time value as first "
                   "published (about weekly, from Dec 2008)"}
REALTIME.update({
    "cpi": "US CPI-U, all items, NOT seasonally adjusted (never revised), index level; "
           "each month's value is used only from the 20th of the following month (after release)",
    "cot_mm_net": "CFTC COMEX gold: managed money (funds) net long as a share of open interest",
    "cot_pm_net": "CFTC COMEX gold: producers/merchants (hedgers) net long / open interest",
    "cot_swap_net": "CFTC COMEX gold: swap dealers net long / open interest",
    "cot_small_net": "CFTC COMEX gold: non-reportable (small traders) net long / open interest",
    "cot_oi": "CFTC COMEX gold: total open interest, contracts",
})
# weekly series: carry forward up to 3 weeks
FFILL_LIMIT = {"ads": 15, "cpi": 45, **{k: 15 for k in REALTIME if k.startswith("cot_")}}

COLUMNS_DOC = "\n".join(
    [f"  {k:<16}{v}" for k, v in SAME_DAY.items()] +
    [f"  {k:<16}{desc} (FRED {sid}, lagged 1 trading day)" for k, (sid, desc) in FRED.items()] +
    [f"  {k:<16}{v} (lagged 1 trading day after release)" for k, v in REALTIME.items()])
__doc__ += COLUMNS_DOC

AUX_DIR = "data/aux"


EXTRA_FRED = ["CPIAUCNS"]     # downloaded too, but handled with their own release timing


def download_fred(aux_dir: str = AUX_DIR, verbose: bool = True) -> list[str]:
    os.makedirs(aux_dir, exist_ok=True)
    done = []
    for name, (sid, _) in list(FRED.items()) + [(x, (x, "")) for x in EXTRA_FRED]:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "edgehunt-research/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            with open(os.path.join(aux_dir, f"fred_{sid}.csv"), "wb") as f:
                f.write(data)
            done.append(sid)
            if verbose:
                print(f"  FRED {sid:<9} -> {name}")
        except Exception as e:
            if verbose:
                print(f"  [warn] FRED {sid} failed: {e}")
    return done


ADS_URL = "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/ads/ADS_All_Vintages-zip.zip"


def download_ads(aux_dir: str = AUX_DIR, verbose: bool = True) -> str:
    """Download every published vintage of the ADS index (~170 MB zip) and keep,
    for each vintage, the latest value it reported: what was known on that date.
    Writes aux_dir/ads_realtime.csv (vintage_date, ref_date, ads). Needs openpyxl."""
    import datetime as dt
    import io
    import zipfile

    import openpyxl
    os.makedirs(aux_dir, exist_ok=True)
    if verbose:
        print("  downloading ADS vintages (~170 MB) ...")
    req = urllib.request.Request(ADS_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".xlsx")][0]
        xbytes = z.read(name)
    if verbose:
        print("  reading vintages (a few minutes) ...")
    ws = openpyxl.load_workbook(io.BytesIO(xbytes), read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    cols = next(rows)[1:]
    last_val, last_ref = [None] * len(cols), [None] * len(cols)
    for row in rows:
        for j, v in enumerate(row[1:]):
            if v is not None and v != "":
                last_val[j], last_ref[j] = v, row[0]
    out = os.path.join(aux_dir, "ads_realtime.csv")
    with open(out, "w") as f:
        f.write("vintage_date,ref_date,ads\n")
        for c, v, ref in zip(cols, last_val, last_ref):
            d = dt.datetime.strptime(str(c).split("_")[-1], "%m%d%y").date()
            f.write(f"{d.isoformat()},{str(ref).replace(':', '-')},{v}\n")
    if verbose:
        print(f"  ADS: {len(cols)} vintages -> {out}")
    return out


COT_URL = ("https://publicreporting.cftc.gov/resource/72hh-3qpy.json?$limit=5000"
           "&$order=report_date_as_yyyy_mm_dd&$where=cftc_contract_market_code='088691'")
# Reports published late during US government shutdowns: positions dated in these
# windows only became public at the end date (conservative).
COT_LATE = [("2013-09-30", "2013-11-05", "2013-11-12"),
            ("2018-12-21", "2019-03-05", "2019-03-11")]


def download_cot(aux_dir: str = AUX_DIR, verbose: bool = True) -> str:
    """COMEX gold disaggregated Commitments of Traders, futures only, from 2006.

    Positions are as of Tuesday and published Friday 15:30 ET, so each report is
    keyed by its release date (Tuesday + 3 days, or the shutdown catch-up date)
    and, like other release-dated series, used from the next trading day."""
    import json
    req = urllib.request.Request(COT_URL, headers={"User-Agent": "edgehunt-research/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        rows = json.loads(r.read())
    df = pd.DataFrame(rows)
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    oi = num("open_interest_all")
    report = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.normalize()
    release = report + pd.Timedelta(days=3)
    for start, end, avail in COT_LATE:
        late = (report >= start) & (report <= end)
        release[late] = pd.Timestamp(avail)
    out = pd.DataFrame({
        "release_date": release.dt.date, "report_date": report.dt.date,
        "cot_mm_net": (num("m_money_positions_long_all") - num("m_money_positions_short_all")) / oi,
        "cot_pm_net": (num("prod_merc_positions_long") - num("prod_merc_positions_short")) / oi,
        "cot_swap_net": (num("swap_positions_long_all") - num("swap__positions_short_all")) / oi,
        "cot_small_net": (num("nonrept_positions_long_all") - num("nonrept_positions_short_all")) / oi,
        "cot_oi": oi,
    })
    os.makedirs(aux_dir, exist_ok=True)
    path = os.path.join(aux_dir, "cot_gold.csv")
    out.to_csv(path, index=False)
    if verbose:
        print(f"  COT gold: {len(out)} weekly reports {out.report_date.iloc[0]} -> {out.report_date.iloc[-1]}")
    return path


def _read_fred(path: str) -> pd.Series:
    df = pd.read_csv(path)
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna()


def load_aux(aux_dir: str = AUX_DIR) -> pd.DataFrame:
    """Raw aux series keyed by calendar date (no lags applied yet)."""
    cols = {}
    p = os.path.join(aux_dir, "xagusd_d1.csv")
    if os.path.exists(p):
        x = pd.read_csv(p)
        cols["silver_close"] = pd.Series(x["c"].values, index=pd.to_datetime(x["d"]))
    for name, (sid, _) in FRED.items():
        p = os.path.join(aux_dir, f"fred_{sid}.csv")
        if os.path.exists(p):
            cols[name] = _read_fred(p)
    p = os.path.join(aux_dir, "ads_realtime.csv")
    if os.path.exists(p):
        a = pd.read_csv(p)
        cols["ads"] = pd.Series(pd.to_numeric(a["ads"], errors="coerce").values,
                                index=pd.to_datetime(a["vintage_date"])).dropna()
    p = os.path.join(aux_dir, "fred_CPIAUCNS.csv")
    if os.path.exists(p):
        c = _read_fred(p)
        # value for month M (dated the 1st) is released mid-month M+1: key it by the 20th of M+1
        c.index = c.index + pd.DateOffset(months=1) + pd.Timedelta(days=19)
        cols["cpi"] = c
    p = os.path.join(aux_dir, "cot_gold.csv")
    if os.path.exists(p):
        c = pd.read_csv(p)
        # several reports can share a catch-up release date: keep the latest report
        c = c.sort_values("report_date").drop_duplicates("release_date", keep="last")
        idx = pd.to_datetime(c["release_date"])
        for col in [k for k in REALTIME if k.startswith("cot_")]:
            cols[col] = pd.Series(c[col].values, index=idx).dropna()
    return pd.DataFrame(cols).sort_index()


def join_aux(daily: pd.DataFrame, aux: pd.DataFrame | None = None, aux_dir: str = AUX_DIR) -> pd.DataFrame:
    """Add aux columns to gold *daily* bars (index = date of the 17:00 ET close)."""
    aux = load_aux(aux_dir) if aux is None else aux
    if aux.empty:
        return daily
    days = pd.DatetimeIndex(daily.index.tz_localize(None).normalize())
    out = daily.copy()
    for c in aux.columns:
        s = aux[c].dropna()
        s = s[~s.index.duplicated(keep="last")]
        # carry the last known value forward (by calendar order) onto trading days
        aligned = s.reindex(days.union(s.index)).ffill(limit=FFILL_LIMIT.get(c, 5)).reindex(days)
        if c not in SAME_DAY:
            aligned = aligned.shift(1)          # published the next business day
        out[c] = aligned.values
    return out


def weekly_bars(daily: pd.DataFrame) -> pd.DataFrame:
    """Friday-close weekly bars from daily bars (aux columns take the last value)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    agg.update({c: "last" for c in daily.columns if c not in agg})
    w = daily.resample("W-FRI").agg(agg)
    return w.dropna(subset=["close"])
