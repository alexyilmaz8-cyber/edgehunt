"""Extra data for the long-history universe: CFTC positioning for every market that has it, and
long-history US credit and labour-market series from FRED.

    from edgehunt.longaux import download_all; download_all()     # writes data/long/*.csv

COT (legacy futures-only report, CFTC Socrata dataset 6dca-aqww, from 1986):
  per market <m>_cot_comm   commercial (hedger) net position / open interest
             <m>_cot_spec   non-commercial (large speculator) net position / open interest
             <m>_cot_small  non-reportable (small trader) net position / open interest
             <m>_cot_oi     total open interest (contracts)
  Positions are as of Tuesday. Weekly reports are published the Friday after (Tuesday + 3 days;
  later during the 2013 and 2018-19 government shutdowns); before October 1992 reports were twice
  monthly with a longer lag, so we assume report + 11 days. A report is used from the SECOND
  trading day after its scheduled release (covers holiday-week delays). Ratios are clipped to
  +-1; euro reports before 1999 (a different contract) are dropped.
  Where CFTC changed a contract's code (exchange moves, consolidated e-mini + big contract), codes
  are spliced in priority order; the ratios to open interest make the splice scale-free.

FRED: baa_yield / aaa_yield (Moody's seasoned corporate yields, daily from 1986, used the next
  business day), credit_spread = baa - aaa, unemployment (monthly from 1948, used from the 15th
  of the following month, after the jobs report; latest-vintage values, revisions are small).
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

LONG_DIR = "data/long"
COT_FILE = os.path.join(LONG_DIR, "cot_legacy.csv")
FRED_FILE = os.path.join(LONG_DIR, "fred_long.csv")
SOCRATA = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"

# market -> CFTC contract codes, highest priority first (used where available on a date)
COT_CODES = {
    "sp500": ["13874+", "138741"], "nasdaq": ["20974+", "209742", "209741"], "nikkei": ["240741"],
    "us10": ["043602"], "us20": ["020601"], "us5": ["044601"], "us2": ["042601"],
    "gbp": ["096742"], "jpy": ["097741"], "cad": ["090741"], "chf": ["092741"], "aud": ["232741"],
    "eur": ["099741"], "nzd": ["112741"], "mxp": ["095741"],
    "gold": ["088691"], "silver": ["084691"], "copper": ["085692"], "plat": ["076651"],
    "pallad": ["075651"],
    "crude_w": ["067651"], "heatoil": ["022651"], "gasoiline": ["111659", "111652"],
    "gas_us": ["023651"],
    "corn": ["002602", "002601"], "wheat": ["001602", "001601"], "soybean": ["005602", "005601"],
    "soyoil": ["007601"], "soymeal": ["026603"], "sugar11": ["080732"], "cotton2": ["033661"],
    "cocoa": ["073732"], "coffee": ["083731"], "livecow": ["057642"], "leanhog": ["054642"],
    "feedcow": ["061641"], "vix": ["1170E1"],
}
COT_FIELDS = ("comm", "spec", "small", "oi")
COT_LATE = [  # (report from, report to, released) during US government shutdowns
    ("2013-10-01", "2013-10-15", "2013-10-25"),
    ("2018-12-25", "2019-01-22", "2019-02-15"),
]
WEEKLY_FROM = pd.Timestamp("1992-10-01")
FRED_SERIES = {"baa_yield": "DBAA", "aaa_yield": "DAAA", "unemployment": "UNRATE"}


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "edgehunt-research/0.1"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def download_cot(verbose: bool = True) -> pd.DataFrame:
    sel = ("report_date_as_yyyy_mm_dd,cftc_contract_market_code,open_interest_all,"
           "noncomm_positions_long_all,noncomm_positions_short_all,comm_positions_long_all,"
           "comm_positions_short_all,nonrept_positions_long_all,nonrept_positions_short_all")
    frames = []
    for m, codes in COT_CODES.items():
        parts = []
        for pri, code in enumerate(codes):
            url = (f"{SOCRATA}?$select={sel}&cftc_contract_market_code={urllib.parse.quote(code)}"
                   f"&$limit=50000&$order=report_date_as_yyyy_mm_dd")
            d = pd.DataFrame(json.loads(_get(url)))
            if d.empty:
                continue
            d["pri"] = pri
            parts.append(d)
        if not parts:
            continue
        d = pd.concat(parts)
        num = lambda c: pd.to_numeric(d[c], errors="coerce")
        oi = num("open_interest_all").replace(0, np.nan)
        out = pd.DataFrame({
            "market": m,
            "report_date": pd.to_datetime(d["report_date_as_yyyy_mm_dd"]).dt.normalize(),
            "pri": d["pri"],
            "comm": (num("comm_positions_long_all") - num("comm_positions_short_all")) / oi,
            "spec": (num("noncomm_positions_long_all") - num("noncomm_positions_short_all")) / oi,
            "small": (num("nonrept_positions_long_all") - num("nonrept_positions_short_all")) / oi,
            "oi": oi,
        })
        out = out.sort_values(["report_date", "pri"]).drop_duplicates("report_date", keep="first")
        if m == "eur":                       # code 099741 before 1999 is a different (ECU) contract
            out = out[out.report_date >= "1999-01-01"]
        for f in ("comm", "spec", "small"):  # thin contracts can exceed +-100% of open interest
            out[f] = out[f].clip(-1, 1)
        frames.append(out.drop(columns="pri"))
        if verbose:
            print(f"  {m:<10} {len(out):>5} reports {out.report_date.min():%Y-%m-%d} -> "
                  f"{out.report_date.max():%Y-%m-%d}")
    cot = pd.concat(frames, ignore_index=True)
    # weekly era: the first Friday at least 3 days after the report date (Tuesday -> Friday)
    r3 = cot["report_date"] + pd.Timedelta(days=3)
    rel = r3 + pd.to_timedelta((4 - r3.dt.dayofweek) % 7, unit="D")
    early = cot["report_date"] < WEEKLY_FROM
    rel[early] = cot.loc[early, "report_date"] + pd.Timedelta(days=11)
    for a, b, r in COT_LATE:
        late = (cot["report_date"] >= a) & (cot["report_date"] <= b)
        rel[late] = pd.Timestamp(r)
    cot["release_date"] = rel
    os.makedirs(LONG_DIR, exist_ok=True)
    cot.to_csv(COT_FILE, index=False, float_format="%.6g")
    return cot


def download_fred(verbose: bool = True) -> pd.DataFrame:
    import io
    cols = {}
    for name, sid in FRED_SERIES.items():
        d = pd.read_csv(io.BytesIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")))
        s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
        s.index = pd.to_datetime(d.iloc[:, 0])
        cols[name] = s.dropna()
        if verbose:
            print(f"  {name:<13} {sid:<7} {len(cols[name])} obs from {cols[name].index[0]:%Y-%m-%d}")
    f = pd.DataFrame(cols)
    f.to_csv(FRED_FILE, index_label="date")
    return f


def download_all(verbose: bool = True):
    download_cot(verbose)
    download_fred(verbose)


def _align(values: pd.Series, avail: pd.DatetimeIndex, days: pd.DatetimeIndex, limit: int) -> np.ndarray:
    """Value usable at each row's close: the latest value whose availability date <= that day."""
    s = pd.Series(values.values, index=avail).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(days.union(s.index)).ffill(limit=limit).reindex(days).values


def join_long_aux(P: pd.DataFrame) -> pd.DataFrame:
    """Add COT and long FRED columns to the long universe's daily frame (UTC-midnight index)."""
    days = P.index.tz_localize(None).normalize()
    bday = pd.offsets.BDay(1)
    new = {}
    if os.path.exists(COT_FILE):
        cot = pd.read_csv(COT_FILE, parse_dates=["report_date", "release_date"])
        for m, g in cot.groupby("market"):
            # from the SECOND trading day after the scheduled release: holiday weeks are sometimes
            # published a day late, and the cost is at most one day of staleness
            avail = pd.DatetimeIndex(g["release_date"] + 2 * bday)
            for f in COT_FIELDS:
                new[f"{m}_cot_{f}"] = _align(g[f], avail, days, limit=30)
    if os.path.exists(FRED_FILE):
        fr = pd.read_csv(FRED_FILE, index_col=0, parse_dates=True)
        for c in ("baa_yield", "aaa_yield"):
            s = fr[c].dropna()
            new[c] = _align(s, pd.DatetimeIndex(s.index + bday), days, limit=10)
        new["credit_spread"] = new["baa_yield"] - new["aaa_yield"]
        u = fr["unemployment"].dropna()
        avail = pd.DatetimeIndex(u.index + pd.offsets.MonthBegin(1) + pd.Timedelta(days=14))
        new["unemployment"] = _align(u, avail, days, limit=45)
    if not new:
        return P
    return pd.concat([P, pd.DataFrame(new, index=P.index)], axis=1)


COT_MARKETS = list(COT_CODES)
