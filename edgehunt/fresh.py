"""Fresh, never-seen holdout data: April 2024 onwards, after the pysystemtrade history ends.

For each market we hold ONE deferred futures contract that was already listed in early 2024 and
is still trading (it expires after Nov 2026), so its daily price change is an exact futures
excess return with no roll. A second, later contract gives the carry (annualised log price
difference between the two, positive = backwardation). US Treasury futures are not listed that
far ahead, so bonds use Treasury ETFs (total return from adjusted close) minus the 3-month
T-bill rate as an excess-return proxy, with no carry.

    from edgehunt.fresh import build_fresh; build_fresh()     # writes data/fresh/*.csv

Rolling (added 8 Dec 2026). Yahoo drops a contract once it expires, and the December 2026 energy
contracts expired in November, so every rebuild after 25 Nov failed and the forward tests stopped.
Now the saved history is never re-downloaded or revised: each refresh only appends new days. Each
market holds the first contract in its cycle whose roll date (a little before its last trading day
or first notice) has not passed; when that changes, the series continues from the new contract by
chaining daily returns, so a roll adds no price jump and every day is still that contract's own
excess return. Carry uses the next contract in the cycle. A market that cannot be fetched keeps its
old rows and is reported; it no longer stops the others. The contract held per market is in
sources.json.
"""
import datetime as dt
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from .fresh_probe import ROOTS

FRESH_DIR = "data/fresh"
START = "2024-01-01"
CONTRACTS = {  # market -> (held contract, carry contract); chosen by availability only
    "sp500": ("ESZ26.CME", "ESH27.CME"), "nasdaq": ("NQZ26.CME", "NQZ27.CME"),
    "nikkei": ("NKDZ26.CME", "NKDH27.CME"),
    "gbp": ("6BZ26.CME", "6BH27.CME"), "jpy": ("6JZ26.CME", "6JH27.CME"),
    "cad": ("6CZ26.CME", "6CH27.CME"), "chf": ("6SZ26.CME", "6SH27.CME"),
    "aud": ("6AZ26.CME", "6AH27.CME"), "eur": ("6EZ26.CME", "6EH27.CME"),
    "gold": ("GCZ26.CMX", "GCM27.CMX"), "silver": ("SIZ26.CMX", "SIN27.CMX"),
    "copper": ("HGZ26.CMX", "HGH27.CMX"), "plat": ("PLF27.NYM", None),
    "pallad": ("PAZ26.NYM", "PAH27.NYM"), "crude_w": ("CLZ26.NYM", "CLF27.NYM"),
    "brent_w": ("BZZ26.NYM", "BZF27.NYM"), "heatoil": ("HOZ26.NYM", "HOF27.NYM"),
    "gasoiline": ("RBZ26.NYM", "RBF27.NYM"), "gas_us": ("NGZ26.NYM", "NGF27.NYM"),
    "corn": ("ZCZ26.CBT", "ZCN27.CBT"), "soybean": ("ZSN27.CBT", "ZSX27.CBT"),
    "soyoil": ("ZLZ26.CBT", "ZLN27.CBT"), "soymeal": ("ZMZ26.CBT", "ZMN27.CBT"),
    "sugar11": ("SBH27.NYB", None), "cotton2": ("CTZ26.NYB", "CTH27.NYB"),
    "coffee": ("KCZ26.NYB", "KCH27.NYB"),
}
BOND_ETFS = {"us2": "SHY", "us5": "IEI", "us10": "IEF", "us20": "TLT"}
MONTH = {c: i + 1 for i, c in enumerate("FGHJKMNQUVXZ")}


def _chart(ticker: str, adjusted: bool = False) -> pd.Series:
    u = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1=1704067200"
         f"&period2={int(dt.datetime.now().timestamp())}&interval=1d")
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    r = json.loads(urllib.request.urlopen(req, timeout=30).read())["chart"]["result"][0]
    vals = (r["indicators"]["adjclose"][0]["adjclose"] if adjusted
            else r["indicators"]["quote"][0]["close"])
    idx = pd.to_datetime(r["timestamp"], unit="s").normalize()
    s = pd.Series(vals, index=idx, dtype=float).dropna()
    return s[~s.index.duplicated(keep="last")]


def _expiry(ticker: str) -> pd.Timestamp:
    code = ticker.split(".")[0]
    return pd.Timestamp(2000 + int(code[-2:]), MONTH[code[-3]], 15)


# ------------------------------------------------------------------ rolling (8 Dec 2026)
# market -> (root, exchange suffix, months traded, roll rule). The roll rule says when to leave a
# contract for the next one, before its price goes thin: ("in", d) = day d of the contract month;
# ("prior", d) = day d of the month before; ("prior2", d) = day d two months before (Brent).
CYCLE = {
    "sp500": ("ES", "CME", "HMUZ", ("in", 8)), "nasdaq": ("NQ", "CME", "HMUZ", ("in", 8)),
    "nikkei": ("NKD", "CME", "HMUZ", ("in", 8)),
    "gbp": ("6B", "CME", "HMUZ", ("in", 8)), "jpy": ("6J", "CME", "HMUZ", ("in", 8)),
    "cad": ("6C", "CME", "HMUZ", ("in", 8)), "chf": ("6S", "CME", "HMUZ", ("in", 8)),
    "aud": ("6A", "CME", "HMUZ", ("in", 8)), "eur": ("6E", "CME", "HMUZ", ("in", 8)),
    "gold": ("GC", "CMX", "GJMQZ", ("prior", 20)), "silver": ("SI", "CMX", "HKNUZ", ("prior", 20)),
    "copper": ("HG", "CMX", "HKNUZ", ("prior", 20)), "plat": ("PL", "NYM", "FJNV", ("prior", 20)),
    "pallad": ("PA", "NYM", "HMUZ", ("prior", 20)),
    "crude_w": ("CL", "NYM", "FGHJKMNQUVXZ", ("prior", 10)), "brent_w": ("BZ", "NYM", "FGHJKMNQUVXZ", ("prior2", 20)),
    "heatoil": ("HO", "NYM", "FGHJKMNQUVXZ", ("prior", 20)), "gasoiline": ("RB", "NYM", "FGHJKMNQUVXZ", ("prior", 20)),
    "gas_us": ("NG", "NYM", "FGHJKMNQUVXZ", ("prior", 18)),
    "corn": ("ZC", "CBT", "HKNUZ", ("prior", 20)), "soybean": ("ZS", "CBT", "FHKNQUX", ("prior", 20)),
    "soyoil": ("ZL", "CBT", "FHKNQUVZ", ("prior", 20)), "soymeal": ("ZM", "CBT", "FHKNQUVZ", ("prior", 20)),
    "sugar11": ("SB", "NYB", "HKNV", ("prior", 15)), "cotton2": ("CT", "NYB", "HKNVZ", ("prior", 15)),
    "coffee": ("KC", "NYB", "HKNUZ", ("prior", 15)),
}


def _roll_date(market: str, year: int, month: int) -> pd.Timestamp:
    kind, day = CYCLE[market][3]
    back = {"in": 0, "prior": 1, "prior2": 2}[kind]
    y, m = divmod(year * 12 + (month - 1) - back, 12)
    return pd.Timestamp(y, m + 1, day)


def _contracts(market: str, today: pd.Timestamp, n: int = 4) -> list:
    """The next n contracts of a market whose roll date is after today, nearest first."""
    root, ex, months, _ = CYCLE[market]
    out, y = [], today.year
    while len(out) < n and y <= today.year + 3:
        for c in months:
            mo = MONTH[c]
            if _roll_date(market, y, mo) > today:
                out.append(f"{root}{c}{str(y)[-2:]}.{ex}")
                if len(out) == n:
                    break
        y += 1
    return out


def _read_saved(name: str) -> pd.DataFrame:
    p = os.path.join(FRESH_DIR, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    return pd.read_csv(p, index_col=0, parse_dates=True).sort_index()


def build_fresh(verbose: bool = True) -> dict:
    """Append new days to data/fresh, rolling contracts as they near expiry. History is kept as saved."""
    old_p, old_c = _read_saved("prices_d1.csv"), _read_saved("carry_d1.csv")
    if old_p.empty:
        return _build_first(verbose)
    try:
        old_rep = json.load(open(os.path.join(FRESH_DIR, "sources.json")))
    except Exception:                                   # noqa: BLE001
        old_rep = {}
    today = pd.Timestamp(dt.date.today())
    px, carry, report, failed = {}, {}, {}, []
    for m in CYCLE:
        prev = old_p[m].dropna() if m in old_p else pd.Series(dtype=float)
        rep = dict(old_rep.get(m, {}))
        held, a = None, None
        for t in _contracts(m, today):                  # nearest live contract that Yahoo still has
            try:
                a = _chart(t)
                if len(a) and a.index[-1] >= today - pd.Timedelta(days=10):
                    held = t
                    break
            except Exception:                           # noqa: BLE001
                continue
        if held is None or prev.empty:
            px[m] = prev
            carry[m] = old_c[m] if m in old_c else pd.Series(dtype=float)
            failed.append(m)
            rep["error"] = "no live contract could be fetched; kept the saved rows"
            report[m] = rep
            continue
        last = prev.index[-1]
        base = a[a.index <= last]
        if base.empty:                                  # the new contract has no price on or before our last day
            px[m] = prev
            carry[m] = old_c[m] if m in old_c else pd.Series(dtype=float)
            failed.append(m)
            rep["error"] = f"{held} has no price on or before {last.date()}; kept the saved rows"
            report[m] = rep
            continue
        new = a[(a.index > last) & (a.index < today)]   # never today's bar: it may still be trading, and saved days are never revised
        ext = prev.iloc[-1] * new / base.iloc[-1]       # chained: each new day is the held contract's own return
        px[m] = pd.concat([prev, ext])
        if rep.get("contract") != held:
            rep.setdefault("rolls", []).append({"from": rep.get("contract"), "to": held, "at": str(last.date())})
        rep.update(contract=held, last=str(px[m].index[-1].date()), days=len(px[m]), error=None,
                   zero_change_pct=round(100 * float((new.diff() == 0).mean()), 1) if len(new) > 1 else rep.get("zero_change_pct"))
        # carry: the next contract after the held one
        c_old = old_c[m].dropna() if m in old_c else pd.Series(dtype=float)
        c_new = pd.Series(dtype=float)
        later = [t for t in _contracts(m, today, 6) if t != held]
        best = None                                     # the later contract that trades most alongside the held one
        for nxt in later[:3]:
            try:
                b = _chart(nxt)
            except Exception:                           # noqa: BLE001
                continue
            both = pd.concat([a, b], axis=1).dropna()
            both = both[both.index > (c_old.index[-1] if len(c_old) else pd.Timestamp(START))]
            if best is None or len(both) > len(best[1]):
                best = (nxt, both)
        if best is not None:
            nxt, both = best
            yrs = (_expiry(nxt) - _expiry(held)).days / 365.25
            c_new = np.log(both.iloc[:, 0] / both.iloc[:, 1]) / yrs
            rep["carry_contract"] = nxt
        else:
            rep["carry_contract"] = None                # no later contract trades alongside; carry left empty for new days
        c_new = c_new[c_new.index < today] if len(c_new) else c_new
        carry[m] = pd.concat([x for x in (c_old, c_new) if len(x)]) if len(c_old) or len(c_new) else c_old
        report[m] = rep
        if verbose:
            print(f"  {m:<10}{held:<12}{len(new)} new days to {rep['last']}")
    # bonds: ETF total return minus T-bill, rebuilt in full as before (ETFs do not expire)
    tb = _fred_tbill()
    for m, etf in BOND_ETFS.items():
        try:
            s = _chart(etf, adjusted=True)
        except Exception:                               # noqa: BLE001
            px[m] = old_p[m].dropna() if m in old_p else pd.Series(dtype=float)
            failed.append(m)
            report[m] = {**old_rep.get(m, {}), "error": "could not fetch; kept the saved rows"}
            continue
        s = s[s.index < today]
        r = s.pct_change()
        cash = (tb.reindex(s.index).ffill() / 100 / 252).fillna(0)
        px[m] = 100 * (1 + (r - cash).fillna(0)).cumprod()
        report[m] = {"proxy": etf, "first": str(s.index[0].date()), "days": len(s), "last": str(s.index[-1].date())}
    if len(failed) == len(CYCLE) + len(BOND_ETFS):
        raise RuntimeError("no market could be fetched; data/fresh left as it was")
    P = pd.DataFrame(px).sort_index()[list(old_p.columns)]
    C = pd.DataFrame(carry).reindex(P.index)[[c for c in old_c.columns if c in carry]]
    P.to_csv(os.path.join(FRESH_DIR, "prices_d1.csv"), index_label="time")
    C.to_csv(os.path.join(FRESH_DIR, "carry_d1.csv"), index_label="time")
    report["_refreshed"] = {"at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "failed": failed}
    json.dump(report, open(os.path.join(FRESH_DIR, "sources.json"), "w"), indent=1)
    if failed and verbose:
        print("  not updated:", ", ".join(failed))
    return report


def _build_first(verbose: bool = True) -> dict:
    os.makedirs(FRESH_DIR, exist_ok=True)
    px, carry, report = {}, {}, {}
    for m, (held, nxt) in CONTRACTS.items():
        a = _chart(held)
        px[m] = a
        rep = {"contract": held, "first": str(a.index[0].date()), "days": len(a),
               "zero_change_pct": round(100 * float((a.diff() == 0).mean()), 1)}
        if nxt:
            b = _chart(nxt)
            both = pd.concat([a, b], axis=1).dropna()
            yrs = (_expiry(nxt) - _expiry(held)).days / 365.25
            carry[m] = np.log(both.iloc[:, 0] / both.iloc[:, 1]) / yrs
            rep["carry_contract"] = nxt
        report[m] = rep
        if verbose:
            print(f"  {m:<10}{held:<12}{rep['first']}  {rep['days']} days, "
                  f"{rep['zero_change_pct']}% unchanged days")
    # bonds: ETF total return minus T-bill
    tb = _fred_tbill()
    for m, etf in BOND_ETFS.items():
        s = _chart(etf, adjusted=True)
        r = s.pct_change()
        cash = (tb.reindex(s.index).ffill() / 100 / 252).fillna(0)
        px[m] = 100 * (1 + (r - cash).fillna(0)).cumprod()
        report[m] = {"proxy": etf, "first": str(s.index[0].date()), "days": len(s)}
        if verbose:
            print(f"  {m:<10}{etf:<12}{report[m]['first']}  {len(s)} days (ETF minus T-bill)")
    P = pd.DataFrame(px).sort_index()
    C = pd.DataFrame(carry).reindex(P.index)
    P.to_csv(os.path.join(FRESH_DIR, "prices_d1.csv"), index_label="time")
    C.to_csv(os.path.join(FRESH_DIR, "carry_d1.csv"), index_label="time")
    json.dump(report, open(os.path.join(FRESH_DIR, "sources.json"), "w"), indent=1)
    return report


def _fred_tbill() -> pd.Series:
    import glob
    for f in glob.glob("data/aux/*DTB3*") + glob.glob("data/aux/tbill3m*"):
        d = pd.read_csv(f)
        s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
        s.index = pd.to_datetime(d.iloc[:, 0])
        if s.dropna().index[-1] >= pd.Timestamp("2026-09-01"):
            return s.dropna()
    u = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
    d = pd.read_csv(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "x"}), timeout=60))
    s = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(d.iloc[:, 0])
    return s.dropna()
