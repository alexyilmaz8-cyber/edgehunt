"""Probe Yahoo for live deferred contracts per market (data from <= 2024-04-01)."""
import json, urllib.request, datetime as dt, sys
ROOTS = {"sp500":"ES.CME","nasdaq":"NQ.CME","nikkei":"NKD.CME","us10":"ZN.CBT","us20":"ZB.CBT",
 "us5":"ZF.CBT","us2":"ZT.CBT","gbp":"6B.CME","jpy":"6J.CME","cad":"6C.CME","chf":"6S.CME",
 "aud":"6A.CME","eur":"6E.CME","nzd":"6N.CME","mxp":"6M.CME","gold":"GC.CMX","silver":"SI.CMX",
 "copper":"HG.CMX","plat":"PL.NYM","pallad":"PA.NYM","crude_w":"CL.NYM","brent_w":"BZ.NYM",
 "heatoil":"HO.NYM","gasoiline":"RB.NYM","gas_us":"NG.NYM","corn":"ZC.CBT","wheat":"ZW.CBT",
 "soybean":"ZS.CBT","soyoil":"ZL.CBT","soymeal":"ZM.CBT","sugar11":"SB.NYB","cotton2":"CT.NYB",
 "cocoa":"CC.NYB","coffee":"KC.NYB","livecow":"LE.CME","leanhog":"HE.CME","feedcow":"GF.CME"}
MONTHS = "FGHJKMNQUVXZ"
def fetch(t):
    u=f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1=1704067200&period2=1793800000&interval=1d"
    try:
        r=json.loads(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"Mozilla/5.0"}),timeout=20).read())["chart"]["result"]
    except Exception: return None
    if not r or not r[0].get("timestamp"): return None
    r=r[0]; ts=r["timestamp"]; c=r["indicators"]["quote"][0]["close"]
    return [(dt.datetime.utcfromtimestamp(a).date(),b) for a,b in zip(ts,c)]
if __name__=="__main__":
    out={}
    for m,root in ROOTS.items():
        sym,ex=root.split(".")
        found=[]
        for yy in (26,27,28):
            for mo in MONTHS:
                if yy==26 and MONTHS.index(mo)<11: continue   # must expire after Nov 2026
                t=f"{sym}{mo}{yy}.{ex}"; d=fetch(t)
                if d and d[0][0]<=dt.date(2024,4,1):
                    n=sum(x is not None for _,x in d); found.append((t,str(d[0][0]),n))
                    if len(found)>=2: break
            if len(found)>=2: break
        out[m]=found
        print(m, found, flush=True)
    json.dump(out,open("data/fresh/probe.json","w"),indent=1)
