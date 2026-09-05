from __future__ import annotations

import io, json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/dshan12/momentum-factor-study/main/data/cleaned"
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
PRICE_URL = f"{BASE}/monthly_adjclose_union.csv"
MEMBERSHIP_URL = f"{BASE}/sp500_membership_monthly.csv"
FF_URL = f"{BASE}/ff5_umd_monthly.csv"
SPECS = {"3m":(3,0), "6m":(6,0), "9m":(9,0), "12m":(12,0), "12-1":(12,1)}
DELAYS=(0,1,3,6); EXITS=(1,3,5,10,20); TOPKS=(1,3,5,10)
HORIZONS=(1,3,6,9,12,18,24); INTERVALS=((0,1),(1,3),(3,6),(6,9),(9,12),(12,18),(18,24))
COST=.001; RF=.02; BENCH="__BENCHMARK__"
START=pd.Timestamp("2006-09-30"); EARLY_END=pd.Timestamp("2016-12-31")
LATE_START=pd.Timestamp("2017-01-31"); END=pd.Timestamp("2024-12-31")


def get_csv(url:str)->pd.DataFrame:
    r=requests.get(url,timeout=120); r.raise_for_status()
    return pd.read_csv(io.BytesIO(r.content))

def me(x:Iterable)->pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(x))+pd.offsets.MonthEnd(0)

def load_data():
    p=get_csv(PRICE_URL); p["date"]=me(p["date"]); p=p.set_index("date").sort_index()
    p=p.apply(pd.to_numeric,errors="coerce").where(lambda z:z>0).loc[:END]
    m=get_csv(MEMBERSHIP_URL); m["date"]=me(m["date"]); m["ticker"]=m["ticker"].astype(str)
    mask=(m.pivot_table(index="date",columns="ticker",values="in_index",aggfunc="max")
          .reindex(index=p.index,columns=p.columns).fillna(0).astype(bool))
    label="SPY adjusted-close total return"
    try:
        import yfinance as yf
        raw=yf.download("SPY",start="2004-01-01",end="2025-02-01",auto_adjust=False,
                        progress=False,actions=False,threads=False)
        if raw.empty: raise RuntimeError("empty SPY response")
        if isinstance(raw.columns,pd.MultiIndex):
            s=raw[("Adj Close","SPY")] if ("Adj Close","SPY") in raw.columns else raw.iloc[:,0]
        else: s=raw["Adj Close"] if "Adj Close" in raw.columns else raw["Close"]
        s.index=pd.to_datetime(s.index); bp=s.resample("ME").last(); bp.index=me(bp.index)
        bp=bp.reindex(p.index).ffill().astype(float)
        if bp.loc["2005":"2024"].notna().sum()<220: raise RuntimeError("insufficient SPY history")
        br=bp.pct_change(fill_method=None)
    except Exception as e:
        print("SPY_DOWNLOAD_FAILED",repr(e))
        ff=get_csv(FF_URL); ff["date"]=me(ff["date"]); ff=ff.set_index("date").sort_index()
        br=(ff["Mkt-RF"]+ff["RF"]).reindex(p.index); bp=(1+br.fillna(0)).cumprod()
        label="Fama-French broad U.S. market total-return proxy"
    return p,mask,bp.rename("benchmark_price"),br.rename("benchmark_return"),label


def make_ranks(p,mask):
    lp=np.log(p); ranks={}
    for name,(lb,skip) in SPECS.items():
        x=(lp.shift(skip)-lp.shift(lb+skip)).where(mask).replace([np.inf,-np.inf],np.nan)
        ranks[name]=x.rank(axis=1,ascending=False,method="min",na_option="keep")
    pct={k:ranks[k].div(ranks[k].count(axis=1),axis=0) for k in ("3m","6m","12m")}
    c=(pct["6m"]+pct["12m"])/2
    ranks["6m+12m composite"]=c.rank(axis=1,ascending=True,method="min",na_option="keep")
    c3=(pct["3m"]+pct["6m"]+pct["12m"])/3
    ranks["3m+6m+12m composite"]=c3.rank(axis=1,ascending=True,method="min",na_option="keep")
    ov=c.where((ranks["6m"]<=10)&(ranks["12m"]<=10))
    ranks["6m+12m top10 overlap"]=ov.rank(axis=1,ascending=True,method="min",na_option="keep")
    return ranks

def leader(rank):
    ok=rank.notna().sum(axis=1)>=1
    return rank.idxmin(axis=1).where(ok).astype("object")

def pick(panel,tickers):
    out=[]
    for dt,t in tickers.items():
        out.append(panel.at[dt,t] if pd.notna(t) and t in panel.columns else np.nan)
    return pd.Series(out,index=tickers.index,dtype=float)

def periods(idx):
    return {"Full 2006-2024":(idx>=START)&(idx<=END),
            "Early 2006-2016":(idx>=START)&(idx<=EARLY_END),
            "Later 2017-2024":(idx>=LATE_START)&(idx<=END)}

def metrics(r,b,h=None):
    d=pd.concat([r.rename("r"),b.rename("b")],axis=1).dropna(); n=len(d)
    if not n: return {k:np.nan for k in ("months","cagr","benchmark_cagr","excess_cagr","vol","sharpe","max_drawdown","hit_rate","correlation","switches")}
    w=(1+d.r).cumprod(); bw=(1+d.b).cumprod(); y=n/12
    c=w.iloc[-1]**(1/y)-1 if w.iloc[-1]>0 else -1; bc=bw.iloc[-1]**(1/y)-1 if bw.iloc[-1]>0 else -1
    sd=d.r.std(ddof=1); rf=(1+RF)**(1/12)-1
    sw=np.nan if h is None else float(((h.reindex(d.index)!=h.reindex(d.index).shift())&h.reindex(d.index).notna()&h.reindex(d.index).shift().notna()).sum())
    return {"months":float(n),"cagr":float(c),"benchmark_cagr":float(bc),"excess_cagr":float(c-bc),
            "vol":float(sd*np.sqrt(12)),"sharpe":float((d.r-rf).mean()/sd*np.sqrt(12)) if sd>0 else np.nan,
            "max_drawdown":float((w/w.cummax()-1).min()),"hit_rate":float((d.r>d.b).mean()),
            "correlation":float(d.r.corr(d.b)),"switches":sw}

def one_stock_cost(gross,h):
    prev=h.shift(); traded=pd.Series(0.,index=h.index)
    traded[(h.notna())&(prev.isna())]=1
    traded[(h.isna())&(prev.notna())]=1
    traded[(h.notna())&(prev.notna())&(h!=prev)]=2
    return ((1+gross.fillna(0))*(1-traded*COST)-1).where(h.notna()),traded

def dynamic(rank,threshold):
    lead=leader(rank); cur=None; out=[]
    for dt in rank.index:
        if cur is not None:
            v=rank.at[dt,cur] if cur in rank.columns else np.nan
            if pd.isna(v) or v>threshold: cur=None
        if cur is None:
            x=lead.at[dt]; cur=None if pd.isna(x) else str(x)
        out.append(cur)
    return pd.Series(out,index=rank.index,dtype="object")


def strategies(ranks,ar,br):
    rows=[]; monthly={"benchmark":br}; holdings={}
    # Current leader, with stale-signal delays.
    for sig,rank in ranks.items():
        lead=leader(rank)
        for delay in DELAYS:
            raw=lead.shift(1+delay); h=raw.fillna(BENCH)
            g=pick(ar,raw).where(raw.notna(),br); missing=raw.notna()&g.isna(); g=g.where(~missing,0.)
            net,tr=one_stock_cost(g,h); sid=f"{sig} | delay {delay}m | top1"
            monthly[sid]=net; holdings[sid]=h.replace(BENCH,"Benchmark")
            for per,mask in periods(net.index).items():
                rows.append({"strategy":sid,"family":"monthly top-1 rotation","signal":sig,"delay_months":delay,
                             "top_k":1,"exit_rank":np.nan,"period":per,"missing_selected_returns":int(missing[mask].sum()),
                             "gross_notional_traded_per_year":float(tr[mask].mean()*12),**metrics(net[mask],br[mask],h[mask])})
        for threshold in EXITS:
            raw=dynamic(rank,threshold).shift(1); h=raw.fillna(BENCH)
            g=pick(ar,raw).where(raw.notna(),br); missing=raw.notna()&g.isna(); g=g.where(~missing,0.)
            net,tr=one_stock_cost(g,h); sid=f"{sig} | hold until rank>{threshold}"
            monthly[sid]=net; holdings[sid]=h.replace(BENCH,"Benchmark")
            for per,mask in periods(net.index).items():
                rows.append({"strategy":sid,"family":"rank-persistence exit","signal":sig,"delay_months":0,
                             "top_k":1,"exit_rank":threshold,"period":per,"missing_selected_returns":int(missing[mask].sum()),
                             "gross_notional_traded_per_year":float(tr[mask].mean()*12),**metrics(net[mask],br[mask],h[mask])})
        # Diversified top-k monthly rotation.
        for k in TOPKS:
            gv=[]; cv=[]; labels=[]; old={}
            for i,dt in enumerate(rank.index):
                selected=[] if i==0 else list(rank.iloc[i-1].dropna().nsmallest(k).index)
                if selected:
                    weights={t:1/len(selected) for t in selected}; g=float(ar.loc[dt,selected].fillna(0).mean()); lab=",".join(selected)
                else:
                    weights={BENCH:1.}; g=float(br.get(dt,np.nan)); lab="Benchmark"
                names=set(old)|set(weights); turnover=sum(abs(weights.get(x,0)-old.get(x,0)) for x in names)
                gv.append(g); cv.append(turnover*COST); labels.append(lab); old=weights
            gs=pd.Series(gv,index=rank.index); cs=pd.Series(cv,index=rank.index)
            net=((1+gs.fillna(0))*(1-cs)-1).where(gs.notna()); h=pd.Series(labels,index=rank.index,dtype="object")
            sid=f"{sig} | current top{k} equal-weight"
            for per,mask in periods(net.index).items():
                rows.append({"strategy":sid,"family":"monthly top-k rotation","signal":sig,"delay_months":0,"top_k":k,
                             "exit_rank":np.nan,"period":per,"missing_selected_returns":np.nan,
                             "gross_notional_traded_per_year":float((cs[mask]/COST).mean()*12),**metrics(net[mask],br[mask],h[mask])})
    return pd.DataFrame(rows),pd.DataFrame(monthly),pd.DataFrame(holdings)


def offset(idx,dt,n):
    x=dt+pd.offsets.MonthEnd(n); return x if x in idx else None

def fret(price,ticker,start,n):
    end=offset(price.index,start,n)
    if end is None:return np.nan
    if isinstance(price,pd.Series): a,b=price.get(start,np.nan),price.get(end,np.nan)
    else:
        if ticker not in price.columns:return np.nan
        a,b=price.at[start,ticker],price.at[end,ticker]
    return float(b/a-1) if pd.notna(a) and pd.notna(b) and a>0 and b>0 else np.nan

def breach(rank,ticker,start,k,maxh=36):
    for n in range(1,maxh+1):
        dt=offset(rank.index,start,n)
        if dt is None:return np.nan
        v=rank.at[dt,ticker] if ticker in rank.columns else np.nan
        if pd.isna(v) or v>k:return float(n)
    return float(maxh+1)

def independent_events(lead,cooldown=6):
    changes=lead.notna()&(lead!=lead.shift()); last={}; rows=[]
    for dt in lead.index[changes]:
        t=str(lead.at[dt]); old=last.get(t); independent=old is None or ((dt.year-old.year)*12+dt.month-old.month)>cooldown
        rows.append((dt,t,independent)); last[t]=dt
    return pd.DataFrame(rows,columns=["event_date","ticker","independent_6m"])


def events(ranks,p,bp):
    erows=[]; irows=[]; orows=[]
    for sig,rank in ranks.items():
        ev=independent_events(leader(rank)); ev=ev[(ev.event_date>=START)&(ev.event_date<=END)]
        for x in ev.itertuples(index=False):
            dt=pd.Timestamp(x.event_date); t=x.ticker; era="Later 2017-2024" if dt>=LATE_START else "Early 2006-2016"
            row={"signal":sig,"event_date":dt,"ticker":t,"independent_6m":bool(x.independent_6m),"era":era}
            for k in EXITS: row[f"months_until_rank_gt_{k}"]=breach(rank,t,dt,k)
            for h in HORIZONS:
                sr=fret(p,t,dt,h); br=fret(bp,None,dt,h); rel=(1+sr)/(1+br)-1 if pd.notna(sr) and pd.notna(br) and br>-1 else np.nan
                row[f"stock_{h}m"]=sr; row[f"benchmark_{h}m"]=br; row[f"relative_excess_{h}m"]=rel
            erows.append(row)
            if not x.independent_6m: continue
            for a,b in INTERVALS:
                sd=offset(p.index,dt,a)
                sr=fret(p,t,sd,b-a) if sd is not None else np.nan; br=fret(bp,None,sd,b-a) if sd is not None else np.nan
                rel=(1+sr)/(1+br)-1 if pd.notna(sr) and pd.notna(br) and br>-1 else np.nan
                irows.append({"signal":sig,"event_date":dt,"ticker":t,"era":era,"interval":f"{a}-{b}m",
                              "start_month":a,"end_month":b,"stock_return":sr,"benchmark_return":br,"relative_excess":rel})
            n=row["months_until_rank_gt_1"]
            if pd.notna(n) and n<=36:
                od=offset(rank.index,dt,int(n))
                if od is not None:
                    ps=fret(p,t,dt,int(n)); pb=fret(bp,None,dt,int(n)); prel=(1+ps)/(1+pb)-1 if pd.notna(ps) and pd.notna(pb) else np.nan
                    for h in (1,3,6,12):
                        sr=fret(p,t,od,h); br=fret(bp,None,od,h); rel=(1+sr)/(1+br)-1 if pd.notna(sr) and pd.notna(br) else np.nan
                        orows.append({"signal":sig,"event_date":dt,"ticker":t,"era":era,"overtake_date":od,"months_to_overtake":n,
                                      "relative_excess_before_overtake":prel,"post_horizon_months":h,"stock_return_after_overtake":sr,
                                      "benchmark_return_after_overtake":br,"relative_excess_after_overtake":rel})
    e=pd.DataFrame(erows); ints=pd.DataFrame(irows); ov=pd.DataFrame(orows); agg=[]
    ind=e[e.independent_6m]
    for (sig,era),g in ind.groupby(["signal","era"]):
        for h in HORIZONS:
            rel=g[f"relative_excess_{h}m"].dropna(); stock=g[f"stock_{h}m"].dropna()
            if len(rel): agg.append({"signal":sig,"era":era,"horizon_months":h,"events":len(rel),
                "mean_stock_return":stock.mean(),"median_stock_return":stock.median(),"mean_relative_excess":rel.mean(),
                "median_relative_excess":rel.median(),"outperformance_rate":(rel>0).mean(),
                "p25_relative_excess":rel.quantile(.25),"p75_relative_excess":rel.quantile(.75)})
    return e,pd.DataFrame(agg),ints,ov

def summaries(e,ints,ov):
    ia=(ints.groupby(["signal","era","interval"],as_index=False).agg(events=("relative_excess","count"),
        mean_stock_return=("stock_return","mean"),median_stock_return=("stock_return","median"),
        mean_relative_excess=("relative_excess","mean"),median_relative_excess=("relative_excess","median"),
        outperformance_rate=("relative_excess",lambda x:(x.dropna()>0).mean() if x.notna().any() else np.nan)))
    oa=(ov.groupby(["signal","era","post_horizon_months"],as_index=False).agg(events=("relative_excess_after_overtake","count"),
        median_months_to_overtake=("months_to_overtake","median"),mean_relative_excess_before_overtake=("relative_excess_before_overtake","mean"),
        median_relative_excess_before_overtake=("relative_excess_before_overtake","median"),
        mean_relative_excess_after_overtake=("relative_excess_after_overtake","mean"),
        median_relative_excess_after_overtake=("relative_excess_after_overtake","median"),
        post_overtake_outperformance_rate=("relative_excess_after_overtake",lambda x:(x.dropna()>0).mean() if x.notna().any() else np.nan)))
    rows=[]
    for (sig,era),g in e[e.independent_6m].groupby(["signal","era"]):
        row={"signal":sig,"era":era,"events":len(g)}
        for k in EXITS:
            c=f"months_until_rank_gt_{k}"; row[f"median_{c}"]=g[c].median(); row[f"mean_{c}"]=g[c].mean()
        rows.append(row)
    return ia,oa,pd.DataFrame(rows)

def choose(res):
    e=res[(res.period=="Early 2006-2016")&(res.months>=100)&res.family.isin(["monthly top-1 rotation","rank-persistence exit"])].copy()
    # Rank-based score avoids mixing incomparable raw units.
    e["selection_score"]=(.5*e.excess_cagr.rank(pct=True)+.3*e.sharpe.rank(pct=True)+
                          .2*e.max_drawdown.rank(pct=True)-.1*e.gross_notional_traded_per_year.rank(pct=True))
    b=e.sort_values(["selection_score","excess_cagr"],ascending=False).iloc[0]
    l=res[(res.strategy==b.strategy)&(res.period=="Later 2017-2024")].iloc[0]
    return {"selected_strategy":b.strategy,"early_selection_score":float(b.selection_score),"early_cagr":float(b.cagr),
            "early_benchmark_cagr":float(b.benchmark_cagr),"early_excess_cagr":float(b.excess_cagr),
            "early_max_drawdown":float(b.max_drawdown),"late_cagr":float(l.cagr),"late_benchmark_cagr":float(l.benchmark_cagr),
            "late_excess_cagr":float(l.excess_cagr),"late_max_drawdown":float(l.max_drawdown),"late_sharpe":float(l.sharpe)}

def clean_dict(d):
    return {str(k):(None if pd.isna(v) else v) for k,v in d.items()}

def main():
    p,mask,bp,br,label=load_data(); ranks=make_ranks(p,mask)
    ar=p.pct_change(fill_method=None); bad=(ar.lt(-.95)|ar.gt(4)); bad_count=int(bad.stack().sum()); ar=ar.mask(bad)
    res,mret,hold=strategies(ranks,ar,br); res=res.sort_values(["period","family","excess_cagr"],ascending=[True,True,False])
    e,ea,ints,ov=events(ranks,p,bp); ia,oa,pers=summaries(e,ints,ov)
    selected=choose(res); later=res[(res.period=="Later 2017-2024")&(res.family=="monthly top-1 rotation")].sort_values("excess_cagr",ascending=False)
    best=later.iloc[0]
    def val(df,signal,era,col,hcol=None,h=None):
        q=df[(df.signal==signal)&(df.era==era)]
        if hcol is not None:q=q[q[hcol]==h]
        return float(q.iloc[0][col]) if len(q) else np.nan
    key={"best_later_rule_descriptive":best.strategy,"best_later_cagr":float(best.cagr),"best_later_benchmark_cagr":float(best.benchmark_cagr),
         "best_later_excess_cagr":float(best.excess_cagr),"12m_event_median_excess_6m":val(ea,"12m","Later 2017-2024","median_relative_excess","horizon_months",6),
         "12m_event_median_excess_12m":val(ea,"12m","Later 2017-2024","median_relative_excess","horizon_months",12),
         "12m_median_months_until_overtaken":val(pers,"12m","Later 2017-2024","median_months_until_rank_gt_1"),
         "12m_median_6m_excess_after_overtake":val(oa,"12m","Later 2017-2024","median_relative_excess_after_overtake","post_horizon_months",6),
         "flagged_price_return_anomalies_removed":bad_count}
    files={"strategy_results.csv":res,"event_detail.csv":e,"event_aggregates.csv":ea,"event_intervals_detail.csv":ints,
           "gain_timing_summary.csv":ia,"overtake_detail.csv":ov,"after_overtake_summary.csv":oa,"rank_persistence.csv":pers,
           "monthly_strategy_returns.csv":mret.loc[START:END].reset_index(names="date"),"monthly_holdings.csv":hold.loc[START:END].reset_index(names="date")}
    for name,df in files.items():df.to_csv(OUT/name,index=False)
    summary={"benchmark_label":label,"data_start":str(p.index.min().date()),"data_end":str(p.index.max().date()),"price_tickers":int(p.shape[1]),
             "pre_registered":selected,"descriptive_best_later":clean_dict(best.to_dict()),"key_summary":key}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,default=str))
    print("TOP_LATER_ROTATION_RULES\n",later[["strategy","cagr","benchmark_cagr","excess_cagr","vol","sharpe","max_drawdown","gross_notional_traded_per_year"]].head(20).to_string(index=False))
    print("CORE_EVENT_AGGREGATES_LATER\n",ea[(ea.era=="Later 2017-2024")&ea.signal.isin(["3m","6m","9m","12m","12-1","6m+12m composite"])].to_string(index=False))
    print("CORE_GAIN_TIMING_LATER\n",ia[(ia.era=="Later 2017-2024")&ia.signal.isin(["6m","12m","6m+12m composite"])].to_string(index=False))
    print("CORE_PERSISTENCE_LATER\n",pers[(pers.era=="Later 2017-2024")&pers.signal.isin(["6m","12m","6m+12m composite"])].to_string(index=False))
    print("CORE_AFTER_OVERTAKE_LATER\n",oa[(oa.era=="Later 2017-2024")&oa.signal.isin(["6m","12m","6m+12m composite"])].to_string(index=False))
    print("RESULT_SUMMARY_JSON");print(json.dumps(summary,indent=2,default=str));print("END_RESULT_SUMMARY_JSON")
if __name__=="__main__":main()
