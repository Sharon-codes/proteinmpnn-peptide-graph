from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from analyze import ROOT,HERE


def normalized(values):
    r=rankdata(values,axis=1)
    r-=r.mean(axis=1,keepdims=True)
    return r/np.linalg.norm(r,axis=1,keepdims=True)


def correlations_with_ci(y,p, draws=2000):
    # One index draw for all predictors, matched to the same peptides.
    rng=np.random.default_rng(39020)
    n=len(y)
    obs=np.array([spearmanr(y,p[:,j]).statistic for j in range(p.shape[1])])
    boots=[]
    for start in range(0,draws,100):
        ix=rng.integers(0,n,(min(100,draws-start),n))
        ys=normalized(y[ix])
        boots.append(np.column_stack([(ys*normalized(p[ix,j])).sum(1) for j in range(p.shape[1])]))
    return obs, np.concatenate(boots)


def main():
    summary=pd.read_csv(ROOT/"msdd_expanded/bh3/paired_4401_4402_predictions.csv.gz")
    summary["panel"]=summary.bg+"_"+summary.target
    scores=pd.concat([pd.read_csv(HERE/"assay_scores.csv.gz"),pd.read_csv(HERE/"confirm_scores.csv.gz")])
    out=summary.join(scores.groupby(["panel","variant"]).blocked.mean(),on=["panel","seq22"])
    out["blocked_minus_alone"]=out.blocked-out.alone
    out["full_minus_blocked"]=out.near-out.blocked
    assert out.blocked.notna().all() and len(out)==4824
    out.to_csv(HERE/"all_bh3_effects.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    stats=[];lib_stats=[]
    predictors=["blocked_minus_alone","near_minus_alone","full_minus_blocked"]
    for (split,panel),g in out.groupby(["test","panel"]):
        split="exploration" if split else "held_out"
        obs,bs=correlations_with_ci(g.energy.to_numpy(),g[predictors].to_numpy())
        diff=bs[:,2]-bs[:,1]
        row=dict(split=split,panel=panel,n=len(g))
        for j,c in enumerate(predictors):
            row[c]=obs[j]
            row[c+"_lo"],row[c+"_hi"]=np.quantile(bs[:,j],[.025,.975])
        row["message_minus_full"],row["message_minus_full_lo"],row["message_minus_full_hi"]=obs[2]-obs[1], *np.quantile(diff,[.025,.975])
        within=[]
        for library,sub in g.groupby("library"):
            size=len(sub)
            if size<4: continue
            r = [spearmanr(sub.energy,sub[c]).statistic for c in predictors]
            lib_stats.append(dict(split=split,panel=panel,library=library,n=size,**dict(zip(predictors,r))))
            within.extend([r[0]]*size)
        row["within_library_weighted_rho"]=np.mean(within)
        stats.append(row)
    pd.DataFrame(stats).to_csv(HERE/"confirmation_summary.csv",index=False)
    pd.DataFrame(lib_stats).to_csv(HERE/"confirmation_by_library.csv",index=False)
    comp=[]
    for split,g in out[out.bg=="B"].groupby("test"):
        w=g.pivot(index="seq22",columns="target",values=["energy","blocked_minus_alone"]).sort_index()
        blocks=[w[("energy",t)].to_numpy() for t in ["BCLXL","MCL1"]]
        pred=[w[("blocked_minus_alone",t)].to_numpy() for t in ["BCLXL","MCL1"]]
        # Both calls reset the random generator. Sequence indices match across both receptor assays.
        ds=[correlations_with_ci(y,p[:,None]) for y,p in zip(blocks,pred)]
        boot=(ds[0][1]-ds[1][1]).ravel()
        comp.append(dict(split="exploration" if split else "held_out",n=len(w),
                         bcl_minus_mcl=float(ds[0][0][0]-ds[1][0][0]),low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
    pd.DataFrame(comp).to_csv(HERE/"matched_BIM_contrast.csv",index=False)

if __name__=="__main__":main()
