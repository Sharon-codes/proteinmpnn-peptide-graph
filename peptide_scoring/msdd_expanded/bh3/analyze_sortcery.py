"""Assess sequence rankings vs calibrated SORTCERY observations. No hyperparameter selection."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from build_panel import HERE, FIXTURES

METRICS=["near_minus_alone","near","alone","far","near_minus_far","far_minus_alone","additive_oof","additive_held_library"]
def additive(df,long_puma=False):
    out=df.copy()
    out["fold"]=[int(x[:12],16)%5 for x in out.hash]
    out["additive_oof"]=np.nan
    out["additive_held_library"]=np.nan
    for (bg,target),g in out.groupby(["bg","target"]):
        rows=np.array([list(s[2:22 if bg=="B" or long_puma else 19]) for s in g.seq22])
        for column,splitter in [("additive_oof",g.fold),("additive_held_library",g.library)]:
            for f in sorted(splitter.unique()):
                held=splitter.to_numpy()==f
                encoder=OneHotEncoder(handle_unknown="ignore")
                train=encoder.fit_transform(rows[~held])
                model=Ridge(alpha=1.0,solver="lsqr",tol=1e-8).fit(train,g.energy.to_numpy()[~held])
                out.loc[g.index[held],column]=model.predict(encoder.transform(rows[held]))
    assert not out.additive_oof.isna().any()
    return out

def correlation(a,b):
    return float(spearmanr(a,b).statistic)

def ci(x,y,indices):
    a=rankdata(x[indices],axis=1)
    b=rankdata(y[indices],axis=1)
    a-=a.mean(axis=1,keepdims=True)
    b-=b.mean(axis=1,keepdims=True)
    return np.sum(a*b,axis=1)/np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1))

def assess(g,key,metrics,nboot):
    # Resample a unique assayed amino-acid sequence, retaining matched scores/labels.
    n=len(g)
    gen=np.random.default_rng(20261120)
    idx=gen.integers(n,size=(nboot,n))
    y=g.energy.to_numpy()
    out=[]
    pulls={}
    for m in metrics:
        x=g[m].to_numpy()
        vals=ci(x,y,idx)
        pulls[m]=vals
        lo,hi=np.quantile(vals,[.025,.975])
        out.append(dict(**key,metric=m,n=n,rho=correlation(x,y),lo95=lo,hi95=hi))
    if "near_minus_alone" in metrics and "far_minus_alone" in metrics:
        m1,m2="near_minus_alone","far_minus_alone"
        lo,hi=np.quantile(pulls[m1]-pulls[m2],[.025,.975])
        out.append(dict(**key,metric="rho_improvement_near_vs_far_residual",n=n,rho=correlation(g[m1],y)-correlation(g[m2],y),lo95=lo,hi95=hi))
    return out

def load_scores(pop,seeds,assays):
    dark=[]
    for bg,target in FIXTURES:
        wanted=assays[(assays.bg==bg)&(assays.target==target)]
        if pop=="subset":
            wanted=wanted[wanted.test]
        elif pop=="paired":
            wanted=wanted[wanted.n_targets==3]
        wanted=set(wanted.seq22)
        for seed in seeds:
            for ctx in ["near","far","alone"]:
                name=f"{pop}_{bg}_{target}_{ctx}_{seed}.csv.gz"
                path=HERE/"scores"/name
                if not path.exists() and pop=="subset":
                    path=HERE/"scores"/name.replace("subset_","paired_")
                if pop=="all":
                    parts=[HERE/"scores"/name.replace("all_",prefix+"_") for prefix in ["paired","extra"]]
                    if not all(p.exists() for p in parts):raise SystemExit(f"Awaiting {parts}")
                    obs=pd.concat([pd.read_csv(p) for p in parts])
                else:
                    if not path.exists():raise SystemExit(f"Awaiting {path}")
                    obs=pd.read_csv(path)
                sub=obs[obs.seq22.isin(wanted)]
                assert len(sub)==len(wanted)
                dark.append(sub)
    summed=pd.concat(dark).groupby(["seq22","bg","target","context"]).agg(nll=("nll","mean"),n=("seed","size"))
    assert summed.n.eq(len(seeds)).all()
    return summed.nll.unstack("context").reset_index()

def run(args):
    assay=pd.read_csv(HERE/"assays.csv.gz")
    if args.population=="longpuma":
        assay=assay.query("bg=='P' and target!='MCL1'").reset_index(drop=True)
        assay=additive(assay,True)
        pieces=[pd.read_csv(HERE/"scores"/f"longpuma_P_{t}_{ctx}_{s}.csv.gz") for t in ["BCLXL","BFL1"] for ctx in ["near","far","alone"] for s in args.seeds]
        model=pd.concat(pieces).groupby(["seq22","bg","target","context"]).nll.mean().unstack("context").reset_index()
        assert len(model)==len(assay)
    else:
        assay=additive(assay.query("compatible").reset_index(drop=True))
        model=load_scores(args.population,args.seeds,assay)
    df=model.merge(assay,on=["target","bg","seq22"],validate="one_to_one")
    for a,b in [("near","alone"),("far","alone"),("near","far")]: df[a+"_minus_"+b]=df[a]-df[b]
    tag=args.population+"_"+"_".join(map(str,args.seeds))
    df.sort_values(["target","bg","seq22"]).to_csv(HERE/(tag+"_predictions.csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    scores=[]
    for (bg,target),g in df.groupby(["bg","target"]):
        scores+=assess(g,{"bg":bg,"target":target},METRICS,args.boot)
    stat=pd.DataFrame(scores)
    stat.to_csv(HERE/(tag+"_rankings.csv"),index=False)
    within=[]
    for (bg,target,lib),g in df.groupby(["bg","target","library"]):
        if len(g)>=5:
            within+=assess(g,{"bg":bg,"target":target,"library":lib},METRICS,args.boot)
    pd.DataFrame(within).to_csv(HERE/(tag+"_within_library.csv"),index=False)
    diffs=[]
    for bg,g in df.groupby("bg"):
        for left,right in itertools.combinations(sorted(g.target.unique()),2):
            a=g[g.target==left].set_index("seq22")
            b=g[g.target==right].set_index("seq22")
            a=a.loc[a.index.intersection(b.index)]
            b=b.loc[a.index]
            d=a[METRICS+["energy"]]-b[METRICS+["energy"]]
            diffs+=assess(d,{"bg":bg,"left":left,"right":right},METRICS,args.boot)
    pd.DataFrame(diffs).to_csv(HERE/(tag+"_specificity.csv"),index=False)
    replicate=[]
    for (bg,target),g in df.groupby(["bg","target"]):
        g=g.dropna(subset=["rep1_mean","rep2_mean"])
        if len(g)>=3:
            replicate.append({"bg":bg,"target":target,"n":len(g),"rho_rep1_rep2":correlation(g.rep1_mean,g.rep2_mean),
                              "MAE_kcal_mol":np.mean(abs(g.rep1_mean-g.rep2_mean))})
    pd.DataFrame(replicate).to_csv(HERE/(tag+"_assay_repeats.csv"),index=False)
    print(stat[stat.metric.isin(["near_minus_alone","far_minus_alone","additive_oof"])].pivot(index=["bg","target","n"],columns="metric",values="rho").round(3))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--population",choices=["paired","subset","all","longpuma"],default="paired")
    parser.add_argument("--seeds",type=int,nargs="+",default=[4401])
    parser.add_argument("--boot",type=int,default=500)
    run(parser.parse_args())
