from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEVEL = [0.025, 0.975]


def structures():
    rows = pd.read_csv(HERE / "structure_scores.csv")
    group = rows.groupby(["receptor", "pdb", "length", "pose"]).mean(numeric_only=True).reset_index()
    group["edge_effect"] = group.blocked - group.isolated
    group["message_effect"] = group.full - group.blocked
    group["total_effect"] = group.full - group.isolated
    group["dropped_fraction"] = group.removed_intrapeptide_edges / (
            group.removed_intrapeptide_edges + group.retained_intrapeptide_edges)
    group.to_csv(HERE / "structure_effects.csv", index=False)
    tab = []
    rng = np.random.default_rng(39017)
    for pose, g in group.groupby("pose"):
        for a,b in [(0,100),(6,12),(13,24),(25,47),(48,65)]:
            x = g[g.length.between(a,b)]
            y = x.edge_effect.to_numpy()
            boot = np.median(np.abs(rng.choice(y,(20000,len(y)),replace=True)),axis=1)
            lo, hi = np.quantile(boot, LEVEL)
            tab.append(dict(pose=pose, length_range=f"{a}-{b}", n=len(x), edges_dropped=(x.removed_intrapeptide_edges>0).sum(),
                         effect_over_1e_minus5=(abs(y)>1e-5).sum(), effect_over_0p01=(abs(y)>0.01).sum(),
                         effect_over_0p10=(abs(y)>0.1).sum(), median_edge_effect=np.median(y),
                         median_abs_edge_effect=np.median(abs(y)), abs_low=lo, abs_high=hi,
                         median_abs_message_effect=x.message_effect.abs().median(),
                         median_abs_full_effect=x.total_effect.abs().median(), median_edge_deleted_fraction=x.dropped_fraction.median(),
                         edge_effect_range_min=min(y), edge_effect_range_max=max(y)))
    out=pd.DataFrame(tab);out.to_csv(HERE/"structure_summary.csv",index=False)
    diff=group.pivot(index="receptor",columns="pose",values=["total_effect","edge_effect","message_effect"])
    npairs=group.receptor.nunique()
    print(out.to_string(index=False))
    print("max validation discrepancy", abs(rows.peptide_only_replay-rows.blocked).max())
    print("all-accession signs", (group[group.pose=="bound"].edge_effect>1e-5).sum(),(group[group.pose=="bound"].edge_effect< -1e-5).sum())
    for c in ("edge_effect","message_effect","total_effect"):
        print("bound minus shifted median absolute",c,abs(diff[c].bound-diff[c].near_4A).median())


def assays():
    raw=pd.read_csv(HERE/"assay_scores.csv.gz")
    d=raw[raw.panel=="MDMX"].copy()
    d["mut_cost"] = d.blocked-d.seed.map(d[d.variant=="parent"].set_index("seed").blocked)
    sub=d.groupby("variant").mut_cost.mean().rename("blocked")
    panel=pd.read_csv(ROOT/"msdd_expanded/d_variants/outputs/liao_scores_and_labels.csv")
    panel=panel[(panel.frame=="mirror") & (panel.receptor=="deposited") & (panel.status=="FP_ratio")].join(sub,on="variant")
    panel["blocked_minus_alone"] = panel.blocked-panel.alone
    panel["full_minus_blocked"] = panel.near-panel.blocked
    assert panel.blocked.notna().all()
    predictors = ["near_minus_alone","blocked_minus_alone","full_minus_blocked"]
    site=[]
    for k,g in panel.groupby("site"):
        if len(g)<4 or g.ratio.nunique()<2:continue
        for c in predictors:
            r=spearmanr(g[c],g.ratio).statistic
            site.append(dict(site=k,predictor=c,rho=r,n=len(g)))
    sites=pd.DataFrame(site);sites.to_csv(HERE/"mdmx_by_site.csv",index=False)
    w=sites.pivot(index="site",columns="predictor",values="rho")
    rng=np.random.default_rng(39018)
    inds=rng.integers(0,len(w),(20000,len(w)))
    print("MDMX: intramolecular edges removed", d.removed_intrapeptide_edges.unique())
    print(w.mean())
    dx=w.near_minus_alone - w.full_minus_blocked
    print("paired full correction minus message effect", dx.mean(), np.quantile(dx.to_numpy()[inds].mean(1),LEVEL))
    b=raw[raw.panel!="MDMX"].groupby(["panel","variant"]).blocked.mean().rename("blocked")
    x=pd.read_csv(ROOT/"msdd_expanded/bh3/subset_4401_4402_predictions.csv.gz")
    x['panel']=x.bg+'_'+x.target
    x=x.join(b,on=['panel','seq22']);assert x.blocked.notna().all()
    x["blocked_minus_alone"]=x.blocked-x.alone
    x["full_minus_blocked"]=x.near-x.blocked
    x.to_csv(HERE/"bh3_assay_effects.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    stats=[]
    for key,g in x.groupby("panel"):
        shape=len(g)
        vals=g[["energy","near_minus_alone","blocked_minus_alone","full_minus_blocked"]].to_numpy()
        obs=[spearmanr(vals[:,0], vals[:,j]).statistic for j in (1,2,3)]
        rng=np.random.default_rng(39019)
        ix=rng.integers(0,shape,(5000,shape))
        from scipy.stats import rankdata
        y=rankdata(vals[ix,0],axis=1)
        y-=y.mean(1,keepdims=True)
        y=y/np.linalg.norm(y,axis=1,keepdims=True)
        boots=[]
        for j in (1,2,3):
            r=rankdata(vals[ix,j],axis=1)
            r-=r.mean(1,keepdims=True)
            boots.append((y*(r/np.linalg.norm(r,axis=1,keepdims=True))).sum(1))
        stats.append(dict(panel=key, n=shape, edges_removed=raw[raw.panel==key].removed_intrapeptide_edges.max(),
                       full=obs[0], blocked=obs[1], messages=obs[2], blocked_lo=np.quantile(boots[1],.025),
                       blocked_hi=np.quantile(boots[1],.975), diff_full_minus_messages=obs[0]-obs[2],
                       diff_lo=np.quantile(boots[0]-boots[2],.025),diff_hi=np.quantile(boots[0]-boots[2],.975)))
    summary=pd.DataFrame(stats);summary.to_csv(HERE/"bh3_assay_ranks.csv",index=False)
    print(summary.to_string(index=False))

if __name__ == "__main__":
    assays()
    structures()
