"""Test whether pose associations come from raw bound likelihood, isolated subtraction, or both."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
PDZ=HERE.parents[1]/"msdd_expanded/pdz"

def corr(x):
    ranked=np.stack([rankdata(z) for z in x.T])
    return np.corrcoef(ranked)[0,1:]

def main():
    p=ArgumentParser();p.add_argument("--template",choices=["vangl2","betapix"],default="vangl2");args=p.parse_args()
    out=HERE if args.template=="vangl2" else HERE/"betapix"
    split=pd.read_csv(out/"pose_contrasts.csv.gz")
    cells=pd.read_csv(out/"pose_scores.csv.gz").groupby(["a","b","token_domain","receptor_geometry","ligand_pose","represented"]).log_likelihood.mean()
    if args.template=="vangl2":
        i=pd.read_csv(PDZ/"scores.csv.gz").query("positions==4 and context=='isolated'").copy();i["isolated"]=-i.nll_nats
    else:
        i=pd.read_csv(out/"isolated.csv.gz")
    iso=i.groupby(["domain","represented"]).isolated.mean().unstack("domain")
    rows=[];per_pair=[]
    for (a,b),g in split.groupby(["a","b"]):
        y=g.set_index("represented").copy()
        y["isolated_pose"]=iso[a]-iso[b]
        y["raw_native"]=y.native+y.isolated_pose
        y["raw_pose"]=y.ligand_pose+y.isolated_pose
        y["negative_isolated"]=-y.isolated_pose
        for token,coords in product((a,b),repeat=2):
            v=cells.loc[a,b,token,coords,a]-cells.loc[a,b,token,coords,b]
            y[f"raw_pose_{'aa' if token==a and coords==a else 'ab' if token==a else 'ba' if coords==a else 'bb'}"]=v
        for pose,label in [(a,"common_pose_a"),(b,"common_pose_b")]:
            y[label]=cells.loc[a,b,a,a,pose]-cells.loc[a,b,b,b,pose]
        scores=["native","raw_native","ligand_pose","raw_pose","isolated_pose","negative_isolated","raw_pose_aa","raw_pose_ab","raw_pose_ba","raw_pose_bb","common_pose_a","common_pose_b"]
        for label,stat in zip(scores,corr(y[["observed"]+scores].to_numpy())):per_pair.append((a,b,len(y),label,stat))
        rows.append(y.reset_index())
    tab=pd.concat(rows,ignore_index=True)
    tab.to_csv(out/"pose_control_contrasts.csv.gz",index=False)
    pd.DataFrame(per_pair,columns="a b n_motifs component rho_observed".split()).to_csv(out/"pose_control_pairs.csv",index=False)
    ix,group=np.unique(tab.represented,return_inverse=True)
    tab["cluster"]=group
    arrays=[(g[["observed"]+scores].to_numpy(),g.cluster.to_numpy()) for _,g in tab.groupby(["a","b"])]
    def metric(count):
        return np.mean([corr(x if count is None else np.repeat(x,count[ix],axis=0)) for x,ix in arrays],axis=0)
    rng=np.random.default_rng(963791)
    base=metric(None);bs=np.stack([metric(rng.multinomial(len(ix),np.full(len(ix),1/len(ix)))) for _ in range(1500)])
    summaries=[]
    for k,model in enumerate(scores+["pose_corrected_minus_raw","pose_corrected_minus_negative_isolated"]):
        if k<len(scores):v,z=base[k],bs[:,k]
        else:
            j=3 if k==len(scores) else 5;v=base[2]-base[j];z=bs[:,2]-bs[:,j]
        lo,hi=np.quantile(z,[.025,.975]);summaries.append((model,v,lo,hi))
    # Select native receptor backgrounds AA and BB; each is physically deposited.
    for name,w in [
        ("mean_fixed_native_receivers",{"raw_pose_aa":.5,"raw_pose_bb":.5}),
        ("mean_common_poses",{"common_pose_a":.5,"common_pose_b":.5}),
        ("fixed_native_receivers_minus_common_poses",{"raw_pose_aa":.5,"raw_pose_bb":.5,"common_pose_a":-.5,"common_pose_b":-.5}),
        ("fixed_native_receivers_minus_unconstrained",{"raw_pose_aa":.5,"raw_pose_bb":.5,"raw_native":-1}),
        ("unconstrained_minus_common_poses",{"raw_native":1,"common_pose_a":-.5,"common_pose_b":-.5})]:
        weights=np.asarray([w.get(key,0.) for key in scores]);val=base@weights;z=bs@weights
        lo,hi=np.quantile(z,[.025,.975]);summaries.append((name,val,lo,hi))
    frame=pd.DataFrame(summaries,columns="component macro_rho_or_difference ci_low ci_high".split())
    frame.to_csv(out/"pose_control_macro.csv",index=False);print(frame.to_string(index=False))
if __name__=="__main__":
    main()
