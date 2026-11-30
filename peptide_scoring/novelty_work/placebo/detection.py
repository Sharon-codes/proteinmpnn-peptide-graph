"""Orthogonal endpoint on within-pair discordantly quantified, fully tested motifs."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
PDZ=HERE.parents[1]/"msdd_expanded/pdz"


def auc(x):
    y=x[:,0]>0
    p=y.sum();n=len(y)-p
    if not n or not p:return np.repeat(np.nan,x.shape[1]-1)
    return (rankdata(x[:,1:],axis=0)[y].sum(axis=0)-p*(p+1)/2)/(p*n)


def main():
    parser=ArgumentParser();parser.add_argument("--template",choices=["vangl2","betapix"],default="vangl2")
    args=parser.parse_args();out=HERE if args.template=="vangl2" else HERE/"betapix"
    raw=pd.read_csv(out/"pose_scores.csv.gz")
    cells=raw.groupby(["a","b","token_domain","receptor_geometry","ligand_pose","represented"]).log_likelihood.mean()
    assays=pd.read_csv(PDZ/"analysis_rows.csv.gz").query("positions==4").pivot(index=["motif","represented"],columns="domain",values="composite_pKd")
    scores=["native_raw","fixed_rec_a","fixed_rec_b","common_pose_a","common_pose_b"]
    metrics=[];rows=[]
    for a,b in raw[["a","b"]].drop_duplicates().itertuples(index=False):
        avail=assays[a].notna() & assays[b].notna()
        diff=assays.loc[avail,a].gt(0).astype(int)-assays.loc[avail,b].gt(0).astype(int)
        labels=diff.loc[diff.ne(0)].reset_index(name="binary_preference")
        mat=pd.DataFrame(dict(native_raw=cells.loc[a,b,a,a,a]-cells.loc[a,b,b,b,b],
              fixed_rec_a=cells.loc[a,b,a,a,a]-cells.loc[a,b,a,a,b],
              fixed_rec_b=cells.loc[a,b,b,b,a]-cells.loc[a,b,b,b,b],
              common_pose_a=cells.loc[a,b,a,a,a]-cells.loc[a,b,b,b,a],
              common_pose_b=cells.loc[a,b,a,a,b]-cells.loc[a,b,b,b,b]))
        z=labels.merge(mat.reset_index(),on="represented",validate="many_to_one");z["a"]=a;z["b"]=b
        rows.append(z)
        for metric,v in zip(scores,auc(z[["binary_preference"]+scores].to_numpy())):
            metrics.append((a,b,len(z),int((z.binary_preference>0).sum()),metric,v))
    pd.DataFrame(metrics,columns="a b n_discordant n_a_quantified component auc".split()).to_csv(out/"detection_pairs.csv",index=False)
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(out/"detection_rows.csv.gz",index=False)
    values,groups=np.unique(df.represented,return_inverse=True);df["group"]=groups
    arrays=[(s[["binary_preference"]+scores].to_numpy(),s.group.to_numpy()) for _,s in df.groupby(["a","b"])]
    def macro(count):return np.mean([auc(x if count is None else np.repeat(x,count[ix],axis=0)) for x,ix in arrays],axis=0)
    r=np.random.default_rng(38145);n=len(values)
    base=macro(None);boots=np.stack([macro(r.multinomial(n,np.full(n,1/n))) for _ in range(1500)])
    # Some bootstrap resamples can lose an entire minority endpoint in one pair.
    valid=np.isfinite(boots).all(axis=1);boots=boots[valid]
    low,hi=np.quantile(boots,[.025,.975],axis=0)
    m=pd.DataFrame(dict(component=scores,macro_auc=base,ci_low=low,ci_high=hi,n_valid_boots=len(boots),n_tetramers=n))
    m.to_csv(out/"detection_macro.csv",index=False);print(m.to_string(index=False))

if __name__=="__main__":
    main()
