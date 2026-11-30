"""Compute exact, symmetric three-factor decomposition for the eight crossed scores."""
from argparse import ArgumentParser
from itertools import permutations,product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
PDZ=HERE.parents[1]/"msdd_expanded/pdz"
FACTORS=["tokens","receptor_coords","ligand_pose"]

def corr(a):
    return np.corrcoef(np.stack([rankdata(x) for x in a.T]))[0,1:]

def main():
    p=ArgumentParser();p.add_argument("--template",choices=["vangl2","betapix"],default="vangl2");arg=p.parse_args()
    out=HERE if arg.template=="vangl2" else HERE/"betapix"
    raw=pd.read_csv(out/"pose_scores.csv.gz").groupby(["a","b","token_domain","receptor_geometry","ligand_pose","represented"],as_index=False).log_likelihood.mean()
    if arg.template=="vangl2":
        iso=pd.read_csv(PDZ/"scores.csv.gz").query("positions==4 and context=='isolated'").copy()
        iso["isolated"]=-iso.nll_nats
    else:
        iso=pd.read_csv(out/"isolated.csv.gz")
    iso=iso.groupby(["domain","represented"]).isolated.mean().unstack("domain")
    obs=pd.read_csv(out/"contrasts.csv.gz").query("scope=='core' and intervention=='swap'")
    all_rows=[]
    for (a,b),g in raw.groupby(["a","b"]):
        ds=(a,b)
        mat=g.pivot(index="represented",columns=["token_domain","receptor_geometry","ligand_pose"],values="log_likelihood")
        states={idx:mat[tuple(ds[i] for i in idx)]-iso[ds[idx[-1]]] for idx in product(range(2),repeat=3)}
        x=pd.DataFrame({"native":states[0,0,0]-states[1,1,1]})
        for j,key in enumerate(FACTORS):
            changes=[]
            for order in permutations(range(3)):
                state=[1]*3
                for k in order:
                    previous=tuple(state)
                    state[k]=0
                    if k==j:
                        changes.append(states[tuple(state)]-states[previous])
                        break
            x[key]=np.mean(changes,axis=0)
        assert np.allclose(x.native,x[FACTORS].sum(axis=1))
        d=obs.loc[(obs.a==a)&(obs.b==b),["a","b","motif","accession","represented","observed","native"]].merge(x.reset_index(),on="represented",suffixes=("_diag",""))
        assert np.allclose(d.native,d.native_diag)
        all_rows.append(d.drop(columns="native_diag"))
    assoc=pd.concat(all_rows,ignore_index=True)
    assoc.to_csv(out/"pose_contrasts.csv.gz",index=False)
    stats=[]
    arrays=[]
    _,groups=np.unique(assoc.represented,return_inverse=True)
    assoc["cluster"]=groups
    rng=np.random.default_rng(632537)
    for (a,b),g in assoc.groupby(["a","b"]):
        x=g[["observed","native"]+FACTORS].to_numpy()
        arrays.append((x,g.cluster.to_numpy()))
        for name,val in zip(["native"]+FACTORS,corr(x)):
            stats.append((a,b,name,len(g),g.represented.nunique(),val,np.median(np.abs(g[name]))))
    pd.DataFrame(stats,columns="a b component n_motifs n_tetramers rho_observed median_abs_contribution_nats".split()).to_csv(out/"pose_per_pair.csv",index=False)
    n=groups.max()+1
    def draw(counts):
        return np.mean([corr(x if counts is None else np.repeat(x,counts[ix],axis=0)) for x,ix in arrays],axis=0)
    base=draw(None)
    boots=np.stack([draw(rng.multinomial(n,np.full(n,1/n))) for _ in range(1500)])
    metrics=[]
    for c,name in enumerate(["native"]+FACTORS+["coords_minus_pose","coords_minus_tokens","pose_minus_tokens"]):
        if c<4: val,bs=base[c],boots[:,c]
        else:
            i,j=[(2,3),(2,1),(3,1)][c-4];val=base[i]-base[j];bs=boots[:,i]-boots[:,j]
        lo,hi=np.quantile(bs,[.025,.975])
        metrics.append((name,len(arrays),n,val,lo,hi))
    s=pd.DataFrame(metrics,columns="component n_domain_pairs n_tetramers macro_rho_or_difference ci_low ci_high".split())
    s.to_csv(out/"pose_macro.csv",index=False);print(s.to_string(index=False))

if __name__=="__main__":
    main()
