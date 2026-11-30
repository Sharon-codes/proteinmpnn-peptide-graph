"""Pair the two independently deposited ligand-bound templates on the same assay contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def rho(x,y):
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]


def main():
    folder=Path(__file__).resolve().parent
    result=[]
    rng=np.random.default_rng(824941)
    for scope in ("core","intact"):
        keys=["motif","represented"]
        joined=None
        for template,subdir in [("vangl2",folder),("betapix",folder/"betapix")]:
            x=pd.read_csv(subdir/"contrasts.csv.gz").query("a=='SCRIB_1' and b=='SCRIB_3' and intervention=='swap'")
            x=x.loc[x.scope.eq(scope),keys+["observed","native","identity","geometry"]]
            joined=x if joined is None else joined.merge(x,on=keys+["observed"],suffixes=("_vangl2","_betapix"),validate="one_to_one")
        index,groups=np.unique(joined.represented,return_inverse=True)
        for metric in ("native","identity","geometry"):
            x,y,z=joined[["observed",metric+"_vangl2",metric+"_betapix"]].values.T
            def evaluate(ix):
                xr,yr,zr=map(rankdata,(x[ix],y[ix],z[ix]))
                cor=np.corrcoef([xr,yr,zr])
                return np.array([cor[0,1],cor[0,2],cor[0,1]-cor[0,2],cor[1,2]])
            terms=("rho_assay_vangl2","rho_assay_betapix","difference_vangl2_minus_betapix","rho_score_across_templates")
            values=evaluate(np.arange(len(joined)))
            bs=[]
            for i in range(1500):
                cnt=rng.multinomial(len(index),np.full(len(index),1/len(index)))
                bs.append(evaluate(np.repeat(np.arange(len(joined)),cnt[groups])))
            lo,hi=np.quantile(bs,[.025,.975],axis=0)
            for item,val,left,right in zip(terms,values,lo,hi):
                result.append((scope,metric,item,len(x),len(index),val,left,right))
    pd.DataFrame(result,columns="scope component metric n_motifs n_tetramers value ci_low ci_high".split()).to_csv(folder/"template_replication.csv",index=False)

if __name__=="__main__":
    main()
