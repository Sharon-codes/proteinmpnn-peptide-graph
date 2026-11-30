"""Summarize runs using receptor accessions as the sampling units."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROWS=HERE/"scores"
TOL=1.e-5

def median_interval(values, draws):
    return np.quantile(np.median(values[draws],axis=1),[.025,.975])

def summarize():
    df=pd.concat([pd.read_csv(path) for path in sorted(ROWS.glob("v_48_*.csv"))],ignore_index=True)
    assert len(df)==4*66*2 and not df.duplicated(['checkpoint','receptor','seed']).any()
    assert set(df.seed)=={4401,4402}
    assert len(df.drop_duplicates(['checkpoint','receptor']))==264
    df.to_csv(HERE/"all_scores.csv",index=False)
    df['effect']=df.blocked-df.isolated
    df['residual']=df.blocked-df.replay
    assert abs(df.residual).max()<TOL
    per=df.groupby(['checkpoint','receptor','pdb','length'],as_index=False).agg(
        effect=('effect','mean'),full_minus_blocked=('full_minus_blocked','mean'),
        full_minus_isolated=('full_minus_isolated','mean'),edges_removed=('edges_removed','first'))
    per.to_csv(HERE/"by_complex.csv",index=False)
    rng=np.random.default_rng(929311)
    boot={n:rng.integers(n,size=(10000,n)) for n in [66,58,8]}
    primary=[]
    for name, model in per.groupby('checkpoint'):
        sub=df.query('checkpoint==@name')
        for cohort,group in [('all',model),('short',model.query('length<48')),('long',model.query('length>=48'))]:
            group=group.sort_values('receptor')
            values=group.effect.to_numpy()
            lo,hi=median_interval(abs(values),boot[len(group)])
            none=group.edges_removed==0
            max_zero=group.loc[none,'effect'].abs().max() if none.any() else 0.0
            primary.append(dict(checkpoint=name,cohort=cohort,n=len(group),
                       replay_comparisons=2*len(group),max_replay_error_nats_per_res=float(sub.loc[sub.receptor.isin(group.receptor)].residual.abs().max()),
                       systems_exceed_1e_minus5=int((abs(values)>TOL).sum()),systems_exceed_0p01=int((abs(values)>.01).sum()),
                       systems_exceed_0p1=int((abs(values)>.1).sum()),
                       systems_with_pruned_edges=int((group.edges_removed>0).sum()),
                       largest_abs_no_pruned_edges=float(max_zero),
                       median_abs=float(np.median(abs(values))),median_abs_ci_lo=float(lo),median_abs_ci_hi=float(hi),
                       signed_median=float(np.median(values)), min_effect=float(values.min()), max_effect=float(values.max()),
                       max_abs=float(abs(values).max())))
    table=pd.DataFrame(primary)
    table.to_csv(HERE/'checkpoint_summary.csv',index=False)
    contrasts=[]
    for cohort,group in [('all',per),('short',per.query('length<48')),('long',per.query('length>=48'))]:
        w=group.pivot(index='receptor',columns='checkpoint',values='effect').sort_index()
        for a,b in combinations(w,2):
            vals=w[a].to_numpy();other=w[b].to_numpy();idx=boot[len(w)]
            change=np.median(abs(other)[idx],axis=1)-np.median(abs(vals)[idx],axis=1)
            lo,hi=np.quantile(change,[.025,.975])
            changed=(abs(vals)>TOL)&(abs(other)>TOL)
            contrasts.append(dict(cohort=cohort,first=a,second=b,n=len(w),n_nonzero_both=int(changed.sum()),
                                  n_concordant_sign_in_nonzero=int((np.sign(vals[changed])==np.sign(other[changed])).sum()),rho_signed=float(spearmanr(vals,other).statistic),rho_abs=float(spearmanr(abs(vals),abs(other)).statistic),
                                  median_abs_difference_marginal=float(np.median(abs(other))-np.median(abs(vals))),paired_cluster_ci_lo=float(lo),paired_cluster_ci_hi=float(hi)))
    pd.DataFrame(contrasts).to_csv(HERE/'checkpoint_comparisons.csv',index=False)
    across=per.pivot(index='receptor',columns='checkpoint',values='effect')
    joined=per.drop_duplicates('receptor').set_index('receptor')[['pdb','length','edges_removed']].join(across)
    joined['min_abs_effect']=across.abs().min(axis=1)
    joined['max_abs_effect']=across.abs().max(axis=1)
    joined['signed_flip_beyond_tolerance']=(across.min(axis=1)<-TOL)&(across.max(axis=1)>TOL)
    joined.to_csv(HERE/'checkpoint_signs.csv')
    print(table[table.cohort.isin(['all','long'])].to_string(index=False))

if __name__=='__main__':
    summarize()
