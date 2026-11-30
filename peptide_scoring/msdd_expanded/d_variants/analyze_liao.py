"""Analyze archived, previously assayed Liao molecules. Randomization unit is a site."""
from itertools import permutations,product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr

HERE=Path(__file__).resolve().parent
OUT=HERE/'outputs'
REP=100000
SEED=951861
SCORES=['near_minus_alone','near','alone','near_minus_remote','remote','remote_minus_alone']

def normrank(x):
    r=rankdata(x).astype(float)
    r-=r.mean()
    return r/(r@r)**.5

def pvalue(n,obs,exact=False):
    add=int(not exact)
    return ((np.abs(n)>=np.abs(obs)-1e-12).sum(axis=0)+add)/(len(n)+add)

def site_block(frame,measure,endpoint):
    groups=[(i,g) for i,g in frame.groupby('site') if len(g)>=4 and g[measure].nunique()>1]
    # Identical permutations, sites and bootstrap draws for all predictors.
    blocks=[];rows=[]
    for i,g in groups:
        y=normrank(g[measure]);x=np.column_stack([normrank(g[c]) for c in SCORES])
        blocks.append((x,y));rows.append(y@x)
    sites=np.array([i for i,g in groups]);rho=np.array(rows)
    obs=rho.mean(axis=0)
    if endpoint=='SPR':
        sets=[np.array([y[list(j)]@x for j in permutations(range(len(y)))]) for x,y in blocks]
        null=np.array([np.mean(r,axis=0) for r in product(*sets)])
        exact=True
    else:
        rng=np.random.default_rng(SEED)
        null=np.zeros((REP,len(SCORES)))
        for x,y in blocks:
            for start in range(0,REP,1000):
                k=min(1000,REP-start)
                null[start:start+k]+=y[rng.random((k,len(y))).argsort(axis=1)]@x
        null/=len(groups)
        exact=False
    loo=(rho.sum(axis=0)-rho)/(len(groups)-1)
    rng=np.random.default_rng(SEED+1)
    indexes=rng.integers(0,len(groups),(20000,len(groups)))
    bootstrap=rho[indexes].mean(axis=1)
    pooled=np.array([spearmanr(frame[c],frame[measure]).statistic for c in SCORES])
    keep=~np.isin(sites,[1,2,5,6])
    rows=[]
    for j,score in enumerate(SCORES):
        lo,hi=np.quantile(bootstrap[:,j],[.025,.975])
        rows.append(dict(score=score,n_all_finite=len(frame),eligible_positions=len(sites),
            n_eligible=sum(len(g) for _,g in groups),mean_within_position_rho=obs[j],
            permutation_p_two_sided=pvalue(null[:,j],obs[j],exact),permutations=len(null),
            block_bootstrap_q025=lo,block_bootstrap_q975=hi,leave_one_position_min=loo[:,j].min(),
            leave_one_position_max=loo[:,j].max(),pooled_rho_all_finite=pooled[j],
            omit_template_changed_sites_mean=rho[keep,j].mean() if keep.any() else np.nan,
            eligible_after_omission=keep.sum()))
    comparisons=[]
    for j,score in enumerate(SCORES[1:],1):
        diff=rho[:,0]-rho[:,j];vals=np.mean(diff[indexes],axis=1)
        lo,hi=np.quantile(vals,[.025,.975])
        signs=np.array(list(product([-1,1],repeat=len(diff))))
        comparisons.append(dict(primary=SCORES[0],alternative=score,mean_paired_rho_difference=diff.mean(),
                            block_bootstrap_q025=lo,block_bootstrap_q975=hi,
                            position_signflip_p=pvalue((signs*diff).mean(axis=1),diff.mean(),True),
                            n_positions=len(diff),n_positive=(diff>0).sum()))
    individual=[]
    for i,(site,g) in enumerate(groups):
        individual.extend(dict(site=site,n=len(g),score=c,within_position_rho=rho[i,j],leave_position_out=loo[i,j])
                          for j,c in enumerate(SCORES))
    return rows,individual,comparisons

def auc(y,s):
    pos=y.sum();neg=len(y)-pos
    return (rankdata(s)[y].sum()-pos*(pos+1)/2)/(pos*neg)

def analyze():
    t=pd.read_csv(HERE/'inputs/Liao_tableS1.csv')
    spr=pd.read_csv(HERE/'inputs/Liao_tableS2.csv').set_index('variant')
    raw=pd.read_csv(OUT/'liao_raw.csv.gz')
    assert len(raw)==14800
    acc=[];sites=[];comparisons=[];detection=[];detail=[]
    for ver in ['deposited','WT_restored']:
        subset=raw[raw.receptor.isin([ver,'no_receptor'])]
        for fr,g in subset.groupby('frame'):
            keyed=g.pivot(index=['seed','variant'],columns='context',values='delta_nll')
            assert keyed.notna().all().all() and len(keyed)==185*8
            for a,b in [('near','alone'),('near','remote'),('remote','alone')]:
                keyed[f'{a}_minus_{b}']=keyed[a]-keyed[b]
            frame=t.merge(keyed.groupby('variant')[SCORES].mean().reset_index(),on='variant')
            assert len(frame)==184
            frame['receptor']=ver;frame['frame']=fr
            detail.extend(frame.to_dict(orient='records'))
            for ep,status in [('FP','FP_ratio'),('SPR','SPR_ratio')]:
                exp=frame[frame.status==status].copy()
                exp['y']=np.log10(exp.ratio) if ep=='FP' else np.log10(
                    exp.variant.map(spr.kd_nm)/spr.loc['parent','kd_nm'])
                rows,ind,cps=site_block(exp,'y',ep)
                for what,target in [(rows,acc),(ind,sites),(cps,comparisons)]:
                    target.extend(dict(endpoint=ep,receptor=ver,frame=fr,**r) for r in what)
            binary=frame[frame.status.isin(['FP_ratio','FP_NB'])].copy()
            binary['NB']=binary.status=='FP_NB'
            for c in SCORES:
                groups=[(i,grp) for i,grp in binary.groupby('site') if grp.NB.nunique()==2]
                vals=[auc(grp.NB.to_numpy(),grp[c]) for i,grp in groups]
                detection.append(dict(receptor=ver,frame=fr,score=c,n_finite=(~binary.NB).sum(),n_NB=binary.NB.sum(),
                    n_mixed_sites=len(vals),n_on_mixed_sites=sum(len(grp) for _,grp in groups),
                    n_NB_on_mixed_sites=sum(grp.NB.sum() for _,grp in groups),
                    pooled_auc=auc(binary.NB.to_numpy(),binary[c]),equal_site_mean_auc=np.mean(vals),
                    case_pair_weighted_within_site_auc=np.average(vals,weights=[grp.NB.sum()*(~grp.NB).sum() for _,grp in groups])))
    for name,data in [('liao_metrics',acc),('liao_position_ranks',sites),('liao_paired_contrasts',comparisons),
                      ('liao_detection',detection),('liao_scores_and_labels',detail)]:
        pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    (OUT/'liao_statistics.json').write_text(json.dumps(dict(permutation_seed=SEED,bootstrap_seed=SEED+1,
         fp_permutations=REP,bootstrap_repetitions=20000,spr_exact=True),indent=2))
if __name__=='__main__': analyze()
