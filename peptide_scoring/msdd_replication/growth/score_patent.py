"""Test the previously assayed five-member all-D VEGF panel in Fig. 33B."""
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from score import infer

HERE=Path(__file__).resolve().parent
COSTS=['bound','isolated','far','bound_minus_isolated','bound_minus_far']
def rho(x,y):
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])

def main():
    data=pd.read_csv(HERE/'data/patent_fig33b.csv',dtype={'compound':str})
    assert len(data)==data.sequence.nunique()==5
    p=data.loc[data.compound.eq('978336'),'sequence'].item()
    for r in data.itertuples():
        assert len(r.sequence)==len(p)==58
        assert set(i+1 for i,(a,b) in enumerate(zip(r.sequence,p)) if a!=b).issubset({14,24,28,32})
        assert ''.join(r.sequence[i-1] for i in [14,24,28,32])==r.residues_14_24_28_32
    # Only archived compound identifiers/sequences are provided to the model.
    scores,audit=infer(data[['compound','sequence']],p)
    scores.to_csv(HERE/'patent_scores.csv',index=False);audit.to_csv(HERE/'structure_audit.csv',index=False)
    per=scores.pivot(index=['frame','ligand_copy','order','compound'],columns='context',values='nll_nats').reset_index()
    per['bound_minus_isolated']=per.bound-per.isolated;per['bound_minus_far']=per.bound-per.far
    labels=data[['compound','kd_nM']]
    d=per.groupby(['frame','compound'])[COSTS].mean().reset_index().merge(labels,on='compound')
    d.to_csv(HERE/'patent_sequence_means.csv',index=False)
    rows=[]
    for f,q in d.groupby('frame'):
        for m in COSTS:
            obs=rho(q[m],q.kd_nM)
            permutations_rho=[rho(q[m],v) for v in permutations(q.kd_nM)]
            p2=np.mean(np.abs(permutations_rho)>=abs(obs)-1e-10)
            rows.append([f,m,len(q),obs,p2])
    pd.DataFrame(rows,columns=['frame','metric','n_compounds','spearman_cost_vs_kd','exact_p_two_sided']).to_csv(HERE/'patent_rank.csv',index=False)
    for covariate in ['ligand_copy','order']:
        batches=per.groupby(['frame',covariate,'compound'])[COSTS].mean().reset_index().merge(labels,on='compound')
        rows=[]
        for (f,v),q in batches.groupby(['frame',covariate]):
            for m in COSTS:rows.append([f,v,m,rho(q[m],q.kd_nM)])
        pd.DataFrame(rows,columns=['frame',covariate,'metric','rho']).to_csv(HERE/f'patent_{covariate}_ranks.csv',index=False)
    print(pd.read_csv(HERE/'patent_rank.csv').round(3).to_string(index=False))

if __name__=='__main__':main()
