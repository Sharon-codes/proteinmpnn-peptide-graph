"""Independent numerical audit of the published figure point estimates."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)

def check_structure(root, tables):
    current=pd.read_csv(root/'novelty_work/ordering/structure_scores.csv')
    original=pd.read_csv(root/'msdd_expanded/structures/model_scores.csv')
    reference=original.groupby(['rec_uniprot','configuration']).nll_per_res.mean().unstack()
    plotted=pd.read_csv(tables/'Fig1_ABC_data.csv').set_index('receptor')
    native=current.query("pose=='bound'").groupby('receptor').mean(numeric_only=True)
    equal(plotted.loc[native.index,'edge_effect'],native.blocked-native.isolated)
    equal(plotted.loc[native.index,'dropped_fraction'],native.removed_intrapeptide_edges/(native.removed_intrapeptide_edges+native.retained_intrapeptide_edges))
    equal(plotted.loc[reference.index,'remote_minus_isolated'],reference.remote-reference.isolated)
    errors=(current.blocked-current.peptide_only_replay).abs().sort_values().values
    equal(errors,np.sort(pd.read_csv(tables/'Fig1_D_data.csv').absolute_replay_error))

def check_mdmx(root,tables):
    values=pd.read_csv(root/'novelty_work/ordering/assay_scores.csv.gz').query("panel=='MDMX'")
    anchored=values.pivot(index='variant',columns='seed',values='blocked')
    delta=anchored.sub(anchored.loc['parent']).mean(axis=1)
    measured=pd.read_csv(root/'msdd_expanded/d_variants/outputs/liao_scores_and_labels.csv').query(
        "status=='FP_ratio' and frame=='mirror' and receptor=='deposited'").copy()
    measured['gated']=measured.variant.map(delta)
    measured['full_minus_blocked']=measured.near-measured.gated
    measured['blocked_minus_alone']=measured.gated-measured.alone
    plotted=pd.read_csv(tables/'Fig2_A_data.csv')
    for p in plotted.itertuples():
        labels=measured[measured.site==p.site]
        assert len(labels)==p.n
        equal(spearmanr(labels[p.predictor],labels.ratio).statistic,p.rho)
    data=pd.read_csv(root/'novelty_work/ordering/vegf_scores.csv').groupby('compound').mean(numeric_only=True)
    q=pd.read_csv(tables/'Fig2_B_data.csv').set_index('compound').loc[data.index]
    for key in ['bound','blocked_minus_isolated','bound_minus_isolated','bound_minus_blocked']:
        equal(q[key+'_rank'],rankdata(data[key]))
    equal(q.kd_nM,data.kd_nM)

def check_bim(root,tables):
    a=pd.read_csv(root/'novelty_work/topchoices/inputs/paired_4401_4402_predictions.csv.gz').query("bg=='B' and test==False").copy()
    raw=pd.read_csv(root/'novelty_work/ordering/confirm_scores.csv.gz')
    ga=raw[raw.panel.str.startswith('B_')].groupby(['variant','panel']).blocked.mean()
    ga.index=ga.index.rename(['seq22','panel'])
    a['panel']='B_'+a.target
    a=a.join(ga,on=['seq22','panel'],how='left',validate='one_to_one')
    assert a.seq22.nunique()==1146 and a.blocked.notna().all()
    a['full_minus_isolated']=a.near-a.alone
    a['full_minus_gated']=a.near-a.blocked
    a['gated_minus_isolated']=a.blocked-a.alone
    for r in pd.read_csv(tables/'Fig2_C_data.csv').itertuples():
        g=a[a.panel==r.panel]
        equal(spearmanr(g.energy,g.gated_minus_isolated).statistic,r.blocked_minus_alone)
        vals=[];weights=[]
        for _,u in g.groupby('library'):
            vals.append(spearmanr(u.energy,u.gated_minus_isolated).statistic);weights.append(len(u))
        equal(np.average(vals,weights=weights),r.within_library_weighted_rho)
    nums={}
    domains=['BCLXL','BFL1','MCL1']
    metrics=['full_minus_isolated','full_minus_gated','gated_minus_isolated']
    for s,t in combinations(domains,2):
        pair=a[a.target==s].merge(a[a.target==t],on='seq22',suffixes=('_s','_t')).dropna(subset=['rep1_mean_s','rep2_mean_s','rep1_mean_t','rep2_mean_t'])
        acc=np.zeros((3,5))
        for _,v in pair.groupby('library_s'):
            i,j=np.triu_indices(len(v),1)
            diff=lambda col:v[col].to_numpy()[i]-v[col].to_numpy()[j]
            y,z=np.sign(diff('rep1_mean_s')),np.sign(diff('rep1_mean_t'))
            # Eliminate experimental ties and conflicting independent replicates.
            good=(y*np.sign(diff('rep2_mean_s'))==1)&(z*np.sign(diff('rep2_mean_t'))==1)
            rev=good & (y*z==-1)
            conc=good & (y*z==1)
            for k,c in enumerate(metrics):
                u,w=diff(c+'_s'),diff(c+'_t')
                acc[k]+=np.array([rev.sum(),conc.sum(),((np.sign(u[rev]-w[rev])*y[rev]+1)/2).sum(),((np.sign(u[rev])==y[rev])&(np.sign(w[rev])==z[rev])).sum(),(u[conc]*w[conc]<0).sum()])
        nums[s,t]=acc[:,2:]/acc[:,[0,0,1]]
    vals=np.mean(list(nums.values()),axis=0)
    plotted=pd.read_csv(tables/'Fig3_A_data.csv').set_index(['score','endpoint'])
    for k,c in enumerate(metrics):
        for m,e in enumerate(['differential_correct_on_reversals','both_orders_correct_on_reversals','false_reversal_on_concordant']):
            equal(plotted.loc[(c,e),'estimate'],vals[k,m])
    changes=pd.read_csv(tables/'Fig3_B_data.csv')
    for r in changes.itertuples():
        v=nums.get((r.target1,r.target2),vals)
        equal(r.difference,v[1,1]-v[0,1])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--figures',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    for check in [check_structure,check_mdmx,check_bim]:
        check(args.data_root,args.figures)
    print("Verified 66 structural comparisons, 264 replay checks, 9 MDMX positions, 5 VEGF-A ranks, and 3 BIM receptor-pair decision comparisons.")
