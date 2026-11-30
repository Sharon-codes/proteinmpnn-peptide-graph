"""Join frozen scores to measurements, summarize within-domain ranks and detection."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
MODEL=['complex','isolated','distant','near_minus_isolated','near_minus_distant']
BASE=['class_I','template_identity4','other_domain_detectability']
ALL=MODEL+BASE


def coefficients(y,x,event):
    if len(y)<3 or len(np.unique(y))<2:return np.full(x.shape[1],np.nan)
    ranks=rankdata(x,axis=0)
    if event=='detection':
        pos=y.astype(bool); n=pos.sum(); m=len(pos)-n
        return (ranks[pos].sum(0)-n*(n+1)/2)/(n*m)
    yr=rankdata(y); yr=yr-yr.mean()
    xr=ranks-ranks.mean(axis=0)
    norm=np.sqrt(np.sum(yr**2)*np.sum(xr**2,axis=0))
    return np.divide(yr @ xr,norm,out=np.full_like(norm,np.nan),where=norm>0)


def evaluate():
    data=HERE/'data'
    a=pd.read_csv(data/'human_assays.csv')
    summary=a.groupby('domain').agg(workbook_rows=('motif','size'),tested=('composite_pKd','count'),
        quantified=('composite_pKd',lambda x:x.gt(0).sum()),fp_quantified=('fp_kd_uM',lambda x:x.gt(0).sum())).reset_index()
    summary['below_quantification']=summary.tested-summary.quantified
    summary['missing_or_unlisted']=a.motif.nunique()-summary.tested
    summary.to_csv(HERE/'assay_coverage.csv',index=False)
    templates=pd.read_csv(HERE/'templates.csv').merge(pd.read_csv(data/'structure_audit.csv'),on=['pdb','domain'])
    a=a.merge(templates[['domain','gene','deposited_segment']],on='domain')
    # Assay-aware comparator using all observed OTHER receptor genes in this fixed panel.
    # Same accession/ligand can occur in multiple receptors. Never use the target gene's own measurements.
    calls=a.dropna(subset=['composite_pKd']).copy()
    calls['detected']=calls.composite_pKd.gt(0).astype(int)
    other=[]
    for gene in a.gene.unique():
        tmp=calls[calls.gene.ne(gene)].groupby(['motif','gene']).detected.mean().groupby('motif').mean()
        other.append(tmp.rename('other_domain_detectability').reset_index().assign(gene=gene))
    a=a.merge(pd.concat(other),how='left',on=['gene','motif'])
    nll=pd.read_csv(HERE/'scores.csv.gz')
    nll=nll.groupby(['domain','positions','represented','context']).nll_nats.mean().unstack().reset_index()
    pieces=[]
    for k in sorted(nll.positions.unique()):
        q=a.copy();q['represented']=q.sequence.str[-k:];q['positions']=k
        pieces.append(q.merge(nll,on=['positions','domain','represented'],validate='many_to_one'))
    joined=pd.concat(pieces,ignore_index=True)
    for c in ['complex','distant','isolated']:joined[c]=-joined[c]
    joined['near_minus_isolated']=joined.complex-joined.isolated
    joined['near_minus_distant']=joined.complex-joined.distant
    joined['class_I']=[int(seq[-3] in 'ST' and seq[-1] in 'VILF') for seq in joined.sequence]
    joined['template_identity4']=[sum(x==y for x,y in zip(s[-4:],t[-4:])) for s,t in zip(joined.sequence,joined.deposited_segment)]
    joined.to_csv(HERE/'analysis_rows.csv.gz',index=False)
    rng=np.random.default_rng(33331)
    assays=dict(holdup_rank=('composite_pKd','rank'),detection=('composite_pKd','detection'),fp_rank=('fp_kd_uM','rank'))
    records=[]; cache={}
    for (domain,k),group in joined.groupby(['domain','positions']):
        for name,(label,event) in assays.items():
            q=group[group[label].notna()] if event=='detection' else group[group[label].gt(0)]
            y=q[label].to_numpy()
            if event=='detection':y=(y>0).astype(int)
            if label=='fp_kd_uM':y=6-np.log10(y)
            for predictors in [MODEL+BASE[:2],BASE[2:]]:
                ok=q[predictors].notna().all(axis=1).to_numpy()
                yy=y[ok];xx=q.loc[ok,predictors].to_numpy(); acc=q.loc[ok,'accession'].to_numpy()
                point=coefficients(yy,xx,event)
                unique, inverse=np.unique(acc,return_inverse=True)
                cis=np.full((300,len(predictors)),np.nan)
                if len(yy)>=3 and len(unique)>=2 and len(np.unique(yy))>=2:
                    groups=[np.flatnonzero(inverse==i) for i in range(len(unique))]
                    for iteration in range(len(cis)):
                        idx=np.concatenate([groups[i] for i in rng.integers(len(unique),size=len(unique))])
                        cis[iteration]=coefficients(yy[idx],xx[idx],event)
                for j,metric in enumerate(predictors):
                    col=cis[:,j];col=col[np.isfinite(col)]
                    low,high=np.quantile(col,[.025,.975]) if len(col)>=200 else (np.nan,np.nan)
                    sufficient=len(yy)>=8 and (event!='detection' or min(np.sum(yy==0),np.sum(yy==1))>=5)
                    records.append(dict(positions=k,domain=domain,gene=group.gene.iloc[0],endpoint=name,
                        predictor=metric,n=len(yy),ligand_accessions=len(unique),unique_scored_motifs=q.loc[ok,'represented'].nunique(),
                        n_quantifiable=int(yy.sum()) if event=='detection' else len(yy),
                        sufficient=bool(sufficient),metric='AUROC' if event=='detection' else 'Spearman',
                        estimate=point[j],ligand_boot_low=low,ligand_boot_high=high))
    stats=pd.DataFrame(records)
    stats.to_csv(HERE/'per_domain_metrics.csv',index=False)
    macro=[]
    for (k,name,m),g in stats[stats.sufficient & stats.estimate.notna()].groupby(['positions','endpoint','predictor']):
        genes=g.groupby('gene').estimate.mean(); x=genes.to_numpy()
        b=np.mean(rng.choice(x,size=(3000,len(x)),replace=True),axis=1)
        macro.append(dict(positions=k,endpoint=name,predictor=m,domains=len(g),receptor_genes=len(x),
            assayed_rows=g.n.sum(),equal_domain=g.estimate.mean(),equal_gene=x.mean(),
            receptor_gene_boot_low=np.quantile(b,.025) if len(x)>=3 else np.nan,
            receptor_gene_boot_high=np.quantile(b,.975) if len(x)>=3 else np.nan))
    pd.DataFrame(macro).to_csv(HERE/'macro_metrics.csv',index=False)
    # Shared diffuse ligand propensity is controlled by ranking targets for a fixed ligand.
    # Only domains in the complete 413-ligand submatrix are comparable for scale percentiles.
    cross=[]
    block=joined[joined.positions.eq(4)&joined.domain.isin(summary.loc[summary.tested.eq(a.motif.nunique()),'domain'])].copy()
    for score in MODEL:
        block[score+'_pct']=block.groupby('domain')[score].rank(pct=True)
    for motif,q in block.groupby('motif'):
        for endpoint,event in [('holdup_rank','rank'),('detection','detection')]:
            z=q[q.composite_pKd.gt(0)] if event=='rank' else q
            y=z.composite_pKd.to_numpy()
            if event=='detection': y=(y>0).astype(int)
            if len(y)<3 or len(np.unique(y))<2:continue
            cols=MODEL+[x+'_pct' for x in MODEL]
            vals=coefficients(y,z[cols].to_numpy(),event)
            for predictor,value in zip(cols,vals):
                cross.append(dict(motif=motif,accession=z.accession.iloc[0],endpoint=endpoint,domains=len(y),predictor=predictor,estimate=value))
    if cross:
        cc=pd.DataFrame(cross);cc.to_csv(HERE/'within_ligand.csv.gz',index=False); out=[]
        for (name,model),g in cc.groupby(['endpoint','predictor']):
            u=g.groupby('accession').estimate.mean().dropna();b=np.mean(rng.choice(u.to_numpy(),size=(1000,len(u)),replace=True),axis=1)
            out.append(dict(endpoint=name,predictor=model,ligands=g.motif.nunique(),accessions=len(u),mean_domains=g.domains.mean(),
                mean_across_accessions=u.mean(),ligand_boot_low=np.quantile(b,.025),ligand_boot_high=np.quantile(b,.975)))
        pd.DataFrame(out).to_csv(HERE/'within_ligand_summary.csv',index=False)


if __name__=='__main__':evaluate()
