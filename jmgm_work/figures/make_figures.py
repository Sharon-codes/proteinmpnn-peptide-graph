"""Regenerate submission artwork from the deposited scoring and assay tables.

Run from any directory:
    python make_figures.py --data-root /path/to/peptide_scoring --out /path/to/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

TEAL = "#007F79"
RUST = "#A94724"
BLUE = "#355D7C"
INK = "#172D39"
MUTED = "#485B67"
GRID = "#DBE3E5"
LIGHT = "#EDF4F2"
PAPER = "#FFFFFF"

def configure():
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": .65,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": True,
        "axes.axisbelow": True,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "svg.fonttype": "none",
    })

def mm(value):
    return value / 25.4

def panel(ax, label, title):
    ax.set_title(f"{label}   {title}", loc="left", pad=8)

def save(fig, name, out):
    fig.savefig(out / f"{name.lower()}.pdf", format="pdf", metadata={"Title":name,"Creator":"Matplotlib"})
    fig.savefig(out / f"{name.lower()}.eps", format="eps")
    plt.close(fig)

def plot_data(frame, name, out):
    frame.to_csv(out / f"{name}_data.csv", index=False)

def fig1(root, out, checks):
    raw = pd.read_csv(root/"novelty_work/ordering/structure_scores.csv")
    summary = pd.read_csv(root/"novelty_work/ordering/structure_effects.csv").query("pose == 'bound'")
    baseline = pd.read_csv(root/"msdd_expanded/structures/per_receptor.csv")
    structures = summary.merge(baseline[["rec_uniprot","remote_minus_isolated"]], 
                               left_on="receptor", right_on="rec_uniprot", validate="one_to_one")
    by_pose=raw.copy()
    by_pose["absolute_replay_error"] = (raw["blocked"]-raw["peptide_only_replay"]).abs()
    n=len(structures)
    within_changes=structures["edge_effect"].abs()>1e-5
    assert n==66 and within_changes.sum()==58
    assert np.array_equal(within_changes, structures.removed_intrapeptide_edges>0)
    long = structures.length.ge(48)
    assert long.sum()==8 and (structures.loc[long,"edge_effect"].abs()>0.01).all()
    assert (structures.loc[long,"remote_minus_isolated"].abs()<1e-7).all()
    assert len(raw)==264 and by_pose.absolute_replay_error.max()<7.2e-7
    checks["figure1"] = {"n_complexes":n, "n_affected":int(within_changes.sum()),
        "n_long_affected":int((long & within_changes).sum()),"n_long":int(long.sum()),
        "n_replay":len(raw), "max_abs_replay_nats_per_residue":float(by_pose.absolute_replay_error.max())}
    plot_data(structures[["receptor","pdb","length","removed_intrapeptide_edges","dropped_fraction","remote_minus_isolated","edge_effect"]],"Fig1_ABC",out)
    plot_data(by_pose[["receptor","pdb","length","seed","pose","blocked","peptide_only_replay","absolute_replay_error"]],"Fig1_D",out)
    fig, axes = plt.subplots(2,2,figsize=(mm(180),mm(125)))
    fig.subplots_adjust(left=.114,right=.980,bottom=.113,top=.935,hspace=.66,wspace=.34)
    for ax,key,lab,title in [(axes[0,0],"remote_minus_isolated","A","Distant receptor"),(axes[0,1],"edge_effect","B","Bound, interchain messages blocked")]:
        panel(ax,lab,title)
        ax.axvspan(48,65,color=LIGHT,lw=0)
        ax.axvline(48,color="#728781",lw=.7,ls=(0,(3,3)))
        ax.grid(axis="y",color=GRID,lw=.55)
        for mask,col,mark in [(~long,BLUE,"o"),(long,RUST,"D")]:
            ax.scatter(structures.loc[mask,"length"],structures.loc[mask,key].abs(),s=20,
                       facecolors=col,marker=mark,edgecolors=PAPER,linewidths=.33,zorder=4)
        ax.set(xlim=(4,65),ylim=(-.014,.46),xticks=[8,16,24,32,40,48,56,64],
               yticks=[0,.1,.2,.3,.4],xlabel="Resolved ligand residues")
    axes[0,0].set_ylabel("|Change from isolated|\n(nats / residue)")
    axes[0,1].text(.99,.91,"8 long ligands",ha="right",transform=axes[0,1].transAxes,fontsize=8.5,color=RUST)
    ax=axes[1,0]
    panel(ax,"C","Internal connections displaced")
    ax.axhline(0,color=MUTED,lw=.7)
    ax.grid(axis="y",color=GRID,lw=.55)
    for mask,col,mark in [(~long,BLUE,"o"),(long,RUST,"D")]:
        ax.scatter(100*structures.loc[mask,"dropped_fraction"],structures.loc[mask,"edge_effect"],
                   s=20,facecolors=col,marker=mark,edgecolors=PAPER,linewidths=.33,zorder=4)
    ax.set(xlabel="Isolated peptide edges displaced (%)",ylabel="Bound blocked − isolated\n(nats / residue)")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax=axes[1,1]
    panel(ax,"D","Peptide-only replay error")
    # Count identical absolute residuals exactly before evaluating the empirical CDF.
    for pose, label, color, ls in [("bound","Bound",TEAL,"-"),("near_4A","+4 Å outward",BLUE,"--")]:
        errs=by_pose.loc[by_pose.pose.eq(pose),"absolute_replay_error"].to_numpy()
        threshold=np.unique(np.r_[0.,errs,8e-7])
        share=100*np.searchsorted(np.sort(errs),threshold,side="right")/len(errs)
        ax.step(threshold*1e6,share,where="post",color=color,lw=1.6,ls=ls,label=label)
    ax.set(xlim=(0,.8),ylim=(0,106),xticks=[0,.2,.4,.6,.8],yticks=[0,25,50,75,100],
        xlabel="Absolute error (millionths of a nat / residue)",ylabel="Runs within error (%)")
    ax.grid(axis="y",color=GRID,lw=.55)
    ax.legend(loc="lower right",handlelength=2.1)
    save(fig,"Fig1",out)

LABEL_TARGET={'BCLXL':'BCL-xL','MCL1':'MCL-1','BFL1':'BFL-1'}
def pairlabel(a,b):
    return f"{LABEL_TARGET[a]} / {LABEL_TARGET[b]}" if a in LABEL_TARGET else 'Equal-pair mean'

def fig3(root,out,checks):
    path=root/'novelty_work/topchoices'
    br=pd.read_csv(path/'bridge_results.csv').query("split=='remaining_1146'")
    dif=pd.read_csv(path/'bridge_differences.csv').query("split=='remaining_1146'")
    coverage=pd.read_csv(path/'bridge_coverage.csv').query("split=='remaining_1146'")
    endpoints=[('differential_correct_on_reversals','Selectivity direction'),
               ('both_orders_correct_on_reversals','Both winners'),
               ('false_reversal_on_concordant','False reversal')]
    groups=[('full_minus_isolated','Bound − isolated',BLUE,'o'),
            ('full_minus_gated','Bound − blocked',TEAL,'D'),
            ('gated_minus_isolated','Blocked − isolated',RUST,'^')]
    # The aggregate is the equally weighted mean of the three domain-pair estimates.
    aggregate=br.loc[~br.target1.isin(LABEL_TARGET)]
    assert aggregate.target1.nunique()==1
    assert coverage.total_peptides.eq(1146).all() and len(coverage)==3
    for metric,_ in endpoints:
        for score,*_ in groups:
            pooled=aggregate.loc[aggregate.endpoint.eq(metric)&aggregate.score.eq(score),'estimate'].item()
            strata=br.loc[br.target1.isin(LABEL_TARGET)&br.endpoint.eq(metric)&br.score.eq(score),'estimate']
            assert len(strata)==3 and np.isclose(strata.mean(),pooled,atol=1e-9)
    r=aggregate.loc[(aggregate.score=='full_minus_isolated') & 
                    (aggregate.endpoint=='both_orders_correct_on_reversals')].iloc[0]
    assert 0.240<r.estimate<0.242
    d=dif.loc[(dif.score1=='full_minus_gated') & (dif.score2=='full_minus_isolated') &
              (dif.endpoint=='both_orders_correct_on_reversals')].copy()
    assert len(d)==4
    d['pair']=[pairlabel(a,b) for a,b in zip(d.target1,d.target2)]
    # Keep the same ordering as the source receptor triples, with the mean last.
    d['sort']=np.where(d.target1.isin(LABEL_TARGET),0,1)
    d=d.sort_values(['sort','target1','target2'],kind='stable').reset_index(drop=True)
    delta=d.loc[d['sort'].eq(1)].iloc[0]
    assert np.isclose(delta.difference, .0091, atol=1e-4)
    checks['figure3']={'disjoint_sequence_count':1146,'measured_receptor_pairs':3,
            'strict_base':float(r.estimate),'strict_change_pct_points':100*float(delta.difference)}
    plot_data(aggregate.loc[aggregate.score.isin([s[0] for s in groups]) & 
                               aggregate.endpoint.isin([e[0] for e in endpoints])],"Fig3_A",out)
    plot_data(d.drop(columns='sort').merge(coverage[['target1','target2','reversal_pairs','complete_peptides']],on=['target1','target2'],how='left'),"Fig3_B",out)
    fig,axes=plt.subplots(2,1,figsize=(mm(172),mm(109)),gridspec_kw={'height_ratios':[1,1.13]})
    fig.subplots_adjust(left=.217,right=.963,bottom=.120,top=.932,hspace=.79)
    ax=axes[0]
    panel(ax,'A','Decisions on the sequence-disjoint BIM panel')
    ys=np.arange(len(endpoints))[::-1]
    for j,(score,label,color,marker) in enumerate(groups):
        vals=aggregate.loc[aggregate.score.eq(score)].set_index('endpoint').loc[[m for m,_ in endpoints]]
        val=100*vals.estimate.to_numpy()
        ax.errorbar(val,ys+(1-j)*.18,xerr=np.vstack([val-100*vals.lo95.to_numpy(),100*vals.hi95.to_numpy()-val]),
                    fmt=marker,markersize=4.7,color=color,linewidth=1,capsize=2,label=label)
    ax.set(yticks=ys,yticklabels=[a[1] for a in endpoints],xlim=(0,85),ylim=(-.45,2.45),xlabel='Fraction of eligible pairs (%)')
    ax.grid(axis='x',color=GRID,lw=.55)
    ax.legend(loc='upper right',bbox_to_anchor=(1.0,-.31),ncol=3,handlelength=1.1,columnspacing=1.1,
              borderaxespad=0)
    ax=axes[1]
    panel(ax,'B','Effect of removing the internal-graph contribution')
    ys=np.arange(len(d))[::-1]
    ax.axvline(0,ls="--",lw=.8,color=MUTED)
    for i,x in d.iterrows():
        point=100*x.difference
        err=np.array([[point-100*x.lo95],[100*x.hi95-point]])
        color=TEAL if x['sort'] else BLUE
        ax.errorbar(point,ys[i],xerr=err,fmt='D' if x['sort'] else 'o',color=color,
                    markersize=5,linewidth=1.1,capsize=2)
    ax.set(yticks=ys,yticklabels=d.pair,xlabel='Change in both-winner recovery (percentage points)')
    ax.set_ylim(-.45,3.45);ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.grid(axis='x',color=GRID,lw=.55)
    save(fig,'Fig3',out)

def fig2(root,out,checks):
    path=root/'novelty_work/ordering'
    sites=pd.read_csv(path/'mdmx_by_site.csv')
    series=pd.read_csv(path/'vegf_compounds.csv').sort_values('kd_nM').copy()
    bh=pd.read_csv(path/'confirmation_summary.csv').query("split=='held_out' and panel.str.startswith('B_')", engine='python')
    assert sites.site.nunique()==9 and int(sites.groupby('site').n.first().sum())==128
    site_summary=sites.groupby('predictor').rho.mean()
    assert round(site_summary['near_minus_alone'],3)==.212 and round(site_summary['full_minus_blocked'],3)==.209
    keys=['bound','blocked_minus_isolated','bound_minus_isolated','bound_minus_blocked']
    for col in keys:series[col+'_rank']=rankdata(series[col]).astype(int)
    assert series.kd_nM.is_unique and list(series.compound)[0]==978336
    assert np.array_equal(series.bound_minus_isolated_rank,series.bound_minus_blocked_rank)
    pair_correct=lambda arr: sum(arr[i]<arr[j] for i in range(len(arr)) for j in range(i+1,len(arr)))
    pairs=[int(pair_correct(series[col+'_rank'].to_numpy())) for col in keys]
    assert pairs==[8,2,4,4]
    assert bh.n.eq(1146).all()
    # The within-library comparator is checked in the independent verification script.
    checks['figure2']={'mdmx_finite_rows':128,'mdmx_mean_rho_BI':float(site_summary['near_minus_alone']),
        'mdmx_mean_rho_BG':float(site_summary['full_minus_blocked']),'vegf_correct_pairs_B_GI_BI_BG':pairs,
        'BIM_sequences':int(bh.n.min())}
    plot_data(sites,'Fig2_A',out)
    plot_data(series[['compound','kd_nM']+[k+'_rank' for k in keys]],'Fig2_B',out)
    plot_data(bh[['panel','n','blocked_minus_alone','blocked_minus_alone_lo','blocked_minus_alone_hi','within_library_weighted_rho']],'Fig2_C',out)
    fig=plt.figure(figsize=(mm(180),mm(128)))
    grid=fig.add_gridspec(2,2,width_ratios=[1.14,1],height_ratios=[1.15,.95],left=.104,right=.98,bottom=.10,top=.935,wspace=.45,hspace=.81)
    ax=fig.add_subplot(grid[0,0])
    panel(ax,'A','MDMX substitution scan')
    ax.axhline(0,color=MUTED,lw=.65)
    ax.grid(axis='y',color=GRID,lw=.55)
    ordered=sorted(sites.site.unique())
    for off,(k,lab,color,marker) in zip([-.14,.14],[('near_minus_alone','B − I',BLUE,'o'),('full_minus_blocked','B − G',TEAL,'D')]):
        vals=sites.loc[sites.predictor.eq(k)].set_index('site').loc[ordered,'rho']
        ax.scatter(np.arange(9)+off,vals,c=color,marker=marker,s=23,label=lab,zorder=4, edgecolors=PAPER,linewidths=.32)
        ax.scatter([9.7+off],[vals.mean()],c=color,marker=marker,s=34,zorder=4,edgecolors=PAPER,linewidths=.32)
    ax.axvline(8.85,color=GRID,lw=.8)
    ax.set(xlim=(-.55,10.3),ylim=(-.19,.6),xticks=[*range(9),9.7],xticklabels=[*map(str,ordered),'Mean'],
           yticks=[-.1,0,.2,.4,.6],xlabel='Ligand position',ylabel='Within-position Spearman ρ')
    ax.legend(loc='lower right',ncol=2,handlelength=.8,columnspacing=1)
    ax=fig.add_subplot(grid[0,1])
    panel(ax,'B','VEGF-A affinity ranks')
    m=series[[k+'_rank' for k in keys]].to_numpy()
    from matplotlib.patches import Rectangle
    colors=['#186660','#64A69B','#AAD0C4','#DBEAE2','#F1F4F0']
    ax.set_xlim(-.5,len(keys)-.5);ax.set_ylim(len(series)-.5,-.5)
    for row in range(len(m)):
        for col in range(len(keys)):
            ax.add_patch(Rectangle((col-.5,row-.5),1.,1.,fc=colors[m[row,col]-1],ec=PAPER,lw=1.1))
    for row in range(len(m)):
        for col in range(len(keys)):
            ax.text(col,row,str(m[row,col]),ha='center',va='center',fontsize=10,
                    color='white' if m[row,col]==1 else INK,fontweight='bold')
    for x in np.arange(.5,len(keys)-.5):ax.axvline(x,color=PAPER,lw=1.3)
    for y in np.arange(.5,len(series)-.5):ax.axhline(y,color=PAPER,lw=1.3)
    ax.set(xticks=range(4),xticklabels=['B','G − I','B − I','B − G'],
           yticks=range(5),yticklabels=[f'{n:.2f}'+(' *' if i==0 else '') for i,n in enumerate(series.kd_nM/1000)],
           ylabel='Measured Kᴅ (μM)',xlabel='Scoring term')
    ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    ax=fig.add_subplot(grid[1,:]);panel(ax,'C','BIM association from displaced peptide edges')
    ordered_targets=['B_BCLXL','B_BFL1','B_MCL1']
    b=bh.set_index('panel').loc[ordered_targets]
    xs=np.arange(3)
    a=b.blocked_minus_alone.to_numpy()
    ax.axhline(0,lw=.7,color=MUTED)
    ax.grid(axis='y',color=GRID,lw=.55)
    ax.errorbar(xs-.08,a,yerr=np.vstack([a-b.blocked_minus_alone_lo.to_numpy(),b.blocked_minus_alone_hi.to_numpy()-a]),fmt='o',
                markersize=5.8,color=RUST,capsize=2.4,lw=1.2,label='All three source libraries')
    ax.scatter(xs+.08,b.within_library_weighted_rho,marker='s',s=31,color=BLUE,label='Within source library',zorder=4)
    ax.set(xticks=xs,xticklabels=['BCL-xL','BFL-1','MCL-1'],ylim=(-.5,.28),xlim=(-.4,2.4),
           yticks=[-.4,-.2,0,.2],ylabel='Spearman ρ for G − I')
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.50,-.36),handlelength=1.1,columnspacing=1.5)
    save(fig,'Fig2',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path.cwd())
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    configure()
    checks={}
    for render in (fig1,fig2,fig3):
        render(args.data_root,args.out,checks)
    (args.out/'figure_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
