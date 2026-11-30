"""Summarize per-receptor NLL, excluding decoder orders from sample size."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
BINS=("6–12","13–24","25–47","48–65")


def median_ci(x):
    x=np.asarray(x)
    if len(x)<2:return np.nan,np.nan
    rng=np.random.default_rng(8701)
    return np.quantile(np.median(rng.choice(x,(10000,len(x)),replace=True),axis=1),[.025,.975])


def main():
    systems=pd.read_csv(HERE/"systems.csv")
    raw=[]
    for p in systems.itertuples():
        rowfile=HERE/"score_rows"/("_".join([p.pdb,p.rec,p.pep,p.rec_uniprot])+".csv")
        raw.append(pd.read_csv(rowfile))
    raw=pd.concat(raw,ignore_index=True)
    assert len(raw)==len(systems)*2*5 and systems.rec_uniprot.is_unique
    assert not raw.duplicated(["rec_uniprot","seed","configuration"]).any()
    raw.to_csv(HERE/"model_scores.csv",index=False)
    scores=raw.pivot(index=["pdb","rec","pep","rec_uniprot","pep_uniprot","seqres_n","rec_resolved","seed"],
                     columns="configuration",values="nll_per_res").reset_index()
    for kind in ("bound","near_4A","remote","remote_gated"):
        scores[kind+"_minus_isolated"]=scores[kind]-scores.isolated
    ids=["pdb","rec","pep","rec_uniprot","pep_uniprot","seqres_n","rec_resolved"]
    cols=[c for c in scores if c.endswith("_minus_isolated")]
    receptor=scores.groupby(ids,as_index=False)[cols].mean()
    for c in cols:receptor["abs_"+c]=receptor[c].abs()
    receptor["length_bin"]=pd.cut(receptor.seqres_n,[5,12,24,47,65],labels=BINS)
    geometry=raw.drop_duplicates(["rec_uniprot","configuration"]).set_index(["rec_uniprot","configuration"])
    for kind in ("bound","near_4A","remote"):
        gg=geometry.xs(kind,level="configuration")
        for name in ("min_ca_A","n_residue_pairs5","mean_cross_neighbors"):
            receptor[kind+"_"+name]=receptor.rec_uniprot.map(gg[name])
    receptor["near_distance_stratum"]=pd.cut(receptor.near_4A_min_ca_A,[0,4,6,8,float('inf')],
                                              labels=["<4","4–6","6–8","≥8"],right=False)
    receptor.to_csv(HERE/"per_receptor.csv",index=False)
    groups=[("overall","all",receptor)]+[("length",str(k),v) for k,v in receptor.groupby("length_bin",observed=True)]+[
        ("near closest CA distance A",str(k),v) for k,v in receptor.groupby("near_distance_stratum",observed=True)]
    rows=[]
    for axis,key,g in groups:
        for kind in ("bound","near_4A","remote","remote_gated"):
            v=g[kind+"_minus_isolated"]
            low,high=median_ci(abs(v))
            rows.append(dict(group_axis=axis,stratum=key,configuration=kind,n_receptors=len(g),
                median_signed_nats_per_res=v.median(),median_absolute_nats_per_res=abs(v).median(),
                abs_median_bootstrap_p025=low,abs_median_bootstrap_p975=high,max_absolute=abs(v).max(),
                signed_positive=int((v>1e-5).sum()),signed_negative=int((v < -1e-5).sum()),
                abs_over_0_01=int((abs(v)>.01).sum()),abs_over_0_1=int((abs(v)>.1).sum())))
    summary=pd.DataFrame(rows)
    summary.to_csv(HERE/"stratified_results.csv",index=False)
    md={"systems":len(receptor),"distinct_pdb":systems.pdb.nunique(),"distinct_ligand_uniprot":systems.pep_uniprot.nunique(),
        "distinct_ligand_sequence":systems.seqres.nunique(),"max_abs_gated_across_seeds":float(scores.remote_gated_minus_isolated.abs().max()),
        "max_abs_remote_long_across_seeds":float(scores.loc[scores.seqres_n>=48,'remote_minus_isolated'].abs().max()),
        "min_actual_remote_CA_A":float(receptor.remote_min_ca_A.min()),
        "short":int(sum(receptor.seqres_n<48)),"long":int(sum(receptor.seqres_n>=48))}
    (HERE/"validation.json").write_text(json.dumps(md,indent=2,allow_nan=False)+"\n")
    assert md["max_abs_gated_across_seeds"]<5e-5,md
    assert md["max_abs_remote_long_across_seeds"]<5e-5,md
    fig,ax=plt.subplots(1,2,figsize=(9.4,3.5),layout="constrained")
    for name,color,mark in [("bound","#1a6491","o"),("remote","#c25743","s"),("remote_gated","#317653",".")]:
        ax[0].scatter(receptor.seqres_n,receptor[name+"_minus_isolated"],s=16,c=color,marker=mark,alpha=.72,
                      label={"bound":"Deposited","remote":"1,000 Å","remote_gated":"1,000 Å, gated"}[name])
    ax[0].axvline(48,color="#686868",ls="--",lw=1);ax[0].set_xlabel("Resolved peptide length");ax[0].set_ylabel("NLL change per residue (nats)")
    ax[0].legend(fontsize=8,frameon=False)
    ax[1].scatter(receptor.near_4A_min_ca_A,receptor.near_4A_minus_isolated,s=17,c="#6b539c",alpha=.78)
    ax[1].set_xlabel("Closest interchain Cα distance after 4 Å shift (Å)")
    ax[1].set_ylabel("Near-pose minus isolated NLL (nats/residue)")
    for a in ax:
        a.axhline(0,lw=.65,c="#888");a.spines[["right","top"]].set_visible(False)
    fig.savefig(HERE/"locality_by_peptide_length.png",dpi=180)
    plt.close(fig)
    print(md)
    print(summary[summary.group_axis=="length"].round(4).to_string(index=False))

if __name__=="__main__":main()
