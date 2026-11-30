"""Apply native edge-displacement decomposition to the fixed five-member historical VEGF-A panel."""
import hashlib
import importlib.util
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from assay import HERE, ROOT, cache, original, apply_graph_mask, cross_gate, mask_alone
from counts import graph
from score import allowed_on_ligand

VG=ROOT/"msdd_replication/growth"
spec=importlib.util.spec_from_file_location("archive_vegf_score",VG/"score.py")
vg=importlib.util.module_from_spec(spec)
spec.loader.exec_module(vg)


def summarize(d,cols,scope,copy):
    out=[]
    for c in cols:
        g=d.sort_values("kd_nM")
        y=g.kd_nM.to_numpy();x=g[c].to_numpy()
        rank=spearmanr(x,y).statistic
        null=np.array([spearmanr(x,v).statistic for v in permutations(y)])
        pairs=sum(x[i]<x[j] for i in range(len(x)) for j in range(i+1,len(x)))
        idx=np.flatnonzero(g.compound.to_numpy()==978336)
        out.append(dict(scope=scope,ligand_copy=copy,metric=c,n=len(d),rho=rank,n_pairs_correct=pairs,
                        parent_rank=int(1+(x<x[idx[0]]).sum()) if len(idx) else None,
                        exact_two_sided_p=np.mean(abs(null)>=abs(rank)-1e-12)))
    return out


def main():
    net=original.frozen()
    pdb=VG/"data/7LL9.pdb"
    assert hashlib.sha256(pdb.read_bytes()).hexdigest()==vg.PDB_SHA
    lines=pdb.read_text().splitlines()
    compounds=pd.read_csv(VG/"data/patent_fig33b.csv")
    assert len(compounds)==compounds.compound.nunique()==5
    parent=compounds[compounds.compound==978336].sequence.item()
    archived=pd.read_csv(VG/"patent_scores.csv")
    archived=archived[archived.frame=="mirror"].pivot(index=["ligand_copy","order","compound"],columns="context",values="nll_nats")
    assert len(archived)==160 and np.abs(archived.isolated-archived.far).max()<1e-9
    out=[];audit=[];adjrows=[]
    for ligand,rc in [("C","AB"),("D","AB"),("G","EF"),("H","EF")]:
        seq,lig,li,lx=vg.read(lines,ligand,vg.D)
        assert seq==parent and len(li)==53 and set([14,24,28,32]).issubset(li)
        receptor=[];renum=[];rxyz=[];chains=[]
        for i,c in enumerate(rc,1):
            _,rt,ri,rx=vg.read(lines,c,vg.controls.orig.NAMES)
            receptor.append(rt);renum.append(ri+2000*i);rxyz.append(rx);chains.append(np.full(len(rt),i))
        rt="".join(receptor);nr=len(rt);nl=len(lig)
        xyz=np.concatenate([*rxyz,lx]);xyz[...,0]*=-1
        ids=np.r_[np.concatenate(renum),li+6000]
        chains=np.concatenate([*chains,np.full(nl,3)])
        lx=xyz[nr:].copy()
        observed_graph=graph(net,xyz)
        adj=allowed_on_ligand(observed_graph,nr,nl)
        neighbor=graph(net,lx)
        for i in range(nl):
            q=adj[i].sum()
            assert np.array_equal(np.flatnonzero(adj[i]), np.sort(neighbor[i,:q]))
            adjrows.append(dict(ligand_copy=ligand,residue=li[i],retained=q,removed=48-q))
        peptides=["".join(s[j-1] for j in li) for s in compounds.sequence]
        nplaced=int(nl*48-adj.sum())
        for seed in range(4401,4409):
            with apply_graph_mask(net,mask_alone(adj)):
                enc=cache.precompute(net,lx,li,np.ones(nl,int))
                dec=cache.build_decoder(net,enc,"",nl,seed)
                values=cache.score(net,dec,peptides,5)
            # 5 direct two-chain checks on first and last decode orders of all four copies.
            if seed in [4401,4408]:
                with apply_graph_mask(net,cross_gate(nr)):
                    check=original.sf.modelscores(net,xyz,ids,chains,nr,[rt+p for p in peptides],seed,2)
                bound=original.sf.modelscores(net,xyz,ids,chains,nr,[rt+p for p in peptides],seed,2)
                alone=original.sf.modelscores(net,lx,li,np.full(nl,3),0,peptides,seed,2)
            for k,(cid,score) in enumerate(zip(compounds.compound,values)):
                old=archived.loc[(ligand,seed,cid)]
                if seed in [4401,4408]:
                    for metric,a,b in [("blocked",check[k],score),("bound",bound[k],old.bound),("isolated",alone[k],old.isolated)]:
                        err=abs(a-b);assert err<1e-4
                        audit.append(dict(copy=ligand,order=seed,compound=cid,metric=metric,direct_nll=a,reference_nll=b,error=err))
                out.append(dict(ligand_copy=ligand,vegf_dimer=rc,order=seed,compound=cid,bound=old.bound,isolated=old.isolated,
                                remote=old.far,blocked=score,removed_edges=nplaced))
    g=pd.DataFrame(out).merge(compounds[["compound","kd_nM"]],on="compound",validate="many_to_one")
    g["bound_minus_isolated"]=g.bound-g.isolated
    g["blocked_minus_isolated"]=g.blocked-g.isolated
    g["bound_minus_blocked"]=g.bound-g.blocked
    g.to_csv(HERE/"vegf_scores.csv",index=False)
    pd.DataFrame(audit).to_csv(HERE/"vegf_direct_checks.csv",index=False)
    pd.DataFrame(adjrows).to_csv(HERE/"vegf_neighbor_counts.csv",index=False)
    metrics=["bound","isolated","blocked","bound_minus_isolated","blocked_minus_isolated","bound_minus_blocked"]
    means=g.groupby(["compound","kd_nM"])[metrics].mean().reset_index()
    means.to_csv(HERE/"vegf_compounds.csv",index=False)
    rows=summarize(means,metrics,"all","all")
    rows.extend(summarize(means[means.compound!=978336],metrics,"exclude_crystallized_parent","all"))
    for c,sub in g.groupby("ligand_copy"):
        rows.extend(summarize(sub.groupby(["compound","kd_nM"])[metrics].mean().reset_index(),metrics,"copy",c))
    summary=pd.DataFrame(rows)
    oldrank=pd.read_csv(VG/"patent_rank.csv")
    chk=oldrank[oldrank.frame=="mirror"].merge(summary[summary.scope=="all"],on="metric")
    assert len(chk)==3 and np.allclose(chk.rho,chk.spearman_cost_vs_kd) and np.allclose(chk.exact_two_sided_p,chk.exact_p_two_sided)
    summary.to_csv(HERE/"vegf_summary.csv",index=False)
    print(summary[summary.scope=="all"].to_string(index=False))

if __name__=="__main__":main()
