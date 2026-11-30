"""T02 and T03. Score only previously measured D-PMI substitutions."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parents[1] / "msdd_work/new_runs"
PILOT = Path(os.getenv("MSDD_PILOT_DIR", str(DEFAULT))).resolve()
sys.path.insert(0, str(PILOT / "frozen_mpnn"))
import score_frozen as orig
from protein_mpnn_utils import ProteinMPNN, cat_neighbors_nodes, gather_nodes

MODEL_SHA = orig.EXPECTED_SHA["v_48_020.pt"]
SEEDS = np.arange(4401,4405)
SHUFFLES = np.arange(66401,66413)
DISTANCES = [0.,25.,100.,1000.]


def shuffled(sequence, ids, seed):
    # Residue labels shuffle over resolved receptor positions. Common random keys
    # give consistent permutation draws across crystal copies with matching IDs.
    keys = np.random.default_rng(seed).random(110)
    indices = np.argsort(keys[ids], kind="stable")
    alt = "".join(sequence[i] for i in indices)
    assert sorted(alt)==sorted(sequence) and alt!=sequence
    return alt


def precompute(model, xyz, residue_ids, chains):
    # Exactly the official unmodified encoder, cached for a fixed geometry.
    x = torch.tensor(xyz, dtype=torch.float32)[None]
    n = x.shape[1]
    mask = torch.ones(1,n)
    E,idx = model.features(x,mask,torch.tensor(residue_ids)[None],torch.tensor(chains)[None])
    h = torch.zeros(1,n,128)
    edges = model.W_e(E)
    attend = mask[:,:,None] * gather_nodes(mask[:,:,None],idx).squeeze(-1)
    for layer in model.encoder_layers:
        h,edges = layer(h,edges,idx,mask,attend)
    flat = cat_neighbors_nodes(torch.zeros_like(h),edges,idx)
    encoded = cat_neighbors_nodes(h,flat,idx)
    return h,edges,idx,encoded


def decode(model, encoded, seqs, n_target, seed, batch):
    # Equivalent to ProteinMPNN.forward(use_input_decoding_order=True) with all
    # coordinate masks = 1. Compared directly to official forward at every geometry.
    h,edges,idx,structure=encoded
    n=h.shape[1]
    order=orig.design_orders(seed,n_target,n-n_target)
    ranks=np.argsort(order)
    earlier=torch.tensor(ranks)[idx] < torch.tensor(ranks)[None,:,None]
    future_structure=(~earlier)[...,None]*structure
    results=[]
    for seq_batch in torch.tensor([list(map(orig.ALPHABET.index,s)) for s in seqs]).split(batch):
        b=seq_batch.shape[0]
        indices=idx.expand(b,-1,-1)
        hv=h.expand(b,-1,-1)
        he=edges.expand(b,-1,-1,-1)
        es=cat_neighbors_nodes(model.W_s(seq_batch),he,indices)
        for layer in model.decoder_layers:
            esv=cat_neighbors_nodes(hv,es,indices)
            hv=layer(hv,earlier[...,None]*esv+future_structure,torch.ones(b,n))
        logp=F.log_softmax(model.W_out(hv),dim=-1)
        results.extend((-logp.gather(-1,seq_batch[:,:,None]).squeeze(-1)[:,n_target:].sum(dim=1)).tolist())
    return np.array(results)


def collapse(raw):
    small=raw.loc[raw.variant!="parent"].copy()
    keys=["scaffold","pair","seed","variant"]
    alone=small.loc[small.condition=="alone",keys+["delta_nll"]].rename(columns={"delta_nll":"alone_delta"})
    small=small.merge(alone,on=keys,validate="many_to_one")
    small["residual"]=small.delta_nll-small.alone_delta
    mean=small.groupby(["scaffold","variant","condition"],as_index=False)[["delta_nll","residual"]].mean()
    labels=pd.read_csv(PILOT / "affinity/single_alanine_sites.csv").query("cutoff_A==5")[["scaffold","variant","log10_fold_Kd"]]
    mean=mean.merge(labels,on=["scaffold","variant"],validate="many_to_one")
    reference=mean.loc[mean.condition=="near",["scaffold","variant","residual"]].rename(columns={"residual":"near_residual"})
    mean=mean.merge(reference,on=["scaffold","variant"],validate="many_to_one")
    mean.to_csv(ROOT / "variant_controls.csv",index=False)
    outcomes=[]
    for (scaffold, cond),group in mean.groupby(["scaffold","condition"]):
        if cond=="alone":
            continue
        y=group.log10_fold_Kd.to_numpy()
        residual=group.residual.to_numpy()
        rho,p=orig.exact_corr(residual,y)
        outcomes.append((scaffold,cond,len(y),rho,p,spearmanr(residual,group.near_residual).statistic,
            np.abs(residual).mean(),np.max(np.abs(residual)),
            np.abs(residual-group.near_residual).mean()))
    stats=pd.DataFrame(outcomes,columns=["scaffold","condition","n_sites","rho_assay","exact_2sided_p",
        "rho_to_near","mean_abs_residual_nats","max_abs_residual_nats","mean_abs_diff_from_near_nats"])
    stats.to_csv(ROOT / "condition_metrics.csv",index=False)
    group=stats[stats.condition.str.startswith("shuffle_")]
    summary=[]
    for scaffold,sub in group.groupby("scaffold"):
        native=stats.loc[(stats.scaffold==scaffold)&(stats.condition=="near")].iloc[0]
        summary.append((scaffold,len(sub),native.rho_assay,sub.rho_assay.min(),sub.rho_assay.median(),sub.rho_assay.max(),
                        int((sub.rho_assay>=native.rho_assay-1e-10).sum()),sub.rho_to_near.median()))
    sumdf=pd.DataFrame(summary,columns=["scaffold","n_shuffles","true_seq_rho",
        "shuffled_min_rho","shuffled_median_rho","shuffled_max_rho","n_shuffled_ge_true",
        "median_shuffled_to_near_rho"])
    sumdf.to_csv(ROOT / "shuffle_summary.csv",index=False)
    sensitivity=[]
    for key in ["seed","pair"]:
        sub=small.groupby(["scaffold","condition","variant",key],as_index=False).residual.mean().merge(labels,on=["scaffold","variant"])
        for (s,c,u),g in sub.loc[sub.condition!="alone"].groupby(["scaffold","condition",key]):
            sensitivity.append((s,c,key,u,spearmanr(g.residual,g.log10_fold_Kd).statistic))
    pd.DataFrame(sensitivity,columns=["scaffold","condition","group_type","group","rho"]).to_csv(ROOT / "order_copy_sensitivity.csv",index=False)
    print(stats.loc[~stats.condition.str.startswith("shuffle_")].to_string(index=False));print(sumdf.to_string(index=False))


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("--summary-only",action="store_true")
    args=parser.parse_args()
    if args.summary_only:
        return collapse(pd.read_csv(ROOT / "raw_controls.csv"))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    orig.INPUT=PILOT / "affinity"
    orig.check(PILOT / "frozen_mpnn/vendor/protein_mpnn_utils.py")
    ckpt=PILOT / "frozen_mpnn/vendor/v_48_020.pt"
    orig.check(ckpt)
    state=torch.load(ckpt,map_location="cpu",weights_only=True)
    model=ProteinMPNN(21,128,128,128,k_neighbors=state["num_edges"],augment_eps=0.)
    model.load_state_dict(state["model_state_dict"],strict=True)
    model.eval()
    measured=pd.read_csv(orig.INPUT / "measured.csv")
    measured=measured[measured.variant.str.fullmatch(r"parent|[A-Z]\d+A")]
    rows=[]; graphs=[]; checks=[]
    t0=time.monotonic()
    for sc,panel in measured.groupby("scaffold"):
        path=orig.INPUT/(orig.PDBS[sc]+".pdb")
        for pair in ["AB","CD"]:
            tseq,ti,tx=orig.read_backbone(path,pair[0],orig.NAMES)
            lseq,li,lx=orig.read_backbone(path,pair[1],orig.D_NAMES)
            ligseqs=["".join(s[j-1] for j in li) for s in panel.sequence]
            variants=panel.variant.to_list()
            parent=variants.index("parent")
            assert ligseqs[parent]==lseq and len(set(ligseqs))==len(ligseqs)
            axis=tx[:,1].mean(axis=0)-lx[:,1].mean(axis=0)
            axis=axis / np.linalg.norm(axis)
            for shift in [None]+DISTANCES:
                if shift is None:
                    cond="alone"; seqs=[""]; ids=li; chains=np.ones(len(li),int)
                    coords=lx.copy(); n_target=0; arrdist=None
                else:
                    cond="near" if shift==0 else f"dist_{int(shift)}"
                    seqs=[tseq]; ids=np.r_[ti,li+200]; chains=np.repeat([1,2],[len(ti),len(li)])
                    receptor_xyz=tx+shift*axis
                    coords=np.concatenate([receptor_xyz,lx])
                    arrdist=cdist(lx[:,1],receptor_xyz[:,1]); n_target=len(ti)
                coords[...,0]*=-1
                encoded=precompute(model,coords,ids,chains)
                edge=encoded[2][0,n_target:].numpy()
                cross=(edge<n_target)
                graphs.append((sc,pair,cond,len(li),edge.shape[1],int(cross.sum()),
                    float(cross.mean()),float(arrdist.min()) if arrdist is not None else np.nan))
                choices=[(cond,seqs[0])]
                if cond=="near":
                    choices+= [(f"shuffle_{s}",shuffled(tseq,ti,s)) for s in SHUFFLES]
                strings=[ts+ls for _,ts in choices for ls in ligseqs]
                if shift is not None:
                    assert np.allclose(cdist(coords[:n_target,1],coords[:n_target,1]),cdist(tx[:,1],tx[:,1]),atol=.0002)
                for seed in SEEDS:
                    nll=decode(model,encoded,strings,n_target,int(seed),8)
                    if seed==SEEDS[0]:
                        ref=orig.modelscores(model,coords,ids,chains,n_target,strings[:2],int(seed),2)
                        error=np.max(abs(ref-nll[:2]))
                        assert error < 0.0004, (sc,pair,shift,error)
                        checks.append((sc,pair,cond,float(error)))
                    for nc,(dname,sseq) in enumerate(choices):
                        offset=nc*len(variants)
                        for j,v in enumerate(variants):
                            rows.append((sc,pair,int(seed),dname,v,float(nll[offset+j]),
                                float(nll[offset+j]-nll[offset+parent])))
                print(sc,pair,cond,"elapsed",round(time.monotonic()-t0,2),flush=True)
            raw=pd.DataFrame(rows,columns=["scaffold","pair","seed","condition","variant","nll","delta_nll"])
            raw.to_csv(ROOT / "raw_controls.csv",index=False)
    assert len(raw)==(9+6)*2*len(SEEDS)*(len(SHUFFLES)+5)
    pd.DataFrame(graphs,columns=["scaffold","pair","condition","ligand_positions","neighbors_per_ligand_residue",
        "ligand_to_receptor_edges","fraction_lig_edges_target","min_ca_distance_A"]).to_csv(ROOT / "graph.csv",index=False)
    pd.DataFrame(checks,columns=["scaffold","pair","condition","max_reference_nll_error"]).to_csv(ROOT / "forward_check.csv",index=False)
    collapse(raw)
    (ROOT / "environment.json").write_text(json.dumps({"torch":torch.__version__,"num_threads":2,"wall_seconds":time.monotonic()-t0,
         "model_sha256":MODEL_SHA,"seeds":SEEDS.tolist(),"receptor_shuffles":SHUFFLES.tolist(),"distances_A":DISTANCES},indent=2))


if __name__=="__main__":
    with torch.inference_mode():
        run()
