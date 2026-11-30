"""Score known peptides on fixed coordinates with exact receptor-state caching.

All receptor positions must precede all peptide positions in the decoder ordering.
Call prepare once per template geometry and use build_decoder once per order.
"""
from pathlib import Path
import sys
import torch
import numpy as np
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"msdd_stress/receptor_controls"))
import run_controls as controls
from protein_mpnn_utils import cat_neighbors_nodes

@torch.inference_mode()
def prepare(model,xyz,residue_ids,chains):
    return controls.precompute(model,xyz,residue_ids,chains)

@torch.inference_mode()
def build_decoder(model,encoded,receptor,ligand_length,seed):
    h,edges,idx,structure=encoded
    nr=len(receptor);n=nr+ligand_length
    assert n==h.shape[1]
    rank=torch.as_tensor(np.argsort(controls.orig.design_orders(seed,nr,ligand_length)))
    earlier=(rank[idx]<rank[None,:,None])[...,None]
    future=(~earlier)*structure
    template=torch.tensor([[controls.orig.ALPHABET.index(a) for a in receptor+"A"*ligand_length]])
    es=cat_neighbors_nodes(model.W_s(template),edges,idx)
    fixed_states=[]
    prev=h
    for layer in model.decoder_layers:
        fixed_states.append(prev[:,:nr,:].contiguous())
        msg=earlier*cat_neighbors_nodes(prev,es,idx)+future
        prev=layer(prev,msg,torch.ones(1,n))
    return (fixed_states,h[:,nr:],edges[:,nr:],idx[:,nr:],earlier[:,nr:],future[:,nr:],receptor)

@torch.inference_mode()
def score(model,cache,peptides,batch_size=32):
    fixed,ligand_h,edges,idx,early,future,receptor=cache
    result=[]
    for i in range(0,len(peptides),batch_size):
        seqs=peptides[i:i+batch_size]
        b=len(seqs)
        seq=torch.tensor([[controls.orig.ALPHABET.index(a) for a in receptor+p] for p in seqs])
        ids=idx.expand(b,-1,-1)
        es=cat_neighbors_nodes(model.W_s(seq),edges.expand(b,-1,-1,-1),ids)
        hv=ligand_h.expand(b,-1,-1)
        for layer,rstate in zip(model.decoder_layers,fixed):
            prev=torch.cat([rstate.expand(b,-1,-1),hv],dim=1)
            msg=early*cat_neighbors_nodes(prev,es,ids)+future
            hv=layer(hv,msg,torch.ones(b,hv.shape[1]))
        logp=F.log_softmax(model.W_out(hv),dim=-1)
        cost=-logp.gather(-1,seq[:,len(receptor):,None]).squeeze(-1).sum(-1)
        result.extend(cost.tolist())
    return np.asarray(result)
