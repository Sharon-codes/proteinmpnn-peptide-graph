"""Fixed-receptor exact forward-pass cache. Nodes are decoded receptor first."""
import numpy as np
import torch
from torch.nn import functional as F
import score_variants as orig
from protein_mpnn_utils import cat_neighbors_nodes,gather_nodes

@torch.inference_mode()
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


@torch.inference_mode()
def build_decoder(model,encoded,receptor,ligand_length,seed):
    h,edges,idx,structure=encoded
    nr=len(receptor);n=nr+ligand_length
    assert n==h.shape[1]
    rank=torch.as_tensor(np.argsort(orig.design_orders(seed,nr,ligand_length)))
    earlier=(rank[idx]<rank[None,:,None])[...,None]
    future=(~earlier)*structure
    template=torch.tensor([[orig.ALPHABET.index(a) for a in receptor+"A"*ligand_length]])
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
        seq=torch.tensor([[orig.ALPHABET.index(a) for a in receptor+p] for p in seqs])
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
