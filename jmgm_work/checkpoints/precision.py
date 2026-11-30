"""Repeat each weight's largest float32 replay discrepancy at higher precision."""
import argparse
from pathlib import Path
import sys
import types
import numpy as np
import pandas as pd
import torch
from run import HERE,checked_model

def high_precision(base):
    sys.path.insert(0,str(base.resolve()/'novelty_work/ordering'))
    from score import STRUCTURES,allowed_on_ligand,apply_graph_mask,cross_gate,mask_alone,original,read
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float64)
    systems=pd.read_csv(STRUCTURES/'systems.csv')
    # The released upstream hardcodes float32 for one-hot masks, which clashes
    # with double tensors in its position embedding and einsum. Change only
    # those numerical casts in an in-memory copy of the pinned source.
    upstream=original.sf.HERE/'vendor/protein_mpnn_utils.py'
    original.sf.check(upstream)
    high=types.ModuleType('protein_mpnn_utils_reference_float64')
    source=upstream.read_text().replace('.float()', '.to(dtype=torch.float64)')
    exec(compile(source,str(upstream), 'exec'), high.__dict__)
    raw=pd.read_csv(HERE/'all_scores.csv')
    rows=[]
    for name,data in raw.groupby('checkpoint'):
        residual=abs(data.blocked-data.replay)
        row=data.loc[residual.idxmax()]
        archive=next(systems[systems.rec_uniprot==row.receptor].itertuples(index=False))
        checkpoint=checked_model(name,original.sf)
        model=high.ProteinMPNN(21,128,128,128,k_neighbors=48,augment_eps=0.).double().eval()
        model.load_state_dict(checkpoint.state_dict())
        rt,ri,rx,lt,li,lx=read(archive)
        nr,nl=len(rt),len(lt)
        xy=np.concatenate([rx,lx]).astype('float64')
        split=np.repeat([1,2],[nr,nl])
        with apply_graph_mask(model,cross_gate(nr)) as state:
            g,_=original.score_orders(model,xy,np.r_[ri,li+1000],split,rt,lt,False)
        true_graph=allowed_on_ligand(state["ids"],nr,nl)
        nretain=true_graph.sum(axis=1)
        xyz=torch.tensor(lx[:,1],dtype=torch.float64)[None]
        _,idx=model.features._dist(xyz,torch.ones(1,nl))
        idx=idx[0].numpy()
        local=np.zeros((nl,nl),bool)
        for i,n in enumerate(nretain):local[i,idx[i,:n]]=True
        assert np.array_equal(local,true_graph)
        assert idx.size-nretain.sum()==row.edges_removed
        with apply_graph_mask(model,mask_alone(local)):
            replay,_=original.score_orders(model,lx.astype('float64'),li,np.ones(nl,int),'',lt,False)
        assert np.max(abs(g-replay)) < 1e-10
        for m,seed in enumerate(original.SEEDS):
            f32=data.query('receptor==@row.receptor and seed==@seed').iloc[0]
            rows.append(dict(checkpoint=name,receptor=row.receptor,pdb=row.pdb,seed=seed,float32_error=abs(f32.blocked-f32.replay),float64_error=abs(float(g[m])-float(replay[m])),float64_blocked=float(g[m]),float64_replay=float(replay[m])))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'precision_worst_cases.csv',index=False)
    print(out.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True)
    high_precision(p.parse_args().base)
