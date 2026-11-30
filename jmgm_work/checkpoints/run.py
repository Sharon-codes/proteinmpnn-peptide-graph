"""Re-score the deposited complexes for a single vanilla training-noise checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
NAMES=['v_48_002','v_48_010','v_48_020','v_48_030']

def checked_model(name, sf):
    info=json.loads((HERE/'checksums.json').read_text())
    info=next(i for i in info if i['name']==name+'.pt')
    path=HERE/'weights'/info['name']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
    sf.check(sf.HERE/'vendor/protein_mpnn_utils.py')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['num_edges']==48 and np.isclose(ck['noise_level'],int(name[-3:])/100)
    net=sf.ProteinMPNN(21,128,128,128,k_neighbors=48,augment_eps=0.)
    net.load_state_dict(ck['model_state_dict'])
    return net.eval()

def run(args):
    root=args.base.resolve()
    sys.path.insert(0,str(root/'novelty_work/ordering'))
    from score import STRUCTURES, allowed_on_ligand, apply_graph_mask, cross_gate, mask_alone, original, read
    from counts import graph
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    net=checked_model(args.checkpoint,original.sf)
    systems=pd.read_csv(STRUCTURES/'systems.csv')
    assert len(systems)==66 and systems.rec_uniprot.nunique()==66
    prev=pd.read_csv(root/'novelty_work/ordering/structure_scores.csv').query("pose=='bound'").set_index(['receptor','seed'])
    outputs=[]
    for j,row in enumerate(systems.itertuples(index=False)):
        rt,ri,rx,lt,li,lx=read(row)
        nr,nl=len(rt),len(lt)
        complex_data=(np.concatenate([rx,lx]),np.r_[ri,li+1000],np.repeat([1,2],[nr,nl]),rt,lt,False)
        peptide_data=(lx,li,np.ones(nl,int),'',lt,False)
        full,_=original.score_orders(net,*complex_data)
        isolated,_=original.score_orders(net,*peptide_data)
        with apply_graph_mask(net,cross_gate(nr)) as observed:
            blocked,_=original.score_orders(net,*complex_data)
        adjacency=allowed_on_ligand(observed['ids'],nr,nl)
        count=adjacency.sum(axis=1)
        ligand_index=graph(net,lx)
        local=np.zeros((nl,nl),dtype=bool)
        for r,n_ligand in enumerate(count):
            local[r,ligand_index[r,:n_ligand]]=True
        assert np.array_equal(local,adjacency)
        with apply_graph_mask(net,mask_alone(local)):
            replay,_=original.score_orders(net,*peptide_data)
        assert np.max(abs(blocked-replay))<1.e-5
        for i,seed in enumerate(original.SEEDS):
            hist=prev.loc[(row.rec_uniprot,seed)]
            if args.checkpoint=='v_48_020':
                for new,old in [(full[i],hist.full),(isolated[i],hist.isolated),(blocked[i],hist.blocked),(replay[i],hist.peptide_only_replay)]:
                    assert abs(new-old)<1.e-5,(row.pdb,new,old)
            outputs.append(dict(checkpoint=args.checkpoint,pdb=row.pdb,receptor=row.rec_uniprot,
                  seed=seed,length=nl,edges_removed=int(ligand_index.size-count.sum()),full=float(full[i]),
                  isolated=float(isolated[i]),blocked=float(blocked[i]),replay=float(replay[i]),
                  full_minus_blocked=float(full[i]-blocked[i]),full_minus_isolated=float(full[i]-isolated[i])))
        if (j+1)%10==0:print(args.checkpoint,j+1,flush=True)
    out=HERE/'scores'
    out.mkdir(exist_ok=True)
    f=out/(args.checkpoint+'.csv')
    tmp=f.with_suffix('.inprogress')
    pd.DataFrame(outputs).to_csv(tmp,index=False)
    tmp.replace(f)
    print('OK',args.checkpoint,len(outputs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True,help='peptide_scoring base directory from the companion data archive')
    p.add_argument('--checkpoint',choices=NAMES,required=True)
    run(p.parse_args())
