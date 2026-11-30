"""Test a noninteracting partner at the fixed-neighbor threshold using an encoder/decoder message gate."""
import contextlib
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
PILOT=HERE.parents[1]/"msdd_work"/"new_runs"
sys.path.insert(0,str(PILOT/"frozen_mpnn"))
import score_frozen as bench

@contextlib.contextmanager
def gate_cross_chain(model,chain,enable):
    state={}
    def record(layer,inputs,output):
        _,idx=output
        ids=torch.as_tensor(chain,device=idx.device)
        mask=ids[idx]==ids[None,:,None]
        state["keep"]=mask
        state["cross"]=(~mask[0,ids==2]).sum(-1).cpu().numpy()
    hooks=[model.features.register_forward_hook(record)]
    if enable:
        def encoder(layer,args):
            h,e,idx,m,attend=args
            return h,e,idx,m,attend*state["keep"]
        def decoder(layer,args):
            h,e,m=args
            return h,e,m,state["keep"]
        hooks += [l.register_forward_pre_hook(encoder) for l in model.encoder_layers]
        hooks += [l.register_forward_pre_hook(decoder) for l in model.decoder_layers]
    try: yield state
    finally:
        for h in hooks:h.remove()

def read_atoms(path,chain,mapping):
    residues={}
    for l in path.read_text().splitlines():
        if l.startswith('ENDMDL'):break
        if not l.startswith(('ATOM  ','HETATM')) or l[21]!=chain or l[16] not in ' A':continue
        atom=l[12:16].strip();aa=mapping.get(l[17:20])
        if atom in bench.ATOMS and aa is not None and l[26]==' ':
            residues.setdefault((int(l[22:26]),aa),{})[atom]=[float(l[o:o+8]) for o in (30,38,46)]
    keys=sorted(k for k,atoms in residues.items() if set(atoms)==set(bench.ATOMS))
    return (''.join(aa for _,aa in keys),np.array([i for i,_ in keys]),
            np.array([[residues[k][a] for a in bench.ATOMS] for k in keys],dtype=np.float32))

def score_case(net,receptor,peptide,tag,kind):
    rt,ri,rx=receptor
    seq,ids,x=peptide
    if kind=="D":
        x=x.copy();x[:,:,0]*=-1;rx=rx.copy();rx[:,:,0]*=-1
    far=rx-rx[:,1,:].mean(0)+x[:,1,:].mean(0)+np.array([1000,0,0],np.float32)
    nr=len(rt);n=len(seq);k=net.features.top_k
    coords=np.concatenate((far,x));chain=np.repeat([1,2],[nr,n])
    both_ids=np.concatenate((ri,ids+1000))
    mind=float(np.linalg.norm(far[:,None,1,:]-x[None,:,1,:],axis=2).min())
    assert mind>900
    rows=[]
    for seed in (4401,4402):
        solo=bench.modelscores(net,x,ids,np.ones(n,dtype=int),0,[seq],seed,1)[0]/n
        values=[]
        for gated in (False,True):
            with gate_cross_chain(net,chain,gated) as st:
                val=bench.modelscores(net,coords,both_ids,chain,nr,[rt+seq],seed,1)[0]/n
                assert np.all(st["cross"]==max(0,k-n))
            values.append(val)
        rows.append(dict(structure=tag,backbone=kind,n_resolved=n,seed=seed,
            cross_neighbors_per_peptide_position=max(k-n,0),min_ca_dist_A=mind,
            isolated_nll_per_res=solo,remote_nll_per_res=values[0],
            masked_nll_per_res=values[1],remote_minus_isolated=values[0]-solo,masked_minus_isolated=values[1]-solo))
    return rows

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    file=bench.HERE/"vendor/v_48_020.pt";bench.check(file);bench.check(bench.HERE/"vendor/protein_mpnn_utils.py")
    state=torch.load(file,weights_only=True,map_location="cpu")
    net=bench.ProteinMPNN(21,128,128,128,k_neighbors=state['num_edges'],augment_eps=0.)
    net.load_state_dict(state['model_state_dict']);net.eval()
    receptor=read_atoms(PILOT/"affinity/3LNJ.pdb","A",bench.NAMES)
    rows=[];sources=[]
    for p in sorted((HERE/"data").glob("*.pdb")):
        assert "ORGANISM_SCIENTIFIC: HOMO SAPIENS" in p.read_text()
        seq,ids,x=read_atoms(p,"A",bench.NAMES)
        runs=np.split(np.arange(len(ids)),np.flatnonzero(np.diff(ids)!=1)+1)
        run=max(runs,key=len)
        sources.append(dict(pdb=p.stem,url="https://files.rcsb.org/download/"+p.name,
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),longest_run=len(run)))
        for n in (8,12,24,36,47,48,49,60):
            if len(run)<n: continue
            start=(len(run)-n)//2;chosen=run[start:start+n]
            pep=''.join(seq[i] for i in chosen),ids[chosen],x[chosen]
            rows+=score_case(net,receptor,pep,p.stem,'L')
        print(p.stem,"complete",flush=True)
    for pdb in ("3LNJ","3IWY"):
        p=PILOT/"affinity"/(pdb+".pdb")
        r=read_atoms(p,"A",bench.NAMES);d=read_atoms(p,"B",bench.D_NAMES)
        rows+=score_case(net,r,d,pdb,'D')
    df=pd.DataFrame(rows);df.to_csv(HERE/"graph_rows.csv",index=False)
    pd.DataFrame(sources).to_csv(HERE/"sources.csv",index=False)
    df["abs_remote"]=df.remote_minus_isolated.abs();df["abs_masked"]=df.masked_minus_isolated.abs()
    q=(df.groupby(["backbone","n_resolved"]).agg(structures=("structure","nunique"),
          cross_edges_per_position=("cross_neighbors_per_peptide_position","first"),
          median_abs_remote=("abs_remote","median"),max_abs_remote=("abs_remote","max"),
          max_abs_gated=("abs_masked","max")).reset_index())
    q.to_csv(HERE/"by_length.csv",index=False)
    assert df.abs_masked.max()<5e-5
    assert df.loc[df.n_resolved>=48,"abs_remote"].max()<5e-5
    print(q.to_string(index=False))
if __name__=="__main__":main()
