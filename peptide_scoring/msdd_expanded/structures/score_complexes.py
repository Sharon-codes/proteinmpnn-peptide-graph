"""Sequence scoring on deposited, default-assembly human complexes and coordinate controls."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist
import torch

from select_structures import parse_chain

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GRAPH=Path(os.environ.get("MSDD_GRAPH",ROOT/"msdd_stress"/"graph_control"))
PILOT=Path(os.environ.get("MSDD_PILOT",ROOT/"msdd_work"/"new_runs"))
sys.path.insert(0,str(PILOT/"frozen_mpnn"));sys.path.insert(0,str(GRAPH))
import score_frozen as sf
from run_graph import gate_cross_chain

SEEDS=(4401,4402)
FIELDS=['pdb','rec','pep','rec_uniprot','pep_uniprot','seqres_n','rec_resolved','seed','configuration',
        'nll_per_res','min_ca_A','n_pairs5_heavy','n_residue_pairs5','mean_cross_neighbors',
        'min_cross_neighbors','max_cross_neighbors']


def frozen():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path=sf.HERE/"vendor"/"v_48_020.pt"
    sf.check(path);sf.check(sf.HERE/"vendor"/"protein_mpnn_utils.py")
    state=torch.load(path,weights_only=True,map_location="cpu")
    net=sf.ProteinMPNN(21,128,128,128,k_neighbors=state["num_edges"],augment_eps=0.)
    net.load_state_dict(state["model_state_dict"]);net.eval()
    return net


def score_orders(net,coords,ids,chains,rt,lo,gated):
    nr=len(rt);seq=rt+lo;n=len(seq)
    peptide_mask=torch.arange(n)>=nr
    s=torch.tensor([sf.ALPHABET.index(k) for k in seq],dtype=torch.long)
    order=torch.from_numpy(np.stack([sf.design_orders(k,nr,len(lo)) for k in SEEDS]))
    b=len(SEEDS)
    x=torch.tensor(coords).expand(b,-1,-1,-1)
    sg=s.expand(b,-1)
    mask=torch.ones(b,n)
    idx=torch.as_tensor(ids).expand(b,-1);ch=torch.as_tensor(chains).expand(b,-1)
    with torch.inference_mode(),gate_cross_chain(net,chains,gated) as attrs:
        log_probs=net(x,sg,mask,peptide_mask.float().expand(b,-1),idx,ch,torch.zeros((b,n)),
                      use_input_decoding_order=True,decoding_order=order)
        nll=-log_probs.gather(-1,sg[:,:,None]).squeeze(-1)[:,nr:].mean(1).cpu().numpy()
    cross=attrs["cross"] if nr else np.zeros(len(lo),int)
    return nll,cross


def one(net,p):
    source=HERE/"coordinates"/(p["pdb"].upper()+".pdb.gz")
    content=gzip.decompress(source.read_bytes())
    assert hashlib.sha256(content).hexdigest()==p["pdb_file_sha256"]
    lines=content.decode().splitlines()
    rt,ri,rx,ra,rl,_=parse_chain(lines,p["rec"])
    lo,li,lx,pa,pl,_=parse_chain(lines,p["pep"])
    assert lo==p["seqres"] and len(rt)==int(p["rec_resolved"])
    displacement=rx[:,1].mean(0)-lx[:,1].mean(0)
    axis=displacement/np.linalg.norm(displacement)
    near_shift=4.0*axis
    remote_shift=1000.0*axis-displacement
    rows=[]
    for name,shift in [("isolated",None),("bound",np.zeros(3,np.float32)),("near_4A",near_shift),
                       ("remote",remote_shift),("remote_gated",remote_shift)]:
        if shift is None:
            v,cross=score_orders(net,lx,li,np.ones(len(lo),int),"",lo,False)
            min_ca,contacts,contactpairs=None,None,None
        else:
            coords=np.concatenate((rx+shift,lx)).astype(np.float32)
            chains=np.repeat([1,2],[len(rt),len(lo)])
            v,cross=score_orders(net,coords,np.r_[ri,li+1000],chains,rt,lo,name=="remote_gated")
            min_ca=float(cdist(rx[:,1]+shift,lx[:,1]).min())
            near1,near2=np.where(cdist(ra+shift,pa)<5.0)
            contacts=len(near1);contactpairs=len(set(zip(rl[near1],pl[near2])))
            if name.startswith("remote"):
                assert min_ca>800
                assert np.all(cross==max(0,48-len(lo)))
        for seed,nll in zip(SEEDS,v):
            rows.append({**{k:p[k] for k in FIELDS[:7]},'seed':seed,'configuration':name,
                         'nll_per_res':float(nll),'min_ca_A':min_ca,'n_pairs5_heavy':contacts,'n_residue_pairs5':contactpairs,
                         'mean_cross_neighbors':float(cross.mean()),'min_cross_neighbors':int(cross.min()),
                         'max_cross_neighbors':int(cross.max())})
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--follow-selection',action='store_true');args=ap.parse_args()
    net=frozen()
    outdir=HERE/"score_rows";outdir.mkdir(exist_ok=True)
    deadline=time.monotonic()+2400
    while True:
        cases=[]
        if (HERE/"systems.csv").exists():
            with (HERE/"systems.csv").open() as f:cases=list(csv.DictReader(f))
        candidates=[p for i,p in enumerate(cases) if i%args.workers==args.worker]
        for p in candidates:
            out=outdir/("_".join(p[k] for k in ("pdb","rec","pep","rec_uniprot"))+".csv")
            if out.exists():continue
            rows=one(net,p)
            tmp=out.with_suffix(".tmp")
            with tmp.open("w",newline="") as f:
                w=csv.DictWriter(f,FIELDS);w.writeheader();w.writerows(rows)
            tmp.replace(out)
            print(p['pdb'],p['rec_uniprot'],len(rows),flush=True)
        if (HERE/"attrition_summary.json").exists():
            with (HERE/"systems.csv").open() as f:
                final_count=sum(1 for _ in csv.DictReader(f))
            if final_count==len(cases):break
        elif not args.follow_selection:break
        if time.monotonic()>deadline:raise RuntimeError("Selection did not finish")
        time.sleep(2)

if __name__=='__main__':main()
