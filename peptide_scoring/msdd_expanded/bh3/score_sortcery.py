"""Fixed-checkpoint native L BH3 scores of existing assay sequences."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from build_panel import FIXTURES, PARENTS, HERE
sys.path.insert(0,str(HERE.parent/"shared"))
import fixed_receptor as fixed
orig=fixed.controls.orig

def coordinates(path,chain):
    residues={}
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):break
        if line[:6].strip()!="ATOM" or line[21]!=chain or line[16] not in " A":continue
        aa=orig.NAMES.get(line[17:20])
        atom=line[12:16].strip()
        if aa is None or atom not in orig.ATOMS:continue
        if line[26]!=" ":raise ValueError(f"Unexpected insertion code in {path}")
        key=int(line[22:26]),aa
        residues.setdefault(key,{})[atom]=[float(line[s:s+8]) for s in [30,38,46]]
    keys=sorted(k for k,v in residues.items() if all(a in v for a in orig.ATOMS))
    return "".join(k[1] for k in keys), np.array([k[0] for k in keys]), np.array([[residues[k][a] for a in orig.ATOMS] for k in keys],dtype=np.float32)

def fixture(bg,target,full_puma=False):
    path=HERE/(FIXTURES[bg,target]+".pdb")
    expected=json.loads((HERE/"templates.json").read_text())[path.stem]["local_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    ts,ti,tx=coordinates(path,"A")
    ls,li,lx=coordinates(path,"B")
    stop=22 if bg=="B" or full_puma else 19
    motif=PARENTS[bg][2:stop]
    assert ls.count(motif)==1,(path,ls,motif)
    start=ls.index(motif)
    sl=slice(start,start+len(motif))
    return ts,ti,tx,li[sl],lx[sl],stop,path

def restore_reference_sequence(path,seq,ids):
    restored=list(seq)
    changes=[]
    for line in path.read_text().splitlines():
        if not line.startswith("SEQADV") or "ENGINEERED MUTATION" not in line:continue
        f=line.split()
        if f[3]!="A":continue
        resid=int(f[4])
        if resid not in ids:continue
        pos=ids.tolist().index(resid)
        assert restored[pos]==orig.NAMES[f[2]]
        restored[pos]=orig.NAMES[f[7]]
        changes.append(f"{seq[pos]}{resid}{restored[pos]}")
    assert len(changes)>0
    return "".join(restored),changes

def run(opt):
    torch.set_num_threads(opt.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path=orig.HERE/"vendor/v_48_020.pt"
    orig.check(path)
    orig.check(orig.HERE/"vendor/protein_mpnn_utils.py")
    state=torch.load(path,weights_only=True,map_location="cpu")
    model=orig.ProteinMPNN(21,128,128,128,k_neighbors=state["num_edges"],augment_eps=0.)
    model.load_state_dict(state["model_state_dict"],strict=True)
    model.eval()
    assays=pd.read_csv(HERE/"assays.csv.gz")
    out=HERE/"scores";out.mkdir(exist_ok=True)
    for (bg,target),_pdb in FIXTURES.items():
        if opt.wt_mcl1 and (bg,target)!=("P","MCL1"):continue
        long_puma=opt.population=="longpuma"
        if long_puma and (bg!="P" or target=="MCL1"):continue
        ts,ti,tx,li,lx,stop,template=fixture(bg,target,long_puma)
        changes=[]
        if opt.wt_mcl1:
            ts,changes=restore_reference_sequence(template,ts,ti)
        rows=assays[(assays.bg==bg)&(assays.target==target)]
        if not long_puma:rows=rows[rows.compatible]
        if opt.population=="subset":
            rows=rows[rows.test]
        elif opt.population=="paired":
            rows=rows[rows.n_targets==3]
        elif opt.population=="extra":
            rows=rows[rows.n_targets<3]
        rows=rows.sort_values("hash").reset_index(drop=True)
        if opt.n:rows=rows.head(opt.n)
        peptides=rows.seq22.str.slice(2,stop).tolist()
        assert len(set(peptides))==len(peptides)
        for context in ["near","alone","far"]:
            if opt.wt_mcl1 and context=="alone":continue
            near=context!="alone"
            t_seq=ts if near else ""
            xp=lx.copy()
            if context=="far":xp[:, :, 0]+=100.
            x=np.concatenate([tx,xp]) if near else xp
            ids=np.concatenate([ti,li+200]) if near else li
            chains=np.repeat([1,2],[len(t_seq),len(li)]) if near else np.ones(len(li),dtype=int)
            encoded=fixed.prepare(model,x,ids,chains)
            for seed in opt.seeds:
                name=f"{opt.population}_{bg}_{target}_{context}_{seed}"+(f"_{opt.n}" if opt.n else "")
                if opt.wt_mcl1:name="wt_"+name
                outfile=out/(name+".csv.gz")
                if outfile.exists():
                    saved=pd.read_csv(outfile)
                    assert saved.seq22.tolist()==rows.seq22.tolist()
                    continue
                start=time.monotonic()
                cache=fixed.build_decoder(model,encoded,t_seq,len(li),seed)
                cost=fixed.score(model,cache,peptides,opt.batch)
                ref=orig.modelscores(model,x,ids,chains,len(t_seq),[t_seq+peptides[0]],seed,1)[0]
                assert abs(ref-cost[0])<5e-5,(ref,cost[0])
                results=rows[["seq22","bg","target"]].copy()
                results["context"],results["seed"],results["nll"]=context,seed,cost
                results.to_csv(outfile,index=False,compression={"method":"gzip","mtime":0})
                graph=encoded[2][0,len(t_seq):].numpy()
                stats={"seconds":time.monotonic()-start,"n":len(cost),"direct_forward_abs_diff":abs(ref-cost[0]),
                       "n_peptide":len(li),"n_receptor":len(t_seq),"mean_receptor_neighbors_per_peptide":float((graph<len(t_seq)).sum()/len(li)),
                       "min_interchain_CA_distance_A":float(np.min(np.linalg.norm(tx[:,None,1,:]-xp[None,:,1,:],axis=-1))) if near else None,
                       "receptor_reference_restorations":changes,"template":template.name,"template_sha256":hashlib.sha256(template.read_bytes()).hexdigest(),
                       "peptide_chain":"B","receptor_chain":"A" if near else None,"dataset_positions_1based":[3,stop],
                       "first_pdb_residue":int(li[0]),"last_pdb_residue":int(li[-1]),"torch_version":torch.__version__}
                (out/(name+".json")).write_text(json.dumps(stats,indent=2)+"\n")
                print(name, len(cost),round(stats["seconds"],1),"seconds",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--population",choices=["paired","subset","extra","longpuma"],default="paired")
    parser.add_argument("--seeds",type=int,nargs="+",default=[4401])
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--n",type=int)
    parser.add_argument("--wt-mcl1",action="store_true")
    run(parser.parse_args())
