"""Score declared, measured sequences with frozen ProteinMPNN. No sampling or design."""
import argparse
import hashlib
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs/structure"
sys.path.insert(0, str(HERE / "inputs/model"))
from protein_mpnn_utils import ProteinMPNN

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
NAMES = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
    "ACDEFGHIKLMNPQRSTVWY"))
D_NAMES = dict(DTH="T", DSG="N", DTR="W", DTY="Y", DAL="A", DLE="L", DGL="E",
               DLY="K", DAR="R", DAS="D", DPR="P", DPN="F")
ATOMS = ["N", "CA", "C", "O"]
PDBS = {"alpha": "3LNJ", "gamma": "3IWY"}
EXPECTED_SHA = {
    "3LNJ.pdb":"4beeb25e138b6067c07d509082c2d1b54b5e5b93678cb1ee3ad62f0b98578148",
    "3IWY.pdb":"6422c26805bddcd51ee35c43559afdbe49b97ca169e3b66d968604c752b8e191",
    "v_48_020.pt":"c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd",
    "protein_mpnn_utils.py":"74c8f9b7553422a7a0bbd705874844ee103c8926c2c96f154a87e0b824071e1b"}
SEEDS = tuple(range(4401, 4409))


def check(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_SHA[path.name]:
        raise ValueError(f"Unrecognized input: {path.name}")


def read_backbone(path, chain, mapping):
    check(path)
    backbone = {}
    for line in path.read_text().splitlines():
        if line[:6].strip() not in {"ATOM","HETATM"} or line[21] != chain:
            continue
        atom, name = line[12:16].strip(), line[17:20]
        if atom not in ATOMS or name not in mapping or line[16] not in " A":
            continue
        assert line[26] == " "
        resid = int(line[22:26])
        coords = [float(line[start:start+8]) for start in (30,38,46)]
        backbone.setdefault((resid, mapping[name]), {})[atom] = coords
    kept = sorted(key for key, atoms in backbone.items() if all(a in atoms for a in ATOMS))
    seq = "".join(aa for _,aa in kept)
    ids = np.array([i for i,_ in kept])
    xyz = np.array([[backbone[k][atom] for atom in ATOMS] for k in kept], dtype=np.float32)
    return seq, ids, xyz


def design_orders(seed, receptor_count, ligand_count):
    # All receptor positions precede every ligand position. Separate random streams
    # guarantee identical peptide order after removing the receptor.
    target_order = np.random.default_rng(seed + 20000).permutation(receptor_count)
    ligand_order = np.random.default_rng(seed).permutation(ligand_count)
    return np.concatenate((target_order, receptor_count + ligand_order))


def modelscores(model, coords, residues, chain_id, target_count, sequences, seed, batch_size):
    n = len(residues)
    indices = [list(map(ALPHABET.index, seq)) for seq in sequences]
    order = torch.tensor(design_orders(seed, target_count, n-target_count), dtype=torch.long)
    s = torch.tensor(indices, dtype=torch.long)
    x = torch.tensor(coords)
    idx = torch.tensor(residues, dtype=torch.long)
    chain = torch.tensor(chain_id, dtype=torch.long)
    mask = torch.ones(n)
    peptide_mask = torch.arange(n) >= target_count
    scores = []
    with torch.inference_mode():
        for seqs in s.split(batch_size):
            b = len(seqs)
            log_probs = model(x.expand(b,-1,-1,-1), seqs, mask.expand(b,-1),
                              peptide_mask.float().expand(b,-1), idx.expand(b,-1),
                              chain.expand(b,-1), torch.zeros((b,n)),
                              use_input_decoding_order=True, decoding_order=order.expand(b,-1))
            nll = -log_probs.gather(-1, seqs[:,:,None]).squeeze(-1)
            scores.extend(nll[:,target_count:].sum(dim=1).tolist())
    return np.array(scores)


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    vendor=HERE/"inputs/model"
    ckpt=vendor/"v_48_020.pt"
    check(ckpt); check(vendor/"protein_mpnn_utils.py")
    state=torch.load(ckpt,weights_only=True,map_location="cpu")
    model=ProteinMPNN(num_letters=21,node_features=128,edge_features=128,hidden_dim=128,
                      num_encoder_layers=3,num_decoder_layers=3,k_neighbors=state["num_edges"],augment_eps=0.)
    model.load_state_dict(state["model_state_dict"],strict=True)
    model.eval()
    measured=pd.read_csv(HERE/"inputs/Liu_measured.csv")
    out=[];coverage=[]
    for scaffold,panel in measured.groupby("scaffold"):
        panel=panel.reset_index(drop=True)
        full=panel.loc[panel.variant=="parent","sequence"].item()
        for pair in ("AB","CD"):
            path=INPUT/(PDBS[scaffold]+".pdb")
            target,t_ids,t_xyz=read_backbone(path,pair[0],NAMES)
            ligand,l_ids,l_xyz=read_backbone(path,pair[1],D_NAMES)
            for r in panel.itertuples():
                assert len(r.sequence)==len(full)
                changes=[] if r.variant=="parent" else r.variant.split("/")
                expected=list(full)
                for change in changes:
                    src,position,dst=re.fullmatch("([A-Z])([0-9]+)([A-Z])",change).groups()
                    i=int(position)
                    assert i in l_ids and expected[i-1]==src
                    expected[i-1]=dst
                assert "".join(expected)==r.sequence
            assert ligand=="".join(full[i-1] for i in l_ids)
            coverage.append(dict(scaffold=scaffold,pdb=PDBS[scaffold],pair=pair,parent_length=len(full),
                                 observed_length=len(l_ids),ligand_ids="/".join(map(str,l_ids)),
                                 n_receptor=len(target)))
            observed=["".join(seq[i-1] for i in l_ids) for seq in panel.sequence]
            parent=int(np.flatnonzero(panel.variant.eq("parent").to_numpy())[0])
            for context in ("complex","peptide_only"):
                on=context=="complex"
                x=np.concatenate((t_xyz,l_xyz)) if on else l_xyz.copy()
                indices=np.r_[t_ids,l_ids+200] if on else l_ids
                chains=np.repeat([1,2],[len(t_ids),len(l_ids)]) if on else np.ones(len(l_ids),int)
                for frame in ["native","mirror"]:
                    coords=x.copy()
                    if frame=="mirror":
                        coords[...,0]*=-1
                    for seed in SEEDS:
                        scores=modelscores(model,coords,indices,chains,len(t_ids) if on else 0,
                                           [(target if on else "")+a for a in observed],seed,5)
                        for variant,nll in zip(panel.variant,scores):
                            out.append(dict(scaffold=scaffold,variant=variant,pair=pair,context=context,frame=frame,
                                        seed=seed,nll_nats=nll,delta_nll=nll-scores[parent]))
            print("Completed",scaffold,pair,flush=True)
            pd.DataFrame(out).to_csv(HERE/"outputs/raw_nll.csv",index=False)
    assert len(out)==20*2*2*2*len(SEEDS)
    pd.DataFrame(coverage).to_csv(HERE/"outputs/coverage.csv",index=False)
    (HERE/"outputs/inference.json").write_text(json.dumps(dict(torch=torch.__version__,numpy=np.__version__,
                seed_list=SEEDS,batch_size=5,threads=2,training_noise=state["noise_level"],
                runtime_noise=0,checkpoint_sha256=EXPECTED_SHA[ckpt.name]),indent=2)+"\n")

if __name__=="__main__":
    run()
