"""Cross measured natural SCRIB receptor identities with deposited native backbones."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

from Bio.Align import PairwiseAligner, substitution_matrices
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PDZ = ROOT / "msdd_expanded/pdz"
sys.path.insert(0, str(ROOT / "msdd_expanded/shared"))
from fixed_receptor import build_decoder, controls, prepare, score

DOMAINS = {"SCRIB_1": "6XA8", "SCRIB_2": "6XA7", "SCRIB_3": "6XA6"}
SEEDS = range(4401, 4405)


def geometry(pdb):
    with np.load(PDZ / f"data/{pdb}.npz") as data:
        return {key: data[key] for key in data.files}


def aligned_indices(a, b):
    aligner = PairwiseAligner(mode="global")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    alternatives = aligner.align(a, b)
    columns = alternatives[0].indices
    keep = (columns >= 0).all(axis=0)
    return columns[:, keep], np.flatnonzero(keep), len(alternatives)


def residual_distances(a, b):
    ac = a.mean(axis=0)
    bc = b.mean(axis=0)
    left, _, right = np.linalg.svd((a - ac).T @ (b - bc))
    rotation = left @ np.diag([1, 1, np.sign(np.linalg.det(left @ right))]) @ right
    return np.linalg.norm((a - ac) @ rotation - (b - bc), axis=1)


def main():
    parser=ArgumentParser()
    parser.add_argument("--template",choices=["vangl2","betapix"],default="vangl2")
    args=parser.parse_args()
    out = HERE if args.template=="vangl2" else HERE/"betapix"
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    upstream = controls.orig
    checkpoint = upstream.HERE / "vendor/v_48_020.pt"
    upstream.check(checkpoint)
    upstream.check(upstream.HERE / "vendor/protein_mpnn_utils.py")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = upstream.ProteinMPNN(21,128,128,128,k_neighbors=state["num_edges"],augment_eps=0.)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    inputs = pd.read_csv(PDZ / "data/score_inputs.csv")
    templates = {d: geometry(pdb) for d, pdb in DOMAINS.items()}
    if args.template == "betapix":
        from beta_geometry import beta_templates
        templates = beta_templates()
        isolated=[]
        for domain,data in templates.items():
            tetramers=sorted(set(inputs.loc[inputs.domain.eq(domain),"sequence"].str[-4:]))
            enc=prepare(model,data["lx"],data["li"],np.repeat(2,4))
            for seed in SEEDS:
                cache=build_decoder(model,enc,"",4,seed)
                nll=score(model,cache,tetramers)
                isolated.extend((domain,tet,seed,-v) for tet,v in zip(tetramers,nll))
        pd.DataFrame(isolated,columns="domain represented order isolated".split()).to_csv(out/"isolated.csv.gz",index=False)
    rows, maps, checks = [], [], []
    for a, b in combinations(templates, 2):
        pair = (a,b)
        sequences = [str(templates[d]["receptor"]) for d in pair]
        assert all(str(templates[d]["peptide"])[-4:] == ("ETSV" if args.template=="vangl2" else "ETNL") for d in pair)
        ligands = sorted(set(inputs.loc[inputs.domain.isin(pair),"sequence"].str[-4:]))
        assert len(set(inputs.loc[inputs.domain.eq(a),"sequence"].str[-4:]) ^
                   set(inputs.loc[inputs.domain.eq(b),"sequence"].str[-4:])) == 0
        idx, columns, n_aligns = aligned_indices(*sequences)
        aligned = [templates[d]["rx"][i,1] for d,i in zip(pair,idx)]
        residuals = residual_distances(*aligned)
        close = [cdist(x,templates[d]["lx"][-4:,1]).min(axis=1) for d,x in zip(pair,aligned)]
        pocket = np.min(close,axis=0) <= 8.
        for c,(i,j) in enumerate(idx.T):
            maps.append((a,b,int(columns[c]),int(templates[a]["ri"][i]),int(templates[b]["ri"][j]),
                         sequences[0][i],sequences[1][j],residuals[c],close[0][c],close[1][c],bool(pocket[c]),n_aligns))
        for host_idx,host in enumerate(pair):
            other = 1-host_idx
            donor = pair[other]
            data = templates[host]
            for scope in ("core", "intact"):
                if scope == "core":
                    rxyz = data["rx"][idx[host_idx]]
                    ri = columns
                    host_seq = "".join(sequences[host_idx][j] for j in idx[host_idx])
                    contact_keys = np.arange(len(ri))
                else:
                    rxyz = data["rx"]
                    ri = data["ri"]
                    host_seq = sequences[host_idx]
                    contact_keys = idx[host_idx]
                n = len(ri)
                xyz = np.concatenate((rxyz, data["lx"][-4:]))
                li = np.arange(4) + 2000 if scope == "core" else data["li"][-4:] + 2000
                res = np.r_[ri,li]
                chains = np.repeat([1,2], [n,4])
                enc = prepare(model,xyz,res,chains)
                for intervention in ("native","swap","pocket"):
                    tokens = list(host_seq)
                    if intervention != "native":
                        keep = np.flatnonzero(pocket) if intervention == "pocket" else np.arange(len(columns))
                        for c in keep:
                            tokens[contact_keys[c]] = sequences[other][idx[other,c]]
                    receptor = "".join(tokens)
                    for seed in SEEDS:
                        cached = build_decoder(model,enc,receptor,4,seed)
                        costs = score(model,cached,ligands)
                        check = upstream.modelscores(model,xyz,res,chains,n,[receptor+ligands[0]],seed,1)[0]
                        checks.append((a,b,host,scope,intervention,seed,abs(costs[0]-check)))
                        rows.extend((a,b,host,scope,intervention,seed,l,-float(cost)) for l,cost in zip(ligands,costs))
        print(a,b,len(columns),sum(pocket),len(ligands),flush=True)
    pd.DataFrame(rows,columns="a b host scope intervention order represented log_likelihood".split()).to_csv(out/"cross_scores.csv.gz",index=False)
    pd.DataFrame(maps,columns="a b alignment_column id_a id_b aa_a aa_b aligned_ca_error_A ca_ligand_a_A ca_ligand_b_A pocket_8A equally_optimal_alignments".split()).to_csv(out/"residue_alignment.csv",index=False)
    chk = pd.DataFrame(checks,columns="a b host scope intervention order abs_deviation".split())
    chk.to_csv(out/"forward_checks.csv",index=False)
    assert chk.abs_deviation.max()<4e-5

if __name__ == "__main__":
    main()
