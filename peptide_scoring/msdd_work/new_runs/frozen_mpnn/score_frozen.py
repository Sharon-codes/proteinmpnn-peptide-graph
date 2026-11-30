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
INPUT = HERE.parent / "affinity"
sys.path.insert(0, str(HERE / "vendor"))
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


def score_panel(model, panel, scaffold, pair, batch_size):
    path = INPUT / (PDBS[scaffold] + ".pdb")
    target, t_id, t_xyz = read_backbone(path, pair[0], NAMES)
    ligand, l_id, l_xyz = read_backbone(path, pair[1], D_NAMES)
    full_parent = panel.loc[panel.variant == "parent", "sequence"].item()
    assert ligand == "".join(full_parent[i-1] for i in l_id)
    variant_seqs = ["".join(seq[i-1] for i in l_id) for seq in panel.sequence]
    assert int(np.sum(panel.variant == "parent")) == 1
    variants = panel.variant.tolist()
    parent_offset = variants.index("parent")
    for i, name in enumerate(variants):
        if name != "parent":
            assert np.count_nonzero(np.array(list(variant_seqs[i])) != np.array(list(ligand))) == 1
    out = []
    for context in ["complex", "peptide_only"]:
        ctx = context == "complex"
        n_target = len(t_id) if ctx else 0
        coords = np.concatenate((t_xyz,l_xyz)) if ctx else l_xyz.copy()
        # Within-chain offsets follow original residue IDs, including any gaps.
        idx = np.concatenate((t_id, l_id+200)) if ctx else l_id
        chains = np.repeat([1,2], [n_target,len(l_id)]) if ctx else np.ones(len(l_id), dtype=int)
        seqs = [(target if ctx else "") + seq for seq in variant_seqs]
        for frame in ["native", "mirror"]:
            x = coords.copy()
            if frame == "mirror":
                x[...,0] *= -1
            for seed in SEEDS:
                score = modelscores(model, x, idx, chains, n_target, seqs, seed, batch_size)
                for name, nll in zip(variants,score):
                    out.append((scaffold,pair,context,frame,seed,name,len(l_id),
                                nll,nll-score[parent_offset]))
            print(scaffold, pair, context, frame, "complete", flush=True)
    return out


def exact_corr(x, y):
    a,b = rankdata(x),rankdata(y)
    a -= a.mean(); b -= b.mean()
    den = np.linalg.norm(a)*np.linalg.norm(b)
    rho = a@b/den
    perms = np.array(list(itertools.permutations(b)))
    p = np.mean(np.abs((perms@a)/den) >= abs(rho)-1.e-12)
    return rho,p


def summarize(raw):
    small = raw.loc[raw.variant != "parent"]
    avg = small.groupby(["scaffold","frame","context","variant"]).delta_peptide_NLL_nats.mean().unstack("context")
    avg["complex_minus_peptide_only"] = avg.complex - avg.peptide_only
    rank = pd.read_csv(INPUT / "single_alanine_sites.csv").query("cutoff_A == 5")
    avg = avg.reset_index().merge(rank[["scaffold","variant","log10_fold_Kd","contacts"]],
                                  on=["scaffold","variant"],validate="many_to_one")
    avg.to_csv(HERE / "variant_scores.csv", index=False)
    stat = []
    for (scaffold,frame),group in avg.groupby(["scaffold","frame"]):
        for metric in ["complex","peptide_only","complex_minus_peptide_only","contacts"]:
            rho,p = exact_corr(group[metric],group.log10_fold_Kd)
            stat.append((scaffold,frame,metric,len(group),rho,p))
    df = pd.DataFrame(stat,columns=["scaffold","frame","score","n","rho","two_sided_p"])
    df.to_csv(HERE / "score_metrics.csv", index=False)
    print(df.to_string(index=False), flush=True)


def run():
    opt = argparse.ArgumentParser()
    opt.add_argument("--threads",type=int,default=4)
    opt.add_argument("--batch-size",type=int,default=4)
    opt.add_argument("--summary-only",action="store_true")
    args = opt.parse_args()
    if args.summary_only:
        summarize(pd.read_csv(HERE / "raw_scores.csv"))
        return
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ckpt = HERE / "vendor/v_48_020.pt"
    check(ckpt)
    check(HERE / "vendor/protein_mpnn_utils.py")
    state = torch.load(ckpt, weights_only=True, map_location="cpu")
    model = ProteinMPNN(num_letters=21,node_features=128,edge_features=128,hidden_dim=128,
                        num_encoder_layers=3,num_decoder_layers=3,
                        k_neighbors=state["num_edges"],augment_eps=0.)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    measurements = pd.read_csv(INPUT / "measured.csv")
    rows = []
    start = time.monotonic()
    for scaffold,panel in measurements.groupby("scaffold", sort=True):
        panel = panel[panel.variant.str.fullmatch(r"parent|[A-Z]\d+A")]
        for pair in ["AB","CD"]:
            rows.extend(score_panel(model,panel,scaffold,pair,args.batch_size))
            frame = pd.DataFrame(rows, columns=["scaffold","pair","context","frame","seed","variant",
                            "n_scored_positions","peptide_NLL_nats","delta_peptide_NLL_nats"])
            frame.to_csv(HERE / "raw_scores.csv", index=False)
    assert len(frame) == (9+6)*2*2*2*len(SEEDS)
    summarize(frame)
    (HERE / "execution.json").write_text(json.dumps(dict(torch_version=torch.__version__,
        np_version=np.__version__,checkpoint_num_edges=state["num_edges"],
        checkpoint_training_noise_A=state["noise_level"],runtime_noise_A=0,seeds=SEEDS,
        threads=args.threads,batch_size=args.batch_size,runtime_seconds=time.monotonic()-start),indent=2))


if __name__ == "__main__":
    run()
