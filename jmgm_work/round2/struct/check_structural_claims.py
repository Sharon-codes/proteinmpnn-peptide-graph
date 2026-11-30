"""Audit decoding-order sensitivity and the virtual C-beta representation of mirrored complexes.

From the extracted Supplementary Data 1 root:
    python jmgm_work/round2/struct/check_structural_claims.py --root . --out /tmp/structural_checks
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


TOLERANCE = 1e-5


def decoding_orders(root, out):
    df = pd.read_csv(root / "jmgm_work/checkpoints/all_scores.csv")
    df["effect"] = df["blocked"] - df["isolated"]
    scores = df.pivot(index="receptor", columns=["checkpoint", "seed"], values="effect")
    assert scores.shape == (66, 8)
    out_rows = scores.T.groupby(level="checkpoint").mean().T
    affected = out_rows.abs().gt(TOLERANCE).all(axis=1)
    def opposite_weights(scores_per_checkpoint):
        return scores_per_checkpoint.max(axis=1).gt(TOLERANCE) & scores_per_checkpoint.min(axis=1).lt(-TOLERANCE)
    flags = pd.DataFrame({"affected_all_weights": affected, "reversal_two_order_average": opposite_weights(out_rows)})
    for seed in (4401, 4402):
        ordered = scores.xs(seed, axis=1, level="seed")
        flags[f"reversal_order_{seed}"] = opposite_weights(ordered)
        assert ordered.abs().gt(TOLERANCE).eq(affected, axis="index").all().all()
    weights_positive_both = scores.T.groupby(level="checkpoint").min().T.gt(TOLERANCE)
    weights_negative_both = scores.T.groupby(level="checkpoint").max().T.lt(-TOLERANCE)
    flags["same_reversed_weight_pair_in_both_orders"] = weights_positive_both.any(axis=1) & weights_negative_both.any(axis=1)
    flags["mean_abs_effect_above_0_01_at_all_weights"] = out_rows.abs().gt(0.01).all(axis=1)
    strong = flags["reversal_two_order_average"] & flags["mean_abs_effect_above_0_01_at_all_weights"]
    print("Among the stronger mean reversals, consistent across both orders:",
          flags.loc[strong, "same_reversed_weight_pair_in_both_orders"].sum(), "/", strong.sum())
    flags.to_csv(out / "checkpoint_signs_by_decoding_order.csv")
    print(flags.sum().to_string())


def find_cbeta_atoms(path, receptor_chains, ligand_chains):
    atoms = {}
    receptor_names = set("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split())
    ligand_names = set("DVA DAS DSG DLY DPN DGL DTR DAL DAR DIL DHI DLE DPR DGN DSN DTY DTH D0C".split())
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or line[16] not in " A":
            continue
        chain, name = line[21], line[17:20].strip()
        part = "receptor" if chain in receptor_chains else "ligand" if chain in ligand_chains else None
        if not part or name not in (receptor_names if part == "receptor" else ligand_names):
            continue
        key = chain, int(line[22:26]), name, part
        atom = line[12:16].strip()
        if atom in ("N", "CA", "C", "O", "CB"):
            atoms.setdefault(key, {})[atom] = np.array([float(line[i:i+8]) for i in (30, 38, 46)])
    return {k: v for k,v in atoms.items() if {"N", "CA", "C", "O", "CB"}.issubset(v)}


def virtual_error(atoms, mirror):
    coords = {k: v * np.array([-1., 1., 1.]) if mirror else v for k,v in atoms.items()}
    b = coords["CA"] - coords["N"]
    c = coords["C"] - coords["CA"]
    virtual_cb = -0.58273431 * np.cross(b,c) + 0.56802827 * b - 0.54067466 * c + coords["CA"]
    return np.linalg.norm(virtual_cb - coords["CB"])


def mirrored_cbeta(root, out):
    base = root / "peptide_scoring"
    fixtures = [
        (base / "msdd_expanded/d_variants/inputs/structure/7KJN.pdb", "A", "B"),
        (base / "msdd_replication/growth/data/7LL9.pdb", "ABEF", "CDGH"),
    ]
    rows = []
    for path, receptor, ligand in fixtures:
        for (chain, index, name, partner), atoms in find_cbeta_atoms(path, receptor, ligand).items():
            for frame in ("deposited", "mirrored"):
                rows.append((path.stem, chain, index, name, partner, frame, virtual_error(atoms, frame == "mirrored")))
    errors = pd.DataFrame(rows, columns=["pdb", "chain", "residue", "name", "partner", "frame", "distance_A"])
    errors.to_csv(out / "virtual_cbeta_residues.csv", index=False, float_format="%.8f")
    summary = errors.groupby(["pdb", "partner", "frame"]).distance_A.agg(n="size", median_A="median", min_A="min", max_A="max")
    summary.to_csv(out / "virtual_cbeta_summary.csv", float_format="%.8f")
    print(summary.to_string())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    systems = pd.read_csv(args.root / "peptide_scoring/msdd_expanded/structures/systems.csv")
    long = systems.loc[systems.seqres_n.ge(48), ["pdb","rec_uniprot","pep_uniprot","seqres_n"]]
    print("Long group:", len(long), "receptor accessions,", long.pdb.nunique(), "depositions,",
          long.pep_uniprot.nunique(), "ligand accessions; residue range:", long.seqres_n.min(), long.seqres_n.max())
    decoding_orders(args.root, args.out)
    mirrored_cbeta(args.root, args.out)
