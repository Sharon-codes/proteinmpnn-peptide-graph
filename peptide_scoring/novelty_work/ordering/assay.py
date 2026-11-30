"""Can native-geometry intrapeptide edge loss itself order already measured variants?"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from score import HERE, ROOT, original, allowed_on_ligand, apply_graph_mask, cross_gate, mask_alone

D = ROOT / "msdd_expanded/d_variants"
BH3 = ROOT / "msdd_expanded/bh3"
sys.path.insert(0, str(BH3))
sys.path.insert(0, str(D))
import score_sortcery as bh
import frozen_cache as cache
import score_variants as dscore
from extract_liao import BETA


def run_template(net, name, template, rt, ri, rx, li, lx, labels, peptides, seeds):
    nl, nr = len(li), len(ri)
    xyz = np.concatenate([rx, lx])
    ids = np.r_[ri, li + 200]
    chains = np.repeat([1, 2], [nr, nl])
    check_ids = list(dict.fromkeys([0, len(labels)//2, len(labels)-1]))
    spot_seqs = [rt + peptides[i] for i in check_ids]
    with apply_graph_mask(net, cross_gate(nr)) as state:
        direct = original.sf.modelscores(net, xyz, ids, chains, nr, spot_seqs, seeds[0], 1)
    adjacency = allowed_on_ligand(state["ids"], nr, nl)
    removed = nl * min(nl, 48) - adjacency.sum()
    rows = []
    audit = []
    for seed in seeds:
        with apply_graph_mask(net, mask_alone(adjacency)):
            encoded = cache.precompute(net, lx, li, np.ones(nl, int))
            dec = cache.build_decoder(net, encoded, "", nl, seed)
            blocked = cache.score(net, dec, peptides, 16)
        if seed == seeds[0]:
            for i, val in zip(check_ids, direct):
                error = abs(val - blocked[i])
                audit.append(dict(panel=name, template=template, label=labels[i], seed=seed,
                                  two_chain_direct=val, ligand_replay=blocked[i], absolute_error=error))
                assert error < 1.e-4
        rows.extend(dict(panel=name, template=template, variant=lab, seed=seed, blocked=val,
                         removed_intrapeptide_edges=int(removed), total_alone_directed_edges=nl*min(nl,48))
                    for lab, val in zip(labels, blocked))
    return rows, audit


def main():
    net = original.frozen()
    p = D / "inputs/structure/7KJN.pdb"
    dscore.EXPECTED_SHA[p.name] = json.loads((D / "inputs/liao_structure_hashes.json").read_text())[p.name]
    rt, ri, rx = dscore.read_backbone(p, "A", dscore.NAMES)
    lt, li, lx = dscore.read_backbone(p, "B", dict(dscore.D_NAMES, DVA="V", D0C="F"))
    assert lt == "EFWYVEFEKLLR"
    rx[...,0] *= -1
    lx[...,0] *= -1
    mutants = pd.read_csv(D / "inputs/Liao_tableS1.csv")
    mutants = mutants[mutants.status.isin(["FP_ratio","FP_NB","SPR_ratio"])]
    rows, audit = run_template(net, "MDMX", "7KJN", rt, ri, rx, li, lx, ["parent"] + list(mutants.variant),
                                [BETA] + list(mutants.sequence), dscore.SEEDS)
    data = pd.read_csv(BH3 / "subset_4401_4402_predictions.csv.gz")
    assert len(data) == 768 and data.test.all()
    for (bg, target), group in data.groupby(["bg", "target"]):
        rt, ri, rx, li, lx, stop, path = bh.fixture(bg,target)
        result, tests = run_template(net, bg+"_"+target, path.stem, rt, ri, rx, li, lx, list(group.seq22),
                                     list(group.seq22.str.slice(2,stop)), [4401, 4402])
        rows.extend(result)
        audit.extend(tests)
    pd.DataFrame(rows).to_csv(HERE/"assay_scores.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    pd.DataFrame(audit).to_csv(HERE/"assay_forward_audit.csv", index=False)
    assert len(rows) == 185*8+768*2


if __name__ == "__main__":
    main()
