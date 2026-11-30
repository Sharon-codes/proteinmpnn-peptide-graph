"""Intervene on the intrapeptide graph of deposited ligand sequences."""
from contextlib import contextmanager
import gzip
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STRUCTURES = ROOT / "msdd_expanded/structures"
sys.path.insert(0, str(STRUCTURES))
import score_complexes as original


@contextmanager
def apply_graph_mask(model, setup):
    """setup constructs a per-directed-edge Boolean mask on the current graph."""
    state = {}
    def on_features(_, args, value):
        _, ids = value
        state["ids"] = ids[0].cpu().numpy().copy()
        state["allowed"] = setup(ids)

    def on_encoder(_, args):
        h, e, idx, m, attend = args
        return h, e, idx, m, attend * state["allowed"]

    def on_decoder(_, args):
        h, e, m = args
        return h, e, m, state["allowed"]

    handles = [model.features.register_forward_hook(on_features)]
    handles.extend(l.register_forward_pre_hook(on_encoder) for l in model.encoder_layers)
    handles.extend(l.register_forward_pre_hook(on_decoder) for l in model.decoder_layers)
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


def allowed_on_ligand(full_indices, nrec, nlig):
    adjacency = np.zeros((nlig, nlig), dtype=bool)
    receivers = full_indices[nrec:]
    li, slot = np.nonzero(receivers >= nrec)
    adjacency[li, receivers[li, slot] - nrec] = True
    return adjacency


def mask_alone(adjacency):
    table = torch.as_tensor(adjacency)
    def fn(ids):
        return table[torch.arange(table.shape[0])[None, :, None], ids]
    return fn


def cross_gate(nrec):
    def fn(ids):
        return (ids >= nrec) == (torch.arange(ids.shape[1])[None, :, None] >= nrec)
    return fn


def read(row):
    data = gzip.decompress((STRUCTURES / "coordinates" / (row.pdb.upper() + ".pdb.gz")).read_bytes())
    assert hashlib.sha256(data).hexdigest() == row.pdb_file_sha256
    lines = data.decode().splitlines()
    rt, ri, rx, *_ = original.parse_chain(lines, row.rec)
    lt, li, lx, *_ = original.parse_chain(lines, row.pep)
    assert lt == row.seqres and len(rt) == row.rec_resolved
    return rt, ri, rx, lt, li, lx


def score_one(net, row, old):
    rt, ri, rx, lt, li, lx = read(row)
    nr, nl = len(rt), len(lt)
    direction = rx[:, 1].mean(0) - lx[:, 1].mean(0)
    direction /= np.linalg.norm(direction)
    out = []
    for pose, shift in (("bound", np.zeros(3, np.float32)), ("near_4A", 4.0 * direction)):
        with apply_graph_mask(net, cross_gate(nr)) as state:
            ghost, _ = original.score_orders(net, np.concatenate([rx + shift, lx]), np.r_[ri, li + 1000],
                                             np.repeat([1, 2], [nr, nl]), rt, lt, False)
        adjacency = allowed_on_ligand(state["ids"], nr, nl)
        with apply_graph_mask(net, mask_alone(adjacency)) as solo:
            replay, _ = original.score_orders(net, lx, li, np.ones(nl, int), "", lt, False)
        active = solo["allowed"][0].cpu().numpy()
        assert active.sum() == adjacency.sum()
        dropped = active.size - active.sum()
        for i, seed in enumerate(original.SEEDS):
            base = old.loc[(row.rec_uniprot, seed)]
            assert abs(float(ghost[i] - replay[i])) < 1e-5
            out.append(dict(pdb=row.pdb, receptor=row.rec_uniprot, ligand=lt, length=nl, seed=seed, pose=pose,
                            retained_intrapeptide_edges=int(adjacency.sum()), removed_intrapeptide_edges=int(dropped),
                            pruned_positions=int((~active).any(axis=1).sum()),
                            full=float(base[pose]), isolated=float(base["isolated"]),
                            blocked=float(ghost[i]), peptide_only_replay=float(replay[i])))
    return out


def run():
    net = original.frozen()
    systems = pd.read_csv(STRUCTURES / "systems.csv")
    old = pd.read_csv(STRUCTURES / "model_scores.csv").pivot(
        index=["rec_uniprot", "seed"], columns="configuration", values="nll_per_res")
    rows = []
    for row in systems.itertuples(index=False):
        rows.extend(score_one(net, row, old))
    pd.DataFrame(rows).to_csv(HERE / "structure_scores.csv", index=False)
    assert len(rows) == len(systems) * 4


if __name__ == "__main__":
    run()
