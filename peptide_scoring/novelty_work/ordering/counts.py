"""Reconstruct the peptide-only mask from one local occupancy count per site."""
import numpy as np
import pandas as pd
import torch

from score import HERE, STRUCTURES, allowed_on_ligand, original, read


def graph(net, coords):
    xyz = torch.tensor(np.asarray(coords, dtype=np.float32))[None,:,1]
    _, ids = net.features._dist(xyz, torch.ones(1,xyz.shape[1]))
    return ids[0].numpy()


def main():
    net=original.frozen()
    systems=pd.read_csv(STRUCTURES/"systems.csv")
    result=[]
    for r in systems.itertuples(index=False):
        rt, ri, rx, lt, li, lx=read(r)
        nr,nl=len(rt),len(lt)
        axis=rx[:,1].mean(0)-lx[:,1].mean(0)
        axis/=np.linalg.norm(axis)
        isolated=graph(net,lx)
        for pose,shift in (("bound",np.zeros(3,np.float32)),("near_4A",4*axis)):
            combined=graph(net,np.concatenate([rx+shift,lx]))
            mask=allowed_on_ligand(combined,nr,nl)
            for i in range(nl):
                n=int(mask[i].sum())
                observed=np.flatnonzero(mask[i])
                recovered=np.sort(isolated[i,:n])
                assert np.array_equal(observed,recovered)
                result.append(dict(pdb=r.pdb,receptor=r.rec_uniprot,pose=pose,
                                   position=int(i+1),pdb_residue=int(li[i]),aa=lt[i],
                                   ligand_neighbors_in_isolation=isolated.shape[1],
                                   ligand_neighbors_retained=n,
                                   receptor_neighbors_in_complex=int((combined[nr+i]<nr).sum())))
    pd.DataFrame(result).to_csv(HERE/"ligand_neighbor_counts.csv",index=False)


if __name__=="__main__": main()
