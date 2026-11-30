"""Factor receptor identity, receptor coordinates, and peptide pose on aligned human homolog cores."""
from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch

from score_cross import DOMAINS, HERE, PDZ, SEEDS, aligned_indices, build_decoder, controls, geometry, prepare, score


def local_alignment(reference,mobile,ligands):
    near_a=cdist(reference[:,1],ligands[0][:,1]).min(axis=1)
    near_b=cdist(mobile[:,1],ligands[1][:,1]).min(axis=1)
    anchor=(near_a<=10)&(near_b<=10)
    assert anchor.sum()>=8
    a=reference[anchor,1]; b=mobile[anchor,1]
    u,_,vt=np.linalg.svd((b-b.mean(axis=0)).T@(a-a.mean(axis=0)))
    rotation=u@np.diag([1,1,np.sign(np.linalg.det(u@vt))])@vt
    def to_a(x):
        return (x @ rotation + a.mean(axis=0)-b.mean(axis=0)@rotation).astype(np.float32)
    return to_a,anchor,np.sqrt(np.mean(np.sum((to_a(b)-a)**2,axis=1)))


def main():
    parser=ArgumentParser()
    parser.add_argument("--template",choices=["vangl2","betapix"],default="vangl2")
    args=parser.parse_args()
    out=HERE if args.template=="vangl2" else HERE/"betapix"
    templates={d:geometry(pdb) for d,pdb in DOMAINS.items()}
    if args.template=="betapix":
        from beta_geometry import beta_templates
        templates=beta_templates()
    inp=pd.read_csv(PDZ/"data/score_inputs.csv")
    previous=pd.read_csv(out/"cross_scores.csv.gz").query("scope=='core' and intervention in ('native','swap')")
    torch.set_num_threads(1)
    up=controls.orig
    ck=up.HERE/"vendor/v_48_020.pt"
    up.check(ck);up.check(up.HERE/"vendor/protein_mpnn_utils.py")
    st=torch.load(ck,map_location="cpu",weights_only=True)
    model=up.ProteinMPNN(21,128,128,128,k_neighbors=st["num_edges"],augment_eps=0.)
    model.load_state_dict(st["model_state_dict"]);model.eval()
    raw=[]; diagnostic=[]; checks=[]
    for a,b in combinations(templates,2):
        ds=(a,b)
        seqs=[str(templates[d]["receptor"]) for d in ds]
        idx,columns,_=aligned_indices(*seqs)
        core_s=["".join(s[i] for i in ind) for s,ind in zip(seqs,idx)]
        rx=[templates[d]["rx"][ind] for d,ind in zip(ds,idx)]
        lx=[templates[d]["lx"][-4:] for d in ds]
        transform,anchor,reg_rms=local_alignment(*rx,lx)
        rx[1]=transform(rx[1]);lx[1]=transform(lx[1])
        reg_pep_rms=np.sqrt(np.mean(np.sum((lx[0][:,1]-lx[1][:,1])**2,axis=1)))
        n=len(columns);res=np.r_[columns,np.arange(4)+2000];chains=np.repeat([1,2],[n,4])
        ligands=sorted(set(inp.loc[inp.domain.eq(a),"sequence"].str[-4:]))
        for r,l in product(range(2),repeat=2):
            xyz=np.concatenate([rx[r],lx[l]])
            d=cdist(rx[r].reshape(-1,3),lx[l].reshape(-1,3))
            diagnostic.append((a,b,ds[r],ds[l],int(anchor.sum()),reg_rms,reg_pep_rms,d.min(),int((d<2.).sum()),int((d<1.5).sum())))
            enc=prepare(model,xyz,res,chains)
            for t in range(2):
                for ss in SEEDS:
                    if r==l:
                        condition="native" if t==r else "swap"
                        subset=previous.loc[(previous.a==a)&(previous.b==b)&(previous.host==ds[r])&(previous.intervention==condition)&(previous.order==ss)]
                        vals=subset.set_index("represented").loc[ligands,"log_likelihood"].to_numpy()
                    else:
                        cache=build_decoder(model,enc,core_s[t],4,ss)
                        vals=-score(model,cache,ligands)
                    full=up.modelscores(model,xyz,res,chains,n,[core_s[t]+ligands[0]],ss,1)[0]
                    checks.append((a,b,t,r,l,ss,abs(vals[0]+full)))
                    raw.extend((a,b,ds[t],ds[r],ds[l],ss,tet,v) for tet,v in zip(ligands,vals))
        print(a,b,flush=True)
    pd.DataFrame(raw,columns="a b token_domain receptor_geometry ligand_pose order represented log_likelihood".split()).to_csv(out/"pose_scores.csv.gz",index=False)
    pd.DataFrame(diagnostic,columns="a b receptor_geometry ligand_pose n_core_interface_anchors interface_aligned_ca_rmsd_A aligned_ligand_ca_rmsd_A closest_bb_atom_A bb_contacts_below2A bb_contacts_below1p5A".split()).to_csv(out/"pose_geometry_checks.csv",index=False)
    df=pd.DataFrame(checks,columns="a b id_index rec_index pose_index order abs_deviation_nats".split())
    df.to_csv(out/"pose_forward_checks.csv",index=False)
    assert df.abs_deviation_nats.max()<2e-4

if __name__=="__main__":
    main()
