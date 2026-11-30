"""Exploratory same-count shuffled-site control (128 BIM variants, two targets, 19 shuffles)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from assay import BH3,HERE,bh,cache,original,apply_graph_mask,mask_alone
from counts import graph


def main():
    net=original.frozen()
    inp=pd.read_csv(BH3/"subset_4401_4402_predictions.csv.gz")
    out=[]
    for target in ["BCLXL","MCL1"]:
        sub=inp[(inp.bg=="B")&(inp.target==target)]
        rt,ri,rx,li,lx,stop,path=bh.fixture("B",target)
        pep=sub.seq22.str.slice(2,stop).tolist()
        L=len(li)
        solo=graph(net,lx)
        combined=graph(net,np.concatenate([rx,lx]))[len(rt):]
        counts=(combined>=len(rt)).sum(1)
        rng=np.random.default_rng(234864) # shared permutations across homologous aligned ligand sites
        for run in range(20):
            retain=counts if run==0 else rng.permutation(counts)
            mask=np.zeros((L,L),dtype=bool)
            for i in range(L):
                mask[i,solo[i,:retain[i]]]=True
            with apply_graph_mask(net,mask_alone(mask)):
                enc=cache.precompute(net,lx,li,np.ones(L,int))
                per=[]
                for seed in [4401,4402]:
                    dec=cache.build_decoder(net,enc,"",L,seed)
                    per.append(cache.score(net,dec,pep,32))
            shift=np.mean(per,axis=0)-sub.alone.to_numpy()
            if run==0:
                orig=pd.read_csv(HERE/"bh3_assay_effects.csv.gz")
                expected=orig[(orig.bg=="B")&(orig.target==target)].set_index("seq22").loc[sub.seq22].blocked_minus_alone
                assert abs(shift-expected.to_numpy()).max() < 3e-5
            out.append(dict(target=target,run=run,kind="native" if run==0 else "permuted_counts",
                            rho=spearmanr(sub.energy,shift).statistic,
                            edge_count=int(mask.sum()), per_position_counts=" ".join(map(str,retain))))
    pd.DataFrame(out).to_csv(HERE/"shuffled_counts.csv",index=False)


if __name__=="__main__": main()
