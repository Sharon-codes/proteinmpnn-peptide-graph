"""Score only assayed natural motifs on fixed deposited structures, without labels."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'shared'))
from fixed_receptor import controls, prepare, build_decoder, score
SEEDS = (4401,4402,4403,4404)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    upstream=controls.orig
    ckpt=upstream.HERE/'vendor/v_48_020.pt'
    upstream.check(ckpt);upstream.check(upstream.HERE/'vendor/protein_mpnn_utils.py')
    st=torch.load(ckpt,map_location='cpu',weights_only=True)
    model=upstream.ProteinMPNN(21,128,128,128,k_neighbors=st['num_edges'],augment_eps=0.)
    model.load_state_dict(st['model_state_dict']);model.eval()
    table=pd.read_csv(HERE/'data/score_inputs.csv')
    results=[]
    for t in pd.read_csv(HERE/'templates.csv').itertuples():
        geom=np.load(HERE/f'data/{t.pdb}.npz')
        r=str(geom['receptor']); x,ids=geom['rx'],geom['ri']
        for k in sorted(set([4,t.representation]),reverse=True):
            y=geom['lx'][-k:]; li=geom['li'][-k:]
            seqs=sorted(set(table.loc[table.domain.eq(t.domain),'sequence'].str[-k:]))
            if not seqs:continue
            for ctx in ('complex','isolated','distant'):
                receptor='' if ctx=='isolated' else r
                coords=y if ctx=='isolated' else np.concatenate([x,y])
                if ctx=='distant': coords[:len(x),:,0]+=1000.
                res_ids=li if ctx=='isolated' else np.concatenate([ids,li+2000])
                ch=np.repeat([1,2],[len(receptor),k])
                encoded=prepare(model,coords,res_ids,ch)
                for seed in SEEDS:
                    cache=build_decoder(model,encoded,receptor,k,seed)
                    costs=score(model,cache,seqs,batch_size=32)
                    results.extend((t.domain,k,s,seed,ctx,float(cost)) for s,cost in zip(seqs,costs))
            print(t.domain,k,len(seqs),flush=True)
    pd.DataFrame(results,columns=['domain','positions','represented','order','context','nll_nats']).to_csv(HERE/'scores.csv.gz',index=False)

if __name__=='__main__':main()
