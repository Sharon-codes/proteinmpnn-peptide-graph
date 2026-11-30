"""Score the measured Liao beta-OH panel on the primary bound 7KJN omega backbone."""
import sys,time,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
import score_variants as base
from frozen_cache import precompute,build_decoder,score
from extract_liao import BETA

HERE=Path(__file__).resolve().parent
def run():
    p=HERE/"inputs/structure/7KJN.pdb"
    # Immutable deposited binary revision, compared with a second download.
    expected=json.loads((HERE/"inputs/liao_structure_hashes.json").read_text())
    base.EXPECTED_SHA[p.name]=expected[p.name]
    aa,ids,txyz=base.read_backbone(p,"A",base.NAMES)
    mapping=dict(base.D_NAMES,DVA="V",D0C="F")
    seq,lid,lxyz=base.read_backbone(p,"B",mapping)
    assert seq=="EFWYVEFEKLLR" and lid.tolist()==list(range(1,13))
    def repair(seq,ids):
        data=list(seq)
        for pos,res in [(68,"Q"),(69,"Q"),(70,"E")]:
            idx=ids.tolist().index(pos)
            assert seq[idx]=="A"
            data[idx]=res
        return "".join(data)
    wt=repair(aa,ids)
    t=pd.read_csv(HERE/"inputs/Liao_tableS1.csv")
    t=t[t.status.isin(["FP_ratio","FP_NB","SPR_ratio"])]
    seqs=[BETA]+list(t.sequence)
    variants=["parent"]+list(t.variant)
    assert len(seqs)==185 and len(set(seqs))==185
    base.check(HERE/"inputs/model/v_48_020.pt");base.check(HERE/"inputs/model/protein_mpnn_utils.py")
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    state=torch.load(HERE/"inputs/model/v_48_020.pt",weights_only=True,map_location="cpu")
    model=base.ProteinMPNN(num_letters=21,node_features=128,edge_features=128,hidden_dim=128,num_encoder_layers=3,
                          num_decoder_layers=3,k_neighbors=state["num_edges"],augment_eps=0.)
    model.load_state_dict(state["model_state_dict"]);model.eval()
    rows=[];checks=[];start=time.monotonic()
    for context in ["near","alone","remote"]:
        bound=context!="alone"
        geometry=np.concatenate([txyz+(np.array([1000,0,0],dtype=np.float32) if context=="remote" else 0),lxyz]) if bound else lxyz
        numbers=np.r_[ids,lid+200] if bound else lid
        chains=np.repeat([1,2],[len(ids),len(lid)]) if bound else np.ones(len(lid),dtype=int)
        for frame in ["mirror","native"]:
            xyz=geometry.copy()
            if frame=="mirror":xyz[...,0]*=-1
            enc=precompute(model,xyz,numbers,chains)
            labels=[("deposited",aa),("WT_restored",wt)] if bound else [("no_receptor","")]
            for version,receptor in labels:
                for seed in base.SEEDS:
                    cache=build_decoder(model,enc,receptor,12,seed)
                    values=score(model,cache,seqs,32)
                    if seed==base.SEEDS[0]:
                        idx=[0,1,47,110,184]
                        direct=base.modelscores(model,xyz,numbers,chains,len(receptor),[receptor+seqs[i] for i in idx],seed,5)
                        diff=float(np.max(abs(values[idx]-direct)))
                        assert diff<1.e-4
                        checks.append(dict(context=context,frame=frame,receptor=version,max_absolute_error=diff))
                    rows.extend(dict(variant=v,context=context,frame=frame,receptor=version,seed=seed,
                                     nll=float(x),delta_nll=float(x-values[0])) for v,x in zip(variants,values))
                print("finished",context,frame,version,flush=True)
                pd.DataFrame(rows).to_csv(HERE/"outputs/liao_raw.csv.gz",index=False)
    assert len(rows)==len(seqs)*10*8
    pd.DataFrame(checks).to_csv(HERE/"outputs/liao_cache_checks.csv",index=False)
    (HERE/"outputs/liao_execution.json").write_text(json.dumps(dict(seconds=time.monotonic()-start,
             n_scores=len(rows),n_inputs=len(seqs),torch=torch.__version__,seeds=base.SEEDS,
             cutoff_remote_A=1000,checkpoint=base.EXPECTED_SHA['v_48_020.pt']),indent=2))
if __name__=="__main__":
    run()
