"""Score the two previously measured, covalently matched VEGF-binding monomers."""
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'msdd_expanded/shared'))
from fixed_receptor import controls,prepare,build_decoder,score

PDB_SHA='f4c8a60d27102a78e3b17168da10eea79967b36be7af3f2862cca80304c037ca'
D={'DVA':'V','DAS':'D','DSG':'N','DLY':'K','DPN':'F','DGL':'E','DTR':'W','DAL':'A','DAR':'R',
   'DIL':'I','DHI':'H','DLE':'L','DPR':'P','DGN':'Q','DSN':'S','DTY':'Y'}
ATOM=['N','CA','C','O']


def read(lines,chain,alphabet):
    sequence=''.join(alphabet[w] for l in lines if l.startswith('SEQRES') and l[11]==chain for w in l[19:].split())
    entries={}
    for l in lines:
        if l[:6].strip() not in ['ATOM','HETATM'] or l[21]!=chain:continue
        if l[16] not in ' A' or l[17:20] not in alphabet or l[12:16].strip() not in ATOM:continue
        assert l[26]==' '
        key=(int(l[22:26]),alphabet[l[17:20]])
        entries.setdefault(key,{})[l[12:16].strip()]=[float(l[i:i+8]) for i in (30,38,46)]
    keys=sorted(k for k,v in entries.items() if all(a in v for a in ATOM))
    return sequence,''.join(k[1] for k in keys),np.array([k[0] for k in keys]),np.array([[entries[k][a] for a in ATOM] for k in keys],np.float32)


def infer(q,parent):
    torch.set_num_threads(2)
    path=HERE/'data/7LL9.pdb';assert hashlib.sha256(path.read_bytes()).hexdigest()==PDB_SHA
    lines=path.read_text().splitlines()
    orig=controls.orig; ck=orig.HERE/'vendor/v_48_020.pt';orig.check(ck);orig.check(orig.HERE/'vendor/protein_mpnn_utils.py')
    state=torch.load(ck,weights_only=True,map_location='cpu')
    model=orig.ProteinMPNN(21,128,128,128,k_neighbors=state['num_edges'],augment_eps=0)
    model.load_state_dict(state['model_state_dict']);model.eval()
    raw=[];audit=[]
    for c,rec in [('C','AB'),('D','AB'),('G','EF'),('H','EF')]:
        seq,lig,li,y=read(lines,c,D)
        assert seq==parent and lig==''.join(parent[i-1] for i in li) and {24,32}.issubset(li)
        r=[];rx=[];ri=[];ch=[]
        for j,chain in enumerate(rec,1):
            _,s,ix,x=read(lines,chain,orig.NAMES)
            r.append(s);rx.append(x);ri.append(ix+2000*j);ch.append(np.full(len(s),j))
        r=''.join(r);rx=np.concatenate(rx);ri=np.concatenate(ri);ch=np.concatenate(ch)
        peptides=[''.join(p[i-1] for i in li) for p in q.sequence]
        for z in [14,24,28,32]:
            Y=y[np.flatnonzero(li==z)[0]]
            audit.append([c,rec,z,len(li),','.join(str(v) for v in li),float(np.linalg.norm(Y[1]-rx[:,1],axis=1).min())])
        for frame in ['mirror','deposited']:
            for context in ['bound','isolated','far']:
                rc='' if context=='isolated' else r
                xyz=y.copy() if not rc else np.concatenate([rx,y])
                if context=='far':xyz[:len(r),:,0]+=1000.
                if frame=='mirror':xyz[...,0]*=-1
                ids=li if not rc else np.concatenate([ri,li+6000])
                chains=np.full(len(li),3) if not rc else np.r_[ch,np.full(len(li),3)]
                enc=prepare(model,xyz,ids,chains)
                for order in range(4401,4409):
                    out=score(model,build_decoder(model,enc,rc,len(li),order),peptides)
                    for name,cost in zip(q.compound,out):raw.append([c,rec,frame,context,order,name,cost])
    df=pd.DataFrame(raw,columns=['ligand_copy','vegf_dimer','frame','context','order','compound','nll_nats'])
    return df,pd.DataFrame(audit,columns=['copy','dimer','mutation_site','represented_count','represented_residues','min_receptor_CA_distance_A'])


def main():
    full=pd.read_csv(HERE/'data/measured.csv')
    q=full[full.eligible.eq('yes')]; parent,variant=q.sequence.to_list()
    assert [(i,x,y) for i,(x,y) in enumerate(zip(parent,variant),1) if x!=y]==[(24,'L','V'),(32,'S','R')]
    assert q.sidechain_topology.nunique()==q.terminus.nunique()==1
    df,audit=infer(q,parent)
    df.to_csv(HERE/'scores.csv',index=False)
    audit.to_csv(HERE/'structure_audit.csv',index=False)
    s=df.pivot(index=['ligand_copy','frame','order','compound'],columns='context',values='nll_nats').reset_index()
    s['bound_minus_isolated']=s.bound-s.isolated;s['bound_minus_far']=s.bound-s.far
    costs=['bound','isolated','far','bound_minus_isolated','bound_minus_far']
    d=s.groupby(['ligand_copy','frame','compound'])[costs].mean().unstack()
    result=[]
    for (c,f),row in d.iterrows():
        for m in costs:
            dx=row[m,'RFX-V2a']-row[m,'RFX-V2']
            result.append([c,f,m,dx,dx<0])
    d=pd.DataFrame(result,columns=['copy','frame','metric','variant_minus_parent_nats','same_direction_as_spr'])
    d.to_csv(HERE/'copy_effects.csv',index=False)
    d.groupby(['frame','metric']).agg(mean_delta_nats=('variant_minus_parent_nats','mean'),min_copy=('variant_minus_parent_nats','min'),max_copy=('variant_minus_parent_nats','max'),n_copies_correct=('same_direction_as_spr','sum')).reset_index().to_csv(HERE/'summary.csv',index=False)
    print(pd.read_csv(HERE/'summary.csv').round(3).to_string(index=False))
if __name__=='__main__':main()
