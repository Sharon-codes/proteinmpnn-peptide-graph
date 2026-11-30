"""Reconstruct human natural-motif assay data and geometry from public deposits."""
import argparse
import hashlib
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
XLSX_URL = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC9482650.2/41467_2022_33018_MOESM4_ESM.xlsx'
XLSX_SHA = 'ada912921164f0a79630c6a714b9ff264a7217ad3e646153ef498eb456206795'
NAMES = dict(zip('ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split(),'ACDEFGHIKLMNPQRSTVWY'))
ATOMS = ['N','CA','C','O']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(path, url):
    if not path.exists():
        with urllib.request.urlopen(url,timeout=60) as response:
            path.write_bytes(response.read())
    return path


def assay(path, domains):
    assert digest(path)==XLSX_SHA
    book=openpyxl.load_workbook(path,read_only=True,data_only=True)
    motifs=list(book['DMI map'].iter_rows(min_row=2,min_col=1,max_col=3,values_only=True))
    human={m for cl,_,m in motifs if m and not str(cl).startswith('Viral,')}
    assert len(human)==424
    worksheet=book['PDZ-PBM interactome']
    rows=worksheet.iter_rows(max_col=36,values_only=True)
    header=next(rows)
    selected=[]; exclusions={}; eligible=set()
    for row in rows:
        r=dict(zip(header,row))
        motif=r['PBM']; seq=r['natural_10mer']
        if motif not in human: continue
        label=r['peptide']
        match=re.fullmatch(r'(?i:biotin-(?:ado-ado|ttds|ahx))-([ACDEFGHIKLMNPQRSTVWY]{10})',label or '')
        if (not match or match[1]!=seq or seq!=r['peptide_10mer']):
            exclusions[motif]=str(label)
            continue
        eligible.add(motif)
        if r['PDZ'] not in domains: continue
        if r['FP_aver_uM'] is not None:
            assert isinstance(r['FP_aver_uM'],(int,float)) and r['FP_aver_uM']>=0
        selected.append(dict(domain=r['PDZ'],motif=motif,accession=r['PBM_uniprot'],sequence=seq,
            conjugate=label,composite_pKd=r['COMP_neglogKd'],method=r['COMP_method'],
            measured_methods=r['source'],fp_kd_uM=r['FP_aver_uM'],fp_sd_uM=r['FP_stdev_uM'],
            dapf_pKd=r['DAPF_neglogKd'],sapf_pKd=r['SAPF_neglogKd'],calip_pKd=r['CALIP_neglogKd']))
    d=pd.DataFrame(selected).sort_values(['domain','motif'])
    assert not d.duplicated(['domain','motif']).any()
    # Retain modeled input and call availability separately from numerical assay outcomes.
    d[['domain','motif','accession','sequence']].to_csv(DATA/'score_inputs.csv',index=False)
    d.to_csv(DATA/'human_assays.csv',index=False)
    (DATA/'filter_audit.json').write_text(json.dumps(dict(human_library_ids=len(human),eligible=len(eligible),
        excluded_human_motifs=exclusions,workbook_sha256=XLSX_SHA,source=XLSX_URL),indent=2))


def geometry(path,t):
    chains=defaultdict(dict)
    for line in path.read_text().splitlines():
        if line.startswith('ENDMDL'): break
        if not line.startswith('ATOM') or line[16] not in ' A' or line[26]!=' ': continue
        name=line[17:20]; atom=line[12:16].strip()
        if name not in NAMES or atom not in ATOMS: continue
        ch=line[21]; rid=int(line[22:26])
        atoms=chains[ch].setdefault((rid,NAMES[name]),{})
        atoms[atom]=[float(line[s:s+8]) for s in (30,38,46)]
    def get(ch,start,end):
        res=sorted((k,a) for k,a in chains[ch].items() if start<=k[0]<=end and all(s in a for s in ATOMS))
        return ''.join(k[1] for k,_ in res),np.array([k[0] for k,_ in res]),np.array([[a[s] for s in ATOMS] for _,a in res],dtype=np.float32)
    ends=list(map(int,str(t.ends).split('/')))
    if len(ends)==1: ends*=len(t.ligand_chains)
    candidates=[]
    for rch in t.receptor_chains:
        rec,ri,rx=get(rch,t.receptor_first,t.receptor_last)
        for lch,end in zip(t.ligand_chains,ends):
            pep,li,lx=get(lch,end-t.representation+1,end)
            if len(pep)!=t.representation or np.any(np.diff(li)!=1):continue
            dist=np.linalg.norm(rx[:,1,None]-lx[None,-3:,1],axis=-1)
            contacts=int((dist<8).sum())
            candidates.append(((-contacts,round(float(dist.min()),5),rch,lch),rec,ri,rx,pep,li,lx))
    key,rec,ri,rx,pep,li,lx=min(candidates,key=lambda t:t[0])
    assert -key[0]>=6,(t.pdb,key)
    return key,rec,ri,rx,pep,li,lx


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=HERE/'public_cache')
    args=p.parse_args();args.cache.mkdir(exist_ok=True,parents=True);DATA.mkdir(exist_ok=True)
    templates=pd.read_csv(HERE/'templates.csv')
    x=fetch(args.cache/'msdd_pdz_complete.xlsx',XLSX_URL)
    assay(x,set(templates.domain))
    manifest_path=DATA/"structure_audit.csv"
    expected=(pd.read_csv(manifest_path).set_index("pdb")["source_sha256"].to_dict()
              if manifest_path.exists() else {})
    manifests=[]
    for t in templates.itertuples():
        path=fetch(args.cache/f'msdd_pdz_{t.pdb}.pdb',f'https://files.rcsb.org/download/{t.pdb}.pdb')
        if t.pdb in expected and digest(path)!=expected[t.pdb]:
            raise ValueError(f"Coordinate source hash changed for {t.pdb}")
        key,rec,ri,rx,pep,li,lx=geometry(path,t)
        np.savez_compressed(DATA/f'{t.pdb}.npz',receptor=rec,ri=ri,rx=rx,peptide=pep,li=li,lx=lx)
        manifests.append(dict(domain=t.domain,pdb=t.pdb,source=f'https://files.rcsb.org/download/{t.pdb}.pdb',
            source_sha256=digest(path),receptor_chain=key[2],ligand_chain=key[3],terminal_3_ca_pairs_lt8A=-key[0],
            min_terminal_3_ca_distance_A=key[1],deposited_segment=pep,receptor_residues=len(rec),ligand_start=li[0],ligand_end=li[-1]))
    pd.DataFrame(manifests).to_csv(DATA/'structure_audit.csv',index=False)

if __name__=='__main__': main()
