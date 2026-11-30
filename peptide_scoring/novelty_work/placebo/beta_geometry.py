"""Read two previously deposited Scribble–beta-PIX complexes using the original template-selection rule."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.util
import pandas as pd

HERE=Path(__file__).resolve().parent
FILE=HERE.parents[1]/"msdd_expanded/pdz/prepare.py"
spec=importlib.util.spec_from_file_location("pdz_preparation",FILE)
prepare=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

def beta_templates():
    templates={}
    log=[]
    for domain,pdb,rc,start,end,lc,term in [
        ("SCRIB_1","5VWK","ABCD",700,816,"EFGH",163),
        ("SCRIB_3","5VWI","AB",12,102,"CD",17)]:
        opt=SimpleNamespace(pdb=pdb,receptor_chains=rc,receptor_first=start,receptor_last=end,
                            ligand_chains=lc,ends=term,representation=4)
        path=HERE/(pdb+".pdb")
        key,r,ri,rx,p,li,lx=prepare.geometry(path,opt)
        templates[domain]=dict(receptor=r,ri=ri,rx=rx,peptide=p,li=li,lx=lx)
        log.append(dict(domain=domain,pdb=pdb,receptor_chain=key[2],ligand_chain=key[3],
                     terminal_tetramer=p,receptor_residues=len(r),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     source=f"https://files.rcsb.org/download/{pdb}.pdb"))
    pd.DataFrame(log).to_csv(HERE/"betapix/structure_manifest.csv",index=False)
    return templates
