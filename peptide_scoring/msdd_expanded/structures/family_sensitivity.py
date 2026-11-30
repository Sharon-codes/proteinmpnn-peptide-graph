"""Describe receptor domain overlap and a one-row-per-annotated-domain-set sensitivity."""
from pathlib import Path
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import urllib.request
import pandas as pd

from select_structures import CACHE,HERE

def main():
    source=CACHE/"domain.gz"
    url="https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_pfam.tsv.gz"
    subset=HERE/"receptor_domains.csv"
    df=pd.read_csv(HERE/"per_receptor.csv")
    if not subset.exists():
        if not source.exists():
            with urllib.request.urlopen(url,timeout=65) as response:source.write_bytes(response.read())
        chainset={(p.pdb,p.rec,p.rec_uniprot) for p in df.itertuples()}
        with gzip.open(source,"rt") as f:
            version=next(f).strip()
            kept=[]
            for x in csv.DictReader(f,delimiter="\t"):
                if (x["PDB"],x["CHAIN"],x["SP_PRIMARY"]) in chainset:kept.append(x)
        pd.DataFrame(kept).to_csv(subset,index=False)
        (HERE/"domain_source.json").write_text(json.dumps(dict(full_snapshot_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             source_url=url,release=version),indent=2)+"\n")
    pf=pd.read_csv(subset)
    domains=pf.groupby("SP_PRIMARY").PFAM_ID.apply(lambda v:";".join(sorted(set(v))))
    df["pfam_set"]=df.rec_uniprot.map(domains)
    mapped=df.dropna(subset=["pfam_set"]).copy()
    mapped["n_members"]=mapped.groupby("pfam_set").pfam_set.transform("size")
    mapped.sort_values(["pfam_set","rec_uniprot"]).to_csv(HERE/"annotated_domain_sets.csv",index=False)
    rows=[]
    for size in ["all","<48",">=48"]:
        g=mapped if size=="all" else mapped[mapped.seqres_n.lt(48) if size=="<48" else mapped.seqres_n.ge(48)]
        av=g.groupby("pfam_set")[[c for c in df if c.startswith("abs_")]].median()
        rows.append(dict(length=size,receptors=len(g),domain_sets=len(av),**{c:av[c].median() for c in av}))
    pd.DataFrame(rows).to_csv(HERE/"domain_set_sensitivity.csv",index=False)
    print("mapped",len(mapped),"unique domain sets",mapped.pfam_set.nunique(),"individual Pfam IDs",pf.PFAM_ID.nunique())
if __name__=="__main__":main()
