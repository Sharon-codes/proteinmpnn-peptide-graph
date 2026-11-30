"""Check exact assay structures and two predeclared receptor-domain 60-mers in published index."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import io
from pathlib import Path
import shutil
import tarfile
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
OUT = HERE/"training_overlap"
BASE = "https://files.ipd.uw.edu/pub/training_sets/"
HASHES = {
    "list.csv":"1187c06a0d1e129b299afff58ca252c065625f81bf7af440b0a27d32eedf09ac",
    "valid_clusters.txt":"3251fa289cb61ce156e7ff70aad04f473a636380f958172e435a7de18d13cdb8",
    "test_clusters.txt":"65283644818191a5c718d3a3a2688d064fc243857e91a815c18c70bebba9658a"}
PDBS = "2PQK 3IWY 3LNJ 3TPX 4GLN 5HHC 6KZU 8F0Z 8F10 8F12 8F13 8F14 8F15 8F16 8F17".split()
NAMES = dict(zip("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(), "ACDEFGHIKLMNPQRSTVWY"))


def dump(name, rows):
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def fetch(cache):
    cache.mkdir(parents=True,exist_ok=True)
    if not (cache/"list.csv").exists():
        with urlopen(BASE+"pdb_2021aug02/list.csv",timeout=60) as inp, (cache/"list.csv").open("wb") as f:
            shutil.copyfileobj(inp,f)
    if not all((cache/name).exists() for name in ("valid_clusters.txt","test_clusters.txt")):
        request=Request(BASE+"pdb_2021aug02.tar.gz",headers={"Range":"bytes=0-131071"})
        with urlopen(request,timeout=60) as inp:
            prefix=inp.read(131072)
        with tarfile.open(fileobj=io.BytesIO(prefix),mode="r|gz") as archive:
            for entry in archive:
                if entry.name.endswith("clusters.txt"):
                    (cache/Path(entry.name).name).write_bytes(archive.extractfile(entry).read())
                if entry.name.endswith("list.csv"):break
    for name, expected in HASHES.items():
        with (cache/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError(f"Data version mismatch {name}")


def probes():
    # Choose centered contiguous 60 residues from receptor chain A's full SEQRES.
    # These representative post-2021 structures are declared before index searching.
    rows=[]
    for pdb,target in [("8F10","MDM2"),("8F14","CHIP")]:
        src=OUT/(pdb+"_A_SEQRES.txt")
        aa=[a for l in src.read_text().splitlines() for a in l[19:70].split()]
        seq="".join(NAMES.get(a,"X") for a in aa)
        start=(len(seq)-60)//2
        fragment=seq[start:start+60]
        assert len(fragment)==60 and "X" not in fragment
        rows.append(dict(target=target,query_structure=pdb,one_based_SEQRES_start=start+1,length=60,fragment=fragment))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    cache=parser.parse_args().cache
    fetch(cache)
    v,t=[set(map(int,(cache/f"{fold}_clusters.txt").read_text().split())) for fold in ["valid","test"]]
    assert not (v&t)
    db=probes()
    exact=defaultdict(list)
    domains=defaultdict(list)
    with (cache/"list.csv").open() as f:
        for r in csv.DictReader(f):
            pdb=r["CHAINID"].split("_")[0].upper()
            cluster=int(r["CLUSTER"])
            if float(r["RESOLUTION"])>3.5 or r["DEPOSITION"]>"2030-01-01":part="ineligible"
            elif cluster in v:part="validation"
            elif cluster in t:part="test"
            else:part="train_pool"
            if pdb in PDBS:
                exact[pdb].append(dict(PDB_ID=pdb,chain_id=r["CHAINID"],deposition=r["DEPOSITION"],
                    resolution=float(r["RESOLUTION"]),cluster=cluster,assignment=part))
            for query in db:
                if query["fragment"] in r["SEQUENCE"]:
                    domains[query["target"]].append((pdb,r["CHAINID"],cluster,part))
    found=[r for pdb in PDBS for r in exact[pdb]]
    dump("matched_chain_identifiers.csv", found)
    dump("structure_coverage.csv",[dict(PDB_ID=pdb,matching_chains=len(exact[pdb]),
         training_pool_chains=sum(r["assignment"]=="train_pool" for r in exact[pdb])) for pdb in PDBS])
    for q in db:
        matches=[m for m in domains[q["target"]] if m[3]=="train_pool"]
        q.update(training_pool_chains=len(matches), training_pool_PDBs=len({m[0] for m in matches}),
                 training_pool_clusters=";".join(map(str,sorted({m[2] for m in matches}))),
                 example_chain_ids=";".join(m[1] for m in sorted(matches)[:6]))
    dump("receptor_fragment_matches.csv", db)


if __name__=="__main__":
    main()
