"""Exact-entry membership and initial public release dates for published model templates."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
EXPANDED = HERE.parents[1]
STRESS = EXPANDED.parent / "msdd_stress" / "checkpoints"
sys.path.insert(0, str(STRESS))
import check_training_overlap as reference

SNAPSHOT = "2021-08-02"
FIELDS = ["train_pool", "validation", "test", "filtered"]
BH3 = "2PQK 4QVF 2VM6 6QFM 2M04 5UUL".split()
HLA = "1W72 2GUO 2BCK".split()

def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE / name, index=False)

def get_cohorts():
    natural = pd.read_csv(HERE.parent / "systems.csv")
    return {
        "Natural human interfaces": sorted(set(natural.pdb.str.upper())),
        "MDMX primary": ["7KJN"],
        "MDM2 matched congener": ["7KJM"],
        "MDM2 alanine scans": ["3LNJ", "3IWY"],
        "BH3": BH3,
        "PDZ": pd.read_csv(EXPANDED / "pdz/templates.csv").pdb.tolist(),
        "HLA": HLA,
    }

def get_dates(ids, cache, refresh):
    path = HERE / "release_dates.csv"
    if path.exists() and not refresh:
        records = pd.read_csv(path)
        assert sorted(ids) == sorted(records.pdb)
        return records.set_index("pdb").to_dict("index")
    rows = []
    for pdb in sorted(ids):
        places = [cache / (pdb + ".pdb"), EXPANDED / "bh3" / (pdb + ".pdb"),
                  EXPANDED / "hla" / (pdb + ".pdb"),
                  EXPANDED / "d_variants/inputs/structure" / (pdb + ".pdb"),
                  EXPANDED / "alternative/inputs" / (pdb + ".pdb"),
                  Path("/tmp") / ("msdd_pdz_" + pdb + ".pdb")]
        source = "https://files.rcsb.org/download/" + pdb + ".pdb"
        raw = next((p.read_bytes() for p in places if p.exists()), None)
        if raw is None:
            with urlopen(source,timeout=30) as r:
                raw = r.read()
        lines = raw.decode("ascii").splitlines()
        h = next(l for l in lines if l.startswith("HEADER"))
        rev = next(l for l in lines if l.startswith("REVDAT") and
                   l[7:10].strip() == "1" and l[13:22].strip())
        assert h[62:66].strip().upper() == pdb and rev[23:27].strip().upper() == pdb
        date = lambda d:datetime.strptime(d.strip(), "%d-%b-%y").date().isoformat()
        rows.append(dict(pdb=pdb,deposition=date(h[50:59]),release=date(rev[13:22]),
                         source=source,raw_sha256=sha256(raw).hexdigest(),initial_revision_line=rev.strip()))
    save("release_dates.csv",rows)
    return {r["pdb"]:r for r in rows}

def receptor_probes():
    queries = []
    for pdb in ["7KJN","7KJM"]:
        p = EXPANDED / "d_variants/inputs/structure" / (pdb + ".pdb")
        tokens=[a for line in p.read_text().splitlines() if line.startswith("SEQRES") and line[11]=="A"
                for a in line[19:70].split()]
        seq="".join(reference.NAMES.get(a,"X") for a in tokens)
        start=(len(seq)-60)//2
        fragment=seq[start:start+60]
        assert len(fragment)==60 and "X" not in fragment
        queries.append(dict(pdb=pdb,chain="A",seqres_start=start+1,fragment=fragment))
    return queries

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--index-cache",type=Path,required=True)
    parser.add_argument("--pdb-cache",type=Path,default=Path("/tmp/msdd_human_metadata/pdb"))
    parser.add_argument("--refresh-dates",action="store_true")
    args=parser.parse_args()
    reference.fetch(args.index_cache)
    val,test = [set(map(int,(args.index_cache/f"{s}_clusters.txt").read_text().split())) for s in ("valid","test")]
    assert not (val & test)
    groups=get_cohorts()
    ids = {p for cohort in groups.values() for p in cohort}
    dates=get_dates(ids,args.pdb_cache,args.refresh_dates)
    probes=receptor_probes()
    hits=defaultdict(list)
    chains=defaultdict(list)
    n=0
    with (args.index_cache/"list.csv").open() as f:
        for r in csv.DictReader(f):
            n+=1
            pdb=r["CHAINID"].split("_")[0].upper()
            cluster=int(r["CLUSTER"])
            if float(r["RESOLUTION"])>3.5 or r["DEPOSITION"]>"2030-01-01":split="filtered"
            elif cluster in val:split="validation"
            elif cluster in test:split="test"
            else:split="train_pool"
            if pdb in ids:
                chains[pdb].append(dict(pdb=pdb,index_chain=r["CHAINID"],cluster=cluster,
                                   resolution=r["RESOLUTION"],indexed_deposition=r["DEPOSITION"],split=split))
            if split=="train_pool":
                for q in probes:
                    if q["fragment"] in r["SEQUENCE"]:
                        hits[q["pdb"]].append((pdb,r["CHAINID"],cluster))
    assert n == 555720
    save("exact_chain_rows.csv", [r for p in sorted(ids) for r in chains[p]])
    full={}
    for p in sorted(ids):
        c=Counter(r["split"] for r in chains[p])
        matching=[split for split in FIELDS if c[split]]
        full[p]=dict(pdb=p,matching_rows=sum(c.values()),any_train=int(bool(c["train_pool"])),
                     any_validation=int(bool(c["validation"])),any_test=int(bool(c["test"])),
                     any_filtered=int(bool(c["filtered"])),by_priority=next(iter(matching),"absent"),
                     split_memberships="|".join(matching) or "absent",deposition=dates[p]["deposition"],
                     release=dates[p]["release"],released_after=int(dates[p]["release"]>SNAPSHOT))
    summary=[]
    rows=[]
    for cohort,pdbs in groups.items():
        assert len(set(pdbs))==len(pdbs)
        subset=[full[p] for p in pdbs]
        rows.extend(dict(cohort=cohort,**r) for r in subset)
        summary.append(dict(cohort=cohort,n_unique_pdb=len(pdbs),
            **{key:sum(r["by_priority"]==key for r in subset) for key in FIELDS+["absent"]},
            any_validation=sum(r["any_validation"] for r in subset),
            any_test=sum(r["any_test"] for r in subset),after_snapshot=sum(r["released_after"] for r in subset)))
    save("template_provenance.csv",rows)
    save("cohort_counts.csv",summary)
    for q in probes:
        h=hits[q["pdb"]]
        q.update(eligible_chains=len(h),eligible_PDBs=len({x[0] for x in h}),clusters=" ".join(map(str,sorted({x[2] for x in h}))),
                 examples=" ".join(sorted(x[1] for x in h)[:5]))
    save("receptor_60mer.csv",probes)
    natural = pd.read_csv(HERE.parent/"per_receptor.csv")
    natural["pdb"] = natural.pdb.str.upper()
    natural = natural.merge(pd.DataFrame(full.values())[["pdb","by_priority","released_after","release"]],on="pdb",validate="many_to_one")
    save("natural_interfaces.csv",natural[["pdb","rec_uniprot","seqres_n","release","released_after","by_priority",
             "abs_remote_minus_isolated","abs_remote_gated_minus_isolated"]])
    strata=[]
    for group in ["by_priority","released_after"]:
        for name,sub in natural.groupby(group):
            for k,d in sub.groupby("length_bin"):
                strata.append(dict(group=group,level=name,length_bin=k,n_receptors=len(d),
                       median_abs_remote=d.abs_remote_minus_isolated.median(),min_abs_remote=d.abs_remote_minus_isolated.min(),
                       max_abs_remote=d.abs_remote_minus_isolated.max(),max_abs_gated=d.abs_remote_gated_minus_isolated.max()))
    save("natural_exposure_by_length.csv",strata)
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(probes)[["pdb","eligible_chains","eligible_PDBs"]].to_string(index=False))

if __name__=="__main__":
    main()
