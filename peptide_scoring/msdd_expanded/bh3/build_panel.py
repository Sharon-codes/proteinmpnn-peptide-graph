"""Rebuild deposited SORTCERY assays and select an affinity-blind paired benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

HERE = Path(__file__).resolve().parent
COMMIT = "207178f5e2c5d8965df18a0ec282646d07af2292"
URL = f"https://raw.githubusercontent.com/KeatingLab/sortcery_design/{COMMIT}/csv"
FILES = {"MCL1": "m1", "BCLXL": "x1", "BFL1": "f100"}
PARENTS = {"B": "GRPEIWIAQELRRIGDEFNAYY", "P": "GQWAREIGAQLRRMADDLNAQY"}
FIXTURES = {("B","MCL1"):"2PQK", ("B","BCLXL"):"4QVF", ("B","BFL1"):"2VM6",
            ("P","MCL1"):"6QFM", ("P","BCLXL"):"2M04", ("P","BFL1"):"5UUL"}
def id_hash(s):
    return hashlib.sha256(("MSDD-SORTCERY-2026-01|"+s).encode()).hexdigest()

def build(src):
    src.mkdir(exist_ok=True,parents=True)
    records, provenance = [], {}
    for target,file in FILES.items():
        for rep,short in enumerate((file,file+"r"),1):
            path=src/(short+".csv")
            if not path.exists():
                urlretrieve(f"{URL}/{path.name}",path)
            data=pd.read_csv(path)
            provenance[short]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"url":f"{URL}/{path.name}","rows":len(data)}
            assert data[short+"_isUnimodal"].all() and not data[short+"_isOneHitWonder"].any()
            assert data.protein.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{22}").all()
            assert data.seq.is_unique and not data[short+"_energy"].isna().any()
            entry=data[["protein","bg","seq","source",short+"_energy"]].copy()
            entry.columns=["seq22","bg","dna","library","energy"]
            entry["target"],entry["rep"]=target,rep
            records.append(entry)
    rows=pd.concat(records,ignore_index=True)
    raw=rows.drop(columns="dna").copy()
    raw["dna_sha256"]=[hashlib.sha256(s.encode()).hexdigest() for s in rows.dna]
    (HERE/"source").mkdir(exist_ok=True)
    raw.to_csv(HERE/"source/replicate_observations.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    assert rows.groupby("seq22").bg.nunique().max()==1
    assert rows.groupby("seq22").library.nunique().max()==1
    # Use separate replicate means. Synonymous DNA barcodes in a replicate have equal weight.
    rep=rows.groupby(["seq22","bg","target","rep"]).energy.agg(["mean","size"])
    wide=rep.unstack("rep")
    wide.columns=[f"rep{n}_{col}" for col,n in wide.columns]
    wide["energy"]=wide[["rep1_mean","rep2_mean"]].mean(axis=1)
    full=wide.reset_index().merge(rows[["seq22","library"]].drop_duplicates(),on="seq22",validate="many_to_one")
    full["compatible"]=(full.bg=="B")|full.seq22.str.endswith("AQY")
    full["n_targets"]=full.groupby("seq22").target.transform("nunique")
    full["hash"]=full.seq22.map(id_hash)
    eligible=full[full.compatible & (full.n_targets==3)].drop_duplicates("seq22")
    sel=eligible.sort_values("hash").groupby("bg").head(128)
    assert len(sel)==256 and sel.bg.value_counts().min()==128
    full["test"]=full.seq22.isin(sel.seq22)
    full.sort_values(["target","bg","seq22"]).to_csv(HERE/"assays.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    full.loc[full.test,["seq22","bg","hash"]].drop_duplicates().sort_values(["bg","hash"]).to_csv(HERE/"test_sequences.csv",index=False)
    coverage=full.groupby(["target","bg"]).agg(assayed=("seq22","size"),compatible=("compatible","sum"),test=("test","sum")).reset_index()
    coverage.to_csv(HERE/"coverage.csv",index=False)
    summary={"commit":COMMIT,"raw":provenance,"n_aa_union":full.seq22.nunique(),
             "n_aa_three_targets":full.loc[full.n_targets==3,"seq22"].nunique(),
             "paired_eligible":eligible.bg.value_counts().to_dict(),
             "n_synonymous_extra_observations":len(rows)-len(rep),"n_assay_target_pairs":len(full)}
    (HERE/"source_manifest.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(coverage.to_string(index=False),summary["paired_eligible"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=HERE/"source")
    build(p.parse_args().source)
