"""Select native human ligand/receptor pairs from a versioned wwPDB/SIFTS/UniProt snapshot."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from urllib.request import urlopen

import numpy as np
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get("MSDD_PDB_METADATA","/tmp/msdd_human_metadata"))
URLS={'seqres.gz':'https://files.rcsb.org/pub/pdb/derived_data/pdb_seqres.txt.gz',
      'uniprot.gz':'https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz',
      'taxonomy.gz':'https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_taxonomy.tsv.gz',
      'entries.idx':'https://files.wwpdb.org/pub/pdb/derived_data/index/entries.idx',
      'human_ref.gz':'https://rest.uniprot.org/uniprotkb/stream?format=fasta&compressed=true&query=%28proteome%3AUP000005640%29%20AND%20%28reviewed%3Atrue%29'}
NAMES=dict(zip("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),"ACDEFGHIKLMNPQRSTVWY"))
ATOMS=("N","CA","C","O")
BANNED=re.compile(r'\b(HLA|MHC|TCR|ANTIGEN PRESENT|ANTIGEN-PRESENT|IMMUNOGLOBULIN|ANTIBODY|NANOBODY|FAB|INFECT|VIRAL|VIRUS|HIV|CORONAVIRUS|HERPES|INFLUENZA|BACTERIAL|TOXIN|T-CELL RECEPTOR|T CELL RECEPTOR|CYTOLYSIN)',re.I)
BINS=((6,12),(13,24),(25,47),(48,65))


def source_files():
    CACHE.mkdir(parents=True,exist_ok=True)
    meta={}
    for name,url in URLS.items():
        p=CACHE/name
        if not p.exists():
            with urlopen(url,timeout=120) as r,p.open("wb") as f:shutil.copyfileobj(r,f)
        meta[name]={"url":url,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                    "bytes":p.stat().st_size}
    (HERE/"metadata_sources.json").write_text(json.dumps(meta,indent=2)+"\n")


def fasta(file):
    key=None; seq=[]
    for line in file:
        if line.startswith(">"):
            if key is not None: yield key,"".join(seq)
            key=line[1:].strip();seq=[]
        else:seq.append(line.strip())
    if key is not None:yield key,''.join(seq)


def candidates():
    totals={}
    with (CACHE/"entries.idx").open(errors="replace") as f:
        next(f);next(f)
        entries={}
        for row in csv.reader(f,delimiter="\t",quoting=csv.QUOTE_NONE):
            if len(row)!=8:continue
            id_,typ,_,title,org,_,res,method=row
            if org.lower().strip()!="homo sapiens" or method.strip()!="X-RAY DIFFRACTION":continue
            if BANNED.search(typ+" "+title):continue
            entries[id_.lower()]=title
    totals['human_only_wwpdb_organism_Xray_title_filter']=len(entries)
    with gzip.open(CACHE/"taxonomy.gz","rt") as f:
        next(f); bad=set();human=set()
        for row in csv.DictReader(f,delimiter="\t"):
            p=row["PDB"]
            if p not in entries:continue
            if row["TAX_ID"]=="9606":human.add((p,row["CHAIN"]))
            else:bad.add(p)
    entries={k:v for k,v in entries.items() if k not in bad}
    totals['also_no_nonhuman_sifts_taxon']=len(entries)
    with gzip.open(CACHE/"human_ref.gz","rt") as f:refs={k.split("|")[1]:s for k,s in fasta(f)}
    ids=defaultdict(set)
    with gzip.open(CACHE/"uniprot.gz","rt") as f:
        next(f)
        for row in csv.DictReader(f,delimiter="\t"):
            key=row["PDB"],row["CHAIN"]
            if key[0] in entries and key in human:ids[key].add(row["SP_PRIMARY"])
    entries_chains=defaultdict(list);reject=set()
    with gzip.open(CACHE/"seqres.gz","rt") as f:
        for h,seq in fasta(f):
            k=h.split(" ",1)[0]
            if "_" not in k:continue
            pp,chain=k.split("_",1)
            if pp not in entries:continue
            key=(pp,chain)
            if "mol:protein" not in h or len(ids[key])!=1 or BANNED.search(h):
                reject.add(pp);continue
            acc=next(iter(ids[key]))
            if acc not in refs:reject.add(pp);continue
            entries_chains[pp].append((chain,acc,seq))
    pairs=[]
    for pp,chs in entries_chains.items():
        if pp in reject:continue
        for pep,accp,seq in chs:
            n=len(seq)
            if not (6<=n<=65 and set(seq)<=set(NAMES.values()) and seq in refs[accp]):continue
            for rec,accr,target in chs:
                if accr==accp or not 66<=len(target)<=420:continue
                b=next(i for i,(lo,hi) in enumerate(BINS) if lo<=n<=hi)
                pairs.append(dict(pdb=pp,rec=rec,pep=pep,rec_uniprot=accr,pep_uniprot=accp,
                                  seqres=seq,seqres_n=n,bin=b))
    totals['metadata_eligible_pairs']=len(pairs)
    totals['metadata_eligible_pdbs']=len({p['pdb'] for p in pairs})
    totals['metadata_eligible_receptors']=len({p['rec_uniprot'] for p in pairs})
    return pairs,totals


def identity_assembly1(lines):
    relevant=False; chainlist=[]; matrix=[]; groups=[]
    for row in lines:
        if not row.startswith("REMARK 350 "):continue
        v=row[10:].strip()
        if v.startswith("BIOMOLECULE:"):
            if relevant:break
            relevant="1" in [t.strip() for t in v.split(":",1)[1].split(",")]
        elif relevant:
            if "APPLY THE FOLLOWING TO CHAINS:" in v:
                chainlist=[s.strip() for s in v.split(":",1)[1].strip(",").split(",")]
            elif "AND CHAINS:" in v:
                chainlist.extend(s.strip() for s in v.split(":",1)[1].strip(",").split(","))
            elif v.startswith("BIOMT"):
                i=int(v[5])-1
                if i==0:matrix=[]
                matrix.append(list(map(float,v.split()[2:6])))
                if i==2 and np.allclose(matrix,np.column_stack([np.eye(3),np.zeros(3)]),atol=1e-6):
                    groups.append(set(chainlist))
    return set().union(*groups) if groups else set()


def parse_chain(lines,ch):
    items={}; seqres=[]
    for l in lines:
        if l.startswith("SEQRES") and l[11]==ch:seqres.extend(l[19:70].split())
        if not l.startswith("ATOM  ") or l[21]!=ch or l[16] not in " A" or l[76:78].strip() in ("H","D"):continue
        v=l[17:20].strip()
        if v not in NAMES:continue
        key=(int(l[22:26]),l[26],v)
        items.setdefault(key,{})[l[12:16].strip()]=[float(l[ix:ix+8]) for ix in (30,38,46)]
    # Insertion-code receptor constructs use an unambiguous positional token offset without collisions.
    # Reject actual insertions for this benchmark rather than incorrectly changing polymer adjacency.
    if any(k[1]!=" " for k in items):raise ValueError("insertion_codes")
    keys=sorted(k for k in items if all(a in items[k] for a in ATOMS))
    if not keys:raise ValueError("no_backbone")
    xyz=np.asarray([[items[k][a] for a in ATOMS] for k in keys],np.float32)
    atoms=np.array([pt for k in keys for pt in items[k].values()],np.float32)
    labels=np.array([i for i,k in enumerate(keys) for _ in items[k]])
    return "".join(NAMES[k[2]] for k in keys),np.array([k[0] for k in keys]),xyz,atoms,labels,seqres


def download(pp):
    f=CACHE/"pdb"/(pp.upper()+".pdb")
    if f.exists():return True
    for attempt in range(2):
        try:
            with urlopen("https://files.rcsb.org/download/"+f.name,timeout=15) as r:data=r.read()
            if not data.startswith(b"HEADER"):continue
            f.write_bytes(data);return True
        except (OSError,ValueError):pass
    return False


def filter_case(p):
    f=CACHE/"pdb"/(p["pdb"].upper()+".pdb")
    if not f.exists():raise ValueError("coordinates_unavailable")
    lines=f.read_text().splitlines()
    if not {p["rec"],p["pep"]}<=identity_assembly1(lines):raise ValueError("outside_identity_assembly1")
    rec,rid,rx,ra,rl,rseq=parse_chain(lines,p["rec"])
    pep,lid,lx,pa,pl,lseq=parse_chain(lines,p["pep"])
    if len(rid)<48:raise ValueError("incomplete_receptor")
    if not all(aa in NAMES for aa in lseq) or "".join(NAMES[aa] for aa in lseq)!=p['seqres']:
        raise ValueError("modified_or_seqres_mismatch")
    if pep!=p["seqres"] or not np.all(np.diff(lid)==1):raise ValueError("incomplete_peptide")
    near,lig=np.where(cdist(ra,pa)<5.0)
    if len(set(rl[near]))<4 or len(set(pl[lig]))<4:raise ValueError("too_few_contacts")
    # Directed ligand centroid to solvent side: translate receptor away from ligand in scoring.
    return dict(**p,rec_resolved=len(rid),pep_resolved=len(lid),rec_contact_residues=len(set(rl[near])),
                pep_contact_residues=len(set(pl[lig])),heavy_contacts_lt5=len(near),
                native_residue_contact_pairs=len(set(zip(rl[near],pl[lig]))),
                native_min_ca_A=float(cdist(rx[:,1],lx[:,1]).min()),
                pdb_file_sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def order_key(p):
    return hashlib.sha256(("/".join(p[k] for k in ["pdb","rec","pep"])+"/MSDD20261130").encode()).hexdigest()


def main():
    source_files()
    pairs,stats=candidates()
    stats['legacy_multichar_chain_pairs_excluded']=sum(len(p["rec"])!=1 or len(p["pep"])!=1 for p in pairs)
    pairs=[p for p in pairs if len(p["rec"])==len(p["pep"])==1]
    pairs.sort(key=order_key)
    groups=[[p for p in pairs if p["bin"]==b] for b in range(len(BINS))]
    print(stats,[(len(g),len({p["rec_uniprot"] for p in g})) for g in groups],flush=True)
    (CACHE/"pdb").mkdir(exist_ok=True)
    (HERE/"coordinates").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=14) as pool:
        available=dict(zip(sorted({p['pdb'] for p in pairs}),pool.map(download,sorted({p['pdb'] for p in pairs}))))
    print("Coordinate downloads",Counter(available.values()),flush=True)
    selected=[];audit=[];done=set(); pos=[0]*4; bybin=[0]*4
    # Equal allocation; examine long bins first while allocating distinct receptor accessions.
    # A file fetch may be prefetched for several pairs but filters are always applied in fixed order.
    for target in [25,100]:
        while len(selected)<100:
            batch=[]
            for b in [3,2,1,0]:
                if bybin[b]>=target: continue
                while pos[b]<len(groups[b]) and len([x for x in batch if x["bin"]==b])<5:
                    p=groups[b][pos[b]];pos[b]+=1
                    if p["rec_uniprot"] in done: continue
                    batch.append(p)
            if not batch:break
            for p in batch:
                if len(selected)>=100 or p["rec_uniprot"] in done or bybin[p["bin"]]>=target:continue
                try:row=filter_case(p)
                except (ValueError,KeyError) as e:
                    audit.append(dict(**p,status=str(e)));continue
                selected.append(row);done.add(p["rec_uniprot"]);bybin[p["bin"]]+=1
                audit.append(dict(**p,status="selected"))
                pdb=p["pdb"].upper()+".pdb"; targetpath=HERE/"coordinates"/(pdb+".gz")
                # Use mtime=0 for deterministic gzip transport.
                targetpath.write_bytes(gzip.compress((CACHE/"pdb"/pdb).read_bytes(),compresslevel=6,mtime=0))
            print("selected",len(selected),bybin,flush=True)
            for fname,rows in [("systems.csv",selected),("attrition.csv",audit)]:
                if rows:
                    with (HERE/fname).open("w",newline="") as out:
                        w=csv.DictWriter(out,rows[0]);w.writeheader();w.writerows(rows)
    stats['bin_names']={str(b):list(pair) for b,pair in enumerate(BINS)}
    stats['pair_filter_status_counts']=dict(Counter(p["status"] for p in audit))
    stats['selected_by_bin']=bybin
    stats['selected_distinct_ligand_sequences']=len(set(p["seqres"] for p in selected))
    stats['selected_unique_receptors']=len(done)
    (HERE/"attrition_summary.json").write_text(json.dumps(stats,indent=2)+"\n")

if __name__=="__main__":
    main()
