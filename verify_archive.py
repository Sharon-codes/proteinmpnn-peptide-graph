"""Verify content and table-level outputs; no torch import or network connection needed."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "peptide_scoring"
EXTRA = ROOT / "jmgm_work"
def sha(data):
    return hashlib.sha256(data).hexdigest()
def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as handle:
        return list(csv.DictReader(handle))
def close(a, b):
    return abs(float(a) - float(b)) < 1e-8
def run(*args):
    subprocess.run([sys.executable, '-B', *map(str, args)], cwd=ROOT, check=True)

def check_manifest():
    lines = (ROOT / "SHA256SUMS.txt").read_text().splitlines()
    for line in lines:
        expected, rel = line.split("  ", 1)
        if sha((ROOT / rel).read_bytes()) != expected:
            raise ValueError(f"Hash mismatch: {rel}")
    print(f"Validated SHA-256 for {len(lines)} payload files.", flush=True)

def verify():
    structures = DATA / "msdd_expanded/structures"
    roster = rows(structures / "systems.csv")
    assert len(roster) == len({r["rec_uniprot"] for r in roster}) == 66
    coordinates = {}
    for row in roster:
        name = row["pdb"].upper()
        if name not in coordinates:
            with gzip.open(structures / "coordinates" / (name+".pdb.gz"), "rb") as handle:
                coordinates[name] = sha(handle.read())
        assert coordinates[name] == row["pdb_file_sha256"]
    assert len(coordinates) == 64
    exposure = structures / "exposure"
    matched = {r["pdb"] for r in rows(exposure / "exact_chain_rows.csv") if r["split"] == "train_pool"}
    assert len(set(coordinates) & matched) == 49
    natural = rows(exposure / "natural_interfaces.csv")
    assert len(natural) == 66 and sum(r["by_priority"] == "train_pool" for r in natural) == 51
    release_by_receptor = {r["rec_uniprot"]: int(r["released_after"]) for r in natural}
    ordering = DATA / "novelty_work/ordering"
    primary = rows(ordering / "structure_scores.csv")
    assert len(primary)==264
    assert max(abs(float(r["blocked"])-float(r["peptide_only_replay"])) for r in primary) < 7.2e-7
    bound = [r for r in primary if r["pose"]=="bound"]
    by_acc = {}
    for r in bound:
        by_acc.setdefault(r["receptor"], []).append(float(r["blocked"])-float(r["isolated"]))
    assert len(by_acc)==66 and all(len(v)==2 for v in by_acc.values())
    delta = [abs(statistics.mean(v)) for v in by_acc.values()]
    assert sum(v>1e-5 for v in delta)==58 and sum(v>0.01 for v in delta)==43
    release = {int(r["released_after_index"]): r for r in rows(EXTRA / "release_date/summary.csv")}
    for group, denom, numerator in [(0,55,51), (1,11,7)]:
        group_acc = [acc for acc,v in release_by_receptor.items() if v == group]
        assert len(group_acc) == denom == int(release[group]["receptors"])
        assert sum(abs(statistics.mean(by_acc[acc]))>1e-5 for acc in group_acc) == numerator == int(release[group]["affected"])
    print("Verified training-pool membership for 49 of 64 distinct depositions and date-stratified effects in 51/55 and 7/11 receptor rows.", flush=True)
    from scipy.stats import spearmanr
    all_assays = rows(ordering / "all_bh3_effects.csv.gz")
    strata = rows(ordering / "confirmation_summary.csv")
    for row in strata:
        tag = "True" if row["split"] == "exploration" else "False"
        group = [r for r in all_assays if r["panel"]==row["panel"] and r["test"]==tag]
        expected_n = (128 if tag=="True" else (1146 if row["panel"].startswith("B_") else 206))
        assert len(group)==len({r["seq22"] for r in group})==int(row["n"])==expected_n
        rho = spearmanr([float(r["energy"]) for r in group], [float(r["blocked_minus_alone"]) for r in group]).statistic
        assert close(rho, row["blocked_minus_alone"])
    assert len(strata)==12
    print("Verified all three measured BH3 receptor strata for both BIM and PUMA in both sequence splits.", flush=True)
    lens = {r["rec_uniprot"]:int(r["seqres_n"]) for r in roster}
    assert sum(length>=48 for length in lens.values())==8
    print("Verified 64 accession-linked coordinate hashes and the archived two-pose replay.", flush=True)
    for scope in ("", "betapix"):
        pose = DATA / "novelty_work/placebo" / scope
        pairs = rows(pose / "pose_control_pairs.csv")
        macro = {r["component"]:float(r["macro_rho_or_difference"]) for r in rows(pose / "pose_control_macro.csv")}
        for label in ("raw_native","raw_pose_aa","raw_pose_bb","common_pose_a","common_pose_b"):
            select = [float(r["rho_observed"]) for r in pairs if r["component"]==label]
            assert len(select)==(1 if scope else 3) and close(statistics.mean(select), macro[label])
        assert close(statistics.mean([macro["raw_pose_aa"],macro["raw_pose_bb"]]),macro["mean_fixed_native_receivers"])
        assert close(statistics.mean([macro["common_pose_a"],macro["common_pose_b"]]),macro["mean_common_poses"])
    print("Verified reciprocal Scribble contrasts for both template sets.", flush=True)
    run(EXTRA/"checkpoints/verify.py", "--base", DATA)
    run(EXTRA/"figures/verify_figures.py", "--data-root", DATA)
    run(DATA/"novelty_work/topchoices/verify.py")
    run(EXTRA/"round2/check_revision.py", "--root", ROOT)

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument('--hashes-only',action='store_true')
    opts=arg.parse_args()
    check_manifest()
    if not opts.hashes_only: verify()
