"""Summarize the fixed bound-graph test by first public PDB release."""
import csv
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[2]
work = root / "peptide_scoring"
with (work / "msdd_expanded/structures/exposure/natural_interfaces.csv").open() as f:
    exposure = {(row["pdb"].upper(), row["rec_uniprot"]): row for row in csv.DictReader(f)}
groups = {0: [], 1: []}
with (work / "novelty_work/ordering/structure_effects.csv").open() as f:
    for row in csv.DictReader(f):
        if row["pose"] == "bound":
            key = row["pdb"].upper(), row["receptor"]
            group = int(exposure[key]["released_after"])
            groups[group].append(row)
assert sum(map(len, groups.values())) == len(exposure) == 66

with Path(__file__).with_name("summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["released_after_index", "receptors", "depositions", "affected", "long_ligands",
                     "median_abs_effect_nats_per_residue"])
    for group, rows in groups.items():
        absolute = [abs(float(x["edge_effect"])) for x in rows]
        writer.writerow([group, len(rows), len({x["pdb"] for x in rows}),
                         sum(x > 1e-5 for x in absolute), sum(int(x["length"]) >= 48 for x in rows),
                         median(absolute)])
