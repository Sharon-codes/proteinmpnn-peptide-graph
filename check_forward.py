"""Rescore one short and one long receptor against the archived primary observations."""
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"peptide_scoring"
sys.path.insert(0, str(DATA/"novelty_work/ordering"))
from score import original, score_one, STRUCTURES

def main():
    roster=pd.read_csv(STRUCTURES/"systems.csv").sort_values(["seqres_n","rec_uniprot"])
    cmp=pd.read_csv(STRUCTURES/"model_scores.csv").pivot(index=["rec_uniprot","seed"],columns="configuration",values="nll_per_res")
    saved=pd.read_csv(DATA/"novelty_work/ordering/structure_scores.csv").set_index(["receptor","pose","seed"])
    net=original.frozen()
    for case in pd.concat([roster.iloc[[0]],roster.iloc[[-1]]]).itertuples(index=False):
        observed=score_one(net,case,cmp)
        error=0.0
        for row in observed:
            wanted=saved.loc[(row["receptor"],row["pose"],row["seed"])]
            for field in ("blocked","peptide_only_replay"):
                error=max(error,abs(row[field]-wanted[field]))
            for field in ("removed_intrapeptide_edges","retained_intrapeptide_edges"):
                assert row[field]==wanted[field]
        assert len(observed)==4 and error<1e-5
        print(f'{case.pdb.upper()} {case.rec_uniprot}, {case.seqres_n} residues, two poses and two orders, maximum score difference {error:.3g}')
if __name__=="__main__":
    main()
