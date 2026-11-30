"""Read the archived assay rows to check the held-out BIM winner-recovery results.

Usage: python decision_review.py --data-root peptide_scoring --out <directory>
Each profile permutation is conditional on assay completeness at the two receptors and
on the original selection library. The calculation gives the exact expectation under
uniform within-library reassignment of paired model scores to assay peptide IDs.
Sensitivity margins are distances in the original calibrated assay units (kcal/mol).
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd


def evaluate(data_root):
    ordering = data_root / "novelty_work" / "ordering"
    primary = pd.read_csv(data_root / "msdd_expanded/bh3/paired_4401_4402_predictions.csv.gz")
    primary = primary.loc[(primary.bg == "B") & ~primary.test].copy()
    blocked = pd.read_csv(ordering / "confirm_scores.csv.gz").query("panel.str.startswith('B_')",engine="python")
    averages = blocked.groupby(["variant","panel"]).blocked.agg(["mean","count"]).reset_index()
    assert averages['count'].eq(2).all()
    averages["target"] = averages.panel.str[2:]
    panel = primary.merge(averages,left_on=["seq22","target"],right_on=["variant","target"],
                          how="inner",validate="one_to_one")
    assert len(panel) == 3*1146
    panel["B-I"] = panel.near-panel.alone
    panel["B-G"] = panel.near-panel["mean"]
    scores = ["B-I","B-G"]
    pairs = list(combinations(["BCLXL","BFL1","MCL1"],2))
    rows = []
    participants = {margin:set() for margin in [0.,0.5,1.]}
    # Keep reusable indices for the primary paired change in sensitivity.
    all_ids = panel.groupby("seq22").library.first().sort_index()
    locator = pd.Series(np.arange(len(all_ids)),index=all_ids.index)
    draws = 2000
    rng = np.random.default_rng(8381)
    weights = np.zeros((draws,len(all_ids)),np.int16)
    for group in sorted(set(all_ids)):
        ids = np.flatnonzero(all_ids.to_numpy()==group)
        weights[:,ids] = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), size=draws)
    paired = []
    for first,second in pairs:
        datasets=[panel[panel.target==t].set_index("seq22") for t in [first,second]]
        libraries = datasets[0].library
        cases = pd.concat([d[["rep1_mean","rep2_mean"]+scores] for d in datasets],axis=1,
                          keys=[first,second],verify_integrity=True).dropna()
        cases["library"]=libraries
        contributions = {}
        for group,part in cases.groupby("library"):
            ii,jj=np.triu_indices(len(part),1)
            aa,bb=[part[t][["rep1_mean","rep2_mean"]].to_numpy() for t in [first,second]]
            a_diff,b_diff=aa[ii]-aa[jj],bb[ii]-bb[jj]
            signs_a,signs_b=np.sign(a_diff),np.sign(b_diff)
            confirmed=(signs_a[:,0]*signs_a[:,1]==1)&(signs_b[:,0]*signs_b[:,1]==1)
            reverse=confirmed & (signs_a[:,0]*signs_b[:,0]==-1)
            margin=np.minimum(np.abs(a_diff).min(axis=1),np.abs(b_diff).min(axis=1))
            ids=locator.loc[part.index].to_numpy()
            ci_idx=np.flatnonzero(reverse)
            both = []
            for score in scores:
                a,b=[part[t][score].to_numpy() for t in [first,second]]
                u,v=a[ii]-a[jj],b[ii]-b[jj]
                s1,s2=np.sign(u),np.sign(v)
                exact_chance = 0.5*np.mean(s1*s2<0)
                both_order=(s1==signs_a[:,0])&(s2==signs_b[:,0])
                both.append(both_order)
                for threshold in [0.,0.5,1.]:
                    keep=reverse & (margin>=threshold)
                    key=(score,threshold)
                    accumulator=contributions.setdefault(key,np.zeros(4))
                    accumulator += [keep.sum(),both_order[keep].sum(),
                                    ((1.+np.sign(u[keep]-v[keep])*signs_a[keep,0])/2).sum(),
                                    keep.sum()*exact_chance]
                    participants[threshold].update(part.index[np.r_[ii[keep],jj[keep]]].tolist())
            paired.append((first,second,ids[ii[ci_idx]],ids[jj[ci_idx]],
                           both[1][ci_idx].astype(float)-both[0][ci_idx].astype(float)))
        for (method,threshold),accum in contributions.items():
            n,strict,direction,expected=accum
            rows.append(dict(first=first,second=second,score=method,margin=threshold,
                             n_reversals=int(n),n_both_correct=int(strict),both_recovery=strict/n,
                             differential_accuracy=direction/n,expected_both_after_shuffle=expected/n))
    matrix=pd.DataFrame(rows)
    # Cases in a pair share peptides; each bootstrap draw resamples complete peptide
    # profiles within selection library and uses the same multiplicities on all targets.
    delta = np.zeros(draws)
    for first,second in pairs:
        group = [r for r in paired if r[:2]==(first,second)]
        left,right,contrast = map(np.concatenate,zip(*(r[2:] for r in group)))
        for start in range(0, draws, 20):
            w=weights[start:start+20, left].astype(float)*weights[start:start+20,right]
            delta[start:start+20]+=(w@contrast)/w.sum(axis=1)/len(pairs)
    return matrix,participants,np.quantile(delta,[0.025,0.975])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    results,participant,ci=evaluate(args.data_root)
    results.to_csv(out/"bim_decisions_by_margin.csv",index=False)
    print(results.to_string(index=False))
    print("unique peptides in a reversal for each margin",[(c,len(s)) for c,s in participant.items()])
    print("macro averages",results.groupby(["score","margin"])[["both_recovery","differential_accuracy",
                                                               "expected_both_after_shuffle"]].mean().to_string())
    print("95% paired bootstrap interval in percentage points",100*ci)
