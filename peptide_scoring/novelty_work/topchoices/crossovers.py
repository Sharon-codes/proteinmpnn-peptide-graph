"""Replicate-confirmed receptor-dependent reversals among historical BH3 ligand profiles."""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TARGETS = ["BCLXL", "BFL1", "MCL1"]
SCORES = ["near_minus_alone","far_minus_alone","near_minus_far","near","alone",
          "additive_held_library","additive_oof"]
CATEGORIES = ["double_difference_correct","both_orders_correct","same_predicted_winner",
              "opposite_orientation","direction_correct_given_predicted_reversal",
              "false_reversal_on_concordant","oriented_precision"]
NBOOT = 2000

def double_contrast(a, b):
    return np.sign(a - b)

def make_panels(df):
    """Preserve the three-receptor profile and stored decoding-order average of each ligand."""
    for bg, data in df.groupby("bg"):
        p = data.pivot(index="seq22", columns="target")
        seqs = p.index.tolist()
        libraries = p.library[TARGETS[0]].to_numpy()
        for target in TARGETS[1:]:
            assert np.array_equal(p.library[target].values, libraries)
        reps = {t: p[["rep1_mean","rep2_mean"]].xs(t,level="target",axis=1).to_numpy() for t in TARGETS}
        for a,b in combinations(TARGETS,2):
            repmask = np.isfinite(reps[a]).all(1) & np.isfinite(reps[b]).all(1)
            complete = np.flatnonzero(repmask)
            left,right = (complete[k] for k in np.triu_indices(len(complete),1))
            same = libraries[left] == libraries[right]
            left,right = left[same],right[same]
            a_diff,b_diff = [reps[t][left] - reps[t][right] for t in (a,b)]
            sign_a,sign_b = np.sign(a_diff),np.sign(b_diff)
            confirmed = (sign_a[:,0] == sign_a[:,1]) & (sign_b[:,0] == sign_b[:,1]) & (sign_a[:,0] != 0) & (sign_b[:,0] != 0)
            margin = np.minimum(np.abs(a_diff).min(1),np.abs(b_diff).min(1))
            info = dict(bg=bg,left_target=a,right_target=b,cohort_peptides=len(p),complete_peptides=len(complete),same_library_pairs=len(left))
            for threshold in (0.,0.5,1.):
                active = confirmed & (margin>=threshold)
                i,j = left[active],right[active]
                y_a,y_b = sign_a[active,0],sign_b[active,0]
                crossover = (y_a*y_b<0)
                row = dict(**info,margin_kcal_mol=threshold,
                    reliable_pairs=len(i),crossover_pairs=int(crossover.sum()),
                    crossover_peptides=len(set(i[crossover]) | set(j[crossover])))
                codes = {}
                null = {}
                for metric in SCORES:
                    xa = p[metric][a].to_numpy(); xb = p[metric][b].to_numpy()
                    dx,dy = xa[i]-xa[j], xb[i]-xb[j]
                    sign_x,sign_y = np.sign(dx), np.sign(dy)
                    pred_reverse = sign_x*sign_y < 0
                    # Numerators and denominators are encoded separately so that every
                    # denominator excludes all ineligible pairs after cluster resampling.
                    yes_both = (sign_x == y_a) & (sign_y == y_b)
                    yes_dd = .5 * (1. + double_contrast(dx,dy) * y_a)
                    if len(i):
                        assert np.all(yes_dd[yes_both & crossover] == 1)
                    preds = [yes_dd,yes_both,sign_x*sign_y>0,(sign_x==-y_a)&(sign_y==-y_b),
                             yes_both,pred_reverse,crossover & yes_both]
                    denoms = [crossover]*4+[crossover & pred_reverse,~crossover,pred_reverse]
                    codes[metric] = [(num*den,den) for num,den in zip(preds,denoms)]
                    # Exact expectation under a uniform permutation of paired model profiles
                    # within each library, conditional on availability of both replicates.
                    if crossover.any():
                        num = 0.
                        for library in np.unique(libraries):
                            labpairs = libraries[left]==library
                            crosslab = np.sum(crossover & (libraries[i]==library))
                            if crosslab:
                                pooled_x = xa[left[labpairs]]-xa[right[labpairs]]
                                pooled_y = xb[left[labpairs]]-xb[right[labpairs]]
                                num += .5*crosslab*np.mean(pooled_x*pooled_y<0)
                        null[metric] = num/crossover.sum()
                    else:
                        null[metric] = np.nan
                yield p, row,i,j,codes,null,p.fold[a].to_numpy()

def bootstrap_counts(library, seed, samples):
    rng = np.random.default_rng(seed)
    counts = np.zeros((samples,len(library)),dtype=np.int16)
    for lab in np.unique(library):
        idx = np.flatnonzero(library==lab)
        counts[:,idx] = rng.multinomial(len(idx),np.full(len(idx),1./len(idx)),size=samples)
    return counts

def ci(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return np.quantile(v,[.025,.975]) if len(v) else [np.nan,np.nan]

def main(file, outdir, draws):
    outdir.mkdir(exist_ok=True,parents=True)
    df = pd.read_csv(file)
    assert not df.duplicated(["seq22","target"]).any()
    summaries,coverage,crossfit,bootlong = [],[],[],[]
    boot_by_key = {}
    for p,row,i,j,codes,null,fold in make_panels(df):
        coverage.append(row.copy())
        key = (row["bg"],row["left_target"],row["right_target"])
        # Re-create identical draws across every contrast/margin in a scaffold.
        count = bootstrap_counts(p.library[TARGETS[0]].to_numpy(),8381+(row["bg"]=="P"),draws)
        num,den,keys = [],[],[]
        for metric,metrics in codes.items():
            for category,(a,b) in zip(CATEGORIES,metrics):
                keys.append((metric,category));num.append(a);den.append(b)
                if category in CATEGORIES[:4] and row["margin_kcal_mol"]==0.:
                    samefold = fold[i] == fold[j]
                    denom = b[samefold].sum()
                    crossfit.append(dict(**row,metric=metric,endpoint=category,
                                     denominator=int(denom),estimate=a[samefold].sum()/denom if denom else np.nan))
        numer,denom = np.array(num,dtype=float).T,np.array(den,dtype=float).T
        with np.errstate(invalid="ignore",divide="ignore"):
            point = numer.sum(0)/denom.sum(0)
        # Bootstrap the primary (zero-margin) analysis. Margins are sparse descriptive sensitivity panels.
        series = np.full((draws,len(keys)),np.nan)
        if row["margin_kcal_mol"]==0:
            for s in range(0,draws,32):
                weights = (count[s:s+32,i].astype(float)*count[s:s+32,j]).astype(float)
                with np.errstate(invalid="ignore",divide="ignore"):
                    series[s:s+32] = (weights @ numer)/(weights @ denom)
        for col,(metric,category) in enumerate(keys):
            lo,hi=ci(series[:,col])
            summaries.append(dict(**row,metric=metric,endpoint=category,
                denominator=int(denom[:,col].sum()),estimate=point[col],boot_lo95=lo,boot_hi95=hi,
                exact_profile_scramble_expectation=null[metric] if category=="both_orders_correct" else np.nan))
            if row["margin_kcal_mol"]==0:
                boot_by_key[(*key,metric,category)] = (point[col],series[:,col])
    pd.DataFrame(coverage).to_csv(outdir/"coverage.csv",index=False)
    pd.DataFrame(summaries).to_csv(outdir/"all_results.csv",index=False)
    pd.DataFrame(crossfit).to_csv(outdir/"both_peptides_held_out.csv",index=False)
    # Six contrasts have related targets and overlapping peptides. This macro mean
    # retains the joint bootstrap pull for every target contrast of the same scaffold.
    for met in SCORES:
        for cat in CATEGORIES:
            sets = [v for k,v in boot_by_key.items() if k[-2:]==(met,cat)]
            point = np.mean([v[0] for v in sets])
            boots = np.mean([v[1] for v in sets],0)
            lo,hi = ci(boots)
            bootlong.append(dict(group="six_strata_equal_weight",metric=met,endpoint=cat,
                              estimate=point,boot_lo95=lo,boot_hi95=hi))
    for key in sorted({k[:3] for k in boot_by_key}):
        for name,m1,c1,m2,c2 in [
             ("usual_minus_both","near_minus_alone","double_difference_correct","near_minus_alone","both_orders_correct"),
             ("bound_minus_distant_both","near_minus_alone","both_orders_correct","far_minus_alone","both_orders_correct")]:
            u,v = boot_by_key[(*key,m1,c1)],boot_by_key[(*key,m2,c2)]
            lo,hi = ci(u[1]-v[1])
            bootlong.append(dict(group="/".join(key),metric=name,endpoint="paired_difference",
                                  estimate=u[0]-v[0],boot_lo95=lo,boot_hi95=hi))
    pd.DataFrame(bootlong).to_csv(outdir/"summary.csv",index=False)
    cfg = dict(source=file.name,source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
               draws=draws,seeds_by_background={"BIM":8381,"PUMA":8382})
    (outdir/"run.json").write_text(json.dumps(cfg,indent=2)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,default=HERE/"inputs"/"paired_4401_4402_predictions.csv.gz")
    ap.add_argument("--outdir",type=Path,default=HERE)
    ap.add_argument("--draws",type=int,default=NBOOT)
    args=ap.parse_args()
    main(args.input,args.outdir,args.draws)
