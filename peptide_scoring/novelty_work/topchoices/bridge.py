"""Test whether the graph intervention explains the ordering gap on measured BIM pairs."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd
from crossovers import HERE, TARGETS, bootstrap_counts, ci

METHODS=["full_minus_isolated","full_minus_gated","gated_minus_isolated"]
METRICS=["both_orders_correct_on_reversals","false_reversal_on_concordant",
         "both_orders_correct_on_concordant","differential_correct_on_reversals","balanced_oriented_accuracy",
         "differential_minus_both_on_reversals"]

def prepare(source_dir,table):
    primary=pd.read_csv(table).query("bg=='B'").copy()
    scores=[]
    for name,file in [("previous_128","assay_scores.csv.gz"),("remaining_1146","confirm_scores.csv.gz")]:
        raw=pd.read_csv(source_dir/file)
        raw=raw[raw.panel.str.startswith("B_")].copy()
        assert set(raw.seed)=={4401,4402} and not raw.duplicated(["panel","variant","seed"]).any()
        grp=raw.groupby(["panel","variant"]).blocked.agg(["size","mean"]).reset_index()
        assert grp["size"].eq(2).all()
        grp["split"]=name
        grp["target"]=grp.panel.str.split("_").str[1]
        scores.append(grp.rename(columns={"mean":"gated","variant":"seq22"})[["target","seq22","gated","split"]])
    all_scores=pd.concat(scores,ignore_index=True)
    panel=primary.merge(all_scores,on=["seq22","target"],validate="one_to_one")
    assert len(panel)==len(primary)==3*1274
    assert (panel.test==panel.split.eq("previous_128")).all()
    panel["full_minus_isolated"]=panel.near-panel.alone
    panel["full_minus_gated"]=panel.near-panel.gated
    panel["gated_minus_isolated"]=panel.gated-panel.alone
    assert np.allclose(panel.full_minus_isolated,panel.full_minus_gated+panel.gated_minus_isolated,atol=1e-12,rtol=0)
    return panel

def run(panel,out,draws):
    out.mkdir(parents=True,exist_ok=True)
    tables=[]; differences=[]; coverage=[]
    for split in ["previous_128","remaining_1146","all_1274"]:
        current=panel if split=="all_1274" else panel[panel.split==split]
        p=current.pivot(index="seq22",columns="target")
        libs=p.library[TARGETS[0]].to_numpy()
        count=bootstrap_counts(libs,8381,draws)
        percontrast={}
        for t,v in combinations(TARGETS,2):
            context={"split":split,"target1":t,"target2":v}
            reps=[p[["rep1_mean","rep2_mean"]].xs(k,level="target",axis=1).to_numpy() for k in [t,v]]
            complete=np.flatnonzero(np.isfinite(reps[0]).all(1)&np.isfinite(reps[1]).all(1))
            i,j=(complete[k] for k in np.triu_indices(len(complete),1))
            match=libs[i]==libs[j]
            i,j=i[match],j[match]
            raw=[np.sign(r[i]-r[j]) for r in reps]
            valid=(np.prod(raw[0],1)==1)&(np.prod(raw[1],1)==1)
            i,j=i[valid],j[valid]
            y1,y2 = (r[valid,0] for r in raw)
            crossover=y1*y2<0
            assert crossover.any() and (~crossover).any()
            coverage.append(dict(**context,total_peptides=len(p),complete_peptides=len(complete),
                reliable_pairs=len(i),reversal_pairs=int(crossover.sum()),
                peptides_in_reversals=len(set(i[crossover])|set(j[crossover]))))
            matrix=[]
            for method in METHODS:
                a=p[method][t].to_numpy();b=p[method][v].to_numpy()
                u,vv=a[i]-a[j],b[i]-b[j]
                s1,s2=np.sign(u),np.sign(vv)
                both=(s1==y1)&(s2==y2)
                result=[(both,crossover),(s1*s2<0,~crossover),(both,~crossover),
                        (.5*(1+np.sign(u-vv)*y1),crossover)]
                for num,den in result:matrix.extend([num*den,den])
            matrix=np.array(matrix,dtype=float).T
            total=matrix.sum(0)
            vals=(total[::2]/total[1::2]).reshape(len(METHODS),4)
            pts=np.c_[vals,.5*(vals[:,0]+vals[:,2]),vals[:,3]-vals[:,0]]
            boots=np.full((draws,len(METHODS),len(METRICS)),np.nan)
            for s in range(0,draws,32):
                weights=count[s:s+32,i].astype(float)*count[s:s+32,j]
                nums=weights @ matrix
                with np.errstate(invalid="ignore",divide="ignore"):
                    vr=(nums[:,::2]/nums[:,1::2]).reshape((-1,len(METHODS),4))
                boots[s:s+32,:,:4]=vr
                boots[s:s+32,:,4]=.5*(vr[:,:,0]+vr[:,:,2])
                boots[s:s+32,:,5]=vr[:,:,3]-vr[:,:,0]
            percontrast[t,v]=(pts,boots)
        # Resampled profiles travel across the three target pairs, including rare groups.
        percontrast["all_pairs","equal_mean"]=(np.mean([x[0] for x in percontrast.values()],0),
                                                np.mean([x[1] for x in percontrast.values()],0))
        for (a,b),(pts,boots) in percontrast.items():
            base={"split":split,"target1":a,"target2":b}
            for k,method in enumerate(METHODS):
                for m,metric in enumerate(METRICS):
                    lo,hi=ci(boots[:,k,m])
                    tables.append(dict(**base,score=method,endpoint=metric,estimate=pts[k,m],lo95=lo,hi95=hi))
            # First direction is the change after subtracting the gated score instead
            # of isolated; second direction is the difference between full and topology-only.
            for k,l in [(1,0),(0,2)]:
                for m,metric in enumerate(METRICS):
                    lo,hi=ci(boots[:,k,m]-boots[:,l,m])
                    differences.append(dict(**base,score1=METHODS[k],score2=METHODS[l],
                        endpoint=metric,difference=pts[k,m]-pts[l,m],lo95=lo,hi95=hi))
    pd.DataFrame(coverage).to_csv(out/"bridge_coverage.csv",index=False)
    pd.DataFrame(tables).to_csv(out/"bridge_results.csv",index=False)
    pd.DataFrame(differences).to_csv(out/"bridge_differences.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--ordering",type=Path,default=HERE.parent/"ordering")
    p.add_argument("--input",type=Path,default=HERE/"inputs/paired_4401_4402_predictions.csv.gz")
    p.add_argument("--outdir",type=Path,default=HERE)
    p.add_argument("--draws",type=int,default=2000)
    args=p.parse_args();run(prepare(args.ordering,args.input),args.outdir,args.draws)
