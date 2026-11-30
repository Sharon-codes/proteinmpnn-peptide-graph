"""Challenge the interpretation of differential ranking while preserving every score contrast."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd
from crossovers import HERE, TARGETS, bootstrap_counts, ci

SCALES = [0., 0.25, 0.5, 1., 2.]
ENDPOINTS = ["differential_direction_on_reversals","correct_both_on_reversals",
             "wrong_reversal_on_concordant","correct_both_on_concordant","oriented_precision","balanced_oriented_accuracy"]

def load_pairs(df):
    """Construct data independently of crossovers.py; stable sorting makes orientations deterministic."""
    for bg,g in df.groupby("bg"):
        names = np.sort(g.seq22.unique())
        p = {t:g.query("target==@t").set_index("seq22").loc[names] for t in TARGETS}
        libs = p[TARGETS[0]].library.to_numpy()
        for a,b in combinations(TARGETS,2):
            src,target = p[a],p[b]
            assert np.array_equal(libs,target.library.to_numpy())
            good = np.isfinite(src[["rep1_mean","rep2_mean"]]).all(1)&np.isfinite(target[["rep1_mean","rep2_mean"]]).all(1)
            k = np.flatnonzero(good.to_numpy())
            x,y = k[np.triu_indices(len(k),1)[0]],k[np.triu_indices(len(k),1)[1]]
            x,y = x[libs[x]==libs[y]],y[libs[x]==libs[y]]
            pairs = [q[["rep1_mean","rep2_mean"]].to_numpy()[x]-q[["rep1_mean","rep2_mean"]].to_numpy()[y] for q in (src,target)]
            y1,y2 = [np.sign(z) for z in pairs]
            common = (y1[:,0]*y1[:,1]==1)&(y2[:,0]*y2[:,1]==1)
            x,y = x[common],y[common]
            labels = [v[common,0] for v in (y1,y2)]
            model = [s.near_minus_alone.to_numpy()[x]-s.near_minus_alone.to_numpy()[y] for s in (src,target)]
            yield (bg,a,b),libs,x,y,labels,model

def analyze(data, output, draws):
    frame = pd.read_csv(data)
    out,avg = [],{}
    for key,libs,i,j,truth,model in load_pairs(frame):
        y1,y2 = truth
        u,v = model
        physical_swap = y1*y2 < 0
        contrast = (u-v)/2
        shared = (u+v)/2
        wt = bootstrap_counts(libs,8381+(key[0]=="P"),draws)
        numerical_bound = 0.
        base_direction=np.sign(u-v)
        for factor in SCALES:
            x1 = factor*shared+contrast
            x2 = factor*shared-contrast
            numerical_bound = max(numerical_bound,np.max(abs((x1-x2)-(u-v))))
            assert np.array_equal(base_direction,np.sign(x1-x2))
            s1,s2 = np.sign(x1),np.sign(x2)
            reverse = s1*s2<0
            both=(s1==y1)&(s2==y2)
            yes_diff=.5*(1.+base_direction*y1)
            cats=[(yes_diff,physical_swap),(both,physical_swap),(reverse,~physical_swap),
                  (both,~physical_swap),(both&physical_swap,reverse)]
            num=np.array([a*b for a,b in cats],dtype=float).T
            den=np.array([b for a,b in cats],dtype=float).T
            matrix=np.concatenate([num,den],1).copy()
            cases=matrix.sum(0)
            with np.errstate(divide="ignore",invalid="ignore"):
                obs = cases[:5]/cases[5:]
            obs=np.append(obs,.5*(obs[1]+obs[3]))
            bs=np.full((draws,len(obs)),np.nan)
            for s in range(0,draws,48):
                weights=wt[s:s+48,i].astype(float)*wt[s:s+48,j]
                poll=weights @ matrix
                with np.errstate(divide="ignore",invalid="ignore"):
                    bs[s:s+48,:5]=poll[:,:5]/poll[:,5:]
            bs[:,5]=(bs[:,1]+bs[:,3])/2
            for idx,name in enumerate(ENDPOINTS):
                val=obs[idx]
                lo,hi=ci(bs[:,idx])
                out.append(dict(bg=key[0],target1=key[1],target2=key[2],scale=factor,
                         metric=name,estimate=val,lo95=lo,hi95=hi,
                         reliable_pairs=len(i),crossovers=int(physical_swap.sum()),max_contrast_roundoff=numerical_bound))
                avg.setdefault((factor,name),[]).append((val,bs[:,idx]))
    for (factor,name),results in avg.items():
        point=np.mean([v for v,_ in results])
        bs=np.mean([w for _,w in results],axis=0)
        lo,hi=ci(bs)
        out.append(dict(bg="equal_mean",target1="all",target2="all",scale=factor,
                        metric=name,estimate=point,lo95=lo,hi95=hi))
    result=pd.DataFrame(out)
    result.to_csv(output,index=False)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--input",type=Path,default=HERE/"inputs"/"paired_4401_4402_predictions.csv.gz")
    ap.add_argument("--output",type=Path,default=HERE/"common_component.csv");ap.add_argument("--draws",type=int,default=2000)
    args=ap.parse_args();analyze(args.input,args.output,args.draws)
