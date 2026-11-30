"""Independent check of the primary threshold, the profile-scramble expectation and the scope."""
from pathlib import Path
from itertools import combinations, product
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
D=pd.read_csv(HERE/"inputs/paired_4401_4402_predictions.csv.gz")
A=pd.read_csv(HERE/"all_results.csv")
T=pd.read_csv(HERE/"common_component.csv").query("scale==1 and bg!='equal_mean'")
overlap={"differential_direction_on_reversals":"double_difference_correct",
         "correct_both_on_reversals":"both_orders_correct",
         "oriented_precision":"oriented_precision",
         "wrong_reversal_on_concordant":"false_reversal_on_concordant"}
# The two independent cohort constructors must agree on every shared estimate.
for row in T.itertuples():
    if row.metric in overlap:
        picked=A[(A.bg==row.bg)&(A.left_target==row.target1)&(A.right_target==row.target2)
                  &(A.margin_kcal_mol==0)&(A.metric=="near_minus_alone")&(A.endpoint==overlap[row.metric])]
        assert len(picked)==1 and abs(picked.estimate.iloc[0]-row.estimate)<1e-12
# Independent exact integer enumeration and conditional Monte Carlo on BIM and BCL-xL / MCL-1.
sch=D[D.bg=="B"]
obs=sch[sch.target=="BCLXL"].merge(sch[sch.target=="MCL1"],on="seq22",suffixes=("_x","_m"),validate="one_to_one")
obs=obs.dropna(subset=[f"rep{rep}_mean_{tar}" for rep,tar in product((1,2),("x","m"))]).reset_index()
assert (obs.library_x==obs.library_m).all() and len(obs)==469
X=obs[["near_minus_alone_x","near_minus_alone_m"]].to_numpy()
G=obs[["rep1_mean_x","rep2_mean_x","rep1_mean_m","rep2_mean_m"]].to_numpy()
libraries=[g.index.to_numpy() for _,g in obs.groupby("library_x")]
i,j=np.array([p for lib in libraries for p in combinations(lib,2)]).T
delta=G[i]-G[j]
ds=np.sign(delta)
true_reversal=np.array([(u==v and w==z and u*w==-1) for u,v,w,z in ds],bool)
i,j,truth=i[true_reversal],j[true_reversal],ds[true_reversal,0]
assert len(i)==7953
def rec(x):
    order=np.sign(x[i]-x[j])
    return ((order[:,0]==truth)&(order[:,1]==-truth)).mean()
observed=rec(X)
assert round(len(i)*observed)==2266
gen=np.random.default_rng(116)
scrambled=[]
idx=np.arange(len(X))
for step in range(2000):
    for lib in libraries:
        idx[lib]=gen.permutation(lib)
    scrambled.append(rec(X[idx]))
scrambled=np.array(scrambled)
null=A.query("bg=='B' and left_target=='BCLXL' and right_target=='MCL1' and margin_kcal_mol==0 and metric=='near_minus_alone' and endpoint=='both_orders_correct'").iloc[0]
assert abs(observed-null.estimate)<1e-12
assert abs(scrambled.mean()-null.exact_profile_scramble_expectation)<.0015
n_ge=int(np.sum(scrambled>=observed))
print(f"Verified 24 shared scale-1 estimates. BIM crossover numerator 2266 / 7953. "
      f"Scramble mean {scrambled.mean():.5f}, analytic {null.exact_profile_scramble_expectation:.5f}, "
      f"Monte Carlo one-sided p plus-one {(1+n_ge)/(len(scrambled)+1):.6f}.")
