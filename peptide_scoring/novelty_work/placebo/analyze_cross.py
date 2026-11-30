"""Score finite, measured receptor-preference contrasts from the homolog crossover."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PDZ = ROOT / "msdd_expanded/pdz"
COMPONENTS = ["native", "identity", "geometry", "identity_on_a", "identity_on_b"]
PRIMARY = ["native","identity","geometry"]


def molecule_rows(raw,iso,assays,aggregate):
    if aggregate:
        raw=raw.groupby(["a","b","host","scope","intervention","represented"],as_index=False).log_likelihood.mean()
        iso=iso.groupby(["domain","represented"],as_index=False).isolated.mean()
        raw["order"]="mean"; iso["order"]="mean"
    rows=[]
    for (a,b,scope,seed),r in raw.groupby(["a","b","scope","order"]):
        quant = assays[a].gt(0) & assays[b].gt(0)
        y = (assays.loc[quant,a] - assays.loc[quant,b]).rename("observed")
        scores = r.pivot(index="represented", columns=["host","intervention"],values="log_likelihood")
        istr = iso[iso.order.eq(seed)].pivot(index="represented",columns="domain",values="isolated")
        iso_diff = istr[a]-istr[b]
        for intervention in ["swap","pocket"]:
            x = pd.DataFrame({"native": scores[a,"native"]-scores[b,"native"]-iso_diff,
                              "identity_on_a": scores[a,"native"]-scores[a,intervention],
                              "identity_on_b": scores[b,intervention]-scores[b,"native"]})
            x["identity"]=(x.identity_on_a+x.identity_on_b)/2
            x["geometry"]=(scores[a,"native"]+scores[a,intervention]-scores[b,"native"]-scores[b,intervention])/2-iso_diff
            assert np.allclose(x.native,x.identity+x.geometry)
            for k,v in [("a",a),("b",b),("scope",scope),("order",seed),("intervention",intervention)]: x[k]=v
            rows.append(y.reset_index().merge(x.reset_index(),on="represented",validate="many_to_one"))
    return pd.concat(rows,ignore_index=True)


def rho(x,y):
    a = rankdata(x)
    b = rankdata(y)
    return np.corrcoef(a,b)[0,1]


def summarize(g):
    return {c:rho(g.observed.to_numpy(),g[c].to_numpy()) for c in COMPONENTS}


def main():
    parser = ArgumentParser()
    parser.add_argument("--template", choices=["vangl2","betapix"],default="vangl2")
    args=parser.parse_args()
    out=HERE if args.template=="vangl2" else HERE/"betapix"
    raw = pd.read_csv(out/"cross_scores.csv.gz")
    iso = pd.read_csv(PDZ/"scores.csv.gz").query("positions==4 and context=='isolated'").copy()
    iso["isolated"] = -iso.nll_nats
    if args.template=="betapix":
        iso=pd.read_csv(out/"isolated.csv.gz")
    assay = pd.read_csv(PDZ/"analysis_rows.csv.gz")
    assay = assay.loc[assay.positions.eq(4)].pivot(index=["motif","accession","represented"],columns="domain",values="composite_pKd")
    mean,order=[molecule_rows(raw,iso,assay,agg) for agg in (True,False)]
    mean.to_csv(out/"contrasts.csv.gz",index=False)
    metrics=[]
    for rows,unit in [(mean,"motif"),(order,"order")]:
        for key,g in rows.groupby(["a","b","scope","order","intervention"]):
            for size_mode in (["per_motif","equal_tetramers"] if unit=="motif" else ["per_motif"]):
                gg=g if size_mode=="per_motif" else g.groupby("represented")[["observed"]+COMPONENTS].mean()
                ret=summarize(gg)
                ret.update(dict(zip(["a","b","scope","order","intervention"],key)))
                ret.update(size_mode=size_mode,n=len(gg),n_tetramers=g.represented.nunique(),
                           median_abs_identity=np.median(np.abs(gg.identity)),median_abs_geometry=np.median(np.abs(gg.geometry)),
                           rho_identity_geometry=rho(gg.identity,gg.geometry),rho_identity_across_hosts=rho(gg.identity_on_a,gg.identity_on_b))
                metrics.append(ret)
    pd.DataFrame(metrics).to_csv(out/"per_pair_metrics.csv",index=False)
    rng=np.random.default_rng(624851)
    summaries=[]
    for (scope,intervention),g in mean.groupby(["scope","intervention"]):
        group_list=[p for _,p in g.groupby(["a","b"])]
        terms=sorted(g.represented.unique())
        ids={x:i for i,x in enumerate(terms)}
        arrays=[(v[["observed"]+PRIMARY].to_numpy(),v.represented.map(ids).to_numpy()) for v in group_list]
        def summarize_draw(count):
            stats=[]
            for labels,ix in arrays:
                selected=labels if count is None else np.repeat(labels,count[ix],axis=0)
                stats.append([rho(selected[:,0],selected[:,i]) for i in range(1,4)])
            return np.mean(stats,axis=0)
        base=summarize_draw(None)
        boots=np.stack([summarize_draw(rng.multinomial(len(terms),[1/len(terms)]*len(terms))) for _ in range(1500)])
        for i,c in enumerate(PRIMARY+["identity_minus_geometry","native_minus_identity","native_minus_geometry"]):
            if i<3: val,boot=base[i],boots[:,i]
            else:
                x,y=[(1,2),(0,1),(0,2)][i-3]
                val,boot=base[x]-base[y],boots[:,x]-boots[:,y]
            lo,hi=np.quantile(boot,[.025,.975])
            summaries.append((scope,intervention,c,len(group_list),len(terms),val,lo,hi))
    s=pd.DataFrame(summaries,columns="scope intervention component n_pairs n_unique_scored_tetramers macro_rho_or_difference ci_low ci_high".split())
    s.to_csv(out/"macro_metrics.csv",index=False)
    print(s.query("scope=='core' and intervention=='swap'").to_string(index=False))
    if args.template=="vangl2":
        baseline = pd.read_csv(PDZ/"scores.csv.gz").query("positions==4 and context=='complex'")
        both = raw.query("scope=='intact' and intervention=='native'").merge(baseline,left_on=["host","represented","order"],right_on=["domain","represented","order"],validate="many_to_one")
        discrepancy=(both.log_likelihood+both.nll_nats).abs()
        assert discrepancy.max()<4e-5
        pd.DataFrame([{"score_rows":len(both),"max_discrepancy_nats":discrepancy.max()}]).to_csv(out/"replication.csv",index=False)

if __name__=="__main__":
    main()
