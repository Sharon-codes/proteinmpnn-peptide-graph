import pandas as pd
from assay import BH3, HERE, bh, original, run_template

def main():
    net=original.frozen()
    data=pd.read_csv(BH3/"paired_4401_4402_predictions.csv.gz")
    rows,qa=[],[]
    for (bg,target),group in data[~data.test].groupby(["bg","target"]):
        rt, ri, rx, li, lx, stop, path=bh.fixture(bg,target)
        results,tests=run_template(net, bg+"_"+target, path.stem, rt,ri,rx,li,lx,list(group.seq22),
                                   list(group.seq22.str.slice(2,stop)),[4401,4402])
        rows.extend(results);qa.extend(tests)
    assert len(rows)==2*(1146+206)*3
    pd.DataFrame(rows).to_csv(HERE/"confirm_scores.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(qa).to_csv(HERE/"confirm_forward_audit.csv",index=False)
if __name__=="__main__":main()
