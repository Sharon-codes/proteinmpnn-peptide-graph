"""Independently aggregate the 528 saved native-pose calculations and compare the archive."""
import argparse
import csv
import hashlib
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent

def table(path):
    with path.open() as f:return list(csv.DictReader(f))
def indexed(rows,keys):
    out={tuple(row[name] for name in keys):row for row in rows}
    assert len(out)==len(rows)
    return out
def run(base):
    raw=table(HERE/'all_scores.csv')
    output=indexed(table(HERE/'checkpoint_summary.csv'),['checkpoint','cohort'])
    history=indexed([r for r in table(base/'novelty_work/ordering/structure_scores.csv') if r['pose']=='bound'],['receptor','seed'])
    assert len(history)==132
    all_accessions={key[0] for key in history}
    maxerr=0.0
    maxold=0.0
    for name in sorted({x['checkpoint'] for x in raw}):
        rows=[x for x in raw if x['checkpoint']==name]
        ind=indexed(rows,['receptor','seed'])
        assert set(ind)==set(history)
        cohort={s:[] for s in ['all','short','long']}
        counted={}
        for acc in sorted(all_accessions):
            vals=[ind[acc,seed] for seed in ['4401','4402']]
            diff=statistics.mean(float(r['blocked'])-float(r['isolated']) for r in vals)
            forced=int(vals[0]['edges_removed'])>0
            maxerr=max(maxerr,*(abs(float(r['blocked'])-float(r['replay'])) for r in vals))
            for c in ['all','long' if int(vals[0]['length'])>=48 else 'short']:
                cohort[c].append((diff,forced))
            if name=='v_48_020':
                for r in vals:
                    archived=history[acc,r['seed']]
                    for a,b in [('full','full'),('isolated','isolated'),('blocked','blocked'),('replay','peptide_only_replay')]:
                        maxold=max(maxold,abs(float(r[a])-float(archived[b])))
        for c,values in cohort.items():
            expected=output[(name,c)]
            assert len(values)==int(expected['n'])
            assert sum(abs(s)>1e-5 for s,_ in values)==int(expected['systems_exceed_1e_minus5'])
            assert sum(f for _,f in values)==int(expected['systems_with_pruned_edges'])
            assert abs(statistics.median(abs(s) for s,_ in values)-float(expected['median_abs']))<1e-10
    print('Receptor units, magnitude and threshold counts verified for all 12 checkpoint/cohort estimates.')
    print('Maximum discrepancy of peptide-only replay:',maxerr,'nats/residue')
    print('Maximum discrepancy with base checkpoint historical B, I, G, replay on 132 rows:',maxold,'nats/residue')
    assert maxerr<1e-5 and maxold<1e-5
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    run(p.parse_args().base)
