"""Plot the archived graph-replay and remote-control interventions for JMGM."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

DARK = "#1c333b"
TEAL = "#007875"
BLUE = "#2e526f"
LIGHT = "#a5b7bf"

def prepare(root):
    scores = pd.read_csv(root / "novelty_work/ordering/structure_scores.csv")
    control = pd.read_csv(root / "msdd_expanded/structures/per_receptor.csv")
    assert len(scores) == 264
    assert scores.receptor.nunique() == 66
    assert np.abs(scores.blocked - scores.peptide_only_replay).max() < 7.2e-7
    scores = scores.loc[scores.pose == "bound"].copy()
    scores["blocked_minus_isolated"] = scores.blocked - scores.isolated
    scores["replay_minus_isolated"] = scores.peptide_only_replay - scores.isolated
    assert scores.groupby("receptor").size().eq(2).all()
    means = scores.groupby(["receptor", "pdb", "length"], as_index=False)[
        ["blocked_minus_isolated", "replay_minus_isolated"]
    ].mean()
    data = means.merge(
        control[["rec_uniprot", "remote_minus_isolated"]],
        left_on="receptor", right_on="rec_uniprot", validate="one_to_one",
    ).drop(columns="rec_uniprot").sort_values("receptor")
    assert len(data) == 66
    long = data.loc[data.length >= 48]
    assert len(long) == 8 and long.remote_minus_isolated.abs().max() < 1e-7
    assert long.blocked_minus_isolated.abs().min() > .01
    return data

def decimal(value, _):
    if value == 0:
        return "0"
    return f"{value:.2f}".replace("-", "−")

def plot(data, out):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.7,
        "axes.labelcolor": DARK, "axes.edgecolor": "#63767a",
        "xtick.color": DARK, "ytick.color": DARK, "text.color": DARK,
        "axes.linewidth": .65, "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 2.1, "ytick.major.size": 2.1,
        "pdf.fonttype": 42, "ps.fonttype": 42, "ps.useafm": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })
    fig = plt.figure(figsize=(13 / 2.54, 5.2 / 2.54))
    fig.text(.5,.958,"A bound receptor displaces intrapeptide neighbors",
             ha="center",va="center",fontweight="bold",fontsize=10.2)
    left=fig.add_axes([.115,.289,.299,.443])
    right=fig.add_axes([.632,.289,.317,.443])
    for a in (left,right):
        a.spines[["top","right"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="y",color="#dbe4e6",linewidth=.5)
        a.tick_params(pad=2)
    left.set_title("Native pose, 66 complexes",pad=5.2,fontsize=8.0,
                   fontweight="semibold",loc="left")
    left.plot([-.09,.2],[-.09,.2],color="#7a8b8b",linestyle="--",linewidth=.7)
    left.scatter(data.blocked_minus_isolated,data.replay_minus_isolated,
                 s=12,linewidth=.35,edgecolor="white",color=TEAL,zorder=3)
    left.set(xlim=(-.09,.2),ylim=(-.09,.2),xticks=[-.05,.05,.15],yticks=[-.05,.05,.15])
    left.set_xlabel("Interchain messages off",labelpad=3.0)
    left.set_ylabel("Peptide-only replay",labelpad=2)
    left.xaxis.set_major_formatter(FuncFormatter(decimal));left.yaxis.set_major_formatter(FuncFormatter(decimal))
    right.set_title("Eight ligands ≥48 residues",pad=5.2,fontsize=8.0,
                    fontweight="semibold",loc="left")
    long=data.loc[data.length>=48].sort_values("receptor")
    for v in long.itertuples():
        start=abs(v.remote_minus_isolated);end=abs(v.blocked_minus_isolated)
        right.plot([0,1],[start,end],color=LIGHT,linewidth=.8,clip_on=False)
        right.plot(1,end,"o",mfc=TEAL,mec="white",mew=.4,ms=3.7,clip_on=False)
    right.plot(0,0,"s",mfc=BLUE,mec="white",mew=.4,ms=4.3,clip_on=False)
    right.set(xlim=(-.21,1.16),ylim=(-.009,.119),yticks=[0.,.05,.10],
              xticks=[0,1],xticklabels=["Receptor\n1,000 Å away","Bound pose,\nmessages off"])
    right.tick_params(axis="x",labelsize=7.2,pad=2)
    right.set_ylabel("Absolute score change",labelpad=2)
    right.yaxis.set_major_formatter(FuncFormatter(decimal))
    fig.text(.5,.062,"Changes in peptide negative log likelihood relative to the isolated peptide (nats/residue).",
             ha="center",va="center",fontsize=6.9)
    fig.savefig(out / "graphical_abstract.pdf",metadata={"Title":"Receptor-induced intrapeptide neighbor displacement","CreationDate":None,"ModDate":None})
    fig.savefig(out / "graphical_abstract.png",dpi=320)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,help="Root of the full peptide_scoring data release")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.source_root is None:
        df=pd.read_csv(Path(__file__).resolve().parent/"graphical_abstract_points.csv")
    else:
        df=prepare(args.source_root)
        df.to_csv(args.out/"graphical_abstract_points.csv",index=False,float_format="%.12g")
    plot(df,args.out)
