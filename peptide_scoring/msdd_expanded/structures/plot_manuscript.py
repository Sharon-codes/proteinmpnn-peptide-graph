"""Draw the two-panel vector figure from the receptor-level table."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
d=pd.read_csv(HERE/"per_receptor.csv").sort_values(["seqres_n","rec_uniprot"])
out=HERE.parent/"manuscript"/"figures"/"distance.pdf"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
    "xtick.labelsize":7.2,"ytick.labelsize":7.2,"legend.fontsize":7,"pdf.fonttype":42,
    "axes.linewidth":.7,"xtick.major.width":.6,"ytick.major.width":.6})
fig,axes=plt.subplots(1,2,figsize=(6.30,2.68))
fig.subplots_adjust(left=.095,right=.987,bottom=.21,top=.90,wspace=.38)
a,b=axes
d['draw_length']=d.seqres_n.astype(float)
for length,group in d.groupby('seqres_n'):
    if len(group)>1:
        d.loc[group.index,'draw_length']=length+np.linspace(-.43,.43,len(group))
for lab,choose,c,m in [("6–47 residues",d.seqres_n<48,"#176c75","o"),
                       ("56–62 residues",d.seqres_n>=48,"#c87431","^")]:
    g=d[choose]
    for ax,x,y in ((a,"draw_length","abs_remote_minus_isolated"),
                   (b,"bound_minus_isolated","remote_minus_isolated")):
        ax.scatter(g[x],g[y],c=c,marker=m,s=18,alpha=.84,lw=.45,edgecolors="white",
                   label=lab,zorder=3)
a.axvline(48,c="#68747a",lw=.8,ls=(0,(3.1,2.6)))
a.set(xlim=(3,65),ylim=(-.026,.46),xticks=[8,16,24,32,40,48,56,64],
      yticks=[0,.1,.2,.3,.4],xlabel="Ligand length (residues)",
      ylabel="Absolute distant effect (nats/residue)")
b.axvline(0,color="#69767c",lw=.6,zorder=1);b.axhline(0,color="#69767c",lw=.6,zorder=1)
b.set(xlim=(-1.43,.32),ylim=(-.50,.50),xticks=[-1.2,-.8,-.4,0],yticks=[-.4,-.2,0,.2,.4],
      xlabel="Deposited effect (nats/residue)",ylabel="Distant effect (nats/residue)")
b.legend(loc="upper left",frameon=False,handletextpad=.35,borderpad=.15,labelspacing=.15)
for ax,tag in zip(axes,"ab"):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#5c686c")
    ax.grid(axis="y",color="#dce3e3",lw=.45,zorder=0)
    ax.tick_params(length=3,pad=2.5)
    ax.text(0,1.055,tag,fontweight="bold",fontsize=10.5,transform=ax.transAxes)
fig.savefig(out,metadata={"Title":"Sequence-score sensitivity to a distant human receptor"})
plt.close(fig)
