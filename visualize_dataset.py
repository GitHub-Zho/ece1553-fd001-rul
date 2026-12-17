"""Make report figures and a tabular extract from the actual FD001 records."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

from config import SENSORS
from experiment import development, raw_engines

OUT = Path(__file__).resolve().parent / "docs"
COLORS = {"blue": "#2366b4", "orange": "#bc6326", "teal": "#127c70",
          "navy": "#1c2f49", "muted": "#58697d", "red": "#9e3345"}


def input_figure():
    _, held_out, lo, hi = development()
    row = next(r for r in held_out if r[0] == 7)
    observed = row[1].numpy()
    end = len(observed)
    raw = raw_engines("train")[7][:end]
    np.testing.assert_allclose(observed, (raw-lo)/(hi-lo), rtol=1e-6, atol=1e-7)
    with (OUT/"fd001-engine-7-input.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine","cycle"]+[f"sensor_{i}_raw" for i in SENSORS]+
                   [f"sensor_{i}_scaled" for i in SENSORS])
        for cycle, r, z in zip(range(1,end+1),raw,observed,strict=True):
            w.writerow([7,cycle,*r.tolist(),*(f"{v:.6f}" for v in z)])
    fig,(heat,timeline)=plt.subplots(2,1,figsize=(11.5,6.3),sharex=True,
                                     gridspec_kw={"height_ratios":[5,2]},
                                     layout="constrained")
    im=heat.imshow(observed.T,aspect="auto",interpolation="nearest",cmap="viridis",
                   vmin=min(0,observed.min()),vmax=max(1,observed.max()),
                   extent=(.5,end+.5,len(SENSORS)-.5,-.5))
    heat.set_yticks(range(len(SENSORS)),[f"S{x}" for x in SENSORS],fontsize=8)
    heat.set_ylabel("Selected sensor channel")
    heat.set_title("Engine 7 • actual sensor readings through its validation cutoff",
                   loc="left",fontweight="bold",color=COLORS["navy"])
    # Place the color key inside the heatmap so both rows remain aligned.
    bx = heat.inset_axes([1.02,.08,.022,.84])
    fig.colorbar(im,cax=bx,label="Scaled by training bounds")
    for ypos,start,color,label in (
        (2,end,"blue","1-cycle MLP · 14 values"),
        (1,end-4,"orange","5-cycle MLPs · 70 values"),
        (0,1,"teal","GRU / LSTM · 56 × 14 values"),
    ):
        timeline.barh(ypos,end-start+1,left=start-.5,height=.48,
                      color=COLORS[color])
        timeline.text(start-.55,ypos+.33,f"{start}–{end}" if start!=end else str(end),
                      ha="left" if start==1 else "right",va="bottom",
                      fontsize=8,color=COLORS[color])
    timeline.set_yticks([2,1,0],
                        ["1-cycle MLP · 14 values","5-cycle MLPs · 70 values","GRU / LSTM · 56 × 14 values"],
                        fontsize=9)
    timeline.set(ylim=(-.5,2.7),xlim=(.5,end+.5),xlabel="Observed cycle (later readings hidden)")
    timeline.set_xticks([1,10,20,30,40,50,56])
    timeline.grid(axis="x",alpha=.18)
    heat.axvline(end-.5,color="white",linewidth=.8)
    fig.suptitle(f"Same prediction point, different inputs · true RUL at cycle {end}: {row[2]} cycles",
                 fontsize=12,color=COLORS["navy"])
    fig.savefig(OUT/"fd001-data-inputs.svg",metadata={"Date":None})
    plt.close(fig)


def split_figure():
    fig,ax=plt.subplots(figsize=(11.8,6.0),layout="constrained")
    ax.set(xlim=(0,12),ylim=(0,6.4));ax.axis("off")
    def box(x,y,w,h,title,note,ink="blue"):
        col=COLORS[ink]
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.015,rounding_size=.09",
                                     facecolor=col+"12",edgecolor=col,linewidth=1.3))
        ax.text(x+.16,y+h-.23,title,va="top",fontweight="bold",fontsize=10.5,color=col)
        ax.text(x+.16,y+h-.60,note,va="top",fontsize=8.2,color=COLORS["navy"],linespacing=1.35)
    def arrow(x,y,xx,yy):
        ax.annotate("",xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle="-|>",color=COLORS["muted"],lw=1.2))
    ax.text(.2,6.19,"Split by physical unit before creating cycle examples",va="top",
            fontsize=16,fontweight="bold",color=COLORS["navy"])
    box(.2,4.12,3.1,1.18,"NASA development file","100 engines with recorded failure\n20,631 raw rows")
    box(4.02,4.66,3.63,1.12,"80 training engines","Fit scaler on these engines only","teal")
    box(4.02,3.18,3.63,1.12,"20 validation engines","Hide readings after one fixed cutoff","orange")
    box(8.12,4.66,3.63,1.12,"Training samples","16,207 dense / 3,273 stride-5\nLabel: cap failure − endpoint at 125","teal")
    box(8.12,3.18,3.63,1.12,"Validation predictions","20 cutoffs, one per engine\nLabel: failure − cutoff, uncapped","orange")
    arrow(3.3,4.70,4.02,5.13);arrow(3.3,4.53,4.02,3.75);arrow(7.65,5.21,8.12,5.21);arrow(7.65,3.72,8.12,3.72)
    box(.2,1.65,3.1,1.05,"NASA official test file","100 different, truncated engines")
    box(4.02,1.65,3.63,1.05,"Last observed row per engine","Never reconstruct missing future data")
    box(8.12,1.65,3.63,1.05,"Official test predictions","100 endpoints\nLabels from separate NASA RUL file")
    arrow(3.3,2.17,4.02,2.17);arrow(7.65,2.17,8.12,2.17)
    ax.text(.2,1.13,"Why not randomly split the cycles?",fontsize=11,fontweight="bold",color=COLORS["red"])
    ax.text(.2,.84,"At cycles 55 and 56 of one engine, five-cycle inputs share 4 sensor rows; full histories share 55.\nPutting those two samples in different splits leaks nearly identical history. Keeping both in training avoids cross-split leakage,\nbut they are still correlated and do not count as two independent engines.",
            va="top",fontsize=9.2,color=COLORS["navy"],linespacing=1.45)
    fig.savefig(OUT/"fd001-data-split.svg",metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    input_figure()
    split_figure()
