"""Plot saved FD001 RUL predictions without refitting or smoothing."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS=("mlp_one_cycle","mlp","mlp_stride5","gru","lstm")
LABELS=("1-cycle MLP","5-cycle MLP","5-cycle MLP · stride 5","GRU","LSTM")
COLORS=("#576273","#ad501f","#8c388e","#087363","#245ca8")
SEEDS=(42,43,44)


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def draw_curves(docs, engine):
    stem=f"fd001-validation-engine-{engine}"
    r=table(docs/f"{stem}.csv")
    x=np.array([int(z["observed_cycle"]) for z in r])
    y=np.array([int(z["ground_truth_rul"]) for z in r])
    end=int(r[0]["failure_cycle"])
    if not np.array_equal(x,np.arange(1,end+1)) or not np.array_equal(y,end-x):
        raise ValueError("Missing cycles or inconsistent ground truth")
    (cutoff,)=[int(z["observed_cycle"]) for z in r if z["fixed_validation_cutoff"]=="1"]
    preds=[np.array([float(z[f"{m}_mean_rul"]) if z[f"{m}_mean_rul"] else np.nan for z in r])
           for m in MODELS]
    fig,axes=plt.subplots(2,3,figsize=(12,6.9),layout="constrained")
    ymin=min(-4,np.nanmin(preds)-2)
    ymax=max(y.max(),np.nanmax(preds))+8
    for ax, label, color, pred in zip(list(axes.flat)[:5], LABELS,COLORS,preds,strict=True):
        ax.plot(x,y,"--",color="#334155",lw=1.5,label="Ground truth")
        ax.plot(x[x>=5],pred[x>=5],color=color,lw=1.5,label="Prediction")
        if label==LABELS[0]:
            ax.plot(x[x<=5],pred[x<=5],color=color,lw=1.2,linestyle=":",alpha=.8)
        ax.axvline(cutoff,color="#8c9caf",lw=1,linestyle=":")
        ax.set(title=label,xlim=(1,end),ylim=(ymin,ymax))
        ax.set_xticks([1,56,100,150,200,end] if end==259 else np.linspace(1,end,6).astype(int))
        ax.grid(alpha=.17)
    axes.flat[0].legend(loc="upper right",fontsize=7,frameon=False)
    ax=axes.flat[-1]; late=x>=max(5,end-59)
    ax.plot(x[late],y[late],"--",color="#334155",lw=1.45)
    for color,pred in zip(COLORS,preds,strict=True):
        ax.plot(x[late],pred[late],color=color,lw=1.35)
    ax.set(title="Final 60 cycles · zoom",xlim=(int(x[late][0]),end),
           ylim=(min(-4,np.nanmin(np.asarray(preds)[:,late])-2),
                 np.nanmax(np.asarray(preds)[:,late])+4))
    ax.grid(alpha=.17)
    fig.supxlabel("Observed cycle (each point uses only readings through that cycle)")
    fig.supylabel("Remaining useful life (cycles)")
    fig.suptitle(f"Engine {engine} · predictions over its full recorded life\n"
                 f"Dashed = true RUL (failure at cycle {end}); vertical dotted line = validation cutoff {cutoff}",
                 fontsize=12,fontweight="bold")
    fig.savefig(docs/f"{stem}-curves.svg",metadata={"Date":None})
    plt.close(fig)


def draw_test_bands(docs):
    r=table(docs/"fd001-test-predictions.csv")
    truth=np.array([float(z["actual_rul"]) for z in r])
    if len(r)!=100 or len({z["engine"] for z in r})!=100:
        raise ValueError("Expected one prediction row per official test engine")
    y=np.array([[ [float(z[f"{m}_seed_{s}"]) for z in r] for s in SEEDS] for m in MODELS])
    bands=(("0–30",truth<=30),("31–125",(truth>30)&(truth<=125)),(">125",truth>125))
    records=[]
    fig,axes=plt.subplots(1,3,figsize=(10.3,3.4),sharey=True,layout="constrained")
    for ax,(band,mask) in zip(axes,bands,strict=True):
        if not mask.any(): raise ValueError(f"No engines in band {band}")
        sq=(y[:,:,mask]-truth[None,None,mask])**2
        rmse=np.sqrt(sq.mean(axis=-1)).mean(axis=1)
        err=(y[:,:,mask]-truth[None,None,mask]).mean(axis=(1,2))
        for m, v, bias in zip(MODELS, rmse, err, strict=True):
            records.append([band,int(mask.sum()),m,f"{v:.6f}",f"{bias:.6f}"])
        bars=ax.barh(np.arange(5),rmse,color=COLORS,height=.56)
        ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
        ax.set(title=f"True RUL {band} · {mask.sum()} engines",xlim=(0,35))
        ax.grid(axis="x",alpha=.18)
        ax.set_yticks(np.arange(5),LABELS,fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Official test · errors grouped by true remaining life",fontsize=12,fontweight="bold")
    fig.supxlabel("RMSE in cycles (mean of three seed-level RMSEs; lower is better)")
    fig.savefig(docs/"fd001-test-rul-bands.svg",metadata={"Date":None})
    plt.close(fig)
    with (docs/"fd001-test-rul-bands.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["actual_rul_band","engine_count","model","mean_seed_rmse_cycles","mean_signed_error_cycles"])
        writer.writerows(records)


def draw_overview(docs, aggregate):
    metrics = json.loads(aggregate.read_text())["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True,
                             layout="constrained")
    ymax=4.6
    for ax, (split, title) in zip(axes, (("val","Validation · 20 engines"),
                                          ("test","Official test · 100 engines")), strict=True):
        for j,m,color in zip(range(len(MODELS)),MODELS,COLORS,strict=True):
            row=metrics[split][m]["RMSE"]
            mu, sd = float(row["mean"]), float(row["sd"])
            ax.errorbar(mu,j,xerr=sd,fmt="o",color=color,ms=6,capsize=3,
                        elinewidth=1.4)
            ax.text(mu+sd+.65,j,f"{mu:.2f}",va="center",fontsize=8,color=color)
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.set(yticks=np.arange(len(MODELS)),yticklabels=LABELS,xlim=(0,43),
               xticks=[0,10,20,30,40])
        ax.grid(axis="x",alpha=.22)
    axes[0].set_ylim(ymax,-.55)
    fig.suptitle("FD001 benchmark at a glance · lower RMSE is better",fontweight="bold")
    fig.supxlabel("RMSE in cycles · dots are three-seed means, bars are ± one sample SD")
    fig.savefig(docs/"fd001-benchmark-overview.svg",metadata={"Date":None})
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs",type=Path,default=Path("docs"))
    p.add_argument("--engine",type=int,default=7)
    p.add_argument("--aggregate",type=Path,default=Path("results_full_history/aggregate.json"))
    x=p.parse_args()
    draw_curves(x.docs,x.engine)
    draw_test_bands(x.docs)
    draw_overview(x.docs,x.aggregate)
