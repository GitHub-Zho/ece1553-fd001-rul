"""Audit and plot the matched FD001 80-epoch sensitivity run."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from render_review import NAMES, SEEDS, csv_rows, index_predictions, reference_labels

LABEL = dict(mlp="MLP (dense)", mlp_stride5="MLP (stride-5)", gru="GRU", lstm="LSTM")
COLORS=("#225baa","#a34a1d","#11746b")
KEYS=("baseline","best80","last80")


def load_history(path):
    return np.array([[int(r["epoch"]), float(r["train_capped_MSE_cycles_squared"]),
                      float(r["validation_RMSE_cycles"])] for r in csv_rows(path)])


def fmt(xs):
    return f"{np.mean(xs):.2f} ± {np.std(xs, ddof=1):.2f}"


def run(root, output):
    frozen = root / "results_full_history"
    no_stop = root / "results_no_patience"
    expected = reference_labels(root)
    output.mkdir(exist_ok=True, parents=True)
    per_seed = {}
    histories = {}
    for model in NAMES:
        for seed in SEEDS:
            old = frozen / model / "final" / f"seed_{seed}"
            new = no_stop / model / f"seed_{seed}"
            h0, h = map(load_history,(old/"history.csv",new/"history.csv"))
            if not np.array_equal(h[:,0],np.arange(1,81)):
                raise ValueError((model,seed,"Expected 80 consecutive epochs"))
            np.testing.assert_allclose(h[:len(h0)],h0,rtol=2e-6,atol=2e-6,
                                       err_msg=f"{model} {seed}: old and new histories disagree before stop")
            i0,i1=int(np.argmin(h0[:,2])),int(np.argmin(h[:,2]))
            row = {"model":model,"seed":seed,"old_stop":len(h0),"old_best":i0+1,
                   "new_best":i1+1,"old_best_train_mse":h0[i0,1],
                   "new_best_train_mse":h[i1,1],"epoch80_train_mse":h[-1,1]}
            for split, labels in expected.items():
                names=(old/f"{split}_predictions.csv",new/f"{split}_predictions.csv",
                       new/f"epoch80_predictions_{split}.csv")
                for key,path in zip(KEYS,names,strict=True):
                    preds=index_predictions(path)
                    if preds.keys()!=labels.keys() or any(preds[k][0]!=y for k,y in labels.items()):
                        raise ValueError((model,seed,split,key,"endpoint or label drift"))
                    row[f"{split}_{key}_rmse"]=float(np.sqrt(np.mean(
                        [(preds[k][1]-y)**2 for k,y in labels.items()])))
                np.testing.assert_allclose(
                    [row[f"val_{k}_rmse"] for k in KEYS],
                    [h0[i0,2],h[i1,2],h[-1,2]],rtol=2e-6,atol=2e-6)
            per_seed[model,seed]=row
            histories[model,seed]=(h0,h)
    with (output/"fd001-patience-by-seed.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=next(iter(per_seed.values())).keys())
        writer.writeheader()
        writer.writerows(per_seed.values())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for idx,(metric,name) in enumerate((
            ("Training MSE on capped labels (cycles²)","fd001-patience-training.svg"),
            ("Validation RMSE on uncapped labels (cycles)","fd001-patience-validation.svg")),1):
        fig,axes=plt.subplots(2,2,figsize=(10.5,7.2),sharex=True,constrained_layout=True)
        for model,ax in zip(NAMES,axes.flat,strict=True):
            for seed,color in zip(SEEDS,COLORS,strict=True):
                h0,h=histories[model,seed]
                chosen=per_seed[model,seed]["new_best"]-1
                ax.plot(h[:,0],h[:,idx],c=color,label=f"Seed {seed}")
                ax.scatter(h0[-1,0],h0[-1,idx],marker="x",color=color,zorder=4)
                ax.scatter(h[chosen,0],h[chosen,idx],marker="o",color=color,edgecolor="white",zorder=5)
            ax.set(title=LABEL[model],xlabel="Epoch")
            ax.grid(alpha=.18)
        axes.flat[0].legend(frameon=False,fontsize=8)
        fig.supylabel(metric)
        fig.suptitle("FD001 · No early stopping (80 epochs)\n× = original stopping point; ● = best validation epoch of the full run")
        fig.savefig(output/name,metadata={"Date":None})
        plt.close(fig)
    report=["# FD001: What changes without early stopping?","",
            "A matched sensitivity experiment for the existing 5-cycle MLP and full-history GRU/LSTM benchmark. This is not a replacement leaderboard.","",
            "The split, input protocol, target cap, batch order, frozen widths and learning rates, and seeds 42–44 were held fixed. All 12 runs trained for 80 epochs, with no patience condition. The unchanged learning-curve prefixes reproduce through the original stopping point. No hyperparameters were re-tuned. We report three checkpoint choices: the original patience-10 checkpoint, the lowest validation RMSE over all 80 epochs, and epoch 80 regardless of validation. Test metrics are retrospective sensitivity checks on a previously used split and did not determine the checkpoint.","",
            "## Validation and official test RMSE","",
            "Means ± sample SD over three seeds; lower is better. Units are operating cycles.","",
            "| Split | Model | Patience 10: val-best | All 80: val-best | All 80: epoch 80 |",
            "| --- | --- | ---: | ---: | ---: |"]
    for split in expected:
        for m in NAMES:
            rows=[per_seed[m,v] for v in SEEDS]
            report.append(f"| {'Validation' if split=='val' else 'Official test'} | {LABEL[m]} | "+" | ".join(fmt([r[f"{split}_{k}_rmse"] for r in rows]) for k in KEYS)+" |")
    report+=["","## GRU and LSTM seed-by-seed","",
             "| Model | Seed | Original best / stop | New best / stop | Val: old → new-best → epoch 80 | Test: old → new-best → epoch 80 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in ("gru","lstm"):
        for seed in SEEDS:
            r=per_seed[m,seed]
            f=lambda split:" → ".join(f"{r[f'{split}_{k}_rmse']:.2f}" for k in KEYS)
            report.append(f"| {m.upper()} | {seed} | {r['old_best']} / {r['old_stop']} | {r['new_best']} / 80 | {f('val')} | {f('test')} |")
    ci=json.loads((no_stop/"aggregate.json").read_text())["paired_bootstrap_RMSE"]
    report+=["","## Paired changes in RMSE","",
             "The differences below use the same engines in each condition and 5,000 engine bootstrap resamples. The interval is conditional on these fitted seeds.","",
             "| Pair (first minus second) | Validation Δ [95% interval] | Test Δ [95% interval] |",
             "| --- | ---: | ---: |"]
    for m in NAMES:
        pair=f"{m}_no_patience_best_minus_original_best"
        items=[ci[split][pair] for split in expected]
        report.append(f"| {LABEL[m]}: full-run best − original best | "+" | ".join(
            f"{v['delta']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]" for v in items)+" |")
    rsp=[ci[split]["lstm_minus_gru_no_patience_best"] for split in expected]
    report.append("| LSTM − GRU: full-run best | "+" | ".join(
        f"{v['delta']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]" for v in rsp)+" |")
    report+=["","## Reading the curves","",
             "![Validation curves with the original stop and full-run checkpoint](fd001-patience-validation.svg)","",
             "[Training loss curves](fd001-patience-training.svg) · [Full per-seed comparison CSV](fd001-patience-by-seed.csv)","",
             "Training loss and validation RMSE measure different things. A falling training loss shows the model is fitting its capped training targets better; lower uncapped validation RMSE is separate evidence that it generalizes better on these held-out engines.","",
             "## Interpretation",""]
    for model in ("lstm","gru"):
        rr=[per_seed[model,s] for s in SEEDS]
        rescued=[r['seed'] for r in rr if r['new_best']>r['old_stop']]
        val=np.mean([r['val_best80_rmse']-r['val_baseline_rmse'] for r in rr])
        test=np.mean([r['test_best80_rmse']-r['test_baseline_rmse'] for r in rr])
        correction="None of the seeds selected a checkpoint after the old stop." if not rescued else "A better validation checkpoint was found after the old stop for seed(s) " + ", ".join(map(str,rescued)) + "."
        report.append(f"- **{LABEL[model]}:** {correction} Full-run best minus original best was {val:+.2f} cycles on validation and {test:+.2f} cycles on official test.")
    report += ["", "Validation-selected checkpoints can move when we extend the search over epochs. This experiment checks the effect of the stopping rule at the same hyperparameters; it does not diagnose dataset size or prove a model family is intrinsically easier to optimize.", ""]
    (output/"fd001-patience-ablation.md").write_text("\n".join(report),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="docs",type=Path)
    args=p.parse_args()
    run(Path(__file__).resolve().parent,args.out)
