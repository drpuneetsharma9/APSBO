"""common.py - shared helpers: CLI arguments, energy model, CSV + PNG/SVG figures."""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from energy_predictor import get_energy_model

METHODS = ["No offloading", "Random offloading", "APO", "SBOA", "APSBO"]
LABELS = {"No offloading": "SWWPA schedule, no offloading", "Random offloading": "Random offloading",
          "APO": "APO", "SBOA": "SBOA", "APSBO": "Proposed APSBO"}
STYLE = {"No offloading": ("#7f7f7f", "s"), "Random offloading": ("#8172B2", "D"),
         "APO": ("#4C72B0", "^"), "SBOA": ("#55A868", "v"), "APSBO": ("#C44E52", "o")}
METRIC_LABEL = {"energy": "Energy consumption (J)", "resource_utilization": "Resource utilization",
                "makespan": "Makespan (s)"}


def parse(desc, **extra):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--pop", type=int, default=C.POP_SIZE)
    ap.add_argument("--iters", type=int, default=C.MAX_ITER)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--energy-model", choices=["bilstm", "analytic"], default="bilstm",
                    help="energy term of the scheduling fitness (Bi-LSTM needs TensorFlow)")
    ap.add_argument("--lstm-epochs", type=int, default=C.LSTM_EPOCHS)
    ap.add_argument("--out", default=C.OUT_DIR)
    for k, v in extra.items():
        ap.add_argument("--" + k.replace("_", "-"), **v)
    return ap.parse_args()


def energy_model(a):
    return get_energy_model(a.energy_model, seed=a.seeds[0], epochs=a.lstm_epochs)


def summarise_and_plot(raw, x, xlabel, od, metrics=("energy", "resource_utilization", "makespan"),
                       methods=None, xtick_fmt=None):
    """raw: one row per (x, method, seed). Saves <metric>_mean.csv / _sd.csv (rows = x,
    columns = methods) and one figure per metric (mean +- SD) as PNG and SVG."""
    os.makedirs(od, exist_ok=True)
    raw.to_csv(os.path.join(od, "raw_runs.csv"), index=False)
    methods = [m for m in (methods or METHODS) if m in raw["method"].unique()]
    for met in metrics:
        g = raw.groupby([x, "method"])[met]
        mean = g.mean().unstack()[methods]; sd = g.std().unstack()[methods]
        mean.to_csv(os.path.join(od, f"{met}_mean.csv")); sd.to_csv(os.path.join(od, f"{met}_sd.csv"))
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for m in methods:
            c, mk = STYLE.get(m, ("k", "o"))
            ax.errorbar(mean.index, mean[m], yerr=sd[m].fillna(0), marker=mk, color=c, lw=1.8,
                        ms=6, capsize=3, label=LABELS.get(m, m))
        ax.set_xlabel(xlabel, fontweight="bold"); ax.set_ylabel(METRIC_LABEL.get(met, met), fontweight="bold")
        ax.set_xticks(mean.index)
        if xtick_fmt:
            ax.set_xticklabels([xtick_fmt(v) for v in mean.index])
        ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(od, f"{met}.png"), dpi=300); fig.savefig(os.path.join(od, f"{met}.svg"))
        plt.close(fig)
