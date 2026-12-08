"""exp_convergence.py - convergence of SWWPA (scheduling fitness, Eq. 19) and of APO, SBOA,
APSBO (offloading fitness, Eq. 27), mean over seeds. Outputs results/convergence/..."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import config as C
from common import parse, energy_model, STYLE, LABELS
from cloud_env import make_env
from pipeline import schedule_swwpa, run_offloading

a = parse(__doc__, setup=dict(default="Setup-2"), data_size=dict(type=int, default=500))
em = energy_model(a); S = C.SETUPS[a.setup]; curves = {"SWWPA": [], "APO": [], "SBOA": [], "APSBO": []}
for seed in a.seeds:
    env = make_env(C.N_TASKS, S["n_vm"], S["n_pm"], a.data_size, seed)
    assign, info = schedule_swwpa(env, em, a.pop, a.iters, seed); curves["SWWPA"].append(info["curve"])
    for m in ["APO", "SBOA", "APSBO"]:
        r = run_offloading(env, assign, m, a.pop, a.iters, seed)
        if r["curve"] is not None: curves[m].append(r["curve"])
od = os.path.join(a.out, "convergence"); os.makedirs(od, exist_ok=True)
pd.DataFrame({k: np.mean(v, 0) for k, v in curves.items() if v}).to_csv(os.path.join(od, "convergence_mean.csv"),
                                                                       index_label="iteration")
for title, keys, fname in [("Scheduling (SWWPA)", ["SWWPA"], "scheduling"),
                           ("Offloading", ["APO", "SBOA", "APSBO"], "offloading")]:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for k in keys:
        if curves[k]:
            ax.plot(np.mean(curves[k], 0), color=STYLE.get(k, ("k", ""))[0], lw=1.8, label=LABELS.get(k, k))
    ax.set_xlabel("Iteration", fontweight="bold"); ax.set_ylabel("Best fitness (minimised)", fontweight="bold")
    ax.set_title(title); ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(od, f"{fname}.png"), dpi=300); fig.savefig(os.path.join(od, f"{fname}.svg")); plt.close(fig)
