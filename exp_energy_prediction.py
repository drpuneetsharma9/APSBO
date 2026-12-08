"""exp_energy_prediction.py - Section 5.7: energy prediction MSE vs number of tasks
(100-500). Bi-LSTM (paper configuration) vs Linear regression, Random forest and MLP
(sklearn substitutes; the paper's NeurstrucEnergy / ESNCNN / ELNET-BDE are not included).
Training data: synthetic simulator trace per task count, or --trace your_trace.csv."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import config as C
from common import parse
from energy_predictor import build_synthetic_trace, load_trace_csv, train_energy_model

a = parse(__doc__, tasks=dict(type=int, nargs="+", default=[100, 200, 300, 400, 500]),
          trace=dict(default=None, help="CSV: machine_id,timestamp,cpu_util,mem_util,exec_time,energy"))
od = os.path.join(a.out, "energy_prediction"); os.makedirs(od, exist_ok=True)
rows = []
for n in a.tasks:
    for seed in a.seeds:
        X, y = load_trace_csv(a.trace) if a.trace else build_synthetic_trace(n_task=n, seed=seed)
        try:
            _, mse, _ = train_energy_model(X, y, seed=seed, epochs=a.lstm_epochs)
        except ImportError:
            print("TensorFlow not installed: Bi-LSTM skipped (pip install tensorflow)"); mse = float("nan")
        rng = np.random.default_rng(seed); idx = rng.permutation(len(X)); ntr = int(C.LSTM_SPLIT * len(X))
        Xf = X.reshape(len(X), -1); tr, te = idx[:ntr], idx[ntr:]
        res = {"Bi-LSTM": mse}
        for name, mdl in [("Linear regression", LinearRegression()),
                          ("Random forest", RandomForestRegressor(200, random_state=seed, n_jobs=-1)),
                          ("MLP", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed))]:
            mdl.fit(Xf[tr], y[tr]); res[name] = float(np.mean((mdl.predict(Xf[te]) - y[te]) ** 2))
        rows += [{"n_tasks": n, "seed": seed, "model": k, "mse": v} for k, v in res.items()]
        print(n, seed, {k: round(v, 5) for k, v in res.items()})
df = pd.DataFrame(rows); df.to_csv(os.path.join(od, "raw_runs.csv"), index=False)
mean = df.groupby(["n_tasks", "model"]).mse.mean().unstack(); sd = df.groupby(["n_tasks", "model"]).mse.std().unstack()
mean.to_csv(os.path.join(od, "mse_mean.csv")); sd.to_csv(os.path.join(od, "mse_sd.csv"))
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for m in mean.columns:
    ax.errorbar(mean.index, mean[m], yerr=sd[m].fillna(0), marker="o", lw=1.8, capsize=3, label=m)
ax.set_xlabel("Number of tasks", fontweight="bold"); ax.set_ylabel("MSE", fontweight="bold")
ax.set_xticks(mean.index); ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(od, "mse.png"), dpi=300); fig.savefig(os.path.join(od, "mse.svg"))
