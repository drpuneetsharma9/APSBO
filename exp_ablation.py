"""exp_ablation.py - Section 5.5: APO vs SBOA vs APSBO (same SWWPA schedule), number of
tasks 100-500. Outputs results/ablation/..."""
import os, pandas as pd
import config as C
from common import parse, energy_model, summarise_and_plot
from cloud_env import make_env
from pipeline import schedule_swwpa, run_offloading

a = parse(__doc__, setup=dict(default="Setup-2"), data_size=dict(type=int, default=500),
          tasks=dict(type=int, nargs="+", default=[100, 200, 300, 400, 500]))
em = energy_model(a); S = C.SETUPS[a.setup]; rows = []
methods = ["No offloading", "APO", "SBOA", "APSBO"]
for n in a.tasks:
    for seed in a.seeds:
        env = make_env(n, S["n_vm"], S["n_pm"], a.data_size, seed)
        assign, _ = schedule_swwpa(env, em, a.pop, a.iters, seed)
        for m in methods:
            r = run_offloading(env, assign, m, a.pop, a.iters, seed)
            rows.append({"n_tasks": n, "seed": seed, **{k: v for k, v in r.items() if k != "curve"}})
    print(f"tasks {n} done")
summarise_and_plot(pd.DataFrame(rows), "n_tasks", "Number of tasks", os.path.join(a.out, "ablation"),
                   methods=methods)
