"""exp_setups.py - Section 5.4: Setups 1-4 (VM/PM counts), data size 100-500 KB.
For every (setup, data size, seed): one SWWPA schedule, then each offloading method.
Outputs results/setups/<Setup-k>/{energy,resource_utilization,makespan}.{csv,png,svg}"""
import os, numpy as np, pandas as pd
import config as C
from common import parse, energy_model, summarise_and_plot, METHODS
from cloud_env import make_env
from pipeline import schedule_swwpa, run_offloading

a = parse(__doc__, n_tasks=dict(type=int, default=C.N_TASKS),
          data_sizes=dict(type=int, nargs="+", default=C.DATA_SIZES_KB),
          setups=dict(nargs="+", default=list(C.SETUPS)))
em = energy_model(a)
for name in a.setups:
    S = C.SETUPS[name]; rows = []
    for ds in a.data_sizes:
        for seed in a.seeds:
            env = make_env(a.n_tasks, S["n_vm"], S["n_pm"], ds, seed)
            assign, _ = schedule_swwpa(env, em, a.pop, a.iters, seed)
            for m in METHODS:
                r = run_offloading(env, assign, m, a.pop, a.iters, seed)
                rows.append({"data_size_kb": ds, "seed": seed, **{k: v for k, v in r.items() if k != "curve"}})
            print(f"{name} {ds} KB seed {seed}: " + ", ".join(
                f"{r['method']} E={r['energy']:.0f}" for r in rows[-len(METHODS):]))
    summarise_and_plot(pd.DataFrame(rows), "data_size_kb", "Data size (KB)",
                       os.path.join(a.out, "setups", name))
print("done")
