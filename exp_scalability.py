"""exp_scalability.py - Section 5.6: scalability vs (a) number of tasks, (b) number of VMs,
(c) number of PMs. Outputs results/scalability/{tasks,vms,pms}/..."""
import os, pandas as pd
from common import parse, energy_model, summarise_and_plot, METHODS
from cloud_env import make_env
from pipeline import schedule_swwpa, run_offloading

a = parse(__doc__, data_size=dict(type=int, default=500),
          tasks=dict(type=int, nargs="+", default=[100, 200, 300, 400, 500]),
          vms=dict(type=int, nargs="+", default=[10, 20, 30, 40, 50]),
          pms=dict(type=int, nargs="+", default=[4, 8, 12, 16, 20]),
          base_tasks=dict(type=int, default=300), base_vms=dict(type=int, default=20),
          base_pms=dict(type=int, default=10))
em = energy_model(a)
studies = {"tasks": [(n, a.base_vms, a.base_pms) for n in a.tasks],
           "vms":   [(a.base_tasks, v, min(a.base_pms, v)) for v in a.vms],
           "pms":   [(a.base_tasks, max(a.base_vms, p), p) for p in a.pms]}
xcol = {"tasks": ("n_tasks", "Number of tasks"), "vms": ("n_vm", "Number of VMs"), "pms": ("n_pm", "Number of PMs")}
for study, grid in studies.items():
    rows = []
    for n, v, p in grid:
        for seed in a.seeds:
            env = make_env(n, v, p, a.data_size, seed)
            assign, _ = schedule_swwpa(env, em, a.pop, a.iters, seed)
            for m in METHODS:
                r = run_offloading(env, assign, m, a.pop, a.iters, seed)
                rows.append({"n_tasks": n, "n_vm": v, "n_pm": p, "seed": seed,
                             **{k: val for k, val in r.items() if k != "curve"}})
        print(f"{study}: tasks={n} VMs={v} PMs={p} done")
    summarise_and_plot(pd.DataFrame(rows), xcol[study][0], xcol[study][1],
                       os.path.join(a.out, "scalability", study))
