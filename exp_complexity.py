"""exp_complexity.py - Section 5.8: computational time (s), peak memory (MB, tracemalloc)
and execution overhead (ms/task) of scheduling + offloading, per offloading method."""
import os, time, tracemalloc, pandas as pd
import config as C
from common import parse, energy_model, METHODS
from cloud_env import make_env
from pipeline import schedule_swwpa, run_offloading

a = parse(__doc__, setup=dict(default="Setup-2"), data_size=dict(type=int, default=500),
          n_tasks=dict(type=int, default=C.N_TASKS))
em = energy_model(a); S = C.SETUPS[a.setup]; rows = []
for seed in a.seeds:
    env = make_env(a.n_tasks, S["n_vm"], S["n_pm"], a.data_size, seed)
    for m in METHODS:
        tracemalloc.start(); t0 = time.perf_counter()
        assign, _ = schedule_swwpa(env, em, a.pop, a.iters, seed)
        r = run_offloading(env, assign, m, a.pop, a.iters, seed)
        tot = time.perf_counter() - t0; _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        rows.append({"method": m, "seed": seed, "total_time_s": tot, "offload_time_s": r["time"],
                     "peak_memory_MB": peak / 1e6, "overhead_ms_per_task": 1000 * tot / a.n_tasks,
                     "fitness_evals": r["evals"]})
    print(f"seed {seed} done")
df = pd.DataFrame(rows); od = os.path.join(a.out, "complexity"); os.makedirs(od, exist_ok=True)
df.to_csv(os.path.join(od, "raw_runs.csv"), index=False)
summ = df.groupby("method").agg(["mean", "std"]).drop(columns="seed")
summ.to_csv(os.path.join(od, "complexity_summary.csv")); print(summ)
