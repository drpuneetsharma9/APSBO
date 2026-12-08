"""
pipeline.py - end-to-end model of Fig. 2:
  1. multi-objective task scheduling with SWWPA (fitness Eq. 19, Bi-LSTM predicted energy)
  2. PM load evaluation with the LCM (Eqs. 21-26)
  3. task offloading from overloaded PMs with APSBO (fitness Eq. 27)
  4. final metrics: makespan, energy, resource utilisation (Section 5.2)

Offloading methods: "No offloading", "Random offloading", "APO", "SBOA", "APSBO".
All methods start from the SAME SWWPA schedule, so only the offloading decision differs.
"""
import time
import numpy as np
import config as C
import optimizers as O
from cloud_env import simulate, pm_state, scheduling_fitness, lcm, final_metrics


def decode(x, n):
    return np.minimum((np.asarray(x) * n).astype(int), n - 1)


def schedule_swwpa(env, energy_model, pop=C.POP_SIZE, iters=C.MAX_ITER, seed=0):
    f = lambda x: scheduling_fitness(env, decode(x, env.n_vm), energy_model)
    t0 = time.perf_counter()
    xb, fb, curve, n = O.swwpa(f, env.n_task, pop, iters, seed)
    return decode(xb, env.n_vm), dict(fitness=fb, curve=curve, evals=n, time=time.perf_counter() - t0)


def offload_candidates(env, assign):
    """LCM per PM, min-max normalised across PMs (threshold range 0-1). Returns the tasks to
    offload (from overloaded PMs) and the destination VMs (on non-overloaded PMs)."""
    s, f, dur = simulate(env, assign)
    st = pm_state(env, assign, s, f)
    L = lcm(env, st)
    Ln = (L - L.min()) / (L.max() - L.min() + 1e-12)
    over = np.where(Ln > C.OVERLOAD_THR)[0]
    under = np.where(Ln < C.UNDERLOAD_THR)[0]
    dest_pm = np.setdiff1d(np.arange(env.n_pm), over)
    if len(over) == 0 or len(dest_pm) == 0:
        return np.array([], int), np.array([], int), dict(lcm=Ln, over=over, under=under)
    vm_busy = np.bincount(assign, weights=dur, minlength=env.n_vm)
    on_over = np.where(np.isin(env.vm_pm[assign], over) & (vm_busy[assign] > vm_busy.mean()))[0]
    on_over = on_over[np.argsort(-dur[on_over])][:max(1, int(C.MAX_OFFLOAD_FRAC * env.n_task))]
    dest_vm = np.where(np.isin(env.vm_pm, dest_pm))[0]
    return on_over, dest_vm, dict(lcm=Ln, over=over, under=under)


def offload_fitness_fn(env, assign, tasks, dest_vm):
    """Eq. (27): mean of the five PM metrics - maximum over PMs of load, power, bandwidth and
    memory (normalised by the PM capacity over the PRE-offloading makespan) and the total
    energy incl. migration (normalised by sum(P_max) x that makespan). Minimised.
    Decision value 0 keeps a task on its current VM; otherwise it moves to dest_vm[k]."""
    s0, f0, _ = simulate(env, assign)
    ms0 = f0.max()
    e_ref = np.sum(env.pm_pmax) * ms0
    mig_kb = env.task_in[tasks]

    def apply(x):
        a = assign.copy()
        idx = decode(x, len(dest_vm) + 1)
        mv = idx > 0
        a[tasks[mv]] = dest_vm[idx[mv] - 1]
        return a, mig_kb[mv].sum()

    def f(x):
        a, kb = apply(x)
        s, fi, _ = simulate(env, a)
        st = pm_state(env, a, s, fi, ref_time=ms0)
        mig_e = C.P_MIGRATION_W * kb * 8 / 1000 / np.mean(env.vm_bw)
        comps = [st["load"].max(), (st["power"] / env.pm_pmax).max(), st["bw"].max(),
                 st["mem"].max(), (st["energy"].sum() + mig_e) / e_ref]
        return float(np.mean(comps))
    return f, apply


def run_offloading(env, assign, method, pop=C.POP_SIZE, iters=C.MAX_ITER, seed=0):
    tasks, dest_vm, info = offload_candidates(env, assign)
    t0 = time.perf_counter()
    out = dict(method=method, n_offload_candidates=len(tasks), n_overloaded_pm=len(info["over"]),
               curve=None, evals=0)
    if method == "No offloading" or len(tasks) == 0:
        new, kb = assign, 0.0
    else:
        f, apply = offload_fitness_fn(env, assign, tasks, dest_vm)
        if method == "Random offloading":
            x = np.random.default_rng(seed).random(len(tasks)); out["evals"] = 1
        else:
            x, fb, curve, n = O.OPTIMIZERS[method](f, len(tasks), pop, iters, seed, x0=np.zeros(len(tasks)))
            out.update(curve=curve, evals=n, fitness=fb)
        new, kb = apply(x)
    out["time"] = time.perf_counter() - t0
    out["n_moved"] = int(np.sum(new != assign))
    out.update(final_metrics(env, new, kb))
    return out
