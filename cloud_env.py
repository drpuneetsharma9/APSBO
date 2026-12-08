"""
cloud_env.py - cloud system model (Section 3) and schedule evaluation (Sections 4.1, 4.2, 5.2).

Entities
  PM  : capacity (MIPS, memory, bandwidth) and power model (idle / max watts)
  VM  : MIPS, memory, bandwidth, failure rate, price; hosted on one PM
  Task: length (MI), input/output data size (KB), memory demand, arrival time, value

A schedule is an integer vector assign[i] = VM index of task i.
"""
import numpy as np
from dataclasses import dataclass
import config as C


@dataclass
class CloudEnv:
    n_task: int
    n_vm: int
    n_pm: int
    task_len: np.ndarray      # MI
    task_in: np.ndarray       # KB
    task_out: np.ndarray      # KB
    task_mem: np.ndarray      # GB
    task_arr: np.ndarray      # s
    task_val: np.ndarray      # task value (priority level 1..10)
    vm_mips: np.ndarray
    vm_mem: np.ndarray
    vm_bw: np.ndarray         # Mbps
    vm_fail: np.ndarray       # failure rate (1/s)
    vm_price: np.ndarray      # cost per second
    vm_pm: np.ndarray         # host PM of each VM
    pm_mips: np.ndarray
    pm_mem: np.ndarray
    pm_bw: np.ndarray
    pm_pidle: np.ndarray
    pm_pmax: np.ndarray
    ET: np.ndarray = None     # execution-time matrix (Eq. 12)  n_task x n_vm
    TT: np.ndarray = None     # transmission-time matrix (Eq. 13)
    order: np.ndarray = None  # task order by priority (Eq. 11)
    norm_lo: np.ndarray = None
    norm_hi: np.ndarray = None


def make_env(n_task, n_vm, n_pm, data_kb, seed=0):
    rng = np.random.default_rng(seed)
    U = lambda r, n: rng.uniform(r[0], r[1], n)
    vm_pm = np.arange(n_vm) % n_pm
    vm_mips = U(C.VM_MIPS, n_vm)
    vm_mem = U(C.VM_MEM_GB, n_vm)
    vm_bw = U(C.VM_BW_MBPS, n_vm)
    pm_mips = np.array([vm_mips[vm_pm == p].sum() for p in range(n_pm)])
    pm_mem = np.array([vm_mem[vm_pm == p].sum() for p in range(n_pm)])
    pm_bw = np.array([vm_bw[vm_pm == p].sum() for p in range(n_pm)])
    env = CloudEnv(
        n_task=n_task, n_vm=n_vm, n_pm=n_pm,
        task_len=U(C.TASK_LENGTH_MI, n_task),
        task_in=data_kb * rng.uniform(0.8, 1.2, n_task),
        task_out=0.3 * data_kb * rng.uniform(0.8, 1.2, n_task),
        task_mem=U((0.1, 1.0), n_task),
        task_arr=np.sort(U((0, 5), n_task)),
        task_val=rng.integers(1, 11, n_task).astype(float),
        vm_mips=vm_mips, vm_mem=vm_mem, vm_bw=vm_bw,
        vm_fail=U((1e-5, 1e-4), n_vm),
        vm_price=0.01 * vm_mips / C.VM_MIPS[1],          # faster VMs cost more
        vm_pm=vm_pm, pm_mips=pm_mips, pm_mem=pm_mem, pm_bw=pm_bw,
        pm_pidle=U(C.PM_P_IDLE_W, n_pm), pm_pmax=U(C.PM_P_MAX_W, n_pm))
    env.ET = env.task_len[:, None] / env.vm_mips[None, :]
    env.TT = (env.task_in + env.task_out)[:, None] * 8 / 1000 / env.vm_bw[None, :]
    # Eq. (11) task priority: value per unit expected execution time, earlier arrival first
    prio = env.task_val / env.ET.mean(1)
    env.order = np.lexsort((env.task_arr, -prio))
    # min-max normalisation bounds for the 9 scheduling terms (Eq. 19), from random schedules
    T = np.array([schedule_terms(env, rng.integers(0, n_vm, n_task), None) for _ in range(200)])
    env.norm_lo, env.norm_hi = T.min(0) * 0.8, T.max(0) * 1.2
    return env


def simulate(env, assign):
    """List-schedule tasks (priority order) on their VMs. Returns start, finish, dur."""
    dur = env.ET[np.arange(env.n_task), assign] + env.TT[np.arange(env.n_task), assign]
    free = np.zeros(env.n_vm)
    start = np.empty(env.n_task)
    for i in env.order:
        v = assign[i]
        s = max(free[v], env.task_arr[i])
        start[i] = s
        free[v] = s + dur[i]
    return start, start + dur, dur


def pm_state(env, assign, start, finish, n_win=None, ref_time=None):
    """Per-PM utilisation (CPU, memory, bandwidth), busy time and power over the makespan.
    With n_win, also returns per-window CPU/memory utilisation (for the Bi-LSTM).
    ref_time: normalise utilisation by a fixed reference time instead of this makespan
    (used by the offloading fitness so that stretching the makespan is never rewarded)."""
    ms = finish.max()
    T = ms if ref_time is None else ref_time
    vm_busy = np.bincount(assign, weights=finish - start, minlength=env.n_vm)
    cpu = np.bincount(env.vm_pm, weights=vm_busy * env.vm_mips, minlength=env.n_pm) / (env.pm_mips * T)
    mem = np.bincount(env.vm_pm[assign], weights=env.task_mem * (finish - start), minlength=env.n_pm) \
        / (env.pm_mem * T)
    data_mbit = (env.task_in + env.task_out) * 8 / 1000
    bw = np.bincount(env.vm_pm[assign], weights=data_mbit, minlength=env.n_pm) / (env.pm_bw * T)
    if ref_time is None:
        cpu, mem, bw = [np.clip(x, 0, 1) for x in (cpu, mem, bw)]
    load = np.array([vm_busy[env.vm_pm == p].max() if np.any(env.vm_pm == p) else 0
                     for p in range(env.n_pm)]) / T        # bottleneck VM busy fraction
    u = np.clip(cpu * T / ms, 0, 1)                              # utilisation over own makespan
    power = env.pm_pidle + (env.pm_pmax - env.pm_pidle) * u     # W  (Eq. 22 / 25)
    energy = power * ms                                          # J  (Eq. 25)
    out = dict(makespan=ms, cpu=cpu, mem=mem, bw=bw, load=load, power=power, energy=energy)
    if n_win:
        edges = np.linspace(0, ms, n_win + 1)
        ov = np.clip(np.minimum(finish[:, None], edges[None, 1:]) -
                     np.maximum(start[:, None], edges[None, :-1]), 0, None)   # n_task x n_win
        wlen = ms / n_win
        pm_of = env.vm_pm[assign]
        mips_t = env.vm_mips[assign]
        wc = np.zeros((env.n_pm, n_win)); wm = np.zeros((env.n_pm, n_win)); we = np.zeros((env.n_pm, n_win))
        for p in range(env.n_pm):
            sel = pm_of == p
            wc[p] = (ov[sel] * mips_t[sel, None]).sum(0) / (env.pm_mips[p] * wlen)
            wm[p] = (ov[sel] * env.task_mem[sel, None]).sum(0) / (env.pm_mem[p] * wlen)
            we[p] = ov[sel].sum(0) / wlen / max(1, np.sum(env.vm_pm == p))
        out["win"] = np.stack([np.clip(wc, 0, 1), np.clip(wm, 0, 1), np.clip(we, 0, 1)], -1)  # PM x win x 3
    return out


def schedule_terms(env, assign, energy_model):
    """Raw values of the 9 scheduling terms of Eq. (19):
    [energy, makespan, reliability, cpu_cost, EST, EFT, priority, exec_time, trans_time]."""
    start, finish, dur = simulate(env, assign)
    if energy_model is None:
        st = pm_state(env, assign, start, finish)
        energy = st["energy"].sum()
    else:
        st = pm_state(env, assign, start, finish, n_win=C.LSTM_TIMESTEPS)
        energy = energy_model.predict_energy(env, st)
    et = env.ET[np.arange(env.n_task), assign]
    tt = env.TT[np.arange(env.n_task), assign]
    rel = np.mean(np.exp(-env.vm_fail[assign] * et))                       # Eq. (16)-(17)
    cost = np.sum(et * env.vm_price[assign])                                # Eq. (18)
    prio_term = np.sum(env.task_val * (finish - env.task_arr)) / env.task_val.sum()
    return np.array([energy, finish.max(), rel, cost, start.mean(), finish.mean(),
                     prio_term, et.sum(), tt.sum()])


def scheduling_fitness(env, assign, energy_model):
    """Eq. (19): equal-weight mean of 9 min-max normalised terms; the complement is used for
    minimisation terms, reliability enters directly. Returned as 1 - F so it is MINIMISED."""
    t = schedule_terms(env, assign, energy_model)
    z = np.clip((t - env.norm_lo) / (env.norm_hi - env.norm_lo + 1e-12), 0, 1)
    benefit = 1 - z
    benefit[2] = z[2]                       # reliability is a maximisation term
    return 1.0 - benefit.mean()


def lcm(env, st):
    """Eq. (26) Load Offloading Measure per PM: mean of normalised load, power, bandwidth,
    memory and energy (power / energy normalised by the PM's maximum)."""
    p_norm = st["power"] / env.pm_pmax
    e_norm = st["energy"] / (env.pm_pmax * st["makespan"])
    return np.mean(np.stack([st["load"], p_norm, st["bw"], st["mem"], e_norm]), 0)


def final_metrics(env, assign, migrated_kb=0.0):
    """Section 5.2: makespan (s), energy (J, incl. migration energy), resource utilisation."""
    start, finish, _ = simulate(env, assign)
    st = pm_state(env, assign, start, finish)
    mig_energy = C.P_MIGRATION_W * migrated_kb * 8 / 1000 / np.mean(env.vm_bw)
    return dict(makespan=st["makespan"],
                energy=st["energy"].sum() + mig_energy,
                resource_utilization=float(np.mean(st["cpu"])),     # Eq. (55)
                load_std=float(np.std(st["load"])))
