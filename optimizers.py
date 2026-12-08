"""
optimizers.py - metaheuristics used in the pipeline. All MINIMISE f(x), x in [0,1]^d,
with greedy selection, and return (best_x, best_f, curve, n_evals).

  swwpa  : Skill Waterwheel Plant Algorithm = WWPA [24] + SOA [23]   (task scheduling, Sec. 4.1c)
  apo    : Artificial Protozoa Optimizer [25]                         (ablation)
  sboa   : Secretary Bird Optimization Algorithm [26]                  (ablation)
  apsbo  : proposed APO + SBOA hybrid                                  (task offloading, Sec. 4.3)

APSBO (as implemented here, describe it this way in Eqs. 41-54):
  * APO foraging (autotrophic / heterotrophic) and dormancy are kept unchanged;
  * the APO reproduction step is fused with the SBOA hunting update of the current phase:
        x_new = GLOBAL_SEARCH * x_reproduction + (1 - GLOBAL_SEARCH) * x_sboa_hunting;
  * after foraging, with probability P_REFINE each agent also takes the SBOA escape step
    (local refinement), weighted by LOCAL_SEARCH.
"""
import math
import numpy as np
import config as C


def _levy(d, rng, beta=1.5):
    s = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
         (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return rng.normal(0, s, d) / np.abs(rng.normal(0, 1, d)) ** (1 / beta)


class _Pop:
    def __init__(self, f, d, pop, seed, x0=None):
        self.f, self.d, self.rng = f, d, np.random.default_rng(seed)
        self.X = self.rng.random((pop, d))
        if x0 is not None:
            self.X[0] = x0
        self.F = np.array([f(x) for x in self.X])
        self.n = pop

    def try_(self, i, xn):
        xn = np.clip(xn, C.LB, C.UB)
        fn = self.f(xn); self.n += 1
        if fn < self.F[i]:
            self.X[i], self.F[i] = xn, fn

    @property
    def best(self):
        i = int(np.argmin(self.F)); return self.X[i].copy(), self.F[i]


# --------------------------------------------------------------------------- SBOA pieces
def _sboa_hunt(P, i, t, T, best):
    rng, x, d = P.rng, P.X[i], P.d
    if t < T / 3:                                               # searching for prey
        r1, r2 = rng.choice(len(P.X), 2, replace=False)
        return x + (P.X[r1] - P.X[r2]) * rng.random(d)
    if t < 2 * T / 3:                                           # consuming prey
        return best + np.exp((t / T) ** 4) * (rng.standard_normal(d) - 0.5) * (best - x)
    return best + ((1 - t / T) ** (2 * t / T)) * x * 0.5 * _levy(d, rng)   # attacking prey


def _sboa_escape(P, i, t, T, best):
    rng, x, d = P.rng, P.X[i], P.d
    if rng.random() < 0.5:                                      # camouflage
        return best + (2 * rng.standard_normal(d) - 1) * (1 - t / T) ** 2 * x
    K = round(1 + rng.random())                                 # fly / run away
    return x + rng.random(d) * (P.X[rng.integers(len(P.X))] - K * x)


def sboa(f, d, pop=C.POP_SIZE, T=C.MAX_ITER, seed=0, x0=None):
    P = _Pop(f, d, pop, seed, x0); curve = [P.F.min()]
    for t in range(1, T + 1):
        for i in range(pop):
            P.try_(i, _sboa_hunt(P, i, t, T, P.best[0]))
            P.try_(i, _sboa_escape(P, i, t, T, P.best[0]))
        curve.append(P.F.min())
    return (*P.best, np.array(curve), P.n)


# --------------------------------------------------------------------------- APO pieces
def _mapvec(d, k, rng):
    m = np.zeros(d); m[rng.choice(d, max(1, min(d, k)), replace=False)] = 1; return m


def _apo_forage(P, i, t, T, order):
    """Autotrophic / heterotrophic foraging of protozoan ranked i (Eqs. 29-38)."""
    rng, d, n, eps = P.rng, P.d, len(P.X), 1e-12
    x = P.X[i]
    fct = rng.random() * (1 + math.cos(t / T * math.pi))
    Mf = _mapvec(d, math.ceil(d * (i + 1) / n), rng)
    rank = int(np.where(order == i)[0][0])
    acc = np.zeros(d)
    if rng.random() < 0.5 * (1 + math.cos(t / T * math.pi)):          # autotrophic
        j = rng.integers(n)
        for _ in range(C.APO_NP):
            km = order[rng.integers(0, rank + 1)]
            kp = order[rng.integers(rank, n)]
            w = math.exp(-abs(P.F[km] / (P.F[kp] + eps)))
            acc += w * (P.X[km] - P.X[kp])
        return x + fct * (P.X[j] - x + acc / C.APO_NP) * Mf
    near = (1 + rng.choice([-1, 1]) * rng.random(d) * (1 - t / T)) * x   # heterotrophic
    for k in range(1, C.APO_NP + 1):
        im = order[max(rank - k, 0)]; ip = order[min(rank + k, n - 1)]
        w = math.exp(-abs(P.F[im] / (P.F[ip] + eps)))
        acc += w * (P.X[im] - P.X[ip])
    return x + fct * (near - x + acc / C.APO_NP) * Mf


def _apo_dorm_repro(P, i, rank):
    """Dormancy (Eqs. 39-40) or reproduction (Eq. 41)."""
    rng, d, n = P.rng, P.d, len(P.X)
    if rng.random() < 0.5 * (1 + math.cos((1 - (rank + 1) / n) * math.pi)):
        return C.LB + rng.random(d) * (C.UB - C.LB), "dormancy"
    Mr = _mapvec(d, math.ceil(rng.random() * d), rng)
    return P.X[i] + rng.choice([-1, 1]) * rng.random() * (C.LB + rng.random(d) * (C.UB - C.LB)) * Mr, "repro"


def apo(f, d, pop=C.POP_SIZE, T=C.MAX_ITER, seed=0, x0=None, hybrid=False):
    P = _Pop(f, d, pop, seed, x0); curve = [P.F.min()]
    for t in range(1, T + 1):
        order = np.argsort(P.F)
        n_dr = math.ceil(pop * C.APO_PF_MAX * P.rng.random())
        dr = set(P.rng.choice(pop, n_dr, replace=False).tolist())
        best = P.best[0]
        for i in range(pop):
            rank = int(np.where(order == i)[0][0])
            if i in dr:
                xn, kind = _apo_dorm_repro(P, i, rank)
                if hybrid and kind == "repro":                       # APSBO fusion (Eq. 54)
                    xn = C.GLOBAL_SEARCH * xn + (1 - C.GLOBAL_SEARCH) * _sboa_hunt(P, i, t, T, best)
            else:
                xn = _apo_forage(P, i, t, T, order)
            P.try_(i, xn)
            if hybrid and P.rng.random() < C.P_REFINE:              # SBOA escape refinement
                xe = _sboa_escape(P, i, t, T, P.best[0])
                P.try_(i, C.LOCAL_SEARCH * xe + (1 - C.LOCAL_SEARCH) * P.X[i])
        curve.append(P.F.min())
    return (*P.best, np.array(curve), P.n)


def apsbo(f, d, pop=C.POP_SIZE, T=C.MAX_ITER, seed=0, x0=None):
    return apo(f, d, pop, T, seed, x0, hybrid=True)


# --------------------------------------------------------------------------- SWWPA
def swwpa(f, d, pop=C.POP_SIZE, T=C.MAX_ITER, seed=0, x0=None):
    """WWPA exploration (insect hunting) / exploitation (carrying insect to the tube),
    with the exploitation fused with SOA skill acquisition from better members (expert),
    followed by SOA self-practice with probability P_REFINE."""
    P = _Pop(f, d, pop, seed, x0); curve = [P.F.min()]
    rng = P.rng
    for t in range(1, T + 1):
        K = 1 + 2 * (1 - t / T)
        for i in range(pop):
            x = P.X[i]; best = P.best[0]
            if rng.random() < C.P_EXPLORE * (1 - t / T) + 0.1:          # WWPA exploration
                W = rng.random(d) * 2 * (x + 2 * K)
                xn = x + C.STEP_SCALE * W * (2 * K + rng.random(d)) * rng.choice([-1, 1], d)
            else:                                                       # WWPA + SOA exploitation
                W = rng.random(d) * (K * best + rng.random(d) * x)
                x_w = x + C.STEP_SCALE * K * W * rng.choice([-1, 1], d)
                better = np.where(P.F < P.F[i])[0]
                SE = P.X[rng.choice(better)] if len(better) else best
                x_s = x + rng.random(d) * (SE - rng.integers(1, 3) * x)
                xn = C.SKILL_FACTOR * x_s + (1 - C.SKILL_FACTOR) * x_w
            P.try_(i, xn)
            if rng.random() < C.P_REFINE:                               # SOA self-practice
                P.try_(i, P.X[i] + (1 - 2 * rng.random(d)) * (C.UB - C.LB) / t * C.STEP_SCALE * 10)
        curve.append(P.F.min())
    return (*P.best, np.array(curve), P.n)


OPTIMIZERS = {"SWWPA": swwpa, "APO": apo, "SBOA": sboa, "APSBO": apsbo}
