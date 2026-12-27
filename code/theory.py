"""Numerical checks of the propositions: optimality certificates of greedy jobs, exact optima on reduced menus, effect of the
overhead, accuracy of the Gaussian information, optimal probe lengths, and overhead sensitivity of whole campaigns."""
import json
from itertools import combinations
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import binom
import agentlab as g


def beliefs(seed):
    """Belief states met by the rate-optimal planner before each job of one campaign (up to 20 s)."""
    rng = np.random.default_rng([seed, 1]); truth = g.prior(np.random.default_rng([seed, 2]), seed % 4, 1); b = g.Belief(np.random.default_rng([seed, 3])); t = 0.0
    while t < 20:
        yield b
        ch = g.greedy_batch(b); p = g.probs(truth)[0]; t += g.OVERHEAD_S + g.SHOT_COST[ch].sum()
        b.update([(int(g.KIDX[j]), int(rng.binomial(g.NSHOT[j], p[g.KIDX[j]])), int(g.NSHOT[j])) for j in ch])


def gains(C, V, idx): return 0.5 * np.log2(1 + np.maximum(np.diag(C)[g.KIDX[idx]], 0) / (V[g.KIDX[idx]] / g.NSHOT[idx]))


def greedy(C, V, idx, c0, repeat=True):
    """Greedy job on the designs idx. Returns information, shot cost, size, and (I, gains) after every prefix."""
    C = C.copy(); I = c = 0.0; pre = [(0.0, gains(C, V, idx))]; used = np.zeros(len(idx), bool); n = 0
    while True:
        u = pre[-1][1]; rate = np.where(used & (not repeat), -1, (I + u) / (c0 + c + g.SHOT_COST[idx])); j = int(rate.argmax())
        if n and rate[j] <= I / (c0 + c): return I, c, n, pre
        I += u[j]; c += g.SHOT_COST[idx[j]]; n += 1; used[j] = True; i = g.KIDX[idx[j]]
        C -= np.outer(C[:, i], C[i]) / (C[i, i] + V[i] / g.NSHOT[idx[j]]); pre.append((I, gains(C, V, idx)))


def dual(pre, cost, c0, r):
    """Smallest x such that no set of distinct designs can have a rate above x (submodular dual bound)."""
    F = lambda x: min(I + np.maximum(u - x * cost, 0).sum() for I, u in pre) - x * c0
    return brentq(F, r * (1 - 1e-9), 1e3) if F(r * (1 - 1e-9)) > 0 else r


def brute(C, V, idx, c0):
    """Best rate over all non-empty sets of distinct designs."""
    k = g.KIDX[idx]; A = C[np.ix_(k, k)] / np.sqrt(np.outer(V[k] / g.NSHOT[idx], V[k] / g.NSHOT[idx])); best = 0.0
    for m in range(1, len(idx) + 1):
        S = np.array(list(combinations(range(len(idx)), m))); M = np.eye(m) + A[S[:, :, None], S[:, None, :]]
        best = max(best, float((0.5 * np.linalg.slogdet(M)[1] / np.log(2) / (c0 + g.SHOT_COST[idx][S].sum(1))).max()))
    return best


def exact_mi(p, w, n):
    """Mutual information (bits) between the particle index and a binomial count of n shots."""
    k = np.arange(n + 1); L = binom.pmf(k[None], n, p[:, None]); q = w @ L
    with np.errstate(divide="ignore", invalid="ignore"): t = np.where(L > 1e-290, L * np.log2(L / q), 0)
    return float(w @ t.sum(1))


def one(seed):
    out = []; rng = np.random.default_rng([seed, 21]); al = np.arange(len(g.DESIGNS))
    for step, b in enumerate(beliefs(seed)):
        _, C, V = g.moments(b); rec = {"seed": seed, "step": step, "c0": {}}
        for c0 in (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32):
            I, c, n, pre = greedy(C, V, al, c0); r = I / (c0 + c)
            rec["c0"][c0] = {"rate": r, "cost": c, "n": n, "cert": 1 / (1 + c / c0), "dual": r / dual(pre, g.SHOT_COST, c0, r)}
        sub = np.sort(rng.choice(al, 12, replace=False)); I, c, n, pre = greedy(C, V, sub, 2.0, repeat=False); o = brute(C, V, sub, 2.0)
        rec["small"] = {"ratio": I / (2 + c) / o, "cert": 1 / (1 + c / 2), "dual": I / (2 + c) / dual(pre, g.SHOT_COST[sub], 2.0, I / (2 + c))}
        if step < 3:
            w, P = b.stack(); pick = rng.choice(len(w), 500, p=w); js = al[(g.NSHOT < 4096)]; js = rng.choice(js, 12, replace=False)
            p = P[pick]; Cs = p.var(0); Vs = (p * (1 - p)).mean(0)
            rec["mi"] = [[int(j), 0.5 * float(np.log2(1 + Cs[g.KIDX[j]] / (Vs[g.KIDX[j]] / g.NSHOT[j]))), exact_mi(p[:, g.KIDX[j]], np.full(500, 1 / 500), int(g.NSHOT[j]))] for j in js]
        out.append(rec)
    return out


def campaign(a):
    policy, seed, c0 = a; g.OVERHEAD_S = c0; g.CHECK = [2.5, 5, 7.5, 10, 15, 20, 30, 40, 60, 80]
    r = g.run(policy, seed, 0.0, 80.0); return {"policy": policy, "seed": seed, "c0": c0, "trace": [x[0] for x in r["trace"]], "batch": r["mean_batch"]}


def probes():
    """Dimensionless optimal lengths: x = -n ln(1-lambda) for the train, y = t/T2 for the idle sequences."""
    Fl = lambda x: x ** 2 * np.exp(-2 * x) / ((1 + 3 * np.exp(-x)) * (1 - np.exp(-x)))
    x = minimize_scalar(lambda x: -Fl(x), bounds=(0.01, 5), method="bounded").x; y = brentq(lambda y: 1 - np.exp(-2 * y) - y, 0.1, 2)
    y_cost = {T: float(minimize_scalar(lambda y: -(y ** 2 / np.expm1(2 * y)) / (250 + y * T), bounds=(0.01, 3), method="bounded").x) for T in (50, 100, 200, 400)}
    return {"x_train": float(x), "y_idle": float(y), "y_idle_per_second": y_cost}


if __name__ == "__main__":
    with Pool() as p:
        B = [r for x in p.map(one, range(40)) for r in x]
        K = p.map(campaign, [(q, s, c) for c in (0.5, 2.0, 8.0) for q in ("eig-rate-1", "eig-rate-auto", "grid-25") for s in range(40)], chunksize=2)
    json.dump({"probes": probes(), "beliefs": B, "check": [2.5, 5, 7.5, 10, 15, 20, 30, 40, 60, 80], "campaigns": K}, open("../results/theory.json", "w"))
