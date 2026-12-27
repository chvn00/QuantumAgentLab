"""Drift-aware planning. Job-to-job drift of standard deviation s in ln(lambda), ln(T2) and ln(e) adds a variance D_i to
the frequency of circuit i that more shots cannot reduce. Planner: R_j = V_i/n_j + D_i, one entry per circuit and job.
Update: counts are rescaled to the effective number of shots n/(1 + n D_i/V_i). The assumed s is 0.15 in every arm."""
import json
from multiprocessing import Pool
import numpy as np
import agentlab as g

S = 0.15
ARMS = {"standard": (0, 0), "robust plan": (1, 0), "robust update": (0, 1), "robust both": (1, 1), "grid": ("grid", 0), "grid, robust update": ("grid", 1)}
CHECK = [5, 10, 20, 40]


def drift_var(b, s=S):
    """Posterior mean, over particles, of the first-order variance of each circuit's probability; also mean p(1-p)."""
    w, P = b.stack(); th = np.vstack(b.th); D, h = np.zeros(P.shape[1]), 1e-3
    for c in range(3):
        q = th.copy(); q[:, c] = q[:, c] + h if c < 2 else q[:, c] * np.exp(h)
        D += w @ ((g.probs(q) - P) / h) ** 2 * s ** 2
    return D, w @ (P * (1 - P))


def plan(b, remaining):
    _, C, V = g.moments(b); D, _ = drift_var(b); C = C.copy(); used, chosen, gain, cost = set(), [], 0.0, g.OVERHEAD_S
    r = V[g.KIDX] / g.NSHOT + D[g.KIDX]
    while True:
        u = 0.5 * np.log2(1 + np.maximum(np.diag(C)[g.KIDX], 0) / r)
        ok = (cost + g.SHOT_COST <= remaining) & ~np.isin(g.KIDX, list(used))
        if not ok.any(): break
        sc = np.where(ok, (gain + u) / (cost + g.SHOT_COST), -1); j = int(sc.argmax())
        if chosen and sc[j] <= gain / cost: break
        chosen.append(j); used.add(int(g.KIDX[j])); gain += u[j]; cost += g.SHOT_COST[j]; i = g.KIDX[j]
        C -= np.outer(C[:, i], C[i]) / (C[i, i] + r[j])
    return chosen


def run(arm, seed, drift, budget=40.0):
    how, upd = ARMS[arm]; rng = np.random.default_rng([seed, 1]); h = seed % 4
    truth = g.prior(np.random.default_rng([seed, 2]), h, 1); b = g.Belief(np.random.default_rng([seed, 3])); t, ci, tr, jobs, shots = 0.0, 0, [], 0, []
    while ci < len(CHECK):
        rem = budget - t
        ch = plan(b, rem) if how == 1 else g.choose("grid-25" if how == "grid" else "eig-rate-auto", b, rng, jobs, rem)
        cost = g.OVERHEAD_S + g.SHOT_COST[ch].sum() if ch else np.inf
        while ci < len(CHECK) and t + cost > CHECK[ci]: tr.append([float(b.ph()[h]), float(b.ph().argmax() == h), float(b.ph().max())]); ci += 1
        if ci >= len(CHECK) or not ch: break
        tt = truth.copy()
        if drift: tt[0, :2] += drift * rng.standard_normal(2); tt[0, 2] *= np.exp(drift * rng.standard_normal())
        p = g.probs(tt)[0]; k = [(int(g.KIDX[j]), int(rng.binomial(g.NSHOT[j], p[g.KIDX[j]])), int(g.NSHOT[j])) for j in ch]
        if upd:
            D, V = drift_var(b); f = lambda i, n: 1 / (1 + n * D[i] / V[i]); k = [(i, c * f(i, n), n * f(i, n)) for i, c, n in k]
        b.update(k); t += cost; jobs += 1; shots.append(float(np.mean(g.NSHOT[ch])))
    while len(tr) < len(CHECK): tr.append([float(b.ph()[h]), float(b.ph().argmax() == h), float(b.ph().max())])
    return {"arm": arm, "seed": seed, "drift": drift, "jobs": jobs, "shots": float(np.mean(shots)), "trace": tr}


if __name__ == "__main__":
    with Pool() as pool: R = pool.starmap(run, [(a, s, d) for d in (0.0, 0.15, 0.3) for a in ARMS for s in range(80)], chunksize=4)
    json.dump({"check": CHECK, "assumed": S, "runs": R}, open("../results/robust.json", "w"))
