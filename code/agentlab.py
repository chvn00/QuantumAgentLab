"""QuantumAgentLab: information per QPU second for device-noise hypotheses."""
import numpy as np
from llmq_common import OVERHEAD_S, REP_DELAY_S

HYP = [(0, 0), (1, 0), (0, 1), (1, 1)]          # (coherent CZ over-rotation, idle detuning)
HNAMES = ["incoherent", "coherent-CZ", "detuning", "both"]
TRAIN = [2, 4, 8, 16, 32, 64, 96, 128]          # number of CZ gates (even)
IDLE = [5, 10, 20, 40, 80, 120, 160, 240]       # microseconds
KINDS = [("readout", 0)] + [("train", n) for n in TRAIN] + \
        [("ramsey", t) for t in IDLE] + [("echo", t) for t in IDLE]
SHOTS = [256, 1024, 4096]
DESIGNS = [(k, v, s) for k, v in KINDS for s in SHOTS]


def duration(kind, v):
    return v * 68e-9 if kind == "train" else (v * 1e-6 if kind in ("ramsey", "echo") else 0.0)


SHOT_COST = np.array([s * (REP_DELAY_S + duration(k, v)) for k, v, s in DESIGNS])
NSHOT = np.array([d[2] for d in DESIGNS])
KIDX = np.array([KINDS.index((k, v)) for k, v, _ in DESIGNS])


def prior(rng, h, n):
    """columns: log lambda, log T2(us), readout e, eps(rad/CZ), delta(rad/us)"""
    c, d = HYP[h]
    return np.column_stack([rng.uniform(np.log(5e-4), np.log(2e-2), n),
                            rng.uniform(np.log(50), np.log(400), n),
                            rng.uniform(0.002, 0.04, n),
                            c * rng.uniform(0.005, 0.08, n),
                            d * rng.uniform(0.005, 0.08, n)])


def probs(th):
    """P(all-zero outcome) of every circuit in KINDS for each parameter row."""
    lam, T2, e, eps, dl = np.exp(th[:, 0]), np.exp(th[:, 1]), th[:, 2], th[:, 3], th[:, 4]
    out = [(1 - e) ** 2]
    for n in TRAIN:
        c, f = np.cos(n * eps), (1 - lam) ** n
        p00, po = (10 + 6 * c) / 16, (2 - 2 * c) / 16
        p00, po = f * p00 + (1 - f) / 4, f * po + (1 - f) / 4
        out.append((1 - e) ** 2 * p00 + 2 * e * (1 - e) * po + e ** 2 * po)
    for det in (dl, 0 * dl):
        for t in IDLE:
            p = 0.5 * (1 + np.exp(-t / T2) * np.cos(det * t))
            out.append((1 - e) * p + e * (1 - p))
    return np.clip(np.array(out).T, 1e-6, 1 - 1e-6)


LO = np.array([np.log(5e-4), np.log(50), 0.002, 0.005, 0.005])
HI = np.array([np.log(2e-2), np.log(400), 0.04, 0.08, 0.08])


class Belief:
    """Tempered sequential Monte Carlo per hypothesis, moved by random-walk Metropolis
    on the full data record, so hypothesis evidences stay unbiased and particles diverse."""
    def __init__(self, rng, n=600):
        self.rng, self.n = rng, n
        self.th = [prior(rng, h, n) for h in range(4)]
        self.lw = [np.full(n, -np.log(n)) for _ in range(4)]
        self.lh = np.full(4, -np.log(4.0))
        self.P = [probs(t) for t in self.th]
        self.K, self.N = np.zeros(len(KINDS)), np.zeros(len(KINDS))

    def ph(self):
        w = np.exp(self.lh - self.lh.max())
        return w / w.sum()

    def update(self, data):
        """data: list of (circuit index, zeros counted, shots) from one job"""
        k, m = np.zeros(len(KINDS)), np.zeros(len(KINDS))
        for i, c, n in data:
            k[i] += c; m[i] += n
        ll = lambda P, a, b: np.log(P) @ a + np.log(1 - P) @ (b - a)
        ref = np.clip(k / np.maximum(m, 1), 1e-3, 1 - 1e-3)          # constant offset, numerics only
        off = k @ np.log(ref) + (m - k) @ np.log(1 - ref)
        for h in range(4):
            free = np.array([True, True, True, HYP[h][0] == 1, HYP[h][1] == 1]); phi = 0.0
            while phi < 1:
                l = ll(self.P[h], k, m) - off
                ess = lambda d: 1 / np.sum((np.exp(d * (l - l.max())) / np.exp(d * (l - l.max())).sum()) ** 2)
                d = 1 - phi
                if ess(d) < self.n / 2:
                    lo, hi = 0.0, d
                    for _ in range(25):
                        mid = (lo + hi) / 2
                        lo, hi = (mid, hi) if ess(mid) > self.n / 2 else (lo, mid)
                    d = max(lo, 1e-9)
                phi = min(1.0, phi + d)
                g = d * l; top = g.max(); self.lh[h] += top + np.log(np.mean(np.exp(g - top)))
                w = np.exp(g - top); u = (self.rng.random() + np.arange(self.n)) / self.n
                idx = np.minimum(np.searchsorted(np.cumsum(w / w.sum()), u), self.n - 1)
                T, P = self.th[h][idx], self.P[h][idx]
                C = np.cov(T[:, free].T) + 1e-14 * np.eye(free.sum()); L = np.linalg.cholesky(C)
                a, b = self.K + phi * k, self.N + phi * m; cur = ll(P, a, b)
                for sc in (1.0, 0.5, 0.2, 1.0, 0.4):
                    Q = T.copy(); Q[:, free] += sc * self.rng.standard_normal((self.n, free.sum())) @ L.T
                    inside = ((Q >= LO) & (Q <= HI))[:, free].all(1); PQ = probs(Q); new = ll(PQ, a, b)
                    acc = inside & (np.log(self.rng.random(self.n)) < new - cur)
                    T[acc], P[acc], cur[acc] = Q[acc], PQ[acc], new[acc]
                self.th[h], self.P[h] = T, P
        self.K += k; self.N += m
        self.lh -= self.lh.max()

    def stack(self):
        w = np.concatenate([p * np.exp(l) for p, l in zip(self.ph(), self.lw)])
        return w / w.sum(), np.vstack(self.P)

    def mean(self):
        ph = self.ph()
        return sum(p * (np.exp(l) @ t) for p, l, t in zip(ph, self.lw, self.th))


def moments(b):
    w, P = b.stack()
    mu = w @ P
    C = (P - mu).T @ ((P - mu) * w[:, None])
    return mu, C, (w @ (P * (1 - P)))


def greedy_batch(b, kmax=None, per_cost=True, remaining=1e9, allowed=None):
    """Greedy Gaussian joint information; stops when bits per QPU second stop rising."""
    _, C, V = moments(b)
    C = C.copy()
    chosen, gain, cost = [], 0.0, OVERHEAD_S
    while True:
        r = V[KIDX] / NSHOT
        g = 0.5 * np.log2(1 + np.diag(C)[KIDX] / r)
        ok = cost + SHOT_COST <= remaining
        if allowed is not None:
            ok = ok & allowed
        if not ok.any():
            break
        score = np.where(ok, g / SHOT_COST if per_cost and kmax is None else
                         (g / (OVERHEAD_S + SHOT_COST) if per_cost else g), -1)
        if kmax is None:                                   # maximise the job's overall rate
            score = np.where(ok, (gain + g) / (cost + SHOT_COST), -1)
        j = int(score.argmax())
        if kmax is None and chosen and score[j] <= gain / cost:
            break
        if kmax is not None and len(chosen) >= kmax:
            break
        chosen.append(j)
        gain += g[j]
        cost += SHOT_COST[j]
        i = KIDX[j]
        C -= np.outer(C[:, i], C[i]) / (C[i, i] + r[j])
        if len(chosen) >= 64:
            break
    return chosen


def fits(chosen, remaining):
    out, c = [], OVERHEAD_S
    for j in chosen:
        if c + SHOT_COST[j] <= remaining:
            out.append(j); c += SHOT_COST[j]
    return out


def choose(policy, b, rng, step, remaining):
    if policy == "random-1":
        return fits([int(rng.integers(len(DESIGNS)))], remaining)
    if policy == "random-16":
        return fits(list(rng.integers(len(DESIGNS), size=16)), remaining)
    if policy == "grid-25":                                  # all circuits, 1024 shots
        return fits([DESIGNS.index((k, v, 1024)) for k, v in KINDS], remaining)
    if policy == "uncertainty-16":
        _, C, _ = moments(b)
        o = np.argsort(-np.diag(C))[:16]
        return fits([DESIGNS.index((*KINDS[i], 1024)) for i in o], remaining)
    if policy == "eig-1":
        return greedy_batch(b, 1, False, remaining)
    if policy == "eig-rate-1":
        return greedy_batch(b, 1, True, remaining)
    if policy == "eig-rate-auto":
        return greedy_batch(b, None, True, remaining)
    raise ValueError(policy)


POLICIES = ["random-1", "random-16", "grid-25", "uncertainty-16", "eig-1", "eig-rate-1", "eig-rate-auto"]
CHECK = [5, 10, 20, 40, 80, 160, 300]


def run(policy, seed, drift=0.0, budget=300.0, chooser=None):
    rng = np.random.default_rng([seed, 1])
    h = seed % 4
    truth = prior(np.random.default_rng([seed, 2]), h, 1)
    b = Belief(np.random.default_rng([seed, 3]))
    t, step, sizes, trace, ci = 0.0, 0, [], [], 0

    def snap():
        m = b.mean()
        return [float(b.ph()[h]), float(b.ph().argmax() == h), float(abs(m[0] - truth[0, 0])),
                float(abs(m[1] - truth[0, 1])), float(abs(m[3] - truth[0, 3]) * 1e3),
                float(abs(m[4] - truth[0, 4]) * 1e3)]
    while ci < len(CHECK):
        ch = (chooser or choose)(policy, b, rng, step, budget - t)
        cost = OVERHEAD_S + SHOT_COST[ch].sum() if ch else np.inf
        while ci < len(CHECK) and t + cost > CHECK[ci]:
            trace.append(snap()); ci += 1
        if ci >= len(CHECK) or not ch:
            break
        tt = truth.copy()
        if drift:
            tt[0, :2] += drift * rng.standard_normal(2)
            tt[0, 2] *= np.exp(drift * rng.standard_normal())
        p = probs(tt)[0]
        b.update([(int(KIDX[j]), int(rng.binomial(NSHOT[j], p[KIDX[j]])), int(NSHOT[j])) for j in ch])
        t += cost; step += 1; sizes.append(len(ch))
    while len(trace) < len(CHECK):
        trace.append(snap())
    return {"policy": policy, "seed": seed, "drift": drift, "hyp": h, "jobs": step, "used_s": float(t),
            "mean_batch": float(np.mean(sizes)) if sizes else 0, "trace": trace}


def circuit(kind, v):
    from qiskit import QuantumCircuit
    if kind in ("readout", "train"):
        qc = QuantumCircuit(2)
        if kind == "train":
            qc.h([0, 1])
            for _ in range(v):
                qc.barrier(); qc.cz(0, 1)
            qc.barrier(); qc.h([0, 1])
    else:
        qc = QuantumCircuit(1)
        qc.sx(0)
        if kind == "ramsey":
            qc.delay(v, 0, unit="us")
        else:
            qc.delay(v / 2, 0, unit="us"); qc.x(0); qc.delay(v / 2, 0, unit="us")
        qc.rz(np.pi if kind == "ramsey" else 0, 0); qc.sx(0)
    qc.measure_all()
    return qc


if __name__ == "__main__":
    import json, sys
    from multiprocessing import Pool
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    jobs = [(p, s, d) for d in (0.0, 0.15) for p in POLICIES for s in range(n)]
    with Pool(4) as pool:
        res = pool.starmap(run, jobs, chunksize=4)
    json.dump({"check": CHECK, "runs": res}, open("../results/simulation.json", "w"))
