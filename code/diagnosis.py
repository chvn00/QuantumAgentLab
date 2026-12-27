"""Mechanisms outside the coded likelihood. All 25 circuits are measured with 4096 shots; the four-hypothesis
model is fitted; the question is whether, and why, it fails."""
import numpy as np
from scipy.optimize import minimize
import agentlab as g

MECH = ["none", "heating", "leakage", "beating", "slow-noise", "pulse-error"]
TEXT = {"none": "none: the four-hypothesis model describes the data; residuals are ordinary shot noise",
        "heating": "heating: the error of each CZ gate grows along the train, so late gates are worse than early ones",
        "leakage": "leakage: some population leaves the qubit levels at every CZ and is always read as 1, so long trains fall below the usual floor of 0.25",
        "beating": "beating: the idle qubit switches between two frequencies, so ramsey shows two superposed oscillations while echo is normal",
        "slow-noise": "slow-noise: slow frequency fluctuations give ramsey a Gaussian-shaped decay, faster than echo and without oscillation; echo refocuses them",
        "pulse-error": "pulse-error: the refocusing pulse of the echo is imperfect, so every echo circuit loses contrast by a similar factor, even at short times"}
N, T = np.array(g.TRAIN, float), np.array(g.IDLE, float)
PRIOR = {"none": (0, 0), "heating": (0.05, 0.25), "leakage": (0.004, 0.02), "beating": (0.015, 0.06), "slow-noise": (30, 120), "pulse-error": (0.03, 0.12)}


def model(th, mech="none", z=0.0):
    """P(all-zero outcome) of the 25 circuits. th as in agentlab.prior; z is the strength of the mechanism."""
    lam, T2, e, eps, d = np.exp(th[0]), np.exp(th[1]), th[2], th[3], th[4]
    f = (1 - lam) ** N; stay = np.ones_like(N)
    if mech == "heating":
        f = np.exp(np.cumsum(np.log1p(-np.minimum(lam * (1 + z * np.arange(128)), 0.5))))[N.astype(int) - 1]
    if mech == "leakage":
        stay = (1 - z) ** N
    c = np.cos(N * eps); p00, po = f * (10 + 6 * c) / 16 + (1 - f) / 4, f * (2 - 2 * c) / 16 + (1 - f) / 4
    p00, po = stay * p00, stay * po; p11 = 1 - p00 - 2 * po
    train = (1 - e) ** 2 * p00 + 2 * e * (1 - e) * po + e ** 2 * p11
    env = np.exp(-T / T2); osc = np.cos(d * T)
    if mech == "beating": osc = osc * np.cos(z * T)
    ram = env * osc * (np.exp(-(T / z) ** 2) if mech == "slow-noise" else 1)
    ech = env * ((1 - 2 * z) if mech == "pulse-error" else 1)
    r = lambda s: (1 - e) * (1 + s) / 2 + e * (1 - s) / 2
    return np.clip(np.r_[(1 - e) ** 2, train, r(ram), r(ech)], 1e-6, 1 - 1e-6)


def device(seed):
    """Hidden device: mechanism = seed mod 6, base hypothesis balanced over blocks of 24."""
    m = MECH[seed % 6]; h = (seed // 6) % 4; rng = np.random.default_rng([seed, 11])
    if m == "slow-noise": h = h % 2                                    # no constant detuning
    if m == "beating": h = 2 + h % 2                                   # a detuning is needed for two frequencies
    th = g.prior(rng, h, 1)[0]; th[0] = rng.uniform(np.log(5e-4), np.log(5e-3)); z = rng.uniform(*PRIOR[m])
    k = rng.binomial(4096, model(th, m, z)); return {"seed": seed, "mechanism": m, "hyp": h, "theta": th.tolist(), "z": z, "counts": k.tolist()}


def nll(p, k, n=4096): return -(k * np.log(p) + (n - k) * np.log(1 - p)).sum()


def fit(k, mech="none", draws=1500, polish=6, seed=0):
    """Maximum likelihood over the union of the four hypotheses, optionally with one coded mechanism.
    The best of many random points are polished, because the likelihood is multimodal in eps and delta."""
    rng = np.random.default_rng(seed); zl, zh = PRIOR[mech]
    b = [(np.log(1e-4), np.log(5e-2)), (np.log(50), np.log(400)), (0.002, 0.06), (0.0, g.HI[3]), (0.0, g.HI[4])] + ([(0.5 * zl, 1.5 * zh)] if mech != "none" else [])
    lo, hi = np.array(b).T; X = lo + (hi - lo) * rng.random((draws, len(b))); X[::2, 3] = 0; X[::4, 4] = 0; X[1::4, 4] = 0
    f = lambda x: nll(model(x[:5], mech, x[5] if len(x) > 5 else 0.0), k)
    order = np.argsort([f(x) for x in X])[:polish]
    best = min((minimize(f, X[i], method="L-BFGS-B", bounds=b) for i in order), key=lambda r: r.fun)
    return best.x, float(best.fun)


def analyse(d):
    """Fit of the working model, residuals, goodness of fit, and three non-LLM classifiers."""
    from scipy.stats import chi2
    k = np.array(d["counts"]); x, f0 = fit(k); p = model(x); s = np.sqrt(p * (1 - p) / 4096); z = (k / 4096 - p) / s
    X2 = float((z ** 2).sum()); pv = float(chi2.sf(X2, 25 - 5)); fam = [X2 and float((z[1 + 8 * i:9 + 8 * i] ** 2).sum()) for i in range(3)]
    out = {**d, "fit": x.tolist(), "p_fit": p.tolist(), "z": z.tolist(), "chi2": X2, "p_value": pv, "z_strength": d["z"]}
    # residual rule: reject the model at 1%; blame the family with the largest misfit
    out["rule"] = "none" if pv > 0.01 else [("leakage" if (k[8] / 4096) < 0.24 else "heating"), ("beating" if (k[9:17] / 4096).min() < 0.4 else "slow-noise"), "pulse-error"][int(np.argmax(fam))]
    # upper reference: every mechanism coded as a likelihood, compared by BIC
    bic = {"none": 2 * f0 + 5 * np.log(25 * 4096)}
    for m in MECH[1:]: bic[m] = 2 * fit(k, m)[1] + 6 * np.log(25 * 4096)
    out["bic"] = min(bic, key=bic.get); return out


if __name__ == "__main__":
    import json
    from multiprocessing import Pool
    with Pool() as p: out = p.map(analyse, [device(s) for s in list(range(120)) + list(range(2000, 2006))], chunksize=2)
    json.dump(out, open("../results/diagnosis_data.json", "w"))
