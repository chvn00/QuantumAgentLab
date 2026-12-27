"""Explains the choices of the single-planner agents: what they saw, what they chose, what they said.
   python explain.py ../results/llm_log.jsonl      writes ../results/explain.json"""
import collections, itertools, json, math, re, sys
import numpy as np
from scipy.optimize import minimize
import agentlab as g
from llmq_common import extract_json

FEAT = ["uncertainty", "not yet measured", "deviation seen", "CZ train", "Ramsey", "echo", "length"]
rng = np.random.default_rng(0)


def table(user):
    """Features of the 25 circuits exactly as the prompt shows them."""
    R = re.findall(r"^(\w+): expected p0 ([\d.]+) \+- ([\d.]+); (?:measured ([\d.]+) with (\d+) shots|not measured)", user, re.M); assert len(R) == 25, len(R)
    X = []
    for (k, v), (_, mu, sd, obs, n) in zip(g.KINDS, R):
        L = {"train": g.TRAIN, "ramsey": g.IDLE, "echo": g.IDLE}.get(k)
        X.append([math.log10(float(sd) + 5e-4), float(not n), abs(float(obs) - float(mu)) if n else 0.0, k == "train", k == "ramsey", k == "echo", (L.index(v) / 7 - .5) if L else 0.0])
    return np.array(X, float)


def load(log):
    seg = collections.defaultdict(list)
    for line in open(log):
        r = json.loads(line)
        if r["role"] == "probe": continue
        s = seg[r["model"]]
        if r["seed"] % 1000 == 0 or not s: s.append([])
        s[-1].append(r)
    pos, out, lost = collections.Counter(), [], 0
    for x in json.load(open("../results/decisions.json")):
        m, arm = x["policy"].split(" | "); rows = seg[m][pos[m]]; pos[m] += 1
        if arm != "single": continue
        assert rows[0]["seed"] // 1000 == x["seed"]
        P = {}
        for r in rows:
            if r["role"] == "planner" and extract_json(r["raw"]) is not None: P[re.search(r"time left: ([\d.]+)", r["user"])[1]] = r
        for d in x["decisions"]:
            r = P.get(f"{d['remaining']:.1f}")
            if r is None: lost += 1; continue
            a = np.zeros(25); a[d["circuits"]] = 1; o = np.zeros(25); o[d["circuits_opt"]] = 1
            out.append({"model": m, "device": x["seed"], "step": d["step"], "X": table(r["user"]), "agent": a, "planner": o, "reason": str(extract_json(r["raw"]).get("reason", ""))})
    print("decisions", len(out), "not matched", lost); return out


def fit(X, y, l2=1.0):
    A = np.column_stack([np.ones(len(X)), X])
    def f(b):
        z = A @ b; return np.logaddexp(0, z).sum() - y @ z + l2 / 2 * (b[1:] ** 2).sum(), A.T @ (1 / (1 + np.exp(-z)) - y) + l2 * np.r_[0, b[1:]]
    return minimize(f, np.zeros(A.shape[1]), jac=True, method="BFGS").x


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        k = s == v
        if k.sum() > 1: r[k] = r[k].mean()
    n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def quad(X):
    """All products of two features: a richer surrogate, to see what the additive one misses."""
    return np.column_stack([X] + [X[:, i] * X[:, j] for i, j in itertools.combinations_with_replacement(range(X.shape[1]), 2) if not (i == j and i in (1, 3, 4, 5))])


def analyse(D, who):
    X = np.concatenate([d["X"] for d in D]); y = np.concatenate([d[who] for d in D]); dev = np.repeat([d["device"] for d in D], 25); mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd
    held = {"additive": np.zeros(len(y)), "pairs": np.zeros(len(y))}; Q = quad(Z); Q = (Q - Q.mean(0)) / (Q.std(0) + 1e-9)
    for f in range(5):
        te = dev % 5 == f
        for n, M in (("additive", Z), ("pairs", Q)): b = fit(M[~te], y[~te], 1.0 if n == "additive" else 10.0); held[n][te] = b[0] + M[te] @ b[1:]
    b = fit(Z, y); phi = b[1:] * Z                                # Shapley values of an additive score with the data mean as reference
    ids = np.unique(dev); W = {i: np.where(dev == i)[0] for i in ids}; B = []
    for _ in range(300):
        k = np.concatenate([W[i] for i in rng.choice(ids, len(ids))]); c = fit(Z[k], y[k]); B.append(np.r_[c[1:], np.abs(c[1:] * Z[k]).mean(0)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0); n = len(FEAT)
    # drop in held-out AUC when one feature is shuffled among the circuits of the same decision
    drop = []
    for j in range(n):
        s = []
        for _ in range(10):
            Zp = Z.copy(); p = np.concatenate([i * 25 + rng.permutation(25) for i in range(len(D))]); Zp[:, j] = Z[p, j]; h = np.zeros(len(y))
            for f in range(5): te = dev % 5 == f; c = fit(Z[~te], y[~te]); h[te] = c[0] + Zp[te] @ c[1:]
            s.append(auc(y, h))
        drop.append(auc(y, held["additive"]) - np.mean(s))
    return {"decisions": len(D), "rate": float(y.mean()), "auc_additive": float(auc(y, held["additive"])), "auc_pairs": float(auc(y, held["pairs"])), "beta": b[1:].tolist(), "beta_ci": [lo[:n].tolist(), hi[:n].tolist()],
            "shap": np.abs(phi).mean(0).tolist(), "shap_ci": [lo[n:].tolist(), hi[n:].tolist()], "auc_drop": drop}


WORDS = {"coherent error": (r"coheren|over-?rotat|extra phase|\btrain|\bcz\b", slice(1, 9)), "detuning": (r"detun|ramsey|frequency offset", slice(9, 17)), "T2 decay": (r"\bt2\b|\becho|decoher|dephas", slice(17, 25))}


def stated(D):
    out = {}
    for k, (rx, s) in WORDS.items():
        said = np.array([bool(re.search(rx, re.sub("incoheren", "", d["reason"].lower()))) for d in D]); did = np.array([d["agent"][s].any() for d in D]); opt = np.array([d["planner"][s].any() for d in D]); dv = np.array([d["device"] for d in D])
        def stat(i): return did[i][said[i]].mean() - did[i][~said[i]].mean() if said[i].any() and (~said[i]).any() else np.nan
        bs = []
        for _ in range(2000): bs.append(stat(np.concatenate([np.where(dv == q)[0] for q in rng.choice(np.unique(dv), len(np.unique(dv)))])))
        out[k] = {"said": int(said.sum()), "n": len(D), "did_if_said": float(did[said].mean()) if said.any() else None, "did_if_not": float(did[~said].mean()) if (~said).any() else None, "difference": float(stat(np.arange(len(D)))), "ci": np.nanpercentile(bs, [2.5, 97.5]).tolist(),
                  "did_unsaid": int((did & ~said).sum()), "planner_uses": float(opt.mean())}
    return out


if __name__ == "__main__":
    D = load(sys.argv[1]); R = {"features": FEAT, "models": {}}
    for m in ("qwen3:8b", "deepseek-r1:8b", "gpt-oss:20b"):
        S = [d for d in D if d["model"] == m]; R["models"][m] = {"agent": analyse(S, "agent"), "planner": analyse(S, "planner"), "stated": stated(S)}
        for w in ("agent", "planner"):
            a = R["models"][m][w]; print(m, w, a["decisions"], "rate %.3f AUC %.3f pairs %.3f" % (a["rate"], a["auc_additive"], a["auc_pairs"]), " ".join(f"{n}:{b:+.2f}[{l:+.2f},{h:+.2f}]" for n, b, l, h in zip(FEAT, a["beta"], *a["beta_ci"])), "drop", np.round(a["auc_drop"], 3))
        print({k: (v["said"], v["n"], v["did_if_said"], v["did_if_not"], np.round(v["ci"], 2).tolist(), v["did_unsaid"], round(v["planner_uses"], 2)) for k, v in R["models"][m]["stated"].items()})
    R["examples"] = [{"model": d["model"], "reason": d["reason"], "chosen": [f"{g.KINDS[i][0]}{g.KINDS[i][1]}" for i in np.where(d["agent"])[0]]} for d in D[::60]]
    json.dump(R, open("../results/explain.json", "w"), indent=1)
