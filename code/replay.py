"""Replays every LLM campaign from its log and measures each decision against the rate-optimal job.
   python replay.py ../results/llm_log.jsonl"""
import collections, json, re, sys
from multiprocessing import Pool
import numpy as np
import agentlab as g
import agents
from llmq_common import extract_json


class Recorded:
    """Returns the logged answers in order; counts prompts that differ from the logged ones."""
    def __init__(self, rows): self.rows, self.calls, self.diff = rows, 0, 0.0

    def ask(self, system, user, retries=1, role="agent"):
        for _ in range(retries + 1):
            if self.calls >= len(self.rows): return None
            r = self.rows[self.calls]; self.calls += 1
            a, b = [np.array(re.findall(r"\d+\.\d+", t), float) for t in (user, r["user"])]
            self.diff = max(self.diff, np.abs(a - b).max() if len(a) == len(b) else np.inf)
            p = extract_json(r["raw"])
            if p is not None: return p
        return None


def info(b, ids):
    """Joint Gaussian information (bits) of a job, Equation (info)."""
    _, C, V = g.moments(b); K = g.KIDX[ids]; R = V[K] / g.NSHOT[ids]
    return 0.5 * np.linalg.slogdet(np.eye(len(ids)) + C[np.ix_(K, K)] / np.sqrt(np.outer(R, R)))[1] / np.log(2)


def cost(ids): return g.OVERHEAD_S + g.SHOT_COST[ids].sum()


def campaign(a):
    x, rows = a; f = Recorded(rows); ch = agents.Chooser(f, x["policy"].split(" | ")[1]); rec = []

    def spy(policy, b, rng, step, rem):
        ids = ch(policy, b, rng, step, rem); opt = np.array(g.greedy_batch(b, None, True, rem), int)
        if ids and len(opt):
            j = np.array(ids); allowed = np.isin(g.KIDX, g.KIDX[j]); re_ = np.array(g.greedy_batch(b, None, True, rem, allowed), int); ph = b.ph()
            rec.append({"step": step, "remaining": rem, "n": len(j), "n_opt": len(opt), "cost": cost(j), "cost_opt": cost(opt), "bits": info(b, j), "bits_opt": info(b, opt),
                        "bits_re": info(b, re_), "cost_re": cost(re_), "shots": float(np.mean(g.NSHOT[j])), "pmax": float(ph.max()), "circuits": [int(k) for k in g.KIDX[j]], "circuits_opt": [int(k) for k in g.KIDX[opt]]})
        return ids
    r = g.run(x["policy"], x["seed"], budget=20.0, chooser=spy)
    return {"policy": x["policy"], "seed": x["seed"], "hyp": x["hyp"], "prompt_diff": float(f.diff), "all_used": f.calls == len(rows),
            "trace_diff": float(max(abs(p[0] - q[0]) for p, q in zip(r["trace"][:3], x["trace"][:3]))), "decisions": rec}


if __name__ == "__main__":
    L = json.load(open("../results/llm.json"))["runs"]; seg = collections.defaultdict(list)
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r["role"] == "probe": continue
        s = seg[r["model"]]
        if r["seed"] % 1000 == 0 or not s: s.append([])
        s[-1].append(r)
    # the first campaign of each session starts at call 1 because the probe used call 0
    jobs = []; pos = collections.Counter()
    for x in L:
        m = x["policy"].split(" | ")[0]; rows = seg[m][pos[m]]; pos[m] += 1
        assert rows[0]["seed"] // 1000 == x["seed"], (x["policy"], x["seed"], rows[0]["seed"])
        jobs.append((x, rows))
    with Pool() as p: out = p.map(campaign, jobs, chunksize=4)
    json.dump(out, open("../results/decisions.json", "w"))
    print(len(out), "campaigns; identical prompts:", sum(o["prompt_diff"] < 0.0015 for o in out), "; same trace:", sum(o["trace_diff"] < 1e-3 for o in out))
