"""Hardware comparison of three policies on two qubit pairs of one processor. Progress is saved after every job.
   python run_hardware.py --local     rehearsal on a local model of a Heron device; costs nothing
   python run_hardware.py             shows the plan (processor, pairs, quota); submits nothing
   python run_hardware.py --submit    real run, only after the user has typed the confirmation"""
import argparse, json, os, time
import numpy as np
import agentlab as g
from agents import Chooser
from llmq_common import Ledger, Ollama, billed_seconds

MODEL = "gpt-oss:20b"; POLICIES = ["eig-rate-auto", "gpt-oss single", "grid-25"]; BUDGET = 20.0     # planned seconds per policy and pair
HOLDOUT = [g.DESIGNS.index((k, v, 4096)) for k, v in g.KINDS]; GRID = [g.DESIGNS.index((k, v, 1024)) for k, v in g.KINDS]


def cost(ids): return float(g.OVERHEAD_S + g.SHOT_COST[ids].sum())


p = argparse.ArgumentParser(); p.add_argument("--submit", action="store_true"); p.add_argument("--local", action="store_true")
p.add_argument("--backend"); p.add_argument("--cap", type=float, default=230.0, help="hard limit of billed seconds for this experiment")
a = p.parse_args(); mode = "local" if a.local else "qpu"; path = f"../results/hardware_{mode}.json"
S = json.load(open(path)) if os.path.exists(path) else None


def save():
    with open(path + ".tmp", "w") as f: json.dump(S, f, indent=1)
    os.replace(path + ".tmp", path)


def pairs(target):
    """Lowest and median CZ error among pairs whose reported properties lie inside the prior ranges; no shared or neighbouring qubits."""
    err = {tuple(sorted(k)): v.error for k, v in target["cz"].items() if v is not None and v.error}
    ro = lambda q: target["measure"][(q,)].error or 1
    t2 = lambda q: (target.qubit_properties[q].t2 or 0) * 1e6
    ok = sorted((e, k) for k, e in err.items() if 5e-4 <= e <= 2e-2 and all(ro(q) < 0.04 and 50 <= t2(q) <= 400 for q in k))
    best = ok[0][1]; near = {q for k in err if set(k) & set(best) for q in k}; mid = np.median([e for e, _ in ok])
    other = min((k for _, k in ok if not set(k) & near), key=lambda k: abs(err[k] - mid))
    return [{"qubits": [int(q) for q in k], "cz_error": err[k], "readout_error": [ro(q) for q in k], "t2_us": [t2(q) for q in k]} for k in (best, other)]


def billed(): return sum(j["billed_s"] for r in S["runs"].values() for j in r["jobs"]) + sum(h["billed_s"] for h in S["holdout"] if h) + sum(f["billed_s"] for f in S["failed"])


service = None
if a.local:
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez
    fake = FakeFez(); backend, target, name = AerSimulator.from_backend(fake), fake.target, "local model of ibm_fez"
else:
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()                                   # account saved beforehand by the user; never printed
    free = [x for x in service.instances() if str(x.get("plan", "")).lower() == "open"]       # never a paid instance
    if not free: raise SystemExit("NO OPEN PLAN INSTANCE in this account. Nothing was submitted.")
    service = QiskitRuntimeService(instance=free[0]["crn"]); print("Instance:", free[0].get("name"), "| plan: open (free)")
    if S or a.backend: backend = service.backend(S["backend"] if S else a.backend)
    else: backend = service.least_busy(operational=True, simulator=False, filters=lambda b: "cz" in b.target.operation_names)
    target, name = backend.target, backend.name
if S is None:
    S = {"mode": mode, "backend": name, "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "model": MODEL, "budget_s": BUDGET, "pairs": pairs(target),
         "runs": {f"{i}|{q}": {"jobs": [], "end": None} for i in range(2) for q in POLICIES}, "holdout": [None, None], "failed": [], "pending": None}
print(f"Processor: {name}")
for i, q in enumerate(S["pairs"]):
    print(f"Pair {i + 1}: qubits {q['qubits']}, CZ error {q['cz_error']:.4f}, readout error {max(q['readout_error']):.3f}, T2 {min(q['t2_us']):.0f}-{max(q['t2_us']):.0f} us")
print(f"Planned time: up to {2 * (2 * BUDGET + 2 * cost(GRID) + cost(HOLDOUT)):.0f} s. Hard limit: {a.cap:.0f} s. Already billed in this experiment: {billed():.1f} s")
if service:
    try: left = service.usage().get("usage_remaining_seconds")
    except Exception: left = None
    print("Seconds left in the IBM plan:", left if left is not None else "not reported; check the IBM page")
    if left is not None and left < a.cap - billed(): raise SystemExit("NOT ENOUGH QUOTA. Nothing was submitted.")
    print("Jobs in the queue:", backend.status().pending_jobs)
    if not a.submit: print("PLAN ONLY. Nothing was submitted."); raise SystemExit(0)
save()

from qiskit import transpile
LED = Ledger(f"../../ledger_{mode}.json", 600.0)
LLM = Ollama(MODEL, f"../results/hardware_{mode}_llm_log.jsonl"); CH = Chooser(LLM, "single")


def finish(job, ids):
    """Wait for a job; return zero counts and billed seconds."""
    if a.local: c, sec = job, cost(ids)
    else:
        c, k = [], 0; R = [r.join_data().get_counts() for r in job.result()]; base = int(g.NSHOT[ids].min())
        for j in ids:                                                   # add up the repetitions of every circuit
            t = {}; m = int(g.NSHOT[j]) // base
            for x in R[k:k + m]:
                for key, v in x.items(): t[key] = t.get(key, 0) + v
            c.append(t); k += m; assert sum(t.values()) == g.NSHOT[j]
        sec = billed_seconds(job, cost(ids))
    return [[int(g.KIDX[j]), int(sum(v for k, v in x.items() if set(k) <= {"0"})), int(g.NSHOT[j])] for j, x in zip(ids, c)], sec


def measure(ids, pair, key):
    """One job. Its identifier is saved before waiting, so an interruption never pays twice."""
    if S["pending"]:
        w = S["pending"]; assert w["key"] == key; ids, jid = w["ids"], w["job_id"]; job = service.job(jid); print("  recovering job", jid, flush=True)
    else:
        if billed() + cost(ids) > a.cap: raise SystemExit("HARD LIMIT REACHED. This job was not submitted.")
        LED.check(cost(ids)); q = S["pairs"][pair]["qubits"]; isa = []
        for j in ids:
            k, v, _ = g.DESIGNS[j]; c = g.circuit(k, v)
            c = transpile(c, backend, optimization_level=1, seed_transpiler=7, initial_layout=q[:c.num_qubits]); n = c.count_ops()
            assert n.get("cz", 0) == (v if k == "train" else 0) and n.get("swap", 0) == 0, (k, v, dict(n)); isa.append(c)
        if a.local:
            job, jid = [None] * len(ids), "local"
            for s in sorted({int(g.NSHOT[j]) for j in ids}):
                m = [i for i, j in enumerate(ids) if g.NSHOT[j] == s]; r = backend.run([isa[i] for i in m], shots=s, seed_simulator=7 + len(LED.rows)).result()
                for n, i in enumerate(m): job[i] = r.get_counts(n)
        else:
            from qiskit_ibm_runtime import SamplerV2
            base = int(g.NSHOT[ids].min())                               # one shot number per job is allowed: larger ones are repetitions
            sampler = SamplerV2(mode=backend); o = sampler.options; o.twirling.enable_gates = False; o.twirling.enable_measure = False      # twirling would hide the coherent error
            o.dynamical_decoupling.enable = False; o.max_execution_time = int(2 * cost(ids) + 20)
            job = sampler.run([(c,) for c, j in zip(isa, ids) for _ in range(int(g.NSHOT[j]) // base)], shots=base); jid = job.job_id()
            S["pending"] = {"job_id": jid, "ids": [int(j) for j in ids], "key": key}; save(); print("  job", jid, "in the queue", flush=True)
    try: data, sec = finish(job, ids)
    except Exception as e:
        try: status = str(job.status())
        except Exception: status = "unknown"
        if any(x in status.upper() for x in ("ERROR", "CANCEL")):          # a failed job is recorded with its cost and is not repeated by itself
            sec = billed_seconds(job, cost(ids), 20)
            LED.add(jid, cost(ids), sec, f"QuantumAgentLab {key} FAILED"); S["failed"].append({"job_id": jid, "key": key, "status": status, "error": str(e)[:300], "billed_s": sec}); S["pending"] = None; save()
            raise SystemExit(f"JOB FAILED ({status}): {str(e)[:300]}")
        raise SystemExit(f"CONNECTION LOST ({type(e).__name__}). The job is saved; run again to recover it.")
    LED.add(jid, cost(ids), sec, f"QuantumAgentLab {key}"); S["pending"] = None
    return {"job_id": jid, "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "ids": [int(j) for j in ids], "data": data, "planned_s": cost(ids), "billed_s": sec}


def belief(pair, jobs):
    b = g.Belief(np.random.default_rng([pair, 7]))
    for j in jobs: b.update([tuple(d) for d in j["data"]])
    return b


def step(i, q):
    """Next job of one policy on one pair, or the reason why it ended."""
    key = f"{i}|{q}"; r = S["runs"][key]; n = len(r["jobs"]); b = belief(i, r["jobs"]); left = BUDGET - sum(j["planned_s"] for j in r["jobs"])
    if S["pending"]: ids = S["pending"]["ids"]
    elif q == "gpt-oss single":
        LLM.seed, LLM.calls = 1000 * i + 10 * n, 0; ids = CH("single", b, np.random.default_rng([i, n]), n, left)
        if not ids: r["end"] = "budget" if g.OVERHEAD_S + g.SHOT_COST.min() > left else "voluntary stop"
    else:
        ids = g.choose(q, b, None, n, left)
        if not ids or (q == "grid-25" and len(ids) < 25): ids = []; r["end"] = "budget"            # only complete grids
    if ids:
        j = measure([int(x) for x in ids], i, key); r["jobs"].append(j); b.update([tuple(d) for d in j["data"]]); w, P = b.stack()
        j.update(posterior=b.ph().tolist(), mean=b.mean().tolist(), predicted_p0=(w @ P).tolist())
        print(f"pair {i + 1}, {q}, job {n + 1}: {len(ids)} circuits, {j['billed_s']:.1f} s billed, total {billed():.1f} s | " + ", ".join(f"{h}={x:.2f}" for h, x in zip(g.HNAMES, b.ph())), flush=True)
    else: print(f"pair {i + 1}, {q}: end ({r['end']})", flush=True)
    save()


if S["pending"] and not S["pending"]["key"].startswith("holdout"):
    i, q = S["pending"]["key"].split("|"); step(int(i), q)
while any(r["end"] is None for r in S["runs"].values()):               # rounds: one job per policy and pair, in alternating order
    n = min(len(r["jobs"]) for r in S["runs"].values() if r["end"] is None)
    for i in (0, 1):
        for q in POLICIES if (n + i) % 2 == 0 else POLICIES[::-1]:
            r = S["runs"][f"{i}|{q}"]
            if r["end"] is None and len(r["jobs"]) == n: step(i, q)
for i in (0, 1):                                                        # common validation set, never seen by the policies
    if S["holdout"][i] is None:
        S["holdout"][i] = measure(HOLDOUT, i, f"holdout {i + 1}"); save(); print(f"pair {i + 1}: validation set measured, total {billed():.1f} s", flush=True)
S["agent"] = CH.stats; save(); print(f"FINISHED. Billed: {billed():.1f} s", flush=True)
