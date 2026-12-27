"""Can a language model name a mechanism for which no likelihood was coded? One call per device.
   python run_diagnosis.py --models gpt-oss:20b --devices 120"""
import argparse, json, os, time
import numpy as np
import agentlab as g
import diagnosis as d
from llmq_common import Ollama

SYSTEM = """You are an experimental physicist who diagnoses the noise of one pair of superconducting qubits.
Circuits (p0 is the probability of the all-zero outcome, ideally 1): readout has no gates; train<n> has n CZ gates in a row;
ramsey<t> idles t microseconds; echo<t> idles t microseconds with a refocusing pulse.
A standard model was fitted to all the data. It includes depolarising CZ error, a constant extra phase per CZ, T2 decay, one constant
frequency detuning (visible in ramsey only) and readout error. Exactly one of the following statements is true:
{menu}
Look at which circuits deviate from the fit, in which direction, and how the deviation changes with n or t.
z is the deviation in units of shot noise; |z| below 2 is ordinary, and one or two values slightly above 2 among 25 are expected.
Answer with JSON only: {{"evidence": "<max 60 words>", "mechanism": "<one name from the list>"}}"""


def prompt(a):
    r = np.random.default_rng([a["seed"], 12]); menu = "\n".join("- " + d.TEXT[d.MECH[i]] for i in r.permutation(len(d.MECH)))
    rows = [f"{k}{v if v else ''}: measured {c / 4096:.3f}, fit {p:.3f}, z {z:+.1f}" for (k, v), c, p, z in zip(g.KINDS, a["counts"], a["p_fit"], a["z"])]
    return SYSTEM.format(menu=menu), f"Goodness of fit: chi-square {a['chi2']:.1f} with 20 degrees of freedom, p-value {a['p_value']:.2g}.\n" + "\n".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--models", nargs="+", required=True); p.add_argument("--devices", type=int, default=120)
    p.add_argument("--first", type=int, default=0); p.add_argument("--out", default="diagnosis"); p.add_argument("--think"); p.add_argument("--gate", action="store_true")
    a = p.parse_args(); path = f"../results/{a.out}.json"; log = f"../results/{a.out}_log.jsonl"
    data = {x["seed"]: x for x in json.load(open("../results/diagnosis_data.json"))}
    out = json.load(open(path)) if os.path.exists(path) else []; done = {(r["model"], r["think"], r["seed"]) for r in out}
    for m in a.models:
        q = Ollama(m, log)
        if a.think: q.think = a.think
        for s in range(a.first, a.first + a.devices):
            if (m, str(q.think), s) in done: continue
            q.seed, q.calls, t0 = 1000 * s, 0, time.time(); r = q.ask(*prompt(data[s]), role="diagnosis") or {}
            name = str(r.get("mechanism", "")).strip().lower().split(":")[0]
            out.append({"model": m, "think": str(q.think), "seed": s, "true": data[s]["mechanism"], "answer": name if name in d.MECH else "invalid", "evidence": r.get("evidence"), "seconds": time.time() - t0})
            json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
            print(f"{m} think={q.think} device {s}: answer {out[-1]['answer']} ({out[-1]['seconds']:.0f} s)", flush=True)
    if a.gate:
        bad = np.mean([r["answer"] == "invalid" for r in out]) > 0.1; print("CHECK", "FAILED" if bad else "PASSED", flush=True); raise SystemExit(int(bad))
