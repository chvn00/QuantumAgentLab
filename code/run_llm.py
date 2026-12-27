"""LLM arms on simulated devices. Finished runs are kept, so the program can be stopped and started again.
   python run_llm.py --models qwen3:8b --seeds 40                         benchmark (seeds of the paper)
   python run_llm.py --models qwen3:8b --seeds 2 --first 1000 --out piloto  pilot on devices outside the benchmark"""
import argparse, json, os, time
import agentlab as g
from agents import ARMS, Chooser
from llmq_common import Ollama

p = argparse.ArgumentParser(); p.add_argument("--models", nargs="+", required=True); p.add_argument("--first", type=int, default=0)
p.add_argument("--seeds", type=int, default=40); p.add_argument("--budget", type=float, default=80); p.add_argument("--out", default="llm")
p.add_argument("--drift", type=float, default=0.0); p.add_argument("--gate", action="store_true"); p.add_argument("--arms", nargs="+", default=ARMS)
a = p.parse_args(); path = f"../results/{a.out}.json"; log = f"../results/{a.out}_log.jsonl"
out = json.load(open(path))["runs"] if os.path.exists(path) else []
done = {(r["policy"], r["seed"]) for r in out}
ready = []
for m in a.models:
    try:
        Ollama(m, log); ready.append(m)
    except Exception as e:                                    # one failing model does not stop the others
        print("SKIPPED", m, e, flush=True)
devices = range(a.first, a.first + a.seeds)
blocks = [devices[i:i + 4] for i in range(0, len(devices), 4)]  # one device of each hypothesis per block
for m, block in [(m, b) for b in blocks for m in ready]:         # partial results stay balanced
    for s in block:
        for arm in a.arms:
            name = f"{m} | {arm}"
            if (name, s) in done:
                continue
            t0 = time.time(); ch = Chooser(Ollama(m, log, seed=1000 * s), arm)
            r = g.run(name, s, budget=a.budget, chooser=ch, drift=a.drift)
            r.update(ch.stats, qpu_s=r["used_s"], minutes=(time.time() - t0) / 60, mode=ch.llm.mode, think=ch.llm.think, budget=a.budget)
            out.append(r); tmp = path + ".tmp"; json.dump({"check": g.CHECK, "budget": a.budget, "runs": out}, open(tmp, "w")); os.replace(tmp, path)
            k = sum(c <= a.budget for c in g.CHECK)
            print(f"{name:28s} device {s} ({g.HNAMES[r['hyp']]}): P(true) at " + "/".join(map(str, g.CHECK[:k])) + " s = " +
                  " ".join(f"{x[0]:.2f}" for x in r["trace"][:k]) + f" | {r['jobs']} jobs, {ch.stats}, {r['minutes']:.1f} min", flush=True)

if a.gate:                                                    # automatic check before the benchmark
    bad = len(ready) < len(a.models)
    for m in ready:
        x = [r for r in out if r["policy"].startswith(m + " |")]
        d, f = sum(r["decisions"] for r in x), sum(r["fallback"] for r in x)
        print(f"CHECK {m}: {f} of {d} decisions needed a random fallback"); bad |= f > 0.1 * d
    print("CHECK", "FAILED" if bad else "PASSED", flush=True); raise SystemExit(int(bad))
