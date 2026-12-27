"""Exploratory (not in the analysis plan): the rate-optimal planner with a posterior threshold as stopping rule."""
import json
import agentlab as g

out = []
for thr in (0.95, 0.99, 0.999):
    for s in range(40):
        ch = lambda p, b, rng, step, rem: [] if b.ph().max() >= thr else g.choose("eig-rate-auto", b, rng, step, rem)
        r = g.run("eig-rate-auto", s, budget=20.0, chooser=ch)
        out.append({"threshold": thr, "seed": s, "used_s": r["used_s"], "jobs": r["jobs"], "trace": r["trace"][:3]})
json.dump(out, open("../results/stopping.json", "w"))
