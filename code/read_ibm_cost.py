"""Reads from IBM the seconds charged for the jobs already run. It submits nothing and costs nothing."""
import json, time
from qiskit_ibm_runtime import QiskitRuntimeService

S = json.load(open("../results/hardware_qpu.json"))
jobs = [(k, j) for k, r in S["runs"].items() for j in r["jobs"]] + [(f"holdout {i + 1}", h) for i, h in enumerate(S["holdout"])]
service = QiskitRuntimeService(); service = QiskitRuntimeService(instance=next(x for x in service.instances() if x["plan"].lower() == "open")["crn"])
out = []
for k, j in jobs:
    m = service.job(j["job_id"]).metrics()
    out.append({"job_id": j["job_id"], "key": k, "planned_s": j["planned_s"], "charged_s": (m.get("usage") or {}).get("quantum_seconds"), "usage": m.get("usage"), "timestamps": m.get("timestamps")})
    print(f"{j['job_id']}  {k:20s} planned {j['planned_s']:6.1f} s   charged {out[-1]['charged_s']} s", flush=True)
u = service.usage(); json.dump({"read": time.strftime("%Y-%m-%d %H:%M:%S %z"), "jobs": out, "account": u}, open("../results/hardware_cost.json", "w"), indent=1, default=str)
print(f"TOTAL planned {sum(x['planned_s'] for x in out):.1f} s, charged {sum(x['charged_s'] or 0 for x in out):.1f} s. Account:", {k: v for k, v in u.items() if "second" in k})
