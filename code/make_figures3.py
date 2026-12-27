"""Figure 12 and tables of the Heron experiment. Reads results/hardware_qpu.json and, if present, results/hardware_cost.json."""
from make_figures import *
import agentlab as g, diagnosis as dg

HW = json.load(open(RES + "hardware_qpu.json")); PO = ["eig-rate-auto", "gpt-oss single", "grid-25"]; NM = dict(zip(PO, ["eig-rate-auto", "GPT-OSS single", "grid-25"]))
CO = dict(zip(PO, ["#0072B2", "#E69F00", "0.45"])); MA = dict(zip(PO, "osv")); LI = dict(zip(PO, ["-", "--", ":"]))
F = [np.array([x[1] / x[2] for x in h["data"]]) for h in HW["holdout"]]
kl = lambda f, p: 1e3 * np.mean(f * np.log2(f / p) + (1 - f) * np.log2((1 - f) / (1 - p)), axis=-1)
b0 = g.Belief(np.random.default_rng(0), 4000); w0, P0 = b0.stack(); PRI = w0 @ P0; rn = np.random.default_rng(3)
def state(i, q, T):
    r = HW["runs"][f"{i}|{q}"]["jobs"]; n = int((np.cumsum([j["planned_s"] for j in r]) <= T).sum()); return (PRI, None) if n == 0 else (np.array(r[n - 1]["predicted_p0"]), r[n - 1])
FIT = []
for f in F:
    a = dg.analyse({"counts": np.rint(f * 4096).astype(int).tolist(), "z": 0}); FIT.append(a)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), layout="constrained")
sig = lambda s: 3.0 if s else 0
for ax, sl, x, lab, l in ((axs[0, 0], slice(1, 9), g.TRAIN, "CZ gates, n", "a"), (axs[0, 1], slice(9, 17), g.IDLE, "Ramsey idle time (µs)", "b")):
    f = F[1][sl]; ax.errorbar(x, f, yerr=1.96 * np.sqrt(f * (1 - f) / 4096), fmt="D", ms=4, color="black", lw=1, label="validation", zorder=5)
    for q in PO: ax.plot(x, state(1, q, 20)[0][sl], color=CO[q], marker=MA[q], ls=LI[q], ms=3.5, lw=1.3, label=NM[q])
    ax.set_xscale("log"); ax.set_xticks(x, [str(v) for v in x]); ax.minorticks_off(); ax.set(xlabel=lab, ylabel="Frequency of all-zero outcome", ylim=(0, 1.02)); letter(ax, l, -.13); ax.set_title("Pair 2")
axs[0, 0].axhline(.25, color="0.75", lw=.8, zorder=0); axs[0, 0].text(2, .19, "fully depolarised", fontsize=7.5, color="0.4")
for i, l in ((0, "c"), (1, "d")):
    ax = axs[1, i]
    for q in PO:
        y = [kl(F[i], state(i, q, T)[0]) for T in (5, 10, 20)]; B = rn.binomial(4096, F[i], (1000, 25)) / 4096; e = np.array([np.percentile(kl(B, state(i, q, T)[0]), [2.5, 97.5]) for T in (5, 10, 20)])
        ax.plot([0, 1, 2], y, color=CO[q], marker=MA[q], ls=LI[q], ms=4.5, lw=1.3); ax.vlines([0, 1, 2], e[:, 0], e[:, 1], color=CO[q], lw=1)
    ax.axhline(kl(F[i], np.array(FIT[i]["p_fit"])), color="0.6", lw=.9); ax.text(-.12, kl(F[i], np.array(FIT[i]["p_fit"])) * .78, "best fit of the four hypotheses", fontsize=7.5, color="0.4")
    ax.set_yscale("log"); ax.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"]); ax.minorticks_off(); ax.set_xticks([0, 1, 2], ["5", "10", "20"]); ax.set(xlabel="Planned processor time (s)", ylabel="Excess loss (millibits per shot)", ylim=(1.5, 120), xlim=(-.2, 2.2)); ax.set_title(f"Pair {i + 1}"); letter(ax, l, -.13)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4); save(fig, "fig12_heron")
with open(TAB + "tab_heron.tex", "w") as f:
    for i in (0, 1):
        qb = HW["pairs"][i]["qubits"]; f.write(f"\\multicolumn{{11}}{{l}}{{\\textit{{Pair {i + 1}, qubits {qb[0]} and {qb[1]}}}}}\\\\\n")
        for q in PO:
            r = HW["runs"][f"{i}|{q}"]["jobs"]; m = r[-1]["mean"]; ph = np.array(r[-1]["posterior"])
            f.write(f"{NM[q]} & {len(r)} & {sum(j['planned_s'] for j in r):.1f} & " + " & ".join(f"{kl(F[i], state(i, q, T)[0]):.1f}" for T in (5, 10, 20)) + f" & {g.HNAMES[ph.argmax()]} ({ph.max():.2f}) & {1e3 * np.exp(m[0]):.1f} & {np.exp(m[1]):.0f} & {1e3 * m[3]:.1f} & {1e3 * m[4]:.1f}\\\\\n")
        x = FIT[i]["fit"]; f.write(f"Fit to validation & -- & -- & & & {kl(F[i], np.array(FIT[i]['p_fit'])):.1f} & -- & {1e3 * np.exp(x[0]):.1f} & {np.exp(x[1]):.0f} & {1e3 * x[3]:.1f} & {1e3 * x[4]:.1f}\\\\\n")
        if i == 0: f.write("\\midrule\n")
CS = {x["job_id"]: x["charged_s"] for x in json.load(open(RES + "hardware_cost.json"))["jobs"]} if os.path.exists(RES + "hardware_cost.json") else {}
A = [(f"{int(k[0]) + 1}", NM[k[2:]], j) for k, r in HW["runs"].items() for j in r["jobs"]] + [(str(i + 1), "validation", h) for i, h in enumerate(HW["holdout"])]; A.sort(key=lambda a: a[2]["time"])
with open(TAB + "tab_jobs.tex", "w") as f:
    for p, n, j in A: f.write(f"{j['time'][11:19]} & {p} & {n} & \\texttt{{{j['job_id']}}} & {len(j['ids'])} & {j['planned_s']:.1f} & {CS.get(j['job_id'], '--')}\\\\\n")
print(len(A), "jobs, planned", sum(j["planned_s"] for *_, j in A), "charged", sum(CS.values()) if CS else None, A[0][2]["time"], A[-1][2]["time"])
