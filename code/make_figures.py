import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import wilcoxon

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
HERE = os.path.dirname(os.path.abspath(__file__)); RES = HERE + "/../results/"; FIG = HERE + "/../manuscript/figures/"; TAB = HERE + "/../manuscript/tables/"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
rng = np.random.default_rng(0); FIGS = {}


def ci(x):
    x = np.asarray(x, float); b = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def holm(p):
    o = np.argsort(p); m = 0; out = np.empty(len(p))
    for i, j in enumerate(o): m = max(m, min(1, (len(p) - i) * p[j])); out[j] = m
    return out


def ptex(p):
    if p >= 0.001: return f"{p:.3f}"
    e = int(np.floor(np.log10(p))); return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"


def num(x, d=3): return f"${x:.{d}f}$"
def iv(c, d=3): return f"{num(c[0], d)} [{num(c[1], d)}, {num(c[2], d)}]"


def save(fig, name):
    fig.savefig(FIG + name + ".pdf"); FIGS[name] = fig


def letter(ax, s, dx=-0.16): ax.text(dx, 1.05, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def boxes(ax, B, arrows, fs=8.5):
    """B: name -> (x, y, w, h, title, text, colour); arrows: ((x0, y0), (x1, y1), label, label position)"""
    ax.axis("off")
    for x, y, w, h, t, s, c in B.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=c, ec="0.35", lw=0.8))
        ax.text(x + w / 2, y + h - 0.16, t, ha="center", va="top", fontsize=fs + 0.5, fontweight="bold")
        ax.text(x + w / 2, y + (h - 0.36) / 2, s, ha="center", va="center", fontsize=fs - 0.5, linespacing=1.25)
    for a, b, l, p in arrows:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="0.2", shrinkA=0, shrinkB=0))
        if l: ax.text(*p, l, ha="center", va="center", fontsize=fs - 1, color="0.25")


J = json.load(open(RES + "simulation.json")); T = J["check"]; R = J["runs"]
P = ["random-1", "random-16", "grid-25", "uncertainty-16", "eig-1", "eig-rate-1", "eig-rate-auto"]
C = dict(zip(P, ["0.72", "0.5", "#E69F00", "#009E73", "#56B4E9", "#CC79A7", "#0072B2"])); M = dict(zip(P, "ovsD^Po")); LS = dict(zip(P, [":", ":", "--", "-.", "--", "-.", "-"]))
A = {d: {q: np.array([r["trace"] for r in sorted((r for r in R if r["policy"] == q and r["drift"] == d), key=lambda r: r["seed"])]) for q in P} for d in (0.0, 0.15)}
jobs = {d: {q: ([r["jobs"] for r in R if r["policy"] == q and r["drift"] == d], [r["mean_batch"] for r in R if r["policy"] == q and r["drift"] == d]) for q in P} for d in A}

# Figure 1: architecture
fig, ax = plt.subplots(figsize=(7.0, 2.75)); ax.set(xlim=(0, 14), ylim=(0, 5.5))
B = {"a": (0, 3.0, 4.0, 2.3, "LLM agents", "one planner, or a team of\nanalyst, planner and critic;\npropose jobs or stop", "#DCEBF7"),
     "b": (5.0, 3.0, 4.0, 2.3, "Verifier (code)", "checks circuits and budget;\nrate-optimal selection\n(team+eig arm)", "#F3F3F3"),
     "c": (10.0, 3.0, 4.0, 2.3, "Quantum layer", "one job per step;\nsimulated device, Aer model\nor Heron processor", "#E3F3EC"),
     "d": (10.0, 0.0, 4.0, 1.9, "Ledger (code)", "processor seconds,\njob identifiers, counts", "#F3F3F3"),
     "e": (3.0, 0.0, 6.0, 1.9, "Belief state (code)", "evidence of four hypotheses and\nparameter posterior (tempered SMC)", "#F3F3F3")}
boxes(ax, B, [((4, 4.15), (5, 4.15), "", 0), ((9, 4.15), (10, 4.15), "", 0), ((12, 3), (12, 1.9), "", 0), ((10, .95), (9, .95), "", 0), ((3.5, 1.9), (3.5, 3.0), "", 0)])
save(fig, "fig1_architecture")

# Figure 2: probability of the true hypothesis against processor time
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True, layout="constrained")
for ax, d, t, l in zip(axs, (0.0, 0.15), ("Stable device", "Drift between jobs"), "ab"):
    for q in P:
        c = np.array([ci(A[d][q][:, k, 0]) for k in range(len(T))]); f = q == P[-1]
        ax.fill_between(T, c[:, 1], c[:, 2], color=C[q], alpha=0.15, lw=0)
        ax.plot(T, c[:, 0], color=C[q], marker=M[q], ls=LS[q], ms=4.5 if f else 3.5, lw=2.2 if f else 1.2, label=q, zorder=5 if f else 3)
    ax.set_xscale("log"); ax.set_xticks(T, [str(x) for x in T]); ax.minorticks_off(); ax.set_xlabel("Estimated processor time (s)"); ax.set_title(t); letter(ax, l, -0.08); ax.set_ylim(0.2, 1.03)
axs[0].set_ylabel("Posterior of true hypothesis"); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
save(fig, "fig2_posterior")

# Figure 3: parameter errors at 20 s and 80 s
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.7), sharey=True, layout="constrained"); y = np.arange(len(P))[::-1]
for ax, k, n, l in zip(axs, range(2, 6), ("|Δ ln λ|", "|Δ ln T₂|", "|Δε| (mrad per CZ)", "|Δδ| (mrad per µs)"), "abcd"):
    for t, mk, fc in ((2, "o", "white"), (4, "o", None)):
        c = np.array([ci(A[0.0][q][:, t, k]) for q in P])
        for i, q in enumerate(P):
            ax.errorbar(c[i, 0], y[i] + (0.16 if t == 2 else -0.16), xerr=[[c[i, 0] - c[i, 1]], [c[i, 2] - c[i, 0]]], fmt=mk, ms=4.5, color="#0072B2" if q == P[-1] else "0.35", mfc=fc or ("#0072B2" if q == P[-1] else "0.35"), lw=1)
    ax.set_xscale("log"); tk = {2: [.02, .1, .5], 3: [.01, .03, .1], 4: [.1, 1, 10], 5: [.1, 1, 10]}[k]; ax.set_xticks(tk, [f"{v:g}" for v in tk]); ax.minorticks_off(); ax.set_xlabel(n); ax.grid(axis="y", color="0.92"); ax.set_axisbelow(True); letter(ax, l, -0.05)
axs[0].set_yticks(y, P)
h = [plt.Line2D([], [], marker="o", ls="", color="0.35", mfc=f, ms=4.5) for f in ("white", "0.35")]; fig.legend(h, ["after 20 s", "after 80 s"], loc="outside upper center", ncols=2)
save(fig, "fig3_parameters")

# Tables
with open(TAB + "tab_policies.tex", "w") as f:
    for d, name in ((0.0, "Stable device"), (0.15, "Drift between jobs")):
        f.write(f"\\multicolumn{{8}}{{l}}{{\\textit{{{name}}}}}\\\\\n")
        for q in P:
            m = A[d][q][:, :, 0].mean(0); a = A[d][q][:, :, 1].mean(0)
            f.write(f"{q} & {np.mean(jobs[d][q][0]):.0f} & {np.mean(jobs[d][q][1]):.1f} & " + " & ".join(f"{m[k]:.3f}" for k in (0, 1, 2, 4)) + f" & {100 * a[1]:.0f}\\\\\n")
        if d == 0: f.write("\\midrule\n")
with open(TAB + "tab_paired.tex", "w") as f:
    for d, name in ((0.0, "Stable device"), (0.15, "Drift between jobs")):
        f.write(f"\\multicolumn{{5}}{{l}}{{\\textit{{{name}}}}}\\\\\n"); D = {k: [A[d][P[-1]][:, k, 0] - A[d][q][:, k, 0] for q in P[:-1]] for k in (0, 1)}
        pv = {k: holm([wilcoxon(x).pvalue for x in D[k]]) for k in D}
        for i, q in enumerate(P[:-1]): f.write(f"{q} & " + " & ".join(f"{iv(ci(D[k][i]))} & {ptex(pv[k][i])}" for k in (0, 1)) + "\\\\\n")
        if d == 0: f.write("\\midrule\n")

# ---------- LLM agents (analysis plan: docs/analysis_plan.md) ----------
if os.path.exists(RES + "llm.json"):
    LL = json.load(open(RES + "llm.json"))["runs"]; MD = ["qwen3:8b", "deepseek-r1:8b", "gpt-oss:20b"]; AR = ["single", "team", "team+eig"]; rng = np.random.default_rng(0)
    NAME = {"qwen3:8b": "Qwen3 8B", "deepseek-r1:8b": "DeepSeek-R1 8B", "gpt-oss:20b": "GPT-OSS 20B"}
    get = lambda p: sorted((r for r in (LL if "|" in p else R) if r["policy"] == p and r.get("drift", 0) == 0 and r["seed"] < 40), key=lambda r: r["seed"])
    X = {p: np.array([r["trace"][:3] for r in get(p)]) for p in [f"{m} | {a}" for m in MD for a in AR] + P}
    ST = json.load(open(RES + "stopping.json"))
    AC = {"single": "#56B4E9", "team": "#E69F00", "team+eig": "#0072B2"}; AM = {"single": "o", "team": "s", "team+eig": "D"}

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=True, layout="constrained")
    for ax, m, l in zip(axs, MD, "abc"):
        for p, c, ls, n in (("eig-rate-auto", "0.15", "-", "rate-optimal planner"), ("random-1", "0.55", ":", "random, one design")):
            ax.plot(range(3), X[p][:, :, 0].mean(0), color=c, ls=ls, lw=1.6, label=n)
        for k, a in enumerate(AR):
            c = np.array([ci(X[f"{m} | {a}"][:, t, 0]) for t in range(3)]); x = np.arange(3) + 0.09 * (k - 1)
            ax.errorbar(x, c[:, 0], yerr=[c[:, 0] - c[:, 1], c[:, 2] - c[:, 0]], fmt=AM[a] + "--", color=AC[a], ms=4.5, lw=1, capsize=2, label=a)
        ax.set_xticks(range(3), ["5", "10", "20"]); ax.set_xlabel("Estimated processor time (s)"); ax.set_title(NAME[m]); ax.set_ylim(0.2, 1.03); letter(ax, l, -0.1)
    axs[0].set_ylabel("Posterior of true hypothesis"); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.2); save(fig, "fig4_llm")

    with open(TAB + "tab_llm.tex", "w") as f:
        for m in MD:
            for a in AR:
                r = get(f"{m} | {a}"); s = [x for x in r if x["stopped"]]; w = sum(x["trace"][2][1] == 0 for x in s); v = X[f"{m} | {a}"]
                f.write((NAME[m] if a == AR[0] else "") + f" & {a} & " + " & ".join(f"{v[:, t, 0].mean():.3f}" for t in range(3)) + f" & {100 * v[:, 2, 1].mean():.0f} & {np.mean([x['qpu_s'] for x in r]):.1f} & {len(s)} ({w}) & {np.mean([x['mean_batch'] for x in r]):.1f} & {100 * sum(x['fallback'] for x in r) / sum(x['decisions'] for x in r):.1f}\\\\\n")
            f.write("\\midrule\n")
        for p in ("random-1", "random-16", "grid-25", "eig-rate-auto"):
            v = X[p]; f.write(("Classical" if p == "random-1" else "") + f" & {p} & " + " & ".join(f"{v[:, t, 0].mean():.3f}" for t in range(3)) + f" & {100 * v[:, 2, 1].mean():.0f} & -- & -- & {np.mean([x['mean_batch'] for x in get(p)]):.1f} & --\\\\\n")
    CP = [(f"{m} | {a}", b, f"{NAME[m]}: {a} $-$ {b.split('| ')[-1]}") for m in MD for a, b in [("team", f"{m} | single"), ("team+eig", f"{m} | team")] + [(a, b) for a in AR for b in ("eig-rate-auto", "random-1")]]
    D = {t: [X[a][:, t, 0] - X[b][:, t, 0] for a, b, _ in CP] for t in (0, 1)}; pv = {t: holm([wilcoxon(x).pvalue for x in D[t]]) for t in D}
    with open(TAB + "tab_llm_paired.tex", "w") as f:
        for i, (_, _, n) in enumerate(CP):
            if i % 8 == 0: f.write(f"\\multicolumn{{5}}{{l}}{{\\textit{{{n.split(':')[0]}}}}}\\\\\n")
            f.write(f"{n.split(': ')[1]} & {iv(ci(D[1][i]))} & {ptex(pv[1][i])} & {iv(ci(D[0][i]))} & {ptex(pv[0][i])}\\\\\n" + ("\\midrule\n" if i in (7, 15) else ""))
            print(n, [round(x, 3) for x in ci(D[1][i])], "p10 %.2g" % pv[1][i])
    for t in (0.95, 0.99): s = [x for x in ST if x["threshold"] == t]; print("stop", t, np.mean([x["used_s"] for x in s]), np.mean([x["trace"][2][1] for x in s]))
