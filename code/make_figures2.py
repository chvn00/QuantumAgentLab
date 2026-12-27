"""Figures 5-10 and their tables: theory checks, overhead, drift, efficiency of agent decisions and regimes. Run after make_figures.py."""
import json
import numpy as np
from make_figures import *
from scipy.stats import wilcoxon
import agentlab as g, theory as th, robust as rb

rng = np.random.default_rng(1); BL, GR, OR, SK, PU = "#0072B2", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"
TH = json.load(open(RES + "theory.json")); RO = json.load(open(RES + "robust.json")); DE = json.load(open(RES + "decisions.json")); DG = [x for x in json.load(open(RES + "diagnosis_data.json")) if x["seed"] < 120]

# Figure 5: signal growth and optimal probe lengths
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7), layout="constrained"); n = np.geomspace(2, 128, 200); lam = 2e-3; ax = axs[0]
for e, c, ls in ((0, "0.35", "-"), (0.01, SK, "--"), (0.02, BL, "-."), (0.04, OR, ":")):
    ax.plot(n, -n * np.log(1 - lam) - 2 * np.log(np.abs(np.cos(n * e / 2))) if e < .03 else np.where(n * e < 2.9, -n * np.log(1 - lam) - 2 * np.log(np.abs(np.cos(n * e / 2))), np.nan), color=c, ls=ls, lw=1.5, label=f"ε = {e:g}")
    if e and 2 <= 4 * lam / e ** 2 <= 128: m = 4 * lam / e ** 2; ax.plot(m, -m * np.log(1 - lam) - 2 * np.log(np.cos(m * e / 2)), "o", color=c, ms=5)
ax.set(xscale="log", yscale="log", xlabel="CZ gates, n", ylabel="Signal decay, −ln u(n)", ylim=(3e-3, 5)); ax.set_xticks([2, 8, 32, 128], ["2", "8", "32", "128"]); ax.set_yticks([.01, .1, 1], ["0.01", "0.1", "1"]); ax.minorticks_off(); ax.legend(handlelength=2.6); letter(ax, "a", -.2)
x = np.linspace(.01, 4, 400); f = lambda x: 3 * x ** 2 * np.exp(-2 * x) / ((1 + 3 * np.exp(-x)) * (1 - np.exp(-x))); h = lambda y: y ** 2 / np.expm1(2 * y); ax = axs[1]
for q, c, ls, l, o in ((f, BL, "-", "train, x = −n ln(1−λ)", TH["probes"]["x_train"]), (h, OR, "--", "idle, y = t/T₂", TH["probes"]["y_idle"])):
    ax.plot(x, q(x), color=c, ls=ls, lw=1.6, label=l); ax.plot(o, q(o), "o", color=c, ms=5)
ax.set(xlabel="Dimensionless length", ylabel="Information per shot", ylim=(0, .48), xlim=(0, 4)); ax.legend(loc="upper right"); letter(ax, "b", -.2); ax = axs[2]
for T2, c, ls in ((50, GR, "-"), (100, SK, "--"), (200, BL, "-."), (400, PU, ":")):
    r = h(x) / (250 + x * T2); r /= r.max(); ax.plot(x, r, color=c, ls=ls, lw=1.5, label=f"T₂ = {T2} µs"); o = TH["probes"]["y_idle_per_second"][str(T2)]; ax.plot(o, 1, "o", color=c, ms=5)
ax.set(xlabel="Idle time, t/T₂", ylabel="Information per second (rel.)", ylim=(0, 1.08), xlim=(0, 3)); ax.legend(loc="upper right", handlelength=2.6); letter(ax, "c", -.2); save(fig, "fig5_theory")

# Figure 6: accuracy of the Gaussian information, rate against job size, certificates
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8), layout="constrained"); ax = axs[0]
for s, c, m, l in ((0, SK, "o", "before job 1"), (1, OR, "s", "before job 2"), (2, BL, "^", "before job 3")):
    M = np.array([z for b in TH["beliefs"] if b["step"] == s for z in b["mi"]]); ax.plot(M[:, 2], M[:, 1], m, color=c, ms=2.5, mew=0, alpha=.7, label=l)
ax.plot([0, 4.6], [0, 4.6], color="0.4", lw=.9); ax.set(xlabel="Exact information (bits)", ylabel="Gaussian information (bits)", xlim=(-.1, 4.6), ylim=(-.1, 4.6)); ax.legend(loc="upper left", markerscale=1.8, handletextpad=.2); letter(ax, "a", -.2)
b = g.Belief(np.random.default_rng(0), 4000); _, C, V = g.moments(b); al = np.arange(75); ax = axs[1]
def path(c0, m=30):
    S = C.copy(); I = c = 0.0; out = []
    for _ in range(m):
        u = th.gains(S, V, al); j = int(((I + u) / (c0 + c + g.SHOT_COST)).argmax()); I += u[j]; c += g.SHOT_COST[j]; i = g.KIDX[j]; S -= np.outer(S[:, i], S[i]) / (S[i, i] + V[i] / g.NSHOT[j]); out.append(I / (c0 + c))
    return np.array(out)
for c0, c, ls in ((.5, GR, "--"), (2, BL, "-"), (8, PU, "-.")):
    r = path(c0); ax.plot(range(1, 31), r / r.max(), color=c, ls=ls, lw=1.5, label=f"{c0:g} s"); ax.plot(r.argmax() + 1, 1, "o", color=c, ms=5)
ax.set(xlabel="Circuits in the job", ylabel="Rate / best rate", ylim=(0, 1.08)); ax.legend(title="Overhead", title_fontsize=8, loc="lower right"); letter(ax, "b", -.2); ax = axs[2]
Z = [("simple bound", [b["c0"]["2"]["cert"] for b in TH["beliefs"]], "0.5", ":"), ("dual bound", [b["c0"]["2"]["dual"] for b in TH["beliefs"]], BL, "-"), ("exact ratio\n(12 designs)", [b["small"]["ratio"] for b in TH["beliefs"]], OR, "--")]
for l, v, c, ls in Z: v = np.sort(v); ax.step(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, lw=1.6, label=l)
ax.set(xlabel="Greedy rate / best rate", ylabel="Fraction of belief states", xlim=(.1, 1.02), ylim=(0, 1.03)); fig.legend(*ax.get_legend_handles_labels(), loc="outside lower right", ncols=3, columnspacing=1); letter(ax, "c", -.2); save(fig, "fig6_information")

# Figure 7: overhead
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True, layout="constrained"); ck = TH["check"]
for ax, c0, l in zip(axs, (.5, 2., 8.), "abc"):
    for p in ("grid-25", "eig-rate-1", "eig-rate-auto"):
        v = np.array([k["trace"] for k in TH["campaigns"] if k["c0"] == c0 and k["policy"] == p]); c = np.array([ci(v[:, i]) for i in range(len(ck))]); ax.fill_between(ck, c[:, 1], c[:, 2], color=C_[p] if (C_ := dict(zip(P, ["0.72", "0.5", OR, GR, SK, PU, BL]))) else "", alpha=.15, lw=0); ax.plot(ck, c[:, 0], color=C_[p], marker=M_[p] if (M_ := dict(zip(P, "ovsD^Po"))) else "", ls=LS[p], ms=3.5, lw=1.5, label=p)
    ax.set_xscale("log"); ax.set_xticks([2.5, 5, 10, 20, 40, 80], ["2.5", "5", "10", "20", "40", "80"]); ax.minorticks_off(); ax.set_title(f"Overhead {c0:g} s"); ax.set_xlabel("Estimated processor time (s)"); letter(ax, l, -.1); ax.set_ylim(.2, 1.03)
axs[0].set_ylabel("Posterior of true hypothesis"); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(fig, "fig7_overhead")
with open(TAB + "tab_overhead.tex", "w") as f:
    for c in TH["beliefs"][0]["c0"]:
        z = [b["c0"][c] for b in TH["beliefs"]]; q = lambda k, h=np.mean: h([x[k] for x in z]); f1 = [b["c0"][c] for b in TH["beliefs"] if b["step"] == 0]
        f.write(f"{c} & {np.mean([x['n'] for x in f1]):.1f} & {np.mean([x['cost'] for x in f1]):.2f} & {np.mean([x['rate'] for x in f1]):.2f} & {q('n'):.1f} & {q('cost'):.2f} & {q('rate'):.2f} & {q('cert'):.2f} & {q('dual'):.2f} & {q('dual', min):.2f}\\\\\n")

# Figure 8: drift-aware planning
AR2 = ["standard", "robust plan", "robust update", "robust both", "grid"]; CR = dict(zip(AR2, ["0.35", BL, GR, PU, OR])); MR = dict(zip(AR2, "osD^v")); LR = dict(zip(AR2, ["-", "-", "--", "-.", ":"]))
get2 = lambda a, d: np.array([x["trace"] for x in sorted((x for x in RO["runs"] if x["arm"] == a and x["drift"] == d), key=lambda x: x["seed"])])
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained")
for ax, d, l in zip(axs, (0., .3), "ab"):
    for i, a in enumerate(AR2):
        v = get2(a, d); c = np.array([ci(v[:, k, 0]) for k in range(4)]); x = np.arange(4) + .07 * (i - 2); ax.errorbar(x, c[:, 0], yerr=[c[:, 0] - c[:, 1], c[:, 2] - c[:, 0]], color=CR[a], marker=MR[a], ls=LR[a], ms=4, lw=1.1, capsize=1.5, label=a)
    ax.set_xticks(range(4), ["5", "10", "20", "40"]); ax.set_ylim(.75, 1.02); ax.set_title("No drift" if d == 0 else "Drift 0.30"); ax.set_xlabel("Estimated processor time (s)"); letter(ax, l, -.18)
axs[0].set_ylabel("Posterior of true hypothesis"); ax = axs[2]
for i, a in enumerate(AR2):
    w = [((v := get2(a, d))[:, 2, 2] > .95) & (v[:, 2, 1] == 0) for d in (0., .15, .3)]; y = [x.sum() for x in w]; ax.plot(np.arange(3) + .07 * (i - 2), y, color=CR[a], marker=MR[a], ls=LR[a], ms=4, lw=1.1)
ax.set_xticks(range(3), ["0", "0.15", "0.30"]); ax.set(xlabel="Drift, σ", ylabel="Confident errors at 20 s (of 80)", ylim=(-.5, 10)); letter(ax, "c", -.18); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1.2); save(fig, "fig8_drift")
with open(TAB + "tab_robust.tex", "w") as f:
    for d in (0., .15, .3):
        f.write(f"\\multicolumn{{8}}{{l}}{{\\textit{{Drift $\\sigma={d:g}$}}}}\\\\\n"); s = get2("standard", d)
        for a in AR2 + ["grid, robust update"]:
            v = get2(a, d); r = [x for x in RO["runs"] if x["arm"] == a and x["drift"] == d]; e = [int(((v[:, k, 2] > .95) & (v[:, k, 1] == 0)).sum()) for k in (2, 3)]
            f.write(f"{a} & {np.mean([x['jobs'] for x in r]):.1f} & {np.mean([x['shots'] for x in r]):.0f} & " + " & ".join(f"{v[:, k, 0].mean():.3f}" for k in range(4)) + " & " + f"{e[0]} / {e[1]}\\\\\n")
        if d < .3: f.write("\\midrule\n")

# Figure 9: efficiency of agent decisions
MD = ["qwen3:8b", "deepseek-r1:8b", "gpt-oss:20b"]; AR = ["single", "team", "team+eig"]; NAME = {"qwen3:8b": "Qwen3 8B", "deepseek-r1:8b": "DeepSeek-R1 8B", "gpt-oss:20b": "GPT-OSS 20B"}
def dec(p, first):
    out = []
    for d in DE:
        if d["policy"] != p: continue
        z = [x for x in d["decisions"] if (x["step"] == 0) == first and x["bits_opt"] > 1e-9]
        if z: r = np.array([[x["bits"] / x["cost"], x["bits_re"] / x["cost_re"], x["bits_opt"] / x["cost_opt"], x["n"], x["n_opt"], x["cost"], x["cost_opt"]] for x in z]); out.append([(r[:, 0] / r[:, 2]).mean(), (r[:, 1] / r[:, 2]).mean(), (r[:, 0] / r[:, 1]).mean(), *r[:, 3:].mean(0), len(z)])
    return np.array(out)
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.1), sharey=True, layout="constrained"); y = [10 - i - (i // 3) * .5 for i in range(9)]; E = {}
for i, p in enumerate(f"{m} | {a}" for m in MD for a in AR):
    for first, mk, dy in ((True, "o", .14), (False, "s", -.14)):
        v = dec(p, first); E[p, first] = v
        for ax, k in zip(axs, (0, 1, 2)):
            c = ci(v[:, k]); ax.errorbar(c[0], y[i] + dy, xerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt=mk, ms=4.2, color=BL if first else OR, lw=1, label=("first job" if first else "later jobs") if i == 0 else None)
for ax, t, l in zip(axs, ("Total efficiency, η", "Choice of circuits, η (circ)", "Choice of shots, η (shots)"), "abc"): ax.set(xlabel=t, xlim=(0, 1.04)); ax.grid(axis="y", color="0.92"); ax.set_axisbelow(True); letter(ax, l, -.04)
axs[0].set_yticks(y, [f"{NAME[m]}, {a}" for m in MD for a in AR]); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=2); save(fig, "fig9_efficiency")
with open(TAB + "tab_efficiency.tex", "w") as f:
    for i, m in enumerate(MD):
        for a in AR:
            u, w = E[f"{m} | {a}", True], E[f"{m} | {a}", False]; q = lambda v: " & ".join(f"{v[:, k].mean():.2f}" for k in (0, 1, 2)) + f" & {v[:, 3].mean():.1f} / {v[:, 4].mean():.1f} & {v[:, 5].mean():.1f} / {v[:, 6].mean():.1f}"
            f.write(f"{NAME[m] if a == 'single' else ''} & {a} & {q(u)} & {q(w)}\\\\\n")
        if i < 2: f.write("\\midrule\n")

# Figure 10: where the best agent is competitive (exploratory)
LL = json.load(open(RES + "llm.json"))["runs"]; tr = lambda p: np.array([r["trace"][:3] for r in sorted((r for r in (LL if "|" in p else R) if r["policy"] == p and r.get("drift", 0) == 0 and r["seed"] < 40), key=lambda r: r["seed"])])[:, :, 0]
G = tr("gpt-oss:20b | single"); Q = ["random-1", "random-16", "eig-1", "eig-rate-1", "uncertainty-16", "grid-25", "eig-rate-auto"]; rows = [(q, k, G[:, k] - tr(q)[:, k]) for q in Q for k in range(3)]
pv = np.array([wilcoxon(d).pvalue for *_, d in rows]); ph = holm(pv)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained", width_ratios=[1.15, 1]); ax = axs[0]; ax.axvline(0, color="0.5", lw=.8)
for i, (q, k, d) in enumerate(rows):
    c = ci(d); yy = 7 - i // 3 + .22 * (1 - k); ax.errorbar(c[0], yy, xerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt="os^"[k], ms=4.2, color=(SK, OR, BL)[k], mfc=(SK, OR, BL)[k] if ph[i] < .05 else "white", lw=1, label=f"{(5, 10, 20)[k]} s" if i < 3 else None)
ax.set_yticks(range(7, 0, -1), Q); ax.set_xlabel("GPT-OSS single − classical policy"); ax.legend(loc="lower right"); letter(ax, "a", -.02)
TR = np.vstack([g.prior(np.random.default_rng([s, 2]), s % 4, 1) for s in range(40)]); hy = np.arange(40) % 4; lo = TR[:, 0] < np.median(TR[:, 0]); sh = TR[:, 1] < np.median(TR[:, 1])
REG = [("low λ", lo), ("high λ", ~lo), ("long T₂", ~sh), ("short T₂", sh)] + [(g.HNAMES[i], hy == i) for i in range(4)]; ax = axs[1]
for p, c, m, l, dy in (("gpt-oss:20b | single", OR, "s", "GPT-OSS single", .2), ("eig-rate-1", PU, "P", "eig-rate-1", 0), ("eig-rate-auto", BL, "o", "eig-rate-auto", -.2)):
    for i, (n, k) in enumerate(REG): v = ci(tr(p)[k, 1]); ax.errorbar(v[0], 8 - i + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=m, ms=4.2, color=c, lw=1, label=l if i == 0 else None)
ax.set_yticks(range(8, 0, -1), [n for n, _ in REG]); ax.set_xlabel("Posterior of true hypothesis at 10 s"); fig.legend(*ax.get_legend_handles_labels(), loc="outside lower right", ncols=3, columnspacing=1.2); letter(ax, "b", -.02); save(fig, "fig10_where")
with open(TAB + "tab_where.tex", "w") as f:
    for i in range(0, 21, 3): f.write(rows[i][0] + "".join(f" & {iv(ci(rows[i + k][2]))} & {ptex(ph[i + k])}" for k in range(3)) + "\\\\\n")
with open(TAB + "tab_regime.tex", "w") as f:
    for n, k in REG:
        n = n.replace("λ", "$\\lambda$").replace("T₂", "$T_2$"); v = [tr(p)[k, 1] for p in ("gpt-oss:20b | single", "eig-1", "eig-rate-1", "eig-rate-auto", "grid-25")]
        f.write(f"{n} & {k.sum()} & " + " & ".join(f"{x.mean():.3f}" for x in v) + f" & {iv(ci(v[0] - v[2]))} & {iv(ci(v[0] - v[3]))}\\\\\n")

# Menu table and diagnosis references
b = g.Belief(np.random.default_rng(0), 4000); D, V = rb.drift_var(b)
with open(TAB + "tab_menu.tex", "w") as f:
    for i, (k, v) in enumerate(g.KINDS):
        tau = g.REP_DELAY_S + g.duration(k, v); f.write(f"{k}{v or ''} & {g.duration(k, v) * 1e6:.2f} & {1024 * tau:.3f} & {V[i]:.3f} & {np.sqrt(D[i]):.4f} & {V[i] / D[i]:.0f} & {np.sqrt(2 * V[i] / (D[i] * tau)):.0f} & {np.sqrt(2 * V[i] / (12 * D[i] * tau)):.0f}\\\\\n")
import diagnosis as dg
from scipy.stats import binomtest
WD = json.load(open(RES + "diagnosis.json")); TRU = [x["mechanism"] for x in DG]; AN = {"residual rule": [x["rule"] for x in DG], "full likelihood": [x["bic"] for x in DG]}
LB = {("qwen3:8b", "False"): "Qwen3", ("deepseek-r1:8b", "False"): "DeepSeek-R1", ("gpt-oss:20b", "low"): "GPT-OSS, low", ("gpt-oss:20b", "medium"): "GPT-OSS, medium"}
for k, n in LB.items(): z = {r["seed"]: r["answer"] for r in WD if (r["model"], r["think"]) == k}; AN[n] = [z[x["seed"]] for x in DG]
OK = {k: np.array([a == b for a, b in zip(v, TRU)]) for k, v in AN.items()}; ORD = list(LB.values()) + ["residual rule", "full likelihood"]
def mcn(a, b): x, y = int((a & ~b).sum()), int((b & ~a).sum()); return x, y, float(binomtest(x, x + y).pvalue) if x + y else 1.0
with open(TAB + "tab_diagnosis.tex", "w") as f:
    for m in dg.MECH:
        k = np.array([t == m for t in TRU]); z = [x for x in DG if x["mechanism"] == m]
        f.write(f"{m} & {np.median([x['chi2'] for x in z]):.0f} & {sum(x['p_value'] < .01 for x in z)} & " + " & ".join(str(int(OK[a][k].sum())) for a in ORD) + "\\\\\n")
    f.write("\\midrule\nAccuracy (\\%) & & & " + " & ".join(f"{100 * OK[a].mean():.1f}" for a in ORD) + "\\\\\n")
cmp_ = [(n, r, *((None, None, float(binomtest(int(OK[n].sum()), 120, 1 / 6).pvalue)) if r == "chance" else mcn(OK[n], OK[r]))) for n in LB.values() for r in ("chance", "residual rule", "full likelihood")] + [("GPT-OSS, medium", "GPT-OSS, low", *mcn(OK["GPT-OSS, medium"], OK["GPT-OSS, low"]))]
hp = holm(np.array([c[-1] for c in cmp_]))
with open(TAB + "tab_diagpairs.tex", "w") as f:
    for i, (a, b_, x, y, p) in enumerate(cmp_): f.write(f"{a if i % 3 == 0 or i == 12 else ''} & {b_} & {f'{x} / {y}' if x is not None else '--'} & {ptex(hp[i])}\\\\\n")
rej = np.array([x["p_value"] < .01 for x in DG]); print("diagnosis given rejection", rej.sum(), {k: round(float(v[rej].mean()), 3) for k, v in OK.items()})
GA = {n: np.where(rej, AN[n], "none") for n in LB.values()}; GO = {n: np.array([a == b for a, b in zip(v, TRU)]) for n, v in GA.items()}
for n, v in GO.items(): print("gated", n, v.mean(), "vs own", mcn(v, OK[n]), "vs rule", mcn(v, OK["residual rule"]), "vs full", mcn(v, OK["full likelihood"]), {m: int(v[np.array(TRU) == m].sum()) for m in dg.MECH})
fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.1), layout="constrained", width_ratios=[1.25, 1, 1]); ax = axs[0]
for i, n in enumerate(ORD):
    c = ci(OK[n]); ax.errorbar(c[0], 5 - i + .12, xerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt="o", ms=4.5, color=BL if i < 4 else "0.35", lw=1, label="answer as given" if i == 0 else None)
    if n in GO: c = ci(GO[n]); ax.errorbar(c[0], 5 - i - .16, xerr=[[c[0] - c[1]], [c[2] - c[0]]], fmt="s", ms=4.2, color=OR, lw=1, label="after chi-square gate" if i == 0 else None)
ax.axvline(1 / 6, color="0.5", ls=":", lw=1); ax.text(1 / 6 + .01, -.55, "chance", fontsize=7.5, va="center"); ax.set_yticks(range(5, -1, -1), ORD); ax.set(xlim=(0, 1), ylim=(-.8, 5.5), xlabel="Accuracy"); letter(ax, "a", -.02)
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncols=2, columnspacing=1.2)
for ax, n, l in zip(axs[1:], ("GPT-OSS, low", "residual rule"), "bc"):
    K = np.array([[sum(t == m and a == q for t, a in zip(TRU, AN[n])) for q in dg.MECH] for m in dg.MECH]); ax.imshow(K, cmap="Blues", vmin=0, vmax=24, aspect="auto")
    for y_ in range(6):
        for x_ in range(6):
            if K[y_, x_]: ax.text(x_, y_, K[y_, x_], ha="center", va="center", fontsize=8, color="white" if K[y_, x_] > 13 else "black")
    ax.set_xticks(range(6), dg.MECH, rotation=45, ha="right"); ax.set_yticks(range(6), dg.MECH if l == "b" else [""] * 6); ax.set_title(n); ax.set_xlabel("Answer"); ax.tick_params(length=0); letter(ax, l, -.13 if l == "c" else -.12)
axs[1].set_ylabel("True mechanism"); save(fig, "fig11_diagnosis")

# LLM agents under drift
DR = json.load(open(RES + "llm_drift.json"))["runs"]; full = lambda S_, p, d: np.array([r["trace"][:3] for r in sorted((r for r in S_ if r["policy"] == p and r.get("drift", 0) == d and r["seed"] < 40), key=lambda r: r["seed"])])
rd = {q: full(R, q, .15) for q in ("eig-rate-auto", "grid-25")}; PD = [f"{m} | {a}" for m in MD for a in ("single", "team+eig")]
pr = holm(np.array([wilcoxon(full(DR, p, .15)[:, 2, 0] - rd[q][:, 2, 0]).pvalue for p in PD for q in rd]))
with open(TAB + "tab_llmdrift.tex", "w") as f:
    for i, p in enumerate(PD):
        t = full(DR, p, .15); r = [x for x in DR if x["policy"] == p]; st = [x for x in r if x["stopped"]]; m, a = p.split(" | ")
        f.write(f"{NAME[m] if a == 'single' else ''} & {a} & " + " & ".join(f"{t[:, k, 0].mean():.3f}" for k in range(3)) + f" & {np.mean([x['used_s'] for x in r]):.1f} & {len(st)} ({sum(x['trace'][2][1] == 0 for x in st)}) & " + " & ".join(f"{iv(ci(t[:, 2, 0] - rd[q][:, 2, 0]))} & {ptex(pr[2 * i + k])}" for k, q in enumerate(rd)) + "\\\\\n")
    f.write("\\midrule\n")
    for q in rd: f.write(f"Classical & {q} & " + " & ".join(f"{rd[q][:, k, 0].mean():.3f}" for k in range(3)) + " & -- & -- & & & &\\\\\n")
for p in PD:
    d = full(DR, p, .15)[:, 2, 0] - full(LL, p, 0)[:, 2, 0]; print("drift effect 20 s", p, np.round(ci(d), 3), wilcoxon(d).pvalue)
d = rd["eig-rate-auto"][:, 2, 0] - full(R, "eig-rate-auto", 0)[:, 2, 0]; print("drift effect planner", np.round(ci(d), 3), wilcoxon(d).pvalue)
for k in range(3): d = full(DR, PD[5], .15)[:, k, 0] - full(DR, PD[4], .15)[:, k, 0]; print("GPT team+eig - single, drift", (5, 10, 20)[k], np.round(ci(d), 3), wilcoxon(d).pvalue)
with open(TAB + "tab_example.tex", "w") as f:
    for s in range(4):
        d = next(x for x in DE if x["policy"] == "gpt-oss:20b | single" and x["seed"] == s)
        for i, x in enumerate(d["decisions"]):
            c = ", ".join(f"{g.KINDS[k][0]}{g.KINDS[k][1] or ''}" for k in x["circuits"]); e = (x["bits"] / x["cost"]) / (x["bits_opt"] / x["cost_opt"])
            f.write((f"{s} ({g.HNAMES[s]})" if i == 0 else "") + f" & {x['step'] + 1} & {x['pmax']:.2f} & {c} & {x['shots']:.0f} & {x['cost']:.2f} & {x['bits']:.2f} & {e:.2f}\\\\\n")
        if s < 3: f.write("\\midrule\n")
