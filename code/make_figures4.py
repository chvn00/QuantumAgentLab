"""Figure and table of the explainability analysis. Reads results/explain.json."""
from make_figures import *

X = json.load(open(RES + "explain.json")); F = ["uncertainty shown", "not yet measured", "deviation from prediction", "CZ train", "Ramsey", "echo", "length of the circuit"]; O = [0, 1, 2, 6, 3, 4, 5]
NM = {"qwen3:8b": "Qwen3 8B", "deepseek-r1:8b": "DeepSeek-R1 8B", "gpt-oss:20b": "GPT-OSS 20B"}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), layout="constrained", sharey=True, sharex=True)
for ax, (m, n), l in zip(axs, NM.items(), "abc"):
    a, p = [np.array(X["models"][m][w]["auc_drop"])[O] for w in ("agent", "planner")]; y = np.arange(7)[::-1]
    ax.hlines(y, np.minimum(a, p), np.maximum(a, p), color="0.8", lw=1.2, zorder=0); ax.plot(p, y, "s", color="#0072B2", mfc="white", mew=1.3, ms=5.5, label="rate-optimal planner, same states"); ax.plot(a, y, "o", color="#D55E00", ms=5.5, label="agent")
    ax.axvline(0, color="0.6", lw=.8, zorder=0); ax.set_title(n); ax.set(xlabel="Loss of AUC when shuffled", ylim=(-.6, 6.6)); letter(ax, l, -.06)
axs[0].set_yticks(np.arange(7)[::-1], [F[i] for i in O]); fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=2); save(fig, "fig13_explain")
with open(TAB + "tab_explain.tex", "w") as f:
    for k, (m, n) in enumerate(NM.items()):
        if k: f.write("\\midrule\n")
        for w, t in (("agent", "agent"), ("planner", "planner")):
            r = X["models"][m][w]; c = lambda j: f"${r['beta'][j]:+.2f}$ [${r['beta_ci'][0][j]:+.2f}$, ${r['beta_ci'][1][j]:+.2f}$]"
            f.write(f"{n if w == 'agent' else ''} & {t} & {r['decisions'] if w == 'agent' else ''} & {100 * r['rate']:.1f} & {r['auc_additive']:.2f} & {r['auc_pairs']:.2f} & {c(0)} & {c(1)} & {c(6)}\\\\\n")
