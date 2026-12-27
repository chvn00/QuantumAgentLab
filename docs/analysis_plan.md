# Analysis plan of the LLM agents (written before the full run, 25 December 2026)

English translation of the plans kept with the project. Dates are those of the original text.

- Devices: 0 to 39, ten per hypothesis. Devices 1000 to 1003 are for testing and do not enter the analysis.
- Budget: 20 s of simulated QPU time. Models: qwen3:8b, deepseek-r1:8b, gpt-oss:20b, with the least reasoning that each one allows.
- Versions: `single`, `team`, `team+eig`.
- Primary outcome: probability of the true hypothesis at 10 s.
- Secondary: the same probability at 5 and 20 s, accuracy, QPU seconds used, voluntary stops and how many of them with the wrong hypothesis, invalid proposals, random choices.
- Comparisons per model, paired by device: `team` - `single`; `team+eig` - `team`; each version - `eig-rate-auto`; each version - `random-1`.
- Statistics: mean difference with 95 % bootstrap interval (10 000), two-sided Wilcoxon test, Holm correction over all the comparisons of the primary outcome.
- The instructions of the agents are not changed after the run starts. The console stores the SHA fingerprint of the programs.
- All models and versions are reported, also those that turn out worse than the classical methods.

# Second plan: new experiments (written on 26 December 2026, before running them)

Reason: the analysis of the first run showed where the agents lose (they choose few circuits). These two questions look for tasks in which the classical planner has no initial advantage.

## A. Diagnosis of a mechanism that the likelihood does not contain
- 120 devices (0 to 119), 20 per mechanism: none, heating, leakage, beating, slow noise, pulse error. Devices 2000 to 2059 served to set the intensities and do not enter.
- Models: the three of the first run, one call per device. In addition, GPT-OSS with medium reasoning.
- Primary outcome: accuracy among the six mechanisms. Chance: 1/6.
- References: residual rule (chi-square at 1 % and family of circuits with the largest misfit) and BIC with all the mechanisms programmed. BIC is the practical upper bound, because it knows the formulas that the agent does not receive.
- Comparisons: each model against chance (exact binomial), against the rule and against BIC (exact McNemar), and medium against low reasoning in GPT-OSS. Holm correction over all of them.
- Secondary: confusion matrix and false alarms when the mechanism is "none".

## B. Planning under drift
- Devices 0 to 39, drift of 0.15, budget of 20 s, versions `single` and `team+eig`, three models.
- Primary outcome: probability of the true hypothesis at 20 s. Secondary: at 5 and 10 s.
- Paired comparisons with `eig-rate-auto` and with `grid-25` under the same drift. Two-sided Wilcoxon, 95 % bootstrap interval, Holm over the 12 comparisons.

All results are reported, favourable or not.

# Third plan: real processor (written on 26 December 2026, before submitting jobs)

- One IBM Heron processor, the least busy at the start. Two pairs of qubits without common neighbours: the one with the smallest CZ error and the one with the median error, among the pairs whose published properties fall in the prior ranges.
- Policies: `eig-rate-auto`, GPT-OSS with a single planner (low reasoning) and `grid-25`. Up to 20 planned seconds per policy and pair. The grid only runs complete.
- In rounds: one job of each policy on each pair, in alternating order, so that drift affects all of them equally.
- Validation: the 25 circuits with 4096 shots per pair, after all the policies. No policy sees them.
- Primary outcome: mean logarithmic loss per shot of the prediction of each policy on the validation, minus the entropy of the measured frequencies (millibits; lower is better), at 20 planned seconds. Secondary: at 5 and 10 s.
- Also: most probable hypothesis of each policy and whether they agree, planned and billed seconds, chi-square fit of the four-hypothesis model to the validation.
- With two pairs there is no significance test among policies. The report is descriptive, with the uncertainty due to shots.
- Limit of 230 billed seconds. Everything submitted is reported, also if something fails.
- The IBM program accepts a single number of shots per job: larger numbers are sent as repetitions of the same circuit and added.
