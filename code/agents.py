"""LLM experimenters. The models propose; code verifies and, in the +eig arm, selects by information rate.
Arms: single    one planner
      team      analyst -> planner -> critic (three calls, same model)
      team+eig  the team proposes candidates and Algorithm 1 selects among them"""
import re
import numpy as np
import agentlab as g

ARMS = ["single", "team", "team+eig"]
LAB = """You work in a laboratory that characterises the noise of ONE PAIR of qubits on a quantum processor.
Exactly one hypothesis is true:
- incoherent: only depolarising CZ error, T2 decay and readout error
- coherent-CZ: incoherent noise plus a fixed extra phase in every CZ gate
- detuning: incoherent noise plus a frequency offset while the qubit is idle
- both: coherent-CZ and detuning together
Available circuits (p0 is the measured probability of the all-zero outcome, ideally 1):
- readout: no gates. Measures readout error only.
- train<n>: n CZ gates in a row. The ONLY circuits that contain CZ gates. Depolarising error makes p0 fall smoothly to 0.25; an extra phase makes p0 oscillate with n. Small phases show only at large n.
- ramsey<t>: idle t microseconds. T2 makes p0 fall smoothly to 0.5; a detuning makes p0 oscillate with t.
- echo<t>: idle t microseconds with a refocusing pulse. Measures T2 and is blind to detuning.
A job costs 2 s fixed plus the shots of its circuits, so one job with several circuits is cheaper than several jobs."""
MENU = {f"{k}{v if v else ''}": i for i, (k, v) in enumerate(g.KINDS)}
NAMES = {k: ", ".join(f"{a}{v}" if v else a for a, v in g.KINDS if a == k) for k in ("readout", "train", "ramsey", "echo")}
FORMAT = ('Write each experiment as "<circuit>@<shots>", for example "train32@1024". Only these circuits exist: ' + "; ".join(NAMES.values()) +
          ". Only these shots exist: 256, 1024, 4096. Use at most 20 experiments. "
          "If the evidence is already conclusive you may stop and save processor time with an empty batch [].")


def report(b, remaining):
    w, P = b.stack(); mu = w @ P; sd = np.sqrt(np.maximum(w @ (P - mu) ** 2, 0))
    rows = []
    for name, i in MENU.items():
        obs = f"measured {b.K[i] / b.N[i]:.3f} with {int(b.N[i])} shots" if b.N[i] else "not measured"
        rows.append(f"{name}: expected p0 {mu[i]:.3f} +- {sd[i]:.3f}; {obs}")
    cost = ", ".join(f"{s} shots {s * g.REP_DELAY_S:.2f} s" for s in g.SHOTS)
    return (f"Probability of each hypothesis: {dict(zip(g.HNAMES, np.round(b.ph(), 3).tolist()))}\n"
            f"Processor time left: {remaining:.1f} s. Cost per circuit: {cost}.\n"
            "State of every circuit (a large +- means that the hypotheses still disagree there):\n" + "\n".join(rows))


def parse(raw):
    """Verified design identifiers and the number of rejected entries."""
    ids, bad = [], 0
    for x in raw if isinstance(raw, list) else []:
        m = re.fullmatch(r"\s*(readout|train|ramsey|echo)\s*(\d*)\s*@\s*(\d+)\s*", str(x).lower())
        name = m and (m[1] if m[1] == "readout" else m[1] + m[2])
        if m and name in MENU and int(m[3]) in g.SHOTS:
            ids.append(MENU[name] * len(g.SHOTS) + g.SHOTS.index(int(m[3])))
        else:
            bad += 1
    return ids[:32], bad


class Chooser:
    def __init__(self, llm, arm):
        self.llm, self.arm = llm, arm
        self.stats = {"decisions": 0, "calls": 0, "invalid": 0, "repairs": 0, "fallback": 0, "stopped": 0}

    def _ask(self, role, task, user):
        n = self.llm.calls; r = self.llm.ask(LAB + "\n\n" + task, user, role=role); self.stats["calls"] += self.llm.calls - n
        return r if isinstance(r, dict) else {}

    def propose(self, state):
        plan = ('You are the planner. Choose the next job so that it separates the hypotheses that are still possible, using little processor time. ' + FORMAT +
                ' Answer with JSON only: {"reason": "<max 40 words>", "batch": ["..."]}')
        if self.arm == "single":
            return self._ask("planner", plan, state).get("batch")
        a = self._ask("analyst", 'You are the analyst. Say what the data show and which hypotheses must still be separated. Do not choose experiments. '
                      'Answer with JSON only: {"reading": "<max 50 words>", "separate": ["<hypothesis>", "<hypothesis>"], "missing_evidence": "<max 30 words>"}', state)
        note = f"\n\nAnalyst: {a.get('reading')} To separate: {a.get('separate')}. Missing evidence: {a.get('missing_evidence')}" if a else ""
        b = self._ask("planner", plan, state + note).get("batch")
        c = self._ask("critic", 'You are the critic. Check the proposed job: does it contain the circuits that separate the remaining hypotheses, does it repeat what is known, does it waste time? '
                      'Correct it. ' + FORMAT + ' Answer with JSON only: {"objection": "<max 40 words>", "batch": ["..."]}', state + note + f"\n\nProposed job: {b}").get("batch")
        return c if c == [] or parse(c)[0] else b                    # the critic has the last word, stopping included

    def __call__(self, policy, b, rng, step, remaining):
        if g.OVERHEAD_S + g.SHOT_COST.min() > remaining:             # no job fits: stop without asking
            return []
        self.stats["decisions"] += 1
        state = report(b, remaining); raw = self.propose(state)
        if raw == []:                                                # voluntary stop
            self.stats["stopped"] = 1
            return []
        ids, bad = parse(raw); self.stats["invalid"] += bad
        if not ids:                                                  # one chance to correct an unusable proposal
            self.stats["repairs"] += 1
            raw = self._ask("repair", "You are the planner. Your last proposal could not be run. Correct it. " + FORMAT +
                            ' Answer with JSON only: {"batch": ["..."]}', state + f"\n\nRejected proposal: {raw}").get("batch")
            if raw == []:
                self.stats["stopped"] = 1
                return []
            ids, bad = parse(raw); self.stats["invalid"] += bad
        if ids and self.arm.endswith("+eig"):
            m = np.zeros(len(g.DESIGNS), bool)
            for j in ids:                                            # the optimiser may change the shots
                k = j - j % len(g.SHOTS); m[k:k + len(g.SHOTS)] = True
            ids = g.greedy_batch(b, None, True, remaining, m)
        ids = g.fits(ids, remaining)
        if not ids:                                                  # counted and reported, never hidden
            self.stats["fallback"] += 1
            ids = g.fits([int(rng.integers(len(g.DESIGNS)))], remaining) or [0]
        return ids
