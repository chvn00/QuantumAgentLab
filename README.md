# QuantumAgentLab

Code of the article *QuantumAgentLab: Benchmarking Autonomous LLM Agents against Information-Optimal Planning for Experiments on Quantum Hardware*, by Cesar Hernando Valencia Niño (submitted to *Technologies*, MDPI).

Language-model agents propose experiments that identify the noise mechanism of a pair of qubits. Deterministic code verifies the proposals and updates a Bayesian belief. The agents are compared with a planner that maximises information per second of processor time.

![QuantumAgentLab](figures/fig1_architecture.png)

## Contents

| Folder | Content |
|---|---|
| `code/` | programs of the experiments, the analysis, the figures and the tables |
| `docs/` | analysis plans |
| `figures/` | figures of the article |

## Data

The data are on Zenodo: [10.5281/zenodo.25698005](https://doi.org/10.5281/zenodo.25698005). Unpack `quantumagentlab-data.zip` in this folder: it creates `results/`, which the programs read and write.

## Installation

```
pip install -r requirements.txt
```

The agents need [Ollama](https://ollama.com). The article used version 0.40.25 with `qwen3:8b` (500a1f067a9f), `deepseek-r1:8b` (6995872bfe4c) and `gpt-oss:20b` (f38aa0c53da5).

## Figures and tables from the published data

Run everything from `code/`. Output goes to `manuscript/figures` and `manuscript/tables`.

```
cd code
python make_figures2.py     # simulations and agents
python make_figures3.py     # hardware experiment
python make_figures4.py     # explainability of the agents' choices
```

## Repeating the experiments

These programs overwrite files in `results/` or, in the case of the agents, skip the runs already present there. Use an empty `results/` folder for a new run.

| Command | Produces |
|---|---|
| `python agentlab.py` | `simulation.json`: classical policies |
| `python theory.py` | `theory.json`: numerical checks of the theory |
| `python robust.py` | `robust.json`: planning under drift |
| `python stopping.py` | `stopping.json`: stopping rules |
| `python diagnosis.py` | `diagnosis_data.json`: devices with mechanisms outside the model |
| `python run_llm.py --models qwen3:8b deepseek-r1:8b gpt-oss:20b --seeds 40 --budget 20 --out llm` | `llm.json`: agents |
| `python run_llm.py --models qwen3:8b deepseek-r1:8b gpt-oss:20b --seeds 40 --budget 20 --drift 0.15 --arms single team+eig --out llm_drift` | `llm_drift.json`: agents under drift |
| `python run_diagnosis.py --models qwen3:8b deepseek-r1:8b gpt-oss:20b --devices 120` | `diagnosis.json` |
| `python run_diagnosis.py --models gpt-oss:20b --devices 120 --think medium` | adds the medium-reasoning arm |
| `python replay.py ../results/llm_log.jsonl` | `decisions.json`: efficiency of each decision |
| `python explain.py ../results/llm_log.jsonl` | `explain.json`: which features of the state explain the choices of each agent |

## IBM processor

`python run_hardware.py --local` is a rehearsal without cost. `python run_hardware.py` shows the plan and submits nothing. `python run_hardware.py --submit` asks for confirmation and **spends processor time of your IBM account** (196 s in the article). `save_ibm_account.py` stores your key with IBM's own function; never write a key in a file of this repository. The program keeps a record of the time used in `ledger_qpu.json`, two folders above `code/`.

`docs/analysis_plan.md` holds the analysis plans, written before each group of runs.

## Licence

Code: MIT. Data: CC BY 4.0.

## Citation

See `CITATION.cff`. Until the article is published, please cite the data: Valencia Niño, C.H. *Data of QuantumAgentLab*, version 1.0.0; Zenodo, 2026. https://doi.org/10.5281/zenodo.25698005

## Author

Cesar Hernando Valencia Niño, Programa de Ingeniería Electrónica, Institución Universitaria Tecnológica de Santander, Bucaramanga, Colombia. ORCID [0000-0001-6077-6458](https://orcid.org/0000-0001-6077-6458).
