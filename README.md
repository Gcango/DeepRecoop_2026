# DeepReCoop proof-of-concept simulator

Code and data for "DeepReCoop: Federated Deep Reinforcement Trust for Cooperative Forwarding in UAV-Assisted Intermittently Connected IoT Networks".

Requirements: Python 3.10+, NumPy, SciPy, Matplotlib (no deep-learning framework).

| File | Purpose |
|---|---|
| `deeprecoop_sim.py` | Simulator, 8 methods, batched NumPy Double DQN, Beta reputation, UAV-borne FedAvg / TW-FedAvg |
| `run_campaign.py` | Runs experiments E1–E3 (560 runs, 10 seeds) in parallel; writes one JSON line per run |
| `analyse.py` | Means, 95% CIs, Wilcoxon + Holm tests, figures 3–8, tables |
| `figs_arch.py` | Figure 1 (scenario) and Figure 2 (ATE pipeline) |
| `build_sections.py` | Inserts results text, Table 3 and references into the manuscript |
| `results_campaign.jsonl` | Raw results of the 560 runs used in the paper |

Reproduce:

```
OMP_NUM_THREADS=1 python run_campaign.py results.jsonl     # ~30 min on 4 cores
python analyse.py results.jsonl out/
python figs_arch.py out/
```

Single run: `python deeprecoop_sim.py --method deeprecoop_tw --rho 0.2 --seed 1`
Methods: epidemic, spray_wait, greedy, beta_rep, dqn_notrust, deeprecoop_local, deeprecoop_fedavg, deeprecoop_tw.
