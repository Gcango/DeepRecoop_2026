import sys
p = sys.argv[1]
s = open(p).read()

ABSTRACT = """UAV swarms are increasingly used as data mules for IoT sensors deployed beyond terrestrial backhaul. Packets must still cross several ground hops before a UAV can collect them, so delivery depends on whether ground nodes cooperate, and selfish or compromised nodes can silently drop traffic. This paper presents DeepReCoop, a framework that couples a learned forwarding policy with reputation at two levels. On each ground node, an Adaptive Trust Engine uses a lightweight Double Deep Q-Network (1,475 parameters) whose state includes the Beta reputation of each candidate next hop, together with energy, link quality, density, buffer occupancy and time since the last UAV contact, to decide whether to relay, hold or drop a packet. Observed forwarding outcomes update both the network and the reputation. Across the swarm, UAVs carry local models between disconnected clusters and aggregate them with weights derived from the reputation each cluster already holds and from model staleness, together with a robust distance filter. A reproducible proof-of-concept simulation with 75 nodes in five clusters, three UAVs, 0–40% misbehaving nodes and model poisoning was run with ten paired seeds per configuration. Plain federated averaging collapsed under poisoning, with delivery falling by about 13 percentage points, whereas the trust- and staleness-weighted aggregation fully preserved the delivery obtained without poisoning. The learned policy matched a tuned Beta-reputation baseline in delivery and energy and identified misbehaving nodes without false positives. Replication-based routing delivered more packets at 1.6 to 4.7 times the energy cost. The results also show that the model exchange cost must be reduced before federation pays off. DeepReCoop therefore provides a sound, open basis for trust-aware cooperation in UAV-assisted IoT, and the paper identifies the larger-scale and hardware validation needed next."""

RESULTS = r"""
This section reports the evaluation-episode results. Unless stated otherwise, values are means with 95% confidence intervals over ten paired seeds, and $p$-values are Holm-corrected Wilcoxon signed-rank tests comparing DeepReCoop + TW-FedAvg with each other method. Raw per-run results are included in the released data.

## 6.1. Delivery, energy and overhead under misbehaviour (E1)

Figure 3 shows the packet delivery ratio as the fraction of misbehaving nodes grows, and Figure 4 the energy spent per delivered packet. Table 3 lists all metrics at 0%, 20% and 40%.

**Figure 3.** Packet delivery ratio versus fraction of misbehaving ground nodes (mean and 95% confidence interval over ten seeds; model poisoning enabled).

![](../figures/fig3_pdr_vs_rho.png){width=60%}

**Figure 4.** Energy per delivered packet versus fraction of misbehaving ground nodes (logarithmic scale). Energy includes data, control and model-exchange traffic.

![](../figures/fig4_energy_vs_rho.png){width=60%}

{{TABLE3}}

Three observations stand out.

First, replication buys robustness with energy. Spray-and-Wait achieved the highest delivery at every level of misbehaviour (0.713 ± 0.057 at 20% and 0.738 ± 0.046 at 40%), and Epidemic routing was close behind. With 20% misbehaving nodes, Spray-and-Wait spent 90.2 mJ and 17.8 transmissions per delivered packet, and Epidemic spent 137.4 mJ and 30.0 transmissions. All single-copy methods stayed between 36 and 39 mJ and between 3.1 and 3.7 transmissions, except for the federated variants, which are discussed below. The gap widened with misbehaviour: at 40%, Epidemic spent 214 mJ per delivered packet, 4.7 times the Beta-reputation baseline.

Second, among single-copy methods, trust matters and the learned policy is competitive with a tuned reputation rule. Greedy forwarding degraded the most, from 0.720 to 0.575 between 0% and 40%. At 20%, DeepReCoop + TW-FedAvg delivered 2.9 percentage points more than greedy forwarding ($p = 0.029$). Its difference from the Beta-reputation baseline (+2.5 points) was not significant ($p = 0.19$), and at 40% the two were indistinguishable ($p = 1.0$). DeepReCoop-Local and the variant without trust features performed within one percentage point of each other at every level. In this scenario, therefore, the state features other than trust (link quality, progress and UAV timing) already let the DQN learn to route around most misbehaving neighbours after five training episodes.

Third, the learned policy and the threshold rule observe misbehaviour differently. All DQN-based variants flagged only truly misbehaving nodes (precision 1.00 at every level), but with recall between 0.49 and 0.66, because once a neighbour is learned to be bad the agent stops relaying to it and stops collecting evidence about it. The Beta-reputation baseline kept probing and reached recall of 0.97–1.00 at the cost of false positives (precision 0.63–0.88).

## 6.2. Federated aggregation and model poisoning (E2)

Figure 5 isolates the federated layer. With poisoning enabled (E1), plain FedAvg was the worst single-copy method: its delivery fell to 0.516 ± 0.095 at 20% and 0.469 ± 0.073 at 40%, 13.1 and 13.7 percentage points below DeepReCoop + TW-FedAvg ($p = 0.014$ and $p = 0.023$). Its confidence interval was also about twice as wide, reflecting runs in which the shared policy was badly corrupted. Without poisoning (E2), the two aggregators were equivalent (0.646 and 0.645 at 20%; 0.608 and 0.616 at 40%). TW-FedAvg delivered essentially the same with and without poisoning (0.647 and 0.645 at 20%; 0.606 and 0.616 at 40%). The trust- and staleness-weighted aggregation with the distance filter therefore removed the effect of the poisoning attack considered here.

**Figure 5.** Packet delivery ratio of UAV-borne plain FedAvg and TW-FedAvg with and without model poisoning (mean and 95% confidence interval).

![](../figures/fig7_poisoning.png){width=60%}

Federation, however, did not improve delivery over purely local learning in this scenario. DeepReCoop-Local reached 0.642 at 20% against 0.647 for TW-FedAvg, while spending 36.6 mJ rather than 57.0 mJ per delivered packet. The extra 20 mJ is the cost of uploading and receiving 8-bit models: about 11.8 kbit per node per synchronisation, three times the size of a data packet. The learning curves in Figure 6 show why the benefit is small. Local learners recover from the initial exploration phase within the five training episodes, and federation only slightly accelerates this. Plain FedAvg is the exception: under poisoning, its delivery declines steadily as corrupted models propagate through the swarm.

**Figure 6.** Packet delivery ratio per episode at 20% misbehaving nodes. Episodes 1–5 are training episodes with decaying exploration; episodes 6–7 are evaluation episodes.

![](../figures/fig6_learning_curves.png){width=60%}

## 6.3. Swarm size (E3)

Figure 7 varies the number of UAVs at 20% misbehaving nodes. Delay is dominated by the UAV revisit interval: the mean end-to-end delay of DeepReCoop + TW-FedAvg fell from 463 s with one UAV to 353 s, 309 s and 295 s with two, three and four UAVs, and the other methods followed almost the same curve. Delivery increased modestly with swarm size for all methods, from 0.622 to 0.657 for TW-FedAvg and from 0.592 to 0.623 for greedy forwarding. Greedy forwarding remained the lowest at every swarm size, while the differences among the trust-aware methods stayed within their confidence intervals.

**Figure 7.** Packet delivery ratio versus number of UAVs at 20% misbehaving nodes.

![](../figures/fig8_uavs.png){width=60%}
"""

DISCUSSION = r"""
## 7.1. Interpretation

The proof-of-concept supports three claims and does not support a fourth. It supports the feasibility of the ATE: a network of under 1.5 thousand parameters, trained online on each node, reaches the delivery and energy efficiency of a tuned Beta-reputation rule and avoids false accusations entirely. It supports the need for trust in the learning plane: when misbehaving nodes also poison model updates, naive federated averaging is worse than not federating at all, while reusing data-plane reputation together with a distance filter removes the damage at no extra signalling cost. It confirms that replication-based DTN routing, although the most robust in delivery, costs 1.6 to 4.7 times more energy per delivered packet, which matters for battery-powered ground nodes.

It does not yet show that federation improves the forwarding policy itself. In the simulated scenario, every node gathers enough experience within a few episodes, so sharing models mostly adds energy cost. This is an honest and useful result: it identifies the conditions under which DeepReCoop's federated layer must be evaluated next, namely sparse or newly deployed nodes, changing attacker behaviour and the transfer of policies to new clusters, and it shows that model compression is a prerequisite.

## 7.2. Limitations

The study has several limitations that the reader should weigh:

- **Scale and realism.** The simulator is a discrete-time abstraction with 75 nodes, a distance-based link model, a first-order radio energy model and fixed UAV tours. It does not model MAC contention, UAV energy or trajectory optimisation.
- **Simplified observation.** The watchdog is abstracted as an immediate, noisy observation, and only direct trust is used. Bad-mouthing and Sybil attacks, which require indirect recommendations and identity management, are not evaluated.
- **One attack on the learning plane.** Only scaled sign-flip poisoning was tested. Adaptive attacks designed against distance-based filters (Fang et al., 2020) may be more harmful.
- **Limited hyperparameter search.** Reward weights and learning hyperparameters were set once and not tuned per method. A sensitivity analysis is needed.
- **No hardware validation.** Computation cost on real microcontrollers and real UAV link behaviour have not been measured.

## 7.3. Future work: towards large-scale validation

DeepReCoop is intended as the starting point for a larger experimental programme with five planned steps:

1. Porting the framework to an established network simulator (for example, ns-3 or OMNeT++ with realistic UAV mobility) and scaling to hundreds of nodes and heterogeneous swarms.
2. Adding indirect trust with bad-mouthing filters, adaptive and colluding attackers, and Sybil-resistant identities.
3. Reducing federation cost through sparse or delta updates, lower-bit quantisation and adaptive synchronisation triggered by policy divergence.
4. Jointly optimising UAV trajectories with the trust-aware forwarding policy, so that UAVs also learn where and when cooperation is most needed.
5. Running a hardware-in-the-loop testbed with low-power IoT boards and small UAVs to measure inference cost, energy and link behaviour under real conditions.
"""

CONCLUSIONS = r"""
This paper introduced DeepReCoop, a framework for trust-aware cooperative forwarding in UAV-assisted, intermittently connected IoT networks. It formulates per-packet cooperation as an MDP whose state includes per-neighbour Beta reputation. It couples a lightweight Double DQN with that reputation layer on each ground node, and it lets UAVs act both as data mules and as mobile aggregators that weight local models by trust and staleness and filter outliers. A reproducible proof-of-concept simulation with ten paired seeds showed that the learned policy matches a tuned reputation baseline at a fraction of the energy cost of replication-based routing, that it identifies misbehaving nodes without false positives, and that trust-weighted aggregation completely neutralises a model-poisoning attack that degrades plain federated averaging by about 13 percentage points. The study also shows that model exchange cost currently outweighs the benefit of federation in a small, well-explored network. This defines a clear agenda for the large-scale and hardware validation that will follow.
"""

RECOMMENDATIONS = r"""
For practitioners deploying UAV-assisted IoT in untrusted environments, the results suggest three recommendations. First, federated learning should never use plain averaging when the same nodes can misbehave in the data plane; the reputation the network already collects should weight the aggregation. Second, single-copy trust-aware forwarding should be preferred to replication when ground-node energy is the binding constraint, and replication should be reserved for critical traffic. Third, the size and frequency of model exchanges should be budgeted explicitly, because on small networks they can cost more energy than the data traffic they are meant to optimise.
"""

s = s.replace("{{ABSTRACT}}", ABSTRACT).replace("{{RESULTS}}", RESULTS).replace("{{DISCUSSION}}", DISCUSSION)
s = s.replace("{{CONCLUSIONS}}", CONCLUSIONS).replace("{{RECOMMENDATIONS}}", RECOMMENDATIONS)

# Table 3 from results
import json
S = json.load(open(sys.argv[2]))
LABEL = {"epidemic": "Epidemic", "spray_wait": "Spray-and-Wait", "greedy": "Greedy", "beta_rep": "Beta reputation",
         "dqn_notrust": "DQN without trust", "deeprecoop_local": "DeepReCoop-Local",
         "deeprecoop_fedavg": "DeepReCoop + FedAvg", "deeprecoop_tw": "DeepReCoop + TW-FedAvg"}
t = ["**Table 3.** Evaluation results (mean ± 95% confidence interval, ten seeds; model poisoning enabled). PDR: packet delivery ratio; E: energy per delivered packet; Tx: data transmissions per delivered packet; P/R: precision/recall of misbehaving-node detection.", "",
     "| Misbehaving | Method | PDR | E (mJ) | Delay (s) | Tx | P / R |", "|---|---|---|---|---|---|---|"]
for rho in [0.0, 0.2, 0.4]:
    for x in S:
        if x["rho"] != rho:
            continue
        pr = "n/a" if rho == 0 else f"{x['det_precision']:.2f} / {x['det_recall']:.2f}"
        t.append(f"| {int(rho*100)}% | {LABEL[x['method']]} | {x['pdr']:.3f} ± {x['pdr_ci']:.3f} | {x['energy_per_delivered_mJ']:.1f} ± {x['energy_per_delivered_mJ_ci']:.1f} | {x['delay_s_mean']:.0f} ± {x['delay_s_mean_ci']:.0f} | {x['data_tx_per_delivered']:.2f} | {pr} |")
s = s.replace("{{TABLE3}}", "\n".join(t))
s = s.replace("{{REFERENCES}}", open(sys.argv[3]).read())
open(sys.argv[4], "w").write(s)
