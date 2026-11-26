"""Figure 1 (simulated scenario/architecture) and Figure 2 (ATE pipeline)."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deeprecoop_sim import Config, Sim

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8})

# ---------------- Figure 1 ----------------
sim = Sim(Config(rho=0.2), "greedy", 1)
fig, ax = plt.subplots(figsize=(5.2, 5.0))
tour = np.array([p for p, _, _ in sim.tour])
ax.plot(tour[:, 0], tour[:, 1], color="#999999", lw=1, ls="--", zorder=1, label="UAV tour")
for k, c in enumerate(sim.cc):
    ax.add_patch(Circle(c, sim.cfg.cluster_radius, fill=False, ec="#cccccc", lw=0.8))
    ax.add_patch(Circle(c, sim.cfg.uav_range, color="#257de0", alpha=0.08, lw=0))
    ax.text(c[0], c[1] + sim.cfg.cluster_radius + 40, f"Cluster {k+1}", ha="center", color="#666666")
for i in range(sim.N):
    for j in sim.cands[i]:
        ax.plot(*zip(sim.pos[i], sim.pos[j]), color="#dddddd", lw=0.5, zorder=0)
h = ~sim.bad
ax.scatter(sim.pos[h, 0], sim.pos[h, 1], s=14, color="#257de0", ec="white", lw=0.4, zorder=3, label="Honest IoT node")
ax.scatter(sim.pos[~h, 0], sim.pos[~h, 1], s=22, marker="X", color="#ec4647", ec="white", lw=0.4, zorder=3,
           label="Misbehaving IoT node")
for u in range(sim.cfg.n_uavs):
    p, _, _ = sim.uav_state(u, 0)
    ax.scatter(*p, s=90, marker="^", color="#f2a600", ec="#191919", lw=0.6, zorder=4,
               label="UAV (data mule + FL aggregator)" if u == 0 else None)
ax.scatter(*sim.gcs, s=110, marker="s", color="#008a17", ec="#191919", lw=0.6, zorder=4, label="Ground control station")
ax.set_xlim(-50, sim.cfg.area + 50); ax.set_ylim(-50, sim.cfg.area + 50)
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_scenario.png", dpi=300)
plt.close(fig)

# ---------------- Figure 2 ----------------
fig, ax = plt.subplots(figsize=(6.8, 3.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.15); ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=color, ec="#666666", lw=0.8, alpha=0.95))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8, weight="bold", color="#191919")
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=6.6, color="#191919", linespacing=1.3)


def arrow(p, q, text=None, off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#444444"))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", fontsize=6.3, color="#444444")


box(0.1, 2.4, 2.1, 1.9, "Context", "energy $\\hat E_i$, RSSI $q_{ij}$\ndensity, buffer,\ntime since UAV,\nprogress to core", "#e3eefb")
box(0.1, 0.2, 2.1, 1.9, "Trust layer", "Beta reputation\n$T_{ij}=(\\alpha+1)/(\\alpha+\\beta+2)$\nforgetting $\\lambda$\nwatchdog evidence", "#fde7da")
box(3.0, 1.2, 2.3, 2.3, "Adaptive Trust\nEngine (DQN)", "\n9-32-32-3 MLP\nDouble DQN, replay,\ntarget network\n$\\{$relay to $j$, hold, drop$\\}$", "#d9f4ec")
box(6.1, 2.4, 1.8, 1.9, "Action", "relay / hold / drop\nenergy spent,\nnext hop observed", "#fdf0cf")
box(6.1, 0.2, 1.8, 1.9, "Reward", "$r=w_p\\,$progress\n$-w_m\\,$[misbehaviour]\n$-w_e\\,E_{tx}$\n$-w_h$, $-w_d$", "#fbe3ee")
box(8.3, 1.2, 1.6, 2.3, "UAV-borne\nTW-FedAvg", "\ntrust x staleness\nweights, robust\ndistance filter,\nGCS merge", "#e7e1fb")
arrow((2.2, 3.35), (3.0, 2.8), "state $s_t$")
arrow((2.2, 1.15), (3.0, 1.9), "$T_{ij}$", off=(0, -0.3))
arrow((5.3, 2.8), (6.1, 3.35), "$a_t$")
arrow((7.0, 2.4), (7.0, 2.1), None)
arrow((6.1, 1.15), (5.3, 1.7), "$r_t$, $s_{t+1}$", off=(0, -0.32))
arrow((6.1, 0.6), (2.2, 0.6), "observed forwarding outcome updates $\\alpha,\\beta$", off=(0, 0.08))


def path(pts, text, tpos):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color="#444444", lw=0.9)
    ax.plot(xs[-2:], ys[-2:], color="#444444", lw=0.9, alpha=0)
    arrow(pts[-2], pts[-1], None)
    ax.text(*tpos, text, fontsize=6.3, color="#444444", ha="center")


path([(4.6, 3.5), (4.6, 4.5), (8.8, 4.5), (8.8, 3.5)], "local $\\theta_i$ uploaded on UAV contact", (6.7, 4.56))
path([(9.4, 3.5), (9.4, 4.85), (3.8, 4.85), (3.8, 3.5)], "aggregated global $\\theta$ returned", (6.7, 4.9))
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_ate_pipeline.png", dpi=300)
plt.close(fig)
print("ok")
