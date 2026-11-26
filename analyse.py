"""Aggregates campaign results into tables (CSV/Markdown) and figures (PNG, 300 dpi).

Evaluation metrics = mean over the evaluation episodes (the last `episodes_eval`
episodes of each run); then mean and 95% CI (t-distribution) over seeds.
"""
import json, sys, os
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
N_EVAL = 2

rows = [json.loads(l) for l in open(SRC)]

LABEL = {
    "epidemic": "Epidemic", "spray_wait": "Spray-and-Wait", "greedy": "Greedy (no trust)",
    "beta_rep": "Beta reputation", "dqn_notrust": "DQN without trust",
    "deeprecoop_local": "DeepReCoop-Local", "deeprecoop_fedavg": "DeepReCoop + FedAvg",
    "deeprecoop_tw": "DeepReCoop + TW-FedAvg",
}
ORDER = list(LABEL)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
CMAP = dict(zip(ORDER, COLORS)); MMAP = dict(zip(ORDER, MARKERS))
METRICS = ["pdr", "energy_per_delivered_mJ", "delay_s_mean", "data_tx_per_delivered",
           "det_precision", "det_recall"]


def evalmean(r, k):
    v = [e[k] for e in r["episodes"][-N_EVAL:]]
    return float(np.nanmean(v))


def ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    if len(x) < 2:
        return m, 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return m, h


def group(exp, key):
    g = defaultdict(list)
    for r in rows:
        if r["exp"] == exp:
            g[key(r)].append(r)
    return g


plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})

# ---------------- E1: vs misbehaving fraction ----------------
g1 = group("E1", lambda r: (r["method"], r["rho"]))
rhos = sorted({k[1] for k in g1})
summary = []
for m in ORDER:
    for rho in rhos:
        rs = g1.get((m, rho), [])
        if not rs:
            continue
        row = {"method": m, "rho": rho, "n": len(rs)}
        for k in METRICS:
            mu, h = ci([evalmean(r, k) for r in rs])
            row[k], row[k + "_ci"] = mu, h
        summary.append(row)
with open(f"{OUT}/E1_summary.json", "w") as f:
    json.dump(summary, f, indent=1)


def line_fig(metric, ylabel, fname, methods, logy=False):
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    for m in methods:
        pts = [(s["rho"], s[metric], s[metric + "_ci"]) for s in summary if s["method"] == m]
        if not pts:
            continue
        x, y, h = map(np.array, zip(*pts))
        off = (methods.index(m) - (len(methods) - 1) / 2) * 0.6
        ax.errorbar(100 * x + off, y, yerr=h, color=CMAP[m], marker=MMAP[m], ms=5, lw=1.6,
                    capsize=2, elinewidth=0.8, label=LABEL[m])
    ax.set_xlabel("Misbehaving ground nodes (%)")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=300)
    plt.close(fig)


MAIN = ["epidemic", "spray_wait", "greedy", "beta_rep", "deeprecoop_local", "deeprecoop_tw"]
line_fig("pdr", "Packet delivery ratio", "fig3_pdr_vs_rho.png", MAIN)
line_fig("energy_per_delivered_mJ", "Energy per delivered packet (mJ)", "fig4_energy_vs_rho.png", MAIN, logy=True)
line_fig("pdr", "Packet delivery ratio", "fig5_ablation_pdr.png",
         ["dqn_notrust", "deeprecoop_local", "deeprecoop_fedavg", "deeprecoop_tw"])

# learning curves (rho = 0.2): PDR per episode
fig, ax = plt.subplots(figsize=(3.5, 3.3))
for m in ["dqn_notrust", "deeprecoop_local", "deeprecoop_fedavg", "deeprecoop_tw", "beta_rep"]:
    rs = g1.get((m, 0.2), [])
    if not rs:
        continue
    A = np.array([[e["pdr"] for e in r["episodes"]] for r in rs])
    mu = A.mean(0); h = stats.t.ppf(0.975, len(A) - 1) * A.std(0, ddof=1) / np.sqrt(len(A)) if len(A) > 1 else 0 * mu
    x = np.arange(1, A.shape[1] + 1)
    LC = ["dqn_notrust", "deeprecoop_local", "deeprecoop_fedavg", "deeprecoop_tw", "beta_rep"]
    off = (LC.index(m) - 2) * 0.06
    ax.errorbar(x + off, mu, yerr=h, color=CMAP[m], marker=MMAP[m], ms=4, lw=1.6,
                capsize=2, elinewidth=0.8, label=LABEL[m])
ax.axvline(5.5, color="#999999", lw=0.8, ls="--")
ax.text(5.6, ax.get_ylim()[1] - 0.02, "evaluation", fontsize=7, color="#666666")
ax.set_xlabel("Episode")
ax.set_ylabel("Packet delivery ratio")
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_learning_curves.png", dpi=300); plt.close(fig)

# ---------------- statistics: DeepReCoop-TW vs each method, rho=0.2 and 0.4 ----------------
stat_rows = []
for rho in [0.2, 0.4]:
    ref = {r["seed"]: r for r in g1.get(("deeprecoop_tw", rho), [])}
    for m in ORDER:
        if m == "deeprecoop_tw":
            continue
        oth = {r["seed"]: r for r in g1.get((m, rho), [])}
        seeds = sorted(set(ref) & set(oth))
        if len(seeds) < 5:
            continue
        for k in ["pdr", "energy_per_delivered_mJ"]:
            a = np.array([evalmean(ref[s], k) for s in seeds])
            b = np.array([evalmean(oth[s], k) for s in seeds])
            d = a - b
            p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
            stat_rows.append({"rho": rho, "vs": m, "metric": k, "n": len(seeds),
                              "mean_diff": float(d.mean()), "p": float(p)})
# Holm correction within each (rho, metric)
for rho in [0.2, 0.4]:
    for k in ["pdr", "energy_per_delivered_mJ"]:
        sub = [s for s in stat_rows if s["rho"] == rho and s["metric"] == k]
        sub.sort(key=lambda s: s["p"])
        mmax = 0
        for i, s in enumerate(sub):
            mmax = max(mmax, min(1.0, (len(sub) - i) * s["p"]))
            s["p_holm"] = mmax
with open(f"{OUT}/stats_wilcoxon_holm.json", "w") as f:
    json.dump(stat_rows, f, indent=1)

# ---------------- E2: poisoning on/off ----------------
e2 = []
for exp, poison in [("E1", True), ("E2", False)]:
    for m in ["deeprecoop_fedavg", "deeprecoop_tw"]:
        for rho in [0.2, 0.4]:
            rs = [r for r in rows if r["exp"] == exp and r["method"] == m and r["rho"] == rho]
            if not rs:
                continue
            mu, h = ci([evalmean(r, "pdr") for r in rs])
            mu2, h2 = ci([evalmean(r, "energy_per_delivered_mJ") for r in rs])
            e2.append({"method": m, "rho": rho, "poison": poison, "n": len(rs),
                       "pdr": mu, "pdr_ci": h, "energy": mu2, "energy_ci": h2})
with open(f"{OUT}/E2_poisoning.json", "w") as f:
    json.dump(e2, f, indent=1)
if e2:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    labels, xs = [], 0
    for rho in [0.2, 0.4]:
        for poison in [False, True]:
            for j, m in enumerate(["deeprecoop_fedavg", "deeprecoop_tw"]):
                s = [e for e in e2 if e["method"] == m and e["rho"] == rho and e["poison"] == poison]
                if not s:
                    continue
                s = s[0]
                ax.bar(xs + 0.38 * j, s["pdr"], width=0.36, color=CMAP[m],
                       yerr=s["pdr_ci"], capsize=2, error_kw={"lw": 0.8},
                       label=LABEL[m] if (rho == 0.2 and not poison) else None)
            labels.append((xs + 0.19, f"{int(rho*100)}%\n{'poison' if poison else 'no poison'}"))
            xs += 1
    ax.set_xticks([l[0] for l in labels]); ax.set_xticklabels([l[1] for l in labels], fontsize=7)
    ax.set_ylabel("Packet delivery ratio"); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig7_poisoning.png", dpi=300); plt.close(fig)

# ---------------- E3: number of UAVs ----------------
e3 = []
for r in rows:
    if r["exp"] == "E3" or (r["exp"] == "E1" and r["rho"] == 0.2 and
                            r["method"] in ("greedy", "beta_rep", "deeprecoop_local", "deeprecoop_tw")):
        e3.append(r)
g3 = defaultdict(list)
for r in e3:
    g3[(r["method"], r["uavs"])].append(r)
e3s = []
for (m, u), rs in sorted(g3.items()):
    mu, h = ci([evalmean(r, "pdr") for r in rs])
    d, dh = ci([evalmean(r, "delay_s_mean") for r in rs])
    e3s.append({"method": m, "uavs": u, "n": len(rs), "pdr": mu, "pdr_ci": h, "delay": d, "delay_ci": dh})
with open(f"{OUT}/E3_uavs.json", "w") as f:
    json.dump(e3s, f, indent=1)
if e3s:
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for m in ["greedy", "beta_rep", "deeprecoop_local", "deeprecoop_tw"]:
        pts = sorted((s["uavs"], s["pdr"], s["pdr_ci"]) for s in e3s if s["method"] == m)
        if not pts:
            continue
        x, y, h = map(np.array, zip(*pts))
        E3M = ["greedy", "beta_rep", "deeprecoop_local", "deeprecoop_tw"]
        off = (E3M.index(m) - 1.5) * 0.06
        ax.errorbar(x + off, y, yerr=h, color=CMAP[m], marker=MMAP[m], ms=5, lw=1.6,
                    capsize=2, elinewidth=0.8, label=LABEL[m])
    ax.set_xlabel("Number of UAVs"); ax.set_ylabel("Packet delivery ratio")
    ax.set_xticks([1, 2, 3, 4]); ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig8_uavs.png", dpi=300); plt.close(fig)

# ---------------- Markdown table (rho = 0.2 and 0.4) ----------------
with open(f"{OUT}/table_main.md", "w") as f:
    for rho in [0.0, 0.2, 0.4]:
        f.write(f"\n### {int(rho*100)}% misbehaving nodes\n\n")
        f.write("| Method | n | PDR | Energy/delivered (mJ) | Delay (s) | Tx/delivered | Det. precision | Det. recall |\n|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            if s["rho"] != rho:
                continue
            f.write(f"| {LABEL[s['method']]} | {s['n']} | {s['pdr']:.3f} ± {s['pdr_ci']:.3f} | "
                    f"{s['energy_per_delivered_mJ']:.1f} ± {s['energy_per_delivered_mJ_ci']:.1f} | "
                    f"{s['delay_s_mean']:.0f} ± {s['delay_s_mean_ci']:.0f} | "
                    f"{s['data_tx_per_delivered']:.2f} ± {s['data_tx_per_delivered_ci']:.2f} | "
                    f"{s['det_precision']:.2f} | {s['det_recall']:.2f} |\n")
print("rows:", len(rows), "summary entries:", len(summary))
