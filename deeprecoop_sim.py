"""
DeepReCoop proof-of-concept simulator.

UAV-assisted, intermittently connected IoT: ground nodes in isolated clusters,
a small UAV swarm acting as data mules and as mobile federated aggregators,
and a ground control station (GCS) that is reachable only through UAVs.

Pure NumPy (no deep-learning framework) so that it runs anywhere and the
per-node network stays small (9-32-32-3 MLP, ~1.5k parameters).

Usage:
    python deeprecoop_sim.py --method deeprecoop_tw --rho 0.2 --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    area: float = 2000.0
    n_clusters: int = 5
    nodes_per_cluster: int = 15
    cluster_radius: float = 350.0
    ground_range: float = 130.0
    uav_range: float = 150.0
    n_uavs: int = 3
    uav_speed: float = 15.0          # m/s
    hover_steps: int = 6             # steps hovering over each cluster / GCS
    dt: float = 5.0                  # seconds per step
    steps: int = 1200                # steps per episode (100 min)
    gen_prob: float = 0.01           # packet generation prob. per node per step
    ttl_steps: int = 300             # TTL in ground buffers
    buffer_size: int = 30
    tx_per_step: int = 2             # transmissions a node can make per step
    packet_bits: int = 4000
    e_elec: float = 50e-9            # J/bit
    e_amp: float = 100e-12           # J/bit/m^2
    e_idle: float = 1e-4             # J per step
    battery: float = 2.0             # J (small on purpose so energy matters)
    # misbehaviour
    rho: float = 0.2                 # fraction of misbehaving ground nodes
    grayhole_p: float = 0.5
    onoff_period: int = 100
    poison: bool = True              # misbehaving nodes poison FL updates
    poison_scale: float = 10.0
    watchdog_tp: float = 0.9         # prob. a real drop is detected
    watchdog_fp: float = 0.05        # prob. an honest forward is seen as drop
    # learning
    episodes_train: int = 5
    episodes_eval: int = 2
    gamma: float = 0.7
    lr: float = 1e-3
    batch: int = 32
    replay: int = 2000
    train_every: int = 2
    target_sync: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_eval: float = 0.05
    hidden: int = 32
    # federated aggregation
    fl_eta: float = 0.5
    staleness_kappa: float = 0.5
    robust_k: float = 3.0
    fl_min_gap: int = 200            # min. steps between syncs of the same cluster
    model_bits: int = 8              # 8-bit quantised model upload
    # spray and wait
    sw_copies: int = 8
    # misc
    beta_threshold: float = 0.5
    forget: float = 0.98
    # reward weights (Section 4 of the manuscript)
    w_prog: float = 1.0
    w_energy: float = 0.02           # per mJ spent on the transmission
    w_mal: float = 1.0
    w_drop_own: float = 1.0
    w_drop_relay: float = 0.5
    w_hold: float = 0.05
    w_linkfail: float = 0.05


METHODS = [
    "epidemic",
    "spray_wait",
    "greedy",
    "beta_rep",
    "dqn_notrust",
    "deeprecoop_local",
    "deeprecoop_fedavg",
    "deeprecoop_tw",
]

STATE_DIM = 9
N_ACT = 3  # 0 relay, 1 hold, 2 drop
RELAY, HOLD, DROP = 0, 1, 2

# ---------------------------------------------------------------------------
# Batched per-node MLP with Adam (one network per node, stacked along axis 0)
# ---------------------------------------------------------------------------


class BatchedMLP:
    def __init__(self, n: int, din: int, h: int, dout: int, rng: np.random.Generator):
        def init(i, o):
            lim = math.sqrt(6.0 / (i + o))
            w = rng.uniform(-lim, lim, size=(i, o))
            return np.repeat(w[None], n, axis=0)  # identical initialisation

        self.p = {
            "W1": init(din, h), "b1": np.zeros((n, h)),
            "W2": init(h, h), "b2": np.zeros((n, h)),
            "W3": init(h, dout), "b3": np.zeros((n, dout)),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = np.zeros(n)

    def n_params(self) -> int:
        return int(sum(v[0].size for v in self.p.values()))

    def forward_idx(self, idx: np.ndarray, x: np.ndarray, p=None) -> np.ndarray:
        """x: (M, din); idx: (M,) node index of each row."""
        p = p or self.p
        h1 = np.maximum(0, np.einsum("mi,mio->mo", x, p["W1"][idx]) + p["b1"][idx])
        h2 = np.maximum(0, np.einsum("mi,mio->mo", h1, p["W2"][idx]) + p["b2"][idx])
        return np.einsum("mi,mio->mo", h2, p["W3"][idx]) + p["b3"][idx]

    def forward_batch(self, x: np.ndarray, p=None):
        """x: (N, B, din) -> per-node batch."""
        p = p or self.p
        z1 = x @ p["W1"] + p["b1"][:, None]
        h1 = np.maximum(0, z1)
        z2 = h1 @ p["W2"] + p["b2"][:, None]
        h2 = np.maximum(0, z2)
        q = h2 @ p["W3"] + p["b3"][:, None]
        return q, (x, z1, h1, z2, h2)

    def train_step(self, nodes, x, a, y, lr):
        """Huber loss on Q(x,a) towards y, Adam update only for rows in `nodes`."""
        sub = {k: v[nodes] for k, v in self.p.items()}
        q, (x0, z1, h1, z2, h2) = self.forward_batch(x, sub)
        B = x.shape[1]
        qa = np.take_along_axis(q, a[..., None], axis=2)[..., 0]
        diff = qa - y
        g = np.clip(diff, -1.0, 1.0) / B
        dq = np.zeros_like(q)
        np.put_along_axis(dq, a[..., None], g[..., None], axis=2)
        grads = {}
        grads["W3"] = h2.transpose(0, 2, 1) @ dq
        grads["b3"] = dq.sum(1)
        dh2 = (dq @ sub["W3"].transpose(0, 2, 1)) * (z2 > 0)
        grads["W2"] = h1.transpose(0, 2, 1) @ dh2
        grads["b2"] = dh2.sum(1)
        dh1 = (dh2 @ sub["W2"].transpose(0, 2, 1)) * (z1 > 0)
        grads["W1"] = x0.transpose(0, 2, 1) @ dh1
        grads["b1"] = dh1.sum(1)
        self.t[nodes] += 1
        t = self.t[nodes]
        b1c = 1 - 0.9 ** t
        b2c = 1 - 0.999 ** t
        for k, gk in grads.items():
            self.m[k][nodes] = 0.9 * self.m[k][nodes] + 0.1 * gk
            self.v[k][nodes] = 0.999 * self.v[k][nodes] + 0.001 * gk ** 2
            shape = (-1,) + (1,) * (gk.ndim - 1)
            mh = self.m[k][nodes] / b1c.reshape(shape)
            vh = self.v[k][nodes] / b2c.reshape(shape)
            self.p[k][nodes] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return float(np.mean(diff ** 2))

    # flat parameter helpers for federated aggregation
    def get_flat(self, i: int) -> np.ndarray:
        return np.concatenate([self.p[k][i].ravel() for k in sorted(self.p)])

    def set_flat(self, i: int, flat: np.ndarray):
        o = 0
        for k in sorted(self.p):
            s = self.p[k][i].size
            self.p[k][i] = flat[o:o + s].reshape(self.p[k][i].shape)
            o += s


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


@dataclass
class Packet:
    pid: int
    src: int
    t_gen: int
    copies: int = 1          # spray-and-wait copy budget held by this replica


class Sim:
    def __init__(self, cfg: Config, method: str, seed: int):
        assert method in METHODS
        self.cfg, self.method, self.seed = cfg, method, seed
        self.rng = np.random.default_rng(seed)
        self._build_topology()
        self._build_uav_paths()
        N = self.N
        # misbehaviour assignment (fixed per seed, independent of method)
        mrng = np.random.default_rng(seed + 10_000)
        n_bad = int(round(cfg.rho * N))
        bad = mrng.choice(N, size=n_bad, replace=False) if n_bad else np.array([], int)
        self.bad = np.zeros(N, bool)
        self.bad[bad] = True
        self.attack = np.array(["none"] * N, dtype=object)
        kinds = ["blackhole", "grayhole", "onoff"]
        for k, i in enumerate(bad):
            self.attack[i] = kinds[k % 3]
        # reputation (Beta) state, kept across episodes
        self.alpha = np.zeros((N, N))
        self.beta = np.zeros((N, N))
        self.hist = np.full((N, N), 0.5)   # EWMA of observed forwarding success
        self.learning = method.startswith("dqn") or method.startswith("deeprecoop")
        if self.learning:
            self.net = BatchedMLP(N, STATE_DIM, cfg.hidden, N_ACT, self.rng)
            self.tgt = {k: v.copy() for k, v in self.net.p.items()}
            self.rb_s = np.zeros((N, cfg.replay, STATE_DIM))
            self.rb_a = np.zeros((N, cfg.replay), int)
            self.rb_r = np.zeros((N, cfg.replay))
            self.rb_s2 = np.zeros((N, cfg.replay, STATE_DIM))
            self.rb_d = np.zeros((N, cfg.replay))
            self.rb_n = np.zeros(N, int)
            self.rb_ptr = np.zeros(N, int)
            self.updates = 0
            self.pending = [None] * N  # (s, a, r) waiting for s'
            flat0 = self.net.get_flat(0)
            self.uav_model = [flat0.copy() for _ in range(cfg.n_uavs)]
            self.uav_ver = np.zeros(cfg.n_uavs)
            self.gcs_model = flat0.copy()
            self.node_ver = np.zeros(N)
            self.n_local = np.zeros(N)
        self.global_step = 0
        self.episode_idx = 0
        self.total_episodes = cfg.episodes_train + cfg.episodes_eval

    # ---------------- topology ----------------
    def _build_topology(self):
        c = self.cfg
        rng = self.rng
        # cluster centres on a ring around the area centre; GCS in a corner
        ang = np.linspace(0, 2 * np.pi, c.n_clusters, endpoint=False) + rng.uniform(0, 0.3)
        R = c.area * 0.33
        centre = np.array([c.area / 2, c.area / 2])
        self.cc = centre + R * np.stack([np.cos(ang), np.sin(ang)], 1)
        self.gcs = np.array([100.0, 100.0])
        pos, cl = [], []
        for k in range(c.n_clusters):
            for _ in range(200):  # resample until every node can reach the core
                r = c.cluster_radius * np.sqrt(rng.uniform(0, 1, c.nodes_per_cluster))
                th = rng.uniform(0, 2 * np.pi, c.nodes_per_cluster)
                p = self.cc[k] + np.stack([r * np.cos(th), r * np.sin(th)], 1)
                if self._reaches_core(p, self.cc[k]):
                    break
            pos.append(p)
            cl += [k] * c.nodes_per_cluster
        self.pos = np.concatenate(pos)
        self.cluster = np.array(cl)
        self.N = len(self.pos)
        d = np.linalg.norm(self.pos[:, None] - self.pos[None], axis=2)
        self.dist = d
        self.adj = (d < c.ground_range) & (d > 0)
        self.dcore = np.linalg.norm(self.pos - self.cc[self.cluster], axis=1)
        # candidate next hops: neighbours strictly closer to the cluster core
        self.cands = [np.where(self.adj[i] & (self.dcore < self.dcore[i] - 1.0))[0]
                      for i in range(self.N)]
        self.density = self.adj.sum(1) / max(1, self.adj.sum(1).max())

    def _reaches_core(self, p, core):
        c = self.cfg
        d = np.linalg.norm(p[:, None] - p[None], axis=2)
        adj = (d < c.ground_range)
        reach = np.linalg.norm(p - core, axis=1) < c.uav_range
        if not reach.any():
            return False
        for _ in range(len(p)):
            new = reach | (adj[reach].any(0))
            if (new == reach).all():
                break
            reach = new
        return bool(reach.all())

    def _build_uav_paths(self):
        """Each UAV runs the same closed tour GCS -> clusters -> GCS, phase-shifted."""
        c = self.cfg
        order = np.argsort(np.arctan2(self.cc[:, 1] - c.area / 2, self.cc[:, 0] - c.area / 2))
        wps = [("gcs", -1, self.gcs)] + [("cl", int(k), self.cc[k]) for k in order]
        timeline = []  # list of (pos, kind, cluster)
        for idx in range(len(wps)):
            kind, k, p = wps[idx]
            for _ in range(c.hover_steps):
                timeline.append((p, kind, k))
            p2 = wps[(idx + 1) % len(wps)][2]
            n_move = max(1, int(np.linalg.norm(p2 - p) / (c.uav_speed * c.dt)))
            for s in range(1, n_move):
                timeline.append((p + (p2 - p) * s / n_move, "move", -1))
        self.tour = timeline
        self.tour_len = len(timeline)
        self.uav_phase = [int(u * self.tour_len / c.n_uavs) for u in range(c.n_uavs)]

    def uav_state(self, u, t):
        return self.tour[(t + self.uav_phase[u]) % self.tour_len]

    # ---------------- trust ----------------
    def trust(self, i, j):
        return (self.alpha[i, j] + 1) / (self.alpha[i, j] + self.beta[i, j] + 2)

    def observe(self, i, j, dropped: bool):
        c = self.cfg
        seen_drop = (self.rng.random() < c.watchdog_tp) if dropped else (self.rng.random() < c.watchdog_fp)
        self.alpha[i] *= c.forget
        self.beta[i] *= c.forget
        if seen_drop:
            self.beta[i, j] += 1
        else:
            self.alpha[i, j] += 1
        self.hist[i, j] = 0.8 * self.hist[i, j] + 0.2 * (0.0 if seen_drop else 1.0)
        return seen_drop

    def is_dropping(self, j, t):
        a = self.attack[j]
        if a == "blackhole":
            return True
        if a == "grayhole":
            return self.rng.random() < self.cfg.grayhole_p
        if a == "onoff":
            return (t // self.cfg.onoff_period) % 2 == 0
        return False

    # ---------------- energy ----------------
    def e_tx(self, d, bits=None):
        bits = bits or self.cfg.packet_bits
        return self.cfg.e_elec * bits + self.cfg.e_amp * bits * d * d

    def e_rx(self, bits=None):
        bits = bits or self.cfg.packet_bits
        return self.cfg.e_elec * bits

    # ---------------- learning helpers ----------------
    def state(self, i, j, pkt, t):
        c = self.cfg
        notrust = self.method == "dqn_notrust"
        T = 0.5 if notrust else self.trust(i, j)
        h = 0.5 if notrust else self.hist[i, j]
        q = 1.0 - self.dist[i, j] / c.ground_range
        prog = (self.dcore[i] - self.dcore[j]) / c.ground_range
        return np.array([
            T,
            max(0.0, self.energy[i] / c.battery),
            q,
            self.density[i],
            h,
            len(self.buf[i]) / c.buffer_size,
            min(1.0, (t - self.last_uav[i]) / 200.0),
            prog,
            1.0 if pkt.src == i else 0.0,
        ])

    def epsilon(self):
        c = self.cfg
        if self.episode_idx >= c.episodes_train:
            return c.eps_eval
        frac = (self.episode_idx * c.steps + self.t) / (c.episodes_train * c.steps)
        return c.eps_start + (c.eps_end - c.eps_start) * min(1.0, frac)

    def push(self, i, s, a, r, s2, done):
        c = self.cfg
        k = self.rb_ptr[i]
        self.rb_s[i, k], self.rb_a[i, k], self.rb_r[i, k] = s, a, r
        self.rb_s2[i, k], self.rb_d[i, k] = s2, float(done)
        self.rb_ptr[i] = (k + 1) % c.replay
        self.rb_n[i] = min(c.replay, self.rb_n[i] + 1)
        self.n_local[i] += 1

    def close_pending(self, i, s_next):
        if self.pending[i] is not None:
            s, a, r = self.pending[i]
            self.push(i, s, a, r, s_next if s_next is not None else np.zeros(STATE_DIM), s_next is None)
            self.pending[i] = None

    def train(self):
        c = self.cfg
        nodes = np.where(self.rb_n >= 2 * c.batch)[0]
        if len(nodes) == 0:
            return
        idx = (self.rng.random((len(nodes), c.batch)) * self.rb_n[nodes][:, None]).astype(int)
        s = self.rb_s[nodes[:, None], idx]
        a = self.rb_a[nodes[:, None], idx]
        r = self.rb_r[nodes[:, None], idx]
        s2 = self.rb_s2[nodes[:, None], idx]
        d = self.rb_d[nodes[:, None], idx]
        sub_online = {k: v[nodes] for k, v in self.net.p.items()}
        sub_tgt = {k: v[nodes] for k, v in self.tgt.items()}
        q_on, _ = self.net.forward_batch(s2, sub_online)
        q_tg, _ = self.net.forward_batch(s2, sub_tgt)
        a_star = q_on.argmax(2)
        q_next = np.take_along_axis(q_tg, a_star[..., None], 2)[..., 0]
        y = r + c.gamma * (1 - d) * q_next
        self.net.train_step(nodes, s, a, y, c.lr)
        self.updates += 1
        if self.updates % c.target_sync == 0:
            for k in self.tgt:
                self.tgt[k] = self.net.p[k].copy()

    # ---------------- federated aggregation (UAV-borne) ----------------
    def fl_visit(self, u, k):
        """UAV u hovers over cluster k: collect, aggregate, redistribute."""
        c = self.cfg
        members = np.where(self.cluster == k)[0]
        members = members[self.energy[members] > 0]
        if len(members) == 0:
            return
        if self.t - self.last_sync[k] < c.fl_min_gap:
            return
        self.last_sync[k] = self.t
        theta_u = self.uav_model[u]
        thetas, weights = [], []
        bits = self.net.n_params() * c.model_bits
        for i in members:
            th = self.net.get_flat(i)
            if self.bad[i] and c.poison:
                th = theta_u - c.poison_scale * (th - theta_u) + self.rng.normal(0, 0.1, th.shape)
            thetas.append(th)
            # upload: one transmission at ground range (multi-hop approximated);
            # download: UAV broadcast, receive cost only
            self.spend(i, self.e_tx(c.ground_range, bits) + self.e_rx(bits))
            self.ctrl_tx += 1
            self.ctrl_bits += 2 * bits
            if self.method == "deeprecoop_tw":
                tr = [self.trust(m, i) for m in members if m != i and (self.alpha[m, i] + self.beta[m, i]) > 0]
                tbar = float(np.mean(tr)) if tr else 0.5
                stale = (1 + max(0.0, self.uav_ver[u] - self.node_ver[i])) ** (-c.staleness_kappa)
                weights.append(max(1.0, self.n_local[i]) * tbar * stale)
            else:
                weights.append(1.0)
        thetas = np.array(thetas)
        weights = np.array(weights)
        if self.method == "deeprecoop_tw":
            dist = np.linalg.norm(thetas - theta_u, axis=1)
            med = np.median(dist) + 1e-9
            keep = dist <= c.robust_k * med
            weights = weights * keep
        if weights.sum() <= 0:
            return
        agg = (weights[:, None] * thetas).sum(0) / weights.sum()
        eta = c.fl_eta if self.method == "deeprecoop_tw" else 1.0
        new = (1 - eta) * theta_u + eta * agg
        self.uav_model[u] = new
        self.uav_ver[u] += 1
        for i in members:
            self.net.set_flat(i, new)
            self.node_ver[i] = self.uav_ver[u]
        self.n_local[members] = 0
        for key in self.tgt:
            self.tgt[key][members] = self.net.p[key][members]

    def fl_gcs(self, u):
        self.gcs_model = 0.5 * (self.gcs_model + self.uav_model[u])
        self.uav_model[u] = self.gcs_model.copy()

    # ---------------- episode ----------------
    def spend(self, i, e):
        self.energy[i] -= e
        self.e_used += e

    def run_episode(self):
        c = self.cfg
        N = self.N
        self.buf = [[] for _ in range(N)]
        self.energy = np.full(N, c.battery)
        self.last_uav = np.zeros(N)
        self.e_used = 0.0
        self.data_tx = 0
        self.ctrl_tx = 0
        self.ctrl_bits = 0
        self.last_sync = np.full(c.n_clusters, -10**9)
        self.gen = {}
        self.delivered = {}
        self.on_uav = [dict() for _ in range(c.n_uavs)]
        self.drops_mal = 0
        self.ep_reward = 0.0
        self.n_dec = 0
        pid = 0
        prev_kind = [None] * c.n_uavs
        epidemic_like = self.method in ("epidemic", "spray_wait")
        for t in range(c.steps):
            self.t = t
            gt = self.global_step
            alive = self.energy > 0
            # 1) traffic generation
            gen_mask = (self.rng.random(N) < c.gen_prob) & alive
            for i in np.where(gen_mask)[0]:
                p = Packet(pid, int(i), t, copies=c.sw_copies if self.method == "spray_wait" else 1)
                self.gen[pid] = (int(i), t, bool(self.bad[i]))
                pid += 1
                if len(self.buf[i]) >= c.buffer_size:
                    self.buf[i].pop(0)
                self.buf[i].append(p)
            # 2) TTL expiry
            for i in range(N):
                if self.buf[i]:
                    self.buf[i] = [p for p in self.buf[i] if t - p.t_gen < c.ttl_steps]
            # 3) UAVs: upload from nodes in range, FL, delivery at GCS
            for u in range(c.n_uavs):
                upos, kind, k = self.uav_state(u, gt)
                if kind == "gcs":
                    for p_id, tg in list(self.on_uav[u].items()):
                        if p_id not in self.delivered:
                            self.delivered[p_id] = t - tg[1]
                    self.on_uav[u].clear()
                    if self.method in ("deeprecoop_fedavg", "deeprecoop_tw") and prev_kind[u] != "gcs":
                        self.fl_gcs(u)
                if kind == "cl" and prev_kind[u] != "cl":
                    if self.method in ("deeprecoop_fedavg", "deeprecoop_tw"):
                        self.fl_visit(u, k)
                prev_kind[u] = kind
                dn = np.linalg.norm(self.pos - upos, axis=1)
                inr = np.where((dn < c.uav_range) & alive)[0]
                self.last_uav[inr] = t
                for i in inr:
                    for p in self.buf[i]:
                        if p.pid not in self.delivered and p.pid not in self.on_uav[u]:
                            self.on_uav[u][p.pid] = (p.src, p.t_gen - 0)
                            self.spend(i, self.e_tx(dn[i]))
                            self.data_tx += 1
                    self.buf[i] = []
            # 4) ground forwarding decisions
            if epidemic_like:
                self._step_replication(t, alive)
            else:
                self._step_decisions(t, alive)
            # 5) idle energy + training
            self.energy[alive] -= c.e_idle
            self.e_used += c.e_idle * alive.sum()
            if self.learning and t % c.train_every == 0:
                self.train()
            self.global_step += 1
        if self.learning:
            for i in range(N):
                self.close_pending(i, None)
        self.episode_idx += 1
        return self._metrics()

    def _step_replication(self, t, alive):
        c = self.cfg
        order = self.rng.permutation(self.N)
        for i in order:
            if not alive[i] or not self.buf[i]:
                continue
            sent = 0
            nbrs = np.where(self.adj[i] & alive)[0]
            for p in list(self.buf[i]):
                if sent >= c.tx_per_step:
                    break
                if self.method == "spray_wait" and p.copies <= 1:
                    continue
                for j in nbrs:
                    if sent >= c.tx_per_step:
                        break
                    if any(q.pid == p.pid for q in self.buf[j]) or p.pid in self.delivered:
                        continue
                    self.spend(i, self.e_tx(self.dist[i, j]))
                    self.spend(j, self.e_rx())
                    self.data_tx += 1
                    sent += 1
                    if self.rng.random() > self._link_ok(i, j):
                        continue
                    if self.bad[j] and self.is_dropping(j, t):
                        self.drops_mal += 1
                        continue
                    if self.method == "spray_wait":
                        half = p.copies // 2
                        newp = Packet(p.pid, p.src, p.t_gen, copies=half)
                        p.copies -= half
                    else:
                        newp = Packet(p.pid, p.src, p.t_gen)
                    if len(self.buf[j]) >= c.buffer_size:
                        self.buf[j].pop(0)
                    self.buf[j].append(newp)
                    if self.method == "spray_wait" and p.copies <= 1:
                        break

    def _link_ok(self, i, j):
        x = self.dist[i, j] / self.cfg.ground_range
        return 1.0 - 0.4 * x * x

    def _step_decisions(self, t, alive):
        c = self.cfg
        order = self.rng.permutation(self.N)
        eps = self.epsilon() if self.learning else 0.0
        for i in order:
            if not alive[i] or not self.buf[i]:
                continue
            for _ in range(min(c.tx_per_step, len(self.buf[i]))):
                if not self.buf[i]:
                    break
                p = self.buf[i][0]
                cands = [j for j in self.cands[i] if alive[j]]
                if not cands:
                    break  # wait for a UAV / neighbour
                if self.method == "greedy":
                    j = max(cands, key=lambda j: self.dcore[i] - self.dcore[j])
                    a = RELAY
                elif self.method == "beta_rep":
                    ok = [j for j in cands if self.trust(i, j) >= c.beta_threshold]
                    if not ok:
                        break
                    j = max(ok, key=lambda j: self.dcore[i] - self.dcore[j])
                    a = RELAY
                else:
                    S = np.array([self.state(i, j, p, t) for j in cands])
                    q = self.net.forward_idx(np.full(len(cands), i), S)
                    if self.rng.random() < eps:
                        ci = int(self.rng.integers(len(cands)))
                        # safe exploration: never drop a packet at random
                        a = RELAY if self.rng.random() < 0.7 else HOLD
                    else:
                        ci = int(q[:, RELAY].argmax())
                        a = int(q[ci].argmax())
                    j = cands[ci]
                    s = S[ci]
                    self.close_pending(i, s)
                r = 0.0
                if a == HOLD:
                    r = -c.w_hold
                    if self.learning:
                        self.pending[i] = (s, a, r)
                        self.ep_reward += r
                        self.n_dec += 1
                    break
                if a == DROP:
                    self.buf[i].pop(0)
                    r = -c.w_drop_own if p.src == i else -c.w_drop_relay
                    if self.learning:
                        self.pending[i] = (s, a, r)
                        self.ep_reward += r
                        self.n_dec += 1
                    continue
                # RELAY
                e = self.e_tx(self.dist[i, j])
                self.spend(i, e)
                self.spend(j, self.e_rx())
                self.data_tx += 1
                if self.rng.random() > self._link_ok(i, j):
                    r = -c.w_linkfail - c.w_energy * e / 1e-3   # retry later; no blame on j
                else:
                    self.buf[i].pop(0)
                    dropped = bool(self.bad[j] and self.is_dropping(j, t))
                    seen = self.observe(i, j, dropped)
                    if dropped:
                        self.drops_mal += 1
                    else:
                        if len(self.buf[j]) >= c.buffer_size:
                            self.buf[j].pop(0)
                        self.buf[j].append(p)
                    prog = (self.dcore[i] - self.dcore[j]) / c.ground_range
                    r = c.w_prog * prog - (c.w_mal if seen else 0.0) - c.w_energy * e / 1e-3
                if self.learning:
                    self.pending[i] = (s, a, r)
                    self.ep_reward += r
                    self.n_dec += 1

    def _metrics(self):
        honest = [p for p, g in self.gen.items() if not g[2]]
        dlv = [p for p in honest if p in self.delivered]
        delays = [self.delivered[p] * self.cfg.dt for p in dlv]
        n_d = max(1, len(dlv))
        # detection: nodes with trust < 0.5 averaged over observers that interacted
        det_tp = det_fp = det_fn = 0
        for j in range(self.N):
            obs = [(self.alpha[i, j] + 1) / (self.alpha[i, j] + self.beta[i, j] + 2)
                   for i in range(self.N) if self.alpha[i, j] + self.beta[i, j] > 0.5]
            if not obs:
                continue
            flagged = np.mean(obs) < 0.5
            if flagged and self.bad[j]:
                det_tp += 1
            elif flagged and not self.bad[j]:
                det_fp += 1
            elif not flagged and self.bad[j]:
                det_fn += 1
        return {
            "pdr": len(dlv) / max(1, len(honest)),
            "delay_s_mean": float(np.mean(delays)) if delays else float("nan"),
            "delay_s_median": float(np.median(delays)) if delays else float("nan"),
            "energy_per_delivered_mJ": 1e3 * self.e_used / n_d,
            "data_tx_per_delivered": self.data_tx / n_d,
            "ctrl_tx": self.ctrl_tx,
            "ctrl_kbits": self.ctrl_bits / 1e3,
            "drops_by_malicious": self.drops_mal,
            "dead_nodes": int((self.energy <= 0).sum()),
            "det_precision": det_tp / max(1, det_tp + det_fp),
            "det_recall": det_tp / max(1, det_tp + det_fn),
            "mean_reward": self.ep_reward / max(1, self.n_dec),
            "n_generated_honest": len(honest),
        }

    def run(self):
        hist = []
        for _ in range(self.total_episodes):
            hist.append(self.run_episode())
        return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="deeprecoop_tw", choices=METHODS)
    ap.add_argument("--rho", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--uavs", type=int, default=3)
    ap.add_argument("--no-poison", action="store_true")
    a = ap.parse_args()
    cfg = Config(rho=a.rho, n_uavs=a.uavs, poison=not a.no_poison)
    sim = Sim(cfg, a.method, a.seed)
    out = sim.run()
    print(json.dumps({"method": a.method, "rho": a.rho, "seed": a.seed,
                      "episodes": out}, indent=1))


if __name__ == "__main__":
    main()
