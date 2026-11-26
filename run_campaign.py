"""Runs the proof-of-concept campaign in parallel; one JSON line per run."""
import json, sys, os, itertools
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deeprecoop_sim import Config, Sim, METHODS

SEEDS = range(1, 11)

def jobs():
    for m, r, s in itertools.product(METHODS, [0.0, 0.1, 0.2, 0.3, 0.4], SEEDS):
        yield ("E1", m, r, s, 3, True)
    for m, r, s in itertools.product(["deeprecoop_fedavg", "deeprecoop_tw"], [0.2, 0.4], SEEDS):
        yield ("E2", m, r, s, 3, False)
    for m, u, s in itertools.product(["greedy", "beta_rep", "deeprecoop_local", "deeprecoop_tw"], [1, 2, 4], SEEDS):
        yield ("E3", m, 0.2, s, u, True)

def run(job):
    exp, m, r, s, u, poison = job
    cfg = Config(rho=r, n_uavs=u, poison=poison)
    out = Sim(cfg, m, s).run()
    return json.dumps({"exp": exp, "method": m, "rho": r, "seed": s, "uavs": u,
                       "poison": poison, "episodes": out})

if __name__ == "__main__":
    dest = sys.argv[1]
    done = set()
    if os.path.exists(dest):
        for line in open(dest):
            d = json.loads(line)
            done.add((d["exp"], d["method"], d["rho"], d["seed"], d["uavs"], d["poison"]))
    todo = [j for j in jobs() if j not in done]
    todo.sort(key=lambda j: j[1].startswith("dqn") or j[1].startswith("deeprecoop"), reverse=True)
    with Pool(4) as p, open(dest, "a") as f:
        for line in p.imap_unordered(run, todo):
            f.write(line + "\n"); f.flush()
