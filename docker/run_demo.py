#!/usr/bin/env python
"""Headless demo for DP-iLQR: centralized Potential-iLQR vs. distributed DP-iLQR.

Mirrors scripts/analysis.py (analysis 1: unlimited solve time, receding horizon with
step size 3, stop when every agent is within ``dist_converge`` of its goal) on a few
fixed-seed scenarios, plus the 5-quadrotor scenario of the paper's Figure 1
(scripts/scenarios.py:five_quads_figure1). For every run it reports whether all agents
reached their goals, the final trajectory cost, the minimum pair-wise distance and the
per-step solve times: for the centralized solver the single solve, for DP-iLQR the
largest subproblem (what a parallel deployment would wait for) and the sum.

Environment variables:
  DEMO_SEED      random seed (default 0)
  DEMO_AGENTS    comma-separated agent counts for the random scenarios (default 3,5)
  DEMO_MODELS    comma-separated models for the random scenarios
                 (default DoubleIntDynamics4D,UnicycleDynamics4D)
  DEMO_TRIALS    trials per (model, agent count) (default 1)
  DEMO_FIGURE1   1 to also run the paper's 5-quad Figure 1 scenario (default 1)
  DEMO_TESTS     1 to run the upstream unit tests first (default 1)
  DEMO_OUT       output directory for CSV and plots (default: a new temporary directory)
"""

import csv
import json
import logging
import os
import subprocess  # nosec B404 - runs pytest on the bundled tests only
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dpilqr  # noqa: E402
from dpilqr.distributed import solve_rhc  # noqa: E402

REPO = Path(dpilqr.util.repopath)
sys.path.insert(0, str(REPO / "scripts"))
import scenarios  # noqa: E402

DT = 0.1
N = 50
RADIUS = 0.5
STEP_SIZE = 3
DIST_CONVERGE = 0.1
ENERGY = 10.0


class RecordHandler(logging.Handler):
    """Collect the CSV lines that solve_rhc logs for every receding-horizon step."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def emit(self, record):
        self.rows.append(next(csv.reader([record.getMessage()])))


def build_problem(model, x_dims, xf, n_d):
    n_agents = len(x_dims)
    n_states = x_dims[0]
    ids = [100 + i for i in range(n_agents)]
    dynamics = dpilqr.MultiDynamicalModel([model(DT, id_) for id_ in ids])
    # Same weights as scripts/analysis.py:multi_agent_run.
    if model is dpilqr.QuadcopterDynamics6D:
        Q = np.eye(n_states) * 50
        R = np.eye(3)
    else:
        Q = 1.0 * np.diag([1, 1] + [0] * (n_states - 2))
        R = np.eye(2)
    Qf = 1000.0 * np.eye(Q.shape[0])
    goal_costs = [
        dpilqr.ReferenceCost(xf_i, Q.copy(), R.copy(), Qf.copy(), id_)
        for xf_i, id_ in zip(dpilqr.split_agents_gen(xf, x_dims), ids)
    ]
    prox_cost = dpilqr.ProximityCost(x_dims, RADIUS, [n_d] * n_agents)
    return dpilqr.ilqrProblem(dynamics, dpilqr.GameCost(goal_costs, prox_cost))


def run_one(name, model, x0, xf, n_agents, n_d, centralized, handler, seed):
    n_states = model(DT, -1).n_x
    x_dims = [n_states] * n_agents
    dpilqr._reset_ids()
    problem = build_problem(model, x_dims, xf, n_d)
    handler.rows.clear()
    np.random.seed(seed)  # solve_rhc draws a random warm start
    t0 = perf_counter()
    X, _, J = solve_rhc(
        problem,
        x0,
        N,
        RADIUS,
        [],  # ignore_ids: solve_distributed fails on its default None at this commit
        centralized=centralized,
        n_d=n_d,
        step_size=STEP_SIZE,
        dist_converge=DIST_CONVERGE,
        t_diverge=4 * N * DT,
        t_kill=None,
        verbose=False,
    )
    wall = perf_counter() - t0
    steps = [r for r in handler.rows if r[4] == "False"]
    final = handler.rows[-1]
    per_step_max = [max(json.loads(r[11])) for r in steps]
    per_step_sum = [sum(json.loads(r[11])) for r in steps]
    subgraph_sizes = [max(len(g) for g in json.loads(r[12])) for r in steps]
    dist_left = json.loads(final[13])
    X = np.atleast_2d(X)
    min_dist = float(
        dpilqr.compute_pairwise_distance_nd(X, x_dims, [n_d] * n_agents).min()
    )
    return {
        "scenario": name,
        "model": model.__name__,
        "n_agents": n_agents,
        "solver": "centralized" if centralized else "distributed",
        "converged": final[9] == "True" and max(dist_left) <= DIST_CONVERGE,
        "sim_time_s": float(final[5]),
        "J": float(J),
        "rhc_steps": len(steps),
        "mean_step_solve_s": float(np.mean(per_step_max)),
        "mean_step_solve_sum_s": float(np.mean(per_step_sum)),
        "max_subproblem_size": max(subgraph_sizes),
        "min_pair_dist": min_dist,
        "max_dist_left": max(dist_left),
        "wall_s": wall,
        "_X": X,
        "_xf": xf,
        "_x_dims": x_dims,
        "_n_d": n_d,
    }


def run_tests():
    """Run the upstream unit tests for information only.

    At this commit they are out of date with the library (ProximityCost now needs
    n_dims, integer arrays are passed to the double-typed Cython dynamics, and the
    expected values assume forward-Euler integration while the models use RK4 with an
    Euler-style linearization), so failures are reported but do not fail the demo.
    """
    print("[demo] running upstream unit tests (tests/, informational)", flush=True)
    proc = subprocess.run(  # nosec B603 - fixed argument list
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=str(REPO),
        check=False,
        capture_output=True,
        text=True,
    )
    lines = proc.stdout.strip().splitlines()
    for line in lines:
        if line.startswith("FAILED"):
            print(f"[demo]   {line}")
    summary = lines[-1] if lines else "no output"
    return summary


def main():
    seed = int(os.environ.get("DEMO_SEED", "0"))
    agents = [int(a) for a in os.environ.get("DEMO_AGENTS", "3,5").split(",") if a]
    model_names = os.environ.get(
        "DEMO_MODELS", "DoubleIntDynamics4D,UnicycleDynamics4D"
    ).split(",")
    trials = int(os.environ.get("DEMO_TRIALS", "1"))
    do_fig1 = os.environ.get("DEMO_FIGURE1", "1") == "1"
    do_tests = os.environ.get("DEMO_TESTS", "1") == "1"
    out = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="dpilqr_demo_")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    if do_tests:
        print(f"[demo] unit tests: {run_tests()}", flush=True)

    handler = RecordHandler()
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)

    cases = []
    rng_seed = seed
    for model_name in model_names:
        model = getattr(dpilqr, model_name)
        n_d = 3 if model is dpilqr.QuadcopterDynamics6D else 2
        n_states = model(DT, -1).n_x
        for n_agents in agents:
            for trial in range(trials):
                np.random.seed(rng_seed)
                x0, xf = dpilqr.random_setup(
                    n_agents, n_states, is_rotation=False, rel_dist=n_agents,
                    var=n_agents / 2, n_d=n_d, random=True, energy=ENERGY,
                )
                cases.append((f"random-s{rng_seed}-t{trial}", model, x0, xf, n_agents, n_d))
                rng_seed += 1
    if do_fig1:
        x0, xf = scenarios.five_quads_figure1()
        cases.append(("figure1-5quads", dpilqr.QuadcopterDynamics6D, x0, xf, 5, 3))

    results = []
    for name, model, x0, xf, n_agents, n_d in cases:
        for centralized in (True, False):
            label = "centralized" if centralized else "distributed"
            print(f"[demo] {name} {model.__name__} n={n_agents} {label} ...", flush=True)
            r = run_one(name, model, x0, xf, n_agents, n_d, centralized, handler, seed)
            results.append(r)
            print(
                f"[demo]   converged={r['converged']} t_sim={r['sim_time_s']:.1f}s "
                f"J={r['J']:.1f} steps={r['rhc_steps']} "
                f"step_solve={r['mean_step_solve_s'] * 1e3:.0f}ms "
                f"(sum {r['mean_step_solve_sum_s'] * 1e3:.0f}ms) "
                f"max_sub={r['max_subproblem_size']} "
                f"min_dist={r['min_pair_dist']:.2f} wall={r['wall_s']:.1f}s",
                flush=True,
            )

    keys = [k for k in results[0] if not k.startswith("_")]
    with open(out / "results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in keys})

    for r in results:
        plt.figure()
        dpilqr.plot_solve(r["_X"], r["J"], r["_xf"].T, r["_x_dims"], True, r["_n_d"])
        plt.title(f"{r['scenario']} {r['model']} {r['solver']}")
        plt.savefig(out / f"{r['scenario']}_{r['model']}_{r['solver']}.png", dpi=80)
        plt.close("all")

    print("\n[demo] summary (step_solve: centralized = full solve, "
          "distributed = largest subproblem per step)")
    print(f"{'scenario':<18} {'model':<22} {'n':>2} {'solver':<12} {'conv':<5} "
          f"{'t_sim':>6} {'step_ms':>8} {'min_d':>6}")
    for r in results:
        print(f"{r['scenario']:<18} {r['model']:<22} {r['n_agents']:>2} {r['solver']:<12} "
              f"{str(r['converged']):<5} {r['sim_time_s']:>6.1f} "
              f"{r['mean_step_solve_s'] * 1e3:>8.0f} {r['min_pair_dist']:>6.2f}")

    dist = [r for r in results if r["solver"] == "distributed"]
    cen = [r for r in results if r["solver"] == "centralized"]
    n_conv_d = sum(r["converged"] for r in dist)
    n_conv_c = sum(r["converged"] for r in cen)
    speedups = [
        c["mean_step_solve_s"] / d["mean_step_solve_s"]
        for c, d in zip(cen, dist)
        if d["mean_step_solve_s"] > 0
    ]
    finite = all(np.isfinite(r["J"]) and np.all(np.isfinite(r["_X"])) for r in results)
    print(f"[demo] converged: distributed {n_conv_d}/{len(dist)}, "
          f"centralized {n_conv_c}/{len(cen)}")
    print(f"[demo] mean per-step solve-time ratio centralized/distributed: "
          f"{np.mean(speedups):.2f}x (per case: "
          + ", ".join(f"{s:.2f}" for s in speedups) + ")")
    print(f"[demo] outputs written to {out}")

    ok = finite and n_conv_d >= (len(dist) + 1) // 2
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
