---
venue: ICRA
year: 2023
repo: labicon__dp-ilqr
url: https://github.com/labicon/dp-ilqr
commit: bcb1539
paper: "Distributed Potential iLQR: Scalable Game-Theoretic Trajectory Planning for Multi-Agent Interactions"
languages: Python, C++ (Cython)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: synthetic
demo: "upstream unit tests (informational), then centralized Potential-iLQR vs. distributed DP-iLQR in receding horizon (analysis.py settings) on 4 fixed-seed random scenarios (DoubleInt4D/Unicycle4D, 3 and 5 agents) and the paper's 5-quadrotor Figure 1 scenario"
run_command: docker build -t osrr/labicon__dp-ilqr:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/labicon__dp-ilqr:demo
result: partial
result_detail: "5/5 scenarios converged with both solvers (all agents within 0.1 m of goal); per-step solve time centralized/distributed (largest subproblem) 24.7x, 3.4x, 10.8x, 4.3x, 1.4x (mean 8.9x); costs similar; RESULT: PASS in 158 s; upstream unit tests 3/16 pass (stale); paper's Monte-Carlo benchmark not run, numbers not compared"
fixes: "solve_distributed crashes on its default ignore_ids=None (analysis.py fails at HEAD), demo passes [] through solve_rhc; MPLBACKEND=Agg; unit tests are out of date with the API and run for information only"
image_size: 755 MB
build_minutes: 1
work_minutes: 40
date: "2026-12-17"
---

## Summary

DP-iLQR is a pure Python package (`dpilqr`) with C++ dynamics wrapped by Cython. It builds unchanged
on Python 3.10 with the pinned `requirements.txt`. The added demo runs the paper's comparison of
centralized Potential-iLQR and distributed DP-iLQR in a receding horizon, with the settings of
`scripts/analysis.py`, on 4 fixed-seed random scenarios and on the 5-quadrotor scenario of the
paper's Figure 1. In all 5 scenarios both solvers bring every agent to its goal. DP-iLQR's per-step
solve time (largest subproblem, which assumes the subproblems run in parallel) is 1.4x to 24.7x
lower than the centralized solve, and the costs are similar. That matches the paper's qualitative
claim. The result is `partial` because the paper's Monte-Carlo benchmark (many trials, up to more
agents) was not run and its numbers were not compared. Also, the upstream `analysis.py` crashes at
HEAD and 13 of 16 upstream unit tests fail because they are out of date with the code.

## Repository

- `dpilqr/`: dynamics (`bbdynamics.cpp`, `bbdynamicswrap.pyx`, `dynamics.py`), costs (`cost.py`),
  the iLQR solver (`control.py`), problem splitting (`problem.py`), and the interaction graph,
  distributed solve and receding horizon (`distributed.py`).
- `scripts/analysis.py` (paper benchmark), `scripts/examples.py` (interactive plots),
  `scripts/scenarios.py`, and `scripts/experiment.py` (Crazyflie hardware with ROS 2 and
  crazyswarm2; not run).
- `tests/` (unittest) and `cluster/sim.sbatch` (SLURM).

## Steps

1. Read the README, `setup.py`, `pyproject.toml`, `requirements.txt` (pip-compile for Python 3.10),
   `analysis.py` and `distributed.py`. No Docker files, no data needed, CPU only, no neural networks.
2. Wrote the `Dockerfile`: `python:3.10-slim-bookworm` with g++, pinned requirements plus pytest
   7.2.1, `pip install -e .` and `python setup.py build_ext --inplace`, `MAKEFLAGS=-j3`, and the
   non-root user `dpilqr`. It builds in about 1 min.
3. First run:
   - `pytest tests`: 13 failed, 3 passed. The tests are out of date with the code:
     - `ProximityCost.__init__() missing 1 required positional argument: 'n_dims'`
     - `Buffer dtype mismatch, expected 'double' but got 'long'` (integer arrays passed to the Cython models)
     - the integration and linearization asserts fail because the expected values assume forward
       Euler, while the models use RK4 with an Euler-style linearization (`I + dt*A`).

     The demo now runs the tests for information only and does not fail on them.
   - The distributed solve crashed with `TypeError: argument of type 'NoneType' is not iterable` at
     `distributed.py:59 if id_ in ignore_ids`. `solve_rhc` never passes `ignore_ids`, so
     `analysis.py` cannot run its distributed branch at HEAD. The demo passes `[]` as the positional
     argument after `radius`. No upstream file was changed.
4. Second run: PASS. A run that mounted `/out` hit a permission error because the host uid (1003)
   differs from the image uid (1000). Fixed by documenting `--user "$(id -u):$(id -g)"`, then
   checked that `results.csv` and the plots are written and that the Figure 1 trajectory plot looks
   right.
5. pyflakes on `docker/run_demo.py`: clean. Rebuilt and ran the default demo a final time.

Every container ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`, and the build with `MAKEFLAGS=-j3`.
Build logs were kept on the replication host.

## Result

```
[demo] unit tests: 13 failed, 3 passed in 0.85s
scenario           model                   n solver       conv   t_sim  step_ms  min_d
random-s0-t0       DoubleIntDynamics4D     3 centralized  True     3.3      318   2.81
random-s0-t0       DoubleIntDynamics4D     3 distributed  True     3.3       13   2.81
random-s1-t0       DoubleIntDynamics4D     5 centralized  True     3.3     1052   0.46
random-s1-t0       DoubleIntDynamics4D     5 distributed  True     3.3      314   0.45
random-s2-t0       UnicycleDynamics4D      3 centralized  True    12.0      622   0.33
random-s2-t0       UnicycleDynamics4D      3 distributed  True    11.1       58   0.43
random-s3-t0       UnicycleDynamics4D      5 centralized  True     6.6     1491   0.56
random-s3-t0       UnicycleDynamics4D      5 distributed  True     6.6      344   0.48
figure1-5quads     QuadcopterDynamics6D    5 centralized  True     3.0     1638   0.12
figure1-5quads     QuadcopterDynamics6D    5 distributed  True     3.0     1182   0.12
[demo] converged: distributed 5/5, centralized 5/5
[demo] mean per-step solve-time ratio centralized/distributed: 8.90x (per case: 24.69, 3.35, 10.76, 4.33, 1.39)
[demo] RESULT: PASS
```

The whole run takes 158 s. The costs J are close between the two solvers (for example,
Figure 1: 23184 centralized and 23054 distributed; 5 unicycles: 1200 and 1437).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/labicon__dp-ilqr.git
cd labicon__dp-ilqr
docker build -t osrr/labicon__dp-ilqr:demo .
docker run --rm --cpus=3 osrr/labicon__dp-ilqr:demo
# results.csv + trajectory plots on the host, larger sweep:
mkdir -p out && docker run --rm --cpus=3 --user "$(id -u):$(id -g)" -v "$PWD/out:/out" \
  -e DEMO_OUT=/out -e DEMO_AGENTS=3,5,7 -e DEMO_TRIALS=2 osrr/labicon__dp-ilqr:demo
```

## Limitations / notes

- The speedup counts only the largest subproblem per step, which assumes the subproblems are solved
  in parallel. The demo solves them one after another, so the distributed wall time can be longer
  (Figure 1: 35 s distributed against 16 s centralized). The timings also vary with host load.
- The proximity cost is soft. In several runs the minimum pair distance falls below the 0.5 m
  radius, with both solvers alike. In the Figure 1 scenario it reaches 0.12 m.
- Only the paper's setup was replicated: the `analysis.py` settings on a few seeds. The full
  Monte-Carlo study and the Crazyflie hardware experiments (`experiment.py`, which needs ROS 2,
  crazyswarm2 and Vicon) were not run, and no numbers were compared with the paper.
- Issues to report upstream: the `ignore_ids=None` crash in `solve_distributed`, and the stale
  unit tests.

## Reviewer note (2026-12-17)

Partial stands. Both solvers converge on 5 scenarios, including the paper's Figure 1 quadrotor case. The speedup counts only the largest subproblem, which assumes the subproblems run in parallel; run one after another, the distributed solve is slower in wall time (35 s against 16 s for Figure 1). The paper's Monte-Carlo benchmark was not run, so none of its numbers were compared. Both issues were checked against the code at `bcb1539`. `solve_distributed(problem, X, U, radius, ignore_ids=None, pool=None, ...)` runs `if id_ in ignore_ids:` in its serial branch (`if not pool:`), and `solve_rhc` forwards only `*args` (the radius) and `**kwargs`, so `analysis.py`'s distributed run (`pool=None`) raises the TypeError; a default of `ignore_ids = ignore_ids or []` at the top of `solve_distributed` would avoid it. A clean rerun of `pytest tests` gives 13 failed, 3 passed: 4 `ProximityCost.__init__() missing ... 'n_dims'`, 2 `Buffer dtype mismatch, expected 'double' but got 'long'` (integer `u` arrays), 6 assertion failures in the integration and linearization tests (Euler expectations against the RK4 models and their `I + dt*A` linearization), and 1 `TestGameCost.test_single` failure (`assertAlmostEqual` on a numpy array: `type numpy.ndarray doesn't define __round__ method`). The proximity cost is the soft penalty `fmin(0, d - radius)**2`, which explains the 0.12 m minimum distance against the 0.5 m radius, and `experiment.py` imports `rclpy` and `crazyflie_py` and reads Vicon poses.
