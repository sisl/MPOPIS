---
venue: ICRA
year: 2023
repo: sisl__MPOPIS
url: https://github.com/sisl/MPOPIS
commit: 22b04d0
paper: Model Predictive Optimized Path Integral Strategies
languages: Julia, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/run_demo.jl
base_image: julia:1.9.4-bookworm
gpu_required: "no"
data: none (simulated environments; MountainCar from ReinforcementLearning.jl, HalfCheetah-v4 from EnvPool 0.8.4)
demo: authors' simulate_mountaincar (MPPI 40 vs MPOPI-CE 20x2, 200 trials) and simulate_envpool_env HalfCheetah-v4 (MPPI 250 vs MPOPI-CE 50x5, 5 trials x 250 steps), compared with Fig. 2 and Table II
run_command: docker build -t osrr/sisl__mpopis:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/sisl__mpopis:demo
result: partial
result_detail: "6/6 pre-set checks PASS; MountainCar mean steps MPPI(40) 96.18 / 92.44 (2 seeds; Fig. 2 ≈ 93.5), CE(20x2) 80.86 / 81.80 (Fig. 2 ≈ 80.5); HalfCheetah-v4 250 steps MPPI(250) 1511 ± 324 vs Table II 1554 ± 224, CE(50x5) 2101 ± 417 vs 2154 ± 223 (5 trials, paper 10); car racing (Fig. 3, Table I), Ant-v4 and other sample sizes not run"
fixes: Julia 1.9 instead of 1.10+ (MPOPIS overwrites RLBase.reward(::MountainCarEnv) with the same signature, a precompilation error since Julia 1.10); PyCall pointed at a Python 3.11 venv with envpool 0.8.4 (last cp311 wheel), numpy<2, gym 0.26.2, gymnasium 0.28.1; package developed into a separate Julia environment so no Manifest is written into the source tree
image_size: 2.21 GB
build_minutes: 5
work_minutes: 120
date: "2026-12-21"
---

## Summary

MPOPIS is a Julia package implementing MPPI and MPOPI (MPPI with an adaptive importance sampling loop: PMC, μ-AIS,
μΣ-AIS, CE, CMA). There was no Dockerfile; I added one on `julia:1.9.4-bookworm` with a Python venv for EnvPool
(MuJoCo through PyCall). The default container runs the authors' own `simulate_mountaincar` and
`simulate_envpool_env` with the wiki's parameters at one effective sample size from Fig. 2 (MountainCar, 40) and one
row of Table II (HalfCheetah-v4, 250), and checks the means against the paper. All 6 pre-set checks passed: the
numbers are close to the paper's (MountainCar within ~3 steps; HalfCheetah within 3 % of both table means), and MPOPI-CE
beats MPPI at equal effective samples in both environments. The result is `partial` because only these two points were
run, with fewer trials than the paper (200 vs 1000 MountainCar trials, 5 vs 10 HalfCheetah trials), and the car racing
experiments (Fig. 3, Table I) and Ant-v4 were not run. CPU only; the package has no GPU code.

## Repository

- `src/mppi_mpopi_policies.jl` - all MPPI/MPOPI policies; `src/examples/*.jl` - `simulate_mountaincar`,
  `simulate_car_racing`, `simulate_cartpole`, `simulate_envpool_env`, each printing per-trial rows and an
  AVE/STD/MED/L95/U95/MIN/MAX summary; `src/envs/` - car racing model and tracks, EnvPool wrapper.
- `Project.toml` with compat bounds (ReinforcementLearning 0.11 etc.), no Manifest. Last commit 22b04d0
  (2024-04-01, "Updated for compat with RLBase 0.11").
- Parameters used in the paper are on the GitHub wiki page "MPOPIS-Details" (cloned locally).
- Paper: arXiv 2203.16633 (5 pages), text extracted with `pdftotext`; Fig. 2 values read from the plot rendered at 250 dpi.

## Steps

1. Read README, wiki and the paper. Targets chosen: Fig. 2 (MountainCar mean # of steps vs effective samples; at
   40 effective samples the plot shows MPPI ≈ 93.5, CE ≈ 80.5, CMA ≈ 84) and Table II (HalfCheetah-v4, 250
   steps, 10 trials, 250 effective samples: MPPI 1554 ± 224, MPOPI-CE 2154 ± 223). Wiki parameters: MountainCar
   horizon 15, λ 0.1, Σ 1.5, CE elite 0.8, `:mle`; HalfCheetah horizon 50, λ 1.0, Σ = 0.25 I, CE 50 samples x 5
   iterations, `:ss`. Frame skip 5 (gym's documented default; the paper says no environment parameters were changed).
2. **Pass criterion, written before the first run:**
   - MountainCar, 40 effective samples, 200 trials each (paper: 1000): MPPI(40) mean steps in [88, 99];
     MPOPI-CE(20x2) mean steps <= 85; CE at least 5 steps fewer than MPPI.
   - HalfCheetah-v4, 250 effective samples, 250 steps, frame_skip 5: MPPI(250) mean total reward within ±25 % of
     1554; MPOPI-CE(50x5) within ±25 % of 2154; CE > MPPI.
   The criterion was written for 10 HalfCheetah trials; after a timing smoke test (20 steps: 6.9 s MPPI, 11.8 s CE)
   and before any full HalfCheetah result, I reduced the default to 5 trials for run time. The thresholds were not changed.
3. Dockerfile v1 on `julia:1.10-bookworm`: `Pkg.develop(path="/mpopis")` resolved ReinforcementLearning 0.11.0,
   RLBase 0.13.1, RLCore 0.15.5, RLEnvironments 0.9.1. MPOPIS failed to precompile (build1.log):
   `WARNING: Method definition reward(...MountainCarEnv{A, T}) ... overwritten in module MPOPIS at
   /mpopis/src/examples/mountaincar_example.jl:10.` / `ERROR: Method overwriting is not permitted during Module
   precompilation.` RLEnvironments defines `RLBase.reward(env::MountainCarEnv{T}) where {T}` (same signature in
   0.8.8, 0.9.0 and 0.9.1), so no RLEnvironments pin helps; Julia 1.10 made this overwrite an error.
4. Switched to `julia:1.9.4-bookworm`: MPOPIS precompiles with only the warning (build4.log line 1239), and the
   upstream override (the paper's modified reward) is the method in effect. My build check `using PyCall` failed
   because PyCall is not a direct dependency of the environment; changed to `MPOPIS.PyCall`. PyCall uses
   `/opt/venv/bin/python`; `pyimport("envpool")` OK (build4.log lines 1296, 1301).
5. Demo script `docker/run_demo.jl` calls the upstream functions, redirects their printed output to files in a
   temp dir (or `$MPOPIS_OUT`), echoes it, parses the `Trials AVE/STD` rows and prints the checks. First smoke run
   failed on my own parser (`split(::Vector)`), fixed. Smoke run (10 MC trials, 1 HC trial x 20 steps) completed in 36 s.
6. Full run 1 (seed 1, defaults): 34 min 39 s wall time (`runs/run1.log`). HalfCheetah trials took ~165 s (MPPI)
   and ~242 s (CE) each on 3 CPUs (the EnvPool wrapper replays the whole action history before every rollout).
7. Run 2: MountainCar only, seed 1001 (`RUN_HC=0 SEED=1001`, `runs/run2_mc_seed1001.log`). HalfCheetah was not
   rerun (another ~35 min); its 5 trials already use 5 different seeds (seed + trial number).

Build and runs: `docker build` with `JULIA_NUM_PRECOMPILE_TASKS=3` (no make/colcon involved); every container ran with
`--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`, `JULIA_NUM_THREADS` 3, one container at a time, as the non-root user
`mpopis`. Build and run logs (build1-4.log, runs/run1.log, runs/run2_mc_seed1001.log) were kept in our working directory and are not part of this repository; the relevant output is quoted below.

## Result

`runs/run1.log` lines 450-530:

```
[demo] MountainCar mean steps: MPPI(40)=96.18 ± 3.30 (paper Fig.2 ≈ 93.5), CE(20x2)=80.86 ± 1.88 (paper ≈ 80.5)
[demo] HalfCheetah-v4: MPPI 250 samples vs MPOPI-CE 50 samples x 5 AIS iterations, 5 trials x 250 steps each
[demo] HalfCheetah-v4 total reward: MPPI(250)=1511 ± 324 (paper 1554 ± 224), CE(50x5)=2101 ± 417 (paper 2154 ± 223)
[demo] check: PASS  MC MPPI(40) mean steps in [88, 99]
[demo] check: PASS  MC CE(20x2) mean steps <= 85
[demo] check: PASS  MC CE(20x2) at least 5 steps fewer than MPPI(40)
[demo] check: PASS  HC MPPI(250) mean reward within ±25% of 1554
[demo] check: PASS  HC CE(50x5) mean reward within ±25% of 2154
[demo] check: PASS  HC CE(50x5) mean reward > MPPI(250)
[demo] RESULT: PASS (6/6 checks)
```

HalfCheetah per-trial total rewards (run1.log): MPPI 1504.81, 1869.52, 1477.91, 922.86, 1778.70; CE 1659.48,
1887.42, 1730.23, 2603.35, 2626.91. ± is 1.96·std/√n (paper: 95 % CI). All 200 + 200 MountainCar trials reached the
goal in both runs (minimum total reward ≥ 99843, i.e. the +100000 goal bonus was collected).

| Quantity | Paper | Run 1 (seed 1) | Run 2 (seed 1001) |
| --- | --- | --- | --- |
| MountainCar MPPI, 40 samples, mean steps | ≈ 93.5 (Fig. 2, read from plot; 1000 trials) | 96.18 ± 3.30 (200) | 92.44 ± 2.93 (200) |
| MountainCar MPOPI-CE, 20 x 2, mean steps | ≈ 80.5 (Fig. 2) | 80.86 ± 1.88 (200) | 81.80 ± 1.95 (200) |
| HalfCheetah-v4 MPPI, 250 samples, total reward | 1554 ± 224 (Table II, 10 trials) | 1511 ± 324 (5) | not run |
| HalfCheetah-v4 MPOPI-CE, 50 x 5, total reward | 2154 ± 223 (Table II) | 2101 ± 417 (5) | not run |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sisl__MPOPIS.git
cd sisl__MPOPIS
docker build -t osrr/sisl__mpopis:demo .
docker run --rm --cpus=3 osrr/sisl__mpopis:demo                        # ~35 min on 3 CPUs
docker run --rm --cpus=3 -e RUN_HC=0 -e SEED=1001 osrr/sisl__mpopis:demo  # MountainCar only, ~1 min
docker run --rm --cpus=3 -e HC_TRIALS=10 osrr/sisl__mpopis:demo         # paper's 10 HalfCheetah trials (~70 min)
```

On a host whose default Docker runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is used.

## Limitations / notes

- Only one effective-sample point per experiment was run (Fig. 2 at 40, Table II at 250), with 200 instead of 1000
  MountainCar trials and 5 instead of 10 HalfCheetah trials. Not run: the other MPOPI variants (PMC, μ-AIS, μΣ-AIS,
  CMA), car racing with 1-3 cars (Fig. 3) and the 4-car completion rates (Table I), Ant-v4, larger sample sizes.
- Fig. 2 numbers are read from the plot, not from a table (±1 step).
- The 95 % intervals of the 5-trial HalfCheetah runs are wide (± 324 and ± 417); the CE-vs-MPPI difference is
  consistent with the paper but not significant with 5 trials.
- `simulate_envpool_env` loops `while !env.done && cnt <= num_steps`, so 251 environment steps are summed while
  "250" is reported (`src/examples/envpool_example.jl`). Was Table II produced with the same harness? Presumably,
  not confirmed.
- EnvPool 0.8.4 / MuJoCo version used by the authors is unknown; frame skip 5 is the gym default and the README example.
- Julia >= 1.10 cannot load the package (method overwrite in `src/examples/mountaincar_example.jl:10`); upstream could
  define the modified reward on a wrapper type instead.
- The gym package prints a deprecation notice on import (run1.log line 452); harmless.

## Reviewer note (2026-12-21)

Checked: `runs/run1.log` prints MountainCar MPPI(40) 96.18 ± 3.30 and CE(20x2) 80.86 ± 1.88 mean steps, HalfCheetah-v4 MPPI(250) 1511 ± 324 and CE(50x5) 2101 ± 417 total reward, six `check: PASS` lines and `RESULT: PASS (6/6 checks)`; `runs/run2_mc_seed1001.log` gives MountainCar 92.44 ± 2.93 and 81.80 ± 1.95 (`3/3` checks). The HalfCheetah trial count was cut from 10 to 5 after a timing test and before any full result, with thresholds unchanged, as the log states; the Fig. 2 targets were read off a plot.

The result stays `partial`: the compared numbers agree with the paper, but only one sample size from each of two experiments was run, with fewer trials (200 vs 1000; 5 vs 10), and the car-racing experiment (Fig. 3, Table I), Ant-v4 and the other AIS variants were not run.
