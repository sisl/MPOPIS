# Docker image and independent replication

Enric Cervera (Robotic Intelligence Lab, Universitat Jaume I) contributed this image as part of the
[OpenSourceRoboticsRepos](https://github.com/OpenSourceRoboticsRepos) initiative, along with an independent, partial
replication of the paper. The
[original replication log](https://github.com/sisl/MPOPIS/blob/53c70cfb1fa4eaf8ce33b9d2c0b7758250fb1647/docker/REPLICATION_LOG.md)
has the full details.

## Usage

```bash
docker build -t mpopis:demo .

# MountainCar, car racing and HalfCheetah-v4, ~40 min on 3 CPUs
docker run --rm mpopis:demo

# MountainCar and car racing only, ~3 min on 3 CPUs
docker run --rm -e RUN_HC=0 mpopis:demo
```

The demo runs the example functions with the parameters from the
[wiki](https://github.com/sisl/MPOPIS/wiki/MPOPIS-Details) and exits with status 1 if a check fails:

- **MountainCar** (paper): the mean steps of MPPI and the five MPOPI variants at 40 effective samples are within 6 steps of
  Fig. 2, and MPOPI-CE and MPOPI-CMA take fewer steps than MPPI.
- **Car racing** (regression only): one car with MPOPI-CE finishes a lap in at most 500 steps with no track or sideslip
  violations. This does not reproduce a result from the paper.
- **HalfCheetah-v4** (paper): the mean rewards of MPPI and MPOPI-CE at 250 effective samples are within 25% of Table II, and
  MPOPI-CE scores higher.

The checks are meant for the default trial counts and can fail by chance on much shorter runs.

| Variable | Default | Description |
| --- | --- | --- |
| `SEED` | 1 | Base seed (incremented by trial number) |
| `MC_TRIALS` | 200 | MountainCar trials (paper: 1000) |
| `RUN_CAR` | 1 | Set to 0 to skip car racing |
| `CAR_TRIALS` | 1 | Car racing trials (one lap each) |
| `RUN_HC` | 1 | Set to 0 to skip HalfCheetah-v4 |
| `HC_TRIALS` | 5 | HalfCheetah-v4 trials (paper: 10) |
| `HC_STEPS` | 250 | HalfCheetah-v4 steps per trial |
| `JULIA_NUM_THREADS` | 3 | Julia threads |
| `MPOPIS_OUT` | temporary directory | Where the output files are written |

The image runs natively on x86-64 and ARM64, including Apple Silicon Macs. Avoid building it with `--platform linux/amd64` on
Apple Silicon: under Rosetta the demo crashed with 3 threads, and car racing failed with "Action is not in action space"
because the tire forces were miscalculated (seen with Docker Desktop and Julia 1.9.4).

The demo does not use a GPU: all of the rollouts run on the CPU. On a Mac, containers cannot access the GPU, so run MPOPIS outside
of Docker to use Metal. An NVIDIA GPU would need `CUDA.jl` in the image and the NVIDIA Container Toolkit on the host, which has
not been set up or tested. See [Rollouts on a GPU](../README.md#rollouts-on-a-gpu).

## Results log

The [`benchmark-results`](https://github.com/sisl/MPOPIS/tree/benchmark-results) branch has the results over time, with the
commit, software versions and run times. The Docker workflow adds each run on `main` and each full demo started by hand
(Actions > Docker > Run workflow, with "Run the full demo" checked). Every run also shows its results on the run's page.

Runs for a pull request post their results as a comment on it, compared with the latest results on `main`. For a full demo,
start the workflow by hand on the pull request's branch. The quick and full demos each have one comment, which later runs
update. Pull requests from forks do not get comments.

To keep the results of a local run, including `results.csv`:

```bash
mkdir -m 777 results
docker run --rm -v "$PWD/results:/results" -e MPOPIS_OUT=/results mpopis:demo
```

## Results

Results reported by the contributor at commit 22b04d0 (CPU only, mean ± 95% CI):

| Quantity | Paper | Run 1 | Run 2 |
| --- | --- | --- | --- |
| MountainCar MPPI, 40 samples, mean steps | 93.34 (Fig. 2) | 96.18 ± 3.30 | 92.44 ± 2.93 |
| MountainCar MPOPI-CE, 20 x 2, mean steps | 80.56 (Fig. 2) | 80.86 ± 1.88 | 81.80 ± 1.95 |
| HalfCheetah-v4 MPPI, 250 samples, total reward | 1554 ± 224 (Table II) | 1511 ± 324 | not run |
| HalfCheetah-v4 MPOPI-CE, 50 x 5, total reward | 2154 ± 223 (Table II) | 2101 ± 417 | not run |

- MountainCar used 200 trials per run (paper: 1000), and HalfCheetah-v4 used 5 (paper: 10).
- With 5 trials, the HalfCheetah-v4 difference between MPOPI-CE and MPPI agrees with the paper but is not significant on its own.
- Car racing, Ant-v4, the other sample sizes, and the other MPOPI variants were not part of that replication.
- MountainCar initial states were not seeded at that commit, so those runs cannot be repeated exactly.
