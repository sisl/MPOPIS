# Docker image and independent replication

Enric Cervera (Robotic Intelligence Lab, Universitat Jaume I) contributed this image as part of the
[OpenSourceRoboticsRepos](https://github.com/OpenSourceRoboticsRepos) initiative, along with an independent, partial
replication of the paper. The
[original replication log](https://github.com/sisl/MPOPIS/blob/53c70cfb1fa4eaf8ce33b9d2c0b7758250fb1647/docker/REPLICATION_LOG.md)
has the full details.

## Usage

```bash
docker build --platform linux/amd64 -t mpopis:demo .

# MountainCar and HalfCheetah-v4, ~35 min on 3 CPUs
docker run --rm --platform linux/amd64 mpopis:demo

# MountainCar only, ~1 min
docker run --rm --platform linux/amd64 -e RUN_HC=0 mpopis:demo
```

The demo runs `simulate_mountaincar` and `simulate_envpool_env` with the parameters from the
[wiki](https://github.com/sisl/MPOPIS/wiki/MPOPIS-Details), compares the means with the paper, and exits with status 1 if
a check fails. The checks are meant for the default trial counts and can fail by chance on much shorter runs.

| Variable | Default | Description |
| --- | --- | --- |
| `SEED` | 1 | Base seed (incremented by trial number) |
| `MC_TRIALS` | 200 | MountainCar trials (paper: 1000) |
| `RUN_HC` | 1 | Set to 0 to skip HalfCheetah-v4 |
| `HC_TRIALS` | 5 | HalfCheetah-v4 trials (paper: 10) |
| `HC_STEPS` | 250 | HalfCheetah-v4 steps per trial |
| `JULIA_NUM_THREADS` | 3 | Julia threads |
| `MPOPIS_OUT` | temporary directory | Where the output files are written |

On ARM machines such as Apple Silicon Macs, the image runs under emulation and is slower. The demo crashed there with the
default 3 threads, but short runs worked with one: add `-e JULIA_NUM_THREADS=1`.

## Results

Results reported by the contributor at commit 22b04d0 (CPU only, mean ± 95% CI):

| Quantity | Paper | Run 1 | Run 2 |
| --- | --- | --- | --- |
| MountainCar MPPI, 40 samples, mean steps | ≈ 93.5 (Fig. 2) | 96.18 ± 3.30 | 92.44 ± 2.93 |
| MountainCar MPOPI-CE, 20 x 2, mean steps | ≈ 80.5 (Fig. 2) | 80.86 ± 1.88 | 81.80 ± 1.95 |
| HalfCheetah-v4 MPPI, 250 samples, total reward | 1554 ± 224 (Table II) | 1511 ± 324 | not run |
| HalfCheetah-v4 MPOPI-CE, 50 x 5, total reward | 2154 ± 223 (Table II) | 2101 ± 417 | not run |

- MountainCar used 200 trials per run (paper: 1000), and HalfCheetah-v4 used 5 (paper: 10).
- The Fig. 2 values were read from the plot.
- With 5 trials, the HalfCheetah-v4 difference between MPOPI-CE and MPPI agrees with the paper but is not significant on its own.
- Car racing, Ant-v4, the other sample sizes, and the other MPOPI variants were not replicated.
- MountainCar initial states were not seeded at that commit, so those runs cannot be repeated exactly.
