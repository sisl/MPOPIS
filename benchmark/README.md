# GPU benchmark

`car_rollouts.jl` checks the car racing rollouts on a GPU against the default CPU rollouts, then times both. It needs Julia
1.10 or later. From the root of the repository:

```bash
julia --project=benchmark -t auto benchmark/car_rollouts.jl metal
```

| Argument | Options |
| --- | --- |
| 1: backend | `metal` (default on a Mac), `cuda` (default elsewhere), `amdgpu`, `oneapi`, or `cpu` to try the script without a GPU |
| 2: part | `all` (default), `accuracy`, or `timing` |

The script adds the package of the GPU to the benchmark environment, not to MPOPIS. The first run also installs and precompiles the
other packages, which takes several minutes. After that, a full run takes 2 to 3 minutes on an M1 Max.

The report is printed and saved in `benchmark/results`, which git ignores. It includes the hardware, the package versions and the
commit. The script exits with an error if a check fails, and does not time wrong results.

## What it checks

- **Rollouts:** the costs and positions of 2000 samples, for 1 to 3 cars, from the start line and from a corner at 20 m/s, with the
  normal noise and 25 times as much. It uses `Float32`, and also `Float64` on GPUs that support it.
- **Policies:** the controls of one step with each of the eight policies.
- **Timing:** one control step for MPPI and MPOPI-CE, with 50 to 50,000 samples. The CPU column depends on the number of Julia
  threads, so use `-t auto` and compare it on the same machine.

A few samples may differ by a whole penalty. They are so close to a limit, or so slow, that `Float32` rounding decides on it. The
`Allowed` column has the limit for each case.

## On a Mac

It needs an Apple silicon Mac, macOS 15 or later, and the native (aarch64) version of Julia. For steadier times, connect the power
adapter and close other programs.

## On a rented NVIDIA machine

Any Linux machine with a recent NVIDIA GPU and its driver works. CUDA.jl downloads the CUDA libraries that it needs. Choose one with
at least 20 GB of free disk space, and with several CPU cores for a fair comparison.

```bash
# 1. The driver works and lists the GPU
nvidia-smi

# 2. Install Julia
curl -fsSL https://install.julialang.org | sh -s -- --yes
export PATH="$HOME/.juliaup/bin:$PATH"

# 3. Get MPOPIS (add `-b <branch>` to test a branch)
git clone https://github.com/sisl/MPOPIS && cd MPOPIS

# 4. Without a display, and with a Python that PyCall installs itself
export GKSwstype=100 PYTHON=""

# 5. Accuracy and timing
julia --project=benchmark -t auto benchmark/car_rollouts.jl cuda
```

Then copy the report to your computer before you delete the machine:

```bash
scp "<user>@<machine>:MPOPIS/benchmark/results/*.md" .
```

If the script says that CUDA cannot use a GPU, run `julia --project=benchmark -e 'using CUDA; CUDA.versioninfo()'` for the details.

## Results

### Apple M1 Max

8 Julia threads, Julia 1.12.1, Metal.jl 1.11.1, on battery. All of the accuracy checks pass. Time of one control step in ms, where
`Rollouts` is the part of the backend time spent on the rollouts and the copies to and from the GPU:

| Policy | Cars | Samples | CPU threads | Backend | Rollouts | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| MPPI | 1 | 50 | 3.5 | 5.6 | 3.6 | 0.6x |
| MPPI | 1 | 100 | 7.3 | 9.0 | 6.8 | 0.8x |
| MPPI | 1 | 150 | 10.2 | 10.4 | 6.0 | 1.0x |
| MPPI | 1 | 300 | 17.4 | 8.3 | 5.2 | 2.1x |
| MPPI | 1 | 1500 | 65.6 | 10.9 | 8.2 | 6.0x |
| MPPI | 1 | 10000 | 346.6 | 24.5 | 10.5 | 14.1x |
| MPPI | 1 | 50000 | 1115.1 | 64.7 | 19.3 | 17.2x |
| MPPI | 3 | 50 | 14.0 | 12.9 | 6.7 | 1.1x |
| MPPI | 3 | 150 | 34.1 | 12.5 | 8.8 | 2.7x |
| MPPI | 3 | 1500 | 246.7 | 19.9 | 12.0 | 12.4x |
| MPPI | 3 | 10000 | 908.3 | 50.4 | 26.3 | 18.0x |
| CE x 10 | 1 | 50 | 42.1 | 50.4 | 25.6 | 0.8x |
| CE x 10 | 1 | 150 | 86.9 | 53.8 | 45.7 | 1.6x |
| CE x 10 | 1 | 1500 | 643.2 | 102.6 | 59.3 | 6.3x |
| CE x 10 | 3 | 150 | 260.1 | 123.1 | 84.9 | 2.1x |
| CE x 10 | 3 | 1500 | 2100.2 | 195.0 | 131.1 | 10.8x |

The rest of the backend time is sampling and the AIS updates, which stay on the CPU.

### NVIDIA A10

Intel Xeon Platinum 8358 with 30 Julia threads (30 vCPUs), Julia 1.13.5, CUDA.jl 6.4.2. All of the accuracy checks pass, in
`Float32` and `Float64`. The times are for `Float32`:

| Policy | Cars | Samples | CPU threads | Backend | Rollouts | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| MPPI | 1 | 50 | 1.6 | 1.2 | 0.7 | 1.3x |
| MPPI | 1 | 100 | 2.2 | 1.3 | 0.7 | 1.7x |
| MPPI | 1 | 150 | 3.6 | 1.4 | 0.8 | 2.6x |
| MPPI | 1 | 300 | 8.9 | 1.6 | 0.9 | 5.7x |
| MPPI | 1 | 1500 | 49.5 | 4.5 | 1.8 | 11.1x |
| MPPI | 1 | 10000 | 232.0 | 18.1 | 3.7 | 12.8x |
| MPPI | 1 | 50000 | 1203.2 | 113.1 | 13.9 | 10.6x |
| MPPI | 3 | 50 | 5.5 | 4.2 | 2.1 | 1.3x |
| MPPI | 3 | 150 | 20.5 | 4.5 | 2.2 | 4.5x |
| MPPI | 3 | 1500 | 129.4 | 11.3 | 5.4 | 11.5x |
| MPPI | 3 | 10000 | 829.7 | 59.9 | 8.5 | 13.9x |
| CE x 10 | 1 | 50 | 20.2 | 12.4 | 7.2 | 1.6x |
| CE x 10 | 1 | 150 | 76.5 | 13.3 | 7.5 | 5.8x |
| CE x 10 | 1 | 1500 | 666.3 | 40.0 | 17.8 | 16.6x |
| CE x 10 | 3 | 150 | 168.2 | 62.5 | 22.6 | 2.7x |
| CE x 10 | 3 | 1500 | 1643.1 | 132.2 | 54.0 | 12.4x |

With 50,000 samples, the rollouts take only 13.9 of the 113.1 ms, so sampling on the CPU limits the speedup.
