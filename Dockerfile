# MPOPIS (Asmar et al., "Model Predictive Optimized Path Integral Strategies", ICRA 2023) - CPU-only replication image.
#
# Build:
#   docker build -t osrr/sisl__mpopis:demo .
# Run the default demo (MountainCar MPPI vs MPOPI-CE, plus HalfCheetah-v4 MPPI vs MPOPI-CE through EnvPool/MuJoCo),
# headless, ends with "[demo] RESULT: PASS|FAIL":
#   docker run --rm --cpus=3 osrr/sisl__mpopis:demo
# Smaller/larger runs (see docker/run_demo.sh for all variables):
#   docker run --rm --cpus=3 -e MC_TRIALS=20 -e HC_TRIALS=1 -e HC_STEPS=50 osrr/sisl__mpopis:demo
# Interactive Julia with MPOPIS loaded:
#   docker run --rm -it osrr/sisl__mpopis:demo julia -e 'using MPOPIS; simulate_mountaincar(policy_type=:cemppi, num_trials=5)'
# Julia 1.9: MPOPIS redefines RLBase.reward(::MountainCarEnv) with the same signature as ReinforcementLearningEnvironments;
# Julia >= 1.10 turns that method overwrite into a precompilation error, 1.9 only warns.
FROM julia:1.9.4-bookworm

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Python side (PyCall + EnvPool for the MuJoCo experiments); envpool 0.8.4 is the last release with cp311 wheels.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "numpy<2" "envpool==0.8.4" "gym==0.26.2" "gymnasium==0.28.1"

ENV PYTHON=/opt/venv/bin/python \
    JULIA_DEPOT_PATH=/opt/julia \
    JULIA_PROJECT=/opt/mpopis_env \
    JULIA_NUM_PRECOMPILE_TASKS=3 \
    GKSwstype=100

COPY Project.toml LICENSE README.md /mpopis/
COPY src /mpopis/src
# Develop the repository into a separate environment (no Manifest written into the source tree).
RUN mkdir -p /opt/mpopis_env \
    && julia -e 'using Pkg; Pkg.develop(path="/mpopis"); Pkg.instantiate(); Pkg.build("PyCall"); Pkg.precompile()' \
    && julia -e 'using MPOPIS; P = MPOPIS.PyCall; println("python: ", P.python); P.pyimport("envpool"); println("envpool OK")' \
    && chmod -R a+rwX /opt/julia /opt/mpopis_env

# The rest of the repository (gifs/, docker/) is copied after the slow Julia step.
COPY . /mpopis
RUN useradd -m -u 1000 mpopis && chmod +x /mpopis/docker/run_demo.sh
USER mpopis
WORKDIR /home/mpopis
CMD ["/mpopis/docker/run_demo.sh"]
