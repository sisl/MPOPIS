# CPU-only image to run the MPOPIS MountainCar and MuJoCo (EnvPool) examples. See docker/README.md for results.
#
# Build (x86-64 only, since envpool 0.8.4 has no ARM Linux wheel):
#   docker build --platform linux/amd64 -t mpopis:demo .
# Run the default demo, which ends with "[demo] RESULT: PASS|FAIL" (options are listed in docker/README.md):
#   docker run --rm --platform linux/amd64 mpopis:demo
#
# Julia 1.9: MPOPIS redefines RLBase.reward(::MountainCarEnv) with the same signature as
# ReinforcementLearningEnvironments. 1.9 only warns; 1.10 refuses to precompile MPOPIS and loads it uncached instead.
FROM julia:1.9.4-bookworm

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Python side (PyCall + EnvPool for the MuJoCo experiments); pinned to the envpool version used for the replication.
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

# The demo scripts are copied after the slow Julia step.
COPY docker /mpopis/docker
RUN useradd -m -u 1000 mpopis && chmod +x /mpopis/docker/run_demo.sh
USER mpopis
WORKDIR /home/mpopis
CMD ["/mpopis/docker/run_demo.sh"]
