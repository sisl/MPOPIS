#!/bin/sh
# Entry point of the replication image: runs docker/run_demo.jl with MPOPIS from the image environment.
set -e
exec julia --threads="${JULIA_NUM_THREADS:-3}" /mpopis/docker/run_demo.jl "$@"
