#=
Compare the car racing rollouts on a GPU with those on the CPU threads.

    julia --project=benchmark -t auto benchmark/car_rollouts.jl metal

The argument is `metal`, `cuda`, `amdgpu`, `oneapi`, or `cpu`. The package of that GPU is added to the benchmark
environment, not to MPOPIS. The accuracy check comes first, and the script stops if it fails.
=#
using Pkg
const BACKENDS = Dict(
    "metal" => (:Metal, :MetalBackend), "cuda" => (:CUDA, :CUDABackend),
    "amdgpu" => (:AMDGPU, :ROCBackend), "oneapi" => (:oneAPI, :oneAPIBackend), "cpu" => (nothing, :CPU),
)
name = isempty(ARGS) ? (Sys.isapple() ? "metal" : "cuda") : lowercase(ARGS[1])
haskey(BACKENDS, name) || error("Unknown backend $name. Use one of $(join(sort(collect(keys(BACKENDS))), ", ")).")
const PACKAGE, BACKEND = BACKENDS[name]
Pkg.develop(path=dirname(@__DIR__))
PACKAGE === nothing || Pkg.add(string(PACKAGE))

using MPOPIS
PACKAGE === nothing || @eval using $PACKAGE
using Printf
using Random

median_of(x) = sort(x)[(length(x)+1)÷2]

function costs(env, backend, num_samples; noise=1)
    num_cars = length(MPOPIS.state(env)) ÷ 8
    pol = GMPPI_Policy(env; num_samples, horizon=50, λ=10.0, U₀=zeros(2num_cars),
        cov_mat=repeat(noise * [0.0625, 0.1], num_cars), rng=MersenneTwister(1), backend)
    return () -> MPOPIS.calculate_trajectory_costs(pol, env)[1]
end

function step_ms(env, policy, backend, num_samples; repeats=7, kw...)
    pol = policy(env; num_samples, horizon=50, λ=10.0, U₀=zeros(2), cov_mat=[0.0625, 0.1], rng=MersenneTwister(1), backend, kw...)
    pol(env) # Compile
    return 1000 * median_of([@elapsed(pol(env)) for _ in 1:repeats])
end

function main(backend)
    println("Julia $VERSION, $(Threads.nthreads()) CPU thread(s), backend $(nameof(typeof(backend)))")
    for num_cars in 1:3, noise in (1, 25)
        env = num_cars == 1 ? CarRacingEnv() : MultiCarRacingEnv(num_cars)
        difference = abs.(costs(env, backend, 2000; noise)() .- costs(env, nothing, 2000; noise)())
        # A few samples are so close to a limit, or so slow, that Float32 rounding decides on the penalty. More with a lot of noise.
        num_far = count(>(0.1), difference)
        ok = num_far <= (noise == 1 ? 5 : 100)
        @printf("Accuracy, %d car(s), noise x%-2d: median cost difference %.1e, %d of 2000 differ by more than 0.1: %s\n",
            num_cars, noise, median_of(difference), num_far, ok ? "PASS" : "FAIL")
        ok || error("The costs on this backend do not match those on the CPU.")
    end

    env = CarRacingEnv()
    println("\nTime of one control step (ms)")
    @printf("%-28s %12s %12s %9s\n", "", "CPU threads", "backend", "speedup")
    for (label, policy, num_samples, kw) in (
        ("MPPI 150 samples", GMPPI_Policy, 150, (;)),
        ("MPPI 1500 samples", GMPPI_Policy, 1500, (;)),
        ("MPPI 10000 samples", GMPPI_Policy, 10_000, (;)),
        ("CE 150 samples x 10", CEMPPI_Policy, 150, (; opt_its=10, Σ_est=:ss)),
        ("CE 1500 samples x 10", CEMPPI_Policy, 1500, (; opt_its=10, Σ_est=:ss)),
    )
        cpu = step_ms(env, policy, nothing, num_samples; kw...)
        gpu = step_ms(env, policy, backend, num_samples; kw...)
        @printf("%-28s %12.1f %12.1f %8.1fx\n", label, cpu, gpu, cpu / gpu)
    end
end

# The package was loaded with `@eval`, so its names are only visible in the latest world
Base.invokelatest(() -> main(getfield(Main, BACKEND)()))
