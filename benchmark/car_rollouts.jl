#=
Compare the car racing rollouts on a GPU with those on the CPU threads. See benchmark/README.md.

    julia --project=benchmark -t auto benchmark/car_rollouts.jl [metal|cuda|amdgpu|oneapi|cpu] [all|accuracy|timing]

The package of the GPU is added to the benchmark environment, not to MPOPIS. The report is also saved in
benchmark/results. The script exits with an error if an accuracy check fails.
=#
using Pkg
const BACKENDS = Dict(
    "metal" => (:Metal, :MetalBackend), "cuda" => (:CUDA, :CUDABackend),
    "amdgpu" => (:AMDGPU, :ROCBackend), "oneapi" => (:oneAPI, :oneAPIBackend), "cpu" => (nothing, :CPU),
)
const NAME = isempty(ARGS) ? (Sys.isapple() ? "metal" : "cuda") : lowercase(ARGS[1])
const PART = length(ARGS) < 2 ? "all" : lowercase(ARGS[2])
haskey(BACKENDS, NAME) || error("Unknown backend $NAME. Use one of $(join(sort(collect(keys(BACKENDS))), ", ")).")
PART in ("all", "accuracy", "timing") || error("Unknown part $PART. Use all, accuracy, or timing.")
const PACKAGE, BACKEND = BACKENDS[NAME]
Pkg.develop(path=dirname(@__DIR__))
PACKAGE === nothing || haskey(Pkg.project().dependencies, string(PACKAGE)) || Pkg.add(string(PACKAGE))

using MPOPIS
PACKAGE === nothing || @eval using $PACKAGE
using Dates
using Printf
using Random
const KA = MPOPIS.KernelAbstractions

const REPORT = IOBuffer()
report(args...) = (println(args...); flush(stdout); println(REPORT, args...))
median_of(x) = sort(vec(x))[(length(x)+1)÷2]

function device_name()
    NAME == "metal" && return string(Main.Metal.device().name)
    NAME == "cuda" && return string(Main.CUDA.name(Main.CUDA.device()))
    NAME == "amdgpu" && return string(Main.AMDGPU.device())
    NAME == "oneapi" && return string(Main.oneAPI.device())
    return "CPU"
end

#######################################
# Accuracy
#######################################
make_env(num_cars) = num_cars == 1 ? CarRacingEnv() : MultiCarRacingEnv(num_cars)

# The start line, or in a line of cars at 20 m/s a quarter of the way around the track
function make_env(num_cars, start)
    env = make_env(num_cars)
    start == "start line" && return env
    track = num_cars == 1 ? env.track : env.envs[1].track
    x, y = track.x, track.y
    i = length(x) ÷ 4
    state = Float64[]
    for _ in 1:num_cars
        append!(state, [x[i], y[i], atan(y[i+1] - y[i], x[i+1] - x[i]), 20, 0, 0, 0, 0])
        i₀ = i
        while hypot(x[i] - x[i₀], y[i] - y[i₀]) < 8 # Cars collide at 4 m
            i += 1
        end
    end
    MPOPIS.RLBase.reset!(env, state)
    return env
end

function costs_and_positions(env, num_cars, noise; kw...)
    pol = GMPPI_Policy(env; num_samples=2000, horizon=50, λ=10.0, U₀=zeros(2num_cars),
        cov_mat=repeat(noise * [0.0625, 0.1], num_cars), rng=MersenneTwister(1), log=true, kw...)
    costs = MPOPIS.calculate_trajectory_costs(pol, env)[1]
    columns = [8 * (i - 1) + j for i in 1:num_cars for j in 1:2]
    return costs, [t[:, columns] for t in pol.logger.trajectories]
end

function check_rollouts(backend)
    ok = true
    precisions = KA.supports_float64(backend) ? (Float32, Float64) : (Float32,)
    report("\n### Rollouts\n\nDifference from the default CPU rollouts in `Float64`, 2000 samples. A few samples are so close to a limit,",
        " or so slow, that\n`Float32` rounding decides on a penalty of 5000 or more.\n")
    report("| Cars | Start | Noise | Precision | Median cost | Median position (m) | Cost off by > 0.1 | Allowed | |")
    report("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for num_cars in 1:3, start in ("start line", "corner"), noise in (1, 25)
        env = make_env(num_cars, start)
        costs, positions = costs_and_positions(env, num_cars, noise)
        for T in precisions
            costs′, positions′ = costs_and_positions(env, num_cars, noise; backend, precision=T)
            difference = abs.(costs′ .- costs)
            distance = [maximum(abs, a .- b) for (a, b) in zip(positions′, positions)]
            num_far = count(!(<=(0.1)), difference) # Also counts NaN
            max_cost, max_far = T == Float64 ? (1e-6, 2) : (1e-2, noise == 1 ? 5 : 100)
            pass = median_of(difference) <= max_cost && median_of(distance) <= max_cost && num_far <= max_far
            ok &= pass
            report(@sprintf("| %d | %s | x%d | %s | %.1e | %.1e | %d | %d | %s |", num_cars, start, noise, T,
                median_of(difference), median_of(distance), num_far, max_far, pass ? "PASS" : "**FAIL**"))
        end
    end
    return ok
end

function check_policies(backend)
    ok = true
    report("\n### Policies\n\nLargest difference between the controls (-1 to 1) of one step, 1 car, 500 samples.\n")
    report("| Policy | Difference | Allowed | |\n| --- | --- | --- | --- |")
    for (label, policy, kw) in (
        ("MPPI", MPPI_Policy, (;)), ("GMPPI", GMPPI_Policy, (;)), ("i-MPPI", IMPPI_Policy, (; opt_its=3)),
        ("PMC", PMCMPPI_Policy, (; opt_its=3)), ("μ-AIS", μAISMPPI_Policy, (; opt_its=3)),
        ("μΣ-AIS", μΣAISMPPI_Policy, (; opt_its=3)), ("CE", CEMPPI_Policy, (; opt_its=3, Σ_est=:ss)),
        ("CMA", CMAMPPI_Policy, (; opt_its=3, σ=0.75)),
    )
        env = make_env(1, "corner")
        cpu, gpu = map((nothing, backend)) do b
            cov_mat = policy == MPPI_Policy ? [0.0625 0; 0 0.1] : [0.0625, 0.1]
            pol = policy(env; num_samples=500, horizon=50, λ=10.0, U₀=zeros(2), cov_mat, rng=MersenneTwister(1), backend=b, kw...)
            vec(pol(env))
        end
        difference = maximum(abs, gpu .- cpu)
        pass = difference <= 1e-2
        ok &= pass
        report(@sprintf("| %s | %.1e | %.0e | %s |", label, difference, 1e-2, pass ? "PASS" : "**FAIL**"))
    end
    return ok
end

#######################################
# Timing
#######################################
# Median of 3 to 9 runs in ms, stopping after about a second
function time_ms(f)
    f() # Compile
    times = Float64[]
    while length(times) < 3 || (length(times) < 9 && sum(times) < 1000)
        push!(times, 1000 * @elapsed f())
    end
    return median_of(times)
end

function time_steps(backend)
    report("\n## Timing\n\nMedian time of one control step (ms). `Rollouts` is the part of the backend time spent on the rollouts and the")
    report("copies to and from the device. The rest is sampling and the AIS updates, which stay on the CPU.\n")
    report("| Policy | Cars | Samples | CPU threads | Backend | Rollouts | Speedup |\n| --- | --- | --- | --- | --- | --- | --- |")
    ce = (; opt_its=10, Σ_est=:ss)
    for (label, policy, num_cars, all_samples, kw) in (
        ("MPPI", GMPPI_Policy, 1, (50, 100, 150, 300, 1500, 10_000, 50_000), (;)),
        ("MPPI", GMPPI_Policy, 3, (50, 150, 1500, 10_000), (;)),
        ("CE x 10", CEMPPI_Policy, 1, (50, 150, 1500), ce),
        ("CE x 10", CEMPPI_Policy, 3, (150, 1500), ce),
    )
        env = make_env(num_cars)
        for num_samples in all_samples
            cpu, gpu = map((nothing, backend)) do b
                policy(env; num_samples, horizon=50, λ=10.0, U₀=zeros(2num_cars), cov_mat=repeat([0.0625, 0.1], num_cars),
                    rng=MersenneTwister(1), backend=b, kw...)
            end
            V = 0.1 .* randn(MersenneTwister(1), 100num_cars, num_samples)
            iterations = get(kw, :opt_its, 1)
            rollouts = iterations * time_ms(() -> MPOPIS.rollout_costs!(gpu.params.rollouts, env, V, gpu.logger))
            cpu_ms, gpu_ms = time_ms(() -> cpu(env)), time_ms(() -> gpu(env))
            report(@sprintf("| %s | %d | %d | %.1f | %.1f | %.1f | %.1fx |", label, num_cars, num_samples, cpu_ms, gpu_ms,
                rollouts, cpu_ms / gpu_ms))
        end
    end
end

function main(backend)
    KA.functional(backend) === false && error("$PACKAGE is installed, but it cannot use a GPU here. Check the driver (e.g. `nvidia-smi`).")
    report("# Car racing rollouts on $(device_name())\n")
    report("- CPU: $(strip(Sys.cpu_info()[1].model)), $(Threads.nthreads()) Julia threads")
    version = PACKAGE === nothing ? "" : ", $PACKAGE $(pkgversion(getfield(Main, PACKAGE)))"
    report("- Julia $VERSION, KernelAbstractions $(pkgversion(KA))$version, $(Sys.KERNEL) $(Sys.ARCH)")
    commit = try readchomp(pipeline(`git -C $(@__DIR__) describe --always --dirty`; stderr=devnull)) catch; "unknown" end
    report("- MPOPIS commit $commit, $(Dates.format(now(), "yyyy-mm-dd HH:MM"))")

    ok = true
    if PART != "timing"
        report("\n## Accuracy")
        ok = check_rollouts(backend)
        ok &= check_policies(backend)
    end
    ok && PART != "accuracy" && time_steps(backend) # No timing of wrong results

    dir = mkpath(joinpath(@__DIR__, "results"))
    file = joinpath(dir, "$(NAME)_$(Dates.format(now(), "yyyymmdd_HHMMSS")).md")
    write(file, take!(REPORT))
    println("\nReport: $file")
    ok || error("The results on this backend do not match those on the CPU.")
end

# The package was loaded with `@eval`, so its names are only visible in the latest world
Base.invokelatest(() -> main(getfield(Main, BACKEND)()))
