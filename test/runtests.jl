using MPOPIS
using Test
using LinearAlgebra
using Random
using IntervalSets: ClosedInterval

import MPOPIS: RLBase

# A point that moves by `u` at each step, with a quadratic cost. It is also the example of a custom `RolloutModel`.
mutable struct PointEnv <: AbstractEnv
    state::Vector{Float64}
    weight::Float64
end
RLBase.state(env::PointEnv) = env.state
RLBase.action_space(::PointEnv) = ClosedInterval([-10.0, -10.0], [10.0, 10.0])
RLBase.reward(env::PointEnv) = -env.weight * ((env.state[1] - 1)^2 + 100 * (env.state[1] + env.state[2])^2)
(env::PointEnv)(a::Vector{Float64}) = (env.state = env.state + a; env)

struct PointModel{T} <: MPOPIS.RolloutModel
    weight::T
end
MPOPIS.state_size(::PointModel) = Val(2)
MPOPIS.control_size(::PointModel) = Val(2)
MPOPIS.model_step(::PointModel, x, u) = x + u
MPOPIS.stage_cost(m::PointModel, x) = (m.weight * ((x[1] - 1)^2 + 100 * (x[1] + x[2])^2), zero(m.weight))
MPOPIS.device_model(env::PointEnv, ::Type{T}) where {T} = PointModel{T}(env.weight)

# The costs do not depend on the direction of the samples, so there is nothing to adapt to
struct RandomCostEnv <: AbstractEnv
    state::Vector{Float64}
end
RLBase.state(env::RandomCostEnv) = env.state
RLBase.action_space(::RandomCostEnv) = ClosedInterval(fill(-1e3, 10), fill(1e3, 10))
RLBase.reward(env::RandomCostEnv) = sin(1e6 * sum(env.state))
(env::RandomCostEnv)(a::Vector{Float64}) = (env.state .+= a; env)

const POLICIES = (:gmppi, :mppi, :pmcmppi, :μaismppi, :μΣaismppi, :cemppi, :cmamppi)

# Run a simulate_* function and return the (reward, steps) printed for each trial
function run_trials(f; kwargs...)
    output = mktemp() do _, io
        redirect_stdout(() -> f(; kwargs...), io)
        seekstart(io)
        read(io, String)
    end
    rows = eachmatch(r"Trial +\d+: +(\S+) : +(\d+):", output)
    return [(reward=parse(Float64, r[1]), steps=parse(Int, r[2])) for r in rows]
end

@testset "MPOPIS" begin
    @testset "MountainCar $policy" for policy in POLICIES
        trials = run_trials(simulate_mountaincar; policy_type=policy, num_trials=2, num_samples=20, ais_its=3, seed=1)
        @test length(trials) == 2
        @test all(t -> t.reward > 0, trials) # Only positive if the car reached the goal
    end

    @testset "CartPole $policy" for policy in POLICIES
        trials = run_trials(simulate_cartpole; policy_type=policy, num_steps=10, ais_its=2, seed=1)
        @test length(trials) == 1
        @test trials[1].steps == 10
    end

    @testset "Car racing $policy, $num_cars car(s)" for policy in POLICIES, num_cars in (1, 2)
        trials = run_trials(simulate_car_racing; policy_type=policy, num_cars=num_cars, num_steps=5,
            num_samples=50, horizon=20, ais_its=2, seed=1)
        @test length(trials) == 1
        @test trials[1].steps == 5
        @test isfinite(trials[1].reward)
    end

    @testset "Same seed gives the same trials" begin
        mountaincar() = run_trials(simulate_mountaincar; num_trials=5, num_samples=20, ais_its=2, seed=1)
        @test mountaincar() == mountaincar()
        # Too few samples to balance the pole, so the number of steps depends on the initial state
        cartpole() = run_trials(simulate_cartpole; num_trials=10, policy_type=:mppi, num_samples=2, horizon=2, seed=1)
        @test length(unique(cartpole())) > 1
        @test cartpole() == cartpole()
    end

    @testset "Weights with weight_method=:CE" begin
        pol = GMPPI_Policy(PointEnv(zeros(2), 1.0); num_samples=10, horizon=3, U₀=zeros(2), cov_mat=ones(2),
            weight_method=:CE, elite_threshold=0.7, rng=MersenneTwister(1))
        costs = [5.0, 1, 9, 2, 8, 3, 7, 4, 6, 10]
        @test MPOPIS.compute_weights(pol.params.weight_method, costs) ≈ (costs .<= 3) ./ 3
        @test all(isfinite, pol(PointEnv(zeros(2), 1.0)))
    end

    @testset "Warm start" begin
        U₀ = collect(1.0:8.0)
        pol = GMPPI_Policy(PointEnv(zeros(2), 1.0); num_samples=10, horizon=4, U₀=U₀, cov_mat=ones(2))
        MPOPIS.get_controls_roll_U!(pol, collect(11.0:18.0))
        @test pol.U == [13, 14, 15, 16, 17, 18, 7, 8]
        MPOPIS.get_controls_roll_U!(pol, collect(21.0:28.0))
        @test pol.U == [23, 24, 25, 26, 27, 28, 7, 8]
        @test U₀ == pol.params.U₀ == 1:8
    end

    # Without a reward, the cost is only the control cost λ(1-α) U'Σ⁻¹(V-U)
    @testset "Control cost uses the nominal covariance: $policy" for policy in
        (GMPPI_Policy, IMPPI_Policy, CEMPPI_Policy, CMAMPPI_Policy, μAISMPPI_Policy, μΣAISMPPI_Policy, PMCMPPI_Policy, NESMPPI_Policy)
        kw = policy == GMPPI_Policy ? (;) : (; opt_its=4)
        env = PointEnv(zeros(2), 0.0)
        pol = policy(env; num_samples=100, horizon=3, λ=2.0, α=0.25, U₀=[0.5, -1.0], cov_mat=[0.5, 2.0], rng=MersenneTwister(1), kw...)
        U = copy(pol.U)
        cost, E, _ = MPOPIS.calculate_trajectory_costs(pol, env)
        @test cost ≈ 2.0 * 0.75 .* (E' * (pol.Σ \ U))
    end

    # The minimum is in a narrow valley, so the samples only get there if the covariance adapts to its shape
    @testset "CMA adapts the covariance, seed $seed" for seed in 1:5
        env = PointEnv(zeros(2), 1.0)
        pol = CMAMPPI_Policy(env; num_samples=100, horizon=1, λ=0.01, U₀=[-2.0, -2.0], cov_mat=[1.0, 1.0], opt_its=20,
            rng=MersenneTwister(seed))
        @test sum(pol.ws[1:pol.m_elite]) ≈ 1
        @test all(<=(0), pol.ws[pol.m_elite+1:end])
        cost, _, _ = MPOPIS.calculate_trajectory_costs(pol, env)
        @test sum(cost) / length(cost) < 1
    end

    @testset "CMA keeps the covariance if the costs are random" begin
        scale = map(1:10) do seed
            env = RandomCostEnv(zeros(10))
            pol = CMAMPPI_Policy(env; num_samples=100, horizon=1, U₀=zeros(10), cov_mat=ones(10), opt_its=20, rng=MersenneTwister(seed))
            _, E, _ = MPOPIS.calculate_trajectory_costs(pol, env)
            det(MPOPIS.cov(E')) ^ (1 / 10)
        end
        @test 0.5 < sum(scale) / length(scale) < 1.5
    end

    @testset "Rollouts on a backend, $num_cars car(s)" for num_cars in (1, 2, 3)
        env = num_cars == 1 ? CarRacingEnv(rng=MersenneTwister(1)) : MultiCarRacingEnv(num_cars, rng=MersenneTwister(1))
        kw = (; num_samples=200, horizon=50, λ=10.0, α=0.9, U₀=repeat([0.05, 0.2], num_cars), cov_mat=repeat([0.0625, 0.1], num_cars), log=true)
        # The second noise level also covers the samples that leave the track, slide, or crash
        for noise in (1, 25), policy in (MPPI_Policy, GMPPI_Policy)
            costs, logs = map((nothing, Float64, Float32)) do T
                backend = T === nothing ? (;) : (; backend=CPU(), precision=T)
                pol = policy(env; kw..., cov_mat=noise * kw.cov_mat, rng=MersenneTwister(1), backend...)
                MPOPIS.calculate_trajectory_costs(pol, env)[1], pol.logger.trajectories
            end |> r -> (first.(r), last.(r))
            @test costs[1] ≈ costs[2] rtol = 1e-9
            @test logs[1] ≈ logs[2] rtol = 1e-9
            # A sample next to a limit can be on the other side of it in Float32
            @test count(abs.(costs[1] .- costs[3]) .> 0.1) <= 5
        end
    end

    @testset "Car racing $policy on a backend" for policy in POLICIES
        trials = run_trials(simulate_car_racing; policy_type=policy, num_steps=5, num_samples=50, horizon=20, ais_its=2,
            seed=1, backend=CPU())
        cpu = run_trials(simulate_car_racing; policy_type=policy, num_steps=5, num_samples=50, horizon=20, ais_its=2, seed=1)
        @test trials[1].reward ≈ cpu[1].reward rtol = 1e-3
    end

    @testset "Custom model on a backend" begin
        env = PointEnv([0.5, 0.0], 2.0)
        costs = map((nothing, CPU())) do backend
            pol = CEMPPI_Policy(env; num_samples=50, horizon=4, U₀=zeros(2), cov_mat=ones(2), backend, precision=Float64, rng=MersenneTwister(1))
            MPOPIS.calculate_trajectory_costs(pol, env)[1]
        end
        @test costs[1] ≈ costs[2]
    end
end
