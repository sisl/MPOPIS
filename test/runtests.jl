using MPOPIS
using Test
using Random
using IntervalSets: ClosedInterval

import MPOPIS: RLBase

# A point that moves by `u` at each step, with a quadratic cost.
mutable struct PointEnv <: AbstractEnv
    state::Vector{Float64}
    weight::Float64
end
RLBase.state(env::PointEnv) = env.state
RLBase.action_space(::PointEnv) = ClosedInterval([-10.0, -10.0], [10.0, 10.0])
RLBase.reward(env::PointEnv) = -env.weight * ((env.state[1] - 1)^2 + 100 * (env.state[1] + env.state[2])^2)
(env::PointEnv)(a::Vector{Float64}) = (env.state = env.state + a; env)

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
end
