using MPOPIS
using Test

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
end
