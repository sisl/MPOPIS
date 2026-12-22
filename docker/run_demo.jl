# Headless MPOPIS replication demo (see Dockerfile header).
# Runs the authors' own simulate_* example functions with the parameters from the repository wiki and
# compares the summary lines with the paper (Fig. 2 MountainCar at 40 effective samples, Table II HalfCheetah-v4
# at 250 effective samples). Prints one "[demo] RESULT: PASS|FAIL" line and exits with status 1 on FAIL.
using MPOPIS
using Printf

envint(name, default) = parse(Int, get(ENV, name, string(default)))

const SEED = envint("SEED", 1)
const MC_TRIALS = envint("MC_TRIALS", 200)
const HC_TRIALS = envint("HC_TRIALS", 5)  # paper: 10 (about 1 h per 5 trials of both policies on 3 CPUs)
const HC_STEPS = envint("HC_STEPS", 250)
const RUN_HC = get(ENV, "RUN_HC", "1") == "1"
const OUTDIR = get(ENV, "MPOPIS_OUT", mktempdir())

# Call an upstream simulate_* function, keep its printed summary in a file, echo it and parse the summary rows.
function run_captured(tag, f, args...; kwargs...)
    fname = joinpath(OUTDIR, tag * ".txt")
    open(fname, "w") do io
        redirect_stdout(io) do
            f(args...; kwargs...)
        end
    end
    txt = read(fname, String)
    print(txt)
    flush(stdout)
    row(key) = parse.(Float64, strip.(split(match(Regex("Trials\\s+$key:(.*)"), txt)[1], ':')[1:2]))
    ave = row("AVE")
    sd = row("STD")
    return (reward=ave[1], steps=ave[2], reward_std=sd[1], steps_std=sd[2])
end

ci95(sd, n) = 1.96 * sd / sqrt(n)

checks = Tuple{String,Bool}[]
println("[demo] output directory: ", OUTDIR)

# --- MountainCar (paper Fig. 2), 40 effective samples --------------------------------------------------------
println("[demo] MountainCar: MPPI 40 samples vs MPOPI-CE 20 samples x 2 AIS iterations, $MC_TRIALS trials each")
mc_common = (num_trials=MC_TRIALS, horizon=15, λ=0.1, α=1.0, U₀=[0.0], cov_mat=[1.5], seed=SEED)
mc_mppi = run_captured("mc_mppi_40", simulate_mountaincar; policy_type=:mppi, num_samples=40, mc_common...)
mc_ce = run_captured("mc_cemppi_20x2", simulate_mountaincar; policy_type=:cemppi, num_samples=20, ais_its=2,
    ce_elite_threshold=0.8, ce_Σ_est=:mle, mc_common...)
@printf("[demo] MountainCar mean steps: MPPI(40)=%.2f ± %.2f (paper Fig.2 ≈ 93.5), CE(20x2)=%.2f ± %.2f (paper ≈ 80.5)\n",
    mc_mppi.steps, ci95(mc_mppi.steps_std, MC_TRIALS), mc_ce.steps, ci95(mc_ce.steps_std, MC_TRIALS))
push!(checks, ("MC MPPI(40) mean steps in [88, 99]", 88 <= mc_mppi.steps <= 99))
push!(checks, ("MC CE(20x2) mean steps <= 85", mc_ce.steps <= 85))
push!(checks, ("MC CE(20x2) at least 5 steps fewer than MPPI(40)", mc_ce.steps <= mc_mppi.steps - 5))

# --- HalfCheetah-v4 (paper Table II), 250 effective samples -----------------------------------------------------
if RUN_HC
    println("[demo] HalfCheetah-v4: MPPI 250 samples vs MPOPI-CE 50 samples x 5 AIS iterations, ",
        "$HC_TRIALS trials x $HC_STEPS steps each")
    hc_common = (frame_skip=5, num_trials=HC_TRIALS, num_steps=HC_STEPS, horizon=50, λ=1.0, α=1.0, seed=SEED)
    hc_mppi = run_captured("hc_mppi_250", simulate_envpool_env, "HalfCheetah-v4";
        policy_type=:mppi, num_samples=250, hc_common...)
    hc_ce = run_captured("hc_cemppi_50x5", simulate_envpool_env, "HalfCheetah-v4";
        policy_type=:cemppi, num_samples=50, ais_its=5, ce_elite_threshold=0.8, ce_Σ_est=:ss, hc_common...)
    @printf("[demo] HalfCheetah-v4 total reward: MPPI(250)=%.0f ± %.0f (paper 1554 ± 224), CE(50x5)=%.0f ± %.0f (paper 2154 ± 223)\n",
        hc_mppi.reward, ci95(hc_mppi.reward_std, HC_TRIALS), hc_ce.reward, ci95(hc_ce.reward_std, HC_TRIALS))
    if HC_STEPS == 250
        push!(checks, ("HC MPPI(250) mean reward within ±25% of 1554", 0.75 * 1554 <= hc_mppi.reward <= 1.25 * 1554))
        push!(checks, ("HC CE(50x5) mean reward within ±25% of 2154", 0.75 * 2154 <= hc_ce.reward <= 1.25 * 2154))
    end
    push!(checks, ("HC CE(50x5) mean reward > MPPI(250)", hc_ce.reward > hc_mppi.reward))
end

for (name, ok) in checks
    println("[demo] check: ", ok ? "PASS" : "FAIL", "  ", name)
end
npass = count(last, checks)
println("[demo] RESULT: ", npass == length(checks) ? "PASS" : "FAIL", " ($npass/$(length(checks)) checks)")
exit(npass == length(checks) ? 0 : 1)
