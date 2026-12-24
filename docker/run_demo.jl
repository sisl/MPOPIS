# Headless MPOPIS replication demo (see Dockerfile header).
# Runs the authors' own simulate_* example functions with the parameters from the repository wiki and
# compares the summary lines with the paper (Fig. 2 MountainCar at 40 effective samples, Table II HalfCheetah-v4
# at 250 effective samples). A car racing lap is also checked, but only for regressions.
# Writes the results to results.csv in the output directory (see docker/record_results.py).
# Prints one "[demo] RESULT: PASS|FAIL" line and exits with status 1 on FAIL.
using MPOPIS
using Printf

envint(name, default) = parse(Int, get(ENV, name, string(default)))

const SEED = envint("SEED", 1)
const MC_TRIALS = envint("MC_TRIALS", 200)
const RUN_CAR = get(ENV, "RUN_CAR", "1") == "1"
const CAR_TRIALS = envint("CAR_TRIALS", 1)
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
    txt = replace(read(fname, String), r"\e\[\d*[A-Z]" => "")  # drop the progress bar's control codes
    print(txt)
    flush(stdout)
    row(key) = parse.(Float64, strip.(split(match(Regex("Trials\\s+$key:(.*)"), txt)[1], ':')))
    ave, sd = row("AVE"), row("STD")
    return (reward=ave[1], steps=ave[2], reward_std=sd[1], steps_std=sd[2], min=row("MIN"), max=row("MAX"),
        seconds=row("MED")[end])  # median, so that compilation in the first trial does not count
end

ci95(sd, n) = 1.96 * sd / sqrt(n)

# Rows of results.csv, one per environment and policy
results = NamedTuple[]
function add_result!(environment, policy, res; samples, ais_its, trials, num_steps, metric, paper=nothing)
    mean, sd = metric == "steps" ? (res.steps, res.steps_std) : (res.reward, res.reward_std)
    push!(results, (; environment, policy, samples, ais_its, trials, num_steps, seed=SEED, metric, mean,
        ci95=round(ci95(sd, trials), digits=2), paper, seconds_per_trial=res.seconds))
end

function python_version()
    try
        return MPOPIS.PyCall.pyimport("platform").python_version()
    catch
        return nothing
    end
end

function envpool_version()
    try
        return MPOPIS.PyCall.pyimport("importlib.metadata").version("envpool")
    catch  # not installed
        return nothing
    end
end

function write_results(fname, checks_passed)
    setup = (checks=checks_passed, julia=VERSION, python=python_version(), envpool=envpool_version(), arch=Sys.ARCH,
        cpu=strip(Sys.cpu_info()[1].model), threads=Threads.nthreads())
    field(x) = x === nothing || (x isa Real && isnan(x)) ? "" : replace(string(x), r"[,\"\r\n]" => " ")
    open(fname, "w") do io
        for (i, result) in enumerate(results)
            row = merge(result, setup)
            i == 1 && println(io, join(keys(row), ','))
            println(io, join(field.(values(row)), ','))
        end
    end
end

checks = Tuple{String,Bool}[]
println("[demo] output directory: ", OUTDIR)

# --- MountainCar (paper Fig. 2), 40 effective samples --------------------------------------------------------
# Paper values are the data behind Fig. 2. With 200 trials the standard error is 1 to 2 steps, depending on the policy.
const MC_TOL = 6
const MC_PAPER = [
    (:mppi, "MPPI", 93.34),
    (:pmcmppi, "PMC", 104.00),
    (:μaismppi, "μ-AIS", 88.88),
    (:μΣaismppi, "μΣ-AIS", 89.95),
    (:cemppi, "CE", 80.56),
    (:cmamppi, "CMA", 84.15),
]
println("[demo] MountainCar: MPPI 40 samples, MPOPI variants 20 samples x 2 AIS iterations, $MC_TRIALS trials each")
mc_steps = Dict{Symbol,Float64}()
for (policy, name, paper) in MC_PAPER
    num_samples = policy == :mppi ? 40 : 20
    res = run_captured("mc_$policy", simulate_mountaincar; policy_type=policy, num_trials=MC_TRIALS, num_steps=200,
        num_samples=num_samples, ais_its=2, horizon=15, λ=0.1, α=1.0, U₀=[0.0], cov_mat=[1.5],
        λ_ais=0.1, ce_elite_threshold=0.8, ce_Σ_est=:mle, cma_σ=0.5, cma_elite_threshold=0.8, seed=SEED)
    mc_steps[policy] = res.steps
    add_result!("MountainCar", name, res; samples=num_samples, ais_its=(policy == :mppi ? 1 : 2), trials=MC_TRIALS,
        num_steps=200, metric="steps", paper)
    @printf("[demo] MountainCar %s mean steps: %.2f ± %.2f (paper %.2f)\n",
        name, res.steps, ci95(res.steps_std, MC_TRIALS), paper)
    push!(checks, ("paper: MC $name mean steps within ±$MC_TOL of $paper", abs(res.steps - paper) <= MC_TOL))
end
push!(checks, ("paper: MC CE at least 5 steps fewer than MPPI", mc_steps[:cemppi] <= mc_steps[:mppi] - 5))
push!(checks, ("paper: MC CMA fewer steps than MPPI", mc_steps[:cmamppi] < mc_steps[:mppi]))

# --- Car racing, 1 car, 1 lap, 1500 effective samples ----------------------------------------------------------
# A regression check, not a paper result: laps took 484 to 487 steps with both MPPI and CE when this was written.
if RUN_CAR
    println("[demo] Car racing: MPOPI-CE 375 samples x 4 AIS iterations, 1 car, 1 lap, $CAR_TRIALS trial(s)")
    car = redirect_stderr(devnull) do  # hide the progress bar
        run_captured("car_cemppi", simulate_car_racing; policy_type=:cemppi, num_cars=1, laps=1, num_steps=1000,
            num_trials=CAR_TRIALS, num_samples=375, ais_its=4, horizon=50, λ=10.0, α=1.0,
            ce_elite_threshold=0.8, ce_Σ_est=:mle, seed=SEED)
    end
    add_result!("Car racing", "CE", car; samples=375, ais_its=4, trials=CAR_TRIALS, num_steps=1000, metric="steps")
    # Columns with 1 lap: reward, steps, reward/step, lap 1, mean V, max V, mean β, max β, β viol, T viol, time.
    # The lap column is 0 if the lap was not finished.
    push!(checks, ("regression: car finishes the lap in at most 500 steps", car.min[4] > 0 && car.max[4] <= 500))
    push!(checks, ("regression: car has no track or sideslip violations", car.max[9] == 0 && car.max[10] == 0))
end

# --- HalfCheetah-v4 (paper Table II), 250 effective samples -----------------------------------------------------
if RUN_HC
    println("[demo] HalfCheetah-v4: MPPI 250 samples vs MPOPI-CE 50 samples x 5 AIS iterations, ",
        "$HC_TRIALS trials x $HC_STEPS steps each")
    hc_common = (frame_skip=5, num_trials=HC_TRIALS, num_steps=HC_STEPS, horizon=50, λ=1.0, α=1.0, seed=SEED)
    hc_mppi = run_captured("hc_mppi_250", simulate_envpool_env, "HalfCheetah-v4";
        policy_type=:mppi, num_samples=250, hc_common...)
    hc_ce = run_captured("hc_cemppi_50x5", simulate_envpool_env, "HalfCheetah-v4";
        policy_type=:cemppi, num_samples=50, ais_its=5, ce_elite_threshold=0.8, ce_Σ_est=:ss, hc_common...)
    hc_result = (trials=HC_TRIALS, num_steps=HC_STEPS, metric="reward")
    add_result!("HalfCheetah-v4", "MPPI", hc_mppi; samples=250, ais_its=1, paper=(HC_STEPS == 250 ? 1554 : nothing), hc_result...)
    add_result!("HalfCheetah-v4", "CE", hc_ce; samples=50, ais_its=5, paper=(HC_STEPS == 250 ? 2154 : nothing), hc_result...)
    @printf("[demo] HalfCheetah-v4 total reward: MPPI(250)=%.0f ± %.0f (paper 1554 ± 224), CE(50x5)=%.0f ± %.0f (paper 2154 ± 223)\n",
        hc_mppi.reward, ci95(hc_mppi.reward_std, HC_TRIALS), hc_ce.reward, ci95(hc_ce.reward_std, HC_TRIALS))
    if HC_STEPS == 250
        push!(checks, ("paper: HC MPPI(250) mean reward within ±25% of 1554", 0.75 * 1554 <= hc_mppi.reward <= 1.25 * 1554))
        push!(checks, ("paper: HC CE(50x5) mean reward within ±25% of 2154", 0.75 * 2154 <= hc_ce.reward <= 1.25 * 2154))
    end
    push!(checks, ("paper: HC CE(50x5) mean reward > MPPI(250)", hc_ce.reward > hc_mppi.reward))
end

for (name, ok) in checks
    println("[demo] check: ", ok ? "PASS" : "FAIL", "  ", name)
end
npass = count(last, checks)
write_results(joinpath(OUTDIR, "results.csv"), "$npass/$(length(checks))")
println("[demo] RESULT: ", npass == length(checks) ? "PASS" : "FAIL", " ($npass/$(length(checks)) checks)")
exit(npass == length(checks) ? 0 : 1)
