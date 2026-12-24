#=
Rollouts of all of the samples in parallel on any KernelAbstractions.jl backend: `MetalBackend()` (Metal.jl),
`CUDABackend()` (CUDA.jl), `ROCBackend()` (AMDGPU.jl), `oneAPIBackend()` (oneAPI.jl), or `CPU()`.

There is one kernel for all of the backends and all of the environments. To add an environment, define a
`RolloutModel` and these methods. They run on the GPU, so they must not allocate or use `Float64` literals.

    state_size(model) = Val(S)
    control_size(model) = Val(A)
    model_step(model, x::SVector{S,T}, u::SVector{A,T}) -> SVector{S,T}
    stage_cost(model, x::SVector{S,T}) -> (cost::T, penalty::T)

and, to connect it to the environment,

    device_model(env::MyEnv, ::Type{T}) -> model with numbers of type T

A model with arrays also needs `Adapt.@adapt_structure MyModel`, which moves them to the GPU.

The large penalties are separate from the cost because a `Float32` sum of both would lose the digits of the cost.
=#
abstract type RolloutModel end

function state_size end
function control_size end
function model_step end
function stage_cost end

function device_model(env::AbstractEnv, ::Type)
    error("$(nameof(typeof(env))) does not support `backend`. Define `MPOPIS.device_model` for it (see src/rollouts.jl).")
end

# Everything that a policy needs for its rollouts. The arrays are allocated once and reused at each step.
struct DeviceRollouts{T,B,M<:RolloutModel,V3,V1,TR}
    backend::B
    model::M
    host_controls::Array{T,3}   # control size x horizon x samples
    controls::V3
    costs::V1
    penalties::V1
    trajectories::TR            # state size x horizon x samples, or `nothing` without logging
end

function DeviceRollouts(env::AbstractEnv, backend::KernelAbstractions.Backend, ::Type{T},
    num_samples::Int, horizon::Int, log::Bool
) where {T<:AbstractFloat}
    if T == Float64 && !KernelAbstractions.supports_float64(backend)
        error("$(nameof(typeof(backend))) does not support Float64. Use `precision=Float32`.")
    end
    model = Adapt.adapt(backend, device_model(env, T))
    host_controls = Array{T}(undef, _val(control_size(model)), horizon, num_samples)
    controls = KernelAbstractions.allocate(backend, T, size(host_controls)...)
    costs = KernelAbstractions.allocate(backend, T, num_samples)
    penalties = KernelAbstractions.allocate(backend, T, num_samples)
    traj = log ? KernelAbstractions.allocate(backend, T, _val(state_size(model)), horizon, num_samples) : nothing
    return DeviceRollouts{T,typeof(backend),typeof(model),typeof(controls),typeof(costs),typeof(traj)}(
        backend, model, host_controls, controls, costs, penalties, traj)
end

_val(::Val{N}) where {N} = N

@inline _control(V, ::Val{A}, t, k) where {A} = SVector(ntuple(j -> @inbounds(V[j, t, k]), Val(A)))
@inline _log_state!(::Nothing, x, t, k) = nothing
@inline function _log_state!(trajectories, x, t, k)
    for i in eachindex(x)
        @inbounds trajectories[i, t, k] = x[i]
    end
    return nothing
end

@kernel function _rollout_kernel!(costs, penalties, trajectories, model, @Const(V), x₀, horizon)
    k = @index(Global, Linear)
    x = x₀
    cost = zero(eltype(x₀))
    penalty = zero(eltype(x₀))
    for t in 1:horizon
        x = model_step(model, x, _control(V, control_size(model), t, k))
        c, p = stage_cost(model, x)
        cost += c
        penalty += p
        _log_state!(trajectories, x, t, k)
    end
    @inbounds costs[k] = cost
    @inbounds penalties[k] = penalty
end

"""
    rollout_costs!(rollouts::DeviceRollouts, env, V, logger)
Costs of the control sequences in the columns of `V` (control size * horizon x samples), from the state of `env`.
The controls are limited to the action space.
"""
function rollout_costs!(rollouts::DeviceRollouts{T}, env::AbstractEnv, V::Matrix{Float64}, logger) where {T}
    as, horizon, num_samples = size(rollouts.host_controls)
    space = action_space(env)
    lower, upper = leftendpoint(space), rightendpoint(space)
    rollouts.host_controls .= clamp.(reshape(V, as, horizon, num_samples), lower, upper)
    copyto!(rollouts.controls, rollouts.host_controls)

    x₀ = SVector{_val(state_size(rollouts.model)),T}(state(env))
    _rollout_kernel!(rollouts.backend)(rollouts.costs, rollouts.penalties, rollouts.trajectories, rollouts.model,
        rollouts.controls, x₀, horizon; ndrange=num_samples)
    KernelAbstractions.synchronize(rollouts.backend)

    if rollouts.trajectories !== nothing
        trajectories = Array(rollouts.trajectories)
        for k ∈ 1:num_samples
            logger.trajectories[k] .= transpose(view(trajectories, :, :, k))
        end
    end
    return Float64.(Array(rollouts.costs)) .+ Float64.(Array(rollouts.penalties))
end

#######################################
# Car racing with N cars
#######################################
struct CarRacingModel{N,T,V<:AbstractVector{T}} <: RolloutModel
    params::NTuple{N,CarRacingEnvParams{T}}
    dt::T
    δt::T
    integration_steps::Int
    x′::V
    y′::V
    lane_width′::V
end

# Written out because the number of cars is a type parameter
function Adapt.adapt_structure(to, m::CarRacingModel{N,T}) where {N,T}
    x′, y′, lane_width′ = Adapt.adapt(to, m.x′), Adapt.adapt(to, m.y′), Adapt.adapt(to, m.lane_width′)
    return CarRacingModel{N,T,typeof(x′)}(m.params, m.dt, m.δt, m.integration_steps, x′, y′, lane_width′)
end

state_size(::CarRacingModel{N}) where {N} = Val(8N)
control_size(::CarRacingModel{N}) where {N} = Val(2N)

device_model(env::CarRacingEnv, ::Type{T}) where {T} = _car_racing_model((env,), T)
device_model(env::MultiCarRacingEnv, ::Type{T}) where {T} = _car_racing_model(Tuple(env.envs), T)

function _car_racing_model(envs::NTuple{N,CarRacingEnv}, ::Type{T}) where {N,T}
    params = map(envs) do env
        CarRacingEnvParams{T}((getfield(env.params, f) for f in fieldnames(CarRacingEnvParams))...)
    end
    env = envs[1] # The cars share the track and the time steps
    x′, y′, lane_width′ = Vector{T}(env.track.x′), Vector{T}(env.track.y′), Vector{T}(env.track.lane_width′)
    return CarRacingModel{N,T,Vector{T}}(params, env.dt, env.δt, round(Int, env.dt / env.δt), x′, y′, lane_width′)
end

@inline _car_state(x, i) = SVector(ntuple(j -> @inbounds(x[8*(i-1)+j]), Val(8)))

@inline function model_step(m::CarRacingModel{N}, x::SVector, u::SVector) where {N}
    cars = ntuple(i -> _car_step(m, @inbounds(m.params[i]), _car_state(x, i), @inbounds(u[2i-1]), @inbounds(u[2i])), Val(N))
    return vcat(cars...)
end

@inline function _tire_fy(α, μ, C_α, fzt, fxt)
    T = typeof(α)
    fy_max = sqrt(max((μ * fzt)^2 - fxt^2, T(1e-8)))
    ta = tan(α)
    if abs(α) < atan(3 * fy_max / C_α)
        return -C_α * ta + (C_α^2 / (3 * fy_max)) * abs(ta) * ta - ((C_α^3) / (27 * fy_max^2)) * ta^3
    else
        return -fy_max * sign(α)
    end
end

# Same equations as `_step!(::CarRacingEnv, a)`
@inline function _car_step(m::CarRacingModel{N,T}, p::CarRacingEnvParams{T}, s::SVector{8,T}, turn::T, pedal::T) where {N,T}
    x, y, Ψ, Vx, Vy, Ψ_dot, δ, _ = s
    δt = m.δt
    Δδ = turn * p.δ_max - δ
    Δδ_rate = min(abs(Δδ) / m.dt, p.δ_dot_max) * sign(Δδ)
    λ = pedal <= 0 ? p.λ_brake : p.λ_drive
    L = p.l_r + p.l_f
    g = T(9.81)

    for _ in 1:m.integration_steps
        δ += Δδ_rate * δt
        α_f = atan(Vy + p.l_f * Ψ_dot, Vx) - δ
        α_r = atan(Vy - p.l_r * Ψ_dot, Vx)
        fx_aero = (p.C_D0 + p.C_D1 * abs(Vx)) * sign(Vx)
        fx = p.Fx_max * max(pedal, zero(T)) + p.Fx_min * min(pedal, zero(T)) * sign(Vx)
        fxf = λ * fx
        fxr = (1 - λ) * fx
        fzf = (p.m * p.l_r * g - p.h_cm * fx) / L
        fzr = (p.m * p.l_f * g + p.h_cm * fx) / L
        fyf = _tire_fy(α_f, p.μ_f, p.C_αf, fzf, fxf)
        fyr = _tire_fy(α_r, p.μ_r, p.C_αr, fzr, fxr)

        sδ, cδ = sincos(δ)
        Ψ_ddot = (p.l_f * (fxf * sδ + fyf * cδ) - p.l_r * fyr) / p.Izz
        Vy_dot = (fyf * cδ + fxf * sδ + fyr) / p.m - Ψ_dot * Vx
        Vx_dot = (fxf * cδ - fyf * sδ + fxr - fx_aero) / p.m + Ψ_dot * Vy

        Ψ_dot += Ψ_ddot * δt
        Vx += Vx_dot * δt
        Vy += Vy_dot * δt
        Ψ += Ψ_dot * δt
        sΨ, cΨ = sincos(Ψ)
        Ψ = atan(sΨ, cΨ)
        x += (Vx * cΨ - Vy * sΨ) * δt
        y += (Vx * sΨ + Vy * cΨ) * δt
    end
    return SVector{8,T}(x, y, Ψ, Vx, Vy, Ψ_dot, δ, pedal)
end

# Distance from the center of the track and lane width there. Same as `within_track(track, pos)`
@inline function _track_distance(m::CarRacingModel{N,T}, x::T, y::T) where {N,T}
    n = length(m.x′)
    i = 1
    d_min = typemax(T)
    @inbounds for j in 1:n
        d = (m.x′[j] - x)^2 + (m.y′[j] - y)^2
        if d < d_min
            d_min = d
            i = j
        end
    end
    im1 = i == 1 ? n : i - 1
    ip1 = i == n ? 1 : i + 1
    @inbounds begin
        d_m1 = (m.x′[im1] - x)^2 + (m.y′[im1] - y)^2
        d_p1 = (m.x′[ip1] - x)^2 + (m.y′[ip1] - y)^2
        i2 = d_m1 <= d_p1 ? im1 : ip1
        Δx, Δy = m.x′[i2] - m.x′[i], m.y′[i2] - m.y′[i]
        s = ((x - m.x′[i]) * Δx + (y - m.y′[i]) * Δy) / (Δx^2 + Δy^2)
        dist = sqrt((m.x′[i] + s * Δx - x)^2 + (m.y′[i] + s * Δy - y)^2)
        return dist, m.lane_width′[i]
    end
end

# Same as `-reward(env)`
@inline function stage_cost(m::CarRacingModel{N,T}, x::SVector) where {N,T}
    cost = zero(T)
    penalty = zero(T)
    @inbounds for i in 1:N
        o = 8 * (i - 1)
        Vx, Vy = x[o+4], x[o+5]
        dist, lane_width = _track_distance(m, x[o+1], x[o+2])
        cost += dist - 2 * sqrt(Vx^2 + Vy^2)
        penalty += dist < lane_width ? zero(T) : T(1000000)
        penalty += abs(atan(Vy, Vx)) > m.params[i].β_limit ? T(5000) : zero(T)
        for j in (i+1):N
            q = 8 * (j - 1)
            Δd = sqrt((x[q+1] - x[o+1])^2 + (x[q+2] - x[o+2])^2)
            cost += Δd
            penalty += Δd <= 4 ? T(11000) : zero(T)
        end
    end
    return cost, penalty
end
