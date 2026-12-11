# ============================================================================
#  preintegration.jl -- On-manifold IMU preintegration (Forster et al. 2017)
#
#  High-rate noisy gyroscope / accelerometer samples (200 Hz) are integrated
#  between two keyframes (20 Hz) into the relative increments
#      ΔR (SO(3)), Δv (3), Δp (3)
#  together with their 9x9 noise covariance Σ and first-order bias Jacobians
#      J_ΔR^g = ∂ΔR/∂b_g,  J_Δv^g = ∂Δv/∂b_g,  J_Δv^a = ∂Δv/∂b_a,
#      J_Δp^g = ∂Δp/∂b_g,  J_Δp^a = ∂Δp/∂b_a.
#
#  The bias Jacobians let the optimizer update the biases during bundle
#  adjustment by linear correction without re-integrating the raw samples.
#  The preintegrated rotation Jacobian is expressed as a right perturbation:
#      ΔR(b + δb) ≈ ΔR(b) · Exp( (J_ΔR^g δb)^ ).
# ============================================================================

const GRAVITY = SVector{3}(0.0, 0.0, -9.81)

"""
    IMUPreint

Relative preintegration result between two keyframes.
"""
struct IMUPreint{T}
    ΔR::SMatrix{3,3,T}
    Δv::SVector{3,T}
    Δp::SVector{3,T}
    JΔRg::SMatrix{3,3,T}   # ∂ΔR / ∂b_g  (right-perturbation form, 3x3)
    JΔvg::SMatrix{3,3,T}   # ∂Δv / ∂b_g
    JΔva::SMatrix{3,3,T}   # ∂Δv / ∂b_a
    JΔpg::SMatrix{3,3,T}   # ∂Δp / ∂b_g
    JΔpa::SMatrix{3,3,T}   # ∂Δp / ∂b_a
    cov::SMatrix{9,9,T}    # covariance of (ΔR, Δv, Δp) body-frame errors
    Δt::T
end

"""
    preintegrate(gyro, accel, dt, bg, ba, η_g, η_a) -> IMUPreint

Integrate raw IMU samples `gyro` and `accel` (columns are 3-vectors sampled at
`dt` seconds) using the measured biases `bg`, `ba`. `η_g`, `η_a` are the
per-axis noise spectral densities used for covariance propagation.

Returns an `IMUPreint` carrying the relative increments, bias Jacobians and
covariance.
"""
function preintegrate(gyro::AbstractMatrix{T}, accel::AbstractMatrix{T}, dt::T,
                      bg::AbstractVector{T}, ba::AbstractVector{T},
                      η_g::T = T(0.001), η_a::T = T(0.01)) where {T}
    n = size(gyro, 2)
    ΔR = I3
    Δv = zero(SVector{3,T})
    Δp = zero(SVector{3,T})
    JΔRg = zero(I3)
    JΔvg = zero(I3)
    JΔva = zero(I3)
    JΔpg = zero(I3)
    JΔpa = zero(I3)
    Σ  = zero(SMatrix{9,9,T})
    Q  = SMatrix{6,6,T}(diagm(0 => T[η_g^2, η_g^2, η_g^2, η_a^2, η_a^2, η_a^2]))

    for k in 1:n
        ω = SVector{3,T}(gyro[1, k], gyro[2, k], gyro[3, k]) - bg
        a = SVector{3,T}(accel[1, k], accel[2, k], accel[3, k]) - ba

        θ = ω * dt
        δR = so3_exp(θ)
        Jrθ = so3_Jright_inv(θ)       # J_r^{-1} for θ
        Rka = ΔR * a                  # used in velocity / position updates
        ahat = hat(a)

        # ---- rotation increment update (right-perturbation bias Jacobian) ----
        ΔR = ΔR * δR
        JΔRg = δR' * JΔRg - Jrθ * dt
        # note: Jrθ * dt * δb is the first-order change of δR as a right
        # perturbation; accumulated through the conjugate of δR'.

        # ---- velocity increment + bias Jacobians ----
        JΔvg = JΔvg - ΔR * ahat * JΔRg * dt
        JΔva = JΔva - ΔR * dt
        Δv   = Δv + Rka * dt

        # ---- position increment + bias Jacobians ----
        JΔpg = JΔpg + JΔvg * dt - 0.5 * ΔR * ahat * JΔRg * dt^2
        JΔpa = JΔpa + JΔva * dt - 0.5 * ΔR * dt^2
        Δp   = Δp + Δv * dt + 0.5 * Rka * dt^2

        # ---- covariance propagation (body-frame error transition) ----
        A = _transition_matrix(ΔR, a, dt)
        B = _noise_matrix(ΔR, dt)
        Σ = A * Σ * A' + B * Q * B'
    end

    return IMUPreint(ΔR, Δv, Δp, JΔRg, JΔvg, JΔva, JΔpg, JΔpa, Σ, dt * n)
end

# 9x9 transition for the (ΔR, Δv, Δp) error vector, body-aligned.
function _transition_matrix(ΔR, a, dt)
    c = -ΔR * hat(a)
    c3 = c * dt
    c6 = 0.5 * c * dt^2
    A = Matrix{Float64}(I, 9, 9)
    A[4:6, 1:3] .= c3
    A[7:9, 1:3] .= c6
    A[7:9, 4:6] .= dt .* Matrix{Float64}(I, 3, 3)
    return SMatrix{9,9}(A)
end

# 9x6 noise coupling for (gyro-noise, accel-noise).
function _noise_matrix(ΔR, dt)
    Rdt  = ΔR * dt
    Rdt2 = 0.5 * ΔR * dt^2
    B = zeros(9, 6)
    B[1:3, 1:3] .= Rdt
    B[4:6, 4:6] .= Rdt
    B[7:9, 4:6] .= Rdt2
    return SMatrix{9,6}(B)
end

"""
    bias_correct(m::IMUPreint, δbg, δba) -> (ΔRc, Δvc, Δpc)

First-order bias correction of the preintegrated measurements, so that they
can be evaluated at `b + δb` without re-integrating the raw samples.
"""
function bias_correct(m::IMUPreint, δbg::AbstractVector, δba::AbstractVector)
    ΔRc = m.ΔR * so3_exp(SVector(m.JΔRg * δbg))
    Δvc = m.Δv + m.JΔvg * δbg + m.JΔva * δba
    Δpc = m.Δp + m.JΔpg * δbg + m.JΔpa * δba
    return ΔRc, Δvc, Δpc
end
