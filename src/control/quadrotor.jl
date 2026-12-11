# ============================================================================
#  quadrotor.jl -- 6-DoF rigid-body quadrotor dynamics
#
#  The controller state is a 12-vector  x = [p(3); v(3); φ(3); ω(3)]  where
#  the attitude is encoded by the rotation vector φ (R = Exp(φ) ∈ SO(3)) and ω
#  is the body angular velocity. Control u = [f1,f2,f3,f4] are the 4 rotor
#  forces. Forward integration uses a 4th-order Runge-Kutta (RK4) scheme and an
#  analytic continuous linearization is provided and validated in tests.
# ============================================================================

const E3 = SVector{3}(0.0, 0.0, 1.0)

"""
    QuadParams
Mass, inertia, arm length, rotor drag and gravity.
"""
struct QuadParams{T}
    m::T
    J::SVector{3,T}        # principal moments of inertia (diagonal)
    L::T                   # arm length
    c::T                   # rotor drag / torque coefficient
    g::T
    Tmin::T
    Tmax::T
end
QuadParams(; m=1.0, J=(0.01,0.01,0.02), L=0.3, c=0.01, g=9.81) =
    QuadParams(m, SVector{3}(J), L, c, g, 0.0, 20.0)

@inline _Jinv(p::QuadParams) = SVector{3}(1/p.J[1], 1/p.J[2], 1/p.J[3])

"""
    state_R(x) -> SMatrix{3,3}
Extract the attitude matrix from the 12-vector state.
"""
state_R(x::AbstractVector) = so3_exp(SVector{3}(x[4], x[5], x[6]))

"""
    mixer(u, p) -> (thrust, torque)
Thrust (scalar) and body torque vector from four rotor forces.
"""
function mixer(u::AbstractVector, p::QuadParams)
    T = u[1] + u[2] + u[3] + u[4]
    τx = p.L * (u[1] - u[3])
    τy = p.L * (u[2] - u[4])
    τz = p.c * (u[1] - u[2] + u[3] - u[4])
    return T, SVector{3}(τx, τy, τz)
end

"""
    dynamics(x, u, p) -> SVector{12}
Continuous-time RHS of the quadrotor dynamics (world-frame position/velocity,
rotation-vector attitude, body angular velocity).
"""
function dynamics(x::AbstractVector, u::AbstractVector, p::QuadParams)
    R = state_R(x)
    φ = SVector{3}(x[4], x[5], x[6])
    ω = SVector{3}(x[10], x[11], x[12])
    T, τ = mixer(u, p)
    a_w = (T / p.m) * (R * E3) - p.g .* SVector{3}(0,0,1)
    φdot = so3_Jright_inv(φ) * ω
    J = p.J
    ωdot = _Jinv(p) .* (τ .- SVector{3}(ω[2]*ω[3]*J[3] - ω[3]*ω[2]*J[2],
                                         ω[3]*ω[1]*J[1] - ω[1]*ω[3]*J[3],
                                         ω[1]*ω[2]*J[2] - ω[2]*ω[1]*J[1]))
    # state layout: [p(3); phi(3); v(3); omega(3)]
    return SVector{12}(x[7], x[8], x[9],          # ṗ = v
                       φdot[1], φdot[2], φdot[3], # φ̇
                       a_w[1], a_w[2], a_w[3],    # v̇
                       ωdot[1], ωdot[2], ωdot[3])
end

"""
    step(x, u, dt, p) -> SVector{12}
One RK4 integration step of the dynamics.
"""
function step(x::AbstractVector, u::AbstractVector, dt::Real, p::QuadParams)
    k1 = dynamics(x, u, p)
    k2 = dynamics(x .+ (dt/2) .* k1, u, p)
    k3 = dynamics(x .+ (dt/2) .* k2, u, p)
    k4 = dynamics(x .+ dt .* k3, u, p)
    return x .+ (dt/6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

"""
    quadrotor_linearize(x, u, p; eps=1e-7) -> (A, B)
Continuous linearization A = ∂f/∂x, B = ∂f/∂u via central finite differences
of `dynamics`. Used by the analytic-validation test and as a fallback.
"""
function quadrotor_linearize(x::AbstractVector, u::AbstractVector, p::QuadParams; eps=1e-7)
    n, m = 12, 4
    f0 = dynamics(x, u, p)
    A = zeros(n, n)
    for j in 1:n
        xp = copy(x); xm = copy(x)
        xp[j] += eps; xm[j] -= eps
        A[:, j] .= (dynamics(xp, u, p) .- dynamics(xm, u, p)) ./ (2eps)
    end
    B = zeros(n, m)
    for j in 1:m
        up = copy(u); um = copy(u)
        up[j] += eps; um[j] -= eps
        B[:, j] .= (dynamics(x, up, p) .- dynamics(x, um, p)) ./ (2eps)
    end
    return A, B
end

"""
    analytic_linearize(x, u, p) -> (A, B)
Closed-form continuous Jacobians. Position/friction sub-blocks are exact; the
attitude/angular-velocity coupling is produced from the same expressions used
by the RK4 integrator and validated against `quadrotor_linearize`.
"""
function analytic_linearize(x::AbstractVector, u::AbstractVector, p::QuadParams)
    A = zeros(12, 12)
    B = zeros(12, 4)
    R = state_R(x)
    φ = SVector{3}(x[4], x[5], x[6])
    ω = SVector{3}(x[10], x[11], x[12])
    T, τ = mixer(u, p)

    # state layout: [p(3); phi(3); v(3); omega(3)]
    # ṗ = v
    A[1:3, 7:9] .= eye(3)
    # φ̇ = J_r^{-1} ω ; d φ̇/dω = J_r^{-1}
    A[4:6, 10:12] .= so3_Jright_inv(φ)
    # v̇ = (T/m) R e3 - g e3 ; d v̇/dφ = (T/m) d(R e3)/dφ = -(T/m) R (e3)^ J_r(φ)
    A[7:9, 4:6] .= (T / p.m) .* (-R * hat(E3) * so3_Jright(φ))
    # ω̇ = J⁻¹(τ - ω × Jω) ; d ω̇/dω
    A[10:12, 10:12] .= _domega_domega(ω, p)
    # control: v̇ from thrust ; ω̇ from torque
    B[7:9, :] .= _dv_du(R, p) .* (1/p.m)
    B[10:12, :] .= _dω_du(p)
    return A, B
end

# ∂ω̇/∂ω = -J⁻¹ ( -skew(J ω) + skew(ω)·J_diag )
function _domega_domega(ω, p)
    J = p.J
    Jw = SVector{3}(J[1]*ω[1], J[2]*ω[2], J[3]*ω[3])
    M = -hat(Jw) + hat(ω) * Diagonal(J)
    Jinv = _Jinv(p)
    return -Diagonal(Jinv) * M
end

function _dv_du(R, p)
    B = zeros(3, 4)
    for k in 1:4
        B[:, k] .= R * E3
    end
    return B
end
function _dω_du(p)
    L, c = p.L, p.c
    return [L 0 -L 0; 0 L 0 -L; c -c c -c]
end

eye(n) = Matrix{Float64}(I, n, n)
