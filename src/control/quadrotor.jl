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
QuadParams(; m=1.0, J=(0.03,0.03,0.06), L=0.3, c=0.01, g=9.81) =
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

# --------------------------------------------------------------------------
# geometric (SE(3)) position/attitude controller
# --------------------------------------------------------------------------
# Solves the 4x4 mixer for rotor forces from desired thrust + torques.
const MIXER = [1.0 1 1 1; 1 0 -1 0; 0 1 0 -1; 1 -1 1 -1]
const MIXER_INV = inv(MIXER)

"""
    geometry_controller(x, goal, quad; gains, obstacles) -> SVector{4}

Standard cascaded SE(3) geometric controller: an outer PD loop produces a
desired inertial thrust vector (gravity-compensated), attitude inner loops
drive the body axis toward it, and a 4x4 mixer recovers the rotor thrusts.
Optionally an obstacle repulsion term is added to the desired acceleration.
"""
function geometry_controller(x::AbstractVector, goal::AbstractVector, quad::QuadParams;
                             kp_p=0.5, kd_p=1.1, kp_z=2.2, kd_z=2.6, kp_R=4.0, kd_R=2.5,
                             obstacles=CylinderObstacle{Float64}[],
                             barrier_w=2.0, barrier_range=0.6, barrier_power=2.0)
    R = state_R(x)
    p = SVector{3}(x[1], x[2], x[3])
    v = SVector{3}(x[7], x[8], x[9])
    ω = SVector{3}(x[10], x[11], x[12])
    g = quad.g; m = quad.m
    gup = SVector{3}(0.0, 0.0, g)
    e3 = SVector{3}(0.0, 0.0, 1.0)

    # outer PD on position/velocity: gentle horizontal, stiffer vertical so
    # the over-lift caused by the translate-then-tilt transient is damped out
    # quickly instead of letting altitude drift upward.
    a_des = SVector{3}(kp_p*(goal[1]-p[1]) - kd_p*v[1],
                       kp_p*(goal[2]-p[2]) - kd_p*v[2],
                       kp_z*(goal[3]-p[3]) - kd_z*v[3])

    # bounded, smooth horizontal obstacle repulsion: 0 at r+barrier_range,
    # rising smoothly to at most barrier_w [m/s^2] at the cylinder surface.
    # A gentle cap keeps the repulsion within the attitude authority so it
    # nudges the vehicle around a gate instead of throwing it sideways.
    for o in obstacles
        pxy = SVector{2}(p[1] - o.cx, p[2] - o.cy)
        d = norm(pxy)
        R_in = o.r + barrier_range
        if d < R_in
            dir = d < 1e-6 ? SVector{2}(1.0, 0.0) : pxy ./ d
            s = clamp(1.0 - d / R_in, 0.0, 1.0)      # 0 at outer range, 1 at core
            strength = barrier_w * s^barrier_power
            a_des = (a_des[1] + strength*dir[1],
                     a_des[2] + strength*dir[2],
                     a_des[3])
        end
    end
    a_des = SVector{3}(a_des...)

    # desired thrust direction and magnitude. T is the norm of the net
    # inertial force, which balances gravity *exactly* when attitude matches
    # the desired tilt, so altitude is not dragged upward during gentle
    # translation.
    aI = a_des .+ gup                            # desired net acceleration (inertial)
    z_b_des = aI ./ max(norm(aI), 1e-6)          # desired body +z direction
    T = m * norm(aI)
    T = clamp(T, quad.Tmin + 0.1, quad.Tmax)

    # desired attitude with z along z_b_des and level yaw (x horizontal)
    R_d = _attitude_from_z(z_b_des)

    # rotation error (body frame, standard geometric controller). This
    # asymmetric form distinguishes R→R_d from R_d→R so the feedback drives
    # the body toward R_d in both translation and leveling scenarios.
    eR = 0.5 .* vee(R_d' * R - R' * R_d)
    τ = -kp_R .* eR - kd_R .* ω

    # invert the mixer: [T; τx; τy; τz] -> [f1 f2 f3 f4]
    rhs = [T, τ[1]/quad.L, τ[2]/quad.L, τ[3]/quad.c]
    u = MIXER_INV * rhs
    clamp.(u, quad.Tmin, quad.Tmax)
end

# build a rotation with specified third column (body +z = z_des), keeping it
# upright (choose the x axis horizontal) so yaw stays ~ level.
function _attitude_from_z(z::SVector{3})
    z = z ./ max(norm(z), 1e-9)
    # pick a horizontal reference for x
    ref = abs(z[1]) < 0.9 ? SVector{3}(1.0, 0, 0) : SVector{3}(0.0, 1, 0)
    x_b = ref .- dot(ref, z) .* z
    x_b = x_b ./ max(norm(x_b), 1e-9)
    y_b = hat(z) * x_b
    # columns are the body basis vectors (column-major fill): [x_b | y_b | z]
    return SMatrix{3,3}(x_b[1], x_b[2], x_b[3],
                        y_b[1], y_b[2], y_b[3],
                        z[1], z[2], z[3])
end
