# ============================================================================
#  ilqr_mpc.jl -- Iterative LQR (iLQR) nonlinear MPC with log-barrier
#  obstacle avoidance for the 6-DoF quadrotor.
#
#  The discrete dynamics x_{k+1} = f(x_k, u_k) (RK4) are linearized about the
#  nominal trajectory to obtain (A_k, B_k). A backward Riccati pass computes
#  feedforward gains k_k and feedback gains K_k (with Levenberg–Marquardt
#  regularization on Q_uu), followed by an Armijo line-search forward rollout
#  that also accumulates smooth log-barrier penalties around 3D obstacles.
# ============================================================================

"""
    CylinderObstacle
A vertical cylindrical obstacle (slalom gate) in the world.
"""
struct CylinderObstacle{T}
    cx::T
    cy::T
    r::T
end

struct ILQRParams
    Q::Matrix{Float64}       # 12x12 stage state weight
    R::Matrix{Float64}       # 4x4 control weight
    Qf::Matrix{Float64}      # 12x12 terminal weight
    N::Int                   # horizon length
    dt::Float64
    max_iters::Int
    reg_min::Float64
    reg_factor::Float64
    reg_max::Float64
    barrier_w::Float64       # log-barrier weight
    barrier_range::Float64   # activation clearance
    obstacles::Vector{CylinderObstacle{Float64}}
    u_min::Float64
    u_max::Float64
    quad::QuadParams{Float64}
    verbose::Bool
end

function ILQRParams(; N=20, dt=0.05, Q=nothing, Qf=nothing,
                    R = nothing, max_iters=50, u_max=10.0,
                    obstacles=CylinderObstacle{Float64}[],
                    barrier_w=2.0, barrier_range=2.0,
                    quad=QuadParams(), verbose=false)
    Qs = Q === nothing ? Diagonal(vcat(zeros(3), zeros(3), fill(1.0, 3), fill(1.0, 3))) : Q
    Qfs = Qf === nothing ? Diagonal(vcat(fill(20.0, 3), fill(2.0, 3), fill(0.1, 3), fill(0.1, 3))) : Qf
    Rs = R === nothing ? 0.05 .* Matrix{Float64}(I, 4, 4) : R
    return ILQRParams(Matrix(Qs), Matrix(Rs), Matrix(Qfs), N, dt, max_iters,
                      1e-6, 10.0, 1e10, barrier_w, barrier_range,
                      obstacles, 0.0, u_max, quad, verbose)
end

# ---- log-barrier obstacle cost helpers -------------------------------------
function _clearance(p::AbstractVector, o::CylinderObstacle)
    d = sqrt((p[1] - o.cx)^2 + (p[2] - o.cy)^2)
    return d - o.r
end

# returns (penalty, grad 12, hess 12x12) contributions from all obstacles
function barrier_terms(x::AbstractVector, cp::ILQRParams)
    L = 0.0
    g = zeros(12); H = zeros(12, 12)
    for o in cp.obstacles
        dcl = _clearance(x, o)
        if dcl >= cp.barrier_range
            continue
        end
        dcl = max(dcl, 1e-4)
        rr = sqrt((x[1]-o.cx)^2 + (x[2]-o.cy)^2)
        rr = max(rr, 1e-4)
        n = SVector{2}((x[1]-o.cx)/rr, (x[2]-o.cy)/rr)
        L += cp.barrier_w * (log(cp.barrier_range) - log(dcl))
        a = -cp.barrier_w / dcl
        b = cp.barrier_w / (dcl * dcl)
        g[1] += a * n[1]; g[2] += a * n[2]
        # hessian: b*n*n' - a*(1/rr)*(I - n n')
        Hn = b .* (n * n') .- (a / rr) .* (Matrix{Float64}(I,2,2) .- n .* n')
        H[1:2, 1:2] .+= Hn
    end
    return L, g, H
end

# ---- iLQR -------------------------------------------------------------------
function solve_ilqr(x0::AbstractVector, ref::AbstractMatrix, cp::ILQRParams;
                    init_u=nothing, init_x=nothing)
    n, m = 12, 4
    N = cp.N
    # ---- initial nominal (warm-start from a previous MPC solution if given,
    #      otherwise a hover trim rollout so the linearization point is stable) ----
    hover = fill(cp.quad.m * cp.quad.g / 4, m)
    u_nom = zeros(m, N)
    for k in 1:N
        if init_u === nothing
            u_nom[:, k] .= hover[1]
        else
            u_nom[:, k] .= init_u[:, min(k, size(init_u, 2))]
        end
    end
    x_nom = zeros(n, N + 1)
    x_nom[:, 1] = x0
    for k in 1:N
        x_nom[:, k+1] = step(x_nom[:, k], u_nom[:, k], cp.dt, cp.quad)
    end

    λ = cp.reg_min
    cost_nom = _total_traj_cost(x0, x_nom, u_nom, ref, cp)
    best_u = copy(u_nom); best_x = copy(x_nom); best_cost = cost_nom
    if cp.verbose
        @info "iLQR init cost=$cost_nom"
    end

    for it in 1:cp.max_iters
        # --- backward pass with LM regularization -> gains ----
        Ks = [zeros(m, n) for _ in 1:N]
        kk = [zeros(m) for _ in 1:N]
        Vx = zeros(n); Vxx = zeros(n, n)
        # terminal cost
        err = best_x[:, N+1] - ref[:, N]
        Lb, gb, Hb = barrier_terms(best_x[:, N+1], cp)
        Vx = cp.Qf * err .+ gb
        Vxx = cp.Qf .+ Hb

        ok = false
        λloc = λ
        while !ok || λloc < cp.reg_max
            ok = true
            for k in N:-1:1
                xk = best_x[:, k]; uk = best_u[:, k]; xr = ref[:, k]
                A, B = quadrotor_linearize(xk, uk, cp.quad)
                _l, lx, lxx, lu, luu = _stage_cost_derivs(xk, xr, uk, cp)
                Qx = lx + A' * Vx
                Qu = lu + B' * Vx
                Qxx = lxx + A' * Vxx * A
                Quu = luu + B' * Vxx * B
                Qux = B' * Vxx * A
                Quu_reg = Quu + λloc * Matrix{Float64}(I, m, m)
                F = try
                    cholesky(Symmetric(Quu_reg))
                catch
                    nothing
                end
                if F === nothing
                    ok = false
                    λloc *= cp.reg_factor
                    break
                end
                K = F \ (-Qux)         # K = -Quu⁻¹ Qux
                kf = F \ (-Qu)         # k = -Quu⁻¹ Qu
                Ks[k] = K; kk[k] = kf
                Vx = Qx + K' * Qu
                Vxx = Qxx - K' * Quu * K
            end
            if ok; break; end
        end

        # --- forward line search (Armijo) ---
        ε = 1.0
        accepted = false
        while ε > 1e-5
            xu = zeros(n, N + 1); uu = zeros(m, N)
            xu[:, 1] = x0
            for k in 1:N
                K = Ks[k]; kf = kk[k]
                u = best_u[:, k] + ε * kf + K * (xu[:, k] - best_x[:, k])
                u = clamp.(u, cp.u_min, cp.u_max)
                uu[:, k] = u
                xu[:, k+1] = step(xu[:, k], u, cp.dt, cp.quad)
            end
            c = _total_traj_cost(x0, xu, uu, ref, cp)
            if c < best_cost
                best_x = xu; best_u = uu; best_cost = c
                accepted = true
                λ = max(λ / cp.reg_factor, cp.reg_min)
                if cp.verbose
                    @info "iLQR it=$(it) cost=$best_cost ε=$ε λ=$λ"
                end
                break
            end
            ε *= 0.5
        end
        if !accepted
            λ = min(λ * cp.reg_factor, cp.reg_max)
            if abs(best_cost - best_cost) < eps()
                # stall
            end
            if λ >= cp.reg_max
                break
            end
        end
        # convergence check on cost change not available; break on tiny moves
        if it > 1
            # (optional early exit)
        end
    end
    return best_u, best_x, best_cost
end

function _stage_cost_derivs(x, xr, u, cp::ILQRParams)
    err = x - xr
    du = u .- _trim_u(cp)          # pay for deviation from the hover trim
    Lb, gb, Hb = barrier_terms(x, cp)
    L = 0.5 * (err' * cp.Q * err) + 0.5 * (du' * cp.R * du) + Lb
    lx = cp.Q * err .+ gb
    lxx = cp.Q .+ Hb
    lu = cp.R * du
    luu = cp.R
    return L, lx, lxx, lu, luu
end

_trim_u(cp::ILQRParams) = fill(cp.quad.m * cp.quad.g / 4, 4)

function _total_traj_cost(x0, xseq, useq, ref, cp::ILQRParams)
    N = cp.N
    L = 0.0
    for k in 1:N
        L += _stage_cost(xseq[:, k], ref[:, k], useq[:, k], cp)
    end
    xt = xseq[:, N+1]; rt = ref[:, N]
    Lb, _, _ = barrier_terms(xt, cp)
    L += 0.5 * ((xt - rt)' * cp.Qf * (xt - rt)) + Lb
    return L
end

function _stage_cost(x, xr, u, cp::ILQRParams)
    _, lx, lxx, lu, luu = _stage_cost_derivs(x, xr, u, cp)
    err = x - xr
    du = u .- _trim_u(cp)
    Lb, _, _ = barrier_terms(x, cp)
    return 0.5 * (err' * cp.Q * err) + 0.5 * (du' * cp.R * du) + Lb
end
