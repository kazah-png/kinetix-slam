# ============================================================================
#  optimizer.jl -- Sparse Levenberg–Marquardt with Schur-complement margin-
#  alization of 3D landmarks.
#
#  The normal equations
#       [H_PP  H_PL ;  H_PLᵀ  H_LL ] [δP; δL] = -[g_P; g_L]
#  are solved by eliminating the landmarks first. Because a landmark only
#  couples to itself and the poses observing it, H_LL is block-diagonal with
#  3x3 blocks, so the Schur complement
#       R = H_PP - H_PL H_LL⁻¹ H_PLᵀ
#  is formed in O(M) time (one 3x3 inverse per landmark). The reduced pose
#  system is solved with a sparse Cholesky factorization and the landmark
#  increments are recovered by back-substitution.
# ============================================================================

"""
    total_cost(graph, T_prior, v_prior, bg_prior, ba_prior) -> Float64

Evaluate the full nonlinear least-squares objective for line-search control.
"""
function total_cost(g::FactorGraph, T_prior, v_prior, bg_prior, ba_prior)
    N = length(g.keyframes)
    M = length(g.lms)
    L = 0.0
    # prior
    r0 = prior_residual(g.keyframes[1], T_prior, v_prior, bg_prior, ba_prior)
    w0 = vcat(fill(g.prior_pose_info, 6), fill(g.prior_vel_info, 3),
              fill(g.prior_bias_info, 3), fill(g.prior_bias_info, 3))
    L += sum((r0 .^ 2) .* w0)
    # IMU factors
    for f in g.imu_factors
        KFi = g.keyframes[f.i]; KFj = g.keyframes[f.j]
        r = imu_residual(KFi, KFj, f.preint, g.gravity)
        W = inv(f.preint.cov .+ g.imu_info_floor .* Matrix{Float64}(I, 9, 9))
        L += r' * W * r
    end
    # bias random walk
    wb = g.bias_rw_info
    for f in g.imu_factors
        rb = bias_rw_residual(g.keyframes[f.i], g.keyframes[f.j])
        L += wb * sum(rb .^ 2)
    end
    # visual (Huber)
    for f in g.visual_factors
        r = visual_residual(g.lms[f.l], f.uv, g.keyframes[f.k].T, g.cam)
        if any(isnan, r) || any(isinf, r)
            L += 1e9
            continue
        end
        s = sqrt(r[1]^2 + r[2]^2)
        huber = s <= g.huber_delta ? 0.5 * s^2 : g.huber_delta * (s - 0.5 * g.huber_delta)
        L += g.visual_info * huber
    end
    return L
end

# ---------------------------------------------------------------------------
# Normal-equation assembly (linearization point = current states)
# ---------------------------------------------------------------------------
struct NormalEquations
    HPP::Matrix{Float64}
    gP::Vector{Float64}
    hmll::Vector{SMatrix{3,3,Float64,9}}
    gL::Vector{Float64}
    couple::Vector{Vector{Tuple{Int,SMatrix{6,3,Float64,18}}}}  # per-landmark coupling
    N::Int
    M::Int
end

function assemble_normal(g::FactorGraph, T_prior, v_prior, bg_prior, ba_prior)
    N = length(g.keyframes)
    M = length(g.lms)
    dp = 15 * N
    HPP = zeros(dp, dp)
    gP = zeros(dp)
    hmll = fill(zero(SMatrix{3,3}), M)
    gL = zeros(3 * M)
    couple = [Tuple{Int,SMatrix{6,3}}[] for _ in 1:M]

    # ---- prior (anchor keyframe 1, index 0) ----
    KF1 = g.keyframes[1]
    r0 = prior_residual(KF1, T_prior, v_prior, bg_prior, ba_prior)
    ξ = SVector{6}(r0[1:6])
    J0 = zeros(15, 15)
    J0[1:6, 1:6] .= se3_Jright(ξ)
    J0[7:9, 7:9] .= I3
    J0[10:12, 10:12] .= I3
    J0[13:15, 13:15] .= I3
    W0 = Diagonal(vcat(fill(g.prior_pose_info, 6), fill(g.prior_vel_info, 3),
                       fill(g.prior_bias_info, 3), fill(g.prior_bias_info, 3)))
    HPP[1:15, 1:15] .+= J0' * W0 * J0
    gP[1:15] .+= J0' * (W0 * r0)

    # ---- IMU preintegration factors ----
    for f in g.imu_factors
        KFi = g.keyframes[f.i]; KFj = g.keyframes[f.j]
        r = imu_residual(KFi, KFj, f.preint, g.gravity)
        W = inv(f.preint.cov .+ g.imu_info_floor .* Matrix{Float64}(I, 9, 9))
        W = (W + W') / 2
        Ji, Jj = imu_jacobians(KFi, KFj, f.preint, g.gravity)
        oi = 15 * (f.i - 1); oj = 15 * (f.j - 1)
        HPP[oi+1:oi+15, oi+1:oi+15] .+= Ji' * W * Ji
        HPP[oj+1:oj+15, oj+1:oj+15] .+= Jj' * W * Jj
        HPP[oi+1:oi+15, oj+1:oj+15] .+= Ji' * W * Jj
        HPP[oj+1:oj+15, oi+1:oi+15] .+= Jj' * W * Ji
        gP[oi+1:oi+15] .+= Ji' * (W * r)
        gP[oj+1:oj+15] .+= Jj' * (W * r)

        # ---- bias random-walk factor on the same edge ----
        rb = bias_rw_residual(KFi, KFj)
        Jbi = zeros(6, 15); Jbj = zeros(6, 15)
        Jbi[1:3, 10:12] .= -I3; Jbi[4:6, 13:15] .= -I3
        Jbj[1:3, 10:12] .=  I3; Jbj[4:6, 13:15] .=  I3
        Wb = g.bias_rw_info .* Matrix{Float64}(I, 6, 6)
        HPP[oi+1:oi+15, oi+1:oi+15] .+= Jbi' * Wb * Jbi
        HPP[oj+1:oj+15, oj+1:oj+15] .+= Jbj' * Wb * Jbj
        HPP[oi+1:oi+15, oj+1:oj+15] .+= Jbi' * Wb * Jbj
        HPP[oj+1:oj+15, oi+1:oi+15] .+= Jbj' * Wb * Jbi
        gP[oi+1:oi+15] .+= Jbi' * (Wb * rb)
        gP[oj+1:oj+15] .+= Jbj' * (Wb * rb)
    end

    # ---- visual reprojection factors ----
    for f in g.visual_factors
        T = g.keyframes[f.k].T
        pl = g.lms[f.l]
        rv = visual_residual(pl, f.uv, T, g.cam)
        any(isnan, rv) && any(isinf, rv) && continue
        Jp, Jl = reproj_jacobians(pl, T, g.cam)
        any(isnan, Jp) && continue
        s = sqrt(rv[1]^2 + rv[2]^2)
        w = s <= g.huber_delta ? 1.0 : g.huber_delta / s
        W = g.visual_info .* Matrix{Float64}(I, 2, 2) .* w
        ok = 15 * (f.k - 1)
        # r = obs - project, so the true Jacobian is J = -Jp (resp. -Jl);
        # the Hessians JᵀWJ are sign-invariant but the gradients JᵀWr are not.
        Jp6 = Jp                       # 2x6 pose Jacobian (ξ columns 1..6)
        HPP[ok+1:ok+6, ok+1:ok+6] .+= Jp6' * W * Jp6
        gP[ok+1:ok+6] .+= -Jp6' * (W * rv)
        hmll[f.l] = hmll[f.l] + (Jl' * W * Jl)
        gL[3*(f.l-1)+1:3*f.l] .+= -Jl' * (W * rv)
        push!(couple[f.l], (f.k, Jp6' * W * Jl))
    end

    return NormalEquations(HPP, gP, hmll, gL, couple, N, M)
end

# ---------------------------------------------------------------------------
# LM step: Schur-eliminate landmarks and solve the reduced pose system.
# ---------------------------------------------------------------------------
function lm_step(n::NormalEquations, λ::Float64)
    dp = 15 * n.N
    invblk = [zero(SMatrix{3,3}) for _ in 1:n.M]
    for l in 1:n.M
        Hl = n.hmll[l]
        d = λ * max(Hl[1,1], Hl[2,2], Hl[3,3], 0.0)
        Hd = Hl + (d + 1e-6) .* I3
        invblk[l] = inv(lu(Hd))
    end
    # reduced pose system (LM damping + small absolute floor so rank-deficient
    # subsystems, e.g. velocity/bias free dofs, remain solvable)
    Rd = copy(n.HPP)
    dbase = 0.0
    for i in 1:dp
        v = max(abs(n.HPP[i, i]), 0.0)
        dbase = max(dbase, v)
    end
    floor_ = 1e-4 * max(dbase, 1.0)
    for i in 1:dp
        Rd[i, i] += λ * max(abs(n.HPP[i, i]), 0.0) + floor_
    end
    rP = copy(n.gP)
    # apply Schur complements
    for l in 1:n.M
        iH = invblk[l]
        iHgL = iH * n.gL[3*(l-1)+1:3*l]
        for (k, C) in n.couple[l]
            ok = 15 * (k - 1)
            # pose self coupling
            Rd[ok+1:ok+6, ok+1:ok+6] .-= C * iH * C'
            rP[ok+1:ok+6] .-= C * iHgL
        end
        # cross pose couplings for the same landmark
        cl = n.couple[l]
        for a in 1:length(cl)
            for b in a+1:length(cl)
                (ka, Ca) = cl[a]; (kb, Cb) = cl[b]
                oka = 15 * (ka - 1); okb = 15 * (kb - 1)
                Cab = Ca * iH * Cb'
                Rd[oka+1:oka+6, okb+1:okb+6] .-= Cab
                Rd[okb+1:okb+6, oka+1:oka+6] .-= Cab'
            end
        end
    end
    # solve reduced pose system with sparse Cholesky (robust fallback)
    Rs = sparse(Rd + Rd') / 2
    ρ = 0.0
    F = nothing
    while F === nothing
        try
            F = cholesky(Symmetric(Rs + ρ * sparse(Matrix{Float64}(I, dp, dp))))
        catch
            ρ = ρ <= 0 ? 1e-3 * max(dbase, 1.0) : 10 * ρ
            if ρ > 1e12; error("reduced pose system not solvable"); end
        end
    end
    δP = F \ (-rP)     # solve R δP = -rP
    # recover landmarks
    δL = zeros(3 * n.M)
    for l in 1:n.M
        iH = invblk[l]
        acc = n.gL[3*(l-1)+1:3*l]
        for (k, C) in n.couple[l]
            ok = 15 * (k - 1)
            acc = acc + C' * δP[ok+1:ok+6]
        end
        δL[3*(l-1)+1:3*l] .= -iH * acc
    end
    return δP, δL
end

"""
    optimize(graph::FactorGraph; kwargs...) -> FactorGraph

Sparse Levenberg–Marquardt with Schur-complement marginalization. Mutates the
states *in place of a worker copy* and returns the refined graph.
"""
function optimize(g::FactorGraph; max_iters=40, tol=1e-9, init_λ=1e-4, verbose=false)
    T_prior = g.keyframes[1].T
    v_prior = g.keyframes[1].v
    bg_prior = g.keyframes[1].bg
    ba_prior = g.keyframes[1].ba

    # work on copies so callers keep the original graph object stable
    keyframes = copy(g.keyframes)
    lms = copy(g.lms)
    gw = FactorGraph(keyframes, lms, g.imu_factors, g.visual_factors, g.cam,
                     g.prior_pose_info, g.prior_vel_info, g.prior_bias_info,
                     g.imu_info_floor, g.visual_info, g.huber_delta,
                     g.bias_rw_info, g.gravity)

    cost0 = total_cost(gw, T_prior, v_prior, bg_prior, ba_prior)
    λ = init_λ
    best_cost = cost0
    for it in 1:max_iters
        ne = assemble_normal(gw, T_prior, v_prior, bg_prior, ba_prior)
        accepted = false
        for _ in 1:12
            δP, δL = lm_step(ne, λ)
            # candidate update
            trial_kf = copy(gw.keyframes)
            trial_lm = copy(gw.lms)
            for i in 1:length(trial_kf)
                o = 15 * (i - 1)
                ξi = δP[o+1:o+6]
                trial_kf[i] = KeyframeState(
                    trial_kf[i].T * se3_exp(ξi),
                    S3(trial_kf[i].v + δP[o+7:o+9]),
                    S3(trial_kf[i].bg + δP[o+10:o+12]),
                    S3(trial_kf[i].ba + δP[o+13:o+15]))
            end
            for l in 1:length(trial_lm)
                δ = δL[3*(l-1)+1:3*l]
                trial_lm[l] = S3(trial_lm[l] + δ)
            end
            gw2 = FactorGraph(trial_kf, trial_lm, gw.imu_factors, gw.visual_factors,
                              gw.cam, gw.prior_pose_info, gw.prior_vel_info,
                              gw.prior_bias_info, gw.imu_info_floor, gw.visual_info,
                              gw.huber_delta, gw.bias_rw_info, gw.gravity)
            c = total_cost(gw2, T_prior, v_prior, bg_prior, ba_prior)
            if c < best_cost
                gw = gw2
                best_cost = c
                λ = max(λ * 0.1, 1e-10)
                accepted = true
                break
            else
                λ *= 5.0
            end
        end
        if !accepted
            break
        end
        if verbose
            @info "LM iter $it cost=$best_cost λ=$λ"
        end
    end
    return gw
end

"""
    absolute_trajectory_error(graph, T_gt::Vector) -> Float64

RMSE over recovered vs ground-truth translations (ATE). Requires the gauge to
be anchored by the prior (keyframe 1 aligned to the reference frame).
"""
function absolute_trajectory_error(g::FactorGraph, T_gt::Vector{<:AbstractMatrix})
    n = length(g.keyframes)
    sq = 0.0
    for i in 1:n
        d = se3_translation(g.keyframes[i].T) - se3_translation(T_gt[i])
        sq += d[1]^2 + d[2]^2 + d[3]^2
    end
    return sqrt(sq / n)
end
