# ============================================================================
#  factor_graph.jl -- Sparse nonlinear least-squares factor graph
#
#  The MAP objective
#     min_X ||r0||_Σ0² + Σ ij ||r_IMU(xi,xj)||_Σ² + Σ il ρ_Huber(||r_C(pi,pl)||²)
#  is assembled from PRIOR, IMU-PREINTEGRATION and VISUAL-REPROJECTION factors.
#
#  A keyframe carries the 15-DoF agent state (T, v, bg, ba). A landmark is a
#  3-DoF world point. Factor residual and Jacobian sub-blocks live here so the
#  optimizer (optimizer.jl) only assembles the sparse normal equations.
# ============================================================================

const S3 = SVector{3,Float64}

"""
    KeyframeState

Full agent state at a keyframe: pose T_wb (SE3, world-from-body), velocity v,
gyro bias bg and accelerometer bias ba.
"""
struct KeyframeState{T}
    T::SMatrix{4,4,T}
    v::SVector{3,T}
    bg::SVector{3,T}
    ba::SVector{3,T}
end

struct VisualFactor{T}
    k::Int
    l::Int
    uv::SVector{2,T}
end

struct IMUFactor{T}
    i::Int
    j::Int
    preint::IMUPreint{T}
end

"""
    FactorGraph

Container with keyframe states, landmarks, the factor lists and measurement /
noise scaling used to build the information matrices of each factor family.
"""
struct FactorGraph{T}
    keyframes::Vector{KeyframeState{T}}
    lms::Vector{SVector{3,T}}
    imu_factors::Vector{IMUFactor{T}}
    visual_factors::Vector{VisualFactor{T}}
    cam::PinholeCamera{T}
    prior_pose_info::T          # info for the 6-DoF pose sub-block of the prior
    prior_vel_info::T           # info for the velocity sub-block of the prior
    prior_bias_info::T          # info for the bias sub-block of the prior
    imu_info_floor::T           # additive floor to IMU information
    visual_info::T              # info of a visual measurement (1/sigma_pix^2)
    huber_delta::T              # robust loss threshold (px)
    bias_rw_info::T             # info of the bias random-walk factor
    gravity::SVector{3,T}
end

"""
    imu_residual(KFi, KFj, preint, gravity) -> SVector{9,Float64}

On-manifold IMU preintegration residual between two keyframes (Forster).
"""
function imu_residual(KFi::KeyframeState, KFj::KeyframeState, preint::IMUPreint, gravity::S3=GRAVITY)
    Ri = se3_rotation(KFi.T); t_i = se3_translation(KFi.T)
    Rj = se3_rotation(KFj.T)
    Δt = preint.Δt
    # biases of node i are optimization variables; the raw preintegration was
    # computed at the reference bias (zero). Correct it linearly.
    ΔRc, Δvc, Δpc = bias_correct(preint, KFi.bg, KFi.ba)

    rR = so3_log(ΔRc' * Ri' * Rj)
    rv = Ri' * (KFj.v - KFi.v - gravity .* Δt) - Δvc
    rp = Ri' * (se3_translation(KFj.T) - t_i - KFi.v .* Δt - 0.5 .* gravity .* Δt^2) - Δpc
    return SVector{9}(rR[1], rR[2], rR[3], rv[1], rv[2], rv[3], rp[1], rp[2], rp[3])
end

"""
    imu_jacobians(KFi, KFj, preint, gravity) -> NamedTuple

Analytical 9x(15) Jacobians for the IMU factor wrt (ξ_i,v_i,bg_i,ba_i) and
(ξ_j,v_j,bg_j,ba_j). Derived in docs/VIO_AND_MPC.md.
"""
function imu_jacobians(KFi::KeyframeState, KFj::KeyframeState, preint::IMUPreint, gravity::S3=GRAVITY)
    Ri = se3_rotation(KFi.T); t_i = se3_translation(KFi.T)
    Rj = se3_rotation(KFj.T)
    Δt = preint.Δt
    ΔR = preint.ΔR; JΔRg = preint.JΔRg
    JΔvg = preint.JΔvg; JΔva = preint.JΔva
    JΔpg = preint.JΔpg; JΔpa = preint.JΔpa

    rR = so3_log(ΔR' * Ri' * Rj)
    Jr = so3_Jright(rR)                 # J_r(residual)
    M = Ri' * Rj                         # R_i^T R_j

    # --- rotation residual ---
    J_r_Ri = -Jr * Rj' * Ri              # 3x3 wrt ξ_i rotation
    J_r_Rj =  Jr                          # 3x3 wrt ξ_j rotation
    A0 = ΔR' * Ri' * Rj
    J_r_bgi = -Jr * A0' * JΔRg           # wrt bg_i (3x3)

    # --- velocity residual ---
    rv_arg = KFj.v - KFi.v - gravity .* Δt
    J_v_phi_i =  hat(Ri' * rv_arg)
    J_v_vi   = -Ri'
    J_v_vj   =  Ri'
    J_v_bgi  = -JΔvg
    J_v_bai  = -JΔva

    # --- position residual ---
    rp_arg = se3_translation(KFj.T) - t_i - KFi.v .* Δt - 0.5 .* gravity .* Δt^2
    J_p_phi_i =  hat(Ri' * rp_arg)
    # right-perturbation: T Exp(ρ) shifts the translation by R·ρ, so the
    # Jacobian w.r.t. the local translation coordinate ρ absorbs an R factor.
    J_p_pi =  (-I3) * Ri' * Ri          # = -I
    J_p_pj =   Ri' * Rj
    J_p_vi = -Ri' * Δt
    J_p_bgi = -JΔpg
    J_p_bai = -JΔpa

    # Assemble 9x15 blocks. Column order inside each 15-vector:
    #   [ ξ(6) ; δv(3) ; δbg(3) ; δba(3) ]
    # ξ = (ρ(3), φ(3)). Pose residual uses only translation for rp/rv and
    # rotation for rR; the pose Jacobian is packed as two 3-blocks.

    Ji = zeros(9, 15)
    Jj = zeros(9, 15)

    # keyframe i: columns 1..6 = ξ (ρ,φ), 7..9 = v, 10..12 = bg, 13..15 = ba
    # rotation residual: depends only on φ -> cols 4..6
    Ji[1:3, 4:6] .= J_r_Ri
    Ji[1:3, 10:12] .= J_r_bgi
    # velocity residual: φ (4..6), v (7..9), bg (10..12), ba (13..15)
    Ji[4:6, 4:6]   .= J_v_phi_i
    Ji[4:6, 7:9]   .= J_v_vi
    Ji[4:6, 10:12] .= J_v_bgi
    Ji[4:6, 13:15] .= J_v_bai
    # position residual: φ, p (translation in ξ cols 1..3), v, bg, ba
    Ji[7:9, 1:3]   .= J_p_pi
    Ji[7:9, 4:6]   .= J_p_phi_i
    Ji[7:9, 7:9]   .= J_p_vi
    Ji[7:9, 10:12] .= J_p_bgi
    Ji[7:9, 13:15] .= J_p_bai

    # keyframe j: rotation wrt φ (cols 4..6), velocity wrt v (7..9),
    #             position wrt translation (cols 1..3)
    Jj[1:3, 4:6] .= J_r_Rj
    Jj[4:6, 7:9] .= J_v_vj
    Jj[7:9, 1:3] .= J_p_pj

    return (Ji=Ji, Jj=Jj)
end

"""
    visual_residual(p_l, uv_obs, T, cam) -> SVector{2}

Reprojection residual: observed - projected.
"""
function visual_residual(p_l::S3, uv_obs::SVector{2}, T::AbstractMatrix, cam::PinholeCamera)
    return uv_obs - project(p_l, T, cam)
end

"""
    prior_residual(KF, T_prior, v_prior, bg_prior, ba_prior) -> SVector{15}
"""
function prior_residual(KF::KeyframeState, T_prior, v_prior, bg_prior, ba_prior)
    ξ = se3_log(inverse_pose(T_prior) * KF.T)
    return vcat(ξ, KF.v - v_prior, KF.bg - bg_prior, KF.ba - ba_prior)
end

"""
    bias_rw_residual(KFi, KFj) -> SVector{6}
Weak random-walk prior linking biases of consecutive keyframes.
"""
function bias_rw_residual(KFi::KeyframeState, KFj::KeyframeState)
    return vcat(KFj.bg - KFi.bg, KFj.ba - KFi.ba)
end
