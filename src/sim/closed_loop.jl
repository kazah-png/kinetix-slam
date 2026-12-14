# ============================================================================
#  closed_loop.jl -- End-to-end VIO + iLQR closed-loop flight simulation
#
#  The quadrotor flies a 3D slalom course around cylindrical obstacles driven
#  *only* by its noisy VIO state estimate. Ground-truth pose is used by the
#  physics simulator and by the scene generator, but is never read inside the
#  controller. The estimator is a sliding-window visual-inertial factor graph
#  (reusing the backend) whose latest keyframe feeds the iLQR MPC.
#
#  Camera extrinsics: the camera looks straight down, so the fixed landmark map
#  living on the ground plane is always observable while the vehicle stays
#  roughly level. This keeps the estimation robust and the control loop simple.
# ============================================================================

const T_BC = SMatrix{4,4}( 1,0,0,0,  0,-1,0,0,  0,0,-1,0,  0,0,0,1)  # cam +z = -body z

const GYRO_NOISE = 0.0015    # rad/s^0.5
const ACCEL_NOISE = 0.015     # m/s^2/s^0.5
const GYRO_BIAS_W = 0.0004
const ACCEL_BIAS_W = 0.0008
const PIX_NOISE = 0.5         # px
const OUTLIER_FRAC = 0.08
const CAMERA = PinholeCamera(55.0, 55.0, 320.0, 240.0)

"""
    scene_obstacles() -> Vector{CylinderObstacle}
Vertical slalom cylinders the quadrotor must avoid.
"""
function scene_obstacles()
    # a staggered slalom: the direct y=0 corridor is blocked by the first
    # gate, so the vehicle must weave up, down and up around the three.
    return [CylinderObstacle(2.0,  0.0, 0.5),
            CylinderObstacle(4.0,  1.3, 0.5),
            CylinderObstacle(6.0, -1.3, 0.5)]
end

scene_waypoints() = [SVector{3}(2.0,  1.4, 1.0),
                     SVector{3}(4.0, -1.4, 1.0),
                     SVector{3}(6.0,  1.4, 1.0),
                     SVector{3}(7.5,  0.0, 1.0)]

"""
    make_ground_map(obstacles) -> Matrix{Float64}
3 x M landmark matrix on the ground plane (z=0) covering the corridor.
"""
function make_ground_map(obstacles=scene_obstacles())
    pts = Matrix{Float64}(undef, 3, 0)
    for x in -0.5:0.5:12.0
        for y in -4.0:0.5:4.0
            # skip points swallowed by obstacles
            inside = false
            for o in obstacles
                if (x - o.cx)^2 + (y - o.cy)^2 < o.r^2 * 1.2
                    inside = true; break
                end
            end
            inside && continue
            pts = hcat(pts, [x, y, 0.0])
        end
    end
    return pts
end

"""
    ClosedLoopResult
Outcome of `run_closed_loop_demo`.
"""
struct ClosedLoopResult
    final_pos::SVector{3,Float64}
    goal_err::Float64
    n_collisions::Int
    steps::Int
    converged::Bool
    trajectory::Vector{SVector{3,Float64}}
end

# ---------------------------------------------------------------------------
# VIO sliding-window estimator
# ---------------------------------------------------------------------------
mutable struct VIOEstimator
    kfs::Vector{KeyframeState{Float64}}
    vis::Vector{Vector{VisualFactor{Float64}}}   # per-keyframe visual factors
    preints::Vector{IMUPreint{Float64}}          # length = kfs-1
    map::Matrix{Float64}
    maxwin::Int
    bg0::SVector{3,Float64}
    ba0::SVector{3,Float64}
    last_gyro::SVector{3,Float64}
end

function VIOEstimator(map; maxwin=4, rng=Random.default_rng())
    p0 = SVector{3}(0,0,1)
    R0 = so3_exp(SVector{3}(0.0,0,0))
    bg = SVector{3}(GYRO_BIAS_W * randn(rng), GYRO_BIAS_W * randn(rng), GYRO_BIAS_W * randn(rng))
    ba = SVector{3}(ACCEL_BIAS_W * randn(rng), ACCEL_BIAS_W * randn(rng), ACCEL_BIAS_W * randn(rng))
    kf = KeyframeState(se3(R0, p0), SVector{3}(0.0,0,0), bg, ba)
    return VIOEstimator([kf], [VisualFactor{Float64}[]], IMUPreint{Float64}[],
                        map, maxwin, bg, ba, SVector{3}(0.0,0,0))
end

# project a ground landmark through the down-looking camera; return uv or nothing
function _project_down(pl::AbstractVector, pose, cam=CAMERA)
    Tcam = pose * T_BC
    Rc = se3_rotation(Tcam); tc = se3_translation(Tcam)
    pc = Rc * pl + tc
    if pc[3] <= 1e-3
        return nothing
    end
    u = cam.fx * pc[1]/pc[3] + cam.cx
    v = cam.fy * pc[2]/pc[3] + cam.cy
    (u < 0 || u > 640 || v < 0 || v > 480) && return nothing
    return SVector{2}(u, v)
end

# true specific force in body frame + angular velocity for IMU simulation
function _imu_reading(x_true, u, quad)
    R = state_R(x_true)
    a_w = (mixer(u, quad)[1] / quad.m) * (R * E3) - quad.g .* SVector{3}(0,0,1)
    specific = R' * (a_w .+ quad.g .* SVector{3}(0,0,1))     # proper acceleration
    ω = SVector{3}(x_true[10], x_true[11], x_true[12])
    return specific, ω
end

"""
    estimator_update!(est, x_pred, imu_gyro, imu_accel, dt_imu, vis_uvs, rng;
                      iters) -> pose, vel
Add a new keyframe from IMU preintegration + visual observations and refine the
sliding window with the backend.
"""
function estimator_update!(est::VIOEstimator, imu_preint::IMUPreint,
                           obs::AbstractVector, rng;
                           iters=10)
    prev = est.kfs[end]
    # predict new keyframe
    ΔRc, Δvc, Δpc = bias_correct(imu_preint, prev.bg, prev.ba)
    Ri = se3_rotation(prev.T); ti = se3_translation(prev.T)
    Δt = imu_preint.Δt
    Rj = Ri * ΔRc
    vj = prev.v + GRAVITY .* Δt + Ri * Δvc
    tj = ti + prev.v .* Δt + 0.5 .* GRAVITY .* Δt^2 + Ri * Δpc
    kf_new = KeyframeState(se3(Rj, tj), vj, prev.bg, prev.ba)

    push!(est.kfs, kf_new)
    push!(est.preints, imu_preint)
    vf = [VisualFactor{Float64}(length(est.kfs) - 1, l, uvv) for (l, uvv) in obs]
    push!(est.vis, vf)

    # slide
    while length(est.kfs) > est.maxwin
        popfirst!(est.kfs)
        popfirst!(est.vis)
        popfirst!(est.preints)
    end
    est.preints[1] = est.preints[1]  # placeholder no-op

    # rebuild graph over the window and refine
    N = length(est.kfs)
    imu_factors = IMUFactor{Float64}[]
    for i in 1:N-1
        push!(imu_factors, IMUFactor{Float64}(i, i+1, est.preints[i]))
    end
    vis_factors = reduce(vcat, est.vis)
    lms = [SVector{3}(est.map[1, l], est.map[2, l], est.map[3, l])
           for l in 1:size(est.map, 2)]
    # The known landmark map fixes the absolute frame via the visual factors;
    # the (moderate) pose/velocity/bias prior keeps the window anchored while
    # the map dominates the absolute geometry.
    g = FactorGraph(copy(est.kfs), lms, imu_factors, vis_factors, CAMERA,
                    3e2, 5e0, 5e0,   # prior info (pose, vel, bias)
                    0.1, 3.0/PIX_NOISE^2, 2.0, 0.5, GRAVITY)
    g = optimize(g; max_iters=iters, verbose=false)
    est.kfs = g.keyframes
    # current estimate (last keyframe) -> controller state
    last = est.kfs[end]
    R = se3_rotation(last.T); t = se3_translation(last.T)
    φ = so3_log(R)
    ω = est.last_gyro - last.bg
    # state layout [p; φ; v; ω] matches the quadrotor dynamics / controller
    return vcat(t, φ, last.v, ω)
end

# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------
function run_closed_loop_demo(; max_steps=2200, verbose=false)
    rng = Random.default_rng()
    quad = QuadParams()
    obstacles = scene_obstacles()
    waypoints = scene_waypoints()
    map = make_ground_map(obstacles)
    goal = waypoints[end]

    # The geometric controller is run at the fast 100 Hz rate (1 RK4 substep
    # per call); the sliding-window VIO estimator keyframes at a slower cadence.
    sim_dt = 0.01
    dt_imu = sim_dt
    est_period = 5   # one VIO keyframe every 5 substeps = 50 ms

    x_true = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]
    bg_true = SVector{3}(GYRO_BIAS_W*randn(rng), GYRO_BIAS_W*randn(rng), GYRO_BIAS_W*randn(rng))
    ba_true = SVector{3}(ACCEL_BIAS_W*randn(rng), ACCEL_BIAS_W*randn(rng), ACCEL_BIAS_W*randn(rng))

    est = VIOEstimator(map)
    xhat = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]

    trajectory = SVector{3,Float64}[]
    collisions = 0
    u = [2.5,2.5,2.5,2.5]   # initial hover-ish
    wp_idx = 1

    gyro_buf = zeros(3, est_period); accel_buf = zeros(3, est_period)
    filli = 0

    for step_ in 1:max_steps
        push!(trajectory, SVector{3}(x_true[1], x_true[2], x_true[3]))
        # collision check on true state
        for o in obstacles
            if (x_true[1]-o.cx)^2 + (x_true[2]-o.cy)^2 < (o.r+0.05)^2
                collisions += 1
            end
        end
        # advance waypoint pointer
        if wp_idx <= length(waypoints)
            d = norm(SVector{3}(x_true[1:3][1],x_true[1:3][2],x_true[1:3][3]) - waypoints[wp_idx])
            if d < 0.5
                wp_idx += 1
            end
        end
        target = wp_idx <= length(waypoints) ? waypoints[wp_idx] : goal

        # ---- controller (uses only the VIO estimate xhat) ----
        # a SE(3) geometric position/attitude controller tracks the active
        # waypoint; the log-barrier term repels the vehicle from the slalom
        # gates. No ground-truth pose is read inside the controller.
        u = geometry_controller(xhat, target, quad; obstacles=obstacles)

        # ---- physics + sensor simulation (1 substep @ 100 Hz) ----
        x_true = step(x_true, u, sim_dt, quad)
        spec, ωk = _imu_reading(x_true, u, quad)
        filli += 1
        gyro_buf[:, filli] .= ωk .+ bg_true .+ (GYRO_NOISE/sqrt(sim_dt)) .* randn(rng, 3)
        accel_buf[:, filli] .= spec .+ ba_true .+ (ACCEL_NOISE/sqrt(sim_dt)) .* randn(rng, 3)
        est.last_gyro = ωk .+ bg_true

        preint = preintegrate(gyro_buf[:, 1:filli], accel_buf[:, 1:filli], dt_imu,
                              SVector{3}(0.0,0,0), SVector{3}(0.0,0,0),
                              GYRO_NOISE, ACCEL_NOISE)
        if filli == est_period
            # full-keyframe VIO update with visual observations
            pose_true = se3(state_R(x_true), SVector{3}(x_true[1], x_true[2], x_true[3]))
            obs = Tuple{Int,SVector{2}}[]
            for l in 1:size(map, 2)
                uv = _project_down(map[:, l], pose_true)
                uv === nothing && continue
                uv_meas = uv .+ PIX_NOISE .* randn(rng, 2)
                if rand(rng) < OUTLIER_FRAC
                    uv_meas = SVector{2}(320+300*rand(rng), 240+220*rand(rng))
                end
                push!(obs, (l, uv_meas))
            end
            xhat = estimator_update!(est, preint, obs, rng; iters=8)
            filli = 0
        else
            # dead-reckon xhat from the partial IMU preint using last biases
            last = est.kfs[end]
            ΔRc,Δvc,Δpc = bias_correct(preint, last.bg, last.ba)
            Ri = se3_rotation(last.T); ti = se3_translation(last.T)
            Rj = Ri*ΔRc; vj = last.v + GRAVITY.*preint.Δt + Ri*Δvc
            tj = ti + last.v.*preint.Δt + 0.5.*GRAVITY.*preint.Δt^2 + Ri*Δpc
            xhat = vcat(tj, so3_log(Rj), vj, est.last_gyro - last.bg)
        end

        err = norm(SVector{3}(x_true[1],x_true[2],x_true[3]) - goal)
        if err < 0.10
            if verbose
                @info "Goal reached" goal_err=err steps=step_ collisions=collisions
            end
            push!(trajectory, SVector{3}(x_true[1],x_true[2],x_true[3]))
            return ClosedLoopResult(SVector{3}(x_true[1],x_true[2],x_true[3]), err,
                                    collisions, step_, true, trajectory)
        end
        if verbose && (step_ % 20 == 0)
            println("step=$step_  true=", round.(x_true[1:3],digits=2),
                    "  est=", round.(xhat[1:3],digits=2),
                    "  |err|=", norm(x_true[1:3]-xhat[1:3]), " goal_err=", round(err,digits=1))
        end
    end
    err = norm(SVector{3}(x_true[1],x_true[2],x_true[3]) - goal)
    return ClosedLoopResult(SVector{3}(x_true[1],x_true[2],x_true[3]), err,
                            collisions, max_steps, err < 0.10, trajectory)
end
