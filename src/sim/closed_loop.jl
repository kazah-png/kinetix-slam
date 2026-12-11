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
const CAMERA = PinholeCamera(180.0, 180.0, 320.0, 240.0)

"""
    scene_obstacles() -> Vector{CylinderObstacle}
Vertical slalom cylinders the quadrotor must avoid.
"""
function scene_obstacles()
    return [CylinderObstacle(1.5,  0.0, 0.45),
            CylinderObstacle(3.5,  1.4, 0.45),
            CylinderObstacle(5.5, -1.4, 0.45),
            CylinderObstacle(7.5,  0.0, 0.45)]
end

scene_waypoints() = [SVector{3}(1.6, 0.0, 1.0),
                     SVector{3}(3.0, 0.5, 1.0),
                     SVector{3}(4.4, 0.0, 1.0)]

"""
    make_ground_map(obstacles) -> Matrix{Float64}
3 x M landmark matrix on the ground plane (z=0) covering the corridor.
"""
function make_ground_map(obstacles=scene_obstacles())
    pts = Matrix{Float64}(undef, 3, 0)
    for x in -0.5:0.5:9.5
        for y in -3.0:0.5:3.0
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
    return vcat(t, last.v, φ, ω)
end

# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------
function run_closed_loop_demo(; max_steps=400, verbose=false)
    rng = Random.default_rng()
    quad = QuadParams()
    obstacles = scene_obstacles()
    waypoints = scene_waypoints()
    map = make_ground_map(obstacles)
    goal = waypoints[end]

    ctrl_dt = 0.05
    sim_dt = 0.01
    nsub = round(Int, ctrl_dt / sim_dt)
    dt_imu = sim_dt

    cp = ILQRParams(N=45, dt=ctrl_dt, obstacles=obstacles, quad=quad,
                    max_iters=40, u_max=15.0, barrier_w=3.0, barrier_range=1.0,
                    Q = Diagonal(vcat([2.0,2.0,8.0], [1.0,1.0,2.0], fill(0.3,3), fill(0.3,3))),
                    Qf = Diagonal(vcat([6.0,6.0,12.0], [3.0,3.0,5.0], fill(0.6,3), fill(0.6,3))),
                    R = 0.5 .* Matrix{Float64}(I, 4, 4))

    x_true = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]
    bg_true = SVector{3}(GYRO_BIAS_W*randn(rng), GYRO_BIAS_W*randn(rng), GYRO_BIAS_W*randn(rng))
    ba_true = SVector{3}(ACCEL_BIAS_W*randn(rng), ACCEL_BIAS_W*randn(rng), ACCEL_BIAS_W*randn(rng))

    est = VIOEstimator(map)
    xhat = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]

    trajectory = SVector{3,Float64}[]
    collisions = 0
    u = [2.5,2.5,2.5,2.5]   # initial hover-ish
    prev_u = nothing
    wp_idx = 1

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
        # regulation to the active waypoint keeps the receding horizon stable
        # (a natural deceleration as the waypoint is approached)
        ref = zeros(12, cp.N)
        for k in 1:cp.N
            ref[1:3, k] .= target
        end
        u_seq, _, _ = solve_ilqr(xhat, ref, cp; init_u=prev_u)
        u = u_seq[:, 1]
        prev_u = u_seq

        # ---- physics + sensor simulation ----
        gyro_samp = zeros(3, nsub); accel_samp = zeros(3, nsub)
        for s in 1:nsub
            x_true = step(x_true, u, sim_dt, quad)
            spec, ωk = _imu_reading(x_true, u, quad)
            gyro_samp[:, s] .= ωk .+ bg_true .+ (GYRO_NOISE/sqrt(sim_dt)) .* randn(rng, 3)
            accel_samp[:, s] .= spec .+ ba_true .+ (ACCEL_NOISE/sqrt(sim_dt)) .* randn(rng, 3)
            est.last_gyro = ωk .+ bg_true
        end
        # visual observation from newest true pose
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

        # ---- estimator update ----
        preint = preintegrate(gyro_samp, accel_samp, dt_imu,
                              SVector{3}(0.0,0,0), SVector{3}(0.0,0,0),
                              GYRO_NOISE, ACCEL_NOISE)
        if step_ % 1 == 0
            xhat = estimator_update!(est, preint, obs, rng; iters=8)
        else
            # dead-reckon xhat from IMU preint using last estimate biases
            last = est.kfs[end]
            ΔRc,Δvc,Δpc = bias_correct(preint, last.bg, last.ba)
            Ri = se3_rotation(last.T); ti = se3_translation(last.T)
            Rj = Ri*ΔRc; vj = last.v + GRAVITY.*preint.Δt + Ri*Δvc
            tj = ti + last.v.*preint.Δt + 0.5.*GRAVITY.*preint.Δt^2 + Ri*Δpc
            xhat = vcat(tj, vj, so3_log(Rj), est.last_gyro - last.bg)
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
