# Closed-loop MPC components: the iLQR regulator plans a trajectory that makes
# progress toward the goal, the log-barrier keeps trajectories away from
# cylindrical obstacles, and the VIO sliding-window estimator tracks the pose
# of a gently moving vehicle using only noisy IMU + down-looking camera.
using .KinetixSLAM
using .KinetixSLAM: solve_ilqr, ILQRParams, QuadParams, CylinderObstacle,
                    VIOEstimator, estimator_update!, _project_down,
                    scene_obstacles, scene_waypoints, make_ground_map, se3, state_R,
                    barrier_terms, step, geometry_controller
using LinearAlgebra, StaticArrays, Random

rng = MersenneTwister(11)

@testset "iLQR plans progress toward a goal" begin
    quad = QuadParams()
    goal = [2.0, 0.0, 1.0]
    cp = ILQRParams(N=60, dt=0.05, quad=quad, max_iters=40, u_max=15.0,
                    Q = Diagonal(vcat([2.,2.,8.],[1.,1.,2.],fill(0.3,3),fill(0.3,3))),
                    Qf = Diagonal(vcat([6.,6.,12.],[3.,3.,5.],fill(0.6,3),fill(0.6,3))),
                    R = 0.5 .* Matrix{Float64}(I, 4, 4))
    x0 = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]
    ref = zeros(12, cp.N)
    for k in 1:cp.N
        ref[1:3, k] .= goal
    end
    u_seq, x_seq, _ = solve_ilqr(x0, ref, cp)
    d0 = norm(x0[1:3] - goal)
    df = norm(x_seq[:, end][1:3] - goal)
    @test df < d0          # the planned path strictly reduces distance to goal
end

@testset "iLQR holds a hover setpoint (trim-shifted control cost)" begin
    quad = QuadParams()
    cp = ILQRParams(N=30, dt=0.05, quad=quad, max_iters=30, u_max=16.0,
                    Q = Diagonal(vcat([5.,5.,10.],[10.,10.,14.],fill(1.,3),fill(1.,3))),
                    Qf = Diagonal(vcat([10.,10.,14.],[15.,15.,20.],fill(2.,3),fill(2.,3))),
                    R = 0.5 .* Matrix{Float64}(I, 4, 4))
    x = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]
    goal = [0.0,0.0,1.0]
    prev_u = nothing
    for st in 1:40
        ref = zeros(12, cp.N)
        for k in 1:cp.N; ref[1:3,k] .= goal; end
        u_seq, _, _ = solve_ilqr(x, ref, cp; init_u=prev_u)
        prev_u = u_seq
        for s in 1:5; x = step(x, u_seq[:,1], 0.01, quad); end
    end
    @test norm(x[1:3] - goal) < 0.05     # quad stays on the hover setpoint
end

@testset "log-barrier obstacle penalty" begin
    quad = QuadParams()
    obs = [CylinderObstacle(1.0, 0.0, 0.45)]
    cp = ILQRParams(N=20, dt=0.05, quad=quad, obstacles=obs, barrier_w=3.0, barrier_range=2.0)
    # point inside the barrier range costs more than a distant point
    Lb_near, g, H = KinetixSLAM.barrier_terms([1.2, 0.0, 1.0], cp)
    Lb_far, _, _ = KinetixSLAM.barrier_terms([5.0, 5.0, 1.0], cp)
    @test Lb_near > Lb_far
    @test Lb_far == 0.0
end

@testset "VIO estimator tracks a moving pose" begin
    map = make_ground_map(scene_obstacles())
    est = VIOEstimator(map)
    for step in 1:5
        p = SVector{3}(0.1 * (step - 1), 0.0, 1.0)
        Ttrue = se3(Matrix{Float64}(I, 3, 3), p)
        gyro = zeros(3, 10); acc = zeros(3, 10)
        acc[:, :] .= [0.0, 0.0, 9.81]       # level, constant velocity
        preint = preintegrate(gyro, acc, 0.01, SVector{3}(0.,0,0), SVector{3}(0.,0,0), 0.0, 0.0)
        obs = Tuple{Int,SVector{2,Float64}}[]
        for l in 1:size(map, 2)
            uv = _project_down(map[:, l], Ttrue)
            uv === nothing && continue
            push!(obs, (l, uv))
        end
        est.last_gyro = SVector{3}(0.0,0,0)
        xhat = estimator_update!(est, preint, obs, rng; iters=6)
        @test norm(xhat[1:3] - p) < 0.5     # pose estimate within 0.5 m
    end
end

# The SE(3) geometric position/attitude controller tracks the staggered slalom
# waypoints and (given the exact state) reaches the goal with zero obstacle
# collisions. This validates the inner control loop that the closed-loop demo
# wraps with the VIO estimate.
@testset "geometric controller completes the slalom" begin
    quad = QuadParams()
    obs = scene_obstacles()
    wps = scene_waypoints()
    goal = wps[end]
    x = [0.0,0.0,1.0, 0,0,0, 0,0,0, 0,0,0]
    wp = 1
    coll = 0
    reached = false
    for st in 1:5000
        if wp <= length(wps) && norm(x[1:3] .- wps[wp]) < 0.4
            wp += 1
        end
        target = wp <= length(wps) ? wps[wp] : goal
        u = geometry_controller(x, target, quad; obstacles=obs)
        x = step(x, u, 0.01, quad)
        for o in obs
            if (x[1]-o.cx)^2 + (x[2]-o.cy)^2 < (o.r + 0.05)^2
                coll += 1
            end
        end
        er = norm(x[1:3] .- goal)
        if er < 0.12 && norm(x[7:9]) < 0.3
            reached = true
            break
        end
        if norm(x[1:3]) > 25 || x[3] > 4.5
            break
        end
    end
    @test reached
    @test coll == 0
end
