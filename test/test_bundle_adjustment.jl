# Bundle-adjustment verification: a sparse LM factor graph (prior + IMU
# preintegration + visual reprojection with Huber) must recover a ground-truth
# 3D trajectory from noisy sensors with ATE_RMSE < 0.03 m.
using .KinetixSLAM
using .KinetixSLAM: se3, se3_rotation, se3_translation, se3_exp, so3_exp
using LinearAlgebra, StaticArrays, Random

rng = MersenneTwister(21)
function Rz(ψ); c = cos(ψ); s = sin(ψ); SMatrix{3,3}(c, s, 0, -s, c, 0, 0, 0, 1); end

function make_ba_problem()
    N = 8
    Tgt = Vector{SMatrix{4,4,Float64,16}}(undef, N)
    vgt = Vector{SVector{3,Float64}}(undef, N)
    for i in 1:N
        ψ = 0.35 * (i - 1); p0 = 0.5 * (i - 1)
        Tgt[i] = se3(Rz(ψ), SVector{3}(p0, 0.4 * sin(0.5 * (i - 1)), 1.0))
        vgt[i] = SVector{3}(0.5, 0.4 * 0.5 * cos(0.5 * (i - 1)), 0.0)
    end
    grid = []
    for x in -0.5:0.5:4.5, y in -2.0:0.5:2.0, z in (1.5, 2.0, 2.5)
        push!(grid, [x, y, z])
    end
    lg = hcat(grid...); M = size(lg, 2)
    cam = PinholeCamera(300.0, 300.0, 320.0, 240.0)
    σ = 1.0
    vis = Tuple{Int,Int,SVector{2,Float64}}[]
    for i in 1:N, l in 1:M
        uv = project(lg[:, l], Tgt[i], cam)
        if !isnan(uv[1]) && uv[1] > 0 && uv[1] < 640 && uv[2] > 0 && uv[2] < 480
            uvmeas = uv .+ σ .* randn(rng, 2)
            if rand(rng) < 0.15   # 15% outlier correspondences (multi-sigma)
                uvmeas = uv .+ 18 .* randn(rng, 2)
            end
            push!(vis, (i, l, uvmeas))
        end
    end
    # IMU preintegrants (exact relative increments => residual ~ 0 at ground truth)
    preints = Vector{IMUPreint{Float64}}(undef, N - 1)
    for i in 1:N-1
        R1 = se3_rotation(Tgt[i]); R2 = se3_rotation(Tgt[i+1])
        ΔR = R1' * R2; dt = 1.0
        ti = se3_translation(Tgt[i]); tj = se3_translation(Tgt[i+1])
        Δv = R1' * (vgt[i+1] - vgt[i] - GRAVITY .* dt)
        Δp = R1' * (tj - ti - vgt[i] .* dt - 0.5 .* GRAVITY .* dt^2)
        Z = zero(SMatrix{3,3})
        covm = 1e-3 .* SMatrix{9,9}(Matrix{Float64}(I, 9, 9))
        preints[i] = IMUPreint(ΔR, Δv, Δp, Z, Z, Z, Z, Z, covm, dt)
    end
    # perturbed initialization (anchor node kept at ground truth)
    kfs = Vector{KeyframeState{Float64}}(undef, N)
    for i in 1:N
        R0 = se3_rotation(Tgt[i]); t0 = se3_translation(Tgt[i])
        if i == 1
            kfs[i] = KeyframeState(se3(R0, t0), vgt[1], SVector{3}(0.,0,0), SVector{3}(0.,0,0))
        else
            δp = 0.10 .* randn(rng, 3); δr = 0.05 .* randn(rng, 3)
            Tp = se3_exp(SVector{6}(δp..., δr...)) * se3(R0, t0)
            kfs[i] = KeyframeState(Tp, SVector{3}(vgt[i] + 0.02 .* randn(rng, 3)),
                                   SVector{3}(0.02 .* randn(rng, 3)), SVector{3}(0.05 .* randn(rng, 3)))
        end
    end
    lms = [SVector{3}(lg[:, l] .+ 0.12 .* randn(rng, 3)) for l in 1:M]
    Tprior = se3(Rz(0.0), SVector{3}(0.0, 0, 1.0))
    g = FactorGraph(kfs, lms,
                    [IMUFactor{Float64}(i, i+1, preints[i]) for i in 1:N-1],
                    [VisualFactor{Float64}(i, l, uv) for (i, l, uv) in vis],
                    cam, 1e6, 1e2, 1e1, 1e-2, 1/σ^2, 2.0, 0.5, GRAVITY)
    return g, Tgt
end

@testset "Sparse bundle adjustment recovers trajectory" begin
    g, Tgt = make_ba_problem()
    g2 = optimize(g; max_iters=120)
    @test absolute_trajectory_error(g2, Tgt) < 0.03
end
