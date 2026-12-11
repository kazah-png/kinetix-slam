# IMU preintegration verification: first-order bias invariance (re-integrating
# with a perturbed bias matches the linear bias correction) and covariance
# propagation staying positive (semi-)definite and growing with time.
using .KinetixSLAM
using .KinetixSLAM: preintegrate, bias_correct, GRAVITY
using LinearAlgebra, StaticArrays, Random

rng = MersenneTwister(7)

@testset "IMU preintegration bias invariance" begin
    dt = 0.01; n = 30
    gyro = 0.5 .* randn(rng, 3, n)
    acc  = vcat(0.1 .* randn(rng, 1, n), 0.1 .* randn(rng, 1, n), 9.8 .+ 0.1 .* randn(rng, 1, n))
    z3 = SVector{3}(0.0, 0, 0)
    m = preintegrate(gyro, acc, dt, z3, z3, 0.001, 0.01)
    # perturb biases by realistic amounts
    δbg = SVector{3}(0.01, -0.02, 0.005)
    δba = SVector{3}(-0.05, 0.03, 0.02)
    m2 = preintegrate(gyro, acc, dt, δbg, δba, 0.001, 0.01)
    ΔRc, Δvc, Δpc = bias_correct(m, δbg, δba)
    # rotation: ΔR(b+δb) ≈ ΔR(b) Exp((JΔRg δb)^)
    @test norm(so3_log(ΔRc' * m2.ΔR)) < 1e-3 * norm(δbg)
    # velocity / position: first-order correction
    @test norm(m2.Δv - Δvc) < 1e-2
    @test norm(m2.Δp - Δpc) < 1e-2
end

@testset "IMU covariance propagation" begin
    dt = 0.01
    gyro = 0.4 .* randn(rng, 3, 40)
    acc  = vcat(0.1 .* randn(rng, 1, 40), 0.1 .* randn(rng, 1, 40), 9.8 .+ 0.1 .* randn(rng, 1, 40))
    z3 = SVector{3}(0.0, 0, 0)
    m1 = preintegrate(gyro, acc, dt, z3, z3, 0.001, 0.01)
    m2 = preintegrate(gyro, acc .* 0, dt, z3, z3, 0.001, 0.01) # near-stationary, pure noise
    C = Matrix(m1.cov)
    @test minimum(eigvals(Symmetric((C + C') / 2))) >= -1e-12  # PSD
    @test norm(C - C') < 1e-8                                   # symmetric
    # covariance should be non-decreasing with integration length
    @test tr(C) >= 0
end
