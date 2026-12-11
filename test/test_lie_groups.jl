# Lie-group verification: exp/log round trips (identity + near-pi), SE(3)
# exp/log, adjoint identities, boxplus/boxminus and analytic SO(3) right
# Jacobians against central finite differences of log(Exp(phi) Exp(eps)).
using .KinetixSLAM
using .KinetixSLAM: se3, se3_rotation, se3_translation, se3_exp, se3_log,
                    so3_exp, so3_log, hat, vee
using LinearAlgebra, StaticArrays, Random

rng = MersenneTwister(2026)

@testset "SO(3) exp/log round trips" begin
    for θ in (1e-10, 1e-3, 0.5, 2.0)
        R = so3_exp(θ .* normalize([0.3, -0.4, 0.5]))
        @test norm(so3_exp(so3_log(R)) - R) < 1e-9
    end
    # near-pi rotations (machine-precision thanks to the atan2-based log)
    for θ in (3.0, 3.1, 3.14)
        R = so3_exp(θ .* normalize([0.6, 0.2, -0.7]))
        @test norm(so3_exp(so3_log(R)) - R) < 1e-12
    end
    # small-angle log ≈ 0.5 vee(R - Rᵀ)
    φ = SVector{3,Float64}(1e-7, -2e-7, 1e-7)
    R = so3_exp(φ)
    @test norm(so3_log(R) .- 0.5 .* vee(R - R')) < 1e-14
end

@testset "SE(3) exp/log, boxplus/boxminus, adjoint" begin
    for _ in 1:5
        xi = 0.6 .* randn(rng, 6)
        T = se3_exp(xi)
        @test norm(se3_log(T) - xi) < 1e-10
        @test norm(inv(T) * T - Matrix(1.0I, 4, 4)) < 1e-10
    end
    T = se3_exp([0.1, 0.2, -0.05, 0.3, -0.2, 0.15])
    T2 = se3_exp([0.2, 0.1, 0.0, 0.05, -0.1, 0.2])
    @test norm(T2 ⊖ ((T ⊕ (T2 ⊟ T)))) < 1e-10     # boxminus/boxplus round trip
    @test norm(adjoint_se3(inv(T)) * adjoint_se3(T) - Matrix(1.0I, 6, 6)) < 1e-8
end

@testset "SO(3) right Jacobian vs finite differences" begin
    eps = 1e-6
    for φ in ([0.3, -0.2, 0.15], [1.2, 0.4, -0.9], [0.001, -0.002, 0.003])
        Jr = so3_Jright(φ)
        R = so3_exp(φ)
        fd = zeros(3, 3)
        for j in 1:3
            ep = [0.0, 0, 0]; em = [0.0, 0, 0]
            ep[j] = eps; em[j] = -eps
            fd[:, j] .= (so3_log(R * so3_exp(ep)) .- so3_log(R * so3_exp(em))) ./ (2eps)
        end
        @test norm(fd - Jr) < 1e-7
    end
end
