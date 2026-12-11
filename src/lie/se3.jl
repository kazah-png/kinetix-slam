# ============================================================================
#  se3.jl -- The special Euclidean group SE(3)
#
#  Rigid-body transforms T = [R t; 0 1], the adjoint matrix Ad_T, the
#  exponential / logarithmic maps and the manifold boxplus / boxminus
#  operators used by the factor graph:
#
#        X ⊞ δξ = X · exp(δξ^)          (right perturbation, 6-DoF)
#        Y ⊟ X  = log(X⁻¹ Y)^
#
#  The 6-vector twist is ordered  xi = [ρ (3); φ (3)]  (translation, rotation).
# ============================================================================

"""
    se3(R::AbstractMatrix, t::AbstractVector) -> SMatrix{4,4,Float64}

Assemble a homogeneous SE(3) matrix from a rotation block and a translation.
"""
function se3(R::AbstractMatrix, t::AbstractVector)
    return SMatrix{4,4,Float64,16}(
        Float64(R[1, 1]), Float64(R[2, 1]), Float64(R[3, 1]), 0.0,
        Float64(R[1, 2]), Float64(R[2, 2]), Float64(R[3, 2]), 0.0,
        Float64(R[1, 3]), Float64(R[2, 3]), Float64(R[3, 3]), 0.0,
        Float64(t[1]), Float64(t[2]), Float64(t[3]), 1.0)
end

"""
    se3_rotation(T) -> SMatrix{3,3} ;  se3_translation(T) -> SVector{3}

Split an SE(3) matrix into its rotation block and translation.
"""
@inline function se3_rotation(A::AbstractMatrix)
    return SMatrix{3,3,Float64,9}(A[1,1], A[2,1], A[3,1],
                                  A[1,2], A[2,2], A[3,2],
                                  A[1,3], A[2,3], A[3,3])
end
@inline se3_translation(A::AbstractMatrix) = SVector{3,Float64}(A[1,4], A[2,4], A[3,4])

"""
    se3_exp(xi) -> SMatrix{4,4,Float64}

Exponential map of SE(3): xi = [rho(3); phi(3)] gives the rigid transform
`[Exp(phi), J_l(phi) * rho; 0, 1]`.
"""
function se3_exp(xi::AbstractVector)
    rho = SVector{3,Float64}(xi[1], xi[2], xi[3])
    phi = SVector{3,Float64}(xi[4], xi[5], xi[6])
    R = so3_exp(phi)
    V = so3_Jleft(phi)
    t = V * rho
    return se3(R, t)
end

"""
    se3_log(T) -> SVector{6,Float64}

Logarithmic map of SE(3) returning `[rho; phi]` with
`rho = J_l(phi)^{-1} t` and `phi = so3_log(R)`.
"""
function se3_log(A::AbstractMatrix)
    R = se3_rotation(A)
    t = se3_translation(A)
    phi = so3_log(R)
    Vinv = so3_Jleft_inv(phi)
    rho = Vinv * t
    return SVector{6,Float64}(rho[1], rho[2], rho[3], phi[1], phi[2], phi[3])
end

"""
    adjoint_se3(T) -> SMatrix{6,6,Float64}

Adjoint representation `Ad_T = [R, t^ R; 0, R]` acting on twists.
"""
function adjoint_se3(A::AbstractMatrix)
    R = se3_rotation(A)
    t = se3_translation(A)
    b = hat(t) * R
    return SMatrix{6,6,Float64,36}(
        R[1,1],R[2,1],R[3,1],0,0,0,
        R[1,2],R[2,2],R[3,2],0,0,0,
        R[1,3],R[2,3],R[3,3],0,0,0,
        b[1,1],b[2,1],b[3,1],R[1,1],R[2,1],R[3,1],
        b[1,2],b[2,2],b[3,2],R[1,2],R[2,2],R[3,2],
        b[1,3],b[2,3],b[3,3],R[1,3],R[2,3],R[3,3])
end

# Convenience alias
const Ad = adjoint_se3

"""
    ⊕(X, xi) ; ⊞(X, xi) -> SMatrix{4,4,Float64}

Manifold right boxplus: `X ⊞ δξ = X · exp(δξ^)`.
"""
⊕(X::AbstractMatrix, xi::AbstractVector) = X * se3_exp(xi)
⊞(X::AbstractMatrix, xi::AbstractVector) = ⊕(X, xi)

"""
    ⊖(Y, X) ; ⊟(Y, X) -> SVector{6,Float64}

Manifold boxminus: `Y ⊟ X = log(X⁻¹ Y)^`.
"""
⊖(Y::AbstractMatrix, X::AbstractMatrix) = se3_log(inv(X) * Y)
⊟(Y::AbstractMatrix, X::AbstractMatrix) = ⊖(Y, X)

"""
    inverse_pose(t) -> SMatrix{4,4,Float64}

Fast inverse of a rigid transform.
"""
function inverse_pose(A::AbstractMatrix)
    R = se3_rotation(A)
    t = se3_translation(A)
    Rt = R'
    return se3(Rt, -(Rt * t))
end

"""
    se3_Jright(xi) -> SMatrix{6,6,Float64}

Right Jacobian J_r(xi) of SE(3), the 6x6 block matrix satisfying
`log( Exp(xi) · Exp(δ) ) = xi + J_r(xi) δ + O(|δ|²)`. It is assembled from
the SO(3) right Jacobian and the translation coupling block
`Q_r = −½ ρ^ + (1/θ² − (1+cosθ)/(2θ sinθ)) (φ^ρ^ + ρ^φ^ + φ^ρ^φ^)`.
"""
function se3_Jright(xi::AbstractVector)
    rho = SVector{3,Float64}(xi[1], xi[2], xi[3])
    phi = SVector{3,Float64}(xi[4], xi[5], xi[6])
    theta = sqrt(phi[1]^2 + phi[2]^2 + phi[3]^2)
    phihat = hat(phi); rhohat = hat(rho)
    JRR = so3_Jright(phi)
    if theta < SO3_ZERO
        Qr = -0.5 * rhohat + (1 / 12) * (phihat * rhohat + rhohat * phihat + phihat * rhohat * phihat)
    else
        k = 1 / (theta * theta) - (1 + cos(theta)) / (2 * theta * sin(theta))
        Qr = -0.5 * rhohat + k * (phihat * rhohat + rhohat * phihat + phihat * rhohat * phihat)
    end
    return SMatrix{6,6,Float64,36}(
        JRR[1,1],JRR[2,1],JRR[3,1],0,0,0,
        JRR[1,2],JRR[2,2],JRR[3,2],0,0,0,
        JRR[1,3],JRR[2,3],JRR[3,3],0,0,0,
        Qr[1,1],Qr[2,1],Qr[3,1],JRR[1,1],JRR[2,1],JRR[3,1],
        Qr[1,2],Qr[2,2],Qr[3,2],JRR[1,2],JRR[2,2],JRR[3,2],
        Qr[1,3],Qr[2,3],Qr[3,3],JRR[1,3],JRR[2,3],JRR[3,3])
end
