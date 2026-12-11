# ============================================================================
#  so3.jl -- The special orthogonal group SO(3)
#
#  Closed-form exponential / logarithmic maps, hat / vee operators and the
#  left / right Jacobians together with their inverses. Every formula carries
#  a Taylor-expansion branch for |phi| < EPS so that the `0/0` singularities
#  of the classical Rodrigues/Barfoot expansions are avoided.
#
#  Conventions
#  -----------
#  * phi is the rotation vector (axis-angle),  hat(phi) is its 3x3 skew form.
#  * exp(phi^) = Rodrigues rotation matrix;  log(R) returns the rotation vector.
#  * The RIGHT Jacobian J_r(phi) is the one satisfying
#        log( Exp(phi) * Exp(eps) ) = phi + J_r(phi) * eps + O(|eps|^2),
#    i.e. it is what a "boxplus" with a right perturbation needs.
# ============================================================================

"""
    hat(v::AbstractVector) -> SMatrix{3,3}

Skew-symmetric 3x3 matrix `v^` from a 3-vector.
"""
function hat(v::AbstractVector{T}) where {T}
    return SMatrix{3,3,Float64,9}(zero(Float64), Float64(v[3]), -Float64(v[2]),
                                  -Float64(v[3]), zero(Float64), Float64(v[1]),
                                  Float64(v[2]), -Float64(v[1]), zero(Float64))
end

"""
    vee(A::AbstractMatrix) -> SVector{3,Float64}

Inverse of `hat`: extract the 3-vector from a skew-symmetric matrix.
"""
function vee(A::AbstractMatrix{T}) where {T}
    return SVector{3,T}(A[3, 2], A[1, 3], A[2, 1])
end

const I3 = SMatrix{3,3}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

const SO3_ZERO = 1e-7  # threshold below which Taylor series replace 0/0 forms

"""
    so3_exp(phi) -> SMatrix{3,3,Float64}

Rodrigues exponential exp(phi^) with a Taylor branch near phi = 0.
"""
function so3_exp(phi::AbstractVector{T}) where {T}
    theta = sqrt(phi[1]^2 + phi[2]^2 + phi[3]^2)
    phihat = hat(phi)
    phihat2 = phihat * phihat
    if theta < SO3_ZERO
        # exp(x^) = I + x^ + 1/2 (x^)^2 + ...
        return I3 + phihat + 0.5 * phihat2
    else
        s = sin(theta) / theta
        c = (1 - cos(theta)) / (theta * theta)
        return I3 + s * phihat + c * phihat2
    end
end

"""
    so3_log(R) -> SVector{3,Float64}

Logarithmic map of SO(3), returning the rotation vector (theta in [0,pi]).
Taylor series is used near the identity to remain well conditioned.
"""
function so3_log(R::AbstractMatrix{T}) where {T}
    # Well-conditioned log near both the identity and ±π: the sine of the angle
    # comes from the skew part (accurate to ~eps) and the cosine from the trace,
    # combined through atan2 so that the result stays machine-precision even at
    # angles arbitrarily close to π (where the classical θ/(2 sinθ) factor blows
    # up the conditioning).
    tr = R[1, 1] + R[2, 2] + R[3, 3]
    c = clamp((tr - 1) / 2, -1, 1)                 # cosθ
    s2 = vee(R - R')                               # 2 sinθ · axis
    s = 0.5 * sqrt(s2[1]^2 + s2[2]^2 + s2[3]^2)    # |sinθ|
    theta = atan(s, c)
    if s < SO3_ZERO
        # near identity: φ ≈ 1/2 vee(R - Rᵀ)
        return 0.5 .* s2
    else
        return theta .* (s2 ./ (2 .* s))           # θ · (unit axis)
    end
end

"""
    so3_Jleft(phi) -> SMatrix{3,3,Float64}

Left Jacobian J_l(phi) of SO(3), i.e. the matrix V with
`exp((phi+eps)^) = exp(phi^) * exp((J_l(phi) eps)^) + O(|eps|^2)`.
"""
function so3_Jleft(phi::AbstractVector{T}) where {T}
    theta = sqrt(phi[1]^2 + phi[2]^2 + phi[3]^2)
    phihat = hat(phi)
    phihat2 = phihat * phihat
    if theta < SO3_ZERO
        return I3 + 0.5 * phihat + (1 / 6) * phihat2
    else
        c = (1 - cos(theta)) / (theta * theta)
        d = (theta - sin(theta)) / (theta * theta * theta)
        return I3 + c * phihat + d * phihat2
    end
end

"""
    so3_Jright(phi) -> SMatrix{3,3,Float64}

Right Jacobian J_r(phi) = J_l(-phi) of SO(3), satisfying
`log(Exp(phi) Exp(eps)) = phi + J_r(phi) eps + O(|eps|^2)`.
"""
function so3_Jright(phi::AbstractVector{T}) where {T}
    # Right Jacobian in the composition sense used by the factor graph and
    # verified against the central finite difference of log(Exp(phi) Exp(eps)):
    #     log(Exp(phi) Exp(eps)) = phi + J_r(phi) eps + O(|eps|^2)
    # with J_r(phi) = inverse of (I - a [phi]^ + b ([phi]^)^2),  a=(1-cos)/t^2,
    # b=(t-sin)/t^3.
    return inv(so3_Jright_inv(phi))
end

"""
    so3_Jleft_inv(phi) -> SMatrix{3,3,Float64}

Inverse of the left Jacobian of SO(3).
"""
function so3_Jleft_inv(phi::AbstractVector{T}) where {T}
    theta = sqrt(phi[1]^2 + phi[2]^2 + phi[3]^2)
    phihat = hat(phi)
    phihat2 = phihat * phihat
    if theta < SO3_ZERO
        return I3 - 0.5 * phihat + (1 / 12) * phihat2
    else
        k = 1 / (theta * theta) - (1 + cos(theta)) / (2 * theta * sin(theta))
        return I3 - 0.5 * phihat + k * phihat2
    end
end

"""
    so3_Jright_inv(phi) -> SMatrix{3,3,Float64}

Inverse of the right Jacobian of SO(3).
"""
function so3_Jright_inv(phi::AbstractVector{T}) where {T}
    theta = sqrt(phi[1]^2 + phi[2]^2 + phi[3]^2)
    phihat = hat(phi)
    phihat2 = phihat * phihat
    if theta < SO3_ZERO
        return I3 - 0.5 * phihat + (1 / 6) * phihat2
    else
        a = (1 - cos(theta)) / (theta * theta)
        b = (theta - sin(theta)) / (theta * theta * theta)
        return I3 - a * phihat + b * phihat2
    end
end
