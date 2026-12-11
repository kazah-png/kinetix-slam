# ============================================================================
#  frontend.jl -- Synthetic landmark world, feature tracking and RANSAC
#
#  Generates a synthetic 3D landmark field, renders it through a stereo /
#  monocular camera model with image-plane noise and gross outliers, and
#  provides an 8-point essential-matrix RANSAC filter (Sampson distance) to
#  reject corrupted feature correspondences before bundle adjustment.
# ============================================================================

"""
    generate_world(n::Int, spread, rng) -> Matrix{Float64}
    3 x n matrix of random 3D landmarks in a box.
"""
function generate_world(n::Int, spread::Real, rng::AbstractRNG=Random.default_rng())
    pts = zeros(3, n)
    for k in 1:n
        pts[:, k] = spread .* (2 .* rand(rng, 3) .- 1)
        pts[3, k] = abs(pts[3, k]) + 1.0  # ensure points in front
    end
    return pts
end

"""
    observe(p_w, T, cam, σ_pix, rng; outlier_frac, seed) -> (uv, inlier_mask)

Project world landmarks from pose `T`; add Gaussian pixel noise and a fraction
of uniform outliers. Returns a 2 x n observation matrix.
"""
function observe(p_w::AbstractMatrix, T::AbstractMatrix, cam::PinholeCamera,
                 σ_pix::Real, rng::AbstractRNG;
                 outlier_frac::Real=0.0)
    n = size(p_w, 2)
    uv = zeros(2, n)
    for k in 1:n
        p = project(p_w[:, k], T, cam)
        uv[1, k] = p[1] + σ_pix * randn(rng)
        uv[2, k] = p[2] + σ_pix * randn(rng)
        if rand(rng) < outlier_frac
            uv[1, k] = camsize[1] * rand(rng)
            uv[2, k] = camsize[2] * rand(rng)
        end
    end
    return uv
end

const camsize = (640.0, 480.0)   # image dimensions used for uniform outliers

"""
    normalize_pts(uv) -> (x, T)
Hartley normalization so that the centroid is origin and RMS distance = √2.
"""
function normalize_pts(uv::AbstractMatrix)
    cx = mean(uv[1, :]); cy = mean(uv[2, :])
    dx = uv[1, :] .- cx; dy = uv[2, :] .- cy
    s = sqrt(2.0) / sqrt(mean(dx .^ 2 .+ dy .^ 2))
    T = SMatrix{3,3}(s, 0, 0,  0, s, 0,  -s*cx, -s*cy, 1)
    x = vcat(reshape(s .* dx, 1, length(dx)), reshape(s .* dy, 1, length(dy)), ones(1, length(dx)))
    return x, T
end

"""
    eight_point_E(x1, x2) -> SMatrix{3,3}
Linear 8-point essential-matrix estimate from normalized homogeneous points.
"""
function eight_point_E(x1::AbstractMatrix, x2::AbstractMatrix)
    n = size(x1, 2)
    A = zeros(n, 9)
    for i in 1:n
        A[i, :] .= [x1[1,i]*x2[1,i], x1[1,i]*x2[2,i], x1[1,i]*x2[3,i],
                    x1[2,i]*x2[1,i], x1[2,i]*x2[2,i], x1[2,i]*x2[3,i],
                    x1[3,i]*x2[1,i], x1[3,i]*x2[2,i], x1[3,i]*x2[3,i]]
    end
    _, _, V = svd(A)
    E = reshape(V[:, end], 3, 3)
    U, S, Vt = svd(E)
    # project to essential manifold: singular values scaled to (1,1,0)
    if S[1] > 1e-12
        E = U * Diagonal([1.0, 1.0, 0.0]) * Vt
    end
    return E
end

"""
    sampson_distance(E, x1, x2) -> Vector
Sampson first-order geometric distance in normalized homogeneous coords.
"""
function sampson_distance(E::AbstractMatrix, x1::AbstractMatrix, x2::AbstractMatrix)
    n = size(x1, 2)
    d = zeros(n)
    Ex1 = E * x1
    Etx2 = E' * x2
    for i in 1:n
        e1 = Ex1[:, i]; e2 = Etx2[:, i]
        denom = e1[1]^2 + e1[2]^2 + e2[1]^2 + e2[2]^2
        val = abs(x2[:, i]' * E * x1[:, i])
        d[i] = val / sqrt(denom + 1e-12)
    end
    return d
end

"""
    essential_ransac(uv1, uv2, thresh_pix, n_iter, rng) -> inlier_mask

Robust (RANSAC) essential-matrix estimation to reject outlier correspondences.
Return a boolean inlier mask of same length as the correspondences.
"""
function essential_ransac(uv1::AbstractMatrix, uv2::AbstractMatrix,
                          thresh_pix::Real=2.0, n_iter::Int=200,
                          rng::AbstractRNG=Random.default_rng())
    n = size(uv1, 2)
    x1, _ = normalize_pts(uv1); x2, _ = normalize_pts(uv2)
    thresh = thresh_pix / 1000.0  # normalized-scale threshold (empirically small)
    best_mask = falses(n)
    best_count = 0
    if n < 8
        return best_mask
    end
    for it in 1:n_iter
        idx = randperm(rng, n)[1:8]
        E = eight_point_E(x1[:, idx], x2[:, idx])
        if any(!isfinite, E); continue; end
        d = sampson_distance(E, x1, x2)
        mask = d .< thresh
        c = count(mask)
        if c > best_count
            best_count = c; best_mask = mask
        end
    end
    return best_mask
end

"""
    triangulate_linear(uv1, T1, uv2, T2, cam) -> SVector{3}
Linear (DLT) triangulation of a 3D point from two views.
"""
function triangulate_linear(uv, T, cam::PinholeCamera)
    # uv is 2 x 2 matrix: columns are the two observations; T tuple of poses
    return triangulate_linear(uv[:, 1], T[1], uv[:, 2], T[2], cam)
end
function triangulate_linear(u1::AbstractVector, T1, u2::AbstractVector, T2, cam::PinholeCamera)
    K = [cam.fx 0 cam.cx; 0 cam.fy cam.cy; 0 0 1]
    P1 = K * T1[1:3, 1:4]
    P2 = K * T2[1:3, 1:4]
    A = zeros(4, 4)
    A[1, :] = u1[1] * P1[3, :] - P1[1, :]
    A[2, :] = u1[2] * P1[3, :] - P1[2, :]
    A[3, :] = u2[1] * P2[3, :] - P2[1, :]
    A[4, :] = u2[2] * P2[3, :] - P2[2, :]
    _, _, V = svd(A)
    X = V[:, end]
    return SVector{3}(X[1]/X[4], X[2]/X[4], X[3]/X[4])
end
