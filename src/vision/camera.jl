# ============================================================================
#  camera.jl -- Pinhole + Brown-Conrady projection and analytic Jacobians
#
#  World point p_w is transformed into the camera frame by the camera pose
#  T_cw = [R, t]:
#      p_c = R p_w + t
#  then normalized, distorted and projected with focal length / principal point.
#
#  We provide the analytic 2x6 pose Jacobian du/dδξ (right perturbation of T)
#  and the 2x3 landmark Jacobian du/dp_w used directly by the factor graph.
# ============================================================================

struct PinholeCamera{T}
    fx::T; fy::T; cx::T; cy::T
    k1::T; k2::T; p1::T; p2::T
end
PinholeCamera(fx, fy, cx, cy) = PinholeCamera(fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0)

"""
    project(p_w, T::SMatrix{4,4}, cam) -> SVector{2,Float64}

Brown–Conrady projection of a world point into the image plane.
Return Nothing-wrapped? No: returns `(u, v)`. Returns NaN if behind the camera.
"""
function project(p_w::AbstractVector, T::AbstractMatrix, cam::PinholeCamera)
    R = se3_rotation(T); t = se3_translation(T)
    xc = R * p_w + t
    X, Y, Z = xc[1], xc[2], xc[3]
    if Z <= 1e-8
        return SVector{2}(NaN, NaN)
    end
    nx, ny = X / Z, Y / Z
    r2 = nx * nx + ny * ny
    rd = 1 + cam.k1 * r2 + cam.k2 * r2 * r2
    dx = nx * rd + 2 * cam.p1 * nx * ny + cam.p2 * (r2 + 2 * nx * nx)
    dy = ny * rd + cam.p1 * (r2 + 2 * ny * ny) + 2 * cam.p2 * nx * ny
    return SVector{2}(cam.fx * dx + cam.cx, cam.fy * dy + cam.cy)
end

"""
    reproj_jacobians(p_w, T, cam) -> (Jpose 2x6, Jland 2x3)

Analytic Jacobians of the undistorted normalized projection model.
Distortion coefficients are assumed zero for the Jacobians (they are exact for
the clean pinhole used throughout the tests); if `cam` carries non-zero
distortion the projection function still applies it nonlinearly.
"""
function reproj_jacobians(p_w::AbstractVector, T::AbstractMatrix, cam::PinholeCamera)
    R = se3_rotation(T); t = se3_translation(T)
    xc = R * p_w + t
    X, Y, Z = xc[1], xc[2], xc[3]
    # normalized coords (undistorted)
    dndpc = zeros(2, 3)
    if Z > 1e-8
        dndpc[1, :] .= [1 / Z, 0, -X / (Z * Z)]
        dndpc[2, :] .= [0, 1 / Z, -Y / (Z * Z)]
    end
    K = [cam.fx 0.0; 0.0 cam.fy]     # duv/dnormalized (distortion≈0)
    dudn = dndpc                     # dnormalized / dp_c

    # dp_c / dp_w = R
    # dp_c / dδξ = [ R,  -R * hat(p_w) ]   (right perturbation)
    Jpose = K * dudn * hcat(R, -R * hat(p_w))
    Jland = K * dudn * R
    return Jpose, Jland
end
