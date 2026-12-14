# ============================================================================
#  KinetixSLAM.jl -- Lie-group visual-inertial odometry & nonlinear MPC engine
#
#  A self-contained Julia package (Standard Library + StaticArrays only) that
#  implements, from first principles:
#    * SO(3) / SE(3) Lie-group kernels (exp/log, adjoints, boxplus/boxminus),
#    * on-manifold Forster IMU preintegration with bias Jacobians & covariance,
#    * a projective camera model with analytic reprojection Jacobians and a
#      RANSAC essential-matrix outlier filter,
#    * a sparse factor-graph optimizer (prior + IMU + visual factors) using
#      Levenberg–Marquardt with Schur-complement marginalization of landmarks,
#    * a 6-DoF quadrotor model and an iLQR nonlinear MPC with log-barrier
#      obstacle avoidance,
#    * an end-to-end closed-loop flight simulation driven purely by the noisy
#      VIO estimate.
# ============================================================================

module KinetixSLAM

using LinearAlgebra
using SparseArrays
using StaticArrays
using Random

export so3_exp, so3_log, hat, vee, so3_Jleft, so3_Jright,
       so3_Jleft_inv, so3_Jright_inv,
       se3_exp, se3_log, adjoint_se3, Ad, ⊕, ⊞, ⊖, ⊟, inverse_pose,
       se3_Jright,
       IMUPreint, preintegrate, bias_correct, GRAVITY,
       PinholeCamera, project, reproj_jacobians,
       generate_world, observe, essential_ransac, triangulate_linear,
       KeyframeState, VisualFactor, IMUFactor, FactorGraph,
       imu_residual, imu_jacobians, visual_residual, prior_residual,
       bias_rw_residual, optimize, absolute_trajectory_error,
       QuadParams, dynamics, step, mixer, state_R, quadrotor_linearize,
       analytic_linearize, geometry_controller, _attitude_from_z,
       CylinderObstacle, ILQRParams, solve_ilqr,
       run_closed_loop_demo

include("lie/so3.jl")
include("lie/se3.jl")
include("imu/preintegration.jl")
include("vision/camera.jl")
include("vision/frontend.jl")
include("backend/factor_graph.jl")
include("backend/optimizer.jl")
include("control/quadrotor.jl")
include("control/ilqr_mpc.jl")
include("sim/closed_loop.jl")

end # module KinetixSLAM
