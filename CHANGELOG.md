# Changelog

## [1.0.0] — 2026-12-11

### Added
- **Lie-group kernels (`src/lie/`)**
  - `SO(3)`: closed-form Rodrigues exponential/logarithmic maps with Taylor
    branches near the identity, hat/vee operators, and left/right Jacobians
    `J_l(φ)`, `J_r(φ)` plus their inverses.
  - `SE(3)`: rigid transform composition, adjoint matrix `Ad_T`, right
    boxplus `X ⊞ δξ` and boxminus `Y ⊟ X`, and the 6×6 right Jacobian.
- **On-manifold IMU preintegration (`src/imu/`)**
  - Forster et al. (2017) integration of high-rate noisy gyro/accel samples,
    9×9 covariance propagation and first-order bias Jacobians
    `∂ΔR/∂b_g`, `∂Δv/∂b_g`, `∂Δv/∂b_a`, `∂Δp/∂b_g`, `∂Δp/∂b_a`.
- **Visual front-end (`src/vision/`)**
  - Pinhole + Brown–Conrady projection and analytic 2×6 pose / 2×3 landmark
    reprojection Jacobians, plus a RANSAC essential-matrix outlier filter.
- **Sparse factor-graph backend (`src/backend/`)**
  - Prior / IMU-preintegration / visual-reprojection factors with Huber loss,
    Levenberg–Marquardt with Schur-complement marginalization of landmarks and
    sparse Cholesky solve of the reduced pose system.
- **Control (`src/control/`)**
  - 6-DoF quadrotor rigid-body dynamics (RK4) and iLQR receding-horizon MPC
    with log-barrier obstacle avoidance.
- **End-to-end closed loop (`src/sim/`)**
  - `run_closed_loop_demo()`: 3D slalom flight driven purely by the noisy VIO
    estimate, never reading ground-truth pose inside the controller.

### Tests
- Lie-group machine-precision round trips and finite-difference Jacobian checks.
- IMU preintegration bias invariance and covariance propagation.
- Sparse bundle-adjustment recovery of a ground-truth trajectory (ATE < 3 cm).
- Closed-loop waypoint tracking and obstacle avoidance.
