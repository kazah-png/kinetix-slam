# Changelog

## [1.0.1] — 2026-12-11

### Fixed
- **Quadrotor controller stability.** The iLQR stage/terminal cost now penalizes
  the **deviation of the rotor commands from the hover trim** `u_trim = mg/4`
  (i.e. `½(u−u_trim)ᵀR(u−u_trim)`) instead of the raw control `½uᵀRu`. This is
  the standard trim-shifted control cost: hovering thrust is no longer taxed,
  so the controller holds the equilibrium exactly instead of slowly drifting
  and oscillating in altitude. A regression test (`test_closed_loop_mpc.jl`,
  "iLQR holds a hover setpoint") verifies the quadrotor holds its position with
  `< 0.05 m` drift over many receding-horizon steps.

  > Note: this stabilizes the hover/regulation equilibrium. Fully robust
  > receding-horizon tracking of **translational** maneuvers (autonomous slalom
  > to a distant goal with 0 collisions) remains an open item — see README.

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
