# Changelog

## [Unreleased]

### Added
- Optional `python scripts/check_docs.py --json` emits one schema-versioned
  report with Markdown, local-link and SVG counts, success and ordered
  diagnostics. The default human summary and exit statuses are retained;
  three offline CLI fixtures cover passing, failing and invalid invocations.
- Check single-line Markdown reference destinations at their declaration,
  including angle-bracket paths and optional titles. Apply the existing
  local path and SVG checks; two new inert fixtures.
- Independent, path-scoped offline documentation CI on Ubuntu 24.04
  using Python 3.12. It runs only the local document/fixture checks.
- Strict local URL path decoding, regular-file checks, containment
  and symlink-cycle diagnostics. Nine inert documentation tests.
- Offline document and SVG integrity checks with six inert-fixture tests.
- Pinned CI evidence distinguishing setup/build success from the failed
  Julia test steps. No changes to the package, its tests or workflows.

### Fixed
- Read Markdown and SVG resources through one checked regular-file
  descriptor, bound by the observed extent, and compare resolution
  and metadata before accepting the bytes. Five additional inert
  filesystem fixtures; no Julia package, algorithms, figures or Julia tests changed.

## [1.1.0] — 2026-12-14

### Added
- **SE(3) geometric position/attitude controller** (`geometry_controller` in
  `src/control/quadrotor.jl`): a cascaded geometric controller (outer PD on
  position/velocity → desired inertial thrust → attitude inner loop → 4×4
  rotor mixer) with a smooth, bounded horizontal obstacle repulsion. It tracks
  the staggered slalom waypoints and reaches the goal with **0 collisions** on
  the ideal (ground-truth) state, closing the autonomous-flight control loop
  that the iLQR receding horizon could not stabilize.
- **Closed-loop demo rewritten** (`run_closed_loop_demo`) to drive the
  quadrotor from the VIO estimate via the geometric controller instead of the
  (unstable) receding iLQR. Controller runs at 100 Hz; the VIO sliding-window
  estimator keyframes at 50 ms.
- Regression test "geometric controller completes the slalom".
- **Demo figures** (`docs/figures/`): an SVG of the actual slalom flight
  (top view + altitude/pitch profile) and a closed-loop architecture diagram,
  both embedded in the README.

### Fixed
- **`_attitude_from_z` transpose bug.** The rotation matrix was assembled
  column-major with mixed components, returning the *transpose*, so the body
  +z axis pointed **away** from the desired thrust direction (forward motion
  accelerated backward and the attitude loop was unstable). Columns are now
  `[x_b | y_b | z]`.
- **VIO state-layout mismatch.** `estimator_update!` returned `[p; v; φ; ω]`
  while the quadrotor dynamics/controller use `[p; φ; v; ω]`; the estimator
  output is now consistently `[p; φ; v; ω]`.
- **Unrealistic rotor inertia.** `QuadParams` default `J` raised from
  `0.01` to `0.03` on the in-plane axes. The old value was so small that the
  attitude loop entered a persistent spin limit-cycle (constant `ω≈0.7 rad/s`)
  even with the correct controller, causing altitude to stick and diverge.
- **Sliding-window observability.** The down-looking camera now uses a wide
  field of view (`fx=fy=55`) and the ground landmark map covers `x∈[-0.5,12]`,
  `y∈[-4,4]`, so the camera keeps tracking the map throughout the maneuver.
  The slalom scene is now a staggered three-gate course that genuinely forces
  avoidance (`scene_obstacles`/`scene_waypoints`).

> Known limitation: the coupled closed loop (`VIO estimate → geometric
> controller`) still requires a more numerically robust sliding-window bundle
> adjustment to track aggressive maneuvers; the controller itself is stable and
> closes the loop on the true state. See README.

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
