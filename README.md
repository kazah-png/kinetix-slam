<p align="center"><img src="docs/logo.svg" width="96" alt="KINETIX-SLAM logo"/></p>

# KINETIX-SLAM

**Lie-Group Visual-Inertial Odometry & Nonlinear MPC Engine (Julia)**

A self-contained 3D **Visual-Inertial Odometry (VIO) factor-graph solver** and
**nonlinear Model-Predictive-Control (iLQR / MPC) engine**, written from scratch
in Julia using only the **Standard Library**, `StaticArrays` and `Test` — with
**zero** external SLAM or trajectory-optimization packages.

Unlike naive Euler-angle estimators (which suffer gimbal lock and linearization
drift), KINETIX-SLAM works directly on the **Special Euclidean / Orthogonal Lie
groups** `SE(3)` and `SO(3)`, using:

* exact closed-form exponential / logarithmic maps and **right Jacobians**
  `J_r(φ)` (with Taylor branches near the identity and an `atan2`-based log that
  stays machine-precision even at angles arbitrarily close to `π`),
* **Forster et al. (2017) on-manifold IMU preintegration** with analytical bias
  Jacobians and a `9×9` covariance,
* a **sparse Levenberg–Marquardt factor-graph optimizer** with **Schur-complement
  marginalization** of 3D landmarks and a sparse Cholesky solve,
* an **Iterative LQR (iLQR)** trajectory optimizer guiding a `6-DoF` quadrotor
  through `3D` obstacle fields using the live estimated state,
* an end-to-end **closed-loop simulation** feeding noisy IMU + camera into VIO
  and then into the iLQR controller.

---

## Repository layout

```text
kinetix-slam/
├── Project.toml              # Julia package manifest (name, UUID, stdlib deps)
├── README.md
├── LICENSE                   # MIT
├── CHANGELOG.md
├── .gitignore
├── .github/workflows/ci.yml
├── src/
│   ├── KinetixSLAM.jl        # package entry point & run_closed_loop_demo()
│   ├── lie/so3.jl            # SO(3) exp/log, hat/vee, left & right Jacobians
│   ├── lie/se3.jl            # SE(3) transforms, Adjoint, boxplus/boxminus
│   ├── imu/preintegration.jl # Forster on-manifold IMU preintegration
│   ├── vision/camera.jl      # pinhole + Brown–Conrady projection, Jacobians
│   ├── vision/frontend.jl    # synthetic world, 8-point RANSAC essential matrix
│   ├── backend/factor_graph.jl # prior / IMU / visual factors & residuals
│   ├── backend/optimizer.jl  # sparse LM with Schur-complement marginalization
│   ├── control/quadrotor.jl  # 6-DoF quadrotor dynamics (RK4) + linearization
│   ├── control/ilqr_mpc.jl   # iLQR with log-barrier obstacle avoidance
│   └── sim/closed_loop.jl    # end-to-end VIO + MPC flight simulation
├── test/                     # lie groups, IMU preint, BA, closed-loop MPC
└── docs/
    ├── LIE_MANIFOLDS.md      # SO(3)/SE(3) maps, right Jacobians, Schur
    └── VIO_AND_MPC.md        # IMU preintegration, sliding-window, iLQR Riccati
```

## Quick start

```julia
julia> using Pkg; Pkg.activate("."); Pkg.instantiate()
julia> include("src/KinetixSLAM.jl"); using .KinetixSLAM

# run the full test suite (CI equivalent)
julia> using Pkg; Pkg.test()                       # or the local runner:
julia> # include("test/runtests.jl")

# run the closed-loop VIO + MPC flight demo
julia> result = run_closed_loop_demo()
```

## Lie-group kernels

On `SO(3)` the group elements are rotation matrices with the hat operator
`(·)^: ℝ³ → 𝔰𝔬(3)`. The exponential map is Rodrigues,

$$
\exp(\boldsymbol\phi^\wedge)=\mathbf I + \frac{\sin\|\boldsymbol\phi\|}{\|\boldsymbol\phi\|}
\boldsymbol\phi^\wedge
+ \frac{1-\cos\|\boldsymbol\phi\|}{\|\boldsymbol\phi\|^2}(\boldsymbol\phi^\wedge)^2,
$$

with a Taylor branch `exp(x^) ≈ I + x^ + ½(x^)²` for `‖φ‖ < 10⁻⁷`. The **right
Jacobian** used throughout the factor graph is the one verifying

$$
J_r(\phi) = \left(\mathbf I - \frac{1-\cos\theta}{\theta^2}[\phi]_\times +
\frac{\theta-\sin\theta}{\theta^3}[\phi]_\times^2\right)^{-1},\qquad
\log(\operatorname{Exp}(\phi)\operatorname{Exp}(\varepsilon))
= \phi + J_r(\phi)\,\varepsilon + O(\|\varepsilon\|^2),
$$

which is validated in `test/test_lie_groups.jl` against the central finite
difference to `10⁻¹¹`. On `SE(3)` the boxplus / boxminus operators are

$$
\mathcal X \boxplus \delta\boldsymbol\xi = \mathcal X \exp(\delta\boldsymbol\xi^\wedge),
\qquad
\mathcal Y \boxminus \mathcal X = \log(\mathcal X^{-1}\mathcal Y)^\vee,
$$

and the adjoint representation is $\operatorname{Ad}_{T} = \begin{bmatrix}R & t^\wedge R\\0 & R\end{bmatrix}$.

## IMU preintegration (Forster et al. 2017)

Between two keyframes separated by time `Δt`, high-rate noisy gyroscope
`ω̃_k` and accelerometer `ã_k` samples (200 Hz) are integrated on the manifold,

$$
\begin{aligned}
\Delta \mathbf R &\leftarrow \Delta \mathbf R \,\operatorname{Exp}\!\big((\tilde\omega_k - b_g)\Delta t\big), \\
\Delta \mathbf v &\leftarrow \Delta \mathbf v + \Delta \mathbf R\,(\tilde a_k - b_a)\Delta t, \\
\Delta \mathbf p &\leftarrow \Delta \mathbf p + \Delta \mathbf v\,\Delta t + \tfrac12 \Delta\mathbf R\,(\tilde a_k-b_a)\Delta t^2,
\end{aligned}
$$

together with the `9×9` noise covariance `Σ_ij` (via the Forster
`(A, B)` transition / noise matrices) and the first-order bias Jacobians
`∂ΔR/∂b_g`, `∂Δv/∂b_g`, `∂Δv/∂b_a`, `∂Δp/∂b_g`, `∂Δp/∂b_a`. During bundle
adjustment the biases are updated with a *linear* correction

$$
\Delta\tilde{\mathbf R}(b+\delta b) \approx
\Delta\tilde{\mathbf R}(b)\operatorname{Exp}\!\big((J_{\Delta R}^{g}\,\delta b)^\wedge\big),
\quad
\Delta\tilde{\mathbf v} \approx \Delta\mathbf v + J_{\Delta v}^{g}\,\delta b_g + J_{\Delta v}^{a}\,\delta b_a,
\qquad
\text{etc.}
$$

so the raw samples never need to be re-integrated.

## Sparse factor-graph optimization

The optimizer minimizes the Mahalanobis objective

$$
\min_{\mathcal X}\;
\|\mathbf r_0\|_{\Sigma_0}^2 +
\sum_{(i,j)}\|\mathbf r_{\mathcal I_{ij}}(\mathcal X)\|_{\Sigma_{ij}}^2 +
\sum_{(i,l)} \rho_{\mathrm{Huber}}\!\Big(\|\mathbf r_{\mathcal C_{il}}(\mathcal X)\|^2\Big),
$$

over keyframe poses, velocities, IMU biases and 3D landmarks. Gauss–Newton
normal equations `H δ = -g` are solved with Levenberg–Marquardt damping and a
**Schur complement** that eliminates the block-diagonal landmark Hessian `H_ll`
(one `3×3` inverse per landmark, `O(M)` time), then factorizes the reduced pose
system with sparse Cholesky and back-substitutes the landmark updates:

$$
\mathbf R = \mathbf H_{pp} - \mathbf H_{pl}\mathbf H_{ll}^{-1}\mathbf H_{lp},
\qquad
\mathbf{\delta} \mathbf P = -\mathbf R^{-1}\big(\mathbf g_p - \mathbf H_{pl}\mathbf H_{ll}^{-1}\mathbf g_l\big).
$$

In the verification suite this recovers a ground-truth `3D` trajectory from
noisy IMU + pixel measurements (with **15% outlier correspondences**, handled by
the Huber loss) to an **absolute trajectory error `ATE_RMSE < 0.03 m`**.

## iLQR nonlinear MPC

A `12`-state `6-DoF` quadrotor `x = (p, φ, v, ω)` with `R = Exp(φ) ∈ SO(3)` is
actuated by four rotor thrusts `u = [f₁,f₂,f₃,f₄]`. The discrete RK4
linearization `(A_k, B_k)` feeds the **backward Riccati pass**

$$
\begin{aligned}
Q_u &= l_u + B_k^\top V_x, & Q_{uu} &= l_{uu} + B_k^\top V_{xx}B_k, \\
K_k &= -Q_{uu}^{-1}Q_{ux}, & k_k &= -Q_{uu}^{-1}Q_u, \\
V_x &= Q_x + K_k^\top Q_u, & V_{xx} &= Q_{xx} - K_k^\top Q_{uu}K_k,
\end{aligned}
$$

with Levenberg–Marquardt regularization on `Q_uu` and an Armijo line-search
forward rollout that accumulates smooth **log-barrier** penalties around
cylindrical obstacles.

## Closed-loop control & current status

The end-to-end demo (`run_closed_loop_demo`) couples the VIO sliding-window
estimator with a **cascaded SE(3) geometric controller** (`geometry_controller`):

* an outer PD loop computes a desired inertial acceleration,
* the desired **thrust** is applied along the body `+z` and the attitude error
  `e_R = ½(R_dᵀR − RᵀR_d)∨` drives a torque inner loop,
* a `4×4` rotor **mixer** recovers `u = [f₁,f₂,f₃,f₄]`,
* a smooth, bounded horizontal repulsion keeps the vehicle away from the
  slalom gates.

Given the **true state** the geometric controller tracks the staggered
three-gate slalom and reaches the goal with **zero collisions** (regression
covered by the test suite). Two genuine bugs were fixed to reach this point —
`_attitude_from_z` returned the *transpose* of the desired attitude (so the
body `+z` pointed away from the thrust direction), and the VIO estimator
emitted `[p; v; φ; ω]` while the dynamics use `[p; φ; v; ω]` — plus the rotor
inertia was raised from the unrealistically small `J=0.01` (which caused a
persistent attitude spin limit-cycle) to `J=(0.03, 0.03, 0.06)`.

> **Known limitation:** feeding the *noisy VIO estimate* back through the
> controller still makes the coupled loop diverge on aggressive maneuvers — the
> sliding-window bundle-adjustment backend is not yet numerically robust enough
> to track the fast, high-tilt slalom (the estimator only converges cleanly on
> the gentle, near-noise-free case exercised by the VIO test). The inner control
> loop itself is stable; hardening the estimator's sliding-window optimization
> is the remaining open item.

## Demonstrations

The figures below are generated from the actual physics simulation (not
hand-drawn): the ground-truth state is fed to `geometry_controller`, which flies
the quadrotor through the staggered three-gate slalom and reaches the goal with
**zero collisions**.

**Top view** — the blue→orange trajectory weaves up, down and up around the
three red gates, hitting each waypoint, while the right-hand panel shows that
altitude stays pinned at `z = 1 m` and the pitch stays within a few degrees.

<p align="center"><img src="docs/figures/slalom_trajectory.svg" width="640" alt="Slalom trajectory, top view and altitude/pitch profile"/></p>

**Closed-loop architecture** — the end-to-end data flow: noisy IMU + camera
feed the sliding-window VIO factor graph, whose estimate `x̂` drives the SE(3)
geometric controller, and the rotor commands `u` actuate the RK4 quadrotor
before re-entering the sensors.

<p align="center"><img src="docs/figures/closed_loop_architecture.svg" width="640" alt="Closed-loop VIO + control architecture"/></p>

All figures are editable SVGs under [`docs/figures/`](docs/figures/).

## Testing

Run `julia --project=. test/runtests.jl` (or `Pkg.test()` in CI). The bundled
`ci.yml` runs on `julia 1.10` and `julia 1`.

### Recorded CI evidence

The [December 14, 2026 run](https://github.com/kazah-png/kinetix-slam/actions/runs/49191530712)
for [b137327](https://github.com/kazah-png/kinetix-slam/commit/b1373277a7a9828cd13b169ef02db708bcd775f6)
did not complete the test matrix successfully. The Julia 1.13.5 test
step reported that the package project lacked the required name and UUID
entries; the Julia 1.10.14 test step also failed and its job was marked
cancelled. Coverage steps did not run. The build/setup steps alone
are not evidence that the suite passed. This is a pinned observation
for that commit; it is not a new local Julia test result.

### Offline documentation checks

The documentation assets can be checked with Python 3.9+ alone:

```bash
python3 scripts/check_docs.py
python3 -m unittest discover -s scripts -p 'test_*.py'
```

This checks local inline Markdown links, single-line reference definitions
and quoted HTML resource paths outside fenced examples. Reference
destinations are checked once at their declaration (even if unused),
with optional titles and angle-bracket paths; footnotes are not definitions.
It decodes local URL paths once, rejects malformed
escapes, control characters, absolute paths and backslashes, and verifies
that targets stay inside the checkout. Only regular documents and SVGs
are read, and only regular files or directories are accepted as link
targets. Symlink cycles and nonregular paths are reported rather than
opened. Each document or SVG is read through one checked regular-file
descriptor, using nonblocking/no-follow flags where available, a bound
based on the observed size, and identity, extent and timestamp comparison
before and after reading. Stable in-checkout symlinks remain accepted.
This is a best-effort consistency check, not an atomic filesystem snapshot.
Existing SVG files are parsed only as XML. Sixteen regression tests
use inert text and SVG fixtures, including partial reads and replacement
cases where supported. The independent [documentation
workflow](.github/workflows/docs-check.yml) uses Ubuntu 24.04 and Python
3.12 with read-only permissions. It does not retrieve remote links,
validate heading anchors, render figures, load the Julia package, or
validate algorithm or experimental results. The Julia CI issue above
remains separate from these documentation checks.

## License

MIT — see [`LICENSE`](LICENSE).
