# VIO & MPC: IMU preintegration, sliding-window BA and iLQR

## 1. On-manifold IMU preintegration (Forster et al. 2017)

Let `ω̃_k`, `ã_k` be the `k`-th raw gyroscope / accelerometer sample taken at
`Δt` seconds with biases `b_g`, `b_a`. The relative increments between keyframes
`i` and `j` are integrated on the manifold:

$$
\begin{aligned}
\Delta\mathbf R &\leftarrow \Delta\mathbf R \,\operatorname{Exp}\!\big((\tilde\omega_k-b_g)\Delta t\big), \\
\Delta\mathbf v &\leftarrow \Delta\mathbf v + \Delta\mathbf R\,(\tilde a_k-b_a)\Delta t, \\
\Delta\mathbf p &\leftarrow \Delta\mathbf p + \Delta\mathbf v\,\Delta t + \tfrac12\Delta\mathbf R\,(\tilde a_k-b_a)\Delta t^2 .
\end{aligned}
$$

The **noise covariance** propagates through the Forster transition and noise
coupling matrices (`9×9` error state),

$$
\Sigma \leftarrow \mathbf A\Sigma\mathbf A^\top + \mathbf B\,\text{diag}(\eta_g^2I_3,\eta_a^2I_3)\,\mathbf B^\top,
$$

and the **bias Jacobians** (implemented in `imu/preintegration.jl`) let the
measurement be re-evaluated at a biased operating point without re-integrating:

$$
\Delta\tilde{\mathbf R}(b+\delta b) \approx
\Delta\tilde{\mathbf R}(b)\,\operatorname{Exp}\!\big((J_{\Delta R}^{g}\,\delta b_g)^\wedge\big),\qquad
\Delta\tilde{\mathbf v} \approx \Delta\mathbf v + J_{\Delta v}^{g}\delta b_g + J_{\Delta v}^{a}\delta b_a,
$$

and analogously for `Δp`. The invariance of these Jacobians is validated in
`test/test_imu_preint.jl` by re-integrating at a perturbed bias.

### 1.1 IMU residual

With gravity `g`, at states `x_i` and `x_j` the measurement residual is

$$
\mathbf r_{\mathcal I_{ij}} =
\begin{bmatrix}
\log\!\big(\Delta\tilde{\mathbf R}^\top \mathbf R_i^\top\mathbf R_j\big)^\vee\\
\mathbf R_i^\top(\mathbf v_j-\mathbf v_i-\mathbf g\,\Delta t)-\Delta\tilde{\mathbf v}\\
\mathbf R_i^\top(\mathbf p_j-\mathbf p_i-\mathbf v_i\Delta t-\tfrac12\mathbf g\Delta t^2)-\Delta\tilde{\mathbf p}
\end{bmatrix},
$$

with `ΔR̃, Δṽ, Δp̃` the bias-corrected increments. The analytical Jacobians
(`backend/factor_graph.jl::imu_jacobians`) are checked against the finite
difference of the residual.

## 2. Visual front-end and robust loss

Each visual factor is

$$
\mathbf r_{\mathcal C_{il}} = \mathbf u_{il} - \pi(\mathbf p_l^{(w)};\; \mathbf T_i),
$$

where `π` is the pinhole + Brown–Conrady projection. The analytic `2×6` pose
Jacobian and `2×3` landmark Jacobian come from the chain rule over
`p_c = R p_w + t` (see `vision/camera.jl`). Outlier correspondences are handled
both by an **8-point essential-matrix RANSAC** filter (`vision/frontend.jl`) and
by a **Huber** robust loss

$$
\rho_{\mathrm{Huber}}(s) =
\begin{cases}
\tfrac12 s^2 & |s|\le\delta,\\
\delta(s-\tfrac12\delta) & |s|>\delta,
\end{cases}
\qquad
w = \frac{\partial \rho}{\partial s}\frac{1}{s} =
\begin{cases}
1 & |s|\le\delta,\\
\delta/|s| & |s|>\delta.
\end{cases}
$$

## 3. Sliding-window bundle adjustment

The optimizer maintains a window of the most recent keyframes. Each update
* predicts the new keyframe pose/velocity from the IMU preintegration,
* appends its visual factors,
* slides out the oldest keyframe,
* and runs a few Levenberg–Marquardt iterations with the Schur complement of
  §3 of [LIE_MANIFOLDS](LIE_MANIFOLDS.md) to refine the window against the
  known landmark map (which anchors the absolute frame).

The extracted newest pose `(p̂, v̂, R̂, b̂)` is the **only** state the MPC
controller may read — the simulator's ground-truth pose is never used inside
the controller.

## 4. Quadrotor model

The `12`-state `6-DoF` quadrotor `x = [p; φ; v; ω]` with `R = Exp(φ) ∈ SO(3)`
has continuous dynamics

$$
\begin{aligned}
\dot{\mathbf p} &= \mathbf v, &
\dot{\mathbf v} &= \tfrac{T}{m}\mathbf R\mathbf e_3 - \mathbf g\mathbf e_3, &
\mathbf e_3 &= (0,0,1),\\
\dot{\boldsymbol\phi} &= J_r^{-1}(\boldsymbol\phi)\, \boldsymbol\omega, &
\boldsymbol I\,\dot{\boldsymbol\omega} &= \boldsymbol\tau - \boldsymbol\omega\times \boldsymbol I\boldsymbol\omega,
\end{aligned}
$$

integrated with **RK4** and actuated by four rotor forces
`u = [f₁,f₂,f₃,f₄]` through the mixer `T = Σf_k`, `τ = (L(f₁−f₃), L(f₂−f₄), c(f₁−f₂+f₃−f₄))`.
The continuous linearization is provided both analytically
(`control/quadrotor.jl::analytic_linearize`) and by finite differences
(`quadrotor_linearize`).

## 5. Iterative LQR (iLQR)

Given a nominal trajectory `(x̄_k, ū_k)`, the discrete RK4 map
`x_{k+1}=f(x_k,u_k)` is linearized to `(A_k,B_k)`. With a quadratic-plus-barrier
stage cost `l(x,u)`, the **backward Riccati pass** computes, backward from the
terminal cost,

$$
\begin{aligned}
Q_x &= l_x + A_k^\top V_x, & Q_u &= l_u + B_k^\top V_x,\\
Q_{xx} &= l_{xx} + A_k^\top V_{xx}A_k, & Q_{ux} &= B_k^\top V_{xx}A_k, &
Q_{uu} &= l_{uu} + B_k^\top V_{xx}B_k,
\end{aligned}
$$

regularizes `Q_uu ← Q_uu + λ I` (Levenberg–Marquardt) so it stays positive
definite, and produces the gains

$$
K_k = -Q_{uu}^{-1}Q_{ux},\qquad k_k = -Q_{uu}^{-1}Q_u,\qquad
V_x = Q_x + K_k^\top Q_u,\qquad
V_{xx} = Q_{xx} - K_k^\top Q_{uu}K_k.
$$

A forward **Armijo line search** then rolls out candidate trajectories

$$
u_k = \bar u_k + \varepsilon k_k + K_k\big(x_k - \bar x_k\big)
$$

clipping rotors to `[u_min, u_max]` and accumulating the stage cost together
with the log-barrier obstacle penalties. Re-solving in a receding horizon
(warm-started from the previous solution) gives a stable regulator that tracks
the active waypoint while the barrier keeps the vehicle clear of the cylinders.

## 6. Closed-loop flight

`run_closed_loop_demo()` couples the pieces: the quadrotor physics produce
ground-truth motion; a down-looking camera + IMU provide noisy measurements to
the sliding-window estimator; the estimator's output `(p̂,v̂,R̂,b̂)` feeds the
iLQR controller; and only the commanded rotors are returned to the simulator.
The controller therefore never reads ground-truth pose.
