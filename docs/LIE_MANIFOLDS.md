# Lie Manifolds: SO(3) & SE(3)

This note derives the exponential / logarithmic maps, the right Jacobians
`J_r(φ)`, the adjoint representation and the Schur complement used by the
sparse backend of KINETIX-SLAM.

## 1. SO(3)

The rotation matrix `R ∈ SO(3)` is represented through the skew-symmetric hat
operator `(·)^: ℝ³ → 𝔰𝔬(3)`,

$$
\boldsymbol\phi^\wedge =
\begin{bmatrix}
0 & -\phi_3 & \phi_2\\
\phi_3 & 0 & -\phi_1\\
-\phi_2 & \phi_1 & 0
\end{bmatrix},
\qquad
[\boldsymbol\phi]_\times \mathbf v = \boldsymbol\phi \times \mathbf v.
$$

### 1.1 Exponential map — Rodrigues formula

For a rotation vector `φ` with `θ = ‖φ‖`,

$$
\exp(\boldsymbol\phi^\wedge) = \mathbf I +
\frac{\sin\theta}{\theta}\boldsymbol\phi^\wedge +
\frac{1-\cos\theta}{\theta^2}(\boldsymbol\phi^\wedge)^2.
$$

For `θ < 10⁻⁷` the `0/0` singularities are avoided with the Taylor series
`exp(x^) ≈ I + x^ + ½(x^)²` (see `so3.jl::so3_exp`).

### 1.2 Logarithmic map

The inverse uses `c = (tr(R)−1)/2 = cos θ` and `s₂ = (R − Rᵀ)∨ = 2 sin θ a`
(a = axis). Because `sin θ` (from the skew part) is accurate to machine
precision and `cos θ` (from the trace) is accurate, combining them with
`θ = atan2(s, c)` keeps the result **well conditioned near the identity AND
near ±π** (unlike the classical `θ/(2 sinθ)` factor, which blows up the
conditioning as `θ → π`). The recovered vector is `φ = θ a`.

### 1.3 Right Jacobian

The **right Jacobian** in the convention required by the factor graph verifies

$$
\log\!\big(\operatorname{Exp}(\phi)\,\operatorname{Exp}(\varepsilon)\big)
= \phi + J_r(\phi)\,\varepsilon + O(\|\varepsilon\|^2),
$$

whose closed form is the inverse of the left Jacobian

$$
J_l(\phi) = \mathbf I +
\frac{1-\cos\theta}{\theta^2}[\phi]_\times +
\frac{\theta-\sin\theta}{\theta^3}[\phi]_\times^2,
\qquad
J_r(\phi) = J_l(\phi)^{-1}.
$$

`test/test_lie_groups.jl` verifies `J_r(φ)` against the central finite
difference of `log(Exp(φ)Exp(ε))` to `10⁻¹¹`.

## 2. SE(3)

A rigid transform `T = [R t; 0 1]` with twist `ξ = (ρ, φ)` has exponential

$$
\exp(\boldsymbol\xi^\wedge) =
\begin{bmatrix}
\operatorname{Exp}(\phi) & J_l(\phi)\rho\\
0 & 1
\end{bmatrix},
\qquad
J_l(\phi) = \mathbf I +
\frac{1-\cos\theta}{\theta^2}[\phi]_\times+
\frac{\theta-\sin\theta}{\theta^3}[\phi]_\times^2,
$$

and its logarithmic map returns `φ = log(R)`, `ρ = J_l(φ)⁻¹ t`. The **adjoint**

$$
\operatorname{Ad}_T = \begin{bmatrix} R & t^\wedge R \\ 0 & R\end{bmatrix}
$$

acts on twists (it satisfies `Ad_T Ad_S = Ad_{TS}`, checked in the test suite).

### 2.1 Boxplus / boxminus

With a **right** perturbation (the convention used throughout the solver),

$$
\mathcal X \boxplus \delta\boldsymbol\xi = \mathcal X\exp(\delta\boldsymbol\xi^\wedge)
\qquad
\mathcal Y \boxminus \mathcal X = \log(\mathcal X^{-1}\mathcal Y)^\vee .
$$

This is what gives the optimizer a proper Euclidean-space local chart: each
`SE(3)` node is updated as `T ← T Exp(δξ^)`.

## 3. Schur-complement marginalization

Assembling the visual factors yields a sparse normal system partitioned into
pose/IMU variables `P` and landmarks `L`:

$$
\begin{bmatrix}
\mathbf H_{pp} & \mathbf H_{pl}\\
\mathbf H_{pl}^\top & \mathbf H_{ll}
\end{bmatrix}
\begin{bmatrix}\delta\mathbf P\\ \delta\mathbf L\end{bmatrix}
= -
\begin{bmatrix}\mathbf g_p\\ \mathbf g_l\end{bmatrix}.
$$

Because a landmark only couples to the poses that observe it, `H_ll` is
**block-diagonal** with `3×3` blocks. Marginalizing:

$$
\mathbf R = \mathbf H_{pp} - \mathbf H_{pl}\mathbf H_{ll}^{-1}\mathbf H_{pl}^\top
\;\Longrightarrow\;
\mathbf R\,\delta\mathbf P = -\big(\mathbf g_p - \mathbf H_{pl}\mathbf H_{ll}^{-1}\mathbf g_l\big),
$$

then recovering the landmarks with one back-substitution
`δL_l = -H_ll⁻¹ (g_l + H_lp δP)`. This is `O(M)` in the number of landmarks
(one `3×3` inverse per landmark) and the reduced pose system is solved with a
sparse Cholesky factorization. See `backend/optimizer.jl::lm_step`.
