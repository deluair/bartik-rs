# Mathematical Specification: `bartik-rs`

**Shift-Share (Bartik) Instrumental Variables: Rotemberg Weights, BHJ Shock-Level IV, and AKM/AKM0 Exposure-Robust Inference**

---

## 1. Unified Notation and Cross-Paper Rosetta Stone

The shift-share econometrics literature uses conflicting symbol conventions across its three foundational papers. Throughout `bartik-rs` and this specification, we adopt a single canonical notation and map each paper's original symbols explicitly below.

| Concept | `bartik-rs` Canonical | GPSS (2020, AER) | BHJ (2022, REStud) | AKM (2019, QJE) | Dimensions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Locations / regions | $l \in \{1,\dots,L\}$ | $l \in \{1,\dots,L\}$ | $\ell \in \{1,\dots,L\}$ | $i \in \{1,\dots,N\}$ | $L \in \mathbb{N}$ |
| Industries / shocks | $k \in \{1,\dots,K\}$ | $k \in \{1,\dots,K\}$ | $n \in \{1,\dots,N\}$ | $s \in \{1,\dots,S\}$ | $K \in \mathbb{N}$ |
| Panel periods (optional) | $t \in \{1,\dots,T\}$ | $t \in \{1,\dots,T\}$ | $t \in \{1,\dots,T\}$ | — | $T \ge 1$ |
| Outcome vector | $Y$ | $Y$ | $y$ | $Y$ | $\mathbb{R}^{L}$ |
| Endogenous regressor | $X$ | $X$ | $x$ | $Y_2$ (or $X$ in RF) | $\mathbb{R}^{L}$ |
| Location controls | $W$ | $W$ | $w$ | $Z$ | $\mathbb{R}^{L \times p}$ |
| Exposure share matrix | $S = [s_{lk}]$ | $Z = [z_{lk}]$ | $S = [s_{\ell n}]$ | $W = [w_{is}]$ | $\mathbb{R}^{L \times K}$ |
| National / sectoral shocks | $g = (g_1,\dots,g_K)^\top$ | $G = (g_1,\dots,g_K)^\top$ | $g = (g_1,\dots,g_N)^\top$ | $\mathcal{X} = (\mathcal{X}_1,\dots,\mathcal{X}_S)^\top$ | $\mathbb{R}^{K}$ |
| Shift-share (Bartik) IV | $B = S g$ | $B = Z G$ | $z = S g$ | $X = W \mathcal{X}$ | $\mathbb{R}^{L}$ |
| Location weights | $e_l > 0$, $\Omega = \operatorname{diag}(e)$ | $e_l$ (or $1$) | $e_\ell > 0$, $\sum_\ell e_\ell = 1$ | $1$ (or diag. weights) | $\mathbb{R}^{L \times L}$ |
| Sum of shares in location $l$ | $S_l = \sum_{k=1}^K s_{lk}$ | $\sum_k z_{lk}$ | $S_\ell = \sum_n s_{\ell n}$ | $\sum_s w_{is}$ | $\mathbb{R}^{L}$ |
| Average industry exposure | $s_k = \sum_{l=1}^L e_l s_{lk}$ | — | $s_n = \sum_\ell e_\ell s_{\ell n}$ | — | $\mathbb{R}^{K}$ |
| Shock-level controls | $Q$ | — | $q$ | $\tilde{Z}$ | $\mathbb{R}^{K \times p_q}$ |
| Shock clusters | $c(k) \in \{1,\dots,C\}$ | — | $c(n) \in \{1,\dots,C\}$ | $c(s) \in \{1,\dots,C\}$ | $C \le K$ |
| Regional clusters | $m(l) \in \{1,\dots,G\}$ | state/region | state/region | state/region | $G \le L$ |
| Structural parameter | $\beta \in \mathbb{R}$ | $\beta_0$ | $\beta$ | $\beta$ | scalar |

For stacked panel data with $T > 1$ periods, $L$ denotes the total number of location-period observations $(l, t)$ and $K$ denotes the total number of shock-period cells $(k, t)$ unless aggregated by industry $k$ as explicitly indicated in Sections 3.2 and 4.4.

---

## 2. Core Shift-Share Structural Model and Weighted FWL Projection

### 2.1 Structural and First-Stage Equations

Consider the linear instrumental-variables model for location $l \in \{1, \dots, L\}$:
$$
\begin{aligned}
Y_l &= \beta X_l + W_l^\top \delta + \varepsilon_l, \\
X_l &= \pi_1 B_l + W_l^\top \gamma + v_l, \\
B_l &= \sum_{k=1}^K s_{lk} g_k, \qquad \text{i.e., } B = S g \in \mathbb{R}^L,
\end{aligned}
$$
where $W \in \mathbb{R}^{L \times p}$ contains location-level exogenous covariates (typically including a column of ones $\mathbf{1}_L$ and, in incomplete-share designs, the share-sum vector $S_{\text{sum}} = S \mathbf{1}_K$ or exposure-weighted shock controls $S Q$). The reduced-form (OLS) shift-share specification is recovered identically as the special case $X = B$ ($\pi_1 = 1$, $v_l = 0$).

Let $w_l > 0$ be optional non-negative observation weights (e.g., baseline employment or population); if omitted, $w_l = 1$ for all $l$. Define normalized weights
$$
e_l = \frac{w_l}{\sum_{j=1}^L w_j}, \qquad \sum_{l=1}^L e_l = 1, \qquad \Omega = \operatorname{diag}(e_1, \dots, e_L) \in \mathbb{R}^{L \times L}.
$$
The $\Omega$-weighted inner product and norm on $\mathbb{R}^L$ are
$$
\langle u, v \rangle_\Omega = u^\top \Omega v = \sum_{l=1}^L e_l u_l v_l, \qquad \|u\|_\Omega = \sqrt{u^\top \Omega u}.
$$

### 2.2 Numerically Stable Weighted Frisch-Waugh-Lovell (FWL) Projection

Define the $\Omega$-orthogonal residual-maker onto $\operatorname{col}(W)^\perp$:
$$
M_W = I_L - W (W^\top \Omega W)^{+} W^\top \Omega \in \mathbb{R}^{L \times L}.
$$
For any vector or matrix $A \in \mathbb{R}^{L \times m}$, denote its residualized counterpart by $A^\perp = M_W A$. Note the fundamental algebraic identities:
$$
M_W^2 = M_W, \qquad M_W^\top \Omega = \Omega M_W, \qquad M_W^\top \Omega M_W = \Omega M_W, \qquad W^\top \Omega A^\perp = 0.
$$

**Numerical Computation (Zero Normal-Equation Squaring).** Forming $W^\top \Omega W$ squares the condition number $\kappa(\Omega^{1/2} W)$. Instead, `bartik-rs` computes the column-pivoted Householder QR factorization of the weighted control matrix $\tilde{W} = \Omega^{1/2} W \in \mathbb{R}^{L \times p}$:
$$
\tilde{W} \Pi_W = Q_W R_W, \qquad Q_W \in \mathbb{R}^{L \times r_W}, \quad Q_W^\top Q_W = I_{r_W},
$$
where the numerical rank $r_W \le \min(L, p)$ is determined by $|(R_W)_{jj}| > \tau_W$ with rank tolerance
$$
\tau_W = \max(L, p) \cdot \varepsilon_{\text{mach}} \cdot |(R_W)_{00}|, \qquad \varepsilon_{\text{mach}} = 2^{-52} \approx 2.220446049250313 \times 10^{-16}.
$$
Then for any matrix $A \in \mathbb{R}^{L \times m}$ with weighted representation $\tilde{A} = \Omega^{1/2} A$, the residualized weighted matrix is
$$
\tilde{A}^\perp = \Omega^{1/2} A^\perp = \tilde{A} - Q_W (Q_W^\top \tilde{A}), \qquad A^\perp = \Omega^{-1/2} \tilde{A}^\perp.
$$
Because $Q_W$ is orthonormal, $(A^\perp)^\top \Omega B^\perp = (\tilde{A}^\perp)^\top \tilde{B}^\perp$ to full 53-bit precision without ever dividing by $\sqrt{e_l}$ in inner products. If $p = 0$ (no controls), $r_W = 0$ and $A^\perp = A$.

### 2.3 Baseline Estimators and Conventional Inference

With $Y^\perp = M_W Y$, $X^\perp = M_W X$, and $B^\perp = M_W B$:

1. **Shift-Share 2SLS (SSIV / Bartik IV) Estimator:**
   $$
   \hat{\beta}_{\text{SSIV}} = \frac{(B^\perp)^\top \Omega Y^\perp}{(B^\perp)^\top \Omega X^\perp} = \frac{\langle B^\perp, Y^\perp \rangle_\Omega}{\langle B^\perp, X^\perp \rangle_\Omega}, \qquad D \equiv (B^\perp)^\top \Omega X^\perp \neq 0.
   $$
2. **OLS and Reduced-Form Benchmarks:**
   $$
   \hat{\beta}_{\text{OLS}} = \frac{(X^\perp)^\top \Omega Y^\perp}{(X^\perp)^\top \Omega X^\perp}, \qquad \hat{\beta}_{\text{RF}} = \frac{(B^\perp)^\top \Omega Y^\perp}{(B^\perp)^\top \Omega B^\perp}, \qquad \hat{\pi}_1 = \frac{(B^\perp)^\top \Omega X^\perp}{(B^\perp)^\top \Omega B^\perp},
   $$
   satisfying the exact Wald identity $\hat{\beta}_{\text{SSIV}} = \hat{\beta}_{\text{RF}} / \hat{\pi}_1$.
3. **Structural Residuals:**
   $$
   \hat{u} = Y^\perp - \hat{\beta}_{\text{SSIV}} X^\perp \in \mathbb{R}^L, \qquad u(\beta_0) = Y^\perp - \beta_0 X^\perp \in \mathbb{R}^L.
   $$
4. **Conventional Location-Level Variance Estimators (Baseline Comparison):**
   Let $\operatorname{df}_{\text{loc}} = L - r_W - 1$ (requiring $\operatorname{df}_{\text{loc}} \ge 1$ for finite-sample HC1/CR1 adjustments).
   - **Homoskedastic WLS / 2SLS (matching `ivregress 2sls [aw=w]` / `ivreg2 [aw=w]` / R `ivreg(..., weights=w)`):**
     Under analytic weights (`[aw=w]`), each weighted residual $\tilde{\varepsilon}_l = \sqrt{e_l} \varepsilon_l$ has constant variance $\sigma^2 / L$, estimated by $\hat{\sigma}^2_{\text{hom}} = \phi_{\text{hom}} \sum_{l=1}^L e_l \hat{u}_l^2$, giving:
     $$
     \widehat{V}_{\text{hom}}(\hat{\beta}_{\text{SSIV}}) = \frac{\phi_{\text{hom}}}{L} \cdot \frac{\left(\sum_{l=1}^L e_l \hat{u}_l^2\right) \left(\sum_{l=1}^L e_l (B_l^\perp)^2\right)}{D^2} \quad \left(\text{unweighted } e_l = \tfrac{1}{L}: \; \phi_{\text{hom}} \frac{\frac{1}{L}\sum_l \hat{u}_l^2 \cdot \sum_l (B_l^\perp)^2}{\left(\sum_l B_l^\perp X_l^\perp\right)^2}\right),
     $$
     where $\phi_{\text{hom}} = 1$ (asymptotic, `Hc0`) or $\phi_{\text{hom}} = \frac{L}{L - r_W - 1}$ (`small`, `Hc1`).
   - **Eicker-Huber-White (EHW) Heteroskedasticity-Robust 2SLS:**
     $$
     \widehat{V}_{\text{EHW}}(\hat{\beta}_{\text{SSIV}}) = \phi_{\text{EHW}} \cdot \frac{\sum_{l=1}^L \left(e_l B_l^\perp \hat{u}_l\right)^2}{D^2},
     $$
     with $\phi_{\text{EHW}} = 1$ (HC0) or $\phi_{\text{EHW}} = \frac{L}{L - r_W - 1}$ (HC1).
   - **Regional Cluster-Robust (CR1) 2SLS** over $G$ regional clusters $m \in \{1, \dots, G\}$ (e.g., US states):
     $$
     \widehat{V}_{\text{CR}}(\hat{\beta}_{\text{SSIV}}) = \phi_{\text{CR}} \cdot \frac{\sum_{m=1}^G \left(\sum_{l \in m} e_l B_l^\perp \hat{u}_l\right)^2}{D^2}, \qquad \phi_{\text{CR}} = \frac{G}{G - 1} \cdot \frac{L - 1}{L - r_W - 1}.
     $$
   - **Location-Level First-Stage $F$-Statistics:** With first-stage residual $\hat{v} = X^\perp - \hat{\pi}_1 B^\perp$:
     $$
     F_{\text{hom}}^{\text{FS}} = \frac{\hat{\pi}_1^2}{\widehat{V}_{\text{hom}}(\hat{\pi}_1)}, \qquad F_{\text{EHW}}^{\text{FS}} = \frac{\hat{\pi}_1^2}{\widehat{V}_{\text{EHW}}(\hat{\pi}_1)}, \qquad F_{\text{CR}}^{\text{FS}} = \frac{\hat{\pi}_1^2}{\widehat{V}_{\text{CR}}(\hat{\pi}_1)}.
     $$

**Scale Invariance Lemma.** Every estimator and variance formula in Sections 2–5 is homogeneous of degree zero in the weight vector $w \mapsto c w$ ($c > 0$). Normalizing $e_l = w_l / \sum_j w_j$ guarantees identical numerical outputs for any positive rescaling of weights while improving floating-point conditioning.

---

## 3. Goldsmith-Pinkham, Sorkin & Swift (2020, AER): Exact Rotemberg Weights and Overidentification Diagnostics

### 3.1 Exact Rotemberg Weight Decomposition (Proposition 1)

Under the exogenous-shares perspective of Goldsmith-Pinkham, Sorkin & Swift (2020), the shift-share 2SLS estimator using $B = S g$ is numerically equivalent to a linear combination of the $K$ just-identified instrumental-variables estimators that each use a single local industry share column $s_{\cdot k} \in \mathbb{R}^L$ as the sole excluded instrument.

Let $S^\perp = M_W S \in \mathbb{R}^{L \times K}$ with $k$-th column $s_k^\perp = M_W s_{\cdot k}$. By linearity of $M_W$,
$$
B^\perp = M_W (S g) = S^\perp g = \sum_{k=1}^K g_k s_k^\perp.
$$
For each industry $k \in \{1, \dots, K\}$, define the $\Omega$-weighted industry first-stage and reduced-form covariances:
$$
\hat{\pi}_k^{\text{FS}} = (s_k^\perp)^\top \Omega X^\perp = \sum_{l=1}^L e_l s_{lk}^\perp X_l^\perp, \qquad \hat{\pi}_k^{\text{RF}} = (s_k^\perp)^\top \Omega Y^\perp = \sum_{l=1}^L e_l s_{lk}^\perp Y_l^\perp.
$$
Note that by self-adjointness of $M_W$ in the $\Omega$-inner product, $(s_k^\perp)^\top \Omega X^\perp = s_{\cdot k}^\top \Omega X^\perp$ and $(s_k^\perp)^\top \Omega Y^\perp = s_{\cdot k}^\top \Omega Y^\perp$; computing via $S^\top \Omega X^\perp$ and $S^\top \Omega Y^\perp$ avoids $O(L K p)$ residualization for $\alpha_k$ and $\hat{\beta}_k$ alone (while $S^\perp$ is still computed for industry $F_k$, $\operatorname{Var}(s_k^\perp)$, and overidentification tests).

1. **Exact Rotemberg Weight ($\alpha_k$):**
   $$
   \alpha_k = \frac{g_k \hat{\pi}_k^{\text{FS}}}{\sum_{j=1}^K g_j \hat{\pi}_j^{\text{FS}}} = \frac{g_k (s_k^\perp)^\top \Omega X^\perp}{(B^\perp)^\top \Omega X^\perp}, \qquad k = 1, \dots, K.
   $$
   **Exact Normalization Identity:**
   $$
   \sum_{k=1}^K \alpha_k = \frac{\sum_{k=1}^K g_k (s_k^\perp)^\top \Omega X^\perp}{(B^\perp)^\top \Omega X^\perp} = \frac{(S^\perp g)^\top \Omega X^\perp}{(B^\perp)^\top \Omega X^\perp} = 1.
   $$
2. **Industry-Specific Just-Identified IV Estimator ($\hat{\beta}_k$):**
   For every industry $k$ with $|\hat{\pi}_k^{\text{FS}}| > \tau_{\text{FS}}$ (where $\tau_{\text{FS}} = \varepsilon_{\text{mach}}^{3/4} \|s_k^\perp\|_\Omega \|X^\perp\|_\Omega$):
   $$
   \hat{\beta}_k = \frac{\hat{\pi}_k^{\text{RF}}}{\hat{\pi}_k^{\text{FS}}} = \frac{(s_k^\perp)^\top \Omega Y^\perp}{(s_k^\perp)^\top \Omega X^\perp}.
   $$
   **Exact Decomposition Identity:** Whenever $\hat{\pi}_k^{\text{FS}} \neq 0$ for all $k$ with $g_k \neq 0$:
   $$
   \sum_{k=1}^K \alpha_k \hat{\beta}_k = \sum_{k=1}^K \frac{g_k \hat{\pi}_k^{\text{FS}}}{D} \cdot \frac{\hat{\pi}_k^{\text{RF}}}{\hat{\pi}_k^{\text{FS}}} = \frac{\sum_{k=1}^K g_k \hat{\pi}_k^{\text{RF}}}{D} = \frac{(B^\perp)^\top \Omega Y^\perp}{(B^\perp)^\top \Omega X^\perp} = \hat{\beta}_{\text{SSIV}}.
   $$
   **Zero First-Stage Edge Case ($0 \cdot \infty$):** If $\hat{\pi}_k^{\text{FS}} = 0$ for some industry $k$, then $\alpha_k = 0$ and $\hat{\beta}_k$ is mathematically undefined (`None`). If simultaneously $g_k \hat{\pi}_k^{\text{RF}} \neq 0$, then the exact identity holds in covariance form $\hat{\beta}_{\text{SSIV}} = \sum_{k=1}^K \frac{g_k \hat{\pi}_k^{\text{RF}}}{D}$, whereas the truncated sum $\sum_{k: \hat{\beta}_k \text{ defined}} \alpha_k \hat{\beta}_k$ omits $g_k \hat{\pi}_k^{\text{RF}} / D$. `bartik-rs` tracks `beta_k: Option<f64>`, `first_stage_cov`, `reduced_form_cov`, and explicitly flags any undefined $\hat{\beta}_k$.

### 3.2 Multi-Period (Panel) Aggregation

In a $T$-period panel where $B_{lt} = \sum_{k=1}^K s_{lkt} g_{kt}$, form the expanded share matrix $S_{\text{exp}} \in \mathbb{R}^{LT \times KT}$ whose $(k, t)$-th column equals $s_{lkt}$ in period $t$ and $0$ in periods $t' \neq t$, paired with shock vector $g_{\text{exp}} = (g_{kt})$. Then:
- Cell-level Rotemberg weights $\alpha_{kt} = \frac{g_{kt} (s_{(k,t)}^\perp)^\top \Omega X^\perp}{D}$ satisfy $\sum_{k,t} \alpha_{kt} = 1$ and $\sum_{k,t} \alpha_{kt} \hat{\beta}_{kt} = \hat{\beta}_{\text{SSIV}}$.
- Time-aggregated industry weights (GPSS 2020, Table 1) are:
  $$
  \alpha_k^{\text{agg}} = \sum_{t=1}^T \alpha_{kt}, \qquad \hat{\beta}_k^{\text{agg}} = \frac{\sum_{t=1}^T \alpha_{kt} \hat{\beta}_{kt}}{\alpha_k^{\text{agg}}} = \frac{(b_k^\perp)^\top \Omega Y^\perp}{(b_k^\perp)^\top \Omega X^\perp},
  $$
  where $b_{k,lt} = s_{lkt} g_{kt}$ is industry $k$'s partial shift-share instrument, preserving $\sum_{k=1}^K \alpha_k^{\text{agg}} = 1$ and $\sum_{k=1}^K \alpha_k^{\text{agg}} \hat{\beta}_k^{\text{agg}} = \hat{\beta}_{\text{SSIV}}$.

### 3.3 Rotemberg Weight Summary Diagnostics (GPSS Table 1)

1. **Positive vs. Negative Weight Partition:**
   $$
   \alpha_+ = \sum_{k: \alpha_k > 0} \alpha_k, \qquad \alpha_- = \sum_{k: \alpha_k < 0} \alpha_k = 1 - \alpha_+, \qquad \|\alpha\|_1 = \sum_{k=1}^K |\alpha_k| = \alpha_+ - \alpha_- \ge 1.
   $$
   Negative weights ($\alpha_- < 0$, equivalently $\|\alpha\|_1 > 1$) imply that $\hat{\beta}_{\text{SSIV}}$ is an affine rather than convex combination of $\{\hat{\beta}_k\}$, violating monotonicity under heterogeneous treatment effects $\beta_k$.
2. **Concentration Metrics:**
   $$
   \text{HHI}_\alpha = \sum_{k=1}^K \alpha_k^2, \qquad K_{\text{eff}}^\alpha = \frac{1}{\sum_{k=1}^K \alpha_k^2}, \qquad \text{Top-}m\text{ share} = \sum_{j=1}^{\min(m, K)} \alpha_{(j)},
   $$
   where $\alpha_{(1)} \ge \alpha_{(2)} \ge \dots \ge \alpha_{(K)}$ are the sorted Rotemberg weights.
3. **Variation in $\hat{\beta}_k$ by Weight Sign (GPSS Table 1 Panel E):**
   $$
   \bar{\beta}_+ = \frac{\sum_{k: \alpha_k > 0} \alpha_k \hat{\beta}_k}{\alpha_+}, \qquad \bar{\beta}_- = \frac{\sum_{k: \alpha_k < 0} \alpha_k \hat{\beta}_k}{\alpha_-} \quad (\text{when } \alpha_- < 0).
   $$
4. **Industry-Specific First-Stage $F$-Statistics ($F_k$):**
   For each industry $k$ with $\|s_k^\perp\|_\Omega > 0$, let the just-identified first-stage slope and residual be
   $$
   \hat{\phi}_k = \frac{(s_k^\perp)^\top \Omega X^\perp}{(s_k^\perp)^\top \Omega s_k^\perp}, \qquad \hat{v}_k = X^\perp - \hat{\phi}_k s_k^\perp.
   $$
   - Homoskedastic WLS (`ivreg2 [aw=w], small`) $F_k$:
     $$
     F_{k,\text{hom}} = (L - r_W - 1) \cdot \frac{\left((s_k^\perp)^\top \Omega X^\perp\right)^2}{\left(\sum_{l=1}^L e_l \hat{v}_{kl}^2\right) \left(\sum_{l=1}^L e_l (s_{lk}^\perp)^2\right)} = (L - r_W - 1) \frac{R^2_{k,\Omega}}{1 - R^2_{k,\Omega}},
     $$
     which reduces in the unweighted case ($e_l = 1/L$) to $(L - r_W - 1)\frac{((s_k^\perp)^\top X^\perp)^2}{\|s_k^\perp\|_2^2 \|\hat{v}_k\|_2^2}$,
     and EHW-robust (HC1) $F_k$:
     $$
     F_{k,\text{EHW}} = \frac{L - r_W - 1}{L} \cdot \frac{\left((s_k^\perp)^\top \Omega X^\perp\right)^2}{\sum_{l=1}^L \left(e_l s_{lk}^\perp \hat{v}_{kl}\right)^2}.
     $$
5. **Cross-Industry Correlation Matrix (GPSS Table 1 Panel B):**
   Sample Pearson correlation matrix ($5 \times 5$) across active industries (with finite $\hat{\beta}_k, F_k$) among the five vectors:
   $$
   \bigl(\alpha_k,\; g_k,\; \hat{\beta}_k,\; F_{k,\text{EHW}},\; \sqrt{\operatorname{Var}_\Omega(s_{\cdot k})}\bigr),
   $$
   where $\operatorname{Var}_\Omega(s_{\cdot k}) = \sum_{l=1}^L e_l (s_{lk} - s_k)^2$ (computed via weighted Welford/two-pass summation).
6. **Weak-IV-Robust Anderson-Rubin (AR) Confidence Set for Industry $k$:**
   For any single instrument $z \in \{s_k^\perp, B^\perp\}$ and significance level $\alpha$ with critical value $z_{\alpha/2} = \Phi^{-1}(1 - \alpha/2)$ (or $F_{1, L-r_W-1; 1-\alpha}$):
   Under $H_0: \beta = \beta_0$, the heteroskedasticity-robust AR statistic is
   $$
   \text{AR}(\beta_0) = \frac{\left(\sum_{l=1}^L e_l z_l (Y_l^\perp - \beta_0 X_l^\perp)\right)^2}{\phi_{\text{EHW}} \sum_{l=1}^L e_l^2 z_l^2 (Y_l^\perp - \beta_0 X_l^\perp)^2} \le z_{\alpha/2}^2,
   $$
   which reduces to a closed-form quadratic inequality $a_{\text{AR}} \beta_0^2 - 2 b_{\text{AR}} \beta_0 + c_{\text{AR}} \le 0$ solved via the identical 4-case Fieller/AKM0 quadratic solver detailed in Section 5.3.

### 3.4 Overidentification Estimators and Tests (GPSS Section IV & Table 3)

Because all $K$ industry shares $S$ act as candidate instruments under the GPSS share-exogeneity view, `bartik-rs` computes the full battery of multi-instrument estimators and overidentification tests whenever $r_S \ge 2$ and $L > r_W + r_S$.

**Rank-Revealing Orthonormal Share Basis.** When shares sum to a constant ($\sum_k s_{lk} = 1$) and $W$ includes an intercept, $S^\perp \mathbf{1}_K = 0$ so $S^\perp$ is strictly rank-deficient ($\operatorname{rank}(S^\perp) \le K - 1$). Compute the thin SVD (or column-pivoted QR) of $\tilde{S}^\perp = \Omega^{1/2} S^\perp \in \mathbb{R}^{L \times K}$:
$$
\tilde{S}^\perp = U_S \Sigma_S V_S^\top, \qquad r_S = \#\bigl\{j : \sigma_j > \max(L, K) \cdot \varepsilon_{\text{mach}} \cdot \sigma_1\bigr\}.
$$
Let $Q_S = (U_S)_{:, 1:r_S} \in \mathbb{R}^{L \times r_S}$ ($Q_S^\top Q_S = I_{r_S}$). The orthogonal projection and annihilator onto $\operatorname{col}(\tilde{S}^\perp)$ are
$$
P_{\tilde{S}^\perp} = Q_S Q_S^\top, \qquad M_{\tilde{S}^\perp} = I_L - Q_S Q_S^\top.
$$
All estimators below are invariant to any full-rank linear transformation of the share columns and therefore depend exclusively on $Q_S$.

Let $\tilde{y} = \Omega^{1/2} Y^\perp$, $\tilde{x} = \Omega^{1/2} X^\perp$, and $\tilde{U} = [\tilde{y}, \tilde{x}] \in \mathbb{R}^{L \times 2}$. Define the $2 \times 2$ symmetric positive semidefinite matrices:
$$
B_2 = \tilde{U}^\top P_{\tilde{S}^\perp} \tilde{U} = (Q_S^\top \tilde{U})^\top (Q_S^\top \tilde{U}), \qquad A_2 = \tilde{U}^\top M_{\tilde{S}^\perp} \tilde{U} = \tilde{U}^\top \tilde{U} - B_2.
$$

1. **Full-Share Overidentified 2SLS:**
   $$
   \hat{\beta}_{\text{2SLS-shares}} = \frac{\tilde{x}^\top P_{\tilde{S}^\perp} \tilde{y}}{\tilde{x}^\top P_{\tilde{S}^\perp} \tilde{x}} = \frac{(B_2)_{12}}{(B_2)_{22}},
   $$
   with $k$-class parameter $\kappa = 1$. (When $K$ is large, 2SLS suffers from many-weak-instruments bias toward $\hat{\beta}_{\text{OLS}}$; LIML and Fuller mitigate this bias.)
2. **Limited Information Maximum Likelihood (LIML):**
   $\hat{\kappa}_{\text{LIML}}$ is the smallest root of the $2 \times 2$ generalized eigenvalue problem
   $$
   \det\bigl((A_2 + B_2) - \kappa A_2\bigr) = 0 \iff \hat{\kappa}_{\text{LIML}} = 1 + \lambda_{\min}\bigl(A_2^{-1/2} B_2 A_2^{-1/2}\bigr).
   $$
   Because $H = A_2^{-1/2} B_2 A_2^{-1/2}$ is symmetric $2 \times 2$ positive semidefinite, its eigenvalues have the exact closed-form expression (requiring $A_2 \succ 0$):
   $$
   \lambda_{\min}(H) = \frac{2 \det(H)}{\operatorname{tr}(H) + \sqrt{\max\bigl(0,\; (H_{11} - H_{22})^2 + 4 H_{12}^2\bigr)}} \ge 0,
   $$
   where writing $(\operatorname{tr}(H))^2 - 4\det(H) = (H_{11} - H_{22})^2 + 4 H_{12}^2$ and using Citardauq's formula $2\det / (\operatorname{tr} + \sqrt{\cdot})$ prevents catastrophic cancellation when $\lambda_{\min}(H) \ll \lambda_{\max}(H)$.
   Then for any $k$-class scalar $\kappa$:
   $$
   \hat{\beta}_{k\text{-class}}(\kappa) = \frac{\tilde{x}^\top (I_L - \kappa M_{\tilde{S}^\perp}) \tilde{y}}{\tilde{x}^\top (I_L - \kappa M_{\tilde{S}^\perp}) \tilde{x}} = \frac{(B_2)_{12} + (1 - \kappa)(A_2)_{12}}{(B_2)_{22} + (1 - \kappa)(A_2)_{22}}.
   $$
3. **Fuller($a$) Estimator (Fuller 1977; GPSS Table 3 uses $a = 1$ and $a = 4$):**
   $$
   \kappa_{\text{Fuller}}(a) = \hat{\kappa}_{\text{LIML}} - \frac{a}{L - r_W - r_S}, \qquad \hat{\beta}_{\text{Fuller}(a)} = \hat{\beta}_{k\text{-class}}\bigl(\kappa_{\text{Fuller}}(a)\bigr),
   $$
   requiring $L > r_W + r_S$. Fuller($a$) possesses finite moments of all orders (unlike LIML) while eliminating the $O(r_S / L)$ many-instrument bias of 2SLS.
4. **Sargan Overidentification Statistic (Homoskedastic, Sargan 1958):**
   With 2SLS-shares weighted residual $\tilde{u}_{\text{2SLS}} = \tilde{y} - \hat{\beta}_{\text{2SLS-shares}} \tilde{x}$:
   $$
   S_{\text{Sargan}} = L \cdot \frac{\tilde{u}_{\text{2SLS}}^\top P_{\tilde{S}^\perp} \tilde{u}_{\text{2SLS}}}{\tilde{u}_{\text{2SLS}}^\top \tilde{u}_{\text{2SLS}}} = L \cdot \frac{\|Q_S^\top \tilde{u}_{\text{2SLS}}\|_2^2}{\|\tilde{u}_{\text{2SLS}}\|_2^2} \;\xrightarrow{d}\; \chi^2_{r_S - 1} \quad \text{under } H_0.
   $$
5. **Two-Step Optimal GMM and Hansen $J$-Statistic (Heteroskedasticity-Robust, Hansen 1982):**
   On the $r_S$ orthonormalized share instruments $Q_S = [q_{S,1}, \dots, q_{S,L}]^\top \in \mathbb{R}^{L \times r_S}$ (where row $l$ is $q_{S,l}^\top \in \mathbb{R}^{1 \times r_S}$), the weighted empirical moment vector is
   $$
   \bar{m}(\beta) = Q_S^\top (\tilde{y} - \beta \tilde{x}) = \sum_{l=1}^L q_{S,l} \tilde{u}_l(\beta) \in \mathbb{R}^{r_S}.
   $$
   Using first-step residuals $\tilde{u}^{(1)}_l = \tilde{y}_l - \hat{\beta}_{\text{2SLS-shares}} \tilde{x}_l$, form the $r_S \times r_S$ heteroskedasticity-robust moment covariance (meat) matrix:
   $$
   \hat{\Sigma}_m = \sum_{l=1}^L \bigl(\tilde{u}^{(1)}_l\bigr)^2 q_{S,l} q_{S,l}^\top \in \mathbb{R}^{r_S \times r_S}.
   $$
   Let $m_y = Q_S^\top \tilde{y}$ and $m_x = Q_S^\top \tilde{x}$. The two-step optimal GMM estimator and Hansen $J$-statistic are:
   $$
   \hat{\beta}_{\text{GMM2}} = \frac{m_x^\top \hat{\Sigma}_m^{-1} m_y}{m_x^\top \hat{\Sigma}_m^{-1} m_x}, \qquad J_{\text{Hansen}} = \bar{m}(\hat{\beta}_{\text{GMM2}})^\top \hat{\Sigma}_m^{-1} \bar{m}(\hat{\beta}_{\text{GMM2}}) \;\xrightarrow{d}\; \chi^2_{r_S - 1}.
   $$
   (Wait: note that the $1/L$ factor in $\frac{1}{L}\bar{m}$ and $\frac{1}{L}\hat{\Sigma}_m$ cancels with the leading $L$ in $L (\frac{1}{L}\bar{m})^\top (\frac{1}{L}\hat{\Sigma}_m)^{-1} (\frac{1}{L}\bar{m})$, so the formula above is exact and scale-invariant! When $r_S$ is large relative to $L$ or $\hat{\Sigma}_m$ is near-singular, solve via pivoted Cholesky / SVD with explicit rank check.)
6. **Share-Level Balance and Top-$k$ Leave-One-Out Stability (GPSS Table 2):**
   - For any baseline covariate $C_l^{(j)}$ ($j = 1, \dots, J$) not in $W$, regress each top-$m$ industry share $s_{\cdot k}$ (and $B$) on $C^{(j)}$ controlling for $W$ (weighted by $\Omega$), reporting slope, EHW/CR SE, $t$-stat, and $p$-value.
   - Leave-one-out stability: recompute $\hat{\beta}_{\text{SSIV}}^{(-k)} = \frac{(B^\perp - g_k s_k^\perp)^\top \Omega Y^\perp}{(B^\perp - g_k s_k^\perp)^\top \Omega X^\perp}$ for each top-$m$ industry $k$.

---

## 4. Borusyak, Hull & Jaravel (2022, REStud): Exposure-Robust Shock-Level SSIV, Effective Sample Size & Balance Tests

### 4.1 Incomplete Shares Control Requirement (Proposition 2 & Remark 3)

Define the total exposure share in location $l$:
$$
S_l = \sum_{k=1}^K s_{lk}, \qquad S_{\text{sum}} = S \mathbf{1}_K \in \mathbb{R}^L.
$$
Under BHJ's quasi-random shock assignment assumption $\mathbb{E}[g_k \mid q_k, \bar{\varepsilon}_k, s_k] = q_k^\top \mu$, the location-level instrument satisfies
$$
\mathbb{E}[B_l \mid S, W, \varepsilon] = \sum_{k=1}^K s_{lk} q_k^\top \mu = (S Q)_l^\top \mu.
$$
When shares are **incomplete** ($S_l$ varies across $l$) and $\mathbb{E}[g_k] = \mu \neq 0$, failing to include $S_{\text{sum}}$ (or period-interacted $S_{\text{sum}, t}$ in panel designs, and more generally $S Q$ for shock-level controls $Q$) in the location control matrix $W$ induces an omitted-variable bias proportional to $\mu \cdot \operatorname{Cov}_\Omega(S_{\text{sum}}^\perp, \varepsilon^\perp)$.

`bartik-rs` computes the exact completeness diagnostic:
$$
\rho_{\text{inc}} = \frac{\|M_W S_{\text{sum}}\|_\Omega}{\|S_{\text{sum}}\|_\Omega}.
$$
- If $\rho_{\text{inc}} \le 10^{-10}$, then $S_{\text{sum}} \in \operatorname{col}(W)$ (automatically satisfied when shares are complete, $S_l \equiv c$, and $W$ includes an intercept).
- If $\rho_{\text{inc}} > 10^{-10}$, `bartik-rs` flags `share_sum_in_controls = false`, and when `BhjConfig::auto_include_share_sum` is enabled, automatically augments $W \leftarrow [W,\; S Q]$ before FWL residualization so Proposition 1 and Proposition 5 hold identically.

### 4.2 Exposure-Weighted Shock-Level Aggregation (`ssaggregate`, Proposition 1)

With normalized location weights $e_l = w_l / \sum_j w_j$ ($\sum_l e_l = 1$), define the **average exposure weight** of industry/shock $k$:
$$
s_k = \sum_{l=1}^L e_l s_{lk}, \qquad k = 1, \dots, K.
$$
Let $\mathcal{K}_+ = \{k \in \{1,\dots,K\} : s_k > \tau_s\}$ be the active shock set ($\tau_s = 0$ by default, flagging zero-exposure shocks; BHJ assumes $s_{lk} \ge 0$ and $s_k > 0$ for active shocks). Define the normalized shock weights:
$$
\tilde{s}_k = \frac{s_k}{\sum_{j \in \mathcal{K}_+} s_j}, \qquad \sum_{k \in \mathcal{K}_+} \tilde{s}_k = 1.
$$
For any residualized location-level vector $V^\perp = M_W V \in \mathbb{R}^L$ ($V \in \{Y, X, B, Z^{(m)}\}$), the **exposure-weighted shock-level aggregate** is:
$$
\bar{v}_k^\perp = \frac{\sum_{l=1}^L e_l s_{lk} v_l^\perp}{s_k}, \qquad k \in \mathcal{K}_+.
$$

### 4.3 Shock-Level Equivalent SSIV Estimator and Equivalence Proof (Propositions 1 & 5)

Let $Q \in \mathbb{R}^{K_+ \times p_q}$ be the shock-level control matrix on $\mathcal{K}_+$ (defaulting to the intercept $Q = \mathbf{1}_{K_+}$ when `include_shock_intercept = true`, or augmented with user-supplied shock controls such as period/sector fixed effects). Let $\Omega_s = \operatorname{diag}(s_k : k \in \mathcal{K}_+)$ and let $M_Q^{(s)} = I_{K_+} - Q (Q^\top \Omega_s Q)^{+} Q^\top \Omega_s$ be the $s_k$-weighted residual-maker computed via column-pivoted Householder QR of $\Omega_s^{1/2} Q$ (rank $r_Q \le p_q$).

Define the $s_k$-residualized shock-level vectors:
$$
\tilde{g} = M_Q^{(s)} g, \qquad \tilde{\bar{y}}^\perp = M_Q^{(s)} \bar{y}^\perp, \qquad \tilde{\bar{x}}^\perp = M_Q^{(s)} \bar{x}^\perp.
$$
The **BHJ shock-level weighted IV estimator** is:
$$
\hat{\beta}_{\text{BHJ}} = \frac{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{y}}_k^\perp}{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{x}}_k^\perp}.
$$

**Theorem (BHJ Proposition 1 — Exact Algebraic Equivalence).** Suppose $S Q \subseteq \operatorname{col}(W)$ (in particular, $S_{\text{sum}} \in \operatorname{col}(W)$ when $Q = \mathbf{1}_{K_+}$). Then for every column $q_j$ of $Q$:
$$
q_j^\top \Omega_s \bar{y}^\perp = \sum_{k \in \mathcal{K}_+} s_k q_{kj} \left(\frac{\sum_{l=1}^L e_l s_{lk} y_l^\perp}{s_k}\right) = (S q_j)^\top \Omega Y^\perp = 0,
$$
and identically $q_j^\top \Omega_s \bar{x}^\perp = 0$. Therefore $\tilde{\bar{y}}^\perp = \bar{y}^\perp$, $\tilde{\bar{x}}^\perp = \bar{x}^\perp$, and
$$
\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \bar{y}_k^\perp = \sum_{k \in \mathcal{K}_+} s_k g_k \bar{y}_k^\perp - \hat{\gamma}_s^\top Q^\top \Omega_s \bar{y}^\perp = \sum_{l=1}^L e_l \left(\sum_{k=1}^K s_{lk} g_k\right) y_l^\perp = (B^\perp)^\top \Omega Y^\perp.
$$
By the identical derivation for $X^\perp$,
$$
\hat{\beta}_{\text{BHJ}} = \frac{(B^\perp)^\top \Omega Y^\perp}{(B^\perp)^\top \Omega X^\perp} = \hat{\beta}_{\text{SSIV}}
$$
identically (up to floating-point rounding $< 10^{-14}$).

### 4.4 BHJ Exposure-Robust Standard Errors and First-Stage $F$ (Theorem 2 & Proposition 5)

Define the shock-level structural IV residuals:
$$
\hat{r}_k = \tilde{\bar{y}}_k^\perp - \hat{\beta}_{\text{BHJ}} \tilde{\bar{x}}_k^\perp, \qquad k \in \mathcal{K}_+.
$$
(When $S Q \subseteq \operatorname{col}(W)$, $\hat{r}_k = \bar{y}_k^\perp - \hat{\beta}_{\text{BHJ}} \bar{x}_k^\perp = \frac{1}{s_k} \sum_{l=1}^L e_l s_{lk} \hat{u}_l$, so $s_k \hat{r}_k = (S^\top \Omega \hat{u})_k$.)

Partition $\mathcal{K}_+$ into $C$ shock clusters $c \in \{1, \dots, C\}$ (unclustered: $C = K_+$ with singleton clusters $c = \{k\}$; in panel data, clustering by industry $k$ allows arbitrary serial correlation across periods $t$). The **BHJ exposure-robust variance estimator** is:
$$
\widehat{V}_{\text{BHJ}}(\hat{\beta}_{\text{BHJ}}) = \phi_{\text{BHJ}} \cdot \frac{\sum_{c=1}^C \left(\sum_{k \in c} s_k \tilde{g}_k \hat{r}_k\right)^2}{\left(\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{x}}_k^\perp\right)^2}, \qquad \widehat{\text{SE}}_{\text{BHJ}} = \sqrt{\widehat{V}_{\text{BHJ}}}.
$$

**Degrees-of-Freedom Adjustments ($\phi_{\text{BHJ}}$):**

| Mode (`DofCorrection`) | Unclustered ($C = K_+$) | Clustered ($C < K_+$) | Reference Parity |
| :--- | :---: | :---: | :--- |
| `Hc0` (default) | $1$ | $1$ | `ivreg2 [aw=s], robust` (asymptotic) & AKM (`ShiftShareSE`) |
| `Hc1` | $\dfrac{K_+}{K_+ - r_Q - 1}$ | $\dfrac{K_+}{K_+ - r_Q - 1}$ | `ivreg2 [aw=s], robust small` |
| `ClusterSimple` | $\dfrac{K_+}{K_+ - 1}$ | $\dfrac{C}{C - 1}$ | Asymptotic cluster finite-cluster scaling |
| `ClusterCr1` | $\dfrac{K_+}{K_+ - r_Q - 1}$ | $\dfrac{C}{C - 1} \cdot \dfrac{K_+ - 1}{K_+ - r_Q - 1}$ | `ivreg2 [aw=s], cluster(c) small` / `fixest` |

**BHJ Shock-Level First-Stage & Reduced-Form Statistics:**
Regressing $\tilde{\bar{x}}_k^\perp$ on $\tilde{g}_k$ with weights $s_k$:
$$
\hat{\pi}_{\text{FS}}^{\text{BHJ}} = \frac{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{x}}_k^\perp}{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k^2}, \qquad \hat{v}_k^{\text{BHJ}} = \tilde{\bar{x}}_k^\perp - \hat{\pi}_{\text{FS}}^{\text{BHJ}} \tilde{g}_k,
$$
$$
\widehat{V}_{\text{FS}}^{\text{BHJ}} = \phi_{\text{BHJ}} \cdot \frac{\sum_{c=1}^C \left(\sum_{k \in c} s_k \tilde{g}_k \hat{v}_k^{\text{BHJ}}\right)^2}{\left(\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k^2\right)^2}, \qquad F_{\text{KP}}^{\text{BHJ}} = \frac{\left(\hat{\pi}_{\text{FS}}^{\text{BHJ}}\right)^2}{\widehat{V}_{\text{FS}}^{\text{BHJ}}} = \frac{\left(\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{x}}_k^\perp\right)^2}{\phi_{\text{BHJ}} \sum_{c=1}^C \left(\sum_{k \in c} s_k \tilde{g}_k \hat{v}_k^{\text{BHJ}}\right)^2}.
$$
$F_{\text{KP}}^{\text{BHJ}}$ is numerically identical to the Kleibergen-Paap (2006) rk Wald $F$-statistic from the $s_k$-weighted shock-level IV regression. The shock-level reduced-form slope $\hat{\pi}_{\text{RF}}^{\text{BHJ}}$ and its SE are obtained identically by replacing $\tilde{\bar{x}}_k^\perp$ with $\tilde{\bar{y}}_k^\perp$.

### 4.5 Effective Sample Size and Shock Dispersion Diagnostics (BHJ Section 4.2, Table 1)

Consistency and asymptotic normality of SSIV under BHJ (Theorem 1 & Assumption 2) require that no single shock or shock cluster dominates aggregate exposure ($\sum_k \tilde{s}_k^2 \to 0$). `bartik-rs` computes:

1. **Shock-Level Herfindahl Index and Effective Sample Size:**
   $$
   \text{HHI}_s = \sum_{k \in \mathcal{K}_+} \tilde{s}_k^2, \qquad K_{\text{eff}} = \frac{1}{\text{HHI}_s} = \frac{\left(\sum_{k \in \mathcal{K}_+} s_k\right)^2}{\sum_{k \in \mathcal{K}_+} s_k^2}, \qquad s_{\max} = \max_{k \in \mathcal{K}_+} \tilde{s}_k.
   $$
   Notice $1 \le K_{\text{eff}} \le K_+$, with $K_{\text{eff}} = K_+$ iff all shocks have equal average exposure $\tilde{s}_k = 1/K_+$.
2. **Cluster-Level Effective Sample Size** (for $C$ shock clusters $c = 1, \dots, C$, with $s_c = \sum_{k \in c} \tilde{s}_k$):
   $$
   \text{HHI}_c = \sum_{c=1}^C s_c^2, \qquad C_{\text{eff}} = \frac{1}{\text{HHI}_c}, \qquad s_{c,\max} = \max_{1 \le c \le C} s_c.
   $$
3. **Exposure-Weighted Shock Summary & Variance Decomposition (BHJ Table 1):**
   - Weighted mean $\bar{g}_s = \sum_{k \in \mathcal{K}_+} \tilde{s}_k g_k$, weighted standard deviation $\operatorname{sd}_s(g) = \sqrt{\sum_{k \in \mathcal{K}_+} \tilde{s}_k (g_k - \bar{g}_s)^2}$, residualized shock SD $\operatorname{sd}_s(\tilde{g}) = \sqrt{\sum_{k \in \mathcal{K}_+} \tilde{s}_k \tilde{g}_k^2}$, weighted interquartile range (IQR), min, and max.
   - Between-cluster variance share ($R^2_{\text{cluster}}$): with cluster means $\bar{g}_c = \frac{1}{s_c} \sum_{k \in c} \tilde{s}_k g_k$,
     $$
     R^2_{\text{cluster}} = \frac{\sum_{c=1}^C s_c (\bar{g}_c - \bar{g}_s)^2}{\sum_{k \in \mathcal{K}_+} \tilde{s}_k (g_k - \bar{g}_s)^2} \in [0, 1].
     $$

### 4.6 Shock-Level Balance and Falsification Tests (BHJ Section 5.1, Table 2)

To test the quasi-random shock assignment condition $\mathbb{E}[g_k \mid q_k, \bar{\varepsilon}_k] = q_k^\top \mu$, `bartik-rs` implements both BHJ balance test families:

1. **Shock-Level Observable Balance (BHJ Table 2 Panel A):**
   Given $M$ pre-determined shock-level characteristics $R = [r^{(1)}, \dots, r^{(M)}] \in \mathbb{R}^{K_+ \times M}$, for each covariate $m$:
   $$
   \tilde{r}_k^{(m)} = \bigl(M_Q^{(s)} r^{(m)}\bigr)_k, \qquad \hat{\theta}_m = \frac{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{r}_k^{(m)}}{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k^2},
   $$
   with residual $\hat{\nu}_{km} = \tilde{r}_k^{(m)} - \hat{\theta}_m \tilde{g}_k$ and exposure-robust (or shock-clustered) variance
   $$
   \widehat{V}(\hat{\theta}_m) = \phi_{\text{BHJ}} \cdot \frac{\sum_{c=1}^C \left(\sum_{k \in c} s_k \tilde{g}_k \hat{\nu}_{km}\right)^2}{\left(\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k^2\right)^2}, \qquad t_m = \frac{\hat{\theta}_m}{\sqrt{\widehat{V}(\hat{\theta}_m)}}.
   $$
   **Joint Wald Test:** Regress $\tilde{g}$ on $\tilde{R} = M_Q^{(s)} R \in \mathbb{R}^{K_+ \times M}$ with weights $s_k$ via weighted least squares $\hat{\eta} = (\tilde{R}^\top \Omega_s \tilde{R})^{-1} \tilde{R}^\top \Omega_s \tilde{g}$, robust/clustered covariance
   $$
   \widehat{\Sigma}_{\hat{\eta}} = \phi_{\text{BHJ}} (\tilde{R}^\top \Omega_s \tilde{R})^{-1} \left[\sum_{c=1}^C \left(\sum_{k \in c} s_k \tilde{r}_k \hat{e}_k\right)\left(\sum_{k \in c} s_k \tilde{r}_k \hat{e}_k\right)^\top\right] (\tilde{R}^\top \Omega_s \tilde{R})^{-1},
   $$
   yielding $W_{\text{joint}} = \hat{\eta}^\top \widehat{\Sigma}_{\hat{\eta}}^{-1} \hat{\eta} \xrightarrow{d} \chi^2_M$ and $F_{\text{joint}} = W_{\text{joint}} / M \sim F_{M, C - 1}$.
2. **Regional-Level Covariate Balance via Exposure Aggregation (BHJ Table 2 Panel B):**
   Given $M$ regional pre-determined covariates or pre-period outcomes $Z = [Z^{(1)}, \dots, Z^{(M)}] \in \mathbb{R}^{L \times M}$:
   - Step 1: Residualize each regional covariate on baseline controls $W$: $Z^{(m)\perp} = M_W Z^{(m)}$.
   - Step 2: Aggregate to the shock level: $\bar{z}_k^{(m)\perp} = \frac{1}{s_k} \sum_{l=1}^L e_l s_{lk} z_l^{(m)\perp}$, and partial out $Q$: $\tilde{\bar{z}}^{(m)\perp} = M_Q^{(s)} \bar{z}^{(m)\perp}$.
   - Step 3 (two complementary modes):
     - **Shock-Level OLS Balance (`BalanceMode::ShockLevelOls`, BHJ Table 2 Panel B):** Regress $\tilde{\bar{z}}_k^{(m)\perp}$ on $\tilde{g}_k$ with weights $s_k$ and robust/clustered SEs (plus joint Wald test of $\tilde{g}$ on $[\tilde{\bar{z}}^{(1)\perp}, \dots, \tilde{\bar{z}}^{(M)\perp}]$).
     - **Regional Reduced-Form IV Balance (`BalanceMode::RegionalReducedForm`):** Regress $\tilde{\bar{z}}_k^{(m)\perp}$ on $\tilde{\bar{b}}_k^\perp$ instrumented by $\tilde{g}_k$ with weights $s_k$ and BHJ exposure-robust SEs, yielding the exact location-level reduced-form coefficient $\hat{\pi}_m = \frac{(B^\perp)^\top \Omega Z^{(m)\perp}}{(B^\perp)^\top \Omega B^\perp}$. Both modes share the exact same numerator $\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{z}}_k^{(m)\perp}$ under $H_0: \text{balance}$.

---

## 5. Adão, Kolesár & Morales (2019, QJE): AKM and AKM0 Shift-Share Inference

### 5.1 Cross-Regional Residual Correlation and Sector-Aggregated Residuals

Adão, Kolesár & Morales (2019) prove that in shift-share designs where unobserved regional residuals contain sectoral shocks ($\varepsilon_l = \sum_{k=1}^K s_{lk} \eta_k + \nu_l$), conventional EHW and geographically clustered standard errors suffer severe size distortions because regions with similar industry compositions $s_{l\cdot}$ have correlated residuals regardless of geographic distance.

Working in the unified formulation (reduced-form OLS sets $X = B$; 2SLS IV uses endogenous $X$ instrumented by $B = S g$):
- Recall $Y^\perp = M_W Y$, $X^\perp = M_W X$, $B^\perp = M_W B$, $D = (B^\perp)^\top \Omega X^\perp$, $\hat{\beta} = \frac{(B^\perp)^\top \Omega Y^\perp}{D}$, and $\hat{u} = Y^\perp - \hat{\beta} X^\perp$.
- For any sector $k \in \{1, \dots, K\}$, define the **sector-aggregated residual**:
  $$
  \hat{R}_k = (S^\top \Omega \hat{u})_k = \sum_{l=1}^L e_l s_{lk} \hat{u}_l.
  $$
  (Because $M_W \hat{u} = \hat{u}$ and $M_W^\top \Omega = \Omega M_W$, note that $(S^\perp)^\top \Omega \hat{u} = S^\top \Omega \hat{u}$ identically.)
- For null-imposed inference at any $\beta_0 \in \mathbb{R}$, decompose $R_k(\beta_0) = \bigl(S^\top \Omega (Y^\perp - \beta_0 X^\perp)\bigr)_k$ linearly as:
  $$
  R_k(\beta_0) = R_k^Y - \beta_0 R_k^X, \qquad R_k^Y = (S^\top \Omega Y^\perp)_k, \qquad R_k^X = (S^\top \Omega X^\perp)_k.
  $$

### 5.2 Effective Sector Shocks ($\ddot{g}$) and Relationship to BHJ

`bartik-rs` supports two explicit modes for the effective centered sector shocks $\ddot{g} \in \mathbb{R}^K$:

1. **Projected Shock Recovery (`AkmShockMode::Projected`, Exact `ShiftShareSE` / AKM 2019 Eq. 27 Parity):**
   When only the constructed shift-share variable $B$ and share matrix $S$ are used (as in `ShiftShareSE::reg_ss` and `ivreg_ss`), AKM recovers the effective sector shocks by solving the $\Omega$-weighted least-squares projection of $B^\perp$ onto $S$:
   $$
   \ddot{g}_{\text{proj}} = \arg\min_{v \in \mathbb{R}^K} \|\Omega^{1/2}(B^\perp - S v)\|_2^2 = (S^\top \Omega S)^{+} S^\top \Omega B^\perp.
   $$
   **Numerical Implementation:** Never form $(S^\top \Omega S)^{-1}$ directly. Compute the thin SVD (or column-pivoted QR when $L \ge K$ and full column rank) of $\tilde{S} = \Omega^{1/2} S = U \Sigma V^\top$, yielding
   $$
   \ddot{g}_{\text{proj}} = V \Sigma^{+} U^\top (\Omega^{1/2} B^\perp),
   $$
   where $\Sigma^{+}_{jj} = 1/\sigma_j$ for $\sigma_j > \max(L, K) \varepsilon_{\text{mach}} \sigma_1$ and $0$ otherwise. This handles both full-rank ($K \le L$, e.g. $L = 722, K = 397$) and rank-deficient or wide ($K > L$) share matrices with optimal conditioning.
2. **Observed Centered Shocks (`AkmShockMode::Observed`, BHJ-Aligned):**
   When the raw shock vector $g \in \mathbb{R}^K$ and shock controls $Q \in \mathbb{R}^{K \times p_q}$ are directly observed:
   $$
   \ddot{g}_{\text{obs}} = M_Q^{(s)} g.
   $$

**Exact Equivalence Proposition (AKM vs. BHJ).** Suppose $\operatorname{col}(W) = \operatorname{col}(S Q)$ (for instance, intercept-only $W = \mathbf{1}_L$ with complete shares $S \mathbf{1}_K = \mathbf{1}_L$, or incomplete shares with $W = S_{\text{sum}}$) and $\operatorname{rank}(\Omega^{1/2} S) = K \le L$. Then $B^\perp = M_W S g = S (g - Q \hat{\gamma}_s) = S \ddot{g}_{\text{obs}}$, hence:
$$
\ddot{g}_{\text{proj}} = (S^\top \Omega S)^{-1} S^\top \Omega S \ddot{g}_{\text{obs}} = \ddot{g}_{\text{obs}}
$$
and because $\hat{R}_k = s_k \hat{r}_k$, it follows that
$$
\widehat{\text{SE}}_{\text{AKM}} = \widehat{\text{SE}}_{\text{BHJ, HC0}}
$$
identically to machine precision ($< 10^{-14}$). When $W$ contains additional regional covariates outside $\operatorname{col}(S)$, $\ddot{g}_{\text{proj}}$ and $\ddot{g}_{\text{obs}}$ both consistently estimate the centered shock under AKM/BHJ regularity conditions while remaining distinct in finite samples; exposing both modes guarantees exact parity with both `ShiftShareSE` and `ssaggregate`/`ivreg2`.

### 5.3 AKM Standard Error and Wald Confidence Interval (AKM 2019, Section III.B & IV.B)

Given $C$ sector clusters $c \in \{1, \dots, C\}$ (unclustered: $C = K$, $c = \{k\}$), define cluster-aggregated scores at $\hat{\beta}$:
$$
\hat{A}_c = \sum_{k \in c} \ddot{g}_k \hat{R}_k, \qquad c = 1, \dots, C.
$$
The **AKM variance estimator** and **AKM standard error** are:
$$
\widehat{V}_{\text{AKM}}(\hat{\beta}) = \frac{\sum_{c=1}^C \hat{A}_c^2}{D^2} = \frac{\sum_{c=1}^C \left(\sum_{k \in c} \ddot{g}_k \hat{R}_k\right)^2}{\left((B^\perp)^\top \Omega X^\perp\right)^2}, \qquad \widehat{\text{SE}}_{\text{AKM}} = \sqrt{\widehat{V}_{\text{AKM}}(\hat{\beta})}.
$$
At significance level $\alpha \in (0, 1)$ with normal critical value $z = \Phi^{-1}(1 - \alpha/2)$:
$$
t_{\text{AKM}}(\beta_0) = \frac{\hat{\beta} - \beta_0}{\widehat{\text{SE}}_{\text{AKM}}}, \qquad p_{\text{AKM}}(\beta_0) = 2\bigl(1 - \Phi(|t_{\text{AKM}}(\beta_0)|)\bigr), \qquad CI_{1-\alpha}^{\text{AKM}} = \bigl[\hat{\beta} - z \widehat{\text{SE}}_{\text{AKM}},\; \hat{\beta} + z \widehat{\text{SE}}_{\text{AKM}}\bigr].
$$
(Note: AKM 2019 uses asymptotic normal critical values without an ad-hoc $C/(C-1)$ factor in `ShiftShareSE`; optional DOF scaling can be inspected via BHJ.)

### 5.4 AKM0 Null-Imposed Inference and Closed-Form Quadratic Confidence Set (AKM 2019, Section III.C & Remark 6)

Because $\hat{R}_k = R_k - (\hat{\beta} - \beta) R_k^X$ exhibits finite-sample downward leverage bias in concentrated sectors—and because Wald intervals fail under weak instruments—AKM0 imposes the null hypothesis $H_0: \beta = \beta_0$ inside the variance estimator and inverts the resulting test statistic.

Define cluster-aggregated $Y$- and $X$-components:
$$
A_c^Y = \sum_{k \in c} \ddot{g}_k R_k^Y, \qquad A_c^X = \sum_{k \in c} \ddot{g}_k R_k^X, \qquad c = 1, \dots, C,
$$
and the five exact scalar sufficient statistics:
$$
N_Y = (B^\perp)^\top \Omega Y^\perp = D \hat{\beta}, \qquad N_X = (B^\perp)^\top \Omega X^\perp = D,
$$
$$
M_{YY} = \sum_{c=1}^C (A_c^Y)^2, \qquad M_{YX} = \sum_{c=1}^C A_c^Y A_c^X, \qquad M_{XX} = \sum_{c=1}^C (A_c^X)^2.
$$
For any hypothesized $\beta_0 \in \mathbb{R}$, the null-imposed AKM0 test statistic and $p$-value are:
$$
\widehat{V}_{\text{AKM0}}(\beta_0) = \frac{M_{YY} - 2 \beta_0 M_{YX} + \beta_0^2 M_{XX}}{N_X^2} = \frac{\sum_{c=1}^C \bigl(A_c^Y - \beta_0 A_c^X\bigr)^2}{D^2},
$$
$$
t_{\text{AKM0}}(\beta_0) = \frac{N_Y - \beta_0 N_X}{\sqrt{M_{YY} - 2\beta_0 M_{YX} + \beta_0^2 M_{XX}}}, \qquad p_{\text{AKM0}}(\beta_0) = 2\bigl(1 - \Phi(|t_{\text{AKM0}}(\beta_0)|)\bigr).
$$
Notice that $t_{\text{AKM0}}(\beta_0)$ requires neither $N_X \neq 0$ nor strong first-stage identification.

**Closed-Form Quadratic Inversion (Remark 6).** The $(1 - \alpha)$ AKM0 confidence set is
$$
CS_{1-\alpha}^{\text{AKM0}} = \bigl\{\beta_0 \in \mathbb{R} : t_{\text{AKM0}}^2(\beta_0) \le z^2\bigr\} = \bigl\{\beta_0 \in \mathbb{R} : a \beta_0^2 - 2 b \beta_0 + c \le 0\bigr\},
$$
where $z = \Phi^{-1}(1 - \alpha/2)$ and
$$
a = N_X^2 - z^2 M_{XX}, \qquad b = N_X N_Y - z^2 M_{YX}, \qquad c = N_Y^2 - z^2 M_{YY}.
$$
Let $F_{\text{AKM}}^{\text{FS}} = \frac{N_X^2}{M_{XX}}$ be the AKM null-imposed first-stage $F$-statistic. Notice $a > 0 \iff F_{\text{AKM}}^{\text{FS}} > z^2$.

**Cancellation-Free Discriminant Formula.** Let $\hat{M}_{\text{AKM}} = \sum_{c=1}^C (A_c^Y - \hat{\beta} A_c^X)^2 = D^2 \widehat{V}_{\text{AKM}} \ge 0$. Algebraically:
$$
\Delta \equiv b^2 - a c = z^2 \Bigl[N_X^2 \hat{M}_{\text{AKM}} - z^2 \bigl(M_{XX} M_{YY} - M_{YX}^2\bigr)\Bigr],
$$
where by Cauchy-Schwarz $M_{XX} M_{YY} - M_{YX}^2 = \frac{1}{2} \sum_{c, c'} (A_c^X A_{c'}^Y - A_c^Y A_{c'}^X)^2 \ge 0$ (and computed stably via $\sum_c (A_c^Y - \frac{M_{YX}}{M_{XX}} A_c^X)^2 \cdot M_{XX}$ to prevent catastrophic cancellation when $A^Y$ and $A^X$ are nearly collinear!). Furthermore, whenever $a > 0$,
$$
N_X^2 \hat{M}_{\text{AKM}} > z^2 M_{XX} \hat{M}_{\text{AKM}} = z^2 \Bigl[(M_{XX} M_{YY} - M_{YX}^2) + (M_{YX} - \hat{\beta} M_{XX})^2\Bigr] \ge z^2 (M_{XX} M_{YY} - M_{YX}^2),
$$
proving $\Delta \ge 0$ unconditionally whenever $a > 0$.

**Complete Four-Case Classification of $CS_{1-\alpha}^{\text{AKM0}}$:**

1. **Case 1 ($a > 0$, strong first stage $F_{\text{AKM}}^{\text{FS}} > z^2$):**
   Bounded, asymmetric confidence interval containing $\hat{\beta}$:
   $$
   CS_{1-\alpha}^{\text{AKM0}} = \left[\frac{b - \sqrt{\Delta}}{a},\; \frac{b + \sqrt{\Delta}}{a}\right],
   $$
   with **AKM0 effective standard error** (matching `ShiftShareSE`):
   $$
   \widehat{\text{SE}}_{\text{AKM0}}^{\text{eff}} = \frac{\text{upper} - \text{lower}}{2 z} = \frac{\sqrt{\Delta}}{z a}.
   $$
2. **Case 2 ($a < 0$ and $\Delta > 0$, weak first stage $F_{\text{AKM}}^{\text{FS}} < z^2$):**
   Unbounded complement of an open interval (two disjoint rays):
   $$
   CS_{1-\alpha}^{\text{AKM0}} = \left(-\infty,\; \frac{b + \sqrt{\Delta}}{a}\right] \cup \left[\frac{b - \sqrt{\Delta}}{a},\; +\infty\right), \qquad \widehat{\text{SE}}_{\text{AKM0}}^{\text{eff}} = +\infty.
   $$
   (Since $a < 0$, $\frac{b + \sqrt{\Delta}}{a} < \frac{b - \sqrt{\Delta}}{a}$.)
3. **Case 3 ($a < 0$ and $\Delta \le 0$, complete weak-IV non-identification):**
   The entire real line:
   $$
   CS_{1-\alpha}^{\text{AKM0}} = (-\infty, +\infty), \qquad \widehat{\text{SE}}_{\text{AKM0}}^{\text{eff}} = +\infty.
   $$
4. **Case 4 ($a = 0$, exact boundary $F_{\text{AKM}}^{\text{FS}} = z^2$):**
   Linear inequality $-2 b \beta_0 + c \le 0$:
   - If $b > 0$: $[c / (2b),\; +\infty)$;
   - If $b < 0$: $(-\infty,\; c / (2b)]$;
   - If $b = 0$ and $c \le 0$: $(-\infty, +\infty)$;
   - If $b = 0$ and $c > 0$: $\emptyset$.

---

## 6. Numerical Algorithms, IEEE-754 Stability, Special Functions, and Parallelism

All algorithms in `crates/bartik-core` use strict IEEE-754 `f64` arithmetic and Rust `std` exclusively (zero external dependencies, `#![forbid(unsafe_code)]`, zero `.unwrap()` / `.expect()`).

1. **Compensated Summation & Variance:**
   - All long inner products ($L$ or $K$ terms) use **Neumaier compensated summation** (improved Kahan algorithm that preserves accuracy even when the next summand exceeds the running sum in magnitude), reducing worst-case summation error from $O(N \varepsilon_{\text{mach}})$ to $O(\varepsilon_{\text{mach}})$.
   - Weighted means and variances use two-pass compensated formulas (subtracting the compensated mean $\bar{x}$ before summing $e_i (x_i - \bar{x})^2$) to avoid catastrophic cancellation of $\mathbb{E}[X^2] - (\mathbb{E}[X])^2$.
2. **Column-Pivoted Householder QR (`qr_pivoted`):**
   - Used for FWL control projection $M_W$, shock-level control projection $M_Q^{(s)}$, and full-rank weighted least squares.
   - Column norm downdating with exact recomputation when the downdated norm drops below $10^{-4}$ of the initial column norm prevents pivot corruption.
   - Householder reflection sign chosen as $v_0 = x_0 + \operatorname{sign}(x_0)\|x\|_2$ to avoid cancellation.
3. **Thin Singular Value Decomposition (`svd_thin`) & Symmetric Eigendecomposition (`sym_eigen`):**
   - For $A \in \mathbb{R}^{m \times n}$: when $m \ge n$, first compute pivoted Householder QR $A \Pi = Q R$ ($R \in \mathbb{R}^{n \times n}$), then compute the SVD of the small square factor $R = U_R \Sigma V_R^\top$ via **one-sided Jacobi SVD** with cyclic sweeps (convergence criterion $|r_i^\top r_j| \le \varepsilon_{\text{mach}} \|r_i\|_2 \|r_j\|_2$, achieving relative accuracy $O(\varepsilon_{\text{mach}})$ even on tiny singular values!). When $m < n$, transpose and apply the same algorithm.
   - Provides Moore-Penrose pseudoinverse $(S^\top \Omega S)^{+} S^\top \Omega B^\perp$ for AKM and the rank-revealing orthonormal share basis $Q_S$ for overidentification diagnostics without ever forming $S^\top \Omega S$.
4. **Cholesky ($L L^\top$) and LU with Partial Pivoting:**
   - Used for small symmetric positive definite systems ($\hat{\Sigma}_m$ in Hansen $J$, $\tilde{R}^\top \Omega_s \tilde{R}$ in joint Wald tests), with automatic fallback to thin SVD pseudoinverse when near-singular.
5. **Pure-`std` Probability Distributions ($< 10^{-12}$ Accuracy):**
   - Standard normal CDF $\Phi(x) = \frac{1}{2} \operatorname{erfc}(-x / \sqrt{2})$ via Cody's rational Chebyshev approximation for $\operatorname{erfc}$ (relative accuracy $< 10^{-15}$ across all $x \in \mathbb{R}$, including extreme tails).
   - Standard normal quantile $\Phi^{-1}(p)$ via Acklam's rational approximation refined by 1 step of Halley's method against $\Phi(x)$ (achieving full `f64` machine precision $< 10^{-15}$).
   - Chi-squared survival function $P(\chi^2_\nu \ge x) = Q(\nu/2, x/2)$ via regularized upper incomplete gamma (series expansion for $x/2 < \nu/2 + 1$, modified Lentz continued fraction for $x/2 \ge \nu/2 + 1$, Lanczos log-gamma with $g = 7, 9$ coefficients).
   - $F$-distribution and Student-$t$ survival functions via regularized incomplete beta function $I_x(a, b)$ using Lentz continued fraction with symmetry transformation $I_x(a, b) = 1 - I_{1-x}(b, a)$ when $x > \frac{a+1}{a+b+2}$.
6. **Multi-Core Parallelism (`std::thread::scope`):**
   - Zero-dependency thread-scoped parallelism over disjoint column/row slices whenever work exceeds a threshold (e.g., $L \cdot K \ge 16{,}384$):
     - $S^\perp = M_W S$ (parallel across column blocks of $S$),
     - Per-industry Rotemberg statistics ($F_k$, $\hat{\beta}_k$, AR CIs) (parallel across industry blocks $k$),
     - $S^\top \Omega S$ / QR / Jacobi SVD matrix-vector updates on large share panels ($L = 722, K = 397$ and larger).
   - Deterministic reduction order is preserved across threads (each worker computes its fixed index range; final sums reduce in canonical index order) so floating-point results are bit-for-bit identical regardless of thread count.

---

## 7. Algorithmic Complexity and Benchmark Footprint

Let $L$ be the number of regions, $K$ the number of industries, $p$ the number of location controls, $p_q$ the number of shock controls, and $r_S = \operatorname{rank}(\tilde{S}^\perp) \le \min(L, K)$.

| Stage / Operation | Time Complexity | Working Memory | At $L = 722, K = 397, p = 8$ |
| :--- | :---: | :---: | :--- |
| FWL QR of $\tilde{W}$ ($L \times p$) | $O(L p^2)$ | $O(L p)$ | $\sim 4.6 \times 10^4$ flops, $< 0.1$ MB |
| Residualize $Y, X, B$ | $O(L p)$ | $O(L)$ | $\sim 1.7 \times 10^4$ flops |
| Residualize share matrix $S^\perp = M_W S$ | $O(L K p)$ | $O(L K)$ | $\sim 2.3 \times 10^6$ flops, $2.3$ MB |
| Rotemberg weights $\alpha_k, \hat{\beta}_k, F_k$, AR CIs | $O(L K)$ | $O(K)$ | $\sim 2.9 \times 10^5$ flops |
| Overid SVD / QR of $\tilde{S}^\perp$ (2SLS, LIML, Fuller, Sargan) | $O(L K \min(L, K))$ | $O(L K + K^2)$ | $\sim 1.1 \times 10^8$ flops, $3.6$ MB |
| Hansen $J$ & 2-step GMM ($\hat{\Sigma}_m \in \mathbb{R}^{r_S \times r_S}$) | $O(L r_S^2 + r_S^3)$ | $O(r_S^2)$ | $\sim 1.8 \times 10^8$ flops, $1.3$ MB |
| BHJ `ssaggregate`, $\hat{\beta}_{\text{BHJ}}$, SE, $F_{\text{KP}}$, $K_{\text{eff}}$ | $O(L K + K p_q^2)$ | $O(K p_q)$ | $\sim 2.9 \times 10^5$ flops, $< 0.1$ MB |
| BHJ Balance Tests ($M$ covariates) | $O(M L K + K M^2 + M^3)$ | $O(K M)$ | $< 10^6$ flops |
| AKM / AKM0 (`Observed` shock mode) | $O(L K)$ | $O(K)$ | $\sim 2.9 \times 10^5$ flops |
| AKM / AKM0 (`Projected` mode, thin SVD/QR of $\tilde{S}$) | $O(L K \min(L, K))$ | $O(L K + K^2)$ | $\sim 1.1 \times 10^8$ flops, $3.6$ MB |

On a modern multi-core CPU with `opt-level = 3, lto = "fat"`, the entire pipeline (SSIV + Rotemberg + Overid + BHJ + AKM + AKM0) at the full empirical scale ($L = 722, K = 397, p = 8$) completes in well under 100 milliseconds.

---

## 8. Edge Cases and Defensive Guarantees

| # | Edge Case | Mathematical Behavior & `bartik-rs` Handling |
| :-: | :--- | :--- |
| 1 | Non-finite inputs (`NaN`, `±Inf`) | Rejected immediately at `ShiftShareData::validate()` with `BartikError::NonFiniteInput`. |
| 2 | Non-positive weights ($w_l \le 0$) | Rejected with `BartikError::NonPositiveWeight`. |
| 3 | Collinear controls $W$ (e.g., user passes constant column + `add_intercept = true`) | Handled transparently via column-pivoted QR; reports true effective rank $r_W$. |
| 4 | Exact collinearity in shares ($\sum_k s_{lk} = 1$ with intercept in $W$) | Handled transparently via rank-revealing SVD basis $Q_S$ ($r_S \le K - 1$). |
| 5 | Zero first-stage denominator ($D = (B^\perp)^\top \Omega X^\perp = 0$) | Returns `BartikError::ZeroDenominator` for point estimates; AKM0 test $t_{\text{AKM0}}(\beta_0)$ still well-defined if requested directly. |
| 6 | Industry $k$ with zero first-stage covariance ($\hat{\pi}_k^{\text{FS}} = 0$) | $\alpha_k = 0.0$, `beta_k = None`, `first_stage_f = 0.0`; flags potential $0 \cdot \infty$ discrepancy if $g_k \hat{\pi}_k^{\text{RF}} \neq 0$. |
| 7 | Zero-exposure industry ($s_k = 0$) | Excluded from BHJ active shock set $\mathcal{K}_+$ (reported in `k_active < k_total`); returns `BartikError::ZeroExposureShock` if all shocks have $s_k \le 0$ or if strict mode rejects negative $s_k$. |
| 8 | Incomplete shares ($S_l \neq \text{const}$) omitted from $W$ | Detected via $\rho_{\text{inc}} > 10^{-10}$; flagged in `BhjResult::aggregate.share_sum_in_controls` and optionally auto-augmented via `auto_include_share_sum`. |
| 9 | Weak first stage in AKM0 ($F_{\text{AKM}}^{\text{FS}} \le z^2$, $a \le 0$) | Returns exact `ConfidenceSet::TwoRays`, `ConfidenceSet::WholeLine`, or half-line, with `se_akm0_effective = f64::INFINITY` (never panics or takes $\sqrt{\text{negative}}$). |
| 10 | Wide share matrix ($K > L$) | AKM `Projected` mode uses minimum-norm SVD pseudoinverse; overid estimators check $L > r_W + r_S$ and gracefully return `None` / `InsufficientDegreesOfFreedom` rather than inverting singular matrices. |
| 11 | Single shock cluster ($C = 1$) or $C \le 1$ with CR1 DOF | Returns `BartikError::InvalidParameter` when CR1 requests $C / (C - 1)$ with $C < 2$; HC0/asymptotic remains finite. |
| 12 | Constant shocks ($g_k \equiv c$) with intercept in $W$ and complete shares | $B^\perp = 0 \implies D = 0$, cleanly returning `BartikError::ZeroDenominator`. |
| 13 | Reduced-form OLS ($X = B$) | Handled identically by setting $X = B$: $\hat{\beta}_{\text{SSIV}} = \hat{\beta}_{\text{RF}}$, AKM and AKM0 match `ShiftShareSE::reg_ss`. |
| 14 | Weight rescaling ($w_l \mapsto 10^6 w_l$ or $10^{-6} w_l$) | Exact scale invariance after normalization $e_l = w_l / \sum_j w_j$. |

---

## 9. Numerical Parity Targets

Every Stage 2 implementation and Stage 3 cross-validation test against independent reference formulas (`ShiftShareSE` R equations, `ssaggregate` + `ivreg2` Stata/Python reference, and GPSS `bartik_weight` reference) must satisfy:

| Quantity | Target Parity Tolerance |
| :--- | :---: |
| Shift-share 2SLS $\hat{\beta}_{\text{SSIV}}$ | $\le 10^{-10}$ (expected $\le 10^{-14}$) |
| Rotemberg weights $\alpha_k$ and identity $\sum_k \alpha_k = 1$ | $\le 10^{-10}$ (expected $\le 10^{-14}$) |
| Rotemberg decomposition $\left|\sum_k \alpha_k \hat{\beta}_k - \hat{\beta}_{\text{SSIV}}\right|$ | $\le 10^{-10}$ (expected $\le 10^{-13}$) |
| BHJ shock-level $\hat{\beta}_{\text{BHJ}}$ vs. $\hat{\beta}_{\text{SSIV}}$ (with $S Q \subseteq \operatorname{col}(W)$) | $\le 10^{-10}$ (expected $\le 10^{-14}$) |
| BHJ exposure-robust $\widehat{\text{SE}}_{\text{BHJ}}$, $K_{\text{eff}} = 1/\sum \tilde{s}_k^2$, $F_{\text{KP}}^{\text{BHJ}}$ | $\le 10^{-10}$ |
| AKM $\widehat{\text{SE}}_{\text{AKM}}$ and AKM0 CI endpoints / $\widehat{\text{SE}}_{\text{AKM0}}^{\text{eff}}$ | $\le 10^{-10}$ |
| AKM (`Projected`) vs. BHJ (`Hc0`) when $\operatorname{col}(W) = \operatorname{col}(S Q)$ and $\operatorname{rank}(S) = K$ | $\le 10^{-10}$ (expected $\le 10^{-13}$) |

---

## 10. Academic References

1. **Adão, R., Kolesár, M., & Morales, E. (2019).** "Shift-Share Designs: Theory and Inference." *The Quarterly Journal of Economics*, 134(4), 1949–2010. https://doi.org/10.1093/qje/qjz025
2. **Borusyak, K., Hull, P., & Jaravel, X. (2022).** "Quasi-Experimental Shift-Share Research Designs." *The Review of Economic Studies*, 89(1), 181–213. https://doi.org/10.1093/restud/rdab030
3. **Goldsmith-Pinkham, P., Sorkin, I., & Swift, H. (2020).** "Bartik Instruments: What, When, Why, and How." *American Economic Review*, 110(8), 2586–2624. https://doi.org/10.1257/aer.20181047
4. **Anderson, T. W., & Rubin, H. (1949).** "Estimation of the Parameters of a Single Equation in a Complete System of Stochastic Equations." *The Annals of Mathematical Statistics*, 20(1), 46–63.
5. **Andrews, I., Gentzkow, M., & Shapiro, J. M. (2017).** "Measuring the Sensitivity of Parameter Estimates to Estimation Moments." *The Quarterly Journal of Economics*, 132(4), 1553–1592.
6. **Autor, D. H., Dorn, D., & Hanson, G. H. (2013).** "The China Syndrome: Local Labor Market Effects of Import Competition in the United States." *American Economic Review*, 103(6), 2121–2168.
7. **Bartik, T. J. (1991).** *Who Benefits from State and Local Economic Development Policies?* W. E. Upjohn Institute for Employment Research.
8. **Fuller, W. A. (1977).** "Some Properties of a Modification of the Limited Information Estimator." *Econometrica*, 45(4), 939–953.
9. **Hansen, L. P. (1982).** "Large Sample Properties of Generalized Method of Moments Estimators." *Econometrica*, 50(4), 1029–1054.
10. **Kleibergen, F., & Paap, R. (2006).** "Generalized Reduced Rank Tests Using the Singular Value Decomposition." *Journal of Econometrics*, 133(1), 97–126.
11. **Rotemberg, J. J. (1983).** "Monetary Policy and the Short-Run Phillips Curve" / "Aggregate Consequences of Fixed Costs of Price Adjustment" (*NBER / Econometrica* weighting representation cited in GPSS 2020, Sec. II).
12. **Sargan, J. D. (1958).** "The Estimation of Economic Relationships Using Instrumental Variables." *Econometrica*, 26(3), 393–415.
