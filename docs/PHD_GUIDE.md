# PhD Econometrics & Empirical Finance Guide to `bartik-rs`

A practitioner's guide to identification, estimation, exposure-robust inference, diagnostics, Monte Carlo validation, and migration from Stata, R, and Python for shift-share (Bartik) instrumental variables using `bartik-rs`.

For complete linear-algebraic proofs, numerical algorithms, and IEEE-754 stability guarantees, see [`MATH_SPEC.md`](MATH_SPEC.md). For cross-engine numerical parity verification against Python, R 4.6.2, and StataNow 19.5 SE, see [`AUDIT_REPORT.md`](AUDIT_REPORT.md).

---

## 1. Choosing Your Identification Strategy

A shift-share (Bartik) instrument combines pre-determined local exposure shares $S = [s_{lk}] \in \mathbb{R}^{L \times K}$ with common national or sectoral shocks $g = (g_1, \dots, g_K)^\top \in \mathbb{R}^K$:

$$
B_l = \sum_{k=1}^K s_{lk} g_k, \qquad B = S g \in \mathbb{R}^L.
$$

Two logically distinct identification frameworks justify consistency of the shift-share 2SLS estimator. **Never mix them implicitly in a paper or referee response.**

```mermaid
flowchart TD
    A["Shift-Share Design: B = S g"] --> B{"Where does quasi-random\nvariation come from?"}
    B -->|"Exposure shares s_{lk}\n(conditional on W)"| C["Exogenous-Shares Framework\nGPSS (2020, AER)"]
    B -->|"Sectoral shocks g_k\n(conditional on Q, s_k)"| D["Exogenous-Shocks Framework\nBHJ (2022, REStud) & AKM (2019, QJE)"]
    C --> C1["Required diagnostics:\n- Rotemberg weights alpha_k & HHI_alpha\n- Negative weights alpha_- & ||alpha||_1\n- Top-5 beta_k, F_k, AR CIs & LOO\n- Share balance (GPSS Table 2)\n- Overid: 2SLS, LIML, Fuller, Sargan, Hansen J"]
    D --> D1["Required diagnostics:\n- Share sum S_l in W (BHJ Prop. 2)\n- K_eff = 1/sum s_k^2 and C_eff\n- Exposure-robust BHJ & AKM SEs\n- Weak-IV-robust AKM0 CI\n- Shock & regional balance (BHJ Table 2)"]
```

### Typical Applied Micro & Empirical Finance Applications

| Field / Design | Locations ($l$) | Shocks ($k$) | Shares ($s_{lk}$) | Shocks ($g_k$) | Typical Primary Framework |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Trade / China shock (ADH 2013) | Commuting zones | 4-digit SIC mfg. industries | Base-year employment shares | Foreign-country export growth | BHJ (2022) + AKM0; GPSS check |
| Local labor demand (Bartik 1991) | MSAs / counties | Industries | Base-year local industry mix | Leave-one-out national growth | GPSS (2020) or BHJ (2022) |
| Immigration enclaves (Card 2001) | Cities / CZs | Source countries | Historical settlement shares | National inflow by origin | GPSS (2020) (small $K$, concentrated) |
| Bank lending channel (Amiti–Weinstein; Khwaja–Mian) | Firms / counties | Lender banks | Pre-period loan-share exposure | Bank liquidity / capital shocks | BHJ (2022) + AKM0 ($C$ = bank clusters) |
| Monetary / credit supply | Counties / zip codes | Lenders / asset classes | Base-year mortgage / balance-sheet shares | National rate / securitization shocks | BHJ (2022) (check $S_l \in W$!) |
| Institutional equity demand (Koijen–Yogo) | Stocks | Institutional investors | Lagged portfolio-holding weights | Investor-level flow shocks | BHJ (2022) / AKM (`Projected` or `Observed`) |
| Climate / energy transition | Regions / plants | Fuels / sectors | Base-year emission or output shares | Carbon price / global energy shocks | BHJ (2022) + Rotemberg LOO check |

### Cross-Paper Rosetta Stone

| Concept | `bartik-rs` | GPSS (2020, *AER*) | BHJ (2022, *REStud*) | AKM (2019, *QJE*) |
| :--- | :---: | :---: | :---: | :---: |
| Locations / regions | $l \in \{1, \dots, L\}$ | $l \in \{1, \dots, L\}$ | $\ell \in \{1, \dots, L\}$ | $i \in \{1, \dots, N\}$ |
| Industries / shocks | $k \in \{1, \dots, K\}$ | $k \in \{1, \dots, K\}$ | $n \in \{1, \dots, N\}$ | $s \in \{1, \dots, S\}$ |
| Outcome, endog., controls | $Y,\; X,\; W$ | $Y,\; X,\; W$ | $y,\; x,\; w$ | $Y,\; Y_2,\; Z$ |
| Shares, shocks, Bartik IV | $S,\; g,\; B = Sg$ | $Z,\; G,\; B = ZG$ | $S,\; g,\; z = Sg$ | $W,\; \mathcal{X},\; X = W\mathcal{X}$ |
| Observation weights | $e_l = w_l / \sum_j w_j$ | $e_l$ (or $1$) | $e_\ell$ ($\sum e_\ell = 1$) | $1$ (or diag. weights) |
| Shock-level controls | $Q$ | — | $q$ | $\tilde{Z}$ |

---

## 2. Exact Equations & Identification Assumptions

### 2.1 Structural Model & Weighted FWL Projection

For location $l \in \{1, \dots, L\}$ with positive weights $w_l > 0$ normalized to $e_l = w_l / \sum_{j=1}^L w_j$ ($\Omega = \operatorname{diag}(e)$):

$$
\begin{aligned}
Y_l &= \beta X_l + W_l^\top \delta + \varepsilon_l, \\
X_l &= \pi_1 B_l + W_l^\top \gamma + v_l, \qquad B_l = \sum_{k=1}^K s_{lk} g_k.
\end{aligned}
$$

Let $M_W = I_L - W(W^\top \Omega W)^+ W^\top \Omega$ denote the $\Omega$-orthogonal residual-maker (computed in `bartik-rs` via column-pivoted Householder QR of $\Omega^{1/2} W$ to avoid squaring the condition number). Denote $A^\perp = M_W A$. Then:

$$
\hat{\beta}_{\text{SSIV}} = \frac{(B^\perp)^\top \Omega Y^\perp}{(B^\perp)^\top \Omega X^\perp}, \qquad D \equiv (B^\perp)^\top \Omega X^\perp, \qquad \hat{u} = Y^\perp - \hat{\beta}_{\text{SSIV}} X^\perp.
$$

All estimators and standard errors are homogeneous of degree zero under $w_l \mapsto c w_l$ ($c > 0$). Conventional location-level variance baselines (scale-invariant WLS `[aw=w]`) are:

$$
\widehat{V}_{\text{hom}} = \frac{\phi}{L}\cdot\frac{\left(\sum_l e_l \hat{u}_l^2\right)\left(\sum_l e_l (B_l^\perp)^2\right)}{D^2}, \qquad
\widehat{V}_{\text{EHW}} = \phi\cdot\frac{\sum_l (e_l B_l^\perp \hat{u}_l)^2}{D^2}, \qquad
\widehat{V}_{\text{CR}} = \phi_{\text{CR}}\cdot\frac{\sum_{m=1}^G \left(\sum_{l \in m} e_l B_l^\perp \hat{u}_l\right)^2}{D^2}.
$$

---

### 2.2 GPSS (2020, *AER*): Exogenous Shares & Rotemberg Weights

**Identification assumption:** Conditional on controls $W$, each industry's initial exposure share satisfies $\mathbb{E}[s_{lk} \varepsilon_l \mid W] = 0$ (strictly, the $\alpha_k$-weighted average of share-level endogeneity vanishes). Conceptually, a shift-share design with $K$ industries is a **GMM/overidentified IV design** using all $K$ shares $s_{\cdot k}$ as excluded instruments.

**Exact Rotemberg decomposition (Proposition 1).** With $\hat{\pi}_k^{\text{FS}} = (s_k^\perp)^\top \Omega X^\perp$ and $\hat{\pi}_k^{\text{RF}} = (s_k^\perp)^\top \Omega Y^\perp$:

$$
\alpha_k = \frac{g_k \hat{\pi}_k^{\text{FS}}}{D}, \qquad \hat{\beta}_k = \frac{\hat{\pi}_k^{\text{RF}}}{\hat{\pi}_k^{\text{FS}}}, \qquad \sum_{k=1}^K \alpha_k = 1, \qquad \sum_{k=1}^K \alpha_k \hat{\beta}_k = \hat{\beta}_{\text{SSIV}}.
$$

- **Negative weights & monotonicity:** $\alpha_+ = \sum_{\alpha_k > 0} \alpha_k$, $\alpha_- = \sum_{\alpha_k < 0} \alpha_k = 1 - \alpha_+$, and $\|\alpha\|_1 = \alpha_+ - \alpha_- \ge 1$. When $\alpha_- < 0$, $\hat{\beta}_{\text{SSIV}}$ is an affine (not convex) combination of industry IVs $\{\hat{\beta}_k\}$ and can lie outside the convex hull of true industry effects under treatment heterogeneity.
- **Concentration:** $\text{HHI}_\alpha = \sum_{k=1}^K \alpha_k^2$ and $K_{\text{eff}}^\alpha = 1 / \text{HHI}_\alpha$.
- **Zero first-stage guard:** When $|\hat{\pi}_k^{\text{FS}}| \le \tau_{\text{FS}}$, `bartik-rs` sets $\alpha_k = 0$ and `beta_k = None` to prevent $0 \cdot \infty$ corruption.
- **Multi-period panel aggregation:** For stacked $(k, t)$ cells, $\alpha_k^{\text{agg}} = \sum_{t=1}^T \alpha_{kt}$ and $\hat{\beta}_k^{\text{agg}} = (\sum_t \alpha_{kt} \hat{\beta}_{kt}) / \alpha_k^{\text{agg}}$ preserve the exact decomposition identity.
- **Full-share overidentification suite (GPSS Table 3):** On the rank-revealing orthonormal share basis $Q_S \in \mathbb{R}^{L \times r_S}$ ($r_S = K - 1$ when shares sum to a constant and $W$ includes an intercept), `bartik-rs` computes full-share 2SLS ($\kappa = 1$), LIML ($\hat{\kappa}_{\text{LIML}} = 1 + \lambda_{\min}(A_2^{-1/2} B_2 A_2^{-1/2})$), Fuller($a$) ($\kappa = \hat{\kappa}_{\text{LIML}} - a / (L - r_W - r_S)$, defaults $a \in \{1, 4\}$), two-step optimal GMM, Sargan ($\chi^2_{r_S - 1}$), and heteroskedasticity-robust Hansen $J$ ($\chi^2_{r_S - 1}$). When $r_S$ is large, 2SLS suffers from many-weak-instrument bias toward OLS; LIML and Fuller remove this $O(r_S / L)$ bias.

---

### 2.3 BHJ (2022, *REStud*): Quasi-Random Shocks & Incomplete Shares

**Identification assumptions:**
1. **Quasi-random shock assignment:** $\mathbb{E}[g_k \mid q_k, \bar{\varepsilon}_k, s_k] = q_k^\top \mu$, where $\bar{\varepsilon}_k = \frac{1}{s_k} \sum_{l=1}^L e_l s_{lk} \varepsilon_l$ is the exposure-weighted average structural residual for shock $k$.
2. **Shock dispersion (LLN / CLT):** Many conditionally independent shocks (or clusters $c(k) \in \{1, \dots, C\}$) with vanishing exposure concentration: $\text{HHI}_s = \sum_k \tilde{s}_k^2 \to 0$ (equivalently $K_{\text{eff}} = 1 / \text{HHI}_s \to \infty$) and $C_{\text{eff}} = 1 / \sum_{c=1}^C s_c^2 \to \infty$.

**Incomplete-shares control requirement (BHJ Proposition 2 & Remark 3).** Define $S_l = \sum_{k=1}^K s_{lk}$. If $S_l$ varies across locations (e.g., manufacturing share of total employment) and $\mathbb{E}[g_k] = \mu \neq 0$, then:

$$
\mathbb{E}[B_l \mid S, W, \varepsilon] = \sum_{k=1}^K s_{lk} q_k^\top \mu = (S Q)_l^\top \mu.
$$

Omitting $S_{\text{sum}} = S \mathbf{1}_K$ (and more generally $S Q$, or period-interacted $S_{\text{sum}, t}$ in panel designs) from $W$ produces omitted-variable bias proportional to $\mu \cdot \operatorname{Cov}_\Omega(S_{\text{sum}}^\perp, \varepsilon^\perp)$. `bartik-rs` diagnoses this via $\rho_{\text{inc}} = \|M_W S_{\text{sum}}\|_\Omega / \|S_{\text{sum}}\|_\Omega$ (`share_sum_in_controls = true` iff $\rho_{\text{inc}} \le 10^{-10}$) and supports `BhjConfig::auto_include_share_sum = true` to augment $W \leftarrow [W, S Q]$ automatically.

**Shock-level equivalence (`ssaggregate`, BHJ Proposition 1).** With average exposure $s_k = \sum_{l=1}^L e_l s_{lk}$, normalized weight $\tilde{s}_k = s_k / \sum_{j \in \mathcal{K}_+} s_j$, exposure-weighted aggregate $\bar{v}_k^\perp = \frac{1}{s_k} \sum_{l=1}^L e_l s_{lk} v_l^\perp$, and $s_k$-weighted control-residualized vectors $\tilde{g} = M_Q^{(s)} g$, $\tilde{\bar{y}}^\perp = M_Q^{(s)} \bar{y}^\perp$, $\tilde{\bar{x}}^\perp = M_Q^{(s)} \bar{x}^\perp$:

$$
\hat{\beta}_{\text{BHJ}} = \frac{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{y}}_k^\perp}{\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{x}}_k^\perp} = \hat{\beta}_{\text{SSIV}} \quad \text{whenever } S Q \subseteq \operatorname{col}(W).
$$

**Exposure-robust standard errors (BHJ Theorem 2 & Proposition 5):**

$$
\widehat{V}_{\text{BHJ}} = \phi_{\text{BHJ}} \cdot \frac{\sum_{c=1}^C \left(\sum_{k \in c} s_k \tilde{g}_k \hat{r}_k\right)^2}{\left(\sum_{k \in \mathcal{K}_+} s_k \tilde{g}_k \tilde{\bar{x}}_k^\perp\right)^2}, \qquad \hat{r}_k = \tilde{\bar{y}}_k^\perp - \hat{\beta}_{\text{BHJ}} \tilde{\bar{x}}_k^\perp.
$$

The Kleibergen-Paap shock-level first-stage statistic is $F_{\text{KP}}^{\text{BHJ}} = (\hat{\pi}_{\text{FS}}^{\text{BHJ}})^2 / \widehat{V}_{\text{FS}}^{\text{BHJ}}$.

---

### 2.4 AKM (2019, *QJE*): Cross-Regional Sectoral Correlation & AKM0

When structural residuals contain unobserved sectoral components ($\varepsilon_l = \sum_{k=1}^K s_{lk} \eta_k + \nu_l$), two regions far apart geographically but sharing similar industry mixes have correlated residuals. Conventional EHW and state-clustered SEs ignore this cross-regional correlation and suffer severe over-rejection.

With sector-aggregated residuals $\hat{R}_k = (S^\top \Omega \hat{u})_k$ and cluster-level score sums $\hat{A}_c = \sum_{k \in c} \ddot{g}_k \hat{R}_k$:

$$
\widehat{V}_{\text{AKM}}(\hat{\beta}) = \frac{\sum_{c=1}^C \hat{A}_c^2}{D^2}.
$$

`bartik-rs` supports two explicit modes for the effective centered sector shocks $\ddot{g}$:
- **`AkmShockMode::Projected`** (exact `ShiftShareSE` Eq. 27 parity): $\ddot{g} = (S^\top \Omega S)^+ S^\top \Omega B^\perp$ via column-pivoted QR with thin SVD fallback.
- **`AkmShockMode::Observed`** (BHJ-aligned): $\ddot{g} = M_Q^{(s)} g$, which yields $\widehat{\text{SE}}_{\text{AKM}} = \widehat{\text{SE}}_{\text{BHJ, HC0}}$ identically to machine precision.

**Null-imposed AKM0 quadratic confidence set (AKM Remark 6).** Because Wald CIs suffer finite-sample downward leverage bias in concentrated sectors and break down under weak instruments, AKM0 imposes $H_0: \beta = \beta_0$ inside the variance estimator:

$$
CS_{1-\alpha}^{\text{AKM0}} = \left\{\beta_0 \in \mathbb{R} : a \beta_0^2 - 2 b \beta_0 + c \le 0\right\},
$$

with $a = N_X^2 - z^2 M_{XX}$, $b = N_X N_Y - z^2 M_{YX}$, $c = N_Y^2 - z^2 M_{YY}$, and cancellation-free Cauchy-Schwarz discriminant $\Delta = z^2 [N_X^2 \hat{M}_{\text{AKM}} - z^2 (M_{XX} M_{YY} - M_{YX}^2)]$. Notice $a > 0 \iff F_{\text{AKM}}^{\text{FS}} = N_X^2 / M_{XX} > z^2$:
1. $a > 0$: bounded interval $\left[\frac{b-\sqrt{\Delta}}{a}, \frac{b+\sqrt{\Delta}}{a}\right]$ with effective SE $\frac{\text{upper}-\text{lower}}{2z}$.
2. $a < 0, \Delta > 0$: unbounded union of two rays $(-\infty, \frac{b+\sqrt{\Delta}}{a}] \cup [\frac{b-\sqrt{\Delta}}{a}, +\infty)$ (`se_akm0_effective = +inf`).
3. $a < 0, \Delta \le 0$: entire real line $(-\infty, +\infty)$ (`se_akm0_effective = +inf`).
4. $a = 0$: half-line, whole line, or empty set.

---

## 3. Diagnostic Interpretation Playbook

Use this checklist before putting any shift-share table in a paper or sending a revision to referees:

| Diagnostic Field (`bartik-rs`) | Healthy Benchmark | Warning / Red Flag | Recommended Action |
| :--- | :--- | :--- | :--- |
| `bhj.aggregate.share_sum_in_controls` ($\rho_{\text{inc}}$) | `true` ($\rho_{\text{inc}} \le 10^{-10}$) | `false` ($\rho_{\text{inc}} > 10^{-10}$) | Add $S_{\text{sum}}$ (and $S Q$, or $S_{\text{sum}, t}$ in panels) to $W$, or enable `auto_include_share_sum: true` |
| `bhj.parity_diff_vs_ssiv` | $< 10^{-12}$ | $> 10^{-6}$ | Verify $S Q \subseteq \operatorname{col}(W)$ and shock controls $Q$ match across both regressions |
| `effective_sample_size.n_eff_shock` ($K_{\text{eff}}$) | $> 20$ (`max_shock_share < 0.15`) | $< 10$ or `max_shock_share > 0.25` | Prefer AKM0; inspect dominant industries via GPSS Rotemberg weights & LOO |
| `effective_sample_size.n_eff_cluster` ($C_{\text{eff}}$) | $> 15$ | $< 10$ | Report cluster-level exposure, avoid relying solely on asymptotic Wald $p$-values |
| `bhj.first_stage_f_kp` ($F_{\text{KP}}^{\text{BHJ}}$) | $> 10$ (prefer $> 20$) | $< 10$ | Always report `AKM0` confidence set; check weak-IV bias |
| `akm.first_stage_f_akm` ($F_{\text{AKM}}^{\text{FS}}$) | $> z_{\alpha/2}^2$ ($3.84$ at 5%; prefer $> 10$) | $\le 3.84$ | Bounded Wald CI is invalid; report exact `ci_akm0` (`TwoRays` or `WholeLine`) |
| `rotemberg.alpha_sum` / `decomposition_error` | $1.0$ / $< 10^{-12}$ | Deviation $> 10^{-8}$ or `undefined_beta_count > 0` | Check for zero-first-stage industries or singular controls |
| `rotemberg.negative_weight_sum` ($\alpha_-$) | Close to $0$ ($\|\alpha\|_1 \approx 1$) | $\alpha_- < -0.5$ ($\|\alpha\|_1 > 2$) | Caution on monotonicity/LATE; inspect $\bar{\beta}_+$ vs $\bar{\beta}_-$ and LOO stability |
| `rotemberg.effective_rotemberg_industries` ($K_{\text{eff}}^\alpha$) | High relative to $K$; top-5 share $< 0.5$ | Top-1 $> 0.3$ or $K_{\text{eff}}^\alpha < 5$ | Under GPSS, your design identifies off 1–3 industries: prove exogeneity of *those* shares |
| `overid.sargan_p_value` vs `hansen_j_p_value` | Both $> 0.05$ | Sargan rejects while Hansen $J$ passes | Indicates heteroskedasticity (not necessarily endogeneity); compare LIML/Fuller vs 2SLS |
| `shock_balance_test` & `regional_balance_test` | Individual & joint $F$ $p > 0.10$ | Joint $p < 0.05$ or pre-trend $t > 2$ | Control for unbalanced shock/regional covariates or revisit identification |

### Lessons from the Live Worked Run (`cargo run --release --example phd_replication`)

All figures below were produced deterministically in **0.50 s** on 16 threads by `cargo run --release --example phd_replication` (3,250 Monte Carlo replications + 1 full `722 × 120` empirical suite):

1. **Finite-sample coverage & size (Part 1A, $\beta_{\text{true}} = 1.50$, $R = 300$; Part 1B, $H_0: \beta = 0$, $R = 250$):**
   - Conventional **EHW** and **regional CR1** severely under-cover across all strong-IV regimes because they ignore cross-regional sectoral correlation:
     - `Small (120×30)`: `K_eff = 25.4`, `F_KP = 88.6`, `F_AKM = 7.3` — **EHW 72.3%**, **Reg CR1 70.3%**, BHJ 89.7%, AKM 88.3%, **AKM0 95.7%** (`2.3%` unbounded).
     - `Medium (250×75)`: `K_eff = 62.0`, `F_KP = 147.3`, `F_AKM = 13.2` — **EHW 74.7%**, **Reg CR1 72.7%**, BHJ 89.7%, AKM 87.7%, **AKM0 93.7%**.
     - `Large (500×150)`: `K_eff = 124.9`, `F_KP = 245.9`, `F_AKM = 24.1` — **EHW 82.7%**, **Reg CR1 80.3%**, **BHJ 94.0%**, **AKM 94.0%**, **AKM0 95.0%**.
   - Under `No S_l (250×75)` (omitting the incomplete share sum $S_l$ from $W$), location-level SSIV suffers severe bias (**`+0.2685`**, RMSE `0.2804`), collapsing **EHW to 2.0%**, **Reg CR1 to 2.0%**, **AKM to 8.0%**, and **AKM0 to 7.0%**. (Note that BHJ shock-level demeaning absorbs the constant-mean component of shocks, yielding `91.3%` coverage on `beta_bhj` even when location-level `beta_ssiv` diverges — illustrating why checking `share_sum_in_controls` and `parity_diff_vs_ssiv` is mandatory.)
   - Under `Weak-IV (250×75)` (`F_KP = 22.3`, `F_AKM = 8.8`), **AKM0 achieves 96.3% coverage** (`2.3%` unbounded) while EHW (`84.0%`) and Reg CR1 (`81.3%`) under-cover substantially.
   - **Empirical size at $\beta = 0$ ($\alpha = 5\%$):** **EHW rejects 24.0%**, **Reg CR1 23.6%**, BHJ CR1 7.2%, AKM 8.4%, and **AKM0 5.2%**. Power climbs rapidly to **80.0%–87.6% at $\beta = 0.30$** and **98.4%–100.0% at $\beta = 0.50$**.
2. **Simulated ADH-style policy exercise (Part 2, `L=722, G=48, K=120, C=20`, $\beta_{\text{true}} = -0.60$, *synthetic simulation*):**
   - **OLS** is severely attenuated upward (`0.0751`) by positive demand endogeneity; **Naive SSIV** omitting $S_l$ overshoots wildly (`-1.8432`, with `BHJ w/o S_l = -0.2935`); **Controlled SSIV** with $S_l \in W$ recovers **`-0.6579`** (`rho_inc = 4.042e-16`, `|beta_BHJ - beta_SSIV| = 5.551e-16`, `|SE_AKM_obs - SE_BHJ_hc0| = 8.327e-17`).
   - **Subtle concentration warning caught by `bartik-rs`:** Although `F_EHW = 27.9` and `F_KP_BHJ = 22.2` look reassuring, `F_AKM = 3.2 < 3.84`, so **AKM0** returns the unbounded two-ray set $(-\infty, -0.44] \cup [1.83, +\infty)$ (`se_akm0_effective = inf`) — warning the researcher that one dominant industry (`Semiconductors & Related (SIC 3674)`, $\alpha_1 = 0.6464$, $K_{\text{eff}}^\alpha = 1.8$, $\hat{\beta}_{\text{SSIV}}^{(-1)} = -1.3528$) drives excessive weight!
   - **Many-weak-instrument overid contrast:** Full-share 2SLS (`-0.0913`) and GMM2 (`-0.0945`) are biased heavily toward OLS (`0.0751`), while **LIML (`-0.7348`, $\hat{\kappa} = 1.3294$)**, **Fuller(1) (`-0.7230`)**, and **Fuller(4) (`-0.6893`)** eliminate that bias. **Sargan** rejects (`210.42`, $p = 0.000$) due to heteroskedasticity, while **Hansen $J$** passes cleanly (`118.10`, $p = 0.480$).

---

## 4. Seven Common Pitfalls in Applied Shift-Share Research

1. **Omitting the share sum $S_l$ with incomplete shares.** Whenever $\sum_k s_{lk}$ varies across locations (e.g., manufacturing share of employment) and shocks have a nonzero mean, $B_l$ correlates with overall sector size. *Fix:* Always include $S_l$ (and $S_{\text{sum}, t}$ in panel regressions, plus $S Q$ for shock controls $Q$) in $W$.
2. **Reporting only EHW or state-clustered SEs.** Geographic clustering only addresses *spatial* proximity within state borders, not *industrial* proximity across states (e.g., Detroit and Spartanburg, or two tech hubs). *Fix:* Always report BHJ shock-clustered SEs and AKM/AKM0 alongside regional baselines.
3. **Trusting symmetric Wald CIs when $K_{\text{eff}}$ or $F_{\text{AKM}}^{\text{FS}}$ is small.** Even when $F_{\text{EHW}} > 25$ and $F_{\text{KP}}^{\text{BHJ}} > 20$, shock concentration can push $F_{\text{AKM}}^{\text{FS}}$ below $3.84$. *Fix:* Always inspect `akm.first_stage_f_akm` and report the exact `akm.ci_akm0` set.
4. **Ignoring negative Rotemberg weights and single-sector dominance.** A single industry with $\alpha_1 > 0.5$ turns a multi-sector Bartik IV into a disguised single-industry IV. *Fix:* Always print top-5 Rotemberg industries, $\alpha_+/\alpha_-$, $\|\alpha\|_1$, $K_{\text{eff}}^\alpha$, and leave-one-out $\hat{\beta}_{\text{SSIV}}^{(-k)}$.
5. **Conflating leave-in vs. leave-one-out shocks.** When $s_{lk}$ is large for one city (e.g., Detroit in autos), leaving location $l$'s own growth inside $g_k$ causes mechanical finite-sample bias. *Fix:* Construct leave-one-out shocks $g_{k,-l}$ or third-country shocks (as in ADH 2013) where possible, and note that exact Rotemberg decomposition requires a common shock vector $g_k$.
6. **Silent software mismatches in DOF factors and shock modes.** `ivreg2` defaults to asymptotic HC0, `ivreg2, small` applies HC1/CR1, `ShiftShareSE` defaults to `Projected` effective shocks with no cluster-count scaling, and `ssaggregate` expects `Observed` shocks. *Fix:* Check the parity table in Section 5.4 and pass `dof(...)` and `shockmode(...)` explicitly.
7. **Forgetting panel serial correlation across shock periods.** In a $T$-period stacked panel, treating $(k, t)$ cells as independent shocks overstates $C$ by a factor of $T$. *Fix:* Cluster shocks at the *industry* (or 2-digit sector) level via `shock_clusters` so arbitrary serial correlation across periods $t$ is allowed.

---

## 5. Migrating Existing Stata, R, and Python Code to `bartik-rs`

Build the zero-dependency Rust binary once:

```bash
cargo build --release
# Produces ./target/release/bartik (auto-discovered by all three wrappers)
```

### 5.1 Stata Migration (`bartik_weight` / `ssaggregate` + `ivreg2` → `wrappers/stata/bartik.ado`)

**Legacy Stata workflow:**

```stata
* Requires separate SSC packages: bartik_weight, ssaggregate, ivreg2, ranktest
ivregress 2sls y w_0-w_4 [aw=weight], (x = b_iv), vce(cluster state)
bartik_weight, z(s_0-s_49) weightstub(g_) ...
ssaggregate y x w_0-w_4 [aw=weight], n(ind) s(s_) t(year)
ivreg2 y w_0-w_4 (x = g) [aw=s_n], cluster(sic2) small
```

**Migrated `bartik-rs` Stata call (one command, full suite, `17.49×` faster warm on `mm4`):**

```stata
adopath ++ "wrappers/stata"

* In-memory panel (shocks() accepts a matrix, varlist, or CSV path)
bartik y x w_0-w_4 [aw=weight], shares(s_0-s_49) shocks(G) ///
    scluster(SC) rcluster(state) dof(cr1) shockmode(projected) vce(bhj)

display "beta=" e(beta_ssiv) " SE_BHJ=" e(se_bhj) " SE_AKM=" e(se_akm) " SE_AKM0=" e(se_akm0)
display "F_KP=" r(F_kp) " K_eff=" r(n_eff_shock) " sum(alpha)=" r(alpha_sum)
matrix list e(summary)

* Or directly from a self-contained CSV
bartik, input("benchmarks/data/scale.csv") dof(hc0) shockmode(projected)
```

### 5.2 R Migration (`ShiftShareSE` / `AER::ivreg` → `wrappers/r/bartik.R`)

**Legacy R workflow:**

```r
library(AER)
library(ShiftShareSE)
fit_2sls <- ivreg(y ~ x + W | B + W, weights = w)
fit_akm  <- ivreg_ss(y ~ x + W | B, W = S, X = B, method = "all", weights = w, sector_cvar = sic2)
```

**Migrated `bartik-rs` R call (`7.06×` faster warm on `m5`, zero CRAN binary churn):**

```r
source("wrappers/r/bartik.R")

res <- bartik_estimate(
  y = y, x = x, shares = S, shocks = g,
  controls = W, weights = w,
  region_clusters = state, shock_clusters = sic2,
  dof = "hc0", shock_mode = "projected"
)
print(res)
res$summary
head(res$rotemberg_weights)
res$leave_one_out
res$overid

# Or run directly on a CSV file
res_csv <- bartik_estimate_csv("benchmarks/data/scale.csv")
```

### 5.3 Python Migration (`linearmodels` / custom NumPy → `wrappers/python/bartik_py.py`, CLI, or Rust)

**Legacy Python workflow:**

```python
from linearmodels.iv import IV2SLS
res = IV2SLS(y, controls, x, b_iv, weights=w).fit(cov_type="clustered", clusters=state)
# Plus manual Rotemberg weights, ssaggregate, LIML/Fuller, AKM0 quadratic solver...
```

**Migrated `bartik-rs` Python wrapper (stdlib + NumPy only):**

```python
import sys
sys.path.insert(0, "wrappers/python")
import bartik_py as bp

res = bp.estimate(
    y, x, shares, shocks,
    controls=controls, weights=weights,
    region_clusters=region_clusters, shock_clusters=shock_clusters,
    dof="cr1", shock_mode="projected",
)
print(res.summary())
print(res.alpha_weights, res.beta_k, res.ci_bhj, res.ci_akm0)

# Or run directly on a CSV file
res_csv = bp.estimate_csv("benchmarks/data/scale.csv")
```

**CLI & Native Rust (`bartik-core`):**

```bash
# Single self-contained CSV -> pretty JSON
./target/release/bartik estimate --input benchmarks/data/scale.csv --dof cr1 --pretty

# Separate panel/shares/shocks CSVs with automatic incomplete-share-sum control
./target/release/bartik bhj --panel-csv panel.csv --shares-csv shares.csv --shocks-csv shocks.csv \
    --auto-share-sum --dof cr1 --json
```

```rust
use bartik_core::{estimate_all, AkmConfig, AkmShockMode, BhjConfig, DofCorrection, FullSuiteConfig};

let cfg = FullSuiteConfig {
    bhj: BhjConfig {
        dof_correction: DofCorrection::ClusterCr1,
        auto_include_share_sum: true,
        ..BhjConfig::default()
    },
    akm: AkmConfig {
        shock_mode: AkmShockMode::Projected,
        ..AkmConfig::default()
    },
    ..FullSuiteConfig::default()
};
let out = estimate_all(&data, &cfg)?;
```

### 5.4 Software Parity & DOF Mapping Table

| Reference Package / Command | `bartik-rs` Option | Exact Parity Guarantee |
| :--- | :--- | :--- |
| `ivregress 2sls [aw=w]` (non-robust) | `ssiv.se_homoskedastic` | Exact WLS formula ($\frac{\phi}{L} \frac{(\sum e_l \hat{u}_l^2)(\sum e_l (B_l^\perp)^2)}{D^2}$), verified to $< 10^{-11}$ vs. StataNow 19.5 SE |
| `ivreg2 [aw=s], robust` (asymptotic) | `BhjConfig { dof_correction: DofCorrection::Hc0 }` | $\phi = 1$ (default) |
| `ivreg2 [aw=s], robust small` | `BhjConfig { dof_correction: DofCorrection::Hc1 }` | $\phi = \frac{K_+}{K_+ - r_Q - 1}$ |
| `ivreg2 [aw=s], cluster(c) small` / `fixest` | `BhjConfig { dof_correction: DofCorrection::ClusterCr1 }` | $\phi = \frac{C}{C-1}\cdot\frac{K_+-1}{K_+-r_Q-1}$ |
| `ShiftShareSE::ivreg_ss` / `reg_ss` | `AkmConfig { shock_mode: AkmShockMode::Projected }` | Exact Eq. 27 projection $\ddot{g} = (S^\top \Omega S)^+ S^\top \Omega B^\perp$ & AKM0 quadratic CI |
| BHJ `ssaggregate` + shock IV (`Hc0`) | `AkmConfig { shock_mode: AkmShockMode::Observed }` | Exact identity $\widehat{\text{SE}}_{\text{AKM}} = \widehat{\text{SE}}_{\text{BHJ, HC0}}$ |
| `bartik_weight` (GPSS 2020) | `compute_rotemberg`, `compute_leave_one_out`, `compute_share_balance` | Exact $\sum \alpha_k = 1$, $\sum \alpha_k \hat{\beta}_k = \hat{\beta}_{\text{SSIV}}$, Table 1–3 diagnostics |

---

## 6. Reproducing the Worked Study & Local Verification

```bash
# Run the full Monte Carlo power study, ADH-style empirical exercise, and LaTeX table generator
cargo run --release --example phd_replication

# Run the full workspace test suite and local CI checks (zero .github/workflows, fmt, clippy -D warnings)
cargo test --workspace --release
bash scripts/verify.sh
```

Note on deterministic reproducibility: all Monte Carlo and synthetic empirical outputs in [`examples/phd_replication.rs`](../examples/phd_replication.rs) use `bartik_core::Rng` (`Xoshiro256PlusPlus` seeded via `SplitMix64`) with canonical index-order aggregation across `std::thread::scope` workers, so numbers are bit-for-bit identical across runs and CPU thread counts.

---

## 7. Academic References

1. **Adão, R., Kolesár, M., & Morales, E. (2019).** "Shift-Share Designs: Theory and Inference." *The Quarterly Journal of Economics*, 134(4), 1949–2010. https://doi.org/10.1093/qje/qjz025
2. **Autor, D. H., Dorn, D., & Hanson, G. H. (2013).** "The China Syndrome: Local Labor Market Effects of Import Competition in the United States." *American Economic Review*, 103(6), 2121–2168.
3. **Bartik, T. J. (1991).** *Who Benefits from State and Local Economic Development Policies?* W. E. Upjohn Institute for Employment Research.
4. **Borusyak, K., Hull, P., & Jaravel, X. (2022).** "Quasi-Experimental Shift-Share Research Designs." *The Review of Economic Studies*, 89(1), 181–213. https://doi.org/10.1093/restud/rdab030
5. **Fuller, W. A. (1977).** "Some Properties of a Modification of the Limited Information Estimator." *Econometrica*, 45(4), 939–953.
6. **Goldsmith-Pinkham, P., Sorkin, I., & Swift, H. (2020).** "Bartik Instruments: What, When, Why, and How." *American Economic Review*, 110(8), 2586–2624. https://doi.org/10.1257/aer.20181047
7. **Hansen, L. P. (1982).** "Large Sample Properties of Generalized Method of Moments Estimators." *Econometrica*, 50(4), 1029–1054.
8. **Kleibergen, F., & Paap, R. (2006).** "Generalized Reduced Rank Tests Using the Singular Value Decomposition." *Journal of Econometrics*, 133(1), 97–126.
9. **Sargan, J. D. (1958).** "The Estimation of Economic Relationships Using Instrumental Variables." *Econometrica*, 26(3), 393–415.
