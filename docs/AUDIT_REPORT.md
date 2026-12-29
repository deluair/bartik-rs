# Adversarial Reviewer 2 Audit Report: `bartik-rs`

**Scope:** Full mathematical, numerical stability, zero-dependency safety, and cross-engine benchmark fairness audit of `docs/MATH_SPEC.md`, `crates/bartik-core/src/*.rs`, `crates/bartik-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/compare_parity.py`.

---

## 1. Executive Verdict

All critical build, econometric, numerical stability, and benchmark fairness defects uncovered during the adversarial audit have been fixed directly in the codebase and verified end-to-end:

- **`scripts/verify.sh`:** `PASS` (0 `.github/workflows` files, `cargo fmt --all -- --check` clean, `cargo clippy --workspace --all-targets -- -D warnings` 0 warnings, 53/53 release tests passing).
- **Zero-Dependency & Safety Audit:** `PASS` (`crates/bartik-core/Cargo.toml` has empty `[dependencies]`, `crates/bartik-cli/Cargo.toml` depends solely on `bartik-core`, `#![forbid(unsafe_code)]` enforced on both crates, 0 `.unwrap()` / `.expect()` / `panic!` calls in library or CLI source).
- **3-Engine Numerical Parity (`tol = 1e-10`):** `PASS` on both `parity.csv` (`L=200, K=50, p=4`) and `scale.csv` (`L=722, K=397, p=8`):
  - **Rust vs. Python (NumPy/SciPy):** `131/131` checks passed on `parity.csv` (`overall_max_abs_diff = 5.684e-13`) and `131/131` checks passed on `scale.csv` (`overall_max_abs_diff = 3.428e-11`, `rel_diff = 5.366e-13`).
  - **Rust vs. StataNow 19.5 SE (native `ivregress 2sls` + Mata):** `131/131` checks passed on `parity.csv` (`overall_max_abs_diff = 4.547e-13`) and `131/131` checks passed on `scale.csv` (`overall_max_abs_diff = 4.624e-11`, `rel_diff = 2.446e-13`).
  - **R (`benchmarks/bench_r.R`):** All formulas and benchmark timing structure aligned identically with Rust/Python/Stata; `Rscript` is not installed on this host or `mm4`, so `benchmarks/r_results.json` was not fabricated (`NOT RUN`).

---

## 2. Bugs Found and Fixed

### 2.1 Critical Build & Formatting Failures (Rust)
1. **Compile error in `Matrix::transpose_matvec` ([linalg.rs](file:///tmp/rust-econ-fleet/repos/bartik-rs/crates/bartik-core/src/linalg.rs#L502-L534)):**
   - *Defect:* `return Err(...)` inside `thread::scope(|s| { ... })` lacked a trailing `Ok(())` and `?` propagation, failing `cargo build`/`cargo clippy` with `E0308: expected Result<_, BartikError>, found ()`.
   - *Fix:* Annotated the scope closure as `thread::scope(|s| -> Result<()> { ... Ok(()) })?;` so worker panics propagate cleanly as `BartikError::IoError`.
2. **Formatting failure in `compute_leave_one_out_from_rotemberg` ([rotemberg.rs](file:///tmp/rust-econ-fleet/repos/bartik-rs/crates/bartik-core/src/rotemberg.rs#L1371)):**
   - *Defect:* Multi-line method chain failed `cargo fmt --all -- --check` inside `scripts/verify.sh`.
   - *Fix:* Formatted workspace via `cargo fmt --all`.

### 2.2 Econometric Formula & Stale-Binary Parity Defect (Python, R, Stata)
3. **Incorrect weighted homoskedastic 2SLS variance formula in all three external benchmarks ([bench_python.py](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_python.py#L204-L216), [bench_r.R](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_r.R#L221-L233), [bench_stata.do](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_stata.do#L238-L250)):**
   - *Defect:* Under analytic weights (`[aw=w]`, WLS), $\operatorname{Var}(\sqrt{w_l}\varepsilon_l) = \sigma^2$, so the exact homoskedastic 2SLS variance estimator (matching Stata `ivregress 2sls [aw=w]`, `ivreg2 [aw=w]`, and R `AER::ivreg(..., weights=w)`) is:
     $$\widehat{V}_{\text{hom}}(\hat{\beta}) = \frac{\phi}{L}\cdot\frac{\left(\sum_{l=1}^L e_l \hat{u}_l^2\right)\left(\sum_{l=1}^L e_l (B_l^\perp)^2\right)}{D^2}, \qquad e_l = \frac{w_l}{\sum_j w_j}.$$
     While `ssiv.rs` and `docs/MATH_SPEC.md` had been updated to this exact WLS formula, `bench_python.py`, `bench_r.R`, and `bench_stata.do` still used $\sum e_l^2 (B_l^\perp)^2$ instead of $\frac{1}{L}\sum e_l (B_l^\perp)^2$ — producing a **29.8% error** on `parity.csv` (`0.05482` vs. exact `0.04224`) and a **23.3% error** on `scale.csv` (`0.02747` vs. exact `0.02228`). This divergence had been masked by a stale release binary in `$CARGO_TARGET_DIR/release/bartik` predating the `ssiv.rs` fix.
   - *Fix:* Updated `_conventional_ses` / `conventional_ses` / `bartik_conventional_ses` across Python, R, and Stata to use `(1 / n_loc) * e_u2 * e_z2`. Added a direct native Stata assertion in `bench_stata.do` against `ivregress 2sls y w (x = b_iv) [aw=weight]` (non-robust), confirming exact agreement (`< 1e-11`) with StataNow 19.5 SE.

### 2.3 Benchmark Fairness Defects (Rust CLI, Python, R, Stata)
4. **Workload asymmetry in `bartik bench` and redundant FWL passes in `bartik parity` ([main.rs](file:///tmp/rust-econ-fleet/repos/bartik-rs/crates/bartik-cli/src/main.rs#L888-L1060)):**
   - *Defect:* `cmd_bench` invoked `estimate_all`, omitting `akm_observed`, `se_bhj_hc1`, and `leave_one_out_top_k` that Python, R, and Stata all computed on every timed pass — while simultaneously computing `K` per-industry AR confidence sets (`compute_industry_ar_ci = true`) that were neither serialized nor computed by the other engines. Meanwhile, `cmd_parity` invoked `estimate_all`, `estimate_akm`, `estimate_bhj`, and `compute_leave_one_out` separately (recomputing weighted FWL four times) instead of calling `bartik_core::estimate_parity_suite`.
   - *Fix:* Routed both `cmd_parity` and `cmd_bench` through `bartik_core::estimate_parity_suite` with `compute_industry_ar_ci = false` (preserving `compute_industry_ar_ci = true` as the library API default in `RotembergConfig::default()`). All four engines now execute the exact same mathematical suite per timed pass.
5. **Solver & timing parity across external engines ([bench_python.py](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_python.py#L755-L761), [bench_r.R](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_r.R#L793-L816), [bench_stata.do](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_stata.do#L95-L120)):**
   - *Defect:* For AKM `Projected` shock recovery (`argmin ||Omega^{1/2} S v - Omega^{1/2} B^perp||_2`), Rust used column-pivoted QR with SVD fallback on rank deficiency, whereas Python (`dgelsd`), R (`svd`), and Stata (`svd`) ran full SVD on every pass; Stata also ran 5 redundant `ivregress`/`regress` commands inside every warm iteration; R mixed its cold run into `scale_runs_ms` and omitted `scale_metrics`.
   - *Fix:* Switched Python to `scipy.linalg.lstsq(..., lapack_driver="gelsy")` (column-pivoted QR / complete orthogonal factorization), switched R and Stata to column-pivoted QR (`qr(..., LAPACK = TRUE)` / `qrdp`) with SVD fallback when rank-deficient, moved Stata's native `ivregress 2sls` cross-assertions to a dedicated verification pass outside warm timing loops, and aligned R to 1 cold + 3 warm runs with both `parity_metrics` and `scale_metrics`.

### 2.4 Numerical Stability & Defensive Edge-Case Fixes
6. **Scale-invariance & root-cancellation fix in quadratic CI inversion ([bench_python.py](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_python.py#L152-L190), [bench_r.R](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_r.R#L142-L195), [bench_stata.do](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_stata.do#L145-L195)):**
   - *Defect:* `scale = max(|a|, |b|, |c|, 1.0)` broke scale invariance for tiny coefficients (`|a|, |b|, |c| < 1e-14`), misclassifying valid bounded quadratics as degenerate (`a = 0`). Direct `(b ± sqrt(delta)) / a` also risked cancellation when `|a c| << b^2`.
   - *Fix:* Removed the `1.0` floor, guarded `scale == 0.0`, and adopted Citardauq's formula `q = b + copysign(sqrt(delta), b); (q / a, c / q)` matching `linalg::solve_quadratic_inequality`.
7. **Division-free Anderson-Rubin discriminant in Python/R/Stata:**
   - *Defect:* `b_hat = n_y / n_x; r = ay - b_hat * ax` risked overflow for tiny nonzero `n_x`.
   - *Fix:* Replaced with division-free `r = n_x * ay - n_y * ax; nx2_mhat = phi_ehw * dot(r, r)` matching `rotemberg.rs`.
8. **Nullspace singular-vector orthonormality in thin SVD ([linalg.rs](file:///tmp/rust-econ-fleet/repos/bartik-rs/crates/bartik-core/src/linalg.rs#L1471-L1486)):**
   - *Defect:* `svd_thin_tall` normalized right singular vectors whenever `sigma > 0.0`, even for sub-tolerance roundoff singular values (`0 < sigma <= rank_tol`).
   - *Fix:* Restricted direct normalization to `sigma > rank_tol`, letting `complete_orthonormal_basis_cm` (2-pass Gram-Schmidt) produce an exact orthonormal basis for the nullspace.
9. **Covariance symmetrization in BHJ joint Wald test ([bhj.rs](file:///tmp/rust-econ-fleet/repos/bartik-rs/crates/bartik-core/src/bhj.rs#L1041-L1052)):**
   - *Fix:* Explicitly symmetrized `cov = 0.5 * (cov + cov^T)` before Cholesky/SVD inversion.
10. **Control column filter collision on `w_obs` ([main.rs](file:///tmp/rust-econ-fleet/repos/bartik-rs/crates/bartik-cli/src/main.rs#L262-L269), [bench_python.py](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_python.py#L62-L66), [bench_r.R](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/bench_r.R#L40-L43)):**
    - *Fix:* Excluded the weight column (`idx_weight` / `w_obs`) from `w_*` control columns, matching `io.rs`.
11. **Multi-engine verification in [compare_parity.py](file:///tmp/rust-econ-fleet/repos/bartik-rs/benchmarks/compare_parity.py):**
    - *Fix:* Corrected the stale tolerance comment to reflect strict `abs_diff <= tol`, and added automatic parity validation against `benchmarks/stata_results.json` (and `benchmarks/r_results.json` when present).

---

## 3. Mathematical & Statistical Checklist

| Component | Audit Check | Status |
| :--- | :--- | :---: |
| Weighted FWL Projection (`ssiv.rs`) | Column-pivoted Householder QR on $\Omega^{1/2}W$ (no $W^\top \Omega W$ squaring); 2-pass DGKS re-orthogonalization; exact scale invariance in $w \mapsto c w$. | `PASS` |
| Conventional SEs (`ssiv.rs`) | WLS `[aw=w]` homoskedastic $\frac{\phi}{L}\frac{(\sum e_l \hat{u}_l^2)(\sum e_l z_l^2)}{D^2}$, EHW $\phi\frac{\sum(e_l z_l \hat{u}_l)^2}{D^2}$, regional CR1 $\frac{G}{G-1}\frac{L-1}{L-r_W-1}$; verified against StataNow 19.5 SE `ivregress 2sls` to `< 1e-11`. | `PASS` |
| GPSS Rotemberg Weights (`rotemberg.rs`) | Exact $\sum \alpha_k = 1$, $\sum \alpha_k \hat{\beta}_k = \hat{\beta}_{\text{SSIV}}$, zero-first-stage `Option<f64>` tracking, multi-period panel aggregation, LOO identity, per-industry WLS $F_{k,\text{hom}}$ and HC1 $F_{k,\text{EHW}}$. | `PASS` |
| Overidentification (`rotemberg.rs`) | Rank-revealing $Q_S$ basis ($r_S = K - 1$ for complete shares + intercept), exact 2x2 Cholesky + Citardauq LIML $\hat{\kappa}_{\text{LIML}}$, Fuller($a_1, a_2$) with $L - r_W - r_S$ DOF, Sargan ($L\|Q_S^\top \tilde{u}\|^2/\|\tilde{u}\|^2$), 2-step optimal GMM & Hansen $J$ ($\hat{\Sigma}_m = \sum_l \tilde{u}_l^2 q_{S,l} q_{S,l}^\top$). | `PASS` |
| BHJ Shock-Level SSIV (`bhj.rs`) | `ssaggregate` exposure weights $s_k = \sum_l e_l s_{lk}$, incomplete-share residual ratio $\rho_{\text{inc}}$, Proposition 1 exact equivalence (`< 1e-15`), `Hc0`/`Hc1`/`ClusterSimple`/`ClusterCr1` DOF modes, $F_{\text{KP}}^{\text{BHJ}}$, $K_{\text{eff}} = 1/\sum \tilde{s}_k^2$, Table 2 shock & regional balance + joint Wald / $F_{M, C-1}$. | `PASS` |
| AKM & AKM0 (`akm.rs`) | Both `Projected` (`ShiftShareSE` Eq. 27) and `Observed` (BHJ-aligned) shock modes; exact AKM(`Observed`) = BHJ(`Hc0`) identity (`< 1e-16`); cancellation-free Cauchy-Schwarz discriminant $\Delta$; complete 4-case weak-IV quadratic inversion (`Bounded`, `TwoRays`, `WholeLine`, half-lines, `Empty`). | `PASS` |
| Special Functions (`linalg.rs`) | Cody `erfc`, Acklam + Halley `normal_quantile`, Lanczos `ln_gamma`, series + Lentz CF `gamma_q` (`chi2_sf`), Lentz CF `betainc` (`f_sf`, `t_two_sided_p`) verified to `< 1e-12`. | `PASS` |
| Data Provenance | Checked `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`): `bls_qcew_shares.csv` is absent; both `parity.csv` and `scale.csv` are deterministic synthetic panels (seed 42) modeled on US CBP / Autor-Dorn-Hanson (2013) dimensions. | `VERIFIED` |

---

## 4. Verified Post-Fix Parity & Benchmark Summary

All numbers below come directly from executing the freshly compiled release binary (`/tmp/rust-econ-fleet/target/release/bartik`), `benchmarks/bench_python.py` (`OPENBLAS_NUM_THREADS=1`), and `benchmarks/bench_stata.do` on StataNow 19.5 SE (`mm4`):

| Metric | `parity.csv` (`200 × 50 × 4`) | `scale.csv` (`722 × 397 × 8`) |
| :--- | ---: | ---: |
| Rust vs. Python checks passed (`tol = 1e-10`) | **131 / 131** | **131 / 131** |
| Rust vs. Python `core_max_abs_diff` / `overall_max_abs_diff` | `6.22e-14` / `5.68e-13` | `3.43e-11` / `3.43e-11` |
| Rust vs. StataNow 19.5 SE checks passed (`tol = 1e-10`) | **131 / 131** | **131 / 131** |
| Rust vs. StataNow `core_max_abs_diff` / `overall_max_abs_diff` | `1.15e-14` / `4.55e-13` | `4.62e-11` / `4.62e-11` |
| `beta_ssiv` (`Rust` / `Python` / `Stata`) | `1.487599303435` | `1.791950456570` |
| `se_homoskedastic` (WLS `[aw=w]`, verified by `ivregress 2sls`) | `0.042238939424` | `0.022281156965` |
| `se_bhj` (HC0, clustered) | `0.099089639077` | `0.027922137095` |
| `se_akm` (projected) / `se_akm0_effective` | `0.096998516460` / `0.142631849549` | `0.027585420864` / `0.029507703763` |
| Rust warm median (`16t` / `1t`) | `0.95 ms` / `0.69 ms` | `42.25 ms` / `92.28 ms` |
| Python warm median (`OPENBLAS=1`, `dgelsy`) | `1.68 ms` | `42.47 ms` |
| StataNow 19.5 SE warm median (`qrdp` + Mata) | `6.00 ms` | `469.00 ms` |
| End-to-end cold (`load + cold`, Rust vs. Python) | `3.87 ms` vs. `8.72 ms` (**2.25×**) | `102.95 ms` vs. `188.41 ms` (**1.83×**) |
| Peak RSS (Rust vs. Python) | `54.54 MB` vs. `130.53 MB` (**2.39× lower**) | `54.54 MB` vs. `130.53 MB` (**2.39× lower**) |
