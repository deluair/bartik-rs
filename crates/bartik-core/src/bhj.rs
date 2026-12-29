//! Borusyak, Hull & Jaravel (2022, REStud) exposure-robust shock-level SSIV estimator,
//! `ssaggregate` transformation, effective sample size (`1 / sum s_k^2`), and shock-level balance tests.

use std::collections::BTreeMap;

use crate::error::{BartikError, Result};
use crate::linalg::{
    axpy_add_4x, chi2_sf, cholesky_solve, compensated_sum, dot_kahan, f_sf, normal_quantile,
    normal_two_sided_p, orthogonalize_against_q, pseudoinverse_solve, qr_pivoted, svd_thin,
    two_sum, weighted_dot_kahan, weighted_mean_var, weighted_quantile, CholeskyFactor, Matrix,
};
use crate::ssiv::{
    compute_fwl_projection, normalized_weights, residualize_location_vec, FwlProjection,
};
use crate::types::{ConfidenceSet, DofCorrection, ShiftShareData};

/// Configuration for Borusyak, Hull & Jaravel (2022) shock-level SSIV estimation.
#[derive(Debug, Clone, Copy)]
pub struct BhjConfig {
    /// Degrees-of-freedom scaling for shock-level robust / cluster-robust SEs (default `Hc0`).
    pub dof_correction: DofCorrection,
    /// Whether to include an intercept column in the shock-level control matrix `Q` (default `true`).
    pub include_shock_intercept: bool,
    /// When exposure shares are incomplete (`S_l != const`) and not already spanned by `W`,
    /// automatically augment `W` with `S * Q` so BHJ Propositions 1 & 5 hold identically (default `false`).
    pub auto_include_share_sum: bool,
    /// If `true`, return [`BartikError::IncompleteSharesUncontrolled`] when incomplete shares are not spanned by `W`.
    pub strict_incomplete_shares: bool,
    /// Significance level `alpha` for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Null hypothesis value `beta0` for hypothesis testing (default `0.0`).
    pub beta0: f64,
}

impl Default for BhjConfig {
    fn default() -> Self {
        Self {
            dof_correction: DofCorrection::Hc0,
            include_shock_intercept: true,
            auto_include_share_sum: false,
            strict_incomplete_shares: false,
            alpha: 0.05,
            beta0: 0.0,
        }
    }
}

/// Regression mode for BHJ regional-covariate exposure-aggregated balance tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceMode {
    /// Regress shock-aggregated covariate `z_bar_k^perp` directly on residualized shock `g_tilde_k`
    /// with weights `s_k` (BHJ 2022, Table 2 Panel B).
    ShockLevelOls,
    /// Regress `z_bar_k^perp` on `b_bar_k^perp` instrumented by `g_tilde_k` with weights `s_k`,
    /// matching the location-level reduced-form coefficient with exposure-robust SEs.
    RegionalReducedForm,
}

/// Output of the BHJ `ssaggregate` exposure-weighted transformation from locations to shocks.
#[derive(Debug, Clone)]
pub struct ShockAggregate {
    /// Indices of active shocks with positive average exposure (`s_k > 0`).
    pub active_indices: Vec<usize>,
    /// Average industry exposure weights `s_k = sum_l e_l s_{lk}` over active shocks.
    pub s_k: Vec<f64>,
    /// Normalized shock weights `s_tilde_k = s_k / sum_j s_j` summing to `1.0`.
    pub s_k_normalized: Vec<f64>,
    /// Exposure-weighted shock-level outcome aggregates `y_bar_k^perp`.
    pub y_bar: Vec<f64>,
    /// Exposure-weighted shock-level endogenous aggregates `x_bar_k^perp`.
    pub x_bar: Vec<f64>,
    /// Exposure-weighted shock-level Bartik IV aggregates `b_bar_k^perp`.
    pub b_bar: Vec<f64>,
    /// Minimum location share sum `min_l S_l`.
    pub share_sum_min: f64,
    /// Maximum location share sum `max_l S_l`.
    pub share_sum_max: f64,
    /// Weighted standard deviation of `S_l` across locations.
    pub share_sum_sd: f64,
    /// Whether `S_sum` lies within `col(W)` (relative residual `<= 1e-10`).
    pub share_sum_in_controls: bool,
}

/// Effective sample size and exposure concentration diagnostics (BHJ 2022, Section 4.2 & Table 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveSampleSize {
    /// Total number of shocks `K` supplied.
    pub k_total: usize,
    /// Number of active shocks `K_+` with `s_k > 0`.
    pub k_active: usize,
    /// Shock-level Herfindahl index `HHI_s = sum_k s_tilde_k^2`.
    pub hhi_shock: f64,
    /// Effective number of shocks `K_eff = 1 / sum_k s_tilde_k^2`.
    pub n_eff_shock: f64,
    /// Largest single normalized shock exposure share `max_k s_tilde_k`.
    pub max_shock_share: f64,
    /// Number of shock clusters `C` (`K_+` if unclustered).
    pub n_clusters: usize,
    /// Cluster-level Herfindahl index `HHI_c = sum_c s_c^2`.
    pub hhi_cluster: f64,
    /// Effective number of shock clusters `C_eff = 1 / sum_c s_c^2`.
    pub n_eff_cluster: f64,
    /// Largest single cluster exposure share `max_c s_c`.
    pub max_cluster_share: f64,
}

/// Exposure-weighted shock summary statistics and variance decomposition (BHJ 2022, Table 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShockSummaryStats {
    /// Exposure-weighted mean `sum_k s_tilde_k g_k`.
    pub weighted_mean: f64,
    /// Exposure-weighted standard deviation of raw shocks `g_k`.
    pub weighted_sd: f64,
    /// Exposure-weighted standard deviation of residualized shocks `g_tilde_k`.
    pub residualized_sd: f64,
    /// Exposure-weighted interquartile range (75th minus 25th weighted percentile).
    pub weighted_iqr: f64,
    /// Minimum active shock value.
    pub min: f64,
    /// Maximum active shock value.
    pub max: f64,
    /// Between-cluster variance share `R^2_cluster in [0, 1]` (`None` when unclustered).
    pub between_cluster_r2: Option<f64>,
}

/// Complete Borusyak, Hull & Jaravel (2022) shock-level SSIV estimation result.
#[derive(Debug, Clone)]
pub struct BhjResult {
    /// Shock-level SSIV point estimate `beta_BHJ`.
    pub beta_bhj: f64,
    /// Exposure-robust BHJ standard error `se_BHJ`.
    pub se_bhj: f64,
    /// Test statistic `(beta_bhj - beta0) / se_bhj`.
    pub t_stat: f64,
    /// Two-sided asymptotic `p`-value against `H_0: beta = beta0`.
    pub p_value: f64,
    /// `(1 - alpha)` Wald confidence interval.
    pub ci: ConfidenceSet,
    /// Shock-level first-stage slope `pi_FS^BHJ` (`x_bar^perp` on `g_tilde`).
    pub first_stage_coef: f64,
    /// Exposure-robust SE of `first_stage_coef`.
    pub first_stage_se: f64,
    /// BHJ shock-level Kleibergen-Paap rk Wald first-stage `F`-statistic.
    pub first_stage_f_kp: f64,
    /// Shock-level reduced-form slope `pi_RF^BHJ` (`y_bar^perp` on `g_tilde`).
    pub reduced_form_coef: f64,
    /// Exposure-robust SE of `reduced_form_coef`.
    pub reduced_form_se: f64,
    /// Effective rank `r_Q` of shock-level controls `Q`.
    pub shock_control_rank: usize,
    /// Shock-level residualized shocks `g_tilde_k` over active shocks.
    pub residualized_shocks: Vec<f64>,
    /// Shock-level structural IV residuals `r_hat_k` over active shocks.
    pub residuals_shock: Vec<f64>,
    /// Effective sample size and concentration metrics.
    pub effective_sample_size: EffectiveSampleSize,
    /// Shock distribution summary statistics.
    pub shock_summary: ShockSummaryStats,
    /// Underlying `ssaggregate` shock-level dataset.
    pub aggregate: ShockAggregate,
    /// Absolute difference `|beta_bhj - beta_ssiv|` verifying Proposition 1 equivalence.
    pub parity_diff_vs_ssiv: f64,
}

/// Single covariate row in a BHJ shock-level or exposure-aggregated balance test (BHJ Table 2).
#[derive(Debug, Clone)]
pub struct BalanceTestRow {
    /// Name of the tested pre-determined covariate.
    pub name: String,
    /// Estimated balance regression coefficient.
    pub coef: f64,
    /// Exposure-robust (or shock-clustered) standard error.
    pub se: f64,
    /// `t`-statistic `coef / se`.
    pub t_stat: f64,
    /// Two-sided asymptotic `p`-value.
    pub p_value: f64,
}

/// Combined BHJ balance test table with individual tests and joint Wald / `F` omnibus test.
#[derive(Debug, Clone)]
pub struct BhjBalanceResult {
    /// Individual covariate balance regressions.
    pub rows: Vec<BalanceTestRow>,
    /// Joint Wald chi-squared statistic testing all covariate coefficients jointly zero.
    pub joint_wald_chi2: f64,
    /// Degrees of freedom `M` (number of linearly independent tested covariates).
    pub joint_df: usize,
    /// Asymptotic chi-squared `p`-value for the joint balance test.
    pub joint_p_value_chi2: f64,
    /// Small-sample `F = W / M` statistic (`~ F_{M, C - 1}` when `C > 1`).
    pub joint_f_stat: Option<f64>,
    /// `F`-distribution `p`-value for the joint balance test.
    pub joint_p_value_f: Option<f64>,
}

/// Builds the full shock-level control matrix `Q_full` (`K x p_q`).
pub(crate) fn build_shock_controls_full(
    data: &ShiftShareData,
    include_intercept: bool,
) -> Result<Option<Matrix>> {
    let k = data.num_shocks();
    let mut q_opt: Option<Matrix> = None;
    if include_intercept {
        q_opt = Some(Matrix::new(k, 1, vec![1.0; k])?);
    }
    if let Some(ref q) = data.shock_controls {
        if q.cols() > 0 {
            q_opt = match q_opt {
                Some(prev) => Some(prev.hstack(q)?),
                None => Some(q.clone()),
            };
        }
    }
    Ok(q_opt)
}

/// Builds orthonormal basis `Q_Q` of `Omega_s^{1/2} Q` restricted to `active_indices`.
pub(crate) fn shock_control_qr(
    data: &ShiftShareData,
    include_intercept: bool,
    active_indices: &[usize],
    s_k: &[f64],
) -> Result<(Matrix, usize)> {
    let k_act = active_indices.len();
    let q_full = build_shock_controls_full(data, include_intercept)?;
    match q_full {
        Some(q_mat) if q_mat.cols() > 0 => {
            let p_q = q_mat.cols();
            let mut tilde_q_data = vec![0.0; k_act * p_q];
            for (row_out, &orig_k) in active_indices.iter().enumerate() {
                let sw = s_k[row_out].sqrt();
                let src_row = q_mat.row(orig_k)?;
                for c in 0..p_q {
                    tilde_q_data[row_out * p_q + c] = src_row[c] * sw;
                }
            }
            let tilde_q = Matrix::new(k_act, p_q, tilde_q_data)?;
            let qr = qr_pivoted(&tilde_q)?;
            Ok((qr.q, qr.rank))
        }
        _ => Ok((Matrix::zeros(k_act, 0)?, 0)),
    }
}

/// Projects a shock-level vector onto `col(Q)^perp` in the `Omega_s`-inner product.
pub(crate) fn residualize_shock_vec(
    q_basis: &Matrix,
    sqrt_s: &[f64],
    v: &[f64],
) -> Result<Vec<f64>> {
    let tilde: Vec<f64> = v
        .iter()
        .zip(sqrt_s.iter())
        .map(|(&vi, &sw)| vi * sw)
        .collect();
    let perp = orthogonalize_against_q(q_basis, &tilde)?;
    if q_basis.cols() > 0 {
        let raw_norm_sq = dot_kahan(&tilde, &tilde)?;
        let perp_norm_sq = dot_kahan(&perp, &perp)?;
        if perp_norm_sq <= 1e-26 * raw_norm_sq {
            return Ok(vec![0.0; v.len()]);
        }
    }
    Ok(perp
        .iter()
        .zip(sqrt_s.iter())
        .map(|(&pi, &sw)| pi / sw)
        .collect())
}

/// Computes FWL projection honoring BHJ incomplete-share options (`auto_include_share_sum` / `strict`).
fn compute_bhj_fwl(data: &ShiftShareData, config: &BhjConfig) -> Result<FwlProjection> {
    let base_fwl = compute_fwl_projection(data, None)?;
    let in_controls = base_fwl.share_sum_residual_ratio <= 1e-10;

    if config.auto_include_share_sum {
        let q_full = build_shock_controls_full(data, config.include_shock_intercept)?;
        let extra = match q_full {
            Some(q_mat) if q_mat.cols() > 0 => data.shares.matmul(&q_mat)?,
            _ => {
                // Fall back to S * 1_K.
                let ones = Matrix::new(data.num_shocks(), 1, vec![1.0; data.num_shocks()])?;
                data.shares.matmul(&ones)?
            }
        };
        return compute_fwl_projection(data, Some(&extra));
    }

    if config.strict_incomplete_shares {
        if !in_controls {
            return Err(BartikError::IncompleteSharesUncontrolled {
                residual_norm: base_fwl.share_sum_residual_ratio,
            });
        }
        // Under BHJ Propositions 2 & 5, full equivalence also requires S * Q subseteq col(W).
        if let Some(ref q_mat) = data.shock_controls {
            if q_mat.cols() > 0 {
                let sq = data.shares.matmul(q_mat)?;
                let sqrt_e: Vec<f64> = base_fwl.weights_norm.iter().map(|&w| w.sqrt()).collect();
                for j in 0..sq.cols() {
                    let col = sq.col(j)?;
                    let tilde_col: Vec<f64> = col
                        .iter()
                        .zip(sqrt_e.iter())
                        .map(|(&v, &s)| v * s)
                        .collect();
                    let col_norm = dot_kahan(&tilde_col, &tilde_col)?.sqrt();
                    if col_norm > 0.0 {
                        let perp = orthogonalize_against_q(&base_fwl.q_controls, &tilde_col)?;
                        let ratio = dot_kahan(&perp, &perp)?.sqrt() / col_norm;
                        if ratio > 1e-10 {
                            return Err(BartikError::IncompleteSharesUncontrolled {
                                residual_norm: ratio,
                            });
                        }
                    }
                }
            }
        }
    }

    Ok(base_fwl)
}

/// Exposure-weighted shock aggregation for a single residualized location vector.
fn aggregate_vec_to_shocks(
    shares: &Matrix,
    weights_norm: &[f64],
    v_perp: &[f64],
    active_indices: &[usize],
    s_k: &[f64],
) -> Result<Vec<f64>> {
    let ev: Vec<f64> = weights_norm
        .iter()
        .zip(v_perp.iter())
        .map(|(&e, &v)| e * v)
        .collect();
    let st_ev = shares.transpose_matvec(&ev)?;
    let mut out = Vec::with_capacity(active_indices.len());
    for (pos, &k) in active_indices.iter().enumerate() {
        out.push(st_ev[k] / s_k[pos]);
    }
    Ok(out)
}

/// Internal `ssaggregate` reusing a precomputed FWL projection in a single fused pass over `S`.
fn ssaggregate_from_fwl(data: &ShiftShareData, fwl: &FwlProjection) -> Result<ShockAggregate> {
    let k_total = data.num_shocks();
    let w = &fwl.weights_norm;
    let ey: Vec<f64> = w
        .iter()
        .zip(fwl.y_perp.iter())
        .map(|(&e, &v)| e * v)
        .collect();
    let ex: Vec<f64> = w
        .iter()
        .zip(fwl.x_perp.iter())
        .map(|(&e, &v)| e * v)
        .collect();
    let eb: Vec<f64> = w
        .iter()
        .zip(fwl.b_perp.iter())
        .map(|(&e, &v)| e * v)
        .collect();
    let mut agg_all = data.shares.transpose_matvec_multi(&[w, &ey, &ex, &eb])?;
    let st_eb = agg_all.pop().unwrap_or_default();
    let st_ex = agg_all.pop().unwrap_or_default();
    let st_ey = agg_all.pop().unwrap_or_default();
    let s_all = agg_all.pop().unwrap_or_default();

    let mut active_indices = Vec::with_capacity(k_total);
    let mut s_k = Vec::with_capacity(k_total);
    for (k, &sk) in s_all.iter().enumerate() {
        if sk > 0.0 {
            active_indices.push(k);
            s_k.push(sk);
        }
    }
    if active_indices.is_empty() {
        return Err(BartikError::ZeroExposureShock {
            total_shocks: k_total,
        });
    }

    let s_sum = compensated_sum(&s_k);
    let inv_s_sum = 1.0 / s_sum;
    let k_act = active_indices.len();
    let mut s_k_normalized = Vec::with_capacity(k_act);
    let mut y_bar = Vec::with_capacity(k_act);
    let mut x_bar = Vec::with_capacity(k_act);
    let mut b_bar = Vec::with_capacity(k_act);
    for (pos, &k) in active_indices.iter().enumerate() {
        let sk = s_k[pos];
        let inv_sk = 1.0 / sk;
        s_k_normalized.push(sk * inv_s_sum);
        y_bar.push(st_ey[k] * inv_sk);
        x_bar.push(st_ex[k] * inv_sk);
        b_bar.push(st_eb[k] * inv_sk);
    }

    let mut share_sum_min = f64::INFINITY;
    let mut share_sum_max = f64::NEG_INFINITY;
    for &sl in &fwl.share_sums {
        if sl < share_sum_min {
            share_sum_min = sl;
        }
        if sl > share_sum_max {
            share_sum_max = sl;
        }
    }
    let (_, share_sum_var) = weighted_mean_var(&fwl.share_sums, &fwl.weights_norm)?;

    Ok(ShockAggregate {
        active_indices,
        s_k,
        s_k_normalized,
        y_bar,
        x_bar,
        b_bar,
        share_sum_min,
        share_sum_max,
        share_sum_sd: share_sum_var.max(0.0).sqrt(),
        share_sum_in_controls: fwl.share_sum_residual_ratio <= 1e-10,
    })
}

/// Computes BHJ effective sample size from active indices and normalized shock weights.
fn effective_sample_size_from_active(
    k_total: usize,
    active_indices: &[usize],
    s_k_normalized: &[f64],
    shock_clusters: Option<&[usize]>,
) -> EffectiveSampleSize {
    let k_active = active_indices.len();
    let mut hhi_s = 0.0_f64;
    let mut hhi_c = 0.0_f64;
    let mut max_shock_share = 0.0_f64;
    for &s in s_k_normalized {
        if s > max_shock_share {
            max_shock_share = s;
        }
        let (ns, err) = two_sum(hhi_s, s * s);
        hhi_s = ns;
        hhi_c += err;
    }
    let hhi_shock = hhi_s + hhi_c;
    let n_eff_shock = if hhi_shock > 0.0 {
        1.0 / hhi_shock
    } else {
        0.0
    };

    match shock_clusters {
        Some(sc) => {
            let mut cluster_weights: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
            for (pos, &orig_k) in active_indices.iter().enumerate() {
                let entry = cluster_weights.entry(sc[orig_k]).or_insert((0.0, 0.0));
                let (ns, err) = two_sum(entry.0, s_k_normalized[pos]);
                entry.0 = ns;
                entry.1 += err;
            }
            let n_clusters = cluster_weights.len();
            let mut hhi_s = 0.0_f64;
            let mut hhi_c = 0.0_f64;
            let mut max_cluster_share = 0.0_f64;
            for &(s, c) in cluster_weights.values() {
                let sw = s + c;
                if sw > max_cluster_share {
                    max_cluster_share = sw;
                }
                let (ns, err) = two_sum(hhi_s, sw * sw);
                hhi_s = ns;
                hhi_c += err;
            }
            let hhi_cluster = hhi_s + hhi_c;
            let n_eff_cluster = if hhi_cluster > 0.0 {
                1.0 / hhi_cluster
            } else {
                0.0
            };
            EffectiveSampleSize {
                k_total,
                k_active,
                hhi_shock,
                n_eff_shock,
                max_shock_share,
                n_clusters,
                hhi_cluster,
                n_eff_cluster,
                max_cluster_share,
            }
        }
        None => EffectiveSampleSize {
            k_total,
            k_active,
            hhi_shock,
            n_eff_shock,
            max_shock_share,
            n_clusters: k_active,
            hhi_cluster: hhi_shock,
            n_eff_cluster: n_eff_shock,
            max_cluster_share: max_shock_share,
        },
    }
}

/// Computes cluster-aggregated squared score sum `sum_c (sum_{k in c} score_k)^2` without per-cluster Vec allocations.
fn cluster_score_meat(
    scores: &[f64],
    active_indices: &[usize],
    shock_clusters: Option<&[usize]>,
) -> (f64, usize) {
    match shock_clusters {
        Some(sc) => {
            let mut groups: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
            for (pos, &orig_k) in active_indices.iter().enumerate() {
                let entry = groups.entry(sc[orig_k]).or_insert((0.0, 0.0));
                let (ns, err) = two_sum(entry.0, scores[pos]);
                entry.0 = ns;
                entry.1 += err;
            }
            let n_clusters = groups.len();
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for &(s, c) in groups.values() {
                let tot = s + c;
                let (ns, err) = two_sum(sum, tot * tot);
                sum = ns;
                comp += err;
            }
            (sum + comp, n_clusters)
        }
        None => {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for &s in scores {
                let (ns, err) = two_sum(sum, s * s);
                sum = ns;
                comp += err;
            }
            (sum + comp, scores.len())
        }
    }
}

/// Computes BHJ degrees-of-freedom scaling factor `phi_BHJ`.
fn bhj_dof_multiplier(
    k_active: usize,
    r_q: usize,
    n_clusters: usize,
    is_clustered: bool,
    mode: DofCorrection,
    context: &'static str,
) -> Result<f64> {
    match mode {
        DofCorrection::Hc0 => Ok(1.0),
        DofCorrection::Hc1 => {
            let df = (k_active as isize) - (r_q as isize) - 1;
            if df < 1 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context,
                    available: df,
                    required: 1,
                });
            }
            Ok((k_active as f64) / (df as f64))
        }
        DofCorrection::ClusterSimple => {
            let c = if is_clustered { n_clusters } else { k_active };
            if c < 2 {
                return Err(BartikError::InvalidParameter {
                    name: "shock_clusters",
                    reason: format!("ClusterSimple DOF requires at least 2 clusters, got {c}"),
                });
            }
            Ok((c as f64) / ((c - 1) as f64))
        }
        DofCorrection::ClusterCr1 => {
            let df = (k_active as isize) - (r_q as isize) - 1;
            if df < 1 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context,
                    available: df,
                    required: 1,
                });
            }
            if is_clustered {
                if n_clusters < 2 {
                    return Err(BartikError::InvalidParameter {
                        name: "shock_clusters",
                        reason: format!(
                            "ClusterCr1 DOF requires at least 2 shock clusters, got {n_clusters}"
                        ),
                    });
                }
                Ok(((n_clusters as f64) / ((n_clusters - 1) as f64))
                    * (((k_active - 1) as f64) / (df as f64)))
            } else {
                Ok((k_active as f64) / (df as f64))
            }
        }
    }
}

/// Executes the BHJ (2022) `ssaggregate` exposure-weighted projection from locations to shocks.
pub fn ssaggregate(data: &ShiftShareData, config: &BhjConfig) -> Result<ShockAggregate> {
    data.validate()?;
    let fwl = compute_bhj_fwl(data, config)?;
    ssaggregate_from_fwl(data, &fwl)
}

/// Computes BHJ shock-level and cluster-level effective sample sizes (`1 / sum s_k^2`).
pub fn compute_effective_sample_size(data: &ShiftShareData) -> Result<EffectiveSampleSize> {
    data.validate()?;
    let weights_norm = normalized_weights(data)?;
    let s_all = data.shares.transpose_matvec(&weights_norm)?;
    let mut active_indices = Vec::new();
    let mut s_k = Vec::new();
    for (k, &sk) in s_all.iter().enumerate() {
        if sk > 0.0 {
            active_indices.push(k);
            s_k.push(sk);
        }
    }
    if active_indices.is_empty() {
        return Err(BartikError::ZeroExposureShock {
            total_shocks: data.num_shocks(),
        });
    }
    let s_sum = compensated_sum(&s_k);
    let inv = 1.0 / s_sum;
    let s_k_normalized: Vec<f64> = s_k.iter().map(|&v| v * inv).collect();
    Ok(effective_sample_size_from_active(
        data.num_shocks(),
        &active_indices,
        &s_k_normalized,
        data.shock_clusters.as_deref(),
    ))
}

/// Estimates BHJ (2022) shock-level SSIV, exposure-robust SEs, `F_KP`, effective sample size,
/// and Proposition 1 parity check against location-level 2SLS.
pub fn estimate_bhj(data: &ShiftShareData, config: &BhjConfig) -> Result<BhjResult> {
    data.validate()?;
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(BartikError::InvalidParameter {
            name: "alpha",
            reason: format!("significance level must be in (0, 1), got {}", config.alpha),
        });
    }
    if !config.beta0.is_finite() {
        return Err(BartikError::InvalidParameter {
            name: "beta0",
            reason: "null hypothesis beta0 must be finite".to_string(),
        });
    }

    let fwl = compute_bhj_fwl(data, config)?;
    estimate_bhj_from_fwl(data, &fwl, config)
}

/// Internal BHJ estimation reusing a precomputed [`FwlProjection`].
pub(crate) fn estimate_bhj_from_fwl(
    data: &ShiftShareData,
    fwl: &FwlProjection,
    config: &BhjConfig,
) -> Result<BhjResult> {
    let aggregate = ssaggregate_from_fwl(data, fwl)?;
    let k_active = aggregate.active_indices.len();
    let sqrt_s: Vec<f64> = aggregate.s_k.iter().map(|&sk| sk.sqrt()).collect();

    let (q_basis, shock_control_rank) = shock_control_qr(
        data,
        config.include_shock_intercept,
        &aggregate.active_indices,
        &aggregate.s_k,
    )?;

    let g_active: Vec<f64> = aggregate
        .active_indices
        .iter()
        .map(|&k| data.shocks[k])
        .collect();
    let g_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &g_active)?;
    let y_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &aggregate.y_bar)?;
    let x_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &aggregate.x_bar)?;

    let num_gy = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &y_tilde)?;
    let den_gx = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &x_tilde)?;
    let gg = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &g_tilde)?;
    let xx = weighted_dot_kahan(&aggregate.s_k, &x_tilde, &x_tilde)?;

    if den_gx == 0.0 || !den_gx.is_finite() || den_gx.abs() <= 1e-15 * (gg * xx).sqrt() {
        return Err(BartikError::ZeroDenominator {
            context: "BHJ shock-level IV denominator (sum s_k g_tilde_k x_bar_tilde_k)",
            value: den_gx,
        });
    }
    if gg <= 0.0 || !gg.is_finite() {
        return Err(BartikError::ZeroDenominator {
            context: "BHJ shock variance (sum s_k g_tilde_k^2)",
            value: gg,
        });
    }

    let beta_bhj = num_gy / den_gx;
    let residuals_shock: Vec<f64> = y_tilde
        .iter()
        .zip(x_tilde.iter())
        .map(|(&yk, &xk)| yk - beta_bhj * xk)
        .collect();

    let eff_n = effective_sample_size_from_active(
        data.num_shocks(),
        &aggregate.active_indices,
        &aggregate.s_k_normalized,
        data.shock_clusters.as_deref(),
    );

    let phi_bhj = bhj_dof_multiplier(
        k_active,
        shock_control_rank,
        eff_n.n_clusters,
        data.shock_clusters.is_some(),
        config.dof_correction,
        "BHJ shock-level variance",
    )?;

    let iv_scores: Vec<f64> = (0..k_active)
        .map(|i| aggregate.s_k[i] * g_tilde[i] * residuals_shock[i])
        .collect();
    let (iv_meat, _) = cluster_score_meat(
        &iv_scores,
        &aggregate.active_indices,
        data.shock_clusters.as_deref(),
    );
    let se_bhj = (phi_bhj * iv_meat).max(0.0).sqrt() / den_gx.abs();

    let t_stat = if se_bhj > 0.0 {
        (beta_bhj - config.beta0) / se_bhj
    } else if beta_bhj == config.beta0 {
        0.0
    } else {
        (beta_bhj - config.beta0).signum() * f64::INFINITY
    };
    let p_value = normal_two_sided_p(t_stat);
    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;
    let ci = ConfidenceSet::Bounded {
        lower: beta_bhj - z_crit * se_bhj,
        upper: beta_bhj + z_crit * se_bhj,
    };

    // First-stage and Kleibergen-Paap rk Wald F.
    let first_stage_coef = den_gx / gg;
    let fs_scores: Vec<f64> = (0..k_active)
        .map(|i| {
            let v_k = x_tilde[i] - first_stage_coef * g_tilde[i];
            aggregate.s_k[i] * g_tilde[i] * v_k
        })
        .collect();
    let (fs_meat, _) = cluster_score_meat(
        &fs_scores,
        &aggregate.active_indices,
        data.shock_clusters.as_deref(),
    );
    let first_stage_se = (phi_bhj * fs_meat).max(0.0).sqrt() / gg;
    let first_stage_f_kp = if first_stage_se > 0.0 {
        let ratio = first_stage_coef / first_stage_se;
        ratio * ratio
    } else if first_stage_coef != 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    // Reduced-form slope and SE.
    let reduced_form_coef = num_gy / gg;
    let rf_scores: Vec<f64> = (0..k_active)
        .map(|i| {
            let v_k = y_tilde[i] - reduced_form_coef * g_tilde[i];
            aggregate.s_k[i] * g_tilde[i] * v_k
        })
        .collect();
    let (rf_meat, _) = cluster_score_meat(
        &rf_scores,
        &aggregate.active_indices,
        data.shock_clusters.as_deref(),
    );
    let reduced_form_se = (phi_bhj * rf_meat).max(0.0).sqrt() / gg;

    // Shock summary statistics (BHJ Table 1).
    let (weighted_mean, weighted_var) = weighted_mean_var(&g_active, &aggregate.s_k_normalized)?;
    let resid_var = weighted_dot_kahan(&aggregate.s_k_normalized, &g_tilde, &g_tilde)?;
    let q75 = weighted_quantile(&g_active, &aggregate.s_k_normalized, 0.75)?;
    let q25 = weighted_quantile(&g_active, &aggregate.s_k_normalized, 0.25)?;
    let mut g_min = f64::INFINITY;
    let mut g_max = f64::NEG_INFINITY;
    for &gk in &g_active {
        if gk < g_min {
            g_min = gk;
        }
        if gk > g_max {
            g_max = gk;
        }
    }

    let between_cluster_r2 = match data.shock_clusters.as_deref() {
        Some(sc) => {
            if weighted_var > 0.0 {
                let mut clusters: BTreeMap<usize, [(f64, f64); 2]> = BTreeMap::new();
                for (pos, &orig_k) in aggregate.active_indices.iter().enumerate() {
                    let cid = sc[orig_k];
                    let sw = aggregate.s_k_normalized[pos];
                    let entry = clusters.entry(cid).or_insert([(0.0, 0.0), (0.0, 0.0)]);
                    let (ns, e) = two_sum(entry[0].0, sw * g_active[pos]);
                    entry[0].0 = ns;
                    entry[0].1 += e;
                    let (ws, we) = two_sum(entry[1].0, sw);
                    entry[1].0 = ws;
                    entry[1].1 += we;
                }
                let mut bv_s = 0.0_f64;
                let mut bv_c = 0.0_f64;
                for acc in clusters.values() {
                    let sw_c = acc[1].0 + acc[1].1;
                    if sw_c > 0.0 {
                        let g_c = (acc[0].0 + acc[0].1) / sw_c;
                        let diff = g_c - weighted_mean;
                        let (ns, e) = two_sum(bv_s, sw_c * diff * diff);
                        bv_s = ns;
                        bv_c += e;
                    }
                }
                let between_var = bv_s + bv_c;
                Some((between_var / weighted_var).clamp(0.0, 1.0))
            } else {
                Some(0.0)
            }
        }
        None => None,
    };

    let shock_summary = ShockSummaryStats {
        weighted_mean,
        weighted_sd: weighted_var.max(0.0).sqrt(),
        residualized_sd: resid_var.max(0.0).sqrt(),
        weighted_iqr: q75 - q25,
        min: g_min,
        max: g_max,
        between_cluster_r2,
    };

    // Proposition 1 parity diff against location-level 2SLS from the identical FWL projection.
    let loc_by = weighted_dot_kahan(&fwl.weights_norm, &fwl.b_perp, &fwl.y_perp)?;
    let loc_bx = weighted_dot_kahan(&fwl.weights_norm, &fwl.b_perp, &fwl.x_perp)?;
    let parity_diff_vs_ssiv = if loc_bx != 0.0 && loc_bx.is_finite() {
        (beta_bhj - (loc_by / loc_bx)).abs()
    } else {
        f64::NAN
    };

    Ok(BhjResult {
        beta_bhj,
        se_bhj,
        t_stat,
        p_value,
        ci,
        first_stage_coef,
        first_stage_se,
        first_stage_f_kp,
        reduced_form_coef,
        reduced_form_se,
        shock_control_rank,
        residualized_shocks: g_tilde,
        residuals_shock,
        effective_sample_size: eff_n,
        shock_summary,
        aggregate,
        parity_diff_vs_ssiv,
    })
}

/// Joint Wald / F omnibus balance test statistics.
struct JointWaldStats {
    wald_chi2: f64,
    df: usize,
    p_chi2: f64,
    f_stat: Option<f64>,
    p_f: Option<f64>,
}

/// Shared joint Wald test of regressing `g_tilde` on residualized shock-level covariates `r_cols`
/// with weights `s_k` and exposure-robust/clustered sandwich covariance.
#[allow(clippy::too_many_arguments)]
fn joint_balance_wald_test(
    r_cols: &[Vec<f64>],
    g_tilde: &[f64],
    s_k: &[f64],
    active_indices: &[usize],
    shock_clusters: Option<&[usize]>,
    shock_control_rank: usize,
    dof_correction: DofCorrection,
) -> Result<JointWaldStats> {
    let k_act = g_tilde.len();
    let m_total = r_cols.len();
    if m_total == 0 {
        return Err(BartikError::EmptyData("balance test covariates"));
    }

    let sqrt_s: Vec<f64> = s_k.iter().map(|&sk| sk.sqrt()).collect();

    // Weighted design matrix tilde_R = Omega_s^{1/2} R_tilde in flat row-major layout (k_act x m_total).
    let mut tilde_r_data = vec![0.0_f64; k_act * m_total];
    for (j, col) in r_cols.iter().enumerate() {
        for i in 0..k_act {
            tilde_r_data[i * m_total + j] = col[i] * sqrt_s[i];
        }
    }
    let tilde_r = Matrix::new(k_act, m_total, tilde_r_data)?;
    let qr = qr_pivoted(&tilde_r)?;
    let rank = qr.rank;
    if rank == 0 {
        return Err(BartikError::RankDeficient {
            context: "joint balance test covariate matrix",
            expected_rank: 1,
            actual_rank: 0,
        });
    }

    // Select linearly independent columns determined by column-pivoted QR in flat row-major buffers.
    let indep_indices = &qr.perm[..rank];
    let mut r_ind_flat = vec![0.0_f64; k_act * rank];
    let mut tilde_ind_flat = vec![0.0_f64; k_act * rank];
    for (j, &idx) in indep_indices.iter().enumerate() {
        let src = &r_cols[idx];
        for i in 0..k_act {
            let v = src[i];
            r_ind_flat[i * rank + j] = v;
            tilde_ind_flat[i * rank + j] = v * sqrt_s[i];
        }
    }
    let tilde_r_ind = Matrix::new(k_act, rank, tilde_ind_flat)?;
    let tilde_g: Vec<f64> = g_tilde
        .iter()
        .zip(sqrt_s.iter())
        .map(|(&g, &sw)| g * sw)
        .collect();

    // Bread: B = tilde_R_ind^T tilde_R_ind (rank x rank) and rhs = tilde_R_ind^T tilde_g.
    let tilde_r_t = tilde_r_ind.transpose()?;
    let bread = tilde_r_t.matmul(&tilde_r_ind)?;
    let rhs = tilde_r_ind.transpose_matvec(&tilde_g)?;
    let eta_hat = match cholesky_solve(&bread, &rhs) {
        Ok(v) => v,
        Err(_) => pseudoinverse_solve(&bread, &rhs)?,
    };

    // Residuals e_k = g_tilde_k - r_ind_k^T eta_hat.
    let mut resid = vec![0.0; k_act];
    for i in 0..k_act {
        let row = &r_ind_flat[i * rank..(i + 1) * rank];
        let mut pred = 0.0;
        for j in 0..rank {
            pred += row[j] * eta_hat[j];
        }
        resid[i] = g_tilde[i] - pred;
    }

    // Cluster-aggregated score vectors u_c = sum_{k in c} s_k r_ind_k e_k.
    let mut cluster_scores: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (pos, &orig_k) in active_indices.iter().enumerate() {
        let cid = match shock_clusters {
            Some(sc) => sc[orig_k],
            None => pos,
        };
        let entry = cluster_scores.entry(cid).or_insert_with(|| vec![0.0; rank]);
        let sw_e = s_k[pos] * resid[pos];
        let row = &r_ind_flat[pos * rank..(pos + 1) * rank];
        axpy_add_4x(entry, row, sw_e);
    }
    let n_clusters = cluster_scores.len();

    let phi_joint = match dof_correction {
        DofCorrection::Hc0 => 1.0,
        DofCorrection::Hc1 => {
            let df = (k_act as isize) - (shock_control_rank as isize) - (rank as isize);
            if df < 1 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context: "joint_balance_wald_test (HC1)",
                    available: df,
                    required: 1,
                });
            }
            (k_act as f64) / (df as f64)
        }
        DofCorrection::ClusterSimple => {
            if n_clusters >= 2 {
                (n_clusters as f64) / ((n_clusters - 1) as f64)
            } else {
                return Err(BartikError::InvalidParameter {
                    name: "shock_clusters",
                    reason: format!(
                        "ClusterSimple joint balance test requires >= 2 clusters, got {n_clusters}"
                    ),
                });
            }
        }
        DofCorrection::ClusterCr1 => {
            let df = (k_act as isize) - (shock_control_rank as isize) - (rank as isize);
            if df < 1 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context: "joint_balance_wald_test (ClusterCr1)",
                    available: df,
                    required: 1,
                });
            }
            if shock_clusters.is_some() {
                if n_clusters < 2 {
                    return Err(BartikError::InvalidParameter {
                        name: "shock_clusters",
                        reason: format!(
                            "ClusterCr1 joint balance test requires >= 2 clusters, got {n_clusters}"
                        ),
                    });
                }
                ((n_clusters as f64) / ((n_clusters - 1) as f64))
                    * (((k_act - 1) as f64) / (df as f64))
            } else {
                (k_act as f64) / (df as f64)
            }
        }
    };

    // Meat matrix M = sum_c u_c u_c^T (rank x rank).
    let mut meat_data = vec![0.0; rank * rank];
    for u_c in cluster_scores.values() {
        for i in 0..rank {
            let dst_tail = &mut meat_data[i * rank + i..(i + 1) * rank];
            axpy_add_4x(dst_tail, &u_c[i..rank], u_c[i]);
        }
    }
    for i in 0..rank {
        for j in 0..i {
            meat_data[i * rank + j] = meat_data[j * rank + i];
        }
    }
    let meat = Matrix::new(rank, rank, meat_data)?;

    // Compute B^{-1} M B^{-1} factoring bread ONCE via Cholesky when SPD.
    let bread_chol = CholeskyFactor::factor(&bread).ok();
    let mut inv_bread_cols = Vec::with_capacity(rank);
    let mut ej = vec![0.0; rank];
    for j in 0..rank {
        ej[j] = 1.0;
        let col = match &bread_chol {
            Some(factor) => factor.solve(&ej)?,
            None => pseudoinverse_solve(&bread, &ej)?,
        };
        ej[j] = 0.0;
        inv_bread_cols.push(col);
    }
    let inv_bread = Matrix::from_columns(&inv_bread_cols)?;
    let tmp = inv_bread.matmul(&meat)?;
    let mut cov = tmp.matmul(&inv_bread)?;
    for i in 0..rank {
        let diag = cov.get(i, i)? * phi_joint;
        cov.set(i, i, diag)?;
        for j in (i + 1)..rank {
            let avg = 0.5 * (cov.get(i, j)? + cov.get(j, i)?) * phi_joint;
            cov.set(i, j, avg)?;
            cov.set(j, i, avg)?;
        }
    }

    let (cov_inv_eta, eff_df) = match cholesky_solve(&cov, &eta_hat) {
        Ok(v) => (v, rank),
        Err(_) => {
            let svd = svd_thin(&cov)?;
            if svd.rank == 0 {
                let eta_norm_sq = dot_kahan(&eta_hat, &eta_hat)?;
                if eta_norm_sq > 0.0 {
                    return Err(BartikError::SingularMatrix {
                        context: "joint_balance_wald_test zero covariance with nonzero slope",
                    });
                }
                (vec![0.0; rank], rank)
            } else {
                let ut_eta = svd.u.transpose_matvec(&eta_hat)?;
                let mut scaled = vec![0.0; svd.singular_values.len()];
                for j in 0..svd.rank {
                    scaled[j] = ut_eta[j] / svd.singular_values[j];
                }
                (svd.v.matvec(&scaled)?, svd.rank)
            }
        }
    };
    let wald_chi2 = dot_kahan(&eta_hat, &cov_inv_eta)?.max(0.0);
    let p_chi2 = chi2_sf(wald_chi2, eff_df as f64)?;

    let (joint_f_stat, joint_p_value_f) = if n_clusters > 1 {
        let f_stat = wald_chi2 / (eff_df as f64);
        let p_f = f_sf(f_stat, eff_df as f64, (n_clusters - 1) as f64)?;
        (Some(f_stat), Some(p_f))
    } else {
        (None, None)
    };

    Ok(JointWaldStats {
        wald_chi2,
        df: eff_df,
        p_chi2,
        f_stat: joint_f_stat,
        p_f: joint_p_value_f,
    })
}

/// Runs BHJ shock-level covariate balance tests (Table 2 Panel A) on a `K x M` matrix of
/// pre-determined shock-level observables.
pub fn shock_balance_test(
    data: &ShiftShareData,
    shock_covariates: &Matrix,
    covariate_names: &[String],
    config: &BhjConfig,
) -> Result<BhjBalanceResult> {
    data.validate()?;
    let k_total = data.num_shocks();
    let m_cols = shock_covariates.cols();
    if shock_covariates.rows() != k_total {
        return Err(BartikError::DimensionMismatch {
            context: "shock_balance_test covariate rows vs K",
            expected: k_total,
            actual: shock_covariates.rows(),
        });
    }
    if m_cols == 0 {
        return Err(BartikError::EmptyData("shock_covariates"));
    }
    if covariate_names.len() != m_cols {
        return Err(BartikError::DimensionMismatch {
            context: "shock_balance_test covariate_names vs M",
            expected: m_cols,
            actual: covariate_names.len(),
        });
    }
    for (idx, &v) in shock_covariates.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(BartikError::NonFiniteInput {
                context: "shock_covariates",
                row: idx / m_cols,
                col: idx % m_cols,
            });
        }
    }

    let fwl = compute_bhj_fwl(data, config)?;
    let aggregate = ssaggregate_from_fwl(data, &fwl)?;
    let k_active = aggregate.active_indices.len();
    let sqrt_s: Vec<f64> = aggregate.s_k.iter().map(|&sk| sk.sqrt()).collect();

    let (q_basis, r_q) = shock_control_qr(
        data,
        config.include_shock_intercept,
        &aggregate.active_indices,
        &aggregate.s_k,
    )?;

    let g_active: Vec<f64> = aggregate
        .active_indices
        .iter()
        .map(|&k| data.shocks[k])
        .collect();
    let g_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &g_active)?;
    let gg = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &g_tilde)?;
    if gg <= 0.0 || !gg.is_finite() {
        return Err(BartikError::ZeroDenominator {
            context: "shock_balance_test shock variance",
            value: gg,
        });
    }

    let eff_n = effective_sample_size_from_active(
        k_total,
        &aggregate.active_indices,
        &aggregate.s_k_normalized,
        data.shock_clusters.as_deref(),
    );
    let phi = bhj_dof_multiplier(
        k_active,
        r_q,
        eff_n.n_clusters,
        data.shock_clusters.is_some(),
        config.dof_correction,
        "shock_balance_test",
    )?;

    let mut rows = Vec::with_capacity(m_cols);
    let mut r_tilde_cols = Vec::with_capacity(m_cols);

    for (m, cov_name) in covariate_names.iter().enumerate().take(m_cols) {
        let mut raw_active = Vec::with_capacity(k_active);
        for &orig_k in &aggregate.active_indices {
            raw_active.push(shock_covariates.get(orig_k, m)?);
        }
        let r_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &raw_active)?;
        let gr = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &r_tilde)?;
        let coef = gr / gg;

        let scores: Vec<f64> = (0..k_active)
            .map(|i| {
                let nu = r_tilde[i] - coef * g_tilde[i];
                aggregate.s_k[i] * g_tilde[i] * nu
            })
            .collect();
        let (meat, _) = cluster_score_meat(
            &scores,
            &aggregate.active_indices,
            data.shock_clusters.as_deref(),
        );
        let se = (phi * meat).max(0.0).sqrt() / gg;
        let t_stat = if se > 0.0 {
            coef / se
        } else if coef != 0.0 {
            coef.signum() * f64::INFINITY
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(t_stat);
        rows.push(BalanceTestRow {
            name: cov_name.clone(),
            coef,
            se,
            t_stat,
            p_value,
        });
        r_tilde_cols.push(r_tilde);
    }

    let joint = joint_balance_wald_test(
        &r_tilde_cols,
        &g_tilde,
        &aggregate.s_k,
        &aggregate.active_indices,
        data.shock_clusters.as_deref(),
        r_q,
        config.dof_correction,
    )?;

    Ok(BhjBalanceResult {
        rows,
        joint_wald_chi2: joint.wald_chi2,
        joint_df: joint.df,
        joint_p_value_chi2: joint.p_chi2,
        joint_f_stat: joint.f_stat,
        joint_p_value_f: joint.p_f,
    })
}

/// Runs BHJ exposure-aggregated regional covariate balance tests (Table 2 Panel B) on an `L x M`
/// matrix of pre-determined regional covariates or pre-period outcomes.
pub fn regional_balance_test(
    data: &ShiftShareData,
    regional_covariates: &Matrix,
    covariate_names: &[String],
    mode: BalanceMode,
    config: &BhjConfig,
) -> Result<BhjBalanceResult> {
    data.validate()?;
    let n_loc = data.num_locations();
    let m_cols = regional_covariates.cols();
    if regional_covariates.rows() != n_loc {
        return Err(BartikError::DimensionMismatch {
            context: "regional_balance_test covariate rows vs L",
            expected: n_loc,
            actual: regional_covariates.rows(),
        });
    }
    if m_cols == 0 {
        return Err(BartikError::EmptyData("regional_covariates"));
    }
    if covariate_names.len() != m_cols {
        return Err(BartikError::DimensionMismatch {
            context: "regional_balance_test covariate_names vs M",
            expected: m_cols,
            actual: covariate_names.len(),
        });
    }
    for (idx, &v) in regional_covariates.as_slice().iter().enumerate() {
        if !v.is_finite() {
            return Err(BartikError::NonFiniteInput {
                context: "regional_covariates",
                row: idx / m_cols,
                col: idx % m_cols,
            });
        }
    }

    let fwl = compute_bhj_fwl(data, config)?;
    let aggregate = ssaggregate_from_fwl(data, &fwl)?;
    let k_active = aggregate.active_indices.len();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|&w| w.sqrt()).collect();
    let sqrt_s: Vec<f64> = aggregate.s_k.iter().map(|&sk| sk.sqrt()).collect();

    let (q_basis, r_q) = shock_control_qr(
        data,
        config.include_shock_intercept,
        &aggregate.active_indices,
        &aggregate.s_k,
    )?;

    let g_active: Vec<f64> = aggregate
        .active_indices
        .iter()
        .map(|&k| data.shocks[k])
        .collect();
    let g_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &g_active)?;
    let b_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &aggregate.b_bar)?;

    let gg = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &g_tilde)?;
    let gb = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &b_tilde)?;

    if gg <= 0.0 || !gg.is_finite() {
        return Err(BartikError::ZeroDenominator {
            context: "regional_balance_test shock variance",
            value: gg,
        });
    }
    if mode == BalanceMode::RegionalReducedForm && (gb == 0.0 || !gb.is_finite()) {
        return Err(BartikError::ZeroDenominator {
            context: "regional_balance_test reduced-form denominator",
            value: gb,
        });
    }

    let eff_n = effective_sample_size_from_active(
        data.num_shocks(),
        &aggregate.active_indices,
        &aggregate.s_k_normalized,
        data.shock_clusters.as_deref(),
    );
    let phi = bhj_dof_multiplier(
        k_active,
        r_q,
        eff_n.n_clusters,
        data.shock_clusters.is_some(),
        config.dof_correction,
        "regional_balance_test",
    )?;

    let mut rows = Vec::with_capacity(m_cols);
    let mut z_tilde_cols = Vec::with_capacity(m_cols);

    for (m, cov_name) in covariate_names.iter().enumerate().take(m_cols) {
        let z_raw = regional_covariates.col(m)?;
        let z_perp = residualize_location_vec(&fwl.q_controls, &sqrt_e, &z_raw)?;
        let z_bar = aggregate_vec_to_shocks(
            &data.shares,
            &fwl.weights_norm,
            &z_perp,
            &aggregate.active_indices,
            &aggregate.s_k,
        )?;
        let z_tilde = residualize_shock_vec(&q_basis, &sqrt_s, &z_bar)?;
        let gz = weighted_dot_kahan(&aggregate.s_k, &g_tilde, &z_tilde)?;

        let (coef, denom_abs, resid_vec): (f64, f64, Vec<f64>) = match mode {
            BalanceMode::ShockLevelOls => {
                let c = gz / gg;
                let r = (0..k_active).map(|i| z_tilde[i] - c * g_tilde[i]).collect();
                (c, gg, r)
            }
            BalanceMode::RegionalReducedForm => {
                let c = gz / gb;
                let r = (0..k_active).map(|i| z_tilde[i] - c * b_tilde[i]).collect();
                (c, gb.abs(), r)
            }
        };

        let scores: Vec<f64> = (0..k_active)
            .map(|i| aggregate.s_k[i] * g_tilde[i] * resid_vec[i])
            .collect();
        let (meat, _) = cluster_score_meat(
            &scores,
            &aggregate.active_indices,
            data.shock_clusters.as_deref(),
        );
        let se = (phi * meat).max(0.0).sqrt() / denom_abs;
        let t_stat = if se > 0.0 {
            coef / se
        } else if coef != 0.0 {
            coef.signum() * f64::INFINITY
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(t_stat);
        rows.push(BalanceTestRow {
            name: cov_name.clone(),
            coef,
            se,
            t_stat,
            p_value,
        });
        z_tilde_cols.push(z_tilde);
    }

    let joint = joint_balance_wald_test(
        &z_tilde_cols,
        &g_tilde,
        &aggregate.s_k,
        &aggregate.active_indices,
        data.shock_clusters.as_deref(),
        r_q,
        config.dof_correction,
    )?;

    Ok(BhjBalanceResult {
        rows,
        joint_wald_chi2: joint.wald_chi2,
        joint_df: joint.df,
        joint_p_value_chi2: joint.p_chi2,
        joint_f_stat: joint.f_stat,
        joint_p_value_f: joint.p_f,
    })
}
