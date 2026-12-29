//! Core shift-share (Bartik) 2SLS estimation, weighted Frisch-Waugh-Lovell (FWL) projection,
//! and conventional regional standard error baselines.

use std::collections::BTreeMap;

use crate::error::{BartikError, Result};
use crate::linalg::{
    compensated_sum, dot_kahan, orthogonalize_against_q, qr_pivoted, two_sum, weighted_dot_kahan,
    Matrix,
};
use crate::types::{DofCorrection, ShiftShareData};

/// Configuration for baseline location-level shift-share 2SLS estimation.
#[derive(Debug, Clone, Copy)]
pub struct SsivConfig {
    /// Significance level `alpha` for conventional Wald confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Null hypothesis value `beta0` for conventional hypothesis tests (default `0.0`).
    pub beta0: f64,
    /// Small-sample degrees-of-freedom scaling for EHW / homoskedastic baselines (default `Hc1`).
    pub dof_correction: DofCorrection,
    /// Whether to run reduced-form OLS (`Y` on `B = S g`) instead of 2SLS (`Y` on `X` instrumented by `B`).
    pub reduced_form: bool,
}

impl Default for SsivConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            beta0: 0.0,
            dof_correction: DofCorrection::Hc1,
            reduced_form: false,
        }
    }
}

/// Precomputed weighted Frisch-Waugh-Lovell (FWL) projection onto `col(W)^perp`.
#[derive(Debug, Clone)]
pub struct FwlProjection {
    /// Normalized location observation weights `e_l` summing to `1.0` (length `L`).
    pub weights_norm: Vec<f64>,
    /// Constructed Bartik / shift-share instrument `B = S * g` (length `L`).
    pub bartik: Vec<f64>,
    /// Residualized outcome `Y^perp = M_W Y` (length `L`).
    pub y_perp: Vec<f64>,
    /// Residualized endogenous regressor `X^perp = M_W X` (length `L`).
    pub x_perp: Vec<f64>,
    /// Residualized shift-share instrument `B^perp = M_W B` (length `L`).
    pub b_perp: Vec<f64>,
    /// Effective numerical rank `r_W` of the weighted control matrix `Omega^{1/2} W`.
    pub control_rank: usize,
    /// Orthonormal basis `Q_W` of `col(Omega^{1/2} W)` (`L x r_W`), for projecting shares or covariates.
    pub q_controls: Matrix,
    /// Sum of exposure shares per location `S_l = sum_k s_{lk}` (length `L`).
    pub share_sums: Vec<f64>,
    /// Relative residual `||M_W S_sum||_Omega / ||S_sum||_Omega` diagnosing incomplete shares.
    pub share_sum_residual_ratio: f64,
}

/// Complete location-level shift-share 2SLS / OLS / Reduced-Form estimation output.
#[derive(Debug, Clone)]
pub struct SsivResult {
    /// Number of locations `L`.
    pub n_locations: usize,
    /// Number of shocks / industries `K`.
    pub n_shocks: usize,
    /// Effective control rank `r_W`.
    pub control_rank: usize,
    /// Shift-share 2SLS point estimate `beta_hat = (B^perp' Omega Y^perp) / (B^perp' Omega X^perp)`.
    pub beta_ssiv: f64,
    /// Location-level OLS benchmark `(X^perp' Omega Y^perp) / (X^perp' Omega X^perp)`.
    pub beta_ols: f64,
    /// Reduced-form slope `(B^perp' Omega Y^perp) / (B^perp' Omega B^perp)`.
    pub beta_rf: f64,
    /// First-stage slope `(B^perp' Omega X^perp) / (B^perp' Omega B^perp)`.
    pub first_stage_pi: f64,
    /// First-stage denominator scalar `D = B^perp' Omega X^perp`.
    pub denominator: f64,
    /// Homoskedastic location-level 2SLS standard error.
    pub se_homoskedastic: f64,
    /// Heteroskedasticity-robust (EHW) location-level 2SLS standard error.
    pub se_ehw: f64,
    /// Regional cluster-robust (CR1) 2SLS standard error, if `region_clusters` is provided.
    pub se_regional_cluster: Option<f64>,
    /// Homoskedastic location-level first-stage `F`-statistic.
    pub first_stage_f_hom: f64,
    /// EHW-robust location-level first-stage `F`-statistic.
    pub first_stage_f_ehw: f64,
    /// Regional cluster-robust first-stage `F`-statistic, if `region_clusters` is provided.
    pub first_stage_f_cluster: Option<f64>,
    /// Location-level structural residuals `u_hat = Y^perp - beta_ssiv * X^perp` (length `L`).
    pub residuals: Vec<f64>,
}

/// Normalizes observation weights to sum to `1.0`.
pub(crate) fn normalized_weights(data: &ShiftShareData) -> Result<Vec<f64>> {
    let n_loc = data.num_locations();
    match &data.weights {
        Some(w) => {
            let sum = compensated_sum(w);
            if !sum.is_finite() || sum <= 0.0 {
                return Err(BartikError::ZeroDenominator {
                    context: "normalized_weights sum",
                    value: sum,
                });
            }
            let inv = 1.0 / sum;
            Ok(w.iter().map(|&wi| wi * inv).collect())
        }
        None => Ok(vec![1.0 / (n_loc as f64); n_loc]),
    }
}

/// Projects an unweighted location vector `v` onto `col(W)^perp` via `Q_W` and normalized weights `e`.
pub(crate) fn residualize_location_vec(
    q_controls: &Matrix,
    sqrt_e: &[f64],
    v: &[f64],
) -> Result<Vec<f64>> {
    let tilde_v: Vec<f64> = v
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&vi, &se)| vi * se)
        .collect();
    let tilde_perp = orthogonalize_against_q(q_controls, &tilde_v)?;
    if q_controls.cols() > 0 {
        let raw_norm_sq = dot_kahan(&tilde_v, &tilde_v)?;
        let perp_norm_sq = dot_kahan(&tilde_perp, &tilde_perp)?;
        if perp_norm_sq <= 1e-26 * raw_norm_sq {
            return Ok(vec![0.0; v.len()]);
        }
    }
    Ok(tilde_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&tp, &se)| tp / se)
        .collect())
}

/// Computes the weighted FWL projection `M_W` on `(Y, X, B = S g)` using column-pivoted Householder QR.
///
/// If `extra_controls` is `Some`, its columns are horizontally appended to `data.controls` before QR.
pub fn compute_fwl_projection(
    data: &ShiftShareData,
    extra_controls: Option<&Matrix>,
) -> Result<FwlProjection> {
    data.validate()?;
    let n_loc = data.num_locations();

    if let Some(extra) = extra_controls {
        if extra.rows() != n_loc {
            return Err(BartikError::DimensionMismatch {
                context: "extra_controls row count vs L",
                expected: n_loc,
                actual: extra.rows(),
            });
        }
        for (idx, &val) in extra.as_slice().iter().enumerate() {
            if !val.is_finite() {
                let cols = extra.cols();
                return Err(BartikError::NonFiniteInput {
                    context: "extra_controls",
                    row: idx.checked_div(cols).unwrap_or(0),
                    col: idx.checked_rem(cols).unwrap_or(0),
                });
            }
        }
    }

    let weights_norm = normalized_weights(data)?;
    let sqrt_e: Vec<f64> = weights_norm.iter().map(|&e| e.sqrt()).collect();

    // Assemble combined control matrix W_full.
    let mut w_opt: Option<Matrix> = None;
    if data.add_intercept {
        w_opt = Some(Matrix::new(n_loc, 1, vec![1.0; n_loc])?);
    }
    if let Some(ref ctrl) = data.controls {
        if ctrl.cols() > 0 {
            w_opt = match w_opt {
                Some(prev) => Some(prev.hstack(ctrl)?),
                None => Some(ctrl.clone()),
            };
        }
    }
    if let Some(extra) = extra_controls {
        if extra.cols() > 0 {
            w_opt = match w_opt {
                Some(prev) => Some(prev.hstack(extra)?),
                None => Some(extra.clone()),
            };
        }
    }

    let (q_controls, control_rank) = match w_opt {
        Some(w_mat) if w_mat.cols() > 0 => {
            let p = w_mat.cols();
            let mut tilde_w_data = vec![0.0; n_loc * p];
            let raw = w_mat.as_slice();
            for r in 0..n_loc {
                let se = sqrt_e[r];
                for c in 0..p {
                    tilde_w_data[r * p + c] = raw[r * p + c] * se;
                }
            }
            let tilde_w = Matrix::new(n_loc, p, tilde_w_data)?;
            let qr = qr_pivoted(&tilde_w)?;
            (qr.q, qr.rank)
        }
        _ => (Matrix::zeros(n_loc, 0)?, 0),
    };

    // Constructed Bartik instrument B = S * g.
    let bartik = data.shares.matvec(&data.shocks)?;

    // Residualize Y, X, B in Omega-inner-product space.
    let y_perp = residualize_location_vec(&q_controls, &sqrt_e, &data.y)?;
    let x_perp = residualize_location_vec(&q_controls, &sqrt_e, &data.x)?;
    let b_perp = residualize_location_vec(&q_controls, &sqrt_e, &bartik)?;

    // Row share sums S_l = sum_k s_{lk} and completeness diagnostic.
    let mut share_sums = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let row = data.shares.row(l)?;
        share_sums.push(compensated_sum(row));
    }
    let tilde_s_sum: Vec<f64> = share_sums
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&sl, &se)| sl * se)
        .collect();
    let s_sum_norm = dot_kahan(&tilde_s_sum, &tilde_s_sum)?.sqrt();
    let share_sum_residual_ratio = if s_sum_norm > 0.0 {
        let tilde_s_perp = orthogonalize_against_q(&q_controls, &tilde_s_sum)?;
        let resid_norm = dot_kahan(&tilde_s_perp, &tilde_s_perp)?.sqrt();
        resid_norm / s_sum_norm
    } else {
        0.0
    };

    Ok(FwlProjection {
        weights_norm,
        bartik,
        y_perp,
        x_perp,
        b_perp,
        control_rank,
        q_controls,
        share_sums,
        share_sum_residual_ratio,
    })
}

/// Computes the conventional location-level scalar DOF multiplier for homoskedastic/EHW SEs.
pub(crate) fn location_scalar_dof(
    n_loc: usize,
    control_rank: usize,
    dof_mode: DofCorrection,
    context: &'static str,
) -> Result<f64> {
    match dof_mode {
        DofCorrection::Hc0 => Ok(1.0),
        DofCorrection::Hc1 | DofCorrection::ClusterCr1 => {
            let df = (n_loc as isize) - (control_rank as isize) - 1;
            if df < 1 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context,
                    available: df,
                    required: 1,
                });
            }
            Ok((n_loc as f64) / (df as f64))
        }
        DofCorrection::ClusterSimple => {
            if n_loc < 2 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context,
                    available: (n_loc as isize) - 1,
                    required: 1,
                });
            }
            Ok((n_loc as f64) / ((n_loc - 1) as f64))
        }
    }
}

/// Computes homoskedastic, EHW, and optional CR1 regional-cluster SEs for a scalar IV/OLS score
/// `score_l = e_l * instr_l * resid_l` with denominator `denom`.
pub(crate) fn conventional_location_ses(
    weights_norm: &[f64],
    instr_perp: &[f64],
    residuals: &[f64],
    denom: f64,
    control_rank: usize,
    dof_mode: DofCorrection,
    region_clusters: Option<&[usize]>,
) -> Result<(f64, f64, Option<f64>)> {
    let n_loc = weights_norm.len();
    let phi = location_scalar_dof(n_loc, control_rank, dof_mode, "conventional_location_ses")?;
    let denom_sq = denom * denom;

    // Homoskedastic WLS ([aw=w]) and EHW meat in a single zero-allocation streaming TwoSum pass.
    // Under WLS / analytic weights, Var(sqrt(e_l) * u_l) = sigma^2, so:
    //   V_hom = (phi / L) * (sum_l e_l u_l^2) * (sum_l e_l z_l^2) / D^2.
    let e_u2 = weighted_dot_kahan(weights_norm, residuals, residuals)?;
    let mut e_z2_sum = 0.0_f64;
    let mut e_z2_comp = 0.0_f64;
    let mut meat_sum = 0.0_f64;
    let mut meat_comp = 0.0_f64;
    for l in 0..n_loc {
        let el = weights_norm[l];
        let zl = instr_perp[l];
        let (ns1, e1) = two_sum(e_z2_sum, el * zl * zl);
        e_z2_sum = ns1;
        e_z2_comp += e1;
        let sc = el * zl * residuals[l];
        let (ns2, e2) = two_sum(meat_sum, sc * sc);
        meat_sum = ns2;
        meat_comp += e2;
    }
    let e_z2 = e_z2_sum + e_z2_comp;
    let meat_ehw = meat_sum + meat_comp;

    let se_hom = ((phi / (n_loc as f64)) * e_u2 * e_z2 / denom_sq)
        .max(0.0)
        .sqrt();
    let se_ehw = (phi * meat_ehw / denom_sq).max(0.0).sqrt();

    let se_cluster = match region_clusters {
        Some(clusters) => {
            let mut groups: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
            for (l, &cid) in clusters.iter().enumerate() {
                let sc = weights_norm[l] * instr_perp[l] * residuals[l];
                let entry = groups.entry(cid).or_insert((0.0, 0.0));
                let (ns, err) = two_sum(entry.0, sc);
                entry.0 = ns;
                entry.1 += err;
            }
            let n_clusters = groups.len();
            if n_clusters < 2 {
                return Err(BartikError::InvalidClusterSpec {
                    context: "regional cluster SE",
                    reason: format!("need at least 2 regional clusters, found {n_clusters}"),
                });
            }
            let df_loc = (n_loc as isize) - (control_rank as isize) - 1;
            if df_loc < 1 {
                return Err(BartikError::InsufficientDegreesOfFreedom {
                    context: "regional cluster CR1",
                    available: df_loc,
                    required: 1,
                });
            }
            let phi_cr = ((n_clusters as f64) / ((n_clusters - 1) as f64))
                * (((n_loc - 1) as f64) / (df_loc as f64));
            let mut meat_cr_sum = 0.0_f64;
            let mut meat_cr_comp = 0.0_f64;
            for &(s, c) in groups.values() {
                let tot = s + c;
                let (ns, err) = two_sum(meat_cr_sum, tot * tot);
                meat_cr_sum = ns;
                meat_cr_comp += err;
            }
            let meat_cr = meat_cr_sum + meat_cr_comp;
            Some((phi_cr * meat_cr / denom_sq).max(0.0).sqrt())
        }
        None => None,
    };

    Ok((se_hom, se_ehw, se_cluster))
}

/// Estimates baseline location-level shift-share 2SLS, OLS, reduced-form, and conventional SEs.
pub fn estimate_ssiv(data: &ShiftShareData, config: &SsivConfig) -> Result<SsivResult> {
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

    let fwl = compute_fwl_projection(data, None)?;
    estimate_ssiv_from_fwl(data, &fwl, config)
}

/// Internal SSIV estimation reusing a precomputed [`FwlProjection`].
pub(crate) fn estimate_ssiv_from_fwl(
    data: &ShiftShareData,
    fwl: &FwlProjection,
    config: &SsivConfig,
) -> Result<SsivResult> {
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    let e = &fwl.weights_norm;
    let y_p = &fwl.y_perp;
    let b_p = &fwl.b_perp;
    let x_p = if config.reduced_form {
        &fwl.b_perp
    } else {
        &fwl.x_perp
    };

    let bb = weighted_dot_kahan(e, b_p, b_p)?;
    let xx = weighted_dot_kahan(e, x_p, x_p)?;
    let by = weighted_dot_kahan(e, b_p, y_p)?;
    let bx = weighted_dot_kahan(e, b_p, x_p)?;
    let xy = weighted_dot_kahan(e, x_p, y_p)?;

    let scale_bx = (bb * xx).sqrt();
    if bx == 0.0 || !bx.is_finite() || bx.abs() <= 1e-15 * scale_bx {
        return Err(BartikError::ZeroDenominator {
            context: "SSIV first-stage denominator (B^perp' Omega X^perp)",
            value: bx,
        });
    }

    let beta_ssiv = by / bx;
    let beta_ols = xy / xx;
    let beta_rf = by / bb;
    let first_stage_pi = bx / bb;

    let residuals: Vec<f64> = y_p
        .iter()
        .zip(x_p.iter())
        .map(|(&yl, &xl)| yl - beta_ssiv * xl)
        .collect();

    let (se_homoskedastic, se_ehw, se_regional_cluster) = conventional_location_ses(
        e,
        b_p,
        &residuals,
        bx,
        fwl.control_rank,
        config.dof_correction,
        data.region_clusters.as_deref(),
    )?;

    // First-stage residuals and F-statistics.
    let v_fs: Vec<f64> = x_p
        .iter()
        .zip(b_p.iter())
        .map(|(&xl, &bl)| xl - first_stage_pi * bl)
        .collect();
    let (se_fs_hom, se_fs_ehw, se_fs_cr) = conventional_location_ses(
        e,
        b_p,
        &v_fs,
        bb,
        fwl.control_rank,
        config.dof_correction,
        data.region_clusters.as_deref(),
    )?;

    let ratio_f = |coef: f64, se: f64| -> f64 {
        if se > 0.0 {
            let t = coef / se;
            t * t
        } else if coef != 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    };

    let first_stage_f_hom = ratio_f(first_stage_pi, se_fs_hom);
    let first_stage_f_ehw = ratio_f(first_stage_pi, se_fs_ehw);
    let first_stage_f_cluster = se_fs_cr.map(|se| ratio_f(first_stage_pi, se));

    Ok(SsivResult {
        n_locations: n_loc,
        n_shocks,
        control_rank: fwl.control_rank,
        beta_ssiv,
        beta_ols,
        beta_rf,
        first_stage_pi,
        denominator: bx,
        se_homoskedastic,
        se_ehw,
        se_regional_cluster,
        first_stage_f_hom,
        first_stage_f_ehw,
        first_stage_f_cluster,
        residuals,
    })
}
