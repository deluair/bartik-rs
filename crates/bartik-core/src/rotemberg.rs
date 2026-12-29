//! Goldsmith-Pinkham, Sorkin & Swift (2020, AER) exact Rotemberg weights `alpha_k`,
//! industry-specific just-identified IV estimates `beta_k`, and overidentification diagnostics.

use std::collections::BTreeMap;
use std::thread;

use crate::error::{BartikError, Result};
use crate::linalg::{
    chi2_sf, compensated_sum, dot_kahan, dot_kahan_unchecked, generalized_min_eigen_2x2,
    matrix_to_col_major, norm_sq_4x, normal_quantile, normal_two_sided_p,
    num_worker_threads_for_work, orthogonalize_col_major_against_q, qr_pivoted_col_major,
    qr_unpivoted_blocked_col_major, solve_quadratic_inequality, syrk_upper_col_major, two_sum,
    weighted_dot_kahan, weighted_mean_var, CholeskyFactor, Matrix, PARALLEL_WORK_THRESHOLD,
};
use crate::ssiv::{
    compute_fwl_projection, conventional_location_ses, residualize_location_vec, FwlProjection,
};
use crate::types::{ConfidenceSet, DofCorrection, ShiftShareData};

/// Configuration for Goldsmith-Pinkham, Sorkin & Swift (2020) Rotemberg diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct RotembergConfig {
    /// Significance level `alpha` for per-industry Anderson-Rubin confidence sets (default `0.05`).
    pub alpha: f64,
    /// Number of top-weight industries highlighted in summary diagnostics (default `5`).
    pub top_k: usize,
    /// Whether to compute full-share overidentification estimators (2SLS, LIML, Fuller, GMM2, Sargan, Hansen `J`).
    pub compute_overid: bool,
    /// Whether to compute per-industry Anderson-Rubin confidence sets.
    pub compute_industry_ar_ci: bool,
    /// First Fuller constant `a_1` (default `1.0`).
    pub fuller_a1: f64,
    /// Second Fuller constant `a_2` (default `4.0`).
    pub fuller_a2: f64,
}

impl Default for RotembergConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            top_k: 5,
            compute_overid: true,
            compute_industry_ar_ci: true,
            fuller_a1: 1.0,
            fuller_a2: 4.0,
        }
    }
}

/// Per-industry Rotemberg weight and just-identified IV diagnostics (GPSS 2020, Proposition 1 & Table 1).
#[derive(Debug, Clone)]
pub struct IndustryRotemberg {
    /// 0-based industry / shock index `k`.
    pub index: usize,
    /// Optional industry label from `ShiftShareData::industry_names`.
    pub name: Option<String>,
    /// Exact Rotemberg weight `alpha_k = g_k * (s_k^perp' Omega X^perp) / (B^perp' Omega X^perp)`.
    pub alpha_k: f64,
    /// Industry-specific just-identified IV estimator `beta_k = (s_k^perp' Omega Y^perp) / (s_k^perp' Omega X^perp)`.
    /// `None` if the industry first-stage covariance is numerically zero.
    pub beta_k: Option<f64>,
    /// National industry shock `g_k`.
    pub shock_g_k: f64,
    /// Weighted first-stage covariance `(s_k^perp' Omega X^perp)`.
    pub first_stage_cov: f64,
    /// Weighted reduced-form covariance `(s_k^perp' Omega Y^perp)`.
    pub reduced_form_cov: f64,
    /// Homoskedastic just-identified first-stage `F`-statistic `F_{k,hom}`.
    pub first_stage_f_hom: f64,
    /// Heteroskedasticity-robust (EHW HC1) just-identified first-stage `F`-statistic `F_{k,EHW}`.
    pub first_stage_f_ehw: f64,
    /// Weighted mean of raw industry share `s_k = sum_l e_l s_{lk}`.
    pub share_mean: f64,
    /// Weighted variance of raw industry share `Var_Omega(s_{.k})`.
    pub share_var: f64,
    /// Optional weak-IV-robust Anderson-Rubin `(1 - alpha)` confidence set for industry `k`.
    pub ar_ci: Option<ConfidenceSet>,
}

/// Time-aggregated industry Rotemberg summary for multi-period panels (`T > 1`).
#[derive(Debug, Clone)]
pub struct PanelIndustryRotemberg {
    /// Logical industry group identifier.
    pub industry_id: usize,
    /// Aggregated Rotemberg weight `alpha_k^agg = sum_t alpha_{kt}`.
    pub alpha_agg: f64,
    /// Aggregated IV estimate `beta_k^agg = (sum_t alpha_{kt} beta_{kt}) / alpha_k^agg`.
    pub beta_agg: Option<f64>,
    /// Number of period cells aggregated for this industry.
    pub n_periods: usize,
}

/// Multi-instrument overidentification estimators and specification tests using share matrix `S`
/// (GPSS 2020, Section IV & Table 3).
#[derive(Debug, Clone)]
pub struct OveridDiagnostics {
    /// Numerical rank `r_S` of residualized weighted shares `Omega^{1/2} S^perp`.
    pub share_rank: usize,
    /// Overidentification degrees of freedom `r_S - 1`.
    pub overid_df: usize,
    /// Full-share overidentified 2SLS estimator `beta_2SLS_shares`.
    pub beta_2sls_shares: f64,
    /// Limited Information Maximum Likelihood (LIML) estimator.
    pub beta_liml: Option<f64>,
    /// Minimum generalized eigenvalue `kappa_LIML >= 1`.
    pub kappa_liml: Option<f64>,
    /// Fuller(`a_1`) bias-corrected estimator (default `a_1 = 1.0`).
    pub beta_fuller_1: Option<f64>,
    /// Fuller(`a_2`) bias-corrected estimator (default `a_2 = 4.0`).
    pub beta_fuller_4: Option<f64>,
    /// Two-step optimal heteroskedasticity-robust GMM estimator on orthonormalized shares.
    pub beta_gmm2: Option<f64>,
    /// Homoskedastic Sargan overidentification test statistic (`~ chi2_{r_S - 1}`).
    pub sargan_stat: f64,
    /// Asymptotic `p`-value of Sargan test.
    pub sargan_p_value: f64,
    /// Heteroskedasticity-robust Hansen `J`-statistic (`~ chi2_{r_S - 1}`).
    pub hansen_j_stat: Option<f64>,
    /// Asymptotic `p`-value of Hansen `J` test.
    pub hansen_j_p_value: Option<f64>,
    /// Weighted standard deviation of finite `beta_k` across positive-weight industries.
    pub beta_k_weighted_sd: f64,
}

/// Result of regressing an individual industry share (or Bartik IV) on baseline regional covariates
/// (GPSS 2020, Table 2 share-exogeneity balance check).
#[derive(Debug, Clone)]
pub struct ShareBalanceRow {
    /// Label of the tested covariate.
    pub covariate_name: String,
    /// Regression slope on the covariate controlling for `W`.
    pub slope: f64,
    /// Heteroskedasticity-robust (EHW) standard error.
    pub se_ehw: f64,
    /// Regional cluster-robust SE if `region_clusters` is provided.
    pub se_cluster: Option<f64>,
    /// `t`-statistic using the primary SE (`se_cluster` if present, else `se_ehw`).
    pub t_stat: f64,
    /// Two-sided asymptotic `p`-value.
    pub p_value: f64,
}

/// Leave-one-out stability row showing `beta_SSIV` when industry `k` is excluded from `B = S g`.
#[derive(Debug, Clone)]
pub struct LeaveOneOutRow {
    /// Excluded industry index `k`.
    pub excluded_index: usize,
    /// Original Rotemberg weight `alpha_k`.
    pub alpha_k: f64,
    /// Re-estimated `beta_SSIV^{(-k)}` dropping industry `k`.
    pub beta_loo: f64,
    /// Difference `beta_loo - beta_ssiv`.
    pub delta_beta: f64,
}

/// Complete Goldsmith-Pinkham, Sorkin & Swift (2020) Rotemberg weight analysis output.
#[derive(Debug, Clone)]
pub struct RotembergResult {
    /// Aggregate Bartik / shift-share 2SLS estimate `beta_SSIV`.
    pub beta_bartik: f64,
    /// Exact sum of Rotemberg weights `sum_k alpha_k` (must equal `1.0` within `1e-10`).
    pub alpha_sum: f64,
    /// Reconstructed weighted sum `sum_k alpha_k * beta_k` across industries with defined `beta_k`.
    pub weighted_beta_sum: f64,
    /// Decomposition discrepancy `|weighted_beta_sum - beta_bartik|`.
    pub decomposition_error: f64,
    /// Sum of positive Rotemberg weights `sum_{alpha_k > 0} alpha_k`.
    pub positive_weight_sum: f64,
    /// Sum of negative Rotemberg weights `sum_{alpha_k < 0} alpha_k` (`<= 0`).
    pub negative_weight_sum: f64,
    /// Count of industries with strictly negative Rotemberg weights.
    pub negative_weight_count: usize,
    /// Count of industries with undefined `beta_k` (numerically zero first-stage covariance).
    pub undefined_beta_count: usize,
    /// `L_1` weight norm `sum_k |alpha_k| >= 1.0`.
    pub l1_weight_norm: f64,
    /// Herfindahl concentration index `sum_k alpha_k^2`.
    pub hhi_alpha: f64,
    /// Effective number of Rotemberg industries `1 / sum_k alpha_k^2`.
    pub effective_rotemberg_industries: f64,
    /// Weighted mean of `beta_k` across positive-weight industries (`GPSS Table 1 Panel E`).
    pub weighted_beta_positive: Option<f64>,
    /// Weighted mean of `beta_k` across negative-weight industries (`GPSS Table 1 Panel E`).
    pub weighted_beta_negative: Option<f64>,
    /// Indices of top-`m` industries sorted by descending `alpha_k`.
    pub top_industry_indices: Vec<usize>,
    /// Cumulative Rotemberg weight share of the top-`m` industries.
    pub top_k_weight_sum: f64,
    /// `5 x 5` Pearson correlation matrix across `(alpha_k, g_k, beta_k, F_{k,EHW}, sqrt(Var(s_k)))`
    /// (`GPSS Table 1 Panel B`).
    pub correlation_matrix: [[f64; 5]; 5],
    /// Aggregate Bartik weak-IV-robust Anderson-Rubin confidence set.
    pub bartik_ar_ci: ConfidenceSet,
    /// Full per-industry Rotemberg table of length `K`.
    pub industries: Vec<IndustryRotemberg>,
    /// Optional overidentification diagnostics using all `K` shares as instruments.
    pub overid: Option<OveridDiagnostics>,
}

/// Reusable per-thread scratch workspace eliminating inner-loop heap allocations across industries.
struct RotembergWorkspace {
    s_k_perp: Vec<f64>,
    a_y: Vec<f64>,
    a_x: Vec<f64>,
}

impl RotembergWorkspace {
    fn new(n_loc: usize, need_ar: bool) -> Self {
        if need_ar {
            Self {
                s_k_perp: vec![0.0; n_loc],
                a_y: vec![0.0; n_loc],
                a_x: vec![0.0; n_loc],
            }
        } else {
            Self {
                s_k_perp: Vec::new(),
                a_y: Vec::new(),
                a_x: Vec::new(),
            }
        }
    }
}

/// Computes the heteroskedasticity-robust Anderson-Rubin confidence set for a single
/// residualized instrument `z_perp` using the exact cancellation-free quadratic solver
/// and caller-supplied scratch buffers `a_y_buf` and `a_x_buf` (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn anderson_rubin_ci_with_ws(
    weights_norm: &[f64],
    z_perp: &[f64],
    y_perp: &[f64],
    x_perp: &[f64],
    phi_ehw: f64,
    z_crit: f64,
    a_y_buf: &mut [f64],
    a_x_buf: &mut [f64],
) -> ConfidenceSet {
    let n = weights_norm.len();
    let mut ny_s = 0.0_f64;
    let mut ny_c = 0.0_f64;
    let mut nx_s = 0.0_f64;
    let mut nx_c = 0.0_f64;
    let mut myy_s = 0.0_f64;
    let mut myy_c = 0.0_f64;
    let mut myx_s = 0.0_f64;
    let mut myx_c = 0.0_f64;
    let mut mxx_s = 0.0_f64;
    let mut mxx_c = 0.0_f64;

    for l in 0..n {
        let ez = weights_norm[l] * z_perp[l];
        let ay = ez * y_perp[l];
        let ax = ez * x_perp[l];
        a_y_buf[l] = ay;
        a_x_buf[l] = ax;

        let (s, e) = two_sum(ny_s, ay);
        ny_s = s;
        ny_c += e;
        let (s, e) = two_sum(nx_s, ax);
        nx_s = s;
        nx_c += e;
        let (s, e) = two_sum(myy_s, ay * ay);
        myy_s = s;
        myy_c += e;
        let (s, e) = two_sum(myx_s, ay * ax);
        myx_s = s;
        myx_c += e;
        let (s, e) = two_sum(mxx_s, ax * ax);
        mxx_s = s;
        mxx_c += e;
    }

    let n_y = ny_s + ny_c;
    let n_x = nx_s + nx_c;
    let m_yy = phi_ehw * (myy_s + myy_c);
    let m_yx = phi_ehw * (myx_s + myx_c);
    let m_xx = phi_ehw * (mxx_s + mxx_c);
    let z2 = z_crit * z_crit;

    let a = n_x * n_x - z2 * m_xx;
    let b = n_x * n_y - z2 * m_yx;
    let c = n_y * n_y - z2 * m_yy;

    // Cancellation-free, division-free discriminant:
    //   N_X^2 * M_hat = phi_ehw * sum_l (N_X * a_y[l] - N_Y * a_x[l])^2
    //   Delta = z^2 * [ N_X^2 * M_hat - z^2 * (M_XX * M_YY - M_YX^2) ].
    // Avoiding division by N_X prevents overflow/NaN when N_X is tiny nonzero.
    let cauchy_gap = if m_xx > 0.0 {
        let ratio = m_yx / m_xx;
        let mut g_s = 0.0_f64;
        let mut g_c = 0.0_f64;
        for l in 0..n {
            let d = a_y_buf[l] - ratio * a_x_buf[l];
            let (s, e) = two_sum(g_s, d * d);
            g_s = s;
            g_c += e;
        }
        (m_xx * phi_ehw * (g_s + g_c)).max(0.0)
    } else {
        0.0
    };

    let mut nx2_mhat_s = 0.0_f64;
    let mut nx2_mhat_c = 0.0_f64;
    for l in 0..n {
        let r = n_x * a_y_buf[l] - n_y * a_x_buf[l];
        let (s, e) = two_sum(nx2_mhat_s, r * r);
        nx2_mhat_s = s;
        nx2_mhat_c += e;
    }
    let nx2_mhat = phi_ehw * (nx2_mhat_s + nx2_mhat_c);
    let delta = z2 * (nx2_mhat - z2 * cauchy_gap);

    solve_quadratic_inequality(a, b, c, delta)
}

/// Computes flat column-major raw shares (`K * L`) and residualized weighted shares
/// `tilde_S^perp = Omega^{1/2} M_W S` (`K * L`) with zero intermediate `Vec<Vec<f64>>`.
fn compute_raw_and_tilde_shares_cm(
    data: &ShiftShareData,
    fwl: &FwlProjection,
    sqrt_e: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    let raw_cm = matrix_to_col_major(&data.shares);
    let mut tilde_cm = raw_cm.clone();
    let mut raw_tilde_norms_sq = Vec::with_capacity(n_shocks);
    for col in tilde_cm.chunks_exact_mut(n_loc) {
        let mut cc = col.chunks_exact_mut(4);
        let mut cs = sqrt_e.chunks_exact(4);
        for (dst, s) in cc.by_ref().zip(cs.by_ref()) {
            dst[0] *= s[0];
            dst[1] *= s[1];
            dst[2] *= s[2];
            dst[3] *= s[3];
        }
        for (dst, &s) in cc.into_remainder().iter_mut().zip(cs.remainder().iter()) {
            *dst *= s;
        }
        raw_tilde_norms_sq.push(norm_sq_4x(col));
    }
    if fwl.q_controls.cols() > 0 {
        let q_cm = matrix_to_col_major(&fwl.q_controls);
        orthogonalize_col_major_against_q(
            &q_cm,
            n_loc,
            fwl.q_controls.cols(),
            &mut tilde_cm,
            n_shocks,
        );
        // Zero out any share column numerically collinear with W (e.g. constant non-zero share)
        // so floating-point rounding noise cannot produce spurious finite beta_k / F_k.
        for (k, col) in tilde_cm.chunks_exact_mut(n_loc).enumerate() {
            let perp_norm_sq = norm_sq_4x(col);
            if perp_norm_sq <= 1e-26 * raw_tilde_norms_sq[k] {
                col.fill(0.0);
            }
        }
    }
    (raw_cm, tilde_cm)
}

/// Evaluates one industry's Rotemberg statistics using reusable workspace buffers (zero inner allocations).
/// Uses the exact identity `tilde_x - phi_k * tilde_s_k = sqrt_e * v_k` so `F_hom` and `F_ehw`
/// avoid division by `sqrt_e` and avoid allocating `inv_sqrt_e` / `s_k_perp` when `compute_ar == false`.
#[allow(clippy::too_many_arguments)]
fn compute_single_industry(
    k: usize,
    name: Option<String>,
    g_k: f64,
    raw_s_k: &[f64],
    tilde_s_k: &[f64],
    sqrt_e: &[f64],
    weights_norm: &[f64],
    w_sum: f64,
    tilde_y: &[f64],
    tilde_x: &[f64],
    y_perp: &[f64],
    x_perp: &[f64],
    norm_tilde_x: f64,
    denom_d: f64,
    df_ratio_inv: f64,
    phi_ehw: f64,
    z_crit: f64,
    compute_ar: bool,
    ws: &mut RotembergWorkspace,
) -> Result<IndustryRotemberg> {
    let n_loc = weights_norm.len();
    let fs_cov = dot_kahan_unchecked(tilde_s_k, tilde_x);
    let rf_cov = dot_kahan_unchecked(tilde_s_k, tilde_y);
    let alpha_k = g_k * fs_cov / denom_d;

    let s_k_norm_sq = dot_kahan_unchecked(tilde_s_k, tilde_s_k);
    let s_k_norm = s_k_norm_sq.sqrt();
    let tau_fs = f64::EPSILON.powf(0.75) * s_k_norm * norm_tilde_x;
    let beta_k = if fs_cov.abs() > tau_fs {
        Some(rf_cov / fs_cov)
    } else {
        None
    };

    let share_mean = dot_kahan_unchecked(raw_s_k, weights_norm) / w_sum;
    let (mut vs0, mut vs1, mut vs2, mut vs3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut vc0, mut vc1, mut vc2, mut vc3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let mut cs_raw = raw_s_k.chunks_exact(4);
    let mut cw_raw = weights_norm.chunks_exact(4);
    for (xv, wv) in cs_raw.by_ref().zip(cw_raw.by_ref()) {
        let d0 = xv[0] - share_mean;
        let d1 = xv[1] - share_mean;
        let d2 = xv[2] - share_mean;
        let d3 = xv[3] - share_mean;
        let (s, e) = two_sum(vs0, wv[0] * d0 * d0);
        vs0 = s;
        vc0 += e;
        let (s, e) = two_sum(vs1, wv[1] * d1 * d1);
        vs1 = s;
        vc1 += e;
        let (s, e) = two_sum(vs2, wv[2] * d2 * d2);
        vs2 = s;
        vc2 += e;
        let (s, e) = two_sum(vs3, wv[3] * d3 * d3);
        vs3 = s;
        vc3 += e;
    }
    let (v01, ev01) = two_sum(vs0, vs1);
    let (v23, ev23) = two_sum(vs2, vs3);
    let (mut v_num, eva) = two_sum(v01, v23);
    let mut v_c = (vc0 + vc1) + (vc2 + vc3) + (ev01 + ev23) + eva;
    for (&x, &w) in cs_raw.remainder().iter().zip(cw_raw.remainder().iter()) {
        let d = x - share_mean;
        let (s, e) = two_sum(v_num, w * d * d);
        v_num = s;
        v_c += e;
    }
    let share_var = ((v_num + v_c) / w_sum).max(0.0);

    let (first_stage_f_hom, first_stage_f_ehw) = if s_k_norm_sq > 0.0 && df_ratio_inv > 0.0 {
        let phi_k = fs_cov / s_k_norm_sq;
        let (mut ev0, mut ev1, mut ev2, mut ev3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut ec0, mut ec1, mut ec2, mut ec3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut sc0, mut sc1, mut sc2, mut sc3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let (mut cc0, mut cc1, mut cc2, mut cc3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

        let mut cx = tilde_x.chunks_exact(4);
        let mut cs = tilde_s_k.chunks_exact(4);
        for (xv, sv) in cx.by_ref().zip(cs.by_ref()) {
            let tv0 = xv[0] - phi_k * sv[0];
            let tv1 = xv[1] - phi_k * sv[1];
            let tv2 = xv[2] - phi_k * sv[2];
            let tv3 = xv[3] - phi_k * sv[3];

            let (s, e) = two_sum(ev0, tv0 * tv0);
            ev0 = s;
            ec0 += e;
            let (s, e) = two_sum(ev1, tv1 * tv1);
            ev1 = s;
            ec1 += e;
            let (s, e) = two_sum(ev2, tv2 * tv2);
            ev2 = s;
            ec2 += e;
            let (s, e) = two_sum(ev3, tv3 * tv3);
            ev3 = s;
            ec3 += e;

            let q0 = sv[0] * tv0;
            let q1 = sv[1] * tv1;
            let q2 = sv[2] * tv2;
            let q3 = sv[3] * tv3;
            let (s, e) = two_sum(sc0, q0 * q0);
            sc0 = s;
            cc0 += e;
            let (s, e) = two_sum(sc1, q1 * q1);
            sc1 = s;
            cc1 += e;
            let (s, e) = two_sum(sc2, q2 * q2);
            sc2 = s;
            cc2 += e;
            let (s, e) = two_sum(sc3, q3 * q3);
            sc3 = s;
            cc3 += e;
        }
        let (ev01, e_ev01) = two_sum(ev0, ev1);
        let (ev23, e_ev23) = two_sum(ev2, ev3);
        let (mut ev2_s, e_eva) = two_sum(ev01, ev23);
        let mut ev2_c = (ec0 + ec1) + (ec2 + ec3) + (e_ev01 + e_ev23) + e_eva;

        let (sc01, e_sc01) = two_sum(sc0, sc1);
        let (sc23, e_sc23) = two_sum(sc2, sc3);
        let (mut sc2_s, e_sca) = two_sum(sc01, sc23);
        let mut sc2_c = (cc0 + cc1) + (cc2 + cc3) + (e_sc01 + e_sc23) + e_sca;

        for (&xv, &sv) in cx.remainder().iter().zip(cs.remainder().iter()) {
            let tv = xv - phi_k * sv;
            let (s, e) = two_sum(ev2_s, tv * tv);
            ev2_s = s;
            ev2_c += e;
            let q = sv * tv;
            let (s, e) = two_sum(sc2_s, q * q);
            sc2_s = s;
            sc2_c += e;
        }

        // WLS ([aw=w]) homoskedastic first-stage F:
        //   F_{k,hom} = (L - r_W - 1) * (s_k^perp' Omega X^perp)^2 / ((v_k' Omega v_k) * (s_k^perp' Omega s_k^perp)).
        let df_loc_f = df_ratio_inv * (n_loc as f64);
        let v_hom_denom = (ev2_s + ev2_c) * s_k_norm_sq;
        let v_ehw_denom = sc2_s + sc2_c;
        let fs_sq = fs_cov * fs_cov;

        let f_hom = if v_hom_denom > 0.0 {
            df_loc_f * fs_sq / v_hom_denom
        } else if fs_sq > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let f_ehw = if v_ehw_denom > 0.0 {
            df_ratio_inv * fs_sq / v_ehw_denom
        } else if fs_sq > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        (f_hom, f_ehw)
    } else {
        (0.0, 0.0)
    };

    let ar_ci = if compute_ar {
        for l in 0..n_loc {
            ws.s_k_perp[l] = tilde_s_k[l] / sqrt_e[l];
        }
        Some(anderson_rubin_ci_with_ws(
            weights_norm,
            &ws.s_k_perp,
            y_perp,
            x_perp,
            phi_ehw,
            z_crit,
            &mut ws.a_y,
            &mut ws.a_x,
        ))
    } else {
        None
    };

    Ok(IndustryRotemberg {
        index: k,
        name,
        alpha_k,
        beta_k,
        shock_g_k: g_k,
        first_stage_cov: fs_cov,
        reduced_form_cov: rf_cov,
        first_stage_f_hom,
        first_stage_f_ehw,
        share_mean,
        share_var,
        ar_ci,
    })
}

/// Computes the 5x5 sample Pearson correlation matrix for GPSS Table 1 Panel B
/// without per-column inner-loop heap allocations.
fn compute_correlation_matrix_5x5(industries: &[IndustryRotemberg]) -> [[f64; 5]; 5] {
    let mut rows: Vec<[f64; 5]> = Vec::with_capacity(industries.len());
    for ind in industries {
        if let Some(bk) = ind.beta_k {
            if bk.is_finite() && ind.first_stage_f_ehw.is_finite() {
                rows.push([
                    ind.alpha_k,
                    ind.shock_g_k,
                    bk,
                    ind.first_stage_f_ehw,
                    ind.share_var.max(0.0).sqrt(),
                ]);
            }
        }
    }

    let mut corr = [[0.0_f64; 5]; 5];
    for (i, row) in corr.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let n = rows.len();
    if n < 2 {
        return corr;
    }

    let mut mean_s = [0.0_f64; 5];
    let mut mean_c = [0.0_f64; 5];
    for r in &rows {
        for j in 0..5 {
            let (ns, e) = two_sum(mean_s[j], r[j]);
            mean_s[j] = ns;
            mean_c[j] += e;
        }
    }
    let inv_n = 1.0 / (n as f64);
    let means = [
        (mean_s[0] + mean_c[0]) * inv_n,
        (mean_s[1] + mean_c[1]) * inv_n,
        (mean_s[2] + mean_c[2]) * inv_n,
        (mean_s[3] + mean_c[3]) * inv_n,
        (mean_s[4] + mean_c[4]) * inv_n,
    ];

    let mut norm_s = [0.0_f64; 5];
    let mut norm_c = [0.0_f64; 5];
    let mut cov_s = [[0.0_f64; 5]; 5];
    let mut cov_c = [[0.0_f64; 5]; 5];
    for r in &rows {
        let d = [
            r[0] - means[0],
            r[1] - means[1],
            r[2] - means[2],
            r[3] - means[3],
            r[4] - means[4],
        ];
        for i in 0..5 {
            let (ns, e) = two_sum(norm_s[i], d[i] * d[i]);
            norm_s[i] = ns;
            norm_c[i] += e;
            for j in (i + 1)..5 {
                let (cs, ce) = two_sum(cov_s[i][j], d[i] * d[j]);
                cov_s[i][j] = cs;
                cov_c[i][j] += ce;
            }
        }
    }
    let norms = [
        (norm_s[0] + norm_c[0]).max(0.0).sqrt(),
        (norm_s[1] + norm_c[1]).max(0.0).sqrt(),
        (norm_s[2] + norm_c[2]).max(0.0).sqrt(),
        (norm_s[3] + norm_c[3]).max(0.0).sqrt(),
        (norm_s[4] + norm_c[4]).max(0.0).sqrt(),
    ];

    for i in 0..5 {
        for j in (i + 1)..5 {
            let denom = norms[i] * norms[j];
            let r_ij = if denom > 0.0 {
                ((cov_s[i][j] + cov_c[i][j]) / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            corr[i][j] = r_ij;
            corr[j][i] = r_ij;
        }
    }
    corr
}

/// Computes weighted SD of finite `beta_k` across positive-weight industries.
fn compute_beta_k_weighted_sd(industries: &[IndustryRotemberg]) -> f64 {
    let mut vals = Vec::new();
    let mut wts = Vec::new();
    for ind in industries {
        if ind.alpha_k > 0.0 {
            if let Some(bk) = ind.beta_k {
                if bk.is_finite() {
                    vals.push(bk);
                    wts.push(ind.alpha_k);
                }
            }
        }
    }
    if vals.len() < 2 {
        return 0.0;
    }
    match weighted_mean_var(&vals, &wts) {
        Ok((_, var)) => var.max(0.0).sqrt(),
        Err(_) => 0.0,
    }
}

/// Computes exact GPSS (2020) Rotemberg weights, industry-specific `beta_k`, `F_k`,
/// correlation diagnostics, and optional overidentification statistics.
pub fn compute_rotemberg(
    data: &ShiftShareData,
    config: &RotembergConfig,
) -> Result<RotembergResult> {
    data.validate()?;
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(BartikError::InvalidParameter {
            name: "alpha",
            reason: format!("significance level must be in (0, 1), got {}", config.alpha),
        });
    }
    if !config.fuller_a1.is_finite() || !config.fuller_a2.is_finite() {
        return Err(BartikError::InvalidParameter {
            name: "fuller_a1, fuller_a2",
            reason: "Fuller constants must be finite".to_string(),
        });
    }

    let fwl = compute_fwl_projection(data, None)?;
    compute_rotemberg_from_fwl(data, &fwl, config)
}

/// Internal GPSS Rotemberg computation reusing a precomputed [`FwlProjection`].
pub(crate) fn compute_rotemberg_from_fwl(
    data: &ShiftShareData,
    fwl: &FwlProjection,
    config: &RotembergConfig,
) -> Result<RotembergResult> {
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    let e = &fwl.weights_norm;
    let w_sum = compensated_sum(e);
    let sqrt_e: Vec<f64> = e.iter().map(|&w| w.sqrt()).collect();

    let tilde_y: Vec<f64> = fwl
        .y_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&y, &s)| y * s)
        .collect();
    let tilde_x: Vec<f64> = fwl
        .x_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&x, &s)| x * s)
        .collect();
    let tilde_b: Vec<f64> = fwl
        .b_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&b, &s)| b * s)
        .collect();

    let denom_d = dot_kahan(&tilde_b, &tilde_x)?;
    let norm_tilde_b = dot_kahan(&tilde_b, &tilde_b)?.sqrt();
    let norm_tilde_x = dot_kahan(&tilde_x, &tilde_x)?.sqrt();
    if denom_d == 0.0
        || !denom_d.is_finite()
        || denom_d.abs() <= 1e-15 * norm_tilde_b * norm_tilde_x
    {
        return Err(BartikError::ZeroDenominator {
            context: "Rotemberg denominator (B^perp' Omega X^perp)",
            value: denom_d,
        });
    }
    let beta_bartik = dot_kahan(&tilde_b, &tilde_y)? / denom_d;

    let (raw_cm, mut tilde_cm) = compute_raw_and_tilde_shares_cm(data, fwl, &sqrt_e);

    let df_loc = (n_loc as isize) - (fwl.control_rank as isize) - 1;
    let (df_ratio_inv, phi_ehw) = if df_loc >= 1 {
        (
            (df_loc as f64) / (n_loc as f64),
            (n_loc as f64) / (df_loc as f64),
        )
    } else {
        (0.0, 1.0)
    };
    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;

    let total_work = n_loc.saturating_mul(n_shocks);
    let n_threads = num_worker_threads_for_work(n_shocks, total_work, PARALLEL_WORK_THRESHOLD);
    let industries: Vec<IndustryRotemberg> = if n_threads > 1 && n_shocks >= 4 {
        let chunk = n_shocks.div_ceil(n_threads);
        let mut results: Vec<Result<Vec<IndustryRotemberg>>> = Vec::with_capacity(n_threads);
        let raw_ref = &raw_cm;
        let tilde_ref = &tilde_cm;
        let sqrt_e_ref = &sqrt_e;
        let e_ref = e;
        let ty_ref = &tilde_y;
        let tx_ref = &tilde_x;
        let yp_ref = &fwl.y_perp;
        let xp_ref = &fwl.x_perp;
        let shocks_ref = &data.shocks;
        let names_ref = &data.industry_names;
        let compute_ar = config.compute_industry_ar_ci;
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for start in (0..n_shocks).step_by(chunk) {
                let end = (start + chunk).min(n_shocks);
                handles.push(s.spawn(move || -> Result<Vec<IndustryRotemberg>> {
                    let mut ws = RotembergWorkspace::new(n_loc, compute_ar);
                    let mut local = Vec::with_capacity(end - start);
                    for k in start..end {
                        let name = names_ref.as_ref().and_then(|v| v.get(k).cloned());
                        let raw_col = &raw_ref[k * n_loc..(k + 1) * n_loc];
                        let tilde_col = &tilde_ref[k * n_loc..(k + 1) * n_loc];
                        local.push(compute_single_industry(
                            k,
                            name,
                            shocks_ref[k],
                            raw_col,
                            tilde_col,
                            sqrt_e_ref,
                            e_ref,
                            w_sum,
                            ty_ref,
                            tx_ref,
                            yp_ref,
                            xp_ref,
                            norm_tilde_x,
                            denom_d,
                            df_ratio_inv,
                            phi_ehw,
                            z_crit,
                            compute_ar,
                            &mut ws,
                        )?);
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(BartikError::IoError(
                        "worker thread panicked in compute_rotemberg".to_string(),
                    ))),
                }
            }
        });
        let mut merged = Vec::with_capacity(n_shocks);
        for block in results {
            merged.extend(block?);
        }
        merged
    } else {
        let mut ws = RotembergWorkspace::new(n_loc, config.compute_industry_ar_ci);
        let mut out = Vec::with_capacity(n_shocks);
        for k in 0..n_shocks {
            let name = data.industry_names.as_ref().and_then(|v| v.get(k).cloned());
            let raw_col = &raw_cm[k * n_loc..(k + 1) * n_loc];
            let tilde_col = &tilde_cm[k * n_loc..(k + 1) * n_loc];
            out.push(compute_single_industry(
                k,
                name,
                data.shocks[k],
                raw_col,
                tilde_col,
                &sqrt_e,
                e,
                w_sum,
                &tilde_y,
                &tilde_x,
                &fwl.y_perp,
                &fwl.x_perp,
                norm_tilde_x,
                denom_d,
                df_ratio_inv,
                phi_ehw,
                z_crit,
                config.compute_industry_ar_ci,
                &mut ws,
            )?);
        }
        out
    };

    // Aggregate summary diagnostics in canonical index order with streaming TwoSum accumulators.
    let (mut alpha_s, mut alpha_c) = (0.0_f64, 0.0_f64);
    let (mut wb_s, mut wb_c) = (0.0_f64, 0.0_f64);
    let (mut pos_s, mut pos_c) = (0.0_f64, 0.0_f64);
    let (mut neg_s, mut neg_c) = (0.0_f64, 0.0_f64);
    let (mut pos_ab_s, mut pos_ab_c) = (0.0_f64, 0.0_f64);
    let (mut pos_abw_s, mut pos_abw_c) = (0.0_f64, 0.0_f64);
    let (mut neg_ab_s, mut neg_ab_c) = (0.0_f64, 0.0_f64);
    let (mut neg_abw_s, mut neg_abw_c) = (0.0_f64, 0.0_f64);
    let (mut abs_s, mut abs_c) = (0.0_f64, 0.0_f64);
    let (mut sq_s, mut sq_c) = (0.0_f64, 0.0_f64);
    let mut negative_weight_count = 0_usize;
    let mut undefined_beta_count = 0_usize;

    for ind in &industries {
        let a = ind.alpha_k;
        let (ns, err) = two_sum(alpha_s, a);
        alpha_s = ns;
        alpha_c += err;
        let (ns, err) = two_sum(abs_s, a.abs());
        abs_s = ns;
        abs_c += err;
        let (ns, err) = two_sum(sq_s, a * a);
        sq_s = ns;
        sq_c += err;
        if a > 0.0 {
            let (ns, err) = two_sum(pos_s, a);
            pos_s = ns;
            pos_c += err;
        } else if a < 0.0 {
            let (ns, err) = two_sum(neg_s, a);
            neg_s = ns;
            neg_c += err;
            negative_weight_count += 1;
        }
        match ind.beta_k {
            Some(bk) => {
                let prod = a * bk;
                let (ns, err) = two_sum(wb_s, prod);
                wb_s = ns;
                wb_c += err;
                if a > 0.0 {
                    let (ns, err) = two_sum(pos_ab_s, prod);
                    pos_ab_s = ns;
                    pos_ab_c += err;
                    let (ns, err) = two_sum(pos_abw_s, a);
                    pos_abw_s = ns;
                    pos_abw_c += err;
                } else if a < 0.0 {
                    let (ns, err) = two_sum(neg_ab_s, prod);
                    neg_ab_s = ns;
                    neg_ab_c += err;
                    let (ns, err) = two_sum(neg_abw_s, a);
                    neg_abw_s = ns;
                    neg_abw_c += err;
                }
            }
            None => {
                undefined_beta_count += 1;
            }
        }
    }

    let alpha_sum = alpha_s + alpha_c;
    let weighted_beta_sum = wb_s + wb_c;
    let decomposition_error = (weighted_beta_sum - beta_bartik).abs();
    let positive_weight_sum = pos_s + pos_c;
    let negative_weight_sum = neg_s + neg_c;
    let l1_weight_norm = abs_s + abs_c;
    let hhi_alpha = sq_s + sq_c;
    let effective_rotemberg_industries = if hhi_alpha > 0.0 {
        1.0 / hhi_alpha
    } else {
        0.0
    };

    let pos_ab_w_sum = pos_abw_s + pos_abw_c;
    let weighted_beta_positive = if pos_ab_w_sum > 0.0 {
        Some((pos_ab_s + pos_ab_c) / pos_ab_w_sum)
    } else {
        None
    };
    let neg_ab_w_sum = neg_abw_s + neg_abw_c;
    let weighted_beta_negative = if neg_ab_w_sum < 0.0 {
        Some((neg_ab_s + neg_ab_c) / neg_ab_w_sum)
    } else {
        None
    };

    let mut sorted_idx: Vec<usize> = (0..n_shocks).collect();
    sorted_idx.sort_by(|&a, &b| {
        industries[b]
            .alpha_k
            .total_cmp(&industries[a].alpha_k)
            .then_with(|| a.cmp(&b))
    });
    let top_m = config.top_k.min(n_shocks);
    let top_industry_indices = sorted_idx[..top_m].to_vec();
    let top_weights: Vec<f64> = top_industry_indices
        .iter()
        .map(|&idx| industries[idx].alpha_k)
        .collect();
    let top_k_weight_sum = compensated_sum(&top_weights);

    let correlation_matrix = compute_correlation_matrix_5x5(&industries);
    let mut a_y_buf = vec![0.0; n_loc];
    let mut a_x_buf = vec![0.0; n_loc];
    let bartik_ar_ci = anderson_rubin_ci_with_ws(
        e,
        &fwl.b_perp,
        &fwl.y_perp,
        &fwl.x_perp,
        phi_ehw,
        z_crit,
        &mut a_y_buf,
        &mut a_x_buf,
    );

    let overid = if config.compute_overid {
        match compute_overid_from_col_major(
            n_loc,
            n_shocks,
            &mut tilde_cm,
            &tilde_y,
            &tilde_x,
            fwl.control_rank,
            fwl.share_sum_residual_ratio <= 1e-10,
            config,
            compute_beta_k_weighted_sd(&industries),
            || compute_raw_and_tilde_shares_cm(data, fwl, &sqrt_e).1,
        ) {
            Ok(diag) => Some(diag),
            Err(BartikError::RankDeficient { .. })
            | Err(BartikError::InsufficientDegreesOfFreedom { .. }) => None,
            Err(err) => return Err(err),
        }
    } else {
        None
    };

    Ok(RotembergResult {
        beta_bartik,
        alpha_sum,
        weighted_beta_sum,
        decomposition_error,
        positive_weight_sum,
        negative_weight_sum,
        negative_weight_count,
        undefined_beta_count,
        l1_weight_norm,
        hhi_alpha,
        effective_rotemberg_industries,
        weighted_beta_positive,
        weighted_beta_negative,
        top_industry_indices,
        top_k_weight_sum,
        correlation_matrix,
        bartik_ar_ci,
        industries,
        overid,
    })
}

/// Core overidentification computation operating directly on flat column-major `tilde_s_cm` (`K * L`).
#[allow(clippy::too_many_arguments)]
fn compute_overid_from_col_major<F: FnOnce() -> Vec<f64>>(
    n_loc: usize,
    n_shocks: usize,
    tilde_s_cm: &mut [f64],
    tilde_y: &[f64],
    tilde_x: &[f64],
    control_rank: usize,
    share_sum_in_controls: bool,
    config: &RotembergConfig,
    beta_k_weighted_sd: f64,
    rebuild_tilde_s: F,
) -> Result<OveridDiagnostics> {
    let (mut q_cm, r_s) = match qr_unpivoted_blocked_col_major(
        n_loc,
        n_shocks,
        tilde_s_cm,
        true,
        None,
        share_sum_in_controls,
    )? {
        Some(fast) => {
            let q = fast.q_cm.ok_or(BartikError::SingularMatrix {
                context: "overidentification missing Q factor",
            })?;
            (q, fast.rank)
        }
        None => {
            let mut clean_cm = rebuild_tilde_s();
            let qr = qr_pivoted_col_major(n_loc, n_shocks, &mut clean_cm, true, None)?;
            let q = qr.q_cm.ok_or(BartikError::SingularMatrix {
                context: "overidentification missing Q factor",
            })?;
            (q, qr.rank)
        }
    };

    if r_s < 2 {
        return Err(BartikError::RankDeficient {
            context: "overidentification share matrix S^perp",
            expected_rank: 2,
            actual_rank: r_s,
        });
    }
    let df_rem = (n_loc as isize) - (control_rank as isize) - (r_s as isize);
    if df_rem < 1 {
        return Err(BartikError::InsufficientDegreesOfFreedom {
            context: "overidentification estimators (L - r_W - r_S)",
            available: df_rem,
            required: 1,
        });
    }

    // Compute m_y = Q_S^T tilde_y and m_x = Q_S^T tilde_x directly from flat column-major Q_S.
    let mut m_y = Vec::with_capacity(r_s);
    let mut m_x = Vec::with_capacity(r_s);
    for j in 0..r_s {
        let q_col = &q_cm[j * n_loc..(j + 1) * n_loc];
        m_y.push(dot_kahan_unchecked(q_col, tilde_y));
        m_x.push(dot_kahan_unchecked(q_col, tilde_x));
    }

    let b00 = dot_kahan(&m_y, &m_y)?;
    let b01 = dot_kahan(&m_y, &m_x)?;
    let b11 = dot_kahan(&m_x, &m_x)?;
    if b11 <= 0.0 || !b11.is_finite() {
        return Err(BartikError::ZeroDenominator {
            context: "overidentification 2SLS share first stage",
            value: b11,
        });
    }

    let u00 = dot_kahan(tilde_y, tilde_y)?;
    let u01 = dot_kahan(tilde_y, tilde_x)?;
    let u11 = dot_kahan(tilde_x, tilde_x)?;

    let b2 = [[b00, b01], [b01, b11]];
    let a2 = [
        [(u00 - b00).max(0.0), u01 - b01],
        [u01 - b01, (u11 - b11).max(0.0)],
    ];

    let beta_2sls_shares = b01 / b11;

    let k_class_beta = |kappa: f64| -> Option<f64> {
        let one_minus_k = 1.0 - kappa;
        let num = b2[0][1] + one_minus_k * a2[0][1];
        let den = b2[1][1] + one_minus_k * a2[1][1];
        let scale_den = b2[1][1].abs() + a2[1][1].abs();
        if den.is_finite() && scale_den > 0.0 && den.abs() > 1e-15 * scale_den {
            Some(num / den)
        } else {
            None
        }
    };

    let (kappa_liml, beta_liml, beta_fuller_1, beta_fuller_4) =
        match generalized_min_eigen_2x2(a2, b2) {
            Ok(kappa) => {
                let b_liml = k_class_beta(kappa);
                let k_f1 = kappa - config.fuller_a1 / (df_rem as f64);
                let k_f4 = kappa - config.fuller_a2 / (df_rem as f64);
                (Some(kappa), b_liml, k_class_beta(k_f1), k_class_beta(k_f4))
            }
            Err(_) => (None, None, None, None),
        };

    // Sargan overidentification test (homoskedastic).
    let tilde_u_2sls: Vec<f64> = tilde_y
        .iter()
        .zip(tilde_x.iter())
        .map(|(&y, &x)| y - beta_2sls_shares * x)
        .collect();
    let mut q_u = Vec::with_capacity(r_s);
    for j in 0..r_s {
        let q_col = &q_cm[j * n_loc..(j + 1) * n_loc];
        q_u.push(dot_kahan_unchecked(q_col, &tilde_u_2sls));
    }
    let u_proj_sq = dot_kahan(&q_u, &q_u)?;
    let u_tot_sq = dot_kahan(&tilde_u_2sls, &tilde_u_2sls)?;
    let overid_df = r_s - 1;
    let sargan_stat = if u_tot_sq > 0.0 {
        ((n_loc as f64) * u_proj_sq / u_tot_sq).max(0.0)
    } else {
        0.0
    };
    let sargan_p_value = chi2_sf(sargan_stat, overid_df as f64)?;

    // Two-step optimal GMM and Hansen J-statistic.
    // Scale Q_S in-place by tilde_u_2sls (eliminating 2.3 MB copy & transpose) and compute
    // Sigma_m = W^T W directly via L1d-tiled 4x4 register-blocked SYRK.
    for col in q_cm.chunks_exact_mut(n_loc) {
        let mut cc = col.chunks_exact_mut(4);
        let mut cu = tilde_u_2sls.chunks_exact(4);
        for (dst, u) in cc.by_ref().zip(cu.by_ref()) {
            dst[0] *= u[0];
            dst[1] *= u[1];
            dst[2] *= u[2];
            dst[3] *= u[3];
        }
        for (dst, &u) in cc.into_remainder().iter_mut().zip(cu.remainder().iter()) {
            *dst *= u;
        }
    }
    let sigma_m = syrk_upper_col_major(n_loc, r_s, &q_cm)?;

    // Factor Sigma_m ONCE and solve both m_x and m_y.
    let (beta_gmm2, hansen_j_stat, hansen_j_p_value) = match CholeskyFactor::factor(&sigma_m) {
        Ok(chol) => match (chol.solve(&m_x), chol.solve(&m_y)) {
            (Ok(w_x), Ok(w_y)) => {
                let gmm_den = dot_kahan(&m_x, &w_x)?;
                if gmm_den > 0.0 && gmm_den.is_finite() {
                    let gmm_num = dot_kahan(&m_x, &w_y)?;
                    let b_gmm = gmm_num / gmm_den;
                    let m_bar: Vec<f64> = m_y
                        .iter()
                        .zip(m_x.iter())
                        .map(|(&my, &mx)| my - b_gmm * mx)
                        .collect();
                    let inv_m_bar: Vec<f64> = w_y
                        .iter()
                        .zip(w_x.iter())
                        .map(|(&wy, &wx)| wy - b_gmm * wx)
                        .collect();
                    let j_stat = dot_kahan(&m_bar, &inv_m_bar)?.max(0.0);
                    let j_p = chi2_sf(j_stat, overid_df as f64)?;
                    (Some(b_gmm), Some(j_stat), Some(j_p))
                } else {
                    (None, None, None)
                }
            }
            _ => (None, None, None),
        },
        Err(_) => (None, None, None),
    };

    Ok(OveridDiagnostics {
        share_rank: r_s,
        overid_df,
        beta_2sls_shares,
        beta_liml,
        kappa_liml,
        beta_fuller_1,
        beta_fuller_4,
        beta_gmm2,
        sargan_stat,
        sargan_p_value,
        hansen_j_stat,
        hansen_j_p_value,
        beta_k_weighted_sd,
    })
}

/// Computes full-share multi-instrument overidentification estimators (2SLS, LIML, Fuller, GMM2)
/// and Sargan / Hansen `J` specification tests.
pub fn compute_overid_diagnostics(
    data: &ShiftShareData,
    config: &RotembergConfig,
) -> Result<OveridDiagnostics> {
    data.validate()?;
    if !config.fuller_a1.is_finite() || !config.fuller_a2.is_finite() {
        return Err(BartikError::InvalidParameter {
            name: "fuller_a1, fuller_a2",
            reason: "Fuller constants must be finite".to_string(),
        });
    }
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    let fwl = compute_fwl_projection(data, None)?;
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|&w| w.sqrt()).collect();
    let tilde_y: Vec<f64> = fwl
        .y_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&y, &s)| y * s)
        .collect();
    let tilde_x: Vec<f64> = fwl
        .x_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&x, &s)| x * s)
        .collect();
    let tilde_b: Vec<f64> = fwl
        .b_perp
        .iter()
        .zip(sqrt_e.iter())
        .map(|(&b, &s)| b * s)
        .collect();

    let (_, mut tilde_cm) = compute_raw_and_tilde_shares_cm(data, &fwl, &sqrt_e);

    // Compute lightweight alpha_k, beta_k for beta_k_weighted_sd directly from flat tilde_cm.
    let denom_d = dot_kahan(&tilde_b, &tilde_x)?;
    let norm_tilde_x = dot_kahan(&tilde_x, &tilde_x)?.sqrt();
    let mut pos_vals = Vec::new();
    let mut pos_wts = Vec::new();
    if denom_d.is_finite() && denom_d != 0.0 {
        for k in 0..n_shocks {
            let tsk = &tilde_cm[k * n_loc..(k + 1) * n_loc];
            let fs_cov = dot_kahan_unchecked(tsk, &tilde_x);
            let rf_cov = dot_kahan_unchecked(tsk, &tilde_y);
            let alpha_k = data.shocks[k] * fs_cov / denom_d;
            let tau_fs =
                f64::EPSILON.powf(0.75) * dot_kahan_unchecked(tsk, tsk).sqrt() * norm_tilde_x;
            if alpha_k > 0.0 && fs_cov.abs() > tau_fs {
                pos_vals.push(rf_cov / fs_cov);
                pos_wts.push(alpha_k);
            }
        }
    }
    let beta_k_weighted_sd = if pos_vals.len() >= 2 {
        weighted_mean_var(&pos_vals, &pos_wts)
            .map(|(_, v)| v.max(0.0).sqrt())
            .unwrap_or(0.0)
    } else {
        0.0
    };

    compute_overid_from_col_major(
        n_loc,
        n_shocks,
        &mut tilde_cm,
        &tilde_y,
        &tilde_x,
        fwl.control_rank,
        fwl.share_sum_residual_ratio <= 1e-10,
        config,
        beta_k_weighted_sd,
        || compute_raw_and_tilde_shares_cm(data, &fwl, &sqrt_e).1,
    )
}

/// Regresses a single target share column (or the Bartik instrument when `industry_index` is `None`)
/// on candidate baseline regional covariates (`L x M`) controlling for `W` (GPSS Table 2).
pub fn compute_share_balance(
    data: &ShiftShareData,
    covariates: &Matrix,
    covariate_names: &[String],
    industry_index: Option<usize>,
) -> Result<Vec<ShareBalanceRow>> {
    data.validate()?;
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    if covariates.rows() != n_loc {
        return Err(BartikError::DimensionMismatch {
            context: "compute_share_balance covariates rows vs L",
            expected: n_loc,
            actual: covariates.rows(),
        });
    }
    if covariate_names.len() != covariates.cols() {
        return Err(BartikError::DimensionMismatch {
            context: "compute_share_balance covariate_names vs columns",
            expected: covariates.cols(),
            actual: covariate_names.len(),
        });
    }
    for (idx, &v) in covariates.as_slice().iter().enumerate() {
        if !v.is_finite() {
            let cols = covariates.cols();
            return Err(BartikError::NonFiniteInput {
                context: "compute_share_balance covariates",
                row: idx.checked_div(cols).unwrap_or(0),
                col: idx.checked_rem(cols).unwrap_or(0),
            });
        }
    }

    let fwl = compute_fwl_projection(data, None)?;
    let e = &fwl.weights_norm;
    let sqrt_e: Vec<f64> = e.iter().map(|&w| w.sqrt()).collect();

    let target_perp = match industry_index {
        Some(k) => {
            if k >= n_shocks {
                return Err(BartikError::IndexOutOfBounds {
                    row: 0,
                    col: k,
                    rows: n_loc,
                    cols: n_shocks,
                });
            }
            let raw_col = data.shares.col(k)?;
            residualize_location_vec(&fwl.q_controls, &sqrt_e, &raw_col)?
        }
        None => fwl.b_perp.clone(),
    };

    let dof_mode = if (n_loc as isize) - (fwl.control_rank as isize) > 1 {
        DofCorrection::Hc1
    } else {
        DofCorrection::Hc0
    };

    let mut rows = Vec::with_capacity(covariates.cols());
    for (j, cov_name) in covariate_names.iter().enumerate().take(covariates.cols()) {
        let cov_col = covariates.col(j)?;
        let c_perp = residualize_location_vec(&fwl.q_controls, &sqrt_e, &cov_col)?;
        let cc = weighted_dot_kahan(e, &c_perp, &c_perp)?;
        if cc <= 0.0 || !cc.is_finite() {
            return Err(BartikError::ZeroDenominator {
                context: "compute_share_balance covariate variance",
                value: cc,
            });
        }
        let ct = weighted_dot_kahan(e, &c_perp, &target_perp)?;
        let slope = ct / cc;
        let resid: Vec<f64> = target_perp
            .iter()
            .zip(c_perp.iter())
            .map(|(&t, &c)| t - slope * c)
            .collect();
        let (_, se_ehw, se_cluster) = conventional_location_ses(
            e,
            &c_perp,
            &resid,
            cc,
            fwl.control_rank,
            dof_mode,
            data.region_clusters.as_deref(),
        )?;
        let primary_se = se_cluster.unwrap_or(se_ehw);
        let t_stat = if primary_se > 0.0 {
            slope / primary_se
        } else if slope != 0.0 {
            slope.signum() * f64::INFINITY
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(t_stat);
        rows.push(ShareBalanceRow {
            covariate_name: cov_name.clone(),
            slope,
            se_ehw,
            se_cluster,
            t_stat,
            p_value,
        });
    }

    Ok(rows)
}

/// Computes leave-one-out Bartik 2SLS estimates excluding each specified industry index.
pub fn compute_leave_one_out(
    data: &ShiftShareData,
    industry_indices: &[usize],
) -> Result<Vec<LeaveOneOutRow>> {
    data.validate()?;
    let n_shocks = data.num_shocks();
    let fwl = compute_fwl_projection(data, None)?;
    let e = &fwl.weights_norm;
    let sqrt_e: Vec<f64> = e.iter().map(|&w| w.sqrt()).collect();

    let n_y = weighted_dot_kahan(e, &fwl.b_perp, &fwl.y_perp)?;
    let n_x = weighted_dot_kahan(e, &fwl.b_perp, &fwl.x_perp)?;
    let norm_b = weighted_dot_kahan(e, &fwl.b_perp, &fwl.b_perp)?.sqrt();
    let norm_x = weighted_dot_kahan(e, &fwl.x_perp, &fwl.x_perp)?.sqrt();
    if n_x == 0.0 || !n_x.is_finite() || n_x.abs() <= 1e-15 * norm_b * norm_x {
        return Err(BartikError::ZeroDenominator {
            context: "compute_leave_one_out baseline denominator",
            value: n_x,
        });
    }
    let beta_ssiv = n_y / n_x;

    let mut rows = Vec::with_capacity(industry_indices.len());
    for &k in industry_indices {
        if k >= n_shocks {
            return Err(BartikError::IndexOutOfBounds {
                row: 0,
                col: k,
                rows: data.num_locations(),
                cols: n_shocks,
            });
        }
        let s_k = data.shares.col(k)?;
        let s_k_perp = residualize_location_vec(&fwl.q_controls, &sqrt_e, &s_k)?;
        let fs_k = weighted_dot_kahan(e, &s_k_perp, &fwl.x_perp)?;
        let rf_k = weighted_dot_kahan(e, &s_k_perp, &fwl.y_perp)?;
        let g_k = data.shocks[k];

        let alpha_k = g_k * fs_k / n_x;
        let denom_loo = n_x - g_k * fs_k;
        let scale_loo = n_x.abs() + (g_k * fs_k).abs();
        if !denom_loo.is_finite() || denom_loo.abs() <= 1e-14 * scale_loo {
            return Err(BartikError::ZeroDenominator {
                context: "compute_leave_one_out excluded denominator",
                value: denom_loo,
            });
        }
        let num_loo = n_y - g_k * rf_k;
        let beta_loo = num_loo / denom_loo;
        rows.push(LeaveOneOutRow {
            excluded_index: k,
            alpha_k,
            beta_loo,
            delta_beta: beta_loo - beta_ssiv,
        });
    }

    Ok(rows)
}

/// Computes leave-one-out Bartik 2SLS estimates directly from precomputed [`RotembergResult`]
/// covariances and baseline FWL inner products `(n_y, n_x)` in `O(m)` time without recomputing FWL.
pub(crate) fn compute_leave_one_out_from_rotemberg(
    rot: &RotembergResult,
    n_y: f64,
    n_x: f64,
    industry_indices: &[usize],
) -> Result<Vec<LeaveOneOutRow>> {
    let n_shocks = rot.industries.len();
    let beta_ssiv = n_y / n_x;
    let mut rows = Vec::with_capacity(industry_indices.len());
    for &k in industry_indices {
        let ind = rot.industries.get(k).ok_or(BartikError::IndexOutOfBounds {
            row: 0,
            col: k,
            rows: 1,
            cols: n_shocks,
        })?;
        let g_k = ind.shock_g_k;
        let fs_k = ind.first_stage_cov;
        let rf_k = ind.reduced_form_cov;
        let denom_loo = n_x - g_k * fs_k;
        let scale_loo = n_x.abs() + (g_k * fs_k).abs();
        if !denom_loo.is_finite() || denom_loo.abs() <= 1e-14 * scale_loo {
            return Err(BartikError::ZeroDenominator {
                context: "compute_leave_one_out excluded denominator",
                value: denom_loo,
            });
        }
        let beta_loo = (n_y - g_k * rf_k) / denom_loo;
        rows.push(LeaveOneOutRow {
            excluded_index: k,
            alpha_k: ind.alpha_k,
            beta_loo,
            delta_beta: beta_loo - beta_ssiv,
        });
    }
    Ok(rows)
}

/// Aggregates cell-level `(k, t)` Rotemberg weights into logical industry totals across periods.
pub fn aggregate_panel_rotemberg(
    result: &RotembergResult,
    industry_groups: &[usize],
) -> Result<Vec<PanelIndustryRotemberg>> {
    if industry_groups.len() != result.industries.len() {
        return Err(BartikError::DimensionMismatch {
            context: "aggregate_panel_rotemberg industry_groups vs industries",
            expected: result.industries.len(),
            actual: industry_groups.len(),
        });
    }
    let mut grouped: BTreeMap<usize, Vec<&IndustryRotemberg>> = BTreeMap::new();
    for (cell, &gid) in result.industries.iter().zip(industry_groups.iter()) {
        grouped.entry(gid).or_default().push(cell);
    }

    let mut out = Vec::with_capacity(grouped.len());
    for (industry_id, cells) in grouped {
        let alpha_vals: Vec<f64> = cells.iter().map(|c| c.alpha_k).collect();
        let alpha_agg = compensated_sum(&alpha_vals);

        let rf_terms: Vec<f64> = cells
            .iter()
            .map(|c| c.shock_g_k * c.reduced_form_cov)
            .collect();
        let fs_terms: Vec<f64> = cells
            .iter()
            .map(|c| c.shock_g_k * c.first_stage_cov)
            .collect();
        let fs_abs_sum: f64 = fs_terms.iter().map(|v| v.abs()).sum();
        let rf_sum = compensated_sum(&rf_terms);
        let fs_sum = compensated_sum(&fs_terms);

        let beta_agg = if fs_sum.abs() > 1e-14 * fs_abs_sum && fs_sum != 0.0 {
            Some(rf_sum / fs_sum)
        } else {
            None
        };

        out.push(PanelIndustryRotemberg {
            industry_id,
            alpha_agg,
            beta_agg,
            n_periods: cells.len(),
        });
    }

    Ok(out)
}
