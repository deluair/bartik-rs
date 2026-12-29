//! Adão, Kolesár & Morales (2019, QJE) AKM and AKM0 shift-share standard errors,
//! null-imposed tests, and exact closed-form quadratic confidence sets.

use std::collections::BTreeMap;

use crate::bhj::{residualize_shock_vec, shock_control_qr};
use crate::error::{BartikError, Result};
use crate::linalg::{
    axpy_sub_4x, dot_kahan_unchecked, matrix_to_col_major, normal_quantile, normal_two_sided_p,
    pseudoinverse_solve, qr_pivoted_col_major, qr_unpivoted_blocked_col_major,
    solve_quadratic_inequality, two_sum, weighted_dot_kahan, Matrix,
};
use crate::ssiv::{compute_fwl_projection, conventional_location_ses, FwlProjection};
use crate::types::{ConfidenceSet, DofCorrection, ShiftShareData};

/// Method for obtaining centered effective sector shocks `g_ddot` in AKM / AKM0 inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AkmShockMode {
    /// Recover `g_ddot = (S' Omega S)^+ S' Omega B^perp` via thin SVD pseudoinverse of
    /// `Omega^{1/2} S`. Matches `ShiftShareSE::reg_ss` and `ShiftShareSE::ivreg_ss` exactly.
    Projected,
    /// Use observed shocks residualized on shock-level controls `Q` with weights `s_k`:
    /// `g_ddot = M_Q^{(s)} g`. Aligns identically with BHJ (2022) `Hc0` when unclustered or clustered.
    Observed,
}

/// Configuration for Adão, Kolesár & Morales (2019) AKM and AKM0 inference.
#[derive(Debug, Clone, Copy)]
pub struct AkmConfig {
    /// Effective sector shock recovery mode (default `Projected` for exact `ShiftShareSE` parity).
    pub shock_mode: AkmShockMode,
    /// Significance level `alpha` for confidence intervals and quadratic AKM0 inversion (default `0.05`).
    pub alpha: f64,
    /// Null hypothesis value `beta0` for AKM and AKM0 hypothesis tests (default `0.0`).
    pub beta0: f64,
    /// If `true`, estimate reduced-form OLS of `Y` on `B = S g` (`reg_ss`);
    /// if `false`, estimate 2SLS of `Y` on `X` instrumented by `B = S g` (`ivreg_ss`).
    pub is_reduced_form: bool,
    /// Whether to include an intercept in shock-level controls `Q` when `shock_mode == Observed` (default `true`).
    pub include_shock_intercept: bool,
}

impl Default for AkmConfig {
    fn default() -> Self {
        Self {
            shock_mode: AkmShockMode::Projected,
            alpha: 0.05,
            beta0: 0.0,
            is_reduced_form: false,
            include_shock_intercept: true,
        }
    }
}

/// Null-imposed AKM0 hypothesis test output evaluated at a specific `beta0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Akm0NullTest {
    /// Tested null value `beta0`.
    pub beta0: f64,
    /// Null-imposed standard error `sqrt(M(beta0)) / |N_X|`.
    pub se_at_beta0: f64,
    /// Null-imposed `t`-statistic `(N_Y - beta0 * N_X) / sqrt(M(beta0))`.
    pub t_stat: f64,
    /// Two-sided asymptotic `p`-value.
    pub p_value: f64,
}

/// Complete Adão, Kolesár & Morales (2019) AKM and AKM0 inference result.
#[derive(Debug, Clone)]
pub struct AkmResult {
    /// Point estimate `beta_hat` (2SLS or reduced-form OLS).
    pub beta_hat: f64,
    /// AKM shift-share standard error.
    pub se_akm: f64,
    /// AKM Wald `t`-statistic `(beta_hat - beta0) / se_akm`.
    pub t_stat_akm: f64,
    /// AKM two-sided asymptotic `p`-value.
    pub p_value_akm: f64,
    /// AKM symmetric `(1 - alpha)` Wald confidence interval.
    pub ci_akm: ConfidenceSet,
    /// AKM0 effective standard error `(upper - lower) / (2 * z_{1 - alpha/2})`, or `+inf` if unbounded.
    pub se_akm0_effective: f64,
    /// AKM0 null-imposed test evaluated at `config.beta0`.
    pub akm0_null_test: Akm0NullTest,
    /// Exact closed-form AKM0 `(1 - alpha)` confidence set (bounded, two-ray, whole-line, or half-line).
    pub ci_akm0: ConfidenceSet,
    /// AKM null-imposed first-stage `F`-statistic `N_X^2 / M_XX`.
    pub first_stage_f_akm: f64,
    /// AKM0 quadratic inequality coefficients `(a, b, c)` in `a * beta^2 - 2 * b * beta + c <= 0`.
    pub quadratic_coeffs: (f64, f64, f64),
    /// Cancellation-free AKM0 quadratic discriminant `Delta = b^2 - a * c`.
    pub discriminant: f64,
    /// Recovered effective sector shocks `g_ddot` of length `K`.
    pub effective_shocks: Vec<f64>,
    /// Sector-aggregated residuals `R_hat_k = (S' Omega u_hat)_k` of length `K`.
    pub sector_residuals: Vec<f64>,
    /// Number of sector clusters `C` (`K` when unclustered).
    pub n_sector_clusters: usize,
    /// Conventional EHW (HC0) SE for direct side-by-side comparison.
    pub se_ehw: f64,
    /// Conventional homoskedastic SE for direct side-by-side comparison.
    pub se_homoskedastic: f64,
    /// Optional regional cluster-robust SE when `region_clusters` is provided.
    pub se_regional_cluster: Option<f64>,
}

/// Computes AKM and AKM0 shift-share standard errors, null-imposed tests, and exact closed-form
/// confidence sets alongside conventional EHW/homoskedastic/regional-cluster baselines.
pub fn estimate_akm(data: &ShiftShareData, config: &AkmConfig) -> Result<AkmResult> {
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
    estimate_akm_from_fwl(data, &fwl, config)
}

/// Internal AKM/AKM0 estimation reusing a precomputed [`FwlProjection`].
pub(crate) fn estimate_akm_from_fwl(
    data: &ShiftShareData,
    fwl: &FwlProjection,
    config: &AkmConfig,
) -> Result<AkmResult> {
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    let e = &fwl.weights_norm;
    let sqrt_e: Vec<f64> = e.iter().map(|&w| w.sqrt()).collect();

    let y_p = &fwl.y_perp;
    let b_p = &fwl.b_perp;
    let x_p = if config.is_reduced_form {
        &fwl.b_perp
    } else {
        &fwl.x_perp
    };

    let n_y = weighted_dot_kahan(e, b_p, y_p)?;
    let n_x = weighted_dot_kahan(e, b_p, x_p)?;
    let bb = weighted_dot_kahan(e, b_p, b_p)?;
    let xx = weighted_dot_kahan(e, x_p, x_p)?;
    if n_x == 0.0 || !n_x.is_finite() || n_x.abs() <= 1e-15 * (bb * xx).sqrt() {
        return Err(BartikError::ZeroDenominator {
            context: "AKM denominator (B^perp' Omega X^perp)",
            value: n_x,
        });
    }

    let beta_hat = n_y / n_x;
    let residuals: Vec<f64> = y_p
        .iter()
        .zip(x_p.iter())
        .map(|(&yl, &xl)| yl - beta_hat * xl)
        .collect();

    // Recover effective sector shocks g_ddot (length K).
    let effective_shocks = match config.shock_mode {
        AkmShockMode::Projected => {
            let tilde_b: Vec<f64> = b_p
                .iter()
                .zip(sqrt_e.iter())
                .map(|(&bl, &se)| bl * se)
                .collect();
            if n_loc >= n_shocks {
                // Fast blocked dgeqrf solve without constructing Q or copying R (strictly guarded).
                let build_tilde_s_cm = || {
                    let mut cm = matrix_to_col_major(&data.shares);
                    for col in cm.chunks_exact_mut(n_loc) {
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
                    }
                    cm
                };
                let mut tilde_s_cm = build_tilde_s_cm();
                let fast_sol = if let Some(fast_qr) = qr_unpivoted_blocked_col_major(
                    n_loc,
                    n_shocks,
                    &mut tilde_s_cm,
                    false,
                    Some(&tilde_b),
                    false,
                )? {
                    if fast_qr.rank == n_shocks {
                        let rhs = fast_qr.qt_rhs.ok_or(BartikError::SingularMatrix {
                            context: "AKM projected shock blocked QR rhs",
                        })?;
                        let mut x_sol = vec![0.0; n_shocks];
                        let mut rhs_work = rhs[..n_shocks].to_vec();
                        for i in (0..n_shocks).rev() {
                            let xi = rhs_work[i] / tilde_s_cm[i * n_loc + i];
                            x_sol[i] = xi;
                            axpy_sub_4x(
                                &mut rhs_work[..i],
                                &tilde_s_cm[i * n_loc..i * n_loc + i],
                                xi,
                            );
                        }
                        if x_sol.iter().all(|v| v.is_finite()) {
                            Some(x_sol)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(x_sol) = fast_sol {
                    x_sol
                } else {
                    // Rebuild clean unmutated matrix only on the rare fallback path.
                    let mut clean_cm = build_tilde_s_cm();
                    let raw_qr = qr_pivoted_col_major(
                        n_loc,
                        n_shocks,
                        &mut clean_cm,
                        false,
                        Some(&tilde_b),
                    )?;
                    if raw_qr.rank == n_shocks {
                        let rhs = raw_qr.qt_rhs.ok_or(BartikError::SingularMatrix {
                            context: "AKM projected shock QR rhs",
                        })?;
                        let r_raw = raw_qr.r.as_slice();
                        let mut y_sol = vec![0.0; n_shocks];
                        for i in (0..n_shocks).rev() {
                            let row_tail = &r_raw[i * n_shocks + (i + 1)..(i + 1) * n_shocks];
                            let sum = dot_kahan_unchecked(row_tail, &y_sol[i + 1..n_shocks]);
                            y_sol[i] = (rhs[i] - sum) / r_raw[i * n_shocks + i];
                        }
                        let mut x_sol = vec![0.0; n_shocks];
                        for (pos, &orig_col) in raw_qr.perm.iter().enumerate() {
                            x_sol[orig_col] = y_sol[pos];
                        }
                        x_sol
                    } else {
                        let raw = data.shares.as_slice();
                        let mut tilde_s_data = vec![0.0; n_loc * n_shocks];
                        for (l, &se) in sqrt_e.iter().enumerate().take(n_loc) {
                            let off = l * n_shocks;
                            for k in 0..n_shocks {
                                tilde_s_data[off + k] = raw[off + k] * se;
                            }
                        }
                        let tilde_s = Matrix::new(n_loc, n_shocks, tilde_s_data)?;
                        pseudoinverse_solve(&tilde_s, &tilde_b)?
                    }
                }
            } else {
                let raw = data.shares.as_slice();
                let mut tilde_s_data = vec![0.0; n_loc * n_shocks];
                for (l, &se) in sqrt_e.iter().enumerate().take(n_loc) {
                    let off = l * n_shocks;
                    for k in 0..n_shocks {
                        tilde_s_data[off + k] = raw[off + k] * se;
                    }
                }
                let tilde_s = Matrix::new(n_loc, n_shocks, tilde_s_data)?;
                pseudoinverse_solve(&tilde_s, &tilde_b)?
            }
        }
        AkmShockMode::Observed => {
            let s_all = data.shares.transpose_matvec(e)?;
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
                    total_shocks: n_shocks,
                });
            }
            let sqrt_s: Vec<f64> = s_k.iter().map(|&sk| sk.sqrt()).collect();
            let (q_basis, _) =
                shock_control_qr(data, config.include_shock_intercept, &active_indices, &s_k)?;
            let g_active: Vec<f64> = active_indices.iter().map(|&k| data.shocks[k]).collect();
            let g_tilde_active = residualize_shock_vec(&q_basis, &sqrt_s, &g_active)?;
            let mut full = vec![0.0; n_shocks];
            for (pos, &orig_k) in active_indices.iter().enumerate() {
                full[orig_k] = g_tilde_active[pos];
            }
            full
        }
    };

    // Sector-aggregated residuals in a single cache-sequential pass over S:
    // R^Y = S^T (Omega Y^perp), R^X = S^T (Omega X^perp), R_hat = S^T (Omega u_hat).
    let ey: Vec<f64> = e.iter().zip(y_p.iter()).map(|(&w, &y)| w * y).collect();
    let ex: Vec<f64> = e.iter().zip(x_p.iter()).map(|(&w, &x)| w * x).collect();
    let eu: Vec<f64> = e
        .iter()
        .zip(residuals.iter())
        .map(|(&w, &u)| w * u)
        .collect();
    let mut r_all = data.shares.transpose_matvec_multi(&[&ey, &ex, &eu])?;
    let sector_residuals = r_all.pop().unwrap_or_default();
    let r_x = r_all.pop().unwrap_or_default();
    let r_y = r_all.pop().unwrap_or_default();

    // Cluster-aggregated components A_c^Y, A_c^X, A_hat_c without per-cluster Vec allocations.
    let (a_y_clusters, a_x_clusters, a_hat_clusters): (Vec<f64>, Vec<f64>, Vec<f64>) =
        match data.shock_clusters.as_deref() {
            Some(sc) => {
                let mut groups: BTreeMap<usize, [(f64, f64); 3]> = BTreeMap::new();
                for (k, &cid) in sc.iter().enumerate() {
                    let gk = effective_shocks[k];
                    let entry = groups
                        .entry(cid)
                        .or_insert([(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
                    let (sy, ey_err) = two_sum(entry[0].0, gk * r_y[k]);
                    entry[0].0 = sy;
                    entry[0].1 += ey_err;
                    let (sx, ex_err) = two_sum(entry[1].0, gk * r_x[k]);
                    entry[1].0 = sx;
                    entry[1].1 += ex_err;
                    let (su, eu_err) = two_sum(entry[2].0, gk * sector_residuals[k]);
                    entry[2].0 = su;
                    entry[2].1 += eu_err;
                }
                let n_c = groups.len();
                let mut ay = Vec::with_capacity(n_c);
                let mut ax = Vec::with_capacity(n_c);
                let mut ahat = Vec::with_capacity(n_c);
                for acc in groups.values() {
                    ay.push(acc[0].0 + acc[0].1);
                    ax.push(acc[1].0 + acc[1].1);
                    ahat.push(acc[2].0 + acc[2].1);
                }
                (ay, ax, ahat)
            }
            None => {
                let ay: Vec<f64> = (0..n_shocks)
                    .map(|k| effective_shocks[k] * r_y[k])
                    .collect();
                let ax: Vec<f64> = (0..n_shocks)
                    .map(|k| effective_shocks[k] * r_x[k])
                    .collect();
                let ahat: Vec<f64> = (0..n_shocks)
                    .map(|k| effective_shocks[k] * sector_residuals[k])
                    .collect();
                (ay, ax, ahat)
            }
        };

    let n_sector_clusters = a_hat_clusters.len();

    let mut myy_s = 0.0_f64;
    let mut myy_c = 0.0_f64;
    let mut myx_s = 0.0_f64;
    let mut myx_c = 0.0_f64;
    let mut mxx_s = 0.0_f64;
    let mut mxx_c = 0.0_f64;
    let mut makm_s = 0.0_f64;
    let mut makm_c = 0.0_f64;
    for i in 0..n_sector_clusters {
        let ay = a_y_clusters[i];
        let ax = a_x_clusters[i];
        let au = a_hat_clusters[i];
        let (s, err) = two_sum(myy_s, ay * ay);
        myy_s = s;
        myy_c += err;
        let (s, err) = two_sum(myx_s, ay * ax);
        myx_s = s;
        myx_c += err;
        let (s, err) = two_sum(mxx_s, ax * ax);
        mxx_s = s;
        mxx_c += err;
        let (s, err) = two_sum(makm_s, au * au);
        makm_s = s;
        makm_c += err;
    }

    let m_yy = myy_s + myy_c;
    let m_yx = myx_s + myx_c;
    let m_xx = mxx_s + mxx_c;
    let m_akm = makm_s + makm_c;

    // AKM SE, test, and Wald CI.
    let se_akm = m_akm.max(0.0).sqrt() / n_x.abs();
    let t_stat_akm = if se_akm > 0.0 {
        (beta_hat - config.beta0) / se_akm
    } else if beta_hat == config.beta0 {
        0.0
    } else {
        (beta_hat - config.beta0).signum() * f64::INFINITY
    };
    let p_value_akm = normal_two_sided_p(t_stat_akm);
    let z_crit = normal_quantile(1.0 - 0.5 * config.alpha)?;
    let ci_akm = ConfidenceSet::Bounded {
        lower: beta_hat - z_crit * se_akm,
        upper: beta_hat + z_crit * se_akm,
    };

    // AKM0 null-imposed test evaluated directly from cluster scores (avoids cancellation
    // in m_yy - (m_yx / m_xx) * m_yx when A^Y and A^X are nearly collinear).
    let mut mb0_s = 0.0_f64;
    let mut mb0_c = 0.0_f64;
    for i in 0..n_sector_clusters {
        let d = a_y_clusters[i] - config.beta0 * a_x_clusters[i];
        let (s, err) = two_sum(mb0_s, d * d);
        mb0_s = s;
        mb0_c += err;
    }
    let m_beta0 = (mb0_s + mb0_c).max(0.0);
    let sqrt_m0 = m_beta0.sqrt();
    let akm0_num = n_y - config.beta0 * n_x;
    let akm0_t = if sqrt_m0 > 0.0 {
        akm0_num / sqrt_m0
    } else if akm0_num == 0.0 {
        0.0
    } else {
        akm0_num.signum() * f64::INFINITY
    };
    let akm0_null_test = Akm0NullTest {
        beta0: config.beta0,
        se_at_beta0: sqrt_m0 / n_x.abs(),
        t_stat: akm0_t,
        p_value: normal_two_sided_p(akm0_t),
    };
    let first_stage_f_akm = if m_xx > 0.0 {
        (n_x * n_x) / m_xx
    } else {
        f64::INFINITY
    };

    let z2 = z_crit * z_crit;
    let a = n_x * n_x - z2 * m_xx;
    let b = n_x * n_y - z2 * m_yx;
    let c = n_y * n_y - z2 * m_yy;

    // Cancellation-free Cauchy-Schwarz gap: M_XX * M_YY - M_YX^2 >= 0 (streaming TwoSum).
    let cauchy_gap = if m_xx > 0.0 {
        let ratio = m_yx / m_xx;
        let mut gap_s = 0.0_f64;
        let mut gap_c = 0.0_f64;
        for (&ay, &ax) in a_y_clusters.iter().zip(a_x_clusters.iter()) {
            let d = ay - ratio * ax;
            let (s, err) = two_sum(gap_s, d * d);
            gap_s = s;
            gap_c += err;
        }
        (m_xx * (gap_s + gap_c)).max(0.0)
    } else {
        0.0
    };
    let discriminant = z2 * (n_x * n_x * m_akm - z2 * cauchy_gap);
    let ci_akm0 = solve_quadratic_inequality(a, b, c, discriminant);
    let se_akm0_effective = ci_akm0.effective_se(z_crit);

    // Conventional HC0 EHW, homoskedastic, and optional regional cluster baselines.
    let (se_homoskedastic, se_ehw, se_regional_cluster) = conventional_location_ses(
        e,
        b_p,
        &residuals,
        n_x,
        fwl.control_rank,
        DofCorrection::Hc0,
        data.region_clusters.as_deref(),
    )?;

    Ok(AkmResult {
        beta_hat,
        se_akm,
        t_stat_akm,
        p_value_akm,
        ci_akm,
        se_akm0_effective,
        akm0_null_test,
        ci_akm0,
        first_stage_f_akm,
        quadratic_coeffs: (a, b, c),
        discriminant,
        effective_shocks,
        sector_residuals,
        n_sector_clusters,
        se_ehw,
        se_homoskedastic,
        se_regional_cluster,
    })
}

/// Evaluates the AKM0 null-imposed test statistic and `p`-value at an arbitrary null value `beta0`
/// without re-running matrix factorizations.
pub fn akm0_test_at_null(
    n_y: f64,
    n_x: f64,
    m_yy: f64,
    m_yx: f64,
    m_xx: f64,
    beta0: f64,
) -> Result<Akm0NullTest> {
    if !n_y.is_finite()
        || !n_x.is_finite()
        || !m_yy.is_finite()
        || !m_yx.is_finite()
        || !m_xx.is_finite()
        || !beta0.is_finite()
    {
        return Err(BartikError::NonFiniteInput {
            context: "akm0_test_at_null",
            row: 0,
            col: 0,
        });
    }
    if m_yy < 0.0 || m_xx < 0.0 {
        return Err(BartikError::InvalidParameter {
            name: "m_yy, m_xx",
            reason: format!(
                "quadratic variance moments must be non-negative, got ({m_yy}, {m_xx})"
            ),
        });
    }

    // M(beta0) = M_YY - 2 * beta0 * M_YX + beta0^2 * M_XX >= 0.
    // Use stable completed-square form when m_xx > 0 to avoid catastrophic cancellation near minimum.
    let m_beta0 = if m_xx > 0.0 {
        let ratio = m_yx / m_xx;
        let shifted = beta0 - ratio;
        let min_val = (m_yy - ratio * m_yx).max(0.0);
        (min_val + m_xx * shifted * shifted).max(0.0)
    } else {
        (m_yy - 2.0 * beta0 * m_yx).max(0.0)
    };

    let sqrt_m = m_beta0.sqrt();
    let se_at_beta0 = if n_x != 0.0 {
        sqrt_m / n_x.abs()
    } else {
        f64::INFINITY
    };

    let num = n_y - beta0 * n_x;
    let t_stat = if sqrt_m > 0.0 {
        num / sqrt_m
    } else if num == 0.0 {
        0.0
    } else {
        num.signum() * f64::INFINITY
    };
    let p_value = normal_two_sided_p(t_stat);

    Ok(Akm0NullTest {
        beta0,
        se_at_beta0,
        t_stat,
        p_value,
    })
}
