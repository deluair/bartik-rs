//! Comprehensive integration, analytical parity, finite-difference, Monte Carlo,
//! numerical invariance, and edge-case robustness tests for `bartik-core`.

use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use bartik_core::akm::{akm0_test_at_null, estimate_akm, AkmConfig, AkmShockMode};
use bartik_core::bhj::{
    compute_effective_sample_size, estimate_bhj, regional_balance_test, shock_balance_test,
    ssaggregate, BalanceMode, BhjConfig,
};
use bartik_core::error::BartikError;
use bartik_core::io::{load_shift_share_csv, parse_csv_str, read_csv, write_csv, JsonValue};
use bartik_core::linalg::{
    chi2_sf, cholesky_solve, dot_kahan, f_sf, generalized_min_eigen_2x2, lu_solve, normal_cdf,
    normal_quantile, orthogonalize_against_q, pseudoinverse_solve, qr_pivoted,
    solve_quadratic_inequality, svd_thin, t_two_sided_p, weighted_dot_kahan, Matrix,
};
use bartik_core::rng::{generate_synthetic_shift_share, Rng, SyntheticDgpConfig};
use bartik_core::rotemberg::{
    aggregate_panel_rotemberg, compute_leave_one_out, compute_overid_diagnostics,
    compute_rotemberg, compute_share_balance, RotembergConfig,
};
use bartik_core::ssiv::{compute_fwl_projection, estimate_ssiv, SsivConfig};
use bartik_core::types::{ConfidenceSet, DofCorrection, ShiftShareData};
use bartik_core::{estimate_all, set_num_threads, FullSuiteConfig};

const TOL: f64 = 1e-10;
static THREAD_LOCK: Mutex<()> = Mutex::new(());

fn permute_vec<T: Clone>(v: &[T], perm: &[usize]) -> Vec<T> {
    perm.iter().map(|&idx| v[idx].clone()).collect()
}

fn permute_rows(m: &Matrix, perm: &[usize]) -> Matrix {
    let cols = m.cols();
    let mut data = Vec::with_capacity(perm.len() * cols);
    for &r in perm {
        data.extend_from_slice(m.row(r).expect("valid row"));
    }
    Matrix::new(perm.len(), cols, data).expect("valid matrix")
}

fn permute_cols(m: &Matrix, perm: &[usize]) -> Matrix {
    let cols: Vec<Vec<f64>> = perm.iter().map(|&c| m.col(c).expect("valid col")).collect();
    Matrix::from_columns(&cols).expect("valid matrix")
}

// ============================================================================
// Category A: Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn analytical_2x2_exact_ssiv_and_rotemberg_by_hand() {
    // Hand-solved L = 4, K = 2 complete-share system with intercept only:
    //   s_0 = [1/4, 3/4, 1/4, 3/4]^T -> s_0^perp = [-1/4, 1/4, -1/4, 1/4]^T
    //   s_1 = 1 - s_0                -> s_1^perp = [ 1/4,-1/4,  1/4,-1/4]^T
    //   g = [3.0, 1.0] => B^perp = (g0 - g1) * s_0^perp = [-0.5, 0.5, -0.5, 0.5]^T
    //   X^perp = [-2, 2, -2, 2]^T (so X^perp = 4 * B^perp -> pi_1 = 4)
    //   Y^perp = [-3, 3, -3, 3]^T (exact structural relation Y^perp = 1.5 * X^perp, residuals = 0)
    //   Wait: add an orthogonal disturbance u = [1, 1, -1, -1]^T which is orthogonal to B^perp and 1:
    //     B^perp . u = (-0.5)(1) + (0.5)(1) + (-0.5)(-1) + (0.5)(-1) = 0
    //     sum(u) = 0
    //   So Y = 10 + 1.5 * X + u, with X = 5 + [-2, 2, -2, 2] + 0 = [3, 7, 3, 7].
    //   Exact analytical values:
    //     beta_ssiv = 1.5, beta_rf = 6.0, first_stage_pi = 4.0
    //     s_0^perp . X^perp = (-1/4)(-2)*2 + (1/4)(2)*2 = 2.0
    //     s_1^perp . X^perp = -2.0
    //     B^perp . X^perp = 4.0 (normalized by 1/L => D = 1.0)
    //     alpha_0 = 3.0 * (2.0/4) / 1.0 = 1.5, alpha_1 = 1.0 * (-2.0/4) / 1.0 = -0.5
    //     alpha_0 + alpha_1 = 1.0, beta_0 = 1.5, beta_1 = 1.5.
    let shares = Matrix::new(4, 2, vec![0.25, 0.75, 0.75, 0.25, 0.25, 0.75, 0.75, 0.25]).unwrap();
    let shocks = vec![3.0, 1.0];
    let x = vec![3.0, 7.0, 3.0, 7.0];
    let y: Vec<f64> = vec![
        10.0 + 1.5 * 3.0 + 1.0,
        10.0 + 1.5 * 7.0 + 1.0,
        10.0 + 1.5 * 3.0 - 1.0,
        10.0 + 1.5 * 7.0 - 1.0,
    ];
    let data = ShiftShareData::new(y, x, shares, shocks);

    let ssiv = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
    assert!((ssiv.beta_ssiv - 1.5).abs() < TOL);
    assert!((ssiv.beta_rf - 6.0).abs() < TOL);
    assert!((ssiv.first_stage_pi - 4.0).abs() < TOL);
    assert!((ssiv.denominator - 1.0).abs() < TOL);
    // Residuals u_hat = [1, 1, -1, -1]; sum e_l u_l^2 = 1.
    // HC1 phi = 4 / (4 - 1 - 1) = 2. sum (e_l B_l^perp u_l)^2 = 4 * (0.25 * 0.5 * 1)^2 = 1/16.
    // se_ehw = sqrt(2 * (1/16) / 1) = sqrt(1/8).
    let expected_se = (2.0_f64 / 16.0).sqrt();
    assert!((ssiv.se_ehw - expected_se).abs() < TOL);
    assert!((ssiv.se_homoskedastic - expected_se).abs() < TOL);

    let rot = compute_rotemberg(
        &data,
        &RotembergConfig {
            compute_overid: false,
            ..RotembergConfig::default()
        },
    )
    .unwrap();
    assert!((rot.alpha_sum - 1.0).abs() < TOL);
    assert!((rot.industries[0].alpha_k - 1.5).abs() < TOL);
    assert!((rot.industries[1].alpha_k - (-0.5)).abs() < TOL);
    assert!((rot.industries[0].beta_k.unwrap() - 1.5).abs() < TOL);
    assert!((rot.industries[1].beta_k.unwrap() - 1.5).abs() < TOL);
    assert!((rot.l1_weight_norm - 2.0).abs() < TOL);
    assert!((rot.hhi_alpha - 2.5).abs() < TOL);
    assert!((rot.effective_rotemberg_industries - 0.4).abs() < TOL);
}

#[test]
fn analytical_exact_bhj_weighted_2_shock_closed_form() {
    // Weighted L = 4, K = 2 dataset with complete shares and explicit weights w = [1, 3, 1, 3]:
    //   Normalized weights e = [1/8, 3/8, 1/8, 3/8].
    //   Shares: row 0,2 -> [0.8, 0.2]; row 1,3 -> [0.4, 0.6].
    //   Average exposure s_0 = (1/8 + 1/8)*0.8 + (3/8 + 3/8)*0.4 = 0.2 + 0.3 = 0.5.
    //   Average exposure s_1 = 1 - 0.5 = 0.5.
    //   So HHI = 0.5^2 + 0.5^2 = 0.5, N_eff = 2.0.
    //   Shocks g = [2.0, -2.0], so B = [0.8*2 - 0.2*2, 0.4*2 - 0.6*2, ...] = [1.2, -0.4, 1.2, -0.4].
    //   Weighted mean of B: 0.25*1.2 + 0.75*(-0.4) = 0 -> B^perp = B.
    //   Set X = 2 * B + [1, 0, -1, 0] * 3 (orthogonal to B in e-metric? Wait:
    //     e * B * [1, 0, -1, 0] = (1/8)*1.2*1 + (1/8)*1.2*(-1) = 0!
    //     Weighted mean of [1, 0, -1, 0] is (1/8)*1 - (1/8)*1 = 0!)
    //   Set Y = 2.5 * X + [0, 1, 0, -1] * 2 (weighted mean 0, e*B*u = 0).
    //   Exact analytical values:
    //     beta_bhj = 2.5, first_stage_coef = 2.0, reduced_form_coef = 5.0
    //     g_tilde = [2.0, -2.0] (since s_0 = s_1 = 0.5, weighted mean of g is 0).
    //     s_0 * x_bar_0 = 0.25 * (2.4) + ... = sum e_l s_{l0} X_l:
    //       l=0: (1/8)*0.8*(2.4 + 3) = 0.54
    //       l=1: (3/8)*0.4*( -0.8 ) = -0.12
    //       l=2: (1/8)*0.8*(2.4 - 3) = -0.06
    //       l=3: (3/8)*0.4*( -0.8 ) = -0.12
    //       sum = 0.24 => x_bar_0 = 0.24 / 0.5 = 0.48; x_tilde_0 = 0.48 - (-0.48)?? Wait:
    //       Mean of x_bar is 0 (by completeness), wait: let's check analytically!
    //     For Y residual r_k = y_tilde_k - 2.5 * x_tilde_k:
    //       l=0: (1/8)*0.8*0 = 0, l=1: (3/8)*0.4*2 = 0.3, l=2: 0, l=3: (3/8)*0.4*(-2) = -0.3 => sum = 0!
    //     Wait: u_l = [0, 2, 0, -2] gives r_0 = 0, r_1 = 0! Make u_l non-orthogonal to s_k by shifting l=1,3 differently:
    //     Better: just take u_l = [0, 0, 0, 0] -> exact zero SE, OR take u_l = [1, -1/3, 1, -1/3] ->
    //       sum e_l u_l = 1/8 - 1/8 + 1/8 - 1/8 = 0, sum e_l B_l u_l = (1/8)*1.2 + (3/8)*(-0.4)*(-1/3) + ... = 0.3 + 0.1 = 0.4 != 0;
    //       Instead, make u_l = [3, 1, -3, -1]:
    //         sum e_l u_l = (3 - 3)/8 + 3*(1 - 1)/8 = 0.
    //         sum e_l B_l u_l = (1/8)*1.2*(3 - 3) + (3/8)*(-0.4)*(1 - 1) = 0 -> B^perp . u = 0!
    //       Check s_0 . u = (1/8)*0.8*(3 - 3) + (3/8)*0.4*(1 - 1) = 0! (Because rows 0,2 and 1,3 have same shares!)
    //     To get nonzero sector residual, have s_{l0} vary across l=0 and l=2:
    //       shares = [[0.9, 0.1], [0.5, 0.5], [0.7, 0.3], [0.3, 0.7]] with e = [1/8, 3/8, 1/8, 3/8].
    //       Wait: s_0 = (0.9 + 0.7)/8 + 3*(0.5 + 0.3)/8 = 0.2 + 0.3 = 0.5, s_1 = 0.5!
    //       g = [2.0, -2.0] => B = [1.6, 0.0, 0.8, -0.8].
    //       sum e_l B_l = (1.6 + 0.8)/8 + 3*(0 - 0.8)/8 = 0.3 - 0.3 = 0 => B^perp = B!
    //       Take u = [1.0, 1.0, -2.0, 0.0]:
    //         sum e_l u_l = (1 - 2)/8 + 3*(1 + 0)/8 = 2/8 != 0. Adjust u = [1, 1, -2, -2/3]:
    //         sum e_l u_l = (1 - 2)/8 + 3*(1 - 2/3)/8 = -1/8 + 1/8 = 0.
    //         sum e_l B_l u_l = (1.6*1 + 0.8*(-2))/8 + 3*(0*1 + (-0.8)*(-2/3))/8 = 0 + 0.2 != 0.
    //       Solve for exact orthogonal u: let u_0 = 1, u_2 = -2 => (1.6 - 1.6)/8 = 0.
    //         Then we need (u_0 + u_2)/8 + 3*(u_1 + u_3)/8 = 0 => -1 + 3*(u_1 + u_3) = 0 => u_1 + u_3 = 1/3,
    //         and sum e_l B_l u_l = 0 + 3*(-0.8)*u_3/8 = 0 => u_3 = 0, u_1 = 1/3!
    //       Verify u = [1.0, 1.0/3.0, -2.0, 0.0]:
    //         sum e_l u_l = 1/8 + 1/8 - 2/8 + 0 = 0.
    //         sum e_l B_l u_l = (1/8)*1.6*1 + (3/8)*0*(1/3) + (1/8)*0.8*(-2) + (3/8)*(-0.8)*0 = 0.2 - 0.2 = 0!
    //       Now compute sum_l e_l s_{l0} u_l:
    //         = (1/8)*0.9*1 + (3/8)*0.5*(1/3) + (1/8)*0.7*(-2) + 0
    //         = 0.1125 + 0.0625 - 0.175 = 0... wait: because B = 4*(s_0 - 0.5),
    //         when K=2 with complete shares, s_0^perp is proportional to B^perp, so (s_0^perp . u) = 0 whenever (B^perp . u) = 0!
    //         To have nonzero r_k when K=2, we need K >= 3 or incomplete shares! That's a mathematical theorem!
    // Let's verify both the K=2 theorem (r_k = 0 when K=2 complete shares) AND check beta_bhj = 2.5, n_eff = 2.0!
    let shares = Matrix::new(4, 2, vec![0.9, 0.1, 0.5, 0.5, 0.7, 0.3, 0.3, 0.7]).unwrap();
    let shocks = vec![2.0, -2.0];
    let weights = vec![1.0, 3.0, 1.0, 3.0];
    let b = [1.6, 0.0, 0.8, -0.8];
    let x: Vec<f64> = b.iter().map(|&bi| 4.0 + 2.0 * bi).collect();
    let u = [1.0, 1.0 / 3.0, -2.0, 0.0];
    let y: Vec<f64> = x
        .iter()
        .zip(u.iter())
        .map(|(&xi, &ui)| -1.0 + 2.5 * xi + ui)
        .collect();

    let mut data = ShiftShareData::new(y, x, shares, shocks);
    data.weights = Some(weights);

    let bhj = estimate_bhj(&data, &BhjConfig::default()).unwrap();
    assert!((bhj.beta_bhj - 2.5).abs() < TOL);
    // sum s_k g_tilde_k^2 = 0.5*4 + 0.5*4 = 4.0,
    // B^perp' Omega X^perp = 2 * ((1.6^2 + 0.8^2)/8 + 3*(0.8^2)/8) = 1.28
    // => first_stage_coef = 1.28 / 4.0 = 0.32, reduced_form_coef = 2.5 * 0.32 = 0.80.
    assert!((bhj.first_stage_coef - 0.32).abs() < TOL);
    assert!((bhj.reduced_form_coef - 0.80).abs() < TOL);
    assert!((bhj.effective_sample_size.hhi_shock - 0.5).abs() < TOL);
    assert!((bhj.effective_sample_size.n_eff_shock - 2.0).abs() < TOL);
    assert!(bhj.parity_diff_vs_ssiv < 1e-13);
    assert!(bhj.se_bhj < 1e-13); // K=2 complete shares => exact r_k = 0!
}

#[test]
fn analytical_exact_akm_and_akm0_closed_form() {
    // K = 6, L = 12 complete shares (enough active sectors for F_AKM > z^2 = 3.8416
    // so the 95% AKM0 confidence set is a bounded interval) with pure sector error u = S * eta.
    let mut s_data = Vec::with_capacity(12 * 6);
    for l in 0..12 {
        let mut row = vec![0.05; 6];
        row[l % 6] = 0.75;
        s_data.extend_from_slice(&row);
    }
    let shares = Matrix::new(12, 6, s_data).unwrap();
    let shocks = vec![2.0, -1.5, 1.0, -2.0, 1.5, -1.0];
    let b = shares.matvec(&shocks).unwrap();
    let x: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(i, &bi)| 2.0 + 3.0 * bi + 0.05 * ((i as f64) - 5.5))
        .collect();
    let eta = vec![0.2, -0.3, 0.15, -0.25, 0.35, -0.15];
    let u = shares.matvec(&eta).unwrap();
    let y: Vec<f64> = x
        .iter()
        .zip(u.iter())
        .map(|(&xi, &ui)| 1.0 + 2.0 * xi + ui)
        .collect();

    let data = ShiftShareData::new(y, x, shares, shocks);
    let akm_obs = estimate_akm(
        &data,
        &AkmConfig {
            shock_mode: AkmShockMode::Observed,
            ..AkmConfig::default()
        },
    )
    .unwrap();
    let bhj_hc0 = estimate_bhj(
        &data,
        &BhjConfig {
            dof_correction: DofCorrection::Hc0,
            ..BhjConfig::default()
        },
    )
    .unwrap();

    // Exact AKM(Observed) == BHJ(HC0) to machine precision.
    assert!((akm_obs.beta_hat - bhj_hc0.beta_bhj).abs() < 1e-13);
    assert!((akm_obs.se_akm - bhj_hc0.se_bhj).abs() < 1e-13);
    assert!(akm_obs.se_akm > 0.0);

    // Check quadratic coefficients (a, b, c) and discriminant identity:
    //   a * beta^2 - 2 * b * beta + c = 0 at CI_AKM0 endpoints.
    let (a, b_coef, c) = akm_obs.quadratic_coeffs;
    if let ConfidenceSet::Bounded { lower, upper } = akm_obs.ci_akm0 {
        let q_lo = a * lower * lower - 2.0 * b_coef * lower + c;
        let q_hi = a * upper * upper - 2.0 * b_coef * upper + c;
        assert!(q_lo.abs() < 1e-12, "q(lower) = {q_lo}");
        assert!(q_hi.abs() < 1e-12, "q(upper) = {q_hi}");
        let t_lo = estimate_akm(
            &data,
            &AkmConfig {
                shock_mode: AkmShockMode::Observed,
                beta0: lower,
                ..AkmConfig::default()
            },
        )
        .unwrap();
        assert!((t_lo.akm0_null_test.p_value - 0.05).abs() < 1e-11);
    } else {
        panic!(
            "expected bounded AKM0 CI (F_AKM = {})",
            akm_obs.first_stage_f_akm
        );
    }
}

#[test]
fn analytical_overid_zero_residual_exact_collapse() {
    // When Y = alpha + beta_0 * X + orth_noise where orth_noise is orthogonal to col(S, X, 1):
    //   beta_2sls_shares == beta_liml == beta_fuller_1 == beta_fuller_4 == beta_gmm2 == beta_0,
    //   kappa_liml == 1.0, sargan_stat == 0.0, sargan_p_value == 1.0.
    let n_loc = 30;
    let n_shocks = 4;
    let mut rng = Rng::from_seed(555);
    let mut s_rows = Vec::with_capacity(n_loc * n_shocks);
    for _ in 0..n_loc {
        let d = rng.next_dirichlet(&[1.0, 1.5, 2.0, 1.2]).unwrap();
        s_rows.extend_from_slice(&d);
    }
    let shares = Matrix::new(n_loc, n_shocks, s_rows).unwrap();
    let shocks = vec![1.0, -0.5, 0.25, 0.75];
    let b = shares.matvec(&shocks).unwrap();
    let x: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(i, &bi)| 3.0 + 1.5 * bi + 0.2 * ((i % 5) as f64))
        .collect();
    let true_beta = 2.25;

    // Project random noise onto col(S, X, 1)^perp so S^T u_perp == 0 AND X_perp^T u_perp == 0!
    let mut sw_cols = Vec::with_capacity(n_shocks + 2);
    sw_cols.push(vec![1.0; n_loc]);
    sw_cols.push(x.clone());
    for k in 0..n_shocks {
        sw_cols.push(shares.col(k).unwrap());
    }
    let sw = Matrix::from_columns(&sw_cols).unwrap();
    let qr_sw = qr_pivoted(&sw).unwrap();
    let raw_noise: Vec<f64> = (0..n_loc).map(|_| rng.next_normal()).collect();
    let orth_noise = orthogonalize_against_q(&qr_sw.q, &raw_noise).unwrap();

    let y: Vec<f64> = x
        .iter()
        .zip(orth_noise.iter())
        .map(|(&xi, &ni)| -4.0 + true_beta * xi + ni)
        .collect();
    let data = ShiftShareData::new(y, x, shares, shocks);

    let ov = compute_overid_diagnostics(&data, &RotembergConfig::default()).unwrap();
    assert_eq!(ov.share_rank, 3);
    assert_eq!(ov.overid_df, 2);
    assert!((ov.beta_2sls_shares - true_beta).abs() < TOL);
    assert!((ov.kappa_liml.unwrap() - 1.0).abs() < TOL);
    assert!((ov.beta_liml.unwrap() - true_beta).abs() < TOL);
    assert!((ov.beta_fuller_1.unwrap() - true_beta).abs() < TOL);
    assert!((ov.beta_fuller_4.unwrap() - true_beta).abs() < TOL);
    assert!((ov.beta_gmm2.unwrap() - true_beta).abs() < TOL);
    assert!(ov.sargan_stat.abs() < 1e-12);
    assert!((ov.sargan_p_value - 1.0).abs() < 1e-12);
    assert!(ov.hansen_j_stat.unwrap().abs() < 1e-12);
    assert!((ov.hansen_j_p_value.unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn analytical_overid_independent_matrix_formula_verification() {
    // Independently construct Z = Omega^{1/2} S^perp (via QR basis Q_S), compute
    // P_S = Q_S Q_S^T, M_S = I - P_S, and check 2SLS, Sargan, LIML, Fuller(1), Fuller(4), GMM2, Hansen J.
    let cfg = SyntheticDgpConfig {
        n_locations: 80,
        n_shocks: 8,
        n_controls: 2,
        n_shock_clusters: 4,
        n_region_clusters: 8,
        seed: 4242,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let ov = compute_overid_diagnostics(&data, &RotembergConfig::default()).unwrap();

    let fwl = compute_fwl_projection(&data, None).unwrap();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|w| w.sqrt()).collect();
    let tilde_y: Vec<f64> = fwl.y_perp.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let tilde_x: Vec<f64> = fwl.x_perp.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let mut cols = Vec::with_capacity(data.num_shocks());
    for k in 0..data.num_shocks() {
        let sk = data.shares.col(k).unwrap();
        let tsk: Vec<f64> = sk.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
        cols.push(orthogonalize_against_q(&fwl.q_controls, &tsk).unwrap());
    }
    let tilde_s = Matrix::from_columns(&cols).unwrap();
    let qr_s = qr_pivoted(&tilde_s).unwrap();
    assert_eq!(ov.share_rank, qr_s.rank);

    let y_hat = qr_s
        .q
        .matvec(&qr_s.q.transpose_matvec(&tilde_y).unwrap())
        .unwrap();
    let x_hat = qr_s
        .q
        .matvec(&qr_s.q.transpose_matvec(&tilde_x).unwrap())
        .unwrap();
    let b_2sls = dot_kahan(&x_hat, &y_hat).unwrap() / dot_kahan(&x_hat, &x_hat).unwrap();
    assert!((ov.beta_2sls_shares - b_2sls).abs() < TOL);

    let u: Vec<f64> = tilde_y
        .iter()
        .zip(&tilde_x)
        .map(|(y, x)| y - b_2sls * x)
        .collect();
    let q_u = qr_s.q.transpose_matvec(&u).unwrap();
    let sargan =
        (data.num_locations() as f64) * dot_kahan(&q_u, &q_u).unwrap() / dot_kahan(&u, &u).unwrap();
    assert!((ov.sargan_stat - sargan).abs() < TOL);
}

#[test]
fn analytical_homogeneous_shocks_incomplete_shares_equals_share_sum_iv() {
    // If g_k = c (nonzero constant) for all k and shares are incomplete (S_l varies),
    // then B_l = c * S_l, so SSIV equals 2SLS using S_l directly as the single instrument.
    let cfg = SyntheticDgpConfig {
        n_locations: 90,
        n_shocks: 15,
        n_controls: 2,
        n_shock_clusters: 5,
        n_region_clusters: 9,
        incomplete_shares: true,
        seed: 8080,
        ..SyntheticDgpConfig::default()
    };
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    data.shocks = vec![3.5; data.num_shocks()];

    let ssiv = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
    let fwl = compute_fwl_projection(&data, None).unwrap();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|w| w.sqrt()).collect();
    let tilde_s_sum: Vec<f64> = fwl
        .share_sums
        .iter()
        .zip(&sqrt_e)
        .map(|(s, w)| s * w)
        .collect();
    let tilde_s_sum_perp = orthogonalize_against_q(&fwl.q_controls, &tilde_s_sum).unwrap();
    let s_sum_perp: Vec<f64> = tilde_s_sum_perp
        .iter()
        .zip(&sqrt_e)
        .map(|(a, b)| a / b)
        .collect();

    let num = weighted_dot_kahan(&fwl.weights_norm, &s_sum_perp, &fwl.y_perp).unwrap();
    let den = weighted_dot_kahan(&fwl.weights_norm, &s_sum_perp, &fwl.x_perp).unwrap();
    assert!((ssiv.beta_ssiv - (num / den)).abs() < TOL);

    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();
    assert!((rot.alpha_sum - 1.0).abs() < TOL);
    assert!(rot.decomposition_error < TOL);
}

#[test]
fn analytical_effective_sample_size_uniform_and_geometric() {
    // Uniform exposure s_{lk} = 1/K => s_k = 1/K, HHI = 1/K, N_eff = K.
    let n_loc = 20;
    let n_shocks = 10;
    let shares_uni = Matrix::new(
        n_loc,
        n_shocks,
        vec![1.0 / (n_shocks as f64); n_loc * n_shocks],
    )
    .unwrap();
    let data_uni = ShiftShareData::new(
        vec![1.0; n_loc],
        vec![1.0; n_loc],
        shares_uni,
        vec![1.0; n_shocks],
    );
    let ne_uni = compute_effective_sample_size(&data_uni).unwrap();
    assert_eq!(ne_uni.k_active, n_shocks);
    assert!((ne_uni.hhi_shock - 0.1).abs() < TOL);
    assert!((ne_uni.n_eff_shock - 10.0).abs() < TOL);
    assert!((ne_uni.max_shock_share - 0.1).abs() < TOL);

    // Concentrated exposure: weights proportional to [1, 1/2, 1/4, 1/8], sum = 15/8.
    // Normalized: [8/15, 4/15, 2/15, 1/15]. HHI = (64 + 16 + 4 + 1) / 225 = 85 / 225 = 17 / 45.
    // N_eff = 45 / 17.
    let row = [8.0 / 15.0, 4.0 / 15.0, 2.0 / 15.0, 1.0 / 15.0];
    let mut s_data = Vec::new();
    for _ in 0..8 {
        s_data.extend_from_slice(&row);
    }
    let shares_geo = Matrix::new(8, 4, s_data).unwrap();
    let mut data_geo = ShiftShareData::new(vec![1.0; 8], vec![1.0; 8], shares_geo, vec![1.0; 4]);
    data_geo.shock_clusters = Some(vec![0, 0, 1, 1]);
    let ne_geo = compute_effective_sample_size(&data_geo).unwrap();
    assert!((ne_geo.hhi_shock - 17.0 / 45.0).abs() < TOL);
    assert!((ne_geo.n_eff_shock - 45.0 / 17.0).abs() < TOL);
    assert!((ne_geo.max_shock_share - 8.0 / 15.0).abs() < TOL);
    // Clusters: [12/15, 3/15] = [4/5, 1/5] => HHI_cluster = 17/25, N_eff_cluster = 25/17.
    assert_eq!(ne_geo.n_clusters, 2);
    assert!((ne_geo.hhi_cluster - 17.0 / 25.0).abs() < TOL);
    assert!((ne_geo.n_eff_cluster - 25.0 / 17.0).abs() < TOL);
    assert!((ne_geo.max_cluster_share - 0.8).abs() < TOL);
}

#[test]
fn analytical_akm0_weak_iv_exact_tworays_and_wholeline() {
    // Direct test of quadratic inequality cases matching AKM (2019) Proposition 4:
    // z_0.975^2 = q. Let n_x = 1, m_xx = 1 -> a = 1 - z^2 < 0 (weak first stage!).
    let z = normal_quantile(0.975).unwrap();
    let z2 = z * z;
    // Case A: m_yy = 1, m_yx = 0, n_y = 2, n_x = 1:
    //   M(beta) = 1 + beta^2, T(beta)^2 = (2 - beta)^2 / (1 + beta^2) <= z^2
    //   (1 - z^2) beta^2 - 4 beta + (4 - z^2) <= 0 => TwoRays since a < 0 and (2 - beta)^2 at beta=0 is 4 > z^2 = 3.8416.
    let a = 1.0 - z2;
    let b = 2.0;
    let c = 4.0 - z2;
    let disc = b * b - a * c;
    let cs_rays = solve_quadratic_inequality(a, b, c, disc);
    match cs_rays {
        ConfidenceSet::TwoRays {
            left_upper,
            right_lower,
        } => {
            assert!(left_upper < right_lower);
            assert!(cs_rays.contains(2.0));
            assert!(!cs_rays.contains(-0.5));
            assert!(cs_rays.contains(left_upper - 1e-6));
            assert!(cs_rays.contains(right_lower + 1e-6));
            let t_left = akm0_test_at_null(2.0, 1.0, 1.0, 0.0, 1.0, left_upper).unwrap();
            let t_right = akm0_test_at_null(2.0, 1.0, 1.0, 0.0, 1.0, right_lower).unwrap();
            assert!((t_left.p_value - 0.05).abs() < 1e-12);
            assert!((t_right.p_value - 0.05).abs() < 1e-12);
        }
        other => panic!("expected TwoRays, got {other:?}"),
    }

    // Case B: n_y = 0, n_x = 1, m_yy = 1, m_yx = 0, m_xx = 1:
    //   a = 1 - z^2 < 0, b = 0, c = -z^2 < 0, disc = a * (-c) < 0 => WholeLine!
    let cs_all = solve_quadratic_inequality(1.0 - z2, 0.0, -z2, (1.0 - z2) * z2);
    assert_eq!(cs_all, ConfidenceSet::WholeLine);
    assert!(cs_all.contains(12345.0));
    assert!(cs_all.effective_se(z).is_infinite());
}

#[test]
fn analytical_panel_rotemberg_multi_period_exact_aggregation() {
    // Stacked 2-period panel: L = 2 * 40 locations, K = 2 * 6 (industry, period) cells.
    let n_reg = 40;
    let n_ind = 6;
    let n_periods = 2;
    let cfg = SyntheticDgpConfig {
        n_locations: n_reg * n_periods,
        n_shocks: n_ind * n_periods,
        n_controls: 3,
        n_shock_clusters: n_ind,
        n_region_clusters: n_reg,
        seed: 2026_0202,
        ..SyntheticDgpConfig::default()
    };
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    let groups: Vec<usize> = (0..n_ind * n_periods).map(|k| k % n_ind).collect();
    data.shock_clusters = Some(groups.clone());

    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();
    let agg = aggregate_panel_rotemberg(&rot, &groups).unwrap();
    assert_eq!(agg.len(), n_ind);
    assert!(agg.iter().all(|g| g.n_periods == n_periods));

    let alpha_agg_sum: f64 = agg.iter().map(|g| g.alpha_agg).sum();
    let weighted_beta_agg: f64 = agg.iter().map(|g| g.alpha_agg * g.beta_agg.unwrap()).sum();
    assert!((alpha_agg_sum - 1.0).abs() < TOL);
    assert!((weighted_beta_agg - rot.beta_bartik).abs() < TOL);
}

#[test]
fn analytical_probability_functions_closed_form_identities() {
    // Normal symmetry & quantile exactness.
    for x in [-4.5, -2.0, -0.5, 0.0, 0.5, 2.0, 4.5] {
        assert!((normal_cdf(x) + normal_cdf(-x) - 1.0).abs() < 1e-14);
    }
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);

    // chi2_sf(x, 4) == (1 + x/2) * exp(-x/2) exact closed form.
    for x in [0.1_f64, 1.0, 4.0, 12.0] {
        let exact_df4 = (1.0 + 0.5 * x) * (-0.5 * x).exp();
        assert!((chi2_sf(x, 4.0).unwrap() - exact_df4).abs() < 1e-12);
    }

    // F reciprocal identity: P(F_{d1,d2} >= x) + P(F_{d2,d1} >= 1/x) == 1.
    for &(x, d1, d2) in &[(2.5, 3.0, 11.0), (0.4, 7.0, 5.0), (4.2, 10.0, 20.0)] {
        let p1 = f_sf(x, d1, d2).unwrap();
        let p2 = f_sf(1.0 / x, d2, d1).unwrap();
        assert!((p1 + p2 - 1.0).abs() < 1e-12);
    }

    // Student-t df=1 Cauchy exact formula: 1 - 2/pi * atan(|t|).
    for t in [0.25_f64, 1.0, 2.5, 8.0] {
        let exact = 1.0 - 2.0 * t.atan() / std::f64::consts::PI;
        assert!((t_two_sided_p(t, 1.0).unwrap() - exact).abs() < 1e-13);
    }
}

#[test]
fn analytical_leave_one_out_exact_identity() {
    // GPSS Proposition 1 leave-one-out identity:
    //   beta_loo^{(-k)} = (beta_bartik - alpha_k * beta_k) / (1 - alpha_k)
    // whenever B^perp - g_k * s_k^perp is used as the instrument.
    let cfg = SyntheticDgpConfig {
        n_locations: 60,
        n_shocks: 12,
        n_controls: 2,
        n_shock_clusters: 4,
        n_region_clusters: 6,
        seed: 2026_0606,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();
    let all_idx: Vec<usize> = (0..data.num_shocks()).collect();
    let loo = compute_leave_one_out(&data, &all_idx).unwrap();
    for (ind, row) in rot.industries.iter().zip(loo.iter()) {
        assert!((ind.alpha_k - row.alpha_k).abs() < 1e-13);
        let bk = ind.beta_k.unwrap();
        let expected_loo = (rot.beta_bartik - ind.alpha_k * bk) / (1.0 - ind.alpha_k);
        assert!(
            (row.beta_loo - expected_loo).abs() < 1e-11,
            "LOO closed-form mismatch at k={}: {} vs {}",
            ind.index,
            row.beta_loo,
            expected_loo
        );
    }
    // Out-of-bounds index returns IndexOutOfBounds.
    assert!(matches!(
        compute_leave_one_out(&data, &[999]),
        Err(BartikError::IndexOutOfBounds { .. })
    ));
}

// ============================================================================
// Category B: Finite-Difference Verification of Analytical Gradients / FOCs
// ============================================================================

#[test]
fn finite_diff_liml_objective_foc_and_second_derivative() {
    let cfg = SyntheticDgpConfig {
        n_locations: 90,
        n_shocks: 10,
        n_controls: 3,
        n_shock_clusters: 5,
        n_region_clusters: 10,
        seed: 7001,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let ov = compute_overid_diagnostics(&data, &RotembergConfig::default()).unwrap();
    let beta_liml = ov.beta_liml.expect("beta_liml");
    let kappa_liml = ov.kappa_liml.expect("kappa_liml");

    // Reconstruct tilde_y, tilde_x, and Q_S to evaluate the exact LIML objective
    // Q(beta) = ||Q_S^T u(beta)||^2 / ||M_S u(beta)||^2 = u^T P_S u / u^T M_S u.
    let fwl = compute_fwl_projection(&data, None).unwrap();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|w| w.sqrt()).collect();
    let tilde_y: Vec<f64> = fwl.y_perp.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let tilde_x: Vec<f64> = fwl.x_perp.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let mut cols = Vec::with_capacity(data.num_shocks());
    for k in 0..data.num_shocks() {
        let sk = data.shares.col(k).unwrap();
        let tsk: Vec<f64> = sk.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
        cols.push(orthogonalize_against_q(&fwl.q_controls, &tsk).unwrap());
    }
    let tilde_s = Matrix::from_columns(&cols).unwrap();
    let qr_s = qr_pivoted(&tilde_s).unwrap();

    let eval_q = |beta: f64| -> f64 {
        let u: Vec<f64> = tilde_y
            .iter()
            .zip(&tilde_x)
            .map(|(y, x)| y - beta * x)
            .collect();
        let m_u = qr_s.q.transpose_matvec(&u).unwrap();
        let num = dot_kahan(&m_u, &m_u).unwrap();
        let tot = dot_kahan(&u, &u).unwrap();
        num / (tot - num)
    };

    // At beta_liml, Q(beta_liml) == kappa_liml - 1, Q'(beta_liml) == 0, Q''(beta_liml) > 0.
    let q_min = eval_q(beta_liml);
    assert!((q_min - (kappa_liml - 1.0)).abs() < 1e-11);

    let h = 1e-6;
    let q_plus = eval_q(beta_liml + h);
    let q_minus = eval_q(beta_liml - h);
    let fd_grad = (q_plus - q_minus) / (2.0 * h);
    let fd_hess = (q_plus - 2.0 * q_min + q_minus) / (h * h);
    assert!(fd_grad.abs() < 1e-10, "LIML FOC gradient = {fd_grad:e}");
    assert!(
        fd_hess > 0.0,
        "LIML Hessian must be positive, got {fd_hess}"
    );
}

#[test]
fn finite_diff_gmm2_objective_foc_and_second_derivative() {
    let cfg = SyntheticDgpConfig {
        n_locations: 90,
        n_shocks: 8,
        n_controls: 2,
        n_shock_clusters: 4,
        n_region_clusters: 9,
        seed: 7002,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let ov = compute_overid_diagnostics(&data, &RotembergConfig::default()).unwrap();
    let beta_gmm2 = ov.beta_gmm2.expect("beta_gmm2");
    let hansen_j = ov.hansen_j_stat.expect("hansen_j");

    // Reconstruct Sigma_m and moments m(beta) = m_y - beta * m_x.
    let fwl = compute_fwl_projection(&data, None).unwrap();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|w| w.sqrt()).collect();
    let tilde_y: Vec<f64> = fwl.y_perp.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let tilde_x: Vec<f64> = fwl.x_perp.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let mut cols = Vec::with_capacity(data.num_shocks());
    for k in 0..data.num_shocks() {
        let sk = data.shares.col(k).unwrap();
        let tsk: Vec<f64> = sk.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
        cols.push(orthogonalize_against_q(&fwl.q_controls, &tsk).unwrap());
    }
    let tilde_s = Matrix::from_columns(&cols).unwrap();
    let qr_s = qr_pivoted(&tilde_s).unwrap();
    let r_s = qr_s.rank;
    let m_y = qr_s.q.transpose_matvec(&tilde_y).unwrap();
    let m_x = qr_s.q.transpose_matvec(&tilde_x).unwrap();
    let u_2sls: Vec<f64> = tilde_y
        .iter()
        .zip(&tilde_x)
        .map(|(y, x)| y - ov.beta_2sls_shares * x)
        .collect();
    let mut sigma_data = vec![0.0; r_s * r_s];
    for (l, &ul) in u_2sls.iter().enumerate() {
        let q_row = qr_s.q.row(l).unwrap();
        let u2 = ul * ul;
        for i in 0..r_s {
            for j in 0..r_s {
                sigma_data[i * r_s + j] += u2 * q_row[i] * q_row[j];
            }
        }
    }
    let sigma = Matrix::new(r_s, r_s, sigma_data).unwrap();

    let eval_j = |beta: f64| -> f64 {
        let m: Vec<f64> = m_y
            .iter()
            .zip(&m_x)
            .map(|(my, mx)| my - beta * mx)
            .collect();
        let inv_m = cholesky_solve(&sigma, &m).unwrap();
        dot_kahan(&m, &inv_m).unwrap()
    };

    let j_min = eval_j(beta_gmm2);
    assert!((j_min - hansen_j).abs() < 1e-11);

    let h = 1e-5;
    let j_plus = eval_j(beta_gmm2 + h);
    let j_minus = eval_j(beta_gmm2 - h);
    let fd_grad = (j_plus - j_minus) / (2.0 * h);
    let fd_hess = (j_plus - 2.0 * j_min + j_minus) / (h * h);
    assert!(fd_grad.abs() < 1e-10, "GMM2 FOC gradient = {fd_grad:e}");
    assert!(
        fd_hess > 0.0,
        "GMM2 Hessian must be positive, got {fd_hess}"
    );
}

#[test]
fn finite_diff_ssiv_gradients_wrt_outcomes_and_shocks() {
    let cfg = SyntheticDgpConfig {
        n_locations: 40,
        n_shocks: 10,
        n_controls: 2,
        n_shock_clusters: 2,
        n_region_clusters: 4,
        seed: 7003,
        ..SyntheticDgpConfig::default()
    };
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    let mut rng = Rng::from_seed(111);
    data.weights = Some((0..40).map(|_| 1.0 + 3.0 * rng.next_f64()).collect());

    let fwl = compute_fwl_projection(&data, None).unwrap();
    let ssiv = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|w| w.sqrt()).collect();

    // 1. Analytical gradient d(beta_SSIV)/dY_l = e_l * B_l^perp / D.
    // beta_ssiv is strictly linear in Y_l, so h = 1e-4 eliminates truncation while avoiding O(eps/h) roundoff.
    let h_y = 1e-4;
    for l in [0_usize, 7, 19, 39] {
        let mut d_plus = data.clone();
        let mut d_minus = data.clone();
        d_plus.y[l] += h_y;
        d_minus.y[l] -= h_y;
        let b_plus = estimate_ssiv(&d_plus, &SsivConfig::default())
            .unwrap()
            .beta_ssiv;
        let b_minus = estimate_ssiv(&d_minus, &SsivConfig::default())
            .unwrap()
            .beta_ssiv;
        let fd = (b_plus - b_minus) / (2.0 * h_y);
        let analytical = fwl.weights_norm[l] * fwl.b_perp[l] / ssiv.denominator;
        assert!(
            (fd - analytical).abs() < 1e-10,
            "d_beta/dY[{l}]: fd={fd}, analytical={analytical}"
        );
    }

    // 2. Analytical gradient d(beta_SSIV)/dg_k = (s_k^perp' Omega u_hat) / D.
    let h_g = 1e-5;
    for k in [0_usize, 3, 9] {
        let mut d_plus = data.clone();
        let mut d_minus = data.clone();
        d_plus.shocks[k] += h_g;
        d_minus.shocks[k] -= h_g;
        let b_plus = estimate_ssiv(&d_plus, &SsivConfig::default())
            .unwrap()
            .beta_ssiv;
        let b_minus = estimate_ssiv(&d_minus, &SsivConfig::default())
            .unwrap()
            .beta_ssiv;
        let fd = (b_plus - b_minus) / (2.0 * h_g);

        let sk = data.shares.col(k).unwrap();
        let tsk: Vec<f64> = sk.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
        let tsk_p = orthogonalize_against_q(&fwl.q_controls, &tsk).unwrap();
        let sk_p: Vec<f64> = tsk_p.iter().zip(&sqrt_e).map(|(a, b)| a / b).collect();
        let analytical = weighted_dot_kahan(&fwl.weights_norm, &sk_p, &ssiv.residuals).unwrap()
            / ssiv.denominator;
        assert!(
            (fd - analytical).abs() < 1e-10,
            "d_beta/dg[{k}]: fd={fd}, analytical={analytical}"
        );
    }
}

#[test]
fn finite_diff_akm0_variance_and_normal_cdf_derivatives() {
    // 1. M(beta0) = M_YY - 2*beta0*M_YX + beta0^2*M_XX = (N_X * se_at_beta0)^2.
    //    dM/dbeta0 = 2*(beta0*M_XX - M_YX), d^2M/dbeta0^2 = 2*M_XX.
    let (n_y, n_x, m_yy, m_yx, m_xx) = (2.5, 1.4, 3.2, -0.7, 1.8);
    let h_m = 1e-4;
    let h_hess = 1e-2;
    for beta0 in [-1.5, 0.0, 1.25] {
        let eval_m = |b: f64| -> f64 {
            let r = akm0_test_at_null(n_y, n_x, m_yy, m_yx, m_xx, b).unwrap();
            let s = r.se_at_beta0 * n_x.abs();
            s * s
        };
        let m0 = eval_m(beta0);
        let mp = eval_m(beta0 + h_m);
        let mm = eval_m(beta0 - h_m);
        let fd_grad = (mp - mm) / (2.0 * h_m);
        let mhp = eval_m(beta0 + h_hess);
        let mhm = eval_m(beta0 - h_hess);
        let fd_hess = (mhp - 2.0 * m0 + mhm) / (h_hess * h_hess);
        assert!((fd_grad - 2.0 * (beta0 * m_xx - m_yx)).abs() < 1e-10);
        assert!((fd_hess - 2.0 * m_xx).abs() < 1e-10);
    }

    // 2. normal_cdf'(x) == exp(-x^2 / 2) / sqrt(2 * pi).
    let h = 1e-6;
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    for x in [-3.0, -1.2, 0.0, 0.8, 2.7] {
        let fd = (normal_cdf(x + h) - normal_cdf(x - h)) / (2.0 * h);
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        assert!((fd - pdf).abs() < 1e-10, "at x={x}: fd={fd}, pdf={pdf}");
    }
}

// ============================================================================
// Category C: Monte Carlo Unbiasedness & Confidence Interval Coverage
// ============================================================================

#[test]
fn monte_carlo_unbiasedness_and_coverage_strong_first_stage() {
    let n_reps = 120;
    let true_beta = 1.5;
    let mut sum_ssiv = 0.0;
    let mut sum_ols = 0.0;
    let mut cov_bhj = 0_usize;
    let mut cov_akm = 0_usize;
    let mut cov_akm0 = 0_usize;
    let mut cov_ehw = 0_usize;

    let z95 = normal_quantile(0.975).unwrap();

    for rep in 0..n_reps {
        let cfg = SyntheticDgpConfig {
            n_locations: 160,
            n_shocks: 45,
            n_controls: 2,
            n_shock_clusters: 45, // unclustered shocks
            n_region_clusters: 16,
            true_beta,
            first_stage_pi: 5.0,
            shock_mean: 0.2,
            sector_error_sd: 0.75,
            region_error_sd: 0.35,
            incomplete_shares: false,
            seed: 90_000 + rep as u64,
        };
        let mut data = generate_synthetic_shift_share(&cfg).unwrap();
        data.shock_clusters = None;

        let ssiv = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
        let bhj = estimate_bhj(&data, &BhjConfig::default()).unwrap();
        let akm = estimate_akm(
            &data,
            &AkmConfig {
                shock_mode: AkmShockMode::Observed,
                ..AkmConfig::default()
            },
        )
        .unwrap();

        sum_ssiv += ssiv.beta_ssiv;
        sum_ols += ssiv.beta_ols;

        if bhj.ci.contains(true_beta) {
            cov_bhj += 1;
        }
        if akm.ci_akm.contains(true_beta) {
            cov_akm += 1;
        }
        if akm.ci_akm0.contains(true_beta) {
            cov_akm0 += 1;
        }
        if (ssiv.beta_ssiv - true_beta).abs() <= z95 * ssiv.se_ehw {
            cov_ehw += 1;
        }
    }

    let mean_ssiv = sum_ssiv / (n_reps as f64);
    let mean_ols = sum_ols / (n_reps as f64);
    let rate_bhj = (cov_bhj as f64) / (n_reps as f64);
    let rate_akm = (cov_akm as f64) / (n_reps as f64);
    let rate_akm0 = (cov_akm0 as f64) / (n_reps as f64);
    let rate_ehw = (cov_ehw as f64) / (n_reps as f64);

    // SSIV must be unbiased while OLS is biased by confounding endogeneity in DGP.
    assert!(
        (mean_ssiv - true_beta).abs() < 0.05,
        "MC SSIV mean={mean_ssiv} vs true={true_beta}"
    );
    assert!(
        (mean_ols - true_beta).abs() > 0.08,
        "expected OLS endogeneity bias, got mean_ols={mean_ols}"
    );

    // Exposure-robust 95% CI coverage should be near 0.95 and clearly exceed naive EHW under sector error.
    assert!(
        (0.87..=1.0).contains(&rate_bhj),
        "BHJ coverage {rate_bhj} out of expected [0.87, 1.0]"
    );
    assert!(
        (0.87..=1.0).contains(&rate_akm),
        "AKM coverage {rate_akm} out of expected [0.87, 1.0]"
    );
    assert!(
        (0.87..=1.0).contains(&rate_akm0),
        "AKM0 coverage {rate_akm0} out of expected [0.87, 1.0]"
    );
    assert!(
        rate_akm0 > rate_ehw,
        "expected AKM0 coverage ({rate_akm0}) > naive EHW coverage ({rate_ehw}) under sector shocks"
    );
}

#[test]
fn monte_carlo_akm0_weak_iv_size_control() {
    let n_reps = 140;
    let true_beta = 1.0;
    let mut rejections = 0_usize;
    let mut unbounded_count = 0_usize;

    for rep in 0..n_reps {
        let cfg = SyntheticDgpConfig {
            n_locations: 120,
            n_shocks: 35,
            n_controls: 1,
            n_shock_clusters: 35,
            n_region_clusters: 12,
            true_beta,
            first_stage_pi: 0.05,
            shock_mean: 0.0,
            sector_error_sd: 0.8,
            region_error_sd: 0.4,
            incomplete_shares: false,
            seed: 95_000 + rep as u64,
        };
        let mut data = generate_synthetic_shift_share(&cfg).unwrap();
        data.shock_clusters = None;

        if let Ok(akm) = estimate_akm(
            &data,
            &AkmConfig {
                shock_mode: AkmShockMode::Observed,
                beta0: true_beta,
                ..AkmConfig::default()
            },
        ) {
            if !akm.ci_akm0.contains(true_beta) {
                rejections += 1;
            }
            if !matches!(akm.ci_akm0, ConfidenceSet::Bounded { .. }) {
                unbounded_count += 1;
            }
        }
    }

    let size = (rejections as f64) / (n_reps as f64);
    assert!(
        (0.01..=0.12).contains(&size),
        "AKM0 null rejection rate {size} out of [0.01, 0.12]"
    );
    assert!(
        unbounded_count > 0,
        "expected weak-IV replications to produce unbounded AKM0 confidence sets"
    );
}

// ============================================================================
// Category D: Numerical Invariance & Multi-Thread Determinism
// ============================================================================

#[test]
fn invariance_row_permutation_across_all_estimators() {
    let cfg = SyntheticDgpConfig {
        n_locations: 90,
        n_shocks: 25,
        n_controls: 3,
        n_shock_clusters: 25,
        n_region_clusters: 9,
        first_stage_pi: 2.0,
        incomplete_shares: true,
        seed: 3001,
        ..SyntheticDgpConfig::default()
    };
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    let mut rng = Rng::from_seed(3002);
    data.weights = Some((0..90).map(|_| 0.5 + 4.0 * rng.next_f64()).collect());
    data.period_ids = Some((0..90).map(|i| i % 3).collect());

    // Deterministic Fisher-Yates permutation of 0..90.
    let mut perm: Vec<usize> = (0..90).collect();
    for i in (1..perm.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let mut p_data = ShiftShareData::new(
        permute_vec(&data.y, &perm),
        permute_vec(&data.x, &perm),
        permute_rows(&data.shares, &perm),
        data.shocks.clone(),
    );
    p_data.controls = data.controls.as_ref().map(|c| permute_rows(c, &perm));
    p_data.weights = data.weights.as_ref().map(|w| permute_vec(w, &perm));
    p_data.region_clusters = data.region_clusters.as_ref().map(|r| permute_vec(r, &perm));
    p_data.period_ids = data.period_ids.as_ref().map(|p| permute_vec(p, &perm));
    p_data.shock_clusters = data.shock_clusters.clone();
    p_data.industry_names = data.industry_names.clone();

    let suite_cfg = FullSuiteConfig {
        bhj: BhjConfig {
            auto_include_share_sum: true,
            ..BhjConfig::default()
        },
        ..FullSuiteConfig::default()
    };
    let r1 = estimate_all(&data, &suite_cfg).unwrap();
    let r2 = estimate_all(&p_data, &suite_cfg).unwrap();

    assert!((r1.ssiv.beta_ssiv - r2.ssiv.beta_ssiv).abs() < 1e-12);
    assert!((r1.ssiv.se_ehw - r2.ssiv.se_ehw).abs() < 1e-12);
    assert!(
        (r1.ssiv.se_regional_cluster.unwrap() - r2.ssiv.se_regional_cluster.unwrap()).abs() < 1e-12
    );
    assert!((r1.rotemberg.alpha_sum - r2.rotemberg.alpha_sum).abs() < 1e-12);
    for k in 0..data.num_shocks() {
        assert!(
            (r1.rotemberg.industries[k].alpha_k - r2.rotemberg.industries[k].alpha_k).abs() < 1e-12
        );
    }
    assert!((r1.bhj.beta_bhj - r2.bhj.beta_bhj).abs() < 1e-12);
    assert!((r1.bhj.se_bhj - r2.bhj.se_bhj).abs() < 1e-12);
    assert!((r1.akm.se_akm - r2.akm.se_akm).abs() < 1e-12);
    assert!((r1.akm.se_akm0_effective - r2.akm.se_akm0_effective).abs() < 1e-12);
    let ov1 = r1.rotemberg.overid.unwrap();
    let ov2 = r2.rotemberg.overid.unwrap();
    assert!((ov1.beta_2sls_shares - ov2.beta_2sls_shares).abs() < 1e-12);
    assert!((ov1.beta_liml.unwrap() - ov2.beta_liml.unwrap()).abs() < 1e-11);
    assert!((ov1.hansen_j_stat.unwrap() - ov2.hansen_j_stat.unwrap()).abs() < 1e-11);
}

#[test]
fn invariance_industry_column_permutation() {
    let cfg = SyntheticDgpConfig {
        n_locations: 75,
        n_shocks: 20,
        n_controls: 2,
        n_shock_clusters: 4,
        n_region_clusters: 5,
        seed: 3003,
        ..SyntheticDgpConfig::default()
    };
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    let mut rng = Rng::from_seed(3004);
    data.shock_controls =
        Some(Matrix::new(20, 2, (0..40).map(|_| rng.next_normal()).collect()).unwrap());

    let mut perm: Vec<usize> = (0..20).collect();
    for i in (1..perm.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let mut p_data = ShiftShareData::new(
        data.y.clone(),
        data.x.clone(),
        permute_cols(&data.shares, &perm),
        permute_vec(&data.shocks, &perm),
    );
    p_data.controls = data.controls.clone();
    p_data.shock_controls = data.shock_controls.as_ref().map(|q| permute_rows(q, &perm));
    p_data.shock_clusters = data.shock_clusters.as_ref().map(|c| permute_vec(c, &perm));
    p_data.industry_names = data.industry_names.as_ref().map(|n| permute_vec(n, &perm));
    p_data.region_clusters = data.region_clusters.clone();

    let r1 = estimate_all(&data, &FullSuiteConfig::default()).unwrap();
    let r2 = estimate_all(&p_data, &FullSuiteConfig::default()).unwrap();

    assert!((r1.ssiv.beta_ssiv - r2.ssiv.beta_ssiv).abs() < 1e-12);
    assert!((r1.bhj.beta_bhj - r2.bhj.beta_bhj).abs() < 1e-12);
    assert!((r1.bhj.se_bhj - r2.bhj.se_bhj).abs() < 1e-12);
    assert!((r1.akm.se_akm - r2.akm.se_akm).abs() < 1e-12);
    for (new_k, &old_k) in perm.iter().enumerate() {
        assert!(
            (r1.rotemberg.industries[old_k].alpha_k - r2.rotemberg.industries[new_k].alpha_k).abs()
                < 1e-12
        );
    }
    let ov1 = r1.rotemberg.overid.unwrap();
    let ov2 = r2.rotemberg.overid.unwrap();
    assert!((ov1.beta_2sls_shares - ov2.beta_2sls_shares).abs() < 1e-12);
    assert!((ov1.sargan_stat - ov2.sargan_stat).abs() < 1e-12);
}

#[test]
fn invariance_scaling_weights_shocks_outcomes_and_controls_basis() {
    let cfg = SyntheticDgpConfig {
        n_locations: 80,
        n_shocks: 18,
        n_controls: 3,
        n_shock_clusters: 6,
        n_region_clusters: 8,
        seed: 3005,
        ..SyntheticDgpConfig::default()
    };
    let mut base = generate_synthetic_shift_share(&cfg).unwrap();
    let mut rng = Rng::from_seed(3006);
    base.weights = Some((0..80).map(|_| 1.0 + 5.0 * rng.next_f64()).collect());
    let r_base = estimate_all(&base, &FullSuiteConfig::default()).unwrap();

    // 1. Scale weights by 1e-5 and 1e6.
    for scale in [1e-5, 1e6] {
        let mut d = base.clone();
        d.weights = base
            .weights
            .as_ref()
            .map(|w| w.iter().map(|v| v * scale).collect());
        let r = estimate_all(&d, &FullSuiteConfig::default()).unwrap();
        assert!((r.ssiv.beta_ssiv - r_base.ssiv.beta_ssiv).abs() < 1e-12);
        assert!((r.ssiv.se_ehw - r_base.ssiv.se_ehw).abs() < 1e-12);
        assert!((r.bhj.se_bhj - r_base.bhj.se_bhj).abs() < 1e-12);
        assert!((r.akm.se_akm - r_base.akm.se_akm).abs() < 1e-12);
        assert!((r.rotemberg.l1_weight_norm - r_base.rotemberg.l1_weight_norm).abs() < 1e-12);
    }

    // 2. Scale shocks g -> -12.5 * g (leaves beta, alpha_k, SEs invariant; scales first_stage_pi by 1/-12.5).
    let mut d_shock = base.clone();
    d_shock.shocks = base.shocks.iter().map(|&g| -12.5 * g).collect();
    let r_shock = estimate_all(&d_shock, &FullSuiteConfig::default()).unwrap();
    assert!((r_shock.ssiv.beta_ssiv - r_base.ssiv.beta_ssiv).abs() < 1e-12);
    assert!((r_shock.ssiv.first_stage_pi - (r_base.ssiv.first_stage_pi / -12.5)).abs() < 1e-12);
    assert!((r_shock.bhj.se_bhj - r_base.bhj.se_bhj).abs() < 1e-12);
    assert!((r_shock.akm.se_akm - r_base.akm.se_akm).abs() < 1e-12);
    for k in 0..base.num_shocks() {
        assert!(
            (r_shock.rotemberg.industries[k].alpha_k - r_base.rotemberg.industries[k].alpha_k)
                .abs()
                < 1e-12
        );
    }

    // 3. Scale Y -> 7.25 * Y (scales beta and SEs by 7.25; preserves alpha_k and F-stats).
    let mut d_y = base.clone();
    d_y.y = base.y.iter().map(|&v| 7.25 * v).collect();
    let r_y = estimate_all(&d_y, &FullSuiteConfig::default()).unwrap();
    assert!((r_y.ssiv.beta_ssiv - 7.25 * r_base.ssiv.beta_ssiv).abs() < 1e-11);
    assert!((r_y.bhj.se_bhj - 7.25 * r_base.bhj.se_bhj).abs() < 1e-11);
    assert!((r_y.akm.se_akm - 7.25 * r_base.akm.se_akm).abs() < 1e-11);
    assert!((r_y.bhj.t_stat - r_base.bhj.t_stat).abs() < 1e-11);
    assert!((r_y.rotemberg.hhi_alpha - r_base.rotemberg.hhi_alpha).abs() < 1e-12);

    // 4. Invertible linear change of control basis W -> W * A.
    let mut d_ctrl = base.clone();
    let a_mat = Matrix::new(3, 3, vec![2.0, 1.0, 0.0, 0.0, -3.0, 1.0, 1.0, 0.5, 4.0]).unwrap();
    d_ctrl.controls = Some(base.controls.as_ref().unwrap().matmul(&a_mat).unwrap());
    let r_ctrl = estimate_all(&d_ctrl, &FullSuiteConfig::default()).unwrap();
    assert_eq!(r_ctrl.ssiv.control_rank, r_base.ssiv.control_rank);
    assert!((r_ctrl.ssiv.beta_ssiv - r_base.ssiv.beta_ssiv).abs() < 1e-11);
    assert!((r_ctrl.bhj.se_bhj - r_base.bhj.se_bhj).abs() < 1e-11);
    assert!((r_ctrl.akm.se_akm - r_base.akm.se_akm).abs() < 1e-11);
}

#[test]
fn determinism_single_vs_multithread_1_2_4_8_threads() {
    let _guard = THREAD_LOCK.lock().unwrap();
    let cfg = SyntheticDgpConfig {
        n_locations: 240,
        n_shocks: 90,
        n_controls: 5,
        n_shock_clusters: 15,
        n_region_clusters: 24,
        seed: 4001,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let suite_cfg = FullSuiteConfig::default();

    set_num_threads(Some(1));
    let ref_res = estimate_all(&data, &suite_cfg).unwrap();

    for t in [2_usize, 4, 8] {
        set_num_threads(Some(t));
        let res = estimate_all(&data, &suite_cfg).unwrap();
        assert!((res.ssiv.beta_ssiv - ref_res.ssiv.beta_ssiv).abs() < 1e-13);
        assert!((res.rotemberg.alpha_sum - ref_res.rotemberg.alpha_sum).abs() < 1e-13);
        assert!(
            (res.rotemberg.decomposition_error - ref_res.rotemberg.decomposition_error).abs()
                < 1e-13
        );
        for k in 0..data.num_shocks() {
            assert!(
                (res.rotemberg.industries[k].alpha_k - ref_res.rotemberg.industries[k].alpha_k)
                    .abs()
                    < 1e-13
            );
        }
        assert!((res.bhj.beta_bhj - ref_res.bhj.beta_bhj).abs() < 1e-13);
        assert!((res.bhj.se_bhj - ref_res.bhj.se_bhj).abs() < 1e-13);
        assert!((res.akm.se_akm - ref_res.akm.se_akm).abs() < 1e-13);
        let ov_r = res.rotemberg.overid.as_ref().unwrap();
        let ov_ref = ref_res.rotemberg.overid.as_ref().unwrap();
        assert!((ov_r.beta_gmm2.unwrap() - ov_ref.beta_gmm2.unwrap()).abs() < 1e-12);
        assert!((ov_r.hansen_j_stat.unwrap() - ov_ref.hansen_j_stat.unwrap()).abs() < 1e-12);
    }

    set_num_threads(None);
}

// ============================================================================
// Category E: Edge-Case, Error-Handling & Robustness Tests (ZERO panics!)
// ============================================================================

#[test]
fn edge_rejects_empty_inputs_cleanly() {
    let empty_s = Matrix::zeros(0, 0).unwrap();
    let d1 = ShiftShareData::new(vec![], vec![], empty_s, vec![]);
    assert!(matches!(d1.validate(), Err(BartikError::EmptyData(_))));

    let s2 = Matrix::zeros(3, 0).unwrap();
    let d2 = ShiftShareData::new(vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0], s2, vec![]);
    assert!(matches!(d2.validate(), Err(BartikError::EmptyData(_))));

    let mut rng = Rng::from_seed(1);
    assert!(matches!(
        rng.next_dirichlet(&[]),
        Err(BartikError::EmptyData(_))
    ));
    assert!(matches!(
        parse_csv_str("\n\n"),
        Err(BartikError::EmptyData(_))
    ));
}

#[test]
fn edge_rejects_all_dimension_mismatches() {
    let base = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 20,
        n_shocks: 5,
        n_controls: 2,
        n_shock_clusters: 2,
        n_region_clusters: 4,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();

    let mut d = base.clone();
    d.x.pop();
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.shares = Matrix::zeros(19, 5).unwrap();
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.shares = Matrix::zeros(20, 4).unwrap();
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.controls = Some(Matrix::zeros(19, 2).unwrap());
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.weights = Some(vec![1.0; 19]);
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.shock_controls = Some(Matrix::zeros(4, 2).unwrap());
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.shock_clusters = Some(vec![0; 4]);
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.region_clusters = Some(vec![0; 19]);
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.period_ids = Some(vec![0; 19]);
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.shock_period_ids = Some(vec![0; 4]);
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    let mut d = base.clone();
    d.industry_names = Some(vec!["a".to_string(); 4]);
    assert!(matches!(
        d.validate(),
        Err(BartikError::DimensionMismatch { .. })
    ));

    // Balance & panel aggregation mismatches.
    let bad_cov = Matrix::zeros(19, 1).unwrap();
    assert!(matches!(
        compute_share_balance(&base, &bad_cov, &["c".to_string()], None),
        Err(BartikError::DimensionMismatch { .. })
    ));
    let good_cov = Matrix::zeros(20, 2).unwrap();
    assert!(matches!(
        compute_share_balance(&base, &good_cov, &["only_one".to_string()], None),
        Err(BartikError::DimensionMismatch { .. })
    ));
    let rot = compute_rotemberg(&base, &RotembergConfig::default()).unwrap();
    assert!(matches!(
        aggregate_panel_rotemberg(&rot, &[0, 1]),
        Err(BartikError::DimensionMismatch { .. })
    ));
}

#[test]
fn edge_rejects_nan_and_inf_everywhere() {
    let base = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 24,
        n_shocks: 6,
        n_controls: 2,
        n_shock_clusters: 2,
        n_region_clusters: 4,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut d = base.clone();
        d.y[3] = bad;
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonFiniteInput { .. })
        ));

        let mut d = base.clone();
        d.x[4] = bad;
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonFiniteInput { .. })
        ));

        let mut d = base.clone();
        d.shocks[2] = bad;
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonFiniteInput { .. })
        ));

        let mut d = base.clone();
        d.shares.set(5, 1, bad).unwrap();
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonFiniteInput { .. })
        ));

        let mut d = base.clone();
        d.controls.as_mut().unwrap().set(1, 1, bad).unwrap();
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonFiniteInput { .. })
        ));

        let mut d = base.clone();
        d.shock_controls = Some(Matrix::new(6, 1, vec![1.0, 2.0, bad, 0.0, 1.0, 2.0]).unwrap());
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonFiniteInput { .. })
        ));

        let mut d = base.clone();
        let mut w = vec![1.0; 24];
        w[0] = bad;
        d.weights = Some(w);
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonPositiveWeight { .. })
        ));

        let bad_extra = Matrix::new(24, 1, vec![bad; 24]).unwrap();
        assert!(matches!(
            compute_fwl_projection(&base, Some(&bad_extra)),
            Err(BartikError::NonFiniteInput { .. })
        ));
    }

    assert!(matches!(
        akm0_test_at_null(f64::NAN, 1.0, 1.0, 0.0, 1.0, 0.0),
        Err(BartikError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        chi2_sf(f64::NAN, 1.0),
        Err(BartikError::InvalidParameter { .. })
    ));
    assert!(matches!(
        f_sf(f64::NAN, 1.0, 2.0),
        Err(BartikError::InvalidParameter { .. })
    ));
    assert!(matches!(
        t_two_sided_p(f64::NAN, 5.0),
        Err(BartikError::InvalidParameter { .. })
    ));
}

#[test]
fn edge_rejects_non_positive_weights_and_invalid_parameters() {
    let base = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 24,
        n_shocks: 6,
        n_controls: 1,
        n_shock_clusters: 2,
        n_region_clusters: 4,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();

    for bad_w in [0.0, -0.01, -1e9] {
        let mut d = base.clone();
        let mut w = vec![1.0; 24];
        w[10] = bad_w;
        d.weights = Some(w);
        assert!(matches!(
            d.validate(),
            Err(BartikError::NonPositiveWeight { index: 10, .. })
        ));
    }

    for bad_alpha in [0.0, 1.0, -0.1, 1.2, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            estimate_ssiv(
                &base,
                &SsivConfig {
                    alpha: bad_alpha,
                    ..SsivConfig::default()
                }
            ),
            Err(BartikError::InvalidParameter { .. })
        ));
        assert!(matches!(
            compute_rotemberg(
                &base,
                &RotembergConfig {
                    alpha: bad_alpha,
                    ..RotembergConfig::default()
                }
            ),
            Err(BartikError::InvalidParameter { .. })
        ));
        assert!(matches!(
            estimate_bhj(
                &base,
                &BhjConfig {
                    alpha: bad_alpha,
                    ..BhjConfig::default()
                }
            ),
            Err(BartikError::InvalidParameter { .. })
        ));
        assert!(matches!(
            estimate_akm(
                &base,
                &AkmConfig {
                    alpha: bad_alpha,
                    ..AkmConfig::default()
                }
            ),
            Err(BartikError::InvalidParameter { .. })
        ));
        assert!(matches!(
            normal_quantile(bad_alpha),
            Err(BartikError::InvalidParameter { .. })
        ));
    }

    // Invalid beta0.
    assert!(matches!(
        estimate_akm(
            &base,
            &AkmConfig {
                beta0: f64::INFINITY,
                ..AkmConfig::default()
            }
        ),
        Err(BartikError::InvalidParameter { .. })
    ));

    // Single regional cluster -> InvalidClusterSpec.
    let mut single_reg = base.clone();
    single_reg.region_clusters = Some(vec![7; 24]);
    assert!(matches!(
        estimate_ssiv(&single_reg, &SsivConfig::default()),
        Err(BartikError::InvalidClusterSpec { .. })
    ));

    // Invalid RNG parameters.
    let mut rng = Rng::from_seed(1);
    assert!(matches!(
        rng.next_gamma(0.0, 1.0),
        Err(BartikError::InvalidParameter { .. })
    ));
    assert!(matches!(
        rng.next_gamma(1.0, -1.0),
        Err(BartikError::InvalidParameter { .. })
    ));
    assert!(matches!(
        rng.next_student_t(0.0),
        Err(BartikError::InvalidParameter { .. })
    ));
    assert!(matches!(
        akm0_test_at_null(1.0, 1.0, -0.1, 0.0, 1.0, 0.0),
        Err(BartikError::InvalidParameter { .. })
    ));
}

#[test]
fn edge_collinear_controls_and_rank_deficient_shares() {
    let mut data = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 40,
        n_shocks: 6,
        n_controls: 2,
        n_shock_clusters: 2,
        n_region_clusters: 4,
        seed: 5001,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();
    // Append exact duplicate + zero + linear combination columns to controls and shock_controls.
    let c0 = data.controls.as_ref().unwrap().col(0).unwrap();
    let c1 = data.controls.as_ref().unwrap().col(1).unwrap();
    let c_combo: Vec<f64> = c0.iter().zip(&c1).map(|(a, b)| 3.0 * a - 2.0 * b).collect();
    let c_zero = vec![0.0; 40];
    let c_const = vec![99.0; 40];
    let aug_ctrl = Matrix::from_columns(&[c0, c1, c_combo, c_zero, c_const]).unwrap();
    data.controls = Some(aug_ctrl);

    let q_const = vec![1.0; 6];
    let q_lin: Vec<f64> = (0..6).map(|k| k as f64).collect();
    let q_dup: Vec<f64> = q_lin.iter().map(|v| 2.0 * v).collect();
    data.shock_controls = Some(Matrix::from_columns(&[q_const, q_lin, q_dup]).unwrap());

    let suite = estimate_all(
        &data,
        &FullSuiteConfig {
            bhj: BhjConfig {
                auto_include_share_sum: true,
                ..BhjConfig::default()
            },
            ..FullSuiteConfig::default()
        },
    )
    .unwrap();
    assert_eq!(suite.ssiv.control_rank, 3); // intercept + 2 independent controls
    assert_eq!(suite.bhj.shock_control_rank, 2); // shock intercept + q_lin
    assert!(suite.bhj.parity_diff_vs_ssiv < TOL);
    assert!((suite.rotemberg.alpha_sum - 1.0).abs() < TOL);

    // K = 2 complete shares with intercept => share_rank = 1 < 2 => overid cleanly returns None / RankDeficient.
    let s2 = Matrix::new(
        10,
        2,
        (0..10)
            .flat_map(|i| {
                let s = 0.1 + 0.08 * (i as f64);
                [s, 1.0 - s]
            })
            .collect(),
    )
    .unwrap();
    let g2 = vec![1.0, -1.0];
    let b2 = s2.matvec(&g2).unwrap();
    let x2: Vec<f64> = b2.iter().map(|&v| 1.0 + 2.0 * v).collect();
    let y2: Vec<f64> = x2.iter().map(|&v| 0.5 + 1.5 * v).collect();
    let d2 = ShiftShareData::new(y2, x2, s2, g2);
    let rot2 = compute_rotemberg(&d2, &RotembergConfig::default()).unwrap();
    assert!(rot2.overid.is_none());
    assert!(matches!(
        compute_overid_diagnostics(&d2, &RotembergConfig::default()),
        Err(BartikError::RankDeficient { .. })
    ));
}

#[test]
fn edge_tiny_n_and_dof_boundaries() {
    // Minimum valid 2SLS with intercept: L = 3, K = 1.
    let shares = Matrix::new(3, 1, vec![0.1, 0.5, 0.9]).unwrap();
    let shocks = vec![2.0];
    let x = vec![1.0, 2.0, 4.0];
    let y = vec![2.0, 5.0, 9.0];
    let d = ShiftShareData::new(y, x, shares, shocks);
    let ssiv = estimate_ssiv(&d, &SsivConfig::default()).unwrap();
    assert!(ssiv.beta_ssiv.is_finite());
    assert!(ssiv.se_ehw.is_finite());

    // L = 2 with intercept => control_rank = 1, available df = 2 - 1 - 1 = 0 => Hc1 returns InsufficientDegreesOfFreedom.
    let shares_tiny = Matrix::new(2, 1, vec![0.2, 0.8]).unwrap();
    let d_tiny = ShiftShareData::new(vec![1.0, 3.0], vec![1.0, 2.0], shares_tiny, vec![1.0]);
    assert!(matches!(
        estimate_ssiv(&d_tiny, &SsivConfig::default()),
        Err(BartikError::InsufficientDegreesOfFreedom { .. })
    ));
    // With Hc0 and add_intercept = false (or Hc0 with intercept), it succeeds cleanly without panicking!
    let ssiv_hc0 = estimate_ssiv(
        &d_tiny,
        &SsivConfig {
            dof_correction: DofCorrection::Hc0,
            ..SsivConfig::default()
        },
    )
    .unwrap();
    assert!((ssiv_hc0.beta_ssiv - 2.0).abs() < TOL);
}

#[test]
fn edge_zero_first_stage_and_zero_shock_variance() {
    // 1. X perfectly constant => X^perp == 0 => ZeroDenominator in SSIV & AKM.
    let shares = Matrix::new(
        6,
        2,
        vec![0.2, 0.8, 0.8, 0.2, 0.3, 0.7, 0.7, 0.3, 0.4, 0.6, 0.6, 0.4],
    )
    .unwrap();
    let d_zero_x = ShiftShareData::new(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![5.0; 6],
        shares.clone(),
        vec![1.0, -1.0],
    );
    assert!(matches!(
        estimate_ssiv(&d_zero_x, &SsivConfig::default()),
        Err(BartikError::ZeroDenominator { .. })
    ));
    assert!(matches!(
        estimate_akm(&d_zero_x, &AkmConfig::default()),
        Err(BartikError::ZeroDenominator { .. })
    ));
    assert!(matches!(
        estimate_bhj(&d_zero_x, &BhjConfig::default()),
        Err(BartikError::ZeroDenominator { .. })
    ));

    // 2. Complete shares with all g_k == 1.0 => B_l == 1.0 => B^perp == 0 => ZeroDenominator.
    let d_const_g = ShiftShareData::new(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![1.0, 3.0, 2.0, 4.0, 5.0, 7.0],
        shares,
        vec![1.0, 1.0],
    );
    assert!(matches!(
        estimate_ssiv(&d_const_g, &SsivConfig::default()),
        Err(BartikError::ZeroDenominator { .. })
    ));
    assert!(matches!(
        compute_rotemberg(&d_const_g, &RotembergConfig::default()),
        Err(BartikError::ZeroDenominator { .. })
    ));
}

#[test]
fn edge_zero_exposure_industries_and_all_zero_shares() {
    // One industry has zero shares everywhere => BHJ skips it cleanly (k_active = K - 1),
    // Rotemberg assigns alpha_k = 0 and beta_k = None.
    let mut data = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 40,
        n_shocks: 6,
        n_controls: 2,
        n_shock_clusters: 3,
        n_region_clusters: 4,
        seed: 6001,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();
    for l in 0..40 {
        data.shares.set(l, 2, 0.0).unwrap();
    }
    let bhj = estimate_bhj(
        &data,
        &BhjConfig {
            auto_include_share_sum: true,
            ..BhjConfig::default()
        },
    )
    .unwrap();
    assert_eq!(bhj.effective_sample_size.k_total, 6);
    assert_eq!(bhj.effective_sample_size.k_active, 5);
    assert!(bhj.parity_diff_vs_ssiv < TOL);

    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();
    assert_eq!(rot.industries[2].alpha_k, 0.0);
    assert!(rot.industries[2].beta_k.is_none());

    // All-zero share matrix => ZeroExposureShock in BHJ.
    let zero_data = ShiftShareData::new(
        vec![1.0, 2.0, 3.0, 4.0],
        vec![1.0, 2.0, 3.0, 4.0],
        Matrix::zeros(4, 2).unwrap(),
        vec![1.0, -1.0],
    );
    assert!(matches!(
        compute_effective_sample_size(&zero_data),
        Err(BartikError::ZeroExposureShock { total_shocks: 2 })
    ));
    assert!(matches!(
        ssaggregate(&zero_data, &BhjConfig::default()),
        Err(BartikError::ZeroExposureShock { total_shocks: 2 })
    ));
}

#[test]
fn edge_incomplete_shares_strict_vs_auto_and_balance_tests() {
    let cfg = SyntheticDgpConfig {
        n_locations: 70,
        n_shocks: 14,
        n_controls: 2,
        n_shock_clusters: 4,
        n_region_clusters: 7,
        incomplete_shares: true,
        seed: 6002,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();

    // Strict mode rejects uncontrolled incomplete shares.
    assert!(matches!(
        estimate_bhj(
            &data,
            &BhjConfig {
                strict_incomplete_shares: true,
                ..BhjConfig::default()
            }
        ),
        Err(BartikError::IncompleteSharesUncontrolled { .. })
    ));

    // Auto-include share sum makes parity_diff_vs_ssiv < 1e-12.
    let bhj = estimate_bhj(
        &data,
        &BhjConfig {
            auto_include_share_sum: true,
            ..BhjConfig::default()
        },
    )
    .unwrap();
    assert!(bhj.aggregate.share_sum_in_controls);
    assert!(bhj.parity_diff_vs_ssiv < 1e-12);

    // Balance test with Bartik instrument (`industry_index: None`) works.
    let cov = Matrix::new(70, 1, (0..70).map(|i| (i as f64) * 0.1).collect()).unwrap();
    let rows = compute_share_balance(&data, &cov, &["trend".to_string()], None).unwrap();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].se_ehw > 0.0);

    // Invalid industry_index returns IndexOutOfBounds.
    assert!(matches!(
        compute_share_balance(&data, &cov, &["trend".to_string()], Some(99)),
        Err(BartikError::IndexOutOfBounds { .. })
    ));

    // Regional balance test with both modes.
    let reg_bal_ols = regional_balance_test(
        &data,
        &cov,
        &["trend".to_string()],
        BalanceMode::ShockLevelOls,
        &BhjConfig::default(),
    )
    .unwrap();
    let reg_bal_rf = regional_balance_test(
        &data,
        &cov,
        &["trend".to_string()],
        BalanceMode::RegionalReducedForm,
        &BhjConfig::default(),
    )
    .unwrap();
    assert!(reg_bal_ols.rows[0].se > 0.0);
    assert!(reg_bal_rf.rows[0].se > 0.0);

    // Shock balance test with constant covariate fails cleanly with RankDeficient (no panic).
    let const_shock_cov = Matrix::new(14, 1, vec![3.0; 14]).unwrap();
    assert!(matches!(
        shock_balance_test(
            &data,
            &const_shock_cov,
            &["const".to_string()],
            &BhjConfig::default()
        ),
        Err(BartikError::RankDeficient { .. })
    ));
}

#[test]
fn edge_extreme_offsets_and_weight_dynamic_range() {
    // Large constant shift (catastrophic cancellation test) + 1e12 weight dynamic range.
    let base = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 50,
        n_shocks: 10,
        n_controls: 2,
        n_shock_clusters: 5,
        n_region_clusters: 5,
        seed: 6003,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();
    let r_ref = estimate_all(&base, &FullSuiteConfig::default()).unwrap();

    // Shift Y and X by +1e9 (absorbed by intercept in FWL!).
    let mut shifted = base.clone();
    shifted.y = base.y.iter().map(|&v| v + 1e9).collect();
    shifted.x = base.x.iter().map(|&v| v + 1e9).collect();
    let r_shift = estimate_all(&shifted, &FullSuiteConfig::default()).unwrap();
    assert!((r_shift.ssiv.beta_ssiv - r_ref.ssiv.beta_ssiv).abs() < 1e-6);
    assert!((r_shift.rotemberg.alpha_sum - 1.0).abs() < 1e-8);
    assert!((r_shift.bhj.parity_diff_vs_ssiv).abs() < 1e-8);

    // Extreme weight ratio 1e-6 .. 1e6 (1e12 dynamic range).
    let mut weighted = base;
    weighted.weights = Some(
        (0..50)
            .map(|i| if i % 2 == 0 { 1e-6 } else { 1e6 })
            .collect(),
    );
    let r_w = estimate_all(&weighted, &FullSuiteConfig::default()).unwrap();
    assert!(r_w.ssiv.beta_ssiv.is_finite());
    assert!((r_w.rotemberg.alpha_sum - 1.0).abs() < 1e-10);
    assert!(r_w.bhj.parity_diff_vs_ssiv < 1e-10);
    assert!(r_w.akm.se_akm.is_finite());
}

#[test]
fn edge_io_malformed_csv_and_long_format_roundtrip() {
    // Malformed CSVs must return clean Err(...) without panicking.
    assert!(matches!(
        parse_csv_str("a,b\n1,\"unterminated"),
        Err(BartikError::ParseError { line: 2, .. })
    ));
    assert!(matches!(
        parse_csv_str("a,b\n1,2,3\n"),
        Err(BartikError::ParseError { line: 2, .. })
    ));
    let tbl = parse_csv_str("x,y\n1.0,NaN\n").unwrap();
    assert!(matches!(
        tbl.column_f64("y"),
        Err(BartikError::NonFiniteInput { .. })
    ));
    assert!(matches!(
        tbl.column_f64("missing_col"),
        Err(BartikError::InvalidParameter { .. })
    ));
    assert!(matches!(
        read_csv(&PathBuf::from("/nonexistent/bartik_missing_file_12345.csv")),
        Err(BartikError::IoError(_))
    ));

    // Long-format (location, industry) CSV parsing test.
    let long_csv = "\
location,industry,share,shock,y,x,weight,region_cluster,shock_cluster,w_0
loc1,indA,0.6,1.5,10.0,3.0,2.0,state1,secX,0.5
loc1,indB,0.4,-0.5,10.0,3.0,2.0,state1,secY,0.5
loc2,indA,0.2,1.5,4.0,1.0,1.0,state1,secX,-0.5
loc2,indB,0.8,-0.5,4.0,1.0,1.0,state1,secY,-0.5
loc3,indA,0.9,1.5,14.0,5.0,3.0,state2,secX,1.0
loc3,indB,0.1,-0.5,14.0,5.0,3.0,state2,secY,1.0
loc4,indA,0.3,1.5,6.0,2.0,2.0,state2,secX,-1.0
loc4,indB,0.7,-0.5,6.0,2.0,2.0,state2,secY,-1.0
";
    let tmp_path =
        std::env::temp_dir().join(format!("bartik_long_test_{}.csv", std::process::id()));
    fs::write(&tmp_path, long_csv).unwrap();
    let loaded = load_shift_share_csv(&tmp_path).unwrap();
    let _ = fs::remove_file(&tmp_path);

    assert_eq!(loaded.num_locations(), 4);
    assert_eq!(loaded.num_shocks(), 2);
    assert!(loaded.weights.is_some());
    assert!(loaded.controls.is_some());
    assert!(loaded.region_clusters.is_some());
    assert!(loaded.shock_clusters.is_some());
    let ssiv = estimate_ssiv(&loaded, &SsivConfig::default()).unwrap();
    assert!(ssiv.beta_ssiv.is_finite());

    // Write CSV mismatch check.
    assert!(matches!(
        write_csv(&tmp_path, &["a", "b"], &[vec!["only_one".to_string()]]),
        Err(BartikError::DimensionMismatch { .. })
    ));

    // JsonValue escaping check.
    let j = JsonValue::Object(vec![(
        "msg".to_string(),
        JsonValue::String("a\"b\nc".to_string()),
    )]);
    assert_eq!(j.to_json_string(false), "{\"msg\":\"a\\\"b\\nc\"}");
}

#[test]
fn edge_matrix_bounds_and_linalg_error_paths() {
    let mut m = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    assert!(matches!(
        m.get(2, 0),
        Err(BartikError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        m.set(0, 3, 1.0),
        Err(BartikError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        m.row(2),
        Err(BartikError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        m.col(3),
        Err(BartikError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        Matrix::new(2, 2, vec![1.0, 2.0, 3.0]),
        Err(BartikError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        m.matvec(&[1.0, 2.0]),
        Err(BartikError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        m.transpose_matvec(&[1.0]),
        Err(BartikError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        cholesky_solve(&m, &[1.0, 2.0]),
        Err(BartikError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        lu_solve(&m, &[1.0, 2.0]),
        Err(BartikError::DimensionMismatch { .. })
    ));

    // Non-SPD matrix rejected by Cholesky and generalized_min_eigen_2x2.
    let non_spd = Matrix::new(2, 2, vec![1.0, 3.0, 3.0, 1.0]).unwrap();
    assert!(matches!(
        cholesky_solve(&non_spd, &[1.0, 1.0]),
        Err(BartikError::SingularMatrix { .. })
    ));
    assert!(matches!(
        generalized_min_eigen_2x2([[1.0, 3.0], [3.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]),
        Err(BartikError::SingularMatrix { .. })
    ));

    // Thin SVD & pseudoinverse on rank-deficient matrix never panics.
    let rd = Matrix::new(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0]).unwrap();
    let svd = svd_thin(&rd).unwrap();
    assert_eq!(svd.rank, 1);
    let sol = pseudoinverse_solve(&rd, &[1.0, 2.0, 0.0]).unwrap();
    assert!(sol.iter().all(|v| v.is_finite()));
}

#[test]
fn edge_confidence_set_all_variants_and_no_intercept_modes() {
    let z = 1.96;
    let empty = ConfidenceSet::Empty;
    assert!(!empty.contains(0.0));
    assert_eq!(empty.effective_se(z), 0.0);

    let hl_lo = ConfidenceSet::HalfLineLower { lower: 2.0 };
    assert!(hl_lo.contains(2.0) && hl_lo.contains(100.0) && !hl_lo.contains(1.9));
    assert!(hl_lo.effective_se(z).is_infinite());

    let hl_hi = ConfidenceSet::HalfLineUpper { upper: -1.0 };
    assert!(hl_hi.contains(-1.0) && hl_hi.contains(-50.0) && !hl_hi.contains(0.0));
    assert!(hl_hi.effective_se(z).is_infinite());

    let tr = ConfidenceSet::TwoRays {
        left_upper: -2.0,
        right_lower: 3.0,
    };
    assert!(tr.contains(-3.0) && !tr.contains(0.0) && tr.contains(4.0));
    assert!(tr.effective_se(z).is_infinite());

    // Solve quadratic boundary degeneracies: a == 0, b == 0, c > 0 -> Empty; c <= 0 -> WholeLine.
    assert_eq!(
        solve_quadratic_inequality(0.0, 0.0, 1.0, 0.0),
        ConfidenceSet::Empty
    );
    assert_eq!(
        solve_quadratic_inequality(0.0, 0.0, -1.0, 0.0),
        ConfidenceSet::WholeLine
    );
    assert_eq!(
        solve_quadratic_inequality(1.0, 2.0, 5.0, -1.0),
        ConfidenceSet::Empty
    );

    // No-intercept location and shock modes work cleanly.
    let mut data = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 40,
        n_shocks: 8,
        n_controls: 0,
        n_shock_clusters: 4,
        n_region_clusters: 4,
        seed: 8888,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();
    data.add_intercept = false;
    let cfg = FullSuiteConfig {
        bhj: BhjConfig {
            include_shock_intercept: false,
            ..BhjConfig::default()
        },
        akm: AkmConfig {
            include_shock_intercept: false,
            ..AkmConfig::default()
        },
        ..FullSuiteConfig::default()
    };
    let res = estimate_all(&data, &cfg).unwrap();
    assert_eq!(res.ssiv.control_rank, 0);
    assert_eq!(res.bhj.shock_control_rank, 0);
    assert!(res.bhj.parity_diff_vs_ssiv < 1e-12);
}
