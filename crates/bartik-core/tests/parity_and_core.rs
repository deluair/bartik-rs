//! Comprehensive mathematical parity, numerical accuracy, and edge-case test suite for `bartik-core`.

use std::path::PathBuf;

use bartik_core::akm::{akm0_test_at_null, estimate_akm, AkmConfig, AkmShockMode};
use bartik_core::bhj::{
    compute_effective_sample_size, estimate_bhj, regional_balance_test, shock_balance_test,
    ssaggregate, BalanceMode, BhjConfig,
};
use bartik_core::error::BartikError;
use bartik_core::io::{parse_csv_str, read_csv, write_csv, JsonValue};
use bartik_core::linalg::{
    chi2_sf, cholesky_solve, compensated_sum, dot_kahan, f_sf, generalized_min_eigen_2x2, lu_solve,
    normal_cdf, normal_quantile, orthogonalize_against_q, pseudoinverse_solve, qr_pivoted,
    solve_quadratic_inequality, svd_thin, t_two_sided_p, weighted_dot_kahan, weighted_mean_var,
    Matrix,
};
use bartik_core::rng::{generate_synthetic_shift_share, Rng, SyntheticDgpConfig};
use bartik_core::rotemberg::{
    aggregate_panel_rotemberg, compute_leave_one_out, compute_overid_diagnostics,
    compute_rotemberg, compute_share_balance, RotembergConfig,
};
use bartik_core::ssiv::{compute_fwl_projection, estimate_ssiv, SsivConfig};
use bartik_core::types::{ConfidenceSet, DofCorrection};

const PARITY_TOL: f64 = 1e-10;

#[test]
fn linalg_compensated_sum_and_moments() {
    // Catastrophic cancellation stress test.
    let vals = [1e16, 1.0, -1e16, 2.5];
    let s = compensated_sum(&vals);
    assert!((s - 3.5).abs() < 1e-12, "got {s}");

    let a = [1e8, 1.0, -1e8];
    let b = [1e8, 3.0, 1e8];
    let d = dot_kahan(&a, &b).unwrap();
    assert!((d - 3.0).abs() < 1e-10, "got {d}");

    // Two-pass weighted variance avoids E[X^2] - E[X]^2 cancellation.
    let shifted = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0];
    let w = [1.0, 1.0, 1.0];
    let (mean, var) = weighted_mean_var(&shifted, &w).unwrap();
    assert!((mean - (1e9 + 2.0)).abs() < 1e-6);
    assert!((var - (2.0 / 3.0)).abs() < 1e-12, "got var={var}");
}

#[test]
fn linalg_qr_svd_cholesky_lu_pseudoinverse() {
    let mut rng = Rng::from_seed(42);

    // Tall rank-deficient matrix: 30 x 6 with column 5 = 2*col0 - 3*col2.
    let m = 30;
    let n = 6;
    let mut cols: Vec<Vec<f64>> = (0..5)
        .map(|_| (0..m).map(|_| rng.next_normal()).collect())
        .collect();
    let col5: Vec<f64> = (0..m)
        .map(|i| 2.0 * cols[0][i] - 3.0 * cols[2][i])
        .collect();
    cols.push(col5);
    let a = Matrix::from_columns(&cols).unwrap();

    // Column-pivoted QR: A * Pi = Q * R, Q^T Q = I_5.
    let qr = qr_pivoted(&a).unwrap();
    assert_eq!(qr.rank, 5);
    let qtq = qr.q.transpose().unwrap().matmul(&qr.q).unwrap();
    for i in 0..5 {
        for j in 0..5 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((qtq.get(i, j).unwrap() - target).abs() < 1e-12);
        }
    }
    let qr_prod = qr.q.matmul(&qr.r).unwrap();
    for i in 0..m {
        for j in 0..n {
            let orig = a.get(i, qr.perm[j]).unwrap();
            let rec = qr_prod.get(i, j).unwrap();
            assert!((orig - rec).abs() < 1e-12);
        }
    }

    // Thin SVD reconstruction: A = U * diag(S) * V^T for tall AND wide matrices.
    for mat in [a.clone(), a.transpose().unwrap()] {
        let svd = svd_thin(&mat).unwrap();
        assert_eq!(svd.rank, 5);
        let k = mat.rows().min(mat.cols());
        let mut s_mat = Matrix::zeros(k, k).unwrap();
        for i in 0..k {
            s_mat.set(i, i, svd.singular_values[i]).unwrap();
        }
        let recon = svd
            .u
            .matmul(&s_mat)
            .unwrap()
            .matmul(&svd.v.transpose().unwrap())
            .unwrap();
        for i in 0..mat.rows() {
            for j in 0..mat.cols() {
                assert!(
                    (mat.get(i, j).unwrap() - recon.get(i, j).unwrap()).abs() < 1e-12,
                    "SVD recon error at ({i}, {j})"
                );
            }
        }
    }

    // Pseudoinverse normal equations check: A^T (A x - b) = 0.
    let b_vec: Vec<f64> = (0..m).map(|_| rng.next_normal()).collect();
    let x_hat = pseudoinverse_solve(&a, &b_vec).unwrap();
    let ax = a.matvec(&x_hat).unwrap();
    let resid: Vec<f64> = ax.iter().zip(&b_vec).map(|(u, v)| u - v).collect();
    let grad = a.transpose_matvec(&resid).unwrap();
    for g in grad {
        assert!(g.abs() < 1e-11, "normal equation residual {g}");
    }

    // Cholesky and LU on SPD matrix.
    let g_mat = Matrix::new(3, 3, vec![4.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 6.0]).unwrap();
    let rhs = vec![7.0, 9.0, 9.0];
    let x_chol = cholesky_solve(&g_mat, &rhs).unwrap();
    let x_lu = lu_solve(&g_mat, &rhs).unwrap();
    for i in 0..3 {
        assert!((x_chol[i] - 1.0).abs() < 1e-13);
        assert!((x_lu[i] - 1.0).abs() < 1e-13);
    }

    // Singular matrix rejection.
    let sing = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        cholesky_solve(&sing, &[1.0, 2.0]),
        Err(BartikError::SingularMatrix { .. })
    ));
    assert!(matches!(
        lu_solve(&sing, &[1.0, 2.0]),
        Err(BartikError::SingularMatrix { .. })
    ));
}

#[test]
fn linalg_generalized_eigen_2x2_and_quadratic_solver() {
    let a = [[5.0, 1.5], [1.5, 4.0]];
    let b = [[2.0, 0.5], [0.5, 0.25]];
    let kappa = generalized_min_eigen_2x2(a, b).unwrap();
    assert!(kappa >= 1.0);
    // Verify det((A + B) - kappa * A) == 0.
    let m00 = a[0][0] + b[0][0] - kappa * a[0][0];
    let m01 = a[0][1] + b[0][1] - kappa * a[0][1];
    let m11 = a[1][1] + b[1][1] - kappa * a[1][1];
    let det = m00 * m11 - m01 * m01;
    assert!(det.abs() < 1e-13, "det={det}");

    // Case 1: Bounded interval: x^2 - 4x + 3 <= 0  => [1, 3].
    let cs1 = solve_quadratic_inequality(1.0, 2.0, 3.0, 1.0);
    assert_eq!(
        cs1,
        ConfidenceSet::Bounded {
            lower: 1.0,
            upper: 3.0
        }
    );
    assert!(cs1.contains(2.0) && !cs1.contains(0.5));

    // Case 2: TwoRays: -x^2 + 4x - 3 <= 0 => (-inf, 1] U [3, +inf).
    let cs2 = solve_quadratic_inequality(-1.0, -2.0, -3.0, 1.0);
    assert_eq!(
        cs2,
        ConfidenceSet::TwoRays {
            left_upper: 1.0,
            right_lower: 3.0
        }
    );
    assert!(cs2.contains(0.0) && !cs2.contains(2.0) && cs2.contains(4.0));

    // Case 3: WholeLine: -x^2 - 1 <= 0.
    let cs3 = solve_quadratic_inequality(-1.0, 0.0, -1.0, -1.0);
    assert_eq!(cs3, ConfidenceSet::WholeLine);

    // Case 4: Linear half-lines.
    let cs4 = solve_quadratic_inequality(0.0, 2.0, 6.0, 4.0);
    assert_eq!(cs4, ConfidenceSet::HalfLineLower { lower: 1.5 });
    let cs5 = solve_quadratic_inequality(0.0, -2.0, -6.0, 4.0);
    assert_eq!(cs5, ConfidenceSet::HalfLineUpper { upper: 1.5 });
}

#[test]
fn linalg_probability_distributions_precision() {
    // Normal CDF & quantile inverse round-trip to < 1e-14.
    let probs = [
        1e-10,
        1e-6,
        0.001,
        0.025,
        0.05,
        0.25,
        0.5,
        0.75,
        0.95,
        0.975,
        0.999,
        1.0 - 1e-6,
        1.0 - 1e-10,
    ];
    for p in probs {
        let z = normal_quantile(p).unwrap();
        let p_rec = normal_cdf(z);
        assert!(
            (p - p_rec).abs() < 1e-13,
            "normal round-trip failed for p={p}: z={z}, p_rec={p_rec}"
        );
    }
    assert!((normal_quantile(0.975).unwrap() - 1.959_963_984_540_054_2).abs() < 1e-13);

    // chi2_sf(z^2, 1) == 2 * (1 - Phi(|z|)).
    for z in [0.5, 1.96, 3.5, 6.0] {
        let p_chi = chi2_sf(z * z, 1.0).unwrap();
        let p_norm = 2.0 * (1.0 - normal_cdf(z));
        assert!((p_chi - p_norm).abs() < 1e-12, "chi2(1) vs normal at z={z}");
    }

    // chi2_sf(x, 2) == exp(-x/2).
    for x in [0.2, 1.5, 5.0, 18.0] {
        let p = chi2_sf(x, 2.0).unwrap();
        let exact = (-0.5 * x).exp();
        assert!((p - exact).abs() < 1e-13, "chi2(2) at x={x}");
    }

    // Student-t df=1 (Cauchy) and df=2 exact closed forms.
    assert!((t_two_sided_p(1.0, 1.0).unwrap() - 0.5).abs() < 1e-13);
    assert!((t_two_sided_p(3.0_f64.sqrt(), 1.0).unwrap() - (1.0 / 3.0)).abs() < 1e-13);
    for t in [0.5_f64, 2.0, 5.0] {
        let exact_df2 = 1.0 - t / (2.0 + t * t).sqrt();
        assert!((t_two_sided_p(t, 2.0).unwrap() - exact_df2).abs() < 1e-13);
        // F(1, df) == t_df^2.
        let p_f = f_sf(t * t, 1.0, 12.0).unwrap();
        let p_t = t_two_sided_p(t, 12.0).unwrap();
        assert!((p_f - p_t).abs() < 1e-13);
    }
}

#[test]
fn io_csv_and_json_roundtrip() {
    let csv_text = "id,name,val\n1,\"hello, world\",1.25\n2,\"quote \"\"test\"\"\",-3.5\n";
    let tbl = parse_csv_str(csv_text).unwrap();
    assert_eq!(tbl.headers, vec!["id", "name", "val"]);
    assert_eq!(tbl.rows.len(), 2);
    assert_eq!(tbl.rows[0][1], "hello, world");
    assert_eq!(tbl.rows[1][1], "quote \"test\"");
    assert_eq!(tbl.column_i64("id").unwrap(), vec![1, 2]);
    assert_eq!(tbl.column_f64("val").unwrap(), vec![1.25, -3.5]);

    let tmp_path: PathBuf = std::env::temp_dir().join("bartik_rs_test_roundtrip.csv");
    write_csv(&tmp_path, &["id", "name", "val"], &tbl.rows).unwrap();
    let reread = read_csv(&tmp_path).unwrap();
    assert_eq!(reread, tbl);
    let _ = std::fs::remove_file(&tmp_path);

    let jv = JsonValue::Object(vec![
        ("beta".to_string(), JsonValue::Number(1.5)),
        ("inf_val".to_string(), JsonValue::Number(f64::INFINITY)),
        ("ok".to_string(), JsonValue::Bool(true)),
    ]);
    let s = jv.to_json_string(false);
    assert_eq!(s, "{\"beta\":1.5,\"inf_val\":null,\"ok\":true}");
}

#[test]
fn rng_samplers_and_determinism() {
    let mut r1 = Rng::from_seed(12345);
    let mut r2 = Rng::from_seed(12345);
    for _ in 0..50 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    let dir = r1.next_dirichlet(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!((compensated_sum(&dir) - 1.0).abs() < 1e-14);
    assert!(dir.iter().all(|&v| v > 0.0));

    let g = r1.next_gamma(0.5, 2.0).unwrap();
    assert!(g > 0.0 && g.is_finite());
    let b = r1.next_beta(2.0, 5.0).unwrap();
    assert!(b > 0.0 && b < 1.0);
    let t = r1.next_student_t(5.0).unwrap();
    assert!(t.is_finite());
}

#[test]
fn ssiv_identities_scale_invariance_and_collinearity() {
    let cfg = SyntheticDgpConfig::default();
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    // Add positive heterogeneous weights.
    let mut rng = Rng::from_seed(77);
    let weights: Vec<f64> = (0..data.num_locations())
        .map(|_| 10.0 + 100.0 * rng.next_f64())
        .collect();
    data.weights = Some(weights.clone());

    let fwl = compute_fwl_projection(&data, None).unwrap();
    // Verify FWL orthogonality: W^T Omega Y^perp == 0.
    let ones = vec![1.0; data.num_locations()];
    assert!(
        weighted_dot_kahan(&fwl.weights_norm, &ones, &fwl.y_perp)
            .unwrap()
            .abs()
            < 1e-13
    );
    assert!(
        weighted_dot_kahan(&fwl.weights_norm, &ones, &fwl.x_perp)
            .unwrap()
            .abs()
            < 1e-13
    );
    assert!(
        weighted_dot_kahan(&fwl.weights_norm, &ones, &fwl.b_perp)
            .unwrap()
            .abs()
            < 1e-13
    );

    // Exact Wald identity: beta_ssiv == beta_rf / first_stage_pi.
    let res = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
    assert!(
        (res.beta_ssiv - res.beta_rf / res.first_stage_pi).abs() < 1e-13,
        "Wald identity violated"
    );

    // Exact scale invariance under w -> 1e6 * w.
    let mut data_scaled = data.clone();
    data_scaled.weights = Some(weights.iter().map(|&w| w * 1e6).collect());
    let res_scaled = estimate_ssiv(&data_scaled, &SsivConfig::default()).unwrap();
    assert!((res.beta_ssiv - res_scaled.beta_ssiv).abs() < 1e-14);
    assert!((res.se_ehw - res_scaled.se_ehw).abs() < 1e-14);
    assert!((res.se_homoskedastic - res_scaled.se_homoskedastic).abs() < 1e-14);
    assert!(
        (res.se_regional_cluster.unwrap() - res_scaled.se_regional_cluster.unwrap()).abs() < 1e-14
    );

    // Collinear controls: adding a duplicate constant column does not change rank or estimates.
    let mut data_collinear = data.clone();
    let const_col = Matrix::new(data.num_locations(), 1, vec![5.0; data.num_locations()]).unwrap();
    let ctrl_aug = data.controls.as_ref().unwrap().hstack(&const_col).unwrap();
    data_collinear.controls = Some(ctrl_aug);
    let res_col = estimate_ssiv(&data_collinear, &SsivConfig::default()).unwrap();
    assert_eq!(res.control_rank, res_col.control_rank);
    assert!((res.beta_ssiv - res_col.beta_ssiv).abs() < 1e-13);
    assert!((res.se_ehw - res_col.se_ehw).abs() < 1e-13);

    // Reduced-form mode matches X = B.
    let rf_cfg = SsivConfig {
        reduced_form: true,
        ..SsivConfig::default()
    };
    let res_rf = estimate_ssiv(&data, &rf_cfg).unwrap();
    assert!((res_rf.beta_ssiv - res.beta_rf).abs() < 1e-14);
    assert!((res_rf.first_stage_pi - 1.0).abs() < 1e-14);
}

#[test]
fn rotemberg_gpss_exact_identities_overid_loo_and_panel() {
    let cfg = SyntheticDgpConfig::default();
    let data = generate_synthetic_shift_share(&cfg).unwrap();

    let ssiv = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();

    // Exact GPSS Proposition 1 identities within 1e-10 (expected < 1e-13).
    assert!(
        (rot.alpha_sum - 1.0).abs() < 1e-13,
        "alpha_sum={}",
        rot.alpha_sum
    );
    assert!(
        rot.decomposition_error < PARITY_TOL,
        "decomp_err={}",
        rot.decomposition_error
    );
    assert!((rot.beta_bartik - ssiv.beta_ssiv).abs() < 1e-14);
    assert!(((rot.positive_weight_sum + rot.negative_weight_sum) - rot.alpha_sum).abs() < 1e-13);
    assert!(
        ((rot.positive_weight_sum - rot.negative_weight_sum) - rot.l1_weight_norm).abs() < 1e-13
    );
    assert!(rot.l1_weight_norm >= 1.0 - 1e-12);

    // Overidentification diagnostics: complete shares + intercept => rank K - 1.
    let overid = rot.overid.as_ref().expect("overid should be present");
    assert_eq!(overid.share_rank, data.num_shocks() - 1);
    assert_eq!(overid.overid_df, data.num_shocks() - 2);
    assert!(overid.kappa_liml.unwrap() >= 1.0 - 1e-12);
    assert!(overid.beta_liml.unwrap().is_finite());
    assert!(overid.beta_fuller_1.unwrap().is_finite());
    assert!(overid.beta_fuller_4.unwrap().is_finite());
    assert!(overid.beta_gmm2.unwrap().is_finite());
    assert!(overid.sargan_p_value >= 0.0 && overid.sargan_p_value <= 1.0);
    let j_p = overid.hansen_j_p_value.unwrap();
    assert!((0.0..=1.0).contains(&j_p));

    // Standalone compute_overid_diagnostics agrees identically.
    let overid_direct = compute_overid_diagnostics(&data, &RotembergConfig::default()).unwrap();
    assert!((overid_direct.beta_2sls_shares - overid.beta_2sls_shares).abs() < 1e-14);
    assert!((overid_direct.sargan_stat - overid.sargan_stat).abs() < 1e-13);

    // Leave-one-out matches literal removal of industry column k.
    let top3 = &rot.top_industry_indices[..3];
    let loo_rows = compute_leave_one_out(&data, top3).unwrap();
    for row in &loo_rows {
        let k_drop = row.excluded_index;
        let mut kept_cols = Vec::with_capacity(data.num_shocks() - 1);
        let mut kept_shocks = Vec::with_capacity(data.num_shocks() - 1);
        for k in 0..data.num_shocks() {
            if k != k_drop {
                kept_cols.push(data.shares.col(k).unwrap());
                kept_shocks.push(data.shocks[k]);
            }
        }
        let mut sub_data = data.clone();
        sub_data.shares = Matrix::from_columns(&kept_cols).unwrap();
        sub_data.shocks = kept_shocks;
        sub_data.shock_clusters = None;
        sub_data.industry_names = None;
        let sub_ssiv = estimate_ssiv(&sub_data, &SsivConfig::default()).unwrap();
        assert!(
            (row.beta_loo - sub_ssiv.beta_ssiv).abs() < 1e-12,
            "LOO mismatch for k={k_drop}: {} vs {}",
            row.beta_loo,
            sub_ssiv.beta_ssiv
        );
    }

    // Share balance test runs cleanly.
    let mut rng = Rng::from_seed(999);
    let cov_mat = Matrix::new(
        data.num_locations(),
        2,
        (0..2 * data.num_locations())
            .map(|_| rng.next_normal())
            .collect(),
    )
    .unwrap();
    let names = vec!["cov_a".to_string(), "cov_b".to_string()];
    let bal = compute_share_balance(&data, &cov_mat, &names, Some(top3[0])).unwrap();
    assert_eq!(bal.len(), 2);
    assert!(bal.iter().all(|r| r.se_ehw > 0.0 && r.se_cluster.is_some()));

    // Panel Rotemberg aggregation preserves exact sum(alpha_agg) = 1 and sum(alpha_agg * beta_agg) = beta_bartik.
    let groups: Vec<usize> = (0..data.num_shocks()).map(|k| k % 10).collect();
    let agg = aggregate_panel_rotemberg(&rot, &groups).unwrap();
    assert_eq!(agg.len(), 10);
    let sum_a: f64 = agg.iter().map(|g| g.alpha_agg).sum();
    let sum_ab: f64 = agg.iter().map(|g| g.alpha_agg * g.beta_agg.unwrap()).sum();
    assert!((sum_a - 1.0).abs() < 1e-13);
    assert!((sum_ab - rot.beta_bartik).abs() < 1e-11);

    // Wide matrix K > L gracefully returns overid = None instead of panicking.
    let wide_cfg = SyntheticDgpConfig {
        n_locations: 25,
        n_shocks: 40,
        n_controls: 2,
        n_shock_clusters: 8,
        n_region_clusters: 5,
        ..SyntheticDgpConfig::default()
    };
    let wide_data = generate_synthetic_shift_share(&wide_cfg).unwrap();
    let wide_rot = compute_rotemberg(&wide_data, &RotembergConfig::default()).unwrap();
    assert!(wide_rot.overid.is_none());
    assert!((wide_rot.alpha_sum - 1.0).abs() < 1e-12);
    assert!(matches!(
        compute_overid_diagnostics(&wide_data, &RotembergConfig::default()),
        Err(BartikError::InsufficientDegreesOfFreedom { .. })
    ));
}

#[test]
fn rotemberg_zero_first_stage_industry_handled_cleanly() {
    let cfg = SyntheticDgpConfig {
        n_locations: 60,
        n_shocks: 12,
        n_controls: 2,
        n_shock_clusters: 4,
        n_region_clusters: 6,
        ..SyntheticDgpConfig::default()
    };
    let mut data = generate_synthetic_shift_share(&cfg).unwrap();
    // Replace industry 0's share column with a constant column -> s_0^perp == 0 => fs_cov == 0.
    let n_loc = data.num_locations();
    let mut cols: Vec<Vec<f64>> = (0..data.num_shocks())
        .map(|k| data.shares.col(k).unwrap())
        .collect();
    cols[0] = vec![0.0; n_loc];
    data.shares = Matrix::from_columns(&cols).unwrap();

    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();
    assert_eq!(rot.industries[0].alpha_k, 0.0);
    assert!(rot.industries[0].beta_k.is_none());
    assert_eq!(rot.undefined_beta_count, 1);
    assert!((rot.alpha_sum - 1.0).abs() < 1e-13);
    assert!(rot.decomposition_error < 1e-12);
}

#[test]
fn bhj_proposition1_incomplete_shares_neff_and_balance() {
    // 1. Complete shares with intercept: BHJ beta == SSIV beta to machine precision.
    let cfg = SyntheticDgpConfig::default();
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let bhj = estimate_bhj(&data, &BhjConfig::default()).unwrap();
    assert!(bhj.aggregate.share_sum_in_controls);
    assert!(
        bhj.parity_diff_vs_ssiv < 1e-13,
        "Prop 1 parity diff = {:e}",
        bhj.parity_diff_vs_ssiv
    );

    // Effective sample size bounds: 1 <= n_eff_cluster <= n_eff_shock <= K.
    let neff = compute_effective_sample_size(&data).unwrap();
    assert_eq!(neff.k_total, data.num_shocks());
    assert_eq!(neff.k_active, data.num_shocks());
    assert!(neff.n_eff_shock >= 1.0 && neff.n_eff_shock <= data.num_shocks() as f64 + 1e-12);
    assert!(neff.n_eff_cluster >= 1.0 && neff.n_eff_cluster <= neff.n_clusters as f64 + 1e-12);
    assert!((neff.n_eff_shock - 1.0 / neff.hhi_shock).abs() < 1e-12);

    // 2. Incomplete shares detection & auto-augmentation.
    let inc_cfg = SyntheticDgpConfig {
        incomplete_shares: true,
        ..SyntheticDgpConfig::default()
    };
    let inc_data = generate_synthetic_shift_share(&inc_cfg).unwrap();
    let agg_raw = ssaggregate(&inc_data, &BhjConfig::default()).unwrap();
    assert!(!agg_raw.share_sum_in_controls);

    // Strict mode rejects uncontrolled incomplete shares.
    let strict_cfg = BhjConfig {
        strict_incomplete_shares: true,
        ..BhjConfig::default()
    };
    assert!(matches!(
        estimate_bhj(&inc_data, &strict_cfg),
        Err(BartikError::IncompleteSharesUncontrolled { .. })
    ));

    // Auto-include share sum restores Proposition 1 exact equivalence (< 1e-13).
    let auto_cfg = BhjConfig {
        auto_include_share_sum: true,
        ..BhjConfig::default()
    };
    let bhj_auto = estimate_bhj(&inc_data, &auto_cfg).unwrap();
    assert!(bhj_auto.aggregate.share_sum_in_controls);
    assert!(
        bhj_auto.parity_diff_vs_ssiv < 1e-13,
        "incomplete auto parity diff = {:e}",
        bhj_auto.parity_diff_vs_ssiv
    );

    // 3. DOF scaling mode exact ratio verification.
    let bhj_hc0 = estimate_bhj(
        &data,
        &BhjConfig {
            dof_correction: DofCorrection::Hc0,
            ..BhjConfig::default()
        },
    )
    .unwrap();
    let bhj_cr1 = estimate_bhj(
        &data,
        &BhjConfig {
            dof_correction: DofCorrection::ClusterCr1,
            ..BhjConfig::default()
        },
    )
    .unwrap();
    let c = bhj_hc0.effective_sample_size.n_clusters as f64;
    let k_act = bhj_hc0.effective_sample_size.k_active as f64;
    let r_q = bhj_hc0.shock_control_rank as f64;
    let expected_ratio = ((c / (c - 1.0)) * ((k_act - 1.0) / (k_act - r_q - 1.0))).sqrt();
    assert!(
        (bhj_cr1.se_bhj / bhj_hc0.se_bhj - expected_ratio).abs() < 1e-13,
        "CR1 ratio mismatch"
    );

    // Single shock cluster with ClusterCr1 returns InvalidParameter.
    let mut one_cluster_data = data.clone();
    one_cluster_data.shock_clusters = Some(vec![0; data.num_shocks()]);
    assert!(matches!(
        estimate_bhj(
            &one_cluster_data,
            &BhjConfig {
                dof_correction: DofCorrection::ClusterCr1,
                ..BhjConfig::default()
            }
        ),
        Err(BartikError::InvalidParameter { .. })
    ));

    // 4. Shock-level and regional-aggregated balance tests (BHJ Table 2).
    let mut rng = Rng::from_seed(31415);
    let shock_cov = Matrix::new(
        data.num_shocks(),
        3,
        (0..3 * data.num_shocks())
            .map(|_| rng.next_normal())
            .collect(),
    )
    .unwrap();
    let s_names = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
    let s_bal = shock_balance_test(&data, &shock_cov, &s_names, &BhjConfig::default()).unwrap();
    assert_eq!(s_bal.rows.len(), 3);
    assert_eq!(s_bal.joint_df, 3);
    assert!(s_bal.joint_wald_chi2 >= 0.0);
    assert!((0.0..=1.0).contains(&s_bal.joint_p_value_chi2));
    assert!(s_bal.joint_f_stat.is_some());

    let reg_cov = Matrix::new(
        data.num_locations(),
        2,
        (0..2 * data.num_locations())
            .map(|_| rng.next_normal())
            .collect(),
    )
    .unwrap();
    let r_names = vec!["r1".to_string(), "r2".to_string()];
    let r_bal_ols = regional_balance_test(
        &data,
        &reg_cov,
        &r_names,
        BalanceMode::ShockLevelOls,
        &BhjConfig::default(),
    )
    .unwrap();
    let r_bal_rf = regional_balance_test(
        &data,
        &reg_cov,
        &r_names,
        BalanceMode::RegionalReducedForm,
        &BhjConfig::default(),
    )
    .unwrap();
    assert_eq!(r_bal_ols.rows.len(), 2);
    assert_eq!(r_bal_rf.rows.len(), 2);

    // Verify RegionalReducedForm coefficient equals location-level RF (B^perp' Omega Z^perp)/(B^perp' Omega B^perp).
    let fwl = compute_fwl_projection(&data, None).unwrap();
    let sqrt_e: Vec<f64> = fwl.weights_norm.iter().map(|w| w.sqrt()).collect();
    let z0 = reg_cov.col(0).unwrap();
    let tilde_z0: Vec<f64> = z0.iter().zip(&sqrt_e).map(|(a, b)| a * b).collect();
    let tilde_z0_p = orthogonalize_against_q(&fwl.q_controls, &tilde_z0).unwrap();
    let z0_p: Vec<f64> = tilde_z0_p.iter().zip(&sqrt_e).map(|(a, b)| a / b).collect();
    let loc_rf = weighted_dot_kahan(&fwl.weights_norm, &fwl.b_perp, &z0_p).unwrap()
        / weighted_dot_kahan(&fwl.weights_norm, &fwl.b_perp, &fwl.b_perp).unwrap();
    assert!(
        (r_bal_rf.rows[0].coef - loc_rf).abs() < 1e-12,
        "regional RF balance mismatch: {} vs {}",
        r_bal_rf.rows[0].coef,
        loc_rf
    );
}

#[test]
fn akm_bhj_exact_equivalence_and_akm0_weak_iv() {
    // Exact AKM vs BHJ equivalence theorem: col(W) = col(S Q) and rank(S) = K <= L.
    // Intercept-only W = 1_L with complete shares S * 1_K = 1_L satisfies col(W) = col(S * 1_K).
    let cfg = SyntheticDgpConfig {
        n_locations: 250,
        n_shocks: 40,
        n_controls: 0,
        n_shock_clusters: 25,
        n_region_clusters: 20,
        true_beta: 1.25,
        first_stage_pi: 2.5,
        shock_mean: 0.4,
        sector_error_sd: 5.0,
        region_error_sd: 0.1,
        incomplete_shares: false,
        seed: 2026_0505,
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();

    // Test both clustered and unclustered equivalence.
    for unclustered in [false, true] {
        let mut d = data.clone();
        if unclustered {
            d.shock_clusters = None;
        }
        let bhj = estimate_bhj(
            &d,
            &BhjConfig {
                dof_correction: DofCorrection::Hc0,
                ..BhjConfig::default()
            },
        )
        .unwrap();
        let akm_proj = estimate_akm(
            &d,
            &AkmConfig {
                shock_mode: AkmShockMode::Projected,
                ..AkmConfig::default()
            },
        )
        .unwrap();
        let akm_obs = estimate_akm(
            &d,
            &AkmConfig {
                shock_mode: AkmShockMode::Observed,
                ..AkmConfig::default()
            },
        )
        .unwrap();

        assert!((akm_proj.beta_hat - bhj.beta_bhj).abs() < 1e-13);
        assert!(
            (akm_proj.se_akm - bhj.se_bhj).abs() < 1e-12,
            "Projected AKM SE ({}) != BHJ HC0 SE ({})",
            akm_proj.se_akm,
            bhj.se_bhj
        );
        assert!(
            (akm_obs.se_akm - bhj.se_bhj).abs() < 1e-13,
            "Observed AKM SE ({}) != BHJ HC0 SE ({})",
            akm_obs.se_akm,
            bhj.se_bhj
        );

        // Strong sector error must make AKM SE substantially larger than naive EHW SE.
        assert!(
            akm_proj.se_akm > akm_proj.se_ehw,
            "expected se_akm ({}) > se_ehw ({})",
            akm_proj.se_akm,
            akm_proj.se_ehw
        );

        // AKM0 CI boundary check: test inverted at CI endpoints must have p-value == alpha.
        if let ConfidenceSet::Bounded { lower, upper } = akm_proj.ci_akm0 {
            let at_lo = estimate_akm(
                &d,
                &AkmConfig {
                    shock_mode: AkmShockMode::Projected,
                    beta0: lower,
                    ..AkmConfig::default()
                },
            )
            .unwrap();
            let at_hi = estimate_akm(
                &d,
                &AkmConfig {
                    shock_mode: AkmShockMode::Projected,
                    beta0: upper,
                    ..AkmConfig::default()
                },
            )
            .unwrap();
            assert!(
                (at_lo.akm0_null_test.p_value - 0.05).abs() < 1e-11,
                "AKM0 lower endpoint p-value = {}",
                at_lo.akm0_null_test.p_value
            );
            assert!(
                (at_hi.akm0_null_test.p_value - 0.05).abs() < 1e-11,
                "AKM0 upper endpoint p-value = {}",
                at_hi.akm0_null_test.p_value
            );
            assert!(akm_proj.ci_akm0.contains(akm_proj.beta_hat));
        } else {
            panic!("expected bounded AKM0 CI under strong first stage");
        }
    }

    // Weak first stage -> unbounded AKM0 confidence set (TwoRays or WholeLine), infinite effective SE.
    let weak_cfg = SyntheticDgpConfig {
        n_locations: 120,
        n_shocks: 25,
        n_controls: 2,
        n_shock_clusters: 8,
        n_region_clusters: 10,
        true_beta: 1.0,
        first_stage_pi: 0.01,
        shock_mean: 0.0,
        sector_error_sd: 0.8,
        region_error_sd: 1.5,
        incomplete_shares: false,
        seed: 7777,
    };
    let weak_data = generate_synthetic_shift_share(&weak_cfg).unwrap();
    let weak_akm = estimate_akm(&weak_data, &AkmConfig::default()).unwrap();
    let z = normal_quantile(0.975).unwrap();
    if weak_akm.first_stage_f_akm < z * z {
        assert!(weak_akm.se_akm0_effective.is_infinite());
        assert!(matches!(
            weak_akm.ci_akm0,
            ConfidenceSet::TwoRays { .. } | ConfidenceSet::WholeLine
        ));
    }

    // Direct akm0_test_at_null evaluation when N_X = 0 remains well-defined!
    let zero_nx = akm0_test_at_null(2.0, 0.0, 4.0, 0.0, 1.0, 0.0).unwrap();
    assert!((zero_nx.t_stat - 1.0).abs() < 1e-14);
    assert!(zero_nx.se_at_beta0.is_infinite());
}

#[test]
fn full_benchmark_scale_722x397_parity() {
    // Full US County Business Patterns / BLS QCEW scale spec: L=722, K=397, p=8.
    let cfg = SyntheticDgpConfig {
        n_locations: 722,
        n_shocks: 397,
        n_controls: 8,
        n_shock_clusters: 40,
        n_region_clusters: 48,
        true_beta: 1.75,
        first_stage_pi: 0.9,
        shock_mean: 0.3,
        sector_error_sd: 0.5,
        region_error_sd: 0.4,
        incomplete_shares: true,
        seed: 2026_0722,
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();

    let ssiv = estimate_ssiv(&data, &SsivConfig::default()).unwrap();
    let rot = compute_rotemberg(&data, &RotembergConfig::default()).unwrap();
    let bhj = estimate_bhj(
        &data,
        &BhjConfig {
            auto_include_share_sum: true,
            ..BhjConfig::default()
        },
    )
    .unwrap();
    let akm = estimate_akm(&data, &AkmConfig::default()).unwrap();

    assert!((rot.alpha_sum - 1.0).abs() < PARITY_TOL);
    assert!(rot.decomposition_error < PARITY_TOL);
    assert!((rot.beta_bartik - ssiv.beta_ssiv).abs() < PARITY_TOL);
    assert!(bhj.parity_diff_vs_ssiv < PARITY_TOL);
    assert!(bhj.aggregate.share_sum_in_controls);
    assert!((akm.beta_hat - ssiv.beta_ssiv).abs() < PARITY_TOL);
    assert!(akm.se_akm.is_finite() && akm.se_akm > 0.0);
    assert!(rot.overid.is_some());
}

#[test]
fn estimate_all_multithread_and_csv_roundtrip_parity() {
    let cfg = SyntheticDgpConfig {
        n_locations: 180,
        n_shocks: 45,
        n_controls: 4,
        n_shock_clusters: 9,
        n_region_clusters: 15,
        seed: 2026_0303,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    let suite_cfg = bartik_core::FullSuiteConfig::default();

    bartik_core::set_num_threads(Some(1));
    let single = bartik_core::estimate_all(&data, &suite_cfg).unwrap();
    bartik_core::set_num_threads(Some(4));
    let multi = bartik_core::estimate_all(&data, &suite_cfg).unwrap();
    bartik_core::set_num_threads(None);

    assert!((single.ssiv.beta_ssiv - multi.ssiv.beta_ssiv).abs() < 1e-13);
    assert!((single.rotemberg.alpha_sum - multi.rotemberg.alpha_sum).abs() < 1e-13);
    assert!((single.bhj.beta_bhj - multi.bhj.beta_bhj).abs() < 1e-13);
    assert!((single.bhj.se_bhj - multi.bhj.se_bhj).abs() < 1e-13);
    assert!((single.akm.se_akm - multi.akm.se_akm).abs() < 1e-13);

    let tmp_path =
        std::env::temp_dir().join(format!("bartik_core_roundtrip_{}.csv", std::process::id()));
    bartik_core::write_shift_share_csv(&tmp_path, &data).unwrap();
    let loaded = bartik_core::load_shift_share_csv(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    let from_csv = bartik_core::estimate_all(&loaded, &suite_cfg).unwrap();
    assert!((from_csv.ssiv.beta_ssiv - single.ssiv.beta_ssiv).abs() < 1e-12);
    assert!((from_csv.bhj.se_bhj - single.bhj.se_bhj).abs() < 1e-12);
    assert!((from_csv.akm.se_akm - single.akm.se_akm).abs() < 1e-12);
}
