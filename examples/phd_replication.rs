//! Worked PhD Empirical Replication & Monte Carlo Finite-Sample Size/Power Study (`bartik-rs`).
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! - **Part 1A (Monte Carlo Coverage, Bias & RMSE):** Design-based shift-share simulations
//!   across `Small (120x30)`, `Medium (250x75)`, `Large (500x150)`, `Incomplete-Shares Omitted`,
//!   and `Weak-IV Stress` regimes (`R = 300` replications each). Compares conventional
//!   EHW and regional cluster-robust CIs against exposure-robust BHJ (`ClusterCr1`),
//!   AKM (`Projected`), and weak-IV-robust null-imposed AKM0 quadratic confidence sets.
//! - **Part 1B (Finite-Sample Power Curve):** Empirical rejection rates for `H_0: beta = 0`
//!   at `alpha = 0.05` across `beta in {0.00, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00}` (`R = 250`).
//! - **Part 2 (Simulated ADH-Style Policy Exercise):** Deterministic synthetic commuting-zone
//!   panel (`L = 722, G = 48, K = 120, C = 20`) modeled on Autor, Dorn & Hanson (2013),
//!   GPSS (2020), BHJ (2022), and AKM (2019) dimensions with full Rotemberg weights,
//!   leave-one-out stability, overidentification (2SLS, LIML, Fuller, GMM2, Sargan, Hansen J),
//!   exposure-robust inference, and Table 2 shock/regional balance tests.
//! - **Part 3 (Publication-Ready LaTeX Tables):** Prints `booktabs` + `threeparttable` tables
//!   directly to stdout.
//!
//! Pure Base Rust: uses `std` and `bartik_core` exclusively, `#![forbid(unsafe_code)]`,
//! and zero `.unwrap()` / `.expect()` / `panic!` calls.

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use bartik_core::linalg::{normal_cdf, normal_quantile};
use bartik_core::{
    compute_fwl_projection, compute_leave_one_out, compute_share_balance, estimate_all,
    estimate_parity_suite, regional_balance_test, set_num_threads, shock_balance_test, AkmConfig,
    AkmShockMode, BalanceMode, BartikError, BhjBalanceResult, BhjConfig, ConfidenceSet,
    DofCorrection, FullSuiteConfig, Matrix, Result, Rng, RotembergConfig, ShiftShareData,
    SsivConfig,
};

const ALPHA: f64 = 0.05;
const TRUE_BETA_COVERAGE: f64 = 1.5;

/// Design-based Monte Carlo specification with fixed share matrix `S` and controls `W`.
#[derive(Debug, Clone)]
struct McRegimeSpec {
    short_label: &'static str,
    n_loc: usize,
    n_shocks: usize,
    n_controls: usize,
    n_shock_clusters: usize,
    n_region_clusters: usize,
    replications: usize,
    true_beta: f64,
    first_stage_pi: f64,
    shock_mean: f64,
    shock_cluster_sd: f64,
    shock_idio_sd: f64,
    sector_error_sd: f64,
    region_error_sd: f64,
    share_sum_bias_lambda: f64,
    include_share_sum_in_controls: bool,
    seed: u64,
}

/// Precomputed fixed design matrix `(S, W, clusters, weights)` for design-based shock randomization.
#[derive(Debug, Clone)]
struct FixedDesign {
    shares: Matrix,
    controls_full: Matrix,
    controls_no_ssum: Matrix,
    shock_clusters: Vec<usize>,
    region_clusters: Vec<usize>,
    weights: Vec<f64>,
    w_gamma: Vec<f64>,
    w_delta: Vec<f64>,
    share_sum_centered: Vec<f64>,
    industry_names: Vec<String>,
}

/// Per-replication outputs stored in canonical replication order `0..R`.
#[derive(Debug, Clone, Copy)]
struct McRepOut {
    beta_ols: f64,
    beta_ssiv: f64,
    k_eff: f64,
    f_kp_bhj: f64,
    f_akm_fs: f64,
    cov_ehw: bool,
    cov_reg: bool,
    cov_bhj: bool,
    cov_akm: bool,
    cov_akm0: bool,
    rej0_ehw: bool,
    rej0_reg: bool,
    rej0_bhj: bool,
    rej0_akm: bool,
    rej0_akm0: bool,
    width_ehw: f64,
    width_reg: f64,
    width_bhj: f64,
    width_akm: f64,
    width_akm0_bounded: Option<f64>,
    akm0_unbounded: bool,
}

/// Aggregated Monte Carlo summary for one regime or power grid point.
#[derive(Debug, Clone)]
struct McSummary {
    short_label: &'static str,
    true_beta: f64,
    replications_ok: usize,
    mean_k_eff: f64,
    median_f_kp: f64,
    median_f_akm: f64,
    ols_bias: f64,
    ssiv_bias: f64,
    ssiv_rmse: f64,
    cov_ehw: f64,
    cov_reg: f64,
    cov_bhj: f64,
    cov_akm: f64,
    cov_akm0: f64,
    rej0_ehw: f64,
    rej0_reg: f64,
    rej0_bhj: f64,
    rej0_akm: f64,
    rej0_akm0: f64,
    mean_w_ehw: f64,
    mean_w_reg: f64,
    mean_w_bhj: f64,
    mean_w_akm: f64,
    mean_w_akm0_bounded: Option<f64>,
    pct_akm0_unbounded: f64,
}

/// Simulated ADH-style commuting-zone empirical replication bundle.
struct EmpiricalBundle {
    data_full: ShiftShareData,
    data_naive: ShiftShareData,
    shock_covs: Matrix,
    shock_cov_names: Vec<String>,
    reg_covs: Matrix,
    reg_cov_names: Vec<String>,
    true_beta: f64,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let t_total = Instant::now();
    let z_crit = normal_quantile(1.0 - ALPHA / 2.0)?;
    let n_threads = thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(1);

    println!("==========================================================================================");
    println!("  bartik-rs | Deepening Pass 3: PhD Empirical Replication & Monte Carlo Power Study");
    println!(
        "  Zero-dependency pure Base Rust | alpha = {ALPHA:.2} | Host worker threads = {n_threads}"
    );
    println!("==========================================================================================");
    println!();

    // Disable nested internal threads during outer Monte Carlo fan-out.
    set_num_threads(Some(1));

    // -------------------------------------------------------------------------
    // PART 1A: Monte Carlo Finite-Sample Bias, RMSE & 95% CI Coverage
    // -------------------------------------------------------------------------
    let t_mc = Instant::now();
    let regimes = vec![
        McRegimeSpec {
            short_label: "Small (120x30)",
            n_loc: 120,
            n_shocks: 30,
            n_controls: 3,
            n_shock_clusters: 15,
            n_region_clusters: 15,
            replications: 300,
            true_beta: TRUE_BETA_COVERAGE,
            first_stage_pi: 2.00,
            shock_mean: 1.50,
            shock_cluster_sd: 0.90,
            shock_idio_sd: 1.40,
            sector_error_sd: 1.80,
            region_error_sd: 0.25,
            share_sum_bias_lambda: 2.20,
            include_share_sum_in_controls: true,
            seed: 2026_1001,
        },
        McRegimeSpec {
            short_label: "Medium (250x75)",
            n_loc: 250,
            n_shocks: 75,
            n_controls: 3,
            n_shock_clusters: 25,
            n_region_clusters: 25,
            replications: 300,
            true_beta: TRUE_BETA_COVERAGE,
            first_stage_pi: 2.20,
            shock_mean: 1.50,
            shock_cluster_sd: 0.90,
            shock_idio_sd: 1.40,
            sector_error_sd: 1.80,
            region_error_sd: 0.25,
            share_sum_bias_lambda: 2.20,
            include_share_sum_in_controls: true,
            seed: 2026_2001,
        },
        McRegimeSpec {
            short_label: "Large (500x150)",
            n_loc: 500,
            n_shocks: 150,
            n_controls: 3,
            n_shock_clusters: 50,
            n_region_clusters: 40,
            replications: 300,
            true_beta: TRUE_BETA_COVERAGE,
            first_stage_pi: 2.50,
            shock_mean: 1.50,
            shock_cluster_sd: 0.90,
            shock_idio_sd: 1.40,
            sector_error_sd: 1.80,
            region_error_sd: 0.25,
            share_sum_bias_lambda: 2.20,
            include_share_sum_in_controls: true,
            seed: 2026_3001,
        },
        McRegimeSpec {
            short_label: "No S_l (250x75)",
            n_loc: 250,
            n_shocks: 75,
            n_controls: 3,
            n_shock_clusters: 25,
            n_region_clusters: 25,
            replications: 300,
            true_beta: TRUE_BETA_COVERAGE,
            first_stage_pi: 2.20,
            shock_mean: 1.50,
            shock_cluster_sd: 0.90,
            shock_idio_sd: 1.40,
            sector_error_sd: 1.80,
            region_error_sd: 0.25,
            share_sum_bias_lambda: 2.20,
            include_share_sum_in_controls: false,
            seed: 2026_2001,
        },
        McRegimeSpec {
            short_label: "Weak-IV (250x75)",
            n_loc: 250,
            n_shocks: 75,
            n_controls: 3,
            n_shock_clusters: 25,
            n_region_clusters: 25,
            replications: 300,
            true_beta: TRUE_BETA_COVERAGE,
            first_stage_pi: 0.55,
            shock_mean: 1.50,
            shock_cluster_sd: 0.90,
            shock_idio_sd: 1.40,
            sector_error_sd: 1.80,
            region_error_sd: 0.25,
            share_sum_bias_lambda: 2.20,
            include_share_sum_in_controls: true,
            seed: 2026_4001,
        },
    ];

    let mut coverage_summaries = Vec::with_capacity(regimes.len());
    for spec in &regimes {
        coverage_summaries.push(run_mc_regime(spec, z_crit, n_threads)?);
    }

    // -------------------------------------------------------------------------
    // PART 1B: Finite-Sample Power Curve (H_0: beta = 0, alpha = 0.05)
    // -------------------------------------------------------------------------
    let beta_grid = [0.00, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50];
    let mut power_summaries = Vec::with_capacity(beta_grid.len());
    for (idx, &beta_val) in beta_grid.iter().enumerate() {
        let pspec = McRegimeSpec {
            short_label: "Power",
            n_loc: 250,
            n_shocks: 75,
            n_controls: 3,
            n_shock_clusters: 25,
            n_region_clusters: 25,
            replications: 250,
            true_beta: beta_val,
            first_stage_pi: 2.20,
            shock_mean: 1.50,
            shock_cluster_sd: 0.90,
            shock_idio_sd: 1.40,
            sector_error_sd: 1.80,
            region_error_sd: 0.25,
            share_sum_bias_lambda: 2.20,
            include_share_sum_in_controls: true,
            seed: 2026_5000 + (idx as u64) * 1000,
        };
        power_summaries.push(run_mc_regime(&pspec, z_crit, n_threads)?);
    }
    let mc_ms = t_mc.elapsed().as_secs_f64() * 1000.0;

    print_mc_coverage_report(&coverage_summaries, mc_ms);
    print_mc_power_report(&power_summaries);

    // -------------------------------------------------------------------------
    // PART 2: Worked Empirical-Style Policy Exercise (Simulated ADH-Style Panel)
    // -------------------------------------------------------------------------
    set_num_threads(None);
    let t_emp = Instant::now();
    let emp = build_simulated_adh_panel()?;

    let naive_cfg = FullSuiteConfig {
        ssiv: SsivConfig {
            dof_correction: DofCorrection::Hc1,
            ..SsivConfig::default()
        },
        rotemberg: RotembergConfig {
            top_k: 5,
            compute_overid: false,
            compute_industry_ar_ci: false,
            ..RotembergConfig::default()
        },
        bhj: BhjConfig {
            dof_correction: DofCorrection::ClusterCr1,
            auto_include_share_sum: false,
            ..BhjConfig::default()
        },
        akm: AkmConfig {
            shock_mode: AkmShockMode::Projected,
            ..AkmConfig::default()
        },
    };
    let naive_res = estimate_all(&emp.data_naive, &naive_cfg)?;

    let full_cfg = FullSuiteConfig {
        ssiv: SsivConfig {
            dof_correction: DofCorrection::Hc1,
            ..SsivConfig::default()
        },
        rotemberg: RotembergConfig {
            top_k: 5,
            compute_overid: true,
            compute_industry_ar_ci: true,
            fuller_a1: 1.0,
            fuller_a2: 4.0,
            ..RotembergConfig::default()
        },
        bhj: BhjConfig {
            dof_correction: DofCorrection::ClusterCr1,
            auto_include_share_sum: false,
            ..BhjConfig::default()
        },
        akm: AkmConfig {
            shock_mode: AkmShockMode::Projected,
            ..AkmConfig::default()
        },
    };
    let full_fwl = compute_fwl_projection(&emp.data_full, None)?;
    let parity_res = estimate_parity_suite(&emp.data_full, &full_cfg)?;
    let bhj_hc0_cfg = BhjConfig {
        dof_correction: DofCorrection::Hc0,
        auto_include_share_sum: false,
        ..BhjConfig::default()
    };
    let bhj_hc0 = bartik_core::estimate_bhj(&emp.data_full, &bhj_hc0_cfg)?;

    let top_indices = &parity_res.suite.rotemberg.top_industry_indices;
    let loo_rows = compute_leave_one_out(&emp.data_full, top_indices)?;
    let top1_idx = top_indices.first().copied();
    let share_bal_top1 =
        compute_share_balance(&emp.data_full, &emp.reg_covs, &emp.reg_cov_names, top1_idx)?;
    let share_bal_bartik =
        compute_share_balance(&emp.data_full, &emp.reg_covs, &emp.reg_cov_names, None)?;

    let shock_bal = shock_balance_test(
        &emp.data_full,
        &emp.shock_covs,
        &emp.shock_cov_names,
        &full_cfg.bhj,
    )?;
    let reg_bal_ols = regional_balance_test(
        &emp.data_full,
        &emp.reg_covs,
        &emp.reg_cov_names,
        BalanceMode::ShockLevelOls,
        &full_cfg.bhj,
    )?;
    let reg_bal_rf = regional_balance_test(
        &emp.data_full,
        &emp.reg_covs,
        &emp.reg_cov_names,
        BalanceMode::RegionalReducedForm,
        &full_cfg.bhj,
    )?;
    let emp_ms = t_emp.elapsed().as_secs_f64() * 1000.0;

    print_empirical_report(
        &emp,
        full_fwl.share_sum_residual_ratio,
        &naive_res,
        &parity_res,
        &bhj_hc0,
        &loo_rows,
        &share_bal_top1,
        &share_bal_bartik,
        &shock_bal,
        &reg_bal_ols,
        &reg_bal_rf,
        emp_ms,
    )?;

    // -------------------------------------------------------------------------
    // PART 3: Publication-Ready LaTeX Tables
    // -------------------------------------------------------------------------
    print_latex_tables(
        &coverage_summaries,
        &power_summaries,
        &emp,
        &naive_res,
        &parity_res,
        &loo_rows,
        &shock_bal,
        &reg_bal_ols,
        &reg_bal_rf,
    )?;

    println!();
    println!(
        "Completed full replication & Monte Carlo study in {:.2} s.",
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}

fn build_fixed_design(spec: &McRegimeSpec) -> Result<FixedDesign> {
    let mut rng = Rng::from_seed(spec.seed.wrapping_add(0xD00D_CAFE));
    let n_loc = spec.n_loc;
    let n_shocks = spec.n_shocks;
    let n_ctrl = spec.n_controls;

    // Heterogeneous concentrated Dirichlet so K_eff < K realistically and Var(B_l) stays strong.
    let mut alphas = Vec::with_capacity(n_shocks);
    for k in 0..n_shocks {
        alphas.push(0.10 + 0.85 / ((k + 2) as f64).powf(0.75));
    }

    let mut share_data = vec![0.0; n_loc * n_shocks];
    let mut share_sums = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let mut row = rng.next_dirichlet(&alphas)?;
        let total_share = 0.25 + 0.60 * rng.next_beta(2.0, 2.0)?;
        for v in &mut row {
            *v *= total_share;
        }
        share_data[l * n_shocks..(l + 1) * n_shocks].copy_from_slice(&row);
        share_sums.push(total_share);
    }
    let shares = Matrix::new(n_loc, n_shocks, share_data)?;

    let mean_ssum = share_sums.iter().sum::<f64>() / (n_loc as f64);
    let share_sum_centered: Vec<f64> = share_sums.iter().map(|&s| s - mean_ssum).collect();

    let mut w_no_ssum_data = vec![0.0; n_loc * n_ctrl];
    let mut w_full_data = vec![0.0; n_loc * (n_ctrl + 1)];
    for l in 0..n_loc {
        for j in 0..n_ctrl {
            let val = rng.next_normal();
            w_no_ssum_data[l * n_ctrl + j] = val;
            w_full_data[l * (n_ctrl + 1) + j] = val;
        }
        w_full_data[l * (n_ctrl + 1) + n_ctrl] = share_sums[l];
    }
    let controls_no_ssum = Matrix::new(n_loc, n_ctrl, w_no_ssum_data)?;
    let controls_full = Matrix::new(n_loc, n_ctrl + 1, w_full_data)?;

    let gamma: Vec<f64> = (0..n_ctrl).map(|j| 0.30 / ((j + 1) as f64)).collect();
    let delta: Vec<f64> = (0..n_ctrl).map(|j| -0.25 / ((j + 1) as f64)).collect();
    let mut w_gamma = Vec::with_capacity(n_loc);
    let mut w_delta = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let row = controls_no_ssum.row(l)?;
        let mut g_acc = 0.0;
        let mut d_acc = 0.0;
        for j in 0..n_ctrl {
            g_acc += row[j] * gamma[j];
            d_acc += row[j] * delta[j];
        }
        w_gamma.push(g_acc);
        w_delta.push(d_acc);
    }

    let shock_clusters: Vec<usize> = (0..n_shocks)
        .map(|k| (k * spec.n_shock_clusters) / n_shocks)
        .collect();
    let region_clusters: Vec<usize> = (0..n_loc)
        .map(|l| (l * spec.n_region_clusters) / n_loc)
        .collect();
    let weights = vec![1.0; n_loc];
    let industry_names: Vec<String> = (0..n_shocks).map(|k| format!("ind_{k:03}")).collect();

    Ok(FixedDesign {
        shares,
        controls_full,
        controls_no_ssum,
        shock_clusters,
        region_clusters,
        weights,
        w_gamma,
        w_delta,
        share_sum_centered,
        industry_names,
    })
}

fn simulate_one_rep(
    spec: &McRegimeSpec,
    design: &FixedDesign,
    rep_idx: usize,
    z_crit: f64,
) -> Result<Option<McRepOut>> {
    let mut rng = Rng::from_seed(spec.seed.wrapping_add((rep_idx as u64 + 1) * 0x9E37_79B9));
    let n_loc = spec.n_loc;
    let n_shocks = spec.n_shocks;
    let n_sc = spec.n_shock_clusters;

    let mut cluster_g = Vec::with_capacity(n_sc);
    let mut cluster_eta = Vec::with_capacity(n_sc);
    for _ in 0..n_sc {
        cluster_g.push(spec.shock_cluster_sd * rng.next_normal());
        cluster_eta.push(0.65 * spec.sector_error_sd * rng.next_normal());
    }

    let mut shocks = Vec::with_capacity(n_shocks);
    let mut eta = Vec::with_capacity(n_shocks);
    for &c in &design.shock_clusters {
        shocks.push(spec.shock_mean + cluster_g[c] + spec.shock_idio_sd * rng.next_normal());
        eta.push(cluster_eta[c] + 0.75 * spec.sector_error_sd * rng.next_normal());
    }

    let bartik = design.shares.matvec(&shocks)?;
    let sector_err = design.shares.matvec(&eta)?;

    let mut x = Vec::with_capacity(n_loc);
    let mut y = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let common_endo = 0.35 * rng.next_normal();
        let v_l = 0.25 * rng.next_normal() + common_endo;
        let nu_l = spec.region_error_sd * rng.next_normal()
            + 0.70 * common_endo
            + spec.share_sum_bias_lambda * design.share_sum_centered[l];
        let x_l = 0.50 + spec.first_stage_pi * bartik[l] + design.w_gamma[l] + v_l;
        let y_l = 1.00 + spec.true_beta * x_l + design.w_delta[l] + sector_err[l] + nu_l;
        x.push(x_l);
        y.push(y_l);
    }

    let mut data = ShiftShareData::new(y, x, design.shares.clone(), shocks);
    data.controls = Some(if spec.include_share_sum_in_controls {
        design.controls_full.clone()
    } else {
        design.controls_no_ssum.clone()
    });
    data.weights = Some(design.weights.clone());
    data.shock_clusters = Some(design.shock_clusters.clone());
    data.region_clusters = Some(design.region_clusters.clone());
    data.industry_names = Some(design.industry_names.clone());

    let fwl = match compute_fwl_projection(&data, None) {
        Ok(f) => f,
        Err(BartikError::ZeroDenominator { .. } | BartikError::SingularMatrix { .. }) => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    let ssiv_cfg = SsivConfig {
        alpha: ALPHA,
        beta0: 0.0,
        dof_correction: DofCorrection::Hc1,
        reduced_form: false,
    };
    let ssiv = match bartik_core::estimate_ssiv(&data, &ssiv_cfg) {
        Ok(r) => r,
        Err(BartikError::ZeroDenominator { .. } | BartikError::SingularMatrix { .. }) => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    let bhj_cfg = BhjConfig {
        dof_correction: DofCorrection::ClusterCr1,
        include_shock_intercept: true,
        auto_include_share_sum: false,
        strict_incomplete_shares: false,
        alpha: ALPHA,
        beta0: 0.0,
    };
    let bhj = match bartik_core::estimate_bhj(&data, &bhj_cfg) {
        Ok(r) => r,
        Err(BartikError::ZeroDenominator { .. } | BartikError::SingularMatrix { .. }) => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    let akm_cfg = AkmConfig {
        shock_mode: AkmShockMode::Projected,
        alpha: ALPHA,
        beta0: 0.0,
        is_reduced_form: false,
        include_shock_intercept: true,
    };
    let akm = match bartik_core::estimate_akm(&data, &akm_cfg) {
        Ok(r) => r,
        Err(BartikError::ZeroDenominator { .. } | BartikError::SingularMatrix { .. }) => {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };

    let _ = fwl.control_rank;
    let b = ssiv.beta_ssiv;
    let se_ehw = ssiv.se_ehw;
    let se_reg = ssiv.se_regional_cluster.unwrap_or(se_ehw);
    let se_bhj = bhj.se_bhj;
    let se_akm = akm.se_akm;

    let ci_ehw = ConfidenceSet::Bounded {
        lower: b - z_crit * se_ehw,
        upper: b + z_crit * se_ehw,
    };
    let ci_reg = ConfidenceSet::Bounded {
        lower: b - z_crit * se_reg,
        upper: b + z_crit * se_reg,
    };

    let (width_akm0_bounded, akm0_unbounded) = match akm.ci_akm0 {
        ConfidenceSet::Bounded { lower, upper } => (Some(upper - lower), false),
        _ => (None, true),
    };

    Ok(Some(McRepOut {
        beta_ols: ssiv.beta_ols,
        beta_ssiv: b,
        k_eff: bhj.effective_sample_size.n_eff_shock,
        f_kp_bhj: bhj.first_stage_f_kp,
        f_akm_fs: akm.first_stage_f_akm,
        cov_ehw: ci_ehw.contains(spec.true_beta),
        cov_reg: ci_reg.contains(spec.true_beta),
        cov_bhj: bhj.ci.contains(spec.true_beta),
        cov_akm: akm.ci_akm.contains(spec.true_beta),
        cov_akm0: akm.ci_akm0.contains(spec.true_beta),
        rej0_ehw: !ci_ehw.contains(0.0),
        rej0_reg: !ci_reg.contains(0.0),
        rej0_bhj: !bhj.ci.contains(0.0),
        rej0_akm: !akm.ci_akm.contains(0.0),
        rej0_akm0: !akm.ci_akm0.contains(0.0),
        width_ehw: 2.0 * z_crit * se_ehw,
        width_reg: 2.0 * z_crit * se_reg,
        width_bhj: 2.0 * z_crit * se_bhj,
        width_akm: 2.0 * z_crit * se_akm,
        width_akm0_bounded,
        akm0_unbounded,
    }))
}

fn run_mc_regime(spec: &McRegimeSpec, z_crit: f64, n_threads: usize) -> Result<McSummary> {
    let design = build_fixed_design(spec)?;
    let total = spec.replications;
    let workers = n_threads.min(total).max(1);
    let chunk_size = total.div_ceil(workers);

    let mut chunk_results: Vec<Result<Vec<Option<McRepOut>>>> = Vec::with_capacity(workers);
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk_size;
            let end = (start + chunk_size).min(total);
            if start >= end {
                continue;
            }
            let design_ref = &design;
            handles.push(s.spawn(move || -> Result<Vec<Option<McRepOut>>> {
                let mut local = Vec::with_capacity(end - start);
                for r in start..end {
                    local.push(simulate_one_rep(spec, design_ref, r, z_crit)?);
                }
                Ok(local)
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => chunk_results.push(res),
                Err(_) => chunk_results.push(Err(BartikError::IoError(
                    "worker thread panicked in Monte Carlo simulation".to_string(),
                ))),
            }
        }
    });

    let mut reps = Vec::with_capacity(total);
    for cr in chunk_results {
        reps.extend(cr?.into_iter().flatten());
    }

    if reps.is_empty() {
        return Err(BartikError::EmptyData("monte carlo valid replications"));
    }

    let n = reps.len() as f64;
    let mut f_kp_vals = Vec::with_capacity(reps.len());
    let mut f_akm_vals = Vec::with_capacity(reps.len());
    let mut sum_k_eff = 0.0;
    let mut sum_ols_err = 0.0;
    let mut sum_ssiv_err = 0.0;
    let mut sum_ssiv_sq = 0.0;
    let mut c_ehw = 0_usize;
    let mut c_reg = 0_usize;
    let mut c_bhj = 0_usize;
    let mut c_akm = 0_usize;
    let mut c_akm0 = 0_usize;
    let mut r_ehw = 0_usize;
    let mut r_reg = 0_usize;
    let mut r_bhj = 0_usize;
    let mut r_akm = 0_usize;
    let mut r_akm0 = 0_usize;
    let mut w_ehw = 0.0;
    let mut w_reg = 0.0;
    let mut w_bhj = 0.0;
    let mut w_akm = 0.0;
    let mut w_akm0_sum = 0.0;
    let mut w_akm0_cnt = 0_usize;
    let mut unbounded_cnt = 0_usize;

    for r in &reps {
        f_kp_vals.push(r.f_kp_bhj);
        f_akm_vals.push(r.f_akm_fs);
        sum_k_eff += r.k_eff;
        let eo = r.beta_ols - spec.true_beta;
        let es = r.beta_ssiv - spec.true_beta;
        sum_ols_err += eo;
        sum_ssiv_err += es;
        sum_ssiv_sq += es * es;
        if r.cov_ehw {
            c_ehw += 1;
        }
        if r.cov_reg {
            c_reg += 1;
        }
        if r.cov_bhj {
            c_bhj += 1;
        }
        if r.cov_akm {
            c_akm += 1;
        }
        if r.cov_akm0 {
            c_akm0 += 1;
        }
        if r.rej0_ehw {
            r_ehw += 1;
        }
        if r.rej0_reg {
            r_reg += 1;
        }
        if r.rej0_bhj {
            r_bhj += 1;
        }
        if r.rej0_akm {
            r_akm += 1;
        }
        if r.rej0_akm0 {
            r_akm0 += 1;
        }
        w_ehw += r.width_ehw;
        w_reg += r.width_reg;
        w_bhj += r.width_bhj;
        w_akm += r.width_akm;
        if let Some(wb) = r.width_akm0_bounded {
            w_akm0_sum += wb;
            w_akm0_cnt += 1;
        }
        if r.akm0_unbounded {
            unbounded_cnt += 1;
        }
    }

    Ok(McSummary {
        short_label: spec.short_label,
        true_beta: spec.true_beta,
        replications_ok: reps.len(),
        mean_k_eff: sum_k_eff / n,
        median_f_kp: median_inplace(&mut f_kp_vals),
        median_f_akm: median_inplace(&mut f_akm_vals),
        ols_bias: sum_ols_err / n,
        ssiv_bias: sum_ssiv_err / n,
        ssiv_rmse: (sum_ssiv_sq / n).sqrt(),
        cov_ehw: 100.0 * (c_ehw as f64) / n,
        cov_reg: 100.0 * (c_reg as f64) / n,
        cov_bhj: 100.0 * (c_bhj as f64) / n,
        cov_akm: 100.0 * (c_akm as f64) / n,
        cov_akm0: 100.0 * (c_akm0 as f64) / n,
        rej0_ehw: 100.0 * (r_ehw as f64) / n,
        rej0_reg: 100.0 * (r_reg as f64) / n,
        rej0_bhj: 100.0 * (r_bhj as f64) / n,
        rej0_akm: 100.0 * (r_akm as f64) / n,
        rej0_akm0: 100.0 * (r_akm0 as f64) / n,
        mean_w_ehw: w_ehw / n,
        mean_w_reg: w_reg / n,
        mean_w_bhj: w_bhj / n,
        mean_w_akm: w_akm / n,
        mean_w_akm0_bounded: if w_akm0_cnt > 0 {
            Some(w_akm0_sum / (w_akm0_cnt as f64))
        } else {
            None
        },
        pct_akm0_unbounded: 100.0 * (unbounded_cnt as f64) / n,
    })
}

fn median_inplace(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m == 0 {
        return f64::NAN;
    }
    if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

/// Builds a deterministic simulated ADH-style commuting-zone panel (`L=722, G=48, K=120, C=20`).
fn build_simulated_adh_panel() -> Result<EmpiricalBundle> {
    let mut rng = Rng::from_seed(2026_0413);
    let n_loc = 722_usize;
    let n_states = 48_usize;
    let n_shocks = 120_usize;
    let n_sectors = 20_usize;
    let n_base_ctrl = 5_usize;
    let true_beta = -0.60_f64;

    // Realistic leading industry labels for readability (remaining indexed systematically).
    let named_top = [
        "Electronic Computers (SIC 3571)",
        "Semiconductors & Related (SIC 3674)",
        "Games, Toys & Children's (SIC 3944)",
        "Household Audio & Video (SIC 3651)",
        "Apparel & Cut-and-Sew (SIC 2331)",
        "Wood Household Furniture (SIC 2511)",
        "Footwear, Leather & Sports (SIC 3143)",
        "Broadwoven Cotton Mills (SIC 2211)",
        "Plastics Products, NEC (SIC 3089)",
        "Printed Circuit Boards (SIC 3672)",
        "Electric Lamps & Lighting (SIC 3641)",
        "Motor Vehicle Parts (SIC 3714)",
    ];
    let industry_names: Vec<String> = (0..n_shocks)
        .map(|k| {
            if k < named_top.len() {
                named_top[k].to_string()
            } else {
                format!("Mfg. Industry SIC-{:04}", 2000 + k * 15)
            }
        })
        .collect();

    // Sector-level clustering (20 2-digit SIC clusters, 6 industries each).
    let shock_clusters: Vec<usize> = (0..n_shocks).map(|k| (k * n_sectors) / n_shocks).collect();
    let region_clusters: Vec<usize> = (0..n_loc).map(|l| (l * n_states) / n_loc).collect();

    // Heterogeneous concentrated Dirichlet so top sectors carry realistic Rotemberg weight
    // and first-stage variation remains strong across all L = 722 commuting zones.
    let mut alphas = Vec::with_capacity(n_shocks);
    for k in 0..n_shocks {
        let base = if k < 6 {
            1.6 - 0.14 * (k as f64)
        } else {
            0.09 + 0.55 / ((k + 3) as f64).powf(0.75)
        };
        alphas.push(base);
    }

    let mut share_data = vec![0.0; n_loc * n_shocks];
    let mut share_sums = Vec::with_capacity(n_loc);
    let mut weights = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let mut row = rng.next_dirichlet(&alphas)?;
        // Incomplete manufacturing employment share S_l in [0.06, 0.42] (non-mfg is omitted).
        let total_mfg_share = 0.06 + 0.36 * rng.next_beta(2.2, 2.8)?;
        for v in &mut row {
            *v *= total_mfg_share;
        }
        share_data[l * n_shocks..(l + 1) * n_shocks].copy_from_slice(&row);
        share_sums.push(total_mfg_share);
        // Log-normal baseline commuting-zone working-age population weights.
        let pop = (10.8 + 0.85 * rng.next_normal()).exp();
        weights.push(pop);
    }
    let shares = Matrix::new(n_loc, n_shocks, share_data)?;

    let mean_ssum = share_sums.iter().sum::<f64>() / (n_loc as f64);

    // Pre-determined shock-level characteristics (independent of shock realization under H_0).
    let mut shock_cov_data = vec![0.0; n_shocks * 3];
    for k in 0..n_shocks {
        shock_cov_data[k * 3] = 3.5 + 1.8 * rng.next_normal(); // tariff_1990 (%)
        shock_cov_data[k * 3 + 1] = 0.8 * rng.next_normal(); // capital_intensity_1990 (z)
        shock_cov_data[k * 3 + 2] = 0.7 * rng.next_normal(); // skill_intensity_1990 (z)
    }
    let shock_covs = Matrix::new(n_shocks, 3, shock_cov_data)?;
    let shock_cov_names = vec![
        "tariff_1990".to_string(),
        "capital_intensity_1990".to_string(),
        "skill_intensity_1990".to_string(),
    ];

    // China-style import exposure shocks g_k (positive mean mu_g = 2.6, sector-correlated).
    let mut sec_g = Vec::with_capacity(n_sectors);
    let mut sec_eta = Vec::with_capacity(n_sectors);
    for _ in 0..n_sectors {
        sec_g.push(1.25 * rng.next_normal());
        sec_eta.push(1.80 * rng.next_normal());
    }
    let mut shocks = Vec::with_capacity(n_shocks);
    let mut eta = Vec::with_capacity(n_shocks);
    for (k, &c) in shock_clusters.iter().enumerate() {
        let boost = match k {
            0 => 4.2,
            1 => 3.5,
            2 => 3.1,
            3 => 2.7,
            4 => 2.2,
            _ => 0.0,
        };
        shocks.push(2.60 + boost + sec_g[c] + 1.85 * rng.next_normal());
        eta.push(sec_eta[c] + 1.25 * rng.next_normal());
    }

    let bartik = shares.matvec(&shocks)?;
    let sector_err = shares.matvec(&eta)?;

    // Five baseline regional controls + incomplete manufacturing share sum S_l.
    let mut w_naive_data = vec![0.0; n_loc * n_base_ctrl];
    let mut w_full_data = vec![0.0; n_loc * (n_base_ctrl + 1)];
    for l in 0..n_loc {
        let college = 0.20 + 0.07 * rng.next_normal();
        let foreign = 0.08 + 0.06 * rng.next_normal();
        let flfp = 0.56 + 0.06 * rng.next_normal();
        let routine = 0.31 + 0.05 * rng.next_normal();
        let log_pop = weights[l].ln() - 10.8;
        let row = [college, foreign, flfp, routine, log_pop];
        w_naive_data[l * n_base_ctrl..(l + 1) * n_base_ctrl].copy_from_slice(&row);
        w_full_data[l * (n_base_ctrl + 1)..l * (n_base_ctrl + 1) + n_base_ctrl]
            .copy_from_slice(&row);
        w_full_data[l * (n_base_ctrl + 1) + n_base_ctrl] = share_sums[l];
    }
    let controls_naive = Matrix::new(n_loc, n_base_ctrl, w_naive_data)?;
    let controls_full = Matrix::new(n_loc, n_base_ctrl + 1, w_full_data)?;

    let gamma = [0.8, 0.5, -0.4, 1.1, 0.2];
    let delta = [1.4, -0.6, 0.9, -1.2, 0.3];

    let mut x = Vec::with_capacity(n_loc);
    let mut y = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let row = controls_naive.row(l)?;
        let mut wg = 0.0;
        let mut wd = 0.0;
        for j in 0..n_base_ctrl {
            wg += row[j] * gamma[j];
            wd += row[j] * delta[j];
        }
        // Positive demand endogeneity makes OLS visibly attenuated upward vs true_beta = -0.60.
        let demand_shock = 0.45 * rng.next_normal();
        let v_l = 0.25 * rng.next_normal() + demand_shock;
        // Secular decline linked to manufacturing share S_l creates OVB if S_l is omitted.
        let ssum_effect = -6.50 * (share_sums[l] - mean_ssum);
        let nu_l = 0.35 * rng.next_normal() + 0.90 * demand_shock + ssum_effect;

        let x_l = 0.35 + 1.35 * bartik[l] + wg + v_l;
        let y_l = -1.20 + true_beta * x_l + wd + sector_err[l] + nu_l;
        x.push(x_l);
        y.push(y_l);
    }

    // Pre-period regional balance covariates (independent of shocks under valid quasi-random design).
    let mut reg_cov_data = vec![0.0; n_loc * 3];
    for l in 0..n_loc {
        reg_cov_data[l * 3] = -0.4 + 1.1 * rng.next_normal(); // mfg_emp_trend_1980
        reg_cov_data[l * 3 + 1] = 0.8 + 0.9 * rng.next_normal(); // wage_growth_1980
        reg_cov_data[l * 3 + 2] = 0.14 + 0.03 * rng.next_normal(); // youth_share_1990
    }
    let reg_covs = Matrix::new(n_loc, 3, reg_cov_data)?;
    let reg_cov_names = vec![
        "mfg_emp_trend_1980".to_string(),
        "wage_growth_1980".to_string(),
        "youth_share_1990".to_string(),
    ];

    let mut data_full = ShiftShareData::new(y.clone(), x.clone(), shares.clone(), shocks.clone());
    data_full.controls = Some(controls_full);
    data_full.weights = Some(weights.clone());
    data_full.shock_clusters = Some(shock_clusters.clone());
    data_full.region_clusters = Some(region_clusters.clone());
    data_full.industry_names = Some(industry_names.clone());
    data_full.validate()?;

    let mut data_naive = ShiftShareData::new(y, x, shares, shocks);
    data_naive.controls = Some(controls_naive);
    data_naive.weights = Some(weights);
    data_naive.shock_clusters = Some(shock_clusters);
    data_naive.region_clusters = Some(region_clusters);
    data_naive.industry_names = Some(industry_names);
    data_naive.validate()?;

    Ok(EmpiricalBundle {
        data_full,
        data_naive,
        shock_covs,
        shock_cov_names,
        reg_covs,
        reg_cov_names,
        true_beta,
    })
}

fn format_ci(ci: ConfidenceSet) -> String {
    match ci {
        ConfidenceSet::Bounded { lower, upper } => format!("[{lower:>7.4}, {upper:>7.4}]"),
        ConfidenceSet::TwoRays {
            left_upper,
            right_lower,
        } => format!("(-inf,{left_upper:.2}]U[{right_lower:.2},+inf)"),
        ConfidenceSet::WholeLine => "(-inf, +inf)".to_string(),
        ConfidenceSet::HalfLineLower { lower } => format!("[{lower:.2}, +inf)"),
        ConfidenceSet::HalfLineUpper { upper } => format!("(-inf, {upper:.2}]"),
        ConfidenceSet::Empty => "EMPTY".to_string(),
    }
}

fn print_mc_coverage_report(summaries: &[McSummary], mc_ms: f64) {
    println!("------------------------------------------------------------------------------------------");
    println!(
        "  PART 1A: Monte Carlo Finite-Sample Bias, RMSE & 95% CI Coverage (true_beta = {TRUE_BETA_COVERAGE:.2}, {mc_ms:.1} ms)"
    );
    println!("------------------------------------------------------------------------------------------");
    println!(
        "  {:<18} {:>4} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} | {:>5} {:>5} {:>5} {:>5} {:>5} {:>6}",
        "Regime",
        "R",
        "K_eff",
        "F_KP",
        "F_AKM",
        "Bias",
        "RMSE",
        "OLS_B",
        "EHW%",
        "Reg%",
        "BHJ%",
        "AKM%",
        "AKM0%",
        "Unbd%"
    );
    println!(
        "  {:-<18} {:-<4} {:-<6} {:-<7} {:-<7} {:-<7} {:-<7} {:-<7} + {:-<5} {:-<5} {:-<5} {:-<5} {:-<5} {:-<6}",
        "", "", "", "", "", "", "", "", "", "", "", "", "", ""
    );
    for s in summaries {
        println!(
            "  {:<18} {:>4} {:>6.1} {:>7.1} {:>7.1} {:>+7.4} {:>7.4} {:>+7.4} | {:>5.1} {:>5.1} {:>5.1} {:>5.1} {:>5.1} {:>6.1}",
            s.short_label,
            s.replications_ok,
            s.mean_k_eff,
            s.median_f_kp,
            s.median_f_akm,
            s.ssiv_bias,
            s.ssiv_rmse,
            s.ols_bias,
            s.cov_ehw,
            s.cov_reg,
            s.cov_bhj,
            s.cov_akm,
            s.cov_akm0,
            s.pct_akm0_unbounded,
        );
    }
    println!();
    println!("  Mean 95% CI Width (bounded sets only for AKM0):");
    println!(
        "  {:<18} {:>9} {:>9} {:>9} {:>9} {:>14}",
        "Regime", "EHW", "Reg-CR1", "BHJ-CR1", "AKM", "AKM0(bounded)"
    );
    for s in summaries {
        let w_akm0 = s
            .mean_w_akm0_bounded
            .map_or_else(|| "     N/A".to_string(), |v| format!("{v:>9.4}"));
        println!(
            "  {:<18} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>14}",
            s.short_label, s.mean_w_ehw, s.mean_w_reg, s.mean_w_bhj, s.mean_w_akm, w_akm0
        );
    }
    println!();
}

fn print_mc_power_report(power: &[McSummary]) {
    println!("------------------------------------------------------------------------------------------");
    println!(
        "  PART 1B: Empirical Size & Power Curve (H_0: beta = 0, alpha = 0.05, L=250, K=75, C=25)"
    );
    println!("------------------------------------------------------------------------------------------");
    println!(
        "  {:>9} {:>5} | {:>7} {:>8} {:>8} {:>7} {:>7}",
        "beta_true", "R", "EHW%", "RegCR1%", "BHJCR1%", "AKM%", "AKM0%"
    );
    println!(
        "  {:-<9} {:-<5} + {:-<7} {:-<8} {:-<8} {:-<7} {:-<7}",
        "", "", "", "", "", "", ""
    );
    for s in power {
        println!(
            "  {:>9.2} {:>5} | {:>7.1} {:>8.1} {:>8.1} {:>7.1} {:>7.1}",
            s.true_beta,
            s.replications_ok,
            s.rej0_ehw,
            s.rej0_reg,
            s.rej0_bhj,
            s.rej0_akm,
            s.rej0_akm0,
        );
    }
    println!();
}

#[allow(clippy::too_many_arguments)]
fn print_empirical_report(
    emp: &EmpiricalBundle,
    ssum_res_ratio: f64,
    naive_res: &bartik_core::FullSuiteResult,
    parity_res: &bartik_core::ParitySuiteResult,
    bhj_hc0: &bartik_core::BhjResult,
    loo_rows: &[bartik_core::LeaveOneOutRow],
    share_bal_top1: &[bartik_core::ShareBalanceRow],
    share_bal_bartik: &[bartik_core::ShareBalanceRow],
    shock_bal: &BhjBalanceResult,
    reg_bal_ols: &BhjBalanceResult,
    reg_bal_rf: &BhjBalanceResult,
    emp_ms: f64,
) -> Result<()> {
    let full = &parity_res.suite;
    let ss = &full.ssiv;
    let bhj = &full.bhj;
    let rot = &full.rotemberg;
    let akm = &full.akm;
    let akm_obs = &parity_res.akm_observed;

    let se_reg = ss.se_regional_cluster.unwrap_or(f64::NAN);
    let p_hom = two_sided_normal_p(ss.beta_ssiv / ss.se_homoskedastic);
    let p_ehw = two_sided_normal_p(ss.beta_ssiv / ss.se_ehw);
    let p_reg = two_sided_normal_p(ss.beta_ssiv / se_reg);
    let akm_obs_vs_bhj_hc0 = (akm_obs.se_akm - bhj_hc0.se_bhj).abs();

    println!("------------------------------------------------------------------------------------------");
    println!("  PART 2: Worked Empirical-Style Policy Exercise ({emp_ms:.1} ms)");
    println!("  NOTE: Simulated ADH-style panel (L=722 CZs, G=48 states, K=120 ind., C=20 SIC2, true_beta={:.2})", emp.true_beta);
    println!("------------------------------------------------------------------------------------------");
    println!("  Baseline Model Comparison:");
    println!(
        "    OLS (controlled)                 : {:>9.4}",
        ss.beta_ols
    );
    println!(
        "    Naive SSIV (omits S_l)           : {:>9.4}  (EHW SE = {:.4}; BHJ w/o S_l = {:.4}, share_sum_in_W = {})",
        naive_res.ssiv.beta_ssiv,
        naive_res.ssiv.se_ehw,
        naive_res.bhj.beta_bhj,
        naive_res.bhj.aggregate.share_sum_in_controls
    );
    println!(
        "    Controlled SSIV (S_l in W)       : {:>9.4}  (rho_inc = {:.3e}, share_sum_in_W = {})",
        ss.beta_ssiv, ssum_res_ratio, bhj.aggregate.share_sum_in_controls
    );
    println!(
        "    First-stage pi_1 / Reduced-form  : {:>9.4} / {:>9.4}  (F_EHW={:.1}, F_KP_BHJ={:.1}, F_AKM={:.1})",
        ss.first_stage_pi, ss.beta_rf, ss.first_stage_f_ehw, bhj.first_stage_f_kp, akm.first_stage_f_akm
    );
    println!(
        "    BHJ Eq. Prop.1 |beta_BHJ-beta_SSIV|: {:.3e} | |SE_AKM_obs - SE_BHJ_hc0|: {:.3e}",
        bhj.parity_diff_vs_ssiv, akm_obs_vs_bhj_hc0
    );
    println!();
    println!(
        "  Inference Comparison (Controlled SSIV, beta_hat = {:.4}, H_0: beta = 0):",
        ss.beta_ssiv
    );
    println!(
        "    {:<26} {:>9} {:>9} {:>9} {:>20}",
        "SE Estimator", "SE", "t-stat", "p-value", "95% CI"
    );
    println!(
        "    {:<26} {:>9.4} {:>9.3} {:>9.4} {}",
        "Homoskedastic (WLS)",
        ss.se_homoskedastic,
        ss.beta_ssiv / ss.se_homoskedastic,
        p_hom,
        format_ci(ConfidenceSet::Bounded {
            lower: ss.beta_ssiv - 1.959_964 * ss.se_homoskedastic,
            upper: ss.beta_ssiv + 1.959_964 * ss.se_homoskedastic,
        })
    );
    println!(
        "    {:<26} {:>9.4} {:>9.3} {:>9.4} {}",
        "EHW (Location HC1)",
        ss.se_ehw,
        ss.beta_ssiv / ss.se_ehw,
        p_ehw,
        format_ci(ConfidenceSet::Bounded {
            lower: ss.beta_ssiv - 1.959_964 * ss.se_ehw,
            upper: ss.beta_ssiv + 1.959_964 * ss.se_ehw,
        })
    );
    println!(
        "    {:<26} {:>9.4} {:>9.3} {:>9.4} {}",
        "State-Cluster (CR1, G=48)",
        se_reg,
        ss.beta_ssiv / se_reg,
        p_reg,
        format_ci(ConfidenceSet::Bounded {
            lower: ss.beta_ssiv - 1.959_964 * se_reg,
            upper: ss.beta_ssiv + 1.959_964 * se_reg,
        })
    );
    println!(
        "    {:<26} {:>9.4} {:>9.3} {:>9.4} {}",
        "BHJ Shock-Cluster (CR1)",
        bhj.se_bhj,
        bhj.t_stat,
        bhj.p_value,
        format_ci(bhj.ci)
    );
    println!(
        "    {:<26} {:>9.4} {:>9.3} {:>9.4} {}",
        "AKM (Projected, C=20)",
        akm.se_akm,
        akm.t_stat_akm,
        akm.p_value_akm,
        format_ci(akm.ci_akm)
    );
    println!(
        "    {:<26} {:>9.4} {:>9.3} {:>9.4} {}",
        "AKM0 (Null-Imposed, C=20)",
        akm.se_akm0_effective,
        akm.akm0_null_test.t_stat,
        akm.akm0_null_test.p_value,
        format_ci(akm.ci_akm0)
    );
    println!();

    println!("  GPSS (2020) Rotemberg Weight Summary:");
    println!(
        "    sum(alpha_k) = {:.15} | decomp_err = {:.3e} | undef_beta_k = {}",
        rot.alpha_sum, rot.decomposition_error, rot.undefined_beta_count
    );
    println!(
        "    alpha_+ = {:.4} | alpha_- = {:.4} ({} ind.) | ||alpha||_1 = {:.4} | HHI_a = {:.4} (K_eff^a = {:.1})",
        rot.positive_weight_sum,
        rot.negative_weight_sum,
        rot.negative_weight_count,
        rot.l1_weight_norm,
        rot.hhi_alpha,
        rot.effective_rotemberg_industries
    );
    println!(
        "    Top-5 cumulative share = {:.4} | beta_bar_+ = {} | beta_bar_- = {}",
        rot.top_k_weight_sum,
        opt_f64(rot.weighted_beta_positive, 4),
        opt_f64(rot.weighted_beta_negative, 4)
    );
    println!();
    println!("  Top-5 Rotemberg Industries & Leave-One-Out Stability:");
    println!(
        "    {:<36} {:>7} {:>6} {:>8} {:>7} {:>9} {:>8}",
        "Industry", "alpha_k", "g_k", "beta_k", "F_k,EHW", "beta_LOO", "delta_b"
    );
    for (rank, &idx) in rot.top_industry_indices.iter().enumerate() {
        let ind = &rot.industries[idx];
        let name = ind.name.as_deref().unwrap_or("unnamed");
        let loo = &loo_rows[rank];
        println!(
            "    {:<36} {:>7.4} {:>6.2} {:>8} {:>7.1} {:>9.4} {:>+8.4}",
            name,
            ind.alpha_k,
            ind.shock_g_k,
            opt_f64(ind.beta_k, 4),
            ind.first_stage_f_ehw,
            loo.beta_loo,
            loo.delta_beta
        );
    }
    println!();

    if let Some(ref ov) = rot.overid {
        println!(
            "  Full-Share Overidentification Suite (r_S = {}, df = {}):",
            ov.share_rank, ov.overid_df
        );
        println!(
            "    2SLS-shares = {:.4} | LIML = {} (kappa = {}) | Fuller(1) = {} | Fuller(4) = {} | GMM2 = {}",
            ov.beta_2sls_shares,
            opt_f64(ov.beta_liml, 4),
            opt_f64(ov.kappa_liml, 4),
            opt_f64(ov.beta_fuller_1, 4),
            opt_f64(ov.beta_fuller_4, 4),
            opt_f64(ov.beta_gmm2, 4)
        );
        println!(
            "    Sargan chi2 = {:.2} (p = {:.4}) | Hansen J = {} (p = {})",
            ov.sargan_stat,
            ov.sargan_p_value,
            opt_f64(ov.hansen_j_stat, 2),
            opt_f64(ov.hansen_j_p_value, 4)
        );
        println!();
    }

    let ess = &bhj.effective_sample_size;
    let ss_stats = &bhj.shock_summary;
    println!("  BHJ (2022) Exposure Concentration & Shock Summary:");
    println!(
        "    K_active = {} | K_eff = {:.2} (HHI_s = {:.4}, max s_k = {:.4}) | C = {} | C_eff = {:.2} (max s_c = {:.4})",
        ess.k_active, ess.n_eff_shock, ess.hhi_shock, ess.max_shock_share, ess.n_clusters, ess.n_eff_cluster, ess.max_cluster_share
    );
    println!(
        "    g mean = {:.3} | sd(g) = {:.3} | sd(g_tilde) = {:.3} | IQR = {:.3} | range = [{:.2}, {:.2}] | R2_cluster = {}",
        ss_stats.weighted_mean,
        ss_stats.weighted_sd,
        ss_stats.residualized_sd,
        ss_stats.weighted_iqr,
        ss_stats.min,
        ss_stats.max,
        opt_f64(ss_stats.between_cluster_r2, 3)
    );
    println!();

    print_balance_section("BHJ Table 2A — Shock-Level Covariate Balance", shock_bal);
    print_balance_section(
        "BHJ Table 2B — Regional Balance (Shock-Level OLS)",
        reg_bal_ols,
    );
    print_balance_section(
        "BHJ Table 2B — Regional Balance (Reduced-Form IV)",
        reg_bal_rf,
    );

    println!("  GPSS Table 2 — Share Balance (Top-1 Industry vs Aggregate Bartik IV):");
    for (r_top, r_bar) in share_bal_top1.iter().zip(share_bal_bartik.iter()) {
        println!(
            "    {:<20} | Top-1 slope={:>+8.5} (p={:.3}) | Bartik IV slope={:>+8.4} (p={:.3})",
            r_top.covariate_name, r_top.slope, r_top.p_value, r_bar.slope, r_bar.p_value
        );
    }
    println!();
    Ok(())
}

fn print_balance_section(title: &str, bal: &BhjBalanceResult) {
    println!("  {title}:");
    for row in &bal.rows {
        println!(
            "    {:<24} coef = {:>+8.4}  SE = {:>7.4}  t = {:>+6.2}  p = {:.3}",
            row.name, row.coef, row.se, row.t_stat, row.p_value
        );
    }
    println!(
        "    Joint Wald chi2({}) = {:.2} (p = {:.3}) | F = {} (p = {})",
        bal.joint_df,
        bal.joint_wald_chi2,
        bal.joint_p_value_chi2,
        opt_f64(bal.joint_f_stat, 2),
        opt_f64(bal.joint_p_value_f, 3)
    );
}

#[allow(clippy::too_many_arguments)]
fn print_latex_tables(
    coverage: &[McSummary],
    power: &[McSummary],
    emp: &EmpiricalBundle,
    naive_res: &bartik_core::FullSuiteResult,
    parity_res: &bartik_core::ParitySuiteResult,
    loo_rows: &[bartik_core::LeaveOneOutRow],
    shock_bal: &BhjBalanceResult,
    reg_bal_ols: &BhjBalanceResult,
    reg_bal_rf: &BhjBalanceResult,
) -> Result<()> {
    let full = &parity_res.suite;
    let ss = &full.ssiv;
    let bhj = &full.bhj;
    let rot = &full.rotemberg;
    let akm = &full.akm;

    println!("==========================================================================================");
    println!("  PART 3: Publication-Ready LaTeX Tables (booktabs + threeparttable)");
    println!("==========================================================================================");
    println!();

    // ---- Table 1: Monte Carlo Coverage & Power ----
    tex_line(r"\begin{table}[htbp]");
    tex_line(r"\centering");
    tex_line(r"\begin{threeparttable}");
    tex_line(
        r"\caption{Monte Carlo Finite-Sample Performance and Empirical Power of Shift-Share IV Inference}",
    );
    tex_line(r"\label{tab:bartik_mc}");
    tex_line(r"\small");
    tex_line(r"\begin{tabular}{lrrrrrrrrrrr}");
    tex_line(r"\toprule");
    tex_line(
        r"\multicolumn{12}{l}{\textit{Panel A: Bias, RMSE, and 95\% CI Empirical Coverage ($\beta_0 = 1.50$, $\alpha = 0.05$)}} \\",
    );
    tex_line(r"\midrule");
    tex_line(
        r"Regime & $K_{\text{eff}}$ & Med.\ $F_{\text{KP}}$ & Bias & RMSE & OLS Bias & EHW & Reg.\ CR1 & BHJ & AKM & AKM0 & Unbd.\ \% \\",
    );
    tex_line(r"\midrule");
    for s in coverage {
        println!(
            r"{} & {:.1} & {:.1} & {:.4} & {:.4} & {:.4} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} & {:.1} \\",
            tex_escape(s.short_label),
            s.mean_k_eff,
            s.median_f_kp,
            s.ssiv_bias,
            s.ssiv_rmse,
            s.ols_bias,
            s.cov_ehw,
            s.cov_reg,
            s.cov_bhj,
            s.cov_akm,
            s.cov_akm0,
            s.pct_akm0_unbounded,
        );
    }
    tex_line(r"\midrule");
    tex_line(
        r"\multicolumn{12}{l}{\textit{Panel B: Empirical Rejection Rates (\%) for $H_0: \beta = 0$ at $\alpha = 0.05$ ($L=250$, $K=75$, $C=25$, $R=250$)}} \\",
    );
    tex_line(r"\midrule");
    tex_line(
        r"True $\beta$ & $R$ & \multicolumn{2}{c}{EHW (\%)} & \multicolumn{2}{c}{Reg.\ CR1 (\%)} & \multicolumn{2}{c}{BHJ CR1 (\%)} & \multicolumn{2}{c}{AKM (\%)} & \multicolumn{2}{c}{AKM0 (\%)} \\",
    );
    tex_line(r"\midrule");
    for s in power {
        println!(
            r"{:.2} & {} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} \\",
            s.true_beta,
            s.replications_ok,
            s.rej0_ehw,
            s.rej0_reg,
            s.rej0_bhj,
            s.rej0_akm,
            s.rej0_akm0,
        );
    }
    tex_line(r"\bottomrule");
    tex_line(r"\end{tabular}");
    tex_line(r"\begin{tablenotes}[flushleft]\footnotesize");
    tex_line(
        r"\item \textit{Notes:} Generated deterministically by \texttt{cargo run --release --example phd\_replication} using \texttt{bartik-rs}. EHW = location HC1; Reg.\ CR1 = regional cluster-robust CR1; BHJ = shock-clustered exposure-robust CR1 (Borusyak, Hull \& Jaravel, 2022); AKM and AKM0 = projected effective-shock Wald and null-imposed quadratic confidence sets (Ad\~ao, Koles\'ar \& Morales, 2019). Panel A reports $R = 300$ replications per regime; ``No $S_l$'' omits the incomplete share sum from location controls $W$.",
    );
    tex_line(r"\end{tablenotes}");
    tex_line(r"\end{threeparttable}");
    tex_line(r"\end{table}");
    println!();

    // ---- Table 2: Empirical SSIV & Overidentification ----
    let se_reg = ss.se_regional_cluster.unwrap_or(f64::NAN);
    let akm0_ci_tex = format_ci_tex(akm.ci_akm0);
    let bhj_ci_tex = format_ci_tex(bhj.ci);
    let akm_ci_tex = format_ci_tex(akm.ci_akm);
    let ov = rot.overid.as_ref();

    tex_line(r"\begin{table}[htbp]");
    tex_line(r"\centering");
    tex_line(r"\begin{threeparttable}");
    tex_line(
        r"\caption{Simulated ADH-Style Shift-Share IV Estimates, Exposure-Robust Inference, and Overidentification}",
    );
    tex_line(r"\label{tab:bartik_empirical}");
    tex_line(r"\small");
    tex_line(r"\begin{tabular}{lcccc}");
    tex_line(r"\toprule");
    tex_line(
        r"Specification / Inference Method & Estimate & SE & $t$-stat ($p$-val) & 95\% Confidence Set \\",
    );
    tex_line(r"\midrule");
    println!(
        r"OLS (controlled, benchmark) & {:.4} & --- & --- & --- \\",
        ss.beta_ols
    );
    println!(
        r"Naive SSIV (omits $S_l$; EHW SE) & {:.4} & {:.4} & {:.2} ({:.3}) & {} \\",
        naive_res.ssiv.beta_ssiv,
        naive_res.ssiv.se_ehw,
        naive_res.ssiv.beta_ssiv / naive_res.ssiv.se_ehw,
        two_sided_normal_p(naive_res.ssiv.beta_ssiv / naive_res.ssiv.se_ehw),
        format_ci_tex(ConfidenceSet::Bounded {
            lower: naive_res.ssiv.beta_ssiv - 1.959_964 * naive_res.ssiv.se_ehw,
            upper: naive_res.ssiv.beta_ssiv + 1.959_964 * naive_res.ssiv.se_ehw,
        })
    );
    tex_line(r"\midrule");
    println!(
        r"\multicolumn{{5}}{{l}}{{\textit{{Controlled SSIV ($\hat{{\beta}}_{{\text{{SSIV}}}} = {:.4}$, true $\beta = {:.2}$, $L = 722$, $K = 120$, $C = 20$, $K_{{\text{{eff}}}} = {:.1}$)}}}} \\",
        ss.beta_ssiv, emp.true_beta, bhj.effective_sample_size.n_eff_shock
    );
    println!(
        r"\quad Homoskedastic (WLS) & {:.4} & {:.4} & {:.2} ({:.3}) & {} \\",
        ss.beta_ssiv,
        ss.se_homoskedastic,
        ss.beta_ssiv / ss.se_homoskedastic,
        two_sided_normal_p(ss.beta_ssiv / ss.se_homoskedastic),
        format_ci_tex(ConfidenceSet::Bounded {
            lower: ss.beta_ssiv - 1.959_964 * ss.se_homoskedastic,
            upper: ss.beta_ssiv + 1.959_964 * ss.se_homoskedastic,
        })
    );
    println!(
        r"\quad EHW (location HC1) & {:.4} & {:.4} & {:.2} ({:.3}) & {} \\",
        ss.beta_ssiv,
        ss.se_ehw,
        ss.beta_ssiv / ss.se_ehw,
        two_sided_normal_p(ss.beta_ssiv / ss.se_ehw),
        format_ci_tex(ConfidenceSet::Bounded {
            lower: ss.beta_ssiv - 1.959_964 * ss.se_ehw,
            upper: ss.beta_ssiv + 1.959_964 * ss.se_ehw,
        })
    );
    println!(
        r"\quad State-cluster CR1 ($G = 48$) & {:.4} & {:.4} & {:.2} ({:.3}) & {} \\",
        ss.beta_ssiv,
        se_reg,
        ss.beta_ssiv / se_reg,
        two_sided_normal_p(ss.beta_ssiv / se_reg),
        format_ci_tex(ConfidenceSet::Bounded {
            lower: ss.beta_ssiv - 1.959_964 * se_reg,
            upper: ss.beta_ssiv + 1.959_964 * se_reg,
        })
    );
    println!(
        r"\quad BHJ shock-cluster CR1 ($C = 20$) & {:.4} & {:.4} & {:.2} ({:.3}) & {} \\",
        bhj.beta_bhj, bhj.se_bhj, bhj.t_stat, bhj.p_value, bhj_ci_tex
    );
    println!(
        r"\quad AKM projected ($C = 20$) & {:.4} & {:.4} & {:.2} ({:.3}) & {} \\",
        akm.beta_hat, akm.se_akm, akm.t_stat_akm, akm.p_value_akm, akm_ci_tex
    );
    let akm0_se_tex = if akm.se_akm0_effective.is_finite() {
        format!("{:.4}", akm.se_akm0_effective)
    } else {
        r"$\infty$".to_string()
    };
    println!(
        r"\quad AKM0 null-imposed ($C = 20$) & {:.4} & {} & {:.2} ({:.3}) & {} \\",
        akm.beta_hat,
        akm0_se_tex,
        akm.akm0_null_test.t_stat,
        akm.akm0_null_test.p_value,
        akm0_ci_tex
    );
    if let Some(o) = ov {
        tex_line(r"\midrule");
        println!(
            r"\multicolumn{{5}}{{l}}{{\textit{{Full-Share Overidentification Diagnostics ($r_S = {}$, df $= {}$)}}}} \\",
            o.share_rank, o.overid_df
        );
        println!(
            r"\quad 2SLS / LIML ($\hat{{\kappa}} = {}$) & {:.4} / {} & \multicolumn{{3}}{{c}}{{Sargan $\chi^2 = {:.2}$ ($p = {:.3}$)}} \\",
            opt_f64(o.kappa_liml, 4),
            o.beta_2sls_shares,
            opt_f64(o.beta_liml, 4),
            o.sargan_stat,
            o.sargan_p_value
        );
        println!(
            r"\quad Fuller(1) / Fuller(4) / GMM2 & {} / {} / {} & \multicolumn{{3}}{{c}}{{Hansen $J = {}$ ($p = {}$)}} \\",
            opt_f64(o.beta_fuller_1, 4),
            opt_f64(o.beta_fuller_4, 4),
            opt_f64(o.beta_gmm2, 4),
            opt_f64(o.hansen_j_stat, 2),
            opt_f64(o.hansen_j_p_value, 3)
        );
    }
    tex_line(r"\bottomrule");
    tex_line(r"\end{tabular}");
    tex_line(r"\begin{tablenotes}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Deterministic simulated commuting-zone panel modeled on Autor, Dorn \& Hanson (2013) dimensions (not empirical microdata). Population-weighted 2SLS with 5 baseline covariates and incomplete manufacturing share sum $S_l$. First-stage $F_{{\text{{KP}}}}^{{\text{{BHJ}}}} = {:.1}$, $F_{{\text{{AKM}}}}^{{\text{{FS}}}} = {:.1}$, Rotemberg sum $\sum_k \alpha_k = {:.12}$, $|\hat{{\beta}}_{{\text{{BHJ}}}} - \hat{{\beta}}_{{\text{{SSIV}}}}| = \texttt{{{:.1e}}}$.",
        bhj.first_stage_f_kp, akm.first_stage_f_akm, rot.alpha_sum, bhj.parity_diff_vs_ssiv
    );
    tex_line(r"\end{tablenotes}");
    tex_line(r"\end{threeparttable}");
    tex_line(r"\end{table}");
    println!();

    // ---- Table 3: Rotemberg Top-5 + BHJ Balance ----
    tex_line(r"\begin{table}[htbp]");
    tex_line(r"\centering");
    tex_line(r"\begin{threeparttable}");
    tex_line(r"\caption{Top-5 Rotemberg Weights, Leave-One-Out Stability, and BHJ Balance Tests}");
    tex_line(r"\label{tab:bartik_diagnostics}");
    tex_line(r"\small");
    tex_line(r"\begin{tabular}{lrrrrrr}");
    tex_line(r"\toprule");
    tex_line(
        r"\multicolumn{7}{l}{\textit{Panel A: Top-5 Rotemberg Industries (GPSS 2020, Table 1 \& Leave-One-Out)}} \\",
    );
    tex_line(r"\midrule");
    tex_line(
        r"Industry & $\alpha_k$ & $g_k$ & $\hat{\beta}_k$ & $F_{k,\text{EHW}}$ & $\hat{\beta}_{\text{SSIV}}^{(-k)}$ & $\Delta \hat{\beta}$ \\",
    );
    tex_line(r"\midrule");
    for (rank, &idx) in rot.top_industry_indices.iter().enumerate() {
        let ind = &rot.industries[idx];
        let loo = &loo_rows[rank];
        println!(
            r"{} & {:.4} & {:.2} & {} & {:.1} & {:.4} & {:+.4} \\",
            tex_escape(ind.name.as_deref().unwrap_or("unnamed")),
            ind.alpha_k,
            ind.shock_g_k,
            opt_f64(ind.beta_k, 4),
            ind.first_stage_f_ehw,
            loo.beta_loo,
            loo.delta_beta
        );
    }
    tex_line(r"\midrule");
    tex_line(
        r"\multicolumn{7}{l}{\textit{Panel B: BHJ (2022) Shock-Level and Exposure-Aggregated Regional Balance Tests}} \\",
    );
    tex_line(r"\midrule");
    tex_line(r"Covariate & Test Type & Coef. & SE & $t$-stat & $p$-val & Joint $F$ ($p$) \\");
    tex_line(r"\midrule");
    print_balance_rows_tex("Shock OLS", shock_bal);
    print_balance_rows_tex(r"Reg.\ OLS", reg_bal_ols);
    print_balance_rows_tex(r"Reg.\ RF IV", reg_bal_rf);
    tex_line(r"\bottomrule");
    tex_line(r"\end{tabular}");
    tex_line(r"\begin{tablenotes}[flushleft]\footnotesize");
    println!(
        r"\item \textit{{Notes:}} Panel A summarizes the five highest-weight industries ($\sum_{{j=1}}^5 \alpha_{{(j)}} = {:.4}$, $\alpha_+ = {:.4}$, $\alpha_- = {:.4}$, $\|\alpha\|_1 = {:.4}$). Panel B reports exposure-weighted, shock-clustered (CR1, $C = 20$) balance regressions from \texttt{{shock\_balance\_test}} and \texttt{{regional\_balance\_test}}.",
        rot.top_k_weight_sum, rot.positive_weight_sum, rot.negative_weight_sum, rot.l1_weight_norm
    );
    tex_line(r"\end{tablenotes}");
    tex_line(r"\end{threeparttable}");
    tex_line(r"\end{table}");
    Ok(())
}

fn print_balance_rows_tex(test_type: &str, bal: &BhjBalanceResult) {
    let joint = match (bal.joint_f_stat, bal.joint_p_value_f) {
        (Some(f), Some(p)) => format!("{f:.2} ({p:.3})"),
        _ => format!("{:.2} ({:.3})", bal.joint_wald_chi2, bal.joint_p_value_chi2),
    };
    for (i, row) in bal.rows.iter().enumerate() {
        let jcol = if i == 0 { joint.as_str() } else { "" };
        println!(
            r"{} & {} & {:+.4} & {:.4} & {:+.2} & {:.3} & {} \\",
            tex_escape(&row.name),
            test_type,
            row.coef,
            row.se,
            row.t_stat,
            row.p_value,
            jcol
        );
    }
}

fn format_ci_tex(ci: ConfidenceSet) -> String {
    match ci {
        ConfidenceSet::Bounded { lower, upper } => format!(r"$[{lower:.4},\; {upper:.4}]$"),
        ConfidenceSet::TwoRays {
            left_upper,
            right_lower,
        } => format!(r"$(-\infty, {left_upper:.2}] \cup [{right_lower:.2}, +\infty)$"),
        ConfidenceSet::WholeLine => r"$(-\infty, +\infty)$".to_string(),
        ConfidenceSet::HalfLineLower { lower } => format!(r"$[{lower:.2}, +\infty)$"),
        ConfidenceSet::HalfLineUpper { upper } => format!(r"$(-\infty, {upper:.2}]$"),
        ConfidenceSet::Empty => r"$\emptyset$".to_string(),
    }
}

fn tex_line(s: &str) {
    println!("{s}");
}

fn tex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '_' => out.push_str(r"\_"),
            '&' => out.push_str(r"\&"),
            '%' => out.push_str(r"\%"),
            '$' => out.push_str(r"\$"),
            '#' => out.push_str(r"\#"),
            _ => out.push(ch),
        }
    }
    out
}

fn opt_f64(val: Option<f64>, decimals: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.decimals$}"),
        _ => "N/A".to_string(),
    }
}

fn two_sided_normal_p(t: f64) -> f64 {
    2.0 * (1.0 - normal_cdf(t.abs()))
}
