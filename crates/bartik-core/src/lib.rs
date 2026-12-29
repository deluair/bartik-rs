//! # `bartik-core`
//!
//! Pure Base Rust econometric library for **Shift-Share (Bartik) Instrumental Variables**:
//!
//! - **Goldsmith-Pinkham, Sorkin & Swift (2020, *AER*)**: Exact Rotemberg weights `alpha_k`,
//!   industry-specific just-identified IV estimates `beta_k`, Anderson-Rubin confidence sets,
//!   and multi-instrument overidentification diagnostics (2SLS, LIML, Fuller, two-step GMM,
//!   Sargan, Hansen `J`, share balance, and leave-one-out stability).
//! - **Borusyak, Hull & Jaravel (2022, *REStud*)**: Exposure-weighted `ssaggregate`
//!   shock-level SSIV estimator, incomplete-shares detection, exposure-robust and
//!   shock-clustered standard errors, Kleibergen-Paap first-stage `F`, effective sample size
//!   (`1 / sum s_k^2`), and shock-level & regional-aggregated balance tests.
//! - **Adão, Kolesár & Morales (2019, *QJE*)**: AKM and weak-IV-robust null-imposed AKM0
//!   shift-share standard errors and exact closed-form quadratic confidence sets for both
//!   reduced-form OLS and 2SLS IV designs.
//!
//! ## Zero External Dependencies & Safety Guarantees
//!
//! - Uses Rust `std` exclusively (zero third-party crates).
//! - `#![forbid(unsafe_code)]` across the entire crate.
//! - Zero panicking unwrap/expect calls in library code; all fallible operations return
//!   [`Result<T, BartikError>`](error::Result).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod akm;
pub mod bhj;
pub mod error;
pub mod io;
pub mod linalg;
pub mod rng;
pub mod rotemberg;
pub mod ssiv;
pub mod types;

pub use akm::{akm0_test_at_null, estimate_akm, Akm0NullTest, AkmConfig, AkmResult, AkmShockMode};
pub use bhj::{
    compute_effective_sample_size, estimate_bhj, regional_balance_test, shock_balance_test,
    ssaggregate, BalanceMode, BalanceTestRow, BhjBalanceResult, BhjConfig, BhjResult,
    EffectiveSampleSize, ShockAggregate, ShockSummaryStats,
};
pub use error::{BartikError, Result};
pub use io::{
    load_shift_share_csv, parse_csv_str, read_csv, write_csv, write_shift_share_csv, CsvTable,
    JsonValue,
};
pub use linalg::{effective_num_threads, set_num_threads, Matrix};
pub use rng::{generate_synthetic_shift_share, Rng, SyntheticDgpConfig};
pub use rotemberg::{
    aggregate_panel_rotemberg, compute_leave_one_out, compute_overid_diagnostics,
    compute_rotemberg, compute_share_balance, IndustryRotemberg, LeaveOneOutRow, OveridDiagnostics,
    PanelIndustryRotemberg, RotembergConfig, RotembergResult, ShareBalanceRow,
};
pub use ssiv::{compute_fwl_projection, estimate_ssiv, FwlProjection, SsivConfig, SsivResult};
pub use types::{ConfidenceSet, DofCorrection, InferenceSummary, ShiftShareData};

/// Combined configuration for running the full SSIV + Rotemberg + BHJ + AKM/AKM0 suite.
#[derive(Debug, Clone, Copy, Default)]
pub struct FullSuiteConfig {
    /// Baseline location-level SSIV configuration.
    pub ssiv: SsivConfig,
    /// GPSS (2020) Rotemberg weights and overidentification configuration.
    pub rotemberg: RotembergConfig,
    /// BHJ (2022) shock-level SSIV configuration.
    pub bhj: BhjConfig,
    /// AKM (2019) shift-share inference configuration.
    pub akm: AkmConfig,
}

/// Combined result of running SSIV, GPSS Rotemberg, BHJ shock-level IV, and AKM/AKM0 together.
#[derive(Debug, Clone)]
pub struct FullSuiteResult {
    /// Baseline location-level SSIV estimates and conventional SEs.
    pub ssiv: SsivResult,
    /// GPSS (2020) Rotemberg weights, industry `beta_k`, and overidentification diagnostics.
    pub rotemberg: RotembergResult,
    /// BHJ (2022) shock-level SSIV estimate, exposure-robust SE, and effective sample size.
    pub bhj: BhjResult,
    /// AKM (2019) shift-share SEs, null-imposed AKM0 test, and closed-form confidence sets.
    pub akm: AkmResult,
}

/// Combined result of running the complete parity & benchmark suite (SSIV, GPSS Rotemberg
/// with top-`k` leave-one-out, BHJ with both HC0 and HC1 SEs, and AKM/AKM0 under both
/// `Projected` and `Observed` shock modes) sharing a single weighted FWL projection.
#[derive(Debug, Clone)]
pub struct ParitySuiteResult {
    /// Core suite result (`ssiv`, `rotemberg`, `bhj` at configured DOF, `akm` at configured shock mode).
    pub suite: FullSuiteResult,
    /// AKM/AKM0 evaluated with observed residualized shocks (`AkmShockMode::Observed`).
    pub akm_observed: AkmResult,
    /// BHJ shock-level HC1 standard error (`None` if `k_active <= shock_control_rank + 1`).
    pub se_bhj_hc1: Option<f64>,
    /// Leave-one-out Bartik 2SLS estimates for the top-`k` Rotemberg industries.
    pub leave_one_out_top_k: Vec<LeaveOneOutRow>,
}

/// Runs SSIV, GPSS Rotemberg, BHJ shock-level IV, and AKM/AKM0 in one coordinated pass,
/// sharing the weighted FWL projection and fanning out independent estimators across CPU threads
/// via `std::thread::scope` when `effective_num_threads() >= 2`.
pub fn estimate_all(data: &ShiftShareData, config: &FullSuiteConfig) -> Result<FullSuiteResult> {
    validate_full_suite_config(data, config)?;

    let fwl = compute_fwl_projection(data, None)?;
    let ssiv_res = ssiv::estimate_ssiv_from_fwl(data, &fwl, &config.ssiv)?;

    let bhj_needs_own_fwl =
        config.bhj.auto_include_share_sum || config.bhj.strict_incomplete_shares;

    if effective_num_threads() >= 2 {
        let mut rot_res: Option<Result<RotembergResult>> = None;
        let mut bhj_res: Option<Result<BhjResult>> = None;
        let mut akm_res: Option<Result<AkmResult>> = None;

        std::thread::scope(|s| {
            let h_rot =
                s.spawn(|| rotemberg::compute_rotemberg_from_fwl(data, &fwl, &config.rotemberg));
            let h_akm = s.spawn(|| akm::estimate_akm_from_fwl(data, &fwl, &config.akm));
            let h_bhj = s.spawn(|| {
                if bhj_needs_own_fwl {
                    estimate_bhj(data, &config.bhj)
                } else {
                    bhj::estimate_bhj_from_fwl(data, &fwl, &config.bhj)
                }
            });

            rot_res = Some(h_rot.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_all (rotemberg)".to_string(),
                ))
            }));
            akm_res = Some(h_akm.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_all (akm)".to_string(),
                ))
            }));
            bhj_res = Some(h_bhj.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_all (bhj)".to_string(),
                ))
            }));
        });

        let rotemberg = rot_res.ok_or_else(|| {
            BartikError::IoError("missing rotemberg result in estimate_all".to_string())
        })??;
        let akm = akm_res.ok_or_else(|| {
            BartikError::IoError("missing akm result in estimate_all".to_string())
        })??;
        let bhj = bhj_res.ok_or_else(|| {
            BartikError::IoError("missing bhj result in estimate_all".to_string())
        })??;

        Ok(FullSuiteResult {
            ssiv: ssiv_res,
            rotemberg,
            bhj,
            akm,
        })
    } else {
        let rotemberg = rotemberg::compute_rotemberg_from_fwl(data, &fwl, &config.rotemberg)?;
        let bhj = if bhj_needs_own_fwl {
            estimate_bhj(data, &config.bhj)?
        } else {
            bhj::estimate_bhj_from_fwl(data, &fwl, &config.bhj)?
        };
        let akm = akm::estimate_akm_from_fwl(data, &fwl, &config.akm)?;
        Ok(FullSuiteResult {
            ssiv: ssiv_res,
            rotemberg,
            bhj,
            akm,
        })
    }
}

/// Runs the complete parity and cross-engine benchmark suite sharing one weighted FWL projection:
/// SSIV, GPSS Rotemberg (+ overid & top-`k` leave-one-out), BHJ (HC0 + HC1), and AKM/AKM0
/// under both `Projected` and `Observed` effective shock modes.
pub fn estimate_parity_suite(
    data: &ShiftShareData,
    config: &FullSuiteConfig,
) -> Result<ParitySuiteResult> {
    validate_full_suite_config(data, config)?;

    let fwl = compute_fwl_projection(data, None)?;
    let ssiv_res = ssiv::estimate_ssiv_from_fwl(data, &fwl, &config.ssiv)?;
    let n_y = linalg::weighted_dot_kahan(&fwl.weights_norm, &fwl.b_perp, &fwl.y_perp)?;
    let n_x = ssiv_res.denominator;

    let bhj_needs_own_fwl =
        config.bhj.auto_include_share_sum || config.bhj.strict_incomplete_shares;
    let akm_obs_cfg = AkmConfig {
        shock_mode: AkmShockMode::Observed,
        ..config.akm
    };

    let (rotemberg, bhj, akm, akm_observed) = if effective_num_threads() >= 2 {
        let mut rot_res: Option<Result<RotembergResult>> = None;
        let mut bhj_res: Option<Result<BhjResult>> = None;
        let mut akm_res: Option<Result<AkmResult>> = None;
        let mut akm_obs_res: Option<Result<AkmResult>> = None;

        std::thread::scope(|s| {
            let h_rot =
                s.spawn(|| rotemberg::compute_rotemberg_from_fwl(data, &fwl, &config.rotemberg));
            let h_akm = s.spawn(|| akm::estimate_akm_from_fwl(data, &fwl, &config.akm));
            let h_akm_obs = s.spawn(|| akm::estimate_akm_from_fwl(data, &fwl, &akm_obs_cfg));
            let h_bhj = s.spawn(|| {
                if bhj_needs_own_fwl {
                    estimate_bhj(data, &config.bhj)
                } else {
                    bhj::estimate_bhj_from_fwl(data, &fwl, &config.bhj)
                }
            });

            rot_res = Some(h_rot.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_parity_suite (rotemberg)".to_string(),
                ))
            }));
            akm_res = Some(h_akm.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_parity_suite (akm)".to_string(),
                ))
            }));
            akm_obs_res = Some(h_akm_obs.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_parity_suite (akm_observed)".to_string(),
                ))
            }));
            bhj_res = Some(h_bhj.join().unwrap_or_else(|_| {
                Err(BartikError::IoError(
                    "worker thread panicked in estimate_parity_suite (bhj)".to_string(),
                ))
            }));
        });

        let rotemberg = rot_res.ok_or_else(|| {
            BartikError::IoError("missing rotemberg result in estimate_parity_suite".to_string())
        })??;
        let akm = akm_res.ok_or_else(|| {
            BartikError::IoError("missing akm result in estimate_parity_suite".to_string())
        })??;
        let akm_observed = akm_obs_res.ok_or_else(|| {
            BartikError::IoError("missing akm_observed result in estimate_parity_suite".to_string())
        })??;
        let bhj = bhj_res.ok_or_else(|| {
            BartikError::IoError("missing bhj result in estimate_parity_suite".to_string())
        })??;
        (rotemberg, bhj, akm, akm_observed)
    } else {
        let rotemberg = rotemberg::compute_rotemberg_from_fwl(data, &fwl, &config.rotemberg)?;
        let bhj = if bhj_needs_own_fwl {
            estimate_bhj(data, &config.bhj)?
        } else {
            bhj::estimate_bhj_from_fwl(data, &fwl, &config.bhj)?
        };
        let akm = akm::estimate_akm_from_fwl(data, &fwl, &config.akm)?;
        let akm_observed = akm::estimate_akm_from_fwl(data, &fwl, &akm_obs_cfg)?;
        (rotemberg, bhj, akm, akm_observed)
    };

    let leave_one_out_top_k = rotemberg::compute_leave_one_out_from_rotemberg(
        &rotemberg,
        n_y,
        n_x,
        &rotemberg.top_industry_indices,
    )?;

    let k_active = bhj.effective_sample_size.k_active as isize;
    let df_bhj = k_active - (bhj.shock_control_rank as isize) - 1;
    let se_bhj_hc1 = if df_bhj >= 1 {
        let scale = ((k_active as f64) / (df_bhj as f64)).sqrt();
        match config.bhj.dof_correction {
            DofCorrection::Hc0 => Some(bhj.se_bhj * scale),
            DofCorrection::Hc1 => Some(bhj.se_bhj),
            _ => {
                let hc1_cfg = BhjConfig {
                    dof_correction: DofCorrection::Hc1,
                    ..config.bhj
                };
                if bhj_needs_own_fwl {
                    estimate_bhj(data, &hc1_cfg).ok().map(|r| r.se_bhj)
                } else {
                    bhj::estimate_bhj_from_fwl(data, &fwl, &hc1_cfg)
                        .ok()
                        .map(|r| r.se_bhj)
                }
            }
        }
    } else {
        None
    };

    Ok(ParitySuiteResult {
        suite: FullSuiteResult {
            ssiv: ssiv_res,
            rotemberg,
            bhj,
            akm,
        },
        akm_observed,
        se_bhj_hc1,
        leave_one_out_top_k,
    })
}

fn validate_full_suite_config(data: &ShiftShareData, config: &FullSuiteConfig) -> Result<()> {
    data.validate()?;
    for (name, alpha) in [
        ("ssiv.alpha", config.ssiv.alpha),
        ("rotemberg.alpha", config.rotemberg.alpha),
        ("bhj.alpha", config.bhj.alpha),
        ("akm.alpha", config.akm.alpha),
    ] {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(BartikError::InvalidParameter {
                name,
                reason: format!("significance level must be in (0, 1), got {alpha}"),
            });
        }
    }
    for (name, beta0) in [
        ("ssiv.beta0", config.ssiv.beta0),
        ("bhj.beta0", config.bhj.beta0),
        ("akm.beta0", config.akm.beta0),
    ] {
        if !beta0.is_finite() {
            return Err(BartikError::InvalidParameter {
                name,
                reason: "null hypothesis beta0 must be finite".to_string(),
            });
        }
    }
    if !config.rotemberg.fuller_a1.is_finite() || !config.rotemberg.fuller_a2.is_finite() {
        return Err(BartikError::InvalidParameter {
            name: "rotemberg.fuller_a1, rotemberg.fuller_a2",
            reason: "Fuller constants must be finite".to_string(),
        });
    }
    Ok(())
}
