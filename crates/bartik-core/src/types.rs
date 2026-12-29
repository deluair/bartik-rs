//! Core domain data types, confidence sets, and validation logic for shift-share designs.

use crate::error::{BartikError, Result};
use crate::linalg::Matrix;

/// Complete shift-share (Bartik) dataset in canonical `(L, K, p)` representation.
///
/// Follows the unified notation in `docs/MATH_SPEC.md`:
/// - `L` locations (or stacked `(location, period)` panel rows),
/// - `K` industries / shocks (or stacked `(industry, period)` cells),
/// - `p` optional location-level controls `W`,
/// - `p_q` optional shock-level controls `Q`.
#[derive(Debug, Clone)]
pub struct ShiftShareData {
    /// Outcome vector `Y` of length `L`.
    pub y: Vec<f64>,
    /// Endogenous regressor vector `X` of length `L`.
    /// For reduced-form OLS regressions, set `x = shares * shocks` (or use `AkmConfig::is_reduced_form`).
    pub x: Vec<f64>,
    /// Exposure share matrix `S` of shape `L x K` (`s_{lk}`).
    pub shares: Matrix,
    /// National / sectoral shock vector `g` of length `K`.
    pub shocks: Vec<f64>,
    /// Optional location-level control matrix `W` of shape `L x p`.
    pub controls: Option<Matrix>,
    /// Whether to prepend an intercept column of ones to `W` (default `true`).
    pub add_intercept: bool,
    /// Optional positive observation weights `w_l` of length `L` (e.g., baseline population/employment).
    pub weights: Option<Vec<f64>>,
    /// Optional shock-level control matrix `Q` of shape `K x p_q` (BHJ 2022).
    pub shock_controls: Option<Matrix>,
    /// Optional shock-level cluster identifiers of length `K` (e.g., 2-digit SIC or industry IDs across panel periods).
    pub shock_clusters: Option<Vec<usize>>,
    /// Optional region-level cluster identifiers of length `L` (e.g., US states).
    pub region_clusters: Option<Vec<usize>>,
    /// Optional panel period identifier of length `L` for multi-period shift-share designs.
    pub period_ids: Option<Vec<usize>>,
    /// Optional period identifier of length `K` matching stacked `(k, t)` shocks.
    pub shock_period_ids: Option<Vec<usize>>,
    /// Optional human-readable industry / shock labels of length `K`.
    pub industry_names: Option<Vec<String>>,
}

impl ShiftShareData {
    /// Constructs a minimal unweighted shift-share dataset with an intercept included in `W`.
    pub fn new(y: Vec<f64>, x: Vec<f64>, shares: Matrix, shocks: Vec<f64>) -> Self {
        Self {
            y,
            x,
            shares,
            shocks,
            controls: None,
            add_intercept: true,
            weights: None,
            shock_controls: None,
            shock_clusters: None,
            region_clusters: None,
            period_ids: None,
            shock_period_ids: None,
            industry_names: None,
        }
    }

    /// Number of location (or location-period) observations `L`.
    #[inline]
    pub fn num_locations(&self) -> usize {
        self.y.len()
    }

    /// Number of industry / shock cells `K`.
    #[inline]
    pub fn num_shocks(&self) -> usize {
        self.shocks.len()
    }

    /// Validates all matrix/vector dimensions, finiteness of entries, positive weights, and optional metadata.
    pub fn validate(&self) -> Result<()> {
        let n_loc = self.y.len();
        let n_shocks = self.shocks.len();

        if n_loc == 0 {
            return Err(BartikError::EmptyData("outcome vector y"));
        }
        if n_shocks == 0 {
            return Err(BartikError::EmptyData("shock vector g"));
        }
        if self.x.len() != n_loc {
            return Err(BartikError::DimensionMismatch {
                context: "endogenous regressor x vs y",
                expected: n_loc,
                actual: self.x.len(),
            });
        }
        if self.shares.rows() != n_loc {
            return Err(BartikError::DimensionMismatch {
                context: "shares row count vs L",
                expected: n_loc,
                actual: self.shares.rows(),
            });
        }
        if self.shares.cols() != n_shocks {
            return Err(BartikError::DimensionMismatch {
                context: "shares column count vs K",
                expected: n_shocks,
                actual: self.shares.cols(),
            });
        }

        check_finite_slice("y", &self.y)?;
        check_finite_slice("x", &self.x)?;
        check_finite_slice("shocks", &self.shocks)?;
        check_finite_matrix("shares", &self.shares)?;

        if let Some(ref w) = self.controls {
            if w.rows() != n_loc {
                return Err(BartikError::DimensionMismatch {
                    context: "controls row count vs L",
                    expected: n_loc,
                    actual: w.rows(),
                });
            }
            check_finite_matrix("controls", w)?;
        }

        if let Some(ref weights) = self.weights {
            if weights.len() != n_loc {
                return Err(BartikError::DimensionMismatch {
                    context: "weights length vs L",
                    expected: n_loc,
                    actual: weights.len(),
                });
            }
            for (idx, &val) in weights.iter().enumerate() {
                if !val.is_finite() || val <= 0.0 {
                    return Err(BartikError::NonPositiveWeight {
                        index: idx,
                        value: val,
                    });
                }
            }
        }

        if let Some(ref q) = self.shock_controls {
            if q.rows() != n_shocks {
                return Err(BartikError::DimensionMismatch {
                    context: "shock_controls row count vs K",
                    expected: n_shocks,
                    actual: q.rows(),
                });
            }
            check_finite_matrix("shock_controls", q)?;
        }

        if let Some(ref sc) = self.shock_clusters {
            if sc.len() != n_shocks {
                return Err(BartikError::DimensionMismatch {
                    context: "shock_clusters length vs K",
                    expected: n_shocks,
                    actual: sc.len(),
                });
            }
        }

        if let Some(ref rc) = self.region_clusters {
            if rc.len() != n_loc {
                return Err(BartikError::DimensionMismatch {
                    context: "region_clusters length vs L",
                    expected: n_loc,
                    actual: rc.len(),
                });
            }
        }

        if let Some(ref pids) = self.period_ids {
            if pids.len() != n_loc {
                return Err(BartikError::DimensionMismatch {
                    context: "period_ids length vs L",
                    expected: n_loc,
                    actual: pids.len(),
                });
            }
        }

        if let Some(ref spids) = self.shock_period_ids {
            if spids.len() != n_shocks {
                return Err(BartikError::DimensionMismatch {
                    context: "shock_period_ids length vs K",
                    expected: n_shocks,
                    actual: spids.len(),
                });
            }
        }

        if let Some(ref names) = self.industry_names {
            if names.len() != n_shocks {
                return Err(BartikError::DimensionMismatch {
                    context: "industry_names length vs K",
                    expected: n_shocks,
                    actual: names.len(),
                });
            }
        }

        Ok(())
    }
}

/// Exact confidence set produced by Wald intervals or closed-form quadratic test inversion
/// (Anderson-Rubin and AKM0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfidenceSet {
    /// Standard bounded closed interval `[lower, upper]`.
    Bounded {
        /// Lower endpoint.
        lower: f64,
        /// Upper endpoint.
        upper: f64,
    },
    /// Unbounded union of two rays `(-inf, left_upper] U [right_lower, +inf)` (weak first stage).
    TwoRays {
        /// Upper endpoint of the left ray.
        left_upper: f64,
        /// Lower endpoint of the right ray.
        right_lower: f64,
    },
    /// Unbounded real line `(-inf, +inf)` (complete weak-IV non-identification).
    WholeLine,
    /// Lower-bounded half-line `[lower, +inf)` (degenerate boundary `a = 0, b > 0`).
    HalfLineLower {
        /// Finite lower endpoint.
        lower: f64,
    },
    /// Upper-bounded half-line `(-inf, upper]` (degenerate boundary `a = 0, b < 0`).
    HalfLineUpper {
        /// Finite upper endpoint.
        upper: f64,
    },
    /// Empty confidence set (all parameter values rejected).
    Empty,
}

impl ConfidenceSet {
    /// Tests whether a scalar parameter value `beta0` lies inside this confidence set.
    #[inline]
    pub fn contains(&self, beta0: f64) -> bool {
        match *self {
            Self::Bounded { lower, upper } => beta0 >= lower && beta0 <= upper,
            Self::TwoRays {
                left_upper,
                right_lower,
            } => beta0 <= left_upper || beta0 >= right_lower,
            Self::WholeLine => true,
            Self::HalfLineLower { lower } => beta0 >= lower,
            Self::HalfLineUpper { upper } => beta0 <= upper,
            Self::Empty => false,
        }
    }

    /// Returns the effective standard error `(upper - lower) / (2 * z_crit)` for bounded
    /// confidence sets, `f64::INFINITY` for unbounded sets, and `0.0` for an empty set.
    #[inline]
    pub fn effective_se(&self, z_crit: f64) -> f64 {
        match *self {
            Self::Bounded { lower, upper } => (upper - lower) / (2.0 * z_crit),
            Self::TwoRays { .. }
            | Self::WholeLine
            | Self::HalfLineLower { .. }
            | Self::HalfLineUpper { .. } => f64::INFINITY,
            Self::Empty => 0.0,
        }
    }
}

/// Finite-sample degrees-of-freedom scaling factor applied to sandwich variance estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofCorrection {
    /// Asymptotic (no finite-sample inflation, `phi = 1.0`). Matches `ivreg2` default and `ShiftShareSE`.
    Hc0,
    /// Heteroskedasticity-robust HC1 (`phi = n / (n - k)`). Matches `ivreg2, robust small`.
    Hc1,
    /// Simple cluster scaling (`phi = C / (C - 1)`).
    ClusterSimple,
    /// Full Stata/fixest CR1 cluster-robust scaling (`phi = (C / (C - 1)) * ((n - 1) / (n - k))`).
    ClusterCr1,
}

/// Standardized scalar inference report for a single parameter estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceSummary {
    /// Point estimate.
    pub estimate: f64,
    /// Standard error (or effective standard error for test-inversion sets).
    pub se: f64,
    /// Test statistic `(estimate - beta0) / se` (or null-imposed statistic).
    pub t_stat: f64,
    /// Two-sided `p`-value against `H_0: beta = beta0`.
    pub p_value: f64,
    /// `(1 - alpha)` confidence set.
    pub ci: ConfidenceSet,
    /// Nominal significance level `alpha` (e.g., `0.05`).
    pub alpha: f64,
}

fn check_finite_slice(context: &'static str, slice: &[f64]) -> Result<()> {
    for (row, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(BartikError::NonFiniteInput {
                context,
                row,
                col: 0,
            });
        }
    }
    Ok(())
}

fn check_finite_matrix(context: &'static str, mat: &Matrix) -> Result<()> {
    let cols = mat.cols();
    for (idx, &val) in mat.as_slice().iter().enumerate() {
        if !val.is_finite() {
            let row = idx.checked_div(cols).unwrap_or(0);
            let col = idx.checked_rem(cols).unwrap_or(0);
            return Err(BartikError::NonFiniteInput { context, row, col });
        }
    }
    Ok(())
}
