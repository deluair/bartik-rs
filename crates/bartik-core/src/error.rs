//! Error types for `bartik-core`.
//!
//! All library entry points return [`Result<T>`] rather than panicking,
//! enforcing strict zero-unwrap / zero-expect discipline across
//! numerical linear algebra, data ingestion, and econometric estimators.

use std::fmt;

/// Convenience result alias using [`BartikError`].
pub type Result<T> = std::result::Result<T, BartikError>;

/// Errors returned by `bartik-core` estimators, linear algebra routines, and I/O helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum BartikError {
    /// Input vectors or matrices have incompatible dimensions.
    DimensionMismatch {
        /// Human-readable description of what was validated.
        context: &'static str,
        /// Expected length or dimension.
        expected: usize,
        /// Observed length or dimension.
        actual: usize,
    },
    /// Required dataset, vector, or matrix is empty.
    EmptyData(&'static str),
    /// Configuration parameter or econometric option is outside its valid domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Reason the value is invalid.
        reason: String,
    },
    /// Input contains `NaN` or `±Inf`.
    NonFiniteInput {
        /// Input field or matrix name.
        context: &'static str,
        /// Row (or vector) index where the non-finite value occurred.
        row: usize,
        /// Column index (`0` for 1D vectors).
        col: usize,
    },
    /// Observation weight is zero, negative, or non-finite.
    NonPositiveWeight {
        /// Observation index.
        index: usize,
        /// Invalid weight value.
        value: f64,
    },
    /// Division by zero or numerically vanishing denominator (e.g., zero first stage).
    ZeroDenominator {
        /// Estimator or intermediate step where the denominator vanished.
        context: &'static str,
        /// Observed denominator value.
        value: f64,
    },
    /// Matrix is rank-deficient relative to required rank.
    RankDeficient {
        /// Context where full rank was required.
        context: &'static str,
        /// Minimum required rank.
        expected_rank: usize,
        /// Numerically detected rank.
        actual_rank: usize,
    },
    /// Linear system matrix is singular or not positive definite.
    SingularMatrix {
        /// Solver or econometric step encountering singularity.
        context: &'static str,
    },
    /// Insufficient degrees of freedom for the requested estimator or small-sample correction.
    InsufficientDegreesOfFreedom {
        /// Estimator or variance formula.
        context: &'static str,
        /// Available degrees of freedom (may be zero or negative).
        available: isize,
        /// Minimum required degrees of freedom.
        required: isize,
    },
    /// Iterative numerical solver (e.g., Jacobi SVD or special function) failed to converge.
    ConvergenceFailed {
        /// Algorithm name.
        context: &'static str,
        /// Maximum iterations executed.
        max_iter: usize,
        /// Final achieved residual or tolerance error.
        residual: f64,
    },
    /// No active shocks have positive average exposure weight (`s_k > 0`).
    ZeroExposureShock {
        /// Number of shocks inspected.
        total_shocks: usize,
    },
    /// Incomplete shares (`S_l != const`) are not spanned by location controls `W` in strict mode.
    IncompleteSharesUncontrolled {
        /// Relative projection residual `||M_W S_sum||_Omega / ||S_sum||_Omega`.
        residual_norm: f64,
    },
    /// Cluster identifier vector is invalid (e.g., too few clusters for CR1 correction).
    InvalidClusterSpec {
        /// Context (regional or shock clusters).
        context: &'static str,
        /// Explanation of the invalid specification.
        reason: String,
    },
    /// Matrix index out of bounds.
    IndexOutOfBounds {
        /// Requested row.
        row: usize,
        /// Requested column.
        col: usize,
        /// Matrix row count.
        rows: usize,
        /// Matrix column count.
        cols: usize,
    },
    /// Filesystem or stream I/O error.
    IoError(String),
    /// CSV or text parsing error.
    ParseError {
        /// 1-based line number in the input source.
        line: usize,
        /// Diagnostic parse failure description.
        message: String,
    },
    /// Placeholder error for unimplemented Stage 1 skeleton methods.
    NotImplemented(&'static str),
}

impl fmt::Display for BartikError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::EmptyData(context) => write!(f, "empty input data: {context}"),
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::NonFiniteInput { context, row, col } => {
                write!(f, "non-finite input in {context} at ({row}, {col})")
            }
            Self::NonPositiveWeight { index, value } => {
                write!(
                    f,
                    "non-positive or non-finite weight at index {index}: {value}"
                )
            }
            Self::ZeroDenominator { context, value } => {
                write!(f, "zero or near-zero denominator in {context}: {value:e}")
            }
            Self::RankDeficient {
                context,
                expected_rank,
                actual_rank,
            } => write!(
                f,
                "rank-deficient matrix in {context}: expected rank {expected_rank}, got {actual_rank}"
            ),
            Self::SingularMatrix { context } => {
                write!(f, "singular or non-positive-definite matrix in {context}")
            }
            Self::InsufficientDegreesOfFreedom {
                context,
                available,
                required,
            } => write!(
                f,
                "insufficient degrees of freedom in {context}: available {available}, required {required}"
            ),
            Self::ConvergenceFailed {
                context,
                max_iter,
                residual,
            } => write!(
                f,
                "{context} failed to converge after {max_iter} iterations (residual={residual:e})"
            ),
            Self::ZeroExposureShock { total_shocks } => write!(
                f,
                "no shocks with positive average exposure weight across {total_shocks} industries"
            ),
            Self::IncompleteSharesUncontrolled { residual_norm } => write!(
                f,
                "incomplete exposure shares are not spanned by controls W (relative residual {residual_norm:e})"
            ),
            Self::InvalidClusterSpec { context, reason } => {
                write!(f, "invalid cluster specification in {context}: {reason}")
            }
            Self::IndexOutOfBounds {
                row,
                col,
                rows,
                cols,
            } => write!(
                f,
                "matrix index ({row}, {col}) out of bounds for {rows}x{cols} matrix"
            ),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
            Self::ParseError { line, message } => {
                write!(f, "parse error at line {line}: {message}")
            }
            Self::NotImplemented(item) => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for BartikError {}

impl From<std::io::Error> for BartikError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
