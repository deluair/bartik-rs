//! Zero-dependency dense linear algebra, compensated arithmetic, and probability distributions.
//!
//! Designed strictly around IEEE-754 `f64` stability (Neumaier compensated summation,
//! column-pivoted Householder QR, one-sided Jacobi thin SVD, and cancellation-free
//! quadratic/eigenvalue formulas) using Rust `std` only, with `std::thread::scope`
//! parallelism for large matrices.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::error::{BartikError, Result};
use crate::types::ConfidenceSet;

/// Minimum matrix element count before fanning out across CPU threads.
pub(crate) const PARALLEL_WORK_THRESHOLD: usize = 16_384;

/// Cache block size for tiled matrix transposes.
const TRANSPOSE_TILE: usize = 32;

/// Global override for worker thread count (`0` means auto-detect via `available_parallelism`).
static THREAD_LIMIT: AtomicUsize = AtomicUsize::new(0);

/// Sets the maximum number of worker threads used by `bartik-core` parallel routines.
///
/// Passing `None` or `Some(0)` restores automatic detection via
/// [`std::thread::available_parallelism`].
pub fn set_num_threads(threads: Option<usize>) {
    let val = threads.unwrap_or(0);
    THREAD_LIMIT.store(val, Ordering::Relaxed);
}

/// Returns the effective maximum worker thread count currently configured.
#[inline]
pub fn effective_num_threads() -> usize {
    let configured = THREAD_LIMIT.load(Ordering::Relaxed);
    if configured > 0 {
        configured
    } else {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    }
}

/// Returns a thread count bounded by both `max_chunks` and a minimum work-per-thread budget
/// to avoid spawning threads when synchronization overhead would outweigh compute.
#[inline]
pub(crate) fn num_worker_threads_for_work(
    max_chunks: usize,
    total_ops: usize,
    min_ops_per_thread: usize,
) -> usize {
    if max_chunks <= 1 || total_ops < min_ops_per_thread * 2 {
        return 1;
    }
    let work_cap = (total_ops / min_ops_per_thread).max(1);
    effective_num_threads().min(max_chunks).min(work_cap).max(1)
}

/// Branchless Knuth error-free transformation: `a + b = s + e` exactly in IEEE-754 `f64`.
#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// 4-way unrolled FMA-friendly inner product for auto-vectorization on NEON and AVX2.
#[inline]
pub(crate) fn dot_4x(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (xa, xb) in ca.by_ref().zip(cb.by_ref()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder().iter()) {
        sum += x * y;
    }
    sum
}

/// 4-way unrolled squared Euclidean norm `sum_i a[i]^2`.
#[inline]
pub(crate) fn norm_sq_4x(a: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut ca = a.chunks_exact(4);
    for xa in ca.by_ref() {
        s0 += xa[0] * xa[0];
        s1 += xa[1] * xa[1];
        s2 += xa[2] * xa[2];
        s3 += xa[3] * xa[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &x in ca.remainder() {
        sum += x * x;
    }
    sum
}

/// 4-way unrolled vector update `dst[i] -= scale * src[i]`.
#[inline]
pub(crate) fn axpy_sub_4x(dst: &mut [f64], src: &[f64], scale: f64) {
    debug_assert_eq!(dst.len(), src.len());
    let mut cd = dst.chunks_exact_mut(4);
    let mut cs = src.chunks_exact(4);
    for (d, s) in cd.by_ref().zip(cs.by_ref()) {
        d[0] -= scale * s[0];
        d[1] -= scale * s[1];
        d[2] -= scale * s[2];
        d[3] -= scale * s[3];
    }
    for (d, &s) in cd.into_remainder().iter_mut().zip(cs.remainder().iter()) {
        *d -= scale * s;
    }
}

/// 4-way unrolled vector update `dst[i] += scale * src[i]`.
#[inline]
pub(crate) fn axpy_add_4x(dst: &mut [f64], src: &[f64], scale: f64) {
    debug_assert_eq!(dst.len(), src.len());
    let mut cd = dst.chunks_exact_mut(4);
    let mut cs = src.chunks_exact(4);
    for (d, s) in cd.by_ref().zip(cs.by_ref()) {
        d[0] += scale * s[0];
        d[1] += scale * s[1];
        d[2] += scale * s[2];
        d[3] += scale * s[3];
    }
    for (d, &s) in cd.into_remainder().iter_mut().zip(cs.remainder().iter()) {
        *d += scale * s;
    }
}

/// 4-way unrolled branchless TwoSum vector update: `sum[i] + comp[i] += scale * src[i]`.
#[inline]
fn axpy_two_sum_4x(sum: &mut [f64], comp: &mut [f64], src: &[f64], scale: f64) {
    debug_assert_eq!(sum.len(), src.len());
    debug_assert_eq!(comp.len(), src.len());
    let mut cs = sum.chunks_exact_mut(4);
    let mut cc = comp.chunks_exact_mut(4);
    let mut cx = src.chunks_exact(4);
    for ((s, c), x) in cs.by_ref().zip(cc.by_ref()).zip(cx.by_ref()) {
        let (ns0, e0) = two_sum(s[0], scale * x[0]);
        let (ns1, e1) = two_sum(s[1], scale * x[1]);
        let (ns2, e2) = two_sum(s[2], scale * x[2]);
        let (ns3, e3) = two_sum(s[3], scale * x[3]);
        s[0] = ns0;
        s[1] = ns1;
        s[2] = ns2;
        s[3] = ns3;
        c[0] += e0;
        c[1] += e1;
        c[2] += e2;
        c[3] += e3;
    }
    for ((s, c), &x) in cs
        .into_remainder()
        .iter_mut()
        .zip(cc.into_remainder().iter_mut())
        .zip(cx.remainder().iter())
    {
        let (ns, e) = two_sum(*s, scale * x);
        *s = ns;
        *c += e;
    }
}

/// 4-way unrolled plane rotation on two disjoint column slices.
#[inline]
fn jacobi_rotate_4x(col_p: &mut [f64], col_q: &mut [f64], c: f64, s: f64) {
    debug_assert_eq!(col_p.len(), col_q.len());
    let mut cp = col_p.chunks_exact_mut(4);
    let mut cq = col_q.chunks_exact_mut(4);
    for (p, q) in cp.by_ref().zip(cq.by_ref()) {
        let p0 = p[0];
        let q0 = q[0];
        let p1 = p[1];
        let q1 = q[1];
        let p2 = p[2];
        let q2 = q[2];
        let p3 = p[3];
        let q3 = q[3];
        p[0] = c * p0 - s * q0;
        q[0] = s * p0 + c * q0;
        p[1] = c * p1 - s * q1;
        q[1] = s * p1 + c * q1;
        p[2] = c * p2 - s * q2;
        q[2] = s * p2 + c * q2;
        p[3] = c * p3 - s * q3;
        q[3] = s * p3 + c * q3;
    }
    for (xp, xq) in cp
        .into_remainder()
        .iter_mut()
        .zip(cq.into_remainder().iter_mut())
    {
        let old_p = *xp;
        let old_q = *xq;
        *xp = c * old_p - s * old_q;
        *xq = s * old_p + c * old_q;
    }
}

/// Cache-blocked transpose from `src` (`src_rows x src_cols` row-major) into flat `dst`
/// (`src_cols x src_rows` row-major, equivalently `src_rows x src_cols` column-major).
pub(crate) fn transpose_tiled_into(src: &[f64], src_rows: usize, src_cols: usize, dst: &mut [f64]) {
    debug_assert_eq!(src.len(), src_rows * src_cols);
    debug_assert_eq!(dst.len(), src_rows * src_cols);
    let mut r0 = 0;
    while r0 < src_rows {
        let r_end = (r0 + TRANSPOSE_TILE).min(src_rows);
        let mut c0 = 0;
        while c0 < src_cols {
            let c_end = (c0 + TRANSPOSE_TILE).min(src_cols);
            for r in r0..r_end {
                let row_off = r * src_cols;
                for c in c0..c_end {
                    dst[c * src_rows + r] = src[row_off + c];
                }
            }
            c0 = c_end;
        }
        r0 = r_end;
    }
}

/// Converts a row-major `Matrix` (`rows x cols`) into a flat column-major `Vec<f64>` (`cols * rows`).
pub(crate) fn matrix_to_col_major(a: &Matrix) -> Vec<f64> {
    let mut cm = vec![0.0; a.rows * a.cols];
    transpose_tiled_into(&a.data, a.rows, a.cols, &mut cm);
    cm
}

/// Converts a flat column-major slice (`cols * rows`) into a row-major `Matrix` (`rows x cols`).
pub(crate) fn matrix_from_col_major(rows: usize, cols: usize, cm: &[f64]) -> Result<Matrix> {
    if cm.len() != rows * cols {
        return Err(BartikError::DimensionMismatch {
            context: "matrix_from_col_major",
            expected: rows * cols,
            actual: cm.len(),
        });
    }
    let mut data = vec![0.0; rows * cols];
    transpose_tiled_into(cm, cols, rows, &mut data);
    Ok(Matrix { rows, cols, data })
}

/// Row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a row-major `rows x cols` matrix from a flat vector, validating length.
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| BartikError::InvalidParameter {
                name: "rows * cols",
                reason: "matrix dimensions overflow usize".to_string(),
            })?;
        if data.len() != expected {
            return Err(BartikError::DimensionMismatch {
                context: "Matrix::new data length",
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a `rows x cols` matrix filled with `0.0`.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| BartikError::InvalidParameter {
                name: "rows * cols",
                reason: "matrix dimensions overflow usize".to_string(),
            })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.set(i, i, 1.0)?;
        }
        Ok(mat)
    }

    /// Constructs a row-major matrix from a slice of equal-length column vectors.
    pub fn from_columns(columns: &[Vec<f64>]) -> Result<Self> {
        let cols = columns.len();
        if cols == 0 {
            return Ok(Self {
                rows: 0,
                cols: 0,
                data: Vec::new(),
            });
        }
        let rows = columns[0].len();
        for col in columns.iter().skip(1) {
            if col.len() != rows {
                return Err(BartikError::DimensionMismatch {
                    context: "Matrix::from_columns column length",
                    expected: rows,
                    actual: col.len(),
                });
            }
        }
        let mut data = vec![0.0; rows * cols];
        for (c, col) in columns.iter().enumerate() {
            for (r, &val) in col.iter().enumerate() {
                data[r * cols + c] = val;
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Underlying flat row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Underlying mutable flat row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Bounds-checked element read.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(BartikError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Bounds-checked element write.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(BartikError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Returns a contiguous slice view of row `row`.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.rows {
            return Err(BartikError::IndexOutOfBounds {
                row,
                col: 0,
                rows: self.rows,
                cols: self.cols,
            });
        }
        let start = row * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Copies column `col` into a new `Vec<f64>`.
    pub fn col(&self, col: usize) -> Result<Vec<f64>> {
        if col >= self.cols {
            return Err(BartikError::IndexOutOfBounds {
                row: 0,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            out.push(self.data[r * self.cols + col]);
        }
        Ok(out)
    }

    /// Returns the transposed matrix `A^T` using a cache-blocked tile layout.
    pub fn transpose(&self) -> Result<Self> {
        let mut out = Self::zeros(self.cols, self.rows)?;
        transpose_tiled_into(&self.data, self.rows, self.cols, &mut out.data);
        Ok(out)
    }

    /// Computes matrix-vector product `A * v` using 4-way unrolled compensated row dot products.
    pub fn matvec(&self, v: &[f64]) -> Result<Vec<f64>> {
        if v.len() != self.cols {
            return Err(BartikError::DimensionMismatch {
                context: "Matrix::matvec",
                expected: self.cols,
                actual: v.len(),
            });
        }
        let mut out = vec![0.0; self.rows];
        if self.rows == 0 || self.cols == 0 {
            return Ok(out);
        }
        let cols = self.cols;
        let data = &self.data;
        let n_threads = num_worker_threads_for_work(
            self.rows,
            self.rows.saturating_mul(cols),
            PARALLEL_WORK_THRESHOLD,
        );
        if n_threads > 1 {
            let chunk = self.rows.div_ceil(n_threads);
            thread::scope(|s| {
                for (block_idx, out_chunk) in out.chunks_mut(chunk).enumerate() {
                    let row_start = block_idx * chunk;
                    s.spawn(move || {
                        for (offset, dst) in out_chunk.iter_mut().enumerate() {
                            let r = row_start + offset;
                            let row = &data[r * cols..(r + 1) * cols];
                            *dst = dot_kahan_unchecked(row, v);
                        }
                    });
                }
            });
        } else {
            for (r, dst) in out.iter_mut().enumerate() {
                let row = &data[r * cols..(r + 1) * cols];
                *dst = dot_kahan_unchecked(row, v);
            }
        }
        Ok(out)
    }

    /// Computes `A^T * v` using cache-sequential row-wise 4x unrolled TwoSum accumulation.
    pub fn transpose_matvec(&self, v: &[f64]) -> Result<Vec<f64>> {
        if v.len() != self.rows {
            return Err(BartikError::DimensionMismatch {
                context: "Matrix::transpose_matvec",
                expected: self.rows,
                actual: v.len(),
            });
        }
        let mut out = vec![0.0; self.cols];
        if self.rows == 0 || self.cols == 0 {
            return Ok(out);
        }
        let rows = self.rows;
        let cols = self.cols;
        let data = &self.data;
        let work = rows.saturating_mul(cols);
        let n_threads = num_worker_threads_for_work(rows, work, PARALLEL_WORK_THRESHOLD * 2);
        if n_threads > 1 {
            let row_chunk = rows.div_ceil(n_threads);
            let mut partials: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(n_threads);
            thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut start = 0;
                while start < rows {
                    let end = (start + row_chunk).min(rows);
                    handles.push(s.spawn(move || {
                        let mut sum = vec![0.0; cols];
                        let mut comp = vec![0.0; cols];
                        for (r, &vr) in v.iter().enumerate().take(end).skip(start) {
                            let row = &data[r * cols..(r + 1) * cols];
                            axpy_two_sum_4x(&mut sum, &mut comp, row, vr);
                        }
                        (sum, comp)
                    }));
                    start = end;
                }
                let mut worker_panicked = false;
                for h in handles {
                    match h.join() {
                        Ok(pair) => partials.push(pair),
                        Err(_) => worker_panicked = true,
                    }
                }
                if worker_panicked {
                    return Err(BartikError::IoError(
                        "worker thread panicked in Matrix::transpose_matvec".to_string(),
                    ));
                }
                Ok(())
            })?;
            let mut total_comp = vec![0.0; cols];
            for (p_sum, p_comp) in partials {
                for c in 0..cols {
                    let (ns, e) = two_sum(out[c], p_sum[c]);
                    out[c] = ns;
                    total_comp[c] += e + p_comp[c];
                }
            }
            for c in 0..cols {
                out[c] += total_comp[c];
            }
        } else {
            let mut comp = vec![0.0; cols];
            for (r, &vr) in v.iter().enumerate() {
                let row = &data[r * cols..(r + 1) * cols];
                axpy_two_sum_4x(&mut out, &mut comp, row, vr);
            }
            for c in 0..cols {
                out[c] += comp[c];
            }
        }
        Ok(out)
    }

    /// Computes matrix-matrix product `A * B` using 4x unrolled inner products over a tiled `B^T`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(BartikError::DimensionMismatch {
                context: "Matrix::matmul",
                expected: self.cols,
                actual: rhs.rows,
            });
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n)?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(out);
        }
        let rhs_t = rhs.transpose()?;
        let a_data = &self.data;
        let bt_data = &rhs_t.data;
        let work = m.saturating_mul(n).saturating_mul(k);
        let use_compensated = n <= 16 || work < PARALLEL_WORK_THRESHOLD;
        let n_threads = num_worker_threads_for_work(m, work, 131_072);
        if n_threads > 1 && m >= 4 {
            let row_chunk = m.div_ceil(n_threads);
            let out_slice = &mut out.data;
            thread::scope(|s| {
                for (block_idx, row_buf) in out_slice.chunks_mut(row_chunk * n).enumerate() {
                    let r_start = block_idx * row_chunk;
                    let r_count = row_buf.len() / n;
                    s.spawn(move || {
                        for local_r in 0..r_count {
                            let r = r_start + local_r;
                            let a_row = &a_data[r * k..(r + 1) * k];
                            let dst_row = &mut row_buf[local_r * n..(local_r + 1) * n];
                            for (c, dst) in dst_row.iter_mut().enumerate() {
                                let b_col = &bt_data[c * k..(c + 1) * k];
                                *dst = if use_compensated {
                                    dot_kahan_unchecked(a_row, b_col)
                                } else {
                                    dot_4x(a_row, b_col)
                                };
                            }
                        }
                    });
                }
            });
        } else {
            for r in 0..m {
                let a_row = &a_data[r * k..(r + 1) * k];
                let dst_row = &mut out.data[r * n..(r + 1) * n];
                for (c, dst) in dst_row.iter_mut().enumerate() {
                    let b_col = &bt_data[c * k..(c + 1) * k];
                    *dst = if use_compensated {
                        dot_kahan_unchecked(a_row, b_col)
                    } else {
                        dot_4x(a_row, b_col)
                    };
                }
            }
        }
        Ok(out)
    }

    /// Horizontally concatenates `self` and `rhs` (`[self, rhs]`).
    pub fn hstack(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows {
            return Err(BartikError::DimensionMismatch {
                context: "Matrix::hstack row count",
                expected: self.rows,
                actual: rhs.rows,
            });
        }
        let new_cols = self.cols + rhs.cols;
        let mut data = Vec::with_capacity(self.rows * new_cols);
        for r in 0..self.rows {
            let l_start = r * self.cols;
            let r_start = r * rhs.cols;
            data.extend_from_slice(&self.data[l_start..l_start + self.cols]);
            data.extend_from_slice(&rhs.data[r_start..r_start + rhs.cols]);
        }
        Ok(Self {
            rows: self.rows,
            cols: new_cols,
            data,
        })
    }
}

/// Result of a column-pivoted Householder QR decomposition `A * Pi = Q * R`.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Reduced orthonormal factor `Q` of shape `m x rank`.
    pub q: Matrix,
    /// Upper-triangular factor `R` of shape `rank x n`.
    pub r: Matrix,
    /// Column permutation vector `Pi` of length `n`.
    pub perm: Vec<usize>,
    /// Numerically determined rank.
    pub rank: usize,
}

/// Result of a thin Singular Value Decomposition `A = U * diag(S) * V^T`.
#[derive(Debug, Clone)]
pub struct SvdDecomposition {
    /// Left singular vectors `U` of shape `m x k`, where `k = min(m, n)`.
    pub u: Matrix,
    /// Non-negative singular values in descending order of length `k`.
    pub singular_values: Vec<f64>,
    /// Right singular vectors `V` of shape `n x k` (columns are singular vectors).
    pub v: Matrix,
    /// Numerically determined rank given tolerance `max(m, n) * eps * s_max`.
    pub rank: usize,
}

/// Result of a `2 x 2` symmetric eigendecomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eigen2x2 {
    /// Smaller eigenvalue.
    pub lambda_min: f64,
    /// Larger eigenvalue.
    pub lambda_max: f64,
}

/// 4-way unrolled branchless Knuth TwoSum compensated sum over a slice of `f64`.
#[inline]
pub fn compensated_sum(values: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let mut chunks = values.chunks_exact(4);
    for ch in chunks.by_ref() {
        let (ns0, e0) = two_sum(s0, ch[0]);
        let (ns1, e1) = two_sum(s1, ch[1]);
        let (ns2, e2) = two_sum(s2, ch[2]);
        let (ns3, e3) = two_sum(s3, ch[3]);
        s0 = ns0;
        s1 = ns1;
        s2 = ns2;
        s3 = ns3;
        c0 += e0;
        c1 += e1;
        c2 += e2;
        c3 += e3;
    }

    let (s01, e01) = two_sum(s0, s1);
    let (s23, e23) = two_sum(s2, s3);
    let (mut sum, e_all) = two_sum(s01, s23);
    let mut comp = (c0 + c1) + (c2 + c3) + (e01 + e23) + e_all;

    for &x in chunks.remainder() {
        let (ns, e) = two_sum(sum, x);
        sum = ns;
        comp += e;
    }
    sum + comp
}

#[inline]
pub(crate) fn dot_kahan_unchecked(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (xa, xb) in ca.by_ref().zip(cb.by_ref()) {
        let (ns0, e0) = two_sum(s0, xa[0] * xb[0]);
        let (ns1, e1) = two_sum(s1, xa[1] * xb[1]);
        let (ns2, e2) = two_sum(s2, xa[2] * xb[2]);
        let (ns3, e3) = two_sum(s3, xa[3] * xb[3]);
        s0 = ns0;
        s1 = ns1;
        s2 = ns2;
        s3 = ns3;
        c0 += e0;
        c1 += e1;
        c2 += e2;
        c3 += e3;
    }

    let (s01, e01) = two_sum(s0, s1);
    let (s23, e23) = two_sum(s2, s3);
    let (mut sum, e_all) = two_sum(s01, s23);
    let mut comp = (c0 + c1) + (c2 + c3) + (e01 + e23) + e_all;

    for (&x, &y) in ca.remainder().iter().zip(cb.remainder().iter()) {
        let (ns, e) = two_sum(sum, x * y);
        sum = ns;
        comp += e;
    }
    sum + comp
}

/// Compensated inner product `sum_i a[i] * b[i]`.
pub fn dot_kahan(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(BartikError::DimensionMismatch {
            context: "dot_kahan",
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(dot_kahan_unchecked(a, b))
}

/// Compensated weighted inner product `sum_i w[i] * a[i] * b[i]`.
pub fn weighted_dot_kahan(w: &[f64], a: &[f64], b: &[f64]) -> Result<f64> {
    if w.len() != a.len() || w.len() != b.len() {
        return Err(BartikError::DimensionMismatch {
            context: "weighted_dot_kahan",
            expected: w.len(),
            actual: if a.len() != w.len() { a.len() } else { b.len() },
        });
    }
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let mut cw = w.chunks_exact(4);
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for ((xw, xa), xb) in cw.by_ref().zip(ca.by_ref()).zip(cb.by_ref()) {
        let (ns0, e0) = two_sum(s0, xw[0] * xa[0] * xb[0]);
        let (ns1, e1) = two_sum(s1, xw[1] * xa[1] * xb[1]);
        let (ns2, e2) = two_sum(s2, xw[2] * xa[2] * xb[2]);
        let (ns3, e3) = two_sum(s3, xw[3] * xa[3] * xb[3]);
        s0 = ns0;
        s1 = ns1;
        s2 = ns2;
        s3 = ns3;
        c0 += e0;
        c1 += e1;
        c2 += e2;
        c3 += e3;
    }

    let (s01, e01) = two_sum(s0, s1);
    let (s23, e23) = two_sum(s2, s3);
    let (mut sum, e_all) = two_sum(s01, s23);
    let mut comp = (c0 + c1) + (c2 + c3) + (e01 + e23) + e_all;

    for ((&wi, &ai), &bi) in cw
        .remainder()
        .iter()
        .zip(ca.remainder().iter())
        .zip(cb.remainder().iter())
    {
        let (ns, e) = two_sum(sum, wi * ai * bi);
        sum = ns;
        comp += e;
    }
    Ok(sum + comp)
}

/// Two-pass compensated weighted mean and population variance for normalized or positive weights.
pub fn weighted_mean_var(values: &[f64], weights: &[f64]) -> Result<(f64, f64)> {
    if values.len() != weights.len() {
        return Err(BartikError::DimensionMismatch {
            context: "weighted_mean_var",
            expected: values.len(),
            actual: weights.len(),
        });
    }
    if values.is_empty() {
        return Err(BartikError::EmptyData("weighted_mean_var"));
    }
    let w_sum = compensated_sum(weights);
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(BartikError::ZeroDenominator {
            context: "weighted_mean_var weight sum",
            value: w_sum,
        });
    }
    let mean = dot_kahan_unchecked(values, weights) / w_sum;

    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut c3 = 0.0_f64;
    let mut cx = values.chunks_exact(4);
    let mut cw = weights.chunks_exact(4);
    for (xv, wv) in cx.by_ref().zip(cw.by_ref()) {
        let d0 = xv[0] - mean;
        let d1 = xv[1] - mean;
        let d2 = xv[2] - mean;
        let d3 = xv[3] - mean;
        let (ns0, e0) = two_sum(s0, wv[0] * d0 * d0);
        let (ns1, e1) = two_sum(s1, wv[1] * d1 * d1);
        let (ns2, e2) = two_sum(s2, wv[2] * d2 * d2);
        let (ns3, e3) = two_sum(s3, wv[3] * d3 * d3);
        s0 = ns0;
        s1 = ns1;
        s2 = ns2;
        s3 = ns3;
        c0 += e0;
        c1 += e1;
        c2 += e2;
        c3 += e3;
    }
    let (s01, e01) = two_sum(s0, s1);
    let (s23, e23) = two_sum(s2, s3);
    let (mut var_num, e_all) = two_sum(s01, s23);
    let mut var_c = (c0 + c1) + (c2 + c3) + (e01 + e23) + e_all;
    for (&x, &w) in cx.remainder().iter().zip(cw.remainder().iter()) {
        let d = x - mean;
        let (ns, e) = two_sum(var_num, w * d * d);
        var_num = ns;
        var_c += e;
    }
    let var = ((var_num + var_c) / w_sum).max(0.0);
    Ok((mean, var))
}

/// Computes weighted quantile for `q in [0, 1]` using cumulative normalized weights.
pub(crate) fn weighted_quantile(values: &[f64], weights: &[f64], q: f64) -> Result<f64> {
    if values.len() != weights.len() {
        return Err(BartikError::DimensionMismatch {
            context: "weighted_quantile",
            expected: values.len(),
            actual: weights.len(),
        });
    }
    if values.is_empty() {
        return Err(BartikError::EmptyData("weighted_quantile"));
    }
    if !(0.0..=1.0).contains(&q) || !q.is_finite() {
        return Err(BartikError::InvalidParameter {
            name: "q",
            reason: format!("quantile must be in [0, 1], got {q}"),
        });
    }
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let total_w = compensated_sum(weights);
    if !total_w.is_finite() || total_w <= 0.0 {
        return Err(BartikError::ZeroDenominator {
            context: "weighted_quantile weight sum",
            value: total_w,
        });
    }
    let target = q * total_w;
    let mut cum_s = 0.0_f64;
    let mut cum_c = 0.0_f64;
    for &(val, w) in &pairs {
        let (ns, err) = two_sum(cum_s, w);
        cum_s = ns;
        cum_c += err;
        if cum_s + cum_c >= target {
            return Ok(val);
        }
    }
    Ok(pairs[pairs.len() - 1].0)
}

/// Internal raw output of column-major pivoted Householder QR.
pub(crate) struct QrColMajorRaw {
    /// Optional flat column-major thin `Q` (`rank * m`).
    pub q_cm: Option<Vec<f64>>,
    /// Upper-triangular `R` (`rank x n`, row-major).
    pub r: Matrix,
    /// Column permutation `Pi` of length `n`.
    pub perm: Vec<usize>,
    /// Detected numerical rank.
    pub rank: usize,
    /// Optional `Q^T * rhs` (length `m`, first `rank` entries correspond to `Q_r^T rhs`).
    pub qt_rhs: Option<Vec<f64>>,
}

/// Column-pivoted Householder QR operating in-place on a flat column-major buffer `cm` (`n * m`).
///
/// - Zero `Vec<Vec<f64>>` allocations; Householder vectors are packed into one flat triangle buffer.
/// - Uses 4x unrolled SIMD dot/axpy kernels and `std::thread::scope` across trailing columns and
///   thin-`Q` accumulation.
/// - When `build_q == false` and `rhs_in == Some(b)`, applies reflectors directly to `b` in `O(m*n)`
///   without ever forming `Q`.
pub(crate) fn qr_pivoted_col_major(
    m: usize,
    n: usize,
    cm: &mut [f64],
    build_q: bool,
    rhs_in: Option<&[f64]>,
) -> Result<QrColMajorRaw> {
    if cm.len() != m * n {
        return Err(BartikError::DimensionMismatch {
            context: "qr_pivoted_col_major buffer length",
            expected: m * n,
            actual: cm.len(),
        });
    }
    if m == 0 || n == 0 {
        return Ok(QrColMajorRaw {
            q_cm: if build_q { Some(Vec::new()) } else { None },
            r: Matrix::zeros(0, n)?,
            perm: (0..n).collect(),
            rank: 0,
            qt_rhs: rhs_in.map(|b| b.to_vec()),
        });
    }

    let k_max = m.min(n);
    let use_compensated = n <= 32;
    let mut perm: Vec<usize> = (0..n).collect();
    let mut col_norms_sq: Vec<f64> = Vec::with_capacity(n);
    let mut init_norms_sq: Vec<f64> = Vec::with_capacity(n);
    for j in 0..n {
        let col = &cm[j * m..(j + 1) * m];
        let nsq = if use_compensated {
            dot_kahan_unchecked(col, col)
        } else {
            norm_sq_4x(col)
        };
        col_norms_sq.push(nsq);
        init_norms_sq.push(nsq);
    }

    // Flat packed Householder vectors (total size <= k_max * m - k_max*(k_max-1)/2).
    let tri_cap = k_max * m - (k_max * k_max.saturating_sub(1)) / 2;
    let mut h_vecs: Vec<f64> = Vec::with_capacity(tri_cap);
    let mut h_offsets: Vec<usize> = Vec::with_capacity(k_max);
    let mut h_betas: Vec<f64> = Vec::with_capacity(k_max);

    let mut rhs_work: Option<Vec<f64>> = rhs_in.map(|b| b.to_vec());
    let mut r_diag_max = 0.0_f64;
    let mut rank = 0_usize;

    for step in 0..k_max {
        // Select column with largest remaining norm squared.
        let mut pivot = step;
        let mut best_norm_sq = col_norms_sq[step];
        for (j, &nsq) in col_norms_sq.iter().enumerate().take(n).skip(step + 1) {
            if nsq > best_norm_sq {
                best_norm_sq = nsq;
                pivot = j;
            }
        }

        if pivot != step {
            let (left, right) = cm.split_at_mut(pivot * m);
            left[step * m..(step + 1) * m].swap_with_slice(&mut right[..m]);
            perm.swap(step, pivot);
            col_norms_sq.swap(step, pivot);
            init_norms_sq.swap(step, pivot);
        }

        let tail_len = m - step;
        let piv_col = &mut cm[step * m..(step + 1) * m];
        let norm_x = if use_compensated {
            dot_kahan_unchecked(&piv_col[step..m], &piv_col[step..m]).sqrt()
        } else {
            norm_sq_4x(&piv_col[step..m]).sqrt()
        };

        if step == 0 {
            r_diag_max = norm_x;
        }
        let tol = (m.max(n) as f64) * f64::EPSILON * r_diag_max;
        if norm_x == 0.0 || norm_x <= tol {
            break;
        }

        rank = step + 1;

        // Householder vector v of length m - step packed into h_vecs without new heap allocation.
        let x0 = piv_col[step];
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
        let v_offset = h_vecs.len();
        h_offsets.push(v_offset);
        h_vecs.push(x0 - alpha);
        h_vecs.extend_from_slice(&piv_col[step + 1..m]);
        let v_slice = &h_vecs[v_offset..v_offset + tail_len];

        let v_norm_sq = if use_compensated {
            dot_kahan_unchecked(v_slice, v_slice)
        } else {
            norm_sq_4x(v_slice)
        };
        let beta = if v_norm_sq > 0.0 {
            2.0 / v_norm_sq
        } else {
            0.0
        };
        h_betas.push(beta);

        // Update pivot column explicitly.
        piv_col[step] = alpha;
        piv_col[step + 1..m].fill(0.0);

        if beta > 0.0 {
            // Apply reflector directly to rhs_work if solving A x = b without building Q.
            if let Some(ref mut rhs) = rhs_work {
                let rhs_tail = &mut rhs[step..m];
                let dot_vr = dot_kahan_unchecked(v_slice, rhs_tail);
                axpy_sub_4x(rhs_tail, v_slice, beta * dot_vr);
            }

            // Apply reflector H = I - beta * v * v^T to remaining columns (step + 1)..n.
            // Use a high per-thread work floor (262_144 ops) so per-step thread spawn never
            // outweighs in-cache single-threaded AVX2/NEON execution.
            let rem_cols = n - (step + 1);
            if rem_cols > 0 {
                let ops = rem_cols.saturating_mul(tail_len);
                let n_threads = num_worker_threads_for_work(rem_cols, ops, 262_144);
                let trailing_cm = &mut cm[(step + 1) * m..];
                let trailing_nsq = &mut col_norms_sq[step + 1..];
                let trailing_init = &mut init_norms_sq[step + 1..];

                if n_threads > 1 {
                    let col_chunk = rem_cols.div_ceil(n_threads);
                    thread::scope(|s| {
                        for ((cm_blk, nsq_blk), init_blk) in trailing_cm
                            .chunks_mut(col_chunk * m)
                            .zip(trailing_nsq.chunks_mut(col_chunk))
                            .zip(trailing_init.chunks_mut(col_chunk))
                        {
                            s.spawn(move || {
                                let count = nsq_blk.len();
                                for local_j in 0..count {
                                    let col = &mut cm_blk[local_j * m..(local_j + 1) * m];
                                    let col_tail = &mut col[step..m];
                                    let dot_vc = dot_4x(v_slice, col_tail);
                                    axpy_sub_4x(col_tail, v_slice, beta * dot_vc);
                                    let r_val = col[step];
                                    let downdated = nsq_blk[local_j] - r_val * r_val;
                                    if downdated <= 1e-8 * init_blk[local_j] || downdated < 0.0 {
                                        let exact_sq = norm_sq_4x(&col[step + 1..m]);
                                        nsq_blk[local_j] = exact_sq;
                                        init_blk[local_j] = exact_sq;
                                    } else {
                                        nsq_blk[local_j] = downdated;
                                    }
                                }
                            });
                        }
                    });
                } else if use_compensated {
                    for local_j in 0..rem_cols {
                        let col = &mut trailing_cm[local_j * m..(local_j + 1) * m];
                        let col_tail = &mut col[step..m];
                        let dot_vc = dot_kahan_unchecked(v_slice, col_tail);
                        axpy_sub_4x(col_tail, v_slice, beta * dot_vc);
                        let r_val = col[step];
                        let downdated = trailing_nsq[local_j] - r_val * r_val;
                        if downdated <= 1e-8 * trailing_init[local_j] || downdated < 0.0 {
                            let rem = &col[step + 1..m];
                            let exact_sq = dot_kahan_unchecked(rem, rem);
                            trailing_nsq[local_j] = exact_sq;
                            trailing_init[local_j] = exact_sq;
                        } else {
                            trailing_nsq[local_j] = downdated;
                        }
                    }
                } else {
                    for local_j in 0..rem_cols {
                        let col = &mut trailing_cm[local_j * m..(local_j + 1) * m];
                        let col_tail = &mut col[step..m];
                        let dot_vc = dot_4x(v_slice, col_tail);
                        axpy_sub_4x(col_tail, v_slice, beta * dot_vc);
                        let r_val = col[step];
                        let downdated = trailing_nsq[local_j] - r_val * r_val;
                        if downdated <= 1e-8 * trailing_init[local_j] || downdated < 0.0 {
                            let exact_sq = norm_sq_4x(&col[step + 1..m]);
                            trailing_nsq[local_j] = exact_sq;
                            trailing_init[local_j] = exact_sq;
                        } else {
                            trailing_nsq[local_j] = downdated;
                        }
                    }
                }
            }
        }
    }

    // Build upper-triangular R (rank x n, row-major).
    let mut r_mat = Matrix::zeros(rank, n)?;
    for row in 0..rank {
        let dst_row = &mut r_mat.data[row * n..(row + 1) * n];
        for (col_idx, dst) in dst_row.iter_mut().enumerate().skip(row) {
            *dst = cm[col_idx * m + row];
        }
    }

    // Accumulate thin Q (m x rank, stored column-major as rank * m) only if requested.
    let q_cm = if build_q {
        let mut q_buf = vec![0.0; rank * m];
        if rank > 0 {
            let q_ops = (rank * rank / 2).saturating_mul(m);
            let n_threads = num_worker_threads_for_work(rank, q_ops, 16_384);
            let h_vecs_ref = &h_vecs;
            let h_offsets_ref = &h_offsets;
            let h_betas_ref = &h_betas;

            if n_threads > 1 {
                let col_chunk = rank.div_ceil(n_threads);
                thread::scope(|s| {
                    for (blk_idx, q_blk) in q_buf.chunks_mut(col_chunk * m).enumerate() {
                        let j_start = blk_idx * col_chunk;
                        let count = q_blk.len() / m;
                        s.spawn(move || {
                            for local_j in 0..count {
                                let j = j_start + local_j;
                                let e = &mut q_blk[local_j * m..(local_j + 1) * m];
                                e[j] = 1.0;
                                for step in (0..=j).rev() {
                                    let beta = h_betas_ref[step];
                                    if beta > 0.0 {
                                        let off = h_offsets_ref[step];
                                        let v = &h_vecs_ref[off..off + (m - step)];
                                        let e_tail = &mut e[step..m];
                                        let dot_ve = dot_4x(v, e_tail);
                                        axpy_sub_4x(e_tail, v, beta * dot_ve);
                                    }
                                }
                            }
                        });
                    }
                });
            } else {
                for j in 0..rank {
                    let e = &mut q_buf[j * m..(j + 1) * m];
                    e[j] = 1.0;
                    for step in (0..=j).rev() {
                        let beta = h_betas_ref[step];
                        if beta > 0.0 {
                            let off = h_offsets_ref[step];
                            let v = &h_vecs_ref[off..off + (m - step)];
                            let e_tail = &mut e[step..m];
                            let dot_ve = if use_compensated {
                                dot_kahan_unchecked(v, e_tail)
                            } else {
                                dot_4x(v, e_tail)
                            };
                            axpy_sub_4x(e_tail, v, beta * dot_ve);
                        }
                    }
                }
            }
        }
        Some(q_buf)
    } else {
        None
    };

    Ok(QrColMajorRaw {
        q_cm,
        r: r_mat,
        perm,
        rank,
        qt_rhs: rhs_work,
    })
}

/// Computes column-pivoted Householder QR decomposition of `a`: `A * Pi = Q * R`.
///
/// Uses column norm downdating with exact norm recomputation whenever the downdated
/// norm drops below `1e-4` of its initial value, avoiding pivot corruption.
pub fn qr_pivoted(a: &Matrix) -> Result<QrDecomposition> {
    let m = a.rows();
    let n = a.cols();
    if m == 0 || n == 0 {
        return Ok(QrDecomposition {
            q: Matrix::zeros(m, 0)?,
            r: Matrix::zeros(0, n)?,
            perm: (0..n).collect(),
            rank: 0,
        });
    }

    let mut cm = matrix_to_col_major(a);
    let raw = qr_pivoted_col_major(m, n, &mut cm, true, None)?;
    let q_mat = match raw.q_cm {
        Some(q_buf) if raw.rank > 0 => matrix_from_col_major(m, raw.rank, &q_buf)?,
        _ => Matrix::zeros(m, 0)?,
    };

    Ok(QrDecomposition {
        q: q_mat,
        r: raw.r,
        perm: raw.perm,
        rank: raw.rank,
    })
}

/// Projects out columns spanned by orthonormal `q` from weighted vector `tilde_v`:
/// returns `tilde_v - q * (q^T * tilde_v)`.
///
/// Performs classical Gram-Schmidt with one re-orthogonalization pass (DGKS) to guarantee
/// full machine-precision orthogonality `||Q^T r|| <= O(eps) ||tilde_v||`, reusing a single
/// small workspace buffer across both passes.
pub fn orthogonalize_against_q(q: &Matrix, tilde_v: &[f64]) -> Result<Vec<f64>> {
    if q.rows() != tilde_v.len() {
        return Err(BartikError::DimensionMismatch {
            context: "orthogonalize_against_q",
            expected: q.rows(),
            actual: tilde_v.len(),
        });
    }
    let mut resid = tilde_v.to_vec();
    let r = q.cols();
    if r == 0 {
        return Ok(resid);
    }
    let l = q.rows();
    let q_data = q.as_slice();
    let mut proj = vec![0.0; r];
    let mut comp = vec![0.0; r];

    for _pass in 0..2 {
        proj.fill(0.0);
        comp.fill(0.0);
        for row_idx in 0..l {
            let rv = resid[row_idx];
            let q_row = &q_data[row_idx * r..(row_idx + 1) * r];
            axpy_two_sum_4x(&mut proj, &mut comp, q_row, rv);
        }
        for c in 0..r {
            proj[c] += comp[c];
        }
        for (row_idx, dst) in resid.iter_mut().enumerate() {
            let q_row = &q_data[row_idx * r..(row_idx + 1) * r];
            *dst -= dot_kahan_unchecked(q_row, &proj);
        }
    }
    Ok(resid)
}

/// Projects every column of flat column-major `a_cm` (`k * l`) orthogonally in-place against
/// flat column-major orthonormal `q_cm` (`r * l`) with 2-pass DGKS re-orthogonalization.
pub(crate) fn orthogonalize_col_major_against_q(
    q_cm: &[f64],
    l: usize,
    r: usize,
    a_cm: &mut [f64],
    k: usize,
) {
    debug_assert_eq!(q_cm.len(), r * l);
    debug_assert_eq!(a_cm.len(), k * l);
    if r == 0 || k == 0 || l == 0 {
        return;
    }

    let ops = l.saturating_mul(k).saturating_mul(r);
    let n_threads = num_worker_threads_for_work(k, ops, 16_384);
    if n_threads > 1 && k >= 4 {
        let col_chunk = k.div_ceil(n_threads);
        thread::scope(|s| {
            for col_blk in a_cm.chunks_mut(col_chunk * l) {
                s.spawn(move || {
                    for col in col_blk.chunks_exact_mut(l) {
                        for _pass in 0..2 {
                            for j in 0..r {
                                let qc = &q_cm[j * l..(j + 1) * l];
                                let coeff = dot_4x(qc, col);
                                axpy_sub_4x(col, qc, coeff);
                            }
                        }
                    }
                });
            }
        });
    } else {
        for col in a_cm.chunks_exact_mut(l) {
            for _pass in 0..2 {
                for j in 0..r {
                    let qc = &q_cm[j * l..(j + 1) * l];
                    let coeff = dot_4x(qc, col);
                    axpy_sub_4x(col, qc, coeff);
                }
            }
        }
    }
}

/// Computes thin SVD of `a` via pivoted Householder QR followed by one-sided Jacobi sweeps.
///
/// Handles arbitrary rectangular shapes (`m >= n` and `m < n`) and rank-deficient matrices,
/// returning singular values in descending order with relative accuracy `O(eps)`.
pub fn svd_thin(a: &Matrix) -> Result<SvdDecomposition> {
    let m = a.rows();
    let n = a.cols();
    let k = m.min(n);
    if k == 0 {
        return Ok(SvdDecomposition {
            u: Matrix::zeros(m, 0)?,
            singular_values: Vec::new(),
            v: Matrix::zeros(n, 0)?,
            rank: 0,
        });
    }

    if m < n {
        let at = a.transpose()?;
        let svd_t = svd_thin_tall(&at)?;
        return Ok(SvdDecomposition {
            u: svd_t.v,
            singular_values: svd_t.singular_values,
            v: svd_t.u,
            rank: svd_t.rank,
        });
    }
    svd_thin_tall(a)
}

/// Thin SVD for tall or square matrices `m >= n` using flat column-major Jacobi buffers.
fn svd_thin_tall(a: &Matrix) -> Result<SvdDecomposition> {
    let m = a.rows();
    let n = a.cols();
    debug_assert!(m >= n);

    // Step 1: Column-pivoted Householder QR: A * Pi = Q_qr * R_qr (Q_qr: m x r, R_qr: r x n).
    let qr = qr_pivoted(a)?;
    let r_qr = qr.rank;

    if r_qr == 0 {
        let mut u = Matrix::zeros(m, n)?;
        for i in 0..n {
            u.data[i * n + i] = 1.0;
        }
        return Ok(SvdDecomposition {
            u,
            singular_values: vec![0.0; n],
            v: Matrix::identity(n)?,
            rank: 0,
        });
    }

    // Step 2: Flat column-major B = R_qr^T (n x r_qr, stored as r_qr columns of length n).
    // Row `row` of R_qr is already contiguous of length `n`, so B_cm == R_qr.as_slice()!
    let mut b_cm = qr.r.as_slice().to_vec();

    // W_right accumulates right rotations on R_qr^T (size r_qr x r_qr), flat column-major.
    let mut v_jac_cm = vec![0.0; r_qr * r_qr];
    for j in 0..r_qr {
        v_jac_cm[j * r_qr + j] = 1.0;
    }

    let max_sweeps = 60.max(2 * r_qr);
    let tol_jac = 2.0 * f64::EPSILON;
    let mut converged = r_qr <= 1;
    let mut last_max_off = 0.0_f64;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..r_qr {
            for q in (p + 1)..r_qr {
                let (b_left, b_right) = b_cm.split_at_mut(q * n);
                let col_p = &mut b_left[p * n..(p + 1) * n];
                let col_q = &mut b_right[..n];

                let app = norm_sq_4x(col_p);
                let aqq = norm_sq_4x(col_q);
                let apq = dot_4x(col_p, col_q);

                // Compute sqrt(app) * sqrt(aqq) separately to avoid overflow/underflow in app * aqq.
                let denom = app.sqrt() * aqq.sqrt();
                if denom == 0.0 {
                    continue;
                }
                let rel_off = apq.abs() / denom;
                if rel_off > max_off {
                    max_off = rel_off;
                }
                if rel_off <= tol_jac {
                    continue;
                }

                // Exact Jacobi angle (Rutishauser / Demmel-Veselic formula) using hypot for overflow safety.
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                jacobi_rotate_4x(col_p, col_q, c, s);

                let (v_left, v_right) = v_jac_cm.split_at_mut(q * r_qr);
                let vp = &mut v_left[p * r_qr..(p + 1) * r_qr];
                let vq = &mut v_right[..r_qr];
                jacobi_rotate_4x(vp, vq, c, s);
            }
        }
        last_max_off = max_off;
        if max_off <= tol_jac {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(BartikError::ConvergenceFailed {
            context: "svd_thin (one-sided Jacobi)",
            max_iter: max_sweeps,
            residual: last_max_off,
        });
    }

    // Extract singular values (norms of columns of B) and sort descending.
    let mut order: Vec<(usize, f64)> = Vec::with_capacity(r_qr);
    for j in 0..r_qr {
        let col = &b_cm[j * n..(j + 1) * n];
        let sigma = norm_sq_4x(col).sqrt();
        order.push((j, sigma));
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let sigma_max = order.first().map(|x| x.1).unwrap_or(0.0);
    let rank_tol = (m.max(n) as f64) * f64::EPSILON * sigma_max;

    let mut singular_values = vec![0.0; n];
    let mut w_right_cm = vec![0.0; r_qr * r_qr];
    let mut v_cm = vec![0.0; n * n];
    let mut rank = 0_usize;
    let mut n_pos_sigma = 0_usize;

    for (out_idx, &(orig_idx, sigma)) in order.iter().enumerate() {
        singular_values[out_idx] = sigma;
        if sigma > rank_tol {
            rank += 1;
            let inv_s = 1.0 / sigma;
            let b_col = &b_cm[orig_idx * n..(orig_idx + 1) * n];
            let v_col = &mut v_cm[n_pos_sigma * n..(n_pos_sigma + 1) * n];
            for (perm_pos, &val) in b_col.iter().enumerate() {
                v_col[qr.perm[perm_pos]] = val * inv_s;
            }
            n_pos_sigma += 1;
        }
        w_right_cm[out_idx * r_qr..(out_idx + 1) * r_qr]
            .copy_from_slice(&v_jac_cm[orig_idx * r_qr..(orig_idx + 1) * r_qr]);
    }

    if n_pos_sigma < n {
        complete_orthonormal_basis_cm(&mut v_cm, n, n_pos_sigma, n);
    }

    // Compute U_r = Q_qr * W_right (m x r_qr).
    let w_right_mat = matrix_from_col_major(r_qr, r_qr, &w_right_cm)?;
    let u_r = qr.q.matmul(&w_right_mat)?;
    let mut u_cm = vec![0.0; n * m];
    transpose_tiled_into(u_r.as_slice(), m, r_qr, &mut u_cm[..r_qr * m]);
    if r_qr < n {
        complete_orthonormal_basis_cm(&mut u_cm, m, r_qr, n);
    }

    Ok(SvdDecomposition {
        u: matrix_from_col_major(m, n, &u_cm)?,
        singular_values,
        v: matrix_from_col_major(n, n, &v_cm)?,
        rank,
    })
}

/// Extends flat column-major orthonormal columns `cm[0..current_cols * dim]` in `R^dim`
/// up to `target_cols` orthonormal vectors in-place.
fn complete_orthonormal_basis_cm(
    cm: &mut [f64],
    dim: usize,
    mut current_cols: usize,
    target_cols: usize,
) {
    let mut cand_idx = 0_usize;
    while current_cols < target_cols && cand_idx < dim {
        let (existing_all, rest) = cm.split_at_mut(current_cols * dim);
        let e = &mut rest[..dim];
        e.fill(0.0);
        e[cand_idx] = 1.0;
        cand_idx += 1;

        for _pass in 0..2 {
            for j in 0..current_cols {
                let ex = &existing_all[j * dim..(j + 1) * dim];
                let d = dot_4x(ex, e);
                axpy_sub_4x(e, ex, d);
            }
        }
        let norm = norm_sq_4x(e).sqrt();
        if norm > 1e-6 {
            let inv = 1.0 / norm;
            for x in e.iter_mut() {
                *x *= inv;
            }
            current_cols += 1;
        } else {
            e.fill(0.0);
        }
    }
}

/// Solves minimum-norm least-squares problem `min_x ||A x - b||_2`.
///
/// Uses column-pivoted Householder QR with direct in-place reflector application to `b`
/// (never forming `Q`!) when `m >= n` and `A` has full column rank, falling back to the
/// thin SVD Moore-Penrose pseudoinverse for wide (`m < n`) or rank-deficient matrices.
pub fn pseudoinverse_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows() != b.len() {
        return Err(BartikError::DimensionMismatch {
            context: "pseudoinverse_solve",
            expected: a.rows(),
            actual: b.len(),
        });
    }
    if a.rows() == 0 || a.cols() == 0 {
        return Ok(vec![0.0; a.cols()]);
    }
    let m = a.rows();
    let n = a.cols();
    if m >= n {
        let mut cm = matrix_to_col_major(a);
        let raw = qr_pivoted_col_major(m, n, &mut cm, false, Some(b))?;
        if raw.rank == n {
            let rhs = raw.qt_rhs.ok_or(BartikError::SingularMatrix {
                context: "pseudoinverse_solve missing transformed rhs",
            })?;
            let mut y = vec![0.0; n];
            let r_raw = raw.r.as_slice();
            for i in (0..n).rev() {
                let row_tail = &r_raw[i * n + (i + 1)..(i + 1) * n];
                let y_tail = &y[i + 1..n];
                let sum = dot_kahan_unchecked(row_tail, y_tail);
                y[i] = (rhs[i] - sum) / r_raw[i * n + i];
            }
            let mut x = vec![0.0; n];
            for (pos, &orig_col) in raw.perm.iter().enumerate() {
                x[orig_col] = y[pos];
            }
            return Ok(x);
        }
    }
    let svd = svd_thin(a)?;
    let ut_b = svd.u.transpose_matvec(b)?;
    let mut scaled = vec![0.0; svd.singular_values.len()];
    for j in 0..svd.rank {
        scaled[j] = ut_b[j] / svd.singular_values[j];
    }
    svd.v.matvec(&scaled)
}

/// Reusable Cholesky factorization `A = L L^T` for solving multiple right-hand sides without
/// re-factorizing the symmetric positive definite matrix.
#[derive(Debug, Clone)]
pub(crate) struct CholeskyFactor {
    n: usize,
    l: Vec<f64>,
}

impl CholeskyFactor {
    /// Factors symmetric positive definite matrix `a` into lower-triangular `L`.
    pub(crate) fn factor(a: &Matrix) -> Result<Self> {
        if a.rows() != a.cols() {
            return Err(BartikError::DimensionMismatch {
                context: "cholesky_solve square matrix",
                expected: a.rows(),
                actual: a.cols(),
            });
        }
        let n = a.rows();
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            let i_off = i * n;
            for j in 0..=i {
                let sum = if j > 0 {
                    let (upper, lower) = l.split_at(i_off);
                    if i == j {
                        norm_sq_4x(&lower[..j])
                    } else {
                        dot_4x(&lower[..j], &upper[j * n..j * n + j])
                    }
                } else {
                    0.0
                };
                let diff = a.data[i_off + j] - sum;
                if i == j {
                    if !diff.is_finite() || diff <= 0.0 {
                        return Err(BartikError::SingularMatrix {
                            context: "cholesky_solve",
                        });
                    }
                    l[i_off + j] = diff.sqrt();
                } else {
                    l[i_off + j] = diff / l[j * n + j];
                }
            }
        }
        Ok(Self { n, l })
    }

    /// Solves `A x = b` using the precomputed Cholesky factor, reusing contiguous row slices.
    pub(crate) fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if self.n != b.len() {
            return Err(BartikError::DimensionMismatch {
                context: "cholesky_solve rhs",
                expected: self.n,
                actual: b.len(),
            });
        }
        let n = self.n;
        if n == 0 {
            return Ok(Vec::new());
        }

        // Forward substitution: L y = b (contiguous row dot products).
        let mut y = vec![0.0; n];
        for i in 0..n {
            let row = &self.l[i * n..i * n + i];
            let sum = dot_kahan_unchecked(row, &y[..i]);
            y[i] = (b[i] - sum) / self.l[i * n + i];
        }

        // Backward substitution: L^T x = y (column-oriented contiguous axpy on rows of L).
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let xi = y[i] / self.l[i * n + i];
            x[i] = xi;
            let row = &self.l[i * n..i * n + i];
            axpy_sub_4x(&mut y[..i], row, xi);
        }
        Ok(x)
    }
}

/// Solves symmetric positive definite system `A x = b` via Cholesky factorization (`L L^T`).
pub fn cholesky_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let factor = CholeskyFactor::factor(a)?;
    factor.solve(b)
}

/// Solves general square linear system `A x = b` via LU factorization with partial pivoting.
pub fn lu_solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows() != a.cols() {
        return Err(BartikError::DimensionMismatch {
            context: "lu_solve square matrix",
            expected: a.rows(),
            actual: a.cols(),
        });
    }
    if a.rows() != b.len() {
        return Err(BartikError::DimensionMismatch {
            context: "lu_solve rhs",
            expected: a.rows(),
            actual: b.len(),
        });
    }
    let n = a.rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut lu = a.data.clone();
    let mut rhs = b.to_vec();
    let mut max_entry = 0.0_f64;
    for &v in &lu {
        max_entry = max_entry.max(v.abs());
    }
    let pivot_tol = (n as f64) * f64::EPSILON * max_entry;

    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = i;
            }
        }
        if !piv_val.is_finite() || piv_val <= pivot_tol {
            return Err(BartikError::SingularMatrix {
                context: "lu_solve",
            });
        }
        if piv_row != k {
            for j in k..n {
                lu.swap(k * n + j, piv_row * n + j);
            }
            rhs.swap(k, piv_row);
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let mult = lu[i * n + k] / diag;
            lu[i * n + k] = mult;
            for j in (k + 1)..n {
                lu[i * n + j] -= mult * lu[k * n + j];
            }
            rhs[i] -= mult * rhs[k];
        }
    }

    // Back substitution.
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in (i + 1)..n {
            let prod = lu[i * n + j] * x[j];
            let t = sum + prod;
            if sum.abs() >= prod.abs() {
                comp += (sum - t) + prod;
            } else {
                comp += (prod - t) + sum;
            }
            sum = t;
        }
        let diag = lu[i * n + i];
        if diag.abs() <= pivot_tol {
            return Err(BartikError::SingularMatrix {
                context: "lu_solve back-substitution",
            });
        }
        x[i] = (rhs[i] - (sum + comp)) / diag;
    }
    Ok(x)
}

/// Closed-form smallest generalized eigenvalue `kappa_min` solving `det((A + B) - kappa A) = 0`
/// for `2 x 2` symmetric positive definite `A` and positive semidefinite `B` (used in exact LIML).
///
/// Computes `kappa_min = 1 + lambda_min(L^{-1} B L^{-T})` where `A = L L^T` is the exact
/// 2x2 Cholesky factor, using Citardauq's cancellation-free quadratic formula.
pub fn generalized_min_eigen_2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> Result<f64> {
    let a00 = a[0][0];
    let a01 = 0.5 * (a[0][1] + a[1][0]);
    let a11 = a[1][1];
    if !a00.is_finite() || !a01.is_finite() || !a11.is_finite() || a00 <= 0.0 {
        return Err(BartikError::SingularMatrix {
            context: "generalized_min_eigen_2x2 (A not SPD)",
        });
    }
    let l00 = a00.sqrt();
    let l10 = a01 / l00;
    let d11 = a11 - l10 * l10;
    if !d11.is_finite() || d11 <= 0.0 {
        return Err(BartikError::SingularMatrix {
            context: "generalized_min_eigen_2x2 (A not SPD)",
        });
    }
    let l11 = d11.sqrt();

    // L^{-1} = [[1/l00, 0], [-l10/(l00*l11), 1/l11]].
    let inv00 = 1.0 / l00;
    let inv10 = -l10 / (l00 * l11);
    let inv11 = 1.0 / l11;

    let b00 = b[0][0];
    let b01 = 0.5 * (b[0][1] + b[1][0]);
    let b11 = b[1][1];

    // H = L^{-1} B L^{-T}, symmetric 2x2 PSD.
    // First T = L^{-1} B:
    let t00 = inv00 * b00;
    let t01 = inv00 * b01;
    let t10 = inv10 * b00 + inv11 * b01;
    let t11 = inv10 * b01 + inv11 * b11;

    let h00 = t00 * inv00;
    let h01 = t00 * inv10 + t01 * inv11;
    let h11 = t10 * inv10 + t11 * inv11;

    let trace = h00 + h11;
    let det = (h00 * h11 - h01 * h01).max(0.0);
    let diff = h00 - h11;
    let disc = diff.hypot(2.0 * h01);
    let denom = trace + disc;

    let lambda_min = if denom > 0.0 {
        (2.0 * det / denom).max(0.0)
    } else {
        0.0
    };
    Ok(1.0 + lambda_min)
}

/// Solves the quadratic inequality `a * x^2 - 2 * b * x + c <= 0` using the supplied
/// cancellation-free discriminant `delta = b^2 - a * c`, returning the exact [`ConfidenceSet`].
///
/// Strictly scale-invariant in `(a, b, c) -> (lambda * a, lambda * b, lambda * c)` for any
/// `lambda > 0` and uses Citardauq's formula to avoid root cancellation when `|a * c| << b^2`.
pub fn solve_quadratic_inequality(a: f64, b: f64, c: f64, delta: f64) -> ConfidenceSet {
    let scale = a.abs().max(b.abs()).max(c.abs());
    if scale == 0.0 {
        return ConfidenceSet::WholeLine;
    }
    let eps_a = 1e-14 * scale;

    if a > eps_a {
        // Convex parabola: bounded interval whenever delta >= 0.
        if delta < 0.0 {
            // Numerically guard tiny negative rounding on exact boundary (scale-invariant).
            let disc_scale = b * b + a.abs() * c.abs();
            if delta >= -1e-12 * disc_scale {
                let x = b / a;
                return ConfidenceSet::Bounded { lower: x, upper: x };
            }
            return ConfidenceSet::Empty;
        }
        let sqrt_d = delta.sqrt();
        let (r1, r2) = if b != 0.0 {
            let q = b + b.signum() * sqrt_d;
            (q / a, c / q)
        } else {
            (-sqrt_d / a, sqrt_d / a)
        };
        ConfidenceSet::Bounded {
            lower: r1.min(r2),
            upper: r1.max(r2),
        }
    } else if a < -eps_a {
        // Concave parabola: weak first stage.
        let disc_scale = b * b + a.abs() * c.abs();
        if delta > f64::EPSILON * disc_scale {
            let sqrt_d = delta.sqrt();
            let (r1, r2) = if b != 0.0 {
                let q = b + b.signum() * sqrt_d;
                (q / a, c / q)
            } else {
                (sqrt_d / a, -sqrt_d / a)
            };
            ConfidenceSet::TwoRays {
                left_upper: r1.min(r2),
                right_lower: r1.max(r2),
            }
        } else {
            ConfidenceSet::WholeLine
        }
    } else {
        // Degenerate linear boundary: -2 * b * x + c <= 0  <=>  2 * b * x >= c.
        let eps_b = 1e-14 * scale;
        if b > eps_b {
            ConfidenceSet::HalfLineLower {
                lower: c / (2.0 * b),
            }
        } else if b < -eps_b {
            ConfidenceSet::HalfLineUpper {
                upper: c / (2.0 * b),
            }
        } else if c <= 0.0 {
            ConfidenceSet::WholeLine
        } else {
            ConfidenceSet::Empty
        }
    }
}

/// Complementary error function `erfc(x)` using W. J. Cody's (1969) rational Chebyshev
/// approximation (relative error `< 1e-15` across all finite `x`).
#[allow(clippy::excessive_precision)]
pub(crate) fn erfc_cody(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }

    const THRESH: f64 = 0.46875;
    const SQRPI: f64 = 5.6418958354775628695e-1; // 1 / sqrt(pi)

    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    const P: [f64; 6] = [
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982242e00,
        1.87295284992346047e00,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];

    let y = x.abs();
    let result = if y <= THRESH {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_val;
    } else if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let ratio = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else if y > 26.6 {
        0.0
    } else {
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let ratio = ysq * (xnum + P[4]) / (xden + Q[4]);
        let corr = (SQRPI - ratio) / y;
        let ysq_trunc = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq_trunc) * (y + ysq_trunc);
        (-ysq_trunc * ysq_trunc).exp() * (-del).exp() * corr
    };

    if x < 0.0 {
        2.0 - result
    } else {
        result
    }
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline]
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc_cody(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Standard normal two-sided p-value `2 * (1 - Phi(|z|)) = erfc(|z| / sqrt(2))`.
#[inline]
pub(crate) fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return if z.is_infinite() { 0.0 } else { f64::NAN };
    }
    erfc_cody(z.abs() * std::f64::consts::FRAC_1_SQRT_2).clamp(0.0, 1.0)
}

/// Standard normal quantile function `Phi^{-1}(p)` for `p in (0, 1)`.
///
/// Uses Peter Acklam's rational approximation refined by one Halley iteration against
/// `normal_cdf` to achieve full IEEE-754 `f64` precision (`< 1e-15`).
#[allow(clippy::excessive_precision)]
pub fn normal_quantile(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(BartikError::InvalidParameter {
            name: "p",
            reason: format!("probability must lie strictly in (0, 1), got {p}"),
        });
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full f64 accuracy.
    let err = 0.5 * erfc_cody(-x * std::f64::consts::FRAC_1_SQRT_2) - p;
    let pdf = (0.5 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2)
        * (-0.5 * x * x).exp();
    if pdf > 0.0 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }

    Ok(x)
}

/// Natural log of the Gamma function `ln Gamma(z)` via Lanczos approximation (`g = 7`, 9 terms).
#[allow(clippy::excessive_precision)]
pub(crate) fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().abs().ln()
            - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`.
fn gamma_q(a: f64, x: f64) -> Result<f64> {
    if x <= 0.0 {
        return Ok(1.0);
    }
    if x.is_infinite() {
        return Ok(0.0);
    }
    let lga = ln_gamma(a);
    let max_iter = 1000.max((30.0 * a.sqrt()) as usize);
    let eps = 3.0 * f64::EPSILON;

    if x < a + 1.0 {
        // Compute P(a, x) by series expansion, then Q = 1 - P.
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..max_iter {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * eps {
                let p = sum * (-x + a * x.ln() - lga).exp();
                return Ok((1.0 - p).clamp(0.0, 1.0));
            }
        }
        Err(BartikError::ConvergenceFailed {
            context: "gamma_q (series)",
            max_iter,
            residual: term.abs(),
        })
    } else {
        // Compute Q(a, x) directly via modified Lentz continued fraction.
        let fpmin = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / fpmin;
        let mut d = 1.0 / b;
        let mut h = d;
        let mut delta = 0.0;
        for i in 1..=max_iter {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < fpmin {
                d = fpmin;
            }
            c = b + an / c;
            if c.abs() < fpmin {
                c = fpmin;
            }
            d = 1.0 / d;
            delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= eps {
                let q = (-x + a * x.ln() - lga).exp() * h;
                return Ok(q.clamp(0.0, 1.0));
            }
        }
        Err(BartikError::ConvergenceFailed {
            context: "gamma_q (continued fraction)",
            max_iter,
            residual: (delta - 1.0).abs(),
        })
    }
}

/// Regularized incomplete beta function `I_x(a, b)` via Lentz continued fraction.
fn betainc(a: f64, b: f64, x: f64) -> Result<f64> {
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        let cf = betacf(a, b, x)?;
        Ok((bt * cf / a).clamp(0.0, 1.0))
    } else {
        let cf = betacf(b, a, 1.0 - x)?;
        Ok((1.0 - bt * cf / b).clamp(0.0, 1.0))
    }
}

fn betacf(a: f64, b: f64, x: f64) -> Result<f64> {
    let max_iter = 1000;
    let eps = 3.0 * f64::EPSILON;
    let fpmin = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < fpmin {
        d = fpmin;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut del = 0.0;

    for m in 1..=max_iter {
        let fm = m as f64;
        let m2 = 2.0 * fm;

        // Even step.
        let aa = fm * (b - fm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = 1.0 + aa / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        del = d * c;
        h *= del;

        if (del - 1.0).abs() <= eps {
            return Ok(h);
        }
    }

    Err(BartikError::ConvergenceFailed {
        context: "betacf",
        max_iter,
        residual: (del - 1.0).abs(),
    })
}

/// Upper-tail probability `P(X >= x)` for a chi-squared random variable with `df > 0` degrees of freedom.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(BartikError::InvalidParameter {
            name: "df",
            reason: format!("degrees of freedom must be positive, got {df}"),
        });
    }
    if x.is_nan() {
        return Err(BartikError::InvalidParameter {
            name: "x",
            reason: "chi-squared statistic is NaN".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    gamma_q(0.5 * df, 0.5 * x)
}

/// Upper-tail probability `P(F >= x)` for an `F(d1, d2)` random variable.
pub fn f_sf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    if !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
        return Err(BartikError::InvalidParameter {
            name: "d1, d2",
            reason: format!("F degrees of freedom must be positive, got ({d1}, {d2})"),
        });
    }
    if x.is_nan() {
        return Err(BartikError::InvalidParameter {
            name: "x",
            reason: "F statistic is NaN".to_string(),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    if x.is_infinite() {
        return Ok(0.0);
    }
    let z = d2 / (d2 + d1 * x);
    betainc(0.5 * d2, 0.5 * d1, z)
}

/// Two-sided `p`-value `P(|T| >= |t|)` for Student's `t` distribution with `df > 0` degrees of freedom.
pub fn t_two_sided_p(t_stat: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(BartikError::InvalidParameter {
            name: "df",
            reason: format!("t degrees of freedom must be positive, got {df}"),
        });
    }
    if t_stat.is_nan() {
        return Err(BartikError::InvalidParameter {
            name: "t_stat",
            reason: "t statistic is NaN".to_string(),
        });
    }
    if t_stat.is_infinite() {
        return Ok(0.0);
    }
    let t2 = t_stat * t_stat;
    let z = df / (df + t2);
    betainc(0.5 * df, 0.5, z)
}
