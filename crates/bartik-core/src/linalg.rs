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

/// Panel block width for blocked Householder QR (`dgeqrf`/`dlaqps`) and compact WY `build_q`.
const QR_BLOCK_SIZE: usize = 24;

/// Cache block width for right-looking blocked Cholesky factorization.
const CHOL_BLOCK_SIZE: usize = 24;

/// Row-axis cache tile size for column-major `W^T W` symmetric rank-`k` updates.
const SYRK_L_TILE: usize = 256;

/// Reusable scratch buffers for blocked Householder QR and compact WY updates.
struct QrWorkspace {
    f_buf: Vec<f64>,
    vv: Vec<f64>,
    v_pack: Vec<f64>,
    t_mat: Vec<f64>,
    z_buf: Vec<f64>,
    u_buf: Vec<f64>,
    w_buf: Vec<f64>,
}

impl QrWorkspace {
    fn new(m: usize, n: usize, nb: usize) -> Self {
        Self {
            f_buf: vec![0.0; nb * n],
            vv: vec![0.0; nb],
            v_pack: vec![0.0; nb * m],
            t_mat: vec![0.0; nb * nb],
            z_buf: vec![0.0; nb],
            u_buf: vec![0.0; nb * 4],
            w_buf: vec![0.0; nb * 4],
        }
    }
}

/// 4-column batched dot product against a shared vector `v`:
/// writes `scale * (cm[j]^T v)` for `j in col_start..col_end` into `out`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn gemv_t_4cols(
    cm: &[f64],
    m: usize,
    row_start: usize,
    col_start: usize,
    col_end: usize,
    v: &[f64],
    out: &mut [f64],
    scale: f64,
) {
    let len = m - row_start;
    let mut j = col_start;
    while j + 4 <= col_end {
        let c0 = &cm[j * m + row_start..(j + 1) * m];
        let c1 = &cm[(j + 1) * m + row_start..(j + 2) * m];
        let c2 = &cm[(j + 2) * m + row_start..(j + 3) * m];
        let c3 = &cm[(j + 3) * m + row_start..(j + 4) * m];
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        let (mut t0, mut t1, mut t2, mut t3) = (0.0, 0.0, 0.0, 0.0);
        let mut i = 0;
        while i + 2 <= len {
            let v0 = v[i];
            let v1 = v[i + 1];
            s0 += c0[i] * v0;
            t0 += c0[i + 1] * v1;
            s1 += c1[i] * v0;
            t1 += c1[i + 1] * v1;
            s2 += c2[i] * v0;
            t2 += c2[i + 1] * v1;
            s3 += c3[i] * v0;
            t3 += c3[i + 1] * v1;
            i += 2;
        }
        if i < len {
            let v0 = v[i];
            s0 += c0[i] * v0;
            s1 += c1[i] * v0;
            s2 += c2[i] * v0;
            s3 += c3[i] * v0;
        }
        out[j - col_start] = scale * (s0 + t0);
        out[j + 1 - col_start] = scale * (s1 + t1);
        out[j + 2 - col_start] = scale * (s2 + t2);
        out[j + 3 - col_start] = scale * (s3 + t3);
        j += 4;
    }
    while j < col_end {
        out[j - col_start] = scale * dot_4x(&cm[j * m + row_start..(j + 1) * m], v);
        j += 1;
    }
}

/// Applies WY rank-`jb` update `A[k..m, ..] -= V[0..jb] * F[0..jb, ..]` to a column-major block.
#[allow(clippy::too_many_arguments)]
fn apply_wy_update(
    a_blk: &mut [f64],
    m: usize,
    k: usize,
    n_cols: usize,
    h_vecs: &[f64],
    h_off: &[usize],
    jb: usize,
    f_buf: &[f64],
    f_stride: usize,
    f_col_base: usize,
) {
    let mut j = 0;
    while j + 4 <= n_cols {
        let (a01, a23) = a_blk[j * m..(j + 4) * m].split_at_mut(2 * m);
        let (a0, a1) = a01.split_at_mut(m);
        let (a2, a3) = a23.split_at_mut(m);
        let fj = f_col_base + j;
        let mut t = 0;
        while t + 4 <= jb {
            let v0 = &h_vecs[h_off[k + t]..h_off[k + t] + (m - k - t)];
            let v1 = &h_vecs[h_off[k + t + 1]..h_off[k + t + 1] + (m - k - t - 1)];
            let v2 = &h_vecs[h_off[k + t + 2]..h_off[k + t + 2] + (m - k - t - 2)];
            let v3 = &h_vecs[h_off[k + t + 3]..h_off[k + t + 3] + (m - k - t - 3)];
            let r_base = k + t + 3;
            let (f00, f01, f02, f03) = (
                f_buf[t * f_stride + fj],
                f_buf[t * f_stride + fj + 1],
                f_buf[t * f_stride + fj + 2],
                f_buf[t * f_stride + fj + 3],
            );
            let (f10, f11, f12, f13) = (
                f_buf[(t + 1) * f_stride + fj],
                f_buf[(t + 1) * f_stride + fj + 1],
                f_buf[(t + 1) * f_stride + fj + 2],
                f_buf[(t + 1) * f_stride + fj + 3],
            );
            let (f20, f21, f22, f23) = (
                f_buf[(t + 2) * f_stride + fj],
                f_buf[(t + 2) * f_stride + fj + 1],
                f_buf[(t + 2) * f_stride + fj + 2],
                f_buf[(t + 2) * f_stride + fj + 3],
            );
            let (f30, f31, f32, f33) = (
                f_buf[(t + 3) * f_stride + fj],
                f_buf[(t + 3) * f_stride + fj + 1],
                f_buf[(t + 3) * f_stride + fj + 2],
                f_buf[(t + 3) * f_stride + fj + 3],
            );
            for rr in (k + t)..r_base {
                let d0 = v0[rr - (k + t)];
                a0[rr] -= d0 * f00;
                a1[rr] -= d0 * f01;
                a2[rr] -= d0 * f02;
                a3[rr] -= d0 * f03;
                if rr > k + t {
                    let d1 = v1[rr - (k + t + 1)];
                    a0[rr] -= d1 * f10;
                    a1[rr] -= d1 * f11;
                    a2[rr] -= d1 * f12;
                    a3[rr] -= d1 * f13;
                }
                if rr >= k + t + 2 {
                    let d2 = v2[rr - (k + t + 2)];
                    a0[rr] -= d2 * f20;
                    a1[rr] -= d2 * f21;
                    a2[rr] -= d2 * f22;
                    a3[rr] -= d2 * f23;
                }
            }
            let body = m - r_base;
            let sv0 = &v0[3..3 + body];
            let sv1 = &v1[2..2 + body];
            let sv2 = &v2[1..1 + body];
            let sv3 = &v3[..body];
            let da0 = &mut a0[r_base..m];
            let da1 = &mut a1[r_base..m];
            let da2 = &mut a2[r_base..m];
            let da3 = &mut a3[r_base..m];
            for i in 0..body {
                let x0 = sv0[i];
                let x1 = sv1[i];
                let x2 = sv2[i];
                let x3 = sv3[i];
                da0[i] -= x0 * f00 + x1 * f10 + x2 * f20 + x3 * f30;
                da1[i] -= x0 * f01 + x1 * f11 + x2 * f21 + x3 * f31;
                da2[i] -= x0 * f02 + x1 * f12 + x2 * f22 + x3 * f32;
                da3[i] -= x0 * f03 + x1 * f13 + x2 * f23 + x3 * f33;
            }
            t += 4;
        }
        while t < jb {
            let v = &h_vecs[h_off[k + t]..h_off[k + t] + (m - k - t)];
            let ft = &f_buf[t * f_stride + fj..t * f_stride + fj + 4];
            axpy_sub_4x(&mut a0[k + t..m], v, ft[0]);
            axpy_sub_4x(&mut a1[k + t..m], v, ft[1]);
            axpy_sub_4x(&mut a2[k + t..m], v, ft[2]);
            axpy_sub_4x(&mut a3[k + t..m], v, ft[3]);
            t += 1;
        }
        j += 4;
    }
    while j < n_cols {
        let a = &mut a_blk[j * m..(j + 1) * m];
        let fj = f_col_base + j;
        for t in 0..jb {
            let v = &h_vecs[h_off[k + t]..h_off[k + t] + (m - k - t)];
            axpy_sub_4x(&mut a[k + t..m], v, f_buf[t * f_stride + fj]);
        }
        j += 1;
    }
}

/// 4x4 register-blocked inner-product update `acc += V_4^T * A_4` over equal-length slices,
/// using `chunks_exact(2)` so LLVM eliminates bounds checks and emits packed SSE2/AVX2/NEON ops.
#[allow(clippy::too_many_arguments)]
#[inline]
fn accumulate_4x4_vt_a(
    sv0: &[f64],
    sv1: &[f64],
    sv2: &[f64],
    sv3: &[f64],
    sc0: &[f64],
    sc1: &[f64],
    sc2: &[f64],
    sc3: &[f64],
    acc: &mut [[f64; 4]; 4],
) {
    let mut i0 = sv0.chunks_exact(2);
    let mut i1 = sv1.chunks_exact(2);
    let mut i2 = sv2.chunks_exact(2);
    let mut i3 = sv3.chunks_exact(2);
    let mut j0 = sc0.chunks_exact(2);
    let mut j1 = sc1.chunks_exact(2);
    let mut j2 = sc2.chunks_exact(2);
    let mut j3 = sc3.chunks_exact(2);
    let mut b = [[0.0_f64; 4]; 4];
    for (((((((x0, x1), x2), x3), q0), q1), q2), q3) in i0
        .by_ref()
        .zip(i1.by_ref())
        .zip(i2.by_ref())
        .zip(i3.by_ref())
        .zip(j0.by_ref())
        .zip(j1.by_ref())
        .zip(j2.by_ref())
        .zip(j3.by_ref())
    {
        let (ax0, ax1, ax2, ax3) = (x0[0], x1[0], x2[0], x3[0]);
        let (aq0, aq1, aq2, aq3) = (q0[0], q1[0], q2[0], q3[0]);
        acc[0][0] += ax0 * aq0;
        acc[0][1] += ax0 * aq1;
        acc[0][2] += ax0 * aq2;
        acc[0][3] += ax0 * aq3;
        acc[1][0] += ax1 * aq0;
        acc[1][1] += ax1 * aq1;
        acc[1][2] += ax1 * aq2;
        acc[1][3] += ax1 * aq3;
        acc[2][0] += ax2 * aq0;
        acc[2][1] += ax2 * aq1;
        acc[2][2] += ax2 * aq2;
        acc[2][3] += ax2 * aq3;
        acc[3][0] += ax3 * aq0;
        acc[3][1] += ax3 * aq1;
        acc[3][2] += ax3 * aq2;
        acc[3][3] += ax3 * aq3;

        let (bx0, bx1, bx2, bx3) = (x0[1], x1[1], x2[1], x3[1]);
        let (bq0, bq1, bq2, bq3) = (q0[1], q1[1], q2[1], q3[1]);
        b[0][0] += bx0 * bq0;
        b[0][1] += bx0 * bq1;
        b[0][2] += bx0 * bq2;
        b[0][3] += bx0 * bq3;
        b[1][0] += bx1 * bq0;
        b[1][1] += bx1 * bq1;
        b[1][2] += bx1 * bq2;
        b[1][3] += bx1 * bq3;
        b[2][0] += bx2 * bq0;
        b[2][1] += bx2 * bq1;
        b[2][2] += bx2 * bq2;
        b[2][3] += bx2 * bq3;
        b[3][0] += bx3 * bq0;
        b[3][1] += bx3 * bq1;
        b[3][2] += bx3 * bq2;
        b[3][3] += bx3 * bq3;
    }
    for r in 0..4 {
        for c in 0..4 {
            acc[r][c] += b[r][c];
        }
    }
    if let (
        Some(&x0),
        Some(&x1),
        Some(&x2),
        Some(&x3),
        Some(&q0),
        Some(&q1),
        Some(&q2),
        Some(&q3),
    ) = (
        i0.remainder().first(),
        i1.remainder().first(),
        i2.remainder().first(),
        i3.remainder().first(),
        j0.remainder().first(),
        j1.remainder().first(),
        j2.remainder().first(),
        j3.remainder().first(),
    ) {
        acc[0][0] += x0 * q0;
        acc[0][1] += x0 * q1;
        acc[0][2] += x0 * q2;
        acc[0][3] += x0 * q3;
        acc[1][0] += x1 * q0;
        acc[1][1] += x1 * q1;
        acc[1][2] += x1 * q2;
        acc[1][3] += x1 * q3;
        acc[2][0] += x2 * q0;
        acc[2][1] += x2 * q1;
        acc[2][2] += x2 * q2;
        acc[2][3] += x2 * q3;
        acc[3][0] += x3 * q0;
        acc[3][1] += x3 * q1;
        acc[3][2] += x3 * q2;
        acc[3][3] += x3 * q3;
    }
}

/// 4x4 register-blocked rank-4 update `A_4 -= V_4 * W_4` over equal-length slices with zero
/// inner-loop bounds checks via `zip` + `chunks_exact(2)` and per-column paired accumulation.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn apply_4x4_vw_sub(
    da0: &mut [f64],
    da1: &mut [f64],
    da2: &mut [f64],
    da3: &mut [f64],
    sv0: &[f64],
    sv1: &[f64],
    sv2: &[f64],
    sv3: &[f64],
    w0: [f64; 4],
    w1: [f64; 4],
    w2: [f64; 4],
    w3: [f64; 4],
) {
    let n = da0.len();
    assert_eq!(da1.len(), n);
    assert_eq!(da2.len(), n);
    assert_eq!(da3.len(), n);
    assert_eq!(sv0.len(), n);
    assert_eq!(sv1.len(), n);
    assert_eq!(sv2.len(), n);
    assert_eq!(sv3.len(), n);
    let mut d0 = da0.chunks_exact_mut(2);
    let mut d1 = da1.chunks_exact_mut(2);
    let mut d2 = da2.chunks_exact_mut(2);
    let mut d3 = da3.chunks_exact_mut(2);
    let mut i0 = sv0.chunks_exact(2);
    let mut i1 = sv1.chunks_exact(2);
    let mut i2 = sv2.chunks_exact(2);
    let mut i3 = sv3.chunks_exact(2);
    for (((((((a0, a1), a2), a3), x0), x1), x2), x3) in d0
        .by_ref()
        .zip(d1.by_ref())
        .zip(d2.by_ref())
        .zip(d3.by_ref())
        .zip(i0.by_ref())
        .zip(i1.by_ref())
        .zip(i2.by_ref())
        .zip(i3.by_ref())
    {
        let p00 = x0[0] * w0[0] + x1[0] * w1[0];
        let p01 = x0[1] * w0[0] + x1[1] * w1[0];
        let q00 = x2[0] * w2[0] + x3[0] * w3[0];
        let q01 = x2[1] * w2[0] + x3[1] * w3[0];
        a0[0] -= p00 + q00;
        a0[1] -= p01 + q01;

        let p10 = x0[0] * w0[1] + x1[0] * w1[1];
        let p11 = x0[1] * w0[1] + x1[1] * w1[1];
        let q10 = x2[0] * w2[1] + x3[0] * w3[1];
        let q11 = x2[1] * w2[1] + x3[1] * w3[1];
        a1[0] -= p10 + q10;
        a1[1] -= p11 + q11;

        let p20 = x0[0] * w0[2] + x1[0] * w1[2];
        let p21 = x0[1] * w0[2] + x1[1] * w1[2];
        let q20 = x2[0] * w2[2] + x3[0] * w3[2];
        let q21 = x2[1] * w2[2] + x3[1] * w3[2];
        a2[0] -= p20 + q20;
        a2[1] -= p21 + q21;

        let p30 = x0[0] * w0[3] + x1[0] * w1[3];
        let p31 = x0[1] * w0[3] + x1[1] * w1[3];
        let q30 = x2[0] * w2[3] + x3[0] * w3[3];
        let q31 = x2[1] * w2[3] + x3[1] * w3[3];
        a3[0] -= p30 + q30;
        a3[1] -= p31 + q31;
    }
    if let (Some(a0), Some(a1), Some(a2), Some(a3), Some(&x0), Some(&x1), Some(&x2), Some(&x3)) = (
        d0.into_remainder().first_mut(),
        d1.into_remainder().first_mut(),
        d2.into_remainder().first_mut(),
        d3.into_remainder().first_mut(),
        i0.remainder().first(),
        i1.remainder().first(),
        i2.remainder().first(),
        i3.remainder().first(),
    ) {
        *a0 -= (x0 * w0[0] + x1 * w1[0]) + (x2 * w2[0] + x3 * w3[0]);
        *a1 -= x0 * w0[1] + x1 * w1[1] + x2 * w2[1] + x3 * w3[1];
        *a2 -= x0 * w0[2] + x1 * w1[2] + x2 * w2[2] + x3 * w3[2];
        *a3 -= x0 * w0[3] + x1 * w1[3] + x2 * w2[3] + x3 * w3[3];
    }
}

/// Applies compact WY block reflector `I - V T^T V^T` (if `USE_T_TRANSPOSE`) or
/// `I - V T V^T` (otherwise) from the left to column-major `a_blk` (`m x nc`), rows `b_start..m`,
/// reusing caller-supplied `u` and `w` (each length `>= jb * 4`).
#[allow(clippy::too_many_arguments)]
fn apply_compact_wy_left<const USE_T_TRANSPOSE: bool>(
    v_pack: &[f64],
    m_rem: usize,
    jb: usize,
    tm: &[f64],
    a_blk: &mut [f64],
    m: usize,
    b_start: usize,
    u: &mut [f64],
    w: &mut [f64],
) {
    assert_eq!(v_pack.len(), jb * m_rem);
    assert_eq!(tm.len(), jb * jb);
    assert!(u.len() >= jb * 4 && w.len() >= jb * 4);
    let u = &mut u[..jb * 4];
    let w = &mut w[..jb * 4];
    let nc = a_blk.len() / m;
    let mut j = 0;
    while j + 4 <= nc {
        // 1. U = V^T * A_4 (4x4 register-blocked, reads each A column once per 4 reflectors).
        {
            let c0 = &a_blk[j * m + b_start..(j + 1) * m];
            let c1 = &a_blk[(j + 1) * m + b_start..(j + 2) * m];
            let c2 = &a_blk[(j + 2) * m + b_start..(j + 3) * m];
            let c3 = &a_blk[(j + 3) * m + b_start..(j + 4) * m];
            let mut t = 0;
            while t + 4 <= jb {
                let t3 = t + 3;
                let v0 = &v_pack[t * m_rem..(t + 1) * m_rem];
                let v1 = &v_pack[(t + 1) * m_rem..(t + 2) * m_rem];
                let v2 = &v_pack[(t + 2) * m_rem..(t + 3) * m_rem];
                let v3 = &v_pack[(t + 3) * m_rem..(t + 4) * m_rem];
                let mut acc = [[0.0_f64; 4]; 4];
                for rr in t..t3 {
                    let q0 = c0[rr];
                    let q1 = c1[rr];
                    let q2 = c2[rr];
                    let q3 = c3[rr];
                    let x0 = v0[rr];
                    acc[0][0] += x0 * q0;
                    acc[0][1] += x0 * q1;
                    acc[0][2] += x0 * q2;
                    acc[0][3] += x0 * q3;
                    if rr > t {
                        let x1 = v1[rr];
                        acc[1][0] += x1 * q0;
                        acc[1][1] += x1 * q1;
                        acc[1][2] += x1 * q2;
                        acc[1][3] += x1 * q3;
                    }
                    if rr >= t + 2 {
                        let x2 = v2[rr];
                        acc[2][0] += x2 * q0;
                        acc[2][1] += x2 * q1;
                        acc[2][2] += x2 * q2;
                        acc[2][3] += x2 * q3;
                    }
                }
                accumulate_4x4_vt_a(
                    &v0[t3..m_rem],
                    &v1[t3..m_rem],
                    &v2[t3..m_rem],
                    &v3[t3..m_rem],
                    &c0[t3..m_rem],
                    &c1[t3..m_rem],
                    &c2[t3..m_rem],
                    &c3[t3..m_rem],
                    &mut acc,
                );
                for (r, row) in acc.iter().enumerate() {
                    let u_row = &mut u[(t + r) * 4..(t + r) * 4 + 4];
                    u_row.copy_from_slice(row);
                }
                t += 4;
            }
            while t < jb {
                let vt = &v_pack[t * m_rem + t..(t + 1) * m_rem];
                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                for ((((&vi, &q0), &q1), &q2), &q3) in vt
                    .iter()
                    .zip(&c0[t..m_rem])
                    .zip(&c1[t..m_rem])
                    .zip(&c2[t..m_rem])
                    .zip(&c3[t..m_rem])
                {
                    s0 += vi * q0;
                    s1 += vi * q1;
                    s2 += vi * q2;
                    s3 += vi * q3;
                }
                u[t * 4..t * 4 + 4].copy_from_slice(&[s0, s1, s2, s3]);
                t += 1;
            }
        }
        // 2. W = T^T * U (or T * U).
        if USE_T_TRANSPOSE {
            for i in 0..jb {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                for p in 0..=i {
                    let tpi = tm[p * jb + i];
                    let up = &u[p * 4..p * 4 + 4];
                    s0 += tpi * up[0];
                    s1 += tpi * up[1];
                    s2 += tpi * up[2];
                    s3 += tpi * up[3];
                }
                w[i * 4..i * 4 + 4].copy_from_slice(&[s0, s1, s2, s3]);
            }
        } else {
            for i in 0..jb {
                let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                for p in i..jb {
                    let tip = tm[i * jb + p];
                    let up = &u[p * 4..p * 4 + 4];
                    s0 += tip * up[0];
                    s1 += tip * up[1];
                    s2 += tip * up[2];
                    s3 += tip * up[3];
                }
                w[i * 4..i * 4 + 4].copy_from_slice(&[s0, s1, s2, s3]);
            }
        }
        // 3. A_4 -= V * W (4x4 register-blocked, zero inner-loop bounds checks).
        let (a01, a23) = a_blk[j * m..(j + 4) * m].split_at_mut(2 * m);
        let (a0, a1) = a01.split_at_mut(m);
        let (a2, a3) = a23.split_at_mut(m);
        let mut t = 0;
        while t + 4 <= jb {
            let t3 = t + 3;
            let v0 = &v_pack[t * m_rem..(t + 1) * m_rem];
            let v1 = &v_pack[(t + 1) * m_rem..(t + 2) * m_rem];
            let v2 = &v_pack[(t + 2) * m_rem..(t + 3) * m_rem];
            let v3 = &v_pack[(t + 3) * m_rem..(t + 4) * m_rem];
            let wt = &w[t * 4..(t + 4) * 4];
            let w0 = [wt[0], wt[1], wt[2], wt[3]];
            let w1 = [wt[4], wt[5], wt[6], wt[7]];
            let w2 = [wt[8], wt[9], wt[10], wt[11]];
            let w3 = [wt[12], wt[13], wt[14], wt[15]];
            for rr in t..t3 {
                let d0 = v0[rr];
                a0[b_start + rr] -= d0 * w0[0];
                a1[b_start + rr] -= d0 * w0[1];
                a2[b_start + rr] -= d0 * w0[2];
                a3[b_start + rr] -= d0 * w0[3];
                if rr > t {
                    let d1 = v1[rr];
                    a0[b_start + rr] -= d1 * w1[0];
                    a1[b_start + rr] -= d1 * w1[1];
                    a2[b_start + rr] -= d1 * w1[2];
                    a3[b_start + rr] -= d1 * w1[3];
                }
                if rr >= t + 2 {
                    let d2 = v2[rr];
                    a0[b_start + rr] -= d2 * w2[0];
                    a1[b_start + rr] -= d2 * w2[1];
                    a2[b_start + rr] -= d2 * w2[2];
                    a3[b_start + rr] -= d2 * w2[3];
                }
            }
            apply_4x4_vw_sub(
                &mut a0[b_start + t3..m],
                &mut a1[b_start + t3..m],
                &mut a2[b_start + t3..m],
                &mut a3[b_start + t3..m],
                &v0[t3..m_rem],
                &v1[t3..m_rem],
                &v2[t3..m_rem],
                &v3[t3..m_rem],
                w0,
                w1,
                w2,
                w3,
            );
            t += 4;
        }
        while t < jb {
            let vt = &v_pack[t * m_rem + t..(t + 1) * m_rem];
            let wt = &w[t * 4..t * 4 + 4];
            axpy_sub_4x(&mut a0[b_start + t..m], vt, wt[0]);
            axpy_sub_4x(&mut a1[b_start + t..m], vt, wt[1]);
            axpy_sub_4x(&mut a2[b_start + t..m], vt, wt[2]);
            axpy_sub_4x(&mut a3[b_start + t..m], vt, wt[3]);
            t += 1;
        }
        j += 4;
    }
    while j < nc {
        let c = &mut a_blk[j * m + b_start..(j + 1) * m];
        for t in 0..jb {
            u[t] = dot_4x(&v_pack[t * m_rem + t..(t + 1) * m_rem], &c[t..m_rem]);
        }
        if USE_T_TRANSPOSE {
            for i in 0..jb {
                let mut s = 0.0;
                for p in 0..=i {
                    s += tm[p * jb + i] * u[p];
                }
                w[i] = s;
            }
        } else {
            for i in 0..jb {
                let mut s = 0.0;
                for p in i..jb {
                    s += tm[i * jb + p] * u[p];
                }
                w[i] = s;
            }
        }
        for t in 0..jb {
            axpy_sub_4x(
                &mut c[t..m_rem],
                &v_pack[t * m_rem + t..(t + 1) * m_rem],
                w[t],
            );
        }
        j += 1;
    }
}

/// Applies compact WY block reflector `I - V T^T V^T` to a single vector `rhs[b_start..m]`.
#[allow(clippy::too_many_arguments)]
fn apply_compact_wy_left_vec(
    v_pack: &[f64],
    m_rem: usize,
    jb: usize,
    tm: &[f64],
    rhs: &mut [f64],
    b_start: usize,
    u: &mut [f64],
    w: &mut [f64],
) {
    let tail = &mut rhs[b_start..];
    for t in 0..jb {
        u[t] = dot_4x(&v_pack[t * m_rem + t..(t + 1) * m_rem], &tail[t..m_rem]);
    }
    for i in 0..jb {
        let mut s = 0.0;
        for p in 0..=i {
            s += tm[p * jb + i] * u[p];
        }
        w[i] = s;
    }
    for t in 0..jb {
        axpy_sub_4x(
            &mut tail[t..m_rem],
            &v_pack[t * m_rem + t..(t + 1) * m_rem],
            w[t],
        );
    }
}

/// Builds thin orthonormal `Q` (`rank * m`, column-major) from packed Householder reflectors
/// via reverse compact-WY panel accumulation (`Q_panel = I - V T V^T`) in parallel across columns.
fn build_q_compact_wy(
    m: usize,
    rank: usize,
    h_vecs: &[f64],
    h_offsets: &[usize],
    h_betas: &[f64],
    nb: usize,
    ws: &mut QrWorkspace,
) -> Vec<f64> {
    let mut q_buf = vec![0.0; rank * m];
    if rank == 0 {
        return q_buf;
    }
    for j in 0..rank {
        q_buf[j * m + j] = 1.0;
    }

    let mut b_end = rank;
    while b_end > 0 {
        let b_start = b_end.saturating_sub(nb);
        let jb = b_end - b_start;
        let m_rem = m - b_start;
        let v_pack = &mut ws.v_pack[..jb * m_rem];
        let t_mat = &mut ws.t_mat[..jb * jb];
        v_pack.fill(0.0);
        t_mat.fill(0.0);

        for s in 0..jb {
            let step = b_start + s;
            let off = h_offsets[step];
            let src = &h_vecs[off..off + (m - step)];
            v_pack[s * m_rem + s..s * m_rem + m_rem].copy_from_slice(src);
            let bj = h_betas[step];
            t_mat[s * jb + s] = bj;
            if s > 0 && bj > 0.0 {
                let vs = &v_pack[s * m_rem + s..(s + 1) * m_rem];
                for i in 0..s {
                    ws.z_buf[i] = -bj * dot_4x(&v_pack[i * m_rem + s..(i + 1) * m_rem], vs);
                }
                for i in 0..s {
                    let mut sum = 0.0;
                    for p in i..s {
                        sum += t_mat[i * jb + p] * ws.z_buf[p];
                    }
                    t_mat[i * jb + s] = sum;
                }
            }
        }

        let n_cols = rank - b_start;
        let q_ops = n_cols.saturating_mul(m_rem).saturating_mul(jb);
        let n_threads = num_worker_threads_for_work(n_cols / 4, q_ops, 32_768);
        let cols_slice = &mut q_buf[b_start * m..];
        let vp_ref: &[f64] = v_pack;
        let tm_ref: &[f64] = t_mat;

        if n_threads > 1 && n_cols >= 16 {
            let chunk = (n_cols.div_ceil(n_threads) + 3) & !3;
            thread::scope(|sc| {
                for blk in cols_slice.chunks_mut(chunk * m) {
                    sc.spawn(move || {
                        let mut u_loc = vec![0.0; jb * 4];
                        let mut w_loc = vec![0.0; jb * 4];
                        apply_compact_wy_left::<false>(
                            vp_ref, m_rem, jb, tm_ref, blk, m, b_start, &mut u_loc, &mut w_loc,
                        );
                    });
                }
            });
        } else {
            apply_compact_wy_left::<false>(
                vp_ref,
                m_rem,
                jb,
                tm_ref,
                cols_slice,
                m,
                b_start,
                &mut ws.u_buf[..jb * 4],
                &mut ws.w_buf[..jb * 4],
            );
        }

        b_end = b_start;
    }
    q_buf
}

/// Computes symmetric matrix `C = W^T W` (`n x n`, row-major) directly from flat column-major
/// `w_cm` (`n * m`) using L1d-tiled `4x4` register-blocked microkernels parallelized across
/// equal-area upper-triangular row blocks.
pub(crate) fn syrk_upper_col_major(m: usize, n: usize, w_cm: &[f64]) -> Result<Matrix> {
    if w_cm.len() != m * n {
        return Err(BartikError::DimensionMismatch {
            context: "syrk_upper_col_major buffer length",
            expected: m * n,
            actual: w_cm.len(),
        });
    }
    let mut c_data = vec![0.0; n * n];
    if m == 0 || n == 0 {
        return Matrix::new(n, n, c_data);
    }

    let n_blocks = n.div_ceil(4);
    let total_area = n_blocks * (n_blocks + 1) / 2;
    let ops = m.saturating_mul(n).saturating_mul(n) / 2;
    let n_threads = num_worker_threads_for_work(n_blocks, ops, 262_144);

    let compute_band = |blk: &mut [f64], i0_start: usize, i0_end: usize| {
        let mut i0 = i0_start;
        while i0 < i0_end {
            let local_row = i0 - i0_start;
            if i0 + 4 <= n {
                let c0 = &w_cm[i0 * m..(i0 + 1) * m];
                let c1 = &w_cm[(i0 + 1) * m..(i0 + 2) * m];
                let c2 = &w_cm[(i0 + 2) * m..(i0 + 3) * m];
                let c3 = &w_cm[(i0 + 3) * m..(i0 + 4) * m];
                let mut j0 = i0;
                while j0 + 4 <= n {
                    let d0 = &w_cm[j0 * m..(j0 + 1) * m];
                    let d1 = &w_cm[(j0 + 1) * m..(j0 + 2) * m];
                    let d2 = &w_cm[(j0 + 2) * m..(j0 + 3) * m];
                    let d3 = &w_cm[(j0 + 3) * m..(j0 + 4) * m];
                    let mut acc = [[0.0_f64; 4]; 4];
                    let mut l0 = 0;
                    while l0 < m {
                        let l_end = (l0 + SYRK_L_TILE).min(m);
                        accumulate_4x4_vt_a(
                            &c0[l0..l_end],
                            &c1[l0..l_end],
                            &c2[l0..l_end],
                            &c3[l0..l_end],
                            &d0[l0..l_end],
                            &d1[l0..l_end],
                            &d2[l0..l_end],
                            &d3[l0..l_end],
                            &mut acc,
                        );
                        l0 = l_end;
                    }
                    for (ii, acc_row) in acc.iter().enumerate() {
                        let row_off = (local_row + ii) * n + j0;
                        let start_jj = if i0 == j0 { ii } else { 0 };
                        blk[row_off + start_jj..row_off + 4].copy_from_slice(&acc_row[start_jj..4]);
                    }
                    j0 += 4;
                }
                while j0 < n {
                    let dj = &w_cm[j0 * m..(j0 + 1) * m];
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                    for l in 0..m {
                        let bj = dj[l];
                        s0 += c0[l] * bj;
                        s1 += c1[l] * bj;
                        s2 += c2[l] * bj;
                        s3 += c3[l] * bj;
                    }
                    blk[local_row * n + j0] = s0;
                    blk[(local_row + 1) * n + j0] = s1;
                    blk[(local_row + 2) * n + j0] = s2;
                    blk[(local_row + 3) * n + j0] = s3;
                    j0 += 1;
                }
                i0 += 4;
            } else {
                for i in i0..n {
                    let ci = &w_cm[i * m..(i + 1) * m];
                    let lr = i - i0_start;
                    for j in i..n {
                        blk[lr * n + j] = dot_4x(ci, &w_cm[j * m..(j + 1) * m]);
                    }
                }
                break;
            }
        }
    };

    if n_threads > 1 && n_blocks >= 4 {
        let target_area = total_area.div_ceil(n_threads);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
        let mut cur_b = 0_usize;
        let mut acc_area = 0_usize;
        for b in 0..n_blocks {
            acc_area += n_blocks - b;
            if acc_area >= target_area && ranges.len() + 1 < n_threads {
                ranges.push((cur_b * 4, ((b + 1) * 4).min(n)));
                cur_b = b + 1;
                acc_area = 0;
            }
        }
        if cur_b * 4 < n {
            ranges.push((cur_b * 4, n));
        }
        let mut rest = c_data.as_mut_slice();
        thread::scope(|sc| {
            for (i_start, i_end) in ranges {
                let rows = i_end - i_start;
                let (blk, tail) = rest.split_at_mut(rows * n);
                rest = tail;
                sc.spawn(move || compute_band(blk, i_start, i_end));
            }
        });
    } else {
        compute_band(&mut c_data, 0, n);
    }

    for i in 0..n {
        for j in 0..i {
            c_data[i * n + j] = c_data[j * n + i];
        }
    }
    Matrix::new(n, n, c_data)
}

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
        let mut out = self.transpose_matvec_multi(&[v])?;
        Ok(out.pop().unwrap_or_default())
    }

    /// Computes `[A^T * v_0, A^T * v_1, ...]` in a single cache-sequential row pass over `A`
    /// using 4x unrolled branchless TwoSum accumulation.
    pub fn transpose_matvec_multi(&self, vs: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
        let m_vecs = vs.len();
        if m_vecs == 0 {
            return Ok(Vec::new());
        }
        for &v in vs {
            if v.len() != self.rows {
                return Err(BartikError::DimensionMismatch {
                    context: "Matrix::transpose_matvec_multi",
                    expected: self.rows,
                    actual: v.len(),
                });
            }
        }
        let mut outs: Vec<Vec<f64>> = (0..m_vecs).map(|_| vec![0.0; self.cols]).collect();
        if self.rows == 0 || self.cols == 0 {
            return Ok(outs);
        }
        let rows = self.rows;
        let cols = self.cols;
        let data = &self.data;
        let work = rows.saturating_mul(cols).saturating_mul(m_vecs);
        let n_threads = num_worker_threads_for_work(rows, work, PARALLEL_WORK_THRESHOLD * 2);
        if n_threads > 1 {
            let row_chunk = rows.div_ceil(n_threads);
            let mut partials: Vec<Vec<(Vec<f64>, Vec<f64>)>> = Vec::with_capacity(n_threads);
            thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(n_threads);
                let mut start = 0;
                while start < rows {
                    let end = (start + row_chunk).min(rows);
                    handles.push(s.spawn(move || {
                        let mut acc: Vec<(Vec<f64>, Vec<f64>)> = (0..m_vecs)
                            .map(|_| (vec![0.0; cols], vec![0.0; cols]))
                            .collect();
                        for r in start..end {
                            let row = &data[r * cols..(r + 1) * cols];
                            for (k, &v) in vs.iter().enumerate() {
                                let (ref mut sum, ref mut comp) = acc[k];
                                axpy_two_sum_4x(sum, comp, row, v[r]);
                            }
                        }
                        acc
                    }));
                    start = end;
                }
                let mut worker_panicked = false;
                for h in handles {
                    match h.join() {
                        Ok(chunk_acc) => partials.push(chunk_acc),
                        Err(_) => worker_panicked = true,
                    }
                }
                if worker_panicked {
                    return Err(BartikError::IoError(
                        "worker thread panicked in Matrix::transpose_matvec_multi".to_string(),
                    ));
                }
                Ok(())
            })?;
            let mut total_comp = vec![0.0; cols];
            for k in 0..m_vecs {
                total_comp.fill(0.0);
                for part in &partials {
                    let (ref p_sum, ref p_comp) = part[k];
                    for c in 0..cols {
                        let (ns, e) = two_sum(outs[k][c], p_sum[c]);
                        outs[k][c] = ns;
                        total_comp[c] += e + p_comp[c];
                    }
                }
                for c in 0..cols {
                    outs[k][c] += total_comp[c];
                }
            }
        } else {
            let mut comps: Vec<Vec<f64>> = (0..m_vecs).map(|_| vec![0.0; cols]).collect();
            for r in 0..rows {
                let row = &data[r * cols..(r + 1) * cols];
                for k in 0..m_vecs {
                    axpy_two_sum_4x(&mut outs[k], &mut comps[k], row, vs[k][r]);
                }
            }
            for k in 0..m_vecs {
                for c in 0..cols {
                    outs[k][c] += comps[k][c];
                }
            }
        }
        Ok(outs)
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

/// Internal raw output of blocked unpivoted Householder QR (`dgeqrf`).
pub(crate) struct QrUnpivotedRaw {
    /// Optional flat column-major thin `Q` (`rank * m`).
    pub q_cm: Option<Vec<f64>>,
    /// Detected numerical rank (`n` or `n - 1` when `allow_last_dependent`).
    pub rank: usize,
    /// Optional `Q^T * rhs` (length `m`).
    pub qt_rhs: Option<Vec<f64>>,
}

/// Fast cache-blocked unpivoted Householder QR (`dgeqrf` + compact WY `build_q`) operating
/// in-place on column-major `cm` (`n * m`).
///
/// Enforces strict diagonal conditioning (`|R_{jj}| > 1e-6 * max_diag`, or `<= 1e-10 * max_diag`
/// on the final column when `allow_last_dependent` is set). Returns `Ok(None)` immediately on
/// any near-singularity or borderline column so callers fall back cleanly to column-pivoted
/// `qr_pivoted_col_major` / SVD without risking IEEE-754 parity regressions.
pub(crate) fn qr_unpivoted_blocked_col_major(
    m: usize,
    n: usize,
    cm: &mut [f64],
    build_q: bool,
    rhs_in: Option<&[f64]>,
    allow_last_dependent: bool,
) -> Result<Option<QrUnpivotedRaw>> {
    if cm.len() != m * n {
        return Err(BartikError::DimensionMismatch {
            context: "qr_unpivoted_blocked_col_major buffer length",
            expected: m * n,
            actual: cm.len(),
        });
    }
    if m < n || n <= 32 {
        return Ok(None);
    }

    let nb = QR_BLOCK_SIZE;
    let mut ws = QrWorkspace::new(m, n, nb);
    let mut h_vecs = Vec::with_capacity(n * m - (n * n.saturating_sub(1)) / 2);
    let mut h_offsets = Vec::with_capacity(n);
    let mut h_betas = Vec::with_capacity(n);
    let mut rhs_work: Option<Vec<f64>> = rhs_in.map(|b| b.to_vec());

    let mut max_diag = 0.0_f64;
    let mut rank = n;
    let mut k = 0_usize;

    while k < n {
        let jb_req = nb.min(n - k);
        let m_rem = m - k;
        let v_pack = &mut ws.v_pack[..jb_req * m_rem];
        let t_mat = &mut ws.t_mat[..jb_req * jb_req];
        v_pack.fill(0.0);
        t_mat.fill(0.0);

        let mut jb_actual = jb_req;
        for s in 0..jb_req {
            let step = k + s;
            let col = &mut cm[step * m..(step + 1) * m];
            let norm_x = norm_sq_4x(&col[step..m]).sqrt();
            if !norm_x.is_finite() || (step == 0 && norm_x == 0.0) {
                return Ok(None);
            }
            if step == 0 || norm_x > max_diag {
                max_diag = norm_x;
            }
            if allow_last_dependent && step == n - 1 {
                if norm_x <= 1e-10 * max_diag {
                    rank = n - 1;
                    jb_actual = s;
                    break;
                } else if norm_x <= 1e-6 * max_diag {
                    return Ok(None);
                }
            } else if norm_x <= 1e-6 * max_diag {
                return Ok(None);
            }

            let x0 = col[step];
            let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
            let vp_col = &mut v_pack[s * m_rem..(s + 1) * m_rem];
            vp_col[s] = x0 - alpha;
            vp_col[s + 1..m_rem].copy_from_slice(&col[step + 1..m]);
            let v_s = &vp_col[s..m_rem];
            let vnsq = norm_sq_4x(v_s);
            let beta = if vnsq > 0.0 { 2.0 / vnsq } else { 0.0 };

            let off = h_vecs.len();
            h_offsets.push(off);
            h_vecs.extend_from_slice(v_s);
            h_betas.push(beta);

            col[step] = alpha;
            col[step + 1..m].fill(0.0);

            if s + 1 < jb_req && beta > 0.0 {
                for j in (s + 1)..jb_req {
                    let cj = &mut cm[(k + j) * m + step..(k + j + 1) * m];
                    let d = dot_4x(v_s, cj);
                    axpy_sub_4x(cj, v_s, beta * d);
                }
            }

            t_mat[s * jb_req + s] = beta;
            if s > 0 && beta > 0.0 {
                let vs_ref = &v_pack[s * m_rem + s..(s + 1) * m_rem];
                for i in 0..s {
                    ws.z_buf[i] = -beta * dot_4x(&v_pack[i * m_rem + s..(i + 1) * m_rem], vs_ref);
                }
                for i in 0..s {
                    let mut sum = 0.0;
                    for p in i..s {
                        sum += t_mat[i * jb_req + p] * ws.z_buf[p];
                    }
                    t_mat[i * jb_req + s] = sum;
                }
            }
        }

        if jb_actual > 0 {
            // If last panel ended early due to a dependent trailing column, repack T to jb_actual.
            let tm_slice: &[f64] = if jb_actual == jb_req {
                &t_mat[..jb_req * jb_req]
            } else {
                for i in 0..jb_actual {
                    for j in i..jb_actual {
                        ws.f_buf[i * jb_actual + j] = t_mat[i * jb_req + j];
                    }
                    for j in 0..i {
                        ws.f_buf[i * jb_actual + j] = 0.0;
                    }
                }
                &ws.f_buf[..jb_actual * jb_actual]
            };

            if let Some(ref mut rhs) = rhs_work {
                apply_compact_wy_left_vec(
                    &v_pack[..jb_actual * m_rem],
                    m_rem,
                    jb_actual,
                    tm_slice,
                    rhs,
                    k,
                    &mut ws.u_buf[..jb_actual],
                    &mut ws.w_buf[..jb_actual],
                );
            }

            let tail_cols = n - (k + jb_req);
            if tail_cols > 0 {
                let trail = &mut cm[(k + jb_req) * m..];
                let vp_ref = &v_pack[..jb_actual * m_rem];
                let ops = tail_cols.saturating_mul(m_rem).saturating_mul(jb_actual);
                let n_threads = num_worker_threads_for_work(tail_cols / 4, ops, 32_768);
                if n_threads > 1 && tail_cols >= 16 {
                    let chunk = (tail_cols.div_ceil(n_threads) + 3) & !3;
                    thread::scope(|sc| {
                        for blk in trail.chunks_mut(chunk * m) {
                            sc.spawn(move || {
                                let mut u_loc = vec![0.0; jb_actual * 4];
                                let mut w_loc = vec![0.0; jb_actual * 4];
                                apply_compact_wy_left::<true>(
                                    vp_ref, m_rem, jb_actual, tm_slice, blk, m, k, &mut u_loc,
                                    &mut w_loc,
                                );
                            });
                        }
                    });
                } else {
                    apply_compact_wy_left::<true>(
                        vp_ref,
                        m_rem,
                        jb_actual,
                        tm_slice,
                        trail,
                        m,
                        k,
                        &mut ws.u_buf[..jb_actual * 4],
                        &mut ws.w_buf[..jb_actual * 4],
                    );
                }
            }
        }

        if rank < n {
            break;
        }
        k += jb_req;
    }

    // Re-check all active diagonals against the final max_diag (which could grow in later panels).
    for step in 0..rank {
        let diag = cm[step * m + step].abs();
        if !diag.is_finite() || diag <= 1e-6 * max_diag {
            return Ok(None);
        }
    }

    let q_cm = if build_q {
        Some(build_q_compact_wy(
            m, rank, &h_vecs, &h_offsets, &h_betas, nb, &mut ws,
        ))
    } else {
        None
    };

    Ok(Some(QrUnpivotedRaw {
        q_cm,
        rank,
        qt_rhs: rhs_work,
    }))
}

/// Column-pivoted Householder QR operating in-place on a flat column-major buffer `cm` (`n * m`).
///
/// - Uses Quintana-Orti, Sun & Bischof (1998) `dlaqps`-style blocked WY panel updates (`JB = 24`)
///   with 4-column batched `A^T v` inner products for large matrices (`n > 32`), automatically
///   flushing early on norm-downdate cancellation hazards.
/// - Uses compensated `dot_kahan_unchecked` unblocked updates for small matrices (`n <= 32`).
/// - Accumulates thin `Q` via reverse compact-WY panel multiplications (`I - V T V^T`) across
///   `std::thread::scope` when `build_q == true`.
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
    let use_blocked = !use_compensated && k_max > 24;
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

    let tri_cap = k_max * m - (k_max * k_max.saturating_sub(1)) / 2;
    let mut h_vecs: Vec<f64> = Vec::with_capacity(tri_cap);
    let mut h_offsets: Vec<usize> = Vec::with_capacity(k_max);
    let mut h_betas: Vec<f64> = Vec::with_capacity(k_max);

    let mut rhs_work: Option<Vec<f64>> = rhs_in.map(|b| b.to_vec());
    let mut r_diag_max = 0.0_f64;
    let mut rank = 0_usize;

    if use_blocked {
        let nb = QR_BLOCK_SIZE;
        let mut ws = QrWorkspace::new(m, n, nb);
        let mut k = 0_usize;
        let mut rank_done = false;

        while k < k_max && !rank_done {
            let jb_max = nb.min(k_max - k);
            let n_rem = n - k;
            let mut jb_actual = 0_usize;
            let mut need_recompute = false;

            for s in 0..jb_max {
                let step = k + s;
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
                    for t in 0..s {
                        ws.f_buf.swap(t * n + (step - k), t * n + (pivot - k));
                    }
                }

                // Delayed update of the single pivot column from earlier panel reflectors.
                let piv_col = &mut cm[step * m..(step + 1) * m];
                for t in 0..s {
                    let v_t = &h_vecs[h_offsets[k + t]..h_offsets[k + t] + (m - k - t)];
                    axpy_sub_4x(&mut piv_col[k + t..m], v_t, ws.f_buf[t * n + s]);
                }

                let tail_len = m - step;
                let norm_x = norm_sq_4x(&piv_col[step..m]).sqrt();
                if step == 0 {
                    r_diag_max = norm_x;
                }
                let tol = (m.max(n) as f64) * f64::EPSILON * r_diag_max;
                if norm_x == 0.0 || norm_x <= tol {
                    rank_done = true;
                    break;
                }

                rank = step + 1;
                jb_actual = s + 1;

                let x0 = piv_col[step];
                let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
                let v_offset = h_vecs.len();
                h_offsets.push(v_offset);
                h_vecs.push(x0 - alpha);
                h_vecs.extend_from_slice(&piv_col[step + 1..m]);
                let v_s = &h_vecs[v_offset..v_offset + tail_len];
                let v_norm_sq = norm_sq_4x(v_s);
                let beta = if v_norm_sq > 0.0 {
                    2.0 / v_norm_sq
                } else {
                    0.0
                };
                h_betas.push(beta);

                piv_col[step] = alpha;
                piv_col[step + 1..m].fill(0.0);

                if beta > 0.0 {
                    if let Some(ref mut rhs) = rhs_work {
                        let rhs_tail = &mut rhs[step..m];
                        let dot_vr = dot_kahan_unchecked(v_s, rhs_tail);
                        axpy_sub_4x(rhs_tail, v_s, beta * dot_vr);
                    }

                    let rem_cols = n - (step + 1);
                    if rem_cols > 0 {
                        let f_s_slice = &mut ws.f_buf[s * n + (s + 1)..s * n + n_rem];
                        gemv_t_4cols(cm, m, step, step + 1, n, v_s, f_s_slice, beta);
                        for t in 0..s {
                            let v_t = &h_vecs[h_offsets[k + t] + (step - (k + t))
                                ..h_offsets[k + t] + (m - k - t)];
                            ws.vv[t] = beta * dot_4x(v_t, v_s);
                        }
                        if s > 0 {
                            let (f_prev, f_cur) = ws.f_buf.split_at_mut(s * n);
                            let f_s_out = &mut f_cur[(s + 1)..n_rem];
                            for t in 0..s {
                                let f_t = &f_prev[t * n + (s + 1)..t * n + n_rem];
                                axpy_sub_4x(f_s_out, f_t, ws.vv[t]);
                            }
                        }

                        // Lazily finalize row `step` of trailing columns and downdate norms.
                        for j_rel in (s + 1)..n_rem {
                            let j = k + j_rel;
                            let mut rv = cm[j * m + step];
                            for t in 0..=s {
                                let vt0 = h_vecs[h_offsets[k + t] + (step - (k + t))];
                                rv -= vt0 * ws.f_buf[t * n + j_rel];
                            }
                            cm[j * m + step] = rv;
                            let downdated = col_norms_sq[j] - rv * rv;
                            if downdated <= 1e-8 * init_norms_sq[j] || downdated < 0.0 {
                                need_recompute = true;
                                col_norms_sq[j] = -1.0;
                            } else {
                                col_norms_sq[j] = downdated;
                            }
                        }
                    }
                }

                if need_recompute {
                    break;
                }
            }

            // Apply accumulated panel update to trailing columns k + jb_actual .. n.
            let tail_start = k + jb_actual;
            let tail_cols = n - tail_start;
            if jb_actual > 0 && tail_cols > 0 {
                let trail = &mut cm[tail_start * m..];
                let hv_ref = &h_vecs;
                let ho_ref = &h_offsets;
                let fb_ref = &ws.f_buf;
                let ops = tail_cols.saturating_mul(m - k).saturating_mul(jb_actual);
                let n_threads = num_worker_threads_for_work(tail_cols / 4, ops, 32_768);
                if n_threads > 1 && tail_cols >= 32 {
                    let chunk = (tail_cols.div_ceil(n_threads) + 3) & !3;
                    thread::scope(|sc| {
                        for (bi, blk) in trail.chunks_mut(chunk * m).enumerate() {
                            let fc = bi * chunk;
                            let nc = blk.len() / m;
                            sc.spawn(move || {
                                apply_wy_update(
                                    blk,
                                    m,
                                    k,
                                    nc,
                                    hv_ref,
                                    ho_ref,
                                    jb_actual,
                                    fb_ref,
                                    n,
                                    jb_actual + fc,
                                );
                            });
                        }
                    });
                } else {
                    apply_wy_update(
                        trail, m, k, tail_cols, hv_ref, ho_ref, jb_actual, fb_ref, n, jb_actual,
                    );
                }

                if need_recompute {
                    for j in tail_start..n {
                        if col_norms_sq[j] < 0.0 {
                            let exact_sq = norm_sq_4x(&cm[j * m + tail_start..(j + 1) * m]);
                            col_norms_sq[j] = exact_sq;
                            init_norms_sq[j] = exact_sq;
                        }
                    }
                }
            }

            if jb_actual == 0 {
                break;
            }
            k += jb_actual;
        }

        let mut r_mat = Matrix::zeros(rank, n)?;
        for row in 0..rank {
            let dst_row = &mut r_mat.data[row * n..(row + 1) * n];
            for (col_idx, dst) in dst_row.iter_mut().enumerate().skip(row) {
                *dst = cm[col_idx * m + row];
            }
        }

        let q_cm = if build_q {
            Some(build_q_compact_wy(
                m, rank, &h_vecs, &h_offsets, &h_betas, nb, &mut ws,
            ))
        } else {
            None
        };

        return Ok(QrColMajorRaw {
            q_cm,
            r: r_mat,
            perm,
            rank,
            qt_rhs: rhs_work,
        });
    }

    // Small / compensated path (n <= 32 or k_max <= 24).
    for step in 0..k_max {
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

        piv_col[step] = alpha;
        piv_col[step + 1..m].fill(0.0);

        if beta > 0.0 {
            if let Some(ref mut rhs) = rhs_work {
                let rhs_tail = &mut rhs[step..m];
                let dot_vr = dot_kahan_unchecked(v_slice, rhs_tail);
                axpy_sub_4x(rhs_tail, v_slice, beta * dot_vr);
            }

            let rem_cols = n - (step + 1);
            if rem_cols > 0 {
                let trailing_cm = &mut cm[(step + 1) * m..];
                let trailing_nsq = &mut col_norms_sq[step + 1..];
                let trailing_init = &mut init_norms_sq[step + 1..];
                for local_j in 0..rem_cols {
                    let col = &mut trailing_cm[local_j * m..(local_j + 1) * m];
                    let col_tail = &mut col[step..m];
                    let dot_vc = if use_compensated {
                        dot_kahan_unchecked(v_slice, col_tail)
                    } else {
                        dot_4x(v_slice, col_tail)
                    };
                    axpy_sub_4x(col_tail, v_slice, beta * dot_vc);
                    let r_val = col[step];
                    let downdated = trailing_nsq[local_j] - r_val * r_val;
                    if downdated <= 1e-8 * trailing_init[local_j] || downdated < 0.0 {
                        let rem = &col[step + 1..m];
                        let exact_sq = if use_compensated {
                            dot_kahan_unchecked(rem, rem)
                        } else {
                            norm_sq_4x(rem)
                        };
                        trailing_nsq[local_j] = exact_sq;
                        trailing_init[local_j] = exact_sq;
                    } else {
                        trailing_nsq[local_j] = downdated;
                    }
                }
            }
        }
    }

    let mut r_mat = Matrix::zeros(rank, n)?;
    for row in 0..rank {
        let dst_row = &mut r_mat.data[row * n..(row + 1) * n];
        for (col_idx, dst) in dst_row.iter_mut().enumerate().skip(row) {
            *dst = cm[col_idx * m + row];
        }
    }

    let q_cm = if build_q {
        let mut q_buf = vec![0.0; rank * m];
        for j in 0..rank {
            let e = &mut q_buf[j * m..(j + 1) * m];
            e[j] = 1.0;
            for step in (0..=j).rev() {
                let beta = h_betas[step];
                if beta > 0.0 {
                    let off = h_offsets[step];
                    let v = &h_vecs[off..off + (m - step)];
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
    /// Factors symmetric positive definite matrix `a` into lower-triangular `L`
    /// using right-looking blocked panels (`CHOL_BLOCK_SIZE = 24`) with `4x4` register-blocked
    /// trailing symmetric rank-`k` updates for `n > 48`.
    pub(crate) fn factor(a: &Matrix) -> Result<Self> {
        if a.rows() != a.cols() {
            return Err(BartikError::DimensionMismatch {
                context: "cholesky_solve square matrix",
                expected: a.rows(),
                actual: a.cols(),
            });
        }
        let n = a.rows();
        if n <= 48 {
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
            return Ok(Self { n, l });
        }

        let mut l = a.data.clone();
        let mut l21 = vec![0.0; n * CHOL_BLOCK_SIZE];
        let mut k = 0_usize;
        while k < n {
            let jb = CHOL_BLOCK_SIZE.min(n - k);
            // 1. Unblocked Cholesky on diagonal block k..k+jb.
            for ii in 0..jb {
                let i = k + ii;
                let i_off = i * n;
                for jj in 0..=ii {
                    let j = k + jj;
                    let sum = if jj > 0 {
                        let (upper, lower) = l.split_at(i_off);
                        if ii == jj {
                            norm_sq_4x(&lower[k..k + jj])
                        } else {
                            dot_4x(&lower[k..k + jj], &upper[j * n + k..j * n + k + jj])
                        }
                    } else {
                        0.0
                    };
                    let diff = l[i_off + j] - sum;
                    if ii == jj {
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

            let tail = k + jb;
            if tail < n {
                // 2. Triangular solve on panel L[tail..n, k..tail] = A_21 * L_kk^{-T}.
                for i in tail..n {
                    let (upper, lower) = l.split_at_mut(i * n);
                    for jj in 0..jb {
                        let j = k + jj;
                        let sum = if jj > 0 {
                            dot_4x(&lower[k..k + jj], &upper[j * n + k..j * n + k + jj])
                        } else {
                            0.0
                        };
                        lower[j] = (lower[j] - sum) / upper[j * n + j];
                    }
                }

                // 3. Trailing lower-triangular rank-jb update: A_22 -= L_21 * L_21^T (4x4 tiled).
                let rem = n - tail;
                let syrk_ops = rem.saturating_mul(rem).saturating_mul(jb) / 2;
                let n_threads = num_worker_threads_for_work(rem / 4, syrk_ops, 262_144);
                let tail_part = &mut l[tail * n..];
                let l21_used = &mut l21[..rem * jb];
                for li in 0..rem {
                    let src = &tail_part[li * n + k..li * n + k + jb];
                    l21_used[li * jb..(li + 1) * jb].copy_from_slice(src);
                }
                let l21_ref: &[f64] = l21_used;

                let update_band = |blk: &mut [f64], li_start: usize, li_end: usize| {
                    let mut li = li_start;
                    while li < li_end {
                        let lr = li - li_start;
                        if li + 4 <= rem {
                            let r0 = &l21_ref[li * jb..(li + 1) * jb];
                            let r1 = &l21_ref[(li + 1) * jb..(li + 2) * jb];
                            let r2 = &l21_ref[(li + 2) * jb..(li + 3) * jb];
                            let r3 = &l21_ref[(li + 3) * jb..(li + 4) * jb];
                            let mut lj = 0_usize;
                            while lj + 4 <= li {
                                let c0 = &l21_ref[lj * jb..(lj + 1) * jb];
                                let c1 = &l21_ref[(lj + 1) * jb..(lj + 2) * jb];
                                let c2 = &l21_ref[(lj + 2) * jb..(lj + 3) * jb];
                                let c3 = &l21_ref[(lj + 3) * jb..(lj + 4) * jb];
                                let mut acc = [[0.0_f64; 4]; 4];
                                accumulate_4x4_vt_a(r0, r1, r2, r3, c0, c1, c2, c3, &mut acc);
                                for (ii, acc_row) in acc.iter().enumerate() {
                                    let off = (lr + ii) * n + tail + lj;
                                    blk[off] -= acc_row[0];
                                    blk[off + 1] -= acc_row[1];
                                    blk[off + 2] -= acc_row[2];
                                    blk[off + 3] -= acc_row[3];
                                }
                                lj += 4;
                            }
                            for ii in 0..4 {
                                let ri = &l21_ref[(li + ii) * jb..(li + ii + 1) * jb];
                                let off = (lr + ii) * n + tail;
                                for j in lj..=(li + ii) {
                                    let cj = &l21_ref[j * jb..(j + 1) * jb];
                                    blk[off + j] -= dot_4x(ri, cj);
                                }
                            }
                            li += 4;
                        } else {
                            for i in li..rem {
                                let ri = &l21_ref[i * jb..(i + 1) * jb];
                                let off = (i - li_start) * n + tail;
                                for j in 0..=i {
                                    let cj = &l21_ref[j * jb..(j + 1) * jb];
                                    blk[off + j] -= dot_4x(ri, cj);
                                }
                            }
                            break;
                        }
                    }
                };

                if n_threads > 1 && rem >= 96 {
                    let n_blk = rem.div_ceil(4);
                    let total_area = n_blk * (n_blk + 1) / 2;
                    let target = total_area.div_ceil(n_threads);
                    let mut ranges = Vec::with_capacity(n_threads);
                    let mut cur = 0_usize;
                    let mut acc = 0_usize;
                    for b in 0..n_blk {
                        acc += b + 1;
                        if acc >= target && ranges.len() + 1 < n_threads {
                            ranges.push((cur * 4, ((b + 1) * 4).min(rem)));
                            cur = b + 1;
                            acc = 0;
                        }
                    }
                    if cur * 4 < rem {
                        ranges.push((cur * 4, rem));
                    }
                    let mut rest = tail_part;
                    thread::scope(|sc| {
                        for (s_i, e_i) in ranges {
                            let rows = e_i - s_i;
                            let (blk, tail_slice) = rest.split_at_mut(rows * n);
                            rest = tail_slice;
                            sc.spawn(move || update_band(blk, s_i, e_i));
                        }
                    });
                } else {
                    update_band(tail_part, 0, rem);
                }
            }
            k = tail;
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
