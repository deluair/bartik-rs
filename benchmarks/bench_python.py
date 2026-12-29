#!/usr/bin/env python3
"""Independent, vectorized NumPy/SciPy reference oracle and benchmark for bartik-rs.

Implements from primary econometric definitions:
- Baseline weighted Frisch-Waugh-Lovell (FWL) shift-share 2SLS / OLS / RF & conventional SEs
- Goldsmith-Pinkham, Sorkin & Swift (2020, AER) exact Rotemberg weights, industry beta_k,
  per-industry first-stage F_k, Anderson-Rubin CI, leave-one-out, and overidentification
  diagnostics (2SLS-shares, LIML, Fuller(1), Fuller(4), 2-step GMM, Sargan, Hansen J)
- Borusyak, Hull & Jaravel (2022, REStud) exposure-weighted shock-level SSIV (`ssaggregate`),
  exposure-robust & clustered SEs (HC0 & HC1), Kleibergen-Paap first-stage F, and N_eff
- Adao, Kolesar & Morales (2019, QJE) AKM and AKM0 inference (both projected and observed
  effective sector shocks) with cancellation-free closed-form quadratic confidence sets.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

# Avoid OpenBLAS/OMP spin-wait pathology on medium (722x397) matrices unless user overrides.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import linalg, stats


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def load_wide_shift_share_csv(path: Path) -> dict[str, Any]:
    """Loads the self-contained wide CSV schema accepted by `bartik-cli`."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        low_hdr = [h.strip().lower() for h in header]

        idx_y = next(i for i, h in enumerate(low_hdr) if h in ("y", "outcome", "y_outcome"))
        idx_x = next(i for i, h in enumerate(low_hdr) if h in ("x", "endo", "x_endo", "treatment"))
        idx_tag = next(
            (i for i, h in enumerate(low_hdr) if h in ("row_type", "record_type", "type", "location", "location_id", "id")),
            None,
        )
        idx_weight = next((i for i, h in enumerate(low_hdr) if h in ("weight", "weights", "w_obs")), None)
        idx_reg_cl = next((i for i, h in enumerate(low_hdr) if h in ("region_cluster", "state", "state_fips")), None)

        ctrl_indices = [
            i for i, h in enumerate(low_hdr)
            if i != idx_weight and h.startswith(("w_", "ctrl_", "control_"))
        ]
        share_indices = [
            i for i, h in enumerate(low_hdr)
            if h.startswith(("share_", "s_"))
        ]
        share_names = [
            f"ind_{low_hdr[i].split('_', 1)[1]}" for i in share_indices
        ]

        y_rows: list[float] = []
        x_rows: list[float] = []
        w_rows: list[float] = []
        reg_cl_rows: list[str] = []
        ctrl_rows: list[list[float]] = []
        share_rows: list[list[float]] = []
        shocks: np.ndarray | None = None
        shock_clusters_raw: list[str] | None = None

        for row in reader:
            if not row:
                continue
            tag = row[idx_tag].strip().lower() if idx_tag is not None else "obs"
            if tag in ("shock", "shocks", "g", "__shock__"):
                shocks = np.array([float(row[i]) for i in share_indices], dtype=np.float64)
                continue
            if tag in ("shock_cluster", "shock_clusters", "cluster", "__shock_cluster__"):
                shock_clusters_raw = [row[i].strip() for i in share_indices]
                continue
            y_rows.append(float(row[idx_y]))
            x_rows.append(float(row[idx_x]))
            if idx_weight is not None:
                w_rows.append(float(row[idx_weight]))
            if idx_reg_cl is not None:
                reg_cl_rows.append(row[idx_reg_cl].strip())
            if ctrl_indices:
                ctrl_rows.append([float(row[i]) for i in ctrl_indices])
            share_rows.append([float(row[i]) for i in share_indices])

    if shocks is None:
        raise ValueError(f"No shock row found in {path}")

    def _parse_cluster_ids(labels: list[str]) -> np.ndarray:
        try:
            return np.array([int(lbl) for lbl in labels], dtype=np.int64)
        except ValueError:
            mapping: dict[str, int] = {}
            out = []
            for lbl in labels:
                if lbl not in mapping:
                    mapping[lbl] = len(mapping)
                out.append(mapping[lbl])
            return np.array(out, dtype=np.int64)

    return {
        "y": np.asarray(y_rows, dtype=np.float64),
        "x": np.asarray(x_rows, dtype=np.float64),
        "shares": np.asarray(share_rows, dtype=np.float64),
        "shocks": shocks,
        "controls": np.asarray(ctrl_rows, dtype=np.float64) if ctrl_indices else np.empty((len(y_rows), 0), dtype=np.float64),
        "weights": np.asarray(w_rows, dtype=np.float64) if idx_weight is not None else None,
        "region_clusters": _parse_cluster_ids(reg_cl_rows) if idx_reg_cl is not None else None,
        "shock_clusters": _parse_cluster_ids(shock_clusters_raw) if shock_clusters_raw is not None else None,
        "industry_names": share_names,
    }


def _rank_qr_basis(mat: np.ndarray) -> tuple[np.ndarray, int]:
    """Column-pivoted QR orthonormal basis with standard LAPACK numerical rank cutoff."""
    m, n = mat.shape
    if n == 0:
        return np.empty((m, 0), dtype=np.float64), 0
    q, r, _ = linalg.qr(mat, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    if diag.size == 0 or diag[0] == 0.0:
        return np.empty((m, 0), dtype=np.float64), 0
    tol = max(m, n) * np.finfo(np.float64).eps * diag[0]
    rank = int(np.sum(diag > tol))
    return q[:, :rank], rank


def _cluster_sum(values: np.ndarray, cluster_ids: np.ndarray) -> np.ndarray:
    """Vectorized cluster sum preserving sorted unique cluster ordering."""
    _, inv = np.unique(cluster_ids, return_inverse=True)
    return np.bincount(inv, weights=values)


def _solve_quadratic_ci(a: float, b: float, c: float, delta: float) -> dict[str, Any]:
    """Exact, scale-invariant 4-case solution to a * beta^2 - 2 * b * beta + c <= 0."""
    scale = max(abs(a), abs(b), abs(c))
    if scale == 0.0:
        return {"type": "whole_line"}
    eps = np.finfo(np.float64).eps
    if abs(a) <= 1e-14 * scale:
        if abs(b) <= 1e-14 * scale:
            if c <= 0.0:
                return {"type": "whole_line"}
            return {"type": "empty"}
        root = c / (2.0 * b)
        if b > 0.0:
            return {"type": "half_line_lower", "lower": float(root)}
        return {"type": "half_line_upper", "upper": float(root)}

    disc_scale = b * b + abs(a * c)
    if a > 0.0:
        if delta < 0.0:
            if delta >= -1e-12 * disc_scale:
                x = b / a
                return {"type": "bounded", "lower": float(x), "upper": float(x)}
            return {"type": "empty"}
        sqrt_d = math.sqrt(delta)
        if b != 0.0:
            q = b + math.copysign(sqrt_d, b)
            r1, r2 = q / a, c / q
        else:
            r1, r2 = -sqrt_d / a, sqrt_d / a
        return {"type": "bounded", "lower": float(min(r1, r2)), "upper": float(max(r1, r2))}

    # a < 0
    if delta <= eps * disc_scale:
        return {"type": "whole_line"}
    sqrt_d = math.sqrt(delta)
    if b != 0.0:
        q = b + math.copysign(sqrt_d, b)
        r1, r2 = q / a, c / q
    else:
        r1, r2 = sqrt_d / a, -sqrt_d / a
    return {"type": "two_rays", "left_upper": float(min(r1, r2)), "right_lower": float(max(r1, r2))}


def _effective_se(ci: dict[str, Any], z_crit: float) -> float | None:
    if ci["type"] == "bounded":
        return float((ci["upper"] - ci["lower"]) / (2.0 * z_crit))
    if ci["type"] == "empty":
        return 0.0
    return None  # infinity serialized as JSON null matching bartik-cli


def _weighted_quantile_step(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Empirical CDF weighted quantile matching bartik-core (`cum >= q * total_w`)."""
    order = np.argsort(values, kind="mergesort")
    sv = values[order]
    sw = weights[order]
    cum = np.cumsum(sw)
    target = q * float(np.sum(sw))
    idx = int(np.searchsorted(cum, target, side="left"))
    if idx >= sv.size:
        idx = sv.size - 1
    return float(sv[idx])


def _weighted_mean_var(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    w_sum = float(np.sum(weights))
    mean = float(np.dot(values, weights) / w_sum)
    diff = values - mean
    var = float(np.dot(weights, diff * diff) / w_sum)
    return mean, var


def _conventional_ses(
    e: np.ndarray,
    z_perp: np.ndarray,
    resid: np.ndarray,
    denom: float,
    region_clusters: np.ndarray | None,
    n_loc: int,
    control_rank: int,
) -> tuple[float, float, float | None]:
    denom_abs = abs(denom)
    ez = e * z_perp
    e_u2 = float(np.dot(e, resid * resid))
    e_z2 = float(np.dot(e, z_perp * z_perp))
    scores = ez * resid
    # Exact WLS ([aw=w]) HC0 default matching bartik-cli (`--dof hc0`) and Stata `ivregress 2sls [aw=w]`.
    se_hom = math.sqrt(max(0.0, (1.0 / n_loc) * e_u2 * e_z2)) / denom_abs
    se_ehw = math.sqrt(max(0.0, float(np.dot(scores, scores)))) / denom_abs
    se_reg: float | None = None
    if region_clusters is not None:
        cl_scores = _cluster_sum(scores, region_clusters)
        n_cl = cl_scores.size
        df_loc = n_loc - control_rank - 1
        phi_cr = (n_cl / (n_cl - 1.0)) * ((n_loc - 1.0) / df_loc)
        se_reg = math.sqrt(max(0.0, phi_cr * float(np.dot(cl_scores, cl_scores)))) / denom_abs
    return se_hom, se_ehw, se_reg


def _single_iv_ar_ci(
    e: np.ndarray,
    z_perp: np.ndarray,
    y_perp: np.ndarray,
    x_perp: np.ndarray,
    phi_ehw: float,
    z_crit: float,
) -> dict[str, Any]:
    ez = e * z_perp
    ay = ez * y_perp
    ax = ez * x_perp
    n_y = float(np.sum(ay))
    n_x = float(np.sum(ax))
    m_yy = phi_ehw * float(np.dot(ay, ay))
    m_yx = phi_ehw * float(np.dot(ay, ax))
    m_xx = phi_ehw * float(np.dot(ax, ax))
    z2 = z_crit * z_crit
    a = n_x * n_x - z2 * m_xx
    b = n_x * n_y - z2 * m_yx
    c = n_y * n_y - z2 * m_yy

    if m_xx > 0.0:
        ratio = m_yx / m_xx
        d = ay - ratio * ax
        cauchy_gap = max(0.0, m_xx * phi_ehw * float(np.dot(d, d)))
    else:
        cauchy_gap = 0.0

    r = n_x * ay - n_y * ax
    nx2_mhat = phi_ehw * float(np.dot(r, r))
    delta = z2 * (nx2_mhat - z2 * cauchy_gap)
    return _solve_quadratic_ci(a, b, c, delta)


def _akm_from_shocks(
    g_ddot: np.ndarray,
    e: np.ndarray,
    shares: np.ndarray,
    y_p: np.ndarray,
    x_p: np.ndarray,
    b_p: np.ndarray,
    n_y: float,
    n_x: float,
    beta_hat: float,
    u_hat: np.ndarray,
    shock_clusters: np.ndarray | None,
    region_clusters: np.ndarray | None,
    control_rank: int,
    alpha: float = 0.05,
    beta0: float = 0.0,
) -> dict[str, Any]:
    n_loc = y_p.size
    r_y = shares.T @ (e * y_p)
    r_x = shares.T @ (e * x_p)
    r_hat = shares.T @ (e * u_hat)

    if shock_clusters is not None:
        a_y = _cluster_sum(g_ddot * r_y, shock_clusters)
        a_x = _cluster_sum(g_ddot * r_x, shock_clusters)
        a_hat = _cluster_sum(g_ddot * r_hat, shock_clusters)
    else:
        a_y = g_ddot * r_y
        a_x = g_ddot * r_x
        a_hat = g_ddot * r_hat

    n_cl = int(a_hat.size)
    m_yy = float(np.dot(a_y, a_y))
    m_yx = float(np.dot(a_y, a_x))
    m_xx = float(np.dot(a_x, a_x))
    m_akm = float(np.dot(a_hat, a_hat))

    se_akm = math.sqrt(max(0.0, m_akm)) / abs(n_x)
    t_stat_akm = (beta_hat - beta0) / se_akm if se_akm > 0.0 else math.copysign(math.inf, beta_hat - beta0)
    p_value_akm = float(2.0 * stats.norm.sf(abs(t_stat_akm)))
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * alpha))
    ci_akm = {"type": "bounded", "lower": float(beta_hat - z_crit * se_akm), "upper": float(beta_hat + z_crit * se_akm)}

    # AKM0 null-imposed test at beta0 (completed square avoids cancellation).
    if m_xx > 0.0:
        ratio = m_yx / m_xx
        m_beta0 = max(0.0, max(0.0, m_yy - ratio * m_yx) + m_xx * (beta0 - ratio) ** 2)
    else:
        m_beta0 = max(0.0, m_yy - 2.0 * beta0 * m_yx)
    sqrt_m0 = math.sqrt(m_beta0)
    akm0_se_at_beta0 = sqrt_m0 / abs(n_x)
    akm0_t = (n_y - beta0 * n_x) / sqrt_m0 if sqrt_m0 > 0.0 else 0.0
    akm0_p = float(2.0 * stats.norm.sf(abs(akm0_t)))

    first_stage_f_akm = (n_x * n_x) / m_xx if m_xx > 0.0 else math.inf
    z2 = z_crit * z_crit
    qa = n_x * n_x - z2 * m_xx
    qb = n_x * n_y - z2 * m_yx
    qc = n_y * n_y - z2 * m_yy
    if m_xx > 0.0:
        ratio = m_yx / m_xx
        d = a_y - ratio * a_x
        cauchy_gap = max(0.0, m_xx * float(np.dot(d, d)))
    else:
        cauchy_gap = 0.0
    delta = z2 * (n_x * n_x * m_akm - z2 * cauchy_gap)
    ci_akm0 = _solve_quadratic_ci(qa, qb, qc, delta)
    se_akm0_eff = _effective_se(ci_akm0, z_crit)

    se_hom, se_ehw, se_reg = _conventional_ses(e, b_p, u_hat, n_x, region_clusters, n_loc, control_rank)

    return {
        "beta_hat": float(beta_hat),
        "se_akm": float(se_akm),
        "t_stat_akm": float(t_stat_akm),
        "p_value_akm": float(p_value_akm),
        "ci_akm": ci_akm,
        "se_akm0_effective": se_akm0_eff,
        "akm0_se_at_beta0": float(akm0_se_at_beta0),
        "akm0_t_stat": float(akm0_t),
        "akm0_p_value": float(akm0_p),
        "ci_akm0": ci_akm0,
        "first_stage_f_akm": float(first_stage_f_akm),
        "quadratic_coeffs": [float(qa), float(qb), float(qc)],
        "discriminant": float(delta),
        "n_sector_clusters": n_cl,
        "se_ehw": float(se_ehw),
        "se_homoskedastic": float(se_hom),
        "se_regional_cluster": se_reg,
    }


def estimate_full_suite(
    data: dict[str, Any],
    *,
    alpha: float = 0.05,
    beta0: float = 0.0,
    top_k: int = 5,
    include_vectors: bool = True,
) -> dict[str, Any]:
    """Computes the complete SSIV + Rotemberg/Overid + BHJ + AKM/AKM0 suite in vectorized NumPy/SciPy."""
    y: np.ndarray = data["y"]
    x: np.ndarray = data["x"]
    shares: np.ndarray = data["shares"]
    shocks: np.ndarray = data["shocks"]
    controls: np.ndarray = data["controls"]
    weights: np.ndarray | None = data["weights"]
    region_clusters: np.ndarray | None = data["region_clusters"]
    shock_clusters: np.ndarray | None = data["shock_clusters"]
    industry_names: list[str] = data["industry_names"]

    n_loc, n_shocks = shares.shape
    if weights is not None:
        e = weights / float(np.sum(weights))
    else:
        e = np.full(n_loc, 1.0 / n_loc, dtype=np.float64)
    sqrt_e = np.sqrt(e)

    # 1. Weighted FWL projection M_W via column-pivoted QR on Omega^{1/2} [1, W].
    w_full = np.hstack([np.ones((n_loc, 1), dtype=np.float64), controls])
    tilde_w = sqrt_e[:, None] * w_full
    q_w, control_rank = _rank_qr_basis(tilde_w)

    bartik = shares @ shocks
    tilde_y = sqrt_e * y
    tilde_x = sqrt_e * x
    tilde_b = sqrt_e * bartik

    tilde_y_p = tilde_y - q_w @ (q_w.T @ tilde_y)
    tilde_x_p = tilde_x - q_w @ (q_w.T @ tilde_x)
    tilde_b_p = tilde_b - q_w @ (q_w.T @ tilde_b)

    y_p = tilde_y_p / sqrt_e
    x_p = tilde_x_p / sqrt_e
    b_p = tilde_b_p / sqrt_e

    share_sums = shares.sum(axis=1)
    tilde_s_sum = sqrt_e * share_sums
    s_sum_norm = float(np.linalg.norm(tilde_s_sum))
    if s_sum_norm > 0.0:
        s_sum_perp = tilde_s_sum - q_w @ (q_w.T @ tilde_s_sum)
        share_sum_resid_ratio = float(np.linalg.norm(s_sum_perp) / s_sum_norm)
    else:
        share_sum_resid_ratio = 0.0
    share_sum_in_controls = share_sum_resid_ratio <= 1e-10

    # 2. Baseline location-level SSIV (2SLS), OLS, RF, conventional SEs & first-stage F.
    bb = float(np.dot(tilde_b_p, tilde_b_p))
    xx = float(np.dot(tilde_x_p, tilde_x_p))
    by = float(np.dot(tilde_b_p, tilde_y_p))
    bx = float(np.dot(tilde_b_p, tilde_x_p))
    xy = float(np.dot(tilde_x_p, tilde_y_p))

    beta_ssiv = by / bx
    beta_ols = xy / xx
    beta_rf = by / bb
    first_stage_pi = bx / bb

    resid = y_p - beta_ssiv * x_p
    se_hom, se_ehw, se_reg = _conventional_ses(e, b_p, resid, bx, region_clusters, n_loc, control_rank)

    v_fs = x_p - first_stage_pi * b_p
    se_fs_hom, se_fs_ehw, se_fs_reg = _conventional_ses(e, b_p, v_fs, bb, region_clusters, n_loc, control_rank)
    f_fs_hom = (first_stage_pi / se_fs_hom) ** 2
    f_fs_ehw = (first_stage_pi / se_fs_ehw) ** 2
    f_fs_reg = (first_stage_pi / se_fs_reg) ** 2 if se_fs_reg is not None else None

    ssiv_res = {
        "n_locations": n_loc,
        "n_shocks": n_shocks,
        "control_rank": control_rank,
        "beta_ssiv": float(beta_ssiv),
        "beta_ols": float(beta_ols),
        "beta_rf": float(beta_rf),
        "first_stage_pi": float(first_stage_pi),
        "denominator": float(bx),
        "se_homoskedastic": float(se_hom),
        "se_ehw": float(se_ehw),
        "se_regional_cluster": se_reg,
        "first_stage_f_hom": float(f_fs_hom),
        "first_stage_f_ehw": float(f_fs_ehw),
        "first_stage_f_cluster": f_fs_reg,
    }

    # 3. GPSS (2020) exact Rotemberg weights, industry beta_k, F_k, LOO & overid diagnostics.
    tilde_s = sqrt_e[:, None] * shares
    tilde_s_p = tilde_s - q_w @ (q_w.T @ tilde_s)
    s_p = tilde_s_p / sqrt_e[:, None]

    fs_cov = tilde_s_p.T @ tilde_x_p
    rf_cov = tilde_s_p.T @ tilde_y_p
    alpha_w = (shocks * fs_cov) / bx

    s_k_norm_sq = np.sum(tilde_s_p * tilde_s_p, axis=0)
    s_k_norm = np.sqrt(s_k_norm_sq)
    norm_tilde_x = math.sqrt(xx)
    tau_fs = (np.finfo(np.float64).eps ** 0.75) * s_k_norm * norm_tilde_x
    defined_mask = np.abs(fs_cov) > tau_fs
    beta_k = np.full(n_shocks, np.nan, dtype=np.float64)
    beta_k[defined_mask] = rf_cov[defined_mask] / fs_cov[defined_mask]

    df_loc = n_loc - control_rank - 1
    df_ratio_inv = df_loc / n_loc if df_loc >= 1 else 0.0
    phi_ehw = n_loc / df_loc if df_loc >= 1 else 1.0
    z_crit = float(stats.norm.ppf(1.0 - 0.5 * alpha))

    # Vectorized per-industry EHW first-stage F_k.
    phi_k = np.divide(fs_cov, s_k_norm_sq, out=np.zeros_like(fs_cov), where=s_k_norm_sq > 0.0)
    v_k = x_p[:, None] - s_p * phi_k[None, :]
    ehw_den = np.sum((e[:, None] * s_p * v_k) ** 2, axis=0)
    f_k_ehw = np.divide(
        df_ratio_inv * (fs_cov ** 2),
        ehw_den,
        out=np.zeros_like(fs_cov),
        where=(s_k_norm_sq > 0.0) & (ehw_den > 0.0),
    )

    alpha_sum = float(np.sum(alpha_w))
    weighted_beta_sum = float(np.sum(alpha_w[defined_mask] * beta_k[defined_mask]))
    decomposition_error = abs(weighted_beta_sum - beta_ssiv)
    pos_mask = alpha_w > 0.0
    neg_mask = alpha_w < 0.0
    positive_weight_sum = float(np.sum(alpha_w[pos_mask]))
    negative_weight_sum = float(np.sum(alpha_w[neg_mask]))
    negative_weight_count = int(np.sum(neg_mask))
    undefined_beta_count = int(np.sum(~defined_mask))
    l1_weight_norm = float(np.sum(np.abs(alpha_w)))
    hhi_alpha = float(np.dot(alpha_w, alpha_w))
    eff_rot_ind = 1.0 / hhi_alpha if hhi_alpha > 0.0 else 0.0

    top_m = min(top_k, n_shocks)
    # Descending alpha_k, tie-break by ascending index.
    top_indices = np.lexsort((np.arange(n_shocks), -alpha_w))[:top_m]
    top_k_weight_sum = float(np.sum(alpha_w[top_indices]))
    top_industries = [
        {
            "index": int(k),
            "name": industry_names[k],
            "alpha_k": float(alpha_w[k]),
            "beta_k": float(beta_k[k]) if defined_mask[k] else None,
            "shock_g_k": float(shocks[k]),
            "first_stage_f_ehw": float(f_k_ehw[k]),
        }
        for k in top_indices
    ]

    bartik_ar_ci = _single_iv_ar_ci(e, b_p, y_p, x_p, phi_ehw, z_crit)

    # Leave-one-out on top-k industries.
    loo_rows = [
        {
            "excluded_index": int(k),
            "alpha_k": float(alpha_w[k]),
            "beta_loo": float((by - shocks[k] * rf_cov[k]) / (bx - shocks[k] * fs_cov[k])),
            "delta_beta": float((by - shocks[k] * rf_cov[k]) / (bx - shocks[k] * fs_cov[k]) - beta_ssiv),
        }
        for k in top_indices
    ]

    # Overidentification diagnostics using full orthonormalized share basis Q_S.
    overid_res: dict[str, Any] | None = None
    q_s, r_s = _rank_qr_basis(tilde_s_p)
    df_rem = n_loc - control_rank - r_s
    if r_s >= 2 and df_rem >= 1:
        m_y = q_s.T @ tilde_y_p
        m_x = q_s.T @ tilde_x_p
        b2 = np.array([[float(np.dot(m_y, m_y)), float(np.dot(m_y, m_x))], [float(np.dot(m_y, m_x)), float(np.dot(m_x, m_x))]])
        u2 = np.array([[float(np.dot(tilde_y_p, tilde_y_p)), float(np.dot(tilde_y_p, tilde_x_p))], [float(np.dot(tilde_y_p, tilde_x_p)), xx]])
        a2 = u2 - b2
        a2[0, 0] = max(0.0, a2[0, 0])
        a2[1, 1] = max(0.0, a2[1, 1])

        beta_2sls_shares = float(b2[0, 1] / b2[1, 1])

        def _k_class(kappa: float) -> float:
            omk = 1.0 - kappa
            return float((b2[0, 1] + omk * a2[0, 1]) / (b2[1, 1] + omk * a2[1, 1]))

        eigvals = linalg.eigvalsh(b2, a2)
        kappa_liml = float(1.0 + max(0.0, eigvals[0]))
        beta_liml = _k_class(kappa_liml)
        beta_fuller_1 = _k_class(kappa_liml - 1.0 / df_rem)
        beta_fuller_4 = _k_class(kappa_liml - 4.0 / df_rem)

        tilde_u_2sls = tilde_y_p - beta_2sls_shares * tilde_x_p
        q_u = q_s.T @ tilde_u_2sls
        overid_df = r_s - 1
        sargan_stat = float(n_loc * float(np.dot(q_u, q_u)) / float(np.dot(tilde_u_2sls, tilde_u_2sls)))
        sargan_p = float(stats.chi2.sf(sargan_stat, overid_df))

        # Two-step optimal GMM and Hansen J via BLAS symmetric product Sigma_m = Q_S^T diag(u^2) Q_S.
        weighted_q = q_s * tilde_u_2sls[:, None]
        sigma_m = weighted_q.T @ weighted_q
        c_fac, lower = linalg.cho_factor(sigma_m, check_finite=False)
        w_x = linalg.cho_solve((c_fac, lower), m_x, check_finite=False)
        w_y = linalg.cho_solve((c_fac, lower), m_y, check_finite=False)
        beta_gmm2 = float(np.dot(m_x, w_y) / np.dot(m_x, w_x))
        m_bar = m_y - beta_gmm2 * m_x
        inv_m_bar = w_y - beta_gmm2 * w_x
        hansen_j_stat = float(max(0.0, float(np.dot(m_bar, inv_m_bar))))
        hansen_j_p = float(stats.chi2.sf(hansen_j_stat, overid_df))

        pos_fin = pos_mask & defined_mask & np.isfinite(beta_k)
        if np.sum(pos_fin) >= 2:
            _, bk_var = _weighted_mean_var(beta_k[pos_fin], alpha_w[pos_fin])
            beta_k_wsd = math.sqrt(max(0.0, bk_var))
        else:
            beta_k_wsd = 0.0

        overid_res = {
            "share_rank": r_s,
            "overid_df": overid_df,
            "beta_2sls_shares": beta_2sls_shares,
            "beta_liml": beta_liml,
            "kappa_liml": kappa_liml,
            "beta_fuller_1": beta_fuller_1,
            "beta_fuller_4": beta_fuller_4,
            "beta_gmm2": beta_gmm2,
            "sargan_stat": sargan_stat,
            "sargan_p_value": sargan_p,
            "hansen_j_stat": hansen_j_stat,
            "hansen_j_p_value": hansen_j_p,
            "beta_k_weighted_sd": float(beta_k_wsd),
        }

    rotemberg_res: dict[str, Any] = {
        "beta_bartik": float(beta_ssiv),
        "alpha_sum": alpha_sum,
        "weighted_beta_sum": weighted_beta_sum,
        "decomposition_error": decomposition_error,
        "positive_weight_sum": positive_weight_sum,
        "negative_weight_sum": negative_weight_sum,
        "negative_weight_count": negative_weight_count,
        "undefined_beta_count": undefined_beta_count,
        "l1_weight_norm": l1_weight_norm,
        "hhi_alpha": hhi_alpha,
        "effective_rotemberg_industries": float(eff_rot_ind),
        "top_k_weight_sum": top_k_weight_sum,
        "bartik_ar_ci": bartik_ar_ci,
        "top_industries": top_industries,
        "overid": overid_res,
    }
    if include_vectors:
        rotemberg_res["alpha_weights"] = [float(v) for v in alpha_w]
        rotemberg_res["beta_k"] = [float(v) if defined_mask[i] else None for i, v in enumerate(beta_k)]

    # 4. BHJ (2022) exposure-weighted shock-level SSIV (`ssaggregate`).
    s_all = shares.T @ e
    active_mask = s_all > 0.0
    s_k = s_all[active_mask]
    s_tilde = s_k / float(np.sum(s_k))
    k_active = int(s_k.size)

    y_bar = (shares.T @ (e * y_p))[active_mask] / s_k
    x_bar = (shares.T @ (e * x_p))[active_mask] / s_k
    g_act = shocks[active_mask]
    sc_act = shock_clusters[active_mask] if shock_clusters is not None else None

    # Shock-level control projection Q = [1] weighted by sqrt(s_k).
    sqrt_s = np.sqrt(s_k)
    q_s_ctrl, r_q = _rank_qr_basis(sqrt_s[:, None])

    def _resid_shock(vec: np.ndarray) -> np.ndarray:
        tv = sqrt_s * vec
        return (tv - q_s_ctrl @ (q_s_ctrl.T @ tv)) / sqrt_s

    g_tilde = _resid_shock(g_act)
    y_tilde = _resid_shock(y_bar)
    x_tilde = _resid_shock(x_bar)

    num_gy = float(np.dot(s_k * g_tilde, y_tilde))
    den_gx = float(np.dot(s_k * g_tilde, x_tilde))
    gg = float(np.dot(s_k * g_tilde, g_tilde))
    beta_bhj = num_gy / den_gx
    r_shock = y_tilde - beta_bhj * x_tilde

    iv_scores = s_k * g_tilde * r_shock
    if sc_act is not None:
        iv_meat_vec = _cluster_sum(iv_scores, sc_act)
        n_cl_bhj = int(iv_meat_vec.size)
        s_cl = _cluster_sum(s_tilde, sc_act)
        hhi_cluster = float(np.dot(s_cl, s_cl))
        max_cluster_share = float(np.max(s_cl))
    else:
        iv_meat_vec = iv_scores
        n_cl_bhj = k_active
        hhi_cluster = float(np.dot(s_tilde, s_tilde))
        max_cluster_share = float(np.max(s_tilde))

    hhi_shock = float(np.dot(s_tilde, s_tilde))
    n_eff_shock = 1.0 / hhi_shock
    n_eff_cluster = 1.0 / hhi_cluster
    max_shock_share = float(np.max(s_tilde))

    iv_meat = float(np.dot(iv_meat_vec, iv_meat_vec))
    se_bhj_hc0 = math.sqrt(max(0.0, iv_meat)) / abs(den_gx)
    phi_hc1 = k_active / (k_active - r_q - 1.0)
    se_bhj_hc1 = math.sqrt(max(0.0, phi_hc1 * iv_meat)) / abs(den_gx)

    t_bhj = (beta_bhj - beta0) / se_bhj_hc0
    p_bhj = float(2.0 * stats.norm.sf(abs(t_bhj)))
    ci_bhj = {"type": "bounded", "lower": float(beta_bhj - z_crit * se_bhj_hc0), "upper": float(beta_bhj + z_crit * se_bhj_hc0)}

    fs_coef = den_gx / gg
    fs_scores = s_k * g_tilde * (x_tilde - fs_coef * g_tilde)
    fs_meat_vec = _cluster_sum(fs_scores, sc_act) if sc_act is not None else fs_scores
    fs_se = math.sqrt(max(0.0, float(np.dot(fs_meat_vec, fs_meat_vec)))) / gg
    fs_f_kp = (fs_coef / fs_se) ** 2

    rf_coef = num_gy / gg
    rf_scores = s_k * g_tilde * (y_tilde - rf_coef * g_tilde)
    rf_meat_vec = _cluster_sum(rf_scores, sc_act) if sc_act is not None else rf_scores
    rf_se = math.sqrt(max(0.0, float(np.dot(rf_meat_vec, rf_meat_vec)))) / gg

    g_wmean, g_wvar = _weighted_mean_var(g_act, s_tilde)
    g_resid_sd = math.sqrt(max(0.0, float(np.dot(s_tilde, g_tilde * g_tilde))))
    g_iqr = _weighted_quantile_step(g_act, s_tilde, 0.75) - _weighted_quantile_step(g_act, s_tilde, 0.25)

    between_r2: float | None = None
    if sc_act is not None:
        if g_wvar > 0.0:
            c_w = _cluster_sum(s_tilde, sc_act)
            c_g = _cluster_sum(s_tilde * g_act, sc_act) / c_w
            b_var = float(np.dot(c_w, (c_g - g_wmean) ** 2))
            between_r2 = float(np.clip(b_var / g_wvar, 0.0, 1.0))
        else:
            between_r2 = 0.0

    _, share_sum_var = _weighted_mean_var(share_sums, e)

    bhj_res = {
        "beta_bhj": float(beta_bhj),
        "se_bhj": float(se_bhj_hc0),
        "t_stat": float(t_bhj),
        "p_value": p_bhj,
        "ci": ci_bhj,
        "first_stage_coef": float(fs_coef),
        "first_stage_se": float(fs_se),
        "first_stage_f_kp": float(fs_f_kp),
        "reduced_form_coef": float(rf_coef),
        "reduced_form_se": float(rf_se),
        "shock_control_rank": r_q,
        "k_active": k_active,
        "hhi_shock": hhi_shock,
        "n_eff_shock": float(n_eff_shock),
        "max_shock_share": max_shock_share,
        "n_clusters": n_cl_bhj,
        "hhi_cluster": hhi_cluster,
        "n_eff_cluster": float(n_eff_cluster),
        "max_cluster_share": max_cluster_share,
        "share_sum_min": float(np.min(share_sums)),
        "share_sum_max": float(np.max(share_sums)),
        "share_sum_sd": math.sqrt(max(0.0, share_sum_var)),
        "share_sum_in_controls": share_sum_in_controls,
        "parity_diff_vs_ssiv": float(abs(beta_bhj - beta_ssiv)),
        "shock_summary": {
            "weighted_mean": float(g_wmean),
            "weighted_sd": math.sqrt(max(0.0, g_wvar)),
            "residualized_sd": float(g_resid_sd),
            "weighted_iqr": float(g_iqr),
            "min": float(np.min(g_act)),
            "max": float(np.max(g_act)),
            "between_cluster_r2": between_r2,
        },
    }

    # 5. AKM and AKM0 (2019): Projected shock recovery (ShiftShareSE parity) + Observed (BHJ-aligned).
    # Use LAPACK dgelsy (column-pivoted QR / complete orthogonal factorization), matching Rust's QR+SVD solver.
    g_proj, _, _, _ = linalg.lstsq(
        tilde_s,
        tilde_b_p,
        cond=max(n_loc, n_shocks) * np.finfo(np.float64).eps,
        lapack_driver="gelsy",
    )
    akm_proj = _akm_from_shocks(
        g_proj, e, shares, y_p, x_p, b_p, by, bx, beta_ssiv, resid,
        shock_clusters, region_clusters, control_rank, alpha=alpha, beta0=beta0,
    )

    g_obs_full = np.zeros(n_shocks, dtype=np.float64)
    g_obs_full[active_mask] = g_tilde
    akm_obs = _akm_from_shocks(
        g_obs_full, e, shares, y_p, x_p, b_p, by, bx, beta_ssiv, resid,
        shock_clusters, region_clusters, control_rank, alpha=alpha, beta0=beta0,
    )

    return {
        "n_locations": n_loc,
        "n_shocks": n_shocks,
        "control_rank": control_rank,
        "beta_ssiv": float(beta_ssiv),
        "se_ehw": float(se_ehw),
        "alpha_sum": alpha_sum,
        "decomposition_error": decomposition_error,
        "beta_bhj": float(beta_bhj),
        "se_bhj": float(se_bhj_hc0),
        "se_bhj_hc1": float(se_bhj_hc1),
        "n_eff_shock": float(n_eff_shock),
        "first_stage_f_kp": float(fs_f_kp),
        "se_akm": akm_proj["se_akm"],
        "se_akm_observed": akm_obs["se_akm"],
        "se_akm0_effective": akm_proj["se_akm0_effective"],
        "first_stage_f_akm": akm_proj["first_stage_f_akm"],
        "ssiv": ssiv_res,
        "rotemberg": rotemberg_res,
        "leave_one_out_top_k": loo_rows,
        "bhj": bhj_res,
        "akm": akm_proj,
        "akm_observed": akm_obs,
    }


def benchmark_csv(path: Path, runs: int, include_vectors: bool = True) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    data = load_wide_shift_share_csv(path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    t_cold0 = time.perf_counter()
    result = estimate_full_suite(data, include_vectors=include_vectors)
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0

    warm_runs_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        result = estimate_full_suite(data, include_vectors=include_vectors)
        warm_runs_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(warm_runs_ms))
    result["timing"] = {
        "load_ms": float(load_ms),
        "cold_ms": float(cold_ms),
        "end_to_end_cold_ms": float(load_ms + cold_ms),
        "warm_runs_ms": [float(v) for v in warm_runs_ms],
        "median_ms": median_ms,
        "min_ms": float(min(warm_runs_ms)),
        "max_ms": float(max(warm_runs_ms)),
        "mean_ms": float(np.mean(warm_runs_ms)),
        "runs": runs,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent NumPy/SciPy reference oracle & benchmark for bartik-rs.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "python_results.json")
    parser.add_argument("--runs", type=int, default=3, help="Number of warm benchmark runs per dataset.")
    parser.add_argument("--no-vectors", action="store_true", help="Omit full alpha_k/beta_k vectors from JSON.")
    args = parser.parse_args()

    datasets = {}
    for name in ("parity", "scale"):
        csv_path = args.data_dir / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path} (run generate_data.py first)")
        datasets[name] = benchmark_csv(csv_path, runs=args.runs, include_vectors=not args.no_vectors)

    scale_ms_median = float(datasets["scale"]["timing"]["median_ms"])
    payload = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "cpu_count": os.cpu_count(),
        "blas_threads_env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
        "peak_rss_mb": _peak_rss_mb(),
        "scale_ms_median": scale_ms_median,
        "datasets": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Emit compact stdout summary when invoked directly.
    compact = {
        "output": str(args.output),
        "peak_rss_mb": payload["peak_rss_mb"],
        "parity_median_ms": datasets["parity"]["timing"]["median_ms"],
        "scale_median_ms": scale_ms_median,
        "scale_ms_median": scale_ms_median,
        "parity_beta_ssiv": datasets["parity"]["beta_ssiv"],
        "scale_beta_ssiv": datasets["scale"]["beta_ssiv"],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
