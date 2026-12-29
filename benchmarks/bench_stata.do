*! bench_stata.do — Independent StataNow 19.5 SE reference oracle & benchmark for bartik-rs.
*! Implements from primary econometric definitions (docs/MATH_SPEC.md & benchmarks/bench_python.py):
*!   - Weighted FWL shift-share 2SLS / OLS / RF & conventional SEs (via ivregress 2sls + regress + Mata)
*!   - Goldsmith-Pinkham, Sorkin & Swift (2020, AER) exact Rotemberg weights, beta_k, F_k, AR CI,
*!     leave-one-out, and full-share overidentification (2SLS, LIML, Fuller(1,4), 2-step GMM, Sargan, Hansen J)
*!   - Borusyak, Hull & Jaravel (2022, REStud) ssaggregate shock-level IV, HC0/HC1 SEs, F_KP, N_eff
*!   - Adao, Kolesar & Morales (2019, QJE) AKM and AKM0 (projected & observed) with 4-case quadratic CIs

clear all
set more off
set seed 42
set type double
timer clear

* ---------------------------------------------------------------------------
* Mata Numerical & Econometric Reference Suite
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

real colvector bartik_cluster_sum(real colvector v, real colvector cid)
{
    real colvector u, out
    real scalar i, n_c

    u = uniqrows(cid)
    n_c = rows(u)
    out = J(n_c, 1, 0)
    for (i = 1; i <= n_c; i++) {
        out[i] = quadsum(select(v, cid :== u[i]))
    }
    return(out)
}

real rowvector bartik_weighted_mean_var(real colvector v, real colvector w)
{
    real scalar w_sum, mean_v, var_v
    real colvector diff

    w_sum = quadsum(w)
    mean_v = quadcross(v, w) / w_sum
    diff = v :- mean_v
    var_v = quadcross(w, diff :* diff) / w_sum
    return((mean_v, var_v))
}

real scalar bartik_weighted_quantile_step(real colvector v, real colvector w, real scalar q)
{
    real matrix M
    real colvector sv, sw, cum
    real scalar n, target, idx, i

    n = rows(v)
    M = (v, (1::n), w)
    M = sort(M, (1, 2))
    sv = M[, 1]
    sw = M[, 3]
    cum = runningsum(sw)
    target = q * quadsum(sw)
    idx = n
    for (i = 1; i <= n; i++) {
        if (cum[i] >= target) {
            idx = i
            break
        }
    }
    return(sv[idx])
}

void bartik_rank_qr_basis(real matrix A, real matrix Q_out, real scalar rank_out)
{
    real scalar m, n, tol
    real matrix Q, R
    real colvector p, diag_r

    m = rows(A)
    n = cols(A)
    if (n == 0) {
        Q_out = J(m, 0, 0)
        rank_out = 0
        return
    }
    qrdp(A, Q = ., R = ., p = .)
    diag_r = abs(diagonal(R))
    if (rows(diag_r) == 0 || max(diag_r) == 0) {
        Q_out = J(m, 0, 0)
        rank_out = 0
        return
    }
    tol = max((m, n)) * epsilon(1) * max(diag_r)
    rank_out = sum(diag_r :> tol)
    if (rank_out > 0) {
        Q_out = Q[, 1::rank_out]
    }
    else {
        Q_out = J(m, 0, 0)
    }
}

real colvector bartik_pinv_solve(real matrix A, real colvector b)
{
    real matrix Q, R, U, Vt, V, Ut
    real colvector p, diag_r, y, x, s, sinv
    real scalar m, n, tol, smax

    m = rows(A)
    n = cols(A)
    if (m >= n) {
        // Fast pivoted QR when full column rank, matching Rust qr_pivoted_col_major & SciPy dgelsy.
        qrdp(A, Q = ., R = ., p = .)
        diag_r = abs(diagonal(R))
        if (rows(diag_r) == n && max(diag_r) > 0) {
            tol = max((m, n)) * epsilon(1) * max(diag_r)
            if (min(diag_r) > tol) {
                y = solveupper(R[1::n, 1::n], (Q[, 1::n])' * b)
                x = J(n, 1, 0)
                x[p] = y
                return(x)
            }
        }
        svd(A, U = ., s = ., Vt = .)
        if (rows(s) == 0) return(J(n, 1, 0))
        smax = max(s)
        if (smax == 0) return(J(n, 1, 0))
        tol = max((m, n)) * epsilon(1) * smax
        sinv = (s :> tol) :/ (s :+ (s :<= tol))
        return(Vt' * (sinv :* (U' * b)))
    }
    else {
        svd(A', V = ., s = ., Ut = .)
        if (rows(s) == 0) return(J(n, 1, 0))
        smax = max(s)
        if (smax == 0) return(J(n, 1, 0))
        tol = max((m, n)) * epsilon(1) * smax
        sinv = (s :> tol) :/ (s :+ (s :<= tol))
        return(V * (sinv :* (Ut * b)))
    }
}

// Returns rowvector (type_code, v1, v2):
//   1 = bounded [v1, v2]
//   2 = two_rays (-inf, v1] U [v2, +inf)
//   3 = whole_line
//   4 = half_line_lower [v1, +inf)
//   5 = half_line_upper (-inf, v2]
//   6 = empty
real rowvector bartik_solve_quadratic_ci(real scalar a, real scalar b, real scalar c, real scalar delta)
{
    real scalar scale, eps, disc_scale, root, sqrt_d, q, r1, r2

    scale = max((abs(a), abs(b), abs(c)))
    if (scale == 0) return((3, ., .))
    eps = epsilon(1)
    if (abs(a) <= 1e-14 * scale) {
        if (abs(b) <= 1e-14 * scale) {
            if (c <= 0) return((3, ., .))
            return((6, ., .))
        }
        root = c / (2 * b)
        if (b > 0) return((4, root, .))
        return((5, ., root))
    }
    disc_scale = b * b + abs(a * c)
    if (a > 0) {
        if (delta < 0) {
            if (delta >= -1e-12 * disc_scale) {
                return((1, b / a, b / a))
            }
            return((6, ., .))
        }
        sqrt_d = sqrt(delta)
        if (b != 0) {
            q = b + (b > 0 ? sqrt_d : -sqrt_d)
            r1 = q / a
            r2 = c / q
        }
        else {
            r1 = -sqrt_d / a
            r2 = sqrt_d / a
        }
        return((1, min((r1, r2)), max((r1, r2))))
    }
    if (delta <= eps * disc_scale) {
        return((3, ., .))
    }
    sqrt_d = sqrt(delta)
    if (b != 0) {
        q = b + (b > 0 ? sqrt_d : -sqrt_d)
        r1 = q / a
        r2 = c / q
    }
    else {
        r1 = sqrt_d / a
        r2 = -sqrt_d / a
    }
    return((2, min((r1, r2)), max((r1, r2))))
}

real scalar bartik_effective_se(real rowvector ci, real scalar z_crit)
{
    if (ci[1] == 1) return((ci[3] - ci[2]) / (2 * z_crit))
    if (ci[1] == 6) return(0)
    return(.)
}

real rowvector bartik_single_iv_ar_ci(
    real colvector e,
    real colvector z_perp,
    real colvector y_perp,
    real colvector x_perp,
    real scalar phi_ehw,
    real scalar z_crit
)
{
    real colvector ez, ay, ax, d, r
    real scalar n_y, n_x, m_yy, m_yx, m_xx, z2, a, b, c, ratio, cauchy_gap, b_hat, m_hat, delta

    ez = e :* z_perp
    ay = ez :* y_perp
    ax = ez :* x_perp
    n_y = quadsum(ay)
    n_x = quadsum(ax)
    m_yy = phi_ehw * quadcross(ay, ay)
    m_yx = phi_ehw * quadcross(ay, ax)
    m_xx = phi_ehw * quadcross(ax, ax)
    z2 = z_crit * z_crit
    a = n_x * n_x - z2 * m_xx
    b = n_x * n_y - z2 * m_yx
    c = n_y * n_y - z2 * m_yy

    if (m_xx > 0) {
        ratio = m_yx / m_xx
        d = ay - ratio * ax
        cauchy_gap = max((0, m_xx * phi_ehw * quadcross(d, d)))
    }
    else {
        cauchy_gap = 0
    }

    r = n_x * ay - n_y * ax
    m_hat = phi_ehw * quadcross(r, r)
    delta = z2 * (m_hat - z2 * cauchy_gap)
    return(bartik_solve_quadratic_ci(a, b, c, delta))
}

real rowvector bartik_conventional_ses(
    real colvector e,
    real colvector z_perp,
    real colvector resid,
    real scalar denom,
    real colvector region_clusters,
    real scalar has_reg_cl,
    real scalar n_loc,
    real scalar control_rank
)
{
    real scalar denom_abs, e_u2, e_z2, se_hom, se_ehw, se_reg, n_cl, df_loc, phi_cr
    real colvector ez, scores, cl_scores

    denom_abs = abs(denom)
    ez = e :* z_perp
    e_u2 = quadcross(e, resid :* resid)
    e_z2 = quadcross(e, z_perp :* z_perp)
    scores = ez :* resid
    // Exact WLS ([aw=w]) HC0 homoskedastic SE matching Stata ivregress 2sls [aw=weight] & bartik-core.
    se_hom = sqrt(max((0, (1 / n_loc) * e_u2 * e_z2))) / denom_abs
    se_ehw = sqrt(max((0, quadcross(scores, scores)))) / denom_abs
    se_reg = .
    if (has_reg_cl) {
        cl_scores = bartik_cluster_sum(scores, region_clusters)
        n_cl = rows(cl_scores)
        df_loc = n_loc - control_rank - 1
        phi_cr = (n_cl / (n_cl - 1)) * ((n_loc - 1) / df_loc)
        se_reg = sqrt(max((0, phi_cr * quadcross(cl_scores, cl_scores)))) / denom_abs
    }
    return((se_hom, se_ehw, se_reg))
}

void bartik_compute_akm_block(
    string scalar out_prefix,
    real colvector g_ddot,
    real colvector e,
    real matrix shares,
    real colvector y_p,
    real colvector x_p,
    real colvector b_p,
    real scalar n_y,
    real scalar n_x,
    real scalar beta_hat,
    real colvector u_hat,
    real colvector shock_clusters,
    real scalar has_sc,
    real colvector region_clusters,
    real scalar has_rc,
    real scalar control_rank,
    real scalar alpha,
    real scalar beta0
)
{
    real scalar n_loc, n_cl, m_yy, m_yx, m_xx, m_akm
    real scalar se_akm, t_stat_akm, p_value_akm, z_crit
    real scalar ratio, m_beta0, sqrt_m0, akm0_se_at_beta0, akm0_t, akm0_p
    real scalar first_stage_f_akm, z2, qa, qb, qc, cauchy_gap, delta, se_akm0_eff
    real colvector r_y, r_x, r_hat, a_y, a_x, a_hat, d
    real rowvector ci_akm, ci_akm0, conv_ses

    n_loc = rows(y_p)
    r_y = shares' * (e :* y_p)
    r_x = shares' * (e :* x_p)
    r_hat = shares' * (e :* u_hat)

    if (has_sc) {
        a_y = bartik_cluster_sum(g_ddot :* r_y, shock_clusters)
        a_x = bartik_cluster_sum(g_ddot :* r_x, shock_clusters)
        a_hat = bartik_cluster_sum(g_ddot :* r_hat, shock_clusters)
    }
    else {
        a_y = g_ddot :* r_y
        a_x = g_ddot :* r_x
        a_hat = g_ddot :* r_hat
    }

    n_cl = rows(a_hat)
    m_yy = quadcross(a_y, a_y)
    m_yx = quadcross(a_y, a_x)
    m_xx = quadcross(a_x, a_x)
    m_akm = quadcross(a_hat, a_hat)

    se_akm = sqrt(max((0, m_akm))) / abs(n_x)
    if (se_akm > 0) {
        t_stat_akm = (beta_hat - beta0) / se_akm
        p_value_akm = 2 * normal(-abs(t_stat_akm))
    }
    else {
        t_stat_akm = (beta_hat == beta0 ? 0 : .)
        p_value_akm = (beta_hat == beta0 ? 1 : 0)
    }
    z_crit = invnormal(1 - 0.5 * alpha)
    ci_akm = (1, beta_hat - z_crit * se_akm, beta_hat + z_crit * se_akm)

    if (m_xx > 0) {
        ratio = m_yx / m_xx
        m_beta0 = max((0, max((0, m_yy - ratio * m_yx)) + m_xx * (beta0 - ratio)^2))
    }
    else {
        m_beta0 = max((0, m_yy - 2 * beta0 * m_yx))
    }
    sqrt_m0 = sqrt(m_beta0)
    akm0_se_at_beta0 = sqrt_m0 / abs(n_x)
    akm0_t = (sqrt_m0 > 0 ? (n_y - beta0 * n_x) / sqrt_m0 : 0)
    akm0_p = 2 * normal(-abs(akm0_t))

    first_stage_f_akm = (m_xx > 0 ? (n_x * n_x) / m_xx : .)
    z2 = z_crit * z_crit
    qa = n_x * n_x - z2 * m_xx
    qb = n_x * n_y - z2 * m_yx
    qc = n_y * n_y - z2 * m_yy
    if (m_xx > 0) {
        ratio = m_yx / m_xx
        d = a_y - ratio * a_x
        cauchy_gap = max((0, m_xx * quadcross(d, d)))
    }
    else {
        cauchy_gap = 0
    }
    delta = z2 * (n_x * n_x * m_akm - z2 * cauchy_gap)
    ci_akm0 = bartik_solve_quadratic_ci(qa, qb, qc, delta)
    se_akm0_eff = bartik_effective_se(ci_akm0, z_crit)

    conv_ses = bartik_conventional_ses(e, b_p, u_hat, n_x, region_clusters, has_rc, n_loc, control_rank)

    st_numscalar(out_prefix + "_beta_hat", beta_hat)
    st_numscalar(out_prefix + "_se_akm", se_akm)
    st_numscalar(out_prefix + "_t_stat_akm", t_stat_akm)
    st_numscalar(out_prefix + "_p_value_akm", p_value_akm)
    st_matrix(out_prefix + "_ci_akm", ci_akm)
    st_numscalar(out_prefix + "_se_akm0_effective", se_akm0_eff)
    st_numscalar(out_prefix + "_akm0_se_at_beta0", akm0_se_at_beta0)
    st_numscalar(out_prefix + "_akm0_t_stat", akm0_t)
    st_numscalar(out_prefix + "_akm0_p_value", akm0_p)
    st_matrix(out_prefix + "_ci_akm0", ci_akm0)
    st_numscalar(out_prefix + "_first_stage_f_akm", first_stage_f_akm)
    st_matrix(out_prefix + "_quadratic_coeffs", (qa, qb, qc))
    st_numscalar(out_prefix + "_discriminant", delta)
    st_numscalar(out_prefix + "_n_sector_clusters", n_cl)
    st_numscalar(out_prefix + "_se_ehw", conv_ses[2])
    st_numscalar(out_prefix + "_se_homoskedastic", conv_ses[1])
    st_numscalar(out_prefix + "_se_regional_cluster", conv_ses[3])
}

void bartik_extract_metadata(string scalar s_pattern)
{
    string colvector rt_low
    real colvector idx_g, idx_sc
    real matrix G, SC

    rt_low = strlower(strtrim(st_sdata(., "row_type")))
    idx_g = selectindex(rt_low :== "shock" :| rt_low :== "shocks" :| rt_low :== "g" :| rt_low :== "__shock__")
    idx_sc = selectindex(rt_low :== "shock_cluster" :| rt_low :== "shock_clusters" :| rt_low :== "cluster" :| rt_low :== "__shock_cluster__")
    if (rows(idx_g) == 0) {
        _error(3498, "No shock row found in CSV")
    }
    G = st_data(idx_g[1], tokens(s_pattern))'
    st_matrix("_bartik_g", G)
    if (rows(idx_sc) > 0) {
        SC = st_data(idx_sc[1], tokens(s_pattern))'
        st_matrix("_bartik_sc", SC)
        st_numscalar("_bartik_has_sc", 1)
    }
    else {
        st_numscalar("_bartik_has_sc", 0)
    }
}

void bartik_prepare_b_iv(string scalar s_pattern)
{
    real matrix S
    real colvector g, b

    S = st_data(., tokens(s_pattern))
    g = st_matrix("_bartik_g")
    b = S * g
    st_store(., "b_iv", b)
}

void bartik_estimate_suite(
    string scalar prefix,
    string scalar w_pattern,
    string scalar s_pattern,
    real scalar alpha,
    real scalar beta0,
    real scalar top_k,
    real scalar include_vectors,
    real scalar verify_native
)
{
    real colvector y, x, w, e, sqrt_e, reg_cl, g, sc, bartik
    real colvector tilde_y, tilde_x, tilde_b, tilde_y_p, tilde_x_p, tilde_b_p
    real colvector y_p, x_p, b_p, share_sums, tilde_s_sum, s_sum_perp
    real colvector resid, v_fs, fs_cov, rf_cov, alpha_w, s_k_norm_sq, s_k_norm
    real colvector defined_mask, beta_k, phi_k, ehw_den, f_k_ehw, pos_mask, neg_mask
    real colvector sorted_ord, top_idx, m_y, m_x, tilde_u_2sls, q_u, w_x, w_y, m_bar, inv_m_bar
    real colvector s_all, active_mask, active_idx, s_k, s_tilde, y_bar, x_bar, g_act, sc_act
    real colvector sqrt_s, g_tilde, y_tilde, x_tilde, r_shock, iv_scores, iv_meat_vec, s_cl
    real colvector fs_scores, fs_meat_vec, rf_scores, rf_meat_vec, c_w, c_g
    real colvector g_proj, g_obs_full
    real matrix W_ctrl, S, W_full, tilde_W, q_w, tilde_S, tilde_S_p, s_p, V_k, q_s, weighted_q, Sigma_m, Lm
    real matrix B2, U2, A2, La, invLa, H, q_s_ctrl, order_mat, top_tbl, loo_tbl
    real scalar n_loc, n_shocks, has_w, has_rc, has_sc, control_rank
    real scalar s_sum_norm, share_sum_resid_ratio, share_sum_in_controls
    real scalar bb, xx, by, bx, xy, beta_ssiv, beta_ols, beta_rf, first_stage_pi
    real scalar se_hom, se_ehw, se_reg, se_fs_hom, se_fs_ehw, se_fs_reg, f_fs_hom, f_fs_ehw, f_fs_reg
    real scalar norm_tilde_x, tau_fs, df_loc, df_ratio_inv, phi_ehw, z_crit
    real scalar alpha_sum, weighted_beta_sum, decomposition_error, positive_weight_sum, negative_weight_sum
    real scalar negative_weight_count, undefined_beta_count, l1_weight_norm, hhi_alpha, eff_rot_ind
    real scalar top_m, top_k_weight_sum, r_s, df_rem, beta_2sls_shares, detH, trH, discH, lam_min, kappa_liml
    real scalar omk, beta_liml, beta_fuller_1, beta_fuller_4, overid_df, sargan_stat, sargan_p
    real scalar beta_gmm2, hansen_j_stat, hansen_j_p, beta_k_wsd, has_overid
    real scalar k_active, r_q, num_gy, den_gx, gg, beta_bhj, n_cl_bhj, hhi_cluster, max_cluster_share
    real scalar hhi_shock, n_eff_shock, n_eff_cluster, max_shock_share, iv_meat, se_bhj_hc0, phi_hc1, se_bhj_hc1
    real scalar t_bhj, p_bhj, fs_coef, fs_se, fs_f_kp, rf_coef, rf_se
    real scalar g_wmean, g_wvar, g_resid_sd, g_iqr, between_r2, b_var, share_sum_var
    real scalar i, k_idx, st_b, st_h, st_e, st_rc
    real rowvector conv_iv, conv_fs, ar_ci, ci_bhj, mv_g, mv_ss, mv_bk
    real colvector pos_fin_idx

    y = st_data(., "y")
    x = st_data(., "x")
    n_loc = rows(y)
    if (cols(tokens(w_pattern)) > 0) {
        W_ctrl = st_data(., tokens(w_pattern))
        has_w = 1
    }
    else {
        W_ctrl = J(n_loc, 0, 0)
        has_w = 0
    }
    S = st_data(., tokens(s_pattern))
    n_shocks = cols(S)
    g = st_matrix("_bartik_g")
    has_sc = st_numscalar("_bartik_has_sc")
    sc = (has_sc ? st_matrix("_bartik_sc") : J(n_shocks, 1, 0))

    if (_st_varindex("weight") != .) {
        w = st_data(., "weight")
        e = w / quadsum(w)
    }
    else {
        e = J(n_loc, 1, 1 / n_loc)
    }
    sqrt_e = sqrt(e)

    if (_st_varindex("region_cluster") != .) {
        reg_cl = st_data(., "region_cluster")
        has_rc = 1
    }
    else {
        reg_cl = J(n_loc, 1, 0)
        has_rc = 0
    }

    // 1. Weighted FWL projection M_W via column-pivoted QR on Omega^{1/2} [1, W]
    W_full = (has_w ? (J(n_loc, 1, 1), W_ctrl) : J(n_loc, 1, 1))
    tilde_W = W_full :* sqrt_e
    bartik_rank_qr_basis(tilde_W, q_w = ., control_rank = .)

    bartik = S * g
    tilde_y = y :* sqrt_e
    tilde_x = x :* sqrt_e
    tilde_b = bartik :* sqrt_e

    tilde_y_p = tilde_y - q_w * (q_w' * tilde_y)
    tilde_x_p = tilde_x - q_w * (q_w' * tilde_x)
    tilde_b_p = tilde_b - q_w * (q_w' * tilde_b)

    y_p = tilde_y_p :/ sqrt_e
    x_p = tilde_x_p :/ sqrt_e
    b_p = tilde_b_p :/ sqrt_e

    share_sums = rowsum(S)
    tilde_s_sum = share_sums :* sqrt_e
    s_sum_norm = sqrt(quadcross(tilde_s_sum, tilde_s_sum))
    if (s_sum_norm > 0) {
        s_sum_perp = tilde_s_sum - q_w * (q_w' * tilde_s_sum)
        share_sum_resid_ratio = sqrt(quadcross(s_sum_perp, s_sum_perp)) / s_sum_norm
    }
    else {
        share_sum_resid_ratio = 0
    }
    share_sum_in_controls = (share_sum_resid_ratio <= 1e-10 ? 1 : 0)

    // 2. Baseline location-level SSIV (2SLS), OLS, RF, conventional SEs & first-stage F
    bb = quadcross(tilde_b_p, tilde_b_p)
    xx = quadcross(tilde_x_p, tilde_x_p)
    by = quadcross(tilde_b_p, tilde_y_p)
    bx = quadcross(tilde_b_p, tilde_x_p)
    xy = quadcross(tilde_x_p, tilde_y_p)

    beta_ssiv = by / bx
    beta_ols = xy / xx
    beta_rf = by / bb
    first_stage_pi = bx / bb

    resid = y_p - beta_ssiv * x_p
    conv_iv = bartik_conventional_ses(e, b_p, resid, bx, reg_cl, has_rc, n_loc, control_rank)
    se_hom = conv_iv[1]
    se_ehw = conv_iv[2]
    se_reg = conv_iv[3]

    // Cross-check Stata built-in ivregress 2sls (homoskedastic, robust, and clustered small) against exact FWL Mata
    if (verify_native) {
        st_b = st_numscalar(prefix + "_st_beta_ssiv")
        st_h = st_numscalar(prefix + "_st_se_hom")
        st_e = st_numscalar(prefix + "_st_se_ehw")
        st_rc = st_numscalar(prefix + "_st_se_reg_cl")
        if (abs(beta_ssiv - st_b) > 1e-11) {
            _error(3498, "Stata ivregress 2sls beta mismatch vs Mata FWL")
        }
        if (abs(se_hom - st_h) > 1e-11) {
            _error(3498, "Stata ivregress 2sls homoskedastic [aw=weight] SE mismatch vs Mata")
        }
        if (abs(se_ehw - st_e) > 1e-11) {
            _error(3498, "Stata ivregress vce(robust) SE mismatch vs Mata")
        }
        if (has_rc && abs(se_reg - st_rc) > 1e-11) {
            _error(3498, "Stata ivregress vce(cluster) small SE mismatch vs Mata")
        }
    }

    v_fs = x_p - first_stage_pi * b_p
    conv_fs = bartik_conventional_ses(e, b_p, v_fs, bb, reg_cl, has_rc, n_loc, control_rank)
    se_fs_hom = conv_fs[1]
    se_fs_ehw = conv_fs[2]
    se_fs_reg = conv_fs[3]
    f_fs_hom = (first_stage_pi / se_fs_hom)^2
    f_fs_ehw = (first_stage_pi / se_fs_ehw)^2
    f_fs_reg = (has_rc ? (first_stage_pi / se_fs_reg)^2 : .)

    // 3. GPSS (2020) exact Rotemberg weights, industry beta_k, F_k, LOO & overid diagnostics
    tilde_S = S :* sqrt_e
    tilde_S_p = tilde_S - q_w * (q_w' * tilde_S)
    s_p = tilde_S_p :/ sqrt_e

    fs_cov = tilde_S_p' * tilde_x_p
    rf_cov = tilde_S_p' * tilde_y_p
    alpha_w = (g :* fs_cov) / bx

    s_k_norm_sq = colsum(tilde_S_p :* tilde_S_p)'
    s_k_norm = sqrt(s_k_norm_sq)
    norm_tilde_x = sqrt(xx)
    tau_fs = (epsilon(1)^0.75) * s_k_norm * norm_tilde_x
    defined_mask = abs(fs_cov) :> tau_fs
    beta_k = J(n_shocks, 1, .)
    for (i = 1; i <= n_shocks; i++) {
        if (defined_mask[i]) {
            beta_k[i] = rf_cov[i] / fs_cov[i]
        }
    }

    df_loc = n_loc - control_rank - 1
    df_ratio_inv = (df_loc >= 1 ? df_loc / n_loc : 0)
    phi_ehw = (df_loc >= 1 ? n_loc / df_loc : 1)
    z_crit = invnormal(1 - 0.5 * alpha)

    phi_k = J(n_shocks, 1, 0)
    for (i = 1; i <= n_shocks; i++) {
        if (s_k_norm_sq[i] > 0) phi_k[i] = fs_cov[i] / s_k_norm_sq[i]
    }
    V_k = x_p :- (s_p :* phi_k')
    ehw_den = colsum((e :* s_p :* V_k) :^ 2)'
    f_k_ehw = J(n_shocks, 1, 0)
    for (i = 1; i <= n_shocks; i++) {
        if (s_k_norm_sq[i] > 0 && ehw_den[i] > 0) {
            f_k_ehw[i] = df_ratio_inv * (fs_cov[i]^2) / ehw_den[i]
        }
    }

    alpha_sum = quadsum(alpha_w)
    weighted_beta_sum = quadsum(select(alpha_w :* beta_k, defined_mask))
    decomposition_error = abs(weighted_beta_sum - beta_ssiv)
    pos_mask = alpha_w :> 0
    neg_mask = alpha_w :< 0
    positive_weight_sum = (sum(pos_mask) > 0 ? quadsum(select(alpha_w, pos_mask)) : 0)
    negative_weight_sum = (sum(neg_mask) > 0 ? quadsum(select(alpha_w, neg_mask)) : 0)
    negative_weight_count = sum(neg_mask)
    undefined_beta_count = sum(!defined_mask)
    l1_weight_norm = quadsum(abs(alpha_w))
    hhi_alpha = quadcross(alpha_w, alpha_w)
    eff_rot_ind = (hhi_alpha > 0 ? 1 / hhi_alpha : 0)

    top_m = min((top_k, n_shocks))
    order_mat = (-alpha_w, (1::n_shocks))
    sorted_ord = order(order_mat, (1, 2))
    top_idx = sorted_ord[1::top_m]
    top_k_weight_sum = quadsum(alpha_w[top_idx])

    top_tbl = J(top_m, 5, .)
    loo_tbl = J(top_m, 4, .)
    for (i = 1; i <= top_m; i++) {
        k_idx = top_idx[i]
        top_tbl[i, 1] = k_idx - 1
        top_tbl[i, 2] = alpha_w[k_idx]
        top_tbl[i, 3] = beta_k[k_idx]
        top_tbl[i, 4] = g[k_idx]
        top_tbl[i, 5] = f_k_ehw[k_idx]

        loo_tbl[i, 1] = k_idx - 1
        loo_tbl[i, 2] = alpha_w[k_idx]
        loo_tbl[i, 3] = (by - g[k_idx] * rf_cov[k_idx]) / (bx - g[k_idx] * fs_cov[k_idx])
        loo_tbl[i, 4] = loo_tbl[i, 3] - beta_ssiv
    }

    ar_ci = bartik_single_iv_ar_ci(e, b_p, y_p, x_p, phi_ehw, z_crit)

    // Overidentification diagnostics using full orthonormalized share basis Q_S
    bartik_rank_qr_basis(tilde_S_p, q_s = ., r_s = .)
    df_rem = n_loc - control_rank - r_s
    has_overid = 0
    if (r_s >= 2 && df_rem >= 1) {
        has_overid = 1
        m_y = q_s' * tilde_y_p
        m_x = q_s' * tilde_x_p
        B2 = (quadcross(m_y, m_y), quadcross(m_y, m_x) \ quadcross(m_y, m_x), quadcross(m_x, m_x))
        U2 = (quadcross(tilde_y_p, tilde_y_p), quadcross(tilde_y_p, tilde_x_p) \ quadcross(tilde_y_p, tilde_x_p), xx)
        A2 = U2 - B2
        A2[1, 1] = max((0, A2[1, 1]))
        A2[2, 2] = max((0, A2[2, 2]))

        beta_2sls_shares = B2[1, 2] / B2[2, 2]

        La = cholesky(A2)
        if (!hasmissing(La)) {
            invLa = solvelower(La, I(2))
            H = invLa * B2 * invLa'
            H = 0.5 * (H + H')
            detH = H[1, 1] * H[2, 2] - H[1, 2]^2
            trH = H[1, 1] + H[2, 2]
            discH = max((0, (H[1, 1] - H[2, 2])^2 + 4 * H[1, 2]^2))
            lam_min = (trH + sqrt(discH) > 0 ? (2 * detH) / (trH + sqrt(discH)) : 0)
            kappa_liml = 1 + max((0, lam_min))
            omk = 1 - kappa_liml
            beta_liml = (B2[1, 2] + omk * A2[1, 2]) / (B2[2, 2] + omk * A2[2, 2])
            omk = 1 - (kappa_liml - 1 / df_rem)
            beta_fuller_1 = (B2[1, 2] + omk * A2[1, 2]) / (B2[2, 2] + omk * A2[2, 2])
            omk = 1 - (kappa_liml - 4 / df_rem)
            beta_fuller_4 = (B2[1, 2] + omk * A2[1, 2]) / (B2[2, 2] + omk * A2[2, 2])
        }
        else {
            kappa_liml = .
            beta_liml = .
            beta_fuller_1 = .
            beta_fuller_4 = .
        }

        tilde_u_2sls = tilde_y_p - beta_2sls_shares * tilde_x_p
        q_u = q_s' * tilde_u_2sls
        overid_df = r_s - 1
        sargan_stat = n_loc * quadcross(q_u, q_u) / quadcross(tilde_u_2sls, tilde_u_2sls)
        sargan_p = chi2tail(overid_df, sargan_stat)

        weighted_q = q_s :* tilde_u_2sls
        Sigma_m = cross(weighted_q, weighted_q)
        Lm = cholesky(Sigma_m)
        if (!hasmissing(Lm)) {
            w_x = solveupper(Lm', solvelower(Lm, m_x))
            w_y = solveupper(Lm', solvelower(Lm, m_y))
            beta_gmm2 = quadcross(m_x, w_y) / quadcross(m_x, w_x)
            m_bar = m_y - beta_gmm2 * m_x
            inv_m_bar = w_y - beta_gmm2 * w_x
            hansen_j_stat = max((0, quadcross(m_bar, inv_m_bar)))
            hansen_j_p = chi2tail(overid_df, hansen_j_stat)
        }
        else {
            beta_gmm2 = .
            hansen_j_stat = .
            hansen_j_p = .
        }

        pos_fin_idx = selectindex(pos_mask :& defined_mask)
        if (rows(pos_fin_idx) >= 2) {
            mv_bk = bartik_weighted_mean_var(beta_k[pos_fin_idx], alpha_w[pos_fin_idx])
            beta_k_wsd = sqrt(max((0, mv_bk[2])))
        }
        else {
            beta_k_wsd = 0
        }
    }

    // 4. BHJ (2022) exposure-weighted shock-level SSIV (ssaggregate)
    s_all = S' * e
    active_mask = s_all :> 0
    active_idx = selectindex(active_mask)
    s_k = s_all[active_idx]
    s_tilde = s_k / quadsum(s_k)
    k_active = rows(s_k)

    y_bar = (S' * (e :* y_p))[active_idx] :/ s_k
    x_bar = (S' * (e :* x_p))[active_idx] :/ s_k
    g_act = g[active_idx]
    sc_act = sc[active_idx]

    sqrt_s = sqrt(s_k)
    bartik_rank_qr_basis(sqrt_s, q_s_ctrl = ., r_q = .)

    g_tilde = (sqrt_s :* g_act - q_s_ctrl * (q_s_ctrl' * (sqrt_s :* g_act))) :/ sqrt_s
    y_tilde = (sqrt_s :* y_bar - q_s_ctrl * (q_s_ctrl' * (sqrt_s :* y_bar))) :/ sqrt_s
    x_tilde = (sqrt_s :* x_bar - q_s_ctrl * (q_s_ctrl' * (sqrt_s :* x_bar))) :/ sqrt_s

    num_gy = quadcross(s_k :* g_tilde, y_tilde)
    den_gx = quadcross(s_k :* g_tilde, x_tilde)
    gg = quadcross(s_k :* g_tilde, g_tilde)
    beta_bhj = num_gy / den_gx
    r_shock = y_tilde - beta_bhj * x_tilde

    iv_scores = s_k :* g_tilde :* r_shock
    if (has_sc) {
        iv_meat_vec = bartik_cluster_sum(iv_scores, sc_act)
        n_cl_bhj = rows(iv_meat_vec)
        s_cl = bartik_cluster_sum(s_tilde, sc_act)
        hhi_cluster = quadcross(s_cl, s_cl)
        max_cluster_share = max(s_cl)
    }
    else {
        iv_meat_vec = iv_scores
        n_cl_bhj = k_active
        hhi_cluster = quadcross(s_tilde, s_tilde)
        max_cluster_share = max(s_tilde)
    }

    hhi_shock = quadcross(s_tilde, s_tilde)
    n_eff_shock = 1 / hhi_shock
    n_eff_cluster = 1 / hhi_cluster
    max_shock_share = max(s_tilde)

    iv_meat = quadcross(iv_meat_vec, iv_meat_vec)
    se_bhj_hc0 = sqrt(max((0, iv_meat))) / abs(den_gx)
    phi_hc1 = k_active / (k_active - r_q - 1)
    se_bhj_hc1 = sqrt(max((0, phi_hc1 * iv_meat))) / abs(den_gx)

    t_bhj = (beta_bhj - beta0) / se_bhj_hc0
    p_bhj = 2 * normal(-abs(t_bhj))
    ci_bhj = (1, beta_bhj - z_crit * se_bhj_hc0, beta_bhj + z_crit * se_bhj_hc0)

    fs_coef = den_gx / gg
    fs_scores = s_k :* g_tilde :* (x_tilde - fs_coef * g_tilde)
    fs_meat_vec = (has_sc ? bartik_cluster_sum(fs_scores, sc_act) : fs_scores)
    fs_se = sqrt(max((0, quadcross(fs_meat_vec, fs_meat_vec)))) / gg
    fs_f_kp = (fs_coef / fs_se)^2

    rf_coef = num_gy / gg
    rf_scores = s_k :* g_tilde :* (y_tilde - rf_coef * g_tilde)
    rf_meat_vec = (has_sc ? bartik_cluster_sum(rf_scores, sc_act) : rf_scores)
    rf_se = sqrt(max((0, quadcross(rf_meat_vec, rf_meat_vec)))) / gg

    mv_g = bartik_weighted_mean_var(g_act, s_tilde)
    g_wmean = mv_g[1]
    g_wvar = mv_g[2]
    g_resid_sd = sqrt(max((0, quadcross(s_tilde, g_tilde :* g_tilde))))
    g_iqr = bartik_weighted_quantile_step(g_act, s_tilde, 0.75) - bartik_weighted_quantile_step(g_act, s_tilde, 0.25)

    if (has_sc) {
        if (g_wvar > 0) {
            c_w = bartik_cluster_sum(s_tilde, sc_act)
            c_g = bartik_cluster_sum(s_tilde :* g_act, sc_act) :/ c_w
            b_var = quadcross(c_w, (c_g :- g_wmean) :^ 2)
            between_r2 = min((1, max((0, b_var / g_wvar))))
        }
        else {
            between_r2 = 0
        }
    }
    else {
        between_r2 = .
    }

    mv_ss = bartik_weighted_mean_var(share_sums, e)
    share_sum_var = mv_ss[2]

    // 5. AKM and AKM0 (2019): Projected & Observed
    g_proj = bartik_pinv_solve(tilde_S, tilde_b_p)
    bartik_compute_akm_block(prefix + "_akm", g_proj, e, S, y_p, x_p, b_p, by, bx, beta_ssiv, resid, sc, has_sc, reg_cl, has_rc, control_rank, alpha, beta0)

    g_obs_full = J(n_shocks, 1, 0)
    g_obs_full[active_idx] = g_tilde
    bartik_compute_akm_block(prefix + "_akmo", g_obs_full, e, S, y_p, x_p, b_p, by, bx, beta_ssiv, resid, sc, has_sc, reg_cl, has_rc, control_rank, alpha, beta0)

    // Store all scalars & matrices for Stata JSON emission
    st_numscalar(prefix + "_n_locations", n_loc)
    st_numscalar(prefix + "_n_shocks", n_shocks)
    st_numscalar(prefix + "_control_rank", control_rank)
    st_numscalar(prefix + "_beta_ssiv", beta_ssiv)
    st_numscalar(prefix + "_se_ehw", se_ehw)
    st_numscalar(prefix + "_alpha_sum", alpha_sum)
    st_numscalar(prefix + "_decomp_err", decomposition_error)
    st_numscalar(prefix + "_beta_bhj", beta_bhj)
    st_numscalar(prefix + "_se_bhj", se_bhj_hc0)
    st_numscalar(prefix + "_se_bhj_hc1", se_bhj_hc1)
    st_numscalar(prefix + "_n_eff_shock", n_eff_shock)
    st_numscalar(prefix + "_f_kp", fs_f_kp)
    st_numscalar(prefix + "_se_akm", st_numscalar(prefix + "_akm_se_akm"))
    st_numscalar(prefix + "_se_akm_obs", st_numscalar(prefix + "_akmo_se_akm"))
    st_numscalar(prefix + "_se_akm0_eff", st_numscalar(prefix + "_akm_se_akm0_effective"))
    st_numscalar(prefix + "_f_akm", st_numscalar(prefix + "_akm_first_stage_f_akm"))

    // SSIV block
    st_numscalar(prefix + "_ssiv_beta_ols", beta_ols)
    st_numscalar(prefix + "_ssiv_beta_rf", beta_rf)
    st_numscalar(prefix + "_ssiv_fs_pi", first_stage_pi)
    st_numscalar(prefix + "_ssiv_denom", bx)
    st_numscalar(prefix + "_ssiv_se_hom", se_hom)
    st_numscalar(prefix + "_ssiv_se_reg_cl", se_reg)
    st_numscalar(prefix + "_ssiv_f_hom", f_fs_hom)
    st_numscalar(prefix + "_ssiv_f_ehw", f_fs_ehw)
    st_numscalar(prefix + "_ssiv_f_cl", f_fs_reg)

    // Rotemberg block
    st_numscalar(prefix + "_rot_wbeta_sum", weighted_beta_sum)
    st_numscalar(prefix + "_rot_pos_w_sum", positive_weight_sum)
    st_numscalar(prefix + "_rot_neg_w_sum", negative_weight_sum)
    st_numscalar(prefix + "_rot_neg_w_cnt", negative_weight_count)
    st_numscalar(prefix + "_rot_undef_cnt", undefined_beta_count)
    st_numscalar(prefix + "_rot_l1_norm", l1_weight_norm)
    st_numscalar(prefix + "_rot_hhi_alpha", hhi_alpha)
    st_numscalar(prefix + "_rot_eff_ind", eff_rot_ind)
    st_numscalar(prefix + "_rot_topk_sum", top_k_weight_sum)
    st_matrix(prefix + "_rot_ar_ci", ar_ci)
    st_matrix(prefix + "_rot_top_tbl", top_tbl)
    st_matrix(prefix + "_loo_tbl", loo_tbl)
    st_numscalar(prefix + "_has_overid", has_overid)
    if (has_overid) {
        st_numscalar(prefix + "_ov_r_s", r_s)
        st_numscalar(prefix + "_ov_df", overid_df)
        st_numscalar(prefix + "_ov_b_2sls", beta_2sls_shares)
        st_numscalar(prefix + "_ov_b_liml", beta_liml)
        st_numscalar(prefix + "_ov_k_liml", kappa_liml)
        st_numscalar(prefix + "_ov_b_f1", beta_fuller_1)
        st_numscalar(prefix + "_ov_b_f4", beta_fuller_4)
        st_numscalar(prefix + "_ov_b_gmm2", beta_gmm2)
        st_numscalar(prefix + "_ov_sargan", sargan_stat)
        st_numscalar(prefix + "_ov_sargan_p", sargan_p)
        st_numscalar(prefix + "_ov_hansen", hansen_j_stat)
        st_numscalar(prefix + "_ov_hansen_p", hansen_j_p)
        st_numscalar(prefix + "_ov_bk_wsd", beta_k_wsd)
    }
    st_numscalar(prefix + "_has_vectors", include_vectors)
    if (include_vectors) {
        st_matrix(prefix + "_alpha_vec", alpha_w)
        st_matrix(prefix + "_beta_k_vec", beta_k)
    }

    // BHJ block
    st_numscalar(prefix + "_bhj_t", t_bhj)
    st_numscalar(prefix + "_bhj_p", p_bhj)
    st_matrix(prefix + "_bhj_ci", ci_bhj)
    st_numscalar(prefix + "_bhj_fs_coef", fs_coef)
    st_numscalar(prefix + "_bhj_fs_se", fs_se)
    st_numscalar(prefix + "_bhj_rf_coef", rf_coef)
    st_numscalar(prefix + "_bhj_rf_se", rf_se)
    st_numscalar(prefix + "_bhj_r_q", r_q)
    st_numscalar(prefix + "_bhj_k_act", k_active)
    st_numscalar(prefix + "_bhj_hhi_s", hhi_shock)
    st_numscalar(prefix + "_bhj_max_s", max_shock_share)
    st_numscalar(prefix + "_bhj_n_cl", n_cl_bhj)
    st_numscalar(prefix + "_bhj_hhi_c", hhi_cluster)
    st_numscalar(prefix + "_bhj_neff_c", n_eff_cluster)
    st_numscalar(prefix + "_bhj_max_c", max_cluster_share)
    st_numscalar(prefix + "_bhj_ss_min", min(share_sums))
    st_numscalar(prefix + "_bhj_ss_max", max(share_sums))
    st_numscalar(prefix + "_bhj_ss_sd", sqrt(max((0, share_sum_var))))
    st_numscalar(prefix + "_bhj_ss_in_ctrl", share_sum_in_controls)
    st_numscalar(prefix + "_bhj_parity_diff", abs(beta_bhj - beta_ssiv))
    st_numscalar(prefix + "_bhj_g_wmean", g_wmean)
    st_numscalar(prefix + "_bhj_g_wsd", sqrt(max((0, g_wvar))))
    st_numscalar(prefix + "_bhj_g_rsd", g_resid_sd)
    st_numscalar(prefix + "_bhj_g_wiqr", g_iqr)
    st_numscalar(prefix + "_bhj_g_min", min(g_act))
    st_numscalar(prefix + "_bhj_g_max", max(g_act))
    st_numscalar(prefix + "_bhj_g_br2", between_r2)
}

end

* ---------------------------------------------------------------------------
* Stata Estimation & JSON Helper Programs
* ---------------------------------------------------------------------------
capture program drop bartik_verify_native_iv
program define bartik_verify_native_iv
    args prefix wvars svars
    capture drop b_iv
    quietly generate double b_iv = .
    mata: bartik_prepare_b_iv("`svars'")

    quietly ivregress 2sls y `wvars' (x = b_iv) [aw=weight]
    scalar `prefix'_st_beta_ssiv = _b[x]
    scalar `prefix'_st_se_hom = _se[x]

    quietly ivregress 2sls y `wvars' (x = b_iv) [aw=weight], vce(robust)
    scalar `prefix'_st_se_ehw = _se[x]

    quietly ivregress 2sls y `wvars' (x = b_iv) [aw=weight], vce(cluster region_cluster) small
    scalar `prefix'_st_se_reg_cl = _se[x]
end

capture program drop bartik_run_estimation_pass
program define bartik_run_estimation_pass
    args prefix wvars svars include_vectors verify_native
    mata: bartik_estimate_suite("`prefix'", "`wvars'", "`svars'", 0.05, 0.0, 5, `include_vectors', `verify_native')
end

capture program drop json_kv_num
program define json_kv_num
    args indent key sname comma
    if missing(scalar(`sname')) {
        local vstr "null"
    }
    else {
        local vstr = strtrim(string(scalar(`sname'), "%25.17e"))
    }
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": `vstr'`tail'"' _n
end

capture program drop json_kv_int
program define json_kv_int
    args indent key sname comma
    if missing(scalar(`sname')) {
        local vstr "null"
    }
    else {
        local vstr = strtrim(string(round(scalar(`sname')), "%20.0f"))
    }
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": `vstr'`tail'"' _n
end

capture program drop json_kv_bool
program define json_kv_bool
    args indent key sname comma
    local vstr = cond(scalar(`sname') != 0, "true", "false")
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": `vstr'`tail'"' _n
end

capture program drop json_kv_str
program define json_kv_str
    args indent key sval comma
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": "`sval'"`tail'"' _n
end

capture program drop json_write_ci
program define json_write_ci
    args indent key mname comma
    local ctype = el("`mname'", 1, 1)
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": {"' _n
    if `ctype' == 1 {
        local lo = strtrim(string(el("`mname'", 1, 2), "%25.17e"))
        local hi = strtrim(string(el("`mname'", 1, 3), "%25.17e"))
        file write fh `"`indent'  "type": "bounded","' _n
        file write fh `"`indent'  "lower": `lo',"' _n
        file write fh `"`indent'  "upper": `hi'"' _n
    }
    else if `ctype' == 2 {
        local lu = strtrim(string(el("`mname'", 1, 2), "%25.17e"))
        local rl = strtrim(string(el("`mname'", 1, 3), "%25.17e"))
        file write fh `"`indent'  "type": "two_rays","' _n
        file write fh `"`indent'  "left_upper": `lu',"' _n
        file write fh `"`indent'  "right_lower": `rl'"' _n
    }
    else if `ctype' == 4 {
        local lo = strtrim(string(el("`mname'", 1, 2), "%25.17e"))
        file write fh `"`indent'  "type": "half_line_lower","' _n
        file write fh `"`indent'  "lower": `lo'"' _n
    }
    else if `ctype' == 5 {
        local hi = strtrim(string(el("`mname'", 1, 3), "%25.17e"))
        file write fh `"`indent'  "type": "half_line_upper","' _n
        file write fh `"`indent'  "upper": `hi'"' _n
    }
    else if `ctype' == 6 {
        file write fh `"`indent'  "type": "empty""' _n
    }
    else {
        file write fh `"`indent'  "type": "whole_line""' _n
    }
    file write fh `"`indent'}`tail'"' _n
end

capture program drop json_write_mat_col
program define json_write_mat_col
    args indent key mname comma
    local n = rowsof(`mname')
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": ["' _n
    forvalues i = 1/`n' {
        if missing(el("`mname'", `i', 1)) {
            local vstr "null"
        }
        else {
            local vstr = strtrim(string(el("`mname'", `i', 1), "%25.17e"))
        }
        local elem_tail = cond(`i' < `n', ",", "")
        file write fh `"`indent'  `vstr'`elem_tail'"' _n
    }
    file write fh `"`indent']`tail'"' _n
end

capture program drop json_write_mat_row
program define json_write_mat_row
    args indent key mname comma
    local n = colsof(`mname')
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": ["' _n
    forvalues i = 1/`n' {
        if missing(el("`mname'", 1, `i')) {
            local vstr "null"
        }
        else {
            local vstr = strtrim(string(el("`mname'", 1, `i'), "%25.17e"))
        }
        local elem_tail = cond(`i' < `n', ",", "")
        file write fh `"`indent'  `vstr'`elem_tail'"' _n
    }
    file write fh `"`indent']`tail'"' _n
end

capture program drop json_write_akm_block
program define json_write_akm_block
    args indent key akm_pfx comma
    local tail = cond(`comma' == 1, ",", "")
    file write fh `"`indent'"`key'": {"' _n
    local sub "`indent'  "
    json_kv_num "`sub'" "beta_hat" "`akm_pfx'_beta_hat" 1
    json_kv_num "`sub'" "se_akm" "`akm_pfx'_se_akm" 1
    json_kv_num "`sub'" "t_stat_akm" "`akm_pfx'_t_stat_akm" 1
    json_kv_num "`sub'" "p_value_akm" "`akm_pfx'_p_value_akm" 1
    json_write_ci "`sub'" "ci_akm" "`akm_pfx'_ci_akm" 1
    json_kv_num "`sub'" "se_akm0_effective" "`akm_pfx'_se_akm0_effective" 1
    json_kv_num "`sub'" "akm0_se_at_beta0" "`akm_pfx'_akm0_se_at_beta0" 1
    json_kv_num "`sub'" "akm0_t_stat" "`akm_pfx'_akm0_t_stat" 1
    json_kv_num "`sub'" "akm0_p_value" "`akm_pfx'_akm0_p_value" 1
    json_write_ci "`sub'" "ci_akm0" "`akm_pfx'_ci_akm0" 1
    json_kv_num "`sub'" "first_stage_f_akm" "`akm_pfx'_first_stage_f_akm" 1
    json_write_mat_row "`sub'" "quadratic_coeffs" "`akm_pfx'_quadratic_coeffs" 1
    json_kv_num "`sub'" "discriminant" "`akm_pfx'_discriminant" 1
    json_kv_int "`sub'" "n_sector_clusters" "`akm_pfx'_n_sector_clusters" 1
    json_kv_num "`sub'" "se_ehw" "`akm_pfx'_se_ehw" 1
    json_kv_num "`sub'" "se_homoskedastic" "`akm_pfx'_se_homoskedastic" 1
    json_kv_num "`sub'" "se_regional_cluster" "`akm_pfx'_se_regional_cluster" 0
    file write fh `"`indent'}`tail'"' _n
end

capture program drop json_write_dataset_metrics
program define json_write_dataset_metrics
    args indent key prefix comma
    local tail = cond(`comma' == 1, ",", "")
    local sub "`indent'  "
    local sub2 "`indent'    "

    file write fh `"`indent'"`key'": {"' _n
    json_kv_int "`sub'" "n_locations" "`prefix'_n_locations" 1
    json_kv_int "`sub'" "n_shocks" "`prefix'_n_shocks" 1
    json_kv_int "`sub'" "control_rank" "`prefix'_control_rank" 1
    json_kv_num "`sub'" "beta_ssiv" "`prefix'_beta_ssiv" 1
    json_kv_num "`sub'" "se_ehw" "`prefix'_se_ehw" 1
    json_kv_num "`sub'" "alpha_sum" "`prefix'_alpha_sum" 1
    json_kv_num "`sub'" "decomposition_error" "`prefix'_decomp_err" 1
    json_kv_num "`sub'" "beta_bhj" "`prefix'_beta_bhj" 1
    json_kv_num "`sub'" "se_bhj" "`prefix'_se_bhj" 1
    json_kv_num "`sub'" "se_bhj_hc1" "`prefix'_se_bhj_hc1" 1
    json_kv_num "`sub'" "n_eff_shock" "`prefix'_n_eff_shock" 1
    json_kv_num "`sub'" "first_stage_f_kp" "`prefix'_f_kp" 1
    json_kv_num "`sub'" "se_akm" "`prefix'_se_akm" 1
    json_kv_num "`sub'" "se_akm_observed" "`prefix'_se_akm_obs" 1
    json_kv_num "`sub'" "se_akm0_effective" "`prefix'_se_akm0_eff" 1
    json_kv_num "`sub'" "first_stage_f_akm" "`prefix'_f_akm" 1

    * ssiv block
    file write fh `"`sub'"ssiv": {"' _n
    json_kv_int "`sub2'" "n_locations" "`prefix'_n_locations" 1
    json_kv_int "`sub2'" "n_shocks" "`prefix'_n_shocks" 1
    json_kv_int "`sub2'" "control_rank" "`prefix'_control_rank" 1
    json_kv_num "`sub2'" "beta_ssiv" "`prefix'_beta_ssiv" 1
    json_kv_num "`sub2'" "beta_ols" "`prefix'_ssiv_beta_ols" 1
    json_kv_num "`sub2'" "beta_rf" "`prefix'_ssiv_beta_rf" 1
    json_kv_num "`sub2'" "first_stage_pi" "`prefix'_ssiv_fs_pi" 1
    json_kv_num "`sub2'" "denominator" "`prefix'_ssiv_denom" 1
    json_kv_num "`sub2'" "se_homoskedastic" "`prefix'_ssiv_se_hom" 1
    json_kv_num "`sub2'" "se_ehw" "`prefix'_se_ehw" 1
    json_kv_num "`sub2'" "se_regional_cluster" "`prefix'_ssiv_se_reg_cl" 1
    json_kv_num "`sub2'" "first_stage_f_hom" "`prefix'_ssiv_f_hom" 1
    json_kv_num "`sub2'" "first_stage_f_ehw" "`prefix'_ssiv_f_ehw" 1
    json_kv_num "`sub2'" "first_stage_f_cluster" "`prefix'_ssiv_f_cl" 0
    file write fh `"`sub'},"' _n

    * rotemberg block
    file write fh `"`sub'"rotemberg": {"' _n
    json_kv_num "`sub2'" "beta_bartik" "`prefix'_beta_ssiv" 1
    json_kv_num "`sub2'" "alpha_sum" "`prefix'_alpha_sum" 1
    json_kv_num "`sub2'" "weighted_beta_sum" "`prefix'_rot_wbeta_sum" 1
    json_kv_num "`sub2'" "decomposition_error" "`prefix'_decomp_err" 1
    json_kv_num "`sub2'" "positive_weight_sum" "`prefix'_rot_pos_w_sum" 1
    json_kv_num "`sub2'" "negative_weight_sum" "`prefix'_rot_neg_w_sum" 1
    json_kv_int "`sub2'" "negative_weight_count" "`prefix'_rot_neg_w_cnt" 1
    json_kv_int "`sub2'" "undefined_beta_count" "`prefix'_rot_undef_cnt" 1
    json_kv_num "`sub2'" "l1_weight_norm" "`prefix'_rot_l1_norm" 1
    json_kv_num "`sub2'" "hhi_alpha" "`prefix'_rot_hhi_alpha" 1
    json_kv_num "`sub2'" "effective_rotemberg_industries" "`prefix'_rot_eff_ind" 1
    json_kv_num "`sub2'" "top_k_weight_sum" "`prefix'_rot_topk_sum" 1
    json_write_ci "`sub2'" "bartik_ar_ci" "`prefix'_rot_ar_ci" 1

    * top_industries array
    local n_top = rowsof(`prefix'_rot_top_tbl)
    file write fh `"`sub2'"top_industries": ["' _n
    forvalues r = 1/`n_top' {
        local idx_val = strtrim(string(round(el("`prefix'_rot_top_tbl", `r', 1)), "%20.0f"))
        local a_val = strtrim(string(el("`prefix'_rot_top_tbl", `r', 2), "%25.17e"))
        if missing(el("`prefix'_rot_top_tbl", `r', 3)) {
            local b_val "null"
        }
        else {
            local b_val = strtrim(string(el("`prefix'_rot_top_tbl", `r', 3), "%25.17e"))
        }
        local g_val = strtrim(string(el("`prefix'_rot_top_tbl", `r', 4), "%25.17e"))
        local f_val = strtrim(string(el("`prefix'_rot_top_tbl", `r', 5), "%25.17e"))
        local r_tail = cond(`r' < `n_top', ",", "")
        file write fh `"`sub2'  {"' _n
        file write fh `"`sub2'    "index": `idx_val',"' _n
        file write fh `"`sub2'    "name": "ind_`idx_val'","' _n
        file write fh `"`sub2'    "alpha_k": `a_val',"' _n
        file write fh `"`sub2'    "beta_k": `b_val',"' _n
        file write fh `"`sub2'    "shock_g_k": `g_val',"' _n
        file write fh `"`sub2'    "first_stage_f_ehw": `f_val'"' _n
        file write fh `"`sub2'  }`r_tail'"' _n
    }
    file write fh `"`sub2'],"' _n

    local ov_comma = cond(scalar(`prefix'_has_vectors) != 0, 1, 0)
    if scalar(`prefix'_has_overid) != 0 {
        local sub3 "`sub2'  "
        file write fh `"`sub2'"overid": {"' _n
        json_kv_int "`sub3'" "share_rank" "`prefix'_ov_r_s" 1
        json_kv_int "`sub3'" "overid_df" "`prefix'_ov_df" 1
        json_kv_num "`sub3'" "beta_2sls_shares" "`prefix'_ov_b_2sls" 1
        json_kv_num "`sub3'" "beta_liml" "`prefix'_ov_b_liml" 1
        json_kv_num "`sub3'" "kappa_liml" "`prefix'_ov_k_liml" 1
        json_kv_num "`sub3'" "beta_fuller_1" "`prefix'_ov_b_f1" 1
        json_kv_num "`sub3'" "beta_fuller_4" "`prefix'_ov_b_f4" 1
        json_kv_num "`sub3'" "beta_gmm2" "`prefix'_ov_b_gmm2" 1
        json_kv_num "`sub3'" "sargan_stat" "`prefix'_ov_sargan" 1
        json_kv_num "`sub3'" "sargan_p_value" "`prefix'_ov_sargan_p" 1
        json_kv_num "`sub3'" "hansen_j_stat" "`prefix'_ov_hansen" 1
        json_kv_num "`sub3'" "hansen_j_p_value" "`prefix'_ov_hansen_p" 1
        json_kv_num "`sub3'" "beta_k_weighted_sd" "`prefix'_ov_bk_wsd" 0
        if `ov_comma' == 1 {
            file write fh `"`sub2'},"' _n
        }
        else {
            file write fh `"`sub2'}"' _n
        }
    }
    else {
        if `ov_comma' == 1 {
            file write fh `"`sub2'"overid": null,"' _n
        }
        else {
            file write fh `"`sub2'"overid": null"' _n
        }
    }

    if scalar(`prefix'_has_vectors) != 0 {
        json_write_mat_col "`sub2'" "alpha_weights" "`prefix'_alpha_vec" 1
        json_write_mat_col "`sub2'" "beta_k" "`prefix'_beta_k_vec" 0
    }
    file write fh `"`sub'},"' _n

    * leave_one_out_top_k
    local n_loo = rowsof(`prefix'_loo_tbl)
    file write fh `"`sub'"leave_one_out_top_k": ["' _n
    forvalues r = 1/`n_loo' {
        local ex_val = strtrim(string(round(el("`prefix'_loo_tbl", `r', 1)), "%20.0f"))
        local a_val = strtrim(string(el("`prefix'_loo_tbl", `r', 2), "%25.17e"))
        local bl_val = strtrim(string(el("`prefix'_loo_tbl", `r', 3), "%25.17e"))
        local db_val = strtrim(string(el("`prefix'_loo_tbl", `r', 4), "%25.17e"))
        local r_tail = cond(`r' < `n_loo', ",", "")
        file write fh `"`sub2'{"' _n
        file write fh `"`sub2'  "excluded_index": `ex_val',"' _n
        file write fh `"`sub2'  "alpha_k": `a_val',"' _n
        file write fh `"`sub2'  "beta_loo": `bl_val',"' _n
        file write fh `"`sub2'  "delta_beta": `db_val'"' _n
        file write fh `"`sub2'}`r_tail'"' _n
    }
    file write fh `"`sub'],"' _n

    * bhj block
    file write fh `"`sub'"bhj": {"' _n
    json_kv_num "`sub2'" "beta_bhj" "`prefix'_beta_bhj" 1
    json_kv_num "`sub2'" "se_bhj" "`prefix'_se_bhj" 1
    json_kv_num "`sub2'" "t_stat" "`prefix'_bhj_t" 1
    json_kv_num "`sub2'" "p_value" "`prefix'_bhj_p" 1
    json_write_ci "`sub2'" "ci" "`prefix'_bhj_ci" 1
    json_kv_num "`sub2'" "first_stage_coef" "`prefix'_bhj_fs_coef" 1
    json_kv_num "`sub2'" "first_stage_se" "`prefix'_bhj_fs_se" 1
    json_kv_num "`sub2'" "first_stage_f_kp" "`prefix'_f_kp" 1
    json_kv_num "`sub2'" "reduced_form_coef" "`prefix'_bhj_rf_coef" 1
    json_kv_num "`sub2'" "reduced_form_se" "`prefix'_bhj_rf_se" 1
    json_kv_int "`sub2'" "shock_control_rank" "`prefix'_bhj_r_q" 1
    json_kv_int "`sub2'" "k_active" "`prefix'_bhj_k_act" 1
    json_kv_num "`sub2'" "hhi_shock" "`prefix'_bhj_hhi_s" 1
    json_kv_num "`sub2'" "n_eff_shock" "`prefix'_n_eff_shock" 1
    json_kv_num "`sub2'" "max_shock_share" "`prefix'_bhj_max_s" 1
    json_kv_int "`sub2'" "n_clusters" "`prefix'_bhj_n_cl" 1
    json_kv_num "`sub2'" "hhi_cluster" "`prefix'_bhj_hhi_c" 1
    json_kv_num "`sub2'" "n_eff_cluster" "`prefix'_bhj_neff_c" 1
    json_kv_num "`sub2'" "max_cluster_share" "`prefix'_bhj_max_c" 1
    json_kv_num "`sub2'" "share_sum_min" "`prefix'_bhj_ss_min" 1
    json_kv_num "`sub2'" "share_sum_max" "`prefix'_bhj_ss_max" 1
    json_kv_num "`sub2'" "share_sum_sd" "`prefix'_bhj_ss_sd" 1
    json_kv_bool "`sub2'" "share_sum_in_controls" "`prefix'_bhj_ss_in_ctrl" 1
    json_kv_num "`sub2'" "parity_diff_vs_ssiv" "`prefix'_bhj_parity_diff" 1

    local sub3 "`sub2'  "
    file write fh `"`sub2'"shock_summary": {"' _n
    json_kv_num "`sub3'" "weighted_mean" "`prefix'_bhj_g_wmean" 1
    json_kv_num "`sub3'" "weighted_sd" "`prefix'_bhj_g_wsd" 1
    json_kv_num "`sub3'" "residualized_sd" "`prefix'_bhj_g_rsd" 1
    json_kv_num "`sub3'" "weighted_iqr" "`prefix'_bhj_g_wiqr" 1
    json_kv_num "`sub3'" "min" "`prefix'_bhj_g_min" 1
    json_kv_num "`sub3'" "max" "`prefix'_bhj_g_max" 1
    json_kv_num "`sub3'" "between_cluster_r2" "`prefix'_bhj_g_br2" 0
    file write fh `"`sub2'}"' _n
    file write fh `"`sub'},"' _n

    * akm & akm_observed blocks
    json_write_akm_block "`sub'" "akm" "`prefix'_akm" 1
    json_write_akm_block "`sub'" "akm_observed" "`prefix'_akmo" 0

    file write fh `"`indent'}`tail'"' _n
end

* ---------------------------------------------------------------------------
* 1. Parity Dataset Benchmark (benchmarks/data/parity.csv)
* ---------------------------------------------------------------------------
timer on 11
import delimited using "benchmarks/data/parity.csv", clear
timer off 11
quietly timer list 11
scalar par_load_ms = r(t11) * 1000.0

unab par_wvars : w_*
unab par_svars : s_*
mata: bartik_extract_metadata("`par_svars'")
quietly drop if inlist(lower(strtrim(row_type)), "shock", "shocks", "g", "__shock__", "shock_cluster", "shock_clusters", "cluster", "__shock_cluster__")

* Cross-check native Stata ivregress 2sls (homoskedastic, robust, clustered) once outside timed loop
bartik_verify_native_iv par "`par_wvars'" "`par_svars'"

timer on 1
bartik_run_estimation_pass par "`par_wvars'" "`par_svars'" 1 1
timer off 1
quietly timer list 1
scalar par_cold_ms = r(t1) * 1000.0
scalar par_e2e_cold_ms = scalar(par_load_ms) + scalar(par_cold_ms)

* 3 warm runs on parity.csv
matrix par_runs_ms = J(1, 3, .)
forvalues rep = 1/3 {
    local tid = 11 + `rep'
    timer on `tid'
    bartik_run_estimation_pass par "`par_wvars'" "`par_svars'" 1 0
    timer off `tid'
    quietly timer list `tid'
    matrix par_runs_ms[1, `rep'] = r(t`tid') * 1000.0
}
mata: st_numscalar("par_ms_median", sort(st_matrix("par_runs_ms")', 1)[2])

* ---------------------------------------------------------------------------
* 2. Scale Dataset Benchmark (benchmarks/data/scale.csv)
* ---------------------------------------------------------------------------
timer on 21
import delimited using "benchmarks/data/scale.csv", clear
timer off 21
quietly timer list 21
scalar scl_load_ms = r(t21) * 1000.0

unab scl_wvars : w_*
unab scl_svars : s_*
mata: bartik_extract_metadata("`scl_svars'")
quietly drop if inlist(lower(strtrim(row_type)), "shock", "shocks", "g", "__shock__", "shock_cluster", "shock_clusters", "cluster", "__shock_cluster__")

bartik_verify_native_iv scl "`scl_wvars'" "`scl_svars'"

timer on 2
bartik_run_estimation_pass scl "`scl_wvars'" "`scl_svars'" 1 1
timer off 2
quietly timer list 2
scalar scl_cold_ms = r(t2) * 1000.0
scalar scl_e2e_cold_ms = scalar(scl_load_ms) + scalar(scl_cold_ms)

* Run 3 warm iterations unless single cold pass exceeded 15s (60s cap safety)
if scalar(scl_cold_ms) <= 15000.0 {
    matrix scl_runs_ms = J(1, 3, .)
    forvalues rep = 1/3 {
        local tid = 21 + `rep'
        timer on `tid'
        bartik_run_estimation_pass scl "`scl_wvars'" "`scl_svars'" 1 0
        timer off `tid'
        quietly timer list `tid'
        matrix scl_runs_ms[1, `rep'] = r(t`tid') * 1000.0
    }
    mata: st_numscalar("scl_ms_median", sort(st_matrix("scl_runs_ms")', 1)[2])
    local scale_capped = 0
    local scale_note "Full uncapped US CBP/QCEW scale panel (L=722, K=397, p=8), 3 warm iterations"
}
else {
    matrix scl_runs_ms = J(1, 1, scalar(scl_cold_ms))
    scalar scl_ms_median = scalar(scl_cold_ms)
    local scale_capped = 1
    local scale_note "Capped to 1 iteration because single scale run exceeded 15s threshold"
}

* ---------------------------------------------------------------------------
* 3. Write Valid JSON Output (benchmarks/stata_results.json)
* ---------------------------------------------------------------------------
local st_ver = strtrim(string(c(stata_version), "%9.1f"))
local st_ed "`c(edition_real)'"

file open fh using "benchmarks/stata_results.json", write replace
file write fh `"{"' _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": "`st_ver'","' _n
file write fh `"  "stata_edition": "`st_ed'","' _n
json_kv_num "  " "parity_ms" "par_ms_median" 1
json_kv_num "  " "parity_load_ms" "par_load_ms" 1
json_kv_num "  " "parity_cold_ms" "par_cold_ms" 1
json_kv_num "  " "parity_e2e_cold_ms" "par_e2e_cold_ms" 1
json_write_mat_row "  " "parity_runs_ms" "par_runs_ms" 1
json_kv_num "  " "scale_ms_median" "scl_ms_median" 1
json_kv_num "  " "scale_load_ms" "scl_load_ms" 1
json_kv_num "  " "scale_cold_ms" "scl_cold_ms" 1
json_kv_num "  " "scale_e2e_cold_ms" "scl_e2e_cold_ms" 1
json_write_mat_row "  " "scale_runs_ms" "scl_runs_ms" 1
json_kv_int "  " "scale_n" "scl_n_locations" 1
json_kv_int "  " "scale_k" "scl_n_shocks" 1
file write fh `"  "scale_note": "`scale_note'","' _n
json_write_dataset_metrics "  " "parity_metrics" "par" 1
json_write_dataset_metrics "  " "scale_metrics" "scl" 0
file write fh `"}"' _n
file close fh

display "STATA_BENCH_COMPLETE parity_ms=" scalar(par_ms_median) " scale_ms_median=" scalar(scl_ms_median)
exit, clear
