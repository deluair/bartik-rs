#!/usr/bin/env Rscript
# Independent R reference oracle and benchmark for bartik-rs.
#
# Uses ONLY base/stats/utils/data.table (zero install.packages() calls).
# Matches docs/MATH_SPEC.md and benchmarks/bench_python.py identically:
#   - Weighted Frisch-Waugh-Lovell (FWL) shift-share 2SLS / OLS / RF & conventional SEs (HC0, CR1)
#   - Goldsmith-Pinkham, Sorkin & Swift (2020, AER) exact Rotemberg weights, industry beta_k,
#     per-industry EHW first-stage F_k, Anderson-Rubin CI, leave-one-out, and overidentification
#     diagnostics (2SLS-shares, LIML, Fuller(1), Fuller(4), 2-step GMM, Sargan, Hansen J)
#   - Borusyak, Hull & Jaravel (2022, REStud) exposure-weighted shock-level SSIV (ssaggregate),
#     exposure-robust & clustered SEs (HC0 & HC1), Kleibergen-Paap F, and effective sample size
#   - Adao, Kolesar & Morales (2019, QJE) AKM and AKM0 inference (projected & observed shocks)
#     with cancellation-free closed-form quadratic confidence sets.
#
# Usage (from repository root):
#   Rscript benchmarks/bench_r.R

load_wide_shift_share_csv <- function(path) {
  if (!file.exists(path)) {
    stop(sprintf("Dataset not found: %s", path), call. = FALSE)
  }
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- data.table::fread(path, data.table = FALSE, check.names = FALSE, showProgress = FALSE)
  } else {
    df <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  }

  header <- names(df)
  low_hdr <- tolower(trimws(header))

  idx_y <- which(low_hdr %in% c("y", "outcome", "y_outcome"))[1L]
  idx_x <- which(low_hdr %in% c("x", "endo", "x_endo", "treatment"))[1L]
  if (is.na(idx_y) || is.na(idx_x)) {
    stop(sprintf("Missing outcome (y) or endogenous (x) column in %s", path), call. = FALSE)
  }

  idx_tag <- which(low_hdr %in% c("row_type", "record_type", "type", "location", "location_id", "id"))[1L]
  idx_weight <- which(low_hdr %in% c("weight", "weights", "w_obs"))[1L]
  idx_reg_cl <- which(low_hdr %in% c("region_cluster", "state", "state_fips"))[1L]

  ctrl_indices <- which(grepl("^(w_|ctrl_|control_)", low_hdr))
  if (!is.na(idx_weight)) {
    ctrl_indices <- setdiff(ctrl_indices, idx_weight)
  }
  share_indices <- which(grepl("^(share_|s_)", low_hdr))
  if (length(share_indices) == 0L) {
    stop(sprintf("No share columns found in %s", path), call. = FALSE)
  }
  share_names <- paste0("ind_", sub("^[^_]+_", "", low_hdr[share_indices]))

  if (!is.na(idx_tag)) {
    tags <- tolower(trimws(as.character(df[[idx_tag]])))
  } else {
    tags <- rep("obs", nrow(df))
  }

  shock_rows <- which(tags %in% c("shock", "shocks", "g", "__shock__"))
  sc_rows <- which(tags %in% c("shock_cluster", "shock_clusters", "cluster", "__shock_cluster__"))
  obs_rows <- which(!(tags %in% c("shock", "shocks", "g", "__shock__",
                                  "shock_cluster", "shock_clusters", "cluster", "__shock_cluster__")))
  if (length(shock_rows) == 0L) {
    stop(sprintf("No shock row found in %s", path), call. = FALSE)
  }

  parse_cluster_ids <- function(raw_vals) {
    labels <- trimws(as.character(raw_vals))
    if (length(labels) > 0L && all(grepl("^[+-]?[0-9]+(\\.0+)?$", labels))) {
      return(as.integer(round(as.numeric(labels))))
    }
    uniq <- unique(labels)
    as.integer(match(labels, uniq) - 1L)
  }

  y <- as.numeric(df[obs_rows, idx_y])
  x <- as.numeric(df[obs_rows, idx_x])
  shares <- as.matrix(df[obs_rows, share_indices, drop = FALSE])
  storage.mode(shares) <- "double"
  dimnames(shares) <- NULL

  shocks <- as.numeric(unlist(df[shock_rows[1L], share_indices, drop = FALSE], use.names = FALSE))

  if (length(ctrl_indices) > 0L) {
    controls <- as.matrix(df[obs_rows, ctrl_indices, drop = FALSE])
    storage.mode(controls) <- "double"
    dimnames(controls) <- NULL
  } else {
    controls <- matrix(0.0, nrow = length(obs_rows), ncol = 0L)
  }

  weights <- if (!is.na(idx_weight)) as.numeric(df[obs_rows, idx_weight]) else NULL
  region_clusters <- if (!is.na(idx_reg_cl)) parse_cluster_ids(df[obs_rows, idx_reg_cl]) else NULL
  shock_clusters <- if (length(sc_rows) > 0L) {
    parse_cluster_ids(unlist(df[sc_rows[1L], share_indices, drop = FALSE], use.names = FALSE))
  } else {
    NULL
  }

  list(
    y = y,
    x = x,
    shares = shares,
    shocks = shocks,
    controls = controls,
    weights = weights,
    region_clusters = region_clusters,
    shock_clusters = shock_clusters,
    industry_names = share_names
  )
}

rank_qr_basis <- function(mat) {
  m <- nrow(mat)
  n <- ncol(mat)
  if (n == 0L || m == 0L) {
    return(list(q = matrix(0.0, nrow = m, ncol = 0L), rank = 0L))
  }
  # LAPACK dgeqp3 matches scipy.linalg.qr(..., mode="economic", pivoting=True).
  qr_obj <- qr(mat, LAPACK = TRUE)
  k_min <- min(m, n)
  diag_r <- abs(qr_obj$qr[cbind(seq_len(k_min), seq_len(k_min))])
  if (length(diag_r) == 0L || diag_r[1L] == 0.0) {
    return(list(q = matrix(0.0, nrow = m, ncol = 0L), rank = 0L))
  }
  tol <- max(m, n) * .Machine$double.eps * max(diag_r)
  rank <- as.integer(sum(diag_r > tol))
  if (rank == 0L) {
    return(list(q = matrix(0.0, nrow = m, ncol = 0L), rank = 0L))
  }
  q_mat <- qr.Q(qr_obj, complete = FALSE)[, seq_len(rank), drop = FALSE]
  list(q = q_mat, rank = rank)
}

cluster_sum <- function(values, cluster_ids) {
  if (length(values) == 0L) {
    return(numeric(0L))
  }
  cl_levels <- sort(unique(cluster_ids))
  grp <- match(cluster_ids, cl_levels)
  as.numeric(rowsum(values, grp, reorder = TRUE))
}

solve_quadratic_ci <- function(a, b, c_coef, delta) {
  scale <- max(abs(a), abs(b), abs(c_coef))
  if (scale == 0.0) {
    return(list(type = "whole_line"))
  }
  eps <- .Machine$double.eps
  if (abs(a) <= 1e-14 * scale) {
    if (abs(b) <= 1e-14 * scale) {
      if (c_coef <= 0.0) {
        return(list(type = "whole_line"))
      }
      return(list(type = "empty"))
    }
    root <- c_coef / (2.0 * b)
    if (b > 0.0) {
      return(list(type = "half_line_lower", lower = root))
    }
    return(list(type = "half_line_upper", upper = root))
  }
  disc_scale <- b * b + abs(a * c_coef)
  if (a > 0.0) {
    if (delta < 0.0) {
      if (delta >= -1e-12 * disc_scale) {
        x <- b / a
        return(list(type = "bounded", lower = x, upper = x))
      }
      return(list(type = "empty"))
    }
    sqrt_d <- sqrt(delta)
    if (b != 0.0) {
      q <- b + ifelse(b > 0.0, sqrt_d, -sqrt_d)
      r1 <- q / a
      r2 <- c_coef / q
    } else {
      r1 <- -sqrt_d / a
      r2 <- sqrt_d / a
    }
    return(list(type = "bounded", lower = min(r1, r2), upper = max(r1, r2)))
  }
  if (delta <= eps * disc_scale) {
    return(list(type = "whole_line"))
  }
  sqrt_d <- sqrt(delta)
  if (b != 0.0) {
    q <- b + ifelse(b > 0.0, sqrt_d, -sqrt_d)
    r1 <- q / a
    r2 <- c_coef / q
  } else {
    r1 <- sqrt_d / a
    r2 <- -sqrt_d / a
  }
  list(type = "two_rays", left_upper = min(r1, r2), right_lower = max(r1, r2))
}

effective_se <- function(ci, z_crit) {
  if (ci$type == "bounded") {
    return((ci$upper - ci$lower) / (2.0 * z_crit))
  }
  if (ci$type == "empty") {
    return(0.0)
  }
  NA_real_
}

weighted_quantile_step <- function(values, weights, q) {
  ord <- order(values, method = "radix")
  sv <- values[ord]
  sw <- weights[ord]
  cum <- cumsum(sw)
  target <- q * sum(sw)
  idx <- which(cum >= target)[1L]
  if (is.na(idx)) {
    idx <- length(sv)
  }
  sv[idx]
}

weighted_mean_var <- function(values, weights) {
  w_sum <- sum(weights)
  mean_v <- sum(values * weights) / w_sum
  diff_v <- values - mean_v
  var_v <- sum(weights * diff_v * diff_v) / w_sum
  list(mean = mean_v, var = var_v)
}

conventional_ses <- function(e, z_perp, resid, denom, region_clusters, n_loc, control_rank) {
  denom_abs <- abs(denom)
  ez <- e * z_perp
  e_u2 <- sum(e * resid * resid)
  e_z2 <- sum(e * z_perp * z_perp)
  scores <- ez * resid
  # Exact WLS ([aw=w]) HC0 default matching bartik-cli (--dof hc0), bench_python.py, and Stata ivregress [aw=w].
  se_hom <- sqrt(max(0.0, (1.0 / n_loc) * e_u2 * e_z2)) / denom_abs
  se_ehw <- sqrt(max(0.0, sum(scores * scores))) / denom_abs
  se_reg <- NA_real_
  if (!is.null(region_clusters)) {
    cl_scores <- cluster_sum(scores, region_clusters)
    n_cl <- length(cl_scores)
    df_loc <- n_loc - control_rank - 1.0
    phi_cr <- (n_cl / (n_cl - 1.0)) * ((n_loc - 1.0) / df_loc)
    se_reg <- sqrt(max(0.0, phi_cr * sum(cl_scores * cl_scores))) / denom_abs
  }
  list(se_hom = se_hom, se_ehw = se_ehw, se_reg = se_reg)
}

single_iv_ar_ci <- function(e, z_perp, y_perp, x_perp, phi_ehw, z_crit) {
  ez <- e * z_perp
  ay <- ez * y_perp
  ax <- ez * x_perp
  n_y <- sum(ay)
  n_x <- sum(ax)
  m_yy <- phi_ehw * sum(ay * ay)
  m_yx <- phi_ehw * sum(ay * ax)
  m_xx <- phi_ehw * sum(ax * ax)
  z2 <- z_crit * z_crit
  qa <- n_x * n_x - z2 * m_xx
  qb <- n_x * n_y - z2 * m_yx
  qc <- n_y * n_y - z2 * m_yy
  if (m_xx > 0.0) {
    ratio <- m_yx / m_xx
    d <- ay - ratio * ax
    cauchy_gap <- max(0.0, m_xx * phi_ehw * sum(d * d))
  } else {
    cauchy_gap <- 0.0
  }
  r <- n_x * ay - n_y * ax
  nx2_mhat <- phi_ehw * sum(r * r)
  delta <- z2 * (nx2_mhat - z2 * cauchy_gap)
  solve_quadratic_ci(qa, qb, qc, delta)
}

akm_from_shocks <- function(g_ddot, e, r_y_all, r_x_all, r_hat_all, b_p,
                            n_y, n_x, beta_hat, u_hat, shock_clusters,
                            region_clusters, n_loc, control_rank,
                            alpha = 0.05, beta0 = 0.0) {
  if (!is.null(shock_clusters)) {
    a_y <- cluster_sum(g_ddot * r_y_all, shock_clusters)
    a_x <- cluster_sum(g_ddot * r_x_all, shock_clusters)
    a_hat <- cluster_sum(g_ddot * r_hat_all, shock_clusters)
  } else {
    a_y <- g_ddot * r_y_all
    a_x <- g_ddot * r_x_all
    a_hat <- g_ddot * r_hat_all
  }

  n_cl <- as.integer(length(a_hat))
  m_yy <- sum(a_y * a_y)
  m_yx <- sum(a_y * a_x)
  m_xx <- sum(a_x * a_x)
  m_akm <- sum(a_hat * a_hat)

  se_akm <- sqrt(max(0.0, m_akm)) / abs(n_x)
  if (se_akm > 0.0) {
    t_stat_akm <- (beta_hat - beta0) / se_akm
  } else if (beta_hat >= beta0) {
    t_stat_akm <- Inf
  } else {
    t_stat_akm <- -Inf
  }
  p_value_akm <- 2.0 * stats::pnorm(abs(t_stat_akm), lower.tail = FALSE)
  z_crit <- stats::qnorm(1.0 - 0.5 * alpha)
  ci_akm <- list(
    type = "bounded",
    lower = beta_hat - z_crit * se_akm,
    upper = beta_hat + z_crit * se_akm
  )

  # Completed-square null-imposed variance avoids cancellation.
  if (m_xx > 0.0) {
    ratio <- m_yx / m_xx
    m_beta0 <- max(0.0, max(0.0, m_yy - ratio * m_yx) + m_xx * (beta0 - ratio)^2)
  } else {
    m_beta0 <- max(0.0, m_yy - 2.0 * beta0 * m_yx)
  }
  sqrt_m0 <- sqrt(m_beta0)
  akm0_se_at_beta0 <- sqrt_m0 / abs(n_x)
  akm0_t <- if (sqrt_m0 > 0.0) (n_y - beta0 * n_x) / sqrt_m0 else 0.0
  akm0_p <- 2.0 * stats::pnorm(abs(akm0_t), lower.tail = FALSE)

  first_stage_f_akm <- if (m_xx > 0.0) (n_x * n_x) / m_xx else Inf
  z2 <- z_crit * z_crit
  qa <- n_x * n_x - z2 * m_xx
  qb <- n_x * n_y - z2 * m_yx
  qc <- n_y * n_y - z2 * m_yy
  if (m_xx > 0.0) {
    ratio <- m_yx / m_xx
    d <- a_y - ratio * a_x
    cauchy_gap <- max(0.0, m_xx * sum(d * d))
  } else {
    cauchy_gap <- 0.0
  }
  delta <- z2 * (n_x * n_x * m_akm - z2 * cauchy_gap)
  ci_akm0 <- solve_quadratic_ci(qa, qb, qc, delta)
  se_akm0_eff <- effective_se(ci_akm0, z_crit)

  conv <- conventional_ses(e, b_p, u_hat, n_x, region_clusters, n_loc, control_rank)

  list(
    beta_hat = beta_hat,
    se_akm = se_akm,
    t_stat_akm = t_stat_akm,
    p_value_akm = p_value_akm,
    ci_akm = ci_akm,
    se_akm0_effective = se_akm0_eff,
    akm0_se_at_beta0 = akm0_se_at_beta0,
    akm0_t_stat = akm0_t,
    akm0_p_value = akm0_p,
    ci_akm0 = ci_akm0,
    first_stage_f_akm = first_stage_f_akm,
    quadratic_coeffs = structure(c(qa, qb, qc), class = "json_array"),
    discriminant = delta,
    n_sector_clusters = n_cl,
    se_ehw = conv$se_ehw,
    se_homoskedastic = conv$se_hom,
    se_regional_cluster = conv$se_reg
  )
}

estimate_full_suite <- function(data, alpha = 0.05, beta0 = 0.0, top_k = 5L,
                                include_vectors = TRUE) {
  y <- data$y
  x <- data$x
  shares <- data$shares
  shocks <- data$shocks
  controls <- data$controls
  weights <- data$weights
  region_clusters <- data$region_clusters
  shock_clusters <- data$shock_clusters
  industry_names <- data$industry_names

  n_loc <- nrow(shares)
  n_shocks <- ncol(shares)
  if (!is.null(weights)) {
    e <- weights / sum(weights)
  } else {
    e <- rep(1.0 / n_loc, n_loc)
  }
  sqrt_e <- sqrt(e)

  # 1. Weighted FWL projection M_W via column-pivoted QR on Omega^{1/2} [1, W].
  w_full <- cbind(rep(1.0, n_loc), controls)
  tilde_w <- w_full * sqrt_e
  qr_w <- rank_qr_basis(tilde_w)
  q_w <- qr_w$q
  control_rank <- qr_w$rank

  bartik <- as.numeric(shares %*% shocks)
  tilde_y <- sqrt_e * y
  tilde_x <- sqrt_e * x
  tilde_b <- sqrt_e * bartik

  if (control_rank > 0L) {
    tilde_y_p <- as.numeric(tilde_y - q_w %*% crossprod(q_w, tilde_y))
    tilde_x_p <- as.numeric(tilde_x - q_w %*% crossprod(q_w, tilde_x))
    tilde_b_p <- as.numeric(tilde_b - q_w %*% crossprod(q_w, tilde_b))
  } else {
    tilde_y_p <- tilde_y
    tilde_x_p <- tilde_x
    tilde_b_p <- tilde_b
  }

  y_p <- tilde_y_p / sqrt_e
  x_p <- tilde_x_p / sqrt_e
  b_p <- tilde_b_p / sqrt_e

  share_sums <- rowSums(shares)
  tilde_s_sum <- sqrt_e * share_sums
  s_sum_norm <- sqrt(sum(tilde_s_sum * tilde_s_sum))
  if (s_sum_norm > 0.0) {
    if (control_rank > 0L) {
      s_sum_perp <- as.numeric(tilde_s_sum - q_w %*% crossprod(q_w, tilde_s_sum))
    } else {
      s_sum_perp <- tilde_s_sum
    }
    share_sum_resid_ratio <- sqrt(sum(s_sum_perp * s_sum_perp)) / s_sum_norm
  } else {
    share_sum_resid_ratio <- 0.0
  }
  share_sum_in_controls <- share_sum_resid_ratio <= 1e-10

  # 2. Baseline location-level SSIV (2SLS), OLS, RF, conventional SEs & first-stage F.
  bb <- sum(tilde_b_p * tilde_b_p)
  xx <- sum(tilde_x_p * tilde_x_p)
  by <- sum(tilde_b_p * tilde_y_p)
  bx <- sum(tilde_b_p * tilde_x_p)
  xy <- sum(tilde_x_p * tilde_y_p)

  beta_ssiv <- by / bx
  beta_ols <- xy / xx
  beta_rf <- by / bb
  first_stage_pi <- bx / bb

  resid <- y_p - beta_ssiv * x_p
  conv <- conventional_ses(e, b_p, resid, bx, region_clusters, n_loc, control_rank)

  v_fs <- x_p - first_stage_pi * b_p
  conv_fs <- conventional_ses(e, b_p, v_fs, bb, region_clusters, n_loc, control_rank)
  f_fs_hom <- (first_stage_pi / conv_fs$se_hom)^2
  f_fs_ehw <- (first_stage_pi / conv_fs$se_ehw)^2
  f_fs_reg <- if (!is.na(conv_fs$se_reg)) (first_stage_pi / conv_fs$se_reg)^2 else NA_real_

  ssiv_res <- list(
    n_locations = as.integer(n_loc),
    n_shocks = as.integer(n_shocks),
    control_rank = as.integer(control_rank),
    beta_ssiv = beta_ssiv,
    beta_ols = beta_ols,
    beta_rf = beta_rf,
    first_stage_pi = first_stage_pi,
    denominator = bx,
    se_homoskedastic = conv$se_hom,
    se_ehw = conv$se_ehw,
    se_regional_cluster = conv$se_reg,
    first_stage_f_hom = f_fs_hom,
    first_stage_f_ehw = f_fs_ehw,
    first_stage_f_cluster = f_fs_reg
  )

  # 3. GPSS (2020) exact Rotemberg weights, industry beta_k, F_k, LOO & overid diagnostics.
  tilde_s <- shares * sqrt_e
  if (control_rank > 0L) {
    tilde_s_p <- tilde_s - q_w %*% crossprod(q_w, tilde_s)
  } else {
    tilde_s_p <- tilde_s
  }
  s_p <- tilde_s_p / sqrt_e

  fs_cov <- as.numeric(crossprod(tilde_s_p, tilde_x_p))
  rf_cov <- as.numeric(crossprod(tilde_s_p, tilde_y_p))
  alpha_w <- (shocks * fs_cov) / bx

  s_k_norm_sq <- colSums(tilde_s_p * tilde_s_p)
  s_k_norm <- sqrt(s_k_norm_sq)
  norm_tilde_x <- sqrt(xx)
  tau_fs <- (.Machine$double.eps^0.75) * s_k_norm * norm_tilde_x
  defined_mask <- abs(fs_cov) > tau_fs
  beta_k <- rep(NA_real_, n_shocks)
  beta_k[defined_mask] <- rf_cov[defined_mask] / fs_cov[defined_mask]

  df_loc <- n_loc - control_rank - 1.0
  df_ratio_inv <- if (df_loc >= 1.0) df_loc / n_loc else 0.0
  phi_ehw <- if (df_loc >= 1.0) n_loc / df_loc else 1.0
  z_crit <- stats::qnorm(1.0 - 0.5 * alpha)

  # Vectorized per-industry EHW first-stage F_k.
  phi_k <- numeric(n_shocks)
  pos_norm <- s_k_norm_sq > 0.0
  phi_k[pos_norm] <- fs_cov[pos_norm] / s_k_norm_sq[pos_norm]
  v_k <- x_p - s_p * rep(phi_k, each = n_loc)
  ehw_den <- colSums((s_p * v_k * e)^2)
  f_k_ehw <- numeric(n_shocks)
  valid_f <- pos_norm & (ehw_den > 0.0)
  f_k_ehw[valid_f] <- (df_ratio_inv * (fs_cov[valid_f]^2)) / ehw_den[valid_f]

  alpha_sum <- sum(alpha_w)
  weighted_beta_sum <- sum(alpha_w[defined_mask] * beta_k[defined_mask])
  decomposition_error <- abs(weighted_beta_sum - beta_ssiv)
  pos_mask <- alpha_w > 0.0
  neg_mask <- alpha_w < 0.0
  positive_weight_sum <- sum(alpha_w[pos_mask])
  negative_weight_sum <- sum(alpha_w[neg_mask])
  negative_weight_count <- as.integer(sum(neg_mask))
  undefined_beta_count <- as.integer(sum(!defined_mask))
  l1_weight_norm <- sum(abs(alpha_w))
  hhi_alpha <- sum(alpha_w * alpha_w)
  eff_rot_ind <- if (hhi_alpha > 0.0) 1.0 / hhi_alpha else 0.0

  top_m <- min(as.integer(top_k), n_shocks)
  # Descending alpha_k, tie-break by ascending index.
  top_indices <- order(-alpha_w, seq_len(n_shocks))[seq_len(top_m)]
  top_k_weight_sum <- sum(alpha_w[top_indices])
  top_industries <- vector("list", top_m)
  for (j in seq_len(top_m)) {
    k <- top_indices[j]
    top_industries[[j]] <- list(
      index = as.integer(k - 1L),
      name = industry_names[k],
      alpha_k = alpha_w[k],
      beta_k = if (defined_mask[k]) beta_k[k] else NA_real_,
      shock_g_k = shocks[k],
      first_stage_f_ehw = f_k_ehw[k]
    )
  }
  class(top_industries) <- "json_array"

  bartik_ar_ci <- single_iv_ar_ci(e, b_p, y_p, x_p, phi_ehw, z_crit)

  loo_rows <- vector("list", top_m)
  for (j in seq_len(top_m)) {
    k <- top_indices[j]
    beta_loo <- (by - shocks[k] * rf_cov[k]) / (bx - shocks[k] * fs_cov[k])
    loo_rows[[j]] <- list(
      excluded_index = as.integer(k - 1L),
      alpha_k = alpha_w[k],
      beta_loo = beta_loo,
      delta_beta = beta_loo - beta_ssiv
    )
  }
  class(loo_rows) <- "json_array"

  # Overidentification diagnostics using full orthonormalized share basis Q_S.
  overid_res <- NULL
  qr_s <- rank_qr_basis(tilde_s_p)
  q_s <- qr_s$q
  r_s <- qr_s$rank
  df_rem <- n_loc - control_rank - r_s
  if (r_s >= 2L && df_rem >= 1L) {
    m_y <- as.numeric(crossprod(q_s, tilde_y_p))
    m_x <- as.numeric(crossprod(q_s, tilde_x_p))
    b2_11 <- sum(m_y * m_y)
    b2_12 <- sum(m_y * m_x)
    b2_22 <- sum(m_x * m_x)
    b2 <- matrix(c(b2_11, b2_12, b2_12, b2_22), nrow = 2L, ncol = 2L)

    u2_11 <- sum(tilde_y_p * tilde_y_p)
    u2_12 <- sum(tilde_y_p * tilde_x_p)
    a2_11 <- max(0.0, u2_11 - b2_11)
    a2_12 <- u2_12 - b2_12
    a2_22 <- max(0.0, xx - b2_22)
    a2 <- matrix(c(a2_11, a2_12, a2_12, a2_22), nrow = 2L, ncol = 2L)

    beta_2sls_shares <- b2_12 / b2_22

    k_class <- function(kappa) {
      omk <- 1.0 - kappa
      (b2_12 + omk * a2_12) / (b2_22 + omk * a2_22)
    }

    # Exact 2x2 generalized eigenvalue via Cholesky of A_2 and Citardauq's formula.
    r_a <- chol(a2)
    inv_r <- backsolve(r_a, diag(2L), upper.tri = TRUE)
    h_mat <- crossprod(inv_r, b2 %*% inv_r)
    h_mat <- 0.5 * (h_mat + t(h_mat))
    tr_h <- h_mat[1L, 1L] + h_mat[2L, 2L]
    det_h <- max(0.0, h_mat[1L, 1L] * h_mat[2L, 2L] - h_mat[1L, 2L] * h_mat[1L, 2L])
    disc_h <- sqrt(max(0.0, (h_mat[1L, 1L] - h_mat[2L, 2L])^2 + 4.0 * h_mat[1L, 2L]^2))
    lambda_min <- if (tr_h + disc_h > 0.0) (2.0 * det_h) / (tr_h + disc_h) else 0.0
    kappa_liml <- 1.0 + max(0.0, lambda_min)

    beta_liml <- k_class(kappa_liml)
    beta_fuller_1 <- k_class(kappa_liml - 1.0 / df_rem)
    beta_fuller_4 <- k_class(kappa_liml - 4.0 / df_rem)

    tilde_u_2sls <- tilde_y_p - beta_2sls_shares * tilde_x_p
    q_u <- as.numeric(crossprod(q_s, tilde_u_2sls))
    overid_df <- as.integer(r_s - 1L)
    sargan_stat <- n_loc * sum(q_u * q_u) / sum(tilde_u_2sls * tilde_u_2sls)
    sargan_p <- stats::pchisq(sargan_stat, df = overid_df, lower.tail = FALSE)

    # Two-step optimal GMM and Hansen J via Sigma_m = Q_S^T diag(u^2) Q_S.
    weighted_q <- q_s * tilde_u_2sls
    sigma_m <- crossprod(weighted_q)
    r_sig <- chol(sigma_m)
    z_x <- backsolve(r_sig, m_x, upper.tri = TRUE, transpose = TRUE)
    w_x <- as.numeric(backsolve(r_sig, z_x, upper.tri = TRUE, transpose = FALSE))
    z_y <- backsolve(r_sig, m_y, upper.tri = TRUE, transpose = TRUE)
    w_y <- as.numeric(backsolve(r_sig, z_y, upper.tri = TRUE, transpose = FALSE))
    beta_gmm2 <- sum(m_x * w_y) / sum(m_x * w_x)
    m_bar <- m_y - beta_gmm2 * m_x
    inv_m_bar <- w_y - beta_gmm2 * w_x
    hansen_j_stat <- max(0.0, sum(m_bar * inv_m_bar))
    hansen_j_p <- stats::pchisq(hansen_j_stat, df = overid_df, lower.tail = FALSE)

    pos_fin <- pos_mask & defined_mask & is.finite(beta_k)
    if (sum(pos_fin) >= 2L) {
      bk_mv <- weighted_mean_var(beta_k[pos_fin], alpha_w[pos_fin])
      beta_k_wsd <- sqrt(max(0.0, bk_mv$var))
    } else {
      beta_k_wsd <- 0.0
    }

    overid_res <- list(
      share_rank = as.integer(r_s),
      overid_df = overid_df,
      beta_2sls_shares = beta_2sls_shares,
      beta_liml = beta_liml,
      kappa_liml = kappa_liml,
      beta_fuller_1 = beta_fuller_1,
      beta_fuller_4 = beta_fuller_4,
      beta_gmm2 = beta_gmm2,
      sargan_stat = sargan_stat,
      sargan_p_value = sargan_p,
      hansen_j_stat = hansen_j_stat,
      hansen_j_p_value = hansen_j_p,
      beta_k_weighted_sd = beta_k_wsd
    )
  }

  rotemberg_res <- list(
    beta_bartik = beta_ssiv,
    alpha_sum = alpha_sum,
    weighted_beta_sum = weighted_beta_sum,
    decomposition_error = decomposition_error,
    positive_weight_sum = positive_weight_sum,
    negative_weight_sum = negative_weight_sum,
    negative_weight_count = negative_weight_count,
    undefined_beta_count = undefined_beta_count,
    l1_weight_norm = l1_weight_norm,
    hhi_alpha = hhi_alpha,
    effective_rotemberg_industries = eff_rot_ind,
    top_k_weight_sum = top_k_weight_sum,
    bartik_ar_ci = bartik_ar_ci,
    top_industries = top_industries,
    overid = overid_res
  )
  if (include_vectors) {
    rotemberg_res$alpha_weights <- structure(as.numeric(alpha_w), class = "json_array")
    rotemberg_res$beta_k <- structure(as.numeric(beta_k), class = "json_array")
  }

  # 4. BHJ (2022) exposure-weighted shock-level SSIV (ssaggregate).
  r_y_all <- as.numeric(crossprod(shares, e * y_p))
  r_x_all <- as.numeric(crossprod(shares, e * x_p))
  r_hat_all <- as.numeric(crossprod(shares, e * resid))

  s_all <- as.numeric(crossprod(shares, e))
  active_mask <- s_all > 0.0
  s_k <- s_all[active_mask]
  s_tilde <- s_k / sum(s_k)
  k_active <- as.integer(length(s_k))

  y_bar <- r_y_all[active_mask] / s_k
  x_bar <- r_x_all[active_mask] / s_k
  g_act <- shocks[active_mask]
  sc_act <- if (!is.null(shock_clusters)) shock_clusters[active_mask] else NULL

  # Shock-level control projection Q = [1] weighted by sqrt(s_k).
  sqrt_s <- sqrt(s_k)
  qr_sc <- rank_qr_basis(matrix(sqrt_s, ncol = 1L))
  q_s_ctrl <- qr_sc$q
  r_q <- qr_sc$rank

  resid_shock <- function(vec) {
    if (r_q == 0L) {
      return(vec)
    }
    tv <- sqrt_s * vec
    as.numeric(tv - q_s_ctrl %*% crossprod(q_s_ctrl, tv)) / sqrt_s
  }

  g_tilde <- resid_shock(g_act)
  y_tilde <- resid_shock(y_bar)
  x_tilde <- resid_shock(x_bar)

  sg_tilde <- s_k * g_tilde
  num_gy <- sum(sg_tilde * y_tilde)
  den_gx <- sum(sg_tilde * x_tilde)
  gg <- sum(sg_tilde * g_tilde)
  beta_bhj <- num_gy / den_gx
  r_shock <- y_tilde - beta_bhj * x_tilde

  iv_scores <- sg_tilde * r_shock
  if (!is.null(sc_act)) {
    iv_meat_vec <- cluster_sum(iv_scores, sc_act)
    n_cl_bhj <- as.integer(length(iv_meat_vec))
    s_cl <- cluster_sum(s_tilde, sc_act)
    hhi_cluster <- sum(s_cl * s_cl)
    max_cluster_share <- max(s_cl)
  } else {
    iv_meat_vec <- iv_scores
    n_cl_bhj <- k_active
    hhi_cluster <- sum(s_tilde * s_tilde)
    max_cluster_share <- max(s_tilde)
  }

  hhi_shock <- sum(s_tilde * s_tilde)
  n_eff_shock <- 1.0 / hhi_shock
  n_eff_cluster <- 1.0 / hhi_cluster
  max_shock_share <- max(s_tilde)

  iv_meat <- sum(iv_meat_vec * iv_meat_vec)
  se_bhj_hc0 <- sqrt(max(0.0, iv_meat)) / abs(den_gx)
  phi_hc1 <- k_active / (k_active - r_q - 1.0)
  se_bhj_hc1 <- sqrt(max(0.0, phi_hc1 * iv_meat)) / abs(den_gx)

  t_bhj <- (beta_bhj - beta0) / se_bhj_hc0
  p_bhj <- 2.0 * stats::pnorm(abs(t_bhj), lower.tail = FALSE)
  ci_bhj <- list(
    type = "bounded",
    lower = beta_bhj - z_crit * se_bhj_hc0,
    upper = beta_bhj + z_crit * se_bhj_hc0
  )

  fs_coef <- den_gx / gg
  fs_scores <- sg_tilde * (x_tilde - fs_coef * g_tilde)
  fs_meat_vec <- if (!is.null(sc_act)) cluster_sum(fs_scores, sc_act) else fs_scores
  fs_se <- sqrt(max(0.0, sum(fs_meat_vec * fs_meat_vec))) / gg
  fs_f_kp <- (fs_coef / fs_se)^2

  rf_coef <- num_gy / gg
  rf_scores <- sg_tilde * (y_tilde - rf_coef * g_tilde)
  rf_meat_vec <- if (!is.null(sc_act)) cluster_sum(rf_scores, sc_act) else rf_scores
  rf_se <- sqrt(max(0.0, sum(rf_meat_vec * rf_meat_vec))) / gg

  g_mv <- weighted_mean_var(g_act, s_tilde)
  g_wmean <- g_mv$mean
  g_wvar <- g_mv$var
  g_resid_sd <- sqrt(max(0.0, sum(s_tilde * g_tilde * g_tilde)))
  g_iqr <- weighted_quantile_step(g_act, s_tilde, 0.75) - weighted_quantile_step(g_act, s_tilde, 0.25)

  between_r2 <- NA_real_
  if (!is.null(sc_act)) {
    if (g_wvar > 0.0) {
      c_w <- cluster_sum(s_tilde, sc_act)
      c_g <- cluster_sum(s_tilde * g_act, sc_act) / c_w
      b_var <- sum(c_w * (c_g - g_wmean)^2)
      between_r2 <- min(1.0, max(0.0, b_var / g_wvar))
    } else {
      between_r2 <- 0.0
    }
  }

  ss_mv <- weighted_mean_var(share_sums, e)

  bhj_res <- list(
    beta_bhj = beta_bhj,
    se_bhj = se_bhj_hc0,
    t_stat = t_bhj,
    p_value = p_bhj,
    ci = ci_bhj,
    first_stage_coef = fs_coef,
    first_stage_se = fs_se,
    first_stage_f_kp = fs_f_kp,
    reduced_form_coef = rf_coef,
    reduced_form_se = rf_se,
    shock_control_rank = as.integer(r_q),
    k_active = k_active,
    hhi_shock = hhi_shock,
    n_eff_shock = n_eff_shock,
    max_shock_share = max_shock_share,
    n_clusters = n_cl_bhj,
    hhi_cluster = hhi_cluster,
    n_eff_cluster = n_eff_cluster,
    max_cluster_share = max_cluster_share,
    share_sum_min = min(share_sums),
    share_sum_max = max(share_sums),
    share_sum_sd = sqrt(max(0.0, ss_mv$var)),
    share_sum_in_controls = share_sum_in_controls,
    parity_diff_vs_ssiv = abs(beta_bhj - beta_ssiv),
    shock_summary = list(
      weighted_mean = g_wmean,
      weighted_sd = sqrt(max(0.0, g_wvar)),
      residualized_sd = g_resid_sd,
      weighted_iqr = g_iqr,
      min = min(g_act),
      max = max(g_act),
      between_cluster_r2 = between_r2
    )
  )

  # 5. AKM and AKM0 (2019): Projected shock recovery (pivoted QR with SVD fallback) + Observed.
  g_proj <- NULL
  if (n_loc >= n_shocks && n_shocks > 0L) {
    qr_ts <- qr(tilde_s, LAPACK = TRUE)
    diag_r <- abs(qr_ts$qr[cbind(seq_len(n_shocks), seq_len(n_shocks))])
    tol_qr <- max(n_loc, n_shocks) * .Machine$double.eps * max(diag_r)
    if (length(diag_r) == n_shocks && all(diag_r > tol_qr)) {
      g_proj <- as.numeric(qr.coef(qr_ts, tilde_b_p))
    }
  }
  if (is.null(g_proj) || any(!is.finite(g_proj))) {
    sv <- svd(tilde_s)
    d_sv <- sv$d
    tol_sv <- max(n_loc, n_shocks) * .Machine$double.eps * (if (length(d_sv) > 0L) d_sv[1L] else 0.0)
    keep_sv <- d_sv > tol_sv
    if (any(keep_sv)) {
      u_k <- sv$u[, keep_sv, drop = FALSE]
      v_k <- sv$v[, keep_sv, drop = FALSE]
      d_k <- d_sv[keep_sv]
      ut_b <- as.numeric(crossprod(u_k, tilde_b_p))
      g_proj <- as.numeric(v_k %*% (ut_b / d_k))
    } else {
      g_proj <- numeric(n_shocks)
    }
  }

  akm_proj <- akm_from_shocks(
    g_proj, e, r_y_all, r_x_all, r_hat_all, b_p, by, bx, beta_ssiv, resid,
    shock_clusters, region_clusters, n_loc, control_rank, alpha = alpha, beta0 = beta0
  )

  g_obs_full <- numeric(n_shocks)
  g_obs_full[active_mask] <- g_tilde
  akm_obs <- akm_from_shocks(
    g_obs_full, e, r_y_all, r_x_all, r_hat_all, b_p, by, bx, beta_ssiv, resid,
    shock_clusters, region_clusters, n_loc, control_rank, alpha = alpha, beta0 = beta0
  )

  list(
    n_locations = as.integer(n_loc),
    n_shocks = as.integer(n_shocks),
    control_rank = as.integer(control_rank),
    beta_ssiv = beta_ssiv,
    se_ehw = conv$se_ehw,
    alpha_sum = alpha_sum,
    decomposition_error = decomposition_error,
    beta_bhj = beta_bhj,
    se_bhj = se_bhj_hc0,
    se_bhj_hc1 = se_bhj_hc1,
    n_eff_shock = n_eff_shock,
    first_stage_f_kp = fs_f_kp,
    se_akm = akm_proj$se_akm,
    se_akm_observed = akm_obs$se_akm,
    se_akm0_effective = akm_proj$se_akm0_effective,
    first_stage_f_akm = akm_proj$first_stage_f_akm,
    ssiv = ssiv_res,
    rotemberg = rotemberg_res,
    leave_one_out_top_k = loo_rows,
    bhj = bhj_res,
    akm = akm_proj,
    akm_observed = akm_obs
  )
}

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_format_scalar <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(as.character(x))
  }
  if (is.double(x)) {
    if (!is.finite(x)) return("null")
    if (x == 0.0) return("0")
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }
  stop(sprintf("Unsupported JSON scalar type: %s", typeof(x)), call. = FALSE)
}

to_json <- function(x, indent = 0L) {
  if (is.null(x)) {
    return("null")
  }
  is_arr <- inherits(x, "json_array")
  if (is_arr) {
    n <- length(x)
    if (n == 0L) {
      return("[]")
    }
    if (is.list(x)) {
      pad_in <- strrep("  ", indent + 1L)
      pad_out <- strrep("  ", indent)
      items <- vapply(seq_len(n), function(i) to_json(x[[i]], indent + 1L), character(1L))
      return(paste0("[\n", paste0(pad_in, items, collapse = ",\n"), "\n", pad_out, "]"))
    }
    items <- vapply(seq_len(n), function(i) json_format_scalar(x[i]), character(1L))
    return(paste0("[", paste(items, collapse = ", "), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    n <- length(x)
    if (is.null(nms)) {
      if (n == 0L) {
        return("[]")
      }
      pad_in <- strrep("  ", indent + 1L)
      pad_out <- strrep("  ", indent)
      items <- vapply(seq_len(n), function(i) to_json(x[[i]], indent + 1L), character(1L))
      return(paste0("[\n", paste0(pad_in, items, collapse = ",\n"), "\n", pad_out, "]"))
    }
    if (n == 0L) {
      return("{}")
    }
    pad_in <- strrep("  ", indent + 1L)
    pad_out <- strrep("  ", indent)
    entries <- vapply(seq_len(n), function(i) {
      paste0(pad_in, json_escape_string(nms[i]), ": ", to_json(x[[i]], indent + 1L))
    }, character(1L))
    return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad_out, "}"))
  }
  if (length(x) == 1L) {
    return(json_format_scalar(x))
  }
  items <- vapply(seq_along(x), function(i) json_format_scalar(x[i]), character(1L))
  paste0("[", paste(items, collapse = ", "), "]")
}

resolve_repo_root <- function() {
  if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    return(".")
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- sub("^--file=", "", file_arg[1L])
    script_dir <- dirname(normalizePath(script_path, mustWork = FALSE))
    cand_root <- dirname(script_dir)
    if (file.exists(file.path(cand_root, "benchmarks", "data", "parity.csv"))) {
      return(cand_root)
    }
  }
  "."
}

main <- function() {
  repo_root <- resolve_repo_root()
  parity_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_csv <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  output_json <- file.path(repo_root, "benchmarks", "r_results.json")

  # 1. Parity runs on parity.csv (1 cold + 3 warm runs, matching Rust & Python)
  t_pl0 <- proc.time()[["elapsed"]]
  parity_data <- load_wide_shift_share_csv(parity_csv)
  parity_load_ms <- (proc.time()[["elapsed"]] - t_pl0) * 1000.0
  t_pc0 <- proc.time()[["elapsed"]]
  parity_metrics <- estimate_full_suite(parity_data, include_vectors = TRUE)
  parity_cold_ms <- (proc.time()[["elapsed"]] - t_pc0) * 1000.0
  parity_runs_ms <- numeric(3L)
  for (iter in seq_len(3L)) {
    t_p0 <- proc.time()[["elapsed"]]
    parity_metrics <- estimate_full_suite(parity_data, include_vectors = TRUE)
    parity_runs_ms[iter] <- (proc.time()[["elapsed"]] - t_p0) * 1000.0
  }
  parity_ms <- stats::median(parity_runs_ms)

  # 2. Timed scale runs on scale.csv (1 cold + 3 warm runs, or 1 if >15s per run; capped <60s total)
  t_sl0 <- proc.time()[["elapsed"]]
  scale_data <- load_wide_shift_share_csv(scale_csv)
  scale_load_ms <- (proc.time()[["elapsed"]] - t_sl0) * 1000.0
  t_sc0 <- proc.time()[["elapsed"]]
  scale_res <- estimate_full_suite(scale_data, include_vectors = TRUE)
  scale_cold_ms <- (proc.time()[["elapsed"]] - t_sc0) * 1000.0
  scale_runs_ms <- numeric(0L)
  total_scale_ms <- scale_cold_ms
  if (scale_cold_ms > 15000.0) {
    scale_runs_ms <- c(scale_cold_ms)
  } else {
    for (iter in seq_len(3L)) {
      t_s0 <- proc.time()[["elapsed"]]
      scale_res <- estimate_full_suite(scale_data, include_vectors = TRUE)
      elapsed_ms <- (proc.time()[["elapsed"]] - t_s0) * 1000.0
      scale_runs_ms <- c(scale_runs_ms, elapsed_ms)
      total_scale_ms <- total_scale_ms + elapsed_ms
      if (total_scale_ms > 45000.0) {
        break
      }
    }
  }
  scale_ms_median <- stats::median(scale_runs_ms)
  scale_n <- as.integer(scale_res$n_locations)

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    parity_load_ms = parity_load_ms,
    parity_cold_ms = parity_cold_ms,
    parity_ms = parity_ms,
    parity_runs_ms = structure(as.numeric(parity_runs_ms), class = "json_array"),
    scale_load_ms = scale_load_ms,
    scale_cold_ms = scale_cold_ms,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = structure(as.numeric(scale_runs_ms), class = "json_array"),
    scale_n = scale_n,
    parity_metrics = parity_metrics,
    scale_metrics = scale_res
  )

  json_text <- paste0(to_json(payload, 0L), "\n")
  writeLines(json_text, con = output_json, useBytes = TRUE, sep = "")

  cat(sprintf(
    "Wrote %s | R=%s | parity_ms=%.3f | scale_ms_median=%.3f (runs=%d, n=%d) | beta_ssiv=%.12f | se_bhj=%.12f | se_akm=%.12f\n",
    output_json,
    R.version.string,
    parity_ms,
    scale_ms_median,
    length(scale_runs_ms),
    scale_n,
    parity_metrics$beta_ssiv,
    parity_metrics$se_bhj,
    parity_metrics$se_akm
  ))
}

main()
