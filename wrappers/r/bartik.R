# Zero-extra-crate R wrapper for the pure-Rust `bartik-rs` engine.
#
# Calls the compiled `bartik` binary (crate `bartik-cli`) using `data.table::fwrite`
# for fast CSV marshaling and returns a tidy `bartik_result` list containing tidy
# `data.frame` tables (`summary`, `top_industries`, `rotemberg_weights`,
# `leave_one_out`, `overid`) plus full scalar and nested diagnostic sections.
#
# Dependencies:
#   - Base R + `data.table` (falls back to `utils::write.csv` if unavailable).
#   - Uses `jsonlite::fromJSON` when installed; includes a zero-dependency base-R
#     JSON parser fallback so no extra packages are required.
#
# Quick example:
#   source("wrappers/r/bartik.R")
#   res <- bartik_estimate_csv("benchmarks/data/parity.csv")
#   print(res)
#   res$summary
#   head(res$rotemberg_weights)

# Capture wrapper script directory at `source()` time (when available) so
# `find_bartik_binary()` still locates `<repo>/target/{release,debug}/bartik`
# after `setwd()`.
.bartik_wrapper_dir <- local({
  dir_out <- ""
  n_frames <- sys.nframe()
  for (i in rev(seq_len(n_frames))) {
    ofile <- sys.frame(i)$ofile
    if (!is.null(ofile) && is.character(ofile) && length(ofile) == 1L && nzchar(ofile)) {
      dir_out <- dirname(normalizePath(ofile, mustWork = FALSE))
      break
    }
  }
  dir_out
})

#' Locate the compiled `bartik` (`bartik-cli`) Rust executable.
#'
#' @param binary Optional explicit path to the compiled binary.
#' @return Normalized path to the `bartik` executable.
find_bartik_binary <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  bin_names <- if (is_win) {
    c("bartik.exe", "bartik-cli.exe", "bartik", "bartik-cli")
  } else {
    c("bartik", "bartik-cli")
  }

  is_executable <- function(p) {
    if (is.null(p) || !nzchar(p) || !file.exists(p) || dir.exists(p)) {
      return(FALSE)
    }
    is_win || (file.access(p, mode = 1L) == 0L)
  }

  if (!is.null(binary)) {
    p <- path.expand(as.character(binary)[1L])
    if (is_executable(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("Specified bartik binary is not executable: %s", p), call. = FALSE)
  }

  for (env_var in c("BARTIK_BIN", "BARTIK_CLI")) {
    val <- Sys.getenv(env_var, unset = "")
    if (nzchar(val)) {
      p <- path.expand(val)
      if (is_executable(p)) {
        return(normalizePath(p, mustWork = TRUE))
      }
    }
  }

  target_roots <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    target_roots <- c(target_roots, path.expand(cargo_target))
  }
  target_roots <- c(
    target_roots,
    file.path(getwd(), "target"),
    file.path(getwd(), "..", "..", "target")
  )

  # Also inspect script directory if sourced via `source()` or `Rscript`.
  if (exists(".bartik_wrapper_dir", inherits = TRUE) && nzchar(.bartik_wrapper_dir)) {
    target_roots <- c(target_roots, file.path(.bartik_wrapper_dir, "..", "..", "target"))
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    target_roots <- c(target_roots, file.path(script_dir, "..", "..", "target"))
  }

  for (root in unique(target_roots)) {
    for (profile in c("release", "debug")) {
      for (name in bin_names) {
        cand <- file.path(root, profile, name)
        if (is_executable(cand)) {
          return(normalizePath(cand, mustWork = TRUE))
        }
      }
    }
  }

  for (name in bin_names) {
    found <- unname(Sys.which(name))
    if (nzchar(found) && is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate the compiled 'bartik' binary (crate bartik-cli). ",
      "Run 'cargo build --release' in the bartik-rs repository, pass binary='/path/to/bartik', ",
      "or set the BARTIK_BIN environment variable."
    ),
    call. = FALSE
  )
}

# Zero-dependency base-R JSON parser fallback (used only when `jsonlite` is absent).
.bartik_parse_json <- function(txt) {
  if (length(txt) > 1L) {
    txt <- paste(txt, collapse = "\n")
  }
  pattern <- paste0(
    "\"(?:\\\\.|[^\"\\\\])*\"",
    "|-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?",
    "|true|false|null",
    "|[\\{\\}\\[\\]:,]"
  )
  m <- gregexpr(pattern, txt, perl = TRUE)
  tokens <- regmatches(txt, m)[[1L]]
  n_tok <- length(tokens)
  if (n_tok == 0L) {
    stop("Empty JSON output from bartik CLI", call. = FALSE)
  }

  state <- new.env(parent = emptyenv())
  state$pos <- 1L

  decode_str <- function(tok) {
    raw_str <- substr(tok, 2L, nchar(tok) - 1L)
    if (!grepl("\\", raw_str, fixed = TRUE)) {
      return(raw_str)
    }
    chars <- strsplit(raw_str, "", fixed = TRUE)[[1L]]
    n_ch <- length(chars)
    out <- character(n_ch)
    out_i <- 0L
    i <- 1L
    while (i <= n_ch) {
      ch <- chars[i]
      if (ch == "\\" && i < n_ch) {
        nxt <- chars[i + 1L]
        out_i <- out_i + 1L
        if (nxt == "n") {
          out[out_i] <- "\n"
          i <- i + 2L
        } else if (nxt == "r") {
          out[out_i] <- "\r"
          i <- i + 2L
        } else if (nxt == "t") {
          out[out_i] <- "\t"
          i <- i + 2L
        } else if (nxt == "b") {
          out[out_i] <- "\b"
          i <- i + 2L
        } else if (nxt == "f") {
          out[out_i] <- "\f"
          i <- i + 2L
        } else if (nxt == "u" && (i + 5L) <= n_ch) {
          hex <- paste0(chars[(i + 2L):(i + 5L)], collapse = "")
          out[out_i] <- intToUtf8(strtoi(hex, base = 16L))
          i <- i + 6L
        } else {
          out[out_i] <- nxt
          i <- i + 2L
        }
      } else {
        out_i <- out_i + 1L
        out[out_i] <- ch
        i <- i + 1L
      }
    }
    paste0(out[seq_len(out_i)], collapse = "")
  }

  parse_value <- function() {
    tok <- tokens[state$pos]
    state$pos <- state$pos + 1L
    first <- substr(tok, 1L, 1L)
    if (first == "{") {
      obj <- list()
      if (tokens[state$pos] == "}") {
        state$pos <- state$pos + 1L
        return(obj)
      }
      repeat {
        key <- decode_str(tokens[state$pos])
        state$pos <- state$pos + 2L # skip key and ':'
        val <- parse_value()
        obj[[key]] <- val
        sep <- tokens[state$pos]
        state$pos <- state$pos + 1L
        if (sep == "}") {
          break
        }
      }
      return(obj)
    }
    if (first == "[") {
      arr <- list()
      if (tokens[state$pos] == "]") {
        state$pos <- state$pos + 1L
        return(arr)
      }
      idx <- 1L
      repeat {
        arr[[idx]] <- parse_value()
        idx <- idx + 1L
        sep <- tokens[state$pos]
        state$pos <- state$pos + 1L
        if (sep == "]") {
          break
        }
      }
      return(arr)
    }
    if (first == "\"") {
      return(decode_str(tok))
    }
    if (tok == "true") return(TRUE)
    if (tok == "false") return(FALSE)
    if (tok == "null") return(NULL)
    as.numeric(tok)
  }

  parse_value()
}

.bartik_read_json_file <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = FALSE))
  }
  lines <- readLines(path, warn = FALSE, encoding = "UTF-8")
  .bartik_parse_json(lines)
}

.bartik_ci_bounds <- function(ci_obj) {
  if (is.null(ci_obj)) {
    return(list(lower = NA_real_, upper = NA_real_, type = "missing"))
  }
  ci_type <- as.character(ci_obj$type %||% "unknown")
  if (identical(ci_type, "bounded")) {
    return(list(lower = as.numeric(ci_obj$lower), upper = as.numeric(ci_obj$upper), type = ci_type))
  }
  if (identical(ci_type, "half_line_lower")) {
    return(list(lower = as.numeric(ci_obj$lower), upper = Inf, type = ci_type))
  }
  if (identical(ci_type, "half_line_upper")) {
    return(list(lower = -Inf, upper = as.numeric(ci_obj$upper), type = ci_type))
  }
  if (identical(ci_type, "whole_line")) {
    return(list(lower = -Inf, upper = Inf, type = ci_type))
  }
  list(lower = NA_real_, upper = NA_real_, type = ci_type)
}

`%||%` <- function(x, y) if (is.null(x)) y else x

.bartik_num <- function(x, default = NA_real_) {
  if (is.null(x) || length(x) == 0L) default else as.numeric(x)[1L]
}

.bartik_encode_cluster_numeric <- function(vec) {
  chars <- trimws(as.character(vec))
  as.numeric(match(chars, unique(chars)) - 1L)
}

.bartik_csv_escape <- function(x) {
  s <- as.character(x)
  needs_q <- grepl("[\",\r\n]", s)
  if (any(needs_q)) {
    s[needs_q] <- paste0("\"", gsub("\"", "\"\"", s[needs_q], fixed = TRUE), "\"")
  }
  s
}

.bartik_write_wide_csv_base <- function(
  csv_path, y_vec, x_vec, s_mat, g_vec, ctrl_mat, w_vec, region_clusters, shock_clusters
) {
  n_loc <- length(y_vec)
  n_shocks <- ncol(s_mat)
  n_ctrl <- if (is.null(ctrl_mat)) 0L else ncol(ctrl_mat)
  has_w <- !is.null(w_vec)
  has_rc <- !is.null(region_clusters)
  has_sc <- !is.null(shock_clusters)

  hdr <- c("row_type", "y", "x")
  if (has_w) hdr <- c(hdr, "weight")
  if (has_rc) hdr <- c(hdr, "region_cluster")
  if (n_ctrl > 0L) hdr <- c(hdr, sprintf("w_%d", seq_len(n_ctrl) - 1L))
  hdr <- c(hdr, sprintf("s_%d", seq_len(n_shocks) - 1L))

  n_meta_cols <- 2L + as.integer(has_w) + as.integer(has_rc) + n_ctrl
  meta_zeros <- paste(rep("0", n_meta_cols), collapse = ",")

  lines <- character(1L + 1L + as.integer(has_sc) + n_loc)
  lines[1L] <- paste(hdr, collapse = ",")
  lines[2L] <- paste(c("shock", meta_zeros, sprintf("%.17e", g_vec)), collapse = ",")
  offset <- 2L
  if (has_sc) {
    offset <- offset + 1L
    lines[offset] <- paste(c("shock_cluster", meta_zeros, .bartik_csv_escape(shock_clusters)), collapse = ",")
  }

  fmt_y <- sprintf("%.17e", y_vec)
  fmt_x <- sprintf("%.17e", x_vec)
  fmt_w <- if (has_w) sprintf("%.17e", w_vec) else NULL
  fmt_rc <- if (has_rc) .bartik_csv_escape(region_clusters) else NULL
  fmt_ctrl <- if (n_ctrl > 0L) matrix(sprintf("%.17e", ctrl_mat), nrow = n_loc, ncol = n_ctrl) else NULL
  fmt_s <- matrix(sprintf("%.17e", s_mat), nrow = n_loc, ncol = n_shocks)

  for (i in seq_len(n_loc)) {
    parts <- c("obs", fmt_y[i], fmt_x[i])
    if (has_w) parts <- c(parts, fmt_w[i])
    if (has_rc) parts <- c(parts, fmt_rc[i])
    if (n_ctrl > 0L) parts <- c(parts, fmt_ctrl[i, ])
    parts <- c(parts, fmt_s[i, ])
    lines[offset + i] <- paste(parts, collapse = ",")
  }

  con <- file(csv_path, open = "wb")
  on.exit(close(con), add = TRUE)
  writeLines(lines, con = con, sep = "\n", useBytes = TRUE)
}

.bartik_invoke_cli <- function(
  bin_path,
  subcommand,
  csv_path,
  out_json,
  alpha,
  beta0,
  dof,
  shock_mode,
  auto_share_sum,
  reduced_form,
  skip_overid,
  threads
) {
  cli_args <- c(
    subcommand,
    "--input", shQuote(csv_path),
    "--output", shQuote(out_json),
    "--alpha", format(alpha, digits = 17L, scientific = FALSE),
    "--beta0", format(beta0, digits = 17L, scientific = FALSE)
  )
  if (!identical(subcommand, "parity")) {
    cli_args <- c(cli_args, "--dof", dof, "--shock-mode", shock_mode)
  }
  if (isTRUE(auto_share_sum)) {
    cli_args <- c(cli_args, "--auto-share-sum")
  }
  if (isTRUE(reduced_form) && !identical(subcommand, "parity")) {
    cli_args <- c(cli_args, "--reduced-form")
  }
  if (isTRUE(skip_overid)) {
    cli_args <- c(cli_args, "--skip-overid")
  }
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }

  cmd <- if (grepl("[[:space:]]", bin_path)) shQuote(bin_path) else bin_path
  out <- suppressWarnings(system2(cmd, args = cli_args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    msg <- paste(out, collapse = "\n")
    stop(sprintf("bartik %s failed (exit %d): %s", subcommand, status, msg), call. = FALSE)
  }
  if (!file.exists(out_json)) {
    stop(sprintf("bartik %s did not create output file: %s", subcommand, out_json), call. = FALSE)
  }
  .bartik_read_json_file(out_json)
}

.bartik_validate_options <- function(alpha, beta0, threads) {
  if (!is.numeric(alpha) || length(alpha) != 1L || !is.finite(alpha) || alpha <= 0.0 || alpha >= 1.0) {
    stop("alpha must be a finite scalar in (0, 1)", call. = FALSE)
  }
  if (!is.numeric(beta0) || length(beta0) != 1L || !is.finite(beta0)) {
    stop("beta0 must be a finite scalar", call. = FALSE)
  }
  if (!is.null(threads) && (!is.numeric(threads) || length(threads) != 1L || !is.finite(threads) || threads < 1L)) {
    stop("threads must be a positive integer or NULL", call. = FALSE)
  }
}

.bartik_format_result <- function(payload, industry_names = NULL, shocks_input = NULL, alpha = 0.05, beta0 = 0.0) {
  ssiv <- payload$ssiv
  rot <- payload$rotemberg
  bhj <- payload$bhj
  akm <- payload$akm
  z_crit <- stats::qnorm(1.0 - alpha / 2.0)

  # Build tidy inference summary data.frame.
  beta_ssiv <- .bartik_num(ssiv$beta_ssiv)
  se_hom <- .bartik_num(ssiv$se_homoskedastic)
  se_ehw <- .bartik_num(ssiv$se_ehw)
  se_rcl <- .bartik_num(ssiv$se_regional_cluster)

  bhj_ci <- .bartik_ci_bounds(bhj$ci)
  akm_ci <- .bartik_ci_bounds(akm$ci_akm)
  akm0_ci <- .bartik_ci_bounds(akm$ci_akm0)
  se_akm0_default <- if (akm0_ci$type %in% c("two_rays", "whole_line", "half_line_lower", "half_line_upper")) Inf else NA_real_
  se_akm0_eff <- .bartik_num(akm$se_akm0_effective, default = se_akm0_default)

  est_names <- c("SSIV (Hom)", "SSIV (EHW)")
  est_vals <- c(beta_ssiv, beta_ssiv)
  est_ses <- c(se_hom, se_ehw)
  est_ts <- c((beta_ssiv - beta0) / se_hom, (beta_ssiv - beta0) / se_ehw)
  est_ps <- 2.0 * stats::pnorm(-abs(est_ts))
  est_lo <- c(beta_ssiv - z_crit * se_hom, beta_ssiv - z_crit * se_ehw)
  est_hi <- c(beta_ssiv + z_crit * se_hom, beta_ssiv + z_crit * se_ehw)
  est_ci_types <- c("bounded", "bounded")

  if (!is.na(se_rcl)) {
    t_rcl <- (beta_ssiv - beta0) / se_rcl
    est_names <- c(est_names, "SSIV (Reg Cluster)")
    est_vals <- c(est_vals, beta_ssiv)
    est_ses <- c(est_ses, se_rcl)
    est_ts <- c(est_ts, t_rcl)
    est_ps <- c(est_ps, 2.0 * stats::pnorm(-abs(t_rcl)))
    est_lo <- c(est_lo, beta_ssiv - z_crit * se_rcl)
    est_hi <- c(est_hi, beta_ssiv + z_crit * se_rcl)
    est_ci_types <- c(est_ci_types, "bounded")
  }

  est_names <- c(est_names, "BHJ (2022)", "AKM (2019)", "AKM0 (2019)")
  est_vals <- c(est_vals, .bartik_num(bhj$beta_bhj), .bartik_num(akm$beta_hat), .bartik_num(akm$beta_hat))
  est_ses <- c(est_ses, .bartik_num(bhj$se_bhj), .bartik_num(akm$se_akm), se_akm0_eff)
  est_ts <- c(est_ts, .bartik_num(bhj$t_stat), .bartik_num(akm$t_stat_akm), .bartik_num(akm$akm0_t_stat))
  est_ps <- c(est_ps, .bartik_num(bhj$p_value), .bartik_num(akm$p_value_akm), .bartik_num(akm$akm0_p_value))
  est_lo <- c(est_lo, bhj_ci$lower, akm_ci$lower, akm0_ci$lower)
  est_hi <- c(est_hi, bhj_ci$upper, akm_ci$upper, akm0_ci$upper)
  est_ci_types <- c(est_ci_types, bhj_ci$type, akm_ci$type, akm0_ci$type)

  summary_df <- data.frame(
    estimator = est_names,
    estimate = est_vals,
    se = est_ses,
    t_stat = est_ts,
    p_value = est_ps,
    ci_lower = est_lo,
    ci_upper = est_hi,
    ci_type = est_ci_types,
    stringsAsFactors = FALSE
  )

  # Tidy top Rotemberg industries table.
  top_list <- rot$top_industries %||% list()
  if (length(top_list) > 0L) {
    top_idx <- vapply(top_list, function(r) as.integer(r$index), integer(1L))
    top_name <- vapply(seq_along(top_list), function(i) {
      idx <- top_idx[i]
      if (!is.null(industry_names) && idx >= 0L && (idx + 1L) <= length(industry_names)) {
        as.character(industry_names[idx + 1L])
      } else {
        as.character(top_list[[i]]$name %||% sprintf("ind_%d", idx))
      }
    }, character(1L))
    top_df <- data.frame(
      index = top_idx,
      name = top_name,
      alpha_k = vapply(top_list, function(r) .bartik_num(r$alpha_k), numeric(1L)),
      beta_k = vapply(top_list, function(r) .bartik_num(r$beta_k), numeric(1L)),
      shock_g_k = vapply(top_list, function(r) .bartik_num(r$shock_g_k), numeric(1L)),
      first_stage_f_ehw = vapply(top_list, function(r) .bartik_num(r$first_stage_f_ehw), numeric(1L)),
      stringsAsFactors = FALSE
    )
  } else {
    top_df <- data.frame(
      index = integer(0L),
      name = character(0L),
      alpha_k = numeric(0L),
      beta_k = numeric(0L),
      shock_g_k = numeric(0L),
      first_stage_f_ehw = numeric(0L),
      stringsAsFactors = FALSE
    )
  }

  # Full K-row Rotemberg weights table (when vectors are included).
  rot_weights_df <- NULL
  if (!is.null(rot$alpha_weights) && !is.null(rot$beta_k)) {
    k_len <- length(rot$alpha_weights)
    all_names <- if (!is.null(industry_names) && length(industry_names) == k_len) {
      as.character(industry_names)
    } else {
      paste0("ind_", seq.int(0L, k_len - 1L))
    }
    rot_weights_df <- data.frame(
      index = seq.int(0L, k_len - 1L),
      name = all_names,
      alpha_k = vapply(rot$alpha_weights, .bartik_num, numeric(1L)),
      beta_k = vapply(rot$beta_k, .bartik_num, numeric(1L)),
      stringsAsFactors = FALSE
    )
    if (!is.null(shocks_input) && length(shocks_input) == k_len) {
      rot_weights_df$shock_g_k <- as.numeric(shocks_input)
    }
  }

  # Leave-one-out stability table.
  loo_df <- NULL
  if (!is.null(payload$leave_one_out_top_k) && length(payload$leave_one_out_top_k) > 0L) {
    loo_rows <- payload$leave_one_out_top_k
    loo_idx <- vapply(loo_rows, function(r) as.integer(r$excluded_index), integer(1L))
    loo_name <- if (!is.null(industry_names)) {
      vapply(loo_idx, function(i) industry_names[i + 1L], character(1L))
    } else {
      paste0("ind_", loo_idx)
    }
    loo_df <- data.frame(
      excluded_index = loo_idx,
      name = loo_name,
      alpha_k = vapply(loo_rows, function(r) .bartik_num(r$alpha_k), numeric(1L)),
      beta_loo = vapply(loo_rows, function(r) .bartik_num(r$beta_loo), numeric(1L)),
      delta_beta = vapply(loo_rows, function(r) .bartik_num(r$delta_beta), numeric(1L)),
      stringsAsFactors = FALSE
    )
  }

  # Overidentification summary table.
  overid_df <- NULL
  if (!is.null(rot$overid)) {
    ov <- rot$overid
    overid_df <- data.frame(
      metric = c(
        "beta_2sls_shares", "beta_liml", "kappa_liml", "beta_fuller_1",
        "beta_fuller_4", "beta_gmm2", "sargan_stat", "sargan_p_value",
        "hansen_j_stat", "hansen_j_p_value", "share_rank", "overid_df"
      ),
      value = c(
        .bartik_num(ov$beta_2sls_shares),
        .bartik_num(ov$beta_liml),
        .bartik_num(ov$kappa_liml),
        .bartik_num(ov$beta_fuller_1),
        .bartik_num(ov$beta_fuller_4),
        .bartik_num(ov$beta_gmm2),
        .bartik_num(ov$sargan_stat),
        .bartik_num(ov$sargan_p_value),
        .bartik_num(ov$hansen_j_stat),
        .bartik_num(ov$hansen_j_p_value),
        .bartik_num(ov$share_rank),
        .bartik_num(ov$overid_df)
      ),
      stringsAsFactors = FALSE
    )
  }

  scalars <- list(
    n_locations = as.integer(payload$n_locations),
    n_shocks = as.integer(payload$n_shocks),
    control_rank = as.integer(payload$control_rank),
    threads = as.integer(payload$threads %||% 1L),
    load_ms = .bartik_num(payload$load_ms, default = 0.0),
    elapsed_ms = .bartik_num(payload$elapsed_ms, default = 0.0),
    beta_ssiv = beta_ssiv,
    beta_ols = .bartik_num(ssiv$beta_ols),
    beta_rf = .bartik_num(ssiv$beta_rf),
    first_stage_pi = .bartik_num(ssiv$first_stage_pi),
    se_homoskedastic = se_hom,
    se_ehw = se_ehw,
    se_regional_cluster = se_rcl,
    first_stage_f_hom = .bartik_num(ssiv$first_stage_f_hom),
    first_stage_f_ehw = .bartik_num(ssiv$first_stage_f_ehw),
    first_stage_f_cluster = .bartik_num(ssiv$first_stage_f_cluster),
    alpha_sum = .bartik_num(rot$alpha_sum),
    decomposition_error = .bartik_num(rot$decomposition_error),
    effective_rotemberg_industries = .bartik_num(rot$effective_rotemberg_industries),
    beta_bhj = .bartik_num(bhj$beta_bhj),
    se_bhj = .bartik_num(bhj$se_bhj),
    first_stage_f_kp = .bartik_num(bhj$first_stage_f_kp),
    n_eff_shock = .bartik_num(bhj$n_eff_shock),
    n_eff_cluster = .bartik_num(bhj$n_eff_cluster),
    parity_diff_vs_ssiv = .bartik_num(bhj$parity_diff_vs_ssiv),
    se_akm = .bartik_num(akm$se_akm),
    se_akm0_effective = se_akm0_eff,
    first_stage_f_akm = .bartik_num(akm$first_stage_f_akm)
  )

  structure(
    list(
      summary = summary_df,
      top_industries = top_df,
      rotemberg_weights = rot_weights_df,
      leave_one_out = loo_df,
      overid = overid_df,
      scalars = scalars,
      ssiv = ssiv,
      rotemberg = rot,
      bhj = bhj,
      akm = akm,
      akm_observed = payload$akm_observed,
      raw = payload
    ),
    class = "bartik_result"
  )
}

.bartik_run_csv <- function(
  csv_path,
  alpha,
  beta0,
  dof,
  shock_mode,
  auto_share_sum,
  reduced_form,
  skip_overid,
  threads,
  include_vectors,
  industry_names,
  shocks_input,
  bin_path
) {
  tmp_out_dir <- tempfile("bartik_r_out_")
  dir.create(tmp_out_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_out_dir, recursive = TRUE, force = TRUE), add = TRUE)

  out_json <- file.path(tmp_out_dir, "result.json")
  use_parity <- isTRUE(include_vectors) &&
    !isTRUE(reduced_form) &&
    identical(dof, "hc0") &&
    identical(shock_mode, "projected")

  if (use_parity) {
    payload <- .bartik_invoke_cli(
      bin_path, "parity", csv_path, out_json,
      alpha, beta0, dof, shock_mode, auto_share_sum, FALSE, skip_overid, threads
    )
  } else {
    payload <- .bartik_invoke_cli(
      bin_path, "estimate", csv_path, out_json,
      alpha, beta0, dof, shock_mode, auto_share_sum, reduced_form, skip_overid, threads
    )
    if (isTRUE(include_vectors) && !isTRUE(reduced_form)) {
      vec_json <- file.path(tmp_out_dir, "vectors.json")
      vec_payload <- .bartik_invoke_cli(
        bin_path, "parity", csv_path, vec_json,
        alpha, beta0, "hc0", "projected", auto_share_sum, FALSE, TRUE, threads
      )
      payload$rotemberg$alpha_weights <- vec_payload$rotemberg$alpha_weights
      payload$rotemberg$beta_k <- vec_payload$rotemberg$beta_k
      payload$leave_one_out_top_k <- vec_payload$leave_one_out_top_k
    }
  }

  .bartik_format_result(
    payload,
    industry_names = industry_names,
    shocks_input = shocks_input,
    alpha = alpha,
    beta0 = beta0
  )
}

#' Estimate Shift-Share (Bartik) IV, GPSS Rotemberg Weights, BHJ, and AKM/AKM0.
#'
#' Writes inputs to a temporary wide CSV via `data.table::fwrite`, invokes the
#' compiled `bartik` Rust binary (`bartik-cli`), and returns a tidy `bartik_result`
#' list of `data.frame` tables and scalars.
#'
#' @param y Numeric vector of length `L` (outcome).
#' @param x Numeric vector of length `L` (endogenous regressor), or `NULL` when
#'   `reduced_form = TRUE` (defaults to `shares %*% shocks`).
#' @param shares Numeric matrix or data.frame of dimension `L x K` (exposure shares).
#' @param shocks Numeric vector of length `K` (national/sectoral shocks).
#' @param controls Optional numeric matrix/data.frame (`L x p`) or vector (`L`) of controls.
#' @param weights Optional strictly positive numeric vector of length `L`.
#' @param region_clusters Optional vector of length `L` of regional cluster IDs.
#' @param shock_clusters Optional vector of length `K` of shock cluster IDs.
#' @param industry_names Optional character vector of length `K`.
#' @param alpha Significance level in `(0, 1)` (default `0.05`).
#' @param beta0 Null hypothesis value (default `0.0`).
#' @param dof Small-sample DOF adjustment: `"hc0"`, `"hc1"`, `"cluster"`, or `"cr1"`.
#' @param shock_mode AKM effective shock mode: `"projected"` or `"observed"`.
#' @param auto_share_sum Auto-augment controls with the share sum in BHJ.
#' @param reduced_form Estimate reduced-form OLS (`Y` on `B = S g`) instead of 2SLS.
#' @param skip_overid Skip full-share overidentification diagnostics.
#' @param threads Optional positive integer thread count for the Rust engine.
#' @param include_vectors Populate full `K`-row `rotemberg_weights` and `leave_one_out` tables.
#' @param binary Optional explicit path to the compiled `bartik` binary.
#' @return An S3 object of class `"bartik_result"`.
bartik_estimate <- function(
  y,
  x,
  shares,
  shocks,
  controls = NULL,
  weights = NULL,
  region_clusters = NULL,
  shock_clusters = NULL,
  industry_names = NULL,
  alpha = 0.05,
  beta0 = 0.0,
  dof = c("hc0", "hc1", "cluster", "cr1"),
  shock_mode = c("projected", "observed"),
  auto_share_sum = FALSE,
  reduced_form = FALSE,
  skip_overid = FALSE,
  threads = NULL,
  include_vectors = TRUE,
  binary = NULL
) {
  dof <- match.arg(dof)
  shock_mode <- match.arg(shock_mode)
  .bartik_validate_options(alpha, beta0, threads)

  bin_path <- find_bartik_binary(binary)

  if (is.null(industry_names) && !is.null(colnames(shares))) {
    industry_names <- as.character(colnames(shares))
  }

  y_vec <- as.numeric(y)
  s_mat <- as.matrix(shares)
  storage.mode(s_mat) <- "double"
  g_vec <- as.numeric(shocks)

  n_loc <- length(y_vec)
  n_shocks <- ncol(s_mat)
  if (n_loc == 0L || nrow(s_mat) != n_loc || n_shocks == 0L) {
    stop(sprintf("Invalid dimensions: length(y)=%d, dim(shares)=%dx%d", n_loc, nrow(s_mat), n_shocks), call. = FALSE)
  }
  if (length(g_vec) != n_shocks) {
    stop(sprintf("length(shocks) (%d) must equal ncol(shares) (%d)", length(g_vec), n_shocks), call. = FALSE)
  }

  if (is.null(x)) {
    if (!isTRUE(reduced_form)) {
      stop("x may only be NULL when reduced_form = TRUE", call. = FALSE)
    }
    x_vec <- as.numeric(s_mat %*% g_vec)
  } else {
    x_vec <- as.numeric(x)
    if (length(x_vec) != n_loc) {
      stop(sprintf("length(x) (%d) must equal length(y) (%d)", length(x_vec), n_loc), call. = FALSE)
    }
  }

  if (any(!is.finite(y_vec)) || any(!is.finite(x_vec)) || any(!is.finite(s_mat)) || any(!is.finite(g_vec))) {
    stop("y, x, shares, and shocks must contain only finite numeric values", call. = FALSE)
  }

  ctrl_mat <- NULL
  if (!is.null(controls)) {
    ctrl_mat <- if (is.null(dim(controls))) matrix(as.numeric(controls), ncol = 1L) else as.matrix(controls)
    storage.mode(ctrl_mat) <- "double"
    if (nrow(ctrl_mat) != n_loc) {
      stop(sprintf("nrow(controls) (%d) must equal length(y) (%d)", nrow(ctrl_mat), n_loc), call. = FALSE)
    }
    if (any(!is.finite(ctrl_mat))) {
      stop("controls must contain only finite numeric values", call. = FALSE)
    }
    if (ncol(ctrl_mat) == 0L) {
      ctrl_mat <- NULL
    }
  }

  w_vec <- NULL
  if (!is.null(weights)) {
    w_vec <- as.numeric(weights)
    if (length(w_vec) != n_loc || any(!is.finite(w_vec)) || any(w_vec <= 0.0)) {
      stop("weights must be a finite, strictly positive numeric vector of length L", call. = FALSE)
    }
  }

  if (!is.null(region_clusters) && length(region_clusters) != n_loc) {
    stop("length(region_clusters) must equal length(y)", call. = FALSE)
  }
  if (!is.null(shock_clusters) && length(shock_clusters) != n_shocks) {
    stop("length(shock_clusters) must equal ncol(shares)", call. = FALSE)
  }
  if (!is.null(industry_names) && length(industry_names) != n_shocks) {
    stop("length(industry_names) must equal ncol(shares)", call. = FALSE)
  }

  # Assemble canonical wide table (`shock`, optional `shock_cluster`, then `obs` rows).
  has_sc <- !is.null(shock_clusters)
  n_meta <- 1L + as.integer(has_sc)
  meta_zeros <- rep(0.0, n_meta)

  cols <- list(
    row_type = c("shock", if (has_sc) "shock_cluster", rep("obs", n_loc)),
    y = c(meta_zeros, y_vec),
    x = c(meta_zeros, x_vec)
  )
  if (!is.null(w_vec)) {
    cols$weight <- c(meta_zeros, w_vec)
  }
  if (!is.null(region_clusters)) {
    cols$region_cluster <- c(rep("0", n_meta), as.character(region_clusters))
  }
  if (!is.null(ctrl_mat)) {
    for (j in seq_len(ncol(ctrl_mat))) {
      cols[[sprintf("w_%d", j - 1L)]] <- c(meta_zeros, ctrl_mat[, j])
    }
  }

  sc_num <- if (has_sc) .bartik_encode_cluster_numeric(shock_clusters) else NULL
  for (k in seq_len(n_shocks)) {
    cols[[sprintf("s_%d", k - 1L)]] <- c(g_vec[k], if (has_sc) sc_num[k], s_mat[, k])
  }

  wide_df <- as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)

  tmp_dir <- tempfile("bartik_r_in_")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)
  tmp_csv <- file.path(tmp_dir, "input.csv")

  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(wide_df, file = tmp_csv, quote = "auto", na = "", showProgress = FALSE)
  } else {
    .bartik_write_wide_csv_base(
      tmp_csv, y_vec, x_vec, s_mat, g_vec, ctrl_mat, w_vec, region_clusters, shock_clusters
    )
  }

  .bartik_run_csv(
    csv_path = tmp_csv,
    alpha = alpha,
    beta0 = beta0,
    dof = dof,
    shock_mode = shock_mode,
    auto_share_sum = auto_share_sum,
    reduced_form = reduced_form,
    skip_overid = skip_overid,
    threads = threads,
    include_vectors = include_vectors,
    industry_names = industry_names,
    shocks_input = g_vec,
    bin_path = bin_path
  )
}

#' Run `bartik` directly on an existing long or wide shift-share CSV file.
#'
#' @param csv_path Path to an existing CSV file accepted by `bartik`.
#' @inheritParams bartik_estimate
#' @return An S3 object of class `"bartik_result"`.
bartik_estimate_csv <- function(
  csv_path,
  alpha = 0.05,
  beta0 = 0.0,
  dof = c("hc0", "hc1", "cluster", "cr1"),
  shock_mode = c("projected", "observed"),
  auto_share_sum = FALSE,
  reduced_form = FALSE,
  skip_overid = FALSE,
  threads = NULL,
  include_vectors = TRUE,
  binary = NULL
) {
  dof <- match.arg(dof)
  shock_mode <- match.arg(shock_mode)
  .bartik_validate_options(alpha, beta0, threads)
  csv_path <- path.expand(as.character(csv_path)[1L])
  if (!file.exists(csv_path)) {
    stop(sprintf("Shift-share CSV not found: %s", csv_path), call. = FALSE)
  }
  bin_path <- find_bartik_binary(binary)
  .bartik_run_csv(
    csv_path = normalizePath(csv_path, mustWork = TRUE),
    alpha = alpha,
    beta0 = beta0,
    dof = dof,
    shock_mode = shock_mode,
    auto_share_sum = auto_share_sum,
    reduced_form = reduced_form,
    skip_overid = skip_overid,
    threads = threads,
    include_vectors = include_vectors,
    industry_names = NULL,
    shocks_input = NULL,
    bin_path = bin_path
  )
}

#' Print method for `bartik_result` objects.
print.bartik_result <- function(x, digits = 6L, ...) {
  sc <- x$scalars
  cat(sprintf(
    "bartik-rs Shift-Share IV (L = %d, K = %d, control_rank = %d | %.2f ms, %d threads)\n",
    sc$n_locations, sc$n_shocks, sc$control_rank, sc$elapsed_ms, sc$threads
  ))
  cat(sprintf(
    "First-Stage F: F_hom = %.2f | F_ehw = %.2f | F_KP(BHJ) = %.2f | F_AKM = %.2f\n",
    sc$first_stage_f_hom, sc$first_stage_f_ehw, sc$first_stage_f_kp, sc$first_stage_f_akm
  ))
  cat(sprintf(
    "Effective Sample: N_eff(shock) = %.2f | N_eff(cluster) = %.2f | K_eff(alpha) = %.2f | sum(alpha) = %.12f\n\n",
    sc$n_eff_shock, sc$n_eff_cluster, sc$effective_rotemberg_industries, sc$alpha_sum
  ))
  print(x$summary, digits = digits, row.names = FALSE)
  if (nrow(x$top_industries) > 0L) {
    cat("\nTop Rotemberg Industries:\n")
    print(x$top_industries, digits = digits, row.names = FALSE)
  }
  invisible(x)
}
