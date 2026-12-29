//! Zero-dependency production CLI for `bartik-rs`.
//!
//! Supports `estimate`, `parity`, `bench`, `demo`, plus granular subcommands (`ssiv`,
//! `rotemberg`, `bhj`, `akm`, `all`). Parses arguments using `std::env::args` exclusively
//! and formats JSON via `bartik_core::io::JsonValue` with zero third-party crates.

#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bartik_core::error::{BartikError, Result};
use bartik_core::io::{load_shift_share_csv, read_csv, JsonValue};
use bartik_core::{
    compute_leave_one_out, compute_rotemberg, effective_num_threads, estimate_akm, estimate_all,
    estimate_bhj, estimate_parity_suite, estimate_ssiv, generate_synthetic_shift_share,
    set_num_threads, AkmConfig, AkmResult, AkmShockMode, BhjConfig, BhjResult, ConfidenceSet,
    DofCorrection, FullSuiteConfig, FullSuiteResult, LeaveOneOutRow, RotembergConfig,
    RotembergResult, ShiftShareData, SsivConfig, SsivResult, SyntheticDgpConfig,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone)]
struct CliOptions {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    threads: Option<usize>,
    runs: usize,
    json: bool,
    pretty: bool,
    n_locations: Option<usize>,
    n_shocks: Option<usize>,
    n_controls: Option<usize>,
    n_shock_clusters: Option<usize>,
    n_region_clusters: Option<usize>,
    seed: u64,
    alpha: f64,
    beta0: f64,
    incomplete_shares: bool,
    auto_share_sum: bool,
    reduced_form: bool,
    shock_mode: AkmShockMode,
    dof_correction: DofCorrection,
    skip_overid: bool,
    panel_csv: Option<PathBuf>,
    shares_csv: Option<PathBuf>,
    shocks_csv: Option<PathBuf>,
}

impl Default for CliOptions {
    fn default() -> Self {
        let dgp = SyntheticDgpConfig::default();
        Self {
            input: None,
            output: None,
            threads: None,
            runs: 3,
            json: false,
            pretty: false,
            n_locations: None,
            n_shocks: None,
            n_controls: None,
            n_shock_clusters: None,
            n_region_clusters: None,
            seed: dgp.seed,
            alpha: 0.05,
            beta0: 0.0,
            incomplete_shares: false,
            auto_share_sum: false,
            reduced_form: false,
            shock_mode: AkmShockMode::Projected,
            dof_correction: DofCorrection::Hc0,
            skip_overid: false,
            panel_csv: None,
            shares_csv: None,
            shocks_csv: None,
        }
    }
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

fn parse_options(args: &[String]) -> Result<CliOptions> {
    let mut opts = CliOptions::default();
    let mut i = 0;
    while i < args.len() {
        let token = args[i].as_str();
        // Support both `--flag value` and `--flag=value`.
        let (flag, inline_val) = match token.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (token, None),
        };

        let next_val = |idx: &mut usize, name: &'static str| -> Result<String> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| BartikError::InvalidParameter {
                    name,
                    reason: "missing required value".to_string(),
                })
        };

        match flag {
            "--input" | "-i" => {
                opts.input = Some(PathBuf::from(next_val(&mut i, "--input")?));
            }
            "--output" | "-o" => {
                opts.output = Some(PathBuf::from(next_val(&mut i, "--output")?));
            }
            "--threads" | "-t" => {
                let raw = next_val(&mut i, "--threads")?;
                let t = parse_str::<usize>(&raw, "--threads")?;
                if t == 0 {
                    return Err(BartikError::InvalidParameter {
                        name: "--threads",
                        reason: "thread count must be >= 1".to_string(),
                    });
                }
                opts.threads = Some(t);
            }
            "--runs" | "-r" => {
                let raw = next_val(&mut i, "--runs")?;
                let r = parse_str::<usize>(&raw, "--runs")?;
                if r == 0 {
                    return Err(BartikError::InvalidParameter {
                        name: "--runs",
                        reason: "runs must be >= 1".to_string(),
                    });
                }
                opts.runs = r;
            }
            "--json" => opts.json = true,
            "--pretty" => {
                opts.json = true;
                opts.pretty = true;
            }
            "--incomplete-shares" => opts.incomplete_shares = true,
            "--auto-share-sum" => opts.auto_share_sum = true,
            "--reduced-form" => opts.reduced_form = true,
            "--skip-overid" => opts.skip_overid = true,
            "--locations" => {
                let raw = next_val(&mut i, "--locations")?;
                opts.n_locations = Some(parse_str(&raw, "--locations")?);
            }
            "--shocks" => {
                let raw = next_val(&mut i, "--shocks")?;
                opts.n_shocks = Some(parse_str(&raw, "--shocks")?);
            }
            "--controls" => {
                let raw = next_val(&mut i, "--controls")?;
                opts.n_controls = Some(parse_str(&raw, "--controls")?);
            }
            "--shock-clusters" => {
                let raw = next_val(&mut i, "--shock-clusters")?;
                opts.n_shock_clusters = Some(parse_str(&raw, "--shock-clusters")?);
            }
            "--region-clusters" => {
                let raw = next_val(&mut i, "--region-clusters")?;
                opts.n_region_clusters = Some(parse_str(&raw, "--region-clusters")?);
            }
            "--seed" => {
                let raw = next_val(&mut i, "--seed")?;
                opts.seed = parse_str(&raw, "--seed")?;
            }
            "--alpha" => {
                let raw = next_val(&mut i, "--alpha")?;
                opts.alpha = parse_str(&raw, "--alpha")?;
            }
            "--beta0" => {
                let raw = next_val(&mut i, "--beta0")?;
                opts.beta0 = parse_str(&raw, "--beta0")?;
            }
            "--shock-mode" => {
                let val = next_val(&mut i, "--shock-mode")?;
                opts.shock_mode = match val.as_str() {
                    "projected" => AkmShockMode::Projected,
                    "observed" => AkmShockMode::Observed,
                    other => {
                        return Err(BartikError::InvalidParameter {
                            name: "--shock-mode",
                            reason: format!(
                                "unknown shock mode `{other}` (expected `projected` or `observed`)"
                            ),
                        })
                    }
                };
            }
            "--dof" => {
                let val = next_val(&mut i, "--dof")?;
                opts.dof_correction = match val.as_str() {
                    "hc0" => DofCorrection::Hc0,
                    "hc1" => DofCorrection::Hc1,
                    "cluster" => DofCorrection::ClusterSimple,
                    "cr1" => DofCorrection::ClusterCr1,
                    other => {
                        return Err(BartikError::InvalidParameter {
                            name: "--dof",
                            reason: format!(
                                "unknown dof mode `{other}` (expected hc0|hc1|cluster|cr1)"
                            ),
                        })
                    }
                };
            }
            "--panel-csv" => {
                opts.panel_csv = Some(PathBuf::from(next_val(&mut i, "--panel-csv")?));
            }
            "--shares-csv" => {
                opts.shares_csv = Some(PathBuf::from(next_val(&mut i, "--shares-csv")?));
            }
            "--shocks-csv" => {
                opts.shocks_csv = Some(PathBuf::from(next_val(&mut i, "--shocks-csv")?));
            }
            other => {
                return Err(BartikError::InvalidParameter {
                    name: "option",
                    reason: format!("unrecognized option `{other}` (run `bartik --help`)"),
                })
            }
        }
        i += 1;
    }
    Ok(opts)
}

fn parse_str<T: std::str::FromStr>(raw: &str, flag: &'static str) -> Result<T> {
    raw.parse::<T>().map_err(|_| BartikError::InvalidParameter {
        name: flag,
        reason: format!("invalid value `{raw}`"),
    })
}

fn write_json_output(path: &Path, json: &JsonValue, pretty: bool) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let payload = json.to_json_string(pretty);
    writer.write_all(payload.as_bytes())?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn load_dataset(opts: &CliOptions, default_bench_scale: bool) -> Result<ShiftShareData> {
    if let Some(ref input_path) = opts.input {
        return load_shift_share_csv(input_path);
    }

    if let (Some(panel_path), Some(shares_path), Some(shocks_path)) =
        (&opts.panel_csv, &opts.shares_csv, &opts.shocks_csv)
    {
        let panel = read_csv(panel_path)?;
        let shares_tbl = read_csv(shares_path)?;
        let shocks_tbl = read_csv(shocks_path)?;

        let y = panel.column_f64("y")?;
        let x = panel.column_f64("x")?;
        let share_cols: Vec<&str> = shares_tbl.headers.iter().map(String::as_str).collect();
        let shares = shares_tbl.matrix_f64(&share_cols)?;
        let shocks = shocks_tbl.column_f64("g")?;

        let mut data = ShiftShareData::new(y, x, shares, shocks);
        if panel.column_index("weight").is_some() {
            data.weights = Some(panel.column_f64("weight")?);
        }
        if panel.column_index("region_cluster").is_some() {
            let rc: Vec<usize> = panel
                .column_i64("region_cluster")?
                .into_iter()
                .map(|v| v.max(0) as usize)
                .collect();
            data.region_clusters = Some(rc);
        }
        let ctrl_names: Vec<&str> = panel
            .headers
            .iter()
            .map(String::as_str)
            .filter(|h| {
                !h.eq_ignore_ascii_case("w_obs")
                    && (h.starts_with("w_") || h.starts_with("ctrl_") || h.starts_with("control_"))
            })
            .collect();
        if !ctrl_names.is_empty() {
            data.controls = Some(panel.matrix_f64(&ctrl_names)?);
        }
        if shocks_tbl.column_index("shock_cluster").is_some() {
            let sc: Vec<usize> = shocks_tbl
                .column_i64("shock_cluster")?
                .into_iter()
                .map(|v| v.max(0) as usize)
                .collect();
            data.shock_clusters = Some(sc);
        }
        if shocks_tbl.column_index("industry").is_some() {
            data.industry_names = Some(shocks_tbl.column_str("industry")?);
        }
        data.validate()?;
        return Ok(data);
    }

    let base = SyntheticDgpConfig::default();
    let n_locations = opts.n_locations.unwrap_or(if default_bench_scale {
        722
    } else {
        base.n_locations
    });
    let n_shocks = opts.n_shocks.unwrap_or(if default_bench_scale {
        397
    } else {
        base.n_shocks
    });
    let n_controls = opts.n_controls.unwrap_or(if default_bench_scale {
        8
    } else {
        base.n_controls
    });
    let n_shock_clusters = opts
        .n_shock_clusters
        .unwrap_or(if default_bench_scale {
            40
        } else {
            base.n_shock_clusters
        })
        .min(n_shocks)
        .max(1);
    let n_region_clusters = opts
        .n_region_clusters
        .unwrap_or(if default_bench_scale {
            48
        } else {
            base.n_region_clusters
        })
        .min(n_locations)
        .max(1);

    let dgp = SyntheticDgpConfig {
        n_locations,
        n_shocks,
        n_controls,
        n_shock_clusters,
        n_region_clusters,
        incomplete_shares: opts.incomplete_shares,
        seed: opts.seed,
        ..base
    };
    generate_synthetic_shift_share(&dgp)
}

fn ci_to_json(ci: ConfidenceSet) -> JsonValue {
    match ci {
        ConfidenceSet::Bounded { lower, upper } => JsonValue::Object(vec![
            ("type".to_string(), JsonValue::String("bounded".to_string())),
            ("lower".to_string(), JsonValue::Number(lower)),
            ("upper".to_string(), JsonValue::Number(upper)),
        ]),
        ConfidenceSet::TwoRays {
            left_upper,
            right_lower,
        } => JsonValue::Object(vec![
            (
                "type".to_string(),
                JsonValue::String("two_rays".to_string()),
            ),
            ("left_upper".to_string(), JsonValue::Number(left_upper)),
            ("right_lower".to_string(), JsonValue::Number(right_lower)),
        ]),
        ConfidenceSet::WholeLine => JsonValue::Object(vec![(
            "type".to_string(),
            JsonValue::String("whole_line".to_string()),
        )]),
        ConfidenceSet::HalfLineLower { lower } => JsonValue::Object(vec![
            (
                "type".to_string(),
                JsonValue::String("half_line_lower".to_string()),
            ),
            ("lower".to_string(), JsonValue::Number(lower)),
        ]),
        ConfidenceSet::HalfLineUpper { upper } => JsonValue::Object(vec![
            (
                "type".to_string(),
                JsonValue::String("half_line_upper".to_string()),
            ),
            ("upper".to_string(), JsonValue::Number(upper)),
        ]),
        ConfidenceSet::Empty => JsonValue::Object(vec![(
            "type".to_string(),
            JsonValue::String("empty".to_string()),
        )]),
    }
}

fn format_ci(ci: ConfidenceSet) -> String {
    match ci {
        ConfidenceSet::Bounded { lower, upper } => format!("[{lower:.6}, {upper:.6}]"),
        ConfidenceSet::TwoRays {
            left_upper,
            right_lower,
        } => format!("(-inf, {left_upper:.6}] U [{right_lower:.6}, +inf)"),
        ConfidenceSet::WholeLine => "(-inf, +inf)".to_string(),
        ConfidenceSet::HalfLineLower { lower } => format!("[{lower:.6}, +inf)"),
        ConfidenceSet::HalfLineUpper { upper } => format!("(-inf, {upper:.6}]"),
        ConfidenceSet::Empty => "empty".to_string(),
    }
}

fn ssiv_to_json(r: &SsivResult) -> JsonValue {
    JsonValue::Object(vec![
        (
            "n_locations".to_string(),
            JsonValue::Number(r.n_locations as f64),
        ),
        ("n_shocks".to_string(), JsonValue::Number(r.n_shocks as f64)),
        (
            "control_rank".to_string(),
            JsonValue::Number(r.control_rank as f64),
        ),
        ("beta_ssiv".to_string(), JsonValue::Number(r.beta_ssiv)),
        ("beta_ols".to_string(), JsonValue::Number(r.beta_ols)),
        ("beta_rf".to_string(), JsonValue::Number(r.beta_rf)),
        (
            "first_stage_pi".to_string(),
            JsonValue::Number(r.first_stage_pi),
        ),
        ("denominator".to_string(), JsonValue::Number(r.denominator)),
        (
            "se_homoskedastic".to_string(),
            JsonValue::Number(r.se_homoskedastic),
        ),
        ("se_ehw".to_string(), JsonValue::Number(r.se_ehw)),
        (
            "se_regional_cluster".to_string(),
            r.se_regional_cluster
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        ),
        (
            "first_stage_f_hom".to_string(),
            JsonValue::Number(r.first_stage_f_hom),
        ),
        (
            "first_stage_f_ehw".to_string(),
            JsonValue::Number(r.first_stage_f_ehw),
        ),
        (
            "first_stage_f_cluster".to_string(),
            r.first_stage_f_cluster
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        ),
    ])
}

fn rotemberg_to_json(r: &RotembergResult, include_vectors: bool) -> JsonValue {
    let overid_json = match &r.overid {
        Some(o) => JsonValue::Object(vec![
            (
                "share_rank".to_string(),
                JsonValue::Number(o.share_rank as f64),
            ),
            (
                "overid_df".to_string(),
                JsonValue::Number(o.overid_df as f64),
            ),
            (
                "beta_2sls_shares".to_string(),
                JsonValue::Number(o.beta_2sls_shares),
            ),
            (
                "beta_liml".to_string(),
                o.beta_liml
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "kappa_liml".to_string(),
                o.kappa_liml
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "beta_fuller_1".to_string(),
                o.beta_fuller_1
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "beta_fuller_4".to_string(),
                o.beta_fuller_4
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "beta_gmm2".to_string(),
                o.beta_gmm2
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            ("sargan_stat".to_string(), JsonValue::Number(o.sargan_stat)),
            (
                "sargan_p_value".to_string(),
                JsonValue::Number(o.sargan_p_value),
            ),
            (
                "hansen_j_stat".to_string(),
                o.hansen_j_stat
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "hansen_j_p_value".to_string(),
                o.hansen_j_p_value
                    .map(JsonValue::Number)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "beta_k_weighted_sd".to_string(),
                JsonValue::Number(o.beta_k_weighted_sd),
            ),
        ]),
        None => JsonValue::Null,
    };

    let top_industries: Vec<JsonValue> = r
        .top_industry_indices
        .iter()
        .filter_map(|&idx| r.industries.get(idx))
        .map(|ind| {
            JsonValue::Object(vec![
                ("index".to_string(), JsonValue::Number(ind.index as f64)),
                (
                    "name".to_string(),
                    ind.name
                        .clone()
                        .map(JsonValue::String)
                        .unwrap_or(JsonValue::Null),
                ),
                ("alpha_k".to_string(), JsonValue::Number(ind.alpha_k)),
                (
                    "beta_k".to_string(),
                    ind.beta_k.map(JsonValue::Number).unwrap_or(JsonValue::Null),
                ),
                ("shock_g_k".to_string(), JsonValue::Number(ind.shock_g_k)),
                (
                    "first_stage_f_ehw".to_string(),
                    JsonValue::Number(ind.first_stage_f_ehw),
                ),
            ])
        })
        .collect();

    let mut fields = vec![
        ("beta_bartik".to_string(), JsonValue::Number(r.beta_bartik)),
        ("alpha_sum".to_string(), JsonValue::Number(r.alpha_sum)),
        (
            "weighted_beta_sum".to_string(),
            JsonValue::Number(r.weighted_beta_sum),
        ),
        (
            "decomposition_error".to_string(),
            JsonValue::Number(r.decomposition_error),
        ),
        (
            "positive_weight_sum".to_string(),
            JsonValue::Number(r.positive_weight_sum),
        ),
        (
            "negative_weight_sum".to_string(),
            JsonValue::Number(r.negative_weight_sum),
        ),
        (
            "negative_weight_count".to_string(),
            JsonValue::Number(r.negative_weight_count as f64),
        ),
        (
            "undefined_beta_count".to_string(),
            JsonValue::Number(r.undefined_beta_count as f64),
        ),
        (
            "l1_weight_norm".to_string(),
            JsonValue::Number(r.l1_weight_norm),
        ),
        ("hhi_alpha".to_string(), JsonValue::Number(r.hhi_alpha)),
        (
            "effective_rotemberg_industries".to_string(),
            JsonValue::Number(r.effective_rotemberg_industries),
        ),
        (
            "top_k_weight_sum".to_string(),
            JsonValue::Number(r.top_k_weight_sum),
        ),
        ("bartik_ar_ci".to_string(), ci_to_json(r.bartik_ar_ci)),
        (
            "top_industries".to_string(),
            JsonValue::Array(top_industries),
        ),
        ("overid".to_string(), overid_json),
    ];

    if include_vectors {
        fields.push((
            "alpha_weights".to_string(),
            JsonValue::Array(
                r.industries
                    .iter()
                    .map(|ind| JsonValue::Number(ind.alpha_k))
                    .collect(),
            ),
        ));
        fields.push((
            "beta_k".to_string(),
            JsonValue::Array(
                r.industries
                    .iter()
                    .map(|ind| ind.beta_k.map(JsonValue::Number).unwrap_or(JsonValue::Null))
                    .collect(),
            ),
        ));
    }

    JsonValue::Object(fields)
}

fn loo_to_json(rows: &[LeaveOneOutRow]) -> JsonValue {
    JsonValue::Array(
        rows.iter()
            .map(|row| {
                JsonValue::Object(vec![
                    (
                        "excluded_index".to_string(),
                        JsonValue::Number(row.excluded_index as f64),
                    ),
                    ("alpha_k".to_string(), JsonValue::Number(row.alpha_k)),
                    ("beta_loo".to_string(), JsonValue::Number(row.beta_loo)),
                    ("delta_beta".to_string(), JsonValue::Number(row.delta_beta)),
                ])
            })
            .collect(),
    )
}

fn bhj_to_json(r: &BhjResult) -> JsonValue {
    let ne = &r.effective_sample_size;
    let ss = &r.shock_summary;
    JsonValue::Object(vec![
        ("beta_bhj".to_string(), JsonValue::Number(r.beta_bhj)),
        ("se_bhj".to_string(), JsonValue::Number(r.se_bhj)),
        ("t_stat".to_string(), JsonValue::Number(r.t_stat)),
        ("p_value".to_string(), JsonValue::Number(r.p_value)),
        ("ci".to_string(), ci_to_json(r.ci)),
        (
            "first_stage_coef".to_string(),
            JsonValue::Number(r.first_stage_coef),
        ),
        (
            "first_stage_se".to_string(),
            JsonValue::Number(r.first_stage_se),
        ),
        (
            "first_stage_f_kp".to_string(),
            JsonValue::Number(r.first_stage_f_kp),
        ),
        (
            "reduced_form_coef".to_string(),
            JsonValue::Number(r.reduced_form_coef),
        ),
        (
            "reduced_form_se".to_string(),
            JsonValue::Number(r.reduced_form_se),
        ),
        (
            "shock_control_rank".to_string(),
            JsonValue::Number(r.shock_control_rank as f64),
        ),
        (
            "k_active".to_string(),
            JsonValue::Number(ne.k_active as f64),
        ),
        ("hhi_shock".to_string(), JsonValue::Number(ne.hhi_shock)),
        ("n_eff_shock".to_string(), JsonValue::Number(ne.n_eff_shock)),
        (
            "max_shock_share".to_string(),
            JsonValue::Number(ne.max_shock_share),
        ),
        (
            "n_clusters".to_string(),
            JsonValue::Number(ne.n_clusters as f64),
        ),
        ("hhi_cluster".to_string(), JsonValue::Number(ne.hhi_cluster)),
        (
            "n_eff_cluster".to_string(),
            JsonValue::Number(ne.n_eff_cluster),
        ),
        (
            "max_cluster_share".to_string(),
            JsonValue::Number(ne.max_cluster_share),
        ),
        (
            "share_sum_min".to_string(),
            JsonValue::Number(r.aggregate.share_sum_min),
        ),
        (
            "share_sum_max".to_string(),
            JsonValue::Number(r.aggregate.share_sum_max),
        ),
        (
            "share_sum_sd".to_string(),
            JsonValue::Number(r.aggregate.share_sum_sd),
        ),
        (
            "share_sum_in_controls".to_string(),
            JsonValue::Bool(r.aggregate.share_sum_in_controls),
        ),
        (
            "parity_diff_vs_ssiv".to_string(),
            JsonValue::Number(r.parity_diff_vs_ssiv),
        ),
        (
            "shock_summary".to_string(),
            JsonValue::Object(vec![
                (
                    "weighted_mean".to_string(),
                    JsonValue::Number(ss.weighted_mean),
                ),
                ("weighted_sd".to_string(), JsonValue::Number(ss.weighted_sd)),
                (
                    "residualized_sd".to_string(),
                    JsonValue::Number(ss.residualized_sd),
                ),
                (
                    "weighted_iqr".to_string(),
                    JsonValue::Number(ss.weighted_iqr),
                ),
                ("min".to_string(), JsonValue::Number(ss.min)),
                ("max".to_string(), JsonValue::Number(ss.max)),
                (
                    "between_cluster_r2".to_string(),
                    ss.between_cluster_r2
                        .map(JsonValue::Number)
                        .unwrap_or(JsonValue::Null),
                ),
            ]),
        ),
    ])
}

fn akm_to_json(r: &AkmResult) -> JsonValue {
    let (qa, qb, qc) = r.quadratic_coeffs;
    JsonValue::Object(vec![
        ("beta_hat".to_string(), JsonValue::Number(r.beta_hat)),
        ("se_akm".to_string(), JsonValue::Number(r.se_akm)),
        ("t_stat_akm".to_string(), JsonValue::Number(r.t_stat_akm)),
        ("p_value_akm".to_string(), JsonValue::Number(r.p_value_akm)),
        ("ci_akm".to_string(), ci_to_json(r.ci_akm)),
        (
            "se_akm0_effective".to_string(),
            JsonValue::Number(r.se_akm0_effective),
        ),
        (
            "akm0_se_at_beta0".to_string(),
            JsonValue::Number(r.akm0_null_test.se_at_beta0),
        ),
        (
            "akm0_t_stat".to_string(),
            JsonValue::Number(r.akm0_null_test.t_stat),
        ),
        (
            "akm0_p_value".to_string(),
            JsonValue::Number(r.akm0_null_test.p_value),
        ),
        ("ci_akm0".to_string(), ci_to_json(r.ci_akm0)),
        (
            "first_stage_f_akm".to_string(),
            JsonValue::Number(r.first_stage_f_akm),
        ),
        (
            "quadratic_coeffs".to_string(),
            JsonValue::Array(vec![
                JsonValue::Number(qa),
                JsonValue::Number(qb),
                JsonValue::Number(qc),
            ]),
        ),
        (
            "discriminant".to_string(),
            JsonValue::Number(r.discriminant),
        ),
        (
            "n_sector_clusters".to_string(),
            JsonValue::Number(r.n_sector_clusters as f64),
        ),
        ("se_ehw".to_string(), JsonValue::Number(r.se_ehw)),
        (
            "se_homoskedastic".to_string(),
            JsonValue::Number(r.se_homoskedastic),
        ),
        (
            "se_regional_cluster".to_string(),
            r.se_regional_cluster
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        ),
    ])
}

fn suite_summary_fields(suite: &FullSuiteResult) -> Vec<(String, JsonValue)> {
    vec![
        (
            "n_locations".to_string(),
            JsonValue::Number(suite.ssiv.n_locations as f64),
        ),
        (
            "n_shocks".to_string(),
            JsonValue::Number(suite.ssiv.n_shocks as f64),
        ),
        (
            "control_rank".to_string(),
            JsonValue::Number(suite.ssiv.control_rank as f64),
        ),
        (
            "beta_ssiv".to_string(),
            JsonValue::Number(suite.ssiv.beta_ssiv),
        ),
        ("se_ehw".to_string(), JsonValue::Number(suite.ssiv.se_ehw)),
        (
            "alpha_sum".to_string(),
            JsonValue::Number(suite.rotemberg.alpha_sum),
        ),
        (
            "decomposition_error".to_string(),
            JsonValue::Number(suite.rotemberg.decomposition_error),
        ),
        (
            "beta_bhj".to_string(),
            JsonValue::Number(suite.bhj.beta_bhj),
        ),
        ("se_bhj".to_string(), JsonValue::Number(suite.bhj.se_bhj)),
        (
            "n_eff_shock".to_string(),
            JsonValue::Number(suite.bhj.effective_sample_size.n_eff_shock),
        ),
        (
            "first_stage_f_kp".to_string(),
            JsonValue::Number(suite.bhj.first_stage_f_kp),
        ),
        ("se_akm".to_string(), JsonValue::Number(suite.akm.se_akm)),
        (
            "se_akm0_effective".to_string(),
            JsonValue::Number(suite.akm.se_akm0_effective),
        ),
        (
            "first_stage_f_akm".to_string(),
            JsonValue::Number(suite.akm.first_stage_f_akm),
        ),
    ]
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn build_configs(opts: &CliOptions) -> FullSuiteConfig {
    FullSuiteConfig {
        ssiv: SsivConfig {
            alpha: opts.alpha,
            beta0: opts.beta0,
            dof_correction: opts.dof_correction,
            reduced_form: opts.reduced_form,
        },
        rotemberg: RotembergConfig {
            alpha: opts.alpha,
            compute_overid: !opts.skip_overid,
            ..RotembergConfig::default()
        },
        bhj: BhjConfig {
            dof_correction: opts.dof_correction,
            auto_include_share_sum: opts.auto_share_sum,
            alpha: opts.alpha,
            beta0: opts.beta0,
            ..BhjConfig::default()
        },
        akm: AkmConfig {
            shock_mode: opts.shock_mode,
            alpha: opts.alpha,
            beta0: opts.beta0,
            is_reduced_form: opts.reduced_form,
            ..AkmConfig::default()
        },
    }
}

fn emit_json(json: &JsonValue, opts: &CliOptions) -> Result<()> {
    if let Some(ref out_path) = opts.output {
        write_json_output(out_path, json, opts.pretty)?;
    }
    println!("{}", json.to_json_string(opts.pretty));
    Ok(())
}

fn cmd_estimate(opts: &CliOptions) -> Result<()> {
    let t_load = Instant::now();
    let data = load_dataset(opts, false)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let cfg = build_configs(opts);
    let t_est = Instant::now();
    let suite = estimate_all(&data, &cfg)?;
    let elapsed_ms = t_est.elapsed().as_secs_f64() * 1_000.0;

    let mut entries = suite_summary_fields(&suite);
    entries.push((
        "threads".to_string(),
        JsonValue::Number(effective_num_threads() as f64),
    ));
    entries.push(("load_ms".to_string(), JsonValue::Number(load_ms)));
    entries.push(("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)));
    entries.push(("ssiv".to_string(), ssiv_to_json(&suite.ssiv)));
    entries.push((
        "rotemberg".to_string(),
        rotemberg_to_json(&suite.rotemberg, false),
    ));
    entries.push(("bhj".to_string(), bhj_to_json(&suite.bhj)));
    entries.push(("akm".to_string(), akm_to_json(&suite.akm)));

    emit_json(&JsonValue::Object(entries), opts)
}

fn cmd_parity(opts: &CliOptions) -> Result<()> {
    let t_load = Instant::now();
    let data = load_dataset(opts, false)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let mut cfg = build_configs(opts);
    cfg.bhj.dof_correction = DofCorrection::Hc0;
    cfg.akm.shock_mode = AkmShockMode::Projected;
    cfg.rotemberg.compute_industry_ar_ci = false;

    let t_est = Instant::now();
    let parity = estimate_parity_suite(&data, &cfg)?;
    let elapsed_ms = t_est.elapsed().as_secs_f64() * 1_000.0;

    let suite = &parity.suite;
    let akm_obs = &parity.akm_observed;
    let loo_rows = &parity.leave_one_out_top_k;

    let bhj_vs_ssiv_diff = (suite.bhj.beta_bhj - suite.ssiv.beta_ssiv).abs();
    let alpha_sum_err = (suite.rotemberg.alpha_sum - 1.0).abs();
    let decomp_err = suite.rotemberg.decomposition_error;
    let akm_obs_vs_bhj_diff = (akm_obs.se_akm - suite.bhj.se_bhj).abs();
    let all_within_1e10 = bhj_vs_ssiv_diff < 1e-10
        && alpha_sum_err < 1e-10
        && decomp_err < 1e-10
        && akm_obs_vs_bhj_diff < 1e-10;

    let mut entries = suite_summary_fields(suite);
    entries.push((
        "threads".to_string(),
        JsonValue::Number(effective_num_threads() as f64),
    ));
    entries.push(("load_ms".to_string(), JsonValue::Number(load_ms)));
    entries.push(("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)));
    entries.push((
        "se_bhj_hc1".to_string(),
        parity
            .se_bhj_hc1
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
    ));
    entries.push((
        "se_akm_observed".to_string(),
        JsonValue::Number(akm_obs.se_akm),
    ));
    entries.push((
        "parity_checks".to_string(),
        JsonValue::Object(vec![
            (
                "bhj_vs_ssiv_abs_diff".to_string(),
                JsonValue::Number(bhj_vs_ssiv_diff),
            ),
            (
                "rotemberg_alpha_sum_abs_err".to_string(),
                JsonValue::Number(alpha_sum_err),
            ),
            (
                "rotemberg_decomposition_err".to_string(),
                JsonValue::Number(decomp_err),
            ),
            (
                "akm_observed_vs_bhj_hc0_abs_diff".to_string(),
                JsonValue::Number(akm_obs_vs_bhj_diff),
            ),
            (
                "all_within_1e10".to_string(),
                JsonValue::Bool(all_within_1e10),
            ),
        ]),
    ));
    entries.push(("ssiv".to_string(), ssiv_to_json(&suite.ssiv)));
    entries.push((
        "rotemberg".to_string(),
        rotemberg_to_json(&suite.rotemberg, true),
    ));
    entries.push(("leave_one_out_top_k".to_string(), loo_to_json(loo_rows)));
    entries.push(("bhj".to_string(), bhj_to_json(&suite.bhj)));
    entries.push(("akm".to_string(), akm_to_json(&suite.akm)));
    entries.push(("akm_observed".to_string(), akm_to_json(akm_obs)));

    emit_json(&JsonValue::Object(entries), opts)
}

fn cmd_bench(opts: &CliOptions) -> Result<()> {
    let t_total_cold = Instant::now();
    let t_load = Instant::now();
    let data = load_dataset(opts, true)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1_000.0;

    let mut cfg = build_configs(opts);
    // Match the exact mathematical workload of bench_python.py, bench_r.R, and bench_stata.do:
    // SSIV + Rotemberg/Overid + LOO + BHJ (HC0 & HC1) + AKM/AKM0 (Projected & Observed).
    cfg.rotemberg.compute_industry_ar_ci = false;

    // Cold run (first execution after data load).
    let t_cold = Instant::now();
    let mut last_parity = estimate_parity_suite(&data, &cfg)?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1_000.0;
    let end_to_end_cold_ms = t_total_cold.elapsed().as_secs_f64() * 1_000.0;

    // Warm runs.
    let mut warm_runs_ms = Vec::with_capacity(opts.runs);
    for _ in 0..opts.runs {
        let t0 = Instant::now();
        last_parity = estimate_parity_suite(&data, &cfg)?;
        warm_runs_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    let last_suite = &last_parity.suite;
    let median_ms = median_f64(&warm_runs_ms);
    let min_ms = warm_runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_runs_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = warm_runs_ms.iter().sum::<f64>() / (warm_runs_ms.len() as f64);

    let primary_threads = effective_num_threads();
    let threads_1_ms = if primary_threads > 1 {
        set_num_threads(Some(1));
        // One warmup pass followed by `opts.runs` timed passes at 1 thread.
        let _ = estimate_parity_suite(&data, &cfg)?;
        let mut t1_runs = Vec::with_capacity(opts.runs);
        for _ in 0..opts.runs {
            let t0 = Instant::now();
            let _ = estimate_parity_suite(&data, &cfg)?;
            t1_runs.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        set_num_threads(opts.threads);
        median_f64(&t1_runs)
    } else {
        median_ms
    };
    let scaling_speedup = if median_ms > 0.0 {
        threads_1_ms / median_ms
    } else {
        1.0
    };

    let n_controls = data.controls.as_ref().map(|c| c.cols()).unwrap_or(0);
    let mut entries = vec![
        (
            "n_locations".to_string(),
            JsonValue::Number(data.num_locations() as f64),
        ),
        (
            "n_shocks".to_string(),
            JsonValue::Number(data.num_shocks() as f64),
        ),
        (
            "n_controls".to_string(),
            JsonValue::Number(n_controls as f64),
        ),
        (
            "threads".to_string(),
            JsonValue::Number(primary_threads as f64),
        ),
        ("runs".to_string(), JsonValue::Number(opts.runs as f64)),
        ("load_ms".to_string(), JsonValue::Number(load_ms)),
        ("cold_ms".to_string(), JsonValue::Number(cold_ms)),
        (
            "end_to_end_cold_ms".to_string(),
            JsonValue::Number(end_to_end_cold_ms),
        ),
        (
            "warm_runs_ms".to_string(),
            JsonValue::Array(
                warm_runs_ms
                    .iter()
                    .copied()
                    .map(JsonValue::Number)
                    .collect(),
            ),
        ),
        ("median_ms".to_string(), JsonValue::Number(median_ms)),
        ("scale_ms_median".to_string(), JsonValue::Number(median_ms)),
        ("min_ms".to_string(), JsonValue::Number(min_ms)),
        ("max_ms".to_string(), JsonValue::Number(max_ms)),
        ("mean_ms".to_string(), JsonValue::Number(mean_ms)),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("threads_1".to_string(), JsonValue::Number(1.0)),
                ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                (
                    "threads_n".to_string(),
                    JsonValue::Number(primary_threads as f64),
                ),
                ("threads_n_ms".to_string(), JsonValue::Number(median_ms)),
                ("speedup".to_string(), JsonValue::Number(scaling_speedup)),
            ]),
        ),
        (
            "se_bhj_hc1".to_string(),
            last_parity
                .se_bhj_hc1
                .map(JsonValue::Number)
                .unwrap_or(JsonValue::Null),
        ),
        (
            "se_akm_observed".to_string(),
            JsonValue::Number(last_parity.akm_observed.se_akm),
        ),
        (
            "estimates".to_string(),
            JsonValue::Object(suite_summary_fields(last_suite)),
        ),
    ];
    entries.push(("ssiv".to_string(), ssiv_to_json(&last_suite.ssiv)));
    entries.push((
        "rotemberg".to_string(),
        rotemberg_to_json(&last_suite.rotemberg, false),
    ));
    entries.push((
        "leave_one_out_top_k".to_string(),
        loo_to_json(&last_parity.leave_one_out_top_k),
    ));
    entries.push(("bhj".to_string(), bhj_to_json(&last_suite.bhj)));
    entries.push(("akm".to_string(), akm_to_json(&last_suite.akm)));
    entries.push((
        "akm_observed".to_string(),
        akm_to_json(&last_parity.akm_observed),
    ));

    emit_json(&JsonValue::Object(entries), opts)
}

fn cmd_demo(opts: &CliOptions) -> Result<()> {
    let data = load_dataset(opts, false)?;
    let cfg = build_configs(opts);

    let t0 = Instant::now();
    let suite = estimate_all(&data, &cfg)?;
    let akm_obs = estimate_akm(
        &data,
        &AkmConfig {
            shock_mode: AkmShockMode::Observed,
            ..cfg.akm
        },
    )?;
    let loo = compute_leave_one_out(&data, &suite.rotemberg.top_industry_indices)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    if opts.json || opts.output.is_some() {
        let mut entries = suite_summary_fields(&suite);
        entries.push((
            "threads".to_string(),
            JsonValue::Number(effective_num_threads() as f64),
        ));
        entries.push(("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms)));
        entries.push(("ssiv".to_string(), ssiv_to_json(&suite.ssiv)));
        entries.push((
            "rotemberg".to_string(),
            rotemberg_to_json(&suite.rotemberg, false),
        ));
        entries.push(("bhj".to_string(), bhj_to_json(&suite.bhj)));
        entries.push(("akm".to_string(), akm_to_json(&suite.akm)));
        let json = JsonValue::Object(entries);
        if let Some(ref out_path) = opts.output {
            write_json_output(out_path, &json, opts.pretty)?;
        }
        if opts.json {
            println!("{}", json.to_json_string(opts.pretty));
            return Ok(());
        }
    }

    let n_ctrl = data.controls.as_ref().map(|c| c.cols()).unwrap_or(0);
    println!("========================================================================");
    println!("bartik-rs v{VERSION} — Shift-Share (Bartik) IV Full Diagnostic Demo");
    println!(
        "Panel: L = {} locations, K = {} industries, p = {} controls | threads = {} | {:.2} ms",
        data.num_locations(),
        data.num_shocks(),
        n_ctrl,
        effective_num_threads(),
        elapsed_ms
    );
    println!("========================================================================");
    println!();
    println!("1. Baseline Shift-Share 2SLS (Location-Level)");
    println!(
        "   beta_SSIV      = {:+.10}  (OLS = {:+.10}, RF = {:+.10})",
        suite.ssiv.beta_ssiv, suite.ssiv.beta_ols, suite.ssiv.beta_rf
    );
    println!(
        "   SE (EHW)       = {:.10}  | SE (Hom) = {:.10}",
        suite.ssiv.se_ehw, suite.ssiv.se_homoskedastic
    );
    if let Some(se_cl) = suite.ssiv.se_regional_cluster {
        println!("   SE (Reg Clust) = {se_cl:.10}");
    }
    println!(
        "   First-Stage F  = {:.4} (EHW), {:.4} (Hom)",
        suite.ssiv.first_stage_f_ehw, suite.ssiv.first_stage_f_hom
    );
    println!();
    println!("2. Goldsmith-Pinkham, Sorkin & Swift (2020) Rotemberg Decomposition");
    println!(
        "   sum(alpha_k)   = {:.12}  (pos = {:.6}, neg = {:.6}, #neg = {})",
        suite.rotemberg.alpha_sum,
        suite.rotemberg.positive_weight_sum,
        suite.rotemberg.negative_weight_sum,
        suite.rotemberg.negative_weight_count
    );
    println!(
        "   decomp_error   = {:.3e}   | K_eff(alpha) = {:.2} | L1 norm = {:.4}",
        suite.rotemberg.decomposition_error,
        suite.rotemberg.effective_rotemberg_industries,
        suite.rotemberg.l1_weight_norm
    );
    if let Some(ref ov) = suite.rotemberg.overid {
        println!(
            "   Overid (rank {}): 2SLS(S) = {:+.6}, LIML = {}, Fuller(1) = {}, Sargan p = {:.4}",
            ov.share_rank,
            ov.beta_2sls_shares,
            ov.beta_liml
                .map(|v| format!("{v:+.6}"))
                .unwrap_or_else(|| "NA".to_string()),
            ov.beta_fuller_1
                .map(|v| format!("{v:+.6}"))
                .unwrap_or_else(|| "NA".to_string()),
            ov.sargan_p_value
        );
    }
    println!(
        "   Top-{} Industries by alpha_k (with Leave-One-Out delta_beta):",
        suite.rotemberg.top_industry_indices.len()
    );
    println!(
        "   {:<10} {:>12} {:>12} {:>10} {:>12}",
        "Industry", "alpha_k", "beta_k", "F_k(EHW)", "LOO delta"
    );
    for (pos, &idx) in suite.rotemberg.top_industry_indices.iter().enumerate() {
        if let Some(ind) = suite.rotemberg.industries.get(idx) {
            let lbl = ind
                .name
                .clone()
                .unwrap_or_else(|| format!("ind_{}", ind.index));
            let bk_str = ind
                .beta_k
                .map(|v| format!("{v:+.6}"))
                .unwrap_or_else(|| "NA".to_string());
            let loo_str = loo
                .get(pos)
                .map(|r| format!("{:+.6}", r.delta_beta))
                .unwrap_or_else(|| "NA".to_string());
            println!(
                "   {:<10} {:>+12.6} {:>12} {:>10.2} {:>12}",
                lbl, ind.alpha_k, bk_str, ind.first_stage_f_ehw, loo_str
            );
        }
    }
    println!();
    println!("3. Borusyak, Hull & Jaravel (2022) Exposure-Robust Shock-Level SSIV");
    println!(
        "   beta_BHJ       = {:+.10}  | SE_BHJ = {:.10}  | p = {:.4e}",
        suite.bhj.beta_bhj, suite.bhj.se_bhj, suite.bhj.p_value
    );
    println!(
        "   F_KP (shock)   = {:.4}        | N_eff(shock) = {:.2}, N_eff(cluster) = {:.2}",
        suite.bhj.first_stage_f_kp,
        suite.bhj.effective_sample_size.n_eff_shock,
        suite.bhj.effective_sample_size.n_eff_cluster
    );
    println!(
        "   BHJ 95% CI     = {}  | |beta_BHJ - beta_SSIV| = {:.3e}",
        format_ci(suite.bhj.ci),
        suite.bhj.parity_diff_vs_ssiv
    );
    println!();
    println!("4. Adao, Kolesar & Morales (2019) AKM & AKM0 Shift-Share Inference");
    println!(
        "   SE_AKM (proj)  = {:.10}  | 95% CI_AKM  = {}",
        suite.akm.se_akm,
        format_ci(suite.akm.ci_akm)
    );
    println!(
        "   SE_AKM0 (eff)  = {:.10}  | 95% CI_AKM0 = {}",
        suite.akm.se_akm0_effective,
        format_ci(suite.akm.ci_akm0)
    );
    println!(
        "   AKM F-stat     = {:.4}        | |SE_AKM(obs) - SE_BHJ(HC0)| = {:.3e}",
        suite.akm.first_stage_f_akm,
        (akm_obs.se_akm - suite.bhj.se_bhj).abs()
    );
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_usage();
        return Ok(());
    }
    if args[0] == "-V" || args[0] == "--version" || args[0] == "version" {
        println!("bartik {VERSION}");
        return Ok(());
    }

    let cmd = args[0].as_str();
    let opts = parse_options(&args[1..])?;
    set_num_threads(opts.threads);

    match cmd {
        "estimate" => cmd_estimate(&opts),
        "parity" => cmd_parity(&opts),
        "bench" => cmd_bench(&opts),
        "demo" => cmd_demo(&opts),
        "ssiv" => {
            let data = load_dataset(&opts, false)?;
            let cfg = build_configs(&opts);
            let res = estimate_ssiv(&data, &cfg.ssiv)?;
            if opts.json || opts.output.is_some() {
                emit_json(&ssiv_to_json(&res), &opts)?;
            } else {
                println!(
                    "SSIV: beta = {:.10}, se_ehw = {:.10}, se_hom = {:.10}, F_ehw = {:.4}",
                    res.beta_ssiv, res.se_ehw, res.se_homoskedastic, res.first_stage_f_ehw
                );
            }
            Ok(())
        }
        "rotemberg" => {
            let data = load_dataset(&opts, false)?;
            let cfg = build_configs(&opts);
            let res = compute_rotemberg(&data, &cfg.rotemberg)?;
            if opts.json || opts.output.is_some() {
                emit_json(&rotemberg_to_json(&res, false), &opts)?;
            } else {
                println!(
                    "Rotemberg: beta = {:.10}, sum(alpha) = {:.12}, decomp_err = {:.3e}, K_eff_alpha = {:.2}",
                    res.beta_bartik,
                    res.alpha_sum,
                    res.decomposition_error,
                    res.effective_rotemberg_industries
                );
            }
            Ok(())
        }
        "bhj" => {
            let data = load_dataset(&opts, false)?;
            let cfg = build_configs(&opts);
            let res = estimate_bhj(&data, &cfg.bhj)?;
            if opts.json || opts.output.is_some() {
                emit_json(&bhj_to_json(&res), &opts)?;
            } else {
                println!(
                    "BHJ: beta = {:.10}, se_bhj = {:.10}, F_KP = {:.4}, N_eff = {:.2}, parity_diff = {:.3e}",
                    res.beta_bhj,
                    res.se_bhj,
                    res.first_stage_f_kp,
                    res.effective_sample_size.n_eff_shock,
                    res.parity_diff_vs_ssiv
                );
            }
            Ok(())
        }
        "akm" => {
            let data = load_dataset(&opts, false)?;
            let cfg = build_configs(&opts);
            let res = estimate_akm(&data, &cfg.akm)?;
            if opts.json || opts.output.is_some() {
                emit_json(&akm_to_json(&res), &opts)?;
            } else {
                println!(
                    "AKM: beta = {:.10}, se_akm = {:.10}, se_akm0_eff = {:.10}, se_ehw = {:.10}",
                    res.beta_hat, res.se_akm, res.se_akm0_effective, res.se_ehw
                );
            }
            Ok(())
        }
        "all" => {
            let data = load_dataset(&opts, false)?;
            let cfg = build_configs(&opts);
            let suite = estimate_all(&data, &cfg)?;
            if opts.json || opts.output.is_some() {
                let obj = JsonValue::Object(vec![
                    ("ssiv".to_string(), ssiv_to_json(&suite.ssiv)),
                    (
                        "rotemberg".to_string(),
                        rotemberg_to_json(&suite.rotemberg, false),
                    ),
                    ("bhj".to_string(), bhj_to_json(&suite.bhj)),
                    ("akm".to_string(), akm_to_json(&suite.akm)),
                ]);
                emit_json(&obj, &opts)?;
            } else {
                println!(
                    "SSIV      beta = {:.10}  se_ehw = {:.10}  F_ehw = {:.4}",
                    suite.ssiv.beta_ssiv, suite.ssiv.se_ehw, suite.ssiv.first_stage_f_ehw
                );
                println!(
                    "Rotemberg sum(alpha) = {:.12}  decomp_err = {:.3e}  K_eff_alpha = {:.2}",
                    suite.rotemberg.alpha_sum,
                    suite.rotemberg.decomposition_error,
                    suite.rotemberg.effective_rotemberg_industries
                );
                println!(
                    "BHJ       beta = {:.10}  se_bhj = {:.10}  N_eff = {:.2}  parity = {:.3e}",
                    suite.bhj.beta_bhj,
                    suite.bhj.se_bhj,
                    suite.bhj.effective_sample_size.n_eff_shock,
                    suite.bhj.parity_diff_vs_ssiv
                );
                println!(
                    "AKM/AKM0  beta = {:.10}  se_akm = {:.10}  se_akm0_eff = {:.10}",
                    suite.akm.beta_hat, suite.akm.se_akm, suite.akm.se_akm0_effective
                );
            }
            Ok(())
        }
        other => Err(BartikError::InvalidParameter {
            name: "subcommand",
            reason: format!("unknown subcommand `{other}` (run `bartik --help` for usage)"),
        }),
    }
}

fn print_usage() {
    println!(
        "\
bartik {VERSION} — Shift-Share (Bartik) IV: Rotemberg Weights, BHJ & AKM/AKM0 Inference

USAGE:
    bartik <COMMAND> [OPTIONS]

COMMANDS:
    estimate    Run full SSIV + Rotemberg + BHJ + AKM/AKM0 estimation on CSV and emit JSON + elapsed_ms
    parity      Run exact parity suite (including vectors, LOO, and AKM-BHJ checks) and emit JSON
    bench       Run cold + warm multi-threaded benchmark and emit median ms + estimates as JSON
    demo        Run self-contained synthetic example and print a formatted diagnostic summary
    ssiv        Baseline shift-share 2SLS / OLS / reduced-form estimation
    rotemberg   Goldsmith-Pinkham, Sorkin & Swift (2020) Rotemberg weights & overid tests
    bhj         Borusyak, Hull & Jaravel (2022) shock-level SSIV, N_eff & balance tests
    akm         Adao, Kolesar & Morales (2019) AKM & AKM0 exposure-robust inference
    all         Run full SSIV + Rotemberg + BHJ + AKM/AKM0 diagnostic suite
    version     Print version information
    help        Print this help message

OPTIONS:
    --input, -i <PATH>        Input shift-share CSV file (auto-detects long or wide format)
    --output, -o <PATH>       Write structured JSON output to file path
    --threads, -t <N>         Maximum worker threads (default: available CPU parallelism)
    --runs, -r <R>            Number of warm benchmark runs for `bench` (default: 3)
    --json                    Emit compact JSON output
    --pretty                  Emit pretty-printed JSON output
    --locations <L>           Synthetic panel location count (default 200; 722 for bench)
    --shocks <K>              Synthetic panel industry/shock count (default 50; 397 for bench)
    --controls <p>            Synthetic panel control count (default 4; 8 for bench)
    --shock-clusters <C>      Shock cluster count (default 10; 40 for bench)
    --region-clusters <G>     Regional cluster count (default 20; 48 for bench)
    --seed <S>                Deterministic PRNG seed (default 20260101)
    --alpha <A>               Significance level (default 0.05)
    --beta0 <B>               Null hypothesis value (default 0.0)
    --incomplete-shares       Generate incomplete exposure shares
    --auto-share-sum          Auto-augment W with S*Q in BHJ
    --reduced-form            Run reduced-form OLS (Y on B) instead of 2SLS
    --shock-mode <MODE>       AKM shock mode: projected | observed (default projected)
    --dof <MODE>              DOF adjustment: hc0 | hc1 | cluster | cr1 (default hc0)
    --skip-overid             Skip full-share overidentification diagnostics
    --panel-csv <PATH>        Load panel CSV (columns: y, x, [weight], [region_cluster], [w_*])
    --shares-csv <PATH>       Load L x K exposure shares CSV
    --shocks-csv <PATH>       Load K-row shocks CSV (columns: g, [shock_cluster], [industry])"
    );
}
