//! Comprehensive CLI integration tests for `bartik` covering `demo`, `estimate`,
//! `parity`, `bench`, subcommands, multi-CSV input, and invalid-argument error exit codes.

use std::fs;
use std::process::Command;

use bartik_core::{
    generate_synthetic_shift_share, write_csv, write_shift_share_csv, SyntheticDgpConfig,
};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_bartik")
}

#[test]
fn cli_help_and_version_succeed() {
    for flag in ["--help", "-h", "help", "--version", "-V", "version"] {
        let out = Command::new(bin_path()).arg(flag).output().unwrap();
        assert!(out.status.success(), "flag `{flag}` failed");
        assert!(!out.stdout.is_empty(), "empty stdout for `{flag}`");
    }
    let no_args = Command::new(bin_path()).output().unwrap();
    assert!(no_args.status.success());
    assert!(String::from_utf8_lossy(&no_args.stdout).contains("USAGE:"));
}

#[test]
fn cli_demo_text_and_json_modes() {
    let pid = std::process::id();
    let json_out = std::env::temp_dir().join(format!("bartik_demo_test_{pid}.json"));

    let out_text = Command::new(bin_path())
        .args([
            "demo",
            "--locations",
            "60",
            "--shocks",
            "15",
            "--controls",
            "2",
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out_text.status.success(),
        "demo text failed: {}",
        String::from_utf8_lossy(&out_text.stderr)
    );
    let stdout_text = String::from_utf8_lossy(&out_text.stdout);
    assert!(stdout_text.contains("Baseline Shift-Share 2SLS"));
    assert!(stdout_text.contains("Rotemberg Decomposition"));
    assert!(stdout_text.contains("Borusyak, Hull & Jaravel"));
    assert!(stdout_text.contains("Adao, Kolesar & Morales"));

    let out_json = Command::new(bin_path())
        .args([
            "demo",
            "--locations=50",
            "--shocks=12",
            "--json",
            "--output",
            json_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_json.status.success(),
        "demo json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let file_json = fs::read_to_string(&json_out).unwrap();
    assert!(file_json.contains("\"beta_ssiv\""));
    assert!(file_json.contains("\"alpha_sum\""));
    assert!(file_json.contains("\"beta_bhj\""));
    assert!(file_json.contains("\"se_akm\""));

    let _ = fs::remove_file(&json_out);
}

#[test]
fn cli_estimate_parity_bench_and_subcommands() {
    let pid = std::process::id();
    let tmp = std::env::temp_dir();
    let csv_path = tmp.join(format!("bartik_cli_tests_data_{pid}.csv"));
    let est_out = tmp.join(format!("bartik_cli_tests_est_{pid}.json"));
    let par_out = tmp.join(format!("bartik_cli_tests_par_{pid}.json"));
    let bench_out = tmp.join(format!("bartik_cli_tests_bench_{pid}.json"));

    let cfg = SyntheticDgpConfig {
        n_locations: 100,
        n_shocks: 24,
        n_controls: 3,
        n_shock_clusters: 6,
        n_region_clusters: 10,
        seed: 2026_1111,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    write_shift_share_csv(&csv_path, &data).unwrap();

    // 1. estimate with options
    let est = Command::new(bin_path())
        .args([
            "estimate",
            "-i",
            csv_path.to_str().unwrap(),
            "-o",
            est_out.to_str().unwrap(),
            "-t",
            "2",
            "--pretty",
            "--dof",
            "hc0",
            "--shock-mode",
            "observed",
        ])
        .output()
        .unwrap();
    assert!(
        est.status.success(),
        "{}",
        String::from_utf8_lossy(&est.stderr)
    );
    let est_text = fs::read_to_string(&est_out).unwrap();
    assert!(est_text.contains("\"beta_ssiv\""));
    assert!(est_text.contains("\"elapsed_ms\""));
    assert!(est_text.contains("\"se_akm\""));

    // 2. parity
    let par = Command::new(bin_path())
        .args([
            "parity",
            "--input",
            csv_path.to_str().unwrap(),
            "--output",
            par_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        par.status.success(),
        "{}",
        String::from_utf8_lossy(&par.stderr)
    );
    let par_text = fs::read_to_string(&par_out).unwrap();
    assert!(par_text.contains("\"all_within_1e10\":true"));
    assert!(par_text.contains("\"alpha_weights\""));
    assert!(par_text.contains("\"beta_k\""));
    assert!(par_text.contains("\"leave_one_out_top_k\""));
    assert!(par_text.contains("\"akm_observed\""));

    // 3. bench
    let bench = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            csv_path.to_str().unwrap(),
            "--runs",
            "3",
            "--threads",
            "2",
            "--output",
            bench_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        bench.status.success(),
        "{}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_text = fs::read_to_string(&bench_out).unwrap();
    assert!(bench_text.contains("\"cold_ms\""));
    assert!(bench_text.contains("\"warm_runs_ms\""));
    assert!(bench_text.contains("\"median_ms\""));
    assert!(bench_text.contains("\"estimates\""));

    // 4. Granular subcommands (ssiv, rotemberg, bhj, akm, all) in text & json
    for sub in ["ssiv", "rotemberg", "bhj", "akm", "all"] {
        let out_txt = Command::new(bin_path())
            .args([sub, "--input", csv_path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(out_txt.status.success(), "subcommand `{sub}` text failed");
        assert!(!out_txt.stdout.is_empty());

        let out_json = Command::new(bin_path())
            .args([sub, "--input", csv_path.to_str().unwrap(), "--json"])
            .output()
            .unwrap();
        assert!(out_json.status.success(), "subcommand `{sub}` json failed");
        let s = String::from_utf8_lossy(&out_json.stdout);
        assert!(s.trim_start().starts_with('{'));
    }

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&est_out);
    let _ = fs::remove_file(&par_out);
    let _ = fs::remove_file(&bench_out);
}

#[test]
fn cli_multi_csv_panel_shares_shocks_input() {
    let pid = std::process::id();
    let tmp = std::env::temp_dir();
    let panel_csv = tmp.join(format!("bartik_panel_{pid}.csv"));
    let shares_csv = tmp.join(format!("bartik_shares_{pid}.csv"));
    let shocks_csv = tmp.join(format!("bartik_shocks_{pid}.csv"));

    let data = generate_synthetic_shift_share(&SyntheticDgpConfig {
        n_locations: 40,
        n_shocks: 8,
        n_controls: 2,
        n_shock_clusters: 2,
        n_region_clusters: 4,
        seed: 2026_1212,
        ..SyntheticDgpConfig::default()
    })
    .unwrap();

    let ctrl = data.controls.as_ref().unwrap();
    let rc = data.region_clusters.as_ref().unwrap();
    let panel_rows: Vec<Vec<String>> = (0..data.num_locations())
        .map(|l| {
            vec![
                format!("{:.15e}", data.y[l]),
                format!("{:.15e}", data.x[l]),
                rc[l].to_string(),
                format!("{:.15e}", ctrl.get(l, 0).unwrap()),
                format!("{:.15e}", ctrl.get(l, 1).unwrap()),
            ]
        })
        .collect();
    write_csv(
        &panel_csv,
        &["y", "x", "region_cluster", "w_0", "w_1"],
        &panel_rows,
    )
    .unwrap();

    let share_headers: Vec<String> = (0..data.num_shocks()).map(|k| format!("s_{k}")).collect();
    let share_hdr_refs: Vec<&str> = share_headers.iter().map(String::as_str).collect();
    let share_rows: Vec<Vec<String>> = (0..data.num_locations())
        .map(|l| {
            (0..data.num_shocks())
                .map(|k| format!("{:.15e}", data.shares.get(l, k).unwrap()))
                .collect()
        })
        .collect();
    write_csv(&shares_csv, &share_hdr_refs, &share_rows).unwrap();

    let sc = data.shock_clusters.as_ref().unwrap();
    let shock_rows: Vec<Vec<String>> = (0..data.num_shocks())
        .map(|k| {
            vec![
                format!("{:.15e}", data.shocks[k]),
                sc[k].to_string(),
                format!("ind_{k}"),
            ]
        })
        .collect();
    write_csv(
        &shocks_csv,
        &["g", "shock_cluster", "industry"],
        &shock_rows,
    )
    .unwrap();

    let out = Command::new(bin_path())
        .args([
            "estimate",
            "--panel-csv",
            panel_csv.to_str().unwrap(),
            "--shares-csv",
            shares_csv.to_str().unwrap(),
            "--shocks-csv",
            shocks_csv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"n_locations\":40"));
    assert!(stdout.contains("\"n_shocks\":8"));

    let _ = fs::remove_file(&panel_csv);
    let _ = fs::remove_file(&shares_csv);
    let _ = fs::remove_file(&shocks_csv);
}

#[test]
fn cli_invalid_arguments_and_bad_inputs_return_nonzero_exit_code() {
    let bad_cases: Vec<Vec<&str>> = vec![
        vec!["unknown_subcommand"],
        vec!["estimate", "--nonexistent-flag"],
        vec!["estimate", "--input"],
        vec!["demo", "--threads", "0"],
        vec!["demo", "--threads", "not_a_number"],
        vec!["bench", "--runs", "0"],
        vec!["estimate", "--alpha", "1.5"],
        vec!["estimate", "--alpha", "0.0"],
        vec!["estimate", "--beta0", "NaN"],
        vec!["estimate", "--shock-mode", "bogus"],
        vec!["estimate", "--dof", "invalid_dof"],
        vec![
            "estimate",
            "--input",
            "/nonexistent/bartik_missing_input.csv",
        ],
        vec!["demo", "--locations", "2", "--shocks", "1"], // HC1 insufficient DOF
    ];

    for args in bad_cases {
        let out = Command::new(bin_path()).args(&args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected non-zero exit for `{args:?}`, got success"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected clean error message on stderr for `{args:?}`, got: `{stderr}`"
        );
    }

    // Bad CSV file with NaN should exit non-zero cleanly.
    let pid = std::process::id();
    let bad_csv = std::env::temp_dir().join(format!("bartik_cli_bad_{pid}.csv"));
    fs::write(
        &bad_csv,
        "row_type,y,x,s_0,s_1\nshock,,,1.0,-1.0\ndata,1.0,NaN,0.5,0.5\n",
    )
    .unwrap();
    let out = Command::new(bin_path())
        .args(["estimate", "--input", bad_csv.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));
    let _ = fs::remove_file(&bad_csv);
}
