//! Integration tests for the zero-dependency `bartik` CLI binary.

use std::fs;
use std::process::Command;

use bartik_core::{generate_synthetic_shift_share, write_shift_share_csv, SyntheticDgpConfig};

#[test]
fn cli_estimate_parity_bench_and_demo_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_bartik");
    let pid = std::process::id();
    let tmp = std::env::temp_dir();

    let csv_path = tmp.join(format!("bartik_cli_test_{pid}.csv"));
    let est_out = tmp.join(format!("bartik_cli_est_{pid}.json"));
    let par_out = tmp.join(format!("bartik_cli_par_{pid}.json"));
    let bench_out = tmp.join(format!("bartik_cli_bench_{pid}.json"));

    let cfg = SyntheticDgpConfig {
        n_locations: 120,
        n_shocks: 30,
        n_controls: 3,
        n_shock_clusters: 6,
        n_region_clusters: 10,
        seed: 2026_0909,
        ..SyntheticDgpConfig::default()
    };
    let data = generate_synthetic_shift_share(&cfg).unwrap();
    write_shift_share_csv(&csv_path, &data).unwrap();

    // 1. estimate --input <csv> --output <json> --threads 2
    let out = Command::new(bin)
        .args([
            "estimate",
            "--input",
            csv_path.to_str().unwrap(),
            "--output",
            est_out.to_str().unwrap(),
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "estimate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let est_json = fs::read_to_string(&est_out).unwrap();
    assert!(est_json.contains("\"beta_ssiv\""));
    assert!(est_json.contains("\"elapsed_ms\""));
    assert!(est_json.contains("\"se_bhj\""));
    assert!(est_json.contains("\"se_akm\""));

    // 2. parity --input <csv> --output <json>
    let out = Command::new(bin)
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
        out.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let par_json = fs::read_to_string(&par_out).unwrap();
    assert!(par_json.contains("\"all_within_1e10\":true"));
    assert!(par_json.contains("\"alpha_weights\""));
    assert!(par_json.contains("\"leave_one_out_top_k\""));
    assert!(par_json.contains("\"akm_observed\""));

    // 3. bench --input <csv> --runs 3 --threads 2 --output <json>
    let out = Command::new(bin)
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
        out.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bench_json = fs::read_to_string(&bench_out).unwrap();
    assert!(bench_json.contains("\"median_ms\""));
    assert!(bench_json.contains("\"cold_ms\""));
    assert!(bench_json.contains("\"warm_runs_ms\""));

    // 4. demo
    let out = Command::new(bin)
        .args([
            "demo",
            "--locations",
            "80",
            "--shocks",
            "20",
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let demo_stdout = String::from_utf8_lossy(&out.stdout);
    assert!(demo_stdout.contains("Baseline Shift-Share 2SLS"));
    assert!(demo_stdout.contains("Rotemberg Decomposition"));
    assert!(demo_stdout.contains("Borusyak, Hull & Jaravel"));
    assert!(demo_stdout.contains("Adao, Kolesar & Morales"));

    let _ = fs::remove_file(&csv_path);
    let _ = fs::remove_file(&est_out);
    let _ = fs::remove_file(&par_out);
    let _ = fs::remove_file(&bench_out);
}
