#!/usr/bin/env python3
"""Parity and speedup comparator between the compiled Rust `bartik` CLI and `bench_python.py`.

Runs both engines on `benchmarks/data/parity.csv` and `benchmarks/data/scale.csv`,
compares every scalar, CI endpoint, overidentification statistic, leave-one-out row,
and full Rotemberg `alpha_k` / `beta_k` vectors against tolerance `1e-10`, and prints
a structured JSON summary (exiting non-zero if any parity check fails).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_TOL = 1e-10


def _resolve_rust_binary() -> Path:
    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / "bartik")
        candidates.append(Path(cargo_target) / "release" / "bartik-cli")
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "target" / "release" / "bartik")
    candidates.append(repo_root / "target" / "release" / "bartik-cli")
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        f"Compiled release Rust binary not found. Searched: {[str(c) for c in candidates]}"
    )


def _run_rust_json(bin_path: Path, args: list[str]) -> tuple[dict[str, Any], float]:
    """Runs Rust CLI via tempfile + `os.wait4`, returning parsed JSON and true child peak RSS (MB)."""
    with tempfile.TemporaryFile() as out_fh, tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen([str(bin_path), *args], stdout=out_fh, stderr=err_fh)
        _, status, rusage = os.wait4(proc.pid, 0)
        exit_code = os.waitstatus_to_exitcode(status)
        out_fh.seek(0)
        err_fh.seek(0)
        stdout_text = out_fh.read().decode("utf-8")
        stderr_text = err_fh.read().decode("utf-8")
    if exit_code != 0:
        raise RuntimeError(f"Rust CLI exited with {exit_code}: {stderr_text.strip()}")
    rss_raw = rusage.ru_maxrss
    rss_mb = float(rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss_raw) / 1024.0
    return json.loads(stdout_text), rss_mb


def _compare_scalar(
    checks: dict[str, dict[str, Any]],
    name: str,
    rust_val: float | None,
    py_val: float | None,
    tol: float,
) -> None:
    if rust_val is None and py_val is None:
        checks[name] = {
            "rust": None,
            "python": None,
            "abs_diff": 0.0,
            "rel_diff": 0.0,
            "pass": True,
        }
        return
    if rust_val is None or py_val is None:
        checks[name] = {
            "rust": rust_val,
            "python": py_val,
            "abs_diff": math.inf,
            "rel_diff": math.inf,
            "pass": False,
        }
        return
    abs_diff = abs(float(rust_val) - float(py_val))
    denom = max(abs(float(py_val)), abs(float(rust_val)), 1.0)
    rel_diff = abs_diff / denom
    # Strictly enforce absolute error <= tol across all scalars (core parameters and statistics).
    passed = abs_diff <= tol
    checks[name] = {
        "rust": float(rust_val),
        "python": float(py_val),
        "abs_diff": float(abs_diff),
        "rel_diff": float(rel_diff),
        "pass": passed,
    }


def _compare_ci(
    checks: dict[str, dict[str, Any]],
    prefix: str,
    rust_ci: dict[str, Any],
    py_ci: dict[str, Any],
    tol: float,
) -> None:
    same_type = rust_ci["type"] == py_ci["type"]
    checks[f"{prefix}.type"] = {
        "rust": rust_ci["type"],
        "python": py_ci["type"],
        "abs_diff": 0.0 if same_type else math.inf,
        "pass": same_type,
    }
    if same_type:
        for key in ("lower", "upper", "left_upper", "right_lower"):
            if key in rust_ci or key in py_ci:
                _compare_scalar(checks, f"{prefix}.{key}", rust_ci.get(key), py_ci.get(key), tol)


def _compare_vector(
    checks: dict[str, dict[str, Any]],
    name: str,
    rust_vec: list[float | None],
    py_vec: list[float | None],
    tol: float,
) -> None:
    if len(rust_vec) != len(py_vec):
        checks[name] = {"abs_diff": math.inf, "length_match": False, "pass": False}
        return
    max_abs = 0.0
    max_rel = 0.0
    mismatch_none = False
    for r_v, p_v in zip(rust_vec, py_vec):
        if r_v is None and p_v is None:
            continue
        if r_v is None or p_v is None:
            mismatch_none = True
            max_abs = math.inf
            break
        diff = abs(float(r_v) - float(p_v))
        rel = diff / max(abs(float(p_v)), 1.0)
        max_abs = max(max_abs, diff)
        max_rel = max(max_rel, rel)
    checks[name] = {
        "count": len(rust_vec),
        "max_abs_diff": float(max_abs),
        "max_rel_diff": float(max_rel),
        "abs_diff": float(max_abs),
        "pass": (not mismatch_none) and (max_abs <= tol),
    }


def _compare_dataset(
    rust_par: dict[str, Any],
    py_res: dict[str, Any],
    tol: float,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    # Top-level summary scalars.
    for key in (
        "beta_ssiv",
        "se_ehw",
        "alpha_sum",
        "decomposition_error",
        "beta_bhj",
        "se_bhj",
        "se_bhj_hc1",
        "n_eff_shock",
        "first_stage_f_kp",
        "se_akm",
        "se_akm_observed",
        "se_akm0_effective",
        "first_stage_f_akm",
    ):
        _compare_scalar(checks, f"summary.{key}", rust_par.get(key), py_res.get(key), tol)

    # SSIV block.
    for key in (
        "beta_ssiv",
        "beta_ols",
        "beta_rf",
        "first_stage_pi",
        "denominator",
        "se_homoskedastic",
        "se_ehw",
        "se_regional_cluster",
        "first_stage_f_hom",
        "first_stage_f_ehw",
        "first_stage_f_cluster",
    ):
        _compare_scalar(checks, f"ssiv.{key}", rust_par["ssiv"].get(key), py_res["ssiv"].get(key), tol)

    # Rotemberg block + full vectors + overid + LOO.
    r_rot, p_rot = rust_par["rotemberg"], py_res["rotemberg"]
    for key in (
        "beta_bartik",
        "alpha_sum",
        "weighted_beta_sum",
        "decomposition_error",
        "positive_weight_sum",
        "negative_weight_sum",
        "l1_weight_norm",
        "hhi_alpha",
        "effective_rotemberg_industries",
        "top_k_weight_sum",
    ):
        _compare_scalar(checks, f"rotemberg.{key}", r_rot.get(key), p_rot.get(key), tol)
    checks["rotemberg.negative_weight_count"] = {
        "rust": int(r_rot["negative_weight_count"]),
        "python": int(p_rot["negative_weight_count"]),
        "abs_diff": abs(float(r_rot["negative_weight_count"]) - float(p_rot["negative_weight_count"])),
        "pass": int(r_rot["negative_weight_count"]) == int(p_rot["negative_weight_count"]),
    }
    _compare_ci(checks, "rotemberg.bartik_ar_ci", r_rot["bartik_ar_ci"], p_rot["bartik_ar_ci"], tol)
    _compare_vector(checks, "rotemberg.alpha_weights", r_rot["alpha_weights"], p_rot["alpha_weights"], tol)
    _compare_vector(checks, "rotemberg.beta_k", r_rot["beta_k"], p_rot["beta_k"], tol)

    # Overid block (present for both full-rank incomplete & complete-share panels with L > r_W + r_S).
    r_ov, p_ov = r_rot.get("overid"), p_rot.get("overid")
    if r_ov is not None and p_ov is not None:
        for key in (
            "share_rank",
            "overid_df",
            "beta_2sls_shares",
            "beta_liml",
            "kappa_liml",
            "beta_fuller_1",
            "beta_fuller_4",
            "beta_gmm2",
            "sargan_stat",
            "sargan_p_value",
            "hansen_j_stat",
            "hansen_j_p_value",
            "beta_k_weighted_sd",
        ):
            _compare_scalar(checks, f"overid.{key}", r_ov.get(key), p_ov.get(key), tol)

    # Leave-one-out top-k.
    r_loo, p_loo = rust_par["leave_one_out_top_k"], py_res["leave_one_out_top_k"]
    _compare_vector(
        checks,
        "loo.beta_loo",
        [row["beta_loo"] for row in r_loo],
        [row["beta_loo"] for row in p_loo],
        tol,
    )
    _compare_vector(
        checks,
        "loo.delta_beta",
        [row["delta_beta"] for row in r_loo],
        [row["delta_beta"] for row in p_loo],
        tol,
    )
    loo_idx_match = [int(row["excluded_index"]) for row in r_loo] == [int(row["excluded_index"]) for row in p_loo]
    checks["loo.excluded_indices"] = {
        "rust": [int(row["excluded_index"]) for row in r_loo],
        "python": [int(row["excluded_index"]) for row in p_loo],
        "abs_diff": 0.0 if loo_idx_match else math.inf,
        "pass": loo_idx_match,
    }

    # BHJ block.
    r_bhj, p_bhj = rust_par["bhj"], py_res["bhj"]
    for key in (
        "beta_bhj",
        "se_bhj",
        "t_stat",
        "p_value",
        "first_stage_coef",
        "first_stage_se",
        "first_stage_f_kp",
        "reduced_form_coef",
        "reduced_form_se",
        "shock_control_rank",
        "k_active",
        "hhi_shock",
        "n_eff_shock",
        "max_shock_share",
        "n_clusters",
        "hhi_cluster",
        "n_eff_cluster",
        "max_cluster_share",
        "share_sum_min",
        "share_sum_max",
        "share_sum_sd",
        "parity_diff_vs_ssiv",
    ):
        _compare_scalar(checks, f"bhj.{key}", r_bhj.get(key), p_bhj.get(key), tol)
    checks["bhj.share_sum_in_controls"] = {
        "rust": r_bhj["share_sum_in_controls"],
        "python": p_bhj["share_sum_in_controls"],
        "abs_diff": 0.0 if r_bhj["share_sum_in_controls"] == p_bhj["share_sum_in_controls"] else math.inf,
        "pass": r_bhj["share_sum_in_controls"] == p_bhj["share_sum_in_controls"],
    }
    _compare_ci(checks, "bhj.ci", r_bhj["ci"], p_bhj["ci"], tol)
    for key in (
        "weighted_mean",
        "weighted_sd",
        "residualized_sd",
        "weighted_iqr",
        "min",
        "max",
        "between_cluster_r2",
    ):
        _compare_scalar(
            checks,
            f"bhj.shock_summary.{key}",
            r_bhj["shock_summary"].get(key),
            p_bhj["shock_summary"].get(key),
            tol,
        )

    # AKM projected & observed blocks.
    for block_name in ("akm", "akm_observed"):
        r_a, p_a = rust_par[block_name], py_res[block_name]
        for key in (
            "beta_hat",
            "se_akm",
            "t_stat_akm",
            "p_value_akm",
            "se_akm0_effective",
            "akm0_se_at_beta0",
            "akm0_t_stat",
            "akm0_p_value",
            "first_stage_f_akm",
            "discriminant",
            "n_sector_clusters",
            "se_ehw",
            "se_homoskedastic",
            "se_regional_cluster",
        ):
            _compare_scalar(checks, f"{block_name}.{key}", r_a.get(key), p_a.get(key), tol)
        _compare_vector(checks, f"{block_name}.quadratic_coeffs", r_a["quadratic_coeffs"], p_a["quadratic_coeffs"], tol)
        _compare_ci(checks, f"{block_name}.ci_akm", r_a["ci_akm"], p_a["ci_akm"], tol)
        _compare_ci(checks, f"{block_name}.ci_akm0", r_a["ci_akm0"], p_a["ci_akm0"], tol)

    # Compute worst-case discrepancy across numeric checks.
    failed = {k: v for k, v in checks.items() if not v["pass"]}
    worst_name = ""
    worst_diff = -1.0
    for k, v in checks.items():
        d = v.get("abs_diff", 0.0)
        if isinstance(d, (int, float)) and d > worst_diff:
            worst_diff = float(d)
            worst_name = k

    # Core headline metrics required by task spec.
    core_keys = (
        "ssiv.beta_ssiv",
        "rotemberg.alpha_sum",
        "rotemberg.decomposition_error",
        "rotemberg.alpha_weights",
        "rotemberg.beta_k",
        "bhj.beta_bhj",
        "bhj.se_bhj",
        "bhj.n_eff_shock",
        "akm.se_akm",
        "akm_observed.se_akm",
        "akm.se_akm0_effective",
    )
    core_max_abs = max(checks[k]["abs_diff"] for k in core_keys if k in checks)

    return {
        "all_pass": len(failed) == 0,
        "num_checks": len(checks),
        "num_failed": len(failed),
        "core_max_abs_diff": float(core_max_abs),
        "overall_max_abs_diff": float(worst_diff),
        "worst_metric": worst_name,
        "failed_checks": failed,
        "core_checks": {k: checks[k] for k in core_keys if k in checks},
        "rust_internal_parity_checks": rust_par.get("parity_checks", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust `bartik` CLI vs Python NumPy/SciPy oracle.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--python-json", type=Path, default=Path(__file__).resolve().parent / "python_results.json")
    parser.add_argument("--skip-python-run", action="store_true", help="Reuse existing --python-json instead of re-running bench_python.py.")
    args = parser.parse_args()

    rust_bin = _resolve_rust_binary()
    bench_py_script = Path(__file__).resolve().parent / "bench_python.py"

    if not args.skip_python_run:
        subprocess.run(
            [
                sys.executable,
                str(bench_py_script),
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(args.python_json),
                "--runs",
                str(args.runs),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    py_payload = json.loads(args.python_json.read_text(encoding="utf-8"))
    stata_json_path = Path(__file__).resolve().parent / "stata_results.json"
    stata_payload = (
        json.loads(stata_json_path.read_text(encoding="utf-8"))
        if stata_json_path.exists()
        else None
    )
    r_json_path = Path(__file__).resolve().parent / "r_results.json"
    r_payload = (
        json.loads(r_json_path.read_text(encoding="utf-8"))
        if r_json_path.exists()
        else None
    )

    report: dict[str, Any] = {
        "tolerance": args.tol,
        "rust_binary": str(rust_bin),
        "python_executable": sys.executable,
        "python_blas_threads_env": py_payload.get("blas_threads_env", {}),
        "python_peak_rss_mb": py_payload["peak_rss_mb"],
        "datasets": {},
    }

    overall_pass = True
    rust_peak_rss_mb = 0.0

    for name in ("parity", "scale"):
        csv_path = args.data_dir / f"{name}.csv"
        rust_par, rss1 = _run_rust_json(rust_bin, ["parity", "--input", str(csv_path), "--json"])
        rust_bench, rss2 = _run_rust_json(
            rust_bin,
            ["bench", "--input", str(csv_path), "--runs", str(args.runs), "--json"],
        )
        rust_bench_1t, rss3 = _run_rust_json(
            rust_bin,
            ["bench", "--input", str(csv_path), "--runs", str(args.runs), "--threads", "1", "--json"],
        )
        rust_peak_rss_mb = max(rust_peak_rss_mb, rss1, rss2, rss3)

        py_ds = py_payload["datasets"][name]
        parity = _compare_dataset(rust_par, py_ds, args.tol)
        if not parity["all_pass"]:
            overall_pass = False

        rust_med = float(rust_bench["median_ms"])
        rust_1t_med = float(rust_bench_1t["median_ms"])
        py_med = float(py_ds["timing"]["median_ms"])
        rust_e2e = float(rust_bench["end_to_end_cold_ms"])
        py_e2e = float(py_ds["timing"]["end_to_end_cold_ms"])

        ds_entry: dict[str, Any] = {
            "dimensions": {
                "n_locations": int(rust_bench["n_locations"]),
                "n_shocks": int(rust_bench["n_shocks"]),
                "n_controls": int(rust_bench["n_controls"]),
            },
            "parity": parity,
            "performance": {
                "rust_threads": int(rust_bench["threads"]),
                "rust_load_ms": float(rust_bench["load_ms"]),
                "rust_cold_ms": float(rust_bench["cold_ms"]),
                "rust_median_ms": rust_med,
                "rust_single_thread_median_ms": rust_1t_med,
                "rust_end_to_end_cold_ms": rust_e2e,
                "python_load_ms": float(py_ds["timing"]["load_ms"]),
                "python_cold_ms": float(py_ds["timing"]["cold_ms"]),
                "python_median_ms": py_med,
                "python_end_to_end_cold_ms": py_e2e,
                "compute_speedup_py_over_rust": py_med / rust_med if rust_med > 0.0 else math.inf,
                "end_to_end_speedup_py_over_rust": py_e2e / rust_e2e if rust_e2e > 0.0 else math.inf,
            },
        }
        if stata_payload is not None:
            st_key = "parity_metrics" if name == "parity" else "scale_metrics"
            if st_key in stata_payload:
                st_parity = _compare_dataset(rust_par, stata_payload[st_key], args.tol)
                if not st_parity["all_pass"]:
                    overall_pass = False
                ds_entry["stata_parity"] = st_parity
        if r_payload is not None:
            r_key = "parity_metrics" if name == "parity" else "scale_metrics"
            if r_key in r_payload:
                r_parity = _compare_dataset(rust_par, r_payload[r_key], args.tol)
                if not r_parity["all_pass"]:
                    overall_pass = False
                ds_entry["r_parity"] = r_parity
        report["datasets"][name] = ds_entry

    report["rust_peak_rss_mb"] = rust_peak_rss_mb
    report["all_datasets_pass"] = overall_pass

    print(json.dumps(report, indent=2))
    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
