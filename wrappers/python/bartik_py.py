"""Zero-extra-crate Python wrapper for the pure-Rust ``bartik-rs`` engine.

Wraps the compiled ``bartik`` binary (crate ``bartik-cli``) with automatic
temporary CSV/JSON marshaling and NumPy array return types. Requires only the
Python standard library and ``numpy``.

Examples
--------
>>> import numpy as np
>>> import bartik_py as bp
>>> rng = np.random.default_rng(42)
>>> L, K = 60, 12
>>> shares = rng.dirichlet(np.ones(K), size=L)
>>> shocks = rng.normal(0.0, 1.0, size=K)
>>> controls = rng.normal(0.0, 1.0, size=(L, 2))
>>> bartik_iv = shares @ shocks
>>> x = 2.0 * bartik_iv + 0.5 * controls[:, 0] + rng.normal(0.0, 0.4, size=L)
>>> y = 1.5 * x - 0.3 * controls[:, 1] + rng.normal(0.0, 0.5, size=L)
>>> res = bp.estimate(y, x, shares, shocks, controls=controls, threads=1)
>>> abs(res.alpha_sum - 1.0) < 1e-12
True
>>> abs(res.beta_bhj - res.beta_ssiv) < 1e-12
True
>>> isinstance(res.alpha_weights, np.ndarray) and res.alpha_weights.shape == (K,)
True
>>> isinstance(res.beta_k, np.ndarray) and res.beta_k.shape == (K,)
True
>>> res.ci_bhj.shape == (2,) and res.ci_akm.shape == (2,)
True
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BartikError",
    "BartikResult",
    "demo",
    "estimate",
    "estimate_csv",
    "find_bartik_binary",
]

_VALID_DOF = ("hc0", "hc1", "cluster", "cr1")
_VALID_SHOCK_MODES = ("projected", "observed")
_BIN_NAMES = ("bartik.exe", "bartik-cli.exe", "bartik", "bartik-cli") if os.name == "nt" else ("bartik", "bartik-cli")


class BartikError(RuntimeError):
    """Raised when the ``bartik`` Rust binary cannot be found or returns an error."""


def find_bartik_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``bartik`` (``bartik-cli``) executable.

    Search order:
    1. Explicit ``binary`` argument.
    2. Environment variables ``BARTIK_BIN`` and ``BARTIK_CLI``.
    3. ``CARGO_TARGET_DIR/{release,debug}/{bartik,bartik-cli}``.
    4. Repository-relative ``../../target/{release,debug}/{bartik,bartik-cli}``.
    5. Current working directory ``target/{release,debug}/{bartik,bartik-cli}``.
    6. System ``PATH`` lookup for ``bartik`` or ``bartik-cli``.
    """
    if binary is not None:
        cand = Path(binary).expanduser()
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
        raise BartikError(f"Specified bartik binary is not an executable file: {cand}")

    for env_var in ("BARTIK_BIN", "BARTIK_CLI"):
        val = os.environ.get(env_var)
        if val:
            cand = Path(val).expanduser()
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand.resolve()

    repo_root = Path(__file__).resolve().parents[2]
    search_roots: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        search_roots.append(Path(cargo_target).expanduser())
    search_roots.append(repo_root / "target")
    cwd_target = Path.cwd() / "target"
    if cwd_target not in search_roots:
        search_roots.append(cwd_target)

    for target_root in search_roots:
        for profile in ("release", "debug"):
            for name in _BIN_NAMES:
                cand = target_root / profile / name
                if cand.is_file() and os.access(cand, os.X_OK):
                    return cand.resolve()

    for name in _BIN_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise BartikError(
        "Could not locate the compiled 'bartik' binary (crate bartik-cli). "
        "Run 'cargo build --release' in the bartik-rs repository, pass binary='/path/to/bartik', "
        "or set the BARTIK_BIN environment variable."
    )


def _ci_to_numpy(ci_obj: dict[str, Any] | None) -> tuple[np.ndarray, str]:
    """Convert a CLI ``ConfidenceSet`` JSON object into a NumPy float64 array and type tag."""
    if not ci_obj:
        return np.array([np.nan, np.nan], dtype=np.float64), "missing"
    ci_type = str(ci_obj.get("type", "unknown"))
    if ci_type == "bounded":
        return np.array([float(ci_obj["lower"]), float(ci_obj["upper"])], dtype=np.float64), ci_type
    if ci_type == "half_line_lower":
        return np.array([float(ci_obj["lower"]), np.inf], dtype=np.float64), ci_type
    if ci_type == "half_line_upper":
        return np.array([-np.inf, float(ci_obj["upper"])], dtype=np.float64), ci_type
    if ci_type == "whole_line":
        return np.array([-np.inf, np.inf], dtype=np.float64), ci_type
    if ci_type == "two_rays":
        return (
            np.array(
                [[-np.inf, float(ci_obj["left_upper"])], [float(ci_obj["right_lower"]), np.inf]],
                dtype=np.float64,
            ),
            ci_type,
        )
    return np.array([np.nan, np.nan], dtype=np.float64), ci_type


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _num(val: Any, default: float = np.nan) -> float:
    return default if val is None else float(val)


def _float_array_with_nan(values: Sequence[Any]) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)


@dataclass
class BartikResult:
    """Structured estimation output from the pure-Rust ``bartik-rs`` engine.

    Vector and interval outputs are materialized as ``numpy.ndarray`` objects.
    Full raw JSON sections are preserved in ``ssiv``, ``rotemberg``, ``bhj``,
    ``akm``, ``akm_observed``, ``overid``, and ``raw``.
    """

    # Dimensions & timing
    n_locations: int
    n_shocks: int
    control_rank: int
    threads: int
    load_ms: float
    elapsed_ms: float

    # Baseline SSIV (location-level 2SLS / OLS / RF)
    beta_ssiv: float
    beta_ols: float
    beta_rf: float
    first_stage_pi: float
    se_homoskedastic: float
    se_ehw: float
    se_regional_cluster: float | None
    first_stage_f_hom: float
    first_stage_f_ehw: float
    first_stage_f_cluster: float | None

    # GPSS (2020) Rotemberg weights & overidentification
    alpha_sum: float
    decomposition_error: float
    positive_weight_sum: float
    negative_weight_sum: float
    negative_weight_count: int
    l1_weight_norm: float
    hhi_alpha: float
    effective_rotemberg_industries: float
    bartik_ar_ci: np.ndarray
    bartik_ar_ci_type: str
    top_industry_indices: np.ndarray
    top_industry_names: list[str]
    top_alpha_k: np.ndarray
    top_beta_k: np.ndarray
    top_shock_g_k: np.ndarray
    top_first_stage_f_ehw: np.ndarray
    alpha_weights: np.ndarray | None
    beta_k: np.ndarray | None
    loo_excluded_index: np.ndarray | None
    loo_alpha_k: np.ndarray | None
    loo_beta: np.ndarray | None
    loo_delta_beta: np.ndarray | None

    # BHJ (2022) exposure-robust shock-level SSIV
    beta_bhj: float
    se_bhj: float
    bhj_t_stat: float
    bhj_p_value: float
    ci_bhj: np.ndarray
    ci_bhj_type: str
    first_stage_f_kp: float
    n_eff_shock: float
    n_eff_cluster: float
    parity_diff_vs_ssiv: float

    # AKM / AKM0 (2019) shift-share inference
    se_akm: float
    akm_t_stat: float
    akm_p_value: float
    ci_akm: np.ndarray
    ci_akm_type: str
    se_akm0_effective: float
    akm0_t_stat: float
    akm0_p_value: float
    ci_akm0: np.ndarray
    ci_akm0_type: str
    first_stage_f_akm: float
    akm_quadratic_coeffs: np.ndarray

    # Full structured sections
    ssiv: dict[str, Any]
    rotemberg: dict[str, Any]
    bhj: dict[str, Any]
    akm: dict[str, Any]
    akm_observed: dict[str, Any] | None
    overid: dict[str, Any] | None
    raw: dict[str, Any]

    def summary(self) -> str:
        """Return a concise econometric summary table."""
        lines = [
            (
                f"bartik-rs Shift-Share IV (L={self.n_locations}, K={self.n_shocks}, "
                f"control_rank={self.control_rank}, {self.elapsed_ms:.2f} ms, {self.threads} threads)"
            ),
            f"  beta_SSIV   = {self.beta_ssiv:+.8f}  (OLS = {self.beta_ols:+.8f}, RF = {self.beta_rf:+.8f})",
            f"  SE (Hom)    = {self.se_homoskedastic:.8f}  | F_hom = {self.first_stage_f_hom:.2f}",
            f"  SE (EHW)    = {self.se_ehw:.8f}  | F_ehw = {self.first_stage_f_ehw:.2f}",
        ]
        if self.se_regional_cluster is not None:
            f_cl = f"{self.first_stage_f_cluster:.2f}" if self.first_stage_f_cluster is not None else "NA"
            lines.append(f"  SE (RegCl)  = {self.se_regional_cluster:.8f}  | F_cl  = {f_cl}")
        lines.extend(
            [
                (
                    f"  BHJ (2022)  = {self.beta_bhj:+.8f}  | SE_BHJ = {self.se_bhj:.8f}  "
                    f"| F_KP = {self.first_stage_f_kp:.2f} | N_eff = {self.n_eff_shock:.2f}"
                ),
                (
                    f"  AKM (2019)  = SE_AKM = {self.se_akm:.8f} | SE_AKM0(eff) = {self.se_akm0_effective:.8f} "
                    f"| F_AKM = {self.first_stage_f_akm:.2f}"
                ),
                (
                    f"  Rotemberg   = sum(alpha) = {self.alpha_sum:.12f} | decomp_err = {self.decomposition_error:.2e} "
                    f"| K_eff(alpha) = {self.effective_rotemberg_industries:.2f}"
                ),
            ]
        )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _parse_result(
    payload: dict[str, Any],
    industry_names: list[str] | None = None,
) -> BartikResult:
    ssiv = dict(payload["ssiv"])
    rot = dict(payload["rotemberg"])
    bhj = dict(payload["bhj"])
    akm = dict(payload["akm"])
    akm_obs = dict(payload["akm_observed"]) if payload.get("akm_observed") is not None else None
    overid = dict(rot["overid"]) if rot.get("overid") is not None else None

    top_rows = list(rot.get("top_industries", []))
    top_indices = np.array([int(r["index"]) for r in top_rows], dtype=np.int64)
    if industry_names is not None:
        top_names = [
            industry_names[idx] if 0 <= idx < len(industry_names) else str(r.get("name") or f"ind_{idx}")
            for idx, r in zip(top_indices.tolist(), top_rows)
        ]
        # Mirror custom industry names back into rotemberg["top_industries"].
        remapped_top = []
        for row, name in zip(top_rows, top_names):
            copy = dict(row)
            copy["name"] = name
            remapped_top.append(copy)
        rot["top_industries"] = remapped_top
    else:
        top_names = [str(r.get("name") or f"ind_{int(r['index'])}") for r in top_rows]

    top_alpha = _float_array_with_nan([r.get("alpha_k") for r in top_rows])
    top_beta = _float_array_with_nan([r.get("beta_k") for r in top_rows])
    top_shock = _float_array_with_nan([r.get("shock_g_k") for r in top_rows])
    top_f_ehw = _float_array_with_nan([r.get("first_stage_f_ehw") for r in top_rows])

    alpha_weights: np.ndarray | None = None
    beta_k: np.ndarray | None = None
    if "alpha_weights" in rot and rot["alpha_weights"] is not None:
        alpha_weights = _float_array_with_nan(rot["alpha_weights"])
        rot["alpha_weights"] = alpha_weights
    if "beta_k" in rot and rot["beta_k"] is not None:
        beta_k = _float_array_with_nan(rot["beta_k"])
        rot["beta_k"] = beta_k

    loo_rows = payload.get("leave_one_out_top_k")
    if loo_rows is not None:
        loo_excluded_index = np.array([int(r["excluded_index"]) for r in loo_rows], dtype=np.int64)
        loo_alpha_k = _float_array_with_nan([r.get("alpha_k") for r in loo_rows])
        loo_beta = _float_array_with_nan([r.get("beta_loo") for r in loo_rows])
        loo_delta_beta = _float_array_with_nan([r.get("delta_beta") for r in loo_rows])
    else:
        loo_excluded_index = None
        loo_alpha_k = None
        loo_beta = None
        loo_delta_beta = None

    ar_ci, ar_ci_type = _ci_to_numpy(rot.get("bartik_ar_ci"))
    ci_bhj, ci_bhj_type = _ci_to_numpy(bhj.get("ci"))
    ci_akm, ci_akm_type = _ci_to_numpy(akm.get("ci_akm"))
    ci_akm0, ci_akm0_type = _ci_to_numpy(akm.get("ci_akm0"))
    quad_coeffs = _float_array_with_nan(akm.get("quadratic_coeffs", [None, None, None]))
    se_akm0_default = (
        np.inf
        if ci_akm0_type in ("two_rays", "whole_line", "half_line_lower", "half_line_upper")
        else np.nan
    )

    return BartikResult(
        n_locations=int(payload["n_locations"]),
        n_shocks=int(payload["n_shocks"]),
        control_rank=int(payload["control_rank"]),
        threads=int(payload.get("threads", 1)),
        load_ms=_num(payload.get("load_ms"), 0.0),
        elapsed_ms=_num(payload.get("elapsed_ms"), 0.0),
        beta_ssiv=_num(ssiv.get("beta_ssiv")),
        beta_ols=_num(ssiv.get("beta_ols")),
        beta_rf=_num(ssiv.get("beta_rf")),
        first_stage_pi=_num(ssiv.get("first_stage_pi")),
        se_homoskedastic=_num(ssiv.get("se_homoskedastic")),
        se_ehw=_num(ssiv.get("se_ehw")),
        se_regional_cluster=_opt_float(ssiv.get("se_regional_cluster")),
        first_stage_f_hom=_num(ssiv.get("first_stage_f_hom")),
        first_stage_f_ehw=_num(ssiv.get("first_stage_f_ehw")),
        first_stage_f_cluster=_opt_float(ssiv.get("first_stage_f_cluster")),
        alpha_sum=_num(rot.get("alpha_sum")),
        decomposition_error=_num(rot.get("decomposition_error")),
        positive_weight_sum=_num(rot.get("positive_weight_sum")),
        negative_weight_sum=_num(rot.get("negative_weight_sum")),
        negative_weight_count=int(rot.get("negative_weight_count", 0)),
        l1_weight_norm=_num(rot.get("l1_weight_norm")),
        hhi_alpha=_num(rot.get("hhi_alpha")),
        effective_rotemberg_industries=_num(rot.get("effective_rotemberg_industries")),
        bartik_ar_ci=ar_ci,
        bartik_ar_ci_type=ar_ci_type,
        top_industry_indices=top_indices,
        top_industry_names=top_names,
        top_alpha_k=top_alpha,
        top_beta_k=top_beta,
        top_shock_g_k=top_shock,
        top_first_stage_f_ehw=top_f_ehw,
        alpha_weights=alpha_weights,
        beta_k=beta_k,
        loo_excluded_index=loo_excluded_index,
        loo_alpha_k=loo_alpha_k,
        loo_beta=loo_beta,
        loo_delta_beta=loo_delta_beta,
        beta_bhj=_num(bhj.get("beta_bhj")),
        se_bhj=_num(bhj.get("se_bhj")),
        bhj_t_stat=_num(bhj.get("t_stat")),
        bhj_p_value=_num(bhj.get("p_value")),
        ci_bhj=ci_bhj,
        ci_bhj_type=ci_bhj_type,
        first_stage_f_kp=_num(bhj.get("first_stage_f_kp")),
        n_eff_shock=_num(bhj.get("n_eff_shock")),
        n_eff_cluster=_num(bhj.get("n_eff_cluster")),
        parity_diff_vs_ssiv=_num(bhj.get("parity_diff_vs_ssiv")),
        se_akm=_num(akm.get("se_akm")),
        akm_t_stat=_num(akm.get("t_stat_akm")),
        akm_p_value=_num(akm.get("p_value_akm")),
        ci_akm=ci_akm,
        ci_akm_type=ci_akm_type,
        se_akm0_effective=_num(akm.get("se_akm0_effective"), se_akm0_default),
        akm0_t_stat=_num(akm.get("akm0_t_stat")),
        akm0_p_value=_num(akm.get("akm0_p_value")),
        ci_akm0=ci_akm0,
        ci_akm0_type=ci_akm0_type,
        first_stage_f_akm=_num(akm.get("first_stage_f_akm")),
        akm_quadratic_coeffs=quad_coeffs,
        ssiv=ssiv,
        rotemberg=rot,
        bhj=bhj,
        akm=akm,
        akm_observed=akm_obs,
        overid=overid,
        raw=payload,
    )


def _validate_options(
    alpha: float,
    beta0: float,
    dof: str,
    shock_mode: str,
    threads: int | None,
) -> None:
    if not (np.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if not np.isfinite(beta0):
        raise ValueError(f"beta0 must be finite, got {beta0!r}")
    if dof not in _VALID_DOF:
        raise ValueError(f"dof must be one of {_VALID_DOF}, got {dof!r}")
    if shock_mode not in _VALID_SHOCK_MODES:
        raise ValueError(f"shock_mode must be one of {_VALID_SHOCK_MODES}, got {shock_mode!r}")
    if threads is not None and (not isinstance(threads, int) or isinstance(threads, bool) or threads < 1):
        raise ValueError(f"threads must be a positive integer or None, got {threads!r}")


def _write_wide_csv(
    csv_path: Path,
    y: np.ndarray,
    x: np.ndarray,
    shares: np.ndarray,
    shocks: np.ndarray,
    controls: np.ndarray | None,
    weights: np.ndarray | None,
    region_clusters: np.ndarray | None,
    shock_clusters: np.ndarray | None,
) -> None:
    """Serialize in-memory NumPy arrays to the lossless wide CSV schema read by ``bartik``."""
    n_loc, n_shocks = shares.shape
    n_ctrl = 0 if controls is None else controls.shape[1]

    headers = ["row_type", "y", "x"]
    if weights is not None:
        headers.append("weight")
    if region_clusters is not None:
        headers.append("region_cluster")
    headers.extend(f"w_{j}" for j in range(n_ctrl))
    headers.extend(f"s_{k}" for k in range(n_shocks))

    prefix_zeros = ["0"] * (2 + int(weights is not None) + int(region_clusters is not None) + n_ctrl)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerow(["shock", *prefix_zeros, *(f"{val:.17e}" for val in shocks)])
        if shock_clusters is not None:
            writer.writerow(["shock_cluster", *prefix_zeros, *(str(val) for val in shock_clusters)])

        for idx in range(n_loc):
            row: list[str] = ["obs", f"{y[idx]:.17e}", f"{x[idx]:.17e}"]
            if weights is not None:
                row.append(f"{weights[idx]:.17e}")
            if region_clusters is not None:
                row.append(str(region_clusters[idx]))
            if controls is not None and n_ctrl > 0:
                row.extend(f"{val:.17e}" for val in controls[idx])
            row.extend(f"{val:.17e}" for val in shares[idx])
            writer.writerow(row)


def _invoke_cli(
    bin_path: Path,
    subcommand: str,
    csv_path: Path | None,
    out_json: Path,
    *,
    alpha: float,
    beta0: float,
    dof: str,
    shock_mode: str,
    auto_share_sum: bool,
    reduced_form: bool,
    skip_overid: bool,
    threads: int | None,
    extra_args: Sequence[str] = (),
) -> dict[str, Any]:
    cmd: list[str] = [str(bin_path), subcommand, "--output", str(out_json)]
    if csv_path is not None:
        cmd.extend(["--input", str(csv_path)])
    cmd.extend(["--alpha", f"{alpha:.17g}", "--beta0", f"{beta0:.17g}"])
    if subcommand != "parity":
        cmd.extend(["--dof", dof, "--shock-mode", shock_mode])
    if auto_share_sum:
        cmd.append("--auto-share-sum")
    if reduced_form and subcommand != "parity":
        cmd.append("--reduced-form")
    if skip_overid:
        cmd.append("--skip-overid")
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    cmd.extend(extra_args)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit status {proc.returncode}"
        raise BartikError(f"bartik {subcommand} failed: {detail}")

    try:
        with out_json.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise BartikError(f"Failed to read JSON output from bartik {subcommand}: {exc}") from exc


def _run_on_csv(
    csv_path: Path,
    *,
    alpha: float,
    beta0: float,
    dof: str,
    shock_mode: str,
    auto_share_sum: bool,
    reduced_form: bool,
    skip_overid: bool,
    threads: int | None,
    include_vectors: bool,
    industry_names: list[str] | None,
    bin_path: Path,
) -> BartikResult:
    use_parity_directly = (
        include_vectors
        and not reduced_form
        and dof == "hc0"
        and shock_mode == "projected"
    )
    with tempfile.TemporaryDirectory(prefix="bartik_py_out_") as tmp_dir:
        out_json = Path(tmp_dir) / "result.json"
        if use_parity_directly:
            payload = _invoke_cli(
                bin_path,
                "parity",
                csv_path,
                out_json,
                alpha=alpha,
                beta0=beta0,
                dof=dof,
                shock_mode=shock_mode,
                auto_share_sum=auto_share_sum,
                reduced_form=False,
                skip_overid=skip_overid,
                threads=threads,
            )
        else:
            payload = _invoke_cli(
                bin_path,
                "estimate",
                csv_path,
                out_json,
                alpha=alpha,
                beta0=beta0,
                dof=dof,
                shock_mode=shock_mode,
                auto_share_sum=auto_share_sum,
                reduced_form=reduced_form,
                skip_overid=skip_overid,
                threads=threads,
            )
            if include_vectors and not reduced_form:
                vec_json = Path(tmp_dir) / "vectors.json"
                vec_payload = _invoke_cli(
                    bin_path,
                    "parity",
                    csv_path,
                    vec_json,
                    alpha=alpha,
                    beta0=beta0,
                    dof="hc0",
                    shock_mode="projected",
                    auto_share_sum=auto_share_sum,
                    reduced_form=False,
                    skip_overid=True,
                    threads=threads,
                )
                payload["rotemberg"]["alpha_weights"] = vec_payload["rotemberg"]["alpha_weights"]
                payload["rotemberg"]["beta_k"] = vec_payload["rotemberg"]["beta_k"]
                payload["leave_one_out_top_k"] = vec_payload.get("leave_one_out_top_k")

    return _parse_result(payload, industry_names=industry_names)


def estimate(
    y: Any,
    x: Any | None,
    shares: Any,
    shocks: Any,
    *,
    controls: Any | None = None,
    weights: Any | None = None,
    region_clusters: Any | None = None,
    shock_clusters: Any | None = None,
    industry_names: Sequence[str] | None = None,
    alpha: float = 0.05,
    beta0: float = 0.0,
    dof: str = "hc0",
    shock_mode: str = "projected",
    auto_share_sum: bool = False,
    reduced_form: bool = False,
    skip_overid: bool = False,
    threads: int | None = None,
    include_vectors: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> BartikResult:
    """Run full SSIV, GPSS Rotemberg, BHJ, and AKM/AKM0 estimation via ``bartik``.

    Parameters
    ----------
    y : array-like of shape (L,)
        Location-level outcome vector.
    x : array-like of shape (L,) or None
        Endogenous regressor vector. May be ``None`` when ``reduced_form=True``
        (defaults to ``shares @ shocks``).
    shares : array-like of shape (L, K)
        Location-by-industry exposure share matrix ``S``. If a DataFrame-like
        object with ``.columns`` is passed and ``industry_names`` is omitted,
        its column names are preserved.
    shocks : array-like of shape (K,)
        National / sectoral shock vector ``g``.
    controls : array-like of shape (L, p) or (L,), optional
        Location-level control variables ``W`` (an intercept is added automatically).
    weights : array-like of shape (L,), optional
        Strictly positive observation weights ``w_l``.
    region_clusters : array-like of shape (L,), optional
        Regional cluster identifiers (integers or strings).
    shock_clusters : array-like of shape (K,), optional
        Shock-level cluster identifiers (integers or strings).
    industry_names : sequence of str of length K, optional
        Human-readable labels for the ``K`` industries.
    alpha : float, default=0.05
        Significance level in ``(0, 1)`` for confidence sets.
    beta0 : float, default=0.0
        Null hypothesis value for hypothesis tests and AKM0 null test.
    dof : {"hc0", "hc1", "cluster", "cr1"}, default="hc0"
        Small-sample degrees-of-freedom correction.
    shock_mode : {"projected", "observed"}, default="projected"
        Effective sector shock construction for AKM/AKM0.
    auto_share_sum : bool, default=False
        Auto-augment ``W`` with the share sum ``S_l`` in BHJ if incomplete shares
        are detected.
    reduced_form : bool, default=False
        Run reduced-form OLS of ``Y`` on ``B = S g`` instead of 2SLS.
    skip_overid : bool, default=False
        Skip full-share overidentification estimators (LIML/Fuller/GMM/Hansen J).
    threads : int, optional
        Maximum worker threads for the Rust engine (defaults to all CPUs).
    include_vectors : bool, default=True
        Populate full length-``K`` NumPy arrays ``alpha_weights`` and ``beta_k``
        plus top-``k`` leave-one-out arrays (when ``reduced_form=False``).
    binary : str or Path, optional
        Explicit path to the compiled ``bartik`` executable.

    Returns
    -------
    BartikResult
        Structured result object with scalar estimates, NumPy array vectors and
        confidence sets, and complete diagnostic dictionaries.
    """
    _validate_options(alpha, beta0, dof, shock_mode, threads)
    bin_path = find_bartik_binary(binary)

    inferred_names: list[str] | None = None
    if industry_names is not None:
        inferred_names = [str(name) for name in industry_names]
    elif hasattr(shares, "columns"):
        inferred_names = [str(col) for col in shares.columns]

    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(shares, dtype=np.float64)
    g_arr = np.asarray(shocks, dtype=np.float64)

    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError(f"y must be a non-empty 1D array, got shape {y_arr.shape}")
    if s_arr.ndim != 2 or s_arr.shape[0] != y_arr.shape[0] or s_arr.shape[1] == 0:
        raise ValueError(
            f"shares must be a 2D array with {y_arr.shape[0]} rows and >=1 columns, got shape {s_arr.shape}"
        )
    n_loc, n_shocks = s_arr.shape
    if g_arr.ndim != 1 or g_arr.shape[0] != n_shocks:
        raise ValueError(f"shocks must be a 1D array of length {n_shocks}, got shape {g_arr.shape}")

    if x is None:
        if not reduced_form:
            raise ValueError("x may only be None when reduced_form=True")
        x_arr = s_arr @ g_arr
    else:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 1 or x_arr.shape[0] != n_loc:
            raise ValueError(f"x must be a 1D array of length {n_loc}, got shape {x_arr.shape}")

    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(x_arr)) and np.all(np.isfinite(s_arr)) and np.all(np.isfinite(g_arr))):
        raise ValueError("y, x, shares, and shocks must contain only finite values")

    ctrl_arr: np.ndarray | None = None
    if controls is not None:
        ctrl_raw = np.asarray(controls, dtype=np.float64)
        if ctrl_raw.ndim == 1:
            ctrl_raw = ctrl_raw.reshape(-1, 1)
        if ctrl_raw.ndim != 2 or ctrl_raw.shape[0] != n_loc:
            raise ValueError(f"controls must have shape ({n_loc}, p), got {ctrl_raw.shape}")
        if not np.all(np.isfinite(ctrl_raw)):
            raise ValueError("controls must contain only finite values")
        if ctrl_raw.shape[1] > 0:
            ctrl_arr = ctrl_raw

    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] != n_loc:
            raise ValueError(f"weights must be a 1D array of length {n_loc}, got shape {w_arr.shape}")
        if not (np.all(np.isfinite(w_arr)) and np.all(w_arr > 0.0)):
            raise ValueError("weights must be finite and strictly positive")

    rc_arr: np.ndarray | None = None
    if region_clusters is not None:
        rc_arr = np.asarray(region_clusters)
        if rc_arr.ndim != 1 or rc_arr.shape[0] != n_loc:
            raise ValueError(f"region_clusters must have length {n_loc}, got shape {rc_arr.shape}")

    sc_arr: np.ndarray | None = None
    if shock_clusters is not None:
        sc_arr = np.asarray(shock_clusters)
        if sc_arr.ndim != 1 or sc_arr.shape[0] != n_shocks:
            raise ValueError(f"shock_clusters must have length {n_shocks}, got shape {sc_arr.shape}")

    if inferred_names is not None and len(inferred_names) != n_shocks:
        raise ValueError(f"industry_names must have length {n_shocks}, got {len(inferred_names)}")

    with tempfile.TemporaryDirectory(prefix="bartik_py_") as tmp_dir:
        csv_path = Path(tmp_dir) / "input.csv"
        _write_wide_csv(csv_path, y_arr, x_arr, s_arr, g_arr, ctrl_arr, w_arr, rc_arr, sc_arr)
        return _run_on_csv(
            csv_path,
            alpha=alpha,
            beta0=beta0,
            dof=dof,
            shock_mode=shock_mode,
            auto_share_sum=auto_share_sum,
            reduced_form=reduced_form,
            skip_overid=skip_overid,
            threads=threads,
            include_vectors=include_vectors,
            industry_names=inferred_names,
            bin_path=bin_path,
        )


def estimate_csv(
    csv_path: str | os.PathLike[str],
    *,
    alpha: float = 0.05,
    beta0: float = 0.0,
    dof: str = "hc0",
    shock_mode: str = "projected",
    auto_share_sum: bool = False,
    reduced_form: bool = False,
    skip_overid: bool = False,
    threads: int | None = None,
    include_vectors: bool = True,
    binary: str | os.PathLike[str] | None = None,
) -> BartikResult:
    """Run ``bartik`` directly on an existing long or wide shift-share CSV file."""
    _validate_options(alpha, beta0, dof, shock_mode, threads)
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Shift-share CSV not found: {path}")
    bin_path = find_bartik_binary(binary)
    return _run_on_csv(
        path,
        alpha=alpha,
        beta0=beta0,
        dof=dof,
        shock_mode=shock_mode,
        auto_share_sum=auto_share_sum,
        reduced_form=reduced_form,
        skip_overid=skip_overid,
        threads=threads,
        include_vectors=include_vectors,
        industry_names=None,
        bin_path=bin_path,
    )


def demo(
    *,
    locations: int = 200,
    shocks: int = 50,
    controls: int = 4,
    seed: int = 20260101,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> BartikResult:
    """Run the built-in Rust synthetic shift-share DGP and return a :class:`BartikResult`."""
    bin_path = find_bartik_binary(binary)
    with tempfile.TemporaryDirectory(prefix="bartik_py_demo_") as tmp_dir:
        out_json = Path(tmp_dir) / "demo.json"
        payload = _invoke_cli(
            bin_path,
            "parity",
            None,
            out_json,
            alpha=0.05,
            beta0=0.0,
            dof="hc0",
            shock_mode="projected",
            auto_share_sum=False,
            reduced_form=False,
            skip_overid=False,
            threads=threads,
            extra_args=(
                "--locations",
                str(locations),
                "--shocks",
                str(shocks),
                "--controls",
                str(controls),
                "--seed",
                str(seed),
            ),
        )
    return _parse_result(payload)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    n_loc, n_shocks = 120, 25
    s_mat = rng.dirichlet(np.ones(n_shocks), size=n_loc)
    g_vec = rng.normal(0.0, 1.0, size=n_shocks)
    w_ctrl = rng.normal(0.0, 1.0, size=(n_loc, 3))
    obs_weights = rng.uniform(0.5, 2.5, size=n_loc)
    reg_cl = np.arange(n_loc) % 12
    shk_cl = np.arange(n_shocks) % 5

    b_iv = s_mat @ g_vec
    x_vec = 2.5 * b_iv + 0.4 * w_ctrl[:, 0] + rng.normal(0.0, 0.5, size=n_loc)
    y_vec = 1.75 * x_vec - 0.25 * w_ctrl[:, 1] + rng.normal(0.0, 0.6, size=n_loc)

    result = estimate(
        y_vec,
        x_vec,
        s_mat,
        g_vec,
        controls=w_ctrl,
        weights=obs_weights,
        region_clusters=reg_cl,
        shock_clusters=shk_cl,
        industry_names=[f"naics_{k:02d}" for k in range(n_shocks)],
    )
    print(result.summary())
    print(f"Top industry: {result.top_industry_names[0]} (alpha_k={result.top_alpha_k[0]:.4f})")
    print(f"alpha_weights shape: {result.alpha_weights.shape}, sum={result.alpha_weights.sum():.12f}")
