#!/usr/bin/env python3
"""Deterministic dataset generator for bartik-rs parity and scale benchmarks.

Generates two self-contained wide shift-share CSV files matching the `bartik` CLI schema
(`row_type,y,x,weight,region_cluster,w_0,...,w_{p-1},s_0,...,s_{K-1}` with `shock` and
`shock_cluster` header rows, formatted to full IEEE-754 round-trip precision `%.17e`):

1. `benchmarks/data/parity.csv`
   Moderate panel (L=200 regions, K=50 industries, p=4 controls, C=10 shock clusters,
   G=20 region clusters) with complete shares (sum_k s_{lk} = 1.0) so `r_S = K - 1`
   and BHJ Proposition 1 holds without extra augmentation.

2. `benchmarks/data/scale.csv`
   US County Business Patterns (CBP) / Autor-Dorn-Hanson (2013) empirical scale panel
   (L=722 commuting zones, K=397 industries, p=8 controls, C=40 shock clusters,
   G=48 region clusters) with incomplete shares (`S_l` in ~[0.12, 0.65]) and `w_7 = S_l`
   included directly among the 8 controls per BHJ (2022) Proposition 2.

Note: `bls_qcew_shares.csv` was not present in `$REAL_DATA_DIR`, so both datasets are
generated deterministically with fixed seed = 42 mimicking CBP/QCEW share structure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def _simulate_shift_share(
    *,
    seed: int,
    n_locations: int,
    n_shocks: int,
    n_controls: int,
    n_shock_clusters: int,
    n_region_clusters: int,
    true_beta: float,
    first_stage_pi: float,
    shock_mean: float,
    shock_sd: float,
    cluster_shock_sd: float,
    sector_error_sd: float,
    region_error_sd: float,
    incomplete_shares: bool,
    include_share_sum_control: bool,
    weighted: bool,
    dirichlet_alpha_scale: float,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Heterogeneous industry concentration (lognormal-like + power decay) so K_eff < K
    # and Rotemberg weights exhibit realistic dispersion and some negative weights.
    k_idx = np.arange(n_shocks, dtype=np.float64)
    base_alpha = dirichlet_alpha_scale * (0.12 + 3.2 / np.power(k_idx + 1.5, 0.75))
    # Inject a few larger manufacturing-like sectors to mimic CBP/QCEW concentration.
    dominant = np.linspace(0, n_shocks - 1, min(8, n_shocks), dtype=int)
    base_alpha[dominant] *= 3.0

    # Exposure share matrix S (L x K).
    raw_gamma = rng.gamma(shape=base_alpha[None, :], scale=1.0, size=(n_locations, n_shocks))
    shares = raw_gamma / raw_gamma.sum(axis=1, keepdims=True)
    if incomplete_shares:
        # Manufacturing / traded-sector share of total employment S_l in [0.12, 0.65].
        total_share = 0.12 + 0.53 * rng.beta(2.2, 2.8, size=n_locations)
        shares = shares * total_share[:, None]

    # Contiguous balanced cluster assignments (0..C-1 and 0..G-1).
    shock_clusters = (np.arange(n_shocks) * n_shock_clusters) // n_shocks
    region_clusters = (np.arange(n_locations) * n_region_clusters) // n_locations

    # Sector shocks g_k and unobserved sector errors eta_k (shared cluster component drives AKM > EHW).
    cluster_g = rng.normal(0.0, cluster_shock_sd, size=n_shock_clusters)
    cluster_eta = rng.normal(0.0, 0.6 * sector_error_sd, size=n_shock_clusters)
    shocks = shock_mean + cluster_g[shock_clusters] + rng.normal(0.0, shock_sd, size=n_shocks)
    eta = cluster_eta[shock_clusters] + rng.normal(0.0, sector_error_sd, size=n_shocks)

    # Location baseline controls W (L x p).
    # For incomplete-share designs with include_share_sum_control=True, place S_l in the last column
    # so BHJ Proposition 2 / Proposition 1 hold automatically even with default CLI flags.
    if include_share_sum_control and n_controls >= 1:
        w_other = rng.normal(0.0, 1.0, size=(n_locations, n_controls - 1))
        s_sum_col = shares.sum(axis=1, keepdims=True)
        controls = np.hstack([w_other, s_sum_col])
    else:
        controls = rng.normal(0.0, 1.0, size=(n_locations, n_controls))

    # Positive baseline employment / population weights (moderate dispersion, realistic CZ range).
    if weighted:
        weights = np.exp(rng.normal(0.0, 0.65, size=n_locations))
        weights = weights / weights.mean()
    else:
        weights = None

    # Bartik instrument B = S g and sector error S eta.
    bartik = shares @ shocks
    sector_err = shares @ eta

    # Structural control slopes (last column gets moderate effect if it's share sum).
    j_idx = np.arange(1, n_controls + 1, dtype=np.float64)
    gamma = 0.35 / j_idx
    delta = -0.30 / j_idx
    if include_share_sum_control and n_controls >= 1:
        gamma[-1] = 0.8
        delta[-1] = -0.6

    # Correlated endogeneity between first-stage disturbance v_l and structural error nu_l.
    common_endo = rng.normal(0.0, 0.45, size=n_locations)
    v_l = rng.normal(0.0, 0.35, size=n_locations) + common_endo
    nu_l = rng.normal(0.0, region_error_sd, size=n_locations) + 0.7 * common_endo

    x = 0.5 + first_stage_pi * bartik + (controls @ gamma) + v_l
    y = 1.0 + true_beta * x + (controls @ delta) + sector_err + nu_l

    return {
        "y": y,
        "x": x,
        "shares": shares,
        "shocks": shocks,
        "controls": controls,
        "weights": weights,
        "shock_clusters": shock_clusters,
        "region_clusters": region_clusters,
    }


def _write_wide_csv(path: Path, dataset: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    y = dataset["y"]
    x = dataset["x"]
    shares = dataset["shares"]
    shocks = dataset["shocks"]
    controls = dataset["controls"]
    weights = dataset["weights"]
    shock_clusters = dataset["shock_clusters"]
    region_clusters = dataset["region_clusters"]

    n_loc, n_shocks = shares.shape
    n_ctrl = controls.shape[1]
    has_weight = weights is not None
    has_reg_cl = region_clusters is not None

    headers = ["row_type", "y", "x"]
    if has_weight:
        headers.append("weight")
    if has_reg_cl:
        headers.append("region_cluster")
    headers.extend(f"w_{j}" for j in range(n_ctrl))
    headers.extend(f"s_{k}" for k in range(n_shocks))

    prefix_zeros = ["0"] * (2 + int(has_weight) + int(has_reg_cl) + n_ctrl)

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(headers) + "\n")
        # Row 1: national shocks g_k
        shock_fields = ["shock", *prefix_zeros, *(f"{val:.17e}" for val in shocks)]
        fh.write(",".join(shock_fields) + "\n")
        # Row 2: shock cluster IDs
        sc_fields = ["shock_cluster", *prefix_zeros, *(str(int(c)) for c in shock_clusters)]
        fh.write(",".join(sc_fields) + "\n")
        # Observation rows
        for l_idx in range(n_loc):
            row = ["obs", f"{y[l_idx]:.17e}", f"{x[l_idx]:.17e}"]
            if has_weight:
                row.append(f"{weights[l_idx]:.17e}")
            if has_reg_cl:
                row.append(str(int(region_clusters[l_idx])))
            row.extend(f"{val:.17e}" for val in controls[l_idx])
            row.extend(f"{val:.17e}" for val in shares[l_idx])
            fh.write(",".join(row) + "\n")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "n_locations": n_loc,
        "n_shocks": n_shocks,
        "n_controls": n_ctrl,
        "n_shock_clusters": len(np.unique(shock_clusters)),
        "n_region_clusters": len(np.unique(region_clusters)),
        "weighted": has_weight,
        "share_sum_min": float(shares.sum(axis=1).min()),
        "share_sum_max": float(shares.sum(axis=1).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic parity and scale CSVs for bartik-rs.")
    parser.add_argument("--seed", type=int, default=42, help="Master deterministic PRNG seed (default: 42).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Output directory for generated CSV files.",
    )
    args = parser.parse_args()

    real_data_dir = os.environ.get("REAL_DATA_DIR", "")
    real_qcew_exists = bool(
        real_data_dir and (Path(real_data_dir) / "bls_qcew_shares.csv").exists()
    )

    parity_ds = _simulate_shift_share(
        seed=args.seed,
        n_locations=200,
        n_shocks=50,
        n_controls=4,
        n_shock_clusters=10,
        n_region_clusters=20,
        true_beta=1.5,
        first_stage_pi=3.0,
        shock_mean=0.35,
        shock_sd=1.4,
        cluster_shock_sd=0.75,
        sector_error_sd=1.2,
        region_error_sd=0.35,
        incomplete_shares=False,
        include_share_sum_control=False,
        weighted=True,
        dirichlet_alpha_scale=0.35,
    )

    # Derive scale seed deterministically from master seed.
    scale_ds = _simulate_shift_share(
        seed=args.seed + 1000,
        n_locations=722,
        n_shocks=397,
        n_controls=8,
        n_shock_clusters=40,
        n_region_clusters=48,
        true_beta=1.75,
        first_stage_pi=4.5,
        shock_mean=0.30,
        shock_sd=2.2,
        cluster_shock_sd=1.1,
        sector_error_sd=1.6,
        region_error_sd=0.35,
        incomplete_shares=True,
        include_share_sum_control=True,
        weighted=True,
        dirichlet_alpha_scale=0.20,
    )

    parity_meta = _write_wide_csv(args.out_dir / "parity.csv", parity_ds)
    scale_meta = _write_wide_csv(args.out_dir / "scale.csv", scale_ds)

    summary = {
        "seed": args.seed,
        "real_data_dir": real_data_dir or None,
        "bls_qcew_shares_found": real_qcew_exists,
        "data_source_note": (
            "Synthetic deterministic panels modeled after US CBP / Autor-Dorn-Hanson (2013) "
            "commuting-zone x industry dimensions (bls_qcew_shares.csv absent in $REAL_DATA_DIR)."
        ),
        "datasets": {
            "parity": parity_meta,
            "scale": scale_meta,
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
