//! Deterministic zero-dependency PRNG (`Xoshiro256PlusPlus` seeded via `SplitMix64`)
//! with Normal, Gamma, Beta, Dirichlet, and Student-t samplers plus synthetic shift-share
//! DGP generators for parity testing and scale benchmarks.

use crate::error::{BartikError, Result};
use crate::linalg::Matrix;
use crate::types::ShiftShareData;

/// Deterministic 256-bit pseudo-random number generator (`xoshiro256++`).
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    cached_normal: Option<f64>,
}

impl Rng {
    /// Seeds a new generator from a 64-bit integer using `SplitMix64`.
    pub fn from_seed(mut seed: u64) -> Self {
        let mut state = [0_u64; 4];
        for slot in &mut state {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = z ^ (z >> 31);
        }
        Self {
            state,
            cached_normal: None,
        }
    }

    /// Generates the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Generates a strictly open uniform `f64` in `(0, 1)`.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        let u = self.next_f64();
        if u <= 0.0 {
            f64::MIN_POSITIVE
        } else {
            u
        }
    }

    /// Generates a standard normal `N(0, 1)` variate via the Marsaglia polar method.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.cached_normal = Some(u2 * factor);
                return u1 * factor;
            }
        }
    }

    /// Generates a `Gamma(shape, scale)` variate using the Marsaglia-Tsang (2000) algorithm.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(BartikError::InvalidParameter {
                name: "shape",
                reason: format!("gamma shape must be positive, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(BartikError::InvalidParameter {
                name: "scale",
                reason: format!("gamma scale must be positive, got {scale}"),
            });
        }
        if shape < 1.0 {
            let u = self.next_open01();
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v3 * scale);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return Ok(d * v3 * scale);
            }
        }
    }

    /// Generates a `Beta(alpha, beta)` variate via ratio of independent Gamma variates.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum == 0.0 {
            return Ok(0.5);
        }
        Ok(g1 / sum)
    }

    /// Generates a Dirichlet simplex vector from positive concentration parameters `alphas`.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(BartikError::EmptyData("next_dirichlet alphas"));
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            sum += g;
        }
        if sum <= 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            return Ok(vec![uniform; alphas.len()]);
        }
        let inv = 1.0 / sum;
        for v in &mut draws {
            *v *= inv;
        }
        Ok(draws)
    }

    /// Generates a Student's `t(df)` variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(BartikError::InvalidParameter {
                name: "df",
                reason: format!("Student-t df must be positive, got {df}"),
            });
        }
        let z = self.next_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }
}

/// Configuration for generating a synthetic shift-share IV panel with known ground-truth parameters.
#[derive(Debug, Clone)]
pub struct SyntheticDgpConfig {
    /// Number of locations `L`.
    pub n_locations: usize,
    /// Number of industries / shocks `K`.
    pub n_shocks: usize,
    /// Number of non-intercept location controls `p`.
    pub n_controls: usize,
    /// Number of shock clusters `C` (`<= K`).
    pub n_shock_clusters: usize,
    /// Number of regional clusters `G` (`<= L`).
    pub n_region_clusters: usize,
    /// True structural parameter `beta`.
    pub true_beta: f64,
    /// True first-stage strength `pi_1`.
    pub first_stage_pi: f64,
    /// Mean of shocks `mu_g` (nonzero tests BHJ incomplete-share control!).
    pub shock_mean: f64,
    /// Standard deviation of unobserved sector-level outcome shocks `eta_k` (drives AKM vs EHW gap).
    pub sector_error_sd: f64,
    /// Standard deviation of idiosyncratic regional error `nu_l`.
    pub region_error_sd: f64,
    /// Whether exposure shares sum to `< 1` across locations (incomplete shares design).
    pub incomplete_shares: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SyntheticDgpConfig {
    fn default() -> Self {
        Self {
            n_locations: 200,
            n_shocks: 50,
            n_controls: 4,
            n_shock_clusters: 10,
            n_region_clusters: 20,
            true_beta: 1.5,
            first_stage_pi: 0.8,
            shock_mean: 0.25,
            sector_error_sd: 0.6,
            region_error_sd: 0.5,
            incomplete_shares: false,
            seed: 2026_0101,
        }
    }
}

/// Generates a deterministic synthetic shift-share dataset matching [`SyntheticDgpConfig`].
pub fn generate_synthetic_shift_share(config: &SyntheticDgpConfig) -> Result<ShiftShareData> {
    if config.n_locations == 0 {
        return Err(BartikError::EmptyData("n_locations"));
    }
    if config.n_shocks == 0 {
        return Err(BartikError::EmptyData("n_shocks"));
    }
    if config.n_shock_clusters == 0 || config.n_shock_clusters > config.n_shocks {
        return Err(BartikError::InvalidParameter {
            name: "n_shock_clusters",
            reason: format!(
                "must lie in 1..={}, got {}",
                config.n_shocks, config.n_shock_clusters
            ),
        });
    }
    if config.n_region_clusters == 0 || config.n_region_clusters > config.n_locations {
        return Err(BartikError::InvalidParameter {
            name: "n_region_clusters",
            reason: format!(
                "must lie in 1..={}, got {}",
                config.n_locations, config.n_region_clusters
            ),
        });
    }

    let n_loc = config.n_locations;
    let n_shocks = config.n_shocks;
    let n_ctrl = config.n_controls;

    let mut rng = Rng::from_seed(config.seed);

    // Heterogeneous industry base concentrations so Rotemberg weights & N_eff are realistic.
    let mut alphas = Vec::with_capacity(n_shocks);
    for k in 0..n_shocks {
        let base = 0.4 + 2.5 / ((k + 2) as f64).sqrt();
        alphas.push(base);
    }

    // Generate share matrix S (L x K).
    let mut share_data = vec![0.0; n_loc * n_shocks];
    for l in 0..n_loc {
        let mut row = rng.next_dirichlet(&alphas)?;
        if config.incomplete_shares {
            // Total traded/manufacturing share S_l in roughly [0.25, 0.85].
            let total_share = 0.25 + 0.60 * rng.next_beta(2.0, 2.0)?;
            for v in &mut row {
                *v *= total_share;
            }
        }
        share_data[l * n_shocks..(l + 1) * n_shocks].copy_from_slice(&row);
    }
    let shares = Matrix::new(n_loc, n_shocks, share_data)?;

    // Cluster assignments (deterministic round-robin / contiguous blocks).
    let shock_clusters: Vec<usize> = (0..n_shocks)
        .map(|k| (k * config.n_shock_clusters) / n_shocks)
        .collect();
    let region_clusters: Vec<usize> = (0..n_loc)
        .map(|l| (l * config.n_region_clusters) / n_loc)
        .collect();

    // Cluster-level + idiosyncratic shock components.
    let mut cluster_shocks = Vec::with_capacity(config.n_shock_clusters);
    let mut cluster_eta = Vec::with_capacity(config.n_shock_clusters);
    for _ in 0..config.n_shock_clusters {
        cluster_shocks.push(0.4 * rng.next_normal());
        cluster_eta.push(0.5 * config.sector_error_sd * rng.next_normal());
    }

    let mut shocks = Vec::with_capacity(n_shocks);
    let mut eta = Vec::with_capacity(n_shocks);
    for &c in &shock_clusters {
        shocks.push(config.shock_mean + cluster_shocks[c] + rng.next_normal());
        eta.push(cluster_eta[c] + config.sector_error_sd * rng.next_normal());
    }

    // Location controls W (L x p).
    let controls = if n_ctrl > 0 {
        let mut w_data = vec![0.0; n_loc * n_ctrl];
        for v in &mut w_data {
            *v = rng.next_normal();
        }
        Some(Matrix::new(n_loc, n_ctrl, w_data)?)
    } else {
        None
    };

    // Bartik instrument B = S g and sector error S eta.
    let bartik = shares.matvec(&shocks)?;
    let sector_err = shares.matvec(&eta)?;

    // Structural coefficients on controls.
    let gamma: Vec<f64> = (0..n_ctrl).map(|j| 0.3 / ((j + 1) as f64)).collect();
    let delta: Vec<f64> = (0..n_ctrl).map(|j| -0.25 / ((j + 1) as f64)).collect();

    // Endogenous regressor X and outcome Y with correlated endogeneity u_endo.
    let mut x = Vec::with_capacity(n_loc);
    let mut y = Vec::with_capacity(n_loc);
    for l in 0..n_loc {
        let mut w_gamma = 0.0;
        let mut w_delta = 0.0;
        if let Some(ref w) = controls {
            let row = w.row(l)?;
            for j in 0..n_ctrl {
                w_gamma += row[j] * gamma[j];
                w_delta += row[j] * delta[j];
            }
        }
        let common_endo = 0.5 * rng.next_normal();
        let v_l = 0.5 * rng.next_normal() + common_endo;
        let nu_l = config.region_error_sd * rng.next_normal() + 0.6 * common_endo;
        let x_l = 0.5 + config.first_stage_pi * bartik[l] + w_gamma + v_l;
        let eps_l = sector_err[l] + nu_l;
        let y_l = 1.0 + config.true_beta * x_l + w_delta + eps_l;
        x.push(x_l);
        y.push(y_l);
    }

    let industry_names: Vec<String> = (0..n_shocks).map(|k| format!("ind_{k:03}")).collect();

    let mut data = ShiftShareData::new(y, x, shares, shocks);
    data.controls = controls;
    data.shock_clusters = Some(shock_clusters);
    data.region_clusters = Some(region_clusters);
    data.industry_names = Some(industry_names);
    data.validate()?;
    Ok(data)
}
