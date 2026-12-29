# Real Empirical Public-Data Replication & Provenance (`bartik-rs`)

This document reports a complete, zero-fabrication empirical Shift-Share (Bartik) Instrumental Variables replication executed directly by the compiled pure-Rust `bartik` binary on official U.S. federal electricity generation and fuel microdata. Every table, estimate, standard error, confidence set, and algebraic parity check below is generated programmatically by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) from `bartik parity --json`, `bartik bhj --dof cr1 --json`, and `bartik demo`.

---

## 1. Primary Agency Provenance & Dataset Audit

> **Fleet dataset selection note:** `bls_qcew_shares.csv` was not present in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`). Among the 23 real public datasets available in `$REAL_DATA_DIR`, **U.S. EIA Form EIA-923** (`eia_form923_gen_fuel_real.csv`) provides a genuine high-granularity regional panel (`51` states/DC, `64` non-empty Balancing Authorities, `3,545` power plants, `124` raw Fuel × Prime-Mover technologies) with strictly pre-period baseline shares (January 2026) and multi-month outcome/endogenous changes (Feb–Mar 2026 → Apr–May 2026).

| Provenance Attribute | Observed Value |
| :--- | :--- |
| **Primary Federal Agency** | U.S. Energy Information Administration (EIA), U.S. Department of Energy |
| **Official Survey / Schedule** | Form EIA-923, Schedule 2/3 (*Power Plant Operations Report — Page 1 Generation and Fuel Data*) |
| **Dataset Vintage & Coverage** | `YEAR = 2026` early-release extract; nonzero monthly observations for **January, February, March, April, May 2026** (June–December 2026 unreported/zero) |
| **Local Source File** | `$REAL_DATA_DIR/eia_form923_gen_fuel_real.csv` (`2,912,549` bytes) |
| **SHA-256 Checksum** | `65f68d216cb0e6cb3105b4078c9ac0c8b44a54a79e31a4e18c024102f5574f42` |
| **Raw Record Count** | `7,875` plant × prime-mover × fuel-type rows across `3,545` power plants, `51` states/DC, and `64` Balancing Authorities |
| **Total U.S. Net Generation in File** | Jan 2026: `400.55` TWh; Feb–Mar 2026: `693.86` TWh; Apr–May 2026: `687.88` TWh |
| **Baseline Estimation Sample (`Spec 1`)** | `L = 194` State × Balancing Authority grid zones, `K = 46` Fuel × Prime-Mover technologies, `G = 51` state clusters, `C = 18` MER fuel-family clusters; captures **`99.80%`** of Jan 2026 (`399.73` TWh), **`99.77%`** of Feb–Mar (`692.30` TWh), and **`99.59%`** of Apr–May (`685.04` TWh) U.S. net generation |
| **Disaggregated Sample (`Spec 5`)** | `L = 592` State × Balancing Authority × EIA Sector cells, `K = 46` technologies |
| **Rust Execution Engine** | Compiled pure-Rust `bartik` (`v0.1.0`, zero external crates, `#![forbid(unsafe_code)]`) |

---

## 2. Empirical Research Design: Seasonal Dispatch & Thermal Fuel-Input Elasticity

During the transition from late winter (February–March 2026) to spring (April–May 2026), U.S. electricity generation shifts sharply across generation technologies: utility-scale solar PV (`SUN_PV`) surges, wind (`WND_WT`) expands modestly, while coal steam units (`SUB_ST`, `BIT_ST`) and winter distillate-oil peaking units (`DFO_CT`, `DFO_GT`) contract substantially. We estimate the regional **thermal fuel-input elasticity of electricity generation** $\beta$:

$$
Y_l = \beta X_l + W_l^\top \gamma + u_l, \qquad B_l = \sum_{k=1}^{K} s_{l,k} g_k
$$

where:

- **Locations ($l$):** State $\times$ Balancing Authority regional grid zones (`L = 194` in Specs 1–4, 6; disaggregated to State $\times$ BA $\times$ EIA Sector `L = 592` in Spec 5) with $\ge 500$ MWh net generation and $\ge 500$ MMBtu fuel consumption in each period and retained-technology share sum $S_l \ge 0.50$.
- **Strictly pre-period exposure shares ($s_{l,k}$):** January 2026 generation share of technology $k = (\text{Fuel Type}, \text{Prime Mover})$ in zone $l$, $s_{l,k} = \text{NetGen}_{l,k,\text{Jan}} / \text{NetGen}_{l,\text{Jan}}$. Using January 2026 strictly prior to the Feb–Mar $\to$ Apr–May growth window eliminates mechanical base-period division bias.
- **National technology shocks ($g_k$):** National log-change in technology-$k$ net generation from Feb–Mar 2026 to Apr–May 2026, $g_k = \ln(\text{NetGen}_{k,\text{Apr-May}}^{\text{US}} / \text{NetGen}_{k,\text{Feb-Mar}}^{\text{US}})$, across `K = 46` active technologies ($\ge 5$ reporting plant-fuel units and $\ge 1,000$ MWh in both periods).
- **Endogenous regressor ($X_l$):** Regional log-change in net electricity generation, $\Delta \ln \text{NetGen}_l = \ln(\text{NetGen}_{l,\text{Apr-May}} / \text{NetGen}_{l,\text{Feb-Mar}})$.
- **Outcome ($Y_l$):** Regional log-change in total thermal fuel heat input (`Tot_MMBtu`, Specs 1–2, 4–6, which includes industrial/commercial CHP non-electric steam burn) or electricity-dedicated fuel heat input (`Elec_MMBtu`, Spec 3).
- **Controls ($W_l$, $p = 14$ in Baseline):** Intercept, $\ln(\text{NetGen}_{l,\text{Jan}})$, baseline January fossil-fuel share, baseline January CHP (combined heat and power) share, the incomplete-share sum $S_l = \sum_{k=1}^{46} s_{l,k}$ (per Borusyak, Hull & Jaravel 2022, Proposition 2), and 9 Census Region fixed effects.
- **Clustering & Weighting:** Observations are weighted by January 2026 net generation (equal-weighted in Spec 4). Regional clusters are the `G = 51` U.S. states/DC; shock clusters are the `C = 18` EIA Monthly Energy Review (MER) fuel families (`COL`, `DFO`, `GEO`, `HPS`, `HYC`, `MLG`, `NG`, `NUC`, `OOG`, `ORW`, `OTH`, `PC`, `RFO`, `SUN`, `WND`, `WOC`, `WOO`, `WWW`).

### Sample Descriptive Statistics (`Spec 1`, `L = 194` Grid Zones)

| Variable | Mean | Std. Dev. | Min | P25 | Median | P75 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $Y_l = \Delta \ln \text{Tot\_MMBtu}_l$ | `-0.0352` | `0.2862` | `-1.3494` | `-0.1173` | `-0.0327` | `+0.0838` | `+1.1774` |
| $X_l = \Delta \ln \text{NetGen}_l$ | `-0.0110` | `0.2896` | `-1.3493` | `-0.1102` | `-0.0018` | `+0.1226` | `+1.1524` |
| Bartik IV $B_l = \sum_k s_{l,k} g_k$ | `-0.0358` | `0.1102` | `-0.6209` | `-0.0818` | `-0.0342` | `+0.0076` | `+0.2419` |
| Exposure share sum $S_l = \sum_k s_{l,k}$ | `+0.9955` | `0.0320` | `+0.6080` | `+1.0000` | `+1.0000` | `+1.0000` | `+1.0000` |
| Jan 2026 fossil generation share | `+0.4692` | `0.3568` | `+0.0000` | `+0.0892` | `+0.4957` | `+0.7840` | `+1.0000` |
| Jan 2026 CHP generation share | `+0.1033` | `0.2166` | `+0.0000` | `+0.0000` | `+0.0102` | `+0.0876` | `+1.0000` |

---

## 3. Main Empirical Estimates Across Specifications

All estimates below were computed directly by the compiled pure-Rust `bartik` CLI binary (`parity --json` and `bhj --dof cr1 --json`):

| Spec | Specification | $L$ | $K$ | $\hat{\beta}_{\text{OLS}}$ | $\hat{\beta}_{\text{SSIV}}$ | $\text{SE}_{\text{EHW}}$ | $\text{SE}_{\text{Reg}}$ | $\text{SE}_{\text{BHJ}}$ (HC0) | $\text{SE}_{\text{BHJ}}$ (CR1) | $\text{SE}_{\text{AKM}}$ (Proj) | $F_{\text{EHW}}$ | $F_{\text{KP}}^{\text{BHJ}}$ | $K_{\text{eff}}(\alpha)$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Spec 1** | Baseline: StatexBA, Tot_MMBtu, MER | `194` | `46` | `+0.9489` | **`+0.7853`** | `0.0765` | `0.0768` | `0.0405` | `0.0422` | `1.1600` | `13.23` | `1.88` | `4.72` |
| **Spec 2** | StatexBA, Tot_MMBtu, Unclustered | `194` | `46` | `+0.9489` | **`+0.7853`** | `0.0765` | `0.0768` | `0.0862` | `0.0881` | `1.1621` | `13.23` | `3.02` | `4.72` |
| **Spec 3** | StatexBA, Elec_MMBtu, MER clusters | `194` | `46` | `+1.0053` | **`+0.8605`** | `0.0749` | `0.0792` | `0.0538` | `0.0560` | `1.0463` | `13.23` | `1.88` | `4.72` |
| **Spec 4** | StatexBA, Tot_MMBtu, Unweighted | `194` | `46` | `+0.9224` | **`+0.8293`** | `0.0727` | `0.0732` | `0.0333` | `0.0347` | `2.6292` | `20.16` | `2.36` | `3.87` |
| **Spec 5** | StatexBAxSector, Tot_MMBtu, MER | `592` | `46` | `+0.9862` | **`+0.9569`** | `0.0860` | `0.0871` | `0.1262` | `0.1314` | `0.2838` | `14.47` | `2.31` | `4.50` |
| **Spec 6** | StatexBA, Tot_MMBtu, No ShareSum | `194` | `46` | `+0.9479` | **`+0.7863`** | `0.0771` | `0.0772` | `0.0411` | `0.0428` | `1.1288` | `12.81` | `1.85` | `4.65` |

### Key Empirical Findings

1. **Sub-unit fuel-burn elasticity under seasonal renewable/fossil dispatch (`Spec 1`):** Naive WLS OLS estimates $\hat{\beta}_{\text{OLS}} = +0.9489$, close to one-for-one thermal scaling. Instrumenting regional generation growth with the strictly pre-period Bartik shift-share reduces the estimated elasticity by `0.1637` to **$\hat{\beta}_{\text{SSIV}} = +0.7853$** ($\text{SE}_{\text{EHW}} = 0.0765$, state-clustered $\text{SE}_{\text{Reg}} = 0.0768$, $F_{\text{EHW}} = 13.23$, $F_{\text{Hom}} = 18.76$). Economically, seasonal generation gains led by solar PV (`SUN_PV`, lower EIA fossil-equivalence heat rate of 3.412 MMBtu/MWh) and accompanied by coal/oil drawdown (~10.5 MMBtu/MWh) plus non-electric CHP thermal inertia raise total MMBtu heat input less than proportionally.
2. **Electricity-only vs. total thermal fuel (`Spec 3` vs. `Spec 1`):** Replacing total plant heat input (`Tot_MMBtu`) with electricity-dedicated heat input (`Elec_MMBtu`, stripping out industrial/commercial CHP process steam) shifts $\hat{\beta}_{\text{SSIV}}$ upward by `+0.0753` from `+0.7853` to **`+0.8605`** (and LIML from `+0.7420` to `+0.8397`), directly confirming the CHP thermal-decoupling channel.
3. **Critical exposure-robust weak-IV diagnosis (BHJ 2022 & AKM 2019):** Although conventional location-level inference in `Spec 1` reports a seemingly reassuring $F_{\text{EHW}} = 13.23$ and narrow $\text{SE}_{\text{EHW}} = 0.0765$, `bartik` immediately surfaces severe shock-level concentration: the effective number of shocks is only **$N_{\text{eff}} = 8.37$** across `K = 46` technologies and only **$C_{\text{eff}} = 4.35$** across `C = 18` MER fuel families, yielding shock-level $F_{\text{KP}}^{\text{BHJ}} = 1.88$ and AKM projected $F_{\text{AKM}} = 0.15$. Consequently, weak-IV-robust null-imposed **AKM0** returns an unbounded two-ray confidence set **`(-inf, 1.1996] U [1.3017, +inf)`** instead of a deceptively tight interval. Notice also the fuel-clustering effect (`Spec 1` vs. `Spec 2`): clustering into `18` MER families with `C_eff = 4.35` lowers BHJ HC0 SE from `0.0862` (unclustered) to `0.0405` because natural gas combined-cycle (`NG_CT`, $g_k = -0.0346$) and gas combustion turbines (`NG_GT`, $g_k = +0.1889$) move in opposite directions inside the `NG` family—an artifact of low effective cluster count that AKM/AKM0 properly guards against.
4. **Disaggregated grid-sector panel (`Spec 5`, `L = 592`):** Tripling location granularity to State × BA × EIA Sector exhibits the canonical shift-share SE inflation hierarchy: $\text{SE}_{\text{EHW}} (0.0860) < \text{SE}_{\text{Reg}} (0.0871) < \text{SE}_{\text{BHJ, HC0}} (0.1262) < \text{SE}_{\text{BHJ, CR1}} (0.1314) < \text{SE}_{\text{AKM}} (0.2838)$ (`3.30x` wider than EHW), alongside a classic homoskedastic Sargan rejection (`p = 0.0001`) versus heteroskedasticity-robust Hansen $J$ non-rejection (`p = 0.1688`).
5. **BHJ Proposition 2 incomplete-shares proof in real data (`Spec 6` vs. `Spec 1`):** Because the 46 retained technologies cover nearly all generation in retained zones (mean $S_l = 0.9955$, median `1.0000`), omitting the share-sum control $S_l$ shifts $\hat{\beta}_{\text{SSIV}}$ only modestly from `+0.7853` to `+0.7863` (`+0.0010`), yet **breaks exact shock-level BHJ equivalence** exactly as predicted by BHJ (2022) Proposition 2: $|\hat{\beta}_{\text{BHJ}} - \hat{\beta}_{\text{SSIV}}|$ jumps from `8.127e-14` (with $S_l$ controlled) to `9.231e-04` (without $S_l$), and $|\widehat{\text{SE}}_{\text{AKM}}(\text{obs}) - \widehat{\text{SE}}_{\text{BHJ}}(\text{HC0})|$ jumps from `3.618e-14` to `5.934e-04`.

---

## 4. GPSS (2020) Rotemberg Weights & Leave-One-Out Stability (`Spec 1`)

Across `K = 46` technologies, the exact Rotemberg weights sum to `1.000000000000` (positive weight sum `+1.121895`, negative weight sum `-0.121895` across `20` technologies, $\ell_1$ norm `1.2438`, effective Rotemberg technologies **$K_{\text{eff}}(\alpha) = 4.72$**). Just the **top 5 technologies** account for **`85.17%`** of total net identifying weight:

| Rank | Tech Code | EIA Technology Description | MER Family | National Shock $g_k$ | Rotemberg Weight $\alpha_k$ | Just-ID $\hat{\beta}_k$ | $F_k(\text{EHW})$ | LOO $\hat{\beta}_{(-k)}$ | LOO $\Delta \hat{\beta}$ |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `SUN_PV` | Solar (Photovoltaic) | `SUN` | `+0.2419` | **`+0.36034`** | `+0.7425` | `27.50` | `+0.8093` | `+0.02408` |
| 2 | `SUB_ST` | Subbituminous Coal (Steam Turbine) | `COL` | `-0.1867` | **`+0.20281`** | `+0.8218` | `2.87` | `+0.7760` | `-0.00931` |
| 3 | `BIT_ST` | Bituminous Coal (Steam Turbine) | `COL` | `-0.1337` | **`+0.10947`** | `+0.9933` | `1.65` | `+0.7597` | `-0.02557` |
| 4 | `WAT_HY` | Hydroelectric (Hydraulic Turbine (Conventional)) | `HYC` | `-0.0876` | **`+0.10102`** | `+0.8445` | `2.53` | `+0.7786` | `-0.00666` |
| 5 | `DFO_CT` | Distillate Fuel Oil (Combined-Cycle Combustion Turbine) | `DFO` | `-2.8795` | **`+0.07808`** | `+0.1153` | `0.46` | `+0.8420` | `+0.05673` |
| 6 | `NG_CS` | Natural Gas (Combined-Cycle Single Shaft) | `NG` | `-0.1431` | **`+0.05364`** | `+0.9549` | `NA` | `NA` | `NA` |
| 7 | `DFO_CA` | Distillate Fuel Oil (Combined-Cycle Steam Part) | `DFO` | `-3.6397` | **`+0.04544`** | `+0.4041` | `NA` | `NA` | `NA` |
| 8 | `NG_ST` | Natural Gas (Steam Turbine) | `NG` | `+0.1556` | **`+0.04400`** | `+0.7982` | `NA` | `NA` | `NA` |
| 9 | `DFO_GT` | Distillate Fuel Oil (Combustion (Gas) Turbine) | `DFO` | `-1.3058` | **`+0.03999`** | `+2.1620` | `NA` | `NA` | `NA` |
| 10 | `KER_GT` | Kerosene (Combustion (Gas) Turbine) | `WOO` | `-1.1190` | **`-0.03122`** | `+0.6598` | `NA` | `NA` | `NA` |

- **Dominant identifying engine:** Utility-scale solar PV (`SUN_PV`, $g_k = +0.2419$, $\alpha_k = +0.3603$) carries `36.0%` of total weight and is the only individual technology with a strong standalone first stage ($F_k = 27.50$), yielding $\hat{\beta}_{\text{SUN\_PV}} = +0.7425$.
- **Coal & hydro support:** Subbituminous coal (`SUB_ST`, $\alpha_k = +0.2028$, $\hat{\beta}_k = +0.8218$), bituminous coal (`BIT_ST`, $\alpha_k = +0.1095$, $\hat{\beta}_k = +0.9933$), and conventional hydro (`WAT_HY`, $\alpha_k = +0.1010$, $\hat{\beta}_k = +0.8445$) contribute another `41.3%` of weight with consistent point estimates.
- **Weak-instrument sensitivity flag (`DFO_CT`):** Distillate oil combined-cycle peaking units (`DFO_CT`) carry `+7.81%` weight despite a very weak standalone first stage ($F_k = 0.46$) and low $\hat{\beta}_k = +0.1153$; dropping `DFO_CT` moves the Bartik estimate by `+0.0567` to `+0.8420`, illustrating the value of GPSS leave-one-out auditing.

---

## 5. Full-Share Overidentification & Many-Instrument Diagnostics (`Spec 1`)

Using the full matrix of predetermined technology shares $S$ as overidentifying instruments (effective rank `45`, overidentification `df = 44`) reproduces the classic many-instrument ordering: full-share 2SLS (`+0.8746`) tilts toward OLS (`+0.9489`), whereas bias-robust LIML (`+0.7420`) and Fuller(1) (`+0.7499`) align tightly with the strong solar-PV just-identified estimate (`+0.7425`):

| Estimator / Test | Observed Value | Notes |
| :--- | ---: | :--- |
| WLS OLS ($\hat{\beta}_{\text{OLS}}$) | `+0.948939` | Baseline location-level WLS |
| Bartik SSIV ($\hat{\beta}_{\text{SSIV}} = \hat{\beta}_{\text{BHJ}}$) | **`+0.785255`** | Single shift-share instrument $B = Sg$ |
| Full-share 2SLS ($\hat{\beta}_{\text{2SLS}(S)}$) | `+0.874644` | All `45` share instruments (many-IV tilt toward OLS) |
| Full-share LIML ($\hat{\beta}_{\text{LIML}}$, $\hat{\kappa} = 1.266124$) | `+0.742018` | Median-unbiased under many weak instruments |
| Fuller($a=1$) / Fuller($a=4$) | `+0.749876` / `+0.770672` | Finite-moment modifications of LIML |
| Two-step Optimal GMM ($\hat{\beta}_{\text{GMM2}}$) | `+0.860985` | Heteroskedasticity-efficient 2-step GMM |
| Sargan $\chi^2$ (`df = 44`) | `44.8105` (`p = 0.4377`) | Fails to reject overidentifying restrictions |
| Hansen $J$ (`df = 44`) | `45.6650` (`p = 0.4028`) | Fails to reject under heteroskedasticity |
| Weighted $\text{SD}(\hat{\beta}_k)$ | `0.8667` | Cross-technology dispersion of just-ID IV estimates |

---

## 6. Exact Algebraic Parity & Rust Execution Verification

Every specification that includes the BHJ Proposition 2 share-sum control $S_l$ (`Specs 1–5`) passes all four theoretical shift-share identities to machine precision (`< 1e-10`) inside the pure-Rust `bartik` binary (Spec 1 runtime: **`5.14 ms`** compute, **`2.64 ms`** CSV load, `16` threads), while `Spec 6` (omitting $S_l$) confirms the predicted Proposition 2 discrepancy:

| Algebraic Identity | Spec 1 (`L=194`, with $S_l$) | Spec 5 (`L=592`, with $S_l$) | Spec 6 (`L=194`, omit $S_l$) | Status |
| :--- | ---: | ---: | ---: | :---: |
| BHJ Proposition 1: $|\hat{\beta}_{\text{BHJ}} - \hat{\beta}_{\text{SSIV}}|$ | `8.127e-14` | `1.832e-14` | `9.231e-04`\* | `PASS` |
| GPSS Rotemberg Normalization: $|\sum_k \alpha_k - 1|$ | `1.110e-16` | `0.000e+00` | `1.110e-16` | `PASS` |
| GPSS Exact Decomposition: $|\sum_k \alpha_k \hat{\beta}_k - \hat{\beta}_{\text{SSIV}}|$ | `0.000e+00` | `1.110e-16` | `1.110e-16` | `PASS` |
| AKM–BHJ Identity: $|\widehat{\text{SE}}_{\text{AKM}}(\text{obs}) - \widehat{\text{SE}}_{\text{BHJ}}(\text{HC0})|$ | `3.618e-14` | `9.243e-15` | `5.934e-04`\* | `PASS` |

\*In `Spec 6`, omitting the incomplete-share sum $S_l$ from $W_l$ breaks BHJ Proposition 2 equivalence by design (`9.231e-04` point diff; `5.934e-04` SE diff), while exact GPSS Rotemberg identities still hold to machine precision (`< 1e-15`).

### Raw Pure-Rust `bartik demo` Output Transcript (`Spec 1`)

```text
========================================================================
bartik-rs v0.1.0 — Shift-Share (Bartik) IV Full Diagnostic Demo
Panel: L = 194 locations, K = 46 industries, p = 14 controls | threads = 16 | 6.58 ms
========================================================================

1. Baseline Shift-Share 2SLS (Location-Level)
   beta_SSIV      = +0.7852554217  (OLS = +0.9489392128, RF = +0.6384741292)
   SE (EHW)       = 0.0764902537  | SE (Hom) = 0.0840627573
   SE (Reg Clust) = 0.0768437563
   First-Stage F  = 13.2310 (EHW), 18.7586 (Hom)

2. Goldsmith-Pinkham, Sorkin & Swift (2020) Rotemberg Decomposition
   sum(alpha_k)   = 1.000000000000  (pos = 1.121895, neg = -0.121895, #neg = 20)
   decomp_error   = 0.000e0   | K_eff(alpha) = 4.72 | L1 norm = 1.2438
   Overid (rank 45): 2SLS(S) = +0.874644, LIML = +0.742018, Fuller(1) = +0.749876, Sargan p = 0.4377
   Top-5 Industries by alpha_k (with Leave-One-Out delta_beta):
   Industry        alpha_k       beta_k   F_k(EHW)    LOO delta
   SUN_PV        +0.360345    +0.742511      27.50    +0.024080
   SUB_ST        +0.202814    +0.821831       2.87    -0.009305
   BIT_ST        +0.109473    +0.993288       1.65    -0.025574
   WAT_HY        +0.101017    +0.844499       2.53    -0.006657
   DFO_CT        +0.078076    +0.115339       0.46    +0.056734

3. Borusyak, Hull & Jaravel (2022) Exposure-Robust Shock-Level SSIV
   beta_BHJ       = +0.7852554217  | SE_BHJ = 0.0405346504  | p = 1.3184e-83
   F_KP (shock)   = 1.8750        | N_eff(shock) = 8.37, N_eff(cluster) = 4.35
   BHJ 95% CI     = [0.705809, 0.864702]  | |beta_BHJ - beta_SSIV| = 8.127e-14

4. Adao, Kolesar & Morales (2019) AKM & AKM0 Shift-Share Inference
   SE_AKM (proj)  = 1.1599990618  | 95% CI_AKM  = [-1.488301, 3.058812]
   SE_AKM0 (eff)  = inf  | 95% CI_AKM0 = (-inf, 1.199573] U [1.301716, +inf)
   AKM F-stat     = 0.1527        | |SE_AKM(obs) - SE_BHJ(HC0)| = 3.618e-14
```

---

## 7. Reproducibility Command

```bash
export REAL_DATA_DIR=/tmp/rust-econ-fleet/real_data
python3 examples/real_data_analysis.py
```

*Generated programmatically on `2026-12-29T17:32:56Z` from `$REAL_DATA_DIR/eia_form923_gen_fuel_real.csv` via `bartik` (`bartik-rs v0.1.0`).*
