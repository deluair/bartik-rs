*! version 0.1.0  29dec2026  bartik-rs Stata wrapper (zero external Stata dependencies)
*! Calls the compiled pure-Rust `bartik` binary (crate `bartik-cli`) via temporary
*! CSV + `shell`, parses full-precision JSON in Mata, and stores results in BOTH
*! `e()` estimation results (`e(b)`, `e(V)`, `e(summary)`, scalars) and `r()` scalars.
*!
*! Syntax 1 (in-memory panel):
*!   bartik depvar endogvar [controls] [if] [in] [aw pw fw], ///
*!       shares(varlist) shocks(matname|varlist|filepath) ///
*!       [scluster(matname|varlist) rcluster(varname) dof(hc0|hc1|cluster|cr1) ///
*!        shockmode(projected|observed) vce(bhj|akm|akm0|ehw|hom|cluster) ///
*!        alpha(#) beta0(#) threads(#) autosharesum reducedform skipoverid ///
*!        binary(filepath) noheader]
*!
*! Syntax 2 (direct CSV file):
*!   bartik, input(filepath) [dof(...) shockmode(...) vce(...) alpha(#) ///
*!       beta0(#) threads(#) autosharesum reducedform skipoverid binary(filepath) noheader]

program define bartik, eclass
    version 14.0

    syntax [varlist(default=none numeric)] [if] [in] [aw pw fw] , ///
        [ SHares(varlist numeric) SHocks(string) SCluster(string) RCluster(varname) ///
          INput(string) DOF(string) SHOCKMode(string) VCE(string) ///
          Alpha(real 0.05) Beta0(real 0.0) THreads(integer 0) ///
          AUTOsharesum REDucedform SKIPoverid BINary(string) NOHeader ]

    * Validate scalar options
    if (`alpha' <= 0 | `alpha' >= 1) {
        di as error "option alpha() must be strictly between 0 and 1"
        exit 198
    }
    if (`threads' < 0) {
        di as error "option threads() must be a positive integer"
        exit 198
    }

    if ("`dof'" == "") local dof "hc0"
    local dof = lower(strtrim("`dof'"))
    if !inlist("`dof'", "hc0", "hc1", "cluster", "cr1") {
        di as error "option dof() must be one of: hc0 hc1 cluster cr1"
        exit 198
    }

    if ("`shockmode'" == "") local shockmode "projected"
    local shockmode = lower(strtrim("`shockmode'"))
    if !inlist("`shockmode'", "projected", "observed") {
        di as error "option shockmode() must be projected or observed"
        exit 198
    }

    if ("`vce'" == "") local vce "bhj"
    local vce = lower(strtrim("`vce'"))
    if !inlist("`vce'", "bhj", "akm", "akm0", "ehw", "hom", "cluster") {
        di as error "option vce() must be one of: bhj akm akm0 ehw hom cluster"
        exit 198
    }

    * Locate compiled Rust binary (`bartik` / `bartik-cli`)
    local env_bartik_bin : environment BARTIK_BIN
    local env_bartik_cli : environment BARTIK_CLI
    local env_cargo_dir  : environment CARGO_TARGET_DIR
    local env_sys_path   : environment PATH
    local ado_file ""
    capture quietly findfile bartik.ado
    if (_rc == 0) local ado_file `"`r(fn)'"'
    local bin_path ""
    mata: bartik_ado_find_binary( ///
        `"`binary'"', `"`env_bartik_bin'"', `"`env_bartik_cli'"', ///
        `"`env_cargo_dir'"', `"`env_sys_path'"', `"`ado_file'"' ///
    )
    if (`"`bin_path'"' == "") {
        di as error "Could not locate the compiled 'bartik' binary (crate bartik-cli)."
        di as error "Run 'cargo build --release' in bartik-rs, pass binary(/path/to/bartik), or set BARTIK_BIN."
        exit 601
    }

    tempfile tmpcsv tmppanel tmpshares tmpjson tmpout tmperr
    local use_multi_csv = 0
    local has_sample = 0
    local yvar "y"
    local xvar "x"
    local shocks_csv_arg ""

    if (`"`input'"' != "") {
        capture confirm file `"`input'"'
        if (_rc != 0) {
            di as error `"input CSV file not found: `input'"'
            exit 601
        }
        local csv_arg `"`input'"'
    }
    else {
        if ("`varlist'" == "") {
            di as error "specify depvar endogvar [controls] with shares() & shocks(), or specify input(filepath)"
            exit 198
        }
        gettoken yvar rest : varlist
        gettoken xvar controls : rest
        if ("`xvar'" == "") {
            di as error "both depvar and endogvar must be specified (e.g., bartik y x [controls], shares(...) shocks(...))"
            exit 198
        }
        if ("`shares'" == "") {
            di as error "option shares(varlist) is required when estimating from data in memory"
            exit 198
        }
        if (`"`shocks'"' == "") {
            di as error "option shocks(matname|varlist|filepath) is required when estimating from data in memory"
            exit 198
        }

        local has_sample = 1
        marksample touse
        markout `touse' `yvar' `xvar' `controls' `shares'
        if ("`rcluster'" != "") {
            markout `touse' `rcluster', strok
        }

        local wvar ""
        if ("`weight'" != "") {
            tempvar wtmp
            quietly gen double `wtmp' `exp' if `touse'
            quietly replace `touse' = 0 if (`wtmp' <= 0 | missing(`wtmp'))
            local wvar "`wtmp'"
        }

        quietly count if `touse'
        if (r(N) == 0) {
            di as error "no valid observations in estimation sample"
            exit 2000
        }

        * Resolve shocks(): matrix name, CSV file path, or varlist of K shock variables
        local shock_kind ""
        local shock_vars ""
        capture confirm matrix `shocks'
        if (_rc == 0) {
            local shock_kind "matrix"
        }
        else {
            capture confirm file `"`shocks'"'
            if (_rc == 0) {
                local shock_kind "file"
                local use_multi_csv = 1
                local shocks_csv_arg `"`shocks'"'
            }
            else {
                capture unab shock_vars : `shocks'
                if (_rc == 0) {
                    local shock_kind "varlist"
                }
                else {
                    di as error `"shocks(`shocks') must be a Stata matrix, a varlist, or an existing shocks CSV file"'
                    exit 198
                }
            }
        }

        * Resolve optional scluster(): matrix name or varlist of K cluster variables
        local sc_kind ""
        local sc_vars ""
        if (`"`scluster'"' != "") {
            capture confirm matrix `scluster'
            if (_rc == 0) {
                local sc_kind "matrix"
            }
            else {
                capture unab sc_vars : `scluster'
                if (_rc == 0) {
                    local sc_kind "varlist"
                }
                else {
                    di as error `"scluster(`scluster') must be a Stata matrix or varlist of length K"'
                    exit 198
                }
            }
        }

        if (`use_multi_csv' == 1) {
            mata: bartik_ado_write_split_csv( ///
                `"`tmppanel'"', `"`tmpshares'"', "`touse'", "`yvar'", "`xvar'", ///
                "`controls'", "`wvar'", "`rcluster'", "`shares'" ///
            )
        }
        else {
            mata: bartik_ado_write_wide_csv( ///
                `"`tmpcsv'"', "`touse'", "`yvar'", "`xvar'", "`controls'", ///
                "`wvar'", "`rcluster'", "`shares'", "`shock_kind'", ///
                `"`shocks'"', "`shock_vars'", "`sc_kind'", `"`scluster'"', "`sc_vars'" ///
            )
            local csv_arg `"`tmpcsv'"'
        }
    }

    * Assemble CLI command arguments
    local cli_flags `"--output "`tmpjson'" --alpha `alpha' --beta0 `beta0' --dof `dof' --shock-mode `shockmode'"'
    if (`use_multi_csv' == 1) {
        local cli_flags `"--panel-csv "`tmppanel'" --shares-csv "`tmpshares'" --shocks-csv "`shocks_csv_arg'" `cli_flags'"'
    }
    else {
        local cli_flags `"--input "`csv_arg'" `cli_flags'"'
    }
    if ("`autosharesum'" != "") local cli_flags `"`cli_flags' --auto-share-sum"'
    if ("`reducedform'"  != "") local cli_flags `"`cli_flags' --reduced-form"'
    if ("`skipoverid'"   != "") local cli_flags `"`cli_flags' --skip-overid"'
    if (`threads' > 0)          local cli_flags `"`cli_flags' --threads `threads'"'

    * Execute compiled Rust binary via shell (guard Windows cmd /c quote stripping)
    if ("`c(os)'" == "Windows") {
        quietly shell call "`bin_path'" estimate `cli_flags' > "`tmpout'" 2> "`tmperr'"
    }
    else {
        quietly shell "`bin_path'" estimate `cli_flags' > "`tmpout'" 2> "`tmperr'"
    }

    * Verify JSON output exists and is non-empty; otherwise report Rust stderr
    local json_ok = 0
    mata: bartik_ado_check_output(`"`tmpjson'"', `"`tmperr'"')
    if (`json_ok' == 0) {
        di as error "bartik-cli execution failed:"
        if (`"`err_msg'"' != "") {
            di as error `"`err_msg'"'
        }
        exit 198
    }

    * Parse JSON in Mata and prepare matrices + scalar locals
    tempname bmat Vmat smat
    mata: bartik_ado_parse_and_stage(`"`tmpjson'"', "`vce'", "`bmat'", "`Vmat'", "`smat'")

    matrix colnames `bmat' = `xvar'
    matrix rownames `Vmat' = `xvar'
    matrix colnames `Vmat' = `xvar'
    matrix colnames `smat' = estimate se t_stat ci_lower ci_upper
    if (`has_rcluster_se' == 1) {
        matrix rownames `smat' = Hom EHW RegCluster BHJ AKM AKM0
    }
    else {
        matrix rownames `smat' = Hom EHW BHJ AKM AKM0
    }

    * Post estimation results to e()
    if (`has_sample' == 1) {
        ereturn post `bmat' `Vmat', esample(`touse') obs(`n_locations') depname(`yvar')
    }
    else {
        ereturn post `bmat' `Vmat', obs(`n_locations') depname(`yvar')
    }

    ereturn local cmd          "bartik"
    ereturn local title        "Shift-Share (Bartik) IV (Rust bartik-rs)"
    ereturn local vce          "`vce'"
    ereturn local dof          "`dof'"
    ereturn local shock_mode   "`shockmode'"
    ereturn local ci_bhj_type  "`ci_bhj_type'"
    ereturn local ci_akm_type  "`ci_akm_type'"
    ereturn local ci_akm0_type "`ci_akm0_type'"
    ereturn local binary       `"`bin_path'"'
    ereturn matrix summary = `smat'

    * Populate all e() scalars directly in full double precision via Mata
    mata: bartik_ado_store_scalars("e", `"`tmpjson'"')

    * Display formatted econometric summary table
    if ("`noheader'" == "") {
        di as text ""
        di as text "{hline 78}"
        di as result "bartik-rs Shift-Share IV" as text ///
            "   L = " as result %6.0f e(N) ///
            as text " | K = " as result %5.0f e(K) ///
            as text " | Rank(W) = " as result %3.0f e(control_rank) ///
            as text " | " as result %6.2f e(elapsed_ms) as text " ms"
        di as text "{hline 78}"
        di as text "  Outcome: " as result "`yvar'" ///
            as text "   Endogenous: " as result "`xvar'" ///
            as text "   Primary e(V): " as result "`vce'" ///
            as text " (dof=`dof', shock=`shockmode')"
        di as text "{hline 78}"
        di as text %18s "Estimator" " {c |} " %12s "Estimate" %12s "Std. Err." %10s "t-stat" %22s "Confidence Interval"
        di as text "{hline 19}{c +}{hline 58}"

        local zcrit = invnormal(1 - `alpha' / 2)
        local lo_hom = e(beta_ssiv) - `zcrit' * e(se_hom)
        local hi_hom = e(beta_ssiv) + `zcrit' * e(se_hom)
        local lo_ehw = e(beta_ssiv) - `zcrit' * e(se_ehw)
        local hi_ehw = e(beta_ssiv) + `zcrit' * e(se_ehw)

        di as text %18s "SSIV (Hom)" " {c |} " ///
            as result %12.6f e(beta_ssiv) %12.6f e(se_hom) %10.2f ((e(beta_ssiv) - `beta0') / e(se_hom)) ///
            "  [" %9.5f `lo_hom' ", " %9.5f `hi_hom' "]"
        di as text %18s "SSIV (EHW)" " {c |} " ///
            as result %12.6f e(beta_ssiv) %12.6f e(se_ehw) %10.2f ((e(beta_ssiv) - `beta0') / e(se_ehw)) ///
            "  [" %9.5f `lo_ehw' ", " %9.5f `hi_ehw' "]"
        if (!missing(e(se_rcluster))) {
            local lo_rc = e(beta_ssiv) - `zcrit' * e(se_rcluster)
            local hi_rc = e(beta_ssiv) + `zcrit' * e(se_rcluster)
            di as text %18s "SSIV (RegCluster)" " {c |} " ///
                as result %12.6f e(beta_ssiv) %12.6f e(se_rcluster) %10.2f ((e(beta_ssiv) - `beta0') / e(se_rcluster)) ///
                "  [" %9.5f `lo_rc' ", " %9.5f `hi_rc' "]"
        }
        if ("`ci_bhj_type'" == "bounded") {
            di as text %18s "BHJ (2022)" " {c |} " ///
                as result %12.6f e(beta_bhj) %12.6f e(se_bhj) %10.2f e(t_bhj) ///
                "  [" %9.5f e(ci_bhj_lo) ", " %9.5f e(ci_bhj_hi) "]"
        }
        else {
            di as text %18s "BHJ (2022)" " {c |} " ///
                as result %12.6f e(beta_bhj) %12.6f e(se_bhj) %10.2f e(t_bhj) ///
                "  (`ci_bhj_type')"
        }
        if ("`ci_akm_type'" == "bounded") {
            di as text %18s "AKM (2019)" " {c |} " ///
                as result %12.6f e(beta_ssiv) %12.6f e(se_akm) %10.2f e(t_akm) ///
                "  [" %9.5f e(ci_akm_lo) ", " %9.5f e(ci_akm_hi) "]"
        }
        else {
            di as text %18s "AKM (2019)" " {c |} " ///
                as result %12.6f e(beta_ssiv) %12.6f e(se_akm) %10.2f e(t_akm) ///
                "  (`ci_akm_type')"
        }
        if ("`ci_akm0_type'" == "bounded") {
            di as text %18s "AKM0 (2019)" " {c |} " ///
                as result %12.6f e(beta_ssiv) %12.6f e(se_akm0) %10.2f e(t_akm0) ///
                "  [" %9.5f e(ci_akm0_lo) ", " %9.5f e(ci_akm0_hi) "]"
        }
        else {
            di as text %18s "AKM0 (2019)" " {c |} " ///
                as result %12.6f e(beta_ssiv) %12.6f e(se_akm0) %10.2f e(t_akm0) ///
                "  (`ci_akm0_type')"
        }
        di as text "{hline 78}"
        di as text "  First-stage F :  F_hom = " as result %8.2f e(F_hom) ///
            as text "  | F_ehw = " as result %8.2f e(F_ehw) ///
            as text "  | F_KP(BHJ) = " as result %8.2f e(F_kp) ///
            as text "  | F_AKM = " as result %7.2f e(F_akm)
        di as text "  Rotemberg/BHJ :  sum(alpha) = " as result %8.6f e(alpha_sum) ///
            as text " | K_eff(alpha) = " as result %6.2f e(k_eff_alpha) ///
            as text " | N_eff(shock) = " as result %6.2f e(n_eff_shock)
        if (!missing(e(beta_liml))) {
            di as text "  Overid (GPSS) :  LIML = " as result %8.5f e(beta_liml) ///
                as text "  | Fuller(1) = " as result %8.5f e(beta_fuller_1) ///
                as text "  | Hansen J p = " as result %6.4f e(hansen_j_p)
        }
        di as text "{hline 78}"
    }

    * Mirror headline e() scalars into r() via rclass helper (preserving e())
    _bartik_set_r
end

program define _bartik_set_r, rclass
    version 14.0
    local slist ///
        N K control_rank threads load_ms elapsed_ms ///
        beta_ssiv beta_ols beta_rf first_stage_pi ///
        se_hom se_ehw se_rcluster F_hom F_ehw F_rcluster ///
        alpha_sum decomp_err alpha_pos_sum alpha_neg_sum alpha_neg_count ///
        hhi_alpha k_eff_alpha ///
        beta_2sls_shares beta_liml beta_fuller_1 beta_fuller_4 beta_gmm2 ///
        sargan_stat sargan_p hansen_j_stat hansen_j_p ///
        beta_bhj se_bhj t_bhj p_bhj ci_bhj_lo ci_bhj_hi ///
        F_kp k_active n_clusters n_eff_shock n_eff_cluster parity_diff ///
        se_akm t_akm p_akm ci_akm_lo ci_akm_hi ///
        se_akm0 t_akm0 p_akm0 ci_akm0_lo ci_akm0_hi F_akm
    foreach s of local slist {
        if (!missing(e(`s'))) {
            return scalar `s' = e(`s')
        }
    }
end

* ===========================================================================
* Mata Helpers: Binary Discovery, Lossless CSV Marshaling & JSON Parsing
* ===========================================================================
mata:
mata set matastrict on

real scalar bartik_ado_is_file(string scalar p)
{
    if (p == "") return(0)
    return(fileexists(p))
}

void bartik_ado_find_binary(
    string scalar explicit_bin,
    string scalar env_bin,
    string scalar env_cli,
    string scalar target_dir,
    string scalar path_env,
    string scalar ado_file
)
{
    real scalar is_win, i, j, k
    string scalar sep, cand, dir_sep, ado_dir, ado_base
    string rowvector names, roots, profiles, path_dirs

    is_win = (c("os") == "Windows")
    dir_sep = is_win ? "\" : "/"
    sep = is_win ? ";" : ":"
    names = is_win ? ("bartik.exe", "bartik-cli.exe", "bartik", "bartik-cli") : ("bartik", "bartik-cli")

    if (explicit_bin != "") {
        if (bartik_ado_is_file(explicit_bin)) {
            st_local("bin_path", explicit_bin)
        }
        return
    }

    if (bartik_ado_is_file(env_bin)) {
        st_local("bin_path", env_bin)
        return
    }
    if (bartik_ado_is_file(env_cli)) {
        st_local("bin_path", env_cli)
        return
    }

    roots = J(1, 0, "")
    if (target_dir != "") roots = (roots, target_dir)
    if (ado_file != "") {
        ado_dir = ""
        ado_base = ""
        pathsplit(ado_file, ado_dir, ado_base)
        if (ado_dir != "") {
            roots = (roots, ado_dir + dir_sep + ".." + dir_sep + ".." + dir_sep + "target")
        }
    }
    roots = (roots, pwd() + dir_sep + "target", pwd() + dir_sep + ".." + dir_sep + ".." + dir_sep + "target")
    profiles = ("release", "debug")

    for (i = 1; i <= cols(roots); i++) {
        for (j = 1; j <= cols(profiles); j++) {
            for (k = 1; k <= cols(names); k++) {
                cand = roots[i] + dir_sep + profiles[j] + dir_sep + names[k]
                if (bartik_ado_is_file(cand)) {
                    st_local("bin_path", cand)
                    return
                }
            }
        }
    }

    if (path_env != "") {
        path_dirs = tokens(path_env, sep)
        for (i = 1; i <= cols(path_dirs); i++) {
            if (path_dirs[i] == sep || path_dirs[i] == "") continue
            for (k = 1; k <= cols(names); k++) {
                cand = path_dirs[i] + dir_sep + names[k]
                if (bartik_ado_is_file(cand)) {
                    st_local("bin_path", cand)
                    return
                }
            }
        }
    }
}

string scalar bartik_ado_csv_quote(string scalar s)
{
    string scalar q
    q = char(34)
    if (strpos(s, ",") > 0 || strpos(s, q) > 0 || strpos(s, char(10)) > 0 || strpos(s, char(13)) > 0) {
        return(q + subinstr(s, q, q + q, .) + q)
    }
    return(s)
}

real rowvector bartik_ado_read_vector(string scalar kind, string scalar arg, string scalar varlist_str, string scalar touse, real scalar expected_k)
{
    real matrix M
    real rowvector out
    string rowvector vnames

    if (kind == "matrix") {
        M = st_matrix(arg)
        if (rows(M) == 1 && cols(M) == expected_k) {
            out = M
        }
        else if (cols(M) == 1 && rows(M) == expected_k) {
            out = M'
        }
        else {
            errprintf("matrix %s must be 1 x %g or %g x 1 (got %g x %g)\n", arg, expected_k, expected_k, rows(M), cols(M))
            _error(503)
        }
    }
    else {
        vnames = tokens(varlist_str)
        if (cols(vnames) != expected_k) {
            errprintf("expected %g variables matching shares(), got %g\n", expected_k, cols(vnames))
            _error(503)
        }
        M = st_data(., vnames, touse)
        out = M[1, .]
    }
    if (missing(out) > 0) {
        errprintf("shock / shock-cluster vector contains missing values\n")
        _error(416)
    }
    return(out)
}

void bartik_ado_write_wide_csv(
    string scalar csv_path,
    string scalar touse,
    string scalar yvar,
    string scalar xvar,
    string scalar ctrl_str,
    string scalar wvar,
    string scalar rcluster,
    string scalar shares_str,
    string scalar shock_kind,
    string scalar shock_arg,
    string scalar shock_vars,
    string scalar sc_kind,
    string scalar sc_arg,
    string scalar sc_vars
)
{
    real colvector y, x, w
    real matrix S, C
    real rowvector g, sc
    string colvector rc_str
    string rowvector share_names, ctrl_names
    real scalar L, K, p, has_w, has_rc, has_sc, fh, i, j, k, n_meta_cols
    string scalar header, line, meta_zeros

    share_names = tokens(shares_str)
    ctrl_names = tokens(ctrl_str)
    y = st_data(., yvar, touse)
    x = st_data(., xvar, touse)
    S = st_data(., share_names, touse)
    L = rows(y)
    K = cols(S)
    p = cols(ctrl_names)
    if (p > 0) C = st_data(., ctrl_names, touse)

    has_w = (wvar != "")
    if (has_w) w = st_data(., wvar, touse)

    has_rc = (rcluster != "")
    if (has_rc) {
        if (st_isstrvar(rcluster)) {
            rc_str = st_sdata(., rcluster, touse)
        }
        else {
            rc_str = strofreal(st_data(., rcluster, touse), "%21.0g")
        }
    }

    g = bartik_ado_read_vector(shock_kind, shock_arg, shock_vars, touse, K)
    has_sc = (sc_kind != "")
    if (has_sc) {
        sc = bartik_ado_read_vector(sc_kind, sc_arg, sc_vars, touse, K)
    }

    fh = fopen(csv_path, "w")
    header = "row_type,y,x"
    if (has_w) header = header + ",weight"
    if (has_rc) header = header + ",region_cluster"
    for (j = 1; j <= p; j++) header = header + ",w_" + strofreal(j - 1)
    for (k = 1; k <= K; k++) header = header + ",s_" + strofreal(k - 1)
    fput(fh, header)

    n_meta_cols = 2 + has_w + has_rc + p
    meta_zeros = ""
    for (j = 1; j <= n_meta_cols; j++) meta_zeros = meta_zeros + ",0"

    line = "shock" + meta_zeros
    for (k = 1; k <= K; k++) line = line + "," + strtrim(strofreal(g[k], "%24.17e"))
    fput(fh, line)

    if (has_sc) {
        line = "shock_cluster" + meta_zeros
        for (k = 1; k <= K; k++) line = line + "," + strtrim(strofreal(sc[k], "%21.0g"))
        fput(fh, line)
    }

    for (i = 1; i <= L; i++) {
        line = "obs," + strtrim(strofreal(y[i], "%24.17e")) + "," + strtrim(strofreal(x[i], "%24.17e"))
        if (has_w) line = line + "," + strtrim(strofreal(w[i], "%24.17e"))
        if (has_rc) line = line + "," + bartik_ado_csv_quote(strtrim(rc_str[i]))
        for (j = 1; j <= p; j++) line = line + "," + strtrim(strofreal(C[i, j], "%24.17e"))
        for (k = 1; k <= K; k++) line = line + "," + strtrim(strofreal(S[i, k], "%24.17e"))
        fput(fh, line)
    }
    fclose(fh)
}

void bartik_ado_write_split_csv(
    string scalar panel_path,
    string scalar shares_path,
    string scalar touse,
    string scalar yvar,
    string scalar xvar,
    string scalar ctrl_str,
    string scalar wvar,
    string scalar rcluster,
    string scalar shares_str
)
{
    real colvector y, x, w, rc_num
    real matrix S, C
    string colvector rc_str, uniq_rc
    string rowvector share_names, ctrl_names
    real scalar L, K, p, has_w, has_rc, fh, i, j, k, u
    string scalar header, line

    share_names = tokens(shares_str)
    ctrl_names = tokens(ctrl_str)
    y = st_data(., yvar, touse)
    x = st_data(., xvar, touse)
    S = st_data(., share_names, touse)
    L = rows(y)
    K = cols(S)
    p = cols(ctrl_names)
    if (p > 0) C = st_data(., ctrl_names, touse)

    has_w = (wvar != "")
    if (has_w) w = st_data(., wvar, touse)

    has_rc = (rcluster != "")
    if (has_rc) {
        if (st_isstrvar(rcluster)) {
            rc_str = strtrim(st_sdata(., rcluster, touse))
            uniq_rc = uniqrows(rc_str)
            rc_num = J(L, 1, 0)
            for (u = 1; u <= rows(uniq_rc); u++) {
                rc_num = rc_num + (rc_str :== uniq_rc[u]) * (u - 1)
            }
        }
        else {
            rc_num = round(st_data(., rcluster, touse))
        }
    }

    fh = fopen(panel_path, "w")
    header = "y,x"
    if (has_w) header = header + ",weight"
    if (has_rc) header = header + ",region_cluster"
    for (j = 1; j <= p; j++) header = header + ",w_" + strofreal(j - 1)
    fput(fh, header)

    for (i = 1; i <= L; i++) {
        line = strtrim(strofreal(y[i], "%24.17e")) + "," + strtrim(strofreal(x[i], "%24.17e"))
        if (has_w) line = line + "," + strtrim(strofreal(w[i], "%24.17e"))
        if (has_rc) line = line + "," + strtrim(strofreal(rc_num[i], "%21.0g"))
        for (j = 1; j <= p; j++) line = line + "," + strtrim(strofreal(C[i, j], "%24.17e"))
        fput(fh, line)
    }
    fclose(fh)

    fh = fopen(shares_path, "w")
    header = ""
    for (k = 1; k <= K; k++) {
        if (k > 1) header = header + ","
        header = header + "s_" + strofreal(k - 1)
    }
    fput(fh, header)
    for (i = 1; i <= L; i++) {
        line = ""
        for (k = 1; k <= K; k++) {
            if (k > 1) line = line + ","
            line = line + strtrim(strofreal(S[i, k], "%24.17e"))
        }
        fput(fh, line)
    }
    fclose(fh)
}

string scalar bartik_ado_read_all(string scalar path)
{
    real scalar fh
    string scalar text, line

    if (!fileexists(path)) return("")
    fh = fopen(path, "r")
    text = ""
    while ((line = fget(fh)) != J(0, 0, "")) {
        text = text + line + char(10)
    }
    fclose(fh)
    return(text)
}

void bartik_ado_check_output(string scalar json_path, string scalar err_path)
{
    string scalar txt, err_txt

    txt = strtrim(bartik_ado_read_all(json_path))
    if (strlen(txt) > 2 && substr(txt, 1, 1) == "{") {
        st_local("json_ok", "1")
        return
    }
    st_local("json_ok", "0")
    err_txt = strtrim(bartik_ado_read_all(err_path))
    st_local("err_msg", err_txt)
}

// Minimal recursive-descent JSON flattener into dotted key -> raw token string map.
real scalar bartik_json_skip_ws(string scalar s, real scalar pos, real scalar len)
{
    string scalar ch
    while (pos <= len) {
        ch = substr(s, pos, 1)
        if (ch == " " || ch == char(9) || ch == char(10) || ch == char(13)) {
            pos++
        }
        else {
            break
        }
    }
    return(pos)
}

string scalar bartik_json_parse_string(string scalar s, real scalar pos, real scalar len)
{
    string scalar out, ch, esc, q
    q = char(34)
    out = ""
    pos++ // skip opening '"'
    while (pos <= len) {
        ch = substr(s, pos, 1)
        if (ch == q) {
            pos++
            return(out)
        }
        if (ch == "\") {
            pos++
            esc = substr(s, pos, 1)
            if (esc == "n") {
                out = out + char(10)
                pos++
            }
            else if (esc == "r") {
                out = out + char(13)
                pos++
            }
            else if (esc == "t") {
                out = out + char(9)
                pos++
            }
            else if (esc == "u" && (pos + 4) <= len) {
                out = out + "?"
                pos = pos + 5
            }
            else {
                out = out + esc
                pos++
            }
        }
        else {
            out = out + ch
            pos++
        }
    }
    return(out)
}

void bartik_json_parse_val(
    string scalar s,
    real scalar pos,
    real scalar len,
    string scalar prefix,
    transmorphic scalar kv
)
{
    string scalar ch, key, subkey, raw
    real scalar start, idx

    pos = bartik_json_skip_ws(s, pos, len)
    if (pos > len) return
    ch = substr(s, pos, 1)

    if (ch == "{") {
        pos++
        pos = bartik_json_skip_ws(s, pos, len)
        if (pos <= len && substr(s, pos, 1) == "}") {
            pos++
            return
        }
        while (pos <= len) {
            pos = bartik_json_skip_ws(s, pos, len)
            key = bartik_json_parse_string(s, pos, len)
            pos = bartik_json_skip_ws(s, pos, len)
            if (substr(s, pos, 1) == ":") pos++
            subkey = (prefix == "") ? key : (prefix + "." + key)
            bartik_json_parse_val(s, pos, len, subkey, kv)
            pos = bartik_json_skip_ws(s, pos, len)
            ch = substr(s, pos, 1)
            pos++
            if (ch == "}") return
        }
        return
    }

    if (ch == "[") {
        pos++
        pos = bartik_json_skip_ws(s, pos, len)
        if (pos <= len && substr(s, pos, 1) == "]") {
            pos++
            return
        }
        idx = 0
        while (pos <= len) {
            subkey = prefix + "[" + strofreal(idx) + "]"
            bartik_json_parse_val(s, pos, len, subkey, kv)
            idx++
            pos = bartik_json_skip_ws(s, pos, len)
            ch = substr(s, pos, 1)
            pos++
            if (ch == "]") return
        }
        return
    }

    if (ch == char(34)) {
        raw = bartik_json_parse_string(s, pos, len)
        asarray(kv, prefix, raw)
        return
    }

    start = pos
    while (pos <= len) {
        ch = substr(s, pos, 1)
        if (ch == "," || ch == "}" || ch == "]" || ch == " " || ch == char(9) || ch == char(10) || ch == char(13)) {
            break
        }
        pos++
    }
    raw = substr(s, start, pos - start)
    asarray(kv, prefix, raw)
}

transmorphic scalar bartik_ado_load_kv(string scalar json_path)
{
    string scalar txt
    transmorphic scalar kv
    real scalar pos, len

    txt = bartik_ado_read_all(json_path)
    len = strlen(txt)
    pos = 1
    kv = asarray_create("string", 1)
    bartik_json_parse_val(txt, pos, len, "", kv)
    return(kv)
}

real scalar bartik_kv_num(transmorphic scalar kv, string scalar key)
{
    string scalar raw
    if (!asarray_contains(kv, key)) return(.)
    raw = asarray(kv, key)
    if (raw == "null" || raw == "") return(.)
    return(strtoreal(raw))
}

string scalar bartik_kv_str(transmorphic scalar kv, string scalar key)
{
    if (!asarray_contains(kv, key)) return("")
    return(asarray(kv, key))
}

void bartik_ado_parse_and_stage(
    string scalar json_path,
    string scalar vce_mode,
    string scalar bname,
    string scalar Vname,
    string scalar sname
)
{
    transmorphic scalar kv
    real scalar beta, se_hom, se_ehw, se_rcl, se_bhj, se_akm, se_akm0, se_primary
    real scalar alpha, beta0, zcrit, has_rc
    real matrix smat

    kv = bartik_ado_load_kv(json_path)
    beta = bartik_kv_num(kv, "ssiv.beta_ssiv")
    se_hom = bartik_kv_num(kv, "ssiv.se_homoskedastic")
    se_ehw = bartik_kv_num(kv, "ssiv.se_ehw")
    se_rcl = bartik_kv_num(kv, "ssiv.se_regional_cluster")
    se_bhj = bartik_kv_num(kv, "bhj.se_bhj")
    se_akm = bartik_kv_num(kv, "akm.se_akm")
    se_akm0 = bartik_kv_num(kv, "akm.se_akm0_effective")

    if (vce_mode == "bhj") se_primary = se_bhj
    else if (vce_mode == "akm") se_primary = se_akm
    else if (vce_mode == "akm0") {
        if (missing(se_akm0)) {
            errprintf("vce(akm0) requested but AKM0 confidence set is unbounded (infinite effective SE)\n")
            _error(198)
        }
        se_primary = se_akm0
    }
    else if (vce_mode == "ehw") se_primary = se_ehw
    else if (vce_mode == "hom") se_primary = se_hom
    else if (vce_mode == "cluster") {
        if (missing(se_rcl)) {
            errprintf("vce(cluster) requested but no region_cluster was provided\n")
            _error(198)
        }
        se_primary = se_rcl
    }
    else se_primary = se_bhj

    if (missing(se_primary)) {
        errprintf("selected primary standard error for vce(%s) is missing/non-finite\n", vce_mode)
        _error(198)
    }

    st_matrix(bname, J(1, 1, beta))
    st_matrix(Vname, J(1, 1, se_primary * se_primary))

    alpha = strtoreal(st_local("alpha"))
    beta0 = strtoreal(st_local("beta0"))
    zcrit = invnormal(1 - alpha / 2)
    has_rc = !missing(se_rcl)
    st_local("has_rcluster_se", strofreal(has_rc))
    st_local("n_locations", strofreal(round(bartik_kv_num(kv, "n_locations"))))
    st_local("ci_bhj_type", bartik_kv_str(kv, "bhj.ci.type"))
    st_local("ci_akm_type", bartik_kv_str(kv, "akm.ci_akm.type"))
    st_local("ci_akm0_type", bartik_kv_str(kv, "akm.ci_akm0.type"))

    smat = (
        beta, se_hom, (beta - beta0) / se_hom, beta - zcrit * se_hom, beta + zcrit * se_hom \
        beta, se_ehw, (beta - beta0) / se_ehw, beta - zcrit * se_ehw, beta + zcrit * se_ehw
    )
    if (has_rc) {
        smat = smat \ (beta, se_rcl, (beta - beta0) / se_rcl, beta - zcrit * se_rcl, beta + zcrit * se_rcl)
    }
    smat = smat \ (
        bartik_kv_num(kv, "bhj.beta_bhj"), se_bhj, bartik_kv_num(kv, "bhj.t_stat"),
            bartik_kv_num(kv, "bhj.ci.lower"), bartik_kv_num(kv, "bhj.ci.upper") \
        beta, se_akm, bartik_kv_num(kv, "akm.t_stat_akm"),
            bartik_kv_num(kv, "akm.ci_akm.lower"), bartik_kv_num(kv, "akm.ci_akm.upper") \
        beta, se_akm0, bartik_kv_num(kv, "akm.akm0_t_stat"),
            bartik_kv_num(kv, "akm.ci_akm0.lower"), bartik_kv_num(kv, "akm.ci_akm0.upper")
    )
    st_matrix(sname, smat)
}

void bartik_ado_set_if_valid(string scalar target_prefix, string scalar sname, real scalar val)
{
    if (!missing(val)) {
        st_numscalar(target_prefix + "(" + sname + ")", val)
    }
}

void bartik_ado_store_scalars(string scalar target_prefix, string scalar json_path)
{
    transmorphic scalar kv
    kv = bartik_ado_load_kv(json_path)

    if (target_prefix == "r") {
        bartik_ado_set_if_valid("r", "N", bartik_kv_num(kv, "n_locations"))
    }
    bartik_ado_set_if_valid(target_prefix, "K", bartik_kv_num(kv, "n_shocks"))
    bartik_ado_set_if_valid(target_prefix, "control_rank", bartik_kv_num(kv, "control_rank"))
    bartik_ado_set_if_valid(target_prefix, "threads", bartik_kv_num(kv, "threads"))
    bartik_ado_set_if_valid(target_prefix, "load_ms", bartik_kv_num(kv, "load_ms"))
    bartik_ado_set_if_valid(target_prefix, "elapsed_ms", bartik_kv_num(kv, "elapsed_ms"))

    // Baseline SSIV
    bartik_ado_set_if_valid(target_prefix, "beta_ssiv", bartik_kv_num(kv, "ssiv.beta_ssiv"))
    bartik_ado_set_if_valid(target_prefix, "beta_ols", bartik_kv_num(kv, "ssiv.beta_ols"))
    bartik_ado_set_if_valid(target_prefix, "beta_rf", bartik_kv_num(kv, "ssiv.beta_rf"))
    bartik_ado_set_if_valid(target_prefix, "first_stage_pi", bartik_kv_num(kv, "ssiv.first_stage_pi"))
    bartik_ado_set_if_valid(target_prefix, "se_hom", bartik_kv_num(kv, "ssiv.se_homoskedastic"))
    bartik_ado_set_if_valid(target_prefix, "se_ehw", bartik_kv_num(kv, "ssiv.se_ehw"))
    bartik_ado_set_if_valid(target_prefix, "se_rcluster", bartik_kv_num(kv, "ssiv.se_regional_cluster"))
    bartik_ado_set_if_valid(target_prefix, "F_hom", bartik_kv_num(kv, "ssiv.first_stage_f_hom"))
    bartik_ado_set_if_valid(target_prefix, "F_ehw", bartik_kv_num(kv, "ssiv.first_stage_f_ehw"))
    bartik_ado_set_if_valid(target_prefix, "F_rcluster", bartik_kv_num(kv, "ssiv.first_stage_f_cluster"))

    // GPSS Rotemberg & Overid
    bartik_ado_set_if_valid(target_prefix, "alpha_sum", bartik_kv_num(kv, "rotemberg.alpha_sum"))
    bartik_ado_set_if_valid(target_prefix, "decomp_err", bartik_kv_num(kv, "rotemberg.decomposition_error"))
    bartik_ado_set_if_valid(target_prefix, "alpha_pos_sum", bartik_kv_num(kv, "rotemberg.positive_weight_sum"))
    bartik_ado_set_if_valid(target_prefix, "alpha_neg_sum", bartik_kv_num(kv, "rotemberg.negative_weight_sum"))
    bartik_ado_set_if_valid(target_prefix, "alpha_neg_count", bartik_kv_num(kv, "rotemberg.negative_weight_count"))
    bartik_ado_set_if_valid(target_prefix, "hhi_alpha", bartik_kv_num(kv, "rotemberg.hhi_alpha"))
    bartik_ado_set_if_valid(target_prefix, "k_eff_alpha", bartik_kv_num(kv, "rotemberg.effective_rotemberg_industries"))
    bartik_ado_set_if_valid(target_prefix, "beta_2sls_shares", bartik_kv_num(kv, "rotemberg.overid.beta_2sls_shares"))
    bartik_ado_set_if_valid(target_prefix, "beta_liml", bartik_kv_num(kv, "rotemberg.overid.beta_liml"))
    bartik_ado_set_if_valid(target_prefix, "beta_fuller_1", bartik_kv_num(kv, "rotemberg.overid.beta_fuller_1"))
    bartik_ado_set_if_valid(target_prefix, "beta_fuller_4", bartik_kv_num(kv, "rotemberg.overid.beta_fuller_4"))
    bartik_ado_set_if_valid(target_prefix, "beta_gmm2", bartik_kv_num(kv, "rotemberg.overid.beta_gmm2"))
    bartik_ado_set_if_valid(target_prefix, "sargan_stat", bartik_kv_num(kv, "rotemberg.overid.sargan_stat"))
    bartik_ado_set_if_valid(target_prefix, "sargan_p", bartik_kv_num(kv, "rotemberg.overid.sargan_p_value"))
    bartik_ado_set_if_valid(target_prefix, "hansen_j_stat", bartik_kv_num(kv, "rotemberg.overid.hansen_j_stat"))
    bartik_ado_set_if_valid(target_prefix, "hansen_j_p", bartik_kv_num(kv, "rotemberg.overid.hansen_j_p_value"))

    // BHJ (2022)
    bartik_ado_set_if_valid(target_prefix, "beta_bhj", bartik_kv_num(kv, "bhj.beta_bhj"))
    bartik_ado_set_if_valid(target_prefix, "se_bhj", bartik_kv_num(kv, "bhj.se_bhj"))
    bartik_ado_set_if_valid(target_prefix, "t_bhj", bartik_kv_num(kv, "bhj.t_stat"))
    bartik_ado_set_if_valid(target_prefix, "p_bhj", bartik_kv_num(kv, "bhj.p_value"))
    bartik_ado_set_if_valid(target_prefix, "ci_bhj_lo", bartik_kv_num(kv, "bhj.ci.lower"))
    bartik_ado_set_if_valid(target_prefix, "ci_bhj_hi", bartik_kv_num(kv, "bhj.ci.upper"))
    bartik_ado_set_if_valid(target_prefix, "F_kp", bartik_kv_num(kv, "bhj.first_stage_f_kp"))
    bartik_ado_set_if_valid(target_prefix, "k_active", bartik_kv_num(kv, "bhj.k_active"))
    bartik_ado_set_if_valid(target_prefix, "n_clusters", bartik_kv_num(kv, "bhj.n_clusters"))
    bartik_ado_set_if_valid(target_prefix, "n_eff_shock", bartik_kv_num(kv, "bhj.n_eff_shock"))
    bartik_ado_set_if_valid(target_prefix, "n_eff_cluster", bartik_kv_num(kv, "bhj.n_eff_cluster"))
    bartik_ado_set_if_valid(target_prefix, "parity_diff", bartik_kv_num(kv, "bhj.parity_diff_vs_ssiv"))

    // AKM / AKM0 (2019)
    bartik_ado_set_if_valid(target_prefix, "se_akm", bartik_kv_num(kv, "akm.se_akm"))
    bartik_ado_set_if_valid(target_prefix, "t_akm", bartik_kv_num(kv, "akm.t_stat_akm"))
    bartik_ado_set_if_valid(target_prefix, "p_akm", bartik_kv_num(kv, "akm.p_value_akm"))
    bartik_ado_set_if_valid(target_prefix, "ci_akm_lo", bartik_kv_num(kv, "akm.ci_akm.lower"))
    bartik_ado_set_if_valid(target_prefix, "ci_akm_hi", bartik_kv_num(kv, "akm.ci_akm.upper"))
    bartik_ado_set_if_valid(target_prefix, "se_akm0", bartik_kv_num(kv, "akm.se_akm0_effective"))
    bartik_ado_set_if_valid(target_prefix, "t_akm0", bartik_kv_num(kv, "akm.akm0_t_stat"))
    bartik_ado_set_if_valid(target_prefix, "p_akm0", bartik_kv_num(kv, "akm.akm0_p_value"))
    bartik_ado_set_if_valid(target_prefix, "ci_akm0_lo", bartik_kv_num(kv, "akm.ci_akm0.lower"))
    bartik_ado_set_if_valid(target_prefix, "ci_akm0_hi", bartik_kv_num(kv, "akm.ci_akm0.upper"))
    bartik_ado_set_if_valid(target_prefix, "F_akm", bartik_kv_num(kv, "akm.first_stage_f_akm"))
}

end
