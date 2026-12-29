//! Zero-dependency CSV parser/writer and minimal JSON value serializer in pure Rust `std`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{BartikError, Result};
use crate::linalg::Matrix;
use crate::types::ShiftShareData;

/// In-memory tabular representation parsed from a CSV file or string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from the first line.
    pub headers: Vec<String>,
    /// Row-major string cells (`rows.len()` records, each of length `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Returns the 0-based index of a column by exact header name.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Parses a named column into a `Vec<f64>`, rejecting non-finite or unparseable cells.
    pub fn column_f64(&self, name: &str) -> Result<Vec<f64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| BartikError::InvalidParameter {
                name: "column",
                reason: format!("CSV column `{name}` not found"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            let val: f64 = raw.parse().map_err(|_| BartikError::ParseError {
                line: idx + 2,
                message: format!("failed to parse `{raw}` as f64 in column `{name}`"),
            })?;
            if !val.is_finite() {
                return Err(BartikError::NonFiniteInput {
                    context: "CsvTable::column_f64",
                    row: idx,
                    col,
                });
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Parses a named column into a `Vec<i64>`.
    pub fn column_i64(&self, name: &str) -> Result<Vec<i64>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| BartikError::InvalidParameter {
                name: "column",
                reason: format!("CSV column `{name}` not found"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col).map(String::as_str).unwrap_or("").trim();
            let val: i64 = raw.parse().map_err(|_| BartikError::ParseError {
                line: idx + 2,
                message: format!("failed to parse `{raw}` as i64 in column `{name}`"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Copies a named column into a `Vec<String>`.
    pub fn column_str(&self, name: &str) -> Result<Vec<String>> {
        let col = self
            .column_index(name)
            .ok_or_else(|| BartikError::InvalidParameter {
                name: "column",
                reason: format!("CSV column `{name}` not found"),
            })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            out.push(row.get(col).cloned().unwrap_or_default());
        }
        Ok(out)
    }

    /// Extracts a list of named columns into a row-major [`Matrix`].
    pub fn matrix_f64(&self, col_names: &[&str]) -> Result<Matrix> {
        if col_names.is_empty() {
            return Matrix::zeros(self.rows.len(), 0);
        }
        let mut col_indices = Vec::with_capacity(col_names.len());
        for &name in col_names {
            let idx = self
                .column_index(name)
                .ok_or_else(|| BartikError::InvalidParameter {
                    name: "col_names",
                    reason: format!("CSV column `{name}` not found"),
                })?;
            col_indices.push((idx, name));
        }

        let n_rows = self.rows.len();
        let n_cols = col_indices.len();
        let mut data = Vec::with_capacity(n_rows * n_cols);
        for (r_idx, row) in self.rows.iter().enumerate() {
            for &(c_idx, name) in &col_indices {
                let raw = row.get(c_idx).map(String::as_str).unwrap_or("").trim();
                let val: f64 = raw.parse().map_err(|_| BartikError::ParseError {
                    line: r_idx + 2,
                    message: format!("failed to parse `{raw}` as f64 in column `{name}`"),
                })?;
                if !val.is_finite() {
                    return Err(BartikError::NonFiniteInput {
                        context: "CsvTable::matrix_f64",
                        row: r_idx,
                        col: c_idx,
                    });
                }
                data.push(val);
            }
        }
        Matrix::new(n_rows, n_cols, data)
    }
}

/// Parses a single RFC-4180 CSV line into fields.
fn parse_csv_line(line: &str, line_no: usize) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    let mut field_started = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else if ch == ',' {
            fields.push(std::mem::take(&mut field));
            field_started = false;
        } else if ch == '"' && !field_started {
            in_quotes = true;
            field_started = true;
        } else {
            field.push(ch);
            field_started = true;
        }
    }

    if in_quotes {
        return Err(BartikError::ParseError {
            line: line_no,
            message: "unterminated quoted field".to_string(),
        });
    }
    fields.push(field);
    Ok(fields)
}

/// Parses RFC-4180-compatible CSV content from a UTF-8 string slice.
pub fn parse_csv_str(content: &str) -> Result<CsvTable> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = content.lines().enumerate();

    // Find first non-empty line for headers.
    let headers = loop {
        match lines.next() {
            Some((idx, raw)) => {
                let trimmed = raw.trim_end_matches('\r');
                if trimmed.is_empty() {
                    continue;
                }
                break parse_csv_line(trimmed, idx + 1)?;
            }
            None => return Err(BartikError::EmptyData("CSV content has no header row")),
        }
    };

    let n_cols = headers.len();
    let mut rows = Vec::new();
    for (idx, raw) in lines {
        let trimmed = raw.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let record = parse_csv_line(trimmed, idx + 1)?;
        if record.len() != n_cols {
            return Err(BartikError::ParseError {
                line: idx + 1,
                message: format!(
                    "expected {n_cols} columns matching header, found {}",
                    record.len()
                ),
            });
        }
        rows.push(record);
    }

    Ok(CsvTable { headers, rows })
}

/// Streams and parses a CSV file from disk line-by-line using `BufReader`.
pub fn read_csv(path: &Path) -> Result<CsvTable> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut headers: Option<Vec<String>> = None;
    let mut rows: Vec<Vec<String>> = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let raw = line_res?;
        let line_no = idx + 1;
        let line = if idx == 0 {
            raw.strip_prefix('\u{feff}').unwrap_or(&raw)
        } else {
            &raw
        };
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let record = parse_csv_line(trimmed, line_no)?;
        match headers {
            None => headers = Some(record),
            Some(ref hdr) => {
                if record.len() != hdr.len() {
                    return Err(BartikError::ParseError {
                        line: line_no,
                        message: format!(
                            "expected {} columns matching header, found {}",
                            hdr.len(),
                            record.len()
                        ),
                    });
                }
                rows.push(record);
            }
        }
    }

    let headers = headers.ok_or(BartikError::EmptyData("CSV file has no header row"))?;
    Ok(CsvTable { headers, rows })
}

/// Writes headers and rows to a CSV file on disk with proper RFC-4180 quoting.
pub fn write_csv(path: &Path, headers: &[&str], rows: &[Vec<String>]) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    write_csv_record(&mut writer, headers.iter().copied())?;
    for (idx, row) in rows.iter().enumerate() {
        if row.len() != headers.len() {
            return Err(BartikError::DimensionMismatch {
                context: "write_csv row length vs header length",
                expected: headers.len(),
                actual: row.len(),
            });
        }
        let _ = idx;
        write_csv_record(&mut writer, row.iter().map(String::as_str))?;
    }
    writer.flush()?;
    Ok(())
}

fn write_csv_record<'a, W: Write, I: IntoIterator<Item = &'a str>>(
    writer: &mut W,
    fields: I,
) -> Result<()> {
    for (i, field) in fields.into_iter().enumerate() {
        if i > 0 {
            writer.write_all(b",")?;
        }
        if field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r')
        {
            writer.write_all(b"\"")?;
            for ch in field.chars() {
                if ch == '"' {
                    writer.write_all(b"\"\"")?;
                } else {
                    let mut buf = [0_u8; 4];
                    writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
                }
            }
            writer.write_all(b"\"")?;
        } else {
            writer.write_all(field.as_bytes())?;
        }
    }
    writer.write_all(b"\n")?;
    Ok(())
}

/// Zero-dependency JSON value tree for structured CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON floating-point number (non-finite values serialize as `null`).
    Number(f64),
    /// JSON UTF-8 string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object preserving insertion order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value to a compact or pretty-printed JSON string.
    pub fn to_json_string(&self, pretty: bool) -> String {
        let mut buf = String::new();
        self.write_to(&mut buf, pretty, 0);
        buf
    }

    fn write_to(&self, buf: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => buf.push_str("null"),
            Self::Bool(b) => buf.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    if *x == 0.0 {
                        buf.push('0');
                    } else {
                        buf.push_str(&format!("{x}"));
                    }
                } else {
                    buf.push_str("null");
                }
            }
            Self::String(s) => write_escaped_json_string(buf, s),
            Self::Array(items) => {
                if items.is_empty() {
                    buf.push_str("[]");
                    return;
                }
                buf.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    if pretty {
                        buf.push('\n');
                        push_indent(buf, indent + 2);
                    }
                    item.write_to(buf, pretty, indent + 2);
                }
                if pretty {
                    buf.push('\n');
                    push_indent(buf, indent);
                }
                buf.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    buf.push_str("{}");
                    return;
                }
                buf.push('{');
                for (i, (key, val)) in entries.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    if pretty {
                        buf.push('\n');
                        push_indent(buf, indent + 2);
                    }
                    write_escaped_json_string(buf, key);
                    buf.push_str(if pretty { ": " } else { ":" });
                    val.write_to(buf, pretty, indent + 2);
                }
                if pretty {
                    buf.push('\n');
                    push_indent(buf, indent);
                }
                buf.push('}');
            }
        }
    }
}

fn push_indent(buf: &mut String, spaces: usize) {
    for _ in 0..spaces {
        buf.push(' ');
    }
}

fn write_escaped_json_string(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => buf.push_str(&format!("\\u{:04x}", c as u32)),
            c => buf.push(c),
        }
    }
    buf.push('"');
}

/// Finds the first header column index matching any candidate name (case-insensitive).
fn find_col_any(headers: &[String], candidates: &[&str]) -> Option<usize> {
    for &cand in candidates {
        if let Some(pos) = headers.iter().position(|h| h.eq_ignore_ascii_case(cand)) {
            return Some(pos);
        }
    }
    None
}

/// Parses a single cell at `(row_idx, col_idx)` into a finite `f64`.
fn parse_cell_f64(row: &[String], row_idx: usize, col_idx: usize, col_name: &str) -> Result<f64> {
    let raw = row.get(col_idx).map(String::as_str).unwrap_or("").trim();
    let val: f64 = raw.parse().map_err(|_| BartikError::ParseError {
        line: row_idx + 2,
        message: format!("failed to parse `{raw}` as f64 in column `{col_name}`"),
    })?;
    if !val.is_finite() {
        return Err(BartikError::NonFiniteInput {
            context: "load_shift_share_csv",
            row: row_idx,
            col: col_idx,
        });
    }
    Ok(val)
}

/// Maps arbitrary string labels into contiguous `0..C` cluster IDs in first-seen order
/// (or preserves non-negative integer IDs directly when all cells parse as `usize`).
fn parse_cluster_ids(labels: &[String]) -> Vec<usize> {
    if let Ok(parsed) = labels
        .iter()
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<usize>, _>>()
    {
        return parsed;
    }
    let mut map: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::with_capacity(labels.len());
    for lbl in labels {
        let next_id = map.len();
        let id = *map.entry(lbl.trim().to_string()).or_insert(next_id);
        out.push(id);
    }
    out
}

/// Loads a [`ShiftShareData`] dataset from a single CSV file.
///
/// Automatically detects and parses both standard shift-share CSV schemas:
/// 1. **Long `(location, industry)` panel CSV**: columns include a location ID (`location`/`region`/`cz`/`fips`),
///    an industry ID (`industry`/`sector`/`naics`/`sic`/`k`), `share` (or `s`/`s_lk`), `shock` (or `g`/`g_k`),
///    `y`, `x`, and optional `weight`, `region_cluster`, `shock_cluster`, and `w_*`/`ctrl_*` controls.
/// 2. **Wide single-file CSV**: columns include `y`, `x`, exposure share columns (`s_*` or `share_*`),
///    optional `weight`, `region_cluster`, `w_*`/`ctrl_*` controls, and national shocks provided via either:
///    - matching `g_*` / `shock_*` columns,
///    - a metadata row with tag column (`row_type`/`type`/`id`/`location`) equal to `"shock"` (and optional
///      `"shock_cluster"` row), or
///    - a sibling `<stem>_shocks.csv` / `shocks.csv` file in the same directory.
pub fn load_shift_share_csv(path: &Path) -> Result<ShiftShareData> {
    let table = read_csv(path)?;
    if table.rows.is_empty() {
        return Err(BartikError::EmptyData("shift-share CSV has no data rows"));
    }

    let hdr = &table.headers;

    // Check for long format first: requires location, industry, share, shock, y, x columns.
    let loc_col = find_col_any(
        hdr,
        &[
            "location",
            "location_id",
            "loc",
            "loc_id",
            "region",
            "region_id",
            "cz",
            "czone",
            "county",
            "county_fips",
            "fips",
        ],
    );
    let ind_col = find_col_any(
        hdr,
        &[
            "industry",
            "industry_id",
            "ind",
            "ind_id",
            "sector",
            "sector_id",
            "naics",
            "sic",
            "shock_id",
            "k",
        ],
    );
    let share_col = find_col_any(hdr, &["share", "s", "s_lk", "emp_share", "exposure"]);
    let shock_col = find_col_any(hdr, &["shock", "g", "g_k", "shift"]);

    if let (Some(c_loc), Some(c_ind), Some(c_share), Some(c_shock)) =
        (loc_col, ind_col, share_col, shock_col)
    {
        return parse_long_shift_share_table(&table, c_loc, c_ind, c_share, c_shock);
    }

    parse_wide_shift_share_table(&table, path)
}

fn parse_long_shift_share_table(
    table: &CsvTable,
    c_loc: usize,
    c_ind: usize,
    c_share: usize,
    c_shock: usize,
) -> Result<ShiftShareData> {
    let hdr = &table.headers;
    let c_y = find_col_any(hdr, &["y", "outcome", "y_outcome"]).ok_or_else(|| {
        BartikError::InvalidParameter {
            name: "csv",
            reason: "long shift-share CSV missing outcome column `y`".to_string(),
        }
    })?;
    let c_x = find_col_any(hdr, &["x", "endo", "x_endo", "treatment"]).ok_or_else(|| {
        BartikError::InvalidParameter {
            name: "csv",
            reason: "long shift-share CSV missing regressor column `x`".to_string(),
        }
    })?;
    let c_weight = find_col_any(hdr, &["weight", "weights", "w_obs", "pop", "emp"]);
    let c_reg_cl = find_col_any(hdr, &["region_cluster", "state", "state_fips"]);
    let c_shk_cl = find_col_any(hdr, &["shock_cluster", "sector_cluster", "sic2"]);

    let ctrl_cols: Vec<(usize, &str)> = hdr
        .iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            if Some(idx) == c_weight {
                return None;
            }
            let low = h.to_ascii_lowercase();
            if low.starts_with("w_") || low.starts_with("ctrl_") || low.starts_with("control_") {
                Some((idx, h.as_str()))
            } else {
                None
            }
        })
        .collect();

    let mut loc_map: HashMap<String, usize> = HashMap::new();
    let mut ind_map: HashMap<String, usize> = HashMap::new();
    let mut ind_names: Vec<String> = Vec::new();
    let mut y_vec: Vec<f64> = Vec::new();
    let mut x_vec: Vec<f64> = Vec::new();
    let mut w_vec: Vec<f64> = Vec::new();
    let mut reg_cl_labels: Vec<String> = Vec::new();
    let mut ctrl_rows: Vec<Vec<f64>> = Vec::new();
    let mut g_vec: Vec<f64> = Vec::new();
    let mut shk_cl_labels: Vec<String> = Vec::new();

    // First pass: register unique locations and industries and collect cell entries.
    let mut cells: Vec<(usize, usize, f64)> = Vec::with_capacity(table.rows.len());
    for (r_idx, row) in table.rows.iter().enumerate() {
        let loc_key = row[c_loc].trim().to_string();
        let ind_key = row[c_ind].trim().to_string();

        let l_id = if let Some(&existing) = loc_map.get(&loc_key) {
            existing
        } else {
            let id = y_vec.len();
            loc_map.insert(loc_key, id);
            y_vec.push(parse_cell_f64(row, r_idx, c_y, &hdr[c_y])?);
            x_vec.push(parse_cell_f64(row, r_idx, c_x, &hdr[c_x])?);
            if let Some(cw) = c_weight {
                w_vec.push(parse_cell_f64(row, r_idx, cw, &hdr[cw])?);
            }
            if let Some(cr) = c_reg_cl {
                reg_cl_labels.push(row[cr].trim().to_string());
            }
            if !ctrl_cols.is_empty() {
                let mut crow = Vec::with_capacity(ctrl_cols.len());
                for &(cc, cname) in &ctrl_cols {
                    crow.push(parse_cell_f64(row, r_idx, cc, cname)?);
                }
                ctrl_rows.push(crow);
            }
            id
        };

        let k_id = if let Some(&existing) = ind_map.get(&ind_key) {
            existing
        } else {
            let id = ind_names.len();
            ind_map.insert(ind_key.clone(), id);
            ind_names.push(ind_key);
            g_vec.push(parse_cell_f64(row, r_idx, c_shock, &hdr[c_shock])?);
            if let Some(cs) = c_shk_cl {
                shk_cl_labels.push(row[cs].trim().to_string());
            }
            id
        };

        let s_val = parse_cell_f64(row, r_idx, c_share, &hdr[c_share])?;
        cells.push((l_id, k_id, s_val));
    }

    let n_loc = y_vec.len();
    let n_shocks = ind_names.len();
    let mut share_data = vec![0.0; n_loc * n_shocks];
    for (l_id, k_id, val) in cells {
        share_data[l_id * n_shocks + k_id] = val;
    }
    let shares = Matrix::new(n_loc, n_shocks, share_data)?;

    let mut data = ShiftShareData::new(y_vec, x_vec, shares, g_vec);
    if c_weight.is_some() {
        data.weights = Some(w_vec);
    }
    if c_reg_cl.is_some() {
        data.region_clusters = Some(parse_cluster_ids(&reg_cl_labels));
    }
    if c_shk_cl.is_some() {
        data.shock_clusters = Some(parse_cluster_ids(&shk_cl_labels));
    }
    if !ctrl_cols.is_empty() {
        let p = ctrl_cols.len();
        let mut flat = Vec::with_capacity(n_loc * p);
        for crow in ctrl_rows {
            flat.extend_from_slice(&crow);
        }
        data.controls = Some(Matrix::new(n_loc, p, flat)?);
    }
    data.industry_names = Some(ind_names);
    data.validate()?;
    Ok(data)
}

fn parse_wide_shift_share_table(table: &CsvTable, path: &Path) -> Result<ShiftShareData> {
    let hdr = &table.headers;
    let c_y = find_col_any(hdr, &["y", "outcome", "y_outcome"]).ok_or_else(|| {
        BartikError::InvalidParameter {
            name: "csv",
            reason: "wide shift-share CSV missing outcome column `y`".to_string(),
        }
    })?;
    let c_x = find_col_any(hdr, &["x", "endo", "x_endo", "treatment"]).ok_or_else(|| {
        BartikError::InvalidParameter {
            name: "csv",
            reason: "wide shift-share CSV missing regressor column `x`".to_string(),
        }
    })?;

    let c_tag = find_col_any(
        hdr,
        &[
            "row_type",
            "record_type",
            "type",
            "location",
            "location_id",
            "id",
        ],
    );
    let c_weight = find_col_any(hdr, &["weight", "weights", "w_obs"]);
    let c_reg_cl = find_col_any(hdr, &["region_cluster", "state", "state_fips"]);

    // Identify exposure share columns (`s_*` or `share_*`).
    let mut share_cols: Vec<(usize, String, String)> = Vec::new();
    for (idx, h) in hdr.iter().enumerate() {
        let low = h.to_ascii_lowercase();
        if let Some(suffix) = low.strip_prefix("share_") {
            share_cols.push((idx, h.clone(), suffix.to_string()));
        } else if let Some(suffix) = low.strip_prefix("s_") {
            share_cols.push((idx, h.clone(), suffix.to_string()));
        }
    }
    if share_cols.is_empty() {
        return Err(BartikError::InvalidParameter {
            name: "csv",
            reason: "wide shift-share CSV has no share columns (`s_*` or `share_*`)".to_string(),
        });
    }

    let ctrl_cols: Vec<(usize, &str)> = hdr
        .iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            if Some(idx) == c_weight {
                return None;
            }
            let low = h.to_ascii_lowercase();
            if low.starts_with("w_") || low.starts_with("ctrl_") || low.starts_with("control_") {
                Some((idx, h.as_str()))
            } else {
                None
            }
        })
        .collect();

    // Check for matching `g_*` / `shock_*` columns.
    let mut shock_col_indices: Option<Vec<usize>> = None;
    let mut sc_col_indices: Option<Vec<usize>> = None;
    {
        let mut matched_g = Vec::with_capacity(share_cols.len());
        let mut all_g_found = true;
        for (_, _, suffix) in &share_cols {
            let g1 = format!("g_{suffix}");
            let g2 = format!("shock_{suffix}");
            if let Some(pos) = find_col_any(hdr, &[g1.as_str(), g2.as_str()]) {
                matched_g.push(pos);
            } else {
                all_g_found = false;
                break;
            }
        }
        if all_g_found {
            shock_col_indices = Some(matched_g);
        }

        let mut matched_sc = Vec::with_capacity(share_cols.len());
        let mut all_sc_found = true;
        for (_, _, suffix) in &share_cols {
            let c1 = format!("shock_cluster_{suffix}");
            let c2 = format!("sc_{suffix}");
            if let Some(pos) = find_col_any(hdr, &[c1.as_str(), c2.as_str()]) {
                matched_sc.push(pos);
            } else {
                all_sc_found = false;
                break;
            }
        }
        if all_sc_found {
            sc_col_indices = Some(matched_sc);
        }
    }

    let n_shocks = share_cols.len();
    let mut shock_row_values: Option<Vec<f64>> = None;
    let mut shock_cluster_row: Option<Vec<usize>> = None;
    let mut obs_indices: Vec<usize> = Vec::with_capacity(table.rows.len());

    for (r_idx, row) in table.rows.iter().enumerate() {
        if let Some(ct) = c_tag {
            let tag = row[ct].trim().to_ascii_lowercase();
            if tag == "shock" || tag == "shocks" || tag == "g" || tag == "__shock__" {
                let mut g = Vec::with_capacity(n_shocks);
                for &(sc_idx, ref name, _) in &share_cols {
                    g.push(parse_cell_f64(row, r_idx, sc_idx, name)?);
                }
                shock_row_values = Some(g);
                continue;
            }
            if tag == "shock_cluster"
                || tag == "shock_clusters"
                || tag == "cluster"
                || tag == "__shock_cluster__"
            {
                let labels: Vec<String> = share_cols
                    .iter()
                    .map(|&(sc_idx, _, _)| row[sc_idx].trim().to_string())
                    .collect();
                shock_cluster_row = Some(parse_cluster_ids(&labels));
                continue;
            }
        }
        obs_indices.push(r_idx);
    }

    let n_loc = obs_indices.len();
    if n_loc == 0 {
        return Err(BartikError::EmptyData("wide CSV has no observation rows"));
    }

    let mut y = Vec::with_capacity(n_loc);
    let mut x = Vec::with_capacity(n_loc);
    let mut shares_data = Vec::with_capacity(n_loc * n_shocks);
    let mut weights_vec = Vec::with_capacity(if c_weight.is_some() { n_loc } else { 0 });
    let mut reg_labels = Vec::with_capacity(if c_reg_cl.is_some() { n_loc } else { 0 });
    let mut ctrl_data = Vec::with_capacity(n_loc * ctrl_cols.len());

    for &r_idx in &obs_indices {
        let row = &table.rows[r_idx];
        y.push(parse_cell_f64(row, r_idx, c_y, &hdr[c_y])?);
        x.push(parse_cell_f64(row, r_idx, c_x, &hdr[c_x])?);
        for &(sc_idx, ref name, _) in &share_cols {
            shares_data.push(parse_cell_f64(row, r_idx, sc_idx, name)?);
        }
        if let Some(cw) = c_weight {
            weights_vec.push(parse_cell_f64(row, r_idx, cw, &hdr[cw])?);
        }
        if let Some(cr) = c_reg_cl {
            reg_labels.push(row[cr].trim().to_string());
        }
        for &(cc, cname) in &ctrl_cols {
            ctrl_data.push(parse_cell_f64(row, r_idx, cc, cname)?);
        }
    }

    // Resolve national shock vector g and optional shock clusters.
    let mut shock_clusters = shock_cluster_row;
    let mut industry_names: Vec<String> = share_cols
        .iter()
        .map(|(_, _, suf)| format!("ind_{suf}"))
        .collect();

    let shocks = if let Some(g_vals) = shock_row_values {
        g_vals
    } else if let Some(g_cols) = shock_col_indices {
        let first_obs = &table.rows[obs_indices[0]];
        let mut g = Vec::with_capacity(n_shocks);
        for &gc in &g_cols {
            g.push(parse_cell_f64(first_obs, obs_indices[0], gc, &hdr[gc])?);
        }
        if shock_clusters.is_none() {
            if let Some(sc_cols) = sc_col_indices {
                let labels: Vec<String> = sc_cols
                    .iter()
                    .map(|&idx| first_obs[idx].trim().to_string())
                    .collect();
                shock_clusters = Some(parse_cluster_ids(&labels));
            }
        }
        g
    } else {
        // Look for sibling `<stem>_shocks.csv` or `shocks.csv`.
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("data");
        let cand1 = parent.join(format!("{stem}_shocks.csv"));
        let cand2 = parent.join("shocks.csv");
        let shocks_path = if cand1.exists() {
            cand1
        } else if cand2.exists() {
            cand2
        } else {
            return Err(BartikError::InvalidParameter {
                name: "csv",
                reason: "wide shift-share CSV contains no `shock` row, `g_*` columns, or sibling shocks CSV".to_string(),
            });
        };
        let st = read_csv(&shocks_path)?;
        let g_col_name = if st.column_index("g").is_some() {
            "g"
        } else {
            "shock"
        };
        let g = st.column_f64(g_col_name)?;
        if shock_clusters.is_none() && st.column_index("shock_cluster").is_some() {
            let labels = st.column_str("shock_cluster")?;
            shock_clusters = Some(parse_cluster_ids(&labels));
        }
        if st.column_index("industry").is_some() {
            industry_names = st.column_str("industry")?;
        }
        g
    };

    let shares = Matrix::new(n_loc, n_shocks, shares_data)?;
    let mut data = ShiftShareData::new(y, x, shares, shocks);
    if c_weight.is_some() {
        data.weights = Some(weights_vec);
    }
    if c_reg_cl.is_some() {
        data.region_clusters = Some(parse_cluster_ids(&reg_labels));
    }
    if !ctrl_cols.is_empty() {
        data.controls = Some(Matrix::new(n_loc, ctrl_cols.len(), ctrl_data)?);
    }
    data.shock_clusters = shock_clusters;
    data.industry_names = Some(industry_names);
    data.validate()?;
    Ok(data)
}

/// Writes a [`ShiftShareData`] dataset into a compact self-contained wide CSV file that
/// round-trips losslessly via [`load_shift_share_csv`].
pub fn write_shift_share_csv(path: &Path, data: &ShiftShareData) -> Result<()> {
    data.validate()?;
    let n_loc = data.num_locations();
    let n_shocks = data.num_shocks();
    let n_ctrl = data.controls.as_ref().map(|c| c.cols()).unwrap_or(0);
    let has_weight = data.weights.is_some();
    let has_reg_cl = data.region_clusters.is_some();

    let mut headers: Vec<String> = vec!["row_type".to_string(), "y".to_string(), "x".to_string()];
    if has_weight {
        headers.push("weight".to_string());
    }
    if has_reg_cl {
        headers.push("region_cluster".to_string());
    }
    for j in 0..n_ctrl {
        headers.push(format!("w_{j}"));
    }
    for k in 0..n_shocks {
        headers.push(format!("s_{k}"));
    }

    let prefix_meta_len = 2 + usize::from(has_weight) + usize::from(has_reg_cl) + n_ctrl;
    let total_cols = headers.len();

    let mut rows: Vec<Vec<String>> = Vec::with_capacity(n_loc + 2);

    // Row 1: national shocks g_k.
    let mut shock_row = Vec::with_capacity(total_cols);
    shock_row.push("shock".to_string());
    for _ in 0..prefix_meta_len {
        shock_row.push("0".to_string());
    }
    for &gk in &data.shocks {
        shock_row.push(format!("{gk:.17e}"));
    }
    rows.push(shock_row);

    // Optional Row 2: shock cluster IDs.
    if let Some(ref sc) = data.shock_clusters {
        let mut sc_row = Vec::with_capacity(total_cols);
        sc_row.push("shock_cluster".to_string());
        for _ in 0..prefix_meta_len {
            sc_row.push("0".to_string());
        }
        for &cid in sc {
            sc_row.push(cid.to_string());
        }
        rows.push(sc_row);
    }

    // Observation rows.
    for l in 0..n_loc {
        let mut obs_row = Vec::with_capacity(total_cols);
        obs_row.push("obs".to_string());
        obs_row.push(format!("{:.17e}", data.y[l]));
        obs_row.push(format!("{:.17e}", data.x[l]));
        if let Some(ref w) = data.weights {
            obs_row.push(format!("{:.17e}", w[l]));
        }
        if let Some(ref rc) = data.region_clusters {
            obs_row.push(rc[l].to_string());
        }
        if let Some(ref ctrl) = data.controls {
            let crow = ctrl.row(l)?;
            for &v in crow {
                obs_row.push(format!("{v:.17e}"));
            }
        }
        let srow = data.shares.row(l)?;
        for &v in srow {
            obs_row.push(format!("{v:.17e}"));
        }
        rows.push(obs_row);
    }

    let hdr_refs: Vec<&str> = headers.iter().map(String::as_str).collect();
    write_csv(path, &hdr_refs, &rows)
}
