#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] Verifying zero .github/workflows files..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi

echo "[2/4] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[3/4] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "All local verification checks passed cleanly."
