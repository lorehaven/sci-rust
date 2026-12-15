#!/bin/sh
# Everything that must hold before `cargo publish`: formatting, lints, the tests, and a verified package of every crate.
# Publishes nothing.
set -e
cd "$(dirname "$0")/.." || exit 1
echo "== fmt";      cargo +nightly fmt --all -- --check
echo "== clippy";   cargo clippy --workspace --all-targets -- -D warnings
echo "== tests";    cargo test --workspace --release --no-fail-fast
echo "== package";  cargo package --workspace --allow-dirty
echo "== publish (dry run)"; cargo publish --workspace --dry-run --allow-dirty
echo "all checks passed"
