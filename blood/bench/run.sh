#!/bin/sh
# Builds the Blood and Rust programs and compares them. Takes about a minute after the builds.
# Needs `blood` v0.0.19 on the PATH, Clang 16 or newer, and Rust.
set -eu
cd "$(dirname "$0")"
cargo build --release --manifest-path rust/Cargo.toml --target-dir rust/target
blood build . -o rust/target/blood-avx2
exec python3 compare.py "${1:-7}" Blood=rust/target/blood-avx2 Rust=rust/target/release/mouklib-blood-bench
