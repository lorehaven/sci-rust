//! The `simd` feature asks for the explicit `std::simd` kernels, which only a nightly compiler can build. The feature alone
//! therefore does nothing on stable (so that `--all-features` builds there); with a nightly compiler it sets the cfg
//! `portable_simd_available`, which the sources test.

use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(portable_simd_available)");
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_SIMD").is_none() {
        return;
    }
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let nightly = Command::new(rustc)
        .arg("-vV")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .is_some_and(|v| v.contains("nightly") || v.contains("dev"));
    if nightly {
        println!("cargo::rustc-cfg=portable_simd_available");
    }
}
