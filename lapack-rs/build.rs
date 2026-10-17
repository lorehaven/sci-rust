//! Build script for `lapack-rs`.
//!
//! Its only job is to make the *reference Fortran LAPACK* available to the
//! differential parity tests in `tests/fortran_parity.rs`. Those tests call the
//! original Fortran routine and the Rust reimplementation with identical inputs
//! and require bit-for-bit identical results.
//!
//! The reference tree is not committed to this repository, and `gfortran` is
//! not guaranteed to be installed, so this is strictly best-effort: when either
//! is missing we emit a warning and leave the `fortran_parity` cfg unset, which
//! compiles the parity tests out. A normal `cargo test` therefore keeps working
//! on a machine with no Fortran toolchain.
//!
//! Set `LAPACK_REFERENCE_DIR` to point at a reference tree in a custom location.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Reference sources compiled into the parity archive, relative to the
/// reference tree root. `lsame`/`xerbla` are needed because `?tbmv` calls them.
///
/// **Order matters.** The two Fortran modules must come first: `?lassq` does
/// `use LA_CONSTANTS`, and gfortran needs the compiled `.mod` before it can
/// compile a file that uses it. Listing them later happened to work only
/// because a stale `la_constants.mod` was sitting in the reference tree from
/// an earlier in-tree build -- on a fresh checkout, where `.mod` files do not
/// exist because they are build products, it fails outright.
const SOURCES: &[&str] = &[
    // Modules first -- see above.
    "SRC/la_constants.f90",
    "SRC/la_xisnan.F90",
    "SRC/slarscl2.f",
    "SRC/dlarscl2.f",
    "SRC/clarscl2.f",
    "SRC/zlarscl2.f",
    "SRC/claesy.f",
    "SRC/zlaesy.f",
    "SRC/clacrt.f",
    "SRC/zlacrt.f",
    "SRC/slapmr.f",
    "SRC/dlapmr.f",
    "SRC/clapmr.f",
    "SRC/zlapmr.f",
    "SRC/slabad.f",
    "SRC/dlabad.f",
    "BLAS/SRC/sscal.f",
    "BLAS/SRC/dscal.f",
    "BLAS/SRC/cscal.f",
    "BLAS/SRC/zscal.f",
    "BLAS/SRC/csscal.f",
    "BLAS/SRC/zdscal.f",
    "BLAS/SRC/scopy.f",
    "BLAS/SRC/dcopy.f",
    "BLAS/SRC/ccopy.f",
    "BLAS/SRC/zcopy.f",
    "BLAS/SRC/saxpy.f",
    "BLAS/SRC/daxpy.f",
    "BLAS/SRC/caxpy.f",
    "BLAS/SRC/zaxpy.f",
    "BLAS/SRC/sswap.f",
    "BLAS/SRC/dswap.f",
    "BLAS/SRC/cswap.f",
    "BLAS/SRC/zswap.f",
    "BLAS/SRC/snrm2.f90",
    "BLAS/SRC/dnrm2.f90",
    "BLAS/SRC/scnrm2.f90",
    "BLAS/SRC/dznrm2.f90",
    "SRC/slassq.f90",
    "SRC/dlassq.f90",
    "SRC/classq.f90",
    "SRC/zlassq.f90",
    "SRC/clacgv.f",
    "SRC/zlacgv.f",
    "INSTALL/slamch.f",
    "INSTALL/dlamch.f",
    "SRC/slaisnan.f",
    "SRC/dlaisnan.f",
    "SRC/sisnan.f",
    "SRC/disnan.f",
    "SRC/ieeeck.f",
    "INSTALL/sroundup_lwork.f",
    "INSTALL/droundup_lwork.f",
    "BLAS/SRC/scabs1.f",
    "BLAS/SRC/dcabs1.f",
    "BLAS/SRC/sasum.f",
    "BLAS/SRC/dasum.f",
    "BLAS/SRC/scasum.f",
    "BLAS/SRC/dzasum.f",
    "BLAS/SRC/sdot.f",
    "BLAS/SRC/ddot.f",
    "BLAS/SRC/dsdot.f",
    "BLAS/SRC/sdsdot.f",
    "BLAS/SRC/cdotc.f",
    "BLAS/SRC/cdotu.f",
    "BLAS/SRC/zdotc.f",
    "BLAS/SRC/zdotu.f",
    "BLAS/SRC/isamax.f",
    "BLAS/SRC/idamax.f",
    "BLAS/SRC/icamax.f90",
    "BLAS/SRC/izamax.f90",
    "BLAS/SRC/stbmv.f",
    "BLAS/SRC/dtbmv.f",
    "BLAS/SRC/ctbmv.f",
    "BLAS/SRC/ztbmv.f",
    "BLAS/SRC/sgemv.f",
    "BLAS/SRC/dgemv.f",
    "BLAS/SRC/cgemv.f",
    "BLAS/SRC/zgemv.f",
    "BLAS/SRC/sgemm.f",
    "BLAS/SRC/dgemm.f",
    "BLAS/SRC/cgemm.f",
    "BLAS/SRC/zgemm.f",
    "BLAS/SRC/sger.f",
    "BLAS/SRC/dger.f",
    "BLAS/SRC/cgeru.f",
    "BLAS/SRC/zgeru.f",
    "BLAS/SRC/cgerc.f",
    "BLAS/SRC/zgerc.f",
    "BLAS/SRC/strmv.f",
    "BLAS/SRC/dtrmv.f",
    "BLAS/SRC/ctrmv.f",
    "BLAS/SRC/ztrmv.f",
    "BLAS/SRC/strmm.f",
    "BLAS/SRC/dtrmm.f",
    "BLAS/SRC/ctrmm.f",
    "BLAS/SRC/ztrmm.f",
    "BLAS/SRC/strsm.f",
    "BLAS/SRC/dtrsm.f",
    "BLAS/SRC/ctrsm.f",
    "BLAS/SRC/ztrsm.f",
    "BLAS/SRC/strsv.f",
    "BLAS/SRC/dtrsv.f",
    "BLAS/SRC/ctrsv.f",
    "BLAS/SRC/ztrsv.f",
    "BLAS/SRC/stbsv.f",
    "BLAS/SRC/dtbsv.f",
    "BLAS/SRC/ctbsv.f",
    "BLAS/SRC/ztbsv.f",
    "BLAS/SRC/stpsv.f",
    "BLAS/SRC/dtpsv.f",
    "BLAS/SRC/ctpsv.f",
    "BLAS/SRC/ztpsv.f",
    "BLAS/SRC/ssymv.f",
    "BLAS/SRC/dsymv.f",
    "SRC/csymv.f",
    "SRC/zsymv.f",
    "BLAS/SRC/chemv.f",
    "BLAS/SRC/zhemv.f",
    "BLAS/SRC/ssyr.f",
    "BLAS/SRC/dsyr.f",
    "SRC/csyr.f",
    "SRC/zsyr.f",
    "BLAS/SRC/cher.f",
    "BLAS/SRC/zher.f",
    "BLAS/SRC/ssyrk.f",
    "BLAS/SRC/dsyrk.f",
    "BLAS/SRC/csyrk.f",
    "BLAS/SRC/zsyrk.f",
    "BLAS/SRC/cherk.f",
    "BLAS/SRC/zherk.f",
    "BLAS/SRC/ssymm.f",
    "BLAS/SRC/dsymm.f",
    "BLAS/SRC/csymm.f",
    "BLAS/SRC/zsymm.f",
    "BLAS/SRC/chemm.f",
    "BLAS/SRC/zhemm.f",
    "BLAS/SRC/stpmv.f",
    "BLAS/SRC/dtpmv.f",
    "BLAS/SRC/ctpmv.f",
    "BLAS/SRC/ztpmv.f",
    "BLAS/SRC/sgbmv.f",
    "BLAS/SRC/dgbmv.f",
    "BLAS/SRC/cgbmv.f",
    "BLAS/SRC/zgbmv.f",
    "BLAS/SRC/sspmv.f",
    "BLAS/SRC/dspmv.f",
    "SRC/cspmv.f",
    "SRC/zspmv.f",
    "BLAS/SRC/chpmv.f",
    "BLAS/SRC/zhpmv.f",
    "BLAS/SRC/ssbmv.f",
    "BLAS/SRC/dsbmv.f",
    "BLAS/SRC/chbmv.f",
    "BLAS/SRC/zhbmv.f",
    "BLAS/SRC/ssyr2.f",
    "BLAS/SRC/dsyr2.f",
    "BLAS/SRC/cher2.f",
    "BLAS/SRC/zher2.f",
    "BLAS/SRC/sspr.f",
    "BLAS/SRC/dspr.f",
    "SRC/cspr.f",
    "SRC/zspr.f",
    "BLAS/SRC/chpr.f",
    "BLAS/SRC/zhpr.f",
    "BLAS/SRC/sspr2.f",
    "BLAS/SRC/dspr2.f",
    "BLAS/SRC/chpr2.f",
    "BLAS/SRC/zhpr2.f",
    "BLAS/SRC/ssyr2k.f",
    "BLAS/SRC/dsyr2k.f",
    "BLAS/SRC/csyr2k.f",
    "BLAS/SRC/zsyr2k.f",
    "BLAS/SRC/cher2k.f",
    "BLAS/SRC/zher2k.f",
    "SRC/slapy2.f",
    "SRC/dlapy2.f",
    "SRC/slapy3.f",
    "SRC/dlapy3.f",
    "SRC/slaset.f",
    "SRC/dlaset.f",
    "SRC/claset.f",
    "SRC/zlaset.f",
    "SRC/slacpy.f",
    "SRC/dlacpy.f",
    "SRC/clacpy.f",
    "SRC/zlacpy.f",
    "BLAS/SRC/srot.f",
    "BLAS/SRC/drot.f",
    "SRC/crot.f",
    "SRC/zrot.f",
    "SRC/iladlc.f",
    "SRC/iladlr.f",
    "SRC/ilaslc.f",
    "SRC/ilaslr.f",
    "SRC/ilaclc.f",
    "SRC/ilaclr.f",
    "SRC/ilazlc.f",
    "SRC/ilazlr.f",
    "SRC/slartg.f90",
    "SRC/dlartg.f90",
    "SRC/clartg.f90",
    "SRC/zlartg.f90",
    "SRC/slae2.f",
    "SRC/dlae2.f",
    "SRC/slaev2.f",
    "SRC/dlaev2.f",
    "SRC/claev2.f",
    "SRC/zlaev2.f",
    "SRC/slas2.f",
    "SRC/dlas2.f",
    "SRC/slasv2.f",
    "SRC/dlasv2.f",
    "SRC/slartgp.f",
    "SRC/dlartgp.f",
    "SRC/slartgs.f",
    "SRC/dlartgs.f",
    "SRC/slange.f",
    "SRC/dlange.f",
    "SRC/clange.f",
    "SRC/zlange.f",
    "SRC/scsum1.f",
    "SRC/dzsum1.f",
    "SRC/icmax1.f",
    "SRC/izmax1.f",
    "SRC/slanst.f",
    "SRC/dlanst.f",
    "SRC/slansy.f",
    "SRC/dlansy.f",
    "SRC/clansy.f",
    "SRC/zlansy.f",
    "SRC/clanhe.f",
    "SRC/zlanhe.f",
    "SRC/slanhs.f",
    "SRC/dlanhs.f",
    "SRC/clanhs.f",
    "SRC/zlanhs.f",
    "SRC/slansp.f",
    "SRC/dlansp.f",
    "SRC/clansp.f",
    "SRC/zlansp.f",
    "SRC/clanhp.f",
    "SRC/zlanhp.f",
    "SRC/slansb.f",
    "SRC/dlansb.f",
    "SRC/clansb.f",
    "SRC/zlansb.f",
    "SRC/clanhb.f",
    "SRC/zlanhb.f",
    "SRC/slangb.f",
    "SRC/dlangb.f",
    "SRC/clangb.f",
    "SRC/zlangb.f",
    "SRC/slantr.f",
    "SRC/dlantr.f",
    "SRC/clantr.f",
    "SRC/zlantr.f",
    "SRC/slangt.f",
    "SRC/dlangt.f",
    "SRC/clangt.f",
    "SRC/zlangt.f",
    "SRC/slaswp.f",
    "SRC/dlaswp.f",
    "SRC/claswp.f",
    "SRC/zlaswp.f",
    "SRC/ilaprec.f",
    "SRC/ilauplo.f",
    "SRC/ilatrans.f",
    "SRC/csrscl.f",
    "SRC/zdrscl.f",
    "SRC/srscl.f",
    "SRC/drscl.f",
    "SRC/crscl.f",
    "SRC/zrscl.f",
    "SRC/sgetf2.f",
    "SRC/dgetf2.f",
    "SRC/cgetf2.f",
    "SRC/zgetf2.f",
    "SRC/spotf2.f",
    "SRC/dpotf2.f",
    "SRC/cpotf2.f",
    "SRC/zpotf2.f",
    "SRC/slamrg.f",
    "SRC/dlamrg.f",
    "SRC/sladiv.f",
    "SRC/dladiv.f",
    "SRC/cladiv.f",
    "SRC/zladiv.f",
    "SRC/slarfg.f",
    "SRC/dlarfg.f",
    "SRC/clarfg.f",
    "SRC/zlarfg.f",
    "SRC/slarf.f",
    "SRC/dlarf.f",
    "SRC/clarf.f",
    "SRC/zlarf.f",
    "SRC/slarft_lvl2.f",
    "SRC/dlarft_lvl2.f",
    "SRC/clarft_lvl2.f",
    "SRC/zlarft_lvl2.f",
    "SRC/slarft.f",
    "SRC/dlarft.f",
    "SRC/clarft.f",
    "SRC/zlarft.f",
    "SRC/slarf1f.f",
    "SRC/dlarf1f.f",
    "SRC/clarf1f.f",
    "SRC/zlarf1f.f",
    "SRC/slarf1l.f",
    "SRC/dlarf1l.f",
    "SRC/clarf1l.f",
    "SRC/zlarf1l.f",
    "SRC/slarfb.f",
    "SRC/dlarfb.f",
    "SRC/clarfb.f",
    "SRC/zlarfb.f",
    "SRC/slacn2.f",
    "SRC/dlacn2.f",
    "SRC/clacn2.f",
    "SRC/zlacn2.f",
    "SRC/iparmq.f",
    "SRC/ilaenv.f",
    "SRC/slaruv.f",
    "SRC/dlaruv.f",
    "SRC/slarnv.f",
    "SRC/dlarnv.f",
    "SRC/clarnv.f",
    "SRC/zlarnv.f",
    "SRC/sgeqr2.f",
    "SRC/dgeqr2.f",
    "SRC/cgeqr2.f",
    "SRC/zgeqr2.f",
    "SRC/sgeqrf.f",
    "SRC/dgeqrf.f",
    "SRC/cgeqrf.f",
    "SRC/zgeqrf.f",
    "SRC/sorg2r.f",
    "SRC/dorg2r.f",
    "SRC/cung2r.f",
    "SRC/zung2r.f",
    "SRC/sorm2r.f",
    "SRC/dorm2r.f",
    "SRC/cunm2r.f",
    "SRC/zunm2r.f",
    "SRC/sorgqr.f",
    "SRC/dorgqr.f",
    "SRC/cungqr.f",
    "SRC/zungqr.f",
    "SRC/sormqr.f",
    "SRC/dormqr.f",
    "SRC/cunmqr.f",
    "SRC/zunmqr.f",
    "SRC/sgelq2.f",
    "SRC/dgelq2.f",
    "SRC/cgelq2.f",
    "SRC/zgelq2.f",
    "SRC/sgelqf.f",
    "SRC/dgelqf.f",
    "SRC/cgelqf.f",
    "SRC/zgelqf.f",
    "SRC/sorgl2.f",
    "SRC/dorgl2.f",
    "SRC/cungl2.f",
    "SRC/zungl2.f",
    "SRC/sorml2.f",
    "SRC/dorml2.f",
    "SRC/cunml2.f",
    "SRC/zunml2.f",
    "SRC/sorglq.f",
    "SRC/dorglq.f",
    "SRC/cunglq.f",
    "SRC/zunglq.f",
    "SRC/sormlq.f",
    "SRC/dormlq.f",
    "SRC/cunmlq.f",
    "SRC/zunmlq.f",
    "BLAS/SRC/lsame.f",
    "BLAS/SRC/xerbla.f",
    // Bidiagonal reduction / SVD path.
    "SRC/slasrt.f",
    "SRC/dlasrt.f",
    "SRC/slascl.f",
    "SRC/dlascl.f",
    "SRC/clascl.f",
    "SRC/zlascl.f",
    "SRC/slasq1.f",
    "SRC/dlasq1.f",
    "SRC/slasq2.f",
    "SRC/dlasq2.f",
    "SRC/slasq3.f",
    "SRC/dlasq3.f",
    "SRC/slasq4.f",
    "SRC/dlasq4.f",
    "SRC/slasq5.f",
    "SRC/dlasq5.f",
    "SRC/slasq6.f",
    "SRC/dlasq6.f",
    "SRC/slasr.f",
    "SRC/dlasr.f",
    "SRC/clasr.f",
    "SRC/zlasr.f",
    "SRC/sbdsqr.f",
    "SRC/dbdsqr.f",
    "SRC/cbdsqr.f",
    "SRC/zbdsqr.f",
    "SRC/sgebd2.f",
    "SRC/dgebd2.f",
    "SRC/cgebd2.f",
    "SRC/zgebd2.f",
    "SRC/sgebrd.f",
    "SRC/dgebrd.f",
    "SRC/cgebrd.f",
    "SRC/zgebrd.f",
    "SRC/slabrd.f",
    "SRC/dlabrd.f",
    "SRC/clabrd.f",
    "SRC/zlabrd.f",
    "SRC/sorgbr.f",
    "SRC/dorgbr.f",
    "SRC/cungbr.f",
    "SRC/zungbr.f",
    "SRC/sormbr.f",
    "SRC/dormbr.f",
    "SRC/cunmbr.f",
    "SRC/zunmbr.f",
    "BLAS/SRC/csrot.f",
    "BLAS/SRC/zdrot.f",
    // Auxiliary routines (formerly without parity coverage).
    "SRC/chla_transtype.f",
    "SRC/iladiag.f",
    "INSTALL/ilaver.f",
    "SRC/lsamen.f",
    "SRC/ilaenv2stage.f",
    "SRC/iparam2stage.F",
    "SRC/clacp2.f",
    "SRC/zlacp2.f",
    "SRC/clacrm.f",
    "SRC/zlacrm.f",
    "SRC/slapmt.f",
    "SRC/dlapmt.f",
    "SRC/clapmt.f",
    "SRC/zlapmt.f",
    "SRC/slarfx.f",
    "SRC/dlarfx.f",
    "SRC/clarfx.f",
    "SRC/zlarfx.f",
    "SRC/slarfy.f",
    "SRC/dlarfy.f",
    "SRC/clarfy.f",
    "SRC/zlarfy.f",
    "SRC/ssyswapr.f",
    "SRC/dsyswapr.f",
    "SRC/csyswapr.f",
    "SRC/zsyswapr.f",
    "SRC/cheswapr.f",
    "SRC/zheswapr.f",
    "SRC/sgetc2.f",
    "SRC/dgetc2.f",
    "SRC/cgetc2.f",
    "SRC/zgetc2.f",
    "SRC/sgesc2.f",
    "SRC/dgesc2.f",
    "SRC/cgesc2.f",
    "SRC/zgesc2.f",
    "SRC/slaed5.f",
    "SRC/dlaed5.f",
    "SRC/slaed6.f",
    "SRC/dlaed6.f",
    "SRC/slag2.f",
    "SRC/dlag2.f",
    "SRC/slagv2.f",
    "SRC/dlagv2.f",
    "SRC/sla_lin_berr.f",
    "SRC/dla_lin_berr.f",
    "SRC/cla_lin_berr.f",
    "SRC/zla_lin_berr.f",
    "SRC/slaln2.f",
    "SRC/dlaln2.f",
    "SRC/slaneg.f",
    "SRC/dlaneg.f",
    "SRC/slanv2.f",
    "SRC/dlanv2.f",
    "SRC/slaqr1.f",
    "SRC/dlaqr1.f",
    "SRC/claqr1.f",
    "SRC/zlaqr1.f",
    "SRC/slasd5.f",
    "SRC/dlasd5.f",
    "SRC/slasdt.f",
    "SRC/dlasdt.f",
    "SRC/slasy2.f",
    "SRC/dlasy2.f",
    "SRC/sla_wwaddw.f",
    "SRC/dla_wwaddw.f",
    "SRC/cla_wwaddw.f",
    "SRC/zla_wwaddw.f",
    "BLAS/SRC/saxpby.f",
    "BLAS/SRC/daxpby.f",
    "BLAS/SRC/caxpby.f",
    "BLAS/SRC/zaxpby.f",
];

fn main() {
    // Custom cfg, so declare it to keep `unexpected_cfgs` quiet.
    println!("cargo::rustc-check-cfg=cfg(fortran_parity)");
    println!("cargo::rerun-if-env-changed=LAPACK_REFERENCE_DIR");
    println!("cargo::rerun-if-env-changed=LAPACK_BENCH");
    println!("cargo::rerun-if-changed=build.rs");

    let Some(reference) = find_reference_tree() else {
        println!(
            "cargo::warning=reference LAPACK sources not found; \
             skipping Fortran parity tests (set LAPACK_REFERENCE_DIR to enable)"
        );
        return;
    };

    if !have_gfortran() {
        println!("cargo::warning=gfortran not found on PATH; skipping Fortran parity tests");
        return;
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is always set by cargo"));

    // The parity tests demand bit-exact Fortran, so they compile the reference
    // at -O0 with contraction disabled -- any FMA or reassociation would round
    // differently from the Rust side and defeat the comparison. Benchmarks want
    // a fair fight against how LAPACK actually ships, so setting `LAPACK_BENCH`
    // rebuilds the reference optimised instead. The two builds never coexist in
    // one archive; flipping the variable triggers a recompile via the
    // `rerun-if-env-changed` above. Under an optimised build the bit-exact
    // parity assertions may no longer hold, which is why bench and parity are
    // run as separate cargo invocations.
    let bench = std::env::var_os("LAPACK_BENCH").is_some();
    let fortran_flags: &[&str] = if bench {
        // No -march=native: Rust's default release build targets a generic CPU,
        // so keeping the reference generic too is the honest apples-to-apples.
        // (An experiment adding -ffp-contract=off, to test whether the residual
        // gemm/gemv gap was FMA, moved nothing: the gap is loop codegen, not
        // fused multiply-add, so the reference keeps its production -O3 defaults.)
        &["-c", "-O3", "-funroll-loops", "-fPIC"]
    } else {
        &["-c", "-O0", "-ffp-contract=off", "-fPIC"]
    };

    let mut objects = Vec::new();
    for source in SOURCES {
        let path = reference.join(source);
        println!("cargo::rerun-if-changed={}", path.display());

        let object = out_dir.join(format!(
            "{}.o",
            Path::new(source)
                .file_stem()
                .expect("every source has a file stem")
                .to_string_lossy()
        ));

        // `fortran_flags` (chosen above) keep the arithmetic bit-exact for
        // parity or fast for benchmarks. In either case:
        // -J puts generated .mod files in OUT_DIR and -I looks for them
        // there. Without -J, gfortran writes them into the build script's
        // working directory -- the package root -- leaving stray binary
        // artifacts next to the source. Without -I pointing at the same
        // place, a compile could instead pick up a stale .mod from the
        // reference tree.
        let status = Command::new("gfortran")
            .args(fortran_flags)
            .arg(format!("-J{}", out_dir.display()))
            .arg(format!("-I{}", out_dir.display()))
            .arg("-o")
            .arg(&object)
            .arg(&path)
            .status()
            .expect("failed to invoke gfortran");
        assert!(
            status.success(),
            "gfortran failed to compile {}",
            path.display()
        );

        objects.push(object);
    }

    let archive = out_dir.join("liblapack_reference.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed to build the reference archive");

    println!("cargo::rustc-link-search=native={}", out_dir.display());
    println!("cargo::rustc-link-lib=static=lapack_reference");
    println!("cargo::rustc-link-lib=dylib=gfortran");
    println!("cargo::rustc-cfg=fortran_parity");
}

/// Locates the reference LAPACK tree, preferring an explicit override.
fn find_reference_tree() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("LAPACK_REFERENCE_DIR") {
        let dir = PathBuf::from(dir);
        return has_sources(&dir).then_some(dir);
    }

    let manifest =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"));
    let root = manifest.parent()?;

    // `external/lapack` is where the reference tree lives; the plain sibling
    // is kept as a fallback for checkouts that have not moved it yet.
    [root.join("external/lapack"), root.join("lapack")]
        .into_iter()
        .find(|dir| has_sources(dir))
}

/// A tree is usable only if every source we need is actually present.
fn has_sources(dir: &Path) -> bool {
    SOURCES.iter().all(|source| dir.join(source).is_file())
}

fn have_gfortran() -> bool {
    Command::new("gfortran")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
}
