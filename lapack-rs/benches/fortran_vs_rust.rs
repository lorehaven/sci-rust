//! Performance comparison: pure-Rust lapack-rs versus the reference Fortran
//! LAPACK/BLAS, on identical inputs.
//!
//! Each benchmark group pits the Rust implementation against the Fortran one
//! (linked through the same FFI the parity tests use) at several sizes.
//! criterion runs both under the same warmup/sampling regime, so the printed
//! `rust/fortran` ratio is a fair read on how close the port is to the original.
//!
//! # Fairness
//! The reference archive must be built optimised for this to mean anything.
//! `build.rs` compiles the Fortran at `-O0` by default (for bit-exact parity);
//! set `LAPACK_BENCH=1` to rebuild it at `-O3` first:
//!
//! ```sh
//! LAPACK_BENCH=1 cargo bench -p scirust-lapack
//! ```
//!
//! Without gfortran / the reference tree the Fortran side is absent and only
//! the Rust benchmarks run.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]

use std::hint::black_box;
use std::os::raw::c_char;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group};
use fortran_array::prelude::*;
use lapack_rs::options::{Diag, Direct, Norm, Side, Storev, Trans, Uplo};
use num_core::complex::Complex;

// The reference BLAS/LAPACK symbols. Trailing `usize` arguments are gfortran's
// hidden CHARACTER lengths, one per `CHARACTER*1` option.
#[allow(dead_code)]
mod ffi {
    use super::{Complex, c_char};
    unsafe extern "C" {
        pub fn dgemm_(
            transa: *const c_char,
            transb: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            b: *const f64,
            ldb: *const i32,
            beta: *const f64,
            c: *mut f64,
            ldc: *const i32,
            l_transa: usize,
            l_transb: usize,
        );
        pub fn dgemv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            x: *const f64,
            incx: *const i32,
            beta: *const f64,
            y: *mut f64,
            incy: *const i32,
            l_trans: usize,
        );
        pub fn dtrsm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            b: *mut f64,
            ldb: *const i32,
            l_side: usize,
            l_uplo: usize,
            l_transa: usize,
            l_diag: usize,
        );
        pub fn dsyrk_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            beta: *const f64,
            c: *mut f64,
            ldc: *const i32,
            l_uplo: usize,
            l_trans: usize,
        );
        pub fn daxpy_(
            n: *const i32,
            da: *const f64,
            dx: *const f64,
            incx: *const i32,
            dy: *mut f64,
            incy: *const i32,
        );
        pub fn dlange_(
            norm: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            l_norm: usize,
        ) -> f64;
        pub fn dlanst_(
            norm: *const c_char,
            n: *const i32,
            d: *const f64,
            e: *const f64,
            l_norm: usize,
        ) -> f64;
        pub fn dlansy_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
        ) -> f64;
        pub fn zlanhe_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
        ) -> f64;

        pub fn dlanhs_(
            norm: *const c_char,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            l_norm: usize,
        ) -> f64;

        pub fn dlansp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const f64,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
        ) -> f64;

        pub fn zlanhp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const Complex<f64>,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
        ) -> f64;

        pub fn dlansb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const f64,
            ldab: *const i32,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
        ) -> f64;

        pub fn zlanhb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const Complex<f64>,
            ldab: *const i32,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
        ) -> f64;

        pub fn dlangb_(
            norm: *const c_char,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            ab: *const f64,
            ldab: *const i32,
            work: *mut f64,
            l_norm: usize,
        ) -> f64;

        pub fn dlantr_(
            norm: *const c_char,
            uplo: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            l_norm: usize,
            l_uplo: usize,
            l_diag: usize,
        ) -> f64;

        pub fn dlangt_(
            norm: *const c_char,
            n: *const i32,
            dl: *const f64,
            d: *const f64,
            du: *const f64,
            l_norm: usize,
        ) -> f64;

        pub fn dlaswp_(
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            k1: *const i32,
            k2: *const i32,
            ipiv: *const i32,
            incx: *const i32,
        );

        pub fn zdrscl_(n: *const i32, sa: *const f64, sx: *mut Complex<f64>, incx: *const i32);

        pub fn drscl_(n: *const i32, sa: *const f64, sx: *mut f64, incx: *const i32);
        pub fn zrscl_(
            n: *const i32,
            a: *const Complex<f64>,
            x: *mut Complex<f64>,
            incx: *const i32,
        );

        pub fn dgetf2_(
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        );

        pub fn dpotf2_(
            uplo: *const c_char,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            info: *mut i32,
            l_uplo: usize,
        );

        pub fn dlamrg_(
            n1: *const i32,
            n2: *const i32,
            a: *const f64,
            dtrd1: *const i32,
            dtrd2: *const i32,
            index: *mut i32,
        );

        // --- Level 1 -----------------------------------------------------
        pub fn dasum_(n: *const i32, x: *const f64, incx: *const i32) -> f64;
        pub fn dnrm2_(n: *const i32, x: *const f64, incx: *const i32) -> f64;
        pub fn ddot_(
            n: *const i32,
            x: *const f64,
            incx: *const i32,
            y: *const f64,
            incy: *const i32,
        ) -> f64;
        pub fn idamax_(n: *const i32, x: *const f64, incx: *const i32) -> i32;
        pub fn dscal_(n: *const i32, a: *const f64, x: *mut f64, incx: *const i32);
        pub fn dcopy_(
            n: *const i32,
            x: *const f64,
            incx: *const i32,
            y: *mut f64,
            incy: *const i32,
        );
        pub fn dswap_(n: *const i32, x: *mut f64, incx: *const i32, y: *mut f64, incy: *const i32);
        pub fn drot_(
            n: *const i32,
            x: *mut f64,
            incx: *const i32,
            y: *mut f64,
            incy: *const i32,
            c: *const f64,
            s: *const f64,
        );
        pub fn dzsum1_(n: *const i32, cx: *const Complex<f64>, incx: *const i32) -> f64;
        pub fn izmax1_(n: *const i32, cx: *const Complex<f64>, incx: *const i32) -> i32;

        // --- Level 2 dense ----------------------------------------------
        pub fn dsymv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            x: *const f64,
            incx: *const i32,
            beta: *const f64,
            y: *mut f64,
            incy: *const i32,
            l: usize,
        );
        pub fn dtrmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            x: *mut f64,
            incx: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
        );
        pub fn dtrsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            x: *mut f64,
            incx: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
        );
        pub fn dger_(
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            y: *const f64,
            incy: *const i32,
            a: *mut f64,
            lda: *const i32,
        );
        pub fn dsyr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            a: *mut f64,
            lda: *const i32,
            l: usize,
        );
        pub fn dsyr2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            y: *const f64,
            incy: *const i32,
            a: *mut f64,
            lda: *const i32,
            l: usize,
        );

        // --- Level 2 banded ---------------------------------------------
        pub fn dgbmv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            x: *const f64,
            incx: *const i32,
            beta: *const f64,
            y: *mut f64,
            incy: *const i32,
            l: usize,
        );
        pub fn dsbmv_(
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            x: *const f64,
            incx: *const i32,
            beta: *const f64,
            y: *mut f64,
            incy: *const i32,
            l: usize,
        );
        pub fn dtbmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const f64,
            lda: *const i32,
            x: *mut f64,
            incx: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
        );
        pub fn dtbsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const f64,
            lda: *const i32,
            x: *mut f64,
            incx: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
        );

        // --- Level 2 packed ---------------------------------------------
        pub fn dspmv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            ap: *const f64,
            x: *const f64,
            incx: *const i32,
            beta: *const f64,
            y: *mut f64,
            incy: *const i32,
            l: usize,
        );
        pub fn dtpmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const f64,
            x: *mut f64,
            incx: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
        );
        pub fn dtpsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const f64,
            x: *mut f64,
            incx: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
        );
        pub fn dspr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            ap: *mut f64,
            l: usize,
        );
        pub fn dspr2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            y: *const f64,
            incy: *const i32,
            ap: *mut f64,
            l: usize,
        );

        // --- Level 3 -----------------------------------------------------
        pub fn dsymm_(
            side: *const c_char,
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            b: *const f64,
            ldb: *const i32,
            beta: *const f64,
            c: *mut f64,
            ldc: *const i32,
            l1: usize,
            l2: usize,
        );
        pub fn dsyr2k_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            b: *const f64,
            ldb: *const i32,
            beta: *const f64,
            c: *mut f64,
            ldc: *const i32,
            l1: usize,
            l2: usize,
        );
        pub fn dtrmm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            a: *const f64,
            lda: *const i32,
            b: *mut f64,
            ldb: *const i32,
            l1: usize,
            l2: usize,
            l3: usize,
            l4: usize,
        );
        pub fn zherk_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f64,
            a: *const Complex<f64>,
            lda: *const i32,
            beta: *const f64,
            c: *mut Complex<f64>,
            ldc: *const i32,
            l1: usize,
            l2: usize,
        );

        // --- LAPACK aux (array) -----------------------------------------
        pub fn dlacpy_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            b: *mut f64,
            ldb: *const i32,
            l: usize,
        );
        pub fn dlaset_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            beta: *const f64,
            a: *mut f64,
            lda: *const i32,
            l: usize,
        );
        pub fn dlassq_(
            n: *const i32,
            x: *const f64,
            incx: *const i32,
            scale: *mut f64,
            sumsq: *mut f64,
        );
        pub fn zlacgv_(n: *const i32, x: *mut Complex<f64>, incx: *const i32);
        pub fn dlarscl2_(m: *const i32, n: *const i32, d: *const f64, x: *mut f64, ldx: *const i32);
        pub fn iladlc_(m: *const i32, n: *const i32, a: *const f64, lda: *const i32) -> i32;
        pub fn iladlr_(m: *const i32, n: *const i32, a: *const f64, lda: *const i32) -> i32;

        // --- scalar kernels ---------------------------------------------
        pub fn dlapy2_(x: *const f64, y: *const f64) -> f64;
        pub fn dladiv_(
            a: *const f64,
            b: *const f64,
            c: *const f64,
            d: *const f64,
            p: *mut f64,
            q: *mut f64,
        );
        pub fn dlarfg_(
            n: *const i32,
            alpha: *mut f64,
            x: *mut f64,
            incx: *const i32,
            tau: *mut f64,
        );
        pub fn dlarf_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const f64,
            incv: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            sl: usize,
        );
        pub fn dlapy3_(x: *const f64, y: *const f64, z: *const f64) -> f64;
        pub fn dlartg_(f: *const f64, g: *const f64, c: *mut f64, s: *mut f64, r: *mut f64);
        pub fn dlae2_(a: *const f64, b: *const f64, c: *const f64, rt1: *mut f64, rt2: *mut f64);
        pub fn dlas2_(
            f: *const f64,
            g: *const f64,
            h: *const f64,
            ssmin: *mut f64,
            ssmax: *mut f64,
        );
        pub fn dlaev2_(
            a: *const f64,
            b: *const f64,
            c: *const f64,
            rt1: *mut f64,
            rt2: *mut f64,
            cs1: *mut f64,
            sn1: *mut f64,
        );
        pub fn dlasv2_(
            f: *const f64,
            g: *const f64,
            h: *const f64,
            ssmin: *mut f64,
            ssmax: *mut f64,
            snr: *mut f64,
            csr: *mut f64,
            snl: *mut f64,
            csl: *mut f64,
        );
        pub fn dlartgp_(f: *const f64, g: *const f64, cs: *mut f64, sn: *mut f64, r: *mut f64);
        pub fn dlartgs_(
            x: *const f64,
            y: *const f64,
            sigma: *const f64,
            cs: *mut f64,
            sn: *mut f64,
        );
        pub fn zlaesy_(
            a: *const Complex<f64>,
            b: *const Complex<f64>,
            c: *const Complex<f64>,
            rt1: *mut Complex<f64>,
            rt2: *mut Complex<f64>,
            evscal: *mut Complex<f64>,
            cs1: *mut Complex<f64>,
            sn1: *mut Complex<f64>,
        );
        pub fn zlacrt_(
            n: *const i32,
            cx: *mut Complex<f64>,
            incx: *const i32,
            cy: *mut Complex<f64>,
            incy: *const i32,
            c: *const Complex<f64>,
            s: *const Complex<f64>,
        );
        pub fn dlapmr_(
            forwrd: *const i32,
            m: *const i32,
            n: *const i32,
            x: *mut f64,
            ldx: *const i32,
            k: *mut i32,
        );
        pub fn dlarft_lvl2_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const f64,
            ldv: *const i32,
            tau: *const f64,
            t: *mut f64,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn dlarft_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const f64,
            ldv: *const i32,
            tau: *const f64,
            t: *mut f64,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn dlarf1f_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const f64,
            incv: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            sl: usize,
        );
        pub fn dlarf1l_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const f64,
            incv: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            sl: usize,
        );
        pub fn dlarfb_(
            side: *const c_char,
            trans: *const c_char,
            direct: *const c_char,
            storev: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            v: *const f64,
            ldv: *const i32,
            t: *const f64,
            ldt: *const i32,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            ldwork: *const i32,
            side_len: usize,
            trans_len: usize,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn dlacn2_(
            n: *const i32,
            v: *mut f64,
            x: *mut f64,
            isgn: *mut i32,
            est: *mut f64,
            kase: *mut i32,
            isave: *mut i32,
        );
        pub fn dgeqr2_(
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *mut f64,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn dgeqrf_(
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *mut f64,
            work: *mut f64,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn dgelq2_(
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *mut f64,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn dgelqf_(
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *mut f64,
            work: *mut f64,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn dorg2r_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *const f64,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn dorgl2_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *const f64,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn dorm2r_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f64,
            lda: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn dorml2_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f64,
            lda: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn dorgqr_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *const f64,
            work: *mut f64,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn dorglq_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f64,
            lda: *const i32,
            tau: *const f64,
            work: *mut f64,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn dormqr_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f64,
            lda: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn dormlq_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f64,
            lda: *const i32,
            tau: *const f64,
            c: *mut f64,
            ldc: *const i32,
            work: *mut f64,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
    }
}

/// Is the Fortran reference linked in this build? `build.rs` sets this cfg when
/// it found gfortran and the reference tree.
const HAVE_FORTRAN: bool = cfg!(fortran_parity);

/// A small linear-congruential generator: deterministic, dependency-free, and
/// good enough to fill benchmark matrices with non-degenerate values.
struct Lcg(u64);
impl Lcg {
    const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Top 53 bits to a float in [-0.5, 0.5).
        ((self.0 >> 11) as f64) / (1u64 << 53) as f64 - 0.5
    }
}

/// A `len`-element vector of pseudo-random values in `[-0.5, 0.5)`.
fn filled(len: usize, seed: u64) -> Vec<f64> {
    let mut rng = Lcg::new(seed);
    (0..len).map(|_| rng.next_f64()).collect()
}

/// An `n`-by-`n` matrix that is safe to use as the coefficient of a triangular
/// solve: random off-diagonal entries with a dominant diagonal so the solve
/// stays well away from singularity (and from producing infinities that would
/// skew the timing).
fn diag_dominant(n: usize, seed: u64) -> Vec<f64> {
    let mut a = filled(n * n, seed);
    for i in 0..n {
        a[i + i * n] += n as f64 + 1.0;
    }
    a
}

/// A `len`-element vector of pseudo-random complex values.
fn filled_c(len: usize, seed: u64) -> Vec<num_core::complex::Complex<f64>> {
    let mut rng = Lcg::new(seed);
    (0..len)
        .map(|_| num_core::complex::Complex::new(rng.next_f64(), rng.next_f64()))
        .collect()
}

const N: char = 'N';

fn char_ptr(c: char) -> c_char {
    c as c_char
}

// ---------------------------------------------------------------------------
// Level 3: gemm (general matrix multiply), O(n^3)
// ---------------------------------------------------------------------------

fn bench_gemm(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgemm");
    for &n in &[64usize, 128, 256] {
        let ni = n as i32;
        let a = filled(n * n, 1);
        let b = filled(n * n, 2);
        let a_arr = FortranArray::new(&a, &[n, n]);
        let b_arr = FortranArray::new(&b, &[n, n]);

        // 2 n^3 flops (one multiply and one add per inner-product step).
        group.throughput(Throughput::Elements(2 * (n as u64).pow(3)));

        let mut c_rust = FortranArray::new(&vec![0.0; n * n], &[n, n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                lapack_rs::blas::gemm::dgemm(
                    Trans::NoTranspose,
                    Trans::NoTranspose,
                    ni,
                    ni,
                    ni,
                    1.0,
                    &a_arr,
                    ni,
                    &b_arr,
                    ni,
                    0.0,
                    &mut c_rust,
                    ni,
                )
                .unwrap();
                black_box(&c_rust);
            });
        });

        if HAVE_FORTRAN {
            let (ta, tb) = (char_ptr(N), char_ptr(N));
            let mut c_f = vec![0.0f64; n * n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    unsafe {
                        ffi::dgemm_(
                            &ta,
                            &tb,
                            &ni,
                            &ni,
                            &ni,
                            &1.0,
                            a.as_ptr(),
                            &ni,
                            b.as_ptr(),
                            &ni,
                            &0.0,
                            c_f.as_mut_ptr(),
                            &ni,
                            1,
                            1,
                        );
                    }
                    black_box(&c_f);
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Level 3: trsm (triangular solve with multiple right-hand sides), O(n^3)
// ---------------------------------------------------------------------------

fn bench_trsm(c: &mut Criterion) {
    let mut group = c.benchmark_group("dtrsm");
    for &n in &[64usize, 128, 256] {
        let ni = n as i32;
        let a = diag_dominant(n, 3);
        let a_arr = FortranArray::new(&a, &[n, n]);
        let b0 = filled(n * n, 4);
        group.throughput(Throughput::Elements((n as u64).pow(3)));

        let b_seed = FortranArray::new(&b0, &[n, n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || b_seed.clone(),
                |mut b_arr| {
                    lapack_rs::blas::trsm::dtrsm(
                        Side::Left,
                        Uplo::Lower,
                        Trans::NoTranspose,
                        Diag::NonUnit,
                        ni,
                        ni,
                        1.0,
                        &a_arr,
                        ni,
                        &mut b_arr,
                        ni,
                    )
                    .unwrap();
                    black_box(b_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let (sd, up, tr, dg) = (char_ptr('L'), char_ptr('L'), char_ptr(N), char_ptr(N));
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || b0.clone(),
                    |mut b_f| {
                        unsafe {
                            ffi::dtrsm_(
                                &sd,
                                &up,
                                &tr,
                                &dg,
                                &ni,
                                &ni,
                                &1.0,
                                a.as_ptr(),
                                &ni,
                                b_f.as_mut_ptr(),
                                &ni,
                                1,
                                1,
                                1,
                                1,
                            );
                        }
                        black_box(b_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Level 3: syrk (symmetric rank-k update), O(n^3)
// ---------------------------------------------------------------------------

fn bench_syrk(c: &mut Criterion) {
    let mut group = c.benchmark_group("dsyrk");
    for &n in &[64usize, 128, 256] {
        let ni = n as i32;
        let a = filled(n * n, 5);
        let a_arr = FortranArray::new(&a, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(3)));

        let mut c_rust = FortranArray::new(&vec![0.0; n * n], &[n, n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                lapack_rs::blas::syrk::dsyrk(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    ni,
                    ni,
                    1.0,
                    &a_arr,
                    ni,
                    0.0,
                    &mut c_rust,
                    ni,
                )
                .unwrap();
                black_box(&c_rust);
            });
        });

        if HAVE_FORTRAN {
            let (up, tr) = (char_ptr('U'), char_ptr(N));
            let mut c_f = vec![0.0f64; n * n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    unsafe {
                        ffi::dsyrk_(
                            &up,
                            &tr,
                            &ni,
                            &ni,
                            &1.0,
                            a.as_ptr(),
                            &ni,
                            &0.0,
                            c_f.as_mut_ptr(),
                            &ni,
                            1,
                            1,
                        );
                    }
                    black_box(&c_f);
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Level 2: gemv (matrix-vector product), O(n^2)
// ---------------------------------------------------------------------------

fn bench_gemv(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgemv");
    for &n in &[128usize, 512, 1024] {
        let ni = n as i32;
        let a = filled(n * n, 6);
        let x = filled(n, 7);
        let a_arr = FortranArray::new(&a, &[n, n]);
        let x_arr = FortranArray::new(&x, &[n]);
        group.throughput(Throughput::Elements(2 * (n as u64).pow(2)));

        let mut y_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                lapack_rs::blas::gemv::dgemv(
                    Trans::NoTranspose,
                    ni,
                    ni,
                    1.0,
                    &a_arr,
                    ni,
                    &x_arr,
                    1,
                    0.0,
                    &mut y_rust,
                    1,
                )
                .unwrap();
                black_box(&y_rust);
            });
        });

        if HAVE_FORTRAN {
            let tr = char_ptr(N);
            let mut y_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    unsafe {
                        ffi::dgemv_(
                            &tr,
                            &ni,
                            &ni,
                            &1.0,
                            a.as_ptr(),
                            &ni,
                            x.as_ptr(),
                            &1,
                            &0.0,
                            y_f.as_mut_ptr(),
                            &1,
                            1,
                        );
                    }
                    black_box(&y_f);
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lange (matrix norm), O(n^2). One-norm exercises column sums.
// ---------------------------------------------------------------------------

fn bench_lange(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlange_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a = filled(n * n, 8);
        let a_arr = FortranArray::new(&a, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lange::dlange(
                    Norm::One,
                    ni,
                    ni,
                    &a_arr,
                    ni,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let nm = char_ptr('1');
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::dlange_(&nm, &ni, &ni, a.as_ptr(), &ni, work_f.as_mut_ptr(), 1)
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lanst (tridiagonal matrix norm), O(n). Memory-bound.
// ---------------------------------------------------------------------------

fn bench_lanst(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlanst_one");
    for &n in &[1024usize, 1_000_000] {
        let ni = n as i32;
        let d = filled(n, 10);
        let e = filled(n.saturating_sub(1).max(1), 11);
        let d_arr = FortranArray::new(&d, &[n]);
        let e_arr = FortranArray::new(&e, &[e.len()]);
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| black_box(lapack_rs::lanst::dlanst(Norm::One, ni, &d_arr, &e_arr)));
        });

        if HAVE_FORTRAN {
            let nm = char_ptr('1');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe { ffi::dlanst_(&nm, &ni, d.as_ptr(), e.as_ptr(), 1) };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lansy / lanhe (symmetric / Hermitian matrix norm), O(n^2).
// ---------------------------------------------------------------------------

fn bench_lansy(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlansy_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a = filled(n * n, 12);
        let a_arr = FortranArray::new(&a, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lansy::dlansy(
                    Norm::One,
                    Uplo::Lower,
                    ni,
                    &a_arr,
                    ni,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul) = (char_ptr('1'), char_ptr('L'));
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::dlansy_(&nm, &ul, &ni, a.as_ptr(), &ni, work_f.as_mut_ptr(), 1, 1)
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

fn bench_lanhe(c: &mut Criterion) {
    let mut group = c.benchmark_group("zlanhe_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a = filled_c(n * n, 13);
        let a_arr = FortranArray::new(&a, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lanhe::zlanhe(
                    Norm::One,
                    Uplo::Lower,
                    ni,
                    &a_arr,
                    ni,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul) = (char_ptr('1'), char_ptr('L'));
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::zlanhe_(&nm, &ul, &ni, a.as_ptr(), &ni, work_f.as_mut_ptr(), 1, 1)
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lanhs (Hessenberg matrix norm), O(n^2).
// ---------------------------------------------------------------------------

fn bench_lanhs(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlanhs_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a = filled(n * n, 14);
        let a_arr = FortranArray::new(&a, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lanhs::dlanhs(
                    Norm::One,
                    ni,
                    &a_arr,
                    ni,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let nm = char_ptr('1');
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v =
                        unsafe { ffi::dlanhs_(&nm, &ni, a.as_ptr(), &ni, work_f.as_mut_ptr(), 1) };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lansp (packed symmetric matrix norm), O(n^2).
// ---------------------------------------------------------------------------

fn bench_lansp(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlansp_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let len = n * (n + 1) / 2;
        let ap = filled(len, 15);
        let ap_arr = FortranArray::new(&ap, &[len]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lansp::dlansp(
                    Norm::One,
                    Uplo::Lower,
                    ni,
                    &ap_arr,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul) = (char_ptr('1'), char_ptr('L'));
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::dlansp_(&nm, &ul, &ni, ap.as_ptr(), work_f.as_mut_ptr(), 1, 1)
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lanhp (packed Hermitian matrix norm), O(n^2).
// ---------------------------------------------------------------------------

fn bench_lanhp(c: &mut Criterion) {
    let mut group = c.benchmark_group("zlanhp_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let len = n * (n + 1) / 2;
        let ap = filled_c(len, 16);
        let ap_arr = FortranArray::new(&ap, &[len]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lanhp::zlanhp(
                    Norm::One,
                    Uplo::Lower,
                    ni,
                    &ap_arr,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul) = (char_ptr('1'), char_ptr('L'));
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::zlanhp_(&nm, &ul, &ni, ap.as_ptr(), work_f.as_mut_ptr(), 1, 1)
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lansb (symmetric band matrix norm), O(n*k).
// ---------------------------------------------------------------------------

fn bench_lansb(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlansb_one");
    for &n in &[256usize, 1024] {
        let (ni, ki, ldab) = (n as i32, 31_i32, 32_usize);
        let ab = filled(ldab * n, 17);
        let ab_arr = FortranArray::new(&ab, &[ldab, n]);
        group.throughput(Throughput::Elements(n as u64 * 32));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lansb::dlansb(
                    Norm::One,
                    Uplo::Lower,
                    ni,
                    ki,
                    &ab_arr,
                    ldab as i32,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul) = (char_ptr('1'), char_ptr('L'));
            let ldabi = ldab as i32;
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::dlansb_(
                            &nm,
                            &ul,
                            &ni,
                            &ki,
                            ab.as_ptr(),
                            &ldabi,
                            work_f.as_mut_ptr(),
                            1,
                            1,
                        )
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lanhb (Hermitian band matrix norm), O(n*k).
// ---------------------------------------------------------------------------

fn bench_lanhb(c: &mut Criterion) {
    let mut group = c.benchmark_group("zlanhb_one");
    for &n in &[256usize, 1024] {
        let (ni, ki, ldab) = (n as i32, 31_i32, 32_usize);
        let ab = filled_c(ldab * n, 18);
        let ab_arr = FortranArray::new(&ab, &[ldab, n]);
        group.throughput(Throughput::Elements(n as u64 * 32));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lanhb::zlanhb(
                    Norm::One,
                    Uplo::Lower,
                    ni,
                    ki,
                    &ab_arr,
                    ldab as i32,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul) = (char_ptr('1'), char_ptr('L'));
            let ldabi = ldab as i32;
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::zlanhb_(
                            &nm,
                            &ul,
                            &ni,
                            &ki,
                            ab.as_ptr(),
                            &ldabi,
                            work_f.as_mut_ptr(),
                            1,
                            1,
                        )
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: langb (general band matrix norm), O(n*(kl+ku)).
// ---------------------------------------------------------------------------

fn bench_langb(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlangb_one");
    for &n in &[256usize, 1024] {
        let (ni, kli, kui, ldab) = (n as i32, 15_i32, 15_i32, 31_usize);
        let ab = filled(ldab * n, 19);
        let ab_arr = FortranArray::new(&ab, &[ldab, n]);
        group.throughput(Throughput::Elements(n as u64 * 31));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::langb::dlangb(
                    Norm::One,
                    ni,
                    kli,
                    kui,
                    &ab_arr,
                    ldab as i32,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let nm = char_ptr('1');
            let ldabi = ldab as i32;
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::dlangb_(
                            &nm,
                            &ni,
                            &kli,
                            &kui,
                            ab.as_ptr(),
                            &ldabi,
                            work_f.as_mut_ptr(),
                            1,
                        )
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lantr (triangular matrix norm), O(n^2).
// ---------------------------------------------------------------------------

fn bench_lantr(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlantr_one");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a = filled(n * n, 20);
        let a_arr = FortranArray::new(&a, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        let mut work_rust = FortranArray::new(&vec![0.0; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::lantr::dlantr(
                    Norm::One,
                    Uplo::Lower,
                    Diag::NonUnit,
                    ni,
                    ni,
                    &a_arr,
                    ni,
                    &mut work_rust,
                ))
            });
        });

        if HAVE_FORTRAN {
            let (nm, ul, dl) = (char_ptr('1'), char_ptr('L'), char_ptr('N'));
            let mut work_f = vec![0.0f64; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v = unsafe {
                        ffi::dlantr_(
                            &nm,
                            &ul,
                            &dl,
                            &ni,
                            &ni,
                            a.as_ptr(),
                            &ni,
                            work_f.as_mut_ptr(),
                            1,
                            1,
                            1,
                        )
                    };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: langt (general tridiagonal matrix norm), O(n). Memory-bound.
// ---------------------------------------------------------------------------

fn bench_langt(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlangt_one");
    for &n in &[1024usize, 1_000_000] {
        let ni = n as i32;
        let d = filled(n, 21);
        let dl = filled(n.saturating_sub(1).max(1), 22);
        let du = filled(n.saturating_sub(1).max(1), 23);
        let d_arr = FortranArray::new(&d, &[n]);
        let dl_arr = FortranArray::new(&dl, &[dl.len()]);
        let du_arr = FortranArray::new(&du, &[du.len()]);
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                black_box(lapack_rs::langt::dlangt(
                    Norm::One,
                    ni,
                    &dl_arr,
                    &d_arr,
                    &du_arr,
                ))
            });
        });

        if HAVE_FORTRAN {
            let nm = char_ptr('1');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let v =
                        unsafe { ffi::dlangt_(&nm, &ni, dl.as_ptr(), d.as_ptr(), du.as_ptr(), 1) };
                    black_box(v)
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: laswp (row interchanges), O(n*rows). Memory-bound, in-place.
// ---------------------------------------------------------------------------

fn bench_laswp(c: &mut Criterion) {
    let m = 1024usize;
    let n = 256usize;
    let (mi, ni) = (m as i32, n as i32);
    let a = filled(m * n, 24);
    let ipiv: Vec<i32> = (0..m).map(|i| 1 + ((i * 7 + 3) % m) as i32).collect();
    let ipiv_arr = FortranArray::new(&ipiv, &[m]);

    batched_vec(
        c,
        "dlaswp",
        (m * n) as u64,
        &a,
        &[m, n],
        |arr| {
            lapack_rs::laswp::dlaswp(ni, arr, mi, 1, mi, &ipiv_arr, 1);
        },
        |v| unsafe {
            ffi::dlaswp_(&ni, v.as_mut_ptr(), &mi, &1, &mi, ipiv.as_ptr(), &1);
        },
    );
}

// ---------------------------------------------------------------------------
// LAPACK aux: zdrscl (safe reciprocal scale, complex by real), O(n).
// ---------------------------------------------------------------------------

fn bench_zdrscl(c: &mut Criterion) {
    let n = 1_000_000usize;
    let ni = n as i32;
    let x = filled_c(n, 25);
    batched_vec(
        c,
        "zdrscl",
        n as u64,
        &x,
        &[n],
        |a| {
            lapack_rs::csrscl::zdrscl(ni, 1.5, a, 1);
        },
        |v| unsafe { ffi::zdrscl_(&ni, &1.5, v.as_mut_ptr(), &1) },
    );
}

// ---------------------------------------------------------------------------
// LAPACK aux: rscl (safe reciprocal scale, same-typed scalar), O(n).
// ---------------------------------------------------------------------------

fn bench_rscl(c: &mut Criterion) {
    let n = 1_000_000usize;
    let ni = n as i32;
    let x = filled(n, 26);
    batched_vec(
        c,
        "drscl",
        n as u64,
        &x,
        &[n],
        |a| {
            lapack_rs::rscl::drscl(ni, 1.5, a, 1);
        },
        |v| unsafe { ffi::drscl_(&ni, &1.5, v.as_mut_ptr(), &1) },
    );

    let xc = filled_c(n, 27);
    let alpha = Complex::new(1.5, -0.5);
    batched_vec(
        c,
        "zrscl",
        n as u64,
        &xc,
        &[n],
        |a| {
            lapack_rs::rscl::zrscl(ni, alpha, a, 1);
        },
        |v| unsafe { ffi::zrscl_(&ni, &alpha, v.as_mut_ptr(), &1) },
    );
}

// ---------------------------------------------------------------------------
// LAPACK factorization: getf2 (LU, unblocked panel kernel), O(n^3).
// ---------------------------------------------------------------------------

fn bench_getf2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgetf2");
    for &n in &[64usize, 256] {
        let ni = n as i32;
        let a0 = diag_dominant(n, 28);
        let a_seed = FortranArray::new(&a0, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(3)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || (a_seed.clone(), FortranArray::new(&vec![0i32; n], &[n])),
                |(mut a_arr, mut ipiv)| {
                    let info = lapack_rs::getf2::dgetf2(ni, ni, &mut a_arr, ni, &mut ipiv).unwrap();
                    black_box((a_arr, info));
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0.clone(), vec![0i32; n]),
                    |(mut a_f, mut ipiv_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dgetf2_(
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                ipiv_f.as_mut_ptr(),
                                &mut info,
                            );
                        }
                        black_box((a_f, info));
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: larf (apply a Householder reflector), O(m*n).
// ---------------------------------------------------------------------------

fn bench_larf(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlarf");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let v = filled(n, 32);
        let v_arr = FortranArray::new(&v, &[n]);
        let c0 = filled(n * n, 33);
        let c_seed = FortranArray::new(&c0, &[n, n]);
        let tau = 1.3_f64;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || (c_seed.clone(), FortranArray::new(&vec![0.0; n], &[n])),
                |(mut c_arr, mut work)| {
                    lapack_rs::larf::dlarf(
                        Side::Left,
                        ni,
                        ni,
                        &v_arr,
                        1,
                        tau,
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let sd = char_ptr('L');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; n]),
                    |(mut c_f, mut work_f)| {
                        unsafe {
                            ffi::dlarf_(
                                &sd,
                                &ni,
                                &ni,
                                v.as_ptr(),
                                &1,
                                &tau,
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: larft_lvl2 (triangular factor of a block reflector), O(n*k^2).
// ---------------------------------------------------------------------------

fn bench_larft_lvl2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlarft_lvl2");
    let k = 32usize;
    let ki = k as i32;
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let v = filled(n * k, 34);
        let v_arr = FortranArray::new(&v, &[n, k]);
        // Shifted away from zero: a zero `tau` is a documented no-op branch,
        // not representative of the general case being benchmarked.
        let tau: Vec<f64> = filled(k, 35).into_iter().map(|x| x + 1.0).collect();
        let tau_arr = FortranArray::new(&tau, &[k]);
        group.throughput(Throughput::Elements((n * k * k) as u64));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || FortranArray::new(&vec![0.0; k * k], &[k, k]),
                |mut t_arr| {
                    lapack_rs::larft_lvl2::dlarft_lvl2(
                        Direct::Forward,
                        Storev::Columnwise,
                        ni,
                        ki,
                        &v_arr,
                        ni,
                        &tau_arr,
                        &mut t_arr,
                        ki,
                    )
                    .unwrap();
                    black_box(t_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let dc = char_ptr('F');
            let sc = char_ptr('C');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || vec![0.0f64; k * k],
                    |mut t_f| {
                        unsafe {
                            ffi::dlarft_lvl2_(
                                &dc,
                                &sc,
                                &ni,
                                &ki,
                                v.as_ptr(),
                                &ni,
                                tau.as_ptr(),
                                t_f.as_mut_ptr(),
                                &ki,
                                1,
                                1,
                            );
                        }
                        black_box(t_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: larf1f (apply a Householder reflector, v(1)=1 implicit), O(m*n).
// ---------------------------------------------------------------------------

fn bench_larf1f(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlarf1f");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        // v(1) is never read; the reference's own doxygen calls it
        // unstored, so this bench doesn't bother allocating a distinct
        // sentinel for it the way the parity harness does.
        let v = filled(n, 32);
        let v_arr = FortranArray::new(&v, &[n]);
        let c0 = filled(n * n, 33);
        let c_seed = FortranArray::new(&c0, &[n, n]);
        let tau = 1.3_f64;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || (c_seed.clone(), FortranArray::new(&vec![0.0; n], &[n])),
                |(mut c_arr, mut work)| {
                    lapack_rs::larf1f::dlarf1f(
                        Side::Left,
                        ni,
                        ni,
                        &v_arr,
                        1,
                        tau,
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let sd = char_ptr('L');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; n]),
                    |(mut c_f, mut work_f)| {
                        unsafe {
                            ffi::dlarf1f_(
                                &sd,
                                &ni,
                                &ni,
                                v.as_ptr(),
                                &1,
                                &tau,
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: larf1l (apply a Householder reflector, v(lastv)=1 implicit), O(m*n).
// ---------------------------------------------------------------------------

fn bench_larf1l(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlarf1l");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        // v's last entry is never read; the reference's own doxygen calls it
        // unstored, so this bench doesn't bother allocating a distinct
        // sentinel for it the way the parity harness does.
        let v = filled(n, 32);
        let v_arr = FortranArray::new(&v, &[n]);
        let c0 = filled(n * n, 33);
        let c_seed = FortranArray::new(&c0, &[n, n]);
        let tau = 1.3_f64;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || (c_seed.clone(), FortranArray::new(&vec![0.0; n], &[n])),
                |(mut c_arr, mut work)| {
                    lapack_rs::larf1l::dlarf1l(
                        Side::Left,
                        ni,
                        ni,
                        &v_arr,
                        1,
                        tau,
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let sd = char_ptr('L');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; n]),
                    |(mut c_f, mut work_f)| {
                        unsafe {
                            ffi::dlarf1l_(
                                &sd,
                                &ni,
                                &ni,
                                v.as_ptr(),
                                &1,
                                &tau,
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: geqr2 (QR, unblocked panel kernel), O(m*n^2).
// ---------------------------------------------------------------------------

fn bench_geqr2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgeqr2");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 39);
        let a_seed = FortranArray::new(&a0, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&vec![0.0; n], &[n]),
                        FortranArray::new(&vec![0.0; n], &[n]),
                    )
                },
                |(mut a_arr, mut tau, mut work)| {
                    lapack_rs::geqr2::dgeqr2(ni, ni, &mut a_arr, ni, &mut tau, &mut work).unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0.clone(), vec![0.0f64; n], vec![0.0f64; n]),
                    |(mut a_f, mut tau_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dgeqr2_(
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_mut_ptr(),
                                work_f.as_mut_ptr(),
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: geqrf (QR, blocked), O(m*n^2).
// ---------------------------------------------------------------------------

fn bench_geqrf(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgeqrf");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 40);
        let a_seed = FortranArray::new(&a0, &[n, n]);
        let lwork = n * 32; // ilaenv's NB for "DGEQRF"
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&vec![0.0; n], &[n]),
                        FortranArray::new(&vec![0.0; lwork], &[lwork]),
                    )
                },
                |(mut a_arr, mut tau, mut work)| {
                    lapack_rs::geqrf::dgeqrf(ni, ni, &mut a_arr, ni, &mut tau, &mut work).unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0.clone(), vec![0.0f64; n], vec![0.0f64; lwork]),
                    |(mut a_f, mut tau_f, mut work_f)| {
                        let mut info = 0i32;
                        let lworki = lwork as i32;
                        unsafe {
                            ffi::dgeqrf_(
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_mut_ptr(),
                                work_f.as_mut_ptr(),
                                &lworki,
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: gelq2 (LQ, unblocked panel kernel), O(m^2*n).
// ---------------------------------------------------------------------------

fn bench_gelq2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgelq2");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 44);
        let a_seed = FortranArray::new(&a0, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&vec![0.0; n], &[n]),
                        FortranArray::new(&vec![0.0; n], &[n]),
                    )
                },
                |(mut a_arr, mut tau, mut work)| {
                    lapack_rs::gelq2::dgelq2(ni, ni, &mut a_arr, ni, &mut tau, &mut work).unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0.clone(), vec![0.0f64; n], vec![0.0f64; n]),
                    |(mut a_f, mut tau_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dgelq2_(
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_mut_ptr(),
                                work_f.as_mut_ptr(),
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: gelqf (LQ, blocked), O(m^2*n).
// ---------------------------------------------------------------------------

fn bench_gelqf(c: &mut Criterion) {
    let mut group = c.benchmark_group("dgelqf");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 45);
        let a_seed = FortranArray::new(&a0, &[n, n]);
        let lwork = n * 32; // ilaenv's NB for "DGELQF"
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&vec![0.0; n], &[n]),
                        FortranArray::new(&vec![0.0; lwork], &[lwork]),
                    )
                },
                |(mut a_arr, mut tau, mut work)| {
                    lapack_rs::gelqf::dgelqf(ni, ni, &mut a_arr, ni, &mut tau, &mut work).unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0.clone(), vec![0.0f64; n], vec![0.0f64; lwork]),
                    |(mut a_f, mut tau_f, mut work_f)| {
                        let mut info = 0i32;
                        let lworki = lwork as i32;
                        unsafe {
                            ffi::dgelqf_(
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_mut_ptr(),
                                work_f.as_mut_ptr(),
                                &lworki,
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: org2r (generate Q from QR, unblocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_org2r(c: &mut Criterion) {
    let mut group = c.benchmark_group("dorg2r");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        // Genuine reflector data from a real factorization, not raw random
        // fill: org2r's bit pattern doesn't depend on it (no value-dependent
        // branching), but a realistic access pattern is a fairer comparison.
        let a0 = filled(n * n, 41);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut work_seed = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::geqrf::dgeqrf(ni, ni, &mut factored, ni, &mut tau_seed, &mut work_seed).unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&tau0, &[n]),
                        FortranArray::new(&vec![0.0; n], &[n]),
                    )
                },
                |(mut a_arr, tau, mut work)| {
                    lapack_rs::org2r::dorg2r(ni, ni, ni, &mut a_arr, ni, &tau, &mut work).unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0_factored.clone(), tau0.clone(), vec![0.0f64; n]),
                    |(mut a_f, tau_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dorg2r_(
                                &ni,
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_ptr(),
                                work_f.as_mut_ptr(),
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: orgl2 (generate Q from LQ, unblocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_orgl2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dorgl2");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 44);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut work_seed = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::gelqf::dgelqf(ni, ni, &mut factored, ni, &mut tau_seed, &mut work_seed).unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&tau0, &[n]),
                        FortranArray::new(&vec![0.0; n], &[n]),
                    )
                },
                |(mut a_arr, tau, mut work)| {
                    lapack_rs::orgl2::dorgl2(ni, ni, ni, &mut a_arr, ni, &tau, &mut work).unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0_factored.clone(), tau0.clone(), vec![0.0f64; n]),
                    |(mut a_f, tau_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dorgl2_(
                                &ni,
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_ptr(),
                                work_f.as_mut_ptr(),
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: orml2 (apply Q from LQ, unblocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_orml2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dorml2");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 45);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut work_seed = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::gelqf::dgelqf(ni, ni, &mut factored, ni, &mut tau_seed, &mut work_seed).unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        let c0 = filled(n * n, 46);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        FortranArray::new(&c0, &[n, n]),
                        FortranArray::new(&vec![0.0; n], &[n]),
                    )
                },
                |(mut c_arr, mut work)| {
                    lapack_rs::orml2::dorml2(
                        Side::Left,
                        Trans::NoTranspose,
                        ni,
                        ni,
                        ni,
                        &a_seed,
                        ni,
                        &FortranArray::new(&tau0, &[n]),
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            let sc = char_ptr('L');
            let tc = char_ptr('N');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; n]),
                    |(mut c_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dorml2_(
                                &sc,
                                &tc,
                                &ni,
                                &ni,
                                &ni,
                                a0_factored.as_ptr(),
                                &ni,
                                tau0.as_ptr(),
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                &mut info,
                                1,
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: orm2r (apply Q from QR, unblocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_orm2r(c: &mut Criterion) {
    let mut group = c.benchmark_group("dorm2r");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        // Genuine reflector data from a real factorization, same rationale
        // as org2r's benchmark: no value-dependent branching, but a
        // realistic access pattern is a fairer comparison.
        let a0 = filled(n * n, 42);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut work_seed = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::geqrf::dgeqrf(ni, ni, &mut factored, ni, &mut tau_seed, &mut work_seed).unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        let c0 = filled(n * n, 43);
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        FortranArray::new(&c0, &[n, n]),
                        FortranArray::new(&vec![0.0; n], &[n]),
                    )
                },
                |(mut c_arr, mut work)| {
                    lapack_rs::orm2r::dorm2r(
                        Side::Left,
                        Trans::NoTranspose,
                        ni,
                        ni,
                        ni,
                        &a_seed,
                        ni,
                        &FortranArray::new(&tau0, &[n]),
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            let sc = char_ptr('L');
            let tc = char_ptr('N');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; n]),
                    |(mut c_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dorm2r_(
                                &sc,
                                &tc,
                                &ni,
                                &ni,
                                &ni,
                                a0_factored.as_ptr(),
                                &ni,
                                tau0.as_ptr(),
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                &mut info,
                                1,
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: orgqr (generate Q from QR, blocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_orgqr(c: &mut Criterion) {
    let mut group = c.benchmark_group("dorgqr");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 44);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut geqrf_work = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::geqrf::dgeqrf(ni, ni, &mut factored, ni, &mut tau_seed, &mut geqrf_work)
            .unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        let lwork = n * 32;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&vec![0.0; lwork], &[lwork]),
                    )
                },
                |(mut a_arr, mut work)| {
                    lapack_rs::orgqr::dorgqr(
                        ni,
                        ni,
                        ni,
                        &mut a_arr,
                        ni,
                        &FortranArray::new(&tau0, &[n]),
                        &mut work,
                    )
                    .unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            let lworki = lwork as i32;
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0_factored.clone(), tau0.clone(), vec![0.0f64; lwork]),
                    |(mut a_f, tau_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dorgqr_(
                                &ni,
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_ptr(),
                                work_f.as_mut_ptr(),
                                &lworki,
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: orglq (generate Q from LQ, blocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_orglq(c: &mut Criterion) {
    let mut group = c.benchmark_group("dorglq");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 47);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut gelqf_work = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::gelqf::dgelqf(ni, ni, &mut factored, ni, &mut tau_seed, &mut gelqf_work)
            .unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        let lwork = n * 32;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        a_seed.clone(),
                        FortranArray::new(&vec![0.0; lwork], &[lwork]),
                    )
                },
                |(mut a_arr, mut work)| {
                    lapack_rs::orglq::dorglq(
                        ni,
                        ni,
                        ni,
                        &mut a_arr,
                        ni,
                        &FortranArray::new(&tau0, &[n]),
                        &mut work,
                    )
                    .unwrap();
                    black_box(a_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            let lworki = lwork as i32;
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (a0_factored.clone(), tau0.clone(), vec![0.0f64; lwork]),
                    |(mut a_f, tau_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dorglq_(
                                &ni,
                                &ni,
                                &ni,
                                a_f.as_mut_ptr(),
                                &ni,
                                tau_f.as_ptr(),
                                work_f.as_mut_ptr(),
                                &lworki,
                                &mut info,
                            );
                        }
                        black_box(a_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: ormqr (apply Q from QR, blocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_ormqr(c: &mut Criterion) {
    let mut group = c.benchmark_group("dormqr");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 45);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut geqrf_work = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::geqrf::dgeqrf(ni, ni, &mut factored, ni, &mut tau_seed, &mut geqrf_work)
            .unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        let c0 = filled(n * n, 46);
        let lwork = n * 64 + 65 * 64;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        FortranArray::new(&c0, &[n, n]),
                        FortranArray::new(&vec![0.0; lwork], &[lwork]),
                    )
                },
                |(mut c_arr, mut work)| {
                    lapack_rs::ormqr::dormqr(
                        Side::Left,
                        Trans::NoTranspose,
                        ni,
                        ni,
                        ni,
                        &a_seed,
                        ni,
                        &FortranArray::new(&tau0, &[n]),
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            let sc = char_ptr('L');
            let tc = char_ptr('N');
            let lworki = lwork as i32;
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; lwork]),
                    |(mut c_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dormqr_(
                                &sc,
                                &tc,
                                &ni,
                                &ni,
                                &ni,
                                a0_factored.as_ptr(),
                                &ni,
                                tau0.as_ptr(),
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                &lworki,
                                &mut info,
                                1,
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: ormlq (apply Q from LQ, blocked), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_ormlq(c: &mut Criterion) {
    let mut group = c.benchmark_group("dormlq");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a0 = filled(n * n, 47);
        let mut factored = FortranArray::new(&a0, &[n, n]);
        let mut tau_seed = FortranArray::new(&vec![0.0; n], &[n]);
        let mut gelqf_work = FortranArray::new(&vec![0.0; n * 32], &[n * 32]);
        lapack_rs::gelqf::dgelqf(ni, ni, &mut factored, ni, &mut tau_seed, &mut gelqf_work)
            .unwrap();
        let a_seed = factored;
        let tau0 = tau_seed.get_data().to_vec();
        let c0 = filled(n * n, 48);
        let lwork = n * 64 + 65 * 64;
        group.throughput(Throughput::Elements((n as u64).pow(2)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        FortranArray::new(&c0, &[n, n]),
                        FortranArray::new(&vec![0.0; lwork], &[lwork]),
                    )
                },
                |(mut c_arr, mut work)| {
                    lapack_rs::ormlq::dormlq(
                        Side::Left,
                        Trans::NoTranspose,
                        ni,
                        ni,
                        ni,
                        &a_seed,
                        ni,
                        &FortranArray::new(&tau0, &[n]),
                        &mut c_arr,
                        ni,
                        &mut work,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let a0_factored = a_seed.get_data().to_vec();
            let sc = char_ptr('L');
            let tc = char_ptr('N');
            let lworki = lwork as i32;
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; lwork]),
                    |(mut c_f, mut work_f)| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dormlq_(
                                &sc,
                                &tc,
                                &ni,
                                &ni,
                                &ni,
                                a0_factored.as_ptr(),
                                &ni,
                                tau0.as_ptr(),
                                c_f.as_mut_ptr(),
                                &ni,
                                work_f.as_mut_ptr(),
                                &lworki,
                                &mut info,
                                1,
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: larfb (apply a block reflector), O(m*n*k).
// ---------------------------------------------------------------------------

fn bench_larfb(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlarfb");
    let k = 32usize;
    let ki = k as i32;
    for &n in &[256usize, 1024] {
        let m = n;
        let mi = m as i32;
        let ni = n as i32;
        let v = filled(m * k, 36);
        let v_arr = FortranArray::new(&v, &[m, k]);
        let t = filled(k * k, 37);
        let t_arr = FortranArray::new(&t, &[k, k]);
        let c0 = filled(m * n, 38);
        let c_seed = FortranArray::new(&c0, &[m, n]);
        group.throughput(Throughput::Elements((m * n * k) as u64));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || {
                    (
                        c_seed.clone(),
                        FortranArray::new(&vec![0.0; n * k], &[n, k]),
                    )
                },
                |(mut c_arr, mut work)| {
                    lapack_rs::larfb::dlarfb(
                        Side::Left,
                        Trans::NoTranspose,
                        Direct::Forward,
                        Storev::Columnwise,
                        mi,
                        ni,
                        ki,
                        &v_arr,
                        mi,
                        &t_arr,
                        ki,
                        &mut c_arr,
                        mi,
                        &mut work,
                        ni,
                    )
                    .unwrap();
                    black_box(c_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let sd = char_ptr('L');
            let tc = char_ptr('N');
            let dc = char_ptr('F');
            let sc = char_ptr('C');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || (c0.clone(), vec![0.0f64; n * k]),
                    |(mut c_f, mut work_f)| {
                        unsafe {
                            ffi::dlarfb_(
                                &sd,
                                &tc,
                                &dc,
                                &sc,
                                &mi,
                                &ni,
                                &ki,
                                v.as_ptr(),
                                &mi,
                                t.as_ptr(),
                                &ki,
                                c_f.as_mut_ptr(),
                                &mi,
                                work_f.as_mut_ptr(),
                                &ni,
                                1,
                                1,
                                1,
                                1,
                            );
                        }
                        black_box(c_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lacn2 (1-norm estimate via reverse communication), O(n) per
// call, driven to convergence (a handful of calls) against a fixed matrix.
// ---------------------------------------------------------------------------

fn bench_lacn2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlacn2");
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let a = filled(n * n, 39);
        group.throughput(Throughput::Elements(n as u64));

        // Applies A*x (kase=1) or Aᵀ*x (kase=2) in place, the same
        // caller-side work the parity harness does — a plain O(n^2) loop,
        // not a call into `gemv`, so this benchmark measures `lacn2` itself
        // rather than `gemv`'s.
        let apply = |a: &[f64], x: &[f64], kase: i32, out: &mut [f64]| {
            for (i, out_i) in out.iter_mut().enumerate().take(n) {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate().take(n) {
                    let (row, col) = if kase == 1 { (i, j) } else { (j, i) };
                    sum += a[col * n + row] * xj;
                }
                *out_i = sum;
            }
        };

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                let mut v = FortranArray::new(&vec![0.0; n], &[n]);
                let mut x = FortranArray::new(&vec![0.0; n], &[n]);
                let mut isgn = FortranArray::new(&vec![0i32; n], &[n]);
                let mut est = 0.0;
                let mut kase = 0;
                let mut isave = [0i32; 3];
                loop {
                    lapack_rs::lacn2::dlacn2(
                        ni, &mut v, &mut x, &mut isgn, &mut est, &mut kase, &mut isave,
                    );
                    if kase == 0 {
                        break;
                    }
                    let mut next = vec![0.0; n];
                    apply(&a, x.get_data(), kase, &mut next);
                    x = FortranArray::new(&next, &[n]);
                }
                black_box(est);
            });
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    let mut v = vec![0.0f64; n];
                    let mut x = vec![0.0f64; n];
                    let mut isgn = vec![0i32; n];
                    let mut est = 0.0f64;
                    let mut kase = 0i32;
                    let mut isave = [0i32; 3];
                    loop {
                        unsafe {
                            ffi::dlacn2_(
                                &ni,
                                v.as_mut_ptr(),
                                x.as_mut_ptr(),
                                isgn.as_mut_ptr(),
                                &mut est,
                                &mut kase,
                                isave.as_mut_ptr(),
                            );
                        }
                        if kase == 0 {
                            break;
                        }
                        let mut next = vec![0.0; n];
                        apply(&a, &x, kase, &mut next);
                        x = next;
                    }
                    black_box(est);
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: larft (triangular factor of a block reflector, general/
// recursive), O(n*k^2). `k = 128` is well above `ilaenv`'s `NX = 64`
// crossover for `"?LARFT"`, so this actually exercises the recursive split
// (into two `k = 64` halves, each still at the `larft_lvl2` boundary) rather
// than only the base-case passthrough `bench_larft_lvl2` already covers.
// ---------------------------------------------------------------------------

fn bench_larft(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlarft");
    let k = 128usize;
    let ki = k as i32;
    for &n in &[256usize, 1024] {
        let ni = n as i32;
        let v = filled(n * k, 36);
        let v_arr = FortranArray::new(&v, &[n, k]);
        let tau: Vec<f64> = filled(k, 37).into_iter().map(|x| x + 1.0).collect();
        let tau_arr = FortranArray::new(&tau, &[k]);
        group.throughput(Throughput::Elements((n * k * k) as u64));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || FortranArray::new(&vec![0.0; k * k], &[k, k]),
                |mut t_arr| {
                    lapack_rs::larft::dlarft(
                        Direct::Forward,
                        Storev::Columnwise,
                        ni,
                        ki,
                        &v_arr,
                        ni,
                        &tau_arr,
                        &mut t_arr,
                        ki,
                    )
                    .unwrap();
                    black_box(t_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let dc = char_ptr('F');
            let sc = char_ptr('C');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || vec![0.0f64; k * k],
                    |mut t_f| {
                        unsafe {
                            ffi::dlarft_(
                                &dc,
                                &sc,
                                &ni,
                                &ki,
                                v.as_ptr(),
                                &ni,
                                tau.as_ptr(),
                                t_f.as_mut_ptr(),
                                &ki,
                                1,
                                1,
                            );
                        }
                        black_box(t_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK factorization: potf2 (Cholesky, unblocked panel kernel), O(n^3).
// ---------------------------------------------------------------------------

fn bench_potf2(c: &mut Criterion) {
    let mut group = c.benchmark_group("dpotf2");
    for &n in &[64usize, 256] {
        let ni = n as i32;
        let a0 = diag_dominant(n, 29);
        let a_seed = FortranArray::new(&a0, &[n, n]);
        group.throughput(Throughput::Elements((n as u64).pow(3)));

        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || a_seed.clone(),
                |mut a_arr| {
                    let info = lapack_rs::potf2::dpotf2(Uplo::Lower, ni, &mut a_arr, ni).unwrap();
                    black_box((a_arr, info));
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            let ul = char_ptr('L');
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || a0.clone(),
                    |mut a_f| {
                        let mut info = 0i32;
                        unsafe {
                            ffi::dpotf2_(&ul, &ni, a_f.as_mut_ptr(), &ni, &mut info, 1);
                        }
                        black_box((a_f, info));
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// LAPACK aux: lamrg (merge two sorted sequences), O(n).
// ---------------------------------------------------------------------------

fn bench_lamrg(c: &mut Criterion) {
    let mut group = c.benchmark_group("dlamrg");
    for &n in &[1024usize, 1_000_000] {
        let (n1, n2) = (n / 2, n - n / 2);
        let mut run1 = filled(n1, 30);
        let mut run2 = filled(n2, 31);
        run1.sort_by(|a, b| a.partial_cmp(b).unwrap());
        run2.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut a = run1;
        a.extend(run2);
        let a_arr = FortranArray::new(&a, &[n]);
        let (n1i, n2i) = (n1 as i32, n2 as i32);
        group.throughput(Throughput::Elements(n as u64));

        let mut index_rust = FortranArray::new(&vec![0i32; n], &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter(|| {
                lapack_rs::lamrg::dlamrg(n1i, n2i, &a_arr, 1, 1, &mut index_rust);
                black_box(&index_rust);
            });
        });

        if HAVE_FORTRAN {
            let mut index_f = vec![0i32; n];
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter(|| {
                    unsafe {
                        ffi::dlamrg_(&n1i, &n2i, a.as_ptr(), &1, &1, index_f.as_mut_ptr());
                    }
                    black_box(&index_f);
                });
            });
        }
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Level 1: axpy (y += a*x), O(n), memory-bound
// ---------------------------------------------------------------------------

fn bench_axpy(c: &mut Criterion) {
    let mut group = c.benchmark_group("daxpy");
    for &n in &[10_000usize, 1_000_000] {
        let ni = n as i32;
        let x = filled(n, 9);
        let x_arr = FortranArray::new(&x, &[n]);
        let y0 = filled(n, 10);
        group.throughput(Throughput::Elements(n as u64));

        let y_seed = FortranArray::new(&y0, &[n]);
        group.bench_with_input(BenchmarkId::new("rust", n), &n, |bn, _| {
            bn.iter_batched(
                || y_seed.clone(),
                |mut y_arr| {
                    lapack_rs::blas::axpy::daxpy(ni, 1.5, &x_arr, 1, &mut y_arr, 1);
                    black_box(y_arr);
                },
                BatchSize::SmallInput,
            );
        });

        if HAVE_FORTRAN {
            group.bench_with_input(BenchmarkId::new("fortran", n), &n, |bn, _| {
                bn.iter_batched(
                    || y0.clone(),
                    |mut y_f| {
                        unsafe {
                            ffi::daxpy_(&ni, &1.5, x.as_ptr(), &1, y_f.as_mut_ptr(), &1);
                        }
                        black_box(y_f);
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

/// Runs a Rust closure and (if the reference is linked) a Fortran closure under
/// one group, labelling them `rust` / `fortran`. For read-only kernels and those
/// that overwrite a reused output (e.g. `beta = 0`); accumulating kernels use
/// `iter_batched` inline instead so their buffer is reset each iteration.
fn pair<R1, R2>(
    c: &mut Criterion,
    name: &str,
    elems: u64,
    mut rust: impl FnMut() -> R1,
    mut fortran: impl FnMut() -> R2,
) {
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Elements(elems));
    g.bench_function("rust", |b| b.iter(|| black_box(rust())));
    if HAVE_FORTRAN {
        g.bench_function("fortran", |b| b.iter(|| black_box(fortran())));
    }
    g.finish();
}

// ---------------------------------------------------------------------------
// Level 1 (vectors), O(n)
// ---------------------------------------------------------------------------

fn bench_l1(c: &mut Criterion) {
    let n = 100_000usize;
    let ni = n as i32;
    let xd = filled(n, 20);
    let yd = filled(n, 21);
    let xc = filled_c(n, 22);
    let xda = FortranArray::new(&xd, &[n]);
    let yda = FortranArray::new(&yd, &[n]);
    let xca = FortranArray::new(&xc, &[n]);
    let e = n as u64;

    pair(
        c,
        "dasum",
        e,
        || lapack_rs::blas::asum::dasum(ni, &xda, 1),
        || unsafe { ffi::dasum_(&ni, xd.as_ptr(), &1) },
    );
    pair(
        c,
        "dnrm2",
        e,
        || lapack_rs::blas::nrm2::dnrm2(ni, &xda, 1),
        || unsafe { ffi::dnrm2_(&ni, xd.as_ptr(), &1) },
    );
    pair(
        c,
        "ddot",
        e,
        || lapack_rs::blas::dot::ddot(ni, &xda, 1, &yda, 1),
        || unsafe { ffi::ddot_(&ni, xd.as_ptr(), &1, yd.as_ptr(), &1) },
    );
    pair(
        c,
        "idamax",
        e,
        || lapack_rs::blas::iamax::idamax(ni, &xda, 1),
        || unsafe { ffi::idamax_(&ni, xd.as_ptr(), &1) },
    );
    pair(
        c,
        "dzsum1",
        e,
        || lapack_rs::sum1::dzsum1(ni, &xca, 1),
        || unsafe { ffi::dzsum1_(&ni, xc.as_ptr(), &1) },
    );
    pair(
        c,
        "izmax1",
        e,
        || lapack_rs::imax1::izmax1(ni, &xca, 1),
        || unsafe { ffi::izmax1_(&ni, xc.as_ptr(), &1) },
    );

    // dscal: scales x in place -> reset each iteration.
    batched_vec(
        c,
        "dscal",
        e,
        &xd,
        &[n],
        |a| {
            lapack_rs::blas::scal::dscal(ni, 1.5, a, 1);
        },
        |v| unsafe { ffi::dscal_(&ni, &1.5, v.as_mut_ptr(), &1) },
    );

    // dcopy: fully overwrites y each iteration, so one array is built up front
    // and reused (rebuilding it per iteration would time a spurious copy).
    {
        let mut ya = FortranArray::new(&yd, &[n]);
        let mut yf = yd.clone();
        pair(
            c,
            "dcopy",
            e,
            || {
                lapack_rs::blas::copy::dcopy(ni, &xda, 1, &mut ya, 1);
                ya.get_data()[0]
            },
            || unsafe {
                ffi::dcopy_(&ni, xd.as_ptr(), &1, yf.as_mut_ptr(), &1);
                yf[0]
            },
        );
    }

    // dswap / drot: norm-preserving, values stay bounded across iterations, so
    // the arrays are built once and reused (no per-iteration allocation).
    {
        let mut xa = FortranArray::new(&xd, &[n]);
        let mut ya = FortranArray::new(&yd, &[n]);
        let mut xf = xd.clone();
        let mut yf = yd.clone();
        pair(
            c,
            "dswap",
            e,
            || {
                lapack_rs::blas::swap::dswap(ni, &mut xa, 1, &mut ya, 1);
                xa.get_data()[0]
            },
            || unsafe {
                ffi::dswap_(&ni, xf.as_mut_ptr(), &1, yf.as_mut_ptr(), &1);
                xf[0]
            },
        );
    }
    {
        let (cs, sn) = (0.6f64, 0.8f64);
        let mut xa = FortranArray::new(&xd, &[n]);
        let mut ya = FortranArray::new(&yd, &[n]);
        let mut xf = xd.clone();
        let mut yf = yd.clone();
        pair(
            c,
            "drot",
            e,
            || {
                lapack_rs::blas::rot::drot(ni, &mut xa, 1, &mut ya, 1, cs, sn);
                xa.get_data()[0]
            },
            || unsafe {
                ffi::drot_(&ni, xf.as_mut_ptr(), &1, yf.as_mut_ptr(), &1, &cs, &sn);
                xf[0]
            },
        );
    }
}

/// For kernels that mutate their input: each iteration gets a fresh copy so the
/// operation always starts from the same data. The reset copy is done in
/// `iter_batched`'s *setup* (which criterion excludes from the timing) — the
/// Rust side clones a prebuilt `FortranArray`, so no array construction happens
/// on the measured path, making the comparison against the raw Fortran pointer
/// fair for memory-bound kernels.
fn batched_vec<T: Number>(
    c: &mut Criterion,
    name: &str,
    elems: u64,
    seed: &[T],
    shape: &[usize],
    mut rust: impl FnMut(&mut FortranArray<T>),
    mut fortran: impl FnMut(&mut [T]),
) {
    let rseed = FortranArray::new(seed, shape);
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Elements(elems));
    g.bench_function("rust", |b| {
        b.iter_batched(
            || rseed.clone(),
            |mut a| rust(&mut a),
            BatchSize::SmallInput,
        );
    });
    if HAVE_FORTRAN {
        g.bench_function("fortran", |b| {
            b.iter_batched(
                || seed.to_vec(),
                |mut v| fortran(&mut v),
                BatchSize::SmallInput,
            );
        });
    }
    g.finish();
}

// ---------------------------------------------------------------------------
// Level 2 dense, O(n^2)
// ---------------------------------------------------------------------------

fn bench_l2_dense(c: &mut Criterion) {
    let n = 1024usize;
    let ni = n as i32;
    let a = filled(n * n, 30);
    let x = filled(n, 31);
    let y = filled(n, 32);
    let aa = FortranArray::new(&a, &[n, n]);
    let xa = FortranArray::new(&x, &[n]);
    let e = (n * n) as u64;
    let (up, tr, dg) = (char_ptr('U'), char_ptr(N), char_ptr('U'));

    // dsymv: y := alpha*A*x + beta*y (beta=0 -> reuse y).
    {
        let mut yr = y.clone();
        let mut yf = y.clone();
        pair(
            c,
            "dsymv",
            e,
            || {
                let mut ya = FortranArray::new(&yr, &[n]);
                lapack_rs::blas::symv::dsymv(
                    Uplo::Upper,
                    ni,
                    1.0,
                    &aa,
                    ni,
                    &xa,
                    1,
                    0.0,
                    &mut ya,
                    1,
                )
                .unwrap();
                yr = ya.get_data().to_vec();
            },
            || unsafe {
                ffi::dsymv_(
                    &up,
                    &ni,
                    &1.0,
                    a.as_ptr(),
                    &ni,
                    x.as_ptr(),
                    &1,
                    &0.0,
                    yf.as_mut_ptr(),
                    &1,
                    1,
                );
            },
        );
    }

    // dtrmv / dtrsv: x := op(A)*x in place -> reset. Unit diagonal keeps the
    // solve well conditioned.
    batched_vec(
        c,
        "dtrmv",
        e,
        &x,
        &[n],
        |xv| {
            lapack_rs::blas::trmv::dtrmv(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                &aa,
                ni,
                xv,
                1,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtrmv_(
                &up,
                &tr,
                &dg,
                &ni,
                a.as_ptr(),
                &ni,
                v.as_mut_ptr(),
                &1,
                1,
                1,
                1,
            );
        },
    );
    batched_vec(
        c,
        "dtrsv",
        e,
        &x,
        &[n],
        |xv| {
            lapack_rs::blas::trsv::dtrsv(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                &aa,
                ni,
                xv,
                1,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtrsv_(
                &up,
                &tr,
                &dg,
                &ni,
                a.as_ptr(),
                &ni,
                v.as_mut_ptr(),
                &1,
                1,
                1,
                1,
            );
        },
    );

    // dger / dsyr / dsyr2: rank updates accumulate into A -> reset A.
    batched_vec(
        c,
        "dger",
        e,
        &a,
        &[n, n],
        |av| {
            lapack_rs::blas::ger::dger(
                ni,
                ni,
                1.0,
                &xa,
                1,
                &FortranArray::new(&y, &[n]),
                1,
                av,
                ni,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dger_(
                &ni,
                &ni,
                &1.0,
                x.as_ptr(),
                &1,
                y.as_ptr(),
                &1,
                v.as_mut_ptr(),
                &ni,
            );
        },
    );
    batched_vec(
        c,
        "dsyr",
        e,
        &a,
        &[n, n],
        |av| {
            lapack_rs::blas::syr::dsyr(Uplo::Upper, ni, 1.0, &xa, 1, av, ni).unwrap();
        },
        |v| unsafe { ffi::dsyr_(&up, &ni, &1.0, x.as_ptr(), &1, v.as_mut_ptr(), &ni, 1) },
    );
    batched_vec(
        c,
        "dsyr2",
        e,
        &a,
        &[n, n],
        |av| {
            lapack_rs::blas::syr2::dsyr2(
                Uplo::Upper,
                ni,
                1.0,
                &xa,
                1,
                &FortranArray::new(&y, &[n]),
                1,
                av,
                ni,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dsyr2_(
                &up,
                &ni,
                &1.0,
                x.as_ptr(),
                &1,
                y.as_ptr(),
                &1,
                v.as_mut_ptr(),
                &ni,
                1,
            );
        },
    );
}

// ---------------------------------------------------------------------------
// Level 2 banded / packed, O(n * band) and O(n^2)
// ---------------------------------------------------------------------------

fn bench_l2_banded(c: &mut Criterion) {
    let n = 1024usize;
    let ni = n as i32;
    let k = 32i32;
    let lda = (2 * k + 1) as usize; // enough rows for gbmv (kl+ku+1) and band mv (k+1)
    let ab = filled(lda * n, 40);
    let x = filled(n, 41);
    let y = filled(n, 42);
    let aba = FortranArray::new(&ab, &[lda, n]);
    let xa = FortranArray::new(&x, &[n]);
    let e = (n * lda) as u64;
    let (up, tr, dg) = (char_ptr('U'), char_ptr(N), char_ptr('U'));
    let ldai = lda as i32;

    // dgbmv: general banded matvec.
    {
        let mut yr = y.clone();
        let mut yf = y.clone();
        pair(
            c,
            "dgbmv",
            e,
            || {
                let mut ya = FortranArray::new(&yr, &[n]);
                lapack_rs::blas::gbmv::dgbmv(
                    Trans::NoTranspose,
                    ni,
                    ni,
                    k,
                    k,
                    1.0,
                    &aba,
                    ldai,
                    &xa,
                    1,
                    0.0,
                    &mut ya,
                    1,
                )
                .unwrap();
                yr = ya.get_data().to_vec();
            },
            || unsafe {
                ffi::dgbmv_(
                    &tr,
                    &ni,
                    &ni,
                    &k,
                    &k,
                    &1.0,
                    ab.as_ptr(),
                    &ldai,
                    x.as_ptr(),
                    &1,
                    &0.0,
                    yf.as_mut_ptr(),
                    &1,
                    1,
                );
            },
        );
    }

    // dsbmv: symmetric banded matvec (band A stored in k+1 rows; lda>=k+1 ok).
    {
        let mut yr = y.clone();
        let mut yf = y.clone();
        pair(
            c,
            "dsbmv",
            e,
            || {
                let mut ya = FortranArray::new(&yr, &[n]);
                lapack_rs::blas::sbmv::dsbmv(
                    Uplo::Upper,
                    ni,
                    k,
                    1.0,
                    &aba,
                    ldai,
                    &xa,
                    1,
                    0.0,
                    &mut ya,
                    1,
                )
                .unwrap();
                yr = ya.get_data().to_vec();
            },
            || unsafe {
                ffi::dsbmv_(
                    &up,
                    &ni,
                    &k,
                    &1.0,
                    ab.as_ptr(),
                    &ldai,
                    x.as_ptr(),
                    &1,
                    &0.0,
                    yf.as_mut_ptr(),
                    &1,
                    1,
                );
            },
        );
    }

    // dtbmv / dtbsv: triangular banded, x in place -> reset. Unit diagonal.
    batched_vec(
        c,
        "dtbmv",
        e,
        &x,
        &[n],
        |xv| {
            lapack_rs::blas::tbmv::dtbmv(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                k,
                &aba,
                ldai,
                xv,
                1,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtbmv_(
                &up,
                &tr,
                &dg,
                &ni,
                &k,
                ab.as_ptr(),
                &ldai,
                v.as_mut_ptr(),
                &1,
                1,
                1,
                1,
            );
        },
    );
    batched_vec(
        c,
        "dtbsv",
        e,
        &x,
        &[n],
        |xv| {
            lapack_rs::blas::tbsv::dtbsv(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                k,
                &aba,
                ldai,
                xv,
                1,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtbsv_(
                &up,
                &tr,
                &dg,
                &ni,
                &k,
                ab.as_ptr(),
                &ldai,
                v.as_mut_ptr(),
                &1,
                1,
                1,
                1,
            );
        },
    );
}

fn bench_l2_packed(c: &mut Criterion) {
    let n = 512usize;
    let ni = n as i32;
    let plen = n * (n + 1) / 2;
    let ap = filled(plen, 50);
    let x = filled(n, 51);
    let y = filled(n, 52);
    let apa = FortranArray::new(&ap, &[plen]);
    let xa = FortranArray::new(&x, &[n]);
    let e = plen as u64;
    let (up, tr, dg) = (char_ptr('U'), char_ptr(N), char_ptr('U'));

    // dspmv: symmetric packed matvec (beta=0 -> reuse y).
    {
        let mut yr = y.clone();
        let mut yf = y.clone();
        pair(
            c,
            "dspmv",
            e,
            || {
                let mut ya = FortranArray::new(&yr, &[n]);
                lapack_rs::blas::spmv::dspmv(Uplo::Upper, ni, 1.0, &apa, &xa, 1, 0.0, &mut ya, 1)
                    .unwrap();
                yr = ya.get_data().to_vec();
            },
            || unsafe {
                ffi::dspmv_(
                    &up,
                    &ni,
                    &1.0,
                    ap.as_ptr(),
                    x.as_ptr(),
                    &1,
                    &0.0,
                    yf.as_mut_ptr(),
                    &1,
                    1,
                );
            },
        );
    }

    // dtpmv / dtpsv: triangular packed, x in place -> reset. Unit diagonal.
    batched_vec(
        c,
        "dtpmv",
        e,
        &x,
        &[n],
        |xv| {
            lapack_rs::blas::tpmv::dtpmv(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                &apa,
                xv,
                1,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtpmv_(&up, &tr, &dg, &ni, ap.as_ptr(), v.as_mut_ptr(), &1, 1, 1, 1);
        },
    );
    batched_vec(
        c,
        "dtpsv",
        e,
        &x,
        &[n],
        |xv| {
            lapack_rs::blas::tpsv::dtpsv(
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                &apa,
                xv,
                1,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtpsv_(&up, &tr, &dg, &ni, ap.as_ptr(), v.as_mut_ptr(), &1, 1, 1, 1);
        },
    );

    // dspr / dspr2: packed rank updates accumulate into ap -> reset.
    batched_vec(
        c,
        "dspr",
        e,
        &ap,
        &[plen],
        |apv| {
            lapack_rs::blas::spr::dspr(Uplo::Upper, ni, 1.0, &xa, 1, apv).unwrap();
        },
        |v| unsafe { ffi::dspr_(&up, &ni, &1.0, x.as_ptr(), &1, v.as_mut_ptr(), 1) },
    );
    batched_vec(
        c,
        "dspr2",
        e,
        &ap,
        &[plen],
        |apv| {
            lapack_rs::blas::spr2::dspr2(
                Uplo::Upper,
                ni,
                1.0,
                &xa,
                1,
                &FortranArray::new(&y, &[n]),
                1,
                apv,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dspr2_(
                &up,
                &ni,
                &1.0,
                x.as_ptr(),
                &1,
                y.as_ptr(),
                &1,
                v.as_mut_ptr(),
                1,
            );
        },
    );
}

// ---------------------------------------------------------------------------
// Level 3 (beyond the flagship gemm/syrk/trsm), O(n^3)
// ---------------------------------------------------------------------------

fn bench_l3_extra(c: &mut Criterion) {
    let n = 256usize;
    let ni = n as i32;
    let a = filled(n * n, 60);
    let b = filled(n * n, 61);
    let ac = filled_c(n * n, 62);
    let aa = FortranArray::new(&a, &[n, n]);
    let ba = FortranArray::new(&b, &[n, n]);
    let aca = FortranArray::new(&ac, &[n, n]);
    let e = (n as u64).pow(3);
    let (sd, up, tr) = (char_ptr('L'), char_ptr('U'), char_ptr(N));

    // dsymm / dsyr2k / zherk: output into C with beta=0 -> reuse.
    {
        let mut cr = vec![0.0f64; n * n];
        let mut cf = vec![0.0f64; n * n];
        pair(
            c,
            "dsymm",
            e,
            || {
                let mut ca = FortranArray::new(&cr, &[n, n]);
                lapack_rs::blas::symm::dsymm(
                    Side::Left,
                    Uplo::Upper,
                    ni,
                    ni,
                    1.0,
                    &aa,
                    ni,
                    &ba,
                    ni,
                    0.0,
                    &mut ca,
                    ni,
                )
                .unwrap();
                cr = ca.get_data().to_vec();
            },
            || unsafe {
                ffi::dsymm_(
                    &sd,
                    &up,
                    &ni,
                    &ni,
                    &1.0,
                    a.as_ptr(),
                    &ni,
                    b.as_ptr(),
                    &ni,
                    &0.0,
                    cf.as_mut_ptr(),
                    &ni,
                    1,
                    1,
                );
            },
        );
    }
    {
        let mut cr = vec![0.0f64; n * n];
        let mut cf = vec![0.0f64; n * n];
        pair(
            c,
            "dsyr2k",
            e,
            || {
                let mut ca = FortranArray::new(&cr, &[n, n]);
                lapack_rs::blas::syr2k::dsyr2k(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    ni,
                    ni,
                    1.0,
                    &aa,
                    ni,
                    &ba,
                    ni,
                    0.0,
                    &mut ca,
                    ni,
                )
                .unwrap();
                cr = ca.get_data().to_vec();
            },
            || unsafe {
                ffi::dsyr2k_(
                    &up,
                    &tr,
                    &ni,
                    &ni,
                    &1.0,
                    a.as_ptr(),
                    &ni,
                    b.as_ptr(),
                    &ni,
                    &0.0,
                    cf.as_mut_ptr(),
                    &ni,
                    1,
                    1,
                );
            },
        );
    }
    {
        let zero = Complex::new(0.0, 0.0);
        let mut cr = vec![zero; n * n];
        let mut cf = vec![zero; n * n];
        pair(
            c,
            "zherk",
            e,
            || {
                let mut ca = FortranArray::new(&cr, &[n, n]);
                lapack_rs::blas::herk::zherk(
                    Uplo::Upper,
                    Trans::NoTranspose,
                    ni,
                    ni,
                    1.0,
                    &aca,
                    ni,
                    0.0,
                    &mut ca,
                    ni,
                )
                .unwrap();
                cr = ca.get_data().to_vec();
            },
            || unsafe {
                ffi::zherk_(
                    &up,
                    &tr,
                    &ni,
                    &ni,
                    &1.0,
                    ac.as_ptr(),
                    &ni,
                    &0.0,
                    cf.as_mut_ptr(),
                    &ni,
                    1,
                    1,
                );
            },
        );
    }

    // dtrmm: B := alpha*op(A)*B in place -> reset.
    batched_vec(
        c,
        "dtrmm",
        e,
        &b,
        &[n, n],
        |bv| {
            lapack_rs::blas::trmm::dtrmm(
                Side::Left,
                Uplo::Upper,
                Trans::NoTranspose,
                Diag::Unit,
                ni,
                ni,
                1.0,
                &aa,
                ni,
                bv,
                ni,
            )
            .unwrap();
        },
        |v| unsafe {
            ffi::dtrmm_(
                &sd,
                &up,
                &tr,
                &char_ptr('U'),
                &ni,
                &ni,
                &1.0,
                a.as_ptr(),
                &ni,
                v.as_mut_ptr(),
                &ni,
                1,
                1,
                1,
                1,
            );
        },
    );
}

// ---------------------------------------------------------------------------
// LAPACK auxiliary (array), O(n) / O(n^2)
// ---------------------------------------------------------------------------

fn bench_aux(c: &mut Criterion) {
    let n = 1024usize;
    let ni = n as i32;
    let a = filled(n * n, 70);
    let aa = FortranArray::new(&a, &[n, n]);
    let n2 = (n * n) as u64;

    // dlacpy: fully overwrites B, so build the array once and reuse it
    // (rebuilding per iteration would time a spurious O(n^2) copy against the
    // O(n^2) kernel).
    {
        let mut ba = FortranArray::new(&vec![0.0f64; n * n], &[n, n]);
        let mut bf = vec![0.0f64; n * n];
        pair(
            c,
            "dlacpy",
            n2,
            || {
                lapack_rs::lacpy::dlacpy(None, ni, ni, &aa, ni, &mut ba, ni);
                ba.get_data()[0]
            },
            || unsafe {
                let full = char_ptr('A');
                ffi::dlacpy_(&full, &ni, &ni, a.as_ptr(), &ni, bf.as_mut_ptr(), &ni, 1);
                bf[0]
            },
        );
    }

    // dlaset: fills the whole matrix, so build the array once and reuse.
    {
        let mut av = FortranArray::new(&vec![0.0f64; n * n], &[n, n]);
        let mut af = vec![0.0f64; n * n];
        pair(
            c,
            "dlaset",
            n2,
            || {
                lapack_rs::laset::dlaset(None, ni, ni, 1.0, 2.0, &mut av, ni);
                av.get_data()[0]
            },
            || unsafe {
                let full = char_ptr('A');
                ffi::dlaset_(&full, &ni, &ni, &1.0, &2.0, af.as_mut_ptr(), &ni, 1);
                af[0]
            },
        );
    }

    // iladlc / iladlr: last non-zero column / row scan.
    pair(
        c,
        "iladlc",
        n2,
        || lapack_rs::ilalc::iladlc(ni, ni, &aa, ni),
        || unsafe { ffi::iladlc_(&ni, &ni, a.as_ptr(), &ni) },
    );
    pair(
        c,
        "iladlr",
        n2,
        || lapack_rs::ilalr::iladlr(ni, ni, &aa, ni),
        || unsafe { ffi::iladlr_(&ni, &ni, a.as_ptr(), &ni) },
    );

    // dlarscl2: scale columns of X by 1/d in place -> reset.
    {
        let d = filled(n, 71).iter().map(|v| v + 2.0).collect::<Vec<_>>();
        let x = filled(n * n, 72);
        let da = FortranArray::new(&d, &[n]);
        batched_vec(
            c,
            "dlarscl2",
            n2,
            &x,
            &[n, n],
            |xv| {
                lapack_rs::larscl2::dlarscl2(ni, ni, &da, xv, ni).unwrap();
            },
            |v| unsafe { ffi::dlarscl2_(&ni, &ni, d.as_ptr(), v.as_mut_ptr(), &ni) },
        );
    }

    // Vector-shaped aux: dlassq (read-only), zlacgv (conjugate in place).
    {
        let m = 100_000usize;
        let mi = m as i32;
        let xv = filled(m, 73);
        let xva = FortranArray::new(&xv, &[m]);
        let mut g = c.benchmark_group("dlassq");
        g.throughput(Throughput::Elements(m as u64));
        g.bench_function("rust", |b| {
            b.iter(|| {
                let (mut sc, mut ss) = (0.0f64, 1.0f64);
                lapack_rs::lassq::dlassq(mi, &xva, 1, &mut sc, &mut ss);
                black_box((sc, ss))
            });
        });
        if HAVE_FORTRAN {
            g.bench_function("fortran", |b| {
                b.iter(|| {
                    let (mut sc, mut ss) = (0.0f64, 1.0f64);
                    unsafe { ffi::dlassq_(&mi, xv.as_ptr(), &1, &mut sc, &mut ss) };
                    black_box((sc, ss))
                });
            });
        }
        g.finish();

        let xc = filled_c(m, 74);
        batched_vec(
            c,
            "zlacgv",
            m as u64,
            &xc,
            &[m],
            |xa| {
                lapack_rs::lacgv::zlacgv(mi, xa, 1);
            },
            |v| unsafe { ffi::zlacgv_(&mi, v.as_mut_ptr(), &1) },
        );
    }

    // zlacrt: complex plane rotation of two vectors (bounded -> reuse arrays).
    {
        let m = 100_000usize;
        let mi = m as i32;
        let mut cxa = FortranArray::new(&filled_c(m, 80), &[m]);
        let mut cya = FortranArray::new(&filled_c(m, 81), &[m]);
        let mut cxf = filled_c(m, 80);
        let mut cyf = filled_c(m, 81);
        let (cc, ss) = (Complex::new(0.6, 0.1), Complex::new(0.7, 0.2));
        pair(
            c,
            "zlacrt",
            m as u64,
            || {
                lapack_rs::lacrt::zlacrt(mi, &mut cxa, 1, &mut cya, 1, cc, ss);
                cxa.get_data()[0]
            },
            || unsafe {
                ffi::zlacrt_(&mi, cxf.as_mut_ptr(), &1, cyf.as_mut_ptr(), &1, &cc, &ss);
                cxf[0]
            },
        );
    }

    // dlapmr: permute rows of X by a permutation K (K is restored on return, so
    // both the matrix and the permutation can be reused across iterations).
    {
        let mm = 512usize;
        let mi = mm as i32;
        let nn = 32usize;
        let ni2 = nn as i32;
        let perm: Vec<i32> = (1..=mm as i32).rev().collect();
        let mut xa = FortranArray::new(&filled(mm * nn, 82), &[mm, nn]);
        let mut ka = FortranArray::new(&perm, &[mm]);
        let mut xf = filled(mm * nn, 82);
        let mut kf = perm.clone();
        let fwd = 1i32;
        pair(
            c,
            "dlapmr",
            (mm * nn) as u64,
            || {
                lapack_rs::lapmr::dlapmr(true, mi, ni2, &mut xa, mi, &mut ka);
                xa.get_data()[0]
            },
            || unsafe {
                ffi::dlapmr_(&fwd, &mi, &ni2, xf.as_mut_ptr(), &mi, kf.as_mut_ptr());
                xf[0]
            },
        );
    }
}

// ---------------------------------------------------------------------------
// Scalar kernels: single-call cost (no size to sweep).
// ---------------------------------------------------------------------------

fn bench_scalar(c: &mut Criterion) {
    pair(
        c,
        "dlapy2",
        1,
        || lapack_rs::lapy2::dlapy2(3.0, 4.0),
        || unsafe { ffi::dlapy2_(&3.0, &4.0) },
    );
    pair(
        c,
        "dlapy3",
        1,
        || lapack_rs::lapy3::dlapy3(3.0, 4.0, 5.0),
        || unsafe { ffi::dlapy3_(&3.0, &4.0, &5.0) },
    );
    pair(
        c,
        "dlartg",
        1,
        || {
            let (mut cs, mut sn, mut r) = (0.0, 0.0, 0.0);
            lapack_rs::lartg::dlartg(3.0, 4.0, &mut cs, &mut sn, &mut r);
            (cs, sn, r)
        },
        || {
            let (mut cs, mut sn, mut r) = (0.0, 0.0, 0.0);
            unsafe { ffi::dlartg_(&3.0, &4.0, &mut cs, &mut sn, &mut r) };
            (cs, sn, r)
        },
    );
    pair(
        c,
        "dlae2",
        1,
        || {
            let (mut r1, mut r2) = (0.0, 0.0);
            lapack_rs::lae2::dlae2(2.0, 1.0, 3.0, &mut r1, &mut r2);
            (r1, r2)
        },
        || {
            let (mut r1, mut r2) = (0.0, 0.0);
            unsafe { ffi::dlae2_(&2.0, &1.0, &3.0, &mut r1, &mut r2) };
            (r1, r2)
        },
    );
    pair(
        c,
        "dlas2",
        1,
        || {
            let (mut mn, mut mx) = (0.0, 0.0);
            lapack_rs::las2::dlas2(2.0, 3.0, 4.0, &mut mn, &mut mx);
            (mn, mx)
        },
        || {
            let (mut mn, mut mx) = (0.0, 0.0);
            unsafe { ffi::dlas2_(&2.0, &3.0, &4.0, &mut mn, &mut mx) };
            (mn, mx)
        },
    );
    pair(
        c,
        "dlaev2",
        1,
        || {
            let (mut a, mut b, mut d, mut e) = (0.0, 0.0, 0.0, 0.0);
            lapack_rs::laev2::dlaev2(2.0, 1.0, 3.0, &mut a, &mut b, &mut d, &mut e);
            (a, b, d, e)
        },
        || {
            let (mut a, mut b, mut d, mut e) = (0.0, 0.0, 0.0, 0.0);
            unsafe { ffi::dlaev2_(&2.0, &1.0, &3.0, &mut a, &mut b, &mut d, &mut e) };
            (a, b, d, e)
        },
    );
    pair(
        c,
        "dlasv2",
        1,
        || {
            let mut o = [0.0f64; 6];
            let [a, b, d, e, f, g] = &mut o;
            lapack_rs::lasv2::dlasv2(2.0, 3.0, 4.0, a, b, d, e, f, g);
            o
        },
        || {
            let mut o = [0.0f64; 6];
            let [a, b, d, e, f, g] = &mut o;
            unsafe { ffi::dlasv2_(&2.0, &3.0, &4.0, a, b, d, e, f, g) };
            o
        },
    );
    pair(
        c,
        "dlartgp",
        1,
        || {
            let (mut cs, mut sn, mut r) = (0.0, 0.0, 0.0);
            lapack_rs::lartgp::dlartgp(3.0, 4.0, &mut cs, &mut sn, &mut r);
            (cs, sn, r)
        },
        || {
            let (mut cs, mut sn, mut r) = (0.0, 0.0, 0.0);
            unsafe { ffi::dlartgp_(&3.0, &4.0, &mut cs, &mut sn, &mut r) };
            (cs, sn, r)
        },
    );
    pair(
        c,
        "dlartgs",
        1,
        || {
            let (mut cs, mut sn) = (0.0, 0.0);
            lapack_rs::lartgs::dlartgs(2.0, 3.0, 1.0, &mut cs, &mut sn);
            (cs, sn)
        },
        || {
            let (mut cs, mut sn) = (0.0, 0.0);
            unsafe { ffi::dlartgs_(&2.0, &3.0, &1.0, &mut cs, &mut sn) };
            (cs, sn)
        },
    );
    pair(
        c,
        "zlaesy",
        1,
        || {
            let z = Complex::new(0.0, 0.0);
            let (mut r1, mut r2, mut ev, mut c1, mut s1) = (z, z, z, z, z);
            lapack_rs::laesy::zlaesy(
                Complex::new(2.0, 1.0),
                Complex::new(1.0, -1.0),
                Complex::new(3.0, 0.5),
                &mut r1,
                &mut r2,
                &mut ev,
                &mut c1,
                &mut s1,
            );
            (r1, r2)
        },
        || {
            let z = Complex::new(0.0, 0.0);
            let (mut r1, mut r2, mut ev, mut c1, mut s1) = (z, z, z, z, z);
            unsafe {
                ffi::zlaesy_(
                    &Complex::new(2.0, 1.0),
                    &Complex::new(1.0, -1.0),
                    &Complex::new(3.0, 0.5),
                    &mut r1,
                    &mut r2,
                    &mut ev,
                    &mut c1,
                    &mut s1,
                );
            }
            (r1, r2)
        },
    );
    pair(
        c,
        "dladiv",
        1,
        || lapack_rs::ladiv::dladiv(1.0, 2.0, 3.0, 4.0),
        || {
            let (mut p, mut q) = (0.0, 0.0);
            unsafe { ffi::dladiv_(&1.0, &2.0, &3.0, &4.0, &mut p, &mut q) };
            (p, q)
        },
    );
    pair(
        c,
        "dlarfg",
        1,
        || {
            let mut alpha = 3.0;
            let mut x = FortranArray::new(&[4.0_f64], &[1]);
            let mut tau = 0.0;
            lapack_rs::larfg::dlarfg(2, &mut alpha, &mut x, 1, &mut tau);
            (alpha, tau)
        },
        || {
            let mut alpha = 3.0;
            let mut x = [4.0_f64];
            let mut tau = 0.0;
            unsafe { ffi::dlarfg_(&2, &mut alpha, x.as_mut_ptr(), &1, &mut tau) };
            (alpha, tau)
        },
    );
}

criterion_group!(
    benches,
    bench_gemm,
    bench_trsm,
    bench_syrk,
    bench_gemv,
    bench_lange,
    bench_lanst,
    bench_lansy,
    bench_lanhe,
    bench_lanhs,
    bench_lansp,
    bench_lanhp,
    bench_lansb,
    bench_lanhb,
    bench_langb,
    bench_lantr,
    bench_langt,
    bench_laswp,
    bench_zdrscl,
    bench_rscl,
    bench_getf2,
    bench_larf,
    bench_larft_lvl2,
    bench_larft,
    bench_larfb,
    bench_lacn2,
    bench_larf1f,
    bench_larf1l,
    bench_geqr2,
    bench_geqrf,
    bench_gelq2,
    bench_gelqf,
    bench_org2r,
    bench_orgl2,
    bench_orml2,
    bench_orm2r,
    bench_orgqr,
    bench_orglq,
    bench_ormqr,
    bench_ormlq,
    bench_potf2,
    bench_lamrg,
    bench_axpy,
    bench_l1,
    bench_l2_dense,
    bench_l2_banded,
    bench_l2_packed,
    bench_l3_extra,
    bench_aux,
    bench_scalar,
);
/// Regenerates `target/criterion/lapack-rs-summary.html` from the data criterion
/// just wrote, by running `tools/bench_report.py`. Best-effort: a missing Python
/// or a script error is reported but never fails the benchmark. Runs only on a
/// real `LAPACK_BENCH=1` invocation (the fair `-O3` reference) with the Fortran
/// side linked, so a `-O0` parity build or a bench-less compile never triggers it.
fn render_summary() {
    if !HAVE_FORTRAN || std::env::var_os("LAPACK_BENCH").is_none() {
        return;
    }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tools/bench_report.py");
    for py in ["python3", "python"] {
        match std::process::Command::new(py).arg(script).status() {
            Ok(status) if status.success() => return,
            Ok(status) => {
                eprintln!("bench report: {py} {script} exited with {status}");
                return;
            }
            Err(_) => continue, // interpreter not found; try the next name
        }
    }
    eprintln!("bench report: no python interpreter found; skipping summary");
}

// Equivalent to `criterion_main!(benches)` with a report-generation post-step:
// run the groups, print criterion's own summary, then render the pretty report.
fn main() {
    benches();
    Criterion::default().configure_from_args().final_summary();
    render_summary();
}
