//! Differential tests against the reference Fortran LAPACK.
//!
//! Every test here drives the original Fortran routine and the Rust
//! reimplementation with *the same* inputs and requires the outputs to agree
//! **bit for bit** — not merely to within a tolerance. Anything less would let
//! a real discrepancy hide behind a generous epsilon.
//!
//! These tests are compiled only when `build.rs` located a reference LAPACK
//! tree and a working `gfortran`; otherwise the whole module compiles out. See
//! `build.rs` for details.
//!
//! Note on invalid arguments: the reference `XERBLA` terminates the process,
//! so the parity tests only ever pass *valid* arguments. Rust's argument
//! validation (which returns `Err` instead of aborting) is a deliberate
//! deviation and is covered by `tests/test_suite/blas/tbmv.rs`.

#![cfg(fortran_parity)]
#![allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use fortran_array::prelude::*;
use num::complex::Complex;
use num::traits::Zero;

/// Raw bindings to the reference Fortran routines.
///
/// gfortran lowercases names and appends a trailing underscore. Every argument
/// is passed by reference. `CHARACTER*1` arguments additionally pass a hidden
/// length argument (`usize`) appended after all the visible ones.
#[allow(non_snake_case)]
mod ffi {
    use num::complex::Complex;
    use std::os::raw::c_char;

    unsafe extern "C" {
        pub fn slassq_(
            n: *const i32,
            x: *const f32,
            incx: *const i32,
            scale: *mut f32,
            sumsq: *mut f32,
        );
        pub fn dlassq_(
            n: *const i32,
            x: *const f64,
            incx: *const i32,
            scale: *mut f64,
            sumsq: *mut f64,
        );
        pub fn classq_(
            n: *const i32,
            x: *const Complex<f32>,
            incx: *const i32,
            scale: *mut f32,
            sumsq: *mut f32,
        );
        pub fn zlassq_(
            n: *const i32,
            x: *const Complex<f64>,
            incx: *const i32,
            scale: *mut f64,
            sumsq: *mut f64,
        );

        pub fn clacgv_(n: *const i32, x: *mut Complex<f32>, incx: *const i32);
        pub fn zlacgv_(n: *const i32, x: *mut Complex<f64>, incx: *const i32);

        pub fn slamch_(cmach: *const c_char, len: usize) -> f32;
        pub fn dlamch_(cmach: *const c_char, len: usize) -> f64;

        pub fn snrm2_(n: *const i32, x: *const f32, incx: *const i32) -> f32;
        pub fn dnrm2_(n: *const i32, x: *const f64, incx: *const i32) -> f64;
        pub fn scnrm2_(n: *const i32, x: *const Complex<f32>, incx: *const i32) -> f32;
        pub fn dznrm2_(n: *const i32, x: *const Complex<f64>, incx: *const i32) -> f64;

        // LOGICAL results come back as Fortran LOGICAL(4): 1 or 0.
        pub fn slaisnan_(a: *const f32, b: *const f32) -> i32;
        pub fn dlaisnan_(a: *const f64, b: *const f64) -> i32;
        pub fn sisnan_(x: *const f32) -> i32;
        pub fn disnan_(x: *const f64) -> i32;
        pub fn ieeeck_(ispec: *const i32, zero: *const f32, one: *const f32) -> i32;
        pub fn lsame_(a: *const c_char, b: *const c_char, la: usize, lb: usize) -> i32;

        pub fn slapy2_(x: *const f32, y: *const f32) -> f32;
        pub fn dlapy2_(x: *const f64, y: *const f64) -> f64;
        pub fn slapy3_(x: *const f32, y: *const f32, z: *const f32) -> f32;
        pub fn dlapy3_(x: *const f64, y: *const f64, z: *const f64) -> f64;

        pub fn slaset_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f32,
            beta: *const f32,
            a: *mut f32,
            lda: *const i32,
            luplo: usize,
        );
        pub fn dlaset_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f64,
            beta: *const f64,
            a: *mut f64,
            lda: *const i32,
            luplo: usize,
        );
        pub fn claset_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            beta: *const Complex<f32>,
            a: *mut Complex<f32>,
            lda: *const i32,
            luplo: usize,
        );
        pub fn zlaset_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            beta: *const Complex<f64>,
            a: *mut Complex<f64>,
            lda: *const i32,
            luplo: usize,
        );

        pub fn slacpy_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            b: *mut f32,
            ldb: *const i32,
            luplo: usize,
        );
        pub fn dlacpy_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            b: *mut f64,
            ldb: *const i32,
            luplo: usize,
        );
        pub fn clacpy_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *mut Complex<f32>,
            ldb: *const i32,
            luplo: usize,
        );
        pub fn zlacpy_(
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *mut Complex<f64>,
            ldb: *const i32,
            luplo: usize,
        );

        pub fn slange_(
            norm: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            work: *mut f32,
            lnorm: usize,
        ) -> f32;
        pub fn dlange_(
            norm: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            lnorm: usize,
        ) -> f64;
        pub fn clange_(
            norm: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            work: *mut f32,
            lnorm: usize,
        ) -> f32;
        pub fn zlange_(
            norm: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            work: *mut f64,
            lnorm: usize,
        ) -> f64;

        pub fn srot_(
            n: *const i32,
            x: *mut f32,
            incx: *const i32,
            y: *mut f32,
            incy: *const i32,
            c: *const f32,
            s: *const f32,
        );
        pub fn drot_(
            n: *const i32,
            x: *mut f64,
            incx: *const i32,
            y: *mut f64,
            incy: *const i32,
            c: *const f64,
            s: *const f64,
        );
        pub fn crot_(
            n: *const i32,
            x: *mut Complex<f32>,
            incx: *const i32,
            y: *mut Complex<f32>,
            incy: *const i32,
            c: *const f32,
            s: *const Complex<f32>,
        );
        pub fn zrot_(
            n: *const i32,
            x: *mut Complex<f64>,
            incx: *const i32,
            y: *mut Complex<f64>,
            incy: *const i32,
            c: *const f64,
            s: *const Complex<f64>,
        );

        pub fn ilaslc_(m: *const i32, n: *const i32, a: *const f32, lda: *const i32) -> i32;
        pub fn iladlc_(m: *const i32, n: *const i32, a: *const f64, lda: *const i32) -> i32;
        pub fn ilaclc_(
            m: *const i32,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
        ) -> i32;
        pub fn ilazlc_(
            m: *const i32,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
        ) -> i32;
        pub fn ilaslr_(m: *const i32, n: *const i32, a: *const f32, lda: *const i32) -> i32;
        pub fn iladlr_(m: *const i32, n: *const i32, a: *const f64, lda: *const i32) -> i32;
        pub fn ilaclr_(
            m: *const i32,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
        ) -> i32;
        pub fn ilazlr_(
            m: *const i32,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
        ) -> i32;

        pub fn slartg_(f: *const f32, g: *const f32, c: *mut f32, s: *mut f32, r: *mut f32);
        pub fn dlartg_(f: *const f64, g: *const f64, c: *mut f64, s: *mut f64, r: *mut f64);
        pub fn clartg_(
            f: *const Complex<f32>,
            g: *const Complex<f32>,
            c: *mut f32,
            s: *mut Complex<f32>,
            r: *mut Complex<f32>,
        );
        pub fn zlartg_(
            f: *const Complex<f64>,
            g: *const Complex<f64>,
            c: *mut f64,
            s: *mut Complex<f64>,
            r: *mut Complex<f64>,
        );

        pub fn scsum1_(n: *const i32, cx: *const Complex<f32>, incx: *const i32) -> f32;
        pub fn dzsum1_(n: *const i32, cx: *const Complex<f64>, incx: *const i32) -> f64;

        pub fn icmax1_(n: *const i32, cx: *const Complex<f32>, incx: *const i32) -> i32;
        pub fn izmax1_(n: *const i32, cx: *const Complex<f64>, incx: *const i32) -> i32;

        pub fn slae2_(a: *const f32, b: *const f32, c: *const f32, rt1: *mut f32, rt2: *mut f32);
        pub fn dlae2_(a: *const f64, b: *const f64, c: *const f64, rt1: *mut f64, rt2: *mut f64);

        pub fn slaev2_(
            a: *const f32,
            b: *const f32,
            c: *const f32,
            rt1: *mut f32,
            rt2: *mut f32,
            cs1: *mut f32,
            sn1: *mut f32,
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
        pub fn claev2_(
            a: *const Complex<f32>,
            b: *const Complex<f32>,
            c: *const Complex<f32>,
            rt1: *mut f32,
            rt2: *mut f32,
            cs1: *mut f32,
            sn1: *mut Complex<f32>,
        );
        pub fn zlaev2_(
            a: *const Complex<f64>,
            b: *const Complex<f64>,
            c: *const Complex<f64>,
            rt1: *mut f64,
            rt2: *mut f64,
            cs1: *mut f64,
            sn1: *mut Complex<f64>,
        );

        pub fn slas2_(
            f: *const f32,
            g: *const f32,
            h: *const f32,
            ssmin: *mut f32,
            ssmax: *mut f32,
        );
        pub fn dlas2_(
            f: *const f64,
            g: *const f64,
            h: *const f64,
            ssmin: *mut f64,
            ssmax: *mut f64,
        );

        pub fn slasv2_(
            f: *const f32,
            g: *const f32,
            h: *const f32,
            ssmin: *mut f32,
            ssmax: *mut f32,
            snr: *mut f32,
            csr: *mut f32,
            snl: *mut f32,
            csl: *mut f32,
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

        pub fn slartgp_(f: *const f32, g: *const f32, cs: *mut f32, sn: *mut f32, r: *mut f32);
        pub fn dlartgp_(f: *const f64, g: *const f64, cs: *mut f64, sn: *mut f64, r: *mut f64);
        pub fn slartgs_(
            x: *const f32,
            y: *const f32,
            sigma: *const f32,
            cs: *mut f32,
            sn: *mut f32,
        );
        pub fn dlartgs_(
            x: *const f64,
            y: *const f64,
            sigma: *const f64,
            cs: *mut f64,
            sn: *mut f64,
        );

        pub fn sroundup_lwork_(lwork: *const i32) -> f32;
        pub fn droundup_lwork_(lwork: *const i32) -> f64;

        pub fn sasum_(n: *const i32, sx: *const f32, incx: *const i32) -> f32;
        pub fn dasum_(n: *const i32, sx: *const f64, incx: *const i32) -> f64;
        pub fn scasum_(n: *const i32, cx: *const Complex<f32>, incx: *const i32) -> f32;
        pub fn dzasum_(n: *const i32, cx: *const Complex<f64>, incx: *const i32) -> f64;

        pub fn sdot_(
            n: *const i32,
            sx: *const f32,
            incx: *const i32,
            sy: *const f32,
            incy: *const i32,
        ) -> f32;
        pub fn ddot_(
            n: *const i32,
            sx: *const f64,
            incx: *const i32,
            sy: *const f64,
            incy: *const i32,
        ) -> f64;
        pub fn dsdot_(
            n: *const i32,
            sx: *const f32,
            incx: *const i32,
            sy: *const f32,
            incy: *const i32,
        ) -> f64;
        pub fn sdsdot_(
            n: *const i32,
            sb: *const f32,
            sx: *const f32,
            incx: *const i32,
            sy: *const f32,
            incy: *const i32,
        ) -> f32;

        // gfortran returns COMPLEX results following the C ABI for
        // float/double _Complex, which matches repr(C) Complex<T> on x86-64.
        // The parity tests below verify that empirically rather than trusting
        // it -- a mismatch would show up as garbage, not silence.
        pub fn cdotc_(
            n: *const i32,
            cx: *const Complex<f32>,
            incx: *const i32,
            cy: *const Complex<f32>,
            incy: *const i32,
        ) -> Complex<f32>;
        pub fn cdotu_(
            n: *const i32,
            cx: *const Complex<f32>,
            incx: *const i32,
            cy: *const Complex<f32>,
            incy: *const i32,
        ) -> Complex<f32>;
        pub fn zdotc_(
            n: *const i32,
            cx: *const Complex<f64>,
            incx: *const i32,
            cy: *const Complex<f64>,
            incy: *const i32,
        ) -> Complex<f64>;
        pub fn zdotu_(
            n: *const i32,
            cx: *const Complex<f64>,
            incx: *const i32,
            cy: *const Complex<f64>,
            incy: *const i32,
        ) -> Complex<f64>;

        pub fn isamax_(n: *const i32, sx: *const f32, incx: *const i32) -> i32;
        pub fn idamax_(n: *const i32, sx: *const f64, incx: *const i32) -> i32;
        pub fn icamax_(n: *const i32, cx: *const Complex<f32>, incx: *const i32) -> i32;
        pub fn izamax_(n: *const i32, cx: *const Complex<f64>, incx: *const i32) -> i32;

        pub fn sscal_(n: *const i32, sa: *const f32, sx: *mut f32, incx: *const i32);
        pub fn dscal_(n: *const i32, sa: *const f64, sx: *mut f64, incx: *const i32);
        pub fn cscal_(
            n: *const i32,
            ca: *const Complex<f32>,
            cx: *mut Complex<f32>,
            incx: *const i32,
        );
        pub fn zscal_(
            n: *const i32,
            ca: *const Complex<f64>,
            cx: *mut Complex<f64>,
            incx: *const i32,
        );
        // Real scalar, complex vector.
        pub fn csscal_(n: *const i32, sa: *const f32, cx: *mut Complex<f32>, incx: *const i32);
        pub fn zdscal_(n: *const i32, sa: *const f64, cx: *mut Complex<f64>, incx: *const i32);

        pub fn scopy_(
            n: *const i32,
            sx: *const f32,
            incx: *const i32,
            sy: *mut f32,
            incy: *const i32,
        );
        pub fn dcopy_(
            n: *const i32,
            sx: *const f64,
            incx: *const i32,
            sy: *mut f64,
            incy: *const i32,
        );
        pub fn ccopy_(
            n: *const i32,
            cx: *const Complex<f32>,
            incx: *const i32,
            cy: *mut Complex<f32>,
            incy: *const i32,
        );
        pub fn zcopy_(
            n: *const i32,
            cx: *const Complex<f64>,
            incx: *const i32,
            cy: *mut Complex<f64>,
            incy: *const i32,
        );

        pub fn saxpy_(
            n: *const i32,
            sa: *const f32,
            sx: *const f32,
            incx: *const i32,
            sy: *mut f32,
            incy: *const i32,
        );
        pub fn daxpy_(
            n: *const i32,
            sa: *const f64,
            sx: *const f64,
            incx: *const i32,
            sy: *mut f64,
            incy: *const i32,
        );
        pub fn caxpy_(
            n: *const i32,
            ca: *const Complex<f32>,
            cx: *const Complex<f32>,
            incx: *const i32,
            cy: *mut Complex<f32>,
            incy: *const i32,
        );
        pub fn zaxpy_(
            n: *const i32,
            ca: *const Complex<f64>,
            cx: *const Complex<f64>,
            incx: *const i32,
            cy: *mut Complex<f64>,
            incy: *const i32,
        );

        pub fn sswap_(
            n: *const i32,
            sx: *mut f32,
            incx: *const i32,
            sy: *mut f32,
            incy: *const i32,
        );
        pub fn dswap_(
            n: *const i32,
            sx: *mut f64,
            incx: *const i32,
            sy: *mut f64,
            incy: *const i32,
        );
        pub fn cswap_(
            n: *const i32,
            cx: *mut Complex<f32>,
            incx: *const i32,
            cy: *mut Complex<f32>,
            incy: *const i32,
        );
        pub fn zswap_(
            n: *const i32,
            cx: *mut Complex<f64>,
            incx: *const i32,
            cy: *mut Complex<f64>,
            incy: *const i32,
        );

        pub fn slarscl2_(m: *const i32, n: *const i32, d: *const f32, x: *mut f32, ldx: *const i32);
        pub fn dlarscl2_(m: *const i32, n: *const i32, d: *const f64, x: *mut f64, ldx: *const i32);
        pub fn clarscl2_(
            m: *const i32,
            n: *const i32,
            d: *const f32,
            x: *mut Complex<f32>,
            ldx: *const i32,
        );
        pub fn zlarscl2_(
            m: *const i32,
            n: *const i32,
            d: *const f64,
            x: *mut Complex<f64>,
            ldx: *const i32,
        );

        pub fn clacrt_(
            n: *const i32,
            cx: *mut Complex<f32>,
            incx: *const i32,
            cy: *mut Complex<f32>,
            incy: *const i32,
            c: *const Complex<f32>,
            s: *const Complex<f32>,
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

        pub fn claesy_(
            a: *const Complex<f32>,
            b: *const Complex<f32>,
            c: *const Complex<f32>,
            rt1: *mut Complex<f32>,
            rt2: *mut Complex<f32>,
            evscal: *mut Complex<f32>,
            cs1: *mut Complex<f32>,
            sn1: *mut Complex<f32>,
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

        pub fn slabad_(small: *mut f32, large: *mut f32);
        pub fn dlabad_(small: *mut f64, large: *mut f64);

        // FORWRD is a Fortran LOGICAL(4): .TRUE. is 1, .FALSE. is 0.
        pub fn slapmr_(
            forwrd: *const i32,
            m: *const i32,
            n: *const i32,
            x: *mut f32,
            ldx: *const i32,
            k: *mut i32,
        );
        pub fn dlapmr_(
            forwrd: *const i32,
            m: *const i32,
            n: *const i32,
            x: *mut f64,
            ldx: *const i32,
            k: *mut i32,
        );
        pub fn clapmr_(
            forwrd: *const i32,
            m: *const i32,
            n: *const i32,
            x: *mut Complex<f32>,
            ldx: *const i32,
            k: *mut i32,
        );
        pub fn zlapmr_(
            forwrd: *const i32,
            m: *const i32,
            n: *const i32,
            x: *mut Complex<f64>,
            ldx: *const i32,
            k: *mut i32,
        );

        pub fn stbmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const f32,
            lda: *const i32,
            x: *mut f32,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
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
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ctbmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *mut Complex<f32>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ztbmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *mut Complex<f64>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );

        pub fn sgemv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            x: *const f32,
            incx: *const i32,
            beta: *const f32,
            y: *mut f32,
            incy: *const i32,
            trans_len: usize,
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
            trans_len: usize,
        );
        pub fn cgemv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            trans_len: usize,
        );
        pub fn zgemv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            trans_len: usize,
        );

        pub fn sgemm_(
            transa: *const c_char,
            transb: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            b: *const f32,
            ldb: *const i32,
            beta: *const f32,
            c: *mut f32,
            ldc: *const i32,
            transa_len: usize,
            transb_len: usize,
        );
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
            transa_len: usize,
            transb_len: usize,
        );
        pub fn cgemm_(
            transa: *const c_char,
            transb: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *const Complex<f32>,
            ldb: *const i32,
            beta: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            transa_len: usize,
            transb_len: usize,
        );
        pub fn zgemm_(
            transa: *const c_char,
            transb: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *const Complex<f64>,
            ldb: *const i32,
            beta: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            transa_len: usize,
            transb_len: usize,
        );

        pub fn sger_(
            m: *const i32,
            n: *const i32,
            alpha: *const f32,
            x: *const f32,
            incx: *const i32,
            y: *const f32,
            incy: *const i32,
            a: *mut f32,
            lda: *const i32,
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
        pub fn cgeru_(
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            y: *const Complex<f32>,
            incy: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
        );
        pub fn zgeru_(
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            y: *const Complex<f64>,
            incy: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
        );
        pub fn cgerc_(
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            y: *const Complex<f32>,
            incy: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
        );
        pub fn zgerc_(
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            y: *const Complex<f64>,
            incy: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
        );

        pub fn strmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            x: *mut f32,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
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
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ctrmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *mut Complex<f32>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ztrmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *mut Complex<f64>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );

        pub fn strmm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            b: *mut f32,
            ldb: *const i32,
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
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
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
        );
        pub fn ctrmm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *mut Complex<f32>,
            ldb: *const i32,
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
        );
        pub fn ztrmm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *mut Complex<f64>,
            ldb: *const i32,
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
        );

        pub fn strsm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            b: *mut f32,
            ldb: *const i32,
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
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
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
        );
        pub fn ctrsm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *mut Complex<f32>,
            ldb: *const i32,
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
        );
        pub fn ztrsm_(
            side: *const c_char,
            uplo: *const c_char,
            transa: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *mut Complex<f64>,
            ldb: *const i32,
            side_len: usize,
            uplo_len: usize,
            transa_len: usize,
            diag_len: usize,
        );

        pub fn strsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            x: *mut f32,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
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
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ctrsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *mut Complex<f32>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ztrsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *mut Complex<f64>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );

        pub fn stbsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const f32,
            lda: *const i32,
            x: *mut f32,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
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
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ctbsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *mut Complex<f32>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ztbsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *mut Complex<f64>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );

        pub fn stpsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const f32,
            x: *mut f32,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn dtpsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const f64,
            x: *mut f64,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ctpsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const Complex<f32>,
            x: *mut Complex<f32>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );
        pub fn ztpsv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const Complex<f64>,
            x: *mut Complex<f64>,
            incx: *const i32,
            uplo_len: usize,
            trans_len: usize,
            diag_len: usize,
        );

        // symv / hemv: (uplo, n, alpha, a, lda, x, incx, beta, y, incy)
        pub fn ssymv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            x: *const f32,
            incx: *const i32,
            beta: *const f32,
            y: *mut f32,
            incy: *const i32,
            uplo_len: usize,
        );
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
            uplo_len: usize,
        );
        pub fn csymv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            uplo_len: usize,
        );
        pub fn zsymv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            uplo_len: usize,
        );
        pub fn chemv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            uplo_len: usize,
        );
        pub fn zhemv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            uplo_len: usize,
        );

        // syr: (uplo, n, alpha, x, incx, a, lda); her: alpha is real
        pub fn ssyr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            x: *const f32,
            incx: *const i32,
            a: *mut f32,
            lda: *const i32,
            uplo_len: usize,
        );
        pub fn dsyr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            a: *mut f64,
            lda: *const i32,
            uplo_len: usize,
        );
        pub fn csyr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            uplo_len: usize,
        );
        pub fn zsyr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            uplo_len: usize,
        );
        pub fn cher_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            x: *const Complex<f32>,
            incx: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            uplo_len: usize,
        );
        pub fn zher_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const Complex<f64>,
            incx: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            uplo_len: usize,
        );

        // syrk: (uplo, trans, n, k, alpha, a, lda, beta, c, ldc); herk: alpha/beta real
        pub fn ssyrk_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            beta: *const f32,
            c: *mut f32,
            ldc: *const i32,
            ul: usize,
            tl: usize,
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
            ul: usize,
            tl: usize,
        );
        pub fn csyrk_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            beta: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
        );
        pub fn zsyrk_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            beta: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
        );
        pub fn cherk_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f32,
            a: *const Complex<f32>,
            lda: *const i32,
            beta: *const f32,
            c: *mut Complex<f32>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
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
            ul: usize,
            tl: usize,
        );

        // symm / hemm: (side, uplo, m, n, alpha, a, lda, b, ldb, beta, c, ldc)
        pub fn ssymm_(
            side: *const c_char,
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            b: *const f32,
            ldb: *const i32,
            beta: *const f32,
            c: *mut f32,
            ldc: *const i32,
            sl: usize,
            ul: usize,
        );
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
            sl: usize,
            ul: usize,
        );
        pub fn csymm_(
            side: *const c_char,
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *const Complex<f32>,
            ldb: *const i32,
            beta: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            sl: usize,
            ul: usize,
        );
        pub fn zsymm_(
            side: *const c_char,
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *const Complex<f64>,
            ldb: *const i32,
            beta: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            sl: usize,
            ul: usize,
        );
        pub fn chemm_(
            side: *const c_char,
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *const Complex<f32>,
            ldb: *const i32,
            beta: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            sl: usize,
            ul: usize,
        );
        pub fn zhemm_(
            side: *const c_char,
            uplo: *const c_char,
            m: *const i32,
            n: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *const Complex<f64>,
            ldb: *const i32,
            beta: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            sl: usize,
            ul: usize,
        );

        // tpmv: (uplo, trans, diag, n, ap, x, incx)
        pub fn stpmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const f32,
            x: *mut f32,
            incx: *const i32,
            ul: usize,
            tl: usize,
            dl: usize,
        );
        pub fn dtpmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const f64,
            x: *mut f64,
            incx: *const i32,
            ul: usize,
            tl: usize,
            dl: usize,
        );
        pub fn ctpmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const Complex<f32>,
            x: *mut Complex<f32>,
            incx: *const i32,
            ul: usize,
            tl: usize,
            dl: usize,
        );
        pub fn ztpmv_(
            uplo: *const c_char,
            trans: *const c_char,
            diag: *const c_char,
            n: *const i32,
            ap: *const Complex<f64>,
            x: *mut Complex<f64>,
            incx: *const i32,
            ul: usize,
            tl: usize,
            dl: usize,
        );

        // gbmv: (trans, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy)
        pub fn sgbmv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            x: *const f32,
            incx: *const i32,
            beta: *const f32,
            y: *mut f32,
            incy: *const i32,
            tl: usize,
        );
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
            tl: usize,
        );
        pub fn cgbmv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            tl: usize,
        );
        pub fn zgbmv_(
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            tl: usize,
        );

        // spmv / hpmv: (uplo, n, alpha, ap, x, incx, beta, y, incy)
        pub fn sspmv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            ap: *const f32,
            x: *const f32,
            incx: *const i32,
            beta: *const f32,
            y: *mut f32,
            incy: *const i32,
            ul: usize,
        );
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
            ul: usize,
        );
        pub fn cspmv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            ap: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            ul: usize,
        );
        pub fn zspmv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            ap: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            ul: usize,
        );
        pub fn chpmv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            ap: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            ul: usize,
        );
        pub fn zhpmv_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            ap: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            ul: usize,
        );

        // sbmv / hbmv: (uplo, n, k, alpha, a, lda, x, incx, beta, y, incy)
        pub fn ssbmv_(
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            x: *const f32,
            incx: *const i32,
            beta: *const f32,
            y: *mut f32,
            incy: *const i32,
            ul: usize,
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
            ul: usize,
        );
        pub fn chbmv_(
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            x: *const Complex<f32>,
            incx: *const i32,
            beta: *const Complex<f32>,
            y: *mut Complex<f32>,
            incy: *const i32,
            ul: usize,
        );
        pub fn zhbmv_(
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            x: *const Complex<f64>,
            incx: *const i32,
            beta: *const Complex<f64>,
            y: *mut Complex<f64>,
            incy: *const i32,
            ul: usize,
        );

        // syr2 / her2: (uplo, n, alpha, x, incx, y, incy, a, lda)
        pub fn ssyr2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            x: *const f32,
            incx: *const i32,
            y: *const f32,
            incy: *const i32,
            a: *mut f32,
            lda: *const i32,
            ul: usize,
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
            ul: usize,
        );
        pub fn cher2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            y: *const Complex<f32>,
            incy: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            ul: usize,
        );
        pub fn zher2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            y: *const Complex<f64>,
            incy: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            ul: usize,
        );

        // spr / hpr: (uplo, n, alpha, x, incx, ap); hpr alpha real
        pub fn sspr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            x: *const f32,
            incx: *const i32,
            ap: *mut f32,
            ul: usize,
        );
        pub fn dspr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const f64,
            incx: *const i32,
            ap: *mut f64,
            ul: usize,
        );
        pub fn cspr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            ap: *mut Complex<f32>,
            ul: usize,
        );
        pub fn zspr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            ap: *mut Complex<f64>,
            ul: usize,
        );
        pub fn chpr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            x: *const Complex<f32>,
            incx: *const i32,
            ap: *mut Complex<f32>,
            ul: usize,
        );
        pub fn zhpr_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f64,
            x: *const Complex<f64>,
            incx: *const i32,
            ap: *mut Complex<f64>,
            ul: usize,
        );

        // spr2 / hpr2: (uplo, n, alpha, x, incx, y, incy, ap)
        pub fn sspr2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const f32,
            x: *const f32,
            incx: *const i32,
            y: *const f32,
            incy: *const i32,
            ap: *mut f32,
            ul: usize,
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
            ul: usize,
        );
        pub fn chpr2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f32>,
            x: *const Complex<f32>,
            incx: *const i32,
            y: *const Complex<f32>,
            incy: *const i32,
            ap: *mut Complex<f32>,
            ul: usize,
        );
        pub fn zhpr2_(
            uplo: *const c_char,
            n: *const i32,
            alpha: *const Complex<f64>,
            x: *const Complex<f64>,
            incx: *const i32,
            y: *const Complex<f64>,
            incy: *const i32,
            ap: *mut Complex<f64>,
            ul: usize,
        );

        // syr2k / her2k: (uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc); her2k beta real
        pub fn ssyr2k_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const f32,
            a: *const f32,
            lda: *const i32,
            b: *const f32,
            ldb: *const i32,
            beta: *const f32,
            c: *mut f32,
            ldc: *const i32,
            ul: usize,
            tl: usize,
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
            ul: usize,
            tl: usize,
        );
        pub fn csyr2k_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *const Complex<f32>,
            ldb: *const i32,
            beta: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
        );
        pub fn zsyr2k_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *const Complex<f64>,
            ldb: *const i32,
            beta: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
        );
        pub fn cher2k_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f32>,
            a: *const Complex<f32>,
            lda: *const i32,
            b: *const Complex<f32>,
            ldb: *const i32,
            beta: *const f32,
            c: *mut Complex<f32>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
        );
        pub fn zher2k_(
            uplo: *const c_char,
            trans: *const c_char,
            n: *const i32,
            k: *const i32,
            alpha: *const Complex<f64>,
            a: *const Complex<f64>,
            lda: *const i32,
            b: *const Complex<f64>,
            ldb: *const i32,
            beta: *const f64,
            c: *mut Complex<f64>,
            ldc: *const i32,
            ul: usize,
            tl: usize,
        );
        pub fn slanst_(
            norm: *const c_char,
            n: *const i32,
            d: *const f32,
            e: *const f32,
            nl: usize,
        ) -> f32;
        pub fn dlanst_(
            norm: *const c_char,
            n: *const i32,
            d: *const f64,
            e: *const f64,
            nl: usize,
        ) -> f64;
        pub fn slansy_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn dlansy_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn clansy_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn zlansy_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn clanhe_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn zlanhe_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn slanhs_(
            norm: *const c_char,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
        ) -> f32;
        pub fn dlanhs_(
            norm: *const c_char,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
        ) -> f64;
        pub fn clanhs_(
            norm: *const c_char,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
        ) -> f32;
        pub fn zlanhs_(
            norm: *const c_char,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
        ) -> f64;
        pub fn slansp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const f32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn dlansp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const f64,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn clansp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const Complex<f32>,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn zlansp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const Complex<f64>,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn clanhp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const Complex<f32>,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn zlanhp_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            ap: *const Complex<f64>,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn slansb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const f32,
            ldab: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn dlansb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const f64,
            ldab: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn clansb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const Complex<f32>,
            ldab: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn zlansb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const Complex<f64>,
            ldab: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn clanhb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const Complex<f32>,
            ldab: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
        ) -> f32;
        pub fn zlanhb_(
            norm: *const c_char,
            uplo: *const c_char,
            n: *const i32,
            k: *const i32,
            ab: *const Complex<f64>,
            ldab: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
        ) -> f64;
        pub fn slangb_(
            norm: *const c_char,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            ab: *const f32,
            ldab: *const i32,
            work: *mut f32,
            nl: usize,
        ) -> f32;
        pub fn dlangb_(
            norm: *const c_char,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            ab: *const f64,
            ldab: *const i32,
            work: *mut f64,
            nl: usize,
        ) -> f64;
        pub fn clangb_(
            norm: *const c_char,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            ab: *const Complex<f32>,
            ldab: *const i32,
            work: *mut f32,
            nl: usize,
        ) -> f32;
        pub fn zlangb_(
            norm: *const c_char,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            ab: *const Complex<f64>,
            ldab: *const i32,
            work: *mut f64,
            nl: usize,
        ) -> f64;
        pub fn slantr_(
            norm: *const c_char,
            uplo: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
            dl: usize,
        ) -> f32;
        pub fn dlantr_(
            norm: *const c_char,
            uplo: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
            dl: usize,
        ) -> f64;
        pub fn clantr_(
            norm: *const c_char,
            uplo: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            work: *mut f32,
            nl: usize,
            ul: usize,
            dl: usize,
        ) -> f32;
        pub fn zlantr_(
            norm: *const c_char,
            uplo: *const c_char,
            diag: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            work: *mut f64,
            nl: usize,
            ul: usize,
            dl: usize,
        ) -> f64;
        pub fn slangt_(
            norm: *const c_char,
            n: *const i32,
            dl: *const f32,
            d: *const f32,
            du: *const f32,
            nl: usize,
        ) -> f32;
        pub fn dlangt_(
            norm: *const c_char,
            n: *const i32,
            dl: *const f64,
            d: *const f64,
            du: *const f64,
            nl: usize,
        ) -> f64;
        pub fn clangt_(
            norm: *const c_char,
            n: *const i32,
            dl: *const Complex<f32>,
            d: *const Complex<f32>,
            du: *const Complex<f32>,
            nl: usize,
        ) -> f32;
        pub fn zlangt_(
            norm: *const c_char,
            n: *const i32,
            dl: *const Complex<f64>,
            d: *const Complex<f64>,
            du: *const Complex<f64>,
            nl: usize,
        ) -> f64;
        pub fn slaswp_(
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            k1: *const i32,
            k2: *const i32,
            ipiv: *const i32,
            incx: *const i32,
        );
        pub fn dlaswp_(
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            k1: *const i32,
            k2: *const i32,
            ipiv: *const i32,
            incx: *const i32,
        );
        pub fn claswp_(
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            k1: *const i32,
            k2: *const i32,
            ipiv: *const i32,
            incx: *const i32,
        );
        pub fn zlaswp_(
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            k1: *const i32,
            k2: *const i32,
            ipiv: *const i32,
            incx: *const i32,
        );
        pub fn ilaprec_(prec: *const c_char, l: usize) -> i32;
        pub fn ilauplo_(uplo: *const c_char, l: usize) -> i32;
        pub fn ilatrans_(trans: *const c_char, l: usize) -> i32;
        pub fn csrscl_(n: *const i32, sa: *const f32, sx: *mut Complex<f32>, incx: *const i32);
        pub fn zdrscl_(n: *const i32, sa: *const f64, sx: *mut Complex<f64>, incx: *const i32);
        pub fn srscl_(n: *const i32, sa: *const f32, sx: *mut f32, incx: *const i32);
        pub fn drscl_(n: *const i32, sa: *const f64, sx: *mut f64, incx: *const i32);
        pub fn crscl_(
            n: *const i32,
            a: *const Complex<f32>,
            x: *mut Complex<f32>,
            incx: *const i32,
        );
        pub fn zrscl_(
            n: *const i32,
            a: *const Complex<f64>,
            x: *mut Complex<f64>,
            incx: *const i32,
        );
        pub fn sgetf2_(
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        );
        pub fn dgetf2_(
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        );
        pub fn cgetf2_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        );
        pub fn zgetf2_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            ipiv: *mut i32,
            info: *mut i32,
        );
        pub fn spotf2_(
            uplo: *const c_char,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            info: *mut i32,
            ul: usize,
        );
        pub fn dpotf2_(
            uplo: *const c_char,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            info: *mut i32,
            ul: usize,
        );
        pub fn cpotf2_(
            uplo: *const c_char,
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            info: *mut i32,
            ul: usize,
        );
        pub fn zpotf2_(
            uplo: *const c_char,
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            info: *mut i32,
            ul: usize,
        );
        pub fn slamrg_(
            n1: *const i32,
            n2: *const i32,
            a: *const f32,
            dtrd1: *const i32,
            dtrd2: *const i32,
            index: *mut i32,
        );
        pub fn dlamrg_(
            n1: *const i32,
            n2: *const i32,
            a: *const f64,
            dtrd1: *const i32,
            dtrd2: *const i32,
            index: *mut i32,
        );
        pub fn slarfg_(
            n: *const i32,
            alpha: *mut f32,
            x: *mut f32,
            incx: *const i32,
            tau: *mut f32,
        );
        pub fn dlarfg_(
            n: *const i32,
            alpha: *mut f64,
            x: *mut f64,
            incx: *const i32,
            tau: *mut f64,
        );
        pub fn clarfg_(
            n: *const i32,
            alpha: *mut Complex<f32>,
            x: *mut Complex<f32>,
            incx: *const i32,
            tau: *mut Complex<f32>,
        );
        pub fn zlarfg_(
            n: *const i32,
            alpha: *mut Complex<f64>,
            x: *mut Complex<f64>,
            incx: *const i32,
            tau: *mut Complex<f64>,
        );
        pub fn sladiv_(
            a: *const f32,
            b: *const f32,
            c: *const f32,
            d: *const f32,
            p: *mut f32,
            q: *mut f32,
        );
        pub fn dladiv_(
            a: *const f64,
            b: *const f64,
            c: *const f64,
            d: *const f64,
            p: *mut f64,
            q: *mut f64,
        );
        pub fn cladiv_(x: *const Complex<f32>, y: *const Complex<f32>) -> Complex<f32>;
        pub fn zladiv_(x: *const Complex<f64>, y: *const Complex<f64>) -> Complex<f64>;
        pub fn slarf_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const f32,
            incv: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
            sl: usize,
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
        pub fn clarf_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const Complex<f32>,
            incv: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            sl: usize,
        );
        pub fn zlarf_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const Complex<f64>,
            incv: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            sl: usize,
        );
        pub fn slarft_lvl2_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const f32,
            ldv: *const i32,
            tau: *const f32,
            t: *mut f32,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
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
        pub fn clarft_lvl2_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const Complex<f32>,
            ldv: *const i32,
            tau: *const Complex<f32>,
            t: *mut Complex<f32>,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn zlarft_lvl2_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const Complex<f64>,
            ldv: *const i32,
            tau: *const Complex<f64>,
            t: *mut Complex<f64>,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn slarf1f_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const f32,
            incv: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
            sl: usize,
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
        pub fn clarf1f_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const Complex<f32>,
            incv: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            sl: usize,
        );
        pub fn zlarf1f_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const Complex<f64>,
            incv: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            sl: usize,
        );
        pub fn slarf1l_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const f32,
            incv: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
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
        pub fn clarf1l_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const Complex<f32>,
            incv: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            sl: usize,
        );
        pub fn zlarf1l_(
            side: *const c_char,
            m: *const i32,
            n: *const i32,
            v: *const Complex<f64>,
            incv: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            sl: usize,
        );
        pub fn slarfb_(
            side: *const i8,
            trans: *const i8,
            direct: *const i8,
            storev: *const i8,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            v: *const f32,
            ldv: *const i32,
            t: *const f32,
            ldt: *const i32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
            ldwork: *const i32,
            side_len: usize,
            trans_len: usize,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn dlarfb_(
            side: *const i8,
            trans: *const i8,
            direct: *const i8,
            storev: *const i8,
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
        pub fn clarfb_(
            side: *const i8,
            trans: *const i8,
            direct: *const i8,
            storev: *const i8,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            v: *const Complex<f32>,
            ldv: *const i32,
            t: *const Complex<f32>,
            ldt: *const i32,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            ldwork: *const i32,
            side_len: usize,
            trans_len: usize,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn zlarfb_(
            side: *const i8,
            trans: *const i8,
            direct: *const i8,
            storev: *const i8,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            v: *const Complex<f64>,
            ldv: *const i32,
            t: *const Complex<f64>,
            ldt: *const i32,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            ldwork: *const i32,
            side_len: usize,
            trans_len: usize,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn slacn2_(
            n: *const i32,
            v: *mut f32,
            x: *mut f32,
            isgn: *mut i32,
            est: *mut f32,
            kase: *mut i32,
            isave: *mut i32,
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
        pub fn clacn2_(
            n: *const i32,
            v: *mut Complex<f32>,
            x: *mut Complex<f32>,
            est: *mut f32,
            kase: *mut i32,
            isave: *mut i32,
        );
        pub fn zlacn2_(
            n: *const i32,
            v: *mut Complex<f64>,
            x: *mut Complex<f64>,
            est: *mut f64,
            kase: *mut i32,
            isave: *mut i32,
        );
        pub fn dlaruv_(iseed: *mut i32, n: *const i32, x: *mut f64);
        pub fn slaruv_(iseed: *mut i32, n: *const i32, x: *mut f32);
        pub fn iparmq_(
            ispec: *const i32,
            name: *const c_char,
            opts: *const c_char,
            n: *const i32,
            ilo: *const i32,
            ihi: *const i32,
            lwork: *const i32,
            name_len: usize,
            opts_len: usize,
        ) -> i32;
        pub fn dlamc3_(a: *const f64, b: *const f64) -> f64;
        pub fn slamc3_(a: *const f32, b: *const f32) -> f32;
        pub fn ilaenv_(
            ispec: *const i32,
            name: *const c_char,
            opts: *const c_char,
            n1: *const i32,
            n2: *const i32,
            n3: *const i32,
            n4: *const i32,
            name_len: usize,
            opts_len: usize,
        ) -> i32;
        pub fn slarft_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const f32,
            ldv: *const i32,
            tau: *const f32,
            t: *mut f32,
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
        pub fn clarft_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const Complex<f32>,
            ldv: *const i32,
            tau: *const Complex<f32>,
            t: *mut Complex<f32>,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn zlarft_(
            direct: *const c_char,
            storev: *const c_char,
            n: *const i32,
            k: *const i32,
            v: *const Complex<f64>,
            ldv: *const i32,
            tau: *const Complex<f64>,
            t: *mut Complex<f64>,
            ldt: *const i32,
            direct_len: usize,
            storev_len: usize,
        );
        pub fn slarnv_(idist: *const i32, iseed: *mut i32, n: *const i32, x: *mut f32);
        pub fn dlarnv_(idist: *const i32, iseed: *mut i32, n: *const i32, x: *mut f64);
        pub fn clarnv_(idist: *const i32, iseed: *mut i32, n: *const i32, x: *mut Complex<f32>);
        pub fn zlarnv_(idist: *const i32, iseed: *mut i32, n: *const i32, x: *mut Complex<f64>);
        pub fn sgeqr2_(
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *mut f32,
            work: *mut f32,
            info: *mut i32,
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
        pub fn cgeqr2_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *mut Complex<f32>,
            work: *mut Complex<f32>,
            info: *mut i32,
        );
        pub fn zgeqr2_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *mut Complex<f64>,
            work: *mut Complex<f64>,
            info: *mut i32,
        );
        pub fn sgelq2_(
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *mut f32,
            work: *mut f32,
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
        pub fn cgelq2_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *mut Complex<f32>,
            work: *mut Complex<f32>,
            info: *mut i32,
        );
        pub fn zgelq2_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *mut Complex<f64>,
            work: *mut Complex<f64>,
            info: *mut i32,
        );
        pub fn sgelqf_(
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *mut f32,
            work: *mut f32,
            lwork: *const i32,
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
        pub fn cgelqf_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *mut Complex<f32>,
            work: *mut Complex<f32>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn zgelqf_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *mut Complex<f64>,
            work: *mut Complex<f64>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn sgeqrf_(
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *mut f32,
            work: *mut f32,
            lwork: *const i32,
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
        pub fn cgeqrf_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *mut Complex<f32>,
            work: *mut Complex<f32>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn zgeqrf_(
            m: *const i32,
            n: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *mut Complex<f64>,
            work: *mut Complex<f64>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn sorg2r_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *const f32,
            work: *mut f32,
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
        pub fn cung2r_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            work: *mut Complex<f32>,
            info: *mut i32,
        );
        pub fn zung2r_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            work: *mut Complex<f64>,
            info: *mut i32,
        );
        pub fn sorm2r_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f32,
            lda: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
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
        pub fn cunm2r_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn zunm2r_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn sorgqr_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *const f32,
            work: *mut f32,
            lwork: *const i32,
            info: *mut i32,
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
        pub fn cungqr_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            work: *mut Complex<f32>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn zungqr_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            work: *mut Complex<f64>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn sormqr_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f32,
            lda: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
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
        pub fn cunmqr_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn zunmqr_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn sorgl2_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *const f32,
            work: *mut f32,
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
        pub fn cungl2_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            work: *mut Complex<f32>,
            info: *mut i32,
        );
        pub fn zungl2_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            work: *mut Complex<f64>,
            info: *mut i32,
        );
        pub fn sorml2_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f32,
            lda: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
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
        pub fn cunml2_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn zunml2_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn sorglq_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut f32,
            lda: *const i32,
            tau: *const f32,
            work: *mut f32,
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
        pub fn cunglq_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            work: *mut Complex<f32>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn zunglq_(
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *mut Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            work: *mut Complex<f64>,
            lwork: *const i32,
            info: *mut i32,
        );
        pub fn sormlq_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const f32,
            lda: *const i32,
            tau: *const f32,
            c: *mut f32,
            ldc: *const i32,
            work: *mut f32,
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
        pub fn cunmlq_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f32>,
            lda: *const i32,
            tau: *const Complex<f32>,
            c: *mut Complex<f32>,
            ldc: *const i32,
            work: *mut Complex<f32>,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
        pub fn zunmlq_(
            side: *const c_char,
            trans: *const c_char,
            m: *const i32,
            n: *const i32,
            k: *const i32,
            a: *const Complex<f64>,
            lda: *const i32,
            tau: *const Complex<f64>,
            c: *mut Complex<f64>,
            ldc: *const i32,
            work: *mut Complex<f64>,
            lwork: *const i32,
            info: *mut i32,
            side_len: usize,
            trans_len: usize,
        );
    }
}

// ---------------------------------------------------------------------------
// Bit-exact comparison
// ---------------------------------------------------------------------------

/// Bit-for-bit equality. Deliberately *not* an epsilon comparison: these are
/// the same arithmetic operations in the same order, so the results should be
/// identical down to the last bit. NaNs compare equal by payload so that a
/// NaN-producing input still has a well-defined expectation.
trait BitExact: Copy + std::fmt::Debug {
    fn bit_exact(self, other: Self) -> bool;
}

impl BitExact for f32 {
    fn bit_exact(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl BitExact for f64 {
    fn bit_exact(self, other: Self) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl BitExact for i32 {
    fn bit_exact(self, other: Self) -> bool {
        self == other
    }
}

impl<T: BitExact + num::traits::Num> BitExact for Complex<T> {
    fn bit_exact(self, other: Self) -> bool {
        self.re.bit_exact(other.re) && self.im.bit_exact(other.im)
    }
}

/// Asserts two buffers agree bit for bit, reporting the first divergence.
fn assert_bit_exact<T: BitExact>(rust: &[T], fortran: &[T], what: &str, case: &str) {
    assert_eq!(
        rust.len(),
        fortran.len(),
        "{what}: length mismatch for case {case}"
    );
    for (i, (r, f)) in rust.iter().zip(fortran.iter()).enumerate() {
        assert!(
            r.bit_exact(*f),
            "{what}: mismatch at index {i} for case {case}\n  \
             rust    = {r:?}\n  fortran = {f:?}",
        );
    }
}

// ---------------------------------------------------------------------------
// Deterministic input generation
// ---------------------------------------------------------------------------

/// A small deterministic LCG, so the pseudo-random sweeps are reproducible and
/// the exact same values reach both implementations.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// A value in roughly [-2, 2), kept well away from zero for divisors.
    fn unit(&mut self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let v = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        v.mul_add(4.0, -2.0)
    }

    /// A value guaranteed not to be near zero, for use as a divisor.
    fn nonzero(&mut self) -> f64 {
        let v = self.unit();
        if v.abs() < 0.25 {
            v + 0.75_f64.copysign(v)
        } else {
            v
        }
    }
}

/// An element type that both implementations can be driven with.
trait Elem: Number + BitExact {
    /// A generic value.
    fn sample(rng: &mut Rng) -> Self;
    /// A value safe to divide by.
    fn gen_nonzero(rng: &mut Rng) -> Self;
    fn from_f64(v: f64) -> Self;
}

impl Elem for f32 {
    #[allow(clippy::cast_possible_truncation)]
    fn sample(rng: &mut Rng) -> Self {
        rng.unit() as Self
    }
    #[allow(clippy::cast_possible_truncation)]
    fn gen_nonzero(rng: &mut Rng) -> Self {
        rng.nonzero() as Self
    }
    #[allow(clippy::cast_possible_truncation)]
    fn from_f64(v: f64) -> Self {
        v as Self
    }
}

impl Elem for f64 {
    fn sample(rng: &mut Rng) -> Self {
        rng.unit()
    }
    fn gen_nonzero(rng: &mut Rng) -> Self {
        rng.nonzero()
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

impl Elem for Complex<f32> {
    fn sample(rng: &mut Rng) -> Self {
        Self::new(f32::sample(rng), f32::sample(rng))
    }
    fn gen_nonzero(rng: &mut Rng) -> Self {
        Self::new(f32::gen_nonzero(rng), f32::gen_nonzero(rng))
    }
    fn from_f64(v: f64) -> Self {
        Self::new(f32::from_f64(v), 0.0)
    }
}

impl Elem for Complex<f64> {
    fn sample(rng: &mut Rng) -> Self {
        Self::new(f64::sample(rng), f64::sample(rng))
    }
    fn gen_nonzero(rng: &mut Rng) -> Self {
        Self::new(f64::gen_nonzero(rng), f64::gen_nonzero(rng))
    }
    fn from_f64(v: f64) -> Self {
        Self::new(v, 0.0)
    }
}

// ---------------------------------------------------------------------------
// larscl2
// ---------------------------------------------------------------------------

/// Signature of the Rust `?larscl2` entry points. `R` is the element type of
/// the scaling vector, which is *real* even when the matrix `T` is complex.
type RustLarscl2<T, R> =
    fn(i32, i32, &FortranArray<R>, &mut FortranArray<T>, i32) -> lapack_rs::error::Result<()>;
/// Slice-based wrapper around the Fortran `?larscl2`.
type FortranLarscl2<T, R> = fn(i32, i32, &[R], &mut [T], i32);

fn check_larscl2<T: Elem, R: Elem>(
    rust: RustLarscl2<T, R>,
    fortran: FortranLarscl2<T, R>,
    seed: u64,
) {
    // (m, n, ldx) shapes, including ldx > m and the empty cases.
    let cases: &[(i32, i32, i32)] = &[
        (2, 3, 2),
        (3, 4, 3),
        (2, 3, 5),
        (1, 1, 1),
        (4, 1, 6),
        (0, 0, 1),
    ];
    for &(m, n, ldx) in cases {
        let mut rng = Rng::new(seed);
        let d: Vec<R> = (0..m.max(1)).map(|_| R::gen_nonzero(&mut rng)).collect();
        let x: Vec<T> = (0..(ldx * n).max(1)).map(|_| T::sample(&mut rng)).collect();

        let case = format!("m={m} n={n} ldx={ldx}");

        let mut x_rust = FortranArray::new(&x, &[ldx as usize, n as usize]);
        rust(
            m,
            n,
            &FortranArray::new(&d, &[m.max(1) as usize]),
            &mut x_rust,
            ldx,
        )
        .unwrap_or_else(|e| panic!("larscl2 rejected valid args for {case}: {e}"));

        let mut x_fortran = x.clone();
        fortran(m, n, &d, &mut x_fortran, ldx);

        assert_bit_exact(x_rust.get_data(), &x_fortran, "larscl2 x", &case);
    }
}

fn f_slarscl2(m: i32, n: i32, d: &[f32], x: &mut [f32], ldx: i32) {
    unsafe { ffi::slarscl2_(&m, &n, d.as_ptr(), x.as_mut_ptr(), &ldx) }
}
fn f_dlarscl2(m: i32, n: i32, d: &[f64], x: &mut [f64], ldx: i32) {
    unsafe { ffi::dlarscl2_(&m, &n, d.as_ptr(), x.as_mut_ptr(), &ldx) }
}
fn f_clarscl2(m: i32, n: i32, d: &[f32], x: &mut [Complex<f32>], ldx: i32) {
    unsafe { ffi::clarscl2_(&m, &n, d.as_ptr(), x.as_mut_ptr(), &ldx) }
}
fn f_zlarscl2(m: i32, n: i32, d: &[f64], x: &mut [Complex<f64>], ldx: i32) {
    unsafe { ffi::zlarscl2_(&m, &n, d.as_ptr(), x.as_mut_ptr(), &ldx) }
}

#[test]
fn parity_slarscl2() {
    check_larscl2(lapack_rs::larscl2::slarscl2, f_slarscl2, 1001);
}
#[test]
fn parity_dlarscl2() {
    check_larscl2(lapack_rs::larscl2::dlarscl2, f_dlarscl2, 1002);
}
#[test]
fn parity_clarscl2() {
    check_larscl2(lapack_rs::larscl2::clarscl2, f_clarscl2, 1003);
}
#[test]
fn parity_zlarscl2() {
    check_larscl2(lapack_rs::larscl2::zlarscl2, f_zlarscl2, 1004);
}

// ---------------------------------------------------------------------------
// lacrt
// ---------------------------------------------------------------------------

type RustLacrt<T> = fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, T, T);
type FortranLacrt<T> = fn(i32, &mut [T], i32, &mut [T], i32, T, T);

fn check_lacrt<T: Elem>(rust: RustLacrt<T>, fortran: FortranLacrt<T>, seed: u64) {
    // Unit, non-unit, negative and mixed-sign increments.
    let cases: &[(i32, i32, i32)] = &[
        (5, 1, 1),
        (5, 2, 1),
        (5, 1, 3),
        (4, -1, -1),
        (4, -2, 3),
        (3, 2, -2),
        (1, 1, 1),
        (0, 1, 1),
    ];
    for &(n, incx, incy) in cases {
        let mut rng = Rng::new(seed);
        let lenx = (1 + (n - 1).max(0) * incx.abs()).max(1) as usize;
        let leny = (1 + (n - 1).max(0) * incy.abs()).max(1) as usize;

        let cx: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();
        let cy: Vec<T> = (0..leny).map(|_| T::sample(&mut rng)).collect();
        let c = T::sample(&mut rng);
        let s = T::sample(&mut rng);

        let case = format!("n={n} incx={incx} incy={incy}");

        let mut cx_rust = FortranArray::new(&cx, &[lenx]);
        let mut cy_rust = FortranArray::new(&cy, &[leny]);
        rust(n, &mut cx_rust, incx, &mut cy_rust, incy, c, s);

        let mut cx_fortran = cx.clone();
        let mut cy_fortran = cy.clone();
        fortran(n, &mut cx_fortran, incx, &mut cy_fortran, incy, c, s);

        assert_bit_exact(cx_rust.get_data(), &cx_fortran, "lacrt cx", &case);
        assert_bit_exact(cy_rust.get_data(), &cy_fortran, "lacrt cy", &case);
    }
}

fn f_clacrt(
    n: i32,
    cx: &mut [Complex<f32>],
    incx: i32,
    cy: &mut [Complex<f32>],
    incy: i32,
    c: Complex<f32>,
    s: Complex<f32>,
) {
    unsafe { ffi::clacrt_(&n, cx.as_mut_ptr(), &incx, cy.as_mut_ptr(), &incy, &c, &s) }
}
fn f_zlacrt(
    n: i32,
    cx: &mut [Complex<f64>],
    incx: i32,
    cy: &mut [Complex<f64>],
    incy: i32,
    c: Complex<f64>,
    s: Complex<f64>,
) {
    unsafe { ffi::zlacrt_(&n, cx.as_mut_ptr(), &incx, cy.as_mut_ptr(), &incy, &c, &s) }
}

#[test]
fn parity_clacrt() {
    check_lacrt(lapack_rs::lacrt::clacrt, f_clacrt, 1005);
}
#[test]
fn parity_zlacrt() {
    check_lacrt(lapack_rs::lacrt::zlacrt, f_zlacrt, 1006);
}

// ---------------------------------------------------------------------------
// lapmr
// ---------------------------------------------------------------------------

type RustLapmr<T> = fn(bool, i32, i32, &mut FortranArray<T>, i32, &mut FortranArray<i32>);
type FortranLapmr<T> = fn(bool, i32, i32, &mut [T], i32, &mut [i32]);

fn check_lapmr<T: Elem>(rust: RustLapmr<T>, fortran: FortranLapmr<T>, seed: u64) {
    // A mix of permutations: identity, a full reversal, a multi-cycle
    // permutation, a single transposition, and degenerate sizes.
    let permutations: &[(i32, Vec<i32>)] = &[
        (4, vec![1, 2, 3, 4]),
        (4, vec![4, 3, 2, 1]),
        (5, vec![3, 1, 5, 2, 4]),
        (5, vec![2, 1, 3, 5, 4]),
        (6, vec![6, 5, 4, 3, 2, 1]),
        (1, vec![1]),
    ];

    for (m, k) in permutations {
        let m = *m;
        for &forwrd in &[true, false] {
            // Exercise both ldx == m and ldx > m.
            for &ldx in &[m, m + 2] {
                for &n in &[3, 1] {
                    let mut rng = Rng::new(seed);
                    let x: Vec<T> = (0..(ldx * n) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();

                    let case = format!("m={m} n={n} ldx={ldx} forwrd={forwrd} k={k:?}");

                    let mut x_rust = FortranArray::new(&x, &[ldx as usize, n as usize]);
                    let mut k_rust = FortranArray::new(k, &[m as usize]);
                    rust(forwrd, m, n, &mut x_rust, ldx, &mut k_rust);

                    let mut x_fortran = x.clone();
                    let mut k_fortran = k.clone();
                    fortran(forwrd, m, n, &mut x_fortran, ldx, &mut k_fortran);

                    assert_bit_exact(x_rust.get_data(), &x_fortran, "lapmr x", &case);
                    // K is used as scratch but must be restored on exit.
                    assert_bit_exact(k_rust.get_data(), &k_fortran, "lapmr k", &case);
                }
            }
        }
    }
}

/// Fortran `LOGICAL(4)`: `.TRUE.` is 1, `.FALSE.` is 0.
const fn logical(v: bool) -> i32 {
    v as i32
}

fn f_slapmr(forwrd: bool, m: i32, n: i32, x: &mut [f32], ldx: i32, k: &mut [i32]) {
    unsafe {
        ffi::slapmr_(
            &logical(forwrd),
            &m,
            &n,
            x.as_mut_ptr(),
            &ldx,
            k.as_mut_ptr(),
        )
    }
}
fn f_dlapmr(forwrd: bool, m: i32, n: i32, x: &mut [f64], ldx: i32, k: &mut [i32]) {
    unsafe {
        ffi::dlapmr_(
            &logical(forwrd),
            &m,
            &n,
            x.as_mut_ptr(),
            &ldx,
            k.as_mut_ptr(),
        )
    }
}
fn f_clapmr(forwrd: bool, m: i32, n: i32, x: &mut [Complex<f32>], ldx: i32, k: &mut [i32]) {
    unsafe {
        ffi::clapmr_(
            &logical(forwrd),
            &m,
            &n,
            x.as_mut_ptr(),
            &ldx,
            k.as_mut_ptr(),
        )
    }
}
fn f_zlapmr(forwrd: bool, m: i32, n: i32, x: &mut [Complex<f64>], ldx: i32, k: &mut [i32]) {
    unsafe {
        ffi::zlapmr_(
            &logical(forwrd),
            &m,
            &n,
            x.as_mut_ptr(),
            &ldx,
            k.as_mut_ptr(),
        )
    }
}

#[test]
fn parity_slapmr() {
    check_lapmr(lapack_rs::lapmr::slapmr, f_slapmr, 1007);
}
#[test]
fn parity_dlapmr() {
    check_lapmr(lapack_rs::lapmr::dlapmr, f_dlapmr, 1008);
}
#[test]
fn parity_clapmr() {
    check_lapmr(lapack_rs::lapmr::clapmr, f_clapmr, 1009);
}
#[test]
fn parity_zlapmr() {
    check_lapmr(lapack_rs::lapmr::zlapmr, f_zlapmr, 1010);
}

// ---------------------------------------------------------------------------
// laesy
// ---------------------------------------------------------------------------

type RustLaesy<T> = fn(T, T, T, &mut T, &mut T, &mut T, &mut T, &mut T);
type FortranLaesy<T> = fn(T, T, T) -> [T; 5];

fn check_laesy<T: Elem>(rust: RustLaesy<T>, fortran: FortranLaesy<T>, seed: u64) {
    let mut rng = Rng::new(seed);

    let mut cases: Vec<(T, T, T)> = Vec::new();

    // Handcrafted edge cases: diagonal matrices (b == 0, both orderings),
    // an identity, and a zero matrix.
    let zero = T::from_f64(0.0);
    cases.push((T::from_f64(3.0), zero, T::from_f64(1.0)));
    cases.push((T::from_f64(1.0), zero, T::from_f64(3.0)));
    cases.push((T::from_f64(1.0), zero, T::from_f64(1.0)));
    cases.push((zero, zero, zero));
    // Tiny and huge off-diagonals, to reach both branches of the |sn1| test.
    cases.push((T::from_f64(4.0), T::from_f64(1e-6), T::from_f64(4.0)));
    cases.push((T::from_f64(1.0), T::from_f64(1e6), T::from_f64(1.0)));
    cases.push((T::from_f64(1.0), T::from_f64(10.0), T::from_f64(1.0)));

    // Plus a pseudo-random sweep over general complex matrices.
    for _ in 0..64 {
        cases.push((
            T::sample(&mut rng),
            T::sample(&mut rng),
            T::sample(&mut rng),
        ));
    }

    for (a, b, c) in cases {
        let case = format!("a={a:?} b={b:?} c={c:?}");

        let mut out = [T::zero(); 5];
        let (rt1, rest) = out.split_at_mut(1);
        let (rt2, rest) = rest.split_at_mut(1);
        let (evscal, rest) = rest.split_at_mut(1);
        let (cs1, sn1) = rest.split_at_mut(1);
        rust(
            a,
            b,
            c,
            &mut rt1[0],
            &mut rt2[0],
            &mut evscal[0],
            &mut cs1[0],
            &mut sn1[0],
        );

        let expected = fortran(a, b, c);
        assert_bit_exact(&out, &expected, "laesy [rt1,rt2,evscal,cs1,sn1]", &case);
    }
}

fn f_claesy(a: Complex<f32>, b: Complex<f32>, c: Complex<f32>) -> [Complex<f32>; 5] {
    let mut o = [Complex::new(0.0, 0.0); 5];
    unsafe {
        let p = o.as_mut_ptr();
        ffi::claesy_(&a, &b, &c, p, p.add(1), p.add(2), p.add(3), p.add(4));
    }
    o
}
fn f_zlaesy(a: Complex<f64>, b: Complex<f64>, c: Complex<f64>) -> [Complex<f64>; 5] {
    let mut o = [Complex::new(0.0, 0.0); 5];
    unsafe {
        let p = o.as_mut_ptr();
        ffi::zlaesy_(&a, &b, &c, p, p.add(1), p.add(2), p.add(3), p.add(4));
    }
    o
}

#[test]
fn parity_claesy() {
    check_laesy(lapack_rs::laesy::claesy, f_claesy, 1011);
}
#[test]
fn parity_zlaesy() {
    check_laesy(lapack_rs::laesy::zlaesy, f_zlaesy, 1012);
}

// ---------------------------------------------------------------------------
// labad
// ---------------------------------------------------------------------------

#[test]
fn parity_slabad() {
    for &(small, large) in &[(1e-30_f32, 1e30_f32), (0.0, 0.0), (1.0, 2.0)] {
        let (mut rs, mut rl) = (small, large);
        lapack_rs::labad::slabad(&mut rs, &mut rl);

        let (mut fs, mut fl) = (small, large);
        unsafe { ffi::slabad_(&mut fs, &mut fl) };

        assert_bit_exact(&[rs, rl], &[fs, fl], "slabad", &format!("{small},{large}"));
    }
}

#[test]
fn parity_dlabad() {
    for &(small, large) in &[(1e-300_f64, 1e300_f64), (0.0, 0.0), (1.0, 2.0)] {
        let (mut rs, mut rl) = (small, large);
        lapack_rs::labad::dlabad(&mut rs, &mut rl);

        let (mut fs, mut fl) = (small, large);
        unsafe { ffi::dlabad_(&mut fs, &mut fl) };

        assert_bit_exact(&[rs, rl], &[fs, fl], "dlabad", &format!("{small},{large}"));
    }
}

// ---------------------------------------------------------------------------
// tbmv
// ---------------------------------------------------------------------------

type RustTbmv<T> = fn(
    lapack_rs::options::Uplo,
    lapack_rs::options::Trans,
    lapack_rs::options::Diag,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranTbmv<T> = fn(char, char, char, i32, i32, &[T], i32, &mut [T], i32);

fn check_tbmv<T: Elem>(rust: RustTbmv<T>, fortran: FortranTbmv<T>, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in &[
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                for &(n, k, lda) in &[(5, 2, 3), (6, 0, 1), (4, 3, 4), (1, 0, 1), (7, 2, 5)] {
                    for &incx in &[1_i32, -1, 2, -3] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let lenx = (1 + (n - 1) * incx.abs()) as usize;
                        let mut x: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();
                        // Force zeros into x: the reference has no early-out on
                        // zero, but the Rust port added one, so the zero path
                        // has to be exercised deliberately.
                        for (i, v) in x.iter_mut().enumerate() {
                            if i % 3 == 1 {
                                *v = T::zero();
                            }
                        }

                        // The Fortran side still takes characters; the enums
                        // convert back so both sides get the same option.
                        let (cu, ct, cd) = (uplo.to_char(), trans.to_char(), diag.to_char());
                        let case = format!("{cu}{ct}{cd} n={n} k={k} lda={lda} incx={incx}");

                        let mut x_rust = FortranArray::new(&x, &[lenx]);
                        rust(
                            uplo,
                            trans,
                            diag,
                            n,
                            k,
                            &FortranArray::new(&a, &[lda as usize, n as usize]),
                            lda,
                            &mut x_rust,
                            incx,
                        )
                        .unwrap_or_else(|e| panic!("tbmv rejected valid args for {case}: {e}"));

                        let mut x_fortran = x.clone();
                        fortran(cu, ct, cd, n, k, &a, lda, &mut x_fortran, incx);

                        assert_bit_exact(x_rust.get_data(), &x_fortran, "tbmv x", &case);
                    }
                }
            }
        }
    }
}

macro_rules! fortran_tbmv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            trans: char,
            diag: char,
            n: i32,
            k: i32,
            a: &[$t],
            lda: i32,
            x: &mut [$t],
            incx: i32,
        ) {
            let (u, t, d) = (uplo as i8, trans as i8, diag as i8);
            unsafe {
                ffi::$sym(
                    &u,
                    &t,
                    &d,
                    &n,
                    &k,
                    a.as_ptr(),
                    &lda,
                    x.as_mut_ptr(),
                    &incx,
                    1,
                    1,
                    1,
                );
            }
        }
    };
}

fortran_tbmv!(f_stbmv, stbmv_, f32);
fortran_tbmv!(f_dtbmv, dtbmv_, f64);
fortran_tbmv!(f_ctbmv, ctbmv_, Complex<f32>);
fortran_tbmv!(f_ztbmv, ztbmv_, Complex<f64>);

#[test]
fn parity_stbmv() {
    check_tbmv(lapack_rs::blas::tbmv::stbmv, f_stbmv, 1013);
}
#[test]
fn parity_dtbmv() {
    check_tbmv(lapack_rs::blas::tbmv::dtbmv, f_dtbmv, 1014);
}
#[test]
fn parity_ctbmv() {
    check_tbmv(lapack_rs::blas::tbmv::ctbmv, f_ctbmv, 1015);
}
#[test]
fn parity_ztbmv() {
    check_tbmv(lapack_rs::blas::tbmv::ztbmv, f_ztbmv, 1016);
}

// ---------------------------------------------------------------------------
// gemv
// ---------------------------------------------------------------------------

type RustGemv<T> = fn(
    lapack_rs::options::Trans,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranGemv<T> = fn(char, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32);

fn check_gemv<T: Elem>(rust: RustGemv<T>, fortran: FortranGemv<T>, seed: u64) {
    use lapack_rs::options::Trans;
    for &trans in &[
        Trans::NoTranspose,
        Trans::Transpose,
        Trans::ConjugateTranspose,
    ] {
        // (m, n, lda) with lda == m and lda > m, plus empty and 1x1 cases.
        for &(m, n, lda) in &[
            (4, 3, 4),
            (3, 5, 6),
            (1, 1, 1),
            (5, 2, 5),
            (0, 3, 1),
            (2, 0, 2),
        ] {
            for &incx in &[1_i32, 2, -1, -2] {
                for &incy in &[1_i32, 2, -1, -3] {
                    // alpha/beta sweep includes the reference's special values:
                    // alpha = 0 short-circuits after scaling, beta = 0 clears y,
                    // beta = 1 skips the scaling pass entirely.
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.5)] {
                            let mut rng = Rng::new(seed);
                            // x has length lenx, y length leny -- swapped by trans.
                            let (lenx, leny) = if trans == Trans::NoTranspose {
                                (n, m)
                            } else {
                                (m, n)
                            };
                            let a: Vec<T> = (0..(lda * n).max(1) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            let lx = vec_len(lenx, incx);
                            let ly = vec_len(leny, incy);
                            let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                            let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();

                            let ct = trans.to_char();
                            let case = format!(
                                "{ct} m={m} n={n} lda={lda} incx={incx} incy={incy} \
                                 alpha={alpha:?} beta={beta:?}"
                            );

                            let mut y_rust = FortranArray::new(&y, &[ly]);
                            rust(
                                trans,
                                m,
                                n,
                                alpha,
                                &FortranArray::new(&a, &[lda as usize, n.max(1) as usize]),
                                lda,
                                &FortranArray::new(&x, &[lx]),
                                incx,
                                beta,
                                &mut y_rust,
                                incy,
                            )
                            .unwrap_or_else(|e| panic!("gemv rejected valid args for {case}: {e}"));

                            let mut y_fortran = y.clone();
                            fortran(
                                ct,
                                m,
                                n,
                                alpha,
                                &a,
                                lda,
                                &x,
                                incx,
                                beta,
                                &mut y_fortran,
                                incy,
                            );

                            assert_bit_exact(y_rust.get_data(), &y_fortran, "gemv y", &case);
                        }
                    }
                }
            }
        }
    }
}

macro_rules! fortran_gemv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            trans: char,
            m: i32,
            n: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            x: &[$t],
            incx: i32,
            beta: $t,
            y: &mut [$t],
            incy: i32,
        ) {
            let t = trans as i8;
            unsafe {
                ffi::$sym(
                    &t,
                    &m,
                    &n,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    x.as_ptr(),
                    &incx,
                    &beta,
                    y.as_mut_ptr(),
                    &incy,
                    1,
                );
            }
        }
    };
}

fortran_gemv!(f_sgemv, sgemv_, f32);
fortran_gemv!(f_dgemv, dgemv_, f64);
fortran_gemv!(f_cgemv, cgemv_, Complex<f32>);
fortran_gemv!(f_zgemv, zgemv_, Complex<f64>);

#[test]
fn parity_sgemv() {
    check_gemv(lapack_rs::blas::gemv::sgemv, f_sgemv, 1017);
}
#[test]
fn parity_dgemv() {
    check_gemv(lapack_rs::blas::gemv::dgemv, f_dgemv, 1018);
}
#[test]
fn parity_cgemv() {
    check_gemv(lapack_rs::blas::gemv::cgemv, f_cgemv, 1019);
}
#[test]
fn parity_zgemv() {
    check_gemv(lapack_rs::blas::gemv::zgemv, f_zgemv, 1020);
}

// ---------------------------------------------------------------------------
// gemm
// ---------------------------------------------------------------------------

type RustGemm<T> = fn(
    lapack_rs::options::Trans,
    lapack_rs::options::Trans,
    i32,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranGemm<T> = fn(char, char, i32, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32);

fn check_gemm<T: Elem>(rust: RustGemm<T>, fortran: FortranGemm<T>, seed: u64) {
    use lapack_rs::options::Trans;
    let transes = [
        Trans::NoTranspose,
        Trans::Transpose,
        Trans::ConjugateTranspose,
    ];
    for &transa in &transes {
        for &transb in &transes {
            // (m, n, k) shapes, including empty dimensions and 1x1x1.
            for &(m, n, k) in &[
                (3, 4, 2),
                (2, 2, 3),
                (1, 1, 1),
                (4, 1, 5),
                (0, 3, 2),
                (3, 0, 2),
                (3, 4, 0),
            ] {
                // A is nrowa by (k or m); B is nrowb by (n or k). Leading
                // dimensions are padded past the row count to exercise ldx > n.
                let nota = transa == Trans::NoTranspose;
                let notb = transb == Trans::NoTranspose;
                let (nrowa, ncola) = if nota { (m, k) } else { (k, m) };
                let (nrowb, ncolb) = if notb { (k, n) } else { (n, k) };
                let lda = nrowa + 1;
                let ldb = nrowb + 1;
                let ldc = m + 2;

                for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.5)] {
                    for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.75)] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * ncola).max(1) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let b: Vec<T> = (0..(ldb * ncolb).max(1) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let c: Vec<T> = (0..(ldc * n).max(1) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();

                        let (cta, ctb) = (transa.to_char(), transb.to_char());
                        let case = format!(
                            "{cta}{ctb} m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} \
                             alpha={alpha:?} beta={beta:?}"
                        );

                        let mut c_rust = FortranArray::new(&c, &[ldc as usize, n.max(1) as usize]);
                        rust(
                            transa,
                            transb,
                            m,
                            n,
                            k,
                            alpha,
                            &FortranArray::new(&a, &[lda as usize, ncola.max(1) as usize]),
                            lda,
                            &FortranArray::new(&b, &[ldb as usize, ncolb.max(1) as usize]),
                            ldb,
                            beta,
                            &mut c_rust,
                            ldc,
                        )
                        .unwrap_or_else(|e| panic!("gemm rejected valid args for {case}: {e}"));

                        let mut c_fortran = c.clone();
                        fortran(
                            cta,
                            ctb,
                            m,
                            n,
                            k,
                            alpha,
                            &a,
                            lda,
                            &b,
                            ldb,
                            beta,
                            &mut c_fortran,
                            ldc,
                        );

                        assert_bit_exact(c_rust.get_data(), &c_fortran, "gemm c", &case);
                    }
                }
            }
        }
    }
}

macro_rules! fortran_gemm {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            transa: char,
            transb: char,
            m: i32,
            n: i32,
            k: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            b: &[$t],
            ldb: i32,
            beta: $t,
            c: &mut [$t],
            ldc: i32,
        ) {
            let (ta, tb) = (transa as i8, transb as i8);
            unsafe {
                ffi::$sym(
                    &ta,
                    &tb,
                    &m,
                    &n,
                    &k,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    b.as_ptr(),
                    &ldb,
                    &beta,
                    c.as_mut_ptr(),
                    &ldc,
                    1,
                    1,
                );
            }
        }
    };
}

fortran_gemm!(f_sgemm, sgemm_, f32);
fortran_gemm!(f_dgemm, dgemm_, f64);
fortran_gemm!(f_cgemm, cgemm_, Complex<f32>);
fortran_gemm!(f_zgemm, zgemm_, Complex<f64>);

#[test]
fn parity_sgemm() {
    check_gemm(lapack_rs::blas::gemm::sgemm, f_sgemm, 1021);
}
#[test]
fn parity_dgemm() {
    check_gemm(lapack_rs::blas::gemm::dgemm, f_dgemm, 1022);
}
#[test]
fn parity_cgemm() {
    check_gemm(lapack_rs::blas::gemm::cgemm, f_cgemm, 1023);
}
#[test]
fn parity_zgemm() {
    check_gemm(lapack_rs::blas::gemm::zgemm, f_zgemm, 1024);
}

// ---------------------------------------------------------------------------
// ger / geru / gerc (rank-1 update)
// ---------------------------------------------------------------------------

type RustGer<T> = fn(
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranGer<T> = fn(i32, i32, T, &[T], i32, &[T], i32, &mut [T], i32);

fn check_ger<T: Elem>(rust: RustGer<T>, fortran: FortranGer<T>, seed: u64) {
    // (m, n, lda) with lda == m and lda > m, plus empty and 1x1 cases.
    for &(m, n, lda) in &[
        (4, 3, 4),
        (3, 5, 6),
        (1, 1, 1),
        (5, 2, 5),
        (0, 3, 1),
        (2, 0, 2),
    ] {
        for &incx in &[1_i32, 2, -1, -2] {
            for &incy in &[1_i32, 2, -1, -3] {
                for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                    let mut rng = Rng::new(seed);
                    let a: Vec<T> = (0..(lda * n).max(1) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();
                    let lx = vec_len(m, incx);
                    let ly = vec_len(n, incy);
                    let mut x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                    let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                    // Force a zero into x so the negative-stride bookkeeping is
                    // exercised, and a zero into y so the `Y(JY) != 0`
                    // column-skip guard is compared rather than assumed.
                    if lx > 1 {
                        x[lx / 2] = T::zero();
                    }
                    let mut y = y;
                    if ly > 1 {
                        y[ly / 2] = T::zero();
                    }

                    let case =
                        format!("m={m} n={n} lda={lda} incx={incx} incy={incy} alpha={alpha:?}");

                    let mut a_rust = FortranArray::new(&a, &[lda as usize, n.max(1) as usize]);
                    rust(
                        m,
                        n,
                        alpha,
                        &FortranArray::new(&x, &[lx]),
                        incx,
                        &FortranArray::new(&y, &[ly]),
                        incy,
                        &mut a_rust,
                        lda,
                    )
                    .unwrap_or_else(|e| panic!("ger rejected valid args for {case}: {e}"));

                    let mut a_fortran = a.clone();
                    fortran(m, n, alpha, &x, incx, &y, incy, &mut a_fortran, lda);

                    assert_bit_exact(a_rust.get_data(), &a_fortran, "ger a", &case);
                }
            }
        }
    }
}

macro_rules! fortran_ger {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            m: i32,
            n: i32,
            alpha: $t,
            x: &[$t],
            incx: i32,
            y: &[$t],
            incy: i32,
            a: &mut [$t],
            lda: i32,
        ) {
            unsafe {
                ffi::$sym(
                    &m,
                    &n,
                    &alpha,
                    x.as_ptr(),
                    &incx,
                    y.as_ptr(),
                    &incy,
                    a.as_mut_ptr(),
                    &lda,
                );
            }
        }
    };
}

fortran_ger!(f_sger, sger_, f32);
fortran_ger!(f_dger, dger_, f64);
fortran_ger!(f_cgeru, cgeru_, Complex<f32>);
fortran_ger!(f_zgeru, zgeru_, Complex<f64>);
fortran_ger!(f_cgerc, cgerc_, Complex<f32>);
fortran_ger!(f_zgerc, zgerc_, Complex<f64>);

#[test]
fn parity_sger() {
    check_ger(lapack_rs::blas::ger::sger, f_sger, 1025);
}
#[test]
fn parity_dger() {
    check_ger(lapack_rs::blas::ger::dger, f_dger, 1026);
}
#[test]
fn parity_cgeru() {
    check_ger(lapack_rs::blas::ger::cgeru, f_cgeru, 1027);
}
#[test]
fn parity_zgeru() {
    check_ger(lapack_rs::blas::ger::zgeru, f_zgeru, 1028);
}
#[test]
fn parity_cgerc() {
    check_ger(lapack_rs::blas::ger::cgerc, f_cgerc, 1029);
}
#[test]
fn parity_zgerc() {
    check_ger(lapack_rs::blas::ger::zgerc, f_zgerc, 1030);
}

// ---------------------------------------------------------------------------
// trmv
// ---------------------------------------------------------------------------

type RustTrmv<T> = fn(
    lapack_rs::options::Uplo,
    lapack_rs::options::Trans,
    lapack_rs::options::Diag,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranTrmv<T> = fn(char, char, char, i32, &[T], i32, &mut [T], i32);

fn check_trmv<T: Elem>(rust: RustTrmv<T>, fortran: FortranTrmv<T>, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in &[
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                for &(n, lda) in &[(5, 5), (6, 8), (4, 4), (1, 1), (7, 9)] {
                    for &incx in &[1_i32, -1, 2, -3] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let lenx = (1 + (n - 1) * incx.abs()) as usize;
                        let mut x: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();
                        // Force zeros into x: the reference has no early-out on
                        // zero, so the zero path has to be exercised deliberately.
                        for (i, v) in x.iter_mut().enumerate() {
                            if i % 3 == 1 {
                                *v = T::zero();
                            }
                        }

                        let (cu, ct, cd) = (uplo.to_char(), trans.to_char(), diag.to_char());
                        let case = format!("{cu}{ct}{cd} n={n} lda={lda} incx={incx}");

                        let mut x_rust = FortranArray::new(&x, &[lenx]);
                        rust(
                            uplo,
                            trans,
                            diag,
                            n,
                            &FortranArray::new(&a, &[lda as usize, n as usize]),
                            lda,
                            &mut x_rust,
                            incx,
                        )
                        .unwrap_or_else(|e| panic!("trmv rejected valid args for {case}: {e}"));

                        let mut x_fortran = x.clone();
                        fortran(cu, ct, cd, n, &a, lda, &mut x_fortran, incx);

                        assert_bit_exact(x_rust.get_data(), &x_fortran, "trmv x", &case);
                    }
                }
            }
        }
    }
}

macro_rules! fortran_trmv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            trans: char,
            diag: char,
            n: i32,
            a: &[$t],
            lda: i32,
            x: &mut [$t],
            incx: i32,
        ) {
            let (u, t, d) = (uplo as i8, trans as i8, diag as i8);
            unsafe {
                ffi::$sym(
                    &u,
                    &t,
                    &d,
                    &n,
                    a.as_ptr(),
                    &lda,
                    x.as_mut_ptr(),
                    &incx,
                    1,
                    1,
                    1,
                );
            }
        }
    };
}

fortran_trmv!(f_strmv, strmv_, f32);
fortran_trmv!(f_dtrmv, dtrmv_, f64);
fortran_trmv!(f_ctrmv, ctrmv_, Complex<f32>);
fortran_trmv!(f_ztrmv, ztrmv_, Complex<f64>);

#[test]
fn parity_strmv() {
    check_trmv(lapack_rs::blas::trmv::strmv, f_strmv, 1031);
}
#[test]
fn parity_dtrmv() {
    check_trmv(lapack_rs::blas::trmv::dtrmv, f_dtrmv, 1032);
}
#[test]
fn parity_ctrmv() {
    check_trmv(lapack_rs::blas::trmv::ctrmv, f_ctrmv, 1033);
}
#[test]
fn parity_ztrmv() {
    check_trmv(lapack_rs::blas::trmv::ztrmv, f_ztrmv, 1034);
}

// ---------------------------------------------------------------------------
// trmm
// ---------------------------------------------------------------------------

type RustTrmm<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Uplo,
    lapack_rs::options::Trans,
    lapack_rs::options::Diag,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranTrmm<T> = fn(char, char, char, char, i32, i32, T, &[T], i32, &mut [T], i32);

fn check_trmm<T: Elem>(rust: RustTrmm<T>, fortran: FortranTrmm<T>, seed: u64) {
    use lapack_rs::options::{Diag, Side, Trans, Uplo};
    for &side in &[Side::Left, Side::Right] {
        for &uplo in &[Uplo::Upper, Uplo::Lower] {
            for &transa in &[
                Trans::NoTranspose,
                Trans::Transpose,
                Trans::ConjugateTranspose,
            ] {
                for &diag in &[Diag::NonUnit, Diag::Unit] {
                    for &(m, n) in &[(3, 4), (2, 2), (1, 1), (4, 1), (1, 5)] {
                        // A is nrowa x nrowa, where nrowa is m (left) or n (right).
                        let nrowa = if side == Side::Left { m } else { n };
                        let lda = nrowa + 1;
                        let ldb = m + 2;
                        for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                            let mut rng = Rng::new(seed);
                            let a: Vec<T> = (0..(lda * nrowa).max(1) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            let b: Vec<T> = (0..(ldb * n).max(1) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();

                            let (cs, cu, ct, cd) = (
                                side.to_char(),
                                uplo.to_char(),
                                transa.to_char(),
                                diag.to_char(),
                            );
                            let case = format!(
                                "{cs}{cu}{ct}{cd} m={m} n={n} lda={lda} ldb={ldb} alpha={alpha:?}"
                            );

                            let mut b_rust = FortranArray::new(&b, &[ldb as usize, n as usize]);
                            rust(
                                side,
                                uplo,
                                transa,
                                diag,
                                m,
                                n,
                                alpha,
                                &FortranArray::new(&a, &[lda as usize, nrowa.max(1) as usize]),
                                lda,
                                &mut b_rust,
                                ldb,
                            )
                            .unwrap_or_else(|e| panic!("trmm rejected valid args for {case}: {e}"));

                            let mut b_fortran = b.clone();
                            fortran(cs, cu, ct, cd, m, n, alpha, &a, lda, &mut b_fortran, ldb);

                            assert_bit_exact(b_rust.get_data(), &b_fortran, "trmm b", &case);
                        }
                    }
                }
            }
        }
    }
}

macro_rules! fortran_trmm {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            side: char,
            uplo: char,
            transa: char,
            diag: char,
            m: i32,
            n: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            b: &mut [$t],
            ldb: i32,
        ) {
            let (s, u, t, d) = (side as i8, uplo as i8, transa as i8, diag as i8);
            unsafe {
                ffi::$sym(
                    &s,
                    &u,
                    &t,
                    &d,
                    &m,
                    &n,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    b.as_mut_ptr(),
                    &ldb,
                    1,
                    1,
                    1,
                    1,
                );
            }
        }
    };
}

fortran_trmm!(f_strmm, strmm_, f32);
fortran_trmm!(f_dtrmm, dtrmm_, f64);
fortran_trmm!(f_ctrmm, ctrmm_, Complex<f32>);
fortran_trmm!(f_ztrmm, ztrmm_, Complex<f64>);

#[test]
fn parity_strmm() {
    check_trmm(lapack_rs::blas::trmm::strmm, f_strmm, 1035);
}
#[test]
fn parity_dtrmm() {
    check_trmm(lapack_rs::blas::trmm::dtrmm, f_dtrmm, 1036);
}
#[test]
fn parity_ctrmm() {
    check_trmm(lapack_rs::blas::trmm::ctrmm, f_ctrmm, 1037);
}
#[test]
fn parity_ztrmm() {
    check_trmm(lapack_rs::blas::trmm::ztrmm, f_ztrmm, 1038);
}

// ---------------------------------------------------------------------------
// trsm
// ---------------------------------------------------------------------------

type RustTrsm<T> = RustTrmm<T>;
type FortranTrsm<T> = FortranTrmm<T>;

fn check_trsm<T: Elem>(rust: RustTrsm<T>, fortran: FortranTrsm<T>, seed: u64) {
    use lapack_rs::options::{Diag, Side, Trans, Uplo};
    for &side in &[Side::Left, Side::Right] {
        for &uplo in &[Uplo::Upper, Uplo::Lower] {
            for &transa in &[
                Trans::NoTranspose,
                Trans::Transpose,
                Trans::ConjugateTranspose,
            ] {
                for &diag in &[Diag::NonUnit, Diag::Unit] {
                    for &(m, n) in &[(3, 4), (2, 2), (1, 1), (4, 1), (1, 5)] {
                        let nrowa = if side == Side::Left { m } else { n };
                        let lda = nrowa + 1;
                        let ldb = m + 2;
                        for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                            let mut rng = Rng::new(seed);
                            // A's off-diagonal is arbitrary; the diagonal is
                            // kept well away from zero so the NonUnit solve does
                            // not blow up to Inf/NaN (which would still compare
                            // equal, but makes a failure impossible to read).
                            let mut a: Vec<T> = (0..(lda * nrowa).max(1) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            for i in 1..=nrowa {
                                let idx = ((i - 1) * lda + (i - 1)) as usize;
                                a[idx] = T::gen_nonzero(&mut rng);
                            }
                            let b: Vec<T> = (0..(ldb * n).max(1) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();

                            let (cs, cu, ct, cd) = (
                                side.to_char(),
                                uplo.to_char(),
                                transa.to_char(),
                                diag.to_char(),
                            );
                            let case = format!(
                                "{cs}{cu}{ct}{cd} m={m} n={n} lda={lda} ldb={ldb} alpha={alpha:?}"
                            );

                            let mut b_rust = FortranArray::new(&b, &[ldb as usize, n as usize]);
                            rust(
                                side,
                                uplo,
                                transa,
                                diag,
                                m,
                                n,
                                alpha,
                                &FortranArray::new(&a, &[lda as usize, nrowa.max(1) as usize]),
                                lda,
                                &mut b_rust,
                                ldb,
                            )
                            .unwrap_or_else(|e| panic!("trsm rejected valid args for {case}: {e}"));

                            let mut b_fortran = b.clone();
                            fortran(cs, cu, ct, cd, m, n, alpha, &a, lda, &mut b_fortran, ldb);

                            assert_bit_exact(b_rust.get_data(), &b_fortran, "trsm b", &case);
                        }
                    }
                }
            }
        }
    }
}

macro_rules! fortran_trsm {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            side: char,
            uplo: char,
            transa: char,
            diag: char,
            m: i32,
            n: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            b: &mut [$t],
            ldb: i32,
        ) {
            let (s, u, t, d) = (side as i8, uplo as i8, transa as i8, diag as i8);
            unsafe {
                ffi::$sym(
                    &s,
                    &u,
                    &t,
                    &d,
                    &m,
                    &n,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    b.as_mut_ptr(),
                    &ldb,
                    1,
                    1,
                    1,
                    1,
                );
            }
        }
    };
}

fortran_trsm!(f_strsm, strsm_, f32);
fortran_trsm!(f_dtrsm, dtrsm_, f64);
fortran_trsm!(f_ctrsm, ctrsm_, Complex<f32>);
fortran_trsm!(f_ztrsm, ztrsm_, Complex<f64>);

#[test]
fn parity_strsm() {
    check_trsm(lapack_rs::blas::trsm::strsm, f_strsm, 1039);
}
#[test]
fn parity_dtrsm() {
    check_trsm(lapack_rs::blas::trsm::dtrsm, f_dtrsm, 1040);
}
#[test]
fn parity_ctrsm() {
    check_trsm(lapack_rs::blas::trsm::ctrsm, f_ctrsm, 1041);
}
#[test]
fn parity_ztrsm() {
    check_trsm(lapack_rs::blas::trsm::ztrsm, f_ztrsm, 1042);
}

// ---------------------------------------------------------------------------
// trsv (triangular solve)
// ---------------------------------------------------------------------------

fn check_trsv<T: Elem>(rust: RustTrmv<T>, fortran: FortranTrmv<T>, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in &[
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                for &(n, lda) in &[(5, 5), (6, 8), (4, 4), (1, 1), (7, 9)] {
                    for &incx in &[1_i32, -1, 2, -3] {
                        let mut rng = Rng::new(seed);
                        // Every entry kept away from zero so the NonUnit divide
                        // stays finite; the solve is still exact arithmetic on
                        // both sides.
                        let a: Vec<T> = (0..(lda * n) as usize)
                            .map(|_| T::gen_nonzero(&mut rng))
                            .collect();
                        let lenx = (1 + (n - 1) * incx.abs()) as usize;
                        let x: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();

                        let (cu, ct, cd) = (uplo.to_char(), trans.to_char(), diag.to_char());
                        let case = format!("{cu}{ct}{cd} n={n} lda={lda} incx={incx}");

                        let mut x_rust = FortranArray::new(&x, &[lenx]);
                        rust(
                            uplo,
                            trans,
                            diag,
                            n,
                            &FortranArray::new(&a, &[lda as usize, n as usize]),
                            lda,
                            &mut x_rust,
                            incx,
                        )
                        .unwrap_or_else(|e| panic!("trsv rejected valid args for {case}: {e}"));

                        let mut x_fortran = x.clone();
                        fortran(cu, ct, cd, n, &a, lda, &mut x_fortran, incx);

                        assert_bit_exact(x_rust.get_data(), &x_fortran, "trsv x", &case);
                    }
                }
            }
        }
    }
}

fortran_trmv!(f_strsv, strsv_, f32);
fortran_trmv!(f_dtrsv, dtrsv_, f64);
fortran_trmv!(f_ctrsv, ctrsv_, Complex<f32>);
fortran_trmv!(f_ztrsv, ztrsv_, Complex<f64>);

#[test]
fn parity_strsv() {
    check_trsv(lapack_rs::blas::trsv::strsv, f_strsv, 1043);
}
#[test]
fn parity_dtrsv() {
    check_trsv(lapack_rs::blas::trsv::dtrsv, f_dtrsv, 1044);
}
#[test]
fn parity_ctrsv() {
    check_trsv(lapack_rs::blas::trsv::ctrsv, f_ctrsv, 1045);
}
#[test]
fn parity_ztrsv() {
    check_trsv(lapack_rs::blas::trsv::ztrsv, f_ztrsv, 1046);
}

// ---------------------------------------------------------------------------
// tbsv (triangular band solve)
// ---------------------------------------------------------------------------

fn check_tbsv<T: Elem>(rust: RustTbmv<T>, fortran: FortranTbmv<T>, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in &[
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                for &(n, k, lda) in &[(5, 2, 3), (6, 0, 1), (4, 3, 4), (1, 0, 1), (7, 2, 5)] {
                    for &incx in &[1_i32, -1, 2, -3] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * n) as usize)
                            .map(|_| T::gen_nonzero(&mut rng))
                            .collect();
                        let lenx = (1 + (n - 1) * incx.abs()) as usize;
                        let x: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();

                        let (cu, ct, cd) = (uplo.to_char(), trans.to_char(), diag.to_char());
                        let case = format!("{cu}{ct}{cd} n={n} k={k} lda={lda} incx={incx}");

                        let mut x_rust = FortranArray::new(&x, &[lenx]);
                        rust(
                            uplo,
                            trans,
                            diag,
                            n,
                            k,
                            &FortranArray::new(&a, &[lda as usize, n as usize]),
                            lda,
                            &mut x_rust,
                            incx,
                        )
                        .unwrap_or_else(|e| panic!("tbsv rejected valid args for {case}: {e}"));

                        let mut x_fortran = x.clone();
                        fortran(cu, ct, cd, n, k, &a, lda, &mut x_fortran, incx);

                        assert_bit_exact(x_rust.get_data(), &x_fortran, "tbsv x", &case);
                    }
                }
            }
        }
    }
}

fortran_tbmv!(f_stbsv, stbsv_, f32);
fortran_tbmv!(f_dtbsv, dtbsv_, f64);
fortran_tbmv!(f_ctbsv, ctbsv_, Complex<f32>);
fortran_tbmv!(f_ztbsv, ztbsv_, Complex<f64>);

#[test]
fn parity_stbsv() {
    check_tbsv(lapack_rs::blas::tbsv::stbsv, f_stbsv, 1047);
}
#[test]
fn parity_dtbsv() {
    check_tbsv(lapack_rs::blas::tbsv::dtbsv, f_dtbsv, 1048);
}
#[test]
fn parity_ctbsv() {
    check_tbsv(lapack_rs::blas::tbsv::ctbsv, f_ctbsv, 1049);
}
#[test]
fn parity_ztbsv() {
    check_tbsv(lapack_rs::blas::tbsv::ztbsv, f_ztbsv, 1050);
}

// ---------------------------------------------------------------------------
// tpsv (triangular packed solve)
// ---------------------------------------------------------------------------

type RustTpsv<T> = fn(
    lapack_rs::options::Uplo,
    lapack_rs::options::Trans,
    lapack_rs::options::Diag,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranTpsv<T> = fn(char, char, char, i32, &[T], &mut [T], i32);

fn check_tpsv<T: Elem>(rust: RustTpsv<T>, fortran: FortranTpsv<T>, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in &[
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                for &n in &[5, 6, 4, 1, 7] {
                    for &incx in &[1_i32, -1, 2, -3] {
                        let mut rng = Rng::new(seed);
                        let ap: Vec<T> = (0..(n * (n + 1) / 2) as usize)
                            .map(|_| T::gen_nonzero(&mut rng))
                            .collect();
                        let lenx = (1 + (n - 1) * incx.abs()) as usize;
                        let x: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();

                        let (cu, ct, cd) = (uplo.to_char(), trans.to_char(), diag.to_char());
                        let case = format!("{cu}{ct}{cd} n={n} incx={incx}");

                        let mut x_rust = FortranArray::new(&x, &[lenx]);
                        rust(
                            uplo,
                            trans,
                            diag,
                            n,
                            &FortranArray::new(&ap, &[ap.len()]),
                            &mut x_rust,
                            incx,
                        )
                        .unwrap_or_else(|e| panic!("tpsv rejected valid args for {case}: {e}"));

                        let mut x_fortran = x.clone();
                        fortran(cu, ct, cd, n, &ap, &mut x_fortran, incx);

                        assert_bit_exact(x_rust.get_data(), &x_fortran, "tpsv x", &case);
                    }
                }
            }
        }
    }
}

macro_rules! fortran_tpsv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(uplo: char, trans: char, diag: char, n: i32, ap: &[$t], x: &mut [$t], incx: i32) {
            let (u, t, d) = (uplo as i8, trans as i8, diag as i8);
            unsafe {
                ffi::$sym(&u, &t, &d, &n, ap.as_ptr(), x.as_mut_ptr(), &incx, 1, 1, 1);
            }
        }
    };
}

fortran_tpsv!(f_stpsv, stpsv_, f32);
fortran_tpsv!(f_dtpsv, dtpsv_, f64);
fortran_tpsv!(f_ctpsv, ctpsv_, Complex<f32>);
fortran_tpsv!(f_ztpsv, ztpsv_, Complex<f64>);

#[test]
fn parity_stpsv() {
    check_tpsv(lapack_rs::blas::tpsv::stpsv, f_stpsv, 1051);
}
#[test]
fn parity_dtpsv() {
    check_tpsv(lapack_rs::blas::tpsv::dtpsv, f_dtpsv, 1052);
}
#[test]
fn parity_ctpsv() {
    check_tpsv(lapack_rs::blas::tpsv::ctpsv, f_ctpsv, 1053);
}
#[test]
fn parity_ztpsv() {
    check_tpsv(lapack_rs::blas::tpsv::ztpsv, f_ztpsv, 1054);
}

// ---------------------------------------------------------------------------
// symv / hemv
// ---------------------------------------------------------------------------

type RustSymv<T> = fn(
    lapack_rs::options::Uplo,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranSymv<T> = fn(char, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32);

fn check_symv<T: Elem>(rust: RustSymv<T>, fortran: FortranSymv<T>, seed: u64) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &(n, lda) in &[(5, 5), (6, 8), (4, 4), (1, 1)] {
            for &incx in &[1_i32, -1, 2] {
                for &incy in &[1_i32, -1, 2] {
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.5)] {
                            let mut rng = Rng::new(seed);
                            let a: Vec<T> = (0..(lda * n) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            let lx = vec_len(n, incx);
                            let ly = vec_len(n, incy);
                            let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                            let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                            let case = format!(
                                "{} n={n} lda={lda} incx={incx} incy={incy} alpha={alpha:?} beta={beta:?}",
                                uplo.to_char()
                            );
                            let mut y_rust = FortranArray::new(&y, &[ly]);
                            rust(
                                uplo,
                                n,
                                alpha,
                                &FortranArray::new(&a, &[lda as usize, n as usize]),
                                lda,
                                &FortranArray::new(&x, &[lx]),
                                incx,
                                beta,
                                &mut y_rust,
                                incy,
                            )
                            .unwrap_or_else(|e| panic!("symv rejected valid args for {case}: {e}"));
                            let mut y_fortran = y.clone();
                            fortran(
                                uplo.to_char(),
                                n,
                                alpha,
                                &a,
                                lda,
                                &x,
                                incx,
                                beta,
                                &mut y_fortran,
                                incy,
                            );
                            assert_bit_exact(y_rust.get_data(), &y_fortran, "symv y", &case);
                        }
                    }
                }
            }
        }
    }
}

macro_rules! fortran_symv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            n: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            x: &[$t],
            incx: i32,
            beta: $t,
            y: &mut [$t],
            incy: i32,
        ) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(
                    &u,
                    &n,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    x.as_ptr(),
                    &incx,
                    &beta,
                    y.as_mut_ptr(),
                    &incy,
                    1,
                );
            }
        }
    };
}
fortran_symv!(f_ssymv, ssymv_, f32);
fortran_symv!(f_dsymv, dsymv_, f64);
fortran_symv!(f_csymv, csymv_, Complex<f32>);
fortran_symv!(f_zsymv, zsymv_, Complex<f64>);
fortran_symv!(f_chemv, chemv_, Complex<f32>);
fortran_symv!(f_zhemv, zhemv_, Complex<f64>);

#[test]
fn parity_ssymv() {
    check_symv(lapack_rs::blas::symv::ssymv, f_ssymv, 1101);
}
#[test]
fn parity_dsymv() {
    check_symv(lapack_rs::blas::symv::dsymv, f_dsymv, 1102);
}
#[test]
fn parity_csymv() {
    check_symv(lapack_rs::blas::symv::csymv, f_csymv, 1103);
}
#[test]
fn parity_zsymv() {
    check_symv(lapack_rs::blas::symv::zsymv, f_zsymv, 1104);
}
#[test]
fn parity_chemv() {
    check_symv(lapack_rs::blas::symv::chemv, f_chemv, 1105);
}
#[test]
fn parity_zhemv() {
    check_symv(lapack_rs::blas::symv::zhemv, f_zhemv, 1106);
}

// ---------------------------------------------------------------------------
// syr / her (rank-1)
// ---------------------------------------------------------------------------

type RustSyr<T, A> = fn(
    lapack_rs::options::Uplo,
    i32,
    A,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranSyr<T, A> = fn(char, i32, A, &[T], i32, &mut [T], i32);

fn check_syr<T: Elem, A: Elem>(rust: RustSyr<T, A>, fortran: FortranSyr<T, A>, seed: u64) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &(n, lda) in &[(5, 5), (6, 8), (4, 4), (1, 1)] {
            for &incx in &[1_i32, -1, 2] {
                for &alpha in &[A::from_f64(0.0), A::from_f64(1.0), A::from_f64(-0.75)] {
                    let mut rng = Rng::new(seed);
                    let a: Vec<T> = (0..(lda * n) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();
                    let lx = vec_len(n, incx);
                    let mut x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                    if lx > 1 {
                        x[lx / 2] = T::zero();
                    }
                    let case = format!(
                        "{} n={n} lda={lda} incx={incx} alpha={alpha:?}",
                        uplo.to_char()
                    );
                    let mut a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
                    rust(
                        uplo,
                        n,
                        alpha,
                        &FortranArray::new(&x, &[lx]),
                        incx,
                        &mut a_rust,
                        lda,
                    )
                    .unwrap_or_else(|e| panic!("syr rejected valid args for {case}: {e}"));
                    let mut a_fortran = a.clone();
                    fortran(uplo.to_char(), n, alpha, &x, incx, &mut a_fortran, lda);
                    assert_bit_exact(a_rust.get_data(), &a_fortran, "syr a", &case);
                }
            }
        }
    }
}

macro_rules! fortran_syr {
    ($name:ident, $sym:ident, $t:ty, $a:ty) => {
        fn $name(uplo: char, n: i32, alpha: $a, x: &[$t], incx: i32, a: &mut [$t], lda: i32) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(&u, &n, &alpha, x.as_ptr(), &incx, a.as_mut_ptr(), &lda, 1);
            }
        }
    };
}
fortran_syr!(f_ssyr, ssyr_, f32, f32);
fortran_syr!(f_dsyr, dsyr_, f64, f64);
fortran_syr!(f_csyr, csyr_, Complex<f32>, Complex<f32>);
fortran_syr!(f_zsyr, zsyr_, Complex<f64>, Complex<f64>);
fortran_syr!(f_cher, cher_, Complex<f32>, f32);
fortran_syr!(f_zher, zher_, Complex<f64>, f64);

#[test]
fn parity_ssyr() {
    check_syr(lapack_rs::blas::syr::ssyr, f_ssyr, 1111);
}
#[test]
fn parity_dsyr() {
    check_syr(lapack_rs::blas::syr::dsyr, f_dsyr, 1112);
}
#[test]
fn parity_csyr() {
    check_syr(lapack_rs::blas::syr::csyr, f_csyr, 1113);
}
#[test]
fn parity_zsyr() {
    check_syr(lapack_rs::blas::syr::zsyr, f_zsyr, 1114);
}
#[test]
fn parity_cher() {
    check_syr(lapack_rs::blas::syr::cher, f_cher, 1115);
}
#[test]
fn parity_zher() {
    check_syr(lapack_rs::blas::syr::zher, f_zher, 1116);
}

// ---------------------------------------------------------------------------
// syrk / herk (rank-k)
// ---------------------------------------------------------------------------

type RustSyrk<T, A> = fn(
    lapack_rs::options::Uplo,
    lapack_rs::options::Trans,
    i32,
    i32,
    A,
    &FortranArray<T>,
    i32,
    A,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranSyrk<T, A> = fn(char, char, i32, i32, A, &[T], i32, A, &mut [T], i32);

fn check_syrk<T: Elem, A: Elem>(
    rust: RustSyrk<T, A>,
    fortran: FortranSyrk<T, A>,
    transes: &[lapack_rs::options::Trans],
    seed: u64,
) {
    use lapack_rs::options::{Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in transes {
            for &(n, k) in &[(3, 4), (2, 2), (1, 1), (4, 0), (5, 2)] {
                let nota = trans == Trans::NoTranspose;
                let nrowa = if nota { n } else { k };
                let lda = nrowa + 1;
                let ldc = n + 2;
                for &alpha in &[A::from_f64(0.0), A::from_f64(1.0), A::from_f64(-0.5)] {
                    for &beta in &[A::from_f64(0.0), A::from_f64(1.0), A::from_f64(0.75)] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * if nota { k } else { n }).max(1) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let c: Vec<T> = (0..(ldc * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let case = format!(
                            "{}{} n={n} k={k} lda={lda} ldc={ldc} alpha={alpha:?} beta={beta:?}",
                            uplo.to_char(),
                            trans.to_char()
                        );
                        let mut c_rust = FortranArray::new(&c, &[ldc as usize, n as usize]);
                        rust(
                            uplo,
                            trans,
                            n,
                            k,
                            alpha,
                            &FortranArray::new(
                                &a,
                                &[lda as usize, if nota { k.max(1) } else { n } as usize],
                            ),
                            lda,
                            beta,
                            &mut c_rust,
                            ldc,
                        )
                        .unwrap_or_else(|e| panic!("syrk rejected valid args for {case}: {e}"));
                        let mut c_fortran = c.clone();
                        fortran(
                            uplo.to_char(),
                            trans.to_char(),
                            n,
                            k,
                            alpha,
                            &a,
                            lda,
                            beta,
                            &mut c_fortran,
                            ldc,
                        );
                        assert_bit_exact(c_rust.get_data(), &c_fortran, "syrk c", &case);
                    }
                }
            }
        }
    }
}

macro_rules! fortran_syrk {
    ($name:ident, $sym:ident, $t:ty, $a:ty) => {
        fn $name(
            uplo: char,
            trans: char,
            n: i32,
            k: i32,
            alpha: $a,
            a: &[$t],
            lda: i32,
            beta: $a,
            c: &mut [$t],
            ldc: i32,
        ) {
            let (u, tr) = (uplo as i8, trans as i8);
            unsafe {
                ffi::$sym(
                    &u,
                    &tr,
                    &n,
                    &k,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    &beta,
                    c.as_mut_ptr(),
                    &ldc,
                    1,
                    1,
                );
            }
        }
    };
}
fortran_syrk!(f_ssyrk, ssyrk_, f32, f32);
fortran_syrk!(f_dsyrk, dsyrk_, f64, f64);
fortran_syrk!(f_csyrk, csyrk_, Complex<f32>, Complex<f32>);
fortran_syrk!(f_zsyrk, zsyrk_, Complex<f64>, Complex<f64>);
fortran_syrk!(f_cherk, cherk_, Complex<f32>, f32);
fortran_syrk!(f_zherk, zherk_, Complex<f64>, f64);

use lapack_rs::options::Trans as Tr;
const SYRK_TRANS: &[Tr] = &[Tr::NoTranspose, Tr::Transpose];
const HERK_TRANS: &[Tr] = &[Tr::NoTranspose, Tr::ConjugateTranspose];

#[test]
fn parity_ssyrk() {
    check_syrk(lapack_rs::blas::syrk::ssyrk, f_ssyrk, SYRK_TRANS, 1121);
}
#[test]
fn parity_dsyrk() {
    check_syrk(lapack_rs::blas::syrk::dsyrk, f_dsyrk, SYRK_TRANS, 1122);
}
#[test]
fn parity_csyrk() {
    check_syrk(lapack_rs::blas::syrk::csyrk, f_csyrk, SYRK_TRANS, 1123);
}
#[test]
fn parity_zsyrk() {
    check_syrk(lapack_rs::blas::syrk::zsyrk, f_zsyrk, SYRK_TRANS, 1124);
}
#[test]
fn parity_cherk() {
    check_syrk(lapack_rs::blas::herk::cherk, f_cherk, HERK_TRANS, 1125);
}
#[test]
fn parity_zherk() {
    check_syrk(lapack_rs::blas::herk::zherk, f_zherk, HERK_TRANS, 1126);
}

// ---------------------------------------------------------------------------
// symm / hemm
// ---------------------------------------------------------------------------

type RustSymm<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Uplo,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranSymm<T> = fn(char, char, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32);

fn check_symm<T: Elem>(rust: RustSymm<T>, fortran: FortranSymm<T>, seed: u64) {
    use lapack_rs::options::{Side, Uplo};
    for &side in &[Side::Left, Side::Right] {
        for &uplo in &[Uplo::Upper, Uplo::Lower] {
            for &(m, n) in &[(3, 4), (2, 2), (1, 1), (4, 1), (1, 5)] {
                let nrowa = if side == Side::Left { m } else { n };
                let lda = nrowa + 1;
                let ldb = m + 2;
                let ldc = m + 1;
                for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.5)] {
                    for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.75)] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * nrowa) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let b: Vec<T> = (0..(ldb * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let c: Vec<T> = (0..(ldc * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let case = format!(
                            "{}{} m={m} n={n} lda={lda} ldb={ldb} ldc={ldc} alpha={alpha:?} beta={beta:?}",
                            side.to_char(),
                            uplo.to_char()
                        );
                        let mut c_rust = FortranArray::new(&c, &[ldc as usize, n as usize]);
                        rust(
                            side,
                            uplo,
                            m,
                            n,
                            alpha,
                            &FortranArray::new(&a, &[lda as usize, nrowa as usize]),
                            lda,
                            &FortranArray::new(&b, &[ldb as usize, n as usize]),
                            ldb,
                            beta,
                            &mut c_rust,
                            ldc,
                        )
                        .unwrap_or_else(|e| panic!("symm rejected valid args for {case}: {e}"));
                        let mut c_fortran = c.clone();
                        fortran(
                            side.to_char(),
                            uplo.to_char(),
                            m,
                            n,
                            alpha,
                            &a,
                            lda,
                            &b,
                            ldb,
                            beta,
                            &mut c_fortran,
                            ldc,
                        );
                        assert_bit_exact(c_rust.get_data(), &c_fortran, "symm c", &case);
                    }
                }
            }
        }
    }
}

macro_rules! fortran_symm {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            side: char,
            uplo: char,
            m: i32,
            n: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            b: &[$t],
            ldb: i32,
            beta: $t,
            c: &mut [$t],
            ldc: i32,
        ) {
            let (s, u) = (side as i8, uplo as i8);
            unsafe {
                ffi::$sym(
                    &s,
                    &u,
                    &m,
                    &n,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    b.as_ptr(),
                    &ldb,
                    &beta,
                    c.as_mut_ptr(),
                    &ldc,
                    1,
                    1,
                );
            }
        }
    };
}
fortran_symm!(f_ssymm, ssymm_, f32);
fortran_symm!(f_dsymm, dsymm_, f64);
fortran_symm!(f_csymm, csymm_, Complex<f32>);
fortran_symm!(f_zsymm, zsymm_, Complex<f64>);
fortran_symm!(f_chemm, chemm_, Complex<f32>);
fortran_symm!(f_zhemm, zhemm_, Complex<f64>);

// ---------------------------------------------------------------------------
// tpmv (triangular packed matvec) -- reuses the tpsv signature types
// ---------------------------------------------------------------------------

fn check_tpmv<T: Elem>(rust: RustTpsv<T>, fortran: FortranTpsv<T>, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in &[
            Trans::NoTranspose,
            Trans::Transpose,
            Trans::ConjugateTranspose,
        ] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                for &n in &[5, 6, 4, 1, 7] {
                    for &incx in &[1_i32, -1, 2, -3] {
                        let mut rng = Rng::new(seed);
                        let ap: Vec<T> = (0..(n * (n + 1) / 2) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let lenx = (1 + (n - 1) * incx.abs()) as usize;
                        let mut x: Vec<T> = (0..lenx).map(|_| T::sample(&mut rng)).collect();
                        for (i, v) in x.iter_mut().enumerate() {
                            if i % 3 == 1 {
                                *v = T::zero();
                            }
                        }
                        let (cu, ct, cd) = (uplo.to_char(), trans.to_char(), diag.to_char());
                        let case = format!("{cu}{ct}{cd} n={n} incx={incx}");
                        let mut x_rust = FortranArray::new(&x, &[lenx]);
                        rust(
                            uplo,
                            trans,
                            diag,
                            n,
                            &FortranArray::new(&ap, &[ap.len()]),
                            &mut x_rust,
                            incx,
                        )
                        .unwrap_or_else(|e| panic!("tpmv rejected valid args for {case}: {e}"));
                        let mut x_fortran = x.clone();
                        fortran(cu, ct, cd, n, &ap, &mut x_fortran, incx);
                        assert_bit_exact(x_rust.get_data(), &x_fortran, "tpmv x", &case);
                    }
                }
            }
        }
    }
}
fortran_tpsv!(f_stpmv, stpmv_, f32);
fortran_tpsv!(f_dtpmv, dtpmv_, f64);
fortran_tpsv!(f_ctpmv, ctpmv_, Complex<f32>);
fortran_tpsv!(f_ztpmv, ztpmv_, Complex<f64>);
#[test]
fn parity_stpmv() {
    check_tpmv(lapack_rs::blas::tpmv::stpmv, f_stpmv, 1201);
}
#[test]
fn parity_dtpmv() {
    check_tpmv(lapack_rs::blas::tpmv::dtpmv, f_dtpmv, 1202);
}
#[test]
fn parity_ctpmv() {
    check_tpmv(lapack_rs::blas::tpmv::ctpmv, f_ctpmv, 1203);
}
#[test]
fn parity_ztpmv() {
    check_tpmv(lapack_rs::blas::tpmv::ztpmv, f_ztpmv, 1204);
}

// ---------------------------------------------------------------------------
// gbmv (general band matvec)
// ---------------------------------------------------------------------------

type RustGbmv<T> = fn(
    lapack_rs::options::Trans,
    i32,
    i32,
    i32,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranGbmv<T> = fn(char, i32, i32, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32);

fn check_gbmv<T: Elem>(rust: RustGbmv<T>, fortran: FortranGbmv<T>, seed: u64) {
    use lapack_rs::options::Trans;
    for &trans in &[
        Trans::NoTranspose,
        Trans::Transpose,
        Trans::ConjugateTranspose,
    ] {
        for &(m, n, kl, ku) in &[
            (4, 3, 1, 2),
            (3, 5, 2, 1),
            (1, 1, 0, 0),
            (5, 5, 2, 2),
            (2, 4, 0, 3),
        ] {
            let lda = kl + ku + 1;
            for &incx in &[1_i32, -1, 2] {
                for &incy in &[1_i32, -1, 2] {
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.5)] {
                            let (lenx, leny) = if trans == Trans::NoTranspose {
                                (n, m)
                            } else {
                                (m, n)
                            };
                            let mut rng = Rng::new(seed);
                            let a: Vec<T> = (0..(lda * n) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            let lx = vec_len(lenx, incx);
                            let ly = vec_len(leny, incy);
                            let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                            let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                            let case = format!(
                                "{} m={m} n={n} kl={kl} ku={ku} incx={incx} incy={incy} alpha={alpha:?} beta={beta:?}",
                                trans.to_char()
                            );
                            let mut y_rust = FortranArray::new(&y, &[ly]);
                            rust(
                                trans,
                                m,
                                n,
                                kl,
                                ku,
                                alpha,
                                &FortranArray::new(&a, &[lda as usize, n as usize]),
                                lda,
                                &FortranArray::new(&x, &[lx]),
                                incx,
                                beta,
                                &mut y_rust,
                                incy,
                            )
                            .unwrap_or_else(|e| panic!("gbmv rejected valid args for {case}: {e}"));
                            let mut y_fortran = y.clone();
                            fortran(
                                trans.to_char(),
                                m,
                                n,
                                kl,
                                ku,
                                alpha,
                                &a,
                                lda,
                                &x,
                                incx,
                                beta,
                                &mut y_fortran,
                                incy,
                            );
                            assert_bit_exact(y_rust.get_data(), &y_fortran, "gbmv y", &case);
                        }
                    }
                }
            }
        }
    }
}
macro_rules! fortran_gbmv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            trans: char,
            m: i32,
            n: i32,
            kl: i32,
            ku: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            x: &[$t],
            incx: i32,
            beta: $t,
            y: &mut [$t],
            incy: i32,
        ) {
            let t = trans as i8;
            unsafe {
                ffi::$sym(
                    &t,
                    &m,
                    &n,
                    &kl,
                    &ku,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    x.as_ptr(),
                    &incx,
                    &beta,
                    y.as_mut_ptr(),
                    &incy,
                    1,
                );
            }
        }
    };
}
fortran_gbmv!(f_sgbmv, sgbmv_, f32);
fortran_gbmv!(f_dgbmv, dgbmv_, f64);
fortran_gbmv!(f_cgbmv, cgbmv_, Complex<f32>);
fortran_gbmv!(f_zgbmv, zgbmv_, Complex<f64>);
#[test]
fn parity_sgbmv() {
    check_gbmv(lapack_rs::blas::gbmv::sgbmv, f_sgbmv, 1211);
}
#[test]
fn parity_dgbmv() {
    check_gbmv(lapack_rs::blas::gbmv::dgbmv, f_dgbmv, 1212);
}
#[test]
fn parity_cgbmv() {
    check_gbmv(lapack_rs::blas::gbmv::cgbmv, f_cgbmv, 1213);
}
#[test]
fn parity_zgbmv() {
    check_gbmv(lapack_rs::blas::gbmv::zgbmv, f_zgbmv, 1214);
}

// ---------------------------------------------------------------------------
// spmv / hpmv (packed sym/herm matvec)
// ---------------------------------------------------------------------------

fn check_spmv<T: Elem>(
    rust: fn(
        lapack_rs::options::Uplo,
        i32,
        T,
        &FortranArray<T>,
        &FortranArray<T>,
        i32,
        T,
        &mut FortranArray<T>,
        i32,
    ) -> lapack_rs::error::Result<()>,
    fortran: fn(char, i32, T, &[T], &[T], i32, T, &mut [T], i32),
    seed: u64,
) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &n in &[5, 6, 4, 1] {
            for &incx in &[1_i32, -1, 2] {
                for &incy in &[1_i32, -1, 2] {
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.5)] {
                            let mut rng = Rng::new(seed);
                            let ap: Vec<T> = (0..(n * (n + 1) / 2) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            let lx = vec_len(n, incx);
                            let ly = vec_len(n, incy);
                            let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                            let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                            let case = format!(
                                "{} n={n} incx={incx} incy={incy} alpha={alpha:?} beta={beta:?}",
                                uplo.to_char()
                            );
                            let mut y_rust = FortranArray::new(&y, &[ly]);
                            rust(
                                uplo,
                                n,
                                alpha,
                                &FortranArray::new(&ap, &[ap.len()]),
                                &FortranArray::new(&x, &[lx]),
                                incx,
                                beta,
                                &mut y_rust,
                                incy,
                            )
                            .unwrap_or_else(|e| panic!("spmv rejected valid args for {case}: {e}"));
                            let mut y_fortran = y.clone();
                            fortran(
                                uplo.to_char(),
                                n,
                                alpha,
                                &ap,
                                &x,
                                incx,
                                beta,
                                &mut y_fortran,
                                incy,
                            );
                            assert_bit_exact(y_rust.get_data(), &y_fortran, "spmv y", &case);
                        }
                    }
                }
            }
        }
    }
}
macro_rules! fortran_spmv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            n: i32,
            alpha: $t,
            ap: &[$t],
            x: &[$t],
            incx: i32,
            beta: $t,
            y: &mut [$t],
            incy: i32,
        ) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(
                    &u,
                    &n,
                    &alpha,
                    ap.as_ptr(),
                    x.as_ptr(),
                    &incx,
                    &beta,
                    y.as_mut_ptr(),
                    &incy,
                    1,
                );
            }
        }
    };
}
fortran_spmv!(f_sspmv, sspmv_, f32);
fortran_spmv!(f_dspmv, dspmv_, f64);
fortran_spmv!(f_cspmv, cspmv_, Complex<f32>);
fortran_spmv!(f_zspmv, zspmv_, Complex<f64>);
fortran_spmv!(f_chpmv, chpmv_, Complex<f32>);
fortran_spmv!(f_zhpmv, zhpmv_, Complex<f64>);
#[test]
fn parity_sspmv() {
    check_spmv(lapack_rs::blas::spmv::sspmv, f_sspmv, 1221);
}
#[test]
fn parity_dspmv() {
    check_spmv(lapack_rs::blas::spmv::dspmv, f_dspmv, 1222);
}
#[test]
fn parity_cspmv() {
    check_spmv(lapack_rs::blas::spmv::cspmv, f_cspmv, 1223);
}
#[test]
fn parity_zspmv() {
    check_spmv(lapack_rs::blas::spmv::zspmv, f_zspmv, 1224);
}
#[test]
fn parity_chpmv() {
    check_spmv(lapack_rs::blas::spmv::chpmv, f_chpmv, 1225);
}
#[test]
fn parity_zhpmv() {
    check_spmv(lapack_rs::blas::spmv::zhpmv, f_zhpmv, 1226);
}

// ---------------------------------------------------------------------------
// sbmv / hbmv (band sym/herm matvec)
// ---------------------------------------------------------------------------

fn check_sbmv<T: Elem>(
    rust: fn(
        lapack_rs::options::Uplo,
        i32,
        i32,
        T,
        &FortranArray<T>,
        i32,
        &FortranArray<T>,
        i32,
        T,
        &mut FortranArray<T>,
        i32,
    ) -> lapack_rs::error::Result<()>,
    fortran: fn(char, i32, i32, T, &[T], i32, &[T], i32, T, &mut [T], i32),
    seed: u64,
) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &(n, k) in &[(5, 2), (6, 0), (4, 3), (1, 0), (7, 2)] {
            let lda = k + 1;
            for &incx in &[1_i32, -1, 2] {
                for &incy in &[1_i32, -1, 2] {
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        for &beta in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(0.5)] {
                            let mut rng = Rng::new(seed);
                            let a: Vec<T> = (0..(lda * n) as usize)
                                .map(|_| T::sample(&mut rng))
                                .collect();
                            let lx = vec_len(n, incx);
                            let ly = vec_len(n, incy);
                            let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                            let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                            let case = format!(
                                "{} n={n} k={k} incx={incx} incy={incy} alpha={alpha:?} beta={beta:?}",
                                uplo.to_char()
                            );
                            let mut y_rust = FortranArray::new(&y, &[ly]);
                            rust(
                                uplo,
                                n,
                                k,
                                alpha,
                                &FortranArray::new(&a, &[lda as usize, n as usize]),
                                lda,
                                &FortranArray::new(&x, &[lx]),
                                incx,
                                beta,
                                &mut y_rust,
                                incy,
                            )
                            .unwrap_or_else(|e| panic!("sbmv rejected valid args for {case}: {e}"));
                            let mut y_fortran = y.clone();
                            fortran(
                                uplo.to_char(),
                                n,
                                k,
                                alpha,
                                &a,
                                lda,
                                &x,
                                incx,
                                beta,
                                &mut y_fortran,
                                incy,
                            );
                            assert_bit_exact(y_rust.get_data(), &y_fortran, "sbmv y", &case);
                        }
                    }
                }
            }
        }
    }
}
macro_rules! fortran_sbmv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            n: i32,
            k: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            x: &[$t],
            incx: i32,
            beta: $t,
            y: &mut [$t],
            incy: i32,
        ) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(
                    &u,
                    &n,
                    &k,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    x.as_ptr(),
                    &incx,
                    &beta,
                    y.as_mut_ptr(),
                    &incy,
                    1,
                );
            }
        }
    };
}
fortran_sbmv!(f_ssbmv, ssbmv_, f32);
fortran_sbmv!(f_dsbmv, dsbmv_, f64);
fortran_sbmv!(f_chbmv, chbmv_, Complex<f32>);
fortran_sbmv!(f_zhbmv, zhbmv_, Complex<f64>);
#[test]
fn parity_ssbmv() {
    check_sbmv(lapack_rs::blas::sbmv::ssbmv, f_ssbmv, 1231);
}
#[test]
fn parity_dsbmv() {
    check_sbmv(lapack_rs::blas::sbmv::dsbmv, f_dsbmv, 1232);
}
#[test]
fn parity_chbmv() {
    check_sbmv(lapack_rs::blas::sbmv::chbmv, f_chbmv, 1233);
}
#[test]
fn parity_zhbmv() {
    check_sbmv(lapack_rs::blas::sbmv::zhbmv, f_zhbmv, 1234);
}

// ---------------------------------------------------------------------------
// syr2 / her2 (rank-2)
// ---------------------------------------------------------------------------

type RustSyr2<T> = fn(
    lapack_rs::options::Uplo,
    i32,
    T,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranSyr2<T> = fn(char, i32, T, &[T], i32, &[T], i32, &mut [T], i32);

fn check_syr2<T: Elem>(rust: RustSyr2<T>, fortran: FortranSyr2<T>, seed: u64) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &(n, lda) in &[(5, 5), (6, 8), (4, 4), (1, 1)] {
            for &incx in &[1_i32, -1, 2] {
                for &incy in &[1_i32, -1, 2] {
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
                        let mut x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                        let mut y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                        if lx > 1 {
                            x[lx / 2] = T::zero();
                        }
                        if ly > 1 {
                            y[ly / 3] = T::zero();
                        }
                        let case = format!(
                            "{} n={n} lda={lda} incx={incx} incy={incy} alpha={alpha:?}",
                            uplo.to_char()
                        );
                        let mut a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
                        rust(
                            uplo,
                            n,
                            alpha,
                            &FortranArray::new(&x, &[lx]),
                            incx,
                            &FortranArray::new(&y, &[ly]),
                            incy,
                            &mut a_rust,
                            lda,
                        )
                        .unwrap_or_else(|e| panic!("syr2 rejected valid args for {case}: {e}"));
                        let mut a_fortran = a.clone();
                        fortran(
                            uplo.to_char(),
                            n,
                            alpha,
                            &x,
                            incx,
                            &y,
                            incy,
                            &mut a_fortran,
                            lda,
                        );
                        assert_bit_exact(a_rust.get_data(), &a_fortran, "syr2 a", &case);
                    }
                }
            }
        }
    }
}
macro_rules! fortran_syr2 {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            n: i32,
            alpha: $t,
            x: &[$t],
            incx: i32,
            y: &[$t],
            incy: i32,
            a: &mut [$t],
            lda: i32,
        ) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(
                    &u,
                    &n,
                    &alpha,
                    x.as_ptr(),
                    &incx,
                    y.as_ptr(),
                    &incy,
                    a.as_mut_ptr(),
                    &lda,
                    1,
                );
            }
        }
    };
}
fortran_syr2!(f_ssyr2, ssyr2_, f32);
fortran_syr2!(f_dsyr2, dsyr2_, f64);
fortran_syr2!(f_cher2, cher2_, Complex<f32>);
fortran_syr2!(f_zher2, zher2_, Complex<f64>);
#[test]
fn parity_ssyr2() {
    check_syr2(lapack_rs::blas::syr2::ssyr2, f_ssyr2, 1301);
}
#[test]
fn parity_dsyr2() {
    check_syr2(lapack_rs::blas::syr2::dsyr2, f_dsyr2, 1302);
}
#[test]
fn parity_cher2() {
    check_syr2(lapack_rs::blas::syr2::cher2, f_cher2, 1303);
}
#[test]
fn parity_zher2() {
    check_syr2(lapack_rs::blas::syr2::zher2, f_zher2, 1304);
}

// ---------------------------------------------------------------------------
// spr / hpr (packed rank-1)
// ---------------------------------------------------------------------------

fn check_spr<T: Elem, A: Elem>(
    rust: fn(
        lapack_rs::options::Uplo,
        i32,
        A,
        &FortranArray<T>,
        i32,
        &mut FortranArray<T>,
    ) -> lapack_rs::error::Result<()>,
    fortran: fn(char, i32, A, &[T], i32, &mut [T]),
    seed: u64,
) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &n in &[5, 6, 4, 1] {
            for &incx in &[1_i32, -1, 2] {
                for &alpha in &[A::from_f64(0.0), A::from_f64(1.0), A::from_f64(-0.75)] {
                    let mut rng = Rng::new(seed);
                    let ap: Vec<T> = (0..(n * (n + 1) / 2) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();
                    let lx = vec_len(n, incx);
                    let mut x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                    if lx > 1 {
                        x[lx / 2] = T::zero();
                    }
                    let case = format!("{} n={n} incx={incx} alpha={alpha:?}", uplo.to_char());
                    let mut ap_rust = FortranArray::new(&ap, &[ap.len()]);
                    rust(
                        uplo,
                        n,
                        alpha,
                        &FortranArray::new(&x, &[lx]),
                        incx,
                        &mut ap_rust,
                    )
                    .unwrap_or_else(|e| panic!("spr rejected valid args for {case}: {e}"));
                    let mut ap_fortran = ap.clone();
                    fortran(uplo.to_char(), n, alpha, &x, incx, &mut ap_fortran);
                    assert_bit_exact(ap_rust.get_data(), &ap_fortran, "spr ap", &case);
                }
            }
        }
    }
}
macro_rules! fortran_spr {
    ($name:ident, $sym:ident, $t:ty, $a:ty) => {
        fn $name(uplo: char, n: i32, alpha: $a, x: &[$t], incx: i32, ap: &mut [$t]) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(&u, &n, &alpha, x.as_ptr(), &incx, ap.as_mut_ptr(), 1);
            }
        }
    };
}
fortran_spr!(f_sspr, sspr_, f32, f32);
fortran_spr!(f_dspr, dspr_, f64, f64);
fortran_spr!(f_cspr, cspr_, Complex<f32>, Complex<f32>);
fortran_spr!(f_zspr, zspr_, Complex<f64>, Complex<f64>);
fortran_spr!(f_chpr, chpr_, Complex<f32>, f32);
fortran_spr!(f_zhpr, zhpr_, Complex<f64>, f64);
#[test]
fn parity_sspr() {
    check_spr(lapack_rs::blas::spr::sspr, f_sspr, 1311);
}
#[test]
fn parity_dspr() {
    check_spr(lapack_rs::blas::spr::dspr, f_dspr, 1312);
}
#[test]
fn parity_cspr() {
    check_spr(lapack_rs::blas::spr::cspr, f_cspr, 1313);
}
#[test]
fn parity_zspr() {
    check_spr(lapack_rs::blas::spr::zspr, f_zspr, 1314);
}
#[test]
fn parity_chpr() {
    check_spr(lapack_rs::blas::spr::chpr, f_chpr, 1315);
}
#[test]
fn parity_zhpr() {
    check_spr(lapack_rs::blas::spr::zhpr, f_zhpr, 1316);
}

// ---------------------------------------------------------------------------
// spr2 / hpr2 (packed rank-2)
// ---------------------------------------------------------------------------

fn check_spr2<T: Elem>(
    rust: fn(
        lapack_rs::options::Uplo,
        i32,
        T,
        &FortranArray<T>,
        i32,
        &FortranArray<T>,
        i32,
        &mut FortranArray<T>,
    ) -> lapack_rs::error::Result<()>,
    fortran: fn(char, i32, T, &[T], i32, &[T], i32, &mut [T]),
    seed: u64,
) {
    use lapack_rs::options::Uplo;
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &n in &[5, 6, 4, 1] {
            for &incx in &[1_i32, -1, 2] {
                for &incy in &[1_i32, -1, 2] {
                    for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.75)] {
                        let mut rng = Rng::new(seed);
                        let ap: Vec<T> = (0..(n * (n + 1) / 2) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
                        let mut x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                        let mut y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                        if lx > 1 {
                            x[lx / 2] = T::zero();
                        }
                        if ly > 1 {
                            y[ly / 3] = T::zero();
                        }
                        let case = format!(
                            "{} n={n} incx={incx} incy={incy} alpha={alpha:?}",
                            uplo.to_char()
                        );
                        let mut ap_rust = FortranArray::new(&ap, &[ap.len()]);
                        rust(
                            uplo,
                            n,
                            alpha,
                            &FortranArray::new(&x, &[lx]),
                            incx,
                            &FortranArray::new(&y, &[ly]),
                            incy,
                            &mut ap_rust,
                        )
                        .unwrap_or_else(|e| panic!("spr2 rejected valid args for {case}: {e}"));
                        let mut ap_fortran = ap.clone();
                        fortran(
                            uplo.to_char(),
                            n,
                            alpha,
                            &x,
                            incx,
                            &y,
                            incy,
                            &mut ap_fortran,
                        );
                        assert_bit_exact(ap_rust.get_data(), &ap_fortran, "spr2 ap", &case);
                    }
                }
            }
        }
    }
}
macro_rules! fortran_spr2 {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(
            uplo: char,
            n: i32,
            alpha: $t,
            x: &[$t],
            incx: i32,
            y: &[$t],
            incy: i32,
            ap: &mut [$t],
        ) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(
                    &u,
                    &n,
                    &alpha,
                    x.as_ptr(),
                    &incx,
                    y.as_ptr(),
                    &incy,
                    ap.as_mut_ptr(),
                    1,
                );
            }
        }
    };
}
fortran_spr2!(f_sspr2, sspr2_, f32);
fortran_spr2!(f_dspr2, dspr2_, f64);
fortran_spr2!(f_chpr2, chpr2_, Complex<f32>);
fortran_spr2!(f_zhpr2, zhpr2_, Complex<f64>);
#[test]
fn parity_sspr2() {
    check_spr2(lapack_rs::blas::spr2::sspr2, f_sspr2, 1321);
}
#[test]
fn parity_dspr2() {
    check_spr2(lapack_rs::blas::spr2::dspr2, f_dspr2, 1322);
}
#[test]
fn parity_chpr2() {
    check_spr2(lapack_rs::blas::spr2::chpr2, f_chpr2, 1323);
}
#[test]
fn parity_zhpr2() {
    check_spr2(lapack_rs::blas::spr2::zhpr2, f_zhpr2, 1324);
}

// ---------------------------------------------------------------------------
// syr2k / her2k (rank-2k)
// ---------------------------------------------------------------------------

fn check_syr2k<T: Elem, B: Elem>(
    rust: fn(
        lapack_rs::options::Uplo,
        lapack_rs::options::Trans,
        i32,
        i32,
        T,
        &FortranArray<T>,
        i32,
        &FortranArray<T>,
        i32,
        B,
        &mut FortranArray<T>,
        i32,
    ) -> lapack_rs::error::Result<()>,
    fortran: fn(char, char, i32, i32, T, &[T], i32, &[T], i32, B, &mut [T], i32),
    transes: &[lapack_rs::options::Trans],
    seed: u64,
) {
    use lapack_rs::options::{Trans, Uplo};
    for &uplo in &[Uplo::Upper, Uplo::Lower] {
        for &trans in transes {
            for &(n, k) in &[(3, 4), (2, 2), (1, 1), (4, 0), (5, 2)] {
                let nota = trans == Trans::NoTranspose;
                let nrowa = if nota { n } else { k };
                let (lda, ldb, ldc) = (nrowa + 1, nrowa + 1, n + 2);
                let ncols = if nota { k } else { n };
                for &alpha in &[T::from_f64(0.0), T::from_f64(1.0), T::from_f64(-0.5)] {
                    for &beta in &[B::from_f64(0.0), B::from_f64(1.0), B::from_f64(0.75)] {
                        let mut rng = Rng::new(seed);
                        let a: Vec<T> = (0..(lda * ncols).max(1) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let bmat: Vec<T> = (0..(ldb * ncols).max(1) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let c: Vec<T> = (0..(ldc * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let case = format!(
                            "{}{} n={n} k={k} alpha={alpha:?} beta={beta:?}",
                            uplo.to_char(),
                            trans.to_char()
                        );
                        let mut c_rust = FortranArray::new(&c, &[ldc as usize, n as usize]);
                        rust(
                            uplo,
                            trans,
                            n,
                            k,
                            alpha,
                            &FortranArray::new(&a, &[lda as usize, ncols.max(1) as usize]),
                            lda,
                            &FortranArray::new(&bmat, &[ldb as usize, ncols.max(1) as usize]),
                            ldb,
                            beta,
                            &mut c_rust,
                            ldc,
                        )
                        .unwrap_or_else(|e| panic!("syr2k rejected valid args for {case}: {e}"));
                        let mut c_fortran = c.clone();
                        fortran(
                            uplo.to_char(),
                            trans.to_char(),
                            n,
                            k,
                            alpha,
                            &a,
                            lda,
                            &bmat,
                            ldb,
                            beta,
                            &mut c_fortran,
                            ldc,
                        );
                        assert_bit_exact(c_rust.get_data(), &c_fortran, "syr2k c", &case);
                    }
                }
            }
        }
    }
}
macro_rules! fortran_syr2k {
    ($name:ident, $sym:ident, $t:ty, $b:ty) => {
        fn $name(
            uplo: char,
            trans: char,
            n: i32,
            k: i32,
            alpha: $t,
            a: &[$t],
            lda: i32,
            b: &[$t],
            ldb: i32,
            beta: $b,
            c: &mut [$t],
            ldc: i32,
        ) {
            let (u, tr) = (uplo as i8, trans as i8);
            unsafe {
                ffi::$sym(
                    &u,
                    &tr,
                    &n,
                    &k,
                    &alpha,
                    a.as_ptr(),
                    &lda,
                    b.as_ptr(),
                    &ldb,
                    &beta,
                    c.as_mut_ptr(),
                    &ldc,
                    1,
                    1,
                );
            }
        }
    };
}
fortran_syr2k!(f_ssyr2k, ssyr2k_, f32, f32);
fortran_syr2k!(f_dsyr2k, dsyr2k_, f64, f64);
fortran_syr2k!(f_csyr2k, csyr2k_, Complex<f32>, Complex<f32>);
fortran_syr2k!(f_zsyr2k, zsyr2k_, Complex<f64>, Complex<f64>);
fortran_syr2k!(f_cher2k, cher2k_, Complex<f32>, f32);
fortran_syr2k!(f_zher2k, zher2k_, Complex<f64>, f64);
#[test]
fn parity_ssyr2k() {
    check_syr2k(lapack_rs::blas::syr2k::ssyr2k, f_ssyr2k, SYRK_TRANS, 1331);
}
#[test]
fn parity_dsyr2k() {
    check_syr2k(lapack_rs::blas::syr2k::dsyr2k, f_dsyr2k, SYRK_TRANS, 1332);
}
#[test]
fn parity_csyr2k() {
    check_syr2k(lapack_rs::blas::syr2k::csyr2k, f_csyr2k, SYRK_TRANS, 1333);
}
#[test]
fn parity_zsyr2k() {
    check_syr2k(lapack_rs::blas::syr2k::zsyr2k, f_zsyr2k, SYRK_TRANS, 1334);
}
#[test]
fn parity_cher2k() {
    check_syr2k(lapack_rs::blas::syr2k::cher2k, f_cher2k, HERK_TRANS, 1335);
}
#[test]
fn parity_zher2k() {
    check_syr2k(lapack_rs::blas::syr2k::zher2k, f_zher2k, HERK_TRANS, 1336);
}

#[test]
fn parity_ssymm() {
    check_symm(lapack_rs::blas::symm::ssymm, f_ssymm, 1131);
}
#[test]
fn parity_dsymm() {
    check_symm(lapack_rs::blas::symm::dsymm, f_dsymm, 1132);
}
#[test]
fn parity_csymm() {
    check_symm(lapack_rs::blas::symm::csymm, f_csymm, 1133);
}
#[test]
fn parity_zsymm() {
    check_symm(lapack_rs::blas::symm::zsymm, f_zsymm, 1134);
}
#[test]
fn parity_chemm() {
    check_symm(lapack_rs::blas::symm::chemm, f_chemm, 1135);
}
#[test]
fn parity_zhemm() {
    check_symm(lapack_rs::blas::symm::zhemm, f_zhemm, 1136);
}

// ---------------------------------------------------------------------------
// Level-1 BLAS: scal, copy, axpy, swap
// ---------------------------------------------------------------------------

/// Vector length needed to address `n` elements at stride `inc`.
fn vec_len(n: i32, inc: i32) -> usize {
    (1 + (n - 1).max(0) * inc.abs()).max(1) as usize
}

type RustScal<T, S> = fn(i32, S, &mut FortranArray<T>, i32);
type FortranScal<T, S> = fn(i32, S, &mut [T], i32);

fn check_scal<T: Elem, S: Elem>(rust: RustScal<T, S>, fortran: FortranScal<T, S>, seed: u64) {
    // scal rejects incx <= 0 by returning, so only positive strides are legal.
    // The 1 and 0 scalars are included deliberately: the reference short
    // circuits on a scalar of exactly one, and zero is the other edge.
    // incx = 0 and incx < 0 are included because scal treats them as a quick
    // return rather than as a traversal direction -- unlike copy/axpy/swap.
    let cases: &[(i32, i32)] = &[
        (6, 1),
        (6, 2),
        (5, 3),
        (1, 1),
        (0, 1),
        (4, 1),
        (5, 0),
        (5, -1),
        (5, -2),
    ];
    for &(n, incx) in cases {
        for special in [None, Some(S::one()), Some(S::zero())] {
            let mut rng = Rng::new(seed);
            let len = vec_len(n, incx);
            let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
            let sa = special.unwrap_or_else(|| S::sample(&mut rng));

            let case = format!("n={n} incx={incx} sa={sa:?}");

            let mut x_rust = FortranArray::new(&x, &[len]);
            rust(n, sa, &mut x_rust, incx);

            let mut x_fortran = x.clone();
            fortran(n, sa, &mut x_fortran, incx);

            assert_bit_exact(x_rust.get_data(), &x_fortran, "scal x", &case);
        }
    }
}

macro_rules! f_scal {
    ($name:ident, $sym:ident, $t:ty, $s:ty) => {
        fn $name(n: i32, sa: $s, x: &mut [$t], incx: i32) {
            unsafe { ffi::$sym(&n, &sa, x.as_mut_ptr(), &incx) }
        }
    };
}
f_scal!(f_sscal, sscal_, f32, f32);
f_scal!(f_dscal, dscal_, f64, f64);
f_scal!(f_cscal, cscal_, Complex<f32>, Complex<f32>);
f_scal!(f_zscal, zscal_, Complex<f64>, Complex<f64>);
f_scal!(f_csscal, csscal_, Complex<f32>, f32);
f_scal!(f_zdscal, zdscal_, Complex<f64>, f64);

#[test]
fn parity_sscal() {
    check_scal(lapack_rs::blas::scal::sscal, f_sscal, 2001);
}
#[test]
fn parity_dscal() {
    check_scal(lapack_rs::blas::scal::dscal, f_dscal, 2002);
}
#[test]
fn parity_cscal() {
    check_scal(lapack_rs::blas::scal::cscal, f_cscal, 2003);
}
#[test]
fn parity_zscal() {
    check_scal(lapack_rs::blas::scal::zscal, f_zscal, 2004);
}
#[test]
fn parity_csscal() {
    check_scal(lapack_rs::blas::scal::csscal, f_csscal, 2005);
}
#[test]
fn parity_zdscal() {
    check_scal(lapack_rs::blas::scal::zdscal, f_zdscal, 2006);
}

/// Stride combinations shared by copy, axpy and swap: unit, non-unit,
/// negative, and mixed signs -- the negative cases are what exercise the
/// backwards-traversal start index.
const XY_CASES: &[(i32, i32, i32)] = &[
    (5, 1, 1),
    (5, 2, 1),
    (5, 1, 3),
    (4, -1, -1),
    (4, -2, 3),
    (3, 2, -2),
    (1, 1, 1),
    (0, 1, 1),
    (6, -1, 2),
];

type RustCopy<T> = fn(i32, &FortranArray<T>, i32, &mut FortranArray<T>, i32);
type FortranCopy<T> = fn(i32, &[T], i32, &mut [T], i32);

fn check_copy<T: Elem>(rust: RustCopy<T>, fortran: FortranCopy<T>, seed: u64) {
    for &(n, incx, incy) in XY_CASES {
        let mut rng = Rng::new(seed);
        let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
        let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
        let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx} incy={incy}");

        let mut y_rust = FortranArray::new(&y, &[ly]);
        rust(n, &FortranArray::new(&x, &[lx]), incx, &mut y_rust, incy);

        let mut y_fortran = y.clone();
        fortran(n, &x, incx, &mut y_fortran, incy);

        assert_bit_exact(y_rust.get_data(), &y_fortran, "copy y", &case);
    }
}

macro_rules! f_copy {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(n: i32, x: &[$t], incx: i32, y: &mut [$t], incy: i32) {
            unsafe { ffi::$sym(&n, x.as_ptr(), &incx, y.as_mut_ptr(), &incy) }
        }
    };
}
f_copy!(f_scopy, scopy_, f32);
f_copy!(f_dcopy, dcopy_, f64);
f_copy!(f_ccopy, ccopy_, Complex<f32>);
f_copy!(f_zcopy, zcopy_, Complex<f64>);

#[test]
fn parity_scopy() {
    check_copy(lapack_rs::blas::copy::scopy, f_scopy, 2101);
}
#[test]
fn parity_dcopy() {
    check_copy(lapack_rs::blas::copy::dcopy, f_dcopy, 2102);
}
#[test]
fn parity_ccopy() {
    check_copy(lapack_rs::blas::copy::ccopy, f_ccopy, 2103);
}
#[test]
fn parity_zcopy() {
    check_copy(lapack_rs::blas::copy::zcopy, f_zcopy, 2104);
}

type RustAxpy<T> = fn(i32, T, &FortranArray<T>, i32, &mut FortranArray<T>, i32);
type FortranAxpy<T> = fn(i32, T, &[T], i32, &mut [T], i32);

fn check_axpy<T: Elem>(rust: RustAxpy<T>, fortran: FortranAxpy<T>, seed: u64) {
    for &(n, incx, incy) in XY_CASES {
        // A zero scalar makes the reference return early; include it so the
        // guard is compared rather than assumed.
        for special in [None, Some(T::zero()), Some(T::one())] {
            let mut rng = Rng::new(seed);
            let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
            let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
            let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
            let sa = special.unwrap_or_else(|| T::sample(&mut rng));
            let case = format!("n={n} incx={incx} incy={incy} sa={sa:?}");

            let mut y_rust = FortranArray::new(&y, &[ly]);
            rust(
                n,
                sa,
                &FortranArray::new(&x, &[lx]),
                incx,
                &mut y_rust,
                incy,
            );

            let mut y_fortran = y.clone();
            fortran(n, sa, &x, incx, &mut y_fortran, incy);

            assert_bit_exact(y_rust.get_data(), &y_fortran, "axpy y", &case);
        }
    }
}

macro_rules! f_axpy {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(n: i32, sa: $t, x: &[$t], incx: i32, y: &mut [$t], incy: i32) {
            unsafe { ffi::$sym(&n, &sa, x.as_ptr(), &incx, y.as_mut_ptr(), &incy) }
        }
    };
}
f_axpy!(f_saxpy, saxpy_, f32);
f_axpy!(f_daxpy, daxpy_, f64);
f_axpy!(f_caxpy, caxpy_, Complex<f32>);
f_axpy!(f_zaxpy, zaxpy_, Complex<f64>);

#[test]
fn parity_saxpy() {
    check_axpy(lapack_rs::blas::axpy::saxpy, f_saxpy, 2201);
}
#[test]
fn parity_daxpy() {
    check_axpy(lapack_rs::blas::axpy::daxpy, f_daxpy, 2202);
}
#[test]
fn parity_caxpy() {
    check_axpy(lapack_rs::blas::axpy::caxpy, f_caxpy, 2203);
}
#[test]
fn parity_zaxpy() {
    check_axpy(lapack_rs::blas::axpy::zaxpy, f_zaxpy, 2204);
}

type RustSwap<T> = fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32);
type FortranSwap<T> = fn(i32, &mut [T], i32, &mut [T], i32);

fn check_swap<T: Elem>(rust: RustSwap<T>, fortran: FortranSwap<T>, seed: u64) {
    for &(n, incx, incy) in XY_CASES {
        let mut rng = Rng::new(seed);
        let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
        let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
        let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx} incy={incy}");

        let mut x_rust = FortranArray::new(&x, &[lx]);
        let mut y_rust = FortranArray::new(&y, &[ly]);
        rust(n, &mut x_rust, incx, &mut y_rust, incy);

        let (mut x_fortran, mut y_fortran) = (x.clone(), y.clone());
        fortran(n, &mut x_fortran, incx, &mut y_fortran, incy);

        // Both vectors are outputs here, so both must be compared.
        assert_bit_exact(x_rust.get_data(), &x_fortran, "swap x", &case);
        assert_bit_exact(y_rust.get_data(), &y_fortran, "swap y", &case);
    }
}

macro_rules! f_swap {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(n: i32, x: &mut [$t], incx: i32, y: &mut [$t], incy: i32) {
            unsafe { ffi::$sym(&n, x.as_mut_ptr(), &incx, y.as_mut_ptr(), &incy) }
        }
    };
}
f_swap!(f_sswap, sswap_, f32);
f_swap!(f_dswap, dswap_, f64);
f_swap!(f_cswap, cswap_, Complex<f32>);
f_swap!(f_zswap, zswap_, Complex<f64>);

#[test]
fn parity_sswap() {
    check_swap(lapack_rs::blas::swap::sswap, f_sswap, 2301);
}
#[test]
fn parity_dswap() {
    check_swap(lapack_rs::blas::swap::dswap, f_dswap, 2302);
}
#[test]
fn parity_cswap() {
    check_swap(lapack_rs::blas::swap::cswap, f_cswap, 2303);
}
#[test]
fn parity_zswap() {
    check_swap(lapack_rs::blas::swap::zswap, f_zswap, 2304);
}

// ---------------------------------------------------------------------------
// Level-1 BLAS reductions: asum, dot, iamax
// ---------------------------------------------------------------------------

/// Strides for the reductions that reject a non-positive increment.
const POS_STRIDE_CASES: &[(i32, i32)] = &[
    (6, 1),
    (6, 2),
    (5, 3),
    (1, 1),
    (0, 1),
    (4, 1),
    (5, 0),
    (5, -1),
];

type RustAsum<T, R> = fn(i32, &FortranArray<T>, i32) -> R;
type FortranAsum<T, R> = fn(i32, &[T], i32) -> R;

fn check_asum<T: Elem, R: BitExact>(rust: RustAsum<T, R>, fortran: FortranAsum<T, R>, seed: u64) {
    for &(n, incx) in POS_STRIDE_CASES {
        let mut rng = Rng::new(seed);
        let len = vec_len(n, incx);
        let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx}");

        let got = rust(n, &FortranArray::new(&x, &[len]), incx);
        let want = fortran(n, &x, incx);
        assert_bit_exact(&[got], &[want], "asum", &case);
    }
}

macro_rules! f_asum {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(n: i32, x: &[$t], incx: i32) -> $r {
            unsafe { ffi::$sym(&n, x.as_ptr(), &incx) }
        }
    };
}
f_asum!(f_sasum, sasum_, f32, f32);
f_asum!(f_dasum, dasum_, f64, f64);
f_asum!(f_scasum, scasum_, Complex<f32>, f32);
f_asum!(f_dzasum, dzasum_, Complex<f64>, f64);

#[test]
fn parity_sasum() {
    check_asum(lapack_rs::blas::asum::sasum, f_sasum, 3001);
}
#[test]
fn parity_dasum() {
    check_asum(lapack_rs::blas::asum::dasum, f_dasum, 3002);
}
#[test]
fn parity_scasum() {
    check_asum(lapack_rs::blas::asum::scasum, f_scasum, 3003);
}
#[test]
fn parity_dzasum() {
    check_asum(lapack_rs::blas::asum::dzasum, f_dzasum, 3004);
}

type RustDot<T, R> = fn(i32, &FortranArray<T>, i32, &FortranArray<T>, i32) -> R;
type FortranDot<T, R> = fn(i32, &[T], i32, &[T], i32) -> R;

fn check_dot<T: Elem, R: BitExact>(rust: RustDot<T, R>, fortran: FortranDot<T, R>, seed: u64) {
    for &(n, incx, incy) in XY_CASES {
        let mut rng = Rng::new(seed);
        let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
        let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
        let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx} incy={incy}");

        let got = rust(
            n,
            &FortranArray::new(&x, &[lx]),
            incx,
            &FortranArray::new(&y, &[ly]),
            incy,
        );
        let want = fortran(n, &x, incx, &y, incy);
        assert_bit_exact(&[got], &[want], "dot", &case);
    }
}

macro_rules! f_dot {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(n: i32, x: &[$t], incx: i32, y: &[$t], incy: i32) -> $r {
            unsafe { ffi::$sym(&n, x.as_ptr(), &incx, y.as_ptr(), &incy) }
        }
    };
}
f_dot!(f_sdot, sdot_, f32, f32);
f_dot!(f_ddot, ddot_, f64, f64);
f_dot!(f_dsdot, dsdot_, f32, f64);
f_dot!(f_cdotc, cdotc_, Complex<f32>, Complex<f32>);
f_dot!(f_cdotu, cdotu_, Complex<f32>, Complex<f32>);
f_dot!(f_zdotc, zdotc_, Complex<f64>, Complex<f64>);
f_dot!(f_zdotu, zdotu_, Complex<f64>, Complex<f64>);

#[test]
fn parity_sdot() {
    check_dot(lapack_rs::blas::dot::sdot, f_sdot, 3101);
}
#[test]
fn parity_ddot() {
    check_dot(lapack_rs::blas::dot::ddot, f_ddot, 3102);
}
#[test]
fn parity_dsdot() {
    check_dot(lapack_rs::blas::dot::dsdot, f_dsdot, 3103);
}
#[test]
fn parity_cdotc() {
    check_dot(lapack_rs::blas::dot::cdotc, f_cdotc, 3104);
}
#[test]
fn parity_cdotu() {
    check_dot(lapack_rs::blas::dot::cdotu, f_cdotu, 3105);
}
#[test]
fn parity_zdotc() {
    check_dot(lapack_rs::blas::dot::zdotc, f_zdotc, 3106);
}
#[test]
fn parity_zdotu() {
    check_dot(lapack_rs::blas::dot::zdotu, f_zdotu, 3107);
}

/// `sdsdot` carries an extra initial value, so it needs its own driver.
#[test]
fn parity_sdsdot() {
    for &(n, incx, incy) in XY_CASES {
        for sb in [0.0_f32, 1.5, -0.25] {
            let mut rng = Rng::new(3108);
            let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
            let x: Vec<f32> = (0..lx).map(|_| f32::sample(&mut rng)).collect();
            let y: Vec<f32> = (0..ly).map(|_| f32::sample(&mut rng)).collect();
            let case = format!("n={n} incx={incx} incy={incy} sb={sb}");

            let got = lapack_rs::blas::dot::sdsdot(
                n,
                sb,
                &FortranArray::new(&x, &[lx]),
                incx,
                &FortranArray::new(&y, &[ly]),
                incy,
            );
            let want = unsafe { ffi::sdsdot_(&n, &sb, x.as_ptr(), &incx, y.as_ptr(), &incy) };
            assert_bit_exact(&[got], &[want], "sdsdot", &case);
        }
    }
}

type RustIamax<T> = fn(i32, &FortranArray<T>, i32) -> i32;
type FortranIamax<T> = fn(i32, &[T], i32) -> i32;

fn check_iamax<T: Elem>(rust: RustIamax<T>, fortran: FortranIamax<T>, seed: u64, specials: &[T]) {
    for &(n, incx) in POS_STRIDE_CASES {
        // Plain data, then data seeded with the awkward values: the complex
        // variants treat NaN and infinity specially, and ties must resolve to
        // the first maximal element.
        for inject in [None, Some(0_usize), Some(2), Some(4)] {
            for sp in specials {
                let mut rng = Rng::new(seed);
                let len = vec_len(n, incx);
                let mut x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                if let Some(pos) = inject.filter(|&p| p < x.len()) {
                    x[pos] = *sp;
                }
                let case = format!("n={n} incx={incx} inject={inject:?} val={sp:?}");

                let got = rust(n, &FortranArray::new(&x, &[len]), incx);
                let want = fortran(n, &x, incx);
                assert_eq!(got, want, "iamax: mismatch for case {case}");
            }
        }
    }
}

macro_rules! f_iamax {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(n: i32, x: &[$t], incx: i32) -> i32 {
            unsafe { ffi::$sym(&n, x.as_ptr(), &incx) }
        }
    };
}
f_iamax!(f_isamax, isamax_, f32);
f_iamax!(f_idamax, idamax_, f64);
f_iamax!(f_icamax, icamax_, Complex<f32>);
f_iamax!(f_izamax, izamax_, Complex<f64>);

#[test]
fn parity_isamax() {
    check_iamax(
        lapack_rs::blas::iamax::isamax,
        f_isamax,
        3201,
        &[0.0, 1.0, -1.0, f32::INFINITY, f32::NAN, f32::MAX],
    );
}
#[test]
fn parity_idamax() {
    check_iamax(
        lapack_rs::blas::iamax::idamax,
        f_idamax,
        3202,
        &[0.0, 1.0, -1.0, f64::INFINITY, f64::NAN, f64::MAX],
    );
}
#[test]
fn parity_icamax() {
    check_iamax(
        lapack_rs::blas::iamax::icamax,
        f_icamax,
        3203,
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(f32::INFINITY, 0.0),
            Complex::new(0.0, f32::NAN),
            Complex::new(f32::NAN, f32::NAN),
            // Both components near the top of the range: their sum overflows,
            // which is what drives the reference into its quarter-scale path.
            Complex::new(f32::MAX, f32::MAX),
            Complex::new(f32::MAX, 0.0),
        ],
    );
}
#[test]
fn parity_izamax() {
    check_iamax(
        lapack_rs::blas::iamax::izamax,
        f_izamax,
        3204,
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(f64::INFINITY, 0.0),
            Complex::new(0.0, f64::NAN),
            Complex::new(f64::NAN, f64::NAN),
            Complex::new(f64::MAX, f64::MAX),
            Complex::new(f64::MAX, 0.0),
        ],
    );
}

// ---------------------------------------------------------------------------
// nrm2, and the LAPACK utility layer
// ---------------------------------------------------------------------------

type RustNrm2<T, R> = fn(i32, &FortranArray<T>, i32) -> R;
type FortranNrm2<T, R> = fn(i32, &[T], i32) -> R;

fn check_nrm2<T: Elem, R: BitExact>(
    rust: RustNrm2<T, R>,
    fortran: FortranNrm2<T, R>,
    seed: u64,
    extremes: &[T],
) {
    // nrm2 accepts negative strides, unlike asum.
    for &(n, incx, _) in XY_CASES {
        // The whole point of the algorithm is the magnitude binning, so the
        // sweep injects values that land in the small and large bins as well
        // as ordinary ones -- a test using only moderate values would exercise
        // a single branch.
        for inject in [None, Some(0_usize), Some(1), Some(3)] {
            for ex in extremes {
                let mut rng = Rng::new(seed);
                let len = vec_len(n, incx);
                let mut x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                if let Some(pos) = inject.filter(|&p| p < x.len()) {
                    x[pos] = *ex;
                }
                let case = format!("n={n} incx={incx} inject={inject:?} val={ex:?}");

                let got = rust(n, &FortranArray::new(&x, &[len]), incx);
                let want = fortran(n, &x, incx);
                assert_bit_exact(&[got], &[want], "nrm2", &case);
            }
        }
    }
}

macro_rules! f_nrm2 {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(n: i32, x: &[$t], incx: i32) -> $r {
            unsafe { ffi::$sym(&n, x.as_ptr(), &incx) }
        }
    };
}
f_nrm2!(f_snrm2, snrm2_, f32, f32);
f_nrm2!(f_dnrm2, dnrm2_, f64, f64);
f_nrm2!(f_scnrm2, scnrm2_, Complex<f32>, f32);
f_nrm2!(f_dznrm2, dznrm2_, Complex<f64>, f64);

/// Values that straddle the binning thresholds. Without these the sweep never
/// lands in the narrow band where a wrong threshold changes which accumulator
/// an element goes into -- an off-by-one in the tsml exponent passed a sweep
/// of ordinary magnitudes unnoticed.
const F32_TSML: f32 = 1.0842021e-19; // 2^-63
const F32_TBIG: f32 = 4.5035996e15; //  2^52
const F64_TSML: f64 = 1.4916681462400413e-154; // 2^-511
const F64_TBIG: f64 = 1.9958403095347198e146; // 2^486

#[test]
fn parity_snrm2() {
    check_nrm2(
        lapack_rs::blas::nrm2::snrm2,
        f_snrm2,
        4001,
        &[
            0.0,
            1.0,
            f32::MIN_POSITIVE,
            1e-30,
            1e30,
            f32::MAX,
            -1e30,
            // Straddle tsml and tbig from both sides, and sit exactly on them.
            F32_TSML,
            F32_TSML * 0.5,
            F32_TSML * 2.0,
            F32_TBIG,
            F32_TBIG * 0.5,
            F32_TBIG * 2.0,
        ],
    );
}
#[test]
fn parity_dnrm2() {
    check_nrm2(
        lapack_rs::blas::nrm2::dnrm2,
        f_dnrm2,
        4002,
        &[
            0.0,
            1.0,
            f64::MIN_POSITIVE,
            1e-300,
            1e300,
            f64::MAX,
            -1e300,
            F64_TSML,
            F64_TSML * 0.5,
            F64_TSML * 2.0,
            F64_TBIG,
            F64_TBIG * 0.5,
            F64_TBIG * 2.0,
        ],
    );
}
#[test]
fn parity_scnrm2() {
    check_nrm2(
        lapack_rs::blas::nrm2::scnrm2,
        f_scnrm2,
        4003,
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(1e30, 1e-30),
            Complex::new(f32::MAX, 0.0),
            Complex::new(1e-30, 1e-30),
            Complex::new(F32_TSML, F32_TSML * 0.5),
            Complex::new(F32_TBIG, F32_TBIG * 2.0),
            Complex::new(F32_TSML * 2.0, F32_TBIG * 0.5),
        ],
    );
}
#[test]
fn parity_dznrm2() {
    check_nrm2(
        lapack_rs::blas::nrm2::dznrm2,
        f_dznrm2,
        4004,
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(1e300, 1e-300),
            Complex::new(f64::MAX, 0.0),
            Complex::new(1e-300, 1e-300),
            Complex::new(F64_TSML, F64_TSML * 0.5),
            Complex::new(F64_TBIG, F64_TBIG * 2.0),
            Complex::new(F64_TSML * 2.0, F64_TBIG * 0.5),
        ],
    );
}

/// The scaled bins only engage for extreme magnitudes, so this drives whole
/// vectors of them rather than a single injected element.
#[test]
fn parity_dnrm2_uniformly_extreme_vectors() {
    for fill in [
        1e300_f64,
        1e-300,
        f64::MIN_POSITIVE,
        f64::MAX,
        0.0,
        F64_TSML,
        F64_TSML * 0.5,
        F64_TBIG,
        F64_TBIG * 2.0,
    ] {
        for n in [1_i32, 2, 5, 9] {
            let x = vec![fill; n as usize];
            let got = lapack_rs::blas::nrm2::dnrm2(n, &FortranArray::new(&x, &[n as usize]), 1);
            let want = f_dnrm2(n, &x, 1);
            assert_bit_exact(&[got], &[want], "dnrm2", &format!("n={n} fill={fill:e}"));
        }
    }
}

#[test]
fn parity_isnan_family() {
    let vals_s = [
        0.0_f32,
        1.0,
        -1.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
    ];
    for &v in &vals_s {
        let got = lapack_rs::isnan::sisnan(v);
        let want = unsafe { ffi::sisnan_(&v) } != 0;
        assert_eq!(got, want, "sisnan({v})");
        for &w in &vals_s {
            let got = lapack_rs::laisnan::slaisnan(v, w);
            let want = unsafe { ffi::slaisnan_(&v, &w) } != 0;
            assert_eq!(got, want, "slaisnan({v}, {w})");
        }
    }

    let vals_d = [
        0.0_f64,
        1.0,
        -1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
    ];
    for &v in &vals_d {
        let got = lapack_rs::isnan::disnan(v);
        let want = unsafe { ffi::disnan_(&v) } != 0;
        assert_eq!(got, want, "disnan({v})");
        for &w in &vals_d {
            let got = lapack_rs::laisnan::dlaisnan(v, w);
            let want = unsafe { ffi::dlaisnan_(&v, &w) } != 0;
            assert_eq!(got, want, "dlaisnan({v}, {w})");
        }
    }
}

#[test]
fn parity_ieeeck() {
    for ispec in [0_i32, 1, 2] {
        let (zero, one) = (0.0_f32, 1.0_f32);
        let got = lapack_rs::ieeeck::ieeeck(ispec, zero, one);
        let want = unsafe { ffi::ieeeck_(&ispec, &zero, &one) };
        assert_eq!(got, want, "ieeeck({ispec})");
    }
}

#[test]
fn parity_lsame() {
    // Every ASCII letter in both cases, plus digits and punctuation.
    let chars: Vec<char> = ('A'..='Z')
        .chain('a'..='z')
        .chain('0'..='9')
        .chain(['*', ' ', '-'])
        .collect();
    for &a in &chars {
        for &b in &chars {
            let got = lapack_rs::blas::lsame::lsame(a, b);
            let (ca, cb) = (a as i8, b as i8);
            let want = unsafe { ffi::lsame_(&ca, &cb, 1, 1) } != 0;
            assert_eq!(got, want, "lsame({a:?}, {b:?})");
        }
    }
}

#[test]
fn parity_roundup_lwork() {
    // i32::MAX and i32::MAX-1 are deliberately excluded: there the reference
    // relies on an INT() overflow that Fortran leaves undefined. See the
    // divergence note on sroundup_lwork, and the unit test that pins our
    // behaviour at those inputs.
    for lwork in [
        0_i32,
        1,
        2,
        1023,
        1024,
        16_777_216,
        16_777_217,
        16_777_219,
        33_554_433,
        1_000_000_007,
        2_000_000_000,
        2_147_483_000,
    ] {
        let got = lapack_rs::roundup_lwork::sroundup_lwork(lwork);
        let want = unsafe { ffi::sroundup_lwork_(&lwork) };
        assert_bit_exact(&[got], &[want], "sroundup_lwork", &format!("lwork={lwork}"));

        let got = lapack_rs::roundup_lwork::droundup_lwork(lwork);
        let want = unsafe { ffi::droundup_lwork_(&lwork) };
        assert_bit_exact(&[got], &[want], "droundup_lwork", &format!("lwork={lwork}"));
    }
}

// ---------------------------------------------------------------------------
// lassq, lacgv, lamch
// ---------------------------------------------------------------------------

type RustLassq<T, R> = fn(i32, &FortranArray<T>, i32, &mut R, &mut R);
type FortranLassq<T, R> = fn(i32, &[T], i32, &mut R, &mut R);

fn check_lassq<T: Elem, R: Elem>(
    rust: RustLassq<T, R>,
    fortran: FortranLassq<T, R>,
    seed: u64,
    extremes: &[T],
    seeds: &[(R, R)],
) {
    for &(n, incx, _) in XY_CASES {
        for inject in [None, Some(0_usize), Some(2)] {
            for ex in extremes {
                // The incoming (scale, sumsq) is half the routine's input, so
                // it has to be swept too -- including the zero and NaN cases
                // the reference special-cases on entry.
                for &(s0, q0) in seeds {
                    let mut rng = Rng::new(seed);
                    let len = vec_len(n, incx);
                    let mut x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                    if let Some(pos) = inject.filter(|&p| p < x.len()) {
                        x[pos] = *ex;
                    }
                    let case = format!(
                        "n={n} incx={incx} inject={inject:?} val={ex:?} scale={s0:?} sumsq={q0:?}"
                    );

                    let (mut sr, mut qr) = (s0, q0);
                    rust(n, &FortranArray::new(&x, &[len]), incx, &mut sr, &mut qr);

                    let (mut sf, mut qf) = (s0, q0);
                    fortran(n, &x, incx, &mut sf, &mut qf);

                    assert_bit_exact(&[sr, qr], &[sf, qf], "lassq (scale, sumsq)", &case);
                }
            }
        }
    }
}

macro_rules! f_lassq {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(n: i32, x: &[$t], incx: i32, scale: &mut $r, sumsq: &mut $r) {
            unsafe { ffi::$sym(&n, x.as_ptr(), &incx, scale, sumsq) }
        }
    };
}
f_lassq!(f_slassq, slassq_, f32, f32);
f_lassq!(f_dlassq, dlassq_, f64, f64);
f_lassq!(f_classq, classq_, Complex<f32>, f32);
f_lassq!(f_zlassq, zlassq_, Complex<f64>, f64);

// The (1.0, huge) and (1.0, tiny) pairs matter specifically: the reference
// branches on `scale > 1` and `scale < 1`, so a scale of exactly one is the
// boundary. Without them a `>` / `>=` mix-up goes unnoticed.
const F32_SEEDS: &[(f32, f32)] = &[
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 0.0),
    (0.0, 1.0),
    (1e20, 4.0),
    (1e-20, 4.0),
    (2.0, 1e30),
    (2.0, 1e-30),
    (1.0, 1e30),
    (1.0, 1e-30),
    (0.5, 1e30),
    (0.5, 1e-30),
];
const F64_SEEDS: &[(f64, f64)] = &[
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 0.0),
    (0.0, 1.0),
    (1e200, 4.0),
    (1e-200, 4.0),
    (2.0, 1e300),
    (2.0, 1e-300),
    (1.0, 1e300),
    (1.0, 1e-300),
    (0.5, 1e300),
    (0.5, 1e-300),
];

#[test]
fn parity_slassq() {
    check_lassq(
        lapack_rs::lassq::slassq,
        f_slassq,
        5001,
        &[0.0, 1.0, 1e30, 1e-30, f32::MAX, F32_TSML, F32_TBIG],
        F32_SEEDS,
    );
}
#[test]
fn parity_dlassq() {
    check_lassq(
        lapack_rs::lassq::dlassq,
        f_dlassq,
        5002,
        &[0.0, 1.0, 1e300, 1e-300, f64::MAX, F64_TSML, F64_TBIG],
        F64_SEEDS,
    );
}
#[test]
fn parity_classq() {
    check_lassq(
        lapack_rs::lassq::classq,
        f_classq,
        5003,
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(1e30, 1e-30),
            Complex::new(F32_TBIG, F32_TSML),
        ],
        F32_SEEDS,
    );
}
#[test]
fn parity_zlassq() {
    check_lassq(
        lapack_rs::lassq::zlassq,
        f_zlassq,
        5004,
        &[
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 1.0),
            Complex::new(1e300, 1e-300),
            Complex::new(F64_TBIG, F64_TSML),
        ],
        F64_SEEDS,
    );
}

/// A NaN in either accumulator makes the reference return without touching
/// anything -- worth its own test because it is the one input that produces no
/// output at all.
#[test]
fn parity_lassq_leaves_a_nan_accumulator_alone() {
    let x = vec![1.0_f64, 2.0, 3.0];
    for (s0, q0) in [(f64::NAN, 1.0), (1.0, f64::NAN), (f64::NAN, f64::NAN)] {
        let (mut sr, mut qr) = (s0, q0);
        lapack_rs::lassq::dlassq(3, &FortranArray::new(&x, &[3]), 1, &mut sr, &mut qr);
        let (mut sf, mut qf) = (s0, q0);
        f_dlassq(3, &x, 1, &mut sf, &mut qf);
        assert_bit_exact(
            &[sr, qr],
            &[sf, qf],
            "dlassq NaN passthrough",
            &format!("scale={s0} sumsq={q0}"),
        );
    }
}

type RustLacgv<T> = fn(i32, &mut FortranArray<T>, i32);
type FortranLacgv<T> = fn(i32, &mut [T], i32);

fn check_lacgv<T: Elem>(rust: RustLacgv<T>, fortran: FortranLacgv<T>, seed: u64) {
    for &(n, incx, _) in XY_CASES {
        let mut rng = Rng::new(seed);
        let len = vec_len(n, incx);
        let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx}");

        let mut x_rust = FortranArray::new(&x, &[len]);
        rust(n, &mut x_rust, incx);

        let mut x_fortran = x.clone();
        fortran(n, &mut x_fortran, incx);

        assert_bit_exact(x_rust.get_data(), &x_fortran, "lacgv x", &case);
    }
}

macro_rules! f_lacgv {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(n: i32, x: &mut [$t], incx: i32) {
            unsafe { ffi::$sym(&n, x.as_mut_ptr(), &incx) }
        }
    };
}
f_lacgv!(f_clacgv, clacgv_, Complex<f32>);
f_lacgv!(f_zlacgv, zlacgv_, Complex<f64>);

#[test]
fn parity_clacgv() {
    check_lacgv(lapack_rs::lacgv::clacgv, f_clacgv, 5101);
}
#[test]
fn parity_zlacgv() {
    check_lacgv(lapack_rs::lacgv::zlacgv, f_zlacgv, 5102);
}

#[test]
fn parity_lamch() {
    use lapack_rs::lamch::MachineParam;
    for p in [
        MachineParam::Eps,
        MachineParam::SafeMin,
        MachineParam::Base,
        MachineParam::Precision,
        MachineParam::Digits,
        MachineParam::Rounding,
        MachineParam::MinExp,
        MachineParam::UnderflowThreshold,
        MachineParam::MaxExp,
        MachineParam::OverflowThreshold,
    ] {
        let c = p.to_char() as i8;
        let want_s = unsafe { ffi::slamch_(&c, 1) };
        let want_d = unsafe { ffi::dlamch_(&c, 1) };
        assert_bit_exact(
            &[lapack_rs::lamch::slamch(p)],
            &[want_s],
            "slamch",
            &format!("{p:?}"),
        );
        assert_bit_exact(
            &[lapack_rs::lamch::dlamch(p)],
            &[want_d],
            "dlamch",
            &format!("{p:?}"),
        );
    }
}

// ---------------------------------------------------------------------------
// lapy2 / lapy3
// ---------------------------------------------------------------------------

/// The `lapy2` sweep includes NaN and both infinities: the routine special-
/// cases NaN (returning it directly) and treats an infinite `max` as the
/// answer, so both must be exercised. Signed zero and the tiny/huge boundaries
/// probe the `z == 0` and overflow branches.
#[test]
fn parity_slapy2() {
    let vals: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -4.0,
        1e-20,
        1e20,
        F32_TSML,
        F32_TBIG,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for &x in vals {
        for &y in vals {
            let r = lapack_rs::lapy2::slapy2(x, y);
            let f = unsafe { ffi::slapy2_(&x, &y) };
            assert_bit_exact(&[r], &[f], "slapy2", &format!("x={x:?} y={y:?}"));
        }
    }
}

#[test]
fn parity_dlapy2() {
    let vals: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -4.0,
        1e-200,
        1e200,
        F64_TSML,
        F64_TBIG,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for &x in vals {
        for &y in vals {
            let r = lapack_rs::lapy2::dlapy2(x, y);
            let f = unsafe { ffi::dlapy2_(&x, &y) };
            assert_bit_exact(&[r], &[f], "dlapy2", &format!("x={x:?} y={y:?}"));
        }
    }
}

/// `lapy3` performs no NaN handling in the reference, so the sweep stays with
/// finite values and the infinities, which route through the `|x|+|y|+|z|`
/// branch exactly as the square-root branch would overflow.
#[test]
fn parity_slapy3() {
    let vals: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -5.0,
        1e-20,
        1e20,
        F32_TSML,
        F32_TBIG,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &x in vals {
        for &y in vals {
            for &z in vals {
                let r = lapack_rs::lapy3::slapy3(x, y, z);
                let f = unsafe { ffi::slapy3_(&x, &y, &z) };
                assert_bit_exact(&[r], &[f], "slapy3", &format!("x={x:?} y={y:?} z={z:?}"));
            }
        }
    }
}

#[test]
fn parity_dlapy3() {
    let vals: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -5.0,
        1e-200,
        1e200,
        F64_TSML,
        F64_TBIG,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for &x in vals {
        for &y in vals {
            for &z in vals {
                let r = lapack_rs::lapy3::dlapy3(x, y, z);
                let f = unsafe { ffi::dlapy3_(&x, &y, &z) };
                assert_bit_exact(&[r], &[f], "dlapy3", &format!("x={x:?} y={y:?} z={z:?}"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// laset
// ---------------------------------------------------------------------------

type RustLaset<T> = fn(Option<lapack_rs::options::Uplo>, i32, i32, T, T, &mut FortranArray<T>, i32);
type FortranLaset<T> = fn(char, i32, i32, T, T, &mut [T], i32);

/// `'A'` stands in for the reference's "otherwise" case (anything not `'U'` or
/// `'L'`), which fills the whole matrix; on the Rust side `Uplo::from_char('A')`
/// is `None`, meaning exactly that.
fn check_laset<T: Elem>(rust: RustLaset<T>, fortran: FortranLaset<T>, seed: u64) {
    use lapack_rs::options::Uplo;
    // (m, n, lda) with lda == m and lda > m, plus empty, 1x1 and square cases.
    for &(m, n, lda) in &[
        (4, 3, 4),
        (3, 5, 6),
        (1, 1, 1),
        (5, 2, 5),
        (0, 3, 1),
        (2, 0, 2),
        (4, 4, 4),
    ] {
        for &uc in &['U', 'L', 'A'] {
            for &(alpha, beta) in &[
                (T::from_f64(0.0), T::from_f64(1.0)),
                (T::from_f64(-0.5), T::from_f64(2.0)),
                (T::from_f64(7.0), T::from_f64(-3.0)),
            ] {
                let mut rng = Rng::new(seed);
                let a: Vec<T> = (0..(lda * n).max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let case = format!("m={m} n={n} lda={lda} uplo={uc} alpha={alpha:?} beta={beta:?}");

                let mut a_rust = FortranArray::new(&a, &[lda as usize, n.max(1) as usize]);
                rust(Uplo::from_char(uc), m, n, alpha, beta, &mut a_rust, lda);

                let mut a_fortran = a.clone();
                fortran(uc, m, n, alpha, beta, &mut a_fortran, lda);

                assert_bit_exact(a_rust.get_data(), &a_fortran, "laset a", &case);
            }
        }
    }
}

macro_rules! f_laset {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(uplo: char, m: i32, n: i32, alpha: $t, beta: $t, a: &mut [$t], lda: i32) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(&u, &m, &n, &alpha, &beta, a.as_mut_ptr(), &lda, 1);
            }
        }
    };
}
f_laset!(f_slaset, slaset_, f32);
f_laset!(f_dlaset, dlaset_, f64);
f_laset!(f_claset, claset_, Complex<f32>);
f_laset!(f_zlaset, zlaset_, Complex<f64>);

#[test]
fn parity_slaset() {
    check_laset(lapack_rs::laset::slaset, f_slaset, 1301);
}
#[test]
fn parity_dlaset() {
    check_laset(lapack_rs::laset::dlaset, f_dlaset, 1302);
}
#[test]
fn parity_claset() {
    check_laset(lapack_rs::laset::claset, f_claset, 1303);
}
#[test]
fn parity_zlaset() {
    check_laset(lapack_rs::laset::zlaset, f_zlaset, 1304);
}

// ---------------------------------------------------------------------------
// lacpy
// ---------------------------------------------------------------------------

type RustLacpy<T> = fn(
    Option<lapack_rs::options::Uplo>,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
);
type FortranLacpy<T> = fn(char, i32, i32, &[T], i32, &mut [T], i32);

/// The destination `B` is pre-filled with random values so the test also
/// confirms that entries outside the copied region are left untouched -- both
/// implementations must preserve them identically.
fn check_lacpy<T: Elem>(rust: RustLacpy<T>, fortran: FortranLacpy<T>, seed: u64) {
    use lapack_rs::options::Uplo;
    // (m, n, lda, ldb) covering ldb == lda, ldb > lda, empty, 1x1 and square.
    for &(m, n, lda, ldb) in &[
        (4, 3, 4, 5),
        (3, 5, 6, 3),
        (1, 1, 1, 1),
        (5, 2, 5, 7),
        (0, 3, 1, 1),
        (2, 0, 2, 2),
        (4, 4, 4, 4),
    ] {
        for &uc in &['U', 'L', 'A'] {
            let mut rng = Rng::new(seed);
            let a: Vec<T> = (0..(lda * n).max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let b0: Vec<T> = (0..(ldb * n).max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let case = format!("m={m} n={n} lda={lda} ldb={ldb} uplo={uc}");

            let a_rust = FortranArray::new(&a, &[lda as usize, n.max(1) as usize]);
            let mut b_rust = FortranArray::new(&b0, &[ldb as usize, n.max(1) as usize]);
            rust(Uplo::from_char(uc), m, n, &a_rust, lda, &mut b_rust, ldb);

            let mut b_fortran = b0.clone();
            fortran(uc, m, n, &a, lda, &mut b_fortran, ldb);

            assert_bit_exact(b_rust.get_data(), &b_fortran, "lacpy b", &case);
        }
    }
}

macro_rules! f_lacpy {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(uplo: char, m: i32, n: i32, a: &[$t], lda: i32, b: &mut [$t], ldb: i32) {
            let u = uplo as i8;
            unsafe {
                ffi::$sym(&u, &m, &n, a.as_ptr(), &lda, b.as_mut_ptr(), &ldb, 1);
            }
        }
    };
}
f_lacpy!(f_slacpy, slacpy_, f32);
f_lacpy!(f_dlacpy, dlacpy_, f64);
f_lacpy!(f_clacpy, clacpy_, Complex<f32>);
f_lacpy!(f_zlacpy, zlacpy_, Complex<f64>);

#[test]
fn parity_slacpy() {
    check_lacpy(lapack_rs::lacpy::slacpy, f_slacpy, 1401);
}
#[test]
fn parity_dlacpy() {
    check_lacpy(lapack_rs::lacpy::dlacpy, f_dlacpy, 1402);
}
#[test]
fn parity_clacpy() {
    check_lacpy(lapack_rs::lacpy::clacpy, f_clacpy, 1403);
}
#[test]
fn parity_zlacpy() {
    check_lacpy(lapack_rs::lacpy::zlacpy, f_zlacpy, 1404);
}

// ---------------------------------------------------------------------------
// lange (general matrix norm)
// ---------------------------------------------------------------------------

type RustLange<T, R> =
    fn(lapack_rs::options::Norm, i32, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R;
type FortranLange<T, R> = fn(char, i32, i32, &[T], i32, &mut [R]) -> R;

fn check_lange<T: Elem, R: Elem>(rust: RustLange<T, R>, fortran: FortranLange<T, R>, seed: u64) {
    use lapack_rs::options::Norm;
    // (m, n, lda) covering lda == m, lda > m, empty rows/cols, 1x1, square.
    for &(m, n, lda) in &[
        (4, 3, 4),
        (3, 5, 6),
        (1, 1, 1),
        (5, 2, 5),
        (0, 3, 1),
        (2, 0, 2),
        (4, 4, 4),
    ] {
        // Every alias, so both the canonical form and the aliases are exercised.
        for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
            let mut rng = Rng::new(seed);
            let a: Vec<T> = (0..(lda * n).max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let case = format!("m={m} n={n} lda={lda} norm={nc}");

            let a_rust = FortranArray::new(&a, &[lda as usize, n.max(1) as usize]);
            let mut work_rust = FortranArray::new(
                &vec![R::from_f64(0.0); m.max(1) as usize],
                &[m.max(1) as usize],
            );
            let vr = rust(
                Norm::from_char(nc).unwrap(),
                m,
                n,
                &a_rust,
                lda,
                &mut work_rust,
            );

            let mut work_f = vec![R::from_f64(0.0); m.max(1) as usize];
            let vf = fortran(nc, m, n, &a, lda, &mut work_f);

            assert_bit_exact(&[vr], &[vf], "lange", &case);
        }
    }
}

macro_rules! f_lange {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(norm: char, m: i32, n: i32, a: &[$t], lda: i32, work: &mut [$r]) -> $r {
            let nc = norm as i8;
            unsafe { ffi::$sym(&nc, &m, &n, a.as_ptr(), &lda, work.as_mut_ptr(), 1) }
        }
    };
}
f_lange!(f_slange, slange_, f32, f32);
f_lange!(f_dlange, dlange_, f64, f64);
f_lange!(f_clange, clange_, Complex<f32>, f32);
f_lange!(f_zlange, zlange_, Complex<f64>, f64);

#[test]
fn parity_slange() {
    check_lange(lapack_rs::lange::slange, f_slange, 1501);
}
#[test]
fn parity_dlange() {
    check_lange(lapack_rs::lange::dlange, f_dlange, 1502);
}
#[test]
fn parity_clange() {
    check_lange(lapack_rs::lange::clange, f_clange, 1503);
}
#[test]
fn parity_zlange() {
    check_lange(lapack_rs::lange::zlange, f_zlange, 1504);
}

// ---------------------------------------------------------------------------
// lanst (real symmetric tridiagonal norm)
// ---------------------------------------------------------------------------

type RustLanst<T> = fn(lapack_rs::options::Norm, i32, &FortranArray<T>, &FortranArray<T>) -> T;
type FortranLanst<T> = fn(char, i32, &[T], &[T]) -> T;

fn check_lanst<T: Elem>(rust: RustLanst<T>, fortran: FortranLanst<T>, seed: u64) {
    use lapack_rs::options::Norm;
    for &n in &[0i32, 1, 2, 5, 8] {
        for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
            let mut rng = Rng::new(seed);
            let d: Vec<T> = (0..n.max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let e: Vec<T> = (0..(n - 1).max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let case = format!("n={n} norm={nc}");

            let d_rust = FortranArray::new(&d, &[d.len()]);
            let e_rust = FortranArray::new(&e, &[e.len()]);
            let vr = rust(Norm::from_char(nc).unwrap(), n, &d_rust, &e_rust);
            let vf = fortran(nc, n, &d, &e);

            assert_bit_exact(&[vr], &[vf], "lanst", &case);
        }
    }
}

macro_rules! f_lanst {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(norm: char, n: i32, d: &[$t], e: &[$t]) -> $t {
            let nc = norm as i8;
            unsafe { ffi::$sym(&nc, &n, d.as_ptr(), e.as_ptr(), 1) }
        }
    };
}
f_lanst!(f_slanst, slanst_, f32);
f_lanst!(f_dlanst, dlanst_, f64);

#[test]
fn parity_slanst() {
    check_lanst(lapack_rs::lanst::slanst, f_slanst, 1511);
}
#[test]
fn parity_dlanst() {
    check_lanst(lapack_rs::lanst::dlanst, f_dlanst, 1512);
}

// ---------------------------------------------------------------------------
// lansy / lanhe (symmetric / Hermitian matrix norm)
// ---------------------------------------------------------------------------

type RustLansy<T, R> = fn(
    lapack_rs::options::Norm,
    lapack_rs::options::Uplo,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<R>,
) -> R;
type FortranLansy<T, R> = fn(char, char, i32, &[T], i32, &mut [R]) -> R;

fn check_lansy<T: Elem, R: Elem>(rust: RustLansy<T, R>, fortran: FortranLansy<T, R>, seed: u64) {
    use lapack_rs::options::{Norm, Uplo};
    for &(n, lda) in &[(1, 1), (2, 2), (3, 3), (5, 5), (4, 6)] {
        for &uc in &['U', 'L'] {
            for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
                let mut rng = Rng::new(seed);
                let a: Vec<T> = (0..(lda * n) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let case = format!("n={n} lda={lda} uplo={uc} norm={nc}");

                let a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
                let mut work_rust =
                    FortranArray::new(&vec![R::from_f64(0.0); n as usize], &[n as usize]);
                let vr = rust(
                    Norm::from_char(nc).unwrap(),
                    Uplo::from_char(uc).unwrap(),
                    n,
                    &a_rust,
                    lda,
                    &mut work_rust,
                );

                let mut work_f = vec![R::from_f64(0.0); n as usize];
                let vf = fortran(nc, uc, n, &a, lda, &mut work_f);

                assert_bit_exact(&[vr], &[vf], "lansy", &case);
            }
        }
    }
}

macro_rules! f_lansy {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(norm: char, uplo: char, n: i32, a: &[$t], lda: i32, work: &mut [$r]) -> $r {
            let (nc, uc) = (norm as i8, uplo as i8);
            unsafe { ffi::$sym(&nc, &uc, &n, a.as_ptr(), &lda, work.as_mut_ptr(), 1, 1) }
        }
    };
}
f_lansy!(f_slansy, slansy_, f32, f32);
f_lansy!(f_dlansy, dlansy_, f64, f64);
f_lansy!(f_clansy, clansy_, Complex<f32>, f32);
f_lansy!(f_zlansy, zlansy_, Complex<f64>, f64);
f_lansy!(f_clanhe, clanhe_, Complex<f32>, f32);
f_lansy!(f_zlanhe, zlanhe_, Complex<f64>, f64);

#[test]
fn parity_slansy() {
    check_lansy(lapack_rs::lansy::slansy, f_slansy, 1521);
}
#[test]
fn parity_dlansy() {
    check_lansy(lapack_rs::lansy::dlansy, f_dlansy, 1522);
}
#[test]
fn parity_clansy() {
    check_lansy(lapack_rs::lansy::clansy, f_clansy, 1523);
}
#[test]
fn parity_zlansy() {
    check_lansy(lapack_rs::lansy::zlansy, f_zlansy, 1524);
}
#[test]
fn parity_clanhe() {
    check_lansy(lapack_rs::lanhe::clanhe, f_clanhe, 1525);
}
#[test]
fn parity_zlanhe() {
    check_lansy(lapack_rs::lanhe::zlanhe, f_zlanhe, 1526);
}

// ---------------------------------------------------------------------------
// lanhs (upper Hessenberg matrix norm)
// ---------------------------------------------------------------------------

type RustLanhs<T, R> =
    fn(lapack_rs::options::Norm, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R;
type FortranLanhs<T, R> = fn(char, i32, &[T], i32, &mut [R]) -> R;

fn check_lanhs<T: Elem, R: Elem>(rust: RustLanhs<T, R>, fortran: FortranLanhs<T, R>, seed: u64) {
    use lapack_rs::options::Norm;
    for &(n, lda) in &[(1, 1), (2, 2), (3, 3), (5, 5), (4, 6)] {
        for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
            let mut rng = Rng::new(seed);
            let a: Vec<T> = (0..(lda * n) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let case = format!("n={n} lda={lda} norm={nc}");

            let a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
            let mut work_rust =
                FortranArray::new(&vec![R::from_f64(0.0); n as usize], &[n as usize]);
            let vr = rust(
                Norm::from_char(nc).unwrap(),
                n,
                &a_rust,
                lda,
                &mut work_rust,
            );

            let mut work_f = vec![R::from_f64(0.0); n as usize];
            let vf = fortran(nc, n, &a, lda, &mut work_f);

            assert_bit_exact(&[vr], &[vf], "lanhs", &case);
        }
    }
}

macro_rules! f_lanhs {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(norm: char, n: i32, a: &[$t], lda: i32, work: &mut [$r]) -> $r {
            let nc = norm as i8;
            unsafe { ffi::$sym(&nc, &n, a.as_ptr(), &lda, work.as_mut_ptr(), 1) }
        }
    };
}
f_lanhs!(f_slanhs, slanhs_, f32, f32);
f_lanhs!(f_dlanhs, dlanhs_, f64, f64);
f_lanhs!(f_clanhs, clanhs_, Complex<f32>, f32);
f_lanhs!(f_zlanhs, zlanhs_, Complex<f64>, f64);

#[test]
fn parity_slanhs() {
    check_lanhs(lapack_rs::lanhs::slanhs, f_slanhs, 1531);
}
#[test]
fn parity_dlanhs() {
    check_lanhs(lapack_rs::lanhs::dlanhs, f_dlanhs, 1532);
}
#[test]
fn parity_clanhs() {
    check_lanhs(lapack_rs::lanhs::clanhs, f_clanhs, 1533);
}
#[test]
fn parity_zlanhs() {
    check_lanhs(lapack_rs::lanhs::zlanhs, f_zlanhs, 1534);
}

// ---------------------------------------------------------------------------
// lansp (packed symmetric matrix norm)
// ---------------------------------------------------------------------------

type RustLansp<T, R> = fn(
    lapack_rs::options::Norm,
    lapack_rs::options::Uplo,
    i32,
    &FortranArray<T>,
    &mut FortranArray<R>,
) -> R;
type FortranLansp<T, R> = fn(char, char, i32, &[T], &mut [R]) -> R;

fn check_lansp<T: Elem, R: Elem>(rust: RustLansp<T, R>, fortran: FortranLansp<T, R>, seed: u64) {
    use lapack_rs::options::{Norm, Uplo};
    for &n in &[0i32, 1, 2, 3, 5, 8] {
        for &uc in &['U', 'L'] {
            for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
                let mut rng = Rng::new(seed);
                let len = (n * (n + 1) / 2).max(1) as usize;
                let ap: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                let case = format!("n={n} uplo={uc} norm={nc}");

                let ap_rust = FortranArray::new(&ap, &[len]);
                let mut work_rust = FortranArray::new(
                    &vec![R::from_f64(0.0); n.max(1) as usize],
                    &[n.max(1) as usize],
                );
                let vr = rust(
                    Norm::from_char(nc).unwrap(),
                    Uplo::from_char(uc).unwrap(),
                    n,
                    &ap_rust,
                    &mut work_rust,
                );

                let mut work_f = vec![R::from_f64(0.0); n.max(1) as usize];
                let vf = fortran(nc, uc, n, &ap, &mut work_f);

                assert_bit_exact(&[vr], &[vf], "lansp", &case);
            }
        }
    }
}

macro_rules! f_lansp {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(norm: char, uplo: char, n: i32, ap: &[$t], work: &mut [$r]) -> $r {
            let (nc, uc) = (norm as i8, uplo as i8);
            unsafe { ffi::$sym(&nc, &uc, &n, ap.as_ptr(), work.as_mut_ptr(), 1, 1) }
        }
    };
}
f_lansp!(f_slansp, slansp_, f32, f32);
f_lansp!(f_dlansp, dlansp_, f64, f64);
f_lansp!(f_clansp, clansp_, Complex<f32>, f32);
f_lansp!(f_zlansp, zlansp_, Complex<f64>, f64);

#[test]
fn parity_slansp() {
    check_lansp(lapack_rs::lansp::slansp, f_slansp, 1541);
}
#[test]
fn parity_dlansp() {
    check_lansp(lapack_rs::lansp::dlansp, f_dlansp, 1542);
}
#[test]
fn parity_clansp() {
    check_lansp(lapack_rs::lansp::clansp, f_clansp, 1543);
}
#[test]
fn parity_zlansp() {
    check_lansp(lapack_rs::lansp::zlansp, f_zlansp, 1544);
}

// ---------------------------------------------------------------------------
// lanhp (packed Hermitian matrix norm)
// ---------------------------------------------------------------------------

macro_rules! f_lanhp {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(norm: char, uplo: char, n: i32, ap: &[$t], work: &mut [$r]) -> $r {
            let (nc, uc) = (norm as i8, uplo as i8);
            unsafe { ffi::$sym(&nc, &uc, &n, ap.as_ptr(), work.as_mut_ptr(), 1, 1) }
        }
    };
}
f_lanhp!(f_clanhp, clanhp_, Complex<f32>, f32);
f_lanhp!(f_zlanhp, zlanhp_, Complex<f64>, f64);

#[test]
fn parity_clanhp() {
    check_lansp(lapack_rs::lanhp::clanhp, f_clanhp, 1545);
}
#[test]
fn parity_zlanhp() {
    check_lansp(lapack_rs::lanhp::zlanhp, f_zlanhp, 1546);
}

// ---------------------------------------------------------------------------
// lansb (symmetric band matrix norm)
// ---------------------------------------------------------------------------

type RustLansb<T, R> = fn(
    lapack_rs::options::Norm,
    lapack_rs::options::Uplo,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<R>,
) -> R;
type FortranLansb<T, R> = fn(char, char, i32, i32, &[T], i32, &mut [R]) -> R;

fn check_lansb<T: Elem, R: Elem>(rust: RustLansb<T, R>, fortran: FortranLansb<T, R>, seed: u64) {
    use lapack_rs::options::{Norm, Uplo};
    // (n, k, ldab) covering k=0 (diagonal), k<n-1 (a real band), k=n-1 (full
    // triangle), and ldab > k+1.
    for &(n, k, ldab) in &[(1, 0, 1), (5, 0, 1), (5, 1, 2), (5, 4, 5), (5, 2, 4)] {
        for &uc in &['U', 'L'] {
            for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
                let mut rng = Rng::new(seed);
                let ab: Vec<T> = (0..(ldab * n) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let case = format!("n={n} k={k} ldab={ldab} uplo={uc} norm={nc}");

                let ab_rust = FortranArray::new(&ab, &[ldab as usize, n as usize]);
                let mut work_rust =
                    FortranArray::new(&vec![R::from_f64(0.0); n as usize], &[n as usize]);
                let vr = rust(
                    Norm::from_char(nc).unwrap(),
                    Uplo::from_char(uc).unwrap(),
                    n,
                    k,
                    &ab_rust,
                    ldab,
                    &mut work_rust,
                );

                let mut work_f = vec![R::from_f64(0.0); n as usize];
                let vf = fortran(nc, uc, n, k, &ab, ldab, &mut work_f);

                assert_bit_exact(&[vr], &[vf], "lansb", &case);
            }
        }
    }
}

macro_rules! f_lansb {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(
            norm: char,
            uplo: char,
            n: i32,
            k: i32,
            ab: &[$t],
            ldab: i32,
            work: &mut [$r],
        ) -> $r {
            let (nc, uc) = (norm as i8, uplo as i8);
            unsafe {
                ffi::$sym(
                    &nc,
                    &uc,
                    &n,
                    &k,
                    ab.as_ptr(),
                    &ldab,
                    work.as_mut_ptr(),
                    1,
                    1,
                )
            }
        }
    };
}
f_lansb!(f_slansb, slansb_, f32, f32);
f_lansb!(f_dlansb, dlansb_, f64, f64);
f_lansb!(f_clansb, clansb_, Complex<f32>, f32);
f_lansb!(f_zlansb, zlansb_, Complex<f64>, f64);

#[test]
fn parity_slansb() {
    check_lansb(lapack_rs::lansb::slansb, f_slansb, 1551);
}
#[test]
fn parity_dlansb() {
    check_lansb(lapack_rs::lansb::dlansb, f_dlansb, 1552);
}
#[test]
fn parity_clansb() {
    check_lansb(lapack_rs::lansb::clansb, f_clansb, 1553);
}
#[test]
fn parity_zlansb() {
    check_lansb(lapack_rs::lansb::zlansb, f_zlansb, 1554);
}

// ---------------------------------------------------------------------------
// lanhb (Hermitian band matrix norm)
// ---------------------------------------------------------------------------

macro_rules! f_lanhb {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(
            norm: char,
            uplo: char,
            n: i32,
            k: i32,
            ab: &[$t],
            ldab: i32,
            work: &mut [$r],
        ) -> $r {
            let (nc, uc) = (norm as i8, uplo as i8);
            unsafe {
                ffi::$sym(
                    &nc,
                    &uc,
                    &n,
                    &k,
                    ab.as_ptr(),
                    &ldab,
                    work.as_mut_ptr(),
                    1,
                    1,
                )
            }
        }
    };
}
f_lanhb!(f_clanhb, clanhb_, Complex<f32>, f32);
f_lanhb!(f_zlanhb, zlanhb_, Complex<f64>, f64);

#[test]
fn parity_clanhb() {
    check_lansb(lapack_rs::lanhb::clanhb, f_clanhb, 1555);
}
#[test]
fn parity_zlanhb() {
    check_lansb(lapack_rs::lanhb::zlanhb, f_zlanhb, 1556);
}

// ---------------------------------------------------------------------------
// langb (general band matrix norm)
// ---------------------------------------------------------------------------

type RustLangb<T, R> =
    fn(lapack_rs::options::Norm, i32, i32, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R;
type FortranLangb<T, R> = fn(char, i32, i32, i32, &[T], i32, &mut [R]) -> R;

fn check_langb<T: Elem, R: Elem>(rust: RustLangb<T, R>, fortran: FortranLangb<T, R>, seed: u64) {
    use lapack_rs::options::Norm;
    // (n, kl, ku, ldab) covering kl=0, ku=0, both-zero (diagonal), a real
    // band, and ldab > kl+ku+1.
    for &(n, kl, ku, ldab) in &[
        (1, 0, 0, 1),
        (5, 0, 0, 1),
        (5, 1, 2, 4),
        (5, 0, 3, 4),
        (5, 3, 0, 4),
        (5, 4, 4, 10),
        (5, 2, 1, 6),
    ] {
        for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
            let mut rng = Rng::new(seed);
            let ab: Vec<T> = (0..(ldab * n) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let case = format!("n={n} kl={kl} ku={ku} ldab={ldab} norm={nc}");

            let ab_rust = FortranArray::new(&ab, &[ldab as usize, n as usize]);
            let mut work_rust =
                FortranArray::new(&vec![R::from_f64(0.0); n as usize], &[n as usize]);
            let vr = rust(
                Norm::from_char(nc).unwrap(),
                n,
                kl,
                ku,
                &ab_rust,
                ldab,
                &mut work_rust,
            );

            let mut work_f = vec![R::from_f64(0.0); n as usize];
            let vf = fortran(nc, n, kl, ku, &ab, ldab, &mut work_f);

            assert_bit_exact(&[vr], &[vf], "langb", &case);
        }
    }
}

macro_rules! f_langb {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(
            norm: char,
            n: i32,
            kl: i32,
            ku: i32,
            ab: &[$t],
            ldab: i32,
            work: &mut [$r],
        ) -> $r {
            let nc = norm as i8;
            unsafe { ffi::$sym(&nc, &n, &kl, &ku, ab.as_ptr(), &ldab, work.as_mut_ptr(), 1) }
        }
    };
}
f_langb!(f_slangb, slangb_, f32, f32);
f_langb!(f_dlangb, dlangb_, f64, f64);
f_langb!(f_clangb, clangb_, Complex<f32>, f32);
f_langb!(f_zlangb, zlangb_, Complex<f64>, f64);

#[test]
fn parity_slangb() {
    check_langb(lapack_rs::langb::slangb, f_slangb, 1561);
}
#[test]
fn parity_dlangb() {
    check_langb(lapack_rs::langb::dlangb, f_dlangb, 1562);
}
#[test]
fn parity_clangb() {
    check_langb(lapack_rs::langb::clangb, f_clangb, 1563);
}
#[test]
fn parity_zlangb() {
    check_langb(lapack_rs::langb::zlangb, f_zlangb, 1564);
}

// ---------------------------------------------------------------------------
// lantr (triangular / trapezoidal matrix norm)
// ---------------------------------------------------------------------------

type RustLantr<T, R> = fn(
    lapack_rs::options::Norm,
    lapack_rs::options::Uplo,
    lapack_rs::options::Diag,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<R>,
) -> R;
type FortranLantr<T, R> = fn(char, char, char, i32, i32, &[T], i32, &mut [R]) -> R;

fn check_lantr<T: Elem, R: Elem>(rust: RustLantr<T, R>, fortran: FortranLantr<T, R>, seed: u64) {
    use lapack_rs::options::{Diag, Norm, Uplo};
    // (m, n, lda) covering square, m<n, m>n, and 1x1.
    for &(m, n, lda) in &[(1, 1, 1), (3, 3, 3), (2, 4, 3), (4, 2, 4), (5, 5, 6)] {
        for &uc in &['U', 'L'] {
            for &dc in &['N', 'U'] {
                for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
                    let mut rng = Rng::new(seed);
                    let a: Vec<T> = (0..(lda * n) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();
                    let case = format!("m={m} n={n} lda={lda} uplo={uc} diag={dc} norm={nc}");

                    let a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
                    let mut work_rust =
                        FortranArray::new(&vec![R::from_f64(0.0); m as usize], &[m as usize]);
                    let vr = rust(
                        Norm::from_char(nc).unwrap(),
                        Uplo::from_char(uc).unwrap(),
                        Diag::from_char(dc).unwrap(),
                        m,
                        n,
                        &a_rust,
                        lda,
                        &mut work_rust,
                    );

                    let mut work_f = vec![R::from_f64(0.0); m as usize];
                    let vf = fortran(nc, uc, dc, m, n, &a, lda, &mut work_f);

                    assert_bit_exact(&[vr], &[vf], "lantr", &case);
                }
            }
        }
    }
}

macro_rules! f_lantr {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(
            norm: char,
            uplo: char,
            diag: char,
            m: i32,
            n: i32,
            a: &[$t],
            lda: i32,
            work: &mut [$r],
        ) -> $r {
            let (nc, uc, dc) = (norm as i8, uplo as i8, diag as i8);
            unsafe {
                ffi::$sym(
                    &nc,
                    &uc,
                    &dc,
                    &m,
                    &n,
                    a.as_ptr(),
                    &lda,
                    work.as_mut_ptr(),
                    1,
                    1,
                    1,
                )
            }
        }
    };
}
f_lantr!(f_slantr, slantr_, f32, f32);
f_lantr!(f_dlantr, dlantr_, f64, f64);
f_lantr!(f_clantr, clantr_, Complex<f32>, f32);
f_lantr!(f_zlantr, zlantr_, Complex<f64>, f64);

#[test]
fn parity_slantr() {
    check_lantr(lapack_rs::lantr::slantr, f_slantr, 1571);
}
#[test]
fn parity_dlantr() {
    check_lantr(lapack_rs::lantr::dlantr, f_dlantr, 1572);
}
#[test]
fn parity_clantr() {
    check_lantr(lapack_rs::lantr::clantr, f_clantr, 1573);
}
#[test]
fn parity_zlantr() {
    check_lantr(lapack_rs::lantr::zlantr, f_zlantr, 1574);
}

// ---------------------------------------------------------------------------
// langt (general tridiagonal matrix norm)
// ---------------------------------------------------------------------------

type RustLangt<T, R> =
    fn(lapack_rs::options::Norm, i32, &FortranArray<T>, &FortranArray<T>, &FortranArray<T>) -> R;
type FortranLangt<T, R> = fn(char, i32, &[T], &[T], &[T]) -> R;

fn check_langt<T: Elem, R: Elem>(rust: RustLangt<T, R>, fortran: FortranLangt<T, R>, seed: u64) {
    use lapack_rs::options::Norm;
    for &n in &[1i32, 2, 3, 5, 8] {
        for &nc in &['M', '1', 'O', 'I', 'F', 'E'] {
            let mut rng = Rng::new(seed);
            let d: Vec<T> = (0..n as usize).map(|_| T::sample(&mut rng)).collect();
            let dl: Vec<T> = (0..(n - 1).max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let du: Vec<T> = (0..(n - 1).max(1) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let case = format!("n={n} norm={nc}");

            let d_rust = FortranArray::new(&d, &[d.len()]);
            let dl_rust = FortranArray::new(&dl, &[dl.len()]);
            let du_rust = FortranArray::new(&du, &[du.len()]);
            let vr = rust(Norm::from_char(nc).unwrap(), n, &dl_rust, &d_rust, &du_rust);
            let vf = fortran(nc, n, &dl, &d, &du);

            assert_bit_exact(&[vr], &[vf], "langt", &case);
        }
    }
}

macro_rules! f_langt {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(norm: char, n: i32, dl: &[$t], d: &[$t], du: &[$t]) -> $r {
            let nc = norm as i8;
            unsafe { ffi::$sym(&nc, &n, dl.as_ptr(), d.as_ptr(), du.as_ptr(), 1) }
        }
    };
}
f_langt!(f_slangt, slangt_, f32, f32);
f_langt!(f_dlangt, dlangt_, f64, f64);
f_langt!(f_clangt, clangt_, Complex<f32>, f32);
f_langt!(f_zlangt, zlangt_, Complex<f64>, f64);

#[test]
fn parity_slangt() {
    check_langt(lapack_rs::langt::slangt, f_slangt, 1581);
}
#[test]
fn parity_dlangt() {
    check_langt(lapack_rs::langt::dlangt, f_dlangt, 1582);
}
#[test]
fn parity_clangt() {
    check_langt(lapack_rs::langt::clangt, f_clangt, 1583);
}
#[test]
fn parity_zlangt() {
    check_langt(lapack_rs::langt::zlangt, f_zlangt, 1584);
}

// ---------------------------------------------------------------------------
// laswp (row interchanges)
// ---------------------------------------------------------------------------

type RustLaswp<T> = fn(i32, &mut FortranArray<T>, i32, i32, i32, &FortranArray<i32>, i32);
type FortranLaswp<T> = unsafe extern "C" fn(
    *const i32,
    *mut T,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
    *const i32,
);

fn check_laswp<T: Elem>(rust: RustLaswp<T>, fortran: FortranLaswp<T>, seed: u64) {
    // (m rows, n cols, lda, k1, k2, incx) covering forward and reverse
    // pivot order, incx magnitude > 1, and incx = 0 (no-op).
    let cases: &[(i32, i32, i32, i32, i32, i32)] = &[
        (5, 3, 5, 1, 5, 1),
        (5, 3, 6, 1, 5, 1),
        (5, 3, 5, 1, 5, -1),
        (5, 3, 5, 2, 4, 1),
        (6, 2, 6, 1, 6, 2),
        (5, 3, 5, 1, 5, 0),
    ];
    for &(m, n, lda, k1, k2, incx) in cases {
        let mut rng = Rng::new(seed);
        let a: Vec<T> = (0..(lda * n) as usize)
            .map(|_| T::sample(&mut rng))
            .collect();
        // Valid pivot targets: any row in 1..=m.
        let ipiv_len = (k1 + (k2 - k1) * incx.abs()).max(1) as usize;
        let ipiv: Vec<i32> = (0..ipiv_len)
            .map(|_| 1 + (rng.next_u64() % m as u64) as i32)
            .collect();
        let case = format!("m={m} n={n} lda={lda} k1={k1} k2={k2} incx={incx}");

        let mut a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
        let ipiv_rust = FortranArray::new(&ipiv, &[ipiv.len()]);
        rust(n, &mut a_rust, lda, k1, k2, &ipiv_rust, incx);

        let mut a_f = a.clone();
        unsafe {
            fortran(&n, a_f.as_mut_ptr(), &lda, &k1, &k2, ipiv.as_ptr(), &incx);
        }

        assert_bit_exact(a_rust.get_data(), &a_f, "laswp", &case);
    }
}

#[test]
fn parity_slaswp() {
    check_laswp(lapack_rs::laswp::slaswp, ffi::slaswp_, 1591);
}
#[test]
fn parity_dlaswp() {
    check_laswp(lapack_rs::laswp::dlaswp, ffi::dlaswp_, 1592);
}
#[test]
fn parity_claswp() {
    check_laswp(lapack_rs::laswp::claswp, ffi::claswp_, 1593);
}
#[test]
fn parity_zlaswp() {
    check_laswp(lapack_rs::laswp::zlaswp, ffi::zlaswp_, 1594);
}

// ---------------------------------------------------------------------------
// ilaprec / ilauplo / ilatrans (char -> BLAST integer code)
// ---------------------------------------------------------------------------

#[test]
fn parity_ilaprec() {
    for c in "SDIXEsdixe123 ".chars() {
        let rust = lapack_rs::ilaprec::ilaprec(c);
        let fortran = unsafe { ffi::ilaprec_(&(c as i8), 1) };
        assert_eq!(rust, fortran, "ilaprec({c:?})");
    }
}
#[test]
fn parity_ilauplo() {
    for c in "ULul123 ".chars() {
        let rust = lapack_rs::ilauplo::ilauplo(c);
        let fortran = unsafe { ffi::ilauplo_(&(c as i8), 1) };
        assert_eq!(rust, fortran, "ilauplo({c:?})");
    }
}
#[test]
fn parity_ilatrans() {
    for c in "NTCntc123 ".chars() {
        let rust = lapack_rs::ilatrans::ilatrans(c);
        let fortran = unsafe { ffi::ilatrans_(&(c as i8), 1) };
        assert_eq!(rust, fortran, "ilatrans({c:?})");
    }
}

// ---------------------------------------------------------------------------
// csrscl / zdrscl (safe reciprocal scale, complex vector by real scalar)
// ---------------------------------------------------------------------------

fn check_csrscl<T: Elem, R: Elem>(
    rust: fn(i32, R, &mut FortranArray<T>, i32),
    fortran: unsafe extern "C" fn(*const i32, *const R, *mut T, *const i32),
    seed: u64,
) {
    // sa magnitudes spanning tiny, ordinary, huge, and +/-infinity.
    let sas: Vec<R> = vec![
        R::from_f64(1e-30),
        R::from_f64(-1e-30),
        R::from_f64(0.5),
        R::from_f64(-3.0),
        R::from_f64(1e30),
        R::from_f64(f64::INFINITY),
        R::from_f64(f64::NEG_INFINITY),
    ];
    for &n in &[1i32, 5] {
        for &incx in &[1i32, 2] {
            for &sa in &sas {
                let mut rng = Rng::new(seed);
                let len = (1 + (n - 1) * incx).max(1) as usize;
                let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                let case = format!("n={n} incx={incx} sa={sa:?}");

                let mut x_rust = FortranArray::new(&x, &[len]);
                rust(n, sa, &mut x_rust, incx);

                let mut x_f = x.clone();
                unsafe { fortran(&n, &sa, x_f.as_mut_ptr(), &incx) };

                assert_bit_exact(x_rust.get_data(), &x_f, "csrscl", &case);
            }
        }
    }
}

#[test]
fn parity_csrscl() {
    check_csrscl(lapack_rs::csrscl::csrscl, ffi::csrscl_, 1601);
}
#[test]
fn parity_zdrscl() {
    check_csrscl(lapack_rs::csrscl::zdrscl, ffi::zdrscl_, 1602);
}

// ---------------------------------------------------------------------------
// rscl (safe reciprocal scale, same-typed scalar)
// ---------------------------------------------------------------------------

fn check_rscl_real<R: Elem>(
    rust: fn(i32, R, &mut FortranArray<R>, i32),
    fortran: unsafe extern "C" fn(*const i32, *const R, *mut R, *const i32),
    seed: u64,
) {
    let sas: Vec<R> = vec![
        R::from_f64(1e-30),
        R::from_f64(-1e-30),
        R::from_f64(0.5),
        R::from_f64(-3.0),
        R::from_f64(1e30),
    ];
    for &n in &[1i32, 5] {
        for &incx in &[1i32, 2] {
            for &sa in &sas {
                let mut rng = Rng::new(seed);
                let len = (1 + (n - 1) * incx).max(1) as usize;
                let x: Vec<R> = (0..len).map(|_| R::sample(&mut rng)).collect();
                let case = format!("n={n} incx={incx} sa={sa:?}");

                let mut x_rust = FortranArray::new(&x, &[len]);
                rust(n, sa, &mut x_rust, incx);

                let mut x_f = x.clone();
                unsafe { fortran(&n, &sa, x_f.as_mut_ptr(), &incx) };

                assert_bit_exact(x_rust.get_data(), &x_f, "rscl", &case);
            }
        }
    }
}

#[test]
fn parity_srscl() {
    check_rscl_real(lapack_rs::rscl::srscl, ffi::srscl_, 1611);
}
#[test]
fn parity_drscl() {
    check_rscl_real(lapack_rs::rscl::drscl, ffi::drscl_, 1612);
}

fn check_crscl<T: Elem, R: Elem>(
    rust: fn(i32, T, &mut FortranArray<T>, i32),
    fortran: unsafe extern "C" fn(*const i32, *const T, *mut T, *const i32),
    complex_of: fn(R, R) -> T,
    seed: u64,
) {
    // Magnitudes spanning subnormal-ish/tiny, small, normal, large, and
    // near-overflow -- crossed with both signs -- to exercise every branch
    // of the safe complex-reciprocal algorithm (real alpha, purely
    // imaginary alpha at every magnitude regime, and the general case with
    // its nested small-U / large-U / "Infs generated" sub-branches).
    let mags: &[f64] = &[1e-40, 1e-20, 1.0, 1e20, 1e37, 2e38];
    let zero = R::from_f64(0.0);
    let mut alphas: Vec<T> = Vec::new();
    for &m in mags {
        let (mp, mn) = (R::from_f64(m), R::from_f64(-m));
        alphas.push(complex_of(mp, zero));
        alphas.push(complex_of(mn, zero));
        alphas.push(complex_of(zero, mp));
        alphas.push(complex_of(zero, mn));
        for &m2 in mags {
            let m2p = R::from_f64(m2);
            alphas.push(complex_of(mp, m2p));
            alphas.push(complex_of(mn, m2p));
        }
    }
    for &n in &[1i32, 3] {
        for &incx in &[1i32] {
            for &a in &alphas {
                let mut rng = Rng::new(seed);
                let len = (1 + (n - 1) * incx).max(1) as usize;
                let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                let case = format!("n={n} incx={incx} a={a:?}");

                let mut x_rust = FortranArray::new(&x, &[len]);
                rust(n, a, &mut x_rust, incx);

                let mut x_f = x.clone();
                unsafe { fortran(&n, &a, x_f.as_mut_ptr(), &incx) };

                assert_bit_exact(x_rust.get_data(), &x_f, "crscl", &case);
            }
        }
    }
}

#[test]
fn parity_crscl() {
    check_crscl(lapack_rs::rscl::crscl, ffi::crscl_, Complex::new, 1621);
}
#[test]
fn parity_zrscl() {
    check_crscl(lapack_rs::rscl::zrscl, ffi::zrscl_, Complex::new, 1622);
}

// ---------------------------------------------------------------------------
// getf2 (LU factorization with partial pivoting, unblocked)
// ---------------------------------------------------------------------------

type RustGetf2<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<i32>,
) -> lapack_rs::error::Result<i32>;
type FortranGetf2<T> =
    unsafe extern "C" fn(*const i32, *const i32, *mut T, *const i32, *mut i32, *mut i32);

fn check_getf2<T: Elem>(rust: RustGetf2<T>, fortran: FortranGetf2<T>, seed: u64) {
    // (m, n, lda) covering square, m>n, m<n, and a singular case (via a
    // seed whose first column comes out exactly zero after generation).
    for &(m, n, lda) in &[(1, 1, 1), (4, 4, 4), (5, 3, 5), (3, 5, 3), (4, 4, 6)] {
        let mut rng = Rng::new(seed);
        let mut a: Vec<T> = (0..(lda * n) as usize)
            .map(|_| T::sample(&mut rng))
            .collect();
        let case = format!("m={m} n={n} lda={lda}");

        let mn = m.min(n) as usize;
        let mut a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
        let mut ipiv_rust = FortranArray::new(&vec![0i32; mn.max(1)], &[mn.max(1)]);
        let info_rust = rust(m, n, &mut a_rust, lda, &mut ipiv_rust).unwrap();

        let mut ipiv_f = vec![0i32; mn.max(1)];
        let mut info_f = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                a.as_mut_ptr(),
                &lda,
                ipiv_f.as_mut_ptr(),
                &mut info_f,
            );
        }

        assert_bit_exact(a_rust.get_data(), &a, "getf2 (A)", &case);
        assert_eq!(
            ipiv_rust.get_data(),
            &ipiv_f[..],
            "getf2 (IPIV) mismatch for {case}"
        );
        assert_eq!(info_rust, info_f, "getf2 (INFO) mismatch for {case}");
    }

    // A deliberately singular matrix: first column all zero.
    let (m, n, lda) = (4i32, 4i32, 4i32);
    let mut rng = Rng::new(seed.wrapping_add(1));
    let mut a: Vec<T> = (0..(lda * n) as usize)
        .map(|_| T::sample(&mut rng))
        .collect();
    for v in a.iter_mut().take(m as usize) {
        *v = T::zero();
    }
    let mut a_rust = FortranArray::new(&a, &[lda as usize, n as usize]);
    let mut ipiv_rust = FortranArray::new(&vec![0i32; n as usize], &[n as usize]);
    let info_rust = rust(m, n, &mut a_rust, lda, &mut ipiv_rust).unwrap();

    let mut ipiv_f = vec![0i32; n as usize];
    let mut info_f = 0i32;
    unsafe {
        fortran(
            &m,
            &n,
            a.as_mut_ptr(),
            &lda,
            ipiv_f.as_mut_ptr(),
            &mut info_f,
        );
    }
    assert_bit_exact(a_rust.get_data(), &a, "getf2 (A, singular)", "singular");
    assert_eq!(ipiv_rust.get_data(), &ipiv_f[..], "getf2 (IPIV, singular)");
    assert_eq!(info_rust, info_f, "getf2 (INFO, singular)");
}

#[test]
fn parity_sgetf2() {
    check_getf2(lapack_rs::getf2::sgetf2, ffi::sgetf2_, 1631);
}
#[test]
fn parity_dgetf2() {
    check_getf2(lapack_rs::getf2::dgetf2, ffi::dgetf2_, 1632);
}
#[test]
fn parity_cgetf2() {
    check_getf2(lapack_rs::getf2::cgetf2, ffi::cgetf2_, 1633);
}
#[test]
fn parity_zgetf2() {
    check_getf2(lapack_rs::getf2::zgetf2, ffi::zgetf2_, 1634);
}

// ---------------------------------------------------------------------------
// potf2 (Cholesky factorization, unblocked)
// ---------------------------------------------------------------------------

type RustPotf2<T> =
    fn(lapack_rs::options::Uplo, i32, &mut FortranArray<T>, i32) -> lapack_rs::error::Result<i32>;
type FortranPotf2<T> =
    unsafe extern "C" fn(*const i8, *const i32, *mut T, *const i32, *mut i32, usize);

/// A diagonally dominant (hence positive definite) `n x n` matrix, complex
/// Hermitian for complex `T` (real diagonal, `A(j,i) = conj(A(i,j))`).
fn spd_matrix<T: Elem + Scalar>(n: usize, seed: u64) -> Vec<T> {
    let mut rng = Rng::new(seed);
    let mut a = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..i {
            let v = T::sample(&mut rng);
            a[i + j * n] = v;
            a[j + i * n] = v.conjugate();
        }
        a[i + i * n] =
            T::from_f64(n as f64 * 4.0) + T::sample(&mut rng).conjugate() + T::sample(&mut rng);
    }
    a
}

fn check_potf2<T: Elem + Scalar>(rust: RustPotf2<T>, fortran: FortranPotf2<T>, seed: u64) {
    use lapack_rs::options::Uplo;
    for &n in &[1usize, 2, 4, 7] {
        for &uc in &['U', 'L'] {
            let a = spd_matrix::<T>(n, seed);
            let case = format!("n={n} uplo={uc}");

            let mut a_rust = FortranArray::new(&a, &[n, n]);
            let info_rust = rust(
                Uplo::from_char(uc).unwrap(),
                n as i32,
                &mut a_rust,
                n as i32,
            )
            .unwrap();

            let mut a_f = a.clone();
            let mut info_f = 0i32;
            let ucc = uc as i8;
            unsafe {
                fortran(
                    &ucc,
                    &(n as i32),
                    a_f.as_mut_ptr(),
                    &(n as i32),
                    &mut info_f,
                    1,
                );
            }

            assert_bit_exact(a_rust.get_data(), &a_f, "potf2", &case);
            assert_eq!(info_rust, info_f, "potf2 (INFO) mismatch for {case}");
        }
    }

    // A non-positive-definite matrix, to exercise the INFO > 0 path.
    let n = 4usize;
    let mut rng = Rng::new(seed.wrapping_add(1));
    let mut a: Vec<T> = (0..n * n).map(|_| T::sample(&mut rng)).collect();
    // Force A(1,1) itself non-positive so INFO = 1 on the very first step,
    // regardless of Upper/Lower (both read that entry).
    a[0] = T::zero();
    for &uc in &['U', 'L'] {
        let case = format!("n={n} uplo={uc} (non-PD)");
        let mut a_rust = FortranArray::new(&a, &[n, n]);
        let info_rust = rust(
            Uplo::from_char(uc).unwrap(),
            n as i32,
            &mut a_rust,
            n as i32,
        )
        .unwrap();

        let mut a_f = a.clone();
        let mut info_f = 0i32;
        let ucc = uc as i8;
        unsafe {
            fortran(
                &ucc,
                &(n as i32),
                a_f.as_mut_ptr(),
                &(n as i32),
                &mut info_f,
                1,
            );
        }
        assert_bit_exact(a_rust.get_data(), &a_f, "potf2", &case);
        assert_eq!(info_rust, info_f, "potf2 (INFO) mismatch for {case}");
    }
}

#[test]
fn parity_spotf2() {
    check_potf2(lapack_rs::potf2::spotf2, ffi::spotf2_, 1641);
}
#[test]
fn parity_dpotf2() {
    check_potf2(lapack_rs::potf2::dpotf2, ffi::dpotf2_, 1642);
}
#[test]
fn parity_cpotf2() {
    check_potf2(lapack_rs::potf2::cpotf2, ffi::cpotf2_, 1643);
}
#[test]
fn parity_zpotf2() {
    check_potf2(lapack_rs::potf2::zpotf2, ffi::zpotf2_, 1644);
}

// ---------------------------------------------------------------------------
// lamrg (merge two sorted sequences)
// ---------------------------------------------------------------------------

type RustLamrg<T> = fn(i32, i32, &FortranArray<T>, i32, i32, &mut FortranArray<i32>);
type FortranLamrg<T> =
    unsafe extern "C" fn(*const i32, *const i32, *const T, *const i32, *const i32, *mut i32);

fn check_lamrg<T: Elem + PartialOrd>(rust: RustLamrg<T>, fortran: FortranLamrg<T>, seed: u64) {
    for &(n1, n2) in &[(0i32, 0i32), (1, 0), (0, 1), (3, 5), (5, 3), (4, 4), (1, 1)] {
        for &(dtrd1, dtrd2) in &[(1i32, 1i32), (1, -1), (-1, 1), (-1, -1)] {
            let mut rng = Rng::new(seed);
            let mut run1: Vec<T> = (0..n1.max(0) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            let mut run2: Vec<T> = (0..n2.max(0) as usize)
                .map(|_| T::sample(&mut rng))
                .collect();
            run1.sort_by(|a, b| a.partial_cmp(b).unwrap());
            run2.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if dtrd1 < 0 {
                run1.reverse();
            }
            if dtrd2 < 0 {
                run2.reverse();
            }
            let mut a = run1;
            a.extend(run2);
            let len = (n1 + n2).max(1) as usize;
            if a.is_empty() {
                a.push(T::from_f64(0.0));
            }
            let case = format!("n1={n1} n2={n2} dtrd1={dtrd1} dtrd2={dtrd2}");

            let a_rust = FortranArray::new(&a, &[a.len().max(1)]);
            let mut index_rust = FortranArray::new(&vec![0i32; len], &[len]);
            rust(n1, n2, &a_rust, dtrd1, dtrd2, &mut index_rust);

            let mut index_f = vec![0i32; len];
            unsafe {
                fortran(&n1, &n2, a.as_ptr(), &dtrd1, &dtrd2, index_f.as_mut_ptr());
            }

            assert_eq!(
                index_rust.get_data(),
                &index_f[..],
                "lamrg mismatch for {case}"
            );
        }
    }
}

#[test]
fn parity_slamrg() {
    check_lamrg(lapack_rs::lamrg::slamrg, ffi::slamrg_, 1651);
}
#[test]
fn parity_dlamrg() {
    check_lamrg(lapack_rs::lamrg::dlamrg, ffi::dlamrg_, 1652);
}

// ---------------------------------------------------------------------------
// larfg (generate a Householder reflector)
// ---------------------------------------------------------------------------

fn check_larfg_real<T: Elem>(
    rust: fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T),
    fortran: unsafe extern "C" fn(*const i32, *mut T, *mut T, *const i32, *mut T),
    seed: u64,
) {
    let mags: &[f64] = &[0.0, 1e-30, 1e-10, 1.0, 3.0, 1e10, 1e30];
    for &n in &[1i32, 2, 5] {
        for &am in mags {
            for &sign in &[1.0, -1.0] {
                let mut rng = Rng::new(seed);
                let alpha0 = T::from_f64(am * sign);
                let len = (n - 1).max(1) as usize;
                let x0: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
                let case = format!("n={n} alpha={alpha0:?}");

                let mut alpha_r = alpha0;
                let mut x_r = FortranArray::new(&x0, &[len]);
                let mut tau_r = T::from_f64(0.0);
                rust(n, &mut alpha_r, &mut x_r, 1, &mut tau_r);

                let mut alpha_f = alpha0;
                let mut x_f = x0.clone();
                let mut tau_f = T::from_f64(0.0);
                unsafe { fortran(&n, &mut alpha_f, x_f.as_mut_ptr(), &1, &mut tau_f) };

                assert_bit_exact(&[alpha_r], &[alpha_f], "larfg (alpha/beta)", &case);
                assert_bit_exact(&[tau_r], &[tau_f], "larfg (tau)", &case);
                assert_bit_exact(x_r.get_data(), &x_f, "larfg (x/v)", &case);
            }
        }
    }
}

#[test]
fn parity_slarfg() {
    check_larfg_real(lapack_rs::larfg::slarfg, ffi::slarfg_, 1661);
}
#[test]
fn parity_dlarfg() {
    check_larfg_real(lapack_rs::larfg::dlarfg, ffi::dlarfg_, 1662);
}

fn check_larfg_complex<T: Elem, R: Elem>(
    rust: fn(i32, &mut T, &mut FortranArray<T>, i32, &mut T),
    fortran: unsafe extern "C" fn(*const i32, *mut T, *mut T, *const i32, *mut T),
    complex_of: fn(R, R) -> T,
    seed: u64,
) {
    let mags: &[f64] = &[0.0, 1e-30, 1e-10, 1.0, 3.0, 1e10, 1e30];
    let mut alphas: Vec<T> = Vec::new();
    for &ar in mags {
        for &ai in mags {
            alphas.push(complex_of(R::from_f64(ar), R::from_f64(ai)));
        }
    }
    for &n in &[1i32, 2, 5] {
        for &alpha0 in &alphas {
            let mut rng = Rng::new(seed);
            let len = (n - 1).max(1) as usize;
            let x0: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
            let case = format!("n={n} alpha={alpha0:?}");

            let mut alpha_r = alpha0;
            let mut x_r = FortranArray::new(&x0, &[len]);
            let mut tau_r = complex_of(R::from_f64(0.0), R::from_f64(0.0));
            rust(n, &mut alpha_r, &mut x_r, 1, &mut tau_r);

            let mut alpha_f = alpha0;
            let mut x_f = x0.clone();
            let mut tau_f = complex_of(R::from_f64(0.0), R::from_f64(0.0));
            unsafe { fortran(&n, &mut alpha_f, x_f.as_mut_ptr(), &1, &mut tau_f) };

            assert_bit_exact(&[alpha_r], &[alpha_f], "larfg (alpha/beta)", &case);
            assert_bit_exact(&[tau_r], &[tau_f], "larfg (tau)", &case);
            assert_bit_exact(x_r.get_data(), &x_f, "larfg (x/v)", &case);
        }
    }
}

#[test]
fn parity_clarfg() {
    check_larfg_complex(lapack_rs::larfg::clarfg, ffi::clarfg_, Complex::new, 1663);
}
#[test]
fn parity_zlarfg() {
    check_larfg_complex(lapack_rs::larfg::zlarfg, ffi::zlarfg_, Complex::new, 1664);
}

// ---------------------------------------------------------------------------
// ladiv (complex division, robust against overflow/underflow)
// ---------------------------------------------------------------------------

fn check_ladiv_real<R: Elem>(
    rust: fn(R, R, R, R) -> (R, R),
    fortran: unsafe extern "C" fn(*const R, *const R, *const R, *const R, *mut R, *mut R),
    seed: u64,
) {
    let mags: &[f64] = &[1e-200, 1e-30, 1e-10, 1.0, 3.0, 1e10, 1e30, 1e200];
    let mut rng = Rng::new(seed);
    let mut vals: Vec<R> = Vec::new();
    for &m in mags {
        vals.push(R::from_f64(m));
        vals.push(R::from_f64(-m));
    }
    for &a in &vals {
        for &c in &vals {
            let b = R::sample(&mut rng);
            let d = R::sample(&mut rng);
            let case = format!("a={a:?} b={b:?} c={c:?} d={d:?}");

            let (pr, qr) = rust(a, b, c, d);
            let (mut pf, mut qf) = (R::from_f64(0.0), R::from_f64(0.0));
            unsafe { fortran(&a, &b, &c, &d, &mut pf, &mut qf) };

            assert_bit_exact(&[pr, qr], &[pf, qf], "ladiv", &case);
        }
    }
}

#[test]
fn parity_sladiv() {
    check_ladiv_real(lapack_rs::ladiv::sladiv, ffi::sladiv_, 1671);
}
#[test]
fn parity_dladiv() {
    check_ladiv_real(lapack_rs::ladiv::dladiv, ffi::dladiv_, 1672);
}

fn check_ladiv_complex<T: Elem, R: Elem>(
    rust: fn(T, T) -> T,
    fortran: unsafe extern "C" fn(*const T, *const T) -> T,
    complex_of: fn(R, R) -> T,
) {
    let mags: &[f64] = &[1e-200, 1e-30, 1.0, 1e30, 1e200];
    let mut vals: Vec<T> = Vec::new();
    for &mr in mags {
        for &mi in mags {
            vals.push(complex_of(R::from_f64(mr), R::from_f64(mi)));
        }
    }
    for &x in &vals {
        for &y in &vals {
            let case = format!("x={x:?} y={y:?}");
            let zr = rust(x, y);
            let zf = unsafe { fortran(&x, &y) };
            assert_bit_exact(&[zr], &[zf], "ladiv", &case);
        }
    }
}

#[test]
fn parity_cladiv() {
    check_ladiv_complex(lapack_rs::ladiv::cladiv, ffi::cladiv_, Complex::new);
}
#[test]
fn parity_zladiv() {
    check_ladiv_complex(lapack_rs::ladiv::zladiv, ffi::zladiv_, Complex::new);
}

// ---------------------------------------------------------------------------
// larf (apply a Householder reflector)
// ---------------------------------------------------------------------------

type RustLarf<T> = fn(
    lapack_rs::options::Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranLarf<T> = unsafe extern "C" fn(
    *const i8,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    usize,
);

fn check_larf<T: Elem>(rust: RustLarf<T>, fortran: FortranLarf<T>, seed: u64) {
    use lapack_rs::options::Side;
    // (m, n) covering square, m<n, m>n, and 1x1; both sides; both a nonzero
    // tau and tau=0 (a documented no-op); v with a nonzero and an
    // all-zero trailing part (exercises the LASTV scan-back).
    for &(m, n) in &[(1i32, 1i32), (3, 4), (4, 3), (5, 5)] {
        for &side in &[Side::Left, Side::Right] {
            let vlen = if side == Side::Left { m } else { n } as usize;
            for &tau_is_zero in &[false, true] {
                for &trailing_zero in &[false, true] {
                    let mut rng = Rng::new(seed);
                    let mut v: Vec<T> = (0..vlen).map(|_| T::sample(&mut rng)).collect();
                    if trailing_zero && vlen > 1 {
                        let l = v.len();
                        v[l - 1] = T::zero();
                    }
                    let tau = if tau_is_zero {
                        T::zero()
                    } else {
                        T::gen_nonzero(&mut rng)
                    };
                    let c0: Vec<T> = (0..(m * n) as usize).map(|_| T::sample(&mut rng)).collect();
                    let wlen = if side == Side::Left { n } else { m } as usize;
                    let case = format!(
                        "m={m} n={n} side={side:?} tau0={tau_is_zero} trail0={trailing_zero}"
                    );

                    let v_rust = FortranArray::new(&v, &[vlen]);
                    let mut c_rust = FortranArray::new(&c0, &[m as usize, n as usize]);
                    let mut work_rust =
                        FortranArray::new(&vec![T::from_f64(0.0); wlen.max(1)], &[wlen.max(1)]);
                    rust(side, m, n, &v_rust, 1, tau, &mut c_rust, m, &mut work_rust).unwrap();

                    let sc = if side == Side::Left { 'L' } else { 'R' };
                    let scc = sc as i8;
                    let mut c_f = c0.clone();
                    let mut work_f = vec![T::from_f64(0.0); wlen.max(1)];
                    unsafe {
                        fortran(
                            &scc,
                            &m,
                            &n,
                            v.as_ptr(),
                            &1,
                            &tau,
                            c_f.as_mut_ptr(),
                            &m,
                            work_f.as_mut_ptr(),
                            1,
                        );
                    }

                    assert_bit_exact(c_rust.get_data(), &c_f, "larf", &case);
                }
            }
        }
    }
}

#[test]
fn parity_slarf() {
    check_larf(lapack_rs::larf::slarf, ffi::slarf_, 1681);
}
#[test]
fn parity_dlarf() {
    check_larf(lapack_rs::larf::dlarf, ffi::dlarf_, 1682);
}
#[test]
fn parity_clarf() {
    check_larf(lapack_rs::larf::clarf, ffi::clarf_, 1683);
}
#[test]
fn parity_zlarf() {
    check_larf(lapack_rs::larf::zlarf, ffi::zlarf_, 1684);
}

// ---------------------------------------------------------------------------
// rot (apply a plane rotation)
// ---------------------------------------------------------------------------

/// `R` is the real cosine type; for the complex routines it differs from the
/// element type `T`, so both must be threaded through separately.
type RustRot<T, R> = fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, T);
type FortranRot<T, R> = fn(i32, &mut [T], i32, &mut [T], i32, R, T);

fn check_rot<T: Elem, R: Elem>(rust: RustRot<T, R>, fortran: FortranRot<T, R>, seed: u64) {
    for &(n, incx, incy) in XY_CASES {
        // Sweep the boundary values of both scalars: a zero/one cosine and a
        // zero/one sine each hit a distinct term of the update.
        for c_special in [None, Some(R::zero()), Some(R::one())] {
            for s_special in [None, Some(T::zero()), Some(T::one())] {
                let mut rng = Rng::new(seed);
                let (lx, ly) = (vec_len(n, incx), vec_len(n, incy));
                let x: Vec<T> = (0..lx).map(|_| T::sample(&mut rng)).collect();
                let y: Vec<T> = (0..ly).map(|_| T::sample(&mut rng)).collect();
                let c = c_special.unwrap_or_else(|| R::sample(&mut rng));
                let s = s_special.unwrap_or_else(|| T::sample(&mut rng));
                let case = format!("n={n} incx={incx} incy={incy} c={c:?} s={s:?}");

                let mut x_rust = FortranArray::new(&x, &[lx]);
                let mut y_rust = FortranArray::new(&y, &[ly]);
                rust(n, &mut x_rust, incx, &mut y_rust, incy, c, s);

                let mut x_fortran = x.clone();
                let mut y_fortran = y.clone();
                fortran(n, &mut x_fortran, incx, &mut y_fortran, incy, c, s);

                assert_bit_exact(x_rust.get_data(), &x_fortran, "rot x", &case);
                assert_bit_exact(y_rust.get_data(), &y_fortran, "rot y", &case);
            }
        }
    }
}

macro_rules! f_rot {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(n: i32, x: &mut [$t], incx: i32, y: &mut [$t], incy: i32, c: $r, s: $t) {
            unsafe { ffi::$sym(&n, x.as_mut_ptr(), &incx, y.as_mut_ptr(), &incy, &c, &s) }
        }
    };
}
f_rot!(f_srot, srot_, f32, f32);
f_rot!(f_drot, drot_, f64, f64);
f_rot!(f_crot, crot_, Complex<f32>, f32);
f_rot!(f_zrot, zrot_, Complex<f64>, f64);

#[test]
fn parity_srot() {
    check_rot(lapack_rs::blas::rot::srot, f_srot, 1501);
}
#[test]
fn parity_drot() {
    check_rot(lapack_rs::blas::rot::drot, f_drot, 1502);
}
#[test]
fn parity_crot() {
    check_rot(lapack_rs::blas::rot::crot, f_crot, 1503);
}
#[test]
fn parity_zrot() {
    check_rot(lapack_rs::blas::rot::zrot, f_zrot, 1504);
}

// ---------------------------------------------------------------------------
// ilalc / ilalr (index of last non-zero column / row)
// ---------------------------------------------------------------------------

/// Builds a spread of test matrices for a given shape: a dense one, an all-zero
/// one, and a batch with each logical entry independently zeroed at random.
/// The random batch naturally produces trailing-zero columns and rows -- the
/// exact structure these scanners exist to find. Padding rows below `m` are
/// filled but never read by either implementation.
fn ila_matrices<T: Elem>(m: i32, n: i32, lda: i32, seed: u64) -> Vec<Vec<T>> {
    let cap = (lda * n).max(1) as usize;
    let mut out = Vec::new();

    let mut dense_rng = Rng::new(seed ^ 0x0f0f);
    out.push((0..cap).map(|_| T::sample(&mut dense_rng)).collect());
    out.push(vec![T::zero(); cap]);

    let mut rng = Rng::new(seed);
    for _ in 0..24 {
        let mut a: Vec<T> = (0..cap).map(|_| T::sample(&mut rng)).collect();
        if m >= 1 && n >= 1 {
            for j in 1..=n {
                for i in 1..=m {
                    if rng.next_u64() & 1 == 0 {
                        a[((i - 1) + (j - 1) * lda) as usize] = T::zero();
                    }
                }
            }
        }
        out.push(a);
    }
    out
}

type RustIla<T> = fn(i32, i32, &FortranArray<T>, i32) -> i32;
type FortranIla<T> = fn(i32, i32, &[T], i32) -> i32;

fn check_ilalc<T: Elem>(rust: RustIla<T>, fortran: FortranIla<T>, seed: u64) {
    // The fast path reads A(1,N) and A(M,N), so shapes keep m >= 1; the empty
    // case is n == 0, which returns before any access.
    for &(m, n, lda) in &[
        (4, 3, 4),
        (3, 5, 6),
        (1, 1, 1),
        (5, 2, 5),
        (4, 4, 4),
        (6, 4, 6),
        (2, 0, 2),
        (3, 0, 5),
    ] {
        for a in ila_matrices::<T>(m, n, lda, seed) {
            let case = format!("m={m} n={n} lda={lda}");
            let r = rust(
                m,
                n,
                &FortranArray::new(&a, &[lda.max(1) as usize, n.max(1) as usize]),
                lda,
            );
            let f = fortran(m, n, &a, lda);
            assert_eq!(r, f, "ilalc index mismatch for {case}");
        }
    }
}

fn check_ilalr<T: Elem>(rust: RustIla<T>, fortran: FortranIla<T>, seed: u64) {
    // The fast path reads A(M,1) and A(M,N), so shapes keep n >= 1; the empty
    // case is m == 0, which returns before any access.
    for &(m, n, lda) in &[
        (4, 3, 4),
        (3, 5, 6),
        (1, 1, 1),
        (5, 2, 5),
        (4, 4, 4),
        (6, 4, 6),
        (0, 3, 1),
        (0, 2, 4),
    ] {
        for a in ila_matrices::<T>(m, n, lda, seed) {
            let case = format!("m={m} n={n} lda={lda}");
            let r = rust(
                m,
                n,
                &FortranArray::new(&a, &[lda.max(1) as usize, n.max(1) as usize]),
                lda,
            );
            let f = fortran(m, n, &a, lda);
            assert_eq!(r, f, "ilalr index mismatch for {case}");
        }
    }
}

macro_rules! f_ila {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(m: i32, n: i32, a: &[$t], lda: i32) -> i32 {
            unsafe { ffi::$sym(&m, &n, a.as_ptr(), &lda) }
        }
    };
}
f_ila!(f_ilaslc, ilaslc_, f32);
f_ila!(f_iladlc, iladlc_, f64);
f_ila!(f_ilaclc, ilaclc_, Complex<f32>);
f_ila!(f_ilazlc, ilazlc_, Complex<f64>);
f_ila!(f_ilaslr, ilaslr_, f32);
f_ila!(f_iladlr, iladlr_, f64);
f_ila!(f_ilaclr, ilaclr_, Complex<f32>);
f_ila!(f_ilazlr, ilazlr_, Complex<f64>);

#[test]
fn parity_ilaslc() {
    check_ilalc(lapack_rs::ilalc::ilaslc, f_ilaslc, 1601);
}
#[test]
fn parity_iladlc() {
    check_ilalc(lapack_rs::ilalc::iladlc, f_iladlc, 1602);
}
#[test]
fn parity_ilaclc() {
    check_ilalc(lapack_rs::ilalc::ilaclc, f_ilaclc, 1603);
}
#[test]
fn parity_ilazlc() {
    check_ilalc(lapack_rs::ilalc::ilazlc, f_ilazlc, 1604);
}
#[test]
fn parity_ilaslr() {
    check_ilalr(lapack_rs::ilalr::ilaslr, f_ilaslr, 1701);
}
#[test]
fn parity_iladlr() {
    check_ilalr(lapack_rs::ilalr::iladlr, f_iladlr, 1702);
}
#[test]
fn parity_ilaclr() {
    check_ilalr(lapack_rs::ilalr::ilaclr, f_ilaclr, 1703);
}
#[test]
fn parity_ilazlr() {
    check_ilalr(lapack_rs::ilalr::ilazlr, f_ilazlr, 1704);
}

// ---------------------------------------------------------------------------
// lartg (generate a plane rotation) -- real precisions only
// ---------------------------------------------------------------------------

/// Sweeps `(f, g)` across every branch: a zero component, both components in
/// the safe range, and values below `rtmin` or above `rtmax` that force the
/// rescaling branch. Sign combinations exercise the `sign(d, f)` handling.
fn check_lartg<T: Elem + num::traits::Float>(
    rust: fn(T, T, &mut T, &mut T, &mut T),
    fortran: unsafe extern "C" fn(*const T, *const T, *mut T, *mut T, *mut T),
    vals: &[T],
) {
    for &f in vals {
        for &g in vals {
            let (mut cr, mut sr, mut rr) = (T::zero(), T::zero(), T::zero());
            rust(f, g, &mut cr, &mut sr, &mut rr);

            let (mut cf, mut sf, mut rf) = (T::zero(), T::zero(), T::zero());
            unsafe { fortran(&f, &g, &mut cf, &mut sf, &mut rf) };

            let case = format!("f={f:?} g={g:?}");
            assert_bit_exact(&[cr, sr, rr], &[cf, sf, rf], "lartg (c, s, r)", &case);
        }
    }
}

#[test]
fn parity_slartg() {
    let vals: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -4.0,
        0.5,
        -0.25,
        1e-10,
        -1e-10,
        1e10,
        -1e10,
        1e-30,
        1e30,
        -1e30,
        F32_TSML,
        F32_TBIG,
        f32::MIN_POSITIVE,
    ];
    check_lartg(lapack_rs::lartg::slartg, ffi::slartg_, vals);
}

#[test]
fn parity_dlartg() {
    let vals: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        -4.0,
        0.5,
        -0.25,
        1e-100,
        -1e-100,
        1e100,
        -1e100,
        1e-300,
        1e300,
        -1e300,
        F64_TSML,
        F64_TBIG,
        f64::MIN_POSITIVE,
    ];
    check_lartg(lapack_rs::lartg::dlartg, ffi::dlartg_, vals);
}

/// The complex generator: `c` is real while `f`, `g`, `r`, `s` are complex. The
/// value list mixes in-range, tiny, huge, purely-real, purely-imaginary and
/// wildly-different-scale-parts values so every branch — including the
/// independent per-operand rescaling — is exercised across the `f x g` grid.
fn check_clartg<T: Elem, C: Elem>(
    rust: fn(C, C, &mut T, &mut C, &mut C),
    fortran: unsafe extern "C" fn(*const C, *const C, *mut T, *mut C, *mut C),
    vals: &[C],
) {
    for &f in vals {
        for &g in vals {
            let (mut cr, mut sr, mut rr) = (T::zero(), C::zero(), C::zero());
            rust(f, g, &mut cr, &mut sr, &mut rr);

            let (mut cf, mut sf, mut rf) = (T::zero(), C::zero(), C::zero());
            unsafe { fortran(&f, &g, &mut cf, &mut sf, &mut rf) };

            let case = format!("f={f:?} g={g:?}");
            assert_bit_exact(&[cr], &[cf], "clartg c", &case);
            assert_bit_exact(&[sr, rr], &[sf, rf], "clartg (s, r)", &case);
        }
    }
}

#[test]
fn parity_clartg() {
    let vals: &[Complex<f32>] = &[
        Complex::new(0.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(1.0, 1.0),
        Complex::new(3.0, -4.0),
        Complex::new(-3.0, 4.0),
        Complex::new(0.5, -0.25),
        Complex::new(1e-10, 2e-10),
        Complex::new(1e10, -3e10),
        Complex::new(1e-30, 1e-30),
        Complex::new(1e30, 1e30),
        Complex::new(1e-30, 3.0),
        Complex::new(1e20, 1e-20),
        Complex::new(F32_TSML, F32_TBIG),
    ];
    check_clartg(lapack_rs::lartg::clartg, ffi::clartg_, vals);
}

#[test]
fn parity_zlartg() {
    let vals: &[Complex<f64>] = &[
        Complex::new(0.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(1.0, 1.0),
        Complex::new(3.0, -4.0),
        Complex::new(-3.0, 4.0),
        Complex::new(0.5, -0.25),
        Complex::new(1e-100, 2e-100),
        Complex::new(1e100, -3e100),
        Complex::new(1e-300, 1e-300),
        Complex::new(1e300, 1e300),
        Complex::new(1e-300, 3.0),
        Complex::new(1e200, 1e-200),
        Complex::new(F64_TSML, F64_TBIG),
    ];
    check_clartg(lapack_rs::lartg::zlartg, ffi::zlartg_, vals);
}

// ---------------------------------------------------------------------------
// sum1 / imax1 (complex-vector reductions)
// ---------------------------------------------------------------------------

/// Strides are kept positive: the reference walks from index 1 with step
/// `incx` and does not fold negative strides to a start offset.
const SUM1_STRIDE_CASES: &[(i32, i32)] = &[
    (5, 1),
    (5, 2),
    (5, 3),
    (1, 1),
    (3, 2),
    (0, 1),
    (6, 1),
    (4, 2),
];

type RustSum1<T, R> = fn(i32, &FortranArray<T>, i32) -> R;
type FortranSum1<T, R> = fn(i32, &[T], i32) -> R;

fn check_sum1<T: Elem, R: Elem>(rust: RustSum1<T, R>, fortran: FortranSum1<T, R>, seed: u64) {
    for &(n, incx) in SUM1_STRIDE_CASES {
        let mut rng = Rng::new(seed);
        let len = vec_len(n, incx);
        let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx}");

        let r = rust(n, &FortranArray::new(&x, &[len]), incx);
        let f = fortran(n, &x, incx);
        assert_bit_exact(&[r], &[f], "sum1", &case);
    }
}

macro_rules! f_sum1 {
    ($name:ident, $sym:ident, $t:ty, $r:ty) => {
        fn $name(n: i32, cx: &[$t], incx: i32) -> $r {
            unsafe { ffi::$sym(&n, cx.as_ptr(), &incx) }
        }
    };
}
f_sum1!(f_scsum1, scsum1_, Complex<f32>, f32);
f_sum1!(f_dzsum1, dzsum1_, Complex<f64>, f64);

#[test]
fn parity_scsum1() {
    check_sum1(lapack_rs::sum1::scsum1, f_scsum1, 1801);
}
#[test]
fn parity_dzsum1() {
    check_sum1(lapack_rs::sum1::dzsum1, f_dzsum1, 1802);
}

type RustImax1<T> = fn(i32, &FortranArray<T>, i32) -> i32;
type FortranImax1<T> = fn(i32, &[T], i32) -> i32;

fn check_imax1<T: Elem>(rust: RustImax1<T>, fortran: FortranImax1<T>, seed: u64) {
    // Includes non-positive strides, which must return 0 without reading.
    let cases: &[(i32, i32)] = &[
        (5, 1),
        (5, 2),
        (5, 3),
        (1, 1),
        (3, 2),
        (0, 1),
        (6, 1),
        (2, 1),
        (5, 0),
        (3, -1),
    ];
    for &(n, incx) in cases {
        let mut rng = Rng::new(seed);
        let len = vec_len(n, incx);
        let x: Vec<T> = (0..len).map(|_| T::sample(&mut rng)).collect();
        let case = format!("n={n} incx={incx}");

        let r = rust(n, &FortranArray::new(&x, &[len]), incx);
        let f = fortran(n, &x, incx);
        assert_eq!(r, f, "imax1 index mismatch for {case}");
    }
}

macro_rules! f_imax1 {
    ($name:ident, $sym:ident, $t:ty) => {
        fn $name(n: i32, cx: &[$t], incx: i32) -> i32 {
            unsafe { ffi::$sym(&n, cx.as_ptr(), &incx) }
        }
    };
}
f_imax1!(f_icmax1, icmax1_, Complex<f32>);
f_imax1!(f_izmax1, izmax1_, Complex<f64>);

#[test]
fn parity_icmax1() {
    check_imax1(lapack_rs::imax1::icmax1, f_icmax1, 1901);
}
#[test]
fn parity_izmax1() {
    check_imax1(lapack_rs::imax1::izmax1, f_izmax1, 1902);
}

// ---------------------------------------------------------------------------
// lae2 / las2 (real 2x2 eigenvalues / singular values): 3 inputs, 2 outputs
// ---------------------------------------------------------------------------

/// Shared harness for the `(x, y, z) -> (out1, out2)` real kernels. Both `lae2`
/// (eigenvalues of `[[a,b],[b,c]]`) and `las2` (singular values of
/// `[[f,g],[0,h]]`) have this shape.
fn check_3in2out<T: Elem + num::traits::Float>(
    rust: fn(T, T, T, &mut T, &mut T),
    fortran: unsafe extern "C" fn(*const T, *const T, *const T, *mut T, *mut T),
    vals: &[T],
    what: &str,
) {
    for &x in vals {
        for &y in vals {
            for &z in vals {
                let (mut o1, mut o2) = (T::zero(), T::zero());
                rust(x, y, z, &mut o1, &mut o2);
                let (mut f1, mut f2) = (T::zero(), T::zero());
                unsafe { fortran(&x, &y, &z, &mut f1, &mut f2) };
                let case = format!("x={x:?} y={y:?} z={z:?}");
                assert_bit_exact(&[o1, o2], &[f1, f2], what, &case);
            }
        }
    }
}

const F32_2X2_VALS: &[f32] = &[
    0.0, -0.0, 1.0, -1.0, 2.0, -3.0, 0.5, 1e-18, 1e18, F32_TSML, F32_TBIG,
];
const F64_2X2_VALS: &[f64] = &[
    0.0, -0.0, 1.0, -1.0, 2.0, -3.0, 0.5, 1e-150, 1e150, F64_TSML, F64_TBIG,
];

#[test]
fn parity_slae2() {
    check_3in2out(
        lapack_rs::lae2::slae2,
        ffi::slae2_,
        F32_2X2_VALS,
        "slae2 (rt1, rt2)",
    );
}
#[test]
fn parity_dlae2() {
    check_3in2out(
        lapack_rs::lae2::dlae2,
        ffi::dlae2_,
        F64_2X2_VALS,
        "dlae2 (rt1, rt2)",
    );
}
#[test]
fn parity_slas2() {
    check_3in2out(
        lapack_rs::las2::slas2,
        ffi::slas2_,
        F32_2X2_VALS,
        "slas2 (ssmin, ssmax)",
    );
}
#[test]
fn parity_dlas2() {
    check_3in2out(
        lapack_rs::las2::dlas2,
        ffi::dlas2_,
        F64_2X2_VALS,
        "dlas2 (ssmin, ssmax)",
    );
}

// ---------------------------------------------------------------------------
// lasv2 (full 2x2 SVD with left/right rotations): 3 inputs, 6 outputs
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
fn check_lasv2<T: Elem + num::traits::Float>(
    rust: fn(T, T, T, &mut T, &mut T, &mut T, &mut T, &mut T, &mut T),
    fortran: unsafe extern "C" fn(
        *const T,
        *const T,
        *const T,
        *mut T,
        *mut T,
        *mut T,
        *mut T,
        *mut T,
        *mut T,
    ),
    vals: &[T],
    what: &str,
) {
    let z = T::zero();
    for &f in vals {
        for &g in vals {
            for &h in vals {
                let (mut mn, mut mx, mut sr, mut cr, mut sl, mut cl) = (z, z, z, z, z, z);
                rust(
                    f, g, h, &mut mn, &mut mx, &mut sr, &mut cr, &mut sl, &mut cl,
                );
                let (mut fmn, mut fmx, mut fsr, mut fcr, mut fsl, mut fcl) = (z, z, z, z, z, z);
                unsafe {
                    fortran(
                        &f, &g, &h, &mut fmn, &mut fmx, &mut fsr, &mut fcr, &mut fsl, &mut fcl,
                    );
                }
                let case = format!("f={f:?} g={g:?} h={h:?}");
                assert_bit_exact(
                    &[mn, mx, sr, cr, sl, cl],
                    &[fmn, fmx, fsr, fcr, fsl, fcl],
                    what,
                    &case,
                );
            }
        }
    }
}

#[test]
fn parity_slasv2() {
    check_lasv2(
        lapack_rs::lasv2::slasv2,
        ffi::slasv2_,
        F32_2X2_VALS,
        "slasv2 (ssmin,ssmax,snr,csr,snl,csl)",
    );
}
#[test]
fn parity_dlasv2() {
    check_lasv2(
        lapack_rs::lasv2::dlasv2,
        ffi::dlasv2_,
        F64_2X2_VALS,
        "dlasv2 (ssmin,ssmax,snr,csr,snl,csl)",
    );
}

// ---------------------------------------------------------------------------
// lartgp (sign-controlled Givens generator): 2 inputs, 3 outputs
// ---------------------------------------------------------------------------

fn check_lartgp<T: Elem + num::traits::Float>(
    rust: fn(T, T, &mut T, &mut T, &mut T),
    fortran: unsafe extern "C" fn(*const T, *const T, *mut T, *mut T, *mut T),
    vals: &[T],
    what: &str,
) {
    let z = T::zero();
    for &f in vals {
        for &g in vals {
            let (mut cs, mut sn, mut r) = (z, z, z);
            rust(f, g, &mut cs, &mut sn, &mut r);
            let (mut fcs, mut fsn, mut fr) = (z, z, z);
            unsafe { fortran(&f, &g, &mut fcs, &mut fsn, &mut fr) };
            let case = format!("f={f:?} g={g:?}");
            assert_bit_exact(&[cs, sn, r], &[fcs, fsn, fr], what, &case);
        }
    }
}

#[test]
fn parity_slartgp() {
    check_lartgp(
        lapack_rs::lartgp::slartgp,
        ffi::slartgp_,
        F32_2X2_VALS,
        "slartgp (cs, sn, r)",
    );
}
#[test]
fn parity_dlartgp() {
    check_lartgp(
        lapack_rs::lartgp::dlartgp,
        ffi::dlartgp_,
        F64_2X2_VALS,
        "dlartgp (cs, sn, r)",
    );
}

// ---------------------------------------------------------------------------
// lartgs (bidiagonal-SVD bulge rotation): 3 inputs, 2 outputs
// ---------------------------------------------------------------------------

fn check_lartgs<T: Elem + num::traits::Float>(
    rust: fn(T, T, T, &mut T, &mut T),
    fortran: unsafe extern "C" fn(*const T, *const T, *const T, *mut T, *mut T),
    vals: &[T],
    what: &str,
) {
    let z = T::zero();
    for &x in vals {
        for &y in vals {
            for &sigma in vals {
                // SIGMA is a shift, conventionally non-negative.
                if sigma < z {
                    continue;
                }
                let (mut cs, mut sn) = (z, z);
                rust(x, y, sigma, &mut cs, &mut sn);
                let (mut fcs, mut fsn) = (z, z);
                unsafe { fortran(&x, &y, &sigma, &mut fcs, &mut fsn) };
                let case = format!("x={x:?} y={y:?} sigma={sigma:?}");
                assert_bit_exact(&[cs, sn], &[fcs, fsn], what, &case);
            }
        }
    }
}

#[test]
fn parity_slartgs() {
    check_lartgs(
        lapack_rs::lartgs::slartgs,
        ffi::slartgs_,
        F32_2X2_VALS,
        "slartgs (cs, sn)",
    );
}
#[test]
fn parity_dlartgs() {
    check_lartgs(
        lapack_rs::lartgs::dlartgs,
        ffi::dlartgs_,
        F64_2X2_VALS,
        "dlartgs (cs, sn)",
    );
}

// ---------------------------------------------------------------------------
// laev2 (2x2 eigendecomposition with rotation)
// ---------------------------------------------------------------------------

fn check_laev2_real<T: Elem + num::traits::Float>(
    rust: fn(T, T, T, &mut T, &mut T, &mut T, &mut T),
    fortran: unsafe extern "C" fn(*const T, *const T, *const T, *mut T, *mut T, *mut T, *mut T),
    vals: &[T],
) {
    for &a in vals {
        for &b in vals {
            for &c in vals {
                let (mut r1, mut r2, mut c1, mut s1) = (T::zero(), T::zero(), T::zero(), T::zero());
                rust(a, b, c, &mut r1, &mut r2, &mut c1, &mut s1);
                let (mut f1, mut f2, mut fc, mut fs) = (T::zero(), T::zero(), T::zero(), T::zero());
                unsafe { fortran(&a, &b, &c, &mut f1, &mut f2, &mut fc, &mut fs) };
                let case = format!("a={a:?} b={b:?} c={c:?}");
                assert_bit_exact(
                    &[r1, r2, c1, s1],
                    &[f1, f2, fc, fs],
                    "laev2 (rt1,rt2,cs1,sn1)",
                    &case,
                );
            }
        }
    }
}

#[test]
fn parity_slaev2() {
    check_laev2_real(lapack_rs::laev2::slaev2, ffi::slaev2_, F32_2X2_VALS);
}
#[test]
fn parity_dlaev2() {
    check_laev2_real(lapack_rs::laev2::dlaev2, ffi::dlaev2_, F64_2X2_VALS);
}

#[allow(clippy::type_complexity)]
fn check_laev2_complex<T: Elem, C: Elem>(
    rust: fn(C, C, C, &mut T, &mut T, &mut T, &mut C),
    fortran: unsafe extern "C" fn(*const C, *const C, *const C, *mut T, *mut T, *mut T, *mut C),
    vals: &[C],
) {
    for &a in vals {
        for &b in vals {
            for &c in vals {
                let (mut r1, mut r2, mut c1) = (T::zero(), T::zero(), T::zero());
                let mut s1 = C::zero();
                rust(a, b, c, &mut r1, &mut r2, &mut c1, &mut s1);
                let (mut f1, mut f2, mut fc) = (T::zero(), T::zero(), T::zero());
                let mut fs = C::zero();
                unsafe { fortran(&a, &b, &c, &mut f1, &mut f2, &mut fc, &mut fs) };
                let case = format!("a={a:?} b={b:?} c={c:?}");
                assert_bit_exact(&[r1, r2, c1], &[f1, f2, fc], "laev2 c (rt1,rt2,cs1)", &case);
                assert_bit_exact(&[s1], &[fs], "laev2 c (sn1)", &case);
            }
        }
    }
}

#[test]
fn parity_claev2() {
    let vals: &[Complex<f32>] = &[
        Complex::new(0.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(1.0, -1.0),
        Complex::new(3.0, -4.0),
        Complex::new(1e-18, 2e-18),
        Complex::new(1e18, 1e18),
    ];
    check_laev2_complex(lapack_rs::laev2::claev2, ffi::claev2_, vals);
}
#[test]
fn parity_zlaev2() {
    let vals: &[Complex<f64>] = &[
        Complex::new(0.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(1.0, -1.0),
        Complex::new(3.0, -4.0),
        Complex::new(1e-150, 2e-150),
        Complex::new(1e150, 1e150),
    ];
    check_laev2_complex(lapack_rs::laev2::zlaev2, ffi::zlaev2_, vals);
}

// ---------------------------------------------------------------------------
// larft_lvl2 (build the triangular factor of a block reflector, Level 2)
// ---------------------------------------------------------------------------

type RustLarftLvl2<T> = fn(
    lapack_rs::options::Direct,
    lapack_rs::options::Storev,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
type FortranLarftLvl2<T> = unsafe extern "C" fn(
    *const i8,
    *const i8,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    usize,
    usize,
);

/// (n, k, extra leading-dimension padding for v, extra padding for t) —
/// covering a 1x1 edge case, the reference doxygen's own n=5/k=3 worked
/// example, the k=n edge case, and a case with `ldv`/`ldt` genuinely larger
/// than the referenced extent (to catch a wrong stride).
const LARFT_LVL2_SHAPES: &[(i32, i32, i32, i32)] =
    &[(1, 1, 0, 0), (5, 3, 0, 0), (5, 5, 0, 0), (7, 4, 2, 3)];

#[allow(clippy::too_many_lines)]
fn check_larft_lvl2<T: Elem>(rust: RustLarftLvl2<T>, fortran: FortranLarftLvl2<T>, seed: u64) {
    use lapack_rs::options::{Direct, Storev};

    for &(n, k, ldv_extra, ldt_extra) in LARFT_LVL2_SHAPES {
        for &direct in &[Direct::Forward, Direct::Backward] {
            for &storev in &[Storev::Columnwise, Storev::Rowwise] {
                for &zero_tau_idx in &[None, Some(k / 2)] {
                    for &trim in &[false, true] {
                        let mut rng = Rng::new(seed);
                        let ldv = if storev == Storev::Columnwise {
                            n + ldv_extra
                        } else {
                            k + ldv_extra
                        };
                        let vcols = if storev == Storev::Columnwise { k } else { n };
                        let ldt = k + ldt_extra;

                        let mut v: Vec<T> = (0..(ldv * vcols) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let mut tau: Vec<T> =
                            (0..k as usize).map(|_| T::gen_nonzero(&mut rng)).collect();
                        if let Some(idx) = zero_tau_idx
                            && (idx as usize) < tau.len()
                        {
                            tau[idx as usize] = T::zero();
                        }

                        // Deliberately zero a random-length prefix/suffix of
                        // each reflector's trimmable region (the trailing
                        // part for Forward, the leading part for Backward) so
                        // the LASTV/PREVLASTV scan-back is actually exercised
                        // rather than always landing on the last entry.
                        if trim {
                            let vidx = |row: i32, col: i32| (col * ldv + row) as usize;
                            for ii in 0..k {
                                let i1 = ii + 1; // 1-based I
                                let region: Vec<i32> = match direct {
                                    Direct::Forward => ((i1 + 1)..=n).collect(),
                                    Direct::Backward => (1..=(i1 - 1)).collect(),
                                };
                                if region.is_empty() {
                                    continue;
                                }
                                // Capped below `region.len()`: always leave the
                                // search's last-resort (boundary) entry
                                // nonzero, so `LASTV` is always actually
                                // found rather than landing on the
                                // reference's "not found" sentinel. That
                                // sentinel path coincides with a genuine
                                // latent fragility in the reference itself
                                // (an uninitialized/carried-over `LASTV` when
                                // a later reflector's search range is empty)
                                // that isn't this crate's to reproduce.
                                let cut = (rng.next_u64() as usize) % region.len();
                                let zeroed: &[i32] = match direct {
                                    Direct::Forward => &region[region.len() - cut..],
                                    Direct::Backward => &region[..cut],
                                };
                                for &r1 in zeroed {
                                    match storev {
                                        Storev::Columnwise => v[vidx(r1 - 1, ii)] = T::zero(),
                                        Storev::Rowwise => v[vidx(ii, r1 - 1)] = T::zero(),
                                    }
                                }
                            }
                        }

                        let t0: Vec<T> = (0..(ldt * k) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();

                        let case = format!(
                            "n={n} k={k} ldv={ldv} ldt={ldt} direct={direct:?} storev={storev:?} zero_tau={zero_tau_idx:?} trim={trim}"
                        );
                        let v_rust = FortranArray::new(&v, &[ldv as usize, vcols as usize]);
                        let tau_rust = FortranArray::new(&tau, &[k as usize]);
                        let mut t_rust = FortranArray::new(&t0, &[ldt as usize, k as usize]);
                        rust(
                            direct,
                            storev,
                            n,
                            k,
                            &v_rust,
                            ldv,
                            &tau_rust,
                            &mut t_rust,
                            ldt,
                        )
                        .unwrap();

                        let dc = direct.to_char() as i8;
                        let sc = storev.to_char() as i8;
                        let mut t_f = t0.clone();
                        unsafe {
                            fortran(
                                &dc,
                                &sc,
                                &n,
                                &k,
                                v.as_ptr(),
                                &ldv,
                                tau.as_ptr(),
                                t_f.as_mut_ptr(),
                                &ldt,
                                1,
                                1,
                            );
                        }

                        assert_bit_exact(t_rust.get_data(), &t_f, "larft_lvl2", &case);
                    }
                }
            }
        }
    }
}

#[test]
fn parity_slarft_lvl2() {
    check_larft_lvl2(lapack_rs::larft_lvl2::slarft_lvl2, ffi::slarft_lvl2_, 1691);
}
#[test]
fn parity_dlarft_lvl2() {
    check_larft_lvl2(lapack_rs::larft_lvl2::dlarft_lvl2, ffi::dlarft_lvl2_, 1692);
}
#[test]
fn parity_clarft_lvl2() {
    check_larft_lvl2(lapack_rs::larft_lvl2::clarft_lvl2, ffi::clarft_lvl2_, 1693);
}
#[test]
fn parity_zlarft_lvl2() {
    check_larft_lvl2(lapack_rs::larft_lvl2::zlarft_lvl2, ffi::zlarft_lvl2_, 1694);
}

// ---------------------------------------------------------------------------
// larf1f (apply a Householder reflector, v(1) = 1 implicit/unstored)
// ---------------------------------------------------------------------------

type RustLarf1f<T> = fn(
    lapack_rs::options::Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranLarf1f<T> = unsafe extern "C" fn(
    *const i8,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    usize,
);

fn check_larf1f<T: Elem>(rust: RustLarf1f<T>, fortran: FortranLarf1f<T>, seed: u64) {
    use lapack_rs::options::Side;
    // (m, n) covering square, m<n, m>n, and 1x1; both sides; an extra `ldc`
    // padding row; a nonzero and an all-zero `v` tail (exercising the
    // reference's `LASTV.EQ.1` fast path, which skips `GEMV`/`GER`
    // entirely); tau = 0 (documented no-op).
    for &(m, n) in &[(1i32, 1i32), (3, 4), (4, 3), (5, 5)] {
        for &ldc_extra in &[0i32, 2] {
            let ldc = m + ldc_extra;
            for &side in &[Side::Left, Side::Right] {
                let vlen = if side == Side::Left { m } else { n } as usize;
                for &tau_is_zero in &[false, true] {
                    for &all_zero_tail in &[false, true] {
                        let mut rng = Rng::new(seed);
                        // v[0] (V(1), the implicit/unstored leading 1) is a
                        // distinctive sentinel: the routine must never read
                        // it, so if it accidentally did, this value would
                        // corrupt the result and the parity check would catch it.
                        let mut v: Vec<T> = vec![T::from_f64(12345.0)];
                        v.extend((1..vlen.max(1)).map(|_| T::sample(&mut rng)));
                        if vlen < 1 {
                            v.push(T::zero());
                        }
                        if all_zero_tail {
                            for x in v.iter_mut().skip(1) {
                                *x = T::zero();
                            }
                        }
                        let tau = if tau_is_zero {
                            T::zero()
                        } else {
                            T::gen_nonzero(&mut rng)
                        };
                        let c0: Vec<T> = (0..(ldc * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let wlen = if side == Side::Left { n } else { m } as usize;
                        let case = format!(
                            "m={m} n={n} ldc={ldc} side={side:?} tau0={tau_is_zero} alltail0={all_zero_tail}"
                        );

                        let v_rust = FortranArray::new(&v, &[v.len()]);
                        let mut c_rust = FortranArray::new(&c0, &[ldc as usize, n as usize]);
                        let mut work_rust =
                            FortranArray::new(&vec![T::from_f64(0.0); wlen.max(1)], &[wlen.max(1)]);
                        rust(
                            side,
                            m,
                            n,
                            &v_rust,
                            1,
                            tau,
                            &mut c_rust,
                            ldc,
                            &mut work_rust,
                        )
                        .unwrap();

                        let sc = if side == Side::Left { 'L' } else { 'R' };
                        let scc = sc as i8;
                        let mut c_f = c0.clone();
                        let mut work_f = vec![T::from_f64(0.0); wlen.max(1)];
                        unsafe {
                            fortran(
                                &scc,
                                &m,
                                &n,
                                v.as_ptr(),
                                &1,
                                &tau,
                                c_f.as_mut_ptr(),
                                &ldc,
                                work_f.as_mut_ptr(),
                                1,
                            );
                        }

                        assert_bit_exact(c_rust.get_data(), &c_f, "larf1f", &case);
                    }
                }
            }
        }
    }
}

#[test]
fn parity_slarf1f() {
    check_larf1f(lapack_rs::larf1f::slarf1f, ffi::slarf1f_, 1711);
}
#[test]
fn parity_dlarf1f() {
    check_larf1f(lapack_rs::larf1f::dlarf1f, ffi::dlarf1f_, 1712);
}
#[test]
fn parity_clarf1f() {
    check_larf1f(lapack_rs::larf1f::clarf1f, ffi::clarf1f_, 1713);
}
#[test]
fn parity_zlarf1f() {
    check_larf1f(lapack_rs::larf1f::zlarf1f, ffi::zlarf1f_, 1714);
}

// ---------------------------------------------------------------------------
// larf1l (apply a Householder reflector, v(lastv) = 1 implicit/unstored)
// ---------------------------------------------------------------------------

type RustLarf1l<T> = fn(
    lapack_rs::options::Side,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    T,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranLarf1l<T> = unsafe extern "C" fn(
    *const i8,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    usize,
);

fn check_larf1l<T: Elem>(rust: RustLarf1l<T>, fortran: FortranLarf1l<T>, seed: u64) {
    use lapack_rs::options::Side;
    // (m, n) covering square, m<n, m>n, and 1x1; both sides; an extra `ldc`
    // padding row; a nonzero and an all-zero leading run (exercising the
    // reference's `LASTV.EQ.FIRSTV` fast path — which for `side = Right` is
    // exactly where the real and complex references disagree on which
    // column gets scaled, see `larf1l`'s module docs); tau = 0.
    for &(m, n) in &[(1i32, 1i32), (3, 4), (4, 3), (5, 5)] {
        for &ldc_extra in &[0i32, 2] {
            let ldc = m + ldc_extra;
            for &side in &[Side::Left, Side::Right] {
                let vlen = if side == Side::Left { m } else { n } as usize;
                for &tau_is_zero in &[false, true] {
                    for &all_zero_leading in &[false, true] {
                        let mut rng = Rng::new(seed);
                        // v's last entry (V(lastv), the implicit/unstored
                        // trailing 1) is a distinctive sentinel the routine
                        // must never read.
                        let mut v: Vec<T> = (0..vlen.max(1).saturating_sub(1))
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        v.push(T::from_f64(12345.0));
                        if all_zero_leading && vlen > 1 {
                            let l = v.len();
                            for x in &mut v[..l - 1] {
                                *x = T::zero();
                            }
                        }
                        let tau = if tau_is_zero {
                            T::zero()
                        } else {
                            T::gen_nonzero(&mut rng)
                        };
                        let c0: Vec<T> = (0..(ldc * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let wlen = if side == Side::Left { n } else { m } as usize;
                        let case = format!(
                            "m={m} n={n} ldc={ldc} side={side:?} tau0={tau_is_zero} allleading0={all_zero_leading}"
                        );

                        let v_rust = FortranArray::new(&v, &[v.len()]);
                        let mut c_rust = FortranArray::new(&c0, &[ldc as usize, n as usize]);
                        let mut work_rust =
                            FortranArray::new(&vec![T::from_f64(0.0); wlen.max(1)], &[wlen.max(1)]);
                        rust(
                            side,
                            m,
                            n,
                            &v_rust,
                            1,
                            tau,
                            &mut c_rust,
                            ldc,
                            &mut work_rust,
                        )
                        .unwrap();

                        let sc = if side == Side::Left { 'L' } else { 'R' };
                        let scc = sc as i8;
                        let mut c_f = c0.clone();
                        let mut work_f = vec![T::from_f64(0.0); wlen.max(1)];
                        unsafe {
                            fortran(
                                &scc,
                                &m,
                                &n,
                                v.as_ptr(),
                                &1,
                                &tau,
                                c_f.as_mut_ptr(),
                                &ldc,
                                work_f.as_mut_ptr(),
                                1,
                            );
                        }

                        assert_bit_exact(c_rust.get_data(), &c_f, "larf1l", &case);
                    }
                }
            }
        }
    }
}

#[test]
fn parity_slarf1l() {
    check_larf1l(lapack_rs::larf1l::slarf1l, ffi::slarf1l_, 1721);
}
#[test]
fn parity_dlarf1l() {
    check_larf1l(lapack_rs::larf1l::dlarf1l, ffi::dlarf1l_, 1722);
}
#[test]
fn parity_clarf1l() {
    check_larf1l(lapack_rs::larf1l::clarf1l, ffi::clarf1l_, 1723);
}
#[test]
fn parity_zlarf1l() {
    check_larf1l(lapack_rs::larf1l::zlarf1l, ffi::zlarf1l_, 1724);
}

// ---------------------------------------------------------------------------
// larfb (apply a block reflector)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustLarfb<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Trans,
    lapack_rs::options::Direct,
    lapack_rs::options::Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranLarfb<T> = unsafe extern "C" fn(
    *const i8,
    *const i8,
    *const i8,
    *const i8,
    *const i32,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *const i32,
    *mut T,
    *const i32,
    *mut T,
    *const i32,
    usize,
    usize,
    usize,
    usize,
);

/// `(m, n, k, ldv_extra, ldt_extra, ldc_extra, ldwork_extra)` — a tiny `k=1`
/// case, a case with `k` strictly less than both `m` and `n` (exercising the
/// `M>K`/`N>K` accumulate/update branches), a case with `k == min(m, n)`
/// (skipping those branches on at least one side), and a padded case with
/// every leading dimension genuinely larger than the referenced extent (to
/// catch a wrong stride).
const LARFB_SHAPES: &[(i32, i32, i32, i32, i32, i32, i32)] = &[
    (1, 1, 1, 0, 0, 0, 0),
    (5, 4, 2, 0, 0, 0, 0),
    (4, 3, 3, 0, 0, 0, 0),
    (6, 5, 3, 2, 3, 2, 2),
];

#[allow(clippy::too_many_lines)]
fn check_larfb<T: Elem>(
    rust: RustLarfb<T>,
    fortran: FortranLarfb<T>,
    trans_values: &[lapack_rs::options::Trans],
    seed: u64,
) {
    use lapack_rs::options::{Direct, Side, Storev};

    for &(m, n, k, ldv_extra, ldt_extra, ldc_extra, ldwork_extra) in LARFB_SHAPES {
        for &direct in &[Direct::Forward, Direct::Backward] {
            for &storev in &[Storev::Columnwise, Storev::Rowwise] {
                for &side in &[Side::Left, Side::Right] {
                    for &trans in trans_values {
                        let mut rng = Rng::new(seed);

                        let ldv = match (storev, side) {
                            (Storev::Columnwise, Side::Left) => m + ldv_extra,
                            (Storev::Columnwise, Side::Right) => n + ldv_extra,
                            (Storev::Rowwise, _) => k + ldv_extra,
                        };
                        let vcols = match (storev, side) {
                            (Storev::Columnwise, _) => k,
                            (Storev::Rowwise, Side::Left) => m,
                            (Storev::Rowwise, Side::Right) => n,
                        };
                        let ldt = k + ldt_extra;
                        let ldc = m + ldc_extra;
                        let ldwork = match side {
                            Side::Left => n + ldwork_extra,
                            Side::Right => m + ldwork_extra,
                        };
                        let wcols = k;

                        let v: Vec<T> = (0..(ldv * vcols) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let t0: Vec<T> = (0..(ldt * k) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let c0: Vec<T> = (0..(ldc * n) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();
                        let work0: Vec<T> = (0..(ldwork * wcols) as usize)
                            .map(|_| T::sample(&mut rng))
                            .collect();

                        let case = format!(
                            "m={m} n={n} k={k} ldv={ldv} ldt={ldt} ldc={ldc} ldwork={ldwork} direct={direct:?} storev={storev:?} side={side:?} trans={trans:?}"
                        );

                        let v_rust = FortranArray::new(&v, &[ldv as usize, vcols.max(1) as usize]);
                        let t_rust = FortranArray::new(&t0, &[ldt as usize, k.max(1) as usize]);
                        let mut c_rust = FortranArray::new(&c0, &[ldc as usize, n as usize]);
                        let mut work_rust =
                            FortranArray::new(&work0, &[ldwork as usize, wcols.max(1) as usize]);
                        rust(
                            side,
                            trans,
                            direct,
                            storev,
                            m,
                            n,
                            k,
                            &v_rust,
                            ldv,
                            &t_rust,
                            ldt,
                            &mut c_rust,
                            ldc,
                            &mut work_rust,
                            ldwork,
                        )
                        .unwrap();

                        let sc = side.to_char() as i8;
                        let tc = trans.to_char() as i8;
                        let dc = direct.to_char() as i8;
                        let stc = storev.to_char() as i8;
                        let mut c_f = c0.clone();
                        let mut work_f = work0.clone();
                        unsafe {
                            fortran(
                                &sc,
                                &tc,
                                &dc,
                                &stc,
                                &m,
                                &n,
                                &k,
                                v.as_ptr(),
                                &ldv,
                                t0.as_ptr(),
                                &ldt,
                                c_f.as_mut_ptr(),
                                &ldc,
                                work_f.as_mut_ptr(),
                                &ldwork,
                                1,
                                1,
                                1,
                                1,
                            );
                        }

                        assert_bit_exact(c_rust.get_data(), &c_f, "larfb", &case);
                    }
                }
            }
        }
    }
}

#[test]
fn parity_slarfb() {
    use lapack_rs::options::Trans;
    check_larfb(
        lapack_rs::larfb::slarfb,
        ffi::slarfb_,
        &[Trans::NoTranspose, Trans::Transpose],
        1731,
    );
}
#[test]
fn parity_dlarfb() {
    use lapack_rs::options::Trans;
    check_larfb(
        lapack_rs::larfb::dlarfb,
        ffi::dlarfb_,
        &[Trans::NoTranspose, Trans::Transpose],
        1732,
    );
}
#[test]
fn parity_clarfb() {
    use lapack_rs::options::Trans;
    check_larfb(
        lapack_rs::larfb::clarfb,
        ffi::clarfb_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        1733,
    );
}
#[test]
fn parity_zlarfb() {
    use lapack_rs::options::Trans;
    check_larfb(
        lapack_rs::larfb::zlarfb,
        ffi::zlarfb_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        1734,
    );
}

// ---------------------------------------------------------------------------
// lacn2 (1-norm estimate of a matrix via reverse communication)
// ---------------------------------------------------------------------------

type RustLacn2Real<T> = fn(
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
    &mut FortranArray<i32>,
    &mut T,
    &mut i32,
    &mut [i32; 3],
);
type FortranLacn2Real<T> =
    unsafe extern "C" fn(*const i32, *mut T, *mut T, *mut i32, *mut T, *mut i32, *mut i32);

/// Drives `rust` and `fortran` in lockstep against the same randomly
/// generated `n x n` matrix `A`, asserting every piece of state
/// (`x`, `v`, `est`, `kase`, `isave`, `isgn`) is bit-exact after *every*
/// call — not just the final estimate — since a reverse-communication
/// routine's entire contract is the sequence of intermediate requests, not
/// only where it ends up.
#[allow(clippy::needless_range_loop, clippy::assign_op_pattern)]
fn check_lacn2_real<T: Elem + RealScalar>(
    rust: RustLacn2Real<T>,
    fortran: FortranLacn2Real<T>,
    seed: u64,
) {
    for &n in &[1i32, 2, 3, 5, 8] {
        let nu = n as usize;
        let mut rng = Rng::new(seed + n as u64);
        let a: Vec<T> = (0..nu * nu).map(|_| T::sample(&mut rng)).collect();
        let case = format!("lacn2 n={n}");

        let mut v_r = FortranArray::new(&vec![T::zero(); nu], &[nu]);
        let mut x_r = FortranArray::new(&vec![T::zero(); nu], &[nu]);
        let mut isgn_r = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut est_r = T::zero();
        let mut kase_r = 0i32;
        let mut isave_r = [0i32; 3];

        let mut v_f = vec![T::zero(); nu];
        let mut x_f = vec![T::zero(); nu];
        let mut isgn_f = vec![0i32; nu];
        let mut est_f = T::zero();
        let mut kase_f = 0i32;
        let mut isave_f = [0i32; 3];

        for iter in 0..100 {
            rust(
                n,
                &mut v_r,
                &mut x_r,
                &mut isgn_r,
                &mut est_r,
                &mut kase_r,
                &mut isave_r,
            );
            unsafe {
                fortran(
                    &n,
                    v_f.as_mut_ptr(),
                    x_f.as_mut_ptr(),
                    isgn_f.as_mut_ptr(),
                    &mut est_f,
                    &mut kase_f,
                    isave_f.as_mut_ptr(),
                );
            }

            assert_eq!(
                kase_r, kase_f,
                "lacn2 kase mismatch for {case} at iter {iter}"
            );
            assert_eq!(
                isave_r, isave_f,
                "lacn2 isave mismatch for {case} at iter {iter}"
            );
            assert_eq!(
                isgn_r.get_data(),
                &isgn_f[..],
                "lacn2 isgn mismatch for {case} at iter {iter}"
            );
            assert_bit_exact(x_r.get_data(), &x_f, "lacn2 x", &case);
            assert_bit_exact(v_r.get_data(), &v_f, "lacn2 v", &case);
            assert_bit_exact(&[est_r], &[est_f], "lacn2 est", &case);

            if kase_r == 0 {
                break;
            }
            assert!(iter < 99, "lacn2 failed to converge for {case}");

            // Caller-side work: overwrite x with A*x (kase=1) or Aᵀ*x
            // (kase=2). Computed once and fed identically to both sides, so
            // this transform's own rounding can't be the source of a
            // mismatch — only lacn2's own arithmetic can.
            let xin = x_r.get_data().to_vec();
            let mut new_x = vec![T::zero(); nu];
            for i in 0..nu {
                let mut sum = T::zero();
                for j in 0..nu {
                    let (row, col) = if kase_r == 1 { (i, j) } else { (j, i) };
                    sum = sum + a[col * nu + row] * xin[j];
                }
                new_x[i] = sum;
            }
            x_r = FortranArray::new(&new_x, &[nu]);
            x_f = new_x;
        }
    }
}

#[test]
fn parity_slacn2() {
    check_lacn2_real(lapack_rs::lacn2::slacn2, ffi::slacn2_, 1741);
}
#[test]
fn parity_dlacn2() {
    check_lacn2_real(lapack_rs::lacn2::dlacn2, ffi::dlacn2_, 1742);
}

type RustLacn2Complex<R> = fn(
    i32,
    &mut FortranArray<Complex<R>>,
    &mut FortranArray<Complex<R>>,
    &mut R,
    &mut i32,
    &mut [i32; 3],
);
type FortranLacn2Complex<R> =
    unsafe extern "C" fn(*const i32, *mut Complex<R>, *mut Complex<R>, *mut R, *mut i32, *mut i32);

fn check_lacn2_complex<R: RealScalar + BitExact>(
    rust: RustLacn2Complex<R>,
    fortran: FortranLacn2Complex<R>,
    seed: u64,
) where
    Complex<R>: Elem,
{
    for &n in &[1i32, 2, 3, 5, 8] {
        let nu = n as usize;
        let mut rng = Rng::new(seed + n as u64);
        let a: Vec<Complex<R>> = (0..nu * nu)
            .map(|_| Complex::<R>::sample(&mut rng))
            .collect();
        let case = format!("lacn2 n={n}");

        let mut v_r = FortranArray::new(&vec![Complex::<R>::zero(); nu], &[nu]);
        let mut x_r = FortranArray::new(&vec![Complex::<R>::zero(); nu], &[nu]);
        let mut est_r = R::zero();
        let mut kase_r = 0i32;
        let mut isave_r = [0i32; 3];

        let mut v_f = vec![Complex::<R>::zero(); nu];
        let mut x_f = vec![Complex::<R>::zero(); nu];
        let mut est_f = R::zero();
        let mut kase_f = 0i32;
        let mut isave_f = [0i32; 3];

        for iter in 0..100 {
            rust(n, &mut v_r, &mut x_r, &mut est_r, &mut kase_r, &mut isave_r);
            unsafe {
                fortran(
                    &n,
                    v_f.as_mut_ptr(),
                    x_f.as_mut_ptr(),
                    &mut est_f,
                    &mut kase_f,
                    isave_f.as_mut_ptr(),
                );
            }

            assert_eq!(
                kase_r, kase_f,
                "lacn2 kase mismatch for {case} at iter {iter}"
            );
            assert_eq!(
                isave_r, isave_f,
                "lacn2 isave mismatch for {case} at iter {iter}"
            );
            assert_bit_exact(x_r.get_data(), &x_f, "lacn2 x", &case);
            assert_bit_exact(v_r.get_data(), &v_f, "lacn2 v", &case);
            assert_bit_exact(&[est_r], &[est_f], "lacn2 est", &case);

            if kase_r == 0 {
                break;
            }
            assert!(iter < 99, "lacn2 failed to converge for {case}");

            // kase=1: A*x. kase=2: Aᴴ*x (conjugate transpose).
            let xin = x_r.get_data().to_vec();
            let mut new_x = vec![Complex::<R>::zero(); nu];
            for i in 0..nu {
                let mut sum = Complex::<R>::zero();
                for j in 0..nu {
                    let aij = if kase_r == 1 {
                        a[j * nu + i]
                    } else {
                        a[i * nu + j].conj()
                    };
                    sum += aij * xin[j];
                }
                new_x[i] = sum;
            }
            x_r = FortranArray::new(&new_x, &[nu]);
            x_f = new_x;
        }
    }
}

#[test]
fn parity_clacn2() {
    check_lacn2_complex(lapack_rs::lacn2::clacn2, ffi::clacn2_, 1743);
}
#[test]
fn parity_zlacn2() {
    check_lacn2_complex(lapack_rs::lacn2::zlacn2, ffi::zlacn2_, 1744);
}

// ---------------------------------------------------------------------------
// lamc3 (force A + B to actually round, not fuse)
// ---------------------------------------------------------------------------

#[test]
fn parity_slamc3() {
    let vals: &[f32] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e-20,
        1e20,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::EPSILON,
        1.0 + f32::EPSILON / 2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for &a in vals {
        for &b in vals {
            let r = lapack_rs::lamc3::slamc3(a, b);
            let f = unsafe { ffi::slamc3_(&a, &b) };
            assert_bit_exact(&[r], &[f], "slamc3", &format!("a={a:?} b={b:?}"));
        }
    }
}

#[test]
fn parity_dlamc3() {
    let vals: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e-200,
        1e200,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::EPSILON,
        1.0 + f64::EPSILON / 2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for &a in vals {
        for &b in vals {
            let r = lapack_rs::lamc3::dlamc3(a, b);
            let f = unsafe { ffi::dlamc3_(&a, &b) };
            assert_bit_exact(&[r], &[f], "dlamc3", &format!("a={a:?} b={b:?}"));
        }
    }
}

// ---------------------------------------------------------------------------
// laruv (LAPACK's own 48-bit LCG uniform generator)
// ---------------------------------------------------------------------------

fn check_laruv_real<T: Elem>(
    rust: fn(&mut [i32; 4], i32, &mut FortranArray<T>),
    fortran: unsafe extern "C" fn(*mut i32, *const i32, *mut T),
) {
    // A spread of seeds (all valid: components in 0..4096, last one odd) and
    // draw lengths, including 0, 1, exactly 128, and beyond 128 (the
    // reference silently caps rather than validating).
    let seeds: &[[i32; 4]] = &[
        [1, 2, 3, 5],
        [0, 0, 0, 1],
        [4095, 4095, 4095, 4095],
        [7, 11, 13, 17],
        [123, 456, 789, 321],
    ];
    for &seed in seeds {
        for &n in &[0i32, 1, 5, 64, 128, 200] {
            let count = (n.max(0) as usize).min(128);
            let mut iseed_r = seed;
            let mut x_r = FortranArray::new(&vec![T::from_f64(0.0); count.max(1)], &[count.max(1)]);
            rust(&mut iseed_r, n, &mut x_r);

            let mut iseed_f = seed;
            let mut x_f = vec![T::from_f64(0.0); count.max(1)];
            unsafe { fortran(iseed_f.as_mut_ptr(), &n, x_f.as_mut_ptr()) };

            let case = format!("seed={seed:?} n={n}");
            assert_bit_exact(x_r.get_data(), &x_f, "laruv (x)", &case);
            assert_eq!(iseed_r, iseed_f, "laruv (iseed) mismatch for case {case}");
        }
    }
}

#[test]
fn parity_slaruv() {
    check_laruv_real::<f32>(lapack_rs::laruv::slaruv, ffi::slaruv_);
}
#[test]
fn parity_dlaruv() {
    check_laruv_real::<f64>(lapack_rs::laruv::dlaruv, ffi::dlaruv_);
}

// ---------------------------------------------------------------------------
// iparmq (multishift-QR tuning-parameter dispatcher)
// ---------------------------------------------------------------------------

#[test]
fn parity_iparmq() {
    // Representative routine names covering every branch: the GGHRD/GGHD3
    // family, the *EXC family, the HSEQR/LAQR family, an unrecognised name,
    // and a lowercase name (exercises the case-folding step).
    let names: &[&str] = &[
        "DGEQRF", "DGGHRD", "DGGHD3", "DTREXC", "DTGEXC", "DHSEQR", "DLAQR0", "DLAQR3", "dgghrd",
        "dhseqr", "XXXXXX",
    ];
    // (n, ilo, ihi) pairs spanning every NS/nh threshold crossing.
    let dims: &[(i32, i32, i32)] = &[
        (1, 1, 1),
        (5, 1, 5),
        (20, 1, 20),
        (14, 1, 14),
        (30, 1, 30),
        (60, 1, 60),
        (150, 1, 150),
        (200, 1, 200),
        (500, 1, 500),
        (590, 1, 590),
        (700, 1, 700),
        (3000, 1, 3000),
        (6000, 1, 6000),
        (7000, 1, 7000),
        (500, 50, 500),
    ];
    for &ispec in &[11i32, 12, 13, 14, 15, 16, 17, 18] {
        for &name in names {
            for &(n, ilo, ihi) in dims {
                let case = format!("ispec={ispec} name={name} n={n} ilo={ilo} ihi={ihi}");
                let r = lapack_rs::iparmq::iparmq(ispec, name, "", n, ilo, ihi, -1);
                let name_c: Vec<i8> = name.bytes().map(|b| b as i8).collect();
                let opts_c: Vec<i8> = Vec::new();
                let f = unsafe {
                    ffi::iparmq_(
                        &ispec,
                        name_c.as_ptr(),
                        opts_c.as_ptr(),
                        &n,
                        &ilo,
                        &ihi,
                        &-1,
                        name_c.len(),
                        opts_c.len(),
                    )
                };
                assert_eq!(r, f, "iparmq mismatch for case {case}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ilaenv (environment/tuning-parameter dispatcher)
// ---------------------------------------------------------------------------

#[test]
fn parity_ilaenv() {
    // Representative NAME strings, one per branch this session's read of
    // ilaenv.f found: the four special-cased 2:6 names, every C2 family
    // (GE/PO/SY/HE/OR/UN/GB/PB/TR/LA/GG/ST), the generate-vs-multiply (G/M)
    // split, a lowercase name (case-folding), an unrecognised prefix, and a
    // two-stage name (`SUBNAM(11:11) == '2'`).
    let names: &[&str] = &[
        "DLAORHR_GETRFNP",
        "STZRZF",
        "DTZRZF",
        "CTZRZF",
        "ZTZRZF",
        "DORMRZ",
        "ZUNMRZ",
        "DGETRF",
        "DGEQRF",
        "DGERQF",
        "DGELQF",
        "DGEQLF",
        "SGEQR",
        "DGEQR",
        "DGELQ",
        "DGEHRD",
        "DGEBRD",
        "DGETRI",
        "DGEQP3RK",
        "DPOTRF",
        "DSYTRF",
        "DSYTRD",
        "DSYGST",
        "CHETRF",
        "CHETRD",
        "CHEGST",
        "ZSYTRF",
        "DSYTRF____2",
        "CHETRF____2",
        "DORGQR",
        "DORMQR",
        "ZUNGQR",
        "ZUNMQR",
        "ZORGQR",
        "DUNGQR",
        "DGBTRF",
        "DPBTRF",
        "DTRTRI",
        "DTREVC",
        "DTRSYL",
        "CTRSYL",
        "DLAUUM",
        "DLATRS",
        "DSTEBZ",
        "DGGHRD",
        "DGGHD3",
        "DLARFT",
        "DLASWP",
        "dgetrf",
        "XXXXXX",
        "DHSEQR",
        "DGESVD",
        "DGELSD",
        "DGELSS",
    ];
    let dims: &[(i32, i32, i32, i32)] = &[
        (-1, -1, -1, -1),
        (100, 100, -1, -1),
        (100, 50, 1, -1),
        (100, 50, 2, -1),
        (200_000, 4, 1, -1),
        (1, 1, 1, 30),
        (1, 1, 1, 100),
        (1, 30, 1, 1),
        (1, 100, 1, 1),
        (2000, 2000, -1, -1),
        (33, 200, -1, -1),
        (100, 8, -1, -1),
    ];
    for ispec in 0..=18 {
        for &name in names {
            for &(n1, n2, n3, n4) in dims {
                let case = format!("ispec={ispec} name={name} n1={n1} n2={n2} n3={n3} n4={n4}");
                let r = lapack_rs::ilaenv::ilaenv(ispec, name, "FC", n1, n2, n3, n4);
                let name_c: Vec<i8> = name.bytes().map(|b| b as i8).collect();
                let opts_c: Vec<i8> = b"FC".iter().map(|&b| b as i8).collect();
                let f = unsafe {
                    ffi::ilaenv_(
                        &ispec,
                        name_c.as_ptr(),
                        opts_c.as_ptr(),
                        &n1,
                        &n2,
                        &n3,
                        &n4,
                        name_c.len(),
                        opts_c.len(),
                    )
                };
                assert_eq!(r, f, "ilaenv mismatch for case {case}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// larft (build the triangular factor of a block reflector, general/recursive)
// ---------------------------------------------------------------------------

/// (n, k, extra leading-dimension padding for v, extra padding for t) —
/// `NX` for `"?LARFT"` is `64` (confirmed by reading `ilaenv`'s `"LA"`/
/// `"RFT"` branch), so these deliberately straddle it: a trivial base case,
/// a shape just above the crossover (one recursive split, both halves still
/// small enough to hit `larft_lvl2` directly), a shape deep enough that both
/// halves *also* recurse (`k=150` splits into two `k=75` halves, each still
/// `>= 64`), and a padded-leading-dimension case to catch a wrong stride
/// surviving the recursion.
const LARFT_SHAPES: &[(i32, i32, i32, i32)] = &[
    (10, 5, 0, 0),
    (100, 70, 0, 0),
    (100, 65, 0, 0),
    (220, 150, 0, 0),
    (140, 100, 3, 5),
];

#[allow(clippy::too_many_lines)]
fn check_larft<T: Elem>(rust: RustLarftLvl2<T>, fortran: FortranLarftLvl2<T>, seed: u64) {
    use lapack_rs::options::{Direct, Storev};

    for &(n, k, ldv_extra, ldt_extra) in LARFT_SHAPES {
        for &direct in &[Direct::Forward, Direct::Backward] {
            for &storev in &[Storev::Columnwise, Storev::Rowwise] {
                for &zero_tau_idx in &[None, Some(k / 2), Some(0), Some(k - 1)] {
                    let mut rng = Rng::new(seed);
                    let ldv = if storev == Storev::Columnwise {
                        n + ldv_extra
                    } else {
                        k + ldv_extra
                    };
                    let vcols = if storev == Storev::Columnwise { k } else { n };
                    let ldt = k + ldt_extra;

                    let v: Vec<T> = (0..(ldv * vcols) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();
                    let mut tau: Vec<T> =
                        (0..k as usize).map(|_| T::gen_nonzero(&mut rng)).collect();
                    if let Some(idx) = zero_tau_idx
                        && (idx as usize) < tau.len()
                    {
                        tau[idx as usize] = T::zero();
                    }

                    let t0: Vec<T> = (0..(ldt * k) as usize)
                        .map(|_| T::sample(&mut rng))
                        .collect();

                    let case = format!(
                        "n={n} k={k} ldv={ldv} ldt={ldt} direct={direct:?} storev={storev:?} zero_tau={zero_tau_idx:?}"
                    );
                    let v_rust = FortranArray::new(&v, &[ldv as usize, vcols as usize]);
                    let tau_rust = FortranArray::new(&tau, &[k as usize]);
                    let mut t_rust = FortranArray::new(&t0, &[ldt as usize, k as usize]);
                    rust(
                        direct,
                        storev,
                        n,
                        k,
                        &v_rust,
                        ldv,
                        &tau_rust,
                        &mut t_rust,
                        ldt,
                    )
                    .unwrap();

                    let dc = direct.to_char() as i8;
                    let sc = storev.to_char() as i8;
                    let mut t_f = t0.clone();
                    unsafe {
                        fortran(
                            &dc,
                            &sc,
                            &n,
                            &k,
                            v.as_ptr(),
                            &ldv,
                            tau.as_ptr(),
                            t_f.as_mut_ptr(),
                            &ldt,
                            1,
                            1,
                        );
                    }

                    assert_bit_exact(t_rust.get_data(), &t_f, "larft", &case);
                }
            }
        }
    }
}

#[test]
fn parity_slarft() {
    check_larft(lapack_rs::larft::slarft, ffi::slarft_, 1751);
}
#[test]
fn parity_dlarft() {
    check_larft(lapack_rs::larft::dlarft, ffi::dlarft_, 1752);
}
#[test]
fn parity_clarft() {
    check_larft(lapack_rs::larft::clarft, ffi::clarft_, 1753);
}
#[test]
fn parity_zlarft() {
    check_larft(lapack_rs::larft::zlarft, ffi::zlarft_, 1754);
}

// ---------------------------------------------------------------------------
// larnv (random vector from a uniform or normal distribution, via laruv)
// ---------------------------------------------------------------------------

fn check_larnv_real<T: Elem>(
    rust: fn(i32, &mut [i32; 4], i32, &mut FortranArray<T>),
    fortran: unsafe extern "C" fn(*const i32, *mut i32, *const i32, *mut T),
) {
    let seeds: &[[i32; 4]] = &[
        [1, 2, 3, 5],
        [0, 0, 0, 1],
        [4095, 4095, 4095, 4095],
        [11, 22, 33, 41],
    ];
    for &seed in seeds {
        for &idist in &[1i32, 2, 3] {
            for &n in &[0i32, 1, 2, 63, 64, 65, 130] {
                let count = n.max(0) as usize;
                let mut iseed_r = seed;
                let mut x_r =
                    FortranArray::new(&vec![T::from_f64(0.0); count.max(1)], &[count.max(1)]);
                rust(idist, &mut iseed_r, n, &mut x_r);

                let mut iseed_f = seed;
                let mut x_f = vec![T::from_f64(0.0); count.max(1)];
                unsafe { fortran(&idist, iseed_f.as_mut_ptr(), &n, x_f.as_mut_ptr()) };

                let case = format!("seed={seed:?} idist={idist} n={n}");
                assert_bit_exact(&x_r.get_data()[..count], &x_f[..count], "larnv (x)", &case);
                assert_eq!(iseed_r, iseed_f, "larnv (iseed) mismatch for case {case}");
            }
        }
    }
}

#[test]
fn parity_slarnv() {
    check_larnv_real::<f32>(lapack_rs::larnv::slarnv, ffi::slarnv_);
}
#[test]
fn parity_dlarnv() {
    check_larnv_real::<f64>(lapack_rs::larnv::dlarnv, ffi::dlarnv_);
}

fn check_larnv_complex<R: Elem + PartialOrd>(
    rust: fn(i32, &mut [i32; 4], i32, &mut FortranArray<Complex<R>>),
    fortran: unsafe extern "C" fn(*const i32, *mut i32, *const i32, *mut Complex<R>),
) {
    let seeds: &[[i32; 4]] = &[
        [1, 2, 3, 5],
        [0, 0, 0, 1],
        [4095, 4095, 4095, 4095],
        [11, 22, 33, 41],
    ];
    for &seed in seeds {
        for &idist in &[1i32, 2, 3, 4, 5] {
            for &n in &[0i32, 1, 2, 63, 64, 65, 130] {
                let count = n.max(0) as usize;
                let zero = Complex::new(R::from_f64(0.0), R::from_f64(0.0));
                let mut iseed_r = seed;
                let mut x_r = FortranArray::new(&vec![zero; count.max(1)], &[count.max(1)]);
                rust(idist, &mut iseed_r, n, &mut x_r);

                let mut iseed_f = seed;
                let mut x_f = vec![zero; count.max(1)];
                unsafe { fortran(&idist, iseed_f.as_mut_ptr(), &n, x_f.as_mut_ptr()) };

                let case = format!("seed={seed:?} idist={idist} n={n}");
                assert_bit_exact(
                    &x_r.get_data()[..count],
                    &x_f[..count],
                    "larnv (x, complex)",
                    &case,
                );
                assert_eq!(
                    iseed_r, iseed_f,
                    "larnv (iseed, complex) mismatch for case {case}"
                );
            }
        }
    }
}

#[test]
fn parity_clarnv() {
    check_larnv_complex::<f32>(lapack_rs::larnv::clarnv, ffi::clarnv_);
}
#[test]
fn parity_zlarnv() {
    check_larnv_complex::<f64>(lapack_rs::larnv::zlarnv, ffi::zlarnv_);
}

// ---------------------------------------------------------------------------
// geqr2 (unblocked QR factorization)
// ---------------------------------------------------------------------------

type RustGeqr2<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranGeqr2<T> =
    unsafe extern "C" fn(*const i32, *const i32, *mut T, *const i32, *mut T, *mut T, *mut i32);

fn check_geqr2<T: Elem>(rust: RustGeqr2<T>, fortran: FortranGeqr2<T>, seed: u64) {
    // (m, n, extra lda padding) — square, tall, wide, a single row/column,
    // and lda genuinely larger than m.
    let shapes: &[(i32, i32, i32)] = &[
        (1, 1, 0),
        (3, 2, 0),
        (2, 3, 0),
        (5, 5, 0),
        (1, 5, 0),
        (5, 1, 0),
        (6, 4, 2),
        (4, 6, 0),
        (0, 3, 0),
        (3, 0, 0),
        (0, 0, 0),
    ];
    for &(m, n, lda_extra) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let k = (m.min(n)).max(0) as usize;

        let a0: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let mut tau_rust = FortranArray::new(&vec![T::from_f64(0.0); k.max(1)], &[k.max(1)]);
        let mut work_rust = FortranArray::new(&vec![T::from_f64(0.0); nu], &[nu]);
        let result = rust(m, n, &mut a_rust, lda, &mut tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let mut tau_f = vec![T::from_f64(0.0); k.max(1)];
        let mut work_f = vec![T::from_f64(0.0); nu];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_mut_ptr(),
                work_f.as_mut_ptr(),
                &mut info,
            );
        }

        let case = format!("m={m} n={n} lda={lda}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "geqr2 (a)", &case);
        assert_bit_exact(&tau_rust.get_data()[..k], &tau_f[..k], "geqr2 (tau)", &case);
    }
}

#[test]
fn parity_sgeqr2() {
    check_geqr2::<f32>(lapack_rs::geqr2::sgeqr2, ffi::sgeqr2_, 1801);
}
#[test]
fn parity_dgeqr2() {
    check_geqr2::<f64>(lapack_rs::geqr2::dgeqr2, ffi::dgeqr2_, 1802);
}
#[test]
fn parity_cgeqr2() {
    check_geqr2::<Complex<f32>>(lapack_rs::geqr2::cgeqr2, ffi::cgeqr2_, 1803);
}
#[test]
fn parity_zgeqr2() {
    check_geqr2::<Complex<f64>>(lapack_rs::geqr2::zgeqr2, ffi::zgeqr2_, 1804);
}

// ---------------------------------------------------------------------------
// geqrf (blocked QR factorization)
// ---------------------------------------------------------------------------

type RustGeqrf<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranGeqrf<T> = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut T,
    *const i32,
    *mut T,
    *mut T,
    *const i32,
    *mut i32,
);

#[allow(clippy::too_many_lines)]
fn check_geqrf<T: Elem>(rust: RustGeqrf<T>, fortran: FortranGeqrf<T>, seed: u64) {
    // (m, n, extra lda padding, lwork) — spanning both sides of ilaenv's
    // NB=32/NX=128 thresholds for "?GEQRF": small (unblocked-fallback-only),
    // just above NX=128 (blocked, partial final panel), well above it
    // (several full panels plus a remainder), tall/wide variants, and a
    // deliberately undersized `lwork` (forces the reference's own NB
    // reduction branch) at a size that would otherwise block.
    let shapes: &[(i32, i32, i32, i32)] = &[
        (1, 1, 0, 1),
        (5, 5, 0, 5),
        (50, 50, 0, 50 * 32),
        (140, 140, 0, 140 * 32),
        (200, 200, 0, 200 * 32),
        (200, 200, 3, 200 * 32),
        (300, 150, 0, 150 * 32),
        (150, 300, 0, 300 * 32),
        (200, 200, 0, 200 * 4), // undersized lwork -> NB reduced
        (0, 5, 0, 1),
        (5, 0, 0, 1),
        (0, 0, 0, 1),
    ];
    for &(m, n, lda_extra, lwork) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let k = (m.min(n)).max(0) as usize;

        let a0: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let mut tau_rust = FortranArray::new(&vec![T::from_f64(0.0); k.max(1)], &[k.max(1)]);
        let mut work_rust = FortranArray::new(
            &vec![T::from_f64(0.0); lwork.max(1) as usize],
            &[lwork.max(1) as usize],
        );
        let result = rust(m, n, &mut a_rust, lda, &mut tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let mut tau_f = vec![T::from_f64(0.0); k.max(1)];
        let mut work_f = vec![T::from_f64(0.0); lwork.max(1) as usize];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_mut_ptr(),
                work_f.as_mut_ptr(),
                &lwork,
                &mut info,
            );
        }

        let case = format!("m={m} n={n} lda={lda} lwork={lwork}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "geqrf (a)", &case);
        assert_bit_exact(&tau_rust.get_data()[..k], &tau_f[..k], "geqrf (tau)", &case);
    }
}

#[test]
fn parity_sgeqrf() {
    check_geqrf::<f32>(lapack_rs::geqrf::sgeqrf, ffi::sgeqrf_, 1811);
}
#[test]
fn parity_dgeqrf() {
    check_geqrf::<f64>(lapack_rs::geqrf::dgeqrf, ffi::dgeqrf_, 1812);
}
#[test]
fn parity_cgeqrf() {
    check_geqrf::<Complex<f32>>(lapack_rs::geqrf::cgeqrf, ffi::cgeqrf_, 1813);
}
#[test]
fn parity_zgeqrf() {
    check_geqrf::<Complex<f64>>(lapack_rs::geqrf::zgeqrf, ffi::zgeqrf_, 1814);
}

// ---------------------------------------------------------------------------
// org2r/ung2r (generate Q from a QR factorization, unblocked)
// ---------------------------------------------------------------------------

type RustOrg2r<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranOrg2r<T> = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const i32,
    *mut T,
    *const i32,
    *const T,
    *mut T,
    *mut i32,
);

fn check_org2r<T: Elem>(rust: RustOrg2r<T>, fortran: FortranOrg2r<T>, seed: u64) {
    // (m, n, k, extra lda padding) -- square with k=n (full), k<n (exercises
    // the identity-column init for columns k+1..n), k=0 (pure identity),
    // tall m>n, a single column, and lda genuinely larger than m. Every case
    // has 0 <= k <= n <= m, matching the reference's own validated range.
    // `A`'s content doesn't need to be a genuine Householder-vector set for
    // bit-exactness here -- org2r's arithmetic never branches on values,
    // only on shape -- so plain random data (as geqr2's own parity sweep
    // uses) is enough, with a deliberately zeroed tau exercising larf1f's
    // already-verified tau=0 no-op path.
    let shapes: &[(i32, i32, i32, i32)] = &[
        (1, 1, 1, 0),
        (1, 1, 0, 0),
        (5, 5, 5, 0),
        (5, 5, 0, 0),
        (6, 4, 4, 0),
        (6, 4, 2, 0),
        (6, 4, 0, 0),
        (5, 1, 1, 0),
        (6, 4, 3, 3),
    ];
    for &(m, n, k, lda_extra) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let ku = k.max(0) as usize;

        let a0: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();
        let mut tau0: Vec<T> = (0..ku.max(1)).map(|_| T::gen_nonzero(&mut rng)).collect();
        if ku > 0 {
            tau0[ku - 1] = T::zero();
        }

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let tau_rust = FortranArray::new(&tau0, &[ku.max(1)]);
        let mut work_rust = FortranArray::new(&vec![T::from_f64(0.0); nu], &[nu]);
        let result = rust(m, n, k, &mut a_rust, lda, &tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let tau_f = tau0.clone();
        let mut work_f = vec![T::from_f64(0.0); nu];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                &k,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_ptr(),
                work_f.as_mut_ptr(),
                &mut info,
            );
        }

        let case = format!("m={m} n={n} k={k} lda={lda}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "org2r (a)", &case);
    }
}

#[test]
fn parity_sorg2r() {
    check_org2r::<f32>(lapack_rs::org2r::sorg2r, ffi::sorg2r_, 1821);
}
#[test]
fn parity_dorg2r() {
    check_org2r::<f64>(lapack_rs::org2r::dorg2r, ffi::dorg2r_, 1822);
}
#[test]
fn parity_cung2r() {
    check_org2r::<Complex<f32>>(lapack_rs::org2r::cung2r, ffi::cung2r_, 1823);
}
#[test]
fn parity_zung2r() {
    check_org2r::<Complex<f64>>(lapack_rs::org2r::zung2r, ffi::zung2r_, 1824);
}

// ---------------------------------------------------------------------------
// orgl2/ungl2 (generate Q from an LQ factorization, unblocked)
// ---------------------------------------------------------------------------

fn check_orgl2<T: Elem>(rust: RustOrg2r<T>, fortran: FortranOrg2r<T>, seed: u64) {
    // (m, n, k, extra lda padding) -- square with k=m (full), k<m (exercises
    // the identity-row init for rows k+1..m), k=0 (pure identity), wide
    // n>m, a single row, and lda genuinely larger than m. Every case has
    // 0 <= k <= m <= n, matching the reference's own validated range.
    let shapes: &[(i32, i32, i32, i32)] = &[
        (1, 1, 1, 0),
        (1, 1, 0, 0),
        (5, 5, 5, 0),
        (5, 5, 0, 0),
        (4, 6, 4, 0),
        (2, 6, 2, 0),
        (4, 6, 0, 0),
        (1, 5, 1, 0),
        (4, 6, 3, 3),
    ];
    for &(m, n, k, lda_extra) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let ku = k.max(0) as usize;

        let a0: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();
        let mut tau0: Vec<T> = (0..ku.max(1)).map(|_| T::gen_nonzero(&mut rng)).collect();
        if ku > 0 {
            tau0[ku - 1] = T::zero();
        }

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let tau_rust = FortranArray::new(&tau0, &[ku.max(1)]);
        let mut work_rust = FortranArray::new(
            &vec![T::from_f64(0.0); m.max(1) as usize],
            &[m.max(1) as usize],
        );
        let result = rust(m, n, k, &mut a_rust, lda, &tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let tau_f = tau0.clone();
        let mut work_f = vec![T::from_f64(0.0); m.max(1) as usize];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                &k,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_ptr(),
                work_f.as_mut_ptr(),
                &mut info,
            );
        }

        let case = format!("m={m} n={n} k={k} lda={lda}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "orgl2 (a)", &case);
    }
}

#[test]
fn parity_sorgl2() {
    check_orgl2::<f32>(lapack_rs::orgl2::sorgl2, ffi::sorgl2_, 1841);
}
#[test]
fn parity_dorgl2() {
    check_orgl2::<f64>(lapack_rs::orgl2::dorgl2, ffi::dorgl2_, 1842);
}
#[test]
fn parity_cungl2() {
    check_orgl2::<Complex<f32>>(lapack_rs::orgl2::cungl2, ffi::cungl2_, 1843);
}
#[test]
fn parity_zungl2() {
    check_orgl2::<Complex<f64>>(lapack_rs::orgl2::zungl2, ffi::zungl2_, 1844);
}

// ---------------------------------------------------------------------------
// orml2/unml2 (apply Q from an LQ factorization, unblocked)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustOrml2<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranOrml2<T> = unsafe extern "C" fn(
    *const i8,
    *const i8,
    *const i32,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    *mut i32,
    usize,
    usize,
);

/// `(nq, k, lda_extra, ldc_extra)` -- `k <= nq`, shared across both `Side`s
/// since `A`'s column count is `nq` regardless of which side is being
/// tested. Unlike `orm2r`, `A`'s leading dimension only needs `>= max(1,k)`
/// (each reflector lives in one row, not one column), so `lda` here is sized
/// off `k`, not `nq`.
const ORML2_SHAPES: &[(i32, i32, i32, i32)] = &[
    (1, 1, 0, 0),
    (5, 5, 0, 0),
    (6, 2, 0, 0),
    (6, 4, 0, 0),
    (7, 3, 2, 3),
];

fn check_orml2<T: Elem>(
    rust: RustOrml2<T>,
    fortran: FortranOrml2<T>,
    trans_values: &[lapack_rs::options::Trans],
    seed: u64,
) {
    use lapack_rs::options::Side;

    for &(nq, k, lda_extra, ldc_extra) in ORML2_SHAPES {
        for &side in &[Side::Left, Side::Right] {
            for &trans in trans_values {
                let mut rng = Rng::new(seed);

                let m = if side == Side::Left { nq } else { 4 };
                let n = if side == Side::Left { 4 } else { nq };
                let lda = k.max(1) + lda_extra;
                let ldc = m.max(1) + ldc_extra;
                let wlen = if side == Side::Left { n } else { m }.max(1);

                let a0: Vec<T> = (0..(lda as usize) * nq.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let mut tau0: Vec<T> = (0..k.max(1) as usize)
                    .map(|_| T::gen_nonzero(&mut rng))
                    .collect();
                if k > 0 {
                    // A zeroed tau exercises larf1f's already-verified no-op
                    // path from inside orml2's own reflector loop.
                    tau0[(k - 1) as usize] = T::zero();
                }
                let c0: Vec<T> = (0..(ldc as usize) * n.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();

                let case = format!(
                    "nq={nq} k={k} m={m} n={n} lda={lda} ldc={ldc} side={side:?} trans={trans:?}"
                );

                let a_rust = FortranArray::new(&a0, &[lda as usize, nq.max(1) as usize]);
                let tau_rust = FortranArray::new(&tau0, &[k.max(1) as usize]);
                let mut c_rust = FortranArray::new(&c0, &[ldc as usize, n.max(1) as usize]);
                let mut work_rust =
                    FortranArray::new(&vec![T::from_f64(0.0); wlen as usize], &[wlen as usize]);
                let result = rust(
                    side,
                    trans,
                    m,
                    n,
                    k,
                    &a_rust,
                    lda,
                    &tau_rust,
                    &mut c_rust,
                    ldc,
                    &mut work_rust,
                );
                assert!(
                    result.is_ok(),
                    "rust errored unexpectedly for case {case}: {result:?}"
                );

                let sc = side.to_char() as i8;
                let tc = trans.to_char() as i8;
                let mut c_f = c0.clone();
                let mut work_f = vec![T::from_f64(0.0); wlen as usize];
                let mut info = 0i32;
                unsafe {
                    fortran(
                        &sc,
                        &tc,
                        &m,
                        &n,
                        &k,
                        a0.as_ptr(),
                        &lda,
                        tau0.as_ptr(),
                        c_f.as_mut_ptr(),
                        &ldc,
                        work_f.as_mut_ptr(),
                        &mut info,
                        1,
                        1,
                    );
                }
                assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");

                assert_bit_exact(c_rust.get_data(), &c_f, "orml2", &case);
            }
        }
    }
}

#[test]
fn parity_sorml2() {
    use lapack_rs::options::Trans;
    check_orml2::<f32>(
        lapack_rs::orml2::sorml2,
        ffi::sorml2_,
        &[Trans::NoTranspose, Trans::Transpose],
        1851,
    );
}
#[test]
fn parity_dorml2() {
    use lapack_rs::options::Trans;
    check_orml2::<f64>(
        lapack_rs::orml2::dorml2,
        ffi::dorml2_,
        &[Trans::NoTranspose, Trans::Transpose],
        1852,
    );
}
#[test]
fn parity_cunml2() {
    use lapack_rs::options::Trans;
    check_orml2::<Complex<f32>>(
        lapack_rs::orml2::cunml2,
        ffi::cunml2_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        1853,
    );
}
#[test]
fn parity_zunml2() {
    use lapack_rs::options::Trans;
    check_orml2::<Complex<f64>>(
        lapack_rs::orml2::zunml2,
        ffi::zunml2_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        1854,
    );
}

// ---------------------------------------------------------------------------
// orm2r/unm2r (apply Q from a QR factorization, unblocked)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustOrm2r<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranOrm2r<T> = unsafe extern "C" fn(
    *const i8,
    *const i8,
    *const i32,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    *mut i32,
    usize,
    usize,
);

/// `(m, n, k, lda_extra, ldc_extra)` -- `k <= min(m, n)` so the same shape
/// is valid for both `Side::Left` (`nq = m`) and `Side::Right` (`nq = n`).
/// `k = 1`, `k` strictly less than `min(m, n)` (exercising the general
/// multi-reflector loop in both directions), `k == min(m, n)` (full-rank),
/// and leading dimensions genuinely larger than the referenced extent.
const ORM2R_SHAPES: &[(i32, i32, i32, i32, i32)] = &[
    (1, 1, 1, 0, 0),
    (5, 5, 5, 0, 0),
    (6, 4, 2, 0, 0),
    (6, 4, 4, 0, 0),
    (5, 7, 3, 2, 3),
];

fn check_orm2r<T: Elem>(
    rust: RustOrm2r<T>,
    fortran: FortranOrm2r<T>,
    trans_values: &[lapack_rs::options::Trans],
    seed: u64,
) {
    use lapack_rs::options::Side;

    for &(m, n, k, lda_extra, ldc_extra) in ORM2R_SHAPES {
        for &side in &[Side::Left, Side::Right] {
            for &trans in trans_values {
                let mut rng = Rng::new(seed);

                let nq = if side == Side::Left { m } else { n };
                let lda = nq.max(1) + lda_extra;
                let ldc = m.max(1) + ldc_extra;
                let wlen = if side == Side::Left { n } else { m }.max(1);

                let a0: Vec<T> = (0..(lda as usize) * k.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let mut tau0: Vec<T> = (0..k.max(1) as usize)
                    .map(|_| T::gen_nonzero(&mut rng))
                    .collect();
                if k > 0 {
                    // A zeroed tau exercises larf1f's already-verified no-op
                    // path from inside orm2r's own reflector loop.
                    tau0[(k - 1) as usize] = T::zero();
                }
                let c0: Vec<T> = (0..(ldc as usize) * n.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();

                let case =
                    format!("m={m} n={n} k={k} lda={lda} ldc={ldc} side={side:?} trans={trans:?}");

                let a_rust = FortranArray::new(&a0, &[lda as usize, k.max(1) as usize]);
                let tau_rust = FortranArray::new(&tau0, &[k.max(1) as usize]);
                let mut c_rust = FortranArray::new(&c0, &[ldc as usize, n.max(1) as usize]);
                let mut work_rust =
                    FortranArray::new(&vec![T::from_f64(0.0); wlen as usize], &[wlen as usize]);
                let result = rust(
                    side,
                    trans,
                    m,
                    n,
                    k,
                    &a_rust,
                    lda,
                    &tau_rust,
                    &mut c_rust,
                    ldc,
                    &mut work_rust,
                );
                assert!(
                    result.is_ok(),
                    "rust errored unexpectedly for case {case}: {result:?}"
                );

                let sc = side.to_char() as i8;
                let tc = trans.to_char() as i8;
                let mut c_f = c0.clone();
                let mut work_f = vec![T::from_f64(0.0); wlen as usize];
                let mut info = 0i32;
                unsafe {
                    fortran(
                        &sc,
                        &tc,
                        &m,
                        &n,
                        &k,
                        a0.as_ptr(),
                        &lda,
                        tau0.as_ptr(),
                        c_f.as_mut_ptr(),
                        &ldc,
                        work_f.as_mut_ptr(),
                        &mut info,
                        1,
                        1,
                    );
                }
                assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");

                assert_bit_exact(c_rust.get_data(), &c_f, "orm2r", &case);
            }
        }
    }
}

#[test]
fn parity_sorm2r() {
    use lapack_rs::options::Trans;
    check_orm2r::<f32>(
        lapack_rs::orm2r::sorm2r,
        ffi::sorm2r_,
        &[Trans::NoTranspose, Trans::Transpose],
        1831,
    );
}
#[test]
fn parity_dorm2r() {
    use lapack_rs::options::Trans;
    check_orm2r::<f64>(
        lapack_rs::orm2r::dorm2r,
        ffi::dorm2r_,
        &[Trans::NoTranspose, Trans::Transpose],
        1832,
    );
}
#[test]
fn parity_cunm2r() {
    use lapack_rs::options::Trans;
    check_orm2r::<Complex<f32>>(
        lapack_rs::orm2r::cunm2r,
        ffi::cunm2r_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        1833,
    );
}
#[test]
fn parity_zunm2r() {
    use lapack_rs::options::Trans;
    check_orm2r::<Complex<f64>>(
        lapack_rs::orm2r::zunm2r,
        ffi::zunm2r_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        1834,
    );
}

// ---------------------------------------------------------------------------
// orgqr/ungqr (generate Q from a QR factorization, blocked)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustOrgqr<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranOrgqr<T> = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const i32,
    *mut T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut i32,
);

#[allow(clippy::type_complexity)]
type Geqr2Fn<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn check_orgqr<T: Elem>(
    rust: RustOrgqr<T>,
    fortran: FortranOrgqr<T>,
    geqr2: Geqr2Fn<T>,
    seed: u64,
) {
    // (m, n, k, extra lda padding, lwork) -- spanning both sides of
    // ilaenv's NB=32/NX=128 thresholds for "?ORGQR"/"?UNGQR": small
    // (unblocked-fallback only, kk=0), just above and well above NX=128
    // (blocked, walking backward from a partial or several full panels),
    // k < n (exercises the unblocked "form the last N-KK columns" step
    // with genuinely fewer reflectors than columns), and a deliberately
    // undersized lwork forcing the reference's own NB-reduction branch at
    // a size that would otherwise block.
    let shapes: &[(i32, i32, i32, i32, i32)] = &[
        (1, 1, 1, 0, 1),
        (5, 5, 5, 0, 5),
        (5, 5, 3, 0, 5),
        (50, 50, 50, 0, 50 * 32),
        (140, 140, 140, 0, 140 * 32),
        (200, 200, 200, 0, 200 * 32),
        (200, 200, 150, 0, 200 * 32),
        (200, 200, 200, 3, 200 * 32),
        (300, 150, 150, 0, 150 * 32),
        (200, 200, 200, 0, 200 * 4), // undersized lwork -> NB reduced
        (0, 0, 0, 0, 1),
    ];
    for &(m, n, k, lda_extra, lwork) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let ku = k.max(0) as usize;

        // Genuine reflector data from a real (already independently
        // verified bit-exact) `geqr2` factorization of small-magnitude
        // random input, not raw unstructured random `v`/`tau`: unlike
        // `org2r`'s own parity sweep (which never exceeds `m = 6`),
        // `orgqr` needs sizes in the hundreds to actually exercise its
        // blocked path, and reflectors with *independently* random `v` and
        // `tau` (not tied by the norm-preserving relationship a real
        // Householder reflector has) blow up geometrically over that many
        // sequential applications -- confirmed by reproducing a genuine
        // `NaN` in single-precision complex at `m=n=k=50` this way, which
        // both implementations agreed on the *fact* of (both correctly
        // propagate the same overflow) but not the exact `NaN` bit pattern
        // (IEEE 754 doesn't guarantee identical payloads for equivalent-but
        // differently-ordered computations, and `assert_bit_exact` checks
        // bits, not "is this a NaN"). A genuine factorization's reflectors
        // are norm-preserving by construction, so this can't happen.
        let base: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();
        let mut a0 = FortranArray::new(&base, &[lda as usize, nu]);
        let mut tau0f = FortranArray::new(&vec![T::from_f64(0.0); ku.max(1)], &[ku.max(1)]);
        let mut geqr2_work = FortranArray::new(&vec![T::from_f64(0.0); nu], &[nu]);
        if m > 0 && n > 0 && k > 0 {
            geqr2(m, k, &mut a0, lda, &mut tau0f, &mut geqr2_work).unwrap();
        }
        let a0 = a0.get_data().to_vec();
        let tau0 = tau0f.get_data().to_vec();

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let tau_rust = FortranArray::new(&tau0, &[ku.max(1)]);
        let mut work_rust = FortranArray::new(
            &vec![T::from_f64(0.0); lwork.max(1) as usize],
            &[lwork.max(1) as usize],
        );
        let result = rust(m, n, k, &mut a_rust, lda, &tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let tau_f = tau0.clone();
        let mut work_f = vec![T::from_f64(0.0); lwork.max(1) as usize];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                &k,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_ptr(),
                work_f.as_mut_ptr(),
                &lwork,
                &mut info,
            );
        }

        let case = format!("m={m} n={n} k={k} lda={lda} lwork={lwork}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "orgqr (a)", &case);
    }
}

#[test]
fn parity_sorgqr() {
    check_orgqr::<f32>(
        lapack_rs::orgqr::sorgqr,
        ffi::sorgqr_,
        lapack_rs::geqr2::sgeqr2,
        1841,
    );
}
#[test]
fn parity_dorgqr() {
    check_orgqr::<f64>(
        lapack_rs::orgqr::dorgqr,
        ffi::dorgqr_,
        lapack_rs::geqr2::dgeqr2,
        1842,
    );
}
#[test]
fn parity_cungqr() {
    check_orgqr::<Complex<f32>>(
        lapack_rs::orgqr::cungqr,
        ffi::cungqr_,
        lapack_rs::geqr2::cgeqr2,
        1843,
    );
}
#[test]
fn parity_zungqr() {
    check_orgqr::<Complex<f64>>(
        lapack_rs::orgqr::zungqr,
        ffi::zungqr_,
        lapack_rs::geqr2::zgeqr2,
        1844,
    );
}

// ---------------------------------------------------------------------------
// ormqr/unmqr (apply Q from a QR factorization, blocked)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustOrmqr<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranOrmqr<T> = unsafe extern "C" fn(
    *const i8,
    *const i8,
    *const i32,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    *const i32,
    *mut i32,
    usize,
    usize,
);

/// `(m, n, k, lda_extra, ldc_extra, lwork)` -- `k <= min(m, n)` so the same
/// reflector data is valid for both `Side::Left` (`nq = m`) and
/// `Side::Right` (`nq = n`). Spans both sides of `ilaenv`'s `NB = 32`
/// threshold for `"?ORMQR"`/`"?UNMQR"` (no `NX` crossover for this family --
/// confirmed empirically -- so the blocked path is eligible whenever
/// `NB < K`): small (unblocked fallback), well above `NB` (several full
/// blocked panels plus a remainder), and a deliberately undersized `lwork`
/// forcing the reference's own `NB`-reduction branch.
const ORMQR_SHAPES: &[(i32, i32, i32, i32, i32, i32)] = &[
    (1, 1, 1, 0, 0, 1),
    (5, 5, 5, 0, 0, 5),
    (100, 80, 64, 0, 0, 100 * 64 + 65 * 64),
    (100, 80, 64, 2, 3, 100 * 64 + 65 * 64),
    (100, 80, 64, 0, 0, 100 * 4), // undersized lwork -> NB reduced
    (150, 150, 100, 0, 0, 150 * 64 + 65 * 64),
];

#[allow(clippy::too_many_lines)]
fn check_ormqr<T: Elem>(
    rust: RustOrmqr<T>,
    fortran: FortranOrmqr<T>,
    trans_values: &[lapack_rs::options::Trans],
    geqr2: Geqr2Fn<T>,
    seed: u64,
) {
    use lapack_rs::options::Side;

    for &(m, n, k, lda_extra, ldc_extra, lwork) in ORMQR_SHAPES {
        for &side in &[Side::Left, Side::Right] {
            for &trans in trans_values {
                let mut rng = Rng::new(seed);

                let nq_max = m.max(n);
                let lda = nq_max.max(1) + lda_extra;
                let ldc = m.max(1) + ldc_extra;

                // Genuine reflector data from a real `geqr2` factorization
                // (see `check_orgqr`'s note on why: unstructured random
                // `v`/`tau` overflows once a large `k` is chained through
                // this many blocked reflector applications).
                let base: Vec<T> = (0..(lda as usize) * k.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let mut a0 = FortranArray::new(&base, &[lda as usize, k.max(1) as usize]);
                let mut tau0f = FortranArray::new(
                    &vec![T::from_f64(0.0); k.max(1) as usize],
                    &[k.max(1) as usize],
                );
                let mut geqr2_work = FortranArray::new(
                    &vec![T::from_f64(0.0); k.max(1) as usize],
                    &[k.max(1) as usize],
                );
                geqr2(nq_max, k, &mut a0, lda, &mut tau0f, &mut geqr2_work).unwrap();
                let a0 = a0.get_data().to_vec();
                let tau0 = tau0f.get_data().to_vec();

                let (cm, cn) = if side == Side::Left { (m, n) } else { (n, m) };
                let c0: Vec<T> = (0..(ldc as usize) * cn.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();

                let case = format!(
                    "m={m} n={n} k={k} lda={lda} ldc={ldc} lwork={lwork} side={side:?} trans={trans:?}"
                );

                let a_rust = FortranArray::new(&a0, &[lda as usize, k.max(1) as usize]);
                let tau_rust = FortranArray::new(&tau0, &[k.max(1) as usize]);
                let mut c_rust = FortranArray::new(&c0, &[ldc as usize, cn.max(1) as usize]);
                let mut work_rust = FortranArray::new(
                    &vec![T::from_f64(0.0); lwork.max(1) as usize],
                    &[lwork.max(1) as usize],
                );
                let result = rust(
                    side,
                    trans,
                    cm,
                    cn,
                    k,
                    &a_rust,
                    lda,
                    &tau_rust,
                    &mut c_rust,
                    ldc,
                    &mut work_rust,
                );
                assert!(
                    result.is_ok(),
                    "rust errored unexpectedly for case {case}: {result:?}"
                );

                let sc = side.to_char() as i8;
                let tc = trans.to_char() as i8;
                let mut c_f = c0.clone();
                let mut work_f = vec![T::from_f64(0.0); lwork.max(1) as usize];
                let mut info = 0i32;
                unsafe {
                    fortran(
                        &sc,
                        &tc,
                        &cm,
                        &cn,
                        &k,
                        a0.as_ptr(),
                        &lda,
                        tau0.as_ptr(),
                        c_f.as_mut_ptr(),
                        &ldc,
                        work_f.as_mut_ptr(),
                        &lwork,
                        &mut info,
                        1,
                        1,
                    );
                }
                assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");

                assert_bit_exact(c_rust.get_data(), &c_f, "ormqr", &case);
            }
        }
    }
}

#[test]
fn parity_sormqr() {
    use lapack_rs::options::Trans;
    check_ormqr::<f32>(
        lapack_rs::ormqr::sormqr,
        ffi::sormqr_,
        &[Trans::NoTranspose, Trans::Transpose],
        lapack_rs::geqr2::sgeqr2,
        1851,
    );
}
#[test]
fn parity_dormqr() {
    use lapack_rs::options::Trans;
    check_ormqr::<f64>(
        lapack_rs::ormqr::dormqr,
        ffi::dormqr_,
        &[Trans::NoTranspose, Trans::Transpose],
        lapack_rs::geqr2::dgeqr2,
        1852,
    );
}
#[test]
fn parity_cunmqr() {
    use lapack_rs::options::Trans;
    check_ormqr::<Complex<f32>>(
        lapack_rs::ormqr::cunmqr,
        ffi::cunmqr_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        lapack_rs::geqr2::cgeqr2,
        1853,
    );
}
#[test]
fn parity_zunmqr() {
    use lapack_rs::options::Trans;
    check_ormqr::<Complex<f64>>(
        lapack_rs::ormqr::zunmqr,
        ffi::zunmqr_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        lapack_rs::geqr2::zgeqr2,
        1854,
    );
}

// ---------------------------------------------------------------------------
// gelq2 (unblocked LQ factorization)
// ---------------------------------------------------------------------------

type RustGelq2<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
type FortranGelq2<T> =
    unsafe extern "C" fn(*const i32, *const i32, *mut T, *const i32, *mut T, *mut T, *mut i32);

fn check_gelq2<T: Elem>(rust: RustGelq2<T>, fortran: FortranGelq2<T>, seed: u64) {
    // (m, n, extra lda padding) -- square, tall, wide (the case that
    // actually forces a nonempty "0" block), a single row/column, and lda
    // genuinely larger than m.
    let shapes: &[(i32, i32, i32)] = &[
        (1, 1, 0),
        (3, 2, 0),
        (2, 3, 0),
        (5, 5, 0),
        (1, 5, 0),
        (5, 1, 0),
        (6, 4, 2),
        (4, 6, 0),
        (0, 3, 0),
        (3, 0, 0),
        (0, 0, 0),
    ];
    for &(m, n, lda_extra) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let mu = m.max(1) as usize;
        let k = (m.min(n)).max(0) as usize;

        let a0: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let mut tau_rust = FortranArray::new(&vec![T::from_f64(0.0); k.max(1)], &[k.max(1)]);
        let mut work_rust = FortranArray::new(&vec![T::from_f64(0.0); mu], &[mu]);
        let result = rust(m, n, &mut a_rust, lda, &mut tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let mut tau_f = vec![T::from_f64(0.0); k.max(1)];
        let mut work_f = vec![T::from_f64(0.0); mu];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_mut_ptr(),
                work_f.as_mut_ptr(),
                &mut info,
            );
        }

        let case = format!("m={m} n={n} lda={lda}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "gelq2 (a)", &case);
        assert_bit_exact(&tau_rust.get_data()[..k], &tau_f[..k], "gelq2 (tau)", &case);
    }
}

#[test]
fn parity_sgelq2() {
    check_gelq2::<f32>(lapack_rs::gelq2::sgelq2, ffi::sgelq2_, 1861);
}
#[test]
fn parity_dgelq2() {
    check_gelq2::<f64>(lapack_rs::gelq2::dgelq2, ffi::dgelq2_, 1862);
}
#[test]
fn parity_cgelq2() {
    check_gelq2::<Complex<f32>>(lapack_rs::gelq2::cgelq2, ffi::cgelq2_, 1863);
}
#[test]
fn parity_zgelq2() {
    check_gelq2::<Complex<f64>>(lapack_rs::gelq2::zgelq2, ffi::zgelq2_, 1864);
}

// ---------------------------------------------------------------------------
// gelqf (blocked LQ factorization)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn check_gelqf<T: Elem>(rust: RustGeqrf<T>, fortran: FortranGeqrf<T>, seed: u64) {
    // (m, n, extra lda padding, lwork) -- spanning both sides of ilaenv's
    // NB/NX thresholds for "?GELQF": small (unblocked-fallback-only), just
    // above/well above the crossover (blocked, partial and full panels),
    // tall/wide variants, and a deliberately undersized `lwork` (forces the
    // reference's own NB-reduction branch, M-strided here rather than N).
    let shapes: &[(i32, i32, i32, i32)] = &[
        (1, 1, 0, 1),
        (5, 5, 0, 5),
        (50, 50, 0, 50 * 32),
        (140, 140, 0, 140 * 32),
        (200, 200, 0, 200 * 32),
        (200, 200, 3, 200 * 32),
        (150, 300, 0, 150 * 32),
        (300, 150, 0, 300 * 32),
        (200, 200, 0, 200 * 4), // undersized lwork -> NB reduced
        (0, 5, 0, 1),
        (5, 0, 0, 1),
        (0, 0, 0, 1),
    ];
    for &(m, n, lda_extra, lwork) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let k = (m.min(n)).max(0) as usize;

        let a0: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let mut tau_rust = FortranArray::new(&vec![T::from_f64(0.0); k.max(1)], &[k.max(1)]);
        let mut work_rust = FortranArray::new(
            &vec![T::from_f64(0.0); lwork.max(1) as usize],
            &[lwork.max(1) as usize],
        );
        let result = rust(m, n, &mut a_rust, lda, &mut tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let mut tau_f = vec![T::from_f64(0.0); k.max(1)];
        let mut work_f = vec![T::from_f64(0.0); lwork.max(1) as usize];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_mut_ptr(),
                work_f.as_mut_ptr(),
                &lwork,
                &mut info,
            );
        }

        let case = format!("m={m} n={n} lda={lda} lwork={lwork}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "gelqf (a)", &case);
        assert_bit_exact(&tau_rust.get_data()[..k], &tau_f[..k], "gelqf (tau)", &case);
    }
}

#[test]
fn parity_sgelqf() {
    check_gelqf::<f32>(lapack_rs::gelqf::sgelqf, ffi::sgelqf_, 1871);
}
#[test]
fn parity_dgelqf() {
    check_gelqf::<f64>(lapack_rs::gelqf::dgelqf, ffi::dgelqf_, 1872);
}
#[test]
fn parity_cgelqf() {
    check_gelqf::<Complex<f32>>(lapack_rs::gelqf::cgelqf, ffi::cgelqf_, 1873);
}
#[test]
fn parity_zgelqf() {
    check_gelqf::<Complex<f64>>(lapack_rs::gelqf::zgelqf, ffi::zgelqf_, 1874);
}

// ---------------------------------------------------------------------------
// orglq/unglq (generate Q from an LQ factorization, blocked)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustOrglq<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranOrglq<T> = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const i32,
    *mut T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut i32,
);

#[allow(clippy::type_complexity)]
type Gelq2Fn<T> = fn(
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn check_orglq<T: Elem>(
    rust: RustOrglq<T>,
    fortran: FortranOrglq<T>,
    gelq2: Gelq2Fn<T>,
    seed: u64,
) {
    // (m, n, k, extra lda padding, lwork) -- mirrors `check_orgqr`'s shape
    // sweep, transposed: spans both sides of `ilaenv`'s `NB`/`NX`
    // thresholds for `"?ORGLQ"`/`"?UNGLQ"` (small unblocked-fallback-only,
    // just above and well above the blocking crossover), `k < m` (exercises
    // the unblocked "form the last M-KK rows" step with genuinely fewer
    // reflectors than rows), and a deliberately undersized `lwork` forcing
    // the reference's own `NB`-reduction branch.
    let shapes: &[(i32, i32, i32, i32, i32)] = &[
        (1, 1, 1, 0, 1),
        (5, 5, 5, 0, 5),
        (5, 5, 3, 0, 5),
        (50, 50, 50, 0, 50 * 32),
        (140, 140, 140, 0, 140 * 32),
        (200, 200, 200, 0, 200 * 32),
        (200, 200, 150, 0, 200 * 32),
        (200, 200, 200, 3, 200 * 32),
        (150, 300, 150, 0, 150 * 32),
        (200, 200, 200, 0, 200 * 4), // undersized lwork -> NB reduced
        (0, 0, 0, 0, 1),
    ];
    for &(m, n, k, lda_extra, lwork) in shapes {
        let mut rng = Rng::new(seed);
        let lda = m.max(1) + lda_extra;
        let nu = n.max(1) as usize;
        let ku = k.max(0) as usize;

        // Genuine reflector data from a real (already independently
        // verified bit-exact) `gelq2` factorization of small-magnitude
        // random input -- see `check_orgqr`'s note on why unstructured
        // random `v`/`tau` isn't safe at these sizes. Factoring a K x N
        // sub-block (rather than M x N) yields exactly K reflectors,
        // matching `orglq`'s own `k` parameter.
        let base: Vec<T> = (0..(lda as usize) * nu)
            .map(|_| T::sample(&mut rng))
            .collect();
        let mut a0 = FortranArray::new(&base, &[lda as usize, nu]);
        let mut tau0f = FortranArray::new(&vec![T::from_f64(0.0); ku.max(1)], &[ku.max(1)]);
        let mut gelq2_work =
            FortranArray::new(&vec![T::from_f64(0.0); lda as usize], &[lda as usize]);
        if m > 0 && n > 0 && k > 0 {
            gelq2(k, n, &mut a0, lda, &mut tau0f, &mut gelq2_work).unwrap();
        }
        let a0 = a0.get_data().to_vec();
        let tau0 = tau0f.get_data().to_vec();

        let mut a_rust = FortranArray::new(&a0, &[lda as usize, nu]);
        let tau_rust = FortranArray::new(&tau0, &[ku.max(1)]);
        let mut work_rust = FortranArray::new(
            &vec![T::from_f64(0.0); lwork.max(1) as usize],
            &[lwork.max(1) as usize],
        );
        let result = rust(m, n, k, &mut a_rust, lda, &tau_rust, &mut work_rust);

        let mut a_f = a0.clone();
        let tau_f = tau0.clone();
        let mut work_f = vec![T::from_f64(0.0); lwork.max(1) as usize];
        let mut info = 0i32;
        unsafe {
            fortran(
                &m,
                &n,
                &k,
                a_f.as_mut_ptr(),
                &lda,
                tau_f.as_ptr(),
                work_f.as_mut_ptr(),
                &lwork,
                &mut info,
            );
        }

        let case = format!("m={m} n={n} k={k} lda={lda} lwork={lwork}");
        assert!(
            result.is_ok(),
            "rust errored unexpectedly for case {case}: {result:?}"
        );
        assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");
        assert_bit_exact(a_rust.get_data(), &a_f, "orglq (a)", &case);
    }
}

#[test]
fn parity_sorglq() {
    check_orglq::<f32>(
        lapack_rs::orglq::sorglq,
        ffi::sorglq_,
        lapack_rs::gelq2::sgelq2,
        1881,
    );
}
#[test]
fn parity_dorglq() {
    check_orglq::<f64>(
        lapack_rs::orglq::dorglq,
        ffi::dorglq_,
        lapack_rs::gelq2::dgelq2,
        1882,
    );
}
#[test]
fn parity_cunglq() {
    check_orglq::<Complex<f32>>(
        lapack_rs::orglq::cunglq,
        ffi::cunglq_,
        lapack_rs::gelq2::cgelq2,
        1883,
    );
}
#[test]
fn parity_zunglq() {
    check_orglq::<Complex<f64>>(
        lapack_rs::orglq::zunglq,
        ffi::zunglq_,
        lapack_rs::gelq2::zgelq2,
        1884,
    );
}

// ---------------------------------------------------------------------------
// ormlq/unmlq (apply Q from an LQ factorization, blocked)
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
type RustOrmlq<T> = fn(
    lapack_rs::options::Side,
    lapack_rs::options::Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> lapack_rs::error::Result<()>;
#[allow(clippy::type_complexity)]
type FortranOrmlq<T> = unsafe extern "C" fn(
    *const i8,
    *const i8,
    *const i32,
    *const i32,
    *const i32,
    *const T,
    *const i32,
    *const T,
    *mut T,
    *const i32,
    *mut T,
    *const i32,
    *mut i32,
    usize,
    usize,
);

/// `(m, n, k, lda_extra, ldc_extra, lwork)` -- `k <= min(m, n)` so the same
/// reflector data is valid for both `Side::Left` (`nq = m`) and
/// `Side::Right` (`nq = n`). Mirrors `ORMQR_SHAPES`, spanning both sides of
/// `ilaenv`'s `NB = 32` threshold for `"?ORMLQ"`/`"?UNMLQ"`: small
/// (unblocked fallback), well above `NB` (several full blocked panels plus
/// a remainder, actually exercising the flipped `TRANST`/loop-direction
/// logic `ormlq` needed relative to `ormqr`), and a deliberately undersized
/// `lwork` forcing the reference's own `NB`-reduction branch.
const ORMLQ_SHAPES: &[(i32, i32, i32, i32, i32, i32)] = &[
    (1, 1, 1, 0, 0, 1),
    (5, 5, 5, 0, 0, 5),
    (100, 80, 64, 0, 0, 100 * 64 + 65 * 64),
    (100, 80, 64, 2, 3, 100 * 64 + 65 * 64),
    (100, 80, 64, 0, 0, 100 * 4), // undersized lwork -> NB reduced
    (150, 150, 100, 0, 0, 150 * 64 + 65 * 64),
];

#[allow(clippy::too_many_lines)]
fn check_ormlq<T: Elem>(
    rust: RustOrmlq<T>,
    fortran: FortranOrmlq<T>,
    trans_values: &[lapack_rs::options::Trans],
    gelq2: Gelq2Fn<T>,
    seed: u64,
) {
    use lapack_rs::options::Side;

    for &(m, n, k, lda_extra, ldc_extra, lwork) in ORMLQ_SHAPES {
        for &side in &[Side::Left, Side::Right] {
            for &trans in trans_values {
                let mut rng = Rng::new(seed);

                let nq_max = m.max(n);
                let lda = k.max(1) + lda_extra;
                let ldc = m.max(1) + ldc_extra;

                // Genuine reflector data from a real `gelq2` factorization
                // (see `check_orglq`'s note on why): a (k, nq_max) matrix
                // factored via `gelq2` gives exactly `k` row-oriented
                // reflectors spanning `nq_max` columns each, matching what
                // `ormlq` expects in `a`'s first `k` rows.
                let base: Vec<T> = (0..(lda as usize) * nq_max.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();
                let mut a0 = FortranArray::new(&base, &[lda as usize, nq_max.max(1) as usize]);
                let mut tau0f = FortranArray::new(
                    &vec![T::from_f64(0.0); k.max(1) as usize],
                    &[k.max(1) as usize],
                );
                let mut gelq2_work = FortranArray::new(
                    &vec![T::from_f64(0.0); k.max(1) as usize],
                    &[k.max(1) as usize],
                );
                gelq2(k, nq_max, &mut a0, lda, &mut tau0f, &mut gelq2_work).unwrap();
                let a0 = a0.get_data().to_vec();
                let tau0 = tau0f.get_data().to_vec();

                let (cm, cn) = if side == Side::Left { (m, n) } else { (n, m) };
                let c0: Vec<T> = (0..(ldc as usize) * cn.max(1) as usize)
                    .map(|_| T::sample(&mut rng))
                    .collect();

                let case = format!(
                    "m={m} n={n} k={k} lda={lda} ldc={ldc} lwork={lwork} side={side:?} trans={trans:?}"
                );

                let a_rust = FortranArray::new(&a0, &[lda as usize, nq_max.max(1) as usize]);
                let tau_rust = FortranArray::new(&tau0, &[k.max(1) as usize]);
                let mut c_rust = FortranArray::new(&c0, &[ldc as usize, cn.max(1) as usize]);
                let mut work_rust = FortranArray::new(
                    &vec![T::from_f64(0.0); lwork.max(1) as usize],
                    &[lwork.max(1) as usize],
                );
                let result = rust(
                    side,
                    trans,
                    cm,
                    cn,
                    k,
                    &a_rust,
                    lda,
                    &tau_rust,
                    &mut c_rust,
                    ldc,
                    &mut work_rust,
                );
                assert!(
                    result.is_ok(),
                    "rust errored unexpectedly for case {case}: {result:?}"
                );

                let sc = side.to_char() as i8;
                let tc = trans.to_char() as i8;
                let mut c_f = c0.clone();
                let mut work_f = vec![T::from_f64(0.0); lwork.max(1) as usize];
                let mut info = 0i32;
                unsafe {
                    fortran(
                        &sc,
                        &tc,
                        &cm,
                        &cn,
                        &k,
                        a0.as_ptr(),
                        &lda,
                        tau0.as_ptr(),
                        c_f.as_mut_ptr(),
                        &ldc,
                        work_f.as_mut_ptr(),
                        &lwork,
                        &mut info,
                        1,
                        1,
                    );
                }
                assert_eq!(info, 0, "fortran errored unexpectedly for case {case}");

                assert_bit_exact(c_rust.get_data(), &c_f, "ormlq", &case);
            }
        }
    }
}

#[test]
fn parity_sormlq() {
    use lapack_rs::options::Trans;
    check_ormlq::<f32>(
        lapack_rs::ormlq::sormlq,
        ffi::sormlq_,
        &[Trans::NoTranspose, Trans::Transpose],
        lapack_rs::gelq2::sgelq2,
        1891,
    );
}
#[test]
fn parity_dormlq() {
    use lapack_rs::options::Trans;
    check_ormlq::<f64>(
        lapack_rs::ormlq::dormlq,
        ffi::dormlq_,
        &[Trans::NoTranspose, Trans::Transpose],
        lapack_rs::gelq2::dgelq2,
        1892,
    );
}
#[test]
fn parity_cunmlq() {
    use lapack_rs::options::Trans;
    check_ormlq::<Complex<f32>>(
        lapack_rs::ormlq::cunmlq,
        ffi::cunmlq_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        lapack_rs::gelq2::cgelq2,
        1893,
    );
}
#[test]
fn parity_zunmlq() {
    use lapack_rs::options::Trans;
    check_ormlq::<Complex<f64>>(
        lapack_rs::ormlq::zunmlq,
        ffi::zunmlq_,
        &[Trans::NoTranspose, Trans::ConjugateTranspose],
        lapack_rs::gelq2::zgelq2,
        1894,
    );
}
