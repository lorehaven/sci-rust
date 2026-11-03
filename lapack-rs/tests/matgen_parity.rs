//! Parity of the test-matrix generators (`TESTING/MATGEN`) against the
//! reference Fortran, bit for bit.
//!
//! Compiled only when `build.rs` found the reference tree and `gfortran` (the `fortran_parity` cfg), like
//! `fortran_parity.rs`: without them there is nothing to link these `extern` routines against.

#![cfg(fortran_parity)]
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::ffi::c_char;

use fortran_array::prelude::*;
use num_core::complex::Complex;

mod ffi {
    use std::ffi::c_char;

    use num_core::complex::Complex;

    type C32 = Complex<f32>;
    type C64 = Complex<f64>;

    unsafe extern "C" {
        pub fn slaran_(iseed: *mut i32) -> f32;
        pub fn dlaran_(iseed: *mut i32) -> f64;
        pub fn slarnd_(idist: *const i32, iseed: *mut i32) -> f32;
        pub fn dlarnd_(idist: *const i32, iseed: *mut i32) -> f64;
        pub fn clarnd_(idist: *const i32, iseed: *mut i32) -> C32;
        pub fn zlarnd_(idist: *const i32, iseed: *mut i32) -> C64;
        pub fn slarot_(
            lrows: *const i32,
            lleft: *const i32,
            lright: *const i32,
            nl: *const i32,
            c: *const f32,
            s: *const f32,
            a: *mut f32,
            lda: *const i32,
            xleft: *mut f32,
            xright: *mut f32,
        );
        pub fn dlarot_(
            lrows: *const i32,
            lleft: *const i32,
            lright: *const i32,
            nl: *const i32,
            c: *const f64,
            s: *const f64,
            a: *mut f64,
            lda: *const i32,
            xleft: *mut f64,
            xright: *mut f64,
        );
        pub fn clarot_(
            lrows: *const i32,
            lleft: *const i32,
            lright: *const i32,
            nl: *const i32,
            c: *const C32,
            s: *const C32,
            a: *mut C32,
            lda: *const i32,
            xleft: *mut C32,
            xright: *mut C32,
        );
        pub fn zlarot_(
            lrows: *const i32,
            lleft: *const i32,
            lright: *const i32,
            nl: *const i32,
            c: *const C64,
            s: *const C64,
            a: *mut C64,
            lda: *const i32,
            xleft: *mut C64,
            xright: *mut C64,
        );
        pub fn slakf2_(
            m: *const i32,
            n: *const i32,
            a: *const f32,
            lda: *const i32,
            b: *const f32,
            d: *const f32,
            e: *const f32,
            z: *mut f32,
            ldz: *const i32,
        );
        pub fn dlakf2_(
            m: *const i32,
            n: *const i32,
            a: *const f64,
            lda: *const i32,
            b: *const f64,
            d: *const f64,
            e: *const f64,
            z: *mut f64,
            ldz: *const i32,
        );
        pub fn clakf2_(
            m: *const i32,
            n: *const i32,
            a: *const C32,
            lda: *const i32,
            b: *const C32,
            d: *const C32,
            e: *const C32,
            z: *mut C32,
            ldz: *const i32,
        );
        pub fn zlakf2_(
            m: *const i32,
            n: *const i32,
            a: *const C64,
            lda: *const i32,
            b: *const C64,
            d: *const C64,
            e: *const C64,
            z: *mut C64,
            ldz: *const i32,
        );
        pub fn slatm1_(
            mode: *const i32,
            cond: *const f32,
            irsign: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *mut f32,
            n: *const i32,
            info: *mut i32,
        );
        pub fn dlatm1_(
            mode: *const i32,
            cond: *const f64,
            irsign: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *mut f64,
            n: *const i32,
            info: *mut i32,
        );
        pub fn clatm1_(
            mode: *const i32,
            cond: *const f32,
            irsign: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *mut C32,
            n: *const i32,
            info: *mut i32,
        );
        pub fn zlatm1_(
            mode: *const i32,
            cond: *const f64,
            irsign: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *mut C64,
            n: *const i32,
            info: *mut i32,
        );
        pub fn slatm2_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const f32,
            igrade: *const i32,
            dl: *const f32,
            dr: *const f32,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f32,
        ) -> f32;
        pub fn dlatm2_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const f64,
            igrade: *const i32,
            dl: *const f64,
            dr: *const f64,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f64,
        ) -> f64;
        pub fn clatm2_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const C32,
            igrade: *const i32,
            dl: *const C32,
            dr: *const C32,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f32,
        ) -> C32;
        pub fn zlatm2_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const C64,
            igrade: *const i32,
            dl: *const C64,
            dr: *const C64,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f64,
        ) -> C64;
        pub fn slatm3_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            isub: *mut i32,
            jsub: *mut i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const f32,
            igrade: *const i32,
            dl: *const f32,
            dr: *const f32,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f32,
        ) -> f32;
        pub fn dlatm3_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            isub: *mut i32,
            jsub: *mut i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const f64,
            igrade: *const i32,
            dl: *const f64,
            dr: *const f64,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f64,
        ) -> f64;
        pub fn clatm3_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            isub: *mut i32,
            jsub: *mut i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const C32,
            igrade: *const i32,
            dl: *const C32,
            dr: *const C32,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f32,
        ) -> C32;
        pub fn zlatm3_(
            m: *const i32,
            n: *const i32,
            i: *const i32,
            j: *const i32,
            isub: *mut i32,
            jsub: *mut i32,
            kl: *const i32,
            ku: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *const C64,
            igrade: *const i32,
            dl: *const C64,
            dr: *const C64,
            ipvtng: *const i32,
            iwork: *const i32,
            sparse: *const f64,
        ) -> C64;
        pub fn slatm5_(
            prtype: *const i32,
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            b: *mut f32,
            ldb: *const i32,
            c: *mut f32,
            ldc: *const i32,
            d: *mut f32,
            ldd: *const i32,
            e: *mut f32,
            lde: *const i32,
            f: *mut f32,
            ldf: *const i32,
            r: *mut f32,
            ldr: *const i32,
            l: *mut f32,
            ldl: *const i32,
            alpha: *const f32,
            qblcka: *const i32,
            qblckb: *const i32,
        );
        pub fn dlatm5_(
            prtype: *const i32,
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            b: *mut f64,
            ldb: *const i32,
            c: *mut f64,
            ldc: *const i32,
            d: *mut f64,
            ldd: *const i32,
            e: *mut f64,
            lde: *const i32,
            f: *mut f64,
            ldf: *const i32,
            r: *mut f64,
            ldr: *const i32,
            l: *mut f64,
            ldl: *const i32,
            alpha: *const f64,
            qblcka: *const i32,
            qblckb: *const i32,
        );
        pub fn clatm5_(
            prtype: *const i32,
            m: *const i32,
            n: *const i32,
            a: *mut C32,
            lda: *const i32,
            b: *mut C32,
            ldb: *const i32,
            c: *mut C32,
            ldc: *const i32,
            d: *mut C32,
            ldd: *const i32,
            e: *mut C32,
            lde: *const i32,
            f: *mut C32,
            ldf: *const i32,
            r: *mut C32,
            ldr: *const i32,
            l: *mut C32,
            ldl: *const i32,
            alpha: *const f32,
            qblcka: *const i32,
            qblckb: *const i32,
        );
        pub fn zlatm5_(
            prtype: *const i32,
            m: *const i32,
            n: *const i32,
            a: *mut C64,
            lda: *const i32,
            b: *mut C64,
            ldb: *const i32,
            c: *mut C64,
            ldc: *const i32,
            d: *mut C64,
            ldd: *const i32,
            e: *mut C64,
            lde: *const i32,
            f: *mut C64,
            ldf: *const i32,
            r: *mut C64,
            ldr: *const i32,
            l: *mut C64,
            ldl: *const i32,
            alpha: *const f64,
            qblcka: *const i32,
            qblckb: *const i32,
        );
        pub fn slatm6_(
            ty: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            b: *mut f32,
            x: *mut f32,
            ldx: *const i32,
            y: *mut f32,
            ldy: *const i32,
            alpha: *const f32,
            beta: *const f32,
            wx: *const f32,
            wy: *const f32,
            s: *mut f32,
            dif: *mut f32,
        );
        pub fn dlatm6_(
            ty: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            b: *mut f64,
            x: *mut f64,
            ldx: *const i32,
            y: *mut f64,
            ldy: *const i32,
            alpha: *const f64,
            beta: *const f64,
            wx: *const f64,
            wy: *const f64,
            s: *mut f64,
            dif: *mut f64,
        );
        pub fn clatm6_(
            ty: *const i32,
            n: *const i32,
            a: *mut C32,
            lda: *const i32,
            b: *mut C32,
            x: *mut C32,
            ldx: *const i32,
            y: *mut C32,
            ldy: *const i32,
            alpha: *const C32,
            beta: *const C32,
            wx: *const C32,
            wy: *const C32,
            s: *mut f32,
            dif: *mut f32,
        );
        pub fn zlatm6_(
            ty: *const i32,
            n: *const i32,
            a: *mut C64,
            lda: *const i32,
            b: *mut C64,
            x: *mut C64,
            ldx: *const i32,
            y: *mut C64,
            ldy: *const i32,
            alpha: *const C64,
            beta: *const C64,
            wx: *const C64,
            wy: *const C64,
            s: *mut f64,
            dif: *mut f64,
        );
        pub fn slatm7_(
            mode: *const i32,
            cond: *const f32,
            irsign: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *mut f32,
            n: *const i32,
            rank: *const i32,
            info: *mut i32,
        );
        pub fn dlatm7_(
            mode: *const i32,
            cond: *const f64,
            irsign: *const i32,
            idist: *const i32,
            iseed: *mut i32,
            d: *mut f64,
            n: *const i32,
            rank: *const i32,
            info: *mut i32,
        );
        pub fn slaror_(
            side: *const c_char,
            init: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            iseed: *mut i32,
            x: *mut f32,
            info: *mut i32,
            len0: usize,
            len1: usize,
        );
        pub fn dlaror_(
            side: *const c_char,
            init: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            iseed: *mut i32,
            x: *mut f64,
            info: *mut i32,
            len0: usize,
            len1: usize,
        );
        pub fn claror_(
            side: *const c_char,
            init: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *mut C32,
            lda: *const i32,
            iseed: *mut i32,
            x: *mut C32,
            info: *mut i32,
            len0: usize,
            len1: usize,
        );
        pub fn zlaror_(
            side: *const c_char,
            init: *const c_char,
            m: *const i32,
            n: *const i32,
            a: *mut C64,
            lda: *const i32,
            iseed: *mut i32,
            x: *mut C64,
            info: *mut i32,
            len0: usize,
            len1: usize,
        );
        pub fn slarge_(
            n: *const i32,
            a: *mut f32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut f32,
            info: *mut i32,
        );
        pub fn dlarge_(
            n: *const i32,
            a: *mut f64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn clarge_(
            n: *const i32,
            a: *mut C32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C32,
            info: *mut i32,
        );
        pub fn zlarge_(
            n: *const i32,
            a: *mut C64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C64,
            info: *mut i32,
        );
        pub fn slagge_(
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            d: *const f32,
            a: *mut f32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut f32,
            info: *mut i32,
        );
        pub fn dlagge_(
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            d: *const f64,
            a: *mut f64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn clagge_(
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            d: *const f32,
            a: *mut C32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C32,
            info: *mut i32,
        );
        pub fn zlagge_(
            m: *const i32,
            n: *const i32,
            kl: *const i32,
            ku: *const i32,
            d: *const f64,
            a: *mut C64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C64,
            info: *mut i32,
        );
        pub fn slagsy_(
            n: *const i32,
            k: *const i32,
            d: *const f32,
            a: *mut f32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut f32,
            info: *mut i32,
        );
        pub fn dlagsy_(
            n: *const i32,
            k: *const i32,
            d: *const f64,
            a: *mut f64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn clagsy_(
            n: *const i32,
            k: *const i32,
            d: *const f32,
            a: *mut C32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C32,
            info: *mut i32,
        );
        pub fn zlagsy_(
            n: *const i32,
            k: *const i32,
            d: *const f64,
            a: *mut C64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C64,
            info: *mut i32,
        );
        pub fn claghe_(
            n: *const i32,
            k: *const i32,
            d: *const f32,
            a: *mut C32,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C32,
            info: *mut i32,
        );
        pub fn zlaghe_(
            n: *const i32,
            k: *const i32,
            d: *const f64,
            a: *mut C64,
            lda: *const i32,
            iseed: *mut i32,
            work: *mut C64,
            info: *mut i32,
        );
        pub fn slahilb_(
            n: *const i32,
            nrhs: *const i32,
            a: *mut f32,
            lda: *const i32,
            x: *mut f32,
            ldx: *const i32,
            b: *mut f32,
            ldb: *const i32,
            work: *mut f32,
            info: *mut i32,
        );
        pub fn dlahilb_(
            n: *const i32,
            nrhs: *const i32,
            a: *mut f64,
            lda: *const i32,
            x: *mut f64,
            ldx: *const i32,
            b: *mut f64,
            ldb: *const i32,
            work: *mut f64,
            info: *mut i32,
        );
        pub fn clahilb_(
            n: *const i32,
            nrhs: *const i32,
            a: *mut C32,
            lda: *const i32,
            x: *mut C32,
            ldx: *const i32,
            b: *mut C32,
            ldb: *const i32,
            work: *mut f32,
            info: *mut i32,
            path: *const c_char,
            len0: usize,
        );
        pub fn zlahilb_(
            n: *const i32,
            nrhs: *const i32,
            a: *mut C64,
            lda: *const i32,
            x: *mut C64,
            ldx: *const i32,
            b: *mut C64,
            ldb: *const i32,
            work: *mut f64,
            info: *mut i32,
            path: *const c_char,
            len0: usize,
        );
        pub fn slatme_(
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            d: *mut f32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const f32,
            ei: *const c_char,
            rsign: *const c_char,
            upper: *const c_char,
            sim: *const c_char,
            ds: *mut f32,
            modes: *const i32,
            conds: *const f32,
            kl: *const i32,
            ku: *const i32,
            anorm: *const f32,
            a: *mut f32,
            lda: *const i32,
            work: *mut f32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
            len4: usize,
        );
        pub fn dlatme_(
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            d: *mut f64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const f64,
            ei: *const c_char,
            rsign: *const c_char,
            upper: *const c_char,
            sim: *const c_char,
            ds: *mut f64,
            modes: *const i32,
            conds: *const f64,
            kl: *const i32,
            ku: *const i32,
            anorm: *const f64,
            a: *mut f64,
            lda: *const i32,
            work: *mut f64,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
            len4: usize,
        );
        pub fn clatme_(
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            d: *mut C32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const C32,
            rsign: *const c_char,
            upper: *const c_char,
            sim: *const c_char,
            ds: *mut f32,
            modes: *const i32,
            conds: *const f32,
            kl: *const i32,
            ku: *const i32,
            anorm: *const f32,
            a: *mut C32,
            lda: *const i32,
            work: *mut C32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
        );
        pub fn zlatme_(
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            d: *mut C64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const C64,
            rsign: *const c_char,
            upper: *const c_char,
            sim: *const c_char,
            ds: *mut f64,
            modes: *const i32,
            conds: *const f64,
            kl: *const i32,
            ku: *const i32,
            anorm: *const f64,
            a: *mut C64,
            lda: *const i32,
            work: *mut C64,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
        );
        pub fn slatmr_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const f32,
            rsign: *const c_char,
            grade: *const c_char,
            dl: *mut f32,
            model: *const i32,
            condl: *const f32,
            dr: *mut f32,
            moder: *const i32,
            condr: *const f32,
            pivtng: *const c_char,
            ipivot: *const i32,
            kl: *const i32,
            ku: *const i32,
            sparse: *const f32,
            anorm: *const f32,
            pack: *const c_char,
            a: *mut f32,
            lda: *const i32,
            iwork: *mut i32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
            len4: usize,
            len5: usize,
        );
        pub fn dlatmr_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const f64,
            rsign: *const c_char,
            grade: *const c_char,
            dl: *mut f64,
            model: *const i32,
            condl: *const f64,
            dr: *mut f64,
            moder: *const i32,
            condr: *const f64,
            pivtng: *const c_char,
            ipivot: *const i32,
            kl: *const i32,
            ku: *const i32,
            sparse: *const f64,
            anorm: *const f64,
            pack: *const c_char,
            a: *mut f64,
            lda: *const i32,
            iwork: *mut i32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
            len4: usize,
            len5: usize,
        );
        pub fn clatmr_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut C32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const C32,
            rsign: *const c_char,
            grade: *const c_char,
            dl: *mut C32,
            model: *const i32,
            condl: *const f32,
            dr: *mut C32,
            moder: *const i32,
            condr: *const f32,
            pivtng: *const c_char,
            ipivot: *const i32,
            kl: *const i32,
            ku: *const i32,
            sparse: *const f32,
            anorm: *const f32,
            pack: *const c_char,
            a: *mut C32,
            lda: *const i32,
            iwork: *mut i32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
            len4: usize,
            len5: usize,
        );
        pub fn zlatmr_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut C64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const C64,
            rsign: *const c_char,
            grade: *const c_char,
            dl: *mut C64,
            model: *const i32,
            condl: *const f64,
            dr: *mut C64,
            moder: *const i32,
            condr: *const f64,
            pivtng: *const c_char,
            ipivot: *const i32,
            kl: *const i32,
            ku: *const i32,
            sparse: *const f64,
            anorm: *const f64,
            pack: *const c_char,
            a: *mut C64,
            lda: *const i32,
            iwork: *mut i32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
            len3: usize,
            len4: usize,
            len5: usize,
        );
        pub fn slatms_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const f32,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut f32,
            lda: *const i32,
            work: *mut f32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn dlatms_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const f64,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut f64,
            lda: *const i32,
            work: *mut f64,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn clatms_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const f32,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut C32,
            lda: *const i32,
            work: *mut C32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn zlatms_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const f64,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut C64,
            lda: *const i32,
            work: *mut C64,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn slatmt_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const f32,
            rank: *const i32,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut f32,
            lda: *const i32,
            work: *mut f32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn dlatmt_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const f64,
            rank: *const i32,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut f64,
            lda: *const i32,
            work: *mut f64,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn clatmt_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f32,
            mode: *const i32,
            cond: *const f32,
            dmax: *const f32,
            rank: *const i32,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut C32,
            lda: *const i32,
            work: *mut C32,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
        pub fn zlatmt_(
            m: *const i32,
            n: *const i32,
            dist: *const c_char,
            iseed: *mut i32,
            sym: *const c_char,
            d: *mut f64,
            mode: *const i32,
            cond: *const f64,
            dmax: *const f64,
            rank: *const i32,
            kl: *const i32,
            ku: *const i32,
            pack: *const c_char,
            a: *mut C64,
            lda: *const i32,
            work: *mut C64,
            info: *mut i32,
            len0: usize,
            len1: usize,
            len2: usize,
        );
    }
}

// ---------------------------------------------------------------- helpers

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in `[-1, 1)`.
    fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn seed(&mut self) -> [i32; 4] {
        [
            self.below(4096) as i32,
            self.below(4096) as i32,
            self.below(4096) as i32,
            (self.below(2048) * 2 + 1) as i32,
        ]
    }
}

trait Elem: Copy + std::fmt::Debug {
    type R: Elem<R = Self::R>;
    fn sample(rng: &mut Rng) -> Self;
    fn from_f64(x: f64) -> Self;
    fn bits(self) -> [u64; 2];
}

macro_rules! real_elem {
    ($t:ty) => {
        impl Elem for $t {
            type R = $t;
            fn sample(rng: &mut Rng) -> Self {
                rng.f64() as $t
            }
            fn from_f64(x: f64) -> Self {
                x as $t
            }
            fn bits(self) -> [u64; 2] {
                [u64::from(self.to_bits()), 0]
            }
        }
    };
}
macro_rules! cplx_elem {
    ($t:ty, $r:ty) => {
        impl Elem for Complex<$r> {
            type R = $r;
            fn sample(rng: &mut Rng) -> Self {
                Complex::new(rng.f64() as $r, rng.f64() as $r)
            }
            fn from_f64(x: f64) -> Self {
                Complex::new(x as $r, 0.0)
            }
            fn bits(self) -> [u64; 2] {
                [u64::from(self.re.to_bits()), u64::from(self.im.to_bits())]
            }
        }
    };
}
real_elem!(f32);
real_elem!(f64);
cplx_elem!(Complex<f32>, f32);
cplx_elem!(Complex<f64>, f64);

fn same<T: Elem>(a: &[T], b: &[T], what: &str, case: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length, {case}");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.bits() == y.bits(),
            "{what}: element {k} differs ({x:?} vs {y:?}), {case}"
        );
    }
}

/// Like [`same`], for `clatmt`/`zlatmt`: the reference there calls the *real*
/// `DLARND( 5, ISEED )` (an undefined `IDIST`, so the function result is
/// whatever the stack held) and stores it into `DUMMY`, which can leak into
/// elements outside the band. The port returns `0` for those elements, so an element the port left
/// at zero may hold anything in the reference - and what the stack held depends on the compiler
/// (a pointer's bits on one gfortran, a normal number on another). Every other element is compared
/// bit for bit.
fn same_except_dlarnd_garbage<T: Elem>(a: &[T], b: &[T], what: &str, case: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length, {case}");
    let is_zero = |x: u64| x & !(1 << 63) == 0;
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        let ([xr, xi], [yr, yi]) = (x.bits(), y.bits());
        assert!(
            (xr == yr || is_zero(xr)) && (xi == yi || is_zero(xi)),
            "{what}: element {k} differs ({x:?} vs {y:?}), {case}"
        );
    }
}

fn vec_of<T: Elem>(rng: &mut Rng, n: usize) -> Vec<T> {
    (0..n).map(|_| T::sample(rng)).collect()
}

fn ch(c: char) -> c_char {
    c as u8 as c_char
}

type Fa<T> = FortranArray<T>;

fn fa<T: Number>(v: &[T], shape: &[usize]) -> Fa<T> {
    FortranArray::new(v, shape)
}

/// Runs `$rust` first and compares with `$fort` only when it accepts the
/// arguments (the reference would call `XERBLA`, which stops the process).
macro_rules! accepted {
    ($res:expr) => {
        match $res {
            Ok(v) => v,
            Err(_) => continue,
        }
    };
}

// ----------------------------------------------------------------- larot

macro_rules! check_larot {
    ($t:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let mut n = 0;
        for lrows in [true, false] {
            for lleft in [true, false] {
                for lright in [true, false] {
                    let nt = i32::from(lleft) + i32::from(lright);
                    for nl in [1, 2, 3, 4, 6] {
                        let lda = 5;
                        if nl < nt || (!lrows && lda < nl - nt) {
                            continue;
                        }
                        let a0 = vec_of::<$t>(&mut rng, 64);
                        let (c, s) = (<$t>::sample(&mut rng), <$t>::sample(&mut rng));
                        let (xl, xr) = (<$t>::sample(&mut rng), <$t>::sample(&mut rng));
                        let case = format!("lrows={lrows} lleft={lleft} lright={lright} nl={nl}");
                        let mut a = fa(&a0, &[64]);
                        let (mut xlr, mut xrr) = (xl, xr);
                        $rust(
                            lrows, lleft, lright, nl, c, s, &mut a, lda, &mut xlr, &mut xrr,
                        )
                        .unwrap();
                        let mut af = a0.clone();
                        let (mut xlf, mut xrf) = (xl, xr);
                        unsafe {
                            $fort(
                                &i32::from(lrows),
                                &i32::from(lleft),
                                &i32::from(lright),
                                &nl,
                                &c,
                                &s,
                                af.as_mut_ptr(),
                                &lda,
                                &mut xlf,
                                &mut xrf,
                            );
                        }
                        same(a.get_data(), &af, "larot a", &case);
                        same(&[xlr, xrr], &[xlf, xrf], "larot x", &case);
                        n += 1;
                    }
                }
            }
        }
        assert!(n > 20);
    }};
}

#[test]
fn parity_larot() {
    check_larot!(f32, lapack_rs::larot::slarot, ffi::slarot_, 1);
    check_larot!(f64, lapack_rs::larot::dlarot, ffi::dlarot_, 2);
    check_larot!(Complex<f32>, lapack_rs::larot::clarot, ffi::clarot_, 3);
    check_larot!(Complex<f64>, lapack_rs::larot::zlarot, ffi::zlarot_, 4);
}

// ----------------------------------------------------------------- lakf2

macro_rules! check_lakf2 {
    ($t:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        for (m, n) in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 3)] {
            let lda = m.max(n) + 1;
            let ldz = 2 * m * n;
            let a = vec_of::<$t>(&mut rng, (lda * m) as usize);
            let b = vec_of::<$t>(&mut rng, (lda * n) as usize);
            let d = vec_of::<$t>(&mut rng, (lda * m) as usize);
            let e = vec_of::<$t>(&mut rng, (lda * n) as usize);
            let z0 = vec_of::<$t>(&mut rng, (ldz * ldz) as usize);
            let case = format!("m={m} n={n}");
            let mut zr = fa(&z0, &[ldz as usize, ldz as usize]);
            $rust(
                m,
                n,
                &fa(&a, &[lda as usize, m as usize]),
                lda,
                &fa(&b, &[lda as usize, n as usize]),
                &fa(&d, &[lda as usize, m as usize]),
                &fa(&e, &[lda as usize, n as usize]),
                &mut zr,
                ldz,
            )
            .unwrap();
            let mut zf = z0.clone();
            unsafe {
                $fort(
                    &m,
                    &n,
                    a.as_ptr(),
                    &lda,
                    b.as_ptr(),
                    d.as_ptr(),
                    e.as_ptr(),
                    zf.as_mut_ptr(),
                    &ldz,
                );
            }
            same(zr.get_data(), &zf, "lakf2 z", &case);
        }
    }};
}

#[test]
fn parity_lakf2() {
    check_lakf2!(f32, lapack_rs::lakf2::slakf2, ffi::slakf2_, 5);
    check_lakf2!(f64, lapack_rs::lakf2::dlakf2, ffi::dlakf2_, 6);
    check_lakf2!(Complex<f32>, lapack_rs::lakf2::clakf2, ffi::clakf2_, 7);
    check_lakf2!(Complex<f64>, lapack_rs::lakf2::zlakf2, ffi::zlakf2_, 8);
}

// ---------------------------------------------------------------- lahilb

macro_rules! check_lahilb_real {
    ($t:ty, $rust:path, $fort:path) => {{
        type RR = $t;
        let mut rng = Rng::new(9);
        for n in 0..=11i32 {
            for nrhs in [0i32, 1, 3] {
                if nrhs > n.max(1) && nrhs > 1 {
                    continue; // the reference reads WORK(1..=NRHS)
                }
                let (lda, ldx, ldb) = (n.max(1) + 1, n.max(1), n.max(1) + 2);
                let nn = n.max(1) as usize;
                let nr = nrhs.max(1) as usize;
                let a0 = vec_of::<$t>(&mut rng, lda as usize * nn);
                let x0 = vec_of::<$t>(&mut rng, ldx as usize * nr);
                let b0 = vec_of::<$t>(&mut rng, ldb as usize * nr);
                let w0 = vec_of::<RR>(&mut rng, nn);
                let case = format!("n={n} nrhs={nrhs}");
                let (mut a, mut x, mut b, mut w) = (
                    fa(&a0, &[lda as usize, nn]),
                    fa(&x0, &[ldx as usize, nr]),
                    fa(&b0, &[ldb as usize, nr]),
                    fa(&w0, &[nn]),
                );
                let info_r = $rust(n, nrhs, &mut a, lda, &mut x, ldx, &mut b, ldb, &mut w).unwrap();
                let (mut af, mut xf, mut bf, mut wf) =
                    (a0.clone(), x0.clone(), b0.clone(), w0.clone());
                let mut info_f = 0i32;
                unsafe {
                    $fort(
                        &n,
                        &nrhs,
                        af.as_mut_ptr(),
                        &lda,
                        xf.as_mut_ptr(),
                        &ldx,
                        bf.as_mut_ptr(),
                        &ldb,
                        wf.as_mut_ptr(),
                        &mut info_f,
                    );
                }
                assert_eq!(info_r, info_f, "lahilb info {case}");
                same(a.get_data(), &af, "lahilb a", &case);
                same(x.get_data(), &xf, "lahilb x", &case);
                same(b.get_data(), &bf, "lahilb b", &case);
                same(w.get_data(), &wf, "lahilb work", &case);
            }
        }
    }};
}

macro_rules! check_lahilb_cplx {
    ($t:ty, $r:ty, $rust:path, $fort:path) => {{
        let mut rng = Rng::new(10);
        for n in 0..=11i32 {
            for nrhs in [0i32, 1, 3] {
                if nrhs > n.max(1) && nrhs > 1 {
                    continue; // the reference reads WORK(1..=NRHS)
                }
                let (lda, ldx, ldb) = (n.max(1) + 1, n.max(1), n.max(1) + 2);
                let nn = n.max(1) as usize;
                let nr = nrhs.max(1) as usize;
                let a0 = vec_of::<$t>(&mut rng, lda as usize * nn);
                let x0 = vec_of::<$t>(&mut rng, ldx as usize * nr);
                let b0 = vec_of::<$t>(&mut rng, ldb as usize * nr);
                let w0 = vec_of::<$r>(&mut rng, nn);
                for path in ["CSY", "CHE", "CPO", "zsy"] {
                    let case = format!("n={n} nrhs={nrhs} path={path}");
                    let (mut a, mut x, mut b, mut w) = (
                        fa(&a0, &[lda as usize, nn]),
                        fa(&x0, &[ldx as usize, nr]),
                        fa(&b0, &[ldb as usize, nr]),
                        fa(&w0, &[nn]),
                    );
                    let info_r =
                        $rust(n, nrhs, &mut a, lda, &mut x, ldx, &mut b, ldb, &mut w, path)
                            .unwrap();
                    let (mut af, mut xf, mut bf, mut wf) =
                        (a0.clone(), x0.clone(), b0.clone(), w0.clone());
                    let mut info_f = 0i32;
                    unsafe {
                        $fort(
                            &n,
                            &nrhs,
                            af.as_mut_ptr(),
                            &lda,
                            xf.as_mut_ptr(),
                            &ldx,
                            bf.as_mut_ptr(),
                            &ldb,
                            wf.as_mut_ptr(),
                            &mut info_f,
                            path.as_ptr().cast(),
                            3,
                        );
                    }
                    assert_eq!(info_r, info_f, "lahilb info {case}");
                    same(a.get_data(), &af, "lahilb a", &case);
                    same(x.get_data(), &xf, "lahilb x", &case);
                    same(b.get_data(), &bf, "lahilb b", &case);
                    same(w.get_data(), &wf, "lahilb work", &case);
                }
            }
        }
    }};
}

#[test]
fn parity_lahilb() {
    check_lahilb_real!(f32, lapack_rs::lahilb::slahilb, ffi::slahilb_);
    check_lahilb_real!(f64, lapack_rs::lahilb::dlahilb, ffi::dlahilb_);
    check_lahilb_cplx!(
        Complex<f32>,
        f32,
        lapack_rs::lahilb_cplx::clahilb,
        ffi::clahilb_
    );
    check_lahilb_cplx!(
        Complex<f64>,
        f64,
        lapack_rs::lahilb_cplx::zlahilb,
        ffi::zlahilb_
    );
}

// ----------------------------------------------------------------- latm1

macro_rules! check_latm1 {
    ($t:ty, $r:ty, $rust:path, $fort:path, $dists:expr, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for mode in -6..=6i32 {
            for cond in [1.0, 25.0, 1.0e3] {
                for irsign in [0, 1] {
                    for idist in $dists {
                        for n in [1i32, 2, 5, 9] {
                            let d0 = vec_of::<$t>(&mut rng, n as usize);
                            let seed = rng.seed();
                            let cond = <$r>::from_f64(cond);
                            let case = format!(
                                "mode={mode} cond={cond} irsign={irsign} idist={idist} n={n}"
                            );
                            let mut d = fa(&d0, &[n as usize]);
                            let mut sr = fa(&seed, &[4]);
                            accepted!($rust(mode, cond, irsign, idist, &mut sr, &mut d, n));
                            let (mut df, mut sf) = (d0.clone(), seed);
                            let mut info = 0i32;
                            unsafe {
                                $fort(
                                    &mode,
                                    &cond,
                                    &irsign,
                                    &idist,
                                    sf.as_mut_ptr(),
                                    df.as_mut_ptr(),
                                    &n,
                                    &mut info,
                                );
                            }
                            assert_eq!(info, 0, "latm1 info {case}");
                            same(d.get_data(), &df, "latm1 d", &case);
                            assert_eq!(sr.get_data(), &sf, "latm1 seed {case}");
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert!(cases > 100);
    }};
}

#[test]
fn parity_latm1() {
    check_latm1!(f32, f32, lapack_rs::latm1::slatm1, ffi::slatm1_, 1..=3, 20);
    check_latm1!(f64, f64, lapack_rs::latm1::dlatm1, ffi::dlatm1_, 1..=3, 21);
    check_latm1!(
        Complex<f32>,
        f32,
        lapack_rs::latm1::clatm1,
        ffi::clatm1_,
        1..=5,
        22
    );
    check_latm1!(
        Complex<f64>,
        f64,
        lapack_rs::latm1::zlatm1,
        ffi::zlatm1_,
        1..=5,
        23
    );
}

// ------------------------------------------------------------ latm2 / latm3

macro_rules! check_latm23 {
    ($t:ty, $r:ty, $latm2:path, $f2:path, $latm3:path, $f3:path, $dists:expr, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let (m, n) = (6i32, 5i32);
        let len = 8usize;
        let mut cases = 0;
        for idist in $dists {
            for igrade in 0..=6i32 {
                for ipvtng in 0..=3i32 {
                    for sparse in [0.0, 0.4] {
                        for (kl, ku) in [(0i32, 0i32), (1, 2), (5, 4)] {
                            let d = vec_of::<$t>(&mut rng, len);
                            let dl = vec_of::<$t>(&mut rng, len);
                            let dr = vec_of::<$t>(&mut rng, len);
                            // a random permutation for the pivoting
                            let mut iwork: Vec<i32> = (1..=len as i32).collect();
                            for k in (1..len).rev() {
                                iwork.swap(k, rng.below(k + 1));
                            }
                            let (fd, fdl, fdr, fiw) = (
                                fa(&d, &[len]),
                                fa(&dl, &[len]),
                                fa(&dr, &[len]),
                                fa(&iwork, &[len]),
                            );
                            let sparse = <$r>::from_f64(sparse);
                            for (i, j) in [(1i32, 1i32), (2, 4), (6, 5), (3, 2)] {
                                let seed = rng.seed();
                                let case = format!(
                                    "idist={idist} igrade={igrade} ipvtng={ipvtng} sparse={sparse} kl={kl} ku={ku} i={i} j={j}"
                                );
                                // latm2
                                let mut sr = fa(&seed, &[4]);
                                let vr = accepted!($latm2(
                                    m, n, i, j, kl, ku, idist, &mut sr, &fd, igrade, &fdl, &fdr,
                                    ipvtng, &fiw, sparse
                                ));
                                let mut sf = seed;
                                let vf = unsafe {
                                    $f2(
                                        &m, &n, &i, &j, &kl, &ku, &idist, sf.as_mut_ptr(),
                                        d.as_ptr(), &igrade, dl.as_ptr(), dr.as_ptr(), &ipvtng,
                                        iwork.as_ptr(), &sparse,
                                    )
                                };
                                same(&[vr], &[vf], "latm2 value", &case);
                                assert_eq!(sr.get_data(), &sf, "latm2 seed {case}");
                                // latm3
                                let mut sr = fa(&seed, &[4]);
                                let (mut isub_r, mut jsub_r) = (7i32, 9i32);
                                let vr = accepted!($latm3(
                                    m, n, i, j, &mut isub_r, &mut jsub_r, kl, ku, idist,
                                    &mut sr, &fd, igrade, &fdl, &fdr, ipvtng, &fiw, sparse
                                ));
                                let mut sf = seed;
                                let (mut isub_f, mut jsub_f) = (7i32, 9i32);
                                let vf = unsafe {
                                    $f3(
                                        &m, &n, &i, &j, &mut isub_f, &mut jsub_f, &kl, &ku,
                                        &idist, sf.as_mut_ptr(), d.as_ptr(), &igrade,
                                        dl.as_ptr(), dr.as_ptr(), &ipvtng, iwork.as_ptr(),
                                        &sparse,
                                    )
                                };
                                same(&[vr], &[vf], "latm3 value", &case);
                                assert_eq!((isub_r, jsub_r), (isub_f, jsub_f), "latm3 sub {case}");
                                assert_eq!(sr.get_data(), &sf, "latm3 seed {case}");
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 100);
    }};
}

#[test]
fn parity_latm2_latm3() {
    check_latm23!(
        f32,
        f32,
        lapack_rs::latm2::slatm2,
        ffi::slatm2_,
        lapack_rs::latm3::slatm3,
        ffi::slatm3_,
        1..=3,
        30
    );
    check_latm23!(
        f64,
        f64,
        lapack_rs::latm2::dlatm2,
        ffi::dlatm2_,
        lapack_rs::latm3::dlatm3,
        ffi::dlatm3_,
        1..=3,
        31
    );
    check_latm23!(
        Complex<f32>,
        f32,
        lapack_rs::latm2::clatm2,
        ffi::clatm2_,
        lapack_rs::latm3::clatm3,
        ffi::clatm3_,
        1..=5,
        32
    );
    check_latm23!(
        Complex<f64>,
        f64,
        lapack_rs::latm2::zlatm2,
        ffi::zlatm2_,
        lapack_rs::latm3::zlatm3,
        ffi::zlatm3_,
        1..=5,
        33
    );
}

// ------------------------------------------------------------------ latm5

macro_rules! check_latm5 {
    ($t:ty, $r:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for prtype in 1..=5i32 {
            for (m, n) in [(2i32, 2i32), (3, 4), (4, 3), (5, 5), (6, 4)] {
                for (qa, qb) in [(2i32, 2i32), (3, 3), (4, 2), (1, 5)] {
                    let alpha = <$r>::from_f64(0.5 + 0.25 * rng.f64());
                    let (lda, ldb, ldc, ldd, lde, ldf, ldr, ldl) =
                        (m + 1, n + 1, m + 2, m, n + 3, m + 1, m, m + 2);
                    let mk = |rng: &mut Rng, ld: i32, c: i32| vec_of::<$t>(rng, (ld * c) as usize);
                    let (a0, b0, c0, d0) = (
                        mk(&mut rng, lda, m),
                        mk(&mut rng, ldb, n),
                        mk(&mut rng, ldc, n),
                        mk(&mut rng, ldd, m),
                    );
                    let (e0, f0, r0, l0) = (
                        mk(&mut rng, lde, n),
                        mk(&mut rng, ldf, n),
                        mk(&mut rng, ldr, n),
                        mk(&mut rng, ldl, n),
                    );
                    let case = format!("prtype={prtype} m={m} n={n} qa={qa} qb={qb}");
                    let s = |ld: i32, c: i32| [ld as usize, c as usize];
                    let (mut a, mut b, mut c, mut d) = (
                        fa(&a0, &s(lda, m)),
                        fa(&b0, &s(ldb, n)),
                        fa(&c0, &s(ldc, n)),
                        fa(&d0, &s(ldd, m)),
                    );
                    let (mut e, mut f, mut r, mut l) = (
                        fa(&e0, &s(lde, n)),
                        fa(&f0, &s(ldf, n)),
                        fa(&r0, &s(ldr, n)),
                        fa(&l0, &s(ldl, n)),
                    );
                    accepted!($rust(
                        prtype, m, n, &mut a, lda, &mut b, ldb, &mut c, ldc, &mut d, ldd, &mut e,
                        lde, &mut f, ldf, &mut r, ldr, &mut l, ldl, alpha, qa, qb
                    ));
                    let (mut af, mut bf, mut cf, mut df) =
                        (a0.clone(), b0.clone(), c0.clone(), d0.clone());
                    let (mut ef, mut ff, mut rf, mut lf) =
                        (e0.clone(), f0.clone(), r0.clone(), l0.clone());
                    unsafe {
                        $fort(
                            &prtype,
                            &m,
                            &n,
                            af.as_mut_ptr(),
                            &lda,
                            bf.as_mut_ptr(),
                            &ldb,
                            cf.as_mut_ptr(),
                            &ldc,
                            df.as_mut_ptr(),
                            &ldd,
                            ef.as_mut_ptr(),
                            &lde,
                            ff.as_mut_ptr(),
                            &ldf,
                            rf.as_mut_ptr(),
                            &ldr,
                            lf.as_mut_ptr(),
                            &ldl,
                            &alpha,
                            &qa,
                            &qb,
                        );
                    }
                    same(a.get_data(), &af, "latm5 a", &case);
                    same(b.get_data(), &bf, "latm5 b", &case);
                    same(c.get_data(), &cf, "latm5 c", &case);
                    same(d.get_data(), &df, "latm5 d", &case);
                    same(e.get_data(), &ef, "latm5 e", &case);
                    same(f.get_data(), &ff, "latm5 f", &case);
                    same(r.get_data(), &rf, "latm5 r", &case);
                    same(l.get_data(), &lf, "latm5 l", &case);
                    cases += 1;
                }
            }
        }
        assert!(cases > 50);
    }};
}

#[test]
fn parity_latm5() {
    check_latm5!(f32, f32, lapack_rs::latm5::slatm5, ffi::slatm5_, 40);
    check_latm5!(f64, f64, lapack_rs::latm5::dlatm5, ffi::dlatm5_, 41);
    check_latm5!(
        Complex<f32>,
        f32,
        lapack_rs::latm5::clatm5,
        ffi::clatm5_,
        42
    );
    check_latm5!(
        Complex<f64>,
        f64,
        lapack_rs::latm5::zlatm5,
        ffi::zlatm5_,
        43
    );
}

// ------------------------------------------------------------------ latm6

macro_rules! check_latm6 {
    ($t:ty, $r:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let n = 5i32;
        for ty in 1..=4i32 {
            for _ in 0..4 {
                let (lda, ldx, ldy) = (n + 1, n, n + 2);
                let a0 = vec_of::<$t>(&mut rng, (lda * n) as usize);
                let b0 = vec_of::<$t>(&mut rng, (lda * n) as usize);
                let x0 = vec_of::<$t>(&mut rng, (ldx * n) as usize);
                let y0 = vec_of::<$t>(&mut rng, (ldy * n) as usize);
                let s0 = vec_of::<$r>(&mut rng, n as usize);
                let dif0 = vec_of::<$r>(&mut rng, n as usize);
                let (alpha, beta, wx, wy) = (
                    <$t>::sample(&mut rng),
                    <$t>::sample(&mut rng),
                    <$t>::sample(&mut rng),
                    <$t>::sample(&mut rng),
                );
                let case = format!("type={ty}");
                let (mut a, mut b, mut x, mut y) = (
                    fa(&a0, &[lda as usize, n as usize]),
                    fa(&b0, &[lda as usize, n as usize]),
                    fa(&x0, &[ldx as usize, n as usize]),
                    fa(&y0, &[ldy as usize, n as usize]),
                );
                let (mut s, mut dif) = (fa(&s0, &[n as usize]), fa(&dif0, &[n as usize]));
                accepted!($rust(
                    ty, n, &mut a, lda, &mut b, &mut x, ldx, &mut y, ldy, alpha, beta, wx, wy,
                    &mut s, &mut dif
                ));
                let (mut af, mut bf, mut xf, mut yf) =
                    (a0.clone(), b0.clone(), x0.clone(), y0.clone());
                let (mut sf, mut difff) = (s0.clone(), dif0.clone());
                unsafe {
                    $fort(
                        &ty,
                        &n,
                        af.as_mut_ptr(),
                        &lda,
                        bf.as_mut_ptr(),
                        xf.as_mut_ptr(),
                        &ldx,
                        yf.as_mut_ptr(),
                        &ldy,
                        &alpha,
                        &beta,
                        &wx,
                        &wy,
                        sf.as_mut_ptr(),
                        difff.as_mut_ptr(),
                    );
                }
                same(a.get_data(), &af, "latm6 a", &case);
                same(b.get_data(), &bf, "latm6 b", &case);
                same(x.get_data(), &xf, "latm6 x", &case);
                same(y.get_data(), &yf, "latm6 y", &case);
                same(s.get_data(), &sf, "latm6 s", &case);
                same(dif.get_data(), &difff, "latm6 dif", &case);
            }
        }
    }};
}

#[test]
fn parity_latm6() {
    check_latm6!(f32, f32, lapack_rs::latm6::slatm6, ffi::slatm6_, 50);
    check_latm6!(f64, f64, lapack_rs::latm6::dlatm6, ffi::dlatm6_, 51);
    check_latm6!(
        Complex<f32>,
        f32,
        lapack_rs::latm6::clatm6,
        ffi::clatm6_,
        52
    );
    check_latm6!(
        Complex<f64>,
        f64,
        lapack_rs::latm6::zlatm6,
        ffi::zlatm6_,
        53
    );
}

// ------------------------------------------------------------------ latm7

macro_rules! check_latm7 {
    ($t:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for mode in -6..=6i32 {
            for cond in [1.0, 25.0] {
                for irsign in [0, 1] {
                    for idist in 1..=3i32 {
                        for (n, rank) in [(1i32, 1i32), (5, 3), (9, 9), (6, 1)] {
                            let d0 = vec_of::<$t>(&mut rng, n as usize);
                            let seed = rng.seed();
                            let cond = <$t>::from_f64(cond);
                            let case = format!(
                                "mode={mode} cond={cond} irsign={irsign} idist={idist} n={n} rank={rank}"
                            );
                            let mut d = fa(&d0, &[n as usize]);
                            let mut sr = fa(&seed, &[4]);
                            accepted!($rust(mode, cond, irsign, idist, &mut sr, &mut d, n, rank));
                            let (mut df, mut sf) = (d0.clone(), seed);
                            let mut info = 0i32;
                            unsafe {
                                $fort(
                                    &mode, &cond, &irsign, &idist, sf.as_mut_ptr(),
                                    df.as_mut_ptr(), &n, &rank, &mut info,
                                );
                            }
                            assert_eq!(info, 0, "latm7 info {case}");
                            same(d.get_data(), &df, "latm7 d", &case);
                            assert_eq!(sr.get_data(), &sf, "latm7 seed {case}");
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert!(cases > 100);
    }};
}

#[test]
fn parity_latm7() {
    check_latm7!(f32, lapack_rs::latm7::slatm7, ffi::slatm7_, 60);
    check_latm7!(f64, lapack_rs::latm7::dlatm7, ffi::dlatm7_, 61);
}

// ----------------------------------------------- laror / large / lagge / lagsy / laghe

macro_rules! check_laror {
    ($t:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for side in ['L', 'R', 'C', 'T'] {
            for init in ['I', 'N'] {
                for (m, n) in [(1i32, 1i32), (3, 3), (4, 6), (6, 4), (5, 5)] {
                    let lda = m + 1;
                    let a0 = vec_of::<$t>(&mut rng, (lda * n) as usize);
                    let x0 = vec_of::<$t>(&mut rng, (4 * (m + n) + 8) as usize);
                    let seed = rng.seed();
                    let case = format!("side={side} init={init} m={m} n={n}");
                    let mut a = fa(&a0, &[lda as usize, n as usize]);
                    let mut x = fa(&x0, &[x0.len()]);
                    let mut sr = fa(&seed, &[4]);
                    accepted!($rust(side, init, m, n, &mut a, lda, &mut sr, &mut x));
                    let (mut af, mut xf, mut sf) = (a0.clone(), x0.clone(), seed);
                    let mut info = 0i32;
                    unsafe {
                        $fort(
                            &ch(side),
                            &ch(init),
                            &m,
                            &n,
                            af.as_mut_ptr(),
                            &lda,
                            sf.as_mut_ptr(),
                            xf.as_mut_ptr(),
                            &mut info,
                            1,
                            1,
                        );
                    }
                    assert_eq!(info, 0, "laror info {case}");
                    same(a.get_data(), &af, "laror a", &case);
                    same(x.get_data(), &xf, "laror x", &case);
                    assert_eq!(sr.get_data(), &sf, "laror seed {case}");
                    cases += 1;
                }
            }
        }
        assert!(cases > 10);
    }};
}

#[test]
fn parity_laror() {
    check_laror!(f32, lapack_rs::laror::slaror, ffi::slaror_, 70);
    check_laror!(f64, lapack_rs::laror::dlaror, ffi::dlaror_, 71);
    check_laror!(Complex<f32>, lapack_rs::laror::claror, ffi::claror_, 72);
    check_laror!(Complex<f64>, lapack_rs::laror::zlaror, ffi::zlaror_, 73);
}

macro_rules! check_large {
    ($t:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        for n in [1i32, 2, 3, 6, 9] {
            let lda = n + 2;
            let a0 = vec_of::<$t>(&mut rng, (lda * n) as usize);
            let w0 = vec_of::<$t>(&mut rng, (3 * n) as usize);
            let seed = rng.seed();
            let case = format!("n={n}");
            let mut a = fa(&a0, &[lda as usize, n as usize]);
            let mut w = fa(&w0, &[w0.len()]);
            let mut sr = fa(&seed, &[4]);
            $rust(n, &mut a, lda, &mut sr, &mut w).unwrap();
            let (mut af, mut wf, mut sf) = (a0.clone(), w0.clone(), seed);
            let mut info = 0i32;
            unsafe {
                $fort(
                    &n,
                    af.as_mut_ptr(),
                    &lda,
                    sf.as_mut_ptr(),
                    wf.as_mut_ptr(),
                    &mut info,
                );
            }
            assert_eq!(info, 0);
            same(a.get_data(), &af, "large a", &case);
            same(w.get_data(), &wf, "large work", &case);
            assert_eq!(sr.get_data(), &sf, "large seed {case}");
        }
    }};
}

#[test]
fn parity_large() {
    check_large!(f32, lapack_rs::large::slarge, ffi::slarge_, 80);
    check_large!(f64, lapack_rs::large::dlarge, ffi::dlarge_, 81);
    check_large!(Complex<f32>, lapack_rs::large::clarge, ffi::clarge_, 82);
    check_large!(Complex<f64>, lapack_rs::large::zlarge, ffi::zlarge_, 83);
}

macro_rules! check_lagge {
    ($t:ty, $r:ty, $rust:path, $fort:path, $seed:expr) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for (m, n) in [(1i32, 1i32), (3, 3), (4, 6), (6, 4), (5, 5), (8, 3)] {
            for (kl, ku) in [(0i32, 0i32), (1, 1), (2, 3), (7, 7)] {
                let lda = m + 1;
                let d: Vec<$r> = (0..m.min(n)).map(|_| rng.f64().abs() as $r + 0.1).collect();
                let a0 = vec_of::<$t>(&mut rng, (lda * n) as usize);
                let w0 = vec_of::<$t>(&mut rng, (m + n) as usize);
                let seed = rng.seed();
                let case = format!("m={m} n={n} kl={kl} ku={ku}");
                let mut a = fa(&a0, &[lda as usize, n as usize]);
                let mut w = fa(&w0, &[w0.len()]);
                let mut sr = fa(&seed, &[4]);
                accepted!($rust(
                    m,
                    n,
                    kl,
                    ku,
                    &fa(&d, &[d.len()]),
                    &mut a,
                    lda,
                    &mut sr,
                    &mut w
                ));
                let (mut af, mut wf, mut sf) = (a0.clone(), w0.clone(), seed);
                let mut info = 0i32;
                unsafe {
                    $fort(
                        &m,
                        &n,
                        &kl,
                        &ku,
                        d.as_ptr(),
                        af.as_mut_ptr(),
                        &lda,
                        sf.as_mut_ptr(),
                        wf.as_mut_ptr(),
                        &mut info,
                    );
                }
                assert_eq!(info, 0);
                same(a.get_data(), &af, "lagge a", &case);
                same(w.get_data(), &wf, "lagge work", &case);
                assert_eq!(sr.get_data(), &sf, "lagge seed {case}");
                cases += 1;
            }
        }
        assert!(cases > 10);
    }};
}

#[test]
fn parity_lagge() {
    check_lagge!(f32, f32, lapack_rs::lagge::slagge, ffi::slagge_, 90);
    check_lagge!(f64, f64, lapack_rs::lagge::dlagge, ffi::dlagge_, 91);
    check_lagge!(
        Complex<f32>,
        f32,
        lapack_rs::lagge::clagge,
        ffi::clagge_,
        92
    );
    check_lagge!(
        Complex<f64>,
        f64,
        lapack_rs::lagge::zlagge,
        ffi::zlagge_,
        93
    );
}

macro_rules! check_lagsy {
    ($t:ty, $r:ty, $rust:path, $fort:path, $seed:expr, $name:literal) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for n in [1i32, 2, 3, 6, 9] {
            // K = 0 makes the reference call GEMV with a negative dimension
            for k in [0i32, 1, 2, 3, 5, 8] {
                let lda = n + 1;
                let d: Vec<$r> = (0..n).map(|_| rng.f64() as $r).collect();
                let a0 = vec_of::<$t>(&mut rng, (lda * n) as usize);
                let w0 = vec_of::<$t>(&mut rng, (2 * n) as usize);
                let seed = rng.seed();
                let case = format!("n={n} k={k}");
                let mut a = fa(&a0, &[lda as usize, n as usize]);
                let mut w = fa(&w0, &[w0.len()]);
                let mut sr = fa(&seed, &[4]);
                accepted!($rust(
                    n,
                    k,
                    &fa(&d, &[d.len()]),
                    &mut a,
                    lda,
                    &mut sr,
                    &mut w
                ));
                let (mut af, mut wf, mut sf) = (a0.clone(), w0.clone(), seed);
                let mut info = 0i32;
                unsafe {
                    $fort(
                        &n,
                        &k,
                        d.as_ptr(),
                        af.as_mut_ptr(),
                        &lda,
                        sf.as_mut_ptr(),
                        wf.as_mut_ptr(),
                        &mut info,
                    );
                }
                assert_eq!(info, 0);
                same(a.get_data(), &af, concat!($name, " a"), &case);
                same(w.get_data(), &wf, concat!($name, " work"), &case);
                assert_eq!(sr.get_data(), &sf, "{} seed {case}", $name);
                cases += 1;
            }
        }
        assert!(cases > 10);
    }};
}

#[test]
fn parity_lagsy_laghe() {
    check_lagsy!(
        f32,
        f32,
        lapack_rs::lagsy::slagsy,
        ffi::slagsy_,
        100,
        "lagsy"
    );
    check_lagsy!(
        f64,
        f64,
        lapack_rs::lagsy::dlagsy,
        ffi::dlagsy_,
        101,
        "lagsy"
    );
    check_lagsy!(
        Complex<f32>,
        f32,
        lapack_rs::lagsy::clagsy,
        ffi::clagsy_,
        102,
        "lagsy"
    );
    check_lagsy!(
        Complex<f64>,
        f64,
        lapack_rs::lagsy::zlagsy,
        ffi::zlagsy_,
        103,
        "lagsy"
    );
    check_lagsy!(
        Complex<f32>,
        f32,
        lapack_rs::laghe::claghe,
        ffi::claghe_,
        104,
        "laghe"
    );
    check_lagsy!(
        Complex<f64>,
        f64,
        lapack_rs::laghe::zlaghe,
        ffi::zlaghe_,
        105,
        "laghe"
    );
}

// ------------------------------------------------- latms / latmt / latmr / latme

fn pick<T: Copy>(rng: &mut Rng, xs: &[T]) -> T {
    xs[rng.below(xs.len())]
}

/// First dimension of `A` for the storage scheme `pack` (see `latms`).
fn lda_for(pack: char, m: i32, n: i32, kl: i32, ku: i32, pad: i32) -> i32 {
    let (llb, uub) = (kl.min(m - 1).max(0), ku.min(n - 1).max(0));
    pad + match pack {
        'B' | 'Q' => uub + 1,
        'Z' => llb + uub + 1,
        _ => m,
    }
    .max(1)
}

macro_rules! check_latms {
    ($t:ty, $r:ty, $rust:path, $fort:path, $syms:expr, $seed:expr, $name:literal) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for _ in 0..1500 {
            let sq = rng.below(2) == 0;
            let m = 1 + rng.below(9) as i32;
            let n = if sq { m } else { 1 + rng.below(9) as i32 };
            let dist = pick(&mut rng, &['U', 'S', 'N']);
            let sym = pick(&mut rng, $syms);
            let mode = pick(&mut rng, &[-6i32, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]);
            let cond = <$r>::from_f64(1.0 + 30.0 * rng.f64().abs());
            let dmax = <$r>::from_f64(0.5 + rng.f64().abs());
            let (kl, ku) = match rng.below(3) {
                0 => (rng.below(4) as i32, rng.below(4) as i32),
                1 => {
                    let k = rng.below(4) as i32;
                    (k, k)
                }
                _ => (m + n, m + n),
            };
            let pack = pick(&mut rng, &['N', 'U', 'L', 'C', 'R', 'B', 'Q', 'Z']);
            let lda = lda_for(pack, m, n, kl, ku, rng.below(2) as i32);
            let k = m.min(n) as usize;
            let d0: Vec<$r> = (0..k).map(|_| rng.f64() as $r).collect();
            // the rotations touch a few elements past the matrix; give them room
            let nc = (n + 12) as usize;
            let a0 = vec_of::<$t>(&mut rng, lda as usize * nc);
            let w0 = vec_of::<$t>(&mut rng, 3 * m.max(n) as usize);
            let seed = rng.seed();
            let case = format!(
                "m={m} n={n} dist={dist} sym={sym} mode={mode} cond={cond} dmax={dmax} kl={kl} ku={ku} pack={pack} lda={lda}"
            );
            let (mut d, mut a, mut w) = (
                fa(&d0, &[k]),
                fa(&a0, &[lda as usize, nc]),
                fa(&w0, &[w0.len()]),
            );
            let mut sr = fa(&seed, &[4]);
            if std::env::var_os("MATGEN_TRACE").is_some() {
                eprintln!("{} {case}", $name);
            }
            let info_r = accepted!($rust(
                m, n, dist, &mut sr, sym, &mut d, mode, cond, dmax, kl, ku, pack, &mut a, lda,
                &mut w
            ));
            let (mut df, mut af, mut wf, mut sf) = (d0.clone(), a0.clone(), w0.clone(), seed);
            let mut info_f = 0i32;
            unsafe {
                $fort(
                    &m, &n, &ch(dist), sf.as_mut_ptr(), &ch(sym), df.as_mut_ptr(), &mode, &cond,
                    &dmax, &kl, &ku, &ch(pack), af.as_mut_ptr(), &lda, wf.as_mut_ptr(),
                    &mut info_f, 1, 1, 1,
                );
            }
            assert_eq!(info_r, info_f, concat!($name, " info {}"), case);
            same(a.get_data(), &af, concat!($name, " a"), &case);
            same(d.get_data(), &df, concat!($name, " d"), &case);
            same(w.get_data(), &wf, concat!($name, " work"), &case);
            assert_eq!(sr.get_data(), &sf, concat!($name, " seed {}"), case);
            cases += 1;
        }
        assert!(cases > 200, "only {cases} accepted");
    }};
}

#[test]
fn parity_latms() {
    check_latms!(
        f32,
        f32,
        lapack_rs::latms::slatms,
        ffi::slatms_,
        &['N', 'S', 'P'],
        110,
        "slatms"
    );
    check_latms!(
        f64,
        f64,
        lapack_rs::latms::dlatms,
        ffi::dlatms_,
        &['N', 'S', 'P'],
        111,
        "dlatms"
    );
    check_latms!(
        Complex<f32>,
        f32,
        lapack_rs::latms::clatms,
        ffi::clatms_,
        &['N', 'S', 'H', 'P'],
        112,
        "clatms"
    );
    check_latms!(
        Complex<f64>,
        f64,
        lapack_rs::latms::zlatms,
        ffi::zlatms_,
        &['N', 'S', 'H', 'P'],
        113,
        "zlatms"
    );
}

macro_rules! check_latmt {
    ($t:ty, $r:ty, $rust:path, $fort:path, $syms:expr, $seed:expr, $name:literal, $cmp:path) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for _ in 0..1500 {
            let sq = rng.below(2) == 0;
            let m = 1 + rng.below(9) as i32;
            let n = if sq { m } else { 1 + rng.below(9) as i32 };
            let dist = pick(&mut rng, &['U', 'S', 'N']);
            let sym = pick(&mut rng, $syms);
            let mode = pick(&mut rng, &[-6i32, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]);
            let cond = <$r>::from_f64(1.0 + 30.0 * rng.f64().abs());
            let dmax = <$r>::from_f64(0.5 + rng.f64().abs());
            let rank = 1 + rng.below(m.min(n) as usize) as i32;
            let (kl, ku) = match rng.below(3) {
                0 => (rng.below(4) as i32, rng.below(4) as i32),
                1 => {
                    let k = rng.below(4) as i32;
                    (k, k)
                }
                _ => (m + n, m + n),
            };
            let pack = pick(&mut rng, &['N', 'U', 'L', 'C', 'R', 'B', 'Q', 'Z']);
            let lda = lda_for(pack, m, n, kl, ku, rng.below(2) as i32);
            let k = m.min(n) as usize;
            let d0: Vec<$r> = (0..k).map(|_| rng.f64() as $r).collect();
            // the rotations touch a few elements past the matrix; give them room
            let nc = (n + 12) as usize;
            let a0 = vec_of::<$t>(&mut rng, lda as usize * nc);
            let w0 = vec_of::<$t>(&mut rng, 3 * m.max(n) as usize);
            let seed = rng.seed();
            let case = format!(
                "m={m} n={n} dist={dist} sym={sym} mode={mode} cond={cond} dmax={dmax} rank={rank} kl={kl} ku={ku} pack={pack} lda={lda}"
            );
            let (mut d, mut a, mut w) = (
                fa(&d0, &[k]),
                fa(&a0, &[lda as usize, nc]),
                fa(&w0, &[w0.len()]),
            );
            let mut sr = fa(&seed, &[4]);
            let info_r = accepted!($rust(
                m, n, dist, &mut sr, sym, &mut d, mode, cond, dmax, rank, kl, ku, pack, &mut a,
                lda, &mut w
            ));
            let (mut df, mut af, mut wf, mut sf) = (d0.clone(), a0.clone(), w0.clone(), seed);
            let mut info_f = 0i32;
            unsafe {
                $fort(
                    &m, &n, &ch(dist), sf.as_mut_ptr(), &ch(sym), df.as_mut_ptr(), &mode, &cond,
                    &dmax, &rank, &kl, &ku, &ch(pack), af.as_mut_ptr(), &lda, wf.as_mut_ptr(),
                    &mut info_f, 1, 1, 1,
                );
            }
            assert_eq!(info_r, info_f, concat!($name, " info {}"), case);
            $cmp(a.get_data(), &af, concat!($name, " a"), &case);
            same(d.get_data(), &df, concat!($name, " d"), &case);
            same(w.get_data(), &wf, concat!($name, " work"), &case);
            assert_eq!(sr.get_data(), &sf, concat!($name, " seed {}"), case);
            cases += 1;
        }
        assert!(cases > 200, "only {cases} accepted");
    }};
}

#[test]
fn parity_latmt() {
    check_latmt!(
        f32,
        f32,
        lapack_rs::latmt::slatmt,
        ffi::slatmt_,
        &['N', 'S', 'P'],
        120,
        "slatmt",
        same
    );
    check_latmt!(
        f64,
        f64,
        lapack_rs::latmt::dlatmt,
        ffi::dlatmt_,
        &['N', 'S', 'P'],
        121,
        "dlatmt",
        same
    );
    check_latmt!(
        Complex<f32>,
        f32,
        lapack_rs::latmt::clatmt,
        ffi::clatmt_,
        &['N', 'S', 'H', 'P'],
        122,
        "clatmt",
        same_except_dlarnd_garbage
    );
    check_latmt!(
        Complex<f64>,
        f64,
        lapack_rs::latmt::zlatmt,
        ffi::zlatmt_,
        &['N', 'S', 'H', 'P'],
        123,
        "zlatmt",
        same_except_dlarnd_garbage
    );
}

macro_rules! check_latmr {
    ($t:ty, $r:ty, $rust:path, $fort:path, $syms:expr, $seed:expr, $name:literal) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for _ in 0..2500 {
            let sq = rng.below(2) == 0;
            let m = 1 + rng.below(8) as i32;
            let n = if sq { m } else { 1 + rng.below(8) as i32 };
            let mn = m.max(n) as usize;
            let dist = pick(&mut rng, &['U', 'S', 'N']);
            let sym = pick(&mut rng, $syms);
            let rsign = pick(&mut rng, &['T', 'F']);
            let grade = pick(&mut rng, &['N', 'L', 'R', 'B', 'E', 'F', 'S', 'H']);
            let pivtng = pick(&mut rng, &['N', 'L', 'R', 'B', 'F']);
            let pack = pick(&mut rng, &['N', 'U', 'L', 'C', 'R', 'B', 'Q', 'Z']);
            let modes = [-6i32, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6];
            let (mode, model, moder) = (
                pick(&mut rng, &modes),
                pick(&mut rng, &modes),
                pick(&mut rng, &modes),
            );
            let (cond, condl, condr) = (
                <$r>::from_f64(1.0 + 20.0 * rng.f64().abs()),
                <$r>::from_f64(1.0 + 20.0 * rng.f64().abs()),
                <$r>::from_f64(1.0 + 20.0 * rng.f64().abs()),
            );
            let dmax = <$t>::sample(&mut rng);
            let (kl, ku) = match rng.below(3) {
                0 => (rng.below(4) as i32, rng.below(4) as i32),
                1 => {
                    let k = rng.below(4) as i32;
                    (k, k)
                }
                _ => (m + n, m + n),
            };
            let sparse = <$r>::from_f64(pick(&mut rng, &[0.0, 0.3]));
            let anorm = <$r>::from_f64(pick(&mut rng, &[-1.0, 2.0]));
            let lda = lda_for(pack, m, n, kl, ku, rng.below(2) as i32);
            let nc = (n + 12) as usize;
            let d0 = vec_of::<$t>(&mut rng, mn);
            let dl0 = vec_of::<$t>(&mut rng, mn);
            let dr0 = vec_of::<$t>(&mut rng, mn);
            let a0 = vec_of::<$t>(&mut rng, lda as usize * nc);
            let mut ipivot: Vec<i32> = (1..=mn as i32).collect();
            for k in (1..mn).rev() {
                ipivot.swap(k, rng.below(k + 1));
            }
            let iw0 = vec![0i32; mn];
            let seed = rng.seed();
            let case = format!(
                "m={m} n={n} dist={dist} sym={sym} mode={mode} cond={cond} dmax={dmax:?} rsign={rsign} grade={grade} model={model} condl={condl} moder={moder} condr={condr} pivtng={pivtng} kl={kl} ku={ku} sparse={sparse} anorm={anorm} pack={pack} lda={lda}"
            );
            let (mut d, mut dl, mut dr, mut a, mut iw) = (
                fa(&d0, &[mn]),
                fa(&dl0, &[mn]),
                fa(&dr0, &[mn]),
                fa(&a0, &[lda as usize, nc]),
                fa(&iw0, &[mn]),
            );
            let mut sr = fa(&seed, &[4]);
            let ip = fa(&ipivot, &[mn]);
            if std::env::var_os("MATGEN_TRACE").is_some() {
                eprintln!("{} {case}", $name);
            }
            let info_r = accepted!($rust(
                m, n, dist, &mut sr, sym, &mut d, mode, cond, dmax, rsign, grade, &mut dl, model,
                condl, &mut dr, moder, condr, pivtng, &ip, kl, ku, sparse, anorm, pack, &mut a,
                lda, &mut iw
            ));
            let (mut df, mut dlf, mut drf, mut af, mut iwf, mut sf) = (
                d0.clone(),
                dl0.clone(),
                dr0.clone(),
                a0.clone(),
                iw0.clone(),
                seed,
            );
            let mut info_f = 0i32;
            unsafe {
                $fort(
                    &m, &n, &ch(dist), sf.as_mut_ptr(), &ch(sym), df.as_mut_ptr(), &mode, &cond,
                    &dmax, &ch(rsign), &ch(grade), dlf.as_mut_ptr(), &model, &condl,
                    drf.as_mut_ptr(), &moder, &condr, &ch(pivtng), ipivot.as_ptr(), &kl, &ku,
                    &sparse, &anorm, &ch(pack), af.as_mut_ptr(), &lda, iwf.as_mut_ptr(),
                    &mut info_f, 1, 1, 1, 1, 1, 1,
                );
            }
            assert_eq!(info_r, info_f, concat!($name, " info {}"), case);
            same(a.get_data(), &af, concat!($name, " a"), &case);
            same(d.get_data(), &df, concat!($name, " d"), &case);
            same(dl.get_data(), &dlf, concat!($name, " dl"), &case);
            same(dr.get_data(), &drf, concat!($name, " dr"), &case);
            assert_eq!(iw.get_data(), &iwf, concat!($name, " iwork {}"), case);
            assert_eq!(sr.get_data(), &sf, concat!($name, " seed {}"), case);
            cases += 1;
        }
        assert!(cases > 100, "only {cases} accepted");
    }};
}

#[test]
fn parity_latmr() {
    check_latmr!(
        f32,
        f32,
        lapack_rs::latmr::slatmr,
        ffi::slatmr_,
        &['N', 'S'],
        130,
        "slatmr"
    );
    check_latmr!(
        f64,
        f64,
        lapack_rs::latmr::dlatmr,
        ffi::dlatmr_,
        &['N', 'S'],
        131,
        "dlatmr"
    );
    check_latmr!(
        Complex<f32>,
        f32,
        lapack_rs::latmr::clatmr,
        ffi::clatmr_,
        &['N', 'S', 'H'],
        132,
        "clatmr"
    );
    check_latmr!(
        Complex<f64>,
        f64,
        lapack_rs::latmr::zlatmr,
        ffi::zlatmr_,
        &['N', 'S', 'H'],
        133,
        "zlatmr"
    );
}

struct LatmeCase<T: Elem> {
    n: i32,
    dist: char,
    rsign: char,
    upper: char,
    sim: char,
    mode: i32,
    modes: i32,
    cond: T::R,
    conds: T::R,
    dmax: T,
    anorm: T::R,
    kl: i32,
    ku: i32,
    ei: Vec<char>,
    lda: i32,
    nc: usize,
    d0: Vec<T>,
    ds0: Vec<T::R>,
    a0: Vec<T>,
    w0: Vec<T>,
    seed: [i32; 4],
}

fn latme_case<T: Elem>(rng: &mut Rng) -> LatmeCase<T> {
    let n = 1 + rng.below(8) as i32;
    let nu = n as usize;
    let modes = [-6i32, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6];
    // EI: ' ' (unused), or R/I with no two consecutive I's
    let mut ei = vec![' '; nu];
    if rng.below(2) == 0 {
        ei[0] = 'R';
        for j in 1..nu {
            ei[j] = if ei[j - 1] != 'I' && rng.below(2) == 0 {
                'I'
            } else {
                'R'
            };
        }
    }
    let lda = n + rng.below(2) as i32;
    LatmeCase {
        n,
        dist: pick(rng, &['U', 'S', 'N']),
        rsign: pick(rng, &['T', 'F']),
        upper: pick(rng, &['T', 'F']),
        sim: pick(rng, &['T', 'F']),
        mode: pick(rng, &modes),
        modes: pick(rng, &modes),
        cond: T::R::from_f64(1.0 + 20.0 * rng.f64().abs()),
        conds: T::R::from_f64(1.0 + 20.0 * rng.f64().abs()),
        dmax: T::sample(rng),
        anorm: T::R::from_f64(pick(rng, &[-1.0, 2.0])),
        kl: rng.below(4) as i32,
        ku: rng.below(4) as i32,
        ei,
        lda,
        nc: (n + 12) as usize,
        d0: vec_of::<T>(rng, nu),
        ds0: vec_of::<T::R>(rng, nu),
        a0: vec_of::<T>(rng, lda as usize * (n + 12) as usize),
        w0: vec_of::<T>(rng, 3 * nu),
        seed: rng.seed(),
    }
}

macro_rules! check_latme {
    ($t:ty, $rust:path, $fort:path, $seed:expr, $name:literal, real) => {
        check_latme!(@run $t, $seed, $name, |c: &LatmeCase<$t>, d: &mut Fa<$t>, ds: &mut Fa<<$t as Elem>::R>, a: &mut Fa<$t>, w: &mut Fa<$t>, sr: &mut Fa<i32>| {
            $rust(c.n, c.dist, sr, d, c.mode, c.cond, c.dmax, &c.ei, c.rsign, c.upper, c.sim,
                  ds, c.modes, c.conds, c.kl, c.ku, c.anorm, a, c.lda, w)
        }, |c: &LatmeCase<$t>, df: &mut Vec<$t>, dsf: &mut Vec<<$t as Elem>::R>, af: &mut Vec<$t>, wf: &mut Vec<$t>, sf: &mut [i32; 4], eic: &Vec<c_char>, info: &mut i32| unsafe {
            $fort(&c.n, &ch(c.dist), sf.as_mut_ptr(), df.as_mut_ptr(), &c.mode, &c.cond, &c.dmax,
                  eic.as_ptr(), &ch(c.rsign), &ch(c.upper), &ch(c.sim), dsf.as_mut_ptr(),
                  &c.modes, &c.conds, &c.kl, &c.ku, &c.anorm, af.as_mut_ptr(), &c.lda,
                  wf.as_mut_ptr(), info, 1, 1, 1, 1, 1)
        })
    };
    ($t:ty, $rust:path, $fort:path, $seed:expr, $name:literal, complex) => {
        check_latme!(@run $t, $seed, $name, |c: &LatmeCase<$t>, d: &mut Fa<$t>, ds: &mut Fa<<$t as Elem>::R>, a: &mut Fa<$t>, w: &mut Fa<$t>, sr: &mut Fa<i32>| {
            $rust(c.n, c.dist, sr, d, c.mode, c.cond, c.dmax, c.rsign, c.upper, c.sim,
                  ds, c.modes, c.conds, c.kl, c.ku, c.anorm, a, c.lda, w)
        }, |c: &LatmeCase<$t>, df: &mut Vec<$t>, dsf: &mut Vec<<$t as Elem>::R>, af: &mut Vec<$t>, wf: &mut Vec<$t>, sf: &mut [i32; 4], _eic: &Vec<c_char>, info: &mut i32| unsafe {
            $fort(&c.n, &ch(c.dist), sf.as_mut_ptr(), df.as_mut_ptr(), &c.mode, &c.cond, &c.dmax,
                  &ch(c.rsign), &ch(c.upper), &ch(c.sim), dsf.as_mut_ptr(),
                  &c.modes, &c.conds, &c.kl, &c.ku, &c.anorm, af.as_mut_ptr(), &c.lda,
                  wf.as_mut_ptr(), info, 1, 1, 1, 1)
        })
    };
    (@run $t:ty, $seed:expr, $name:literal, $rust_call:expr, $fort_call:expr) => {{
        let mut rng = Rng::new($seed);
        let mut cases = 0;
        for _ in 0..1500 {
            let c = latme_case::<$t>(&mut rng);
            let nu = c.n as usize;
            let case = format!(
                "n={} dist={} mode={} cond={} dmax={:?} ei={:?} rsign={} upper={} sim={} modes={} conds={} kl={} ku={} anorm={} lda={}",
                c.n, c.dist, c.mode, c.cond, c.dmax, c.ei, c.rsign, c.upper, c.sim, c.modes,
                c.conds, c.kl, c.ku, c.anorm, c.lda
            );
            let (mut d, mut ds, mut a, mut w) = (
                fa(&c.d0, &[nu]),
                fa(&c.ds0, &[nu]),
                fa(&c.a0, &[c.lda as usize, c.nc]),
                fa(&c.w0, &[c.w0.len()]),
            );
            let mut sr = fa(&c.seed, &[4]);
            let info_r = accepted!($rust_call(&c, &mut d, &mut ds, &mut a, &mut w, &mut sr));
            let (mut df, mut dsf, mut af, mut wf, mut sf) =
                (c.d0.clone(), c.ds0.clone(), c.a0.clone(), c.w0.clone(), c.seed);
            let mut info_f = 0i32;
            let eic: Vec<c_char> = c.ei.iter().map(|&x| ch(x)).collect();
            $fort_call(&c, &mut df, &mut dsf, &mut af, &mut wf, &mut sf, &eic, &mut info_f);
            assert_eq!(info_r, info_f, concat!($name, " info {}"), case);
            same(a.get_data(), &af, concat!($name, " a"), &case);
            same(d.get_data(), &df, concat!($name, " d"), &case);
            same(ds.get_data(), &dsf, concat!($name, " ds"), &case);
            same(w.get_data(), &wf, concat!($name, " work"), &case);
            assert_eq!(sr.get_data(), &sf, concat!($name, " seed {}"), case);
            cases += 1;
        }
        assert!(cases > 100, "only {cases} accepted");
    }};
}

#[test]
fn parity_latme() {
    check_latme!(
        f32,
        lapack_rs::latme::slatme,
        ffi::slatme_,
        140,
        "slatme",
        real
    );
    check_latme!(
        f64,
        lapack_rs::latme::dlatme,
        ffi::dlatme_,
        141,
        "dlatme",
        real
    );
    check_latme!(
        Complex<f32>,
        lapack_rs::latme::clatme,
        ffi::clatme_,
        142,
        "clatme",
        complex
    );
    check_latme!(
        Complex<f64>,
        lapack_rs::latme::zlatme,
        ffi::zlatme_,
        143,
        "zlatme",
        complex
    );
}

// ------------------------------------------------------- laran / larnd

fn seeds() -> Vec<[i32; 4]> {
    vec![
        [0, 0, 0, 1],
        [1988, 1989, 1990, 1991],
        [4095, 4095, 4095, 4095],
        [1, 2, 3, 5],
        [0, 1, 2, 4093],
        [3000, 17, 4001, 1],
    ]
}

fn seed_fa(seed: [i32; 4]) -> FortranArray<i32> {
    FortranArray::new(&seed, &[4])
}

#[test]
fn parity_laran() {
    for seed in seeds() {
        let (mut sr, mut sf) = (seed_fa(seed), seed);
        let (mut dr, mut df) = (seed_fa(seed), seed);
        for k in 0..2000 {
            let (a, b) = (lapack_rs::laran::slaran(&mut sr), unsafe {
                ffi::slaran_(sf.as_mut_ptr())
            });
            assert_eq!(a.to_bits(), b.to_bits(), "slaran seed={seed:?} k={k}");
            assert_eq!(sr.get_data(), &sf, "slaran seed state {seed:?} k={k}");
            let (a, b) = (lapack_rs::laran::dlaran(&mut dr), unsafe {
                ffi::dlaran_(df.as_mut_ptr())
            });
            assert_eq!(a.to_bits(), b.to_bits(), "dlaran seed={seed:?} k={k}");
            assert_eq!(dr.get_data(), &df, "dlaran seed state {seed:?} k={k}");
        }
    }
}

#[test]
fn parity_larnd() {
    for seed in seeds() {
        // outside the documented range the Fortran result is undefined
        for idist in 1..=5 {
            let (mut sr, mut sf) = (seed_fa(seed), seed);
            let (mut dr, mut df) = (seed_fa(seed), seed);
            let (mut cr, mut cf) = (seed_fa(seed), seed);
            let (mut zr, mut zf) = (seed_fa(seed), seed);
            for k in 0..500 {
                let case = format!("seed={seed:?} idist={idist} k={k}");
                if idist <= 3 {
                    let a = lapack_rs::larnd::slarnd(idist, &mut sr);
                    let b = unsafe { ffi::slarnd_(&idist, sf.as_mut_ptr()) };
                    assert_eq!(a.to_bits(), b.to_bits(), "slarnd {case}");
                    let a = lapack_rs::larnd::dlarnd(idist, &mut dr);
                    let b = unsafe { ffi::dlarnd_(&idist, df.as_mut_ptr()) };
                    assert_eq!(a.to_bits(), b.to_bits(), "dlarnd {case}");
                }
                let a: Complex<f32> = lapack_rs::larnd::clarnd(idist, &mut cr);
                let b = unsafe { ffi::clarnd_(&idist, cf.as_mut_ptr()) };
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "clarnd {case}"
                );
                let a: Complex<f64> = lapack_rs::larnd::zlarnd(idist, &mut zr);
                let b = unsafe { ffi::zlarnd_(&idist, zf.as_mut_ptr()) };
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "zlarnd {case}"
                );
                assert_eq!(cr.get_data(), &cf);
                assert_eq!(zr.get_data(), &zf);
            }
        }
    }
}
