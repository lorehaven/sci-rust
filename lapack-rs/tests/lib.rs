//! lapack-rs tests

#![forbid(unsafe_code)]
#![deny(clippy::all)]
#![deny(clippy::cargo)]
#![deny(clippy::complexity)]
#![deny(clippy::correctness)]
#![deny(clippy::nursery)]
#![deny(clippy::pedantic)]
#![deny(clippy::perf)]
#![deny(clippy::style)]
#![deny(clippy::suspicious)]
#![deny(clippy::missing_panics_doc)]
#![allow(clippy::cognitive_complexity)]
#![allow(clippy::collapsible_else_if)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::too_many_lines)]
// Test code builds small matrices from loop counters and compares exact,
// hand-computed results.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::useless_vec
)]
#![cfg_attr(test, deny(rust_2018_idioms))]

#[cfg(test)]
mod test_suite {

    #[test]
    const fn test_stub() {}

    mod blas {
        mod asum;
        mod axpby;
        mod axpy;
        mod cabs1;
        mod copy;
        mod dot;
        mod gbmv;
        mod gemm;
        mod gemv;
        mod ger;
        mod iamax;
        mod rot;
        mod sbmv;
        mod scal;
        mod spmv;
        mod spr;
        mod spr2;
        mod swap;
        mod symm;
        mod symv;
        mod syr;
        mod syr2;
        mod syr2k;
        mod syrk;
        mod tbmv;
        mod tbsv;
        mod tpmv;
        mod tpsv;
        mod trmm;
        mod trmv;
        mod trsm;
        mod trsv;
    }
    mod bdsqr;
    mod chla_transtype;
    mod csrscl;
    mod gebd2;
    mod gebrd;
    mod gelq2;
    mod gelqf;
    mod geqr2;
    mod geqrf;
    mod gesc2;
    mod gesvd;
    mod getc2;
    mod getf2;
    mod heswapr;
    mod iladiag;
    mod ilaenv;
    mod ilaenv2stage;
    mod ilalc;
    mod ilalr;
    mod ilaprec;
    mod ilatrans;
    mod ilauplo;
    mod ilaver;
    mod imax1;
    mod iparam2stage;
    mod iparmq;
    mod la_lin_berr;
    mod la_wwaddw;
    mod labad;
    mod lacgv;
    mod lacn2;
    mod lacp2;
    mod lacpy;
    mod lacrm;
    mod lacrt;
    mod ladiv;
    mod lae2;
    mod laed5;
    mod laed6;
    mod laesy;
    mod laev2;
    mod lag2;
    mod lagv2;
    mod laln2;
    mod lamc3;
    mod lamrg;
    mod laneg;
    mod langb;
    mod lange;
    mod langt;
    mod lanhb;
    mod lanhe;
    mod lanhp;
    mod lanhs;
    mod lansb;
    mod lansp;
    mod lanst;
    mod lansy;
    mod lantr;
    mod lanv2;
    mod lapmr;
    mod lapmt;
    mod lapy2;
    mod lapy3;
    mod laqr1;
    mod larf;
    mod larf1f;
    mod larf1l;
    mod larfb;
    mod larfg;
    mod larft;
    mod larft_lvl2;
    mod larfx;
    mod larfy;
    mod larnv;
    mod larscl2;
    mod lartg;
    mod lartgp;
    mod lartgs;
    mod laruv;
    mod las2;
    mod lascl;
    mod lasd5;
    mod lasdt;
    mod laset;
    mod lasq1;
    mod lasq2;
    mod lasq3;
    mod lasq4;
    mod lasq5;
    mod lasq6;
    mod lasr;
    mod lasrt;
    mod lassq;
    mod lasv2;
    mod laswp;
    mod lasy2;
    mod lsamen;
    mod org2r;
    mod orgbr;
    mod orgl2;
    mod orglq;
    mod orgqr;
    mod orm2r;
    mod ormbr;
    mod orml2;
    mod ormlq;
    mod ormqr;
    mod potf2;
    mod rscl;
    mod sum1;
    mod syev;
    mod syswapr;
}
pub mod shared {
    pub mod bidiag;
    pub mod convert;
}
