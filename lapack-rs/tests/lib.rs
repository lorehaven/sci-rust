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
#![cfg_attr(test, deny(rust_2018_idioms))]

#[cfg(test)]
mod test_suite {

    #[test]
    const fn test_stub() {}

    mod blas {
        mod asum;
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
    mod csrscl;
    mod gelq2;
    mod gelqf;
    mod geqr2;
    mod geqrf;
    mod getf2;
    mod ilaenv;
    mod ilalc;
    mod ilalr;
    mod ilaprec;
    mod ilatrans;
    mod ilauplo;
    mod imax1;
    mod iparmq;
    mod labad;
    mod lacgv;
    mod lacn2;
    mod lacpy;
    mod lacrt;
    mod ladiv;
    mod lae2;
    mod laesy;
    mod laev2;
    mod lamc3;
    mod lamrg;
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
    mod lapmr;
    mod lapy2;
    mod lapy3;
    mod larf;
    mod larf1f;
    mod larf1l;
    mod larfb;
    mod larfg;
    mod larft;
    mod larft_lvl2;
    mod larnv;
    mod larscl2;
    mod lartg;
    mod lartgp;
    mod lartgs;
    mod laruv;
    mod las2;
    mod laset;
    mod lassq;
    mod lasv2;
    mod laswp;
    mod org2r;
    mod orgl2;
    mod orglq;
    mod orgqr;
    mod orm2r;
    mod orml2;
    mod ormlq;
    mod ormqr;
    mod potf2;
    mod rscl;
    mod sum1;
}
pub mod shared {
    pub mod convert;
}
