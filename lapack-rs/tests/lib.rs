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
    mod geqr2;
    mod geqrf;
    mod org2r;
    mod orgqr;
    mod ormqr;
    mod orm2r;
    mod gelq2;
    mod gelqf;
    mod orgl2;
    mod orml2;
    mod orglq;
    mod ormlq;
    mod getf2;
    mod ilalc;
    mod ilalr;
    mod ilaprec;
    mod ilatrans;
    mod ilauplo;
    mod imax1;
    mod ilaenv;
    mod iparmq;
    mod labad;
    mod lacgv;
    mod lacpy;
    mod lacrt;
    mod lae2;
    mod laesy;
    mod laev2;
    mod ladiv;
    mod lamrg;
    mod larf;
    mod larf1f;
    mod larf1l;
    mod larfb;
    mod lacn2;
    mod lamc3;
    mod larfg;
    mod larft;
    mod larft_lvl2;
    mod larnv;
    mod laruv;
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
    mod larscl2;
    mod lartg;
    mod lartgp;
    mod lartgs;
    mod las2;
    mod laset;
    mod lassq;
    mod lasv2;
    mod laswp;
    mod potf2;
    mod rscl;
    mod sum1;
}
pub mod shared {
    pub mod convert;
}
