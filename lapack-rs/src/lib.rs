//! # lapack-rs
//!
//! A pure Rust implementation of LAPACK (Linear Algebra Package) operations.
//!
//! ## Features
//!
//! * Pure Rust implementation
//! * Safe wrapper interfaces for linear algebra operations
//! * Support for both real and complex numbers
//!
//! ## Performance
//!
//! While this implementation prioritizes safety and pure Rust implementation,
//! we strive to maintain performance comparable to traditional LAPACK implementations.
//!
//! ## Safety
//!
//! This crate uses safe Rust by default. Operations that could potentially cause
//! undefined behavior (such as matrix dimensions mismatch) return `Result` types
//! instead of panicking.
//!
//! ## Contributing
//!
//! Contributions are welcome! Please feel free to submit a Pull Request.
//!
//! ## License
//!
//! This project is licensed under the MIT License - see the LICENSE file for details.
//!
//! ## References
//!
//! * Original LAPACK: <http://www.netlib.org/lapack>
//! * LAPACK Users' Guide Third Edition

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
#![deny(missing_docs)]
#![deny(missing_debug_implementations)]
#![deny(clippy::missing_panics_doc)]
#![allow(clippy::cognitive_complexity)]
#![allow(clippy::collapsible_else_if)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::too_many_lines)]
#![cfg_attr(test, deny(rust_2018_idioms))]

/// Internal numeric helpers. Private: not part of the public API.
mod helpers;

/// The crate error type and its correspondence to LAPACK's INFO
pub mod error;

/// Typed replacements for LAPACK's CHARACTER*1 option arguments
pub mod options;

/// BLAS implementations
pub mod blas;

/// ieeeck implementation
pub mod ieeeck;

/// isnan implementation
pub mod isnan;

/// lacgv implementation
pub mod lacgv;

/// lamch implementation
pub mod lamch;

/// lassq implementation
pub mod lassq;

/// labad implementation
pub mod labad;

/// lacrt implementation
pub mod lacrt;

/// laisnan implementation
pub mod laisnan;

/// laesy implementation
pub mod laesy;

/// ilalc implementation
pub mod ilalc;

/// imax1 implementation
pub mod imax1;

/// ilalr implementation
pub mod ilalr;

/// lacpy implementation
pub mod lacpy;

/// lange implementation
pub mod lange;

/// lae2 implementation
pub mod lae2;

/// laev2 implementation
pub mod laev2;

/// las2 implementation
pub mod las2;

/// lasv2 implementation
pub mod lasv2;

/// lampr implementation
pub mod lapmr;

/// laset implementation
pub mod laset;

/// lapy2 implementation
pub mod lapy2;

/// lapy3 implementation
pub mod lapy3;

/// larscl2 implementation
pub mod larscl2;

/// lartg implementation
pub mod lartg;

/// lartgp implementation
pub mod lartgp;

/// lartgs implementation
pub mod lartgs;

/// sum1 implementation
pub mod sum1;

/// roundup_lwork implementation
pub mod roundup_lwork;

/// lanst implementation
pub mod lanst;

/// lansy implementation
pub mod lansy;

/// lanhe implementation
pub mod lanhe;

/// lanhs implementation
pub mod lanhs;

/// lansp implementation
pub mod lansp;

/// lanhp implementation
pub mod lanhp;

/// lansb implementation
pub mod lansb;

/// lanhb implementation
pub mod lanhb;

/// langb implementation
pub mod langb;

/// lantr implementation
pub mod lantr;

/// langt implementation
pub mod langt;

/// laswp implementation
pub mod laswp;

/// ilaprec implementation
pub mod ilaprec;

/// ilauplo implementation
pub mod ilauplo;

/// ilatrans implementation
pub mod ilatrans;

/// csrscl implementation
pub mod csrscl;

/// rscl implementation
pub mod rscl;

/// getf2 implementation
pub mod getf2;

/// potf2 implementation
pub mod potf2;

/// lamrg implementation
pub mod lamrg;

/// ladiv implementation
pub mod ladiv;

/// larfg implementation
pub mod larfg;

/// larf implementation
pub mod larf;

/// larft_lvl2 implementation
pub mod larft_lvl2;

/// larft implementation
pub mod larft;

/// larf1f implementation
pub mod larf1f;

/// larf1l implementation
pub mod larf1l;

/// larfb implementation
pub mod larfb;

/// lacn2 implementation
pub mod lacn2;

/// lamc3 implementation
pub mod lamc3;

/// iparmq implementation
pub mod iparmq;

/// laruv implementation
pub mod laruv;

/// ilaenv implementation
pub mod ilaenv;

/// larnv implementation
pub mod larnv;

/// geqr2 implementation
pub mod geqr2;

/// geqrf implementation
pub mod geqrf;

/// org2r/ung2r implementation
pub mod org2r;

/// orm2r/unm2r implementation
pub mod orm2r;

/// orgqr/ungqr implementation
pub mod orgqr;

/// ormqr/unmqr implementation
pub mod ormqr;

/// gelq2 implementation
pub mod gelq2;

/// gelqf implementation
pub mod gelqf;

/// orgl2/ungl2 implementation
pub mod orgl2;

/// orml2/unml2 implementation
pub mod orml2;

/// orglq/unglq implementation
pub mod orglq;

/// ormlq/unmlq implementation
pub mod ormlq;

/// iparam2stage implementation
pub mod iparam2stage;

/// ilaenv2stage implementation
pub mod ilaenv2stage;

/// laed6 implementation
pub mod laed6;

/// la_wwaddw implementation
pub mod la_wwaddw;

/// laed5 implementation
pub mod laed5;

/// lasd5 implementation
pub mod lasd5;

/// lanv2 implementation
pub mod lanv2;

/// la_lin_berr implementation
pub mod la_lin_berr;

/// lasdt implementation
pub mod lasdt;

/// lag2 implementation
pub mod lag2;

/// getc2 implementation
pub mod getc2;

/// gesc2 implementation
pub mod gesc2;

/// laneg implementation
pub mod laneg;

/// lacrm implementation
pub mod lacrm;

/// lapmt implementation
pub mod lapmt;

/// iladiag implementation
pub mod iladiag;

/// chla_transtype implementation
pub mod chla_transtype;

/// lsamen implementation
pub mod lsamen;

/// ilaver implementation
pub mod ilaver;

/// lacp2 implementation
pub mod lacp2;

/// syswapr implementation
pub mod syswapr;

/// heswapr implementation
pub mod heswapr;

/// lasy2 implementation
pub mod lasy2;

/// laln2 implementation
pub mod laln2;

/// laqr1 implementation
pub mod laqr1;

/// lagv2 implementation
pub mod lagv2;

/// larfy implementation
pub mod larfy;

/// larfx implementation
pub mod larfx;

/// lasq3 implementation
pub mod lasq3;

/// lasq4 implementation
pub mod lasq4;

/// lasq5 implementation
pub mod lasq5;

/// lasq6 implementation
pub mod lasq6;

/// lasrt implementation
pub mod lasrt;

/// lasq2 implementation
pub mod lasq2;

/// lascl implementation
pub mod lascl;

/// lasq1 implementation
pub mod lasq1;

/// lasr implementation
pub mod lasr;

/// bdsqr implementation
pub mod bdsqr;

/// lahr2 implementation
pub mod lahr2;

/// trexc implementation
pub mod trexc;

/// latrs implementation
pub mod latrs;

/// geev implementation
pub mod geev;

/// trevc3 implementation
pub mod trevc3;

/// hseqr implementation
pub mod hseqr;

/// laqr0 implementation (and laqr4)
pub mod laqr0;

/// laqr2 implementation (and laqr3)
pub mod laqr2;

/// laqr5 implementation
pub mod laqr5;

/// laexc implementation
pub mod laexc;

/// lahqr implementation
pub mod lahqr;

/// gebal implementation
pub mod gebal;

/// gebak implementation
pub mod gebak;

/// orghr implementation
pub mod orghr;

/// ormhr implementation
pub mod ormhr;

/// gehrd implementation
pub mod gehrd;

/// gehd2 implementation
pub mod gehd2;

/// gebd2 implementation
pub mod gebd2;

/// orgbr implementation
pub mod orgbr;

/// ormbr implementation
pub mod ormbr;

/// labrd implementation
pub mod labrd;

/// gebrd implementation
pub mod gebrd;

/// gesvd implementation
pub mod gesvd;

/// sterf implementation
pub mod sterf;

/// steqr implementation
pub mod steqr;

/// sytd2 implementation
pub mod sytd2;

/// latrd implementation
pub mod latrd;

/// sytrd implementation
pub mod sytrd;

/// org2l implementation
pub mod org2l;

/// orgql implementation
pub mod orgql;

/// orgtr implementation
pub mod orgtr;

/// syev implementation
pub mod syev;

/// lasd4 implementation
pub mod lasd4;

/// lasd8 implementation
pub mod lasd8;

/// lasd7 implementation
pub mod lasd7;

/// lasd2 implementation
pub mod lasd2;

/// lasd3 implementation
pub mod lasd3;

/// lasd6 implementation
pub mod lasd6;

/// lasd1 implementation
pub mod lasd1;

/// lasdq implementation
pub mod lasdq;

/// lasd0 implementation
pub mod lasd0;

/// lasda implementation
pub mod lasda;

/// gesdd implementation
pub mod gesdd;

/// bdsdc implementation
pub mod bdsdc;

/// larcm implementation
pub mod larcm;
