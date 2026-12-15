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

#![cfg_attr(not(feature = "unsafe"), forbid(unsafe_code))]
#![cfg_attr(
    feature = "unsafe",
    deny(unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)
)]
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

/// potrf2 (recursive Cholesky) implementation
pub mod potrf2;

/// potrf (blocked Cholesky) implementation
pub mod potrf;

/// sygs2 / hegs2 (unblocked generalized-to-standard reduction)
pub mod sygs2;

/// sygst / hegst (blocked generalized-to-standard reduction)
pub mod sygst;

/// sygv / hegv (generalized symmetric-definite eigenproblem driver)
pub mod sygv;

/// trsyl (Sylvester equation for quasi-triangular matrices)
pub mod trsyl;

/// laqtr (quasi-triangular solve with scaling)
pub mod laqtr;

/// trsna (condition numbers of eigenvalues and eigenvectors)
pub mod trsna;

/// trsen (reorder Schur form with condition numbers)
pub mod trsen;

/// gees / geesx (Schur factorization with ordering)
pub mod gees;

/// Jacobi SVD pre-processor: block Jacobi rotations on `A·diag(D)`.
pub mod gsvj0;

/// Jacobi SVD pre-processor for two column blocks.
pub mod gsvj1;

/// gesvj (SVD by one-sided Jacobi rotations)
pub mod gesvj;

/// laqp2 (unblocked pivoted QR kernel)
pub mod laqp2;

/// laqps (blocked pivoted QR kernel)
pub mod laqps;

/// getrf2 (recursive LU factorization)
pub mod getrf2;

/// getrf (blocked LU factorization)
pub mod getrf;

/// getrs (solve with LU factors)
pub mod getrs;

/// gesv (LU driver)
pub mod gesv;

/// trti2 (unblocked triangular inverse)
pub mod trti2;

/// trtri (triangular inverse)
pub mod trtri;

/// lag2s and friends (precision conversions)
pub mod lag2s;
/// largv / lartv / lar2v (vectors of plane rotations)
pub mod largv;
/// larra / larrb / larrc / larrf / larrj / larrk / larrr / lar1v (MRRR building blocks)
pub mod larr;
/// larrd (MRRR eigenvalue bisection)
pub mod larrd;
/// larre (MRRR root representations)
pub mod larre;
/// larrv (MRRR eigenvectors)
pub mod larrv;
/// lagtm / lascl2 / lapll / lags2 / laic1 / gtts2 / ptts2 (small auxiliaries)
pub mod lasmall;
/// lasyf_rook / lahef_rook (panel step of the blocked rook Bunch-Kaufman)
pub mod lasyf_rook;
/// ppcon / tpcon / lantp / pprfs / tprfs / ppsvx and packed equilibration
pub mod ppcon;
/// pptrf / pptrs / pptri / ppsv / ppequ (packed positive definite)
pub mod pptrf;
/// pvgrw (reciprocal pivot growth factors)
pub mod pvgrw;
/// sb2st_kernels / hb2st_kernels (bulge-chasing kernels of the two-stage tridiagonalization)
pub mod sb2st_kernels;
/// sbev_2stage / sbevd_2stage / sbevx_2stage and the Hermitian band forms
pub mod sbev_2stage;
/// sptrf and friends (packed symmetric / Hermitian indefinite)
pub mod sptrf;
/// stegr (MRRR tridiagonal eigensolver, LAPACK 3.0 interface)
pub mod stegr;
/// stemr (MRRR tridiagonal eigensolver)
pub mod stemr;
/// syconvf / syconvf_rook (conversion between the sytrf and sytrf_rk formats)
pub mod syconvf;
/// syev_2stage / syevd_2stage / syevx_2stage / syevr_2stage and the Hermitian forms
pub mod syev_2stage;
/// syevr / heevr (MRRR symmetric / Hermitian eigensolver)
pub mod syevr;
/// sygv_2stage / hegv_2stage (generalized eigenvalues, two-stage)
pub mod sygv_2stage;
/// sysv_rook / hesv_rook (driver for the rook Bunch-Kaufman factorization)
pub mod sysv_rook;
/// sytf2_rook / hetf2_rook (unblocked rook-pivoting Bunch-Kaufman)
pub mod sytf2_rook;
/// sytrd_2stage / hetrd_2stage (two-stage tridiagonalization)
pub mod sytrd_2stage;
/// sytrd_sb2st / hetrd_hb2st (second stage of the two-stage tridiagonalization)
pub mod sytrd_sb2st;
/// sytrd_sy2sb / hetrd_he2hb (first stage of the two-stage tridiagonalization)
pub mod sytrd_sy2sb;
/// sytrf_aa / hetrf_aa and the panel lasyf_aa / lahef_aa (Aasen's factorization)
pub mod sytrf_aa;
/// sytrf_aa_2stage / hetrf_aa_2stage (blocked two-stage Aasen factorization)
pub mod sytrf_aa_2stage;
/// sytrf_rook / hetrf_rook (blocked rook-pivoting Bunch-Kaufman)
pub mod sytrf_rook;
/// sytri2 / sytri2x / hetri2 / hetri2x (blocked inverse from a Bunch-Kaufman factorization)
pub mod sytri2;
/// sytri_3 / hetri_3 and the blocked kernels (inverse from the rk factorization)
pub mod sytri_3;
/// sytri_rook / hetri_rook (inverse from the rook Bunch-Kaufman factorization)
pub mod sytri_rook;
/// sytrs_3 / hetrs_3 (solve with the rk Bunch-Kaufman factorization)
pub mod sytrs_3;
/// sytrs_aa / sysv_aa and Hermitian forms (solves with an Aasen factorization)
pub mod sytrs_aa;
/// sytrs_aa_2stage / sysv_aa_2stage and Hermitian forms
pub mod sytrs_aa_2stage;
/// sytrs_rook / hetrs_rook (solve with the rook Bunch-Kaufman factorization)
pub mod sytrs_rook;
/// tptri / tptrs (packed triangular inverse and solve)
pub mod tptri;
/// trtrs (triangular solve)
pub mod trtrs;

/// lauu2 (unblocked U*U^H)
pub mod lauu2;

/// bdsvdmr3 implementation
pub mod bdsvdmr3;
/// gesvdmr3 implementation
pub mod gesvdmr3;
/// lallm implementation
pub mod lallm;
/// lauum (blocked U*U^H)
pub mod lauum;
/// stebr implementation
pub mod stebr;

/// potrs (solve with Cholesky factor)
pub mod potrs;

/// potri (inverse from Cholesky factor)
pub mod potri;

/// posv (Cholesky driver)
pub mod posv;

/// getri (inverse from LU factors)
pub mod getri;

/// gecon (condition estimate from LU factors)
pub mod gecon;

/// trcon (condition estimate, triangular)
pub mod trcon;

/// gels (least squares via QR/LQ)
pub mod gels;

/// geequ / geequb (equilibration scalings)
pub mod geequ;

/// gerfs (iterative refinement for general systems)
pub mod gerfs;

pub mod porfs;

/// trrfs (error bounds for triangular systems)
pub mod trrfs;

/// gesvx (expert driver for general systems)
pub mod gesvx;

/// posvx (expert driver for positive definite systems)
pub mod posvx;

/// gttrf (tridiagonal LU)
pub mod gttrf;

/// gttrs (tridiagonal solve with LU factors)
pub mod gttrs;

/// gtsv (tridiagonal driver)
pub mod gtsv;

/// gtcon (tridiagonal condition estimate)
pub mod gtcon;

/// gtrfs (tridiagonal iterative refinement)
pub mod gtrfs;

/// gtsvx (tridiagonal expert driver)
pub mod gtsvx;

/// pttrf (positive definite tridiagonal factorization)
pub mod pttrf;

/// pttrs (positive definite tridiagonal solve)
pub mod pttrs;

/// ptsv (positive definite tridiagonal driver)
pub mod ptsv;

/// lanht (Hermitian tridiagonal norm)
pub mod lanht;

/// ptcon (positive definite tridiagonal condition estimate)
pub mod ptcon;

/// ptrfs (positive definite tridiagonal refinement)
pub mod ptrfs;

/// ptsvx (positive definite tridiagonal expert driver)
pub mod ptsvx;

/// gbtf2 (unblocked band LU)
pub mod gbtf2;

/// gbtrf (blocked band LU)
pub mod gbtrf;

/// gbtrs (band solve with LU factors)
pub mod gbtrs;

/// gbsv (band driver)
pub mod gbsv;

/// latbs (scaled triangular band solve)
pub mod latbs;

/// gbcon (band condition estimate)
pub mod gbcon;

/// gbrfs (band iterative refinement)
pub mod gbrfs;

/// gbequ (band equilibration factors)
pub mod gbequ;

/// laqgb (band equilibration)
pub mod laqgb;

/// lantb (triangular band norm)
pub mod lantb;

/// gbsvx (band expert driver)
pub mod gbsvx;

/// pbtf2 (unblocked band Cholesky)
pub mod pbtf2;

/// pbtrf (blocked band Cholesky)
pub mod pbtrf;

/// pbtrs (band Cholesky solve)
pub mod pbtrs;

/// pbsv (band Cholesky driver)
pub mod pbsv;

/// pbequ (band Cholesky equilibration)
pub mod pbequ;

/// laqsb (symmetric band equilibration)
pub mod laqsb;

/// pbcon (band Cholesky condition estimate)
pub mod pbcon;

/// pbrfs (band Cholesky refinement)
pub mod pbrfs;

/// pbsvx (band Cholesky expert driver)
pub mod pbsvx;

/// sytf2 (unblocked Bunch-Kaufman)
pub mod sytf2;

/// lasyf (panel Bunch-Kaufman)
pub mod lasyf;

/// sytrf (blocked Bunch-Kaufman)
pub mod sytrf;

/// sytrs (Bunch-Kaufman solve)
pub mod sytrs;

/// sytri (Bunch-Kaufman inverse)
pub mod sytri;

/// sytrs2 and syconv (Bunch-Kaufman solve via converted factors)
pub mod sytrs2;

/// sycon (Bunch-Kaufman condition estimate)
pub mod sycon;

/// syrfs (Bunch-Kaufman refinement)
pub mod syrfs;

/// sysv (Bunch-Kaufman driver)
pub mod sysv;

/// sysvx (Bunch-Kaufman expert driver)
pub mod sysvx;

/// geql2 (unblocked QL)
pub mod geql2;

/// gerq2 (unblocked RQ)
pub mod gerq2;

/// geqlf and gerqf (blocked QL and RQ)
pub mod geqlf;

/// ormrq and ormr2 (apply the Q of an RQ factorization)
pub mod ormrq;

/// orgr2 (generate Q of an RQ factorization, unblocked)
pub mod orgr2;

/// orgrq (generate Q of an RQ factorization)
pub mod orgrq;

/// larfgp (reflector with non-negative beta)
pub mod larfgp;

/// geqr2p (unblocked QR with non-negative diagonal)
pub mod geqr2p;

/// geqrfp (blocked QR with non-negative diagonal)
pub mod geqrfp;

/// geqrt, geqrt2 and geqrt3 (compact WY QR)
pub mod geqrt;

/// gemqrt (apply the Q of a compact WY QR)
pub mod gemqrt;

/// gelqt and gelqt3 (compact WY LQ)
pub mod gelqt;

/// gemlqt (apply the Q of a compact WY LQ)
pub mod gemlqt;

/// tprfb (triangular-pentagonal block reflector)
pub mod tprfb;

/// tpqrt, tpqrt2 and tpmqrt (triangular-pentagonal QR)
pub mod tpqrt;

/// latsqr and lamtsqr (tall-skinny QR)
pub mod latsqr;

/// laswlq and lamswlq (short-wide LQ)
pub mod laswlq;

/// geqr, gemqr, gelq and gemlq (QR/LQ with automatic blocking)
pub mod geqr;

/// getsls (least squares via tall-skinny QR / short-wide LQ)
pub mod getsls;

/// ggbal (balance a matrix pair)
pub mod ggbal;

/// ggbak (back-transform eigenvectors of a balanced pair)
pub mod ggbak;

/// gghd3 (blocked Hessenberg-triangular reduction)
pub mod gghd3;
/// gghrd (generalized Hessenberg reduction)
pub mod gghrd;
/// laqz0 (aggressive early deflation QZ iteration)
pub mod laqz;
/// claqz0 / zlaqz0 (complex aggressive early deflation QZ iteration)
pub mod laqz_complex;

/// hgeqz (QZ iteration)
pub mod hgeqz;

/// tgevc (generalized eigenvectors)
pub mod tgevc;

/// ggev (generalized eigenvalue driver)
pub mod ggev;
/// ggev3 (generalized eigenvalue driver using gghd3 and laqz0)
pub mod ggev3;
/// ggevx (generalized eigenvalue driver with balancing and condition numbers)
pub mod ggevx;

/// gges (generalized Schur factorization with optional ordering)
pub mod gges;
/// gges3 (generalized Schur factorization using gghd3 and laqz0)
pub mod gges3;
/// ggesx (generalized Schur factorization with ordering and condition numbers)
pub mod ggesx;

/// orhr_col / unhr_col (Householder reconstruction) and the modified LU helpers
pub mod orhr_col;

/// larfb_gett (block reflector on a triangular-pentagonal pair)
pub mod larfb_gett;
/// orm22 / unm22 (multiply by a banded orthogonal matrix)
pub mod orm22;

/// orgtsqr, orgtsqr_row and getsqrhrt
pub mod orgtsqr;

/// tgsna (condition numbers of generalized eigenvalues / eigenvectors)
pub mod tgsna;

/// latdf (Dif estimate contribution)
pub mod latdf;

/// tgsy2 (small generalized Sylvester solver)
pub mod tgsy2;

/// tgsyl (generalized Sylvester equation, blocked)
pub mod tgsyl;

/// tgex2 (swap adjacent diagonal blocks of a generalized Schur pair)
pub mod tgex2;

/// tgexc (reorder the generalized Schur decomposition)
pub mod tgexc;

/// tgsen (reorder the generalized Schur form around selected eigenvalues)
pub mod tgsen;

/// tplqt, tplqt2 and tpmlqt (triangular-pentagonal LQ)
pub mod tplqt;

/// larz, larzt and larzb (RZ reflectors)
pub mod larz;

/// latrz (RZ factorization of a trapezoidal matrix)
pub mod latrz;

/// tzrzf (blocked RZ factorization)
pub mod tzrzf;

/// ormrz and ormr3 (apply the Q of an RZ factorization)
pub mod ormrz;

/// poequ / poequb (equilibration for positive definite matrices)
pub mod poequ;

/// laqge (apply geequ scalings)
pub mod laqge;

/// laqsy / laqhe (apply poequ scalings)
pub mod laqsy;

/// gejsv (preconditioned Jacobi SVD)
pub mod gejsv;

/// pocon (condition estimate from a Cholesky factor)
pub mod pocon;

/// geqp3 (QR with column pivoting)
pub mod geqp3;

/// geevx (expert eigenvalue driver)
pub mod geevx;

/// orm2l / ormql (apply Q from a QL factorization)
pub mod ormql;

/// ormtr / unmtr (apply Q from sytrd / hetrd)
pub mod ormtr;

/// lagtf (LU of a shifted tridiagonal matrix)
pub mod lagtf;

/// lagts (solve with the lagtf factorization)
pub mod lagts;

/// laebz (bisection kernel)
pub mod laebz;

/// stebz (eigenvalues of a symmetric tridiagonal matrix by bisection)
pub mod stebz;

/// stein (eigenvectors by inverse iteration)
pub mod stein;

/// syevx / heevx (selected eigenvalues and eigenvectors)
pub mod syevx;

/// syevd / heevd (divide and conquer eigensolver)
pub mod syevd;

/// stevx (selected eigenpairs of a symmetric tridiagonal matrix)
pub mod stevx;

/// bdsvdx (selected singular values/vectors of a bidiagonal matrix)
pub mod bdsvdx;

/// gesvdx (selected singular triplets)
pub mod gesvdx;

/// laed4 (secular equation root)
pub mod laed4;

/// laed2 (merge and deflate for divide and conquer)
pub mod laed2;

/// laed3 (secular equation roots and eigenvector update)
pub mod laed3;

/// laed1 (rank-one update of a diagonal eigensystem)
pub mod laed1;

/// laeda (Z vector for the divide-and-conquer merge)
pub mod laeda;

/// laed9 (secular equation roots, eigenvectors)
pub mod laed9;

/// laed8 (merge and deflate, with rotation history)
pub mod laed8;
/// laed8_br implementation
pub mod laed8_br;

/// laed7 (rank-one update with eigenvector history)
pub mod laed7;

/// laed0 (divide and conquer driver)
pub mod laed0;

/// stedc (divide and conquer tridiagonal eigensolver)
pub mod stedc;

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

/// la_*rfsx_extended implementation
pub mod la_rfsx_extended;
/// lamc1..lamc5 implementation
pub mod lamc;
/// lamc3 implementation
pub mod lamc3;
/// *rfsx implementation
pub mod rfsx;
/// second / dsecnd timers
pub mod second;
/// *svxx implementation
pub mod svxx;
/// extra-precision BLAS_*_X kernels
pub mod xblas;
/// xerbla / xerbla_array messages
pub mod xerbla;

/// iparmq implementation
pub mod iparmq;

/// laruv implementation
pub mod laruv;

/// ilaenv implementation
pub mod ilaenv;

/// larnv implementation
pub mod larnv;

/// laran (test-matrix generator LCG)
pub mod laran;

/// larnd (test-matrix generator random numbers)
pub mod larnd;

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

pub mod lahr2;

/// trexc implementation
pub mod trexc;

/// latps (packed triangular solve with scaling)
pub mod latps;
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

pub mod disna;
/// geqp3rk (truncated QR with column pivoting)
pub mod geqp3rk;
/// laein (inverse iteration for one Hessenberg eigenvector)
pub mod laein;
/// laic1 (incremental condition estimation step)
pub mod laic1;
/// lanhf (norm of a Hermitian RFP matrix)
pub mod lanhf;
/// lansf (norm of a symmetric RFP matrix)
pub mod lansf;
/// laqp2rk (truncated pivoted QR, unblocked step)
pub mod laqp2rk;
/// laqp3rk (truncated pivoted QR, blocked step)
pub mod laqp3rk;
/// larmm (overflow-avoiding scale factor)
pub mod larmm;
/// opgtr / upgtr (generate Q from packed tridiagonal reduction)
pub mod opgtr;
/// opmtr / upmtr (apply Q from packed tridiagonal reduction)
pub mod opmtr;
/// pbstf (split Cholesky factorization of a band matrix)
pub mod pbstf;
/// pteqr (positive definite tridiagonal eigenproblem)
pub mod pteqr;
/// sbev / sbevd / sbevx and Hermitian forms (band eigenproblems)
pub mod sbev;
/// sbgst / hbgst (reduction of a banded generalized eigenproblem)
pub mod sbgst;
/// sbgv / sbgvd / sbgvx and Hermitian forms (banded generalized eigenproblems)
pub mod sbgv;
/// sbtrd / hbtrd (band tridiagonal reduction)
pub mod sbtrd;
/// spev / spevd / spevx and Hermitian forms (packed eigenproblems)
pub mod spev;
/// spgst / hpgst (reduction of a packed generalized eigenproblem)
pub mod spgst;
/// spgv / spgvd / spgvx and Hermitian forms (packed generalized eigenproblems)
pub mod spgv;
/// sptrd / hptrd (packed tridiagonal reduction)
pub mod sptrd;
/// stev / stevd (tridiagonal eigenproblems)
pub mod stev;

/// ggqrf and ggrqf (generalized QR and RQ factorizations)
pub mod ggqrf;

/// gglse and ggglm (constrained least squares, Gauss-Markov)
pub mod gglse;

/// gelsy (least squares by complete orthogonal factorization)
pub mod gelsy;

/// gelss (least squares by SVD)
pub mod gelss;

/// gelst (least squares by blocked QR or LQ)
pub mod gelst;

/// lals0, lalsa and lalsd (divide-and-conquer least squares kernels)
pub mod lals;

/// gelsd (least squares by divide-and-conquer SVD)
pub mod gelsd;

/// gbbrd (band matrix to bidiagonal form)
pub mod gbbrd;

/// orbdb, bbcsd, orcsd and the unitary forms (CS decomposition)
pub mod csd;

/// dsgesv, dsposv, zcgesv and zcposv (mixed-precision iterative refinement)
pub mod mixed;

/// trsyl3 and latrs3 (blocked Sylvester and triangular solvers)
pub mod trsyl3;

/// trevc and hsein (eigenvectors of quasi-triangular and Hessenberg matrices)
pub mod trevc;

/// tgsja, ggsvp3 and ggsvd3 (generalized SVD)
pub mod gsvd;

/// gedmd (dynamic mode decomposition)
pub mod gedmd;
/// gedmdq (dynamic mode decomposition with QR compression)
pub mod gedmdq;
/// gesvdq (SVD with QR preconditioner)
pub mod gesvdq;

/// stevr (tridiagonal eigenproblem, MRRR)
pub mod stevr;
/// sygvd / hegvd (generalized eigenproblem, divide and conquer)
pub mod sygvd;
/// sygvx / hegvx (generalized eigenproblem, selected eigenvalues)
pub mod sygvx;
/// tbtrs, tbcon and tbrfs (triangular band solve, condition, refinement)
pub mod tbtrs;

/// pstf2 and pstrf (Cholesky with complete pivoting)
pub mod pstrf;

/// syequb and heequb (equilibration of symmetric matrices to powers of the radix)
pub mod syequb;

/// trttf, tfttr, tpttf, tfttp, trttp and tpttr (full, packed and RFP conversions)
pub mod rfp;

/// pftrf, pftri, pftrs, tftri and tfsm (Cholesky and triangular solves in RFP format)
pub mod rfpdrv;

/// la_geamv, la_gbamv, la_syamv and la_heamv (componentwise absolute products)
pub mod la_amv;

/// la_gercond, la_gbrcond, la_porcond, la_syrcond, la_hercond (+ _c, _x forms)
pub mod la_rcond;

/// larot (test-matrix generator)
pub mod larot;

/// lakf2 (test-matrix generator)
pub mod lakf2;

/// latm1 (test-matrix generator)
pub mod latm1;

/// lahilb (test-matrix generator)
pub mod lahilb;

/// latm2 (test-matrix generator)
pub mod latm2;

/// latm3 (test-matrix generator)
pub mod latm3;

/// latm5 (test-matrix generator)
pub mod latm5;

/// latm6 (test-matrix generator)
pub mod latm6;

/// latm7 (test-matrix generator)
pub mod latm7;

/// laror (test-matrix generator)
pub mod laror;

/// large (test-matrix generator)
pub mod large;

/// lagge (test-matrix generator)
pub mod lagge;

/// lagsy (test-matrix generator)
pub mod lagsy;

/// laghe (test-matrix generator)
pub mod laghe;

/// latme (test-matrix generator)
pub mod latme;

/// latmr (test-matrix generator)
pub mod latmr;

/// latms (test-matrix generator)
pub mod latms;

/// latmt (test-matrix generator)
pub mod latmt;

/// lahilb_cplx (complex test-matrix generator)
pub mod lahilb_cplx;
