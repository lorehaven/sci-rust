import subprocess
subprocess.check_call(['python3', 'asm_rcond.py'])
allow = open('/tmp/lapack-rs-translate/ALLOW.txt').read().rstrip('\n')
hdr = '''//! Condition numbers for extra-precise refinement: `la_gercond` and its relatives.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Each function estimates the infinity-norm condition number of
//! `op(A) * diag(c)` (`_c`: the scaling `c` is real, `cmode` chooses how it is
//! applied for the real routines; `_x`: the scaling `x` is a complex vector)
//! from the factorization of `A`, using the Higham estimator.
//!
//! # Arguments
//! - `trans`/`uplo`, `n`, `a`, `lda`, `af`, `ldaf`, `ipiv`: The matrix and its
//!   factorization (band routines also `kl`, `ku`, `ab`, `ldab`, `afb`, `ldafb`).
//! - `cmode`/`capply`, `c` or `x`: The scaling.
//! - `work`, `iwork`/`rwork`: Workspace.
//!
//! # Errors
//! The dimension arguments (`info` of the reference, as an error).
//!
//! # Returns
//! `Ok(cond)`; zero when the estimate is not available.

'''
uses = '''
use fortran_array::prelude::*;
use num::complex::Complex;
use num::{One, Zero};

use crate::error::{LapackError, Result};
use crate::gbtrs::{cgbtrs, dgbtrs, sgbtrs, zgbtrs};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{Trans, Uplo};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};
use crate::sytrs::{chetrs, csytrs, dsytrs, ssytrs, zhetrs, zsytrs};

type Fa<T> = FortranArray<T>;

/// Fortran `MAX(a, b)`.
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

/// `len` entries of `x` from the 1-based `start` as a dense array.
fn fwin<X: Number>(x: &Fa<X>, start: i32, len: i32) -> Fa<X> {
    let (s, l) = ((start - 1) as usize, len.max(0) as usize);
    if l == 0 {
        return FortranArray::new(&[X::zero()], &[1]);
    }
    FortranArray::new(&x.get_data()[s..s + l], &[l])
}

/// Writes `v` back to `x` from the 1-based `start`.
fn fput<X: Number>(x: &mut Fa<X>, start: i32, len: i32, v: &Fa<X>) {
    let (s, l) = ((start - 1) as usize, len.max(0) as usize);
    x.get_data_mut()[s..s + l].copy_from_slice(&v.get_data()[..l]);
}

'''
bodies = open('/tmp/lapack-rs-translate/gen/rcond_bodies.rs').read()
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/la_rcond.rs', 'w').write(hdr + allow + '\n' + uses + bodies)
