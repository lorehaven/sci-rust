//! Applies a (Givens) rotation to two adjacent rows or columns, with the corner elements held in separate variables.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! SLAROT applies a (Givens) rotation to two adjacent rows or
//! columns, where one element of the first and/or last column/row
//! for use on matrices stored in some format other than GE, so
//! that elements of the matrix may be used or modified for which
//! no array element is provided.
//!
//! One example is a symmetric matrix in SB format (bandwidth=4), for
//! which UPLO='L':  Two adjacent rows will have the format:
//!
//! row j:     C> C> C> C> C> .  .  .  .
//! row j+1:      C> C> C> C> C> .  .  .  .
//!
//! '*' indicates elements for which storage is provided,
//! '.' indicates elements for which no storage is provided, but
//! are not necessarily zero; their values are determined by
//! symmetry.  ' ' indicates elements which are necessarily zero,
//! and have no storage provided.
//!
//! Those columns which have two '*'s can be handled by SROT.
//! Those columns which have no '*'s can be ignored, since as long
//! as the Givens rotations are carefully applied to preserve
//! symmetry, their values are determined.
//! Those columns which have one '*' have to be handled separately,
//! by using separate variables "p" and "q":
//!
//! row j:     C> C> C> C> C> p  .  .  .
//! row j+1:   q  C> C> C> C> C> .  .  .  .
//!
//! The element p would have to be set correctly, then that column
//! is rotated, setting p to its new value.  The next call to
//! SLAROT would rotate columns j and j+1, using p, and restore
//! symmetry.  The element q would start out being zero, and be
//! made non-zero by the rotation.  Later, rotations would presumably
//! be chosen to zero q out.
//!
//! Typical Calling Sequences: rotating the i-th and (i+1)-st rows.
//! ------- ------- ---------
//!
//! General dense matrix:
//!
//! CALL SLAROT(.TRUE.,.FALSE.,.FALSE., N, C,S,
//! A(i,1),LDA, DUMMY, DUMMY)
//!
//! General banded matrix in GB format:
//!
//! j = MAX(1, i-KL )
//! NL = MIN( N, i+KU+1 ) + 1-j
//! CALL SLAROT( .TRUE., i-KL.GE.1, i+KU.LT.N, NL, C,S,
//! A(KU+i+1-j,j),LDA-1, XLEFT, XRIGHT )
//!
//! [ note that i+1-j is just MIN(i,KL+1) ]
//!
//! Symmetric banded matrix in SY format, bandwidth K,
//! lower triangle only:
//!
//! j = MAX(1, i-K )
//! NL = MIN( K+1, i ) + 1
//! CALL SLAROT( .TRUE., i-K.GE.1, .TRUE., NL, C,S,
//! A(i,j), LDA, XLEFT, XRIGHT )
//!
//! Same, but upper triangle only:
//!
//! NL = MIN( K+1, N-i ) + 1
//! CALL SLAROT( .TRUE., .TRUE., i+K.LT.N, NL, C,S,
//! A(i,i), LDA, XLEFT, XRIGHT )
//!
//! Symmetric banded matrix in SB format, bandwidth K,
//! lower triangle only:
//!
//! [ same as for SY, except:]
//! . . . .
//! A(i+1-j,j), LDA-1, XLEFT, XRIGHT )
//!
//! [ note that i+1-j is just MIN(i,K+1) ]
//!
//! Same, but upper triangle only:
//! . . .
//! A(K+1,i), LDA-1, XLEFT, XRIGHT )
//!
//! Rotating columns is just the transpose of rotating rows, except
//! for GB and SB: (rotating columns i and i+1)
//!
//! GB:
//! j = MAX(1, i-KU )
//! NL = MIN( N, i+KL+1 ) + 1-j
//! CALL SLAROT( .TRUE., i-KU.GE.1, i+KL.LT.N, NL, C,S,
//! A(KU+j+1-i,i),LDA-1, XTOP, XBOTTM )
//!
//! [note that KU+j+1-i is just MAX(1,KU+2-i)]
//!
//! SB: (upper triangle)
//!
//! . . . . . .
//! A(K+j+1-i,i),LDA-1, XTOP, XBOTTM )
//!
//! SB: (lower triangle)
//!
//! . . . . . .
//! A(1,i),LDA-1, XTOP, XBOTTM )
//! LROWS  - LOGICAL
//! If .TRUE., then SLAROT will rotate two rows.  If .FALSE.,
//! then it will rotate two columns.
//! Not modified.
//!
//! LLEFT  - LOGICAL
//! If .TRUE., then XLEFT will be used instead of the
//! corresponding element of A for the first element in the
//! second row (if LROWS=.FALSE.) or column (if LROWS=.TRUE.)
//! If .FALSE., then the corresponding element of A will be
//! used.
//! Not modified.
//!
//! LRIGHT - LOGICAL
//! If .TRUE., then XRIGHT will be used instead of the
//! corresponding element of A for the last element in the
//! first row (if LROWS=.FALSE.) or column (if LROWS=.TRUE.) If
//! .FALSE., then the corresponding element of A will be used.
//! Not modified.
//!
//! NL     - INTEGER
//! The length of the rows (if LROWS=.TRUE.) or columns (if
//! LROWS=.FALSE.) to be rotated.  If XLEFT and/or XRIGHT are
//! used, the columns/rows they are in should be included in
//! NL, e.g., if LLEFT = LRIGHT = .TRUE., then NL must be at
//! least 2.  The number of rows/columns to be rotated
//! exclusive of those involving XLEFT and/or XRIGHT may
//! not be negative, i.e., NL minus how many of LLEFT and
//! LRIGHT are .TRUE. must be at least zero; if not, XERBLA
//! will be called.
//! Not modified.
//!
//! C, S   - REAL
//! Specify the Givens rotation to be applied.  If LROWS is
//! true, then the matrix ( c  s )
//! (-s  c )  is applied from the left;
//! if false, then the transpose thereof is applied from the
//! right.  For a Givens rotation, C**2 + S**2 should be 1,
//! but this is not checked.
//! Not modified.
//!
//! A      - REAL array.
//! The array containing the rows/columns to be rotated.  The
//! first element of A should be the upper left element to
//! be rotated.
//! Read and modified.
//!
//! LDA    - INTEGER
//! The "effective" leading dimension of A.  If A contains
//! a matrix stored in GE or SY format, then this is just
//! the leading dimension of A as dimensioned in the calling
//! routine.  If A contains a matrix stored in band (GB or SB)
//! format, then this should be *one less* than the leading
//! dimension used in the calling routine.  Thus, if
//! A were dimensioned A(LDA,*) in SLAROT, then A(1,j) would
//! be the j-th element in the first of the two rows
//! to be rotated, and A(2,j) would be the j-th in the second,
//! regardless of how the array may be stored in the calling
//! routine.  [A cannot, however, actually be dimensioned thus,
//! since for band format, the row number may exceed LDA, which
//! is not legal FORTRAN.]
//! If LROWS=.TRUE., then LDA must be at least 1, otherwise
//! it must be at least NL minus the number of .TRUE. values
//! in XLEFT and XRIGHT.
//! Not modified.
//!
//! XLEFT  - REAL
//! If LLEFT is .TRUE., then XLEFT will be used and modified
//! instead of A(2,1) (if LROWS=.TRUE.) or A(1,2)
//! (if LROWS=.FALSE.).
//! Read and modified.
//!
//! XRIGHT - REAL
//! If LRIGHT is .TRUE., then XRIGHT will be used and modified
//! instead of A(1,NL) (if LROWS=.TRUE.) or A(NL,1)
//! (if LROWS=.FALSE.).
//! Read and modified.
//!
//! # Arguments
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).

//!
//! # Implementation
//! The rotation itself is [`larot_k`], one generic kernel for all four precisions that works
//! on a flat array of cells (`helpers::cells`), so a caller holding a matrix can rotate a row or
//! column pair in place at an offset instead of copying a window out. For real data the formulas
//! reduce exactly to `?ROT`'s, as the reference's `SLAROT`/`DLAROT` call it.

#![allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::cell::Cell;

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::cells::{CellView, Vec1, cells_of};

/// Fortran unary minus (keeps the sign of a zero part).
fn neg<T: Scalar>(x: T) -> T {
    x.scale_real(-<T::Real as num_core::One>::one())
}

/// The rotation on the cells of a flat array, `a(1)` being `cells[off]`.
///
/// `lrows`, `lleft`, `lright`, `nl`, `c`, `s`, `lda`, `xleft`, `xright` are the reference's
/// arguments.
///
/// # Errors
///
/// `nl` smaller than the number of corner elements (argument 4), or an unusable `lda`
/// (argument 8).
pub(crate) fn larot_k<T>(
    lrows: bool,
    lleft: bool,
    lright: bool,
    nl: i32,
    c: T,
    s: T,
    cells: &[Cell<T>],
    off: i32,
    lda: i32,
    xleft: &mut T,
    xright: &mut T,
) -> Result<()>
where
    T: Number + Scalar + Default,
{
    let mut a = CellView::new(cells, off);
    let (iinc, inext) = if lrows { (lda, 1) } else { (1, lda) };
    let mut xt = [T::zero(); 2];
    let mut yt = [T::zero(); 2];
    let (mut nt, ix, iy);
    if lleft {
        nt = 1usize;
        ix = 1 + iinc;
        iy = 2 + lda;
        xt[0] = a.at(1);
        yt[0] = *xleft;
    } else {
        nt = 0usize;
        ix = 1;
        iy = 1 + inext;
    }
    let mut iyt = 0;
    if lright {
        iyt = 1 + inext + (nl - 1) * iinc;
        nt += 1;
        xt[nt - 1] = *xright;
        yt[nt - 1] = a.at(iyt);
    }
    if i64::from(nl) < nt as i64 {
        return Err(LapackError::invalid_argument(4, "invalid argument"));
    }
    if lda <= 0 || (!lrows && lda < nl - nt as i32) {
        return Err(LapackError::invalid_argument(8, "invalid argument"));
    }
    let (cc, sc) = (c.conjugate(), s.conjugate());
    for j in 0..(nl - nt as i32) {
        let (px, py) = (ix + j * iinc, iy + j * iinc);
        let (xv, yv) = (a.at(px), a.at(py));
        let tempx = c * xv + s * yv;
        a.put(py, neg(sc * xv) + cc * yv);
        a.put(px, tempx);
    }
    for j in 0..nt {
        let tempx = c * xt[j] + s * yt[j];
        yt[j] = neg(sc * xt[j]) + cc * yt[j];
        xt[j] = tempx;
    }
    if lleft {
        a.put(1, xt[0]);
        *xleft = yt[0];
    }
    if lright {
        *xright = xt[nt - 1];
        a.put(iyt, yt[nt - 1]);
    }
    Ok(())
}

macro_rules! larot {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            lrows: bool,
            lleft: bool,
            lright: bool,
            nl: i32,
            c: $t,
            s: $t,
            a: &mut FortranArray<$t>,
            lda: i32,
            xleft_out: &mut $t,
            xright_out: &mut $t,
        ) -> Result<()> {
            larot_k(lrows, lleft, lright, nl, c, s, cells_of(a.get_data_mut()), 0, lda, xleft_out, xright_out)
        }
    };
}

larot!(
    /// Real Single Precision implementation of `larot`
    slarot,
    f32
);
larot!(
    /// Real Double Precision implementation of `larot`
    dlarot,
    f64
);
larot!(
    /// Complex Single Precision implementation of `larot`
    clarot,
    Complex<f32>
);
larot!(
    /// Complex Double Precision implementation of `larot`
    zlarot,
    Complex<f64>
);
