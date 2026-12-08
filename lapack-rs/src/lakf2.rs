//! Forms a matrix of Kronecker products for the generalized Sylvester test problems.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//!
//! Form the 2*M*N by 2*M*N matrix
//!
//! Z = [ kron(In, A)  -kron(B', Im) ]
//! [ kron(In, D)  -kron(E', Im) ],
//!
//! where In is the identity matrix of size n and X' is the transpose
//! of X. kron(X, Y) is the Kronecker product between the matrices X
//! and Y.
//!
//! # Arguments
//! - `m`: `[in]`
//!   Type: INTEGER
//!   Size of matrix, must be >= 1.
//! - `n`: `[in]`
//!   Type: INTEGER
//!   Size of matrix, must be >= 1.
//! - `a`: `[in]`
//!   Type: REAL, dimension ( LDA, M )
//!   The matrix A in the output matrix Z.
//! - `lda`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of A, B, D, and E. ( LDA >= M+N )
//! - `b`: `[in]`
//!   Type: REAL, dimension ( LDA, N )
//! - `d`: `[in]`
//!   Type: REAL, dimension ( LDA, M )
//! - `e`: `[in]`
//!   Type: REAL, dimension ( LDA, N )
//!   The matrices used in forming the output matrix Z.
//! - `z`: `[out]`
//!   Type: REAL, dimension ( LDZ, 2*M*N )
//!   The resultant Kronecker M*N*2 by M*N*2 matrix (see above.)
//! - `ldz`: `[in]`
//!   Type: INTEGER
//!   The leading dimension of Z. ( LDZ >= 2*M*N )
//!
//! # Errors
//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the
//! position the reference reports through `INFO = -i` (and `XERBLA`).

// Literal translation of the Fortran reference: integer casts, float comparisons and constant expressions mirror it and must stay bit-identical.

use fortran_array::prelude::*;
use num_core::complex::Complex;
use num_core::{One, Zero};

use crate::error::Result;
use crate::laset::{claset, dlaset, slaset, zlaset};

type Fa<T> = FortranArray<T>;

fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}

/// Real Single Precision implementation of `slakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn slakf2(
    m: i32,
    n: i32,
    a: &Fa<f32>,
    _lda: i32,
    b: &Fa<f32>,
    d: &Fa<f32>,
    e: &Fa<f32>,
    z: &mut Fa<f32>,
    ldz: i32,
) -> Result<()> {
    type R = f32;
    type T = f32;
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let mut i: i32;
    let mut ik: i32;
    let mut j: i32;
    let mut jk: i32;
    let mut l: i32;

    let mn: i32 = m * n;
    let mn2: i32 = 2 * mn;
    {
        slaset(None, mn2, mn2, zero, zero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = mn + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = -(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = -(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk += m;

                    j += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    Ok(())
}

/// Real Double Precision implementation of `dlakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn dlakf2(
    m: i32,
    n: i32,
    a: &Fa<f64>,
    _lda: i32,
    b: &Fa<f64>,
    d: &Fa<f64>,
    e: &Fa<f64>,
    z: &mut Fa<f64>,
    ldz: i32,
) -> Result<()> {
    type R = f64;
    type T = f64;
    let (zero, _one) = (R::zero(), R::one());
    let (_czero, _cone) = (T::zero(), T::one());
    let mut i: i32;
    let mut ik: i32;
    let mut j: i32;
    let mut jk: i32;
    let mut l: i32;

    let mn: i32 = m * n;
    let mn2: i32 = 2 * mn;
    {
        dlaset(None, mn2, mn2, zero, zero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = mn + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = -(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = -(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk += m;

                    j += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    Ok(())
}

/// Complex Single Precision implementation of `clakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn clakf2(
    m: i32,
    n: i32,
    a: &Fa<Complex<f32>>,
    _lda: i32,
    b: &Fa<Complex<f32>>,
    d: &Fa<Complex<f32>>,
    e: &Fa<Complex<f32>>,
    z: &mut Fa<Complex<f32>>,
    ldz: i32,
) -> Result<()> {
    type R = f32;
    type T = Complex<f32>;
    let (_zero, _one) = (R::zero(), R::one());
    let (czero, _cone) = (T::zero(), T::one());
    let mut i: i32;
    let mut ik: i32;
    let mut j: i32;
    let mut jk: i32;
    let mut l: i32;

    let mn: i32 = m * n;
    let mn2: i32 = 2 * mn;
    {
        claset(None, mn2, mn2, czero, czero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = mn + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = neg(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = neg(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk += m;

                    j += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    Ok(())
}

/// Complex Double Precision implementation of `zlakf2`
///
/// # Errors
///
/// Returns an error when an argument is invalid.
pub fn zlakf2(
    m: i32,
    n: i32,
    a: &Fa<Complex<f64>>,
    _lda: i32,
    b: &Fa<Complex<f64>>,
    d: &Fa<Complex<f64>>,
    e: &Fa<Complex<f64>>,
    z: &mut Fa<Complex<f64>>,
    ldz: i32,
) -> Result<()> {
    type R = f64;
    type T = Complex<f64>;
    let (_zero, _one) = (R::zero(), R::one());
    let (czero, _cone) = (T::zero(), T::one());
    let mut i: i32;
    let mut ik: i32;
    let mut j: i32;
    let mut jk: i32;
    let mut l: i32;

    let mn: i32 = m * n;
    let mn2: i32 = 2 * mn;
    {
        zlaset(None, mn2, mn2, czero, czero, z, ldz);
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[(((ik + i) - 1), ((ik + j) - 1))] = a[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                i = lo_;
                while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        j = lo_;
                        while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                            z[((((ik + mn) + i) - 1), ((ik + j) - 1))] = d[(i, j)];

                            j += st_;
                        }
                    }

                    i += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    ik = 1;
    {
        let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
        l = lo_;
        while (st_ > 0 && l <= hi_) || (st_ < 0 && l >= hi_) {
            jk = mn + 1;
            {
                let (lo_, hi_, st_): (i32, i32, i32) = (1, n, 1);
                j = lo_;
                while (st_ > 0 && j <= hi_) || (st_ < 0 && j >= hi_) {
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[(((ik + i) - 1), ((jk + i) - 1))] = neg(b[(j, l)]);

                            i += st_;
                        }
                    }
                    {
                        let (lo_, hi_, st_): (i32, i32, i32) = (1, m, 1);
                        i = lo_;
                        while (st_ > 0 && i <= hi_) || (st_ < 0 && i >= hi_) {
                            z[((((ik + mn) + i) - 1), ((jk + i) - 1))] = neg(e[(j, l)]);

                            i += st_;
                        }
                    }
                    jk += m;

                    j += st_;
                }
            }
            ik += m;

            l += st_;
        }
    }
    Ok(())
}
