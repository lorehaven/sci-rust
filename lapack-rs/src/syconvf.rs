//! Converts rk factor storage: `syconvf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Converts the factorization output of `sytrf` (`syconvf`) or `sytrf_rook`
//! (`syconvf_rook`) to the format of `sytrf_rk` / `sytrf_3` (`convert =
//! true`), or back (`convert = false`). The off-diagonal of `D` moves between
//! `a` and `e`, and the row interchanges between being applied to the
//! trailing columns and being kept in `ipiv`. The same routines serve the
//! Hermitian factorizations.
//!
//! # Arguments
//! - `uplo`, `convert`, `n`, `a`, `lda`, `e`, `ipiv`: as above; `a`, `e` and
//!   `ipiv` are updated in place.
//!
//! # Errors
//! Validates `n` (3) and `lda` (5).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::Uplo;

macro_rules! syconvf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $rook:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, convert: bool, n: i32, a: &mut FortranArray<$t>, lda: i32,
            e: &mut FortranArray<$t>, ipiv: &mut FortranArray<i32>,
        ) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            syconvf::<$t>(
                $rook, uplo, convert, n as usize, a.get_data_mut(), lda as usize,
                e.get_data_mut(), ipiv.get_data_mut(),
            );
            Ok(())
        }
    };
}

syconvf_wrapper!(
    /// Real Single Precision implementation of `syconvf`
    ssyconvf,
    f32,
    false
);
syconvf_wrapper!(
    /// Real Double Precision implementation of `syconvf`
    dsyconvf,
    f64,
    false
);
syconvf_wrapper!(
    /// Complex Single Precision implementation of `syconvf`
    csyconvf,
    Complex<f32>,
    false
);
syconvf_wrapper!(
    /// Complex Double Precision implementation of `syconvf`
    zsyconvf,
    Complex<f64>,
    false
);
syconvf_wrapper!(
    /// Real Single Precision implementation of `syconvf_rook`
    ssyconvf_rook,
    f32,
    true
);
syconvf_wrapper!(
    /// Real Double Precision implementation of `syconvf_rook`
    dsyconvf_rook,
    f64,
    true
);
syconvf_wrapper!(
    /// Complex Single Precision implementation of `syconvf_rook`
    csyconvf_rook,
    Complex<f32>,
    true
);
syconvf_wrapper!(
    /// Complex Double Precision implementation of `syconvf_rook`
    zsyconvf_rook,
    Complex<f64>,
    true
);

fn syconvf<T: Number + Scalar>(
    rook: bool,
    uplo: Uplo,
    convert: bool,
    n: usize,
    a: &mut [T],
    lda: usize,
    e: &mut [T],
    ipiv: &mut [i32],
) {
    if n == 0 {
        return;
    }
    let zero = T::zero();
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    // Swaps `cnt` entries of rows `r1` and `r2` of A starting at column `c`.
    let swap_rows = |a: &mut [T], cnt: usize, r1: usize, r2: usize, c: usize| {
        for t in 0..cnt {
            a.swap(ix(r1, c) + t * lda, ix(r2, c) + t * lda);
        }
    };
    if uplo == Uplo::Upper {
        if convert {
            let mut i = n;
            e[0] = zero;
            while i > 1 {
                if ipiv[i - 1] < 0 {
                    e[i - 1] = a[ix(i - 1, i)];
                    e[i - 2] = zero;
                    a[ix(i - 1, i)] = zero;
                    i -= 1;
                } else {
                    e[i - 1] = zero;
                }
                i -= 1;
            }
            let mut i = n;
            while i >= 1 {
                if ipiv[i - 1] > 0 {
                    let ip = ipiv[i - 1] as usize;
                    if i < n && ip != i {
                        swap_rows(a, n - i, i, ip, i + 1);
                    }
                } else {
                    let ip = (-ipiv[i - 1]) as usize;
                    if rook {
                        let ip2 = (-ipiv[i - 2]) as usize;
                        if i < n {
                            if ip != i {
                                swap_rows(a, n - i, i, ip, i + 1);
                            }
                            if ip2 != i - 1 {
                                swap_rows(a, n - i, i - 1, ip2, i + 1);
                            }
                        }
                    } else {
                        if i < n && ip != i - 1 {
                            swap_rows(a, n - i, i - 1, ip, i + 1);
                        }
                        ipiv[i - 1] = i as i32;
                    }
                    i -= 1;
                }
                if i <= 1 {
                    break;
                }
                i -= 1;
            }
        } else {
            let mut i = 1;
            while i <= n {
                if ipiv[i - 1] > 0 {
                    let ip = ipiv[i - 1] as usize;
                    if i < n && ip != i {
                        swap_rows(a, n - i, ip, i, i + 1);
                    }
                } else {
                    i += 1;
                    let ip = (-ipiv[i - 1]) as usize;
                    if rook {
                        let ip2 = (-ipiv[i - 2]) as usize;
                        if i < n {
                            if ip2 != i - 1 {
                                swap_rows(a, n - i, ip2, i - 1, i + 1);
                            }
                            if ip != i {
                                swap_rows(a, n - i, ip, i, i + 1);
                            }
                        }
                    } else {
                        if i < n && ip != i - 1 {
                            swap_rows(a, n - i, ip, i - 1, i + 1);
                        }
                        ipiv[i - 1] = ipiv[i - 2];
                    }
                }
                i += 1;
            }
            let mut i = n;
            while i > 1 {
                if ipiv[i - 1] < 0 {
                    a[ix(i - 1, i)] = e[i - 1];
                    i -= 1;
                }
                i -= 1;
            }
        }
    } else if convert {
        let mut i = 1;
        e[n - 1] = zero;
        while i <= n {
            if i < n && ipiv[i - 1] < 0 {
                e[i - 1] = a[ix(i + 1, i)];
                e[i] = zero;
                a[ix(i + 1, i)] = zero;
                i += 1;
            } else {
                e[i - 1] = zero;
            }
            i += 1;
        }
        let mut i = 1;
        while i <= n {
            if ipiv[i - 1] > 0 {
                let ip = ipiv[i - 1] as usize;
                if i > 1 && ip != i {
                    swap_rows(a, i - 1, i, ip, 1);
                }
            } else {
                let ip = (-ipiv[i - 1]) as usize;
                if rook {
                    let ip2 = (-ipiv[i]) as usize;
                    if i > 1 {
                        if ip != i {
                            swap_rows(a, i - 1, i, ip, 1);
                        }
                        if ip2 != i + 1 {
                            swap_rows(a, i - 1, i + 1, ip2, 1);
                        }
                    }
                } else {
                    if i > 1 && ip != i + 1 {
                        swap_rows(a, i - 1, i + 1, ip, 1);
                    }
                    ipiv[i - 1] = i as i32;
                }
                i += 1;
            }
            i += 1;
        }
    } else {
        let mut i = n;
        while i >= 1 {
            if ipiv[i - 1] > 0 {
                let ip = ipiv[i - 1] as usize;
                if i > 1 && ip != i {
                    swap_rows(a, i - 1, ip, i, 1);
                }
            } else {
                i -= 1;
                let ip = (-ipiv[i - 1]) as usize;
                if rook {
                    let ip2 = (-ipiv[i]) as usize;
                    if i > 1 {
                        if ip2 != i + 1 {
                            swap_rows(a, i - 1, ip2, i + 1, 1);
                        }
                        if ip != i {
                            swap_rows(a, i - 1, ip, i, 1);
                        }
                    }
                } else {
                    if i > 1 && ip != i + 1 {
                        swap_rows(a, i - 1, ip, i + 1, 1);
                    }
                    ipiv[i - 1] = ipiv[i];
                }
            }
            if i <= 1 {
                break;
            }
            i -= 1;
        }
        let mut i = 1;
        while i < n {
            if ipiv[i - 1] < 0 {
                a[ix(i + 1, i)] = e[i - 1];
                i += 1;
            }
            i += 1;
        }
    }
}
