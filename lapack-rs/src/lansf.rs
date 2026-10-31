//! Norm of a symmetric matrix in rectangular full packed format: `lansf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Returns the value of the one norm, Frobenius norm, infinity norm or the
//! largest absolute value of any element of a real symmetric matrix `A` held
//! in RFP format.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `transr`: [`Trans::Transpose`] if `a` holds the transpose of the RFP
//!   array; any other value means the normal form (as `LSAME(TRANSR, 'T')`).
//! - `uplo`: Which triangle of `A` the format stores.
//! - `n`: The order of `A`.
//! - `a`: The RFP array, `n(n+1)/2` entries.
//! - `work`: `n` entries of scratch, used by the one/infinity norms only.
//!
//! # Returns
//! The requested norm.

#![allow(
    unused_assignments,
    unused_mut,
    clippy::int_plus_one,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::while_float,
    clippy::too_many_arguments,
    clippy::assign_op_pattern,
    clippy::needless_range_loop,
    clippy::collapsible_else_if
)]

use fortran_array::prelude::*;

use crate::helpers::blocks::vget;
use crate::lassq::{dlassq, slassq};
use crate::options::{Norm, Trans, Uplo};

/// A Fortran `DO` loop whose variable keeps its exit value.
macro_rules! fdo {
    ($i:ident = $lo:expr, $hi:expr => $body:block) => {
        $i = $lo;
        while $i <= $hi {
            $body
            $i += 1;
        }
    };
}

macro_rules! lansf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lassq:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            norm: Norm, transr: Trans, uplo: Uplo, n: i32, a: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> $t {
            let zero: $t = 0.0;
            let one: $t = 1.0;
            if n == 0 {
                return zero;
            }
            let ad = a.get_data();
            if n == 1 {
                return ad[0].abs();
            }
            let wd = work.get_data_mut();
            let n = n as isize;
            let noe = isize::from(n % 2 != 0);
            let ifm = isize::from(transr != Trans::Transpose);
            let ilu = isize::from(uplo != Uplo::Upper);
            let lda: isize = if ifm == 1 {
                if noe == 1 { n } else { n + 1 }
            } else {
                (n + 1) / 2
            };
            let at = |i: isize, j: isize| ad[(i + j * lda) as usize];
            let (mut i, mut j, mut l): (isize, isize, isize) = (0, 0, 0);
            let (mut s, mut aa): ($t, $t) = (zero, zero);
            let mut value: $t = zero;
            let mut k: isize = 0;
            let upd = |value: &mut $t, temp: $t| {
                if *value < temp || temp.is_nan() {
                    *value = temp;
                }
            };
            match norm {
                Norm::Max => {
                    k = (n + 1) / 2;
                    let (jr, ir): (isize, isize) = match (noe, ifm) {
                        (1, 1) => (k - 1, n - 1),
                        (1, _) => (n - 1, k - 1),
                        (_, 1) => (k - 1, n),
                        _ => (n, k - 1),
                    };
                    j = 0;
                    while j <= jr {
                        i = 0;
                        while i <= ir {
                            upd(&mut value, at(i, j).abs());
                            i += 1;
                        }
                        j += 1;
                    }
                }
                Norm::One | Norm::Inf => {
                    if ifm == 1 {
                        k = n / 2;
                        if noe == 1 {
                            if ilu == 0 {
                                fdo!(i = 0, k - 1 => { wd[i as usize] = zero; });
                                j = 0;
                                while j <= k {
                                    s = zero;
                                    fdo!(i = 0, k + j - 1 => {
                                        aa = at(i, j).abs();
                                        s = s + aa;
                                        wd[i as usize] = wd[i as usize] + aa;
                                    });
                                    aa = at(i, j).abs();
                                    wd[(j + k) as usize] = s + aa;
                                    if i == k + k {
                                        break;
                                    }
                                    i += 1;
                                    aa = at(i, j).abs();
                                    wd[j as usize] = wd[j as usize] + aa;
                                    s = zero;
                                    fdo!(l = j + 1, k - 1 => {
                                        i += 1;
                                        aa = at(i, j).abs();
                                        s = s + aa;
                                        wd[l as usize] = wd[l as usize] + aa;
                                    });
                                    wd[j as usize] = wd[j as usize] + s;
                                    j += 1;
                                }
                            } else {
                                k += 1;
                                fdo!(i = k, n - 1 => { wd[i as usize] = zero; });
                                j = k - 1;
                                while j >= 0 {
                                    s = zero;
                                    fdo!(i = 0, j - 2 => {
                                        aa = at(i, j).abs();
                                        s = s + aa;
                                        wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                    });
                                    if j > 0 {
                                        aa = at(i, j).abs();
                                        s = s + aa;
                                        wd[(i + k) as usize] = wd[(i + k) as usize] + s;
                                        i += 1;
                                    }
                                    aa = at(i, j).abs();
                                    wd[j as usize] = aa;
                                    s = zero;
                                    fdo!(l = j + 1, n - 1 => {
                                        i += 1;
                                        aa = at(i, j).abs();
                                        s = s + aa;
                                        wd[l as usize] = wd[l as usize] + aa;
                                    });
                                    wd[j as usize] = wd[j as usize] + s;
                                    j -= 1;
                                }
                            }
                        } else if ilu == 0 {
                            fdo!(i = 0, k - 1 => { wd[i as usize] = zero; });
                            fdo!(j = 0, k - 1 => {
                                s = zero;
                                fdo!(i = 0, k + j - 1 => {
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[i as usize] = wd[i as usize] + aa;
                                });
                                aa = at(i, j).abs();
                                wd[(j + k) as usize] = s + aa;
                                i += 1;
                                aa = at(i, j).abs();
                                wd[j as usize] = wd[j as usize] + aa;
                                s = zero;
                                fdo!(l = j + 1, k - 1 => {
                                    i += 1;
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[l as usize] = wd[l as usize] + aa;
                                });
                                wd[j as usize] = wd[j as usize] + s;
                            });
                        } else {
                            fdo!(i = k, n - 1 => { wd[i as usize] = zero; });
                            j = k - 1;
                            while j >= 0 {
                                s = zero;
                                fdo!(i = 0, j - 1 => {
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                });
                                aa = at(i, j).abs();
                                s = s + aa;
                                wd[(i + k) as usize] = wd[(i + k) as usize] + s;
                                i += 1;
                                aa = at(i, j).abs();
                                wd[j as usize] = aa;
                                s = zero;
                                fdo!(l = j + 1, n - 1 => {
                                    i += 1;
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[l as usize] = wd[l as usize] + aa;
                                });
                                wd[j as usize] = wd[j as usize] + s;
                                j -= 1;
                            }
                        }
                    } else {
                        k = n / 2;
                        if noe == 1 {
                            if ilu == 0 {
                                let n1 = k;
                                k += 1;
                                fdo!(i = n1, n - 1 => { wd[i as usize] = zero; });
                                fdo!(j = 0, n1 - 1 => {
                                    s = zero;
                                    fdo!(i = 0, k - 1 => {
                                        aa = at(i, j).abs();
                                        wd[(i + n1) as usize] = wd[(i + n1) as usize] + aa;
                                        s = s + aa;
                                    });
                                    wd[j as usize] = s;
                                });
                                s = at(0, j).abs();
                                fdo!(i = 1, k - 1 => {
                                    aa = at(i, j).abs();
                                    wd[(i + n1) as usize] = wd[(i + n1) as usize] + aa;
                                    s = s + aa;
                                });
                                wd[j as usize] = wd[j as usize] + s;
                                fdo!(j = k, n - 1 => {
                                    s = zero;
                                    fdo!(i = 0, j - k - 1 => {
                                        aa = at(i, j).abs();
                                        wd[i as usize] = wd[i as usize] + aa;
                                        s = s + aa;
                                    });
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[(j - k) as usize] = wd[(j - k) as usize] + s;
                                    i += 1;
                                    s = at(i, j).abs();
                                    fdo!(l = j + 1, n - 1 => {
                                        i += 1;
                                        aa = at(i, j).abs();
                                        wd[l as usize] = wd[l as usize] + aa;
                                        s = s + aa;
                                    });
                                    wd[j as usize] = wd[j as usize] + s;
                                });
                            } else {
                                k += 1;
                                fdo!(i = k, n - 1 => { wd[i as usize] = zero; });
                                fdo!(j = 0, k - 2 => {
                                    s = zero;
                                    fdo!(i = 0, j - 1 => {
                                        aa = at(i, j).abs();
                                        wd[i as usize] = wd[i as usize] + aa;
                                        s = s + aa;
                                    });
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[j as usize] = s;
                                    i += 1;
                                    aa = at(i, j).abs();
                                    s = aa;
                                    fdo!(l = k + j + 1, n - 1 => {
                                        i += 1;
                                        aa = at(i, j).abs();
                                        s = s + aa;
                                        wd[l as usize] = wd[l as usize] + aa;
                                    });
                                    wd[(k + j) as usize] = wd[(k + j) as usize] + s;
                                });
                                s = zero;
                                fdo!(i = 0, k - 2 => {
                                    aa = at(i, j).abs();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                aa = at(i, j).abs();
                                s = s + aa;
                                wd[i as usize] = s;
                                fdo!(j = k, n - 1 => {
                                    s = zero;
                                    fdo!(i = 0, k - 1 => {
                                        aa = at(i, j).abs();
                                        wd[i as usize] = wd[i as usize] + aa;
                                        s = s + aa;
                                    });
                                    wd[j as usize] = wd[j as usize] + s;
                                });
                            }
                        } else if ilu == 0 {
                            fdo!(i = k, n - 1 => { wd[i as usize] = zero; });
                            fdo!(j = 0, k - 1 => {
                                s = zero;
                                fdo!(i = 0, k - 1 => {
                                    aa = at(i, j).abs();
                                    wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                    s = s + aa;
                                });
                                wd[j as usize] = s;
                            });
                            aa = at(0, j).abs();
                            s = aa;
                            fdo!(i = 1, k - 1 => {
                                aa = at(i, j).abs();
                                wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                s = s + aa;
                            });
                            wd[j as usize] = wd[j as usize] + s;
                            fdo!(j = k + 1, n - 1 => {
                                s = zero;
                                fdo!(i = 0, j - 2 - k => {
                                    aa = at(i, j).abs();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                aa = at(i, j).abs();
                                s = s + aa;
                                wd[(j - k - 1) as usize] = wd[(j - k - 1) as usize] + s;
                                i += 1;
                                aa = at(i, j).abs();
                                s = aa;
                                fdo!(l = j + 1, n - 1 => {
                                    i += 1;
                                    aa = at(i, j).abs();
                                    wd[l as usize] = wd[l as usize] + aa;
                                    s = s + aa;
                                });
                                wd[j as usize] = wd[j as usize] + s;
                            });
                            s = zero;
                            fdo!(i = 0, k - 2 => {
                                aa = at(i, j).abs();
                                wd[i as usize] = wd[i as usize] + aa;
                                s = s + aa;
                            });
                            aa = at(i, j).abs();
                            s = s + aa;
                            wd[i as usize] = wd[i as usize] + s;
                        } else {
                            fdo!(i = k, n - 1 => { wd[i as usize] = zero; });
                            s = ad[0].abs();
                            fdo!(i = 1, k - 1 => {
                                aa = ad[i as usize].abs();
                                wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                s = s + aa;
                            });
                            wd[k as usize] = wd[k as usize] + s;
                            fdo!(j = 1, k - 1 => {
                                s = zero;
                                fdo!(i = 0, j - 2 => {
                                    aa = at(i, j).abs();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                aa = at(i, j).abs();
                                s = s + aa;
                                wd[(j - 1) as usize] = s;
                                i += 1;
                                aa = at(i, j).abs();
                                s = aa;
                                fdo!(l = k + j + 1, n - 1 => {
                                    i += 1;
                                    aa = at(i, j).abs();
                                    s = s + aa;
                                    wd[l as usize] = wd[l as usize] + aa;
                                });
                                wd[(k + j) as usize] = wd[(k + j) as usize] + s;
                            });
                            s = zero;
                            fdo!(i = 0, k - 2 => {
                                aa = at(i, j).abs();
                                wd[i as usize] = wd[i as usize] + aa;
                                s = s + aa;
                            });
                            aa = at(i, j).abs();
                            s = s + aa;
                            wd[i as usize] = s;
                            fdo!(j = k + 1, n => {
                                s = zero;
                                fdo!(i = 0, k - 1 => {
                                    aa = at(i, j).abs();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                wd[(j - 1) as usize] = wd[(j - 1) as usize] + s;
                            });
                        }
                    }
                    value = wd[0];
                    i = 1;
                    while i <= n - 1 {
                        upd(&mut value, wd[i as usize]);
                        i += 1;
                    }
                }
                Norm::Frobenius => {
                    k = (n + 1) / 2;
                    let mut scale: $t = zero;
                    s = one;
                    // DLASSQ on A(off) with stride inc
                    let sq = |cnt: isize, off: isize, inc: isize, scale: &mut $t, s: &mut $t| {
                        if cnt > 0 {
                            let x = vget(ad, off as usize, inc as usize, cnt as usize);
                            $lassq(cnt as i32, &x, 1, scale, s);
                        }
                    };
                    if noe == 1 {
                        if ifm == 1 {
                            if ilu == 0 {
                                fdo!(j = 0, k - 3 => { sq(k - j - 2, k + j + 1 + j * lda, 1, &mut scale, &mut s); });
                                fdo!(j = 0, k - 1 => { sq(k + j - 1, j * lda, 1, &mut scale, &mut s); });
                                s = s + s;
                                sq(k - 1, k, lda + 1, &mut scale, &mut s);
                                sq(k, k - 1, lda + 1, &mut scale, &mut s);
                            } else {
                                fdo!(j = 0, k - 1 => { sq(n - j - 1, j + 1 + j * lda, 1, &mut scale, &mut s); });
                                fdo!(j = 0, k - 2 => { sq(j, (1 + j) * lda, 1, &mut scale, &mut s); });
                                s = s + s;
                                sq(k, 0, lda + 1, &mut scale, &mut s);
                                sq(k - 1, lda, lda + 1, &mut scale, &mut s);
                            }
                        } else if ilu == 0 {
                            fdo!(j = 1, k - 2 => { sq(j, (k + j) * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 2 => { sq(k, j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 2 => { sq(k - j - 1, j + 1 + (j + k - 1) * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            sq(k - 1, k * lda, lda + 1, &mut scale, &mut s);
                            sq(k, (k - 1) * lda, lda + 1, &mut scale, &mut s);
                        } else {
                            fdo!(j = 1, k - 1 => { sq(j, j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = k, n - 1 => { sq(k, j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 3 => { sq(k - j - 2, j + 2 + j * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            sq(k, 0, lda + 1, &mut scale, &mut s);
                            sq(k - 1, 1, lda + 1, &mut scale, &mut s);
                        }
                    } else if ifm == 1 {
                        if ilu == 0 {
                            fdo!(j = 0, k - 2 => { sq(k - j - 1, k + j + 2 + j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 1 => { sq(k + j, j * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            sq(k, k + 1, lda + 1, &mut scale, &mut s);
                            sq(k, k, lda + 1, &mut scale, &mut s);
                        } else {
                            fdo!(j = 0, k - 1 => { sq(n - j - 1, j + 2 + j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 1, k - 1 => { sq(j, j * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            sq(k, 1, lda + 1, &mut scale, &mut s);
                            sq(k, 0, lda + 1, &mut scale, &mut s);
                        }
                    } else if ilu == 0 {
                        fdo!(j = 1, k - 1 => { sq(j, (k + 1 + j) * lda, 1, &mut scale, &mut s); });
                        fdo!(j = 0, k - 1 => { sq(k, j * lda, 1, &mut scale, &mut s); });
                        fdo!(j = 0, k - 2 => { sq(k - j - 1, j + 1 + (j + k) * lda, 1, &mut scale, &mut s); });
                        s = s + s;
                        sq(k, (k + 1) * lda, lda + 1, &mut scale, &mut s);
                        sq(k, k * lda, lda + 1, &mut scale, &mut s);
                    } else {
                        fdo!(j = 1, k - 1 => { sq(j, (j + 1) * lda, 1, &mut scale, &mut s); });
                        fdo!(j = k + 1, n => { sq(k, j * lda, 1, &mut scale, &mut s); });
                        fdo!(j = 0, k - 2 => { sq(k - j - 1, j + 1 + j * lda, 1, &mut scale, &mut s); });
                        s = s + s;
                        sq(k, lda, lda + 1, &mut scale, &mut s);
                        sq(k, 0, lda + 1, &mut scale, &mut s);
                    }
                    value = scale * s.sqrt();
                }
            }
            let _ = (&mut i, &mut j, &mut l, &mut k, &mut aa);
            value
        }
    };
}

lansf_wrapper!(
    /// Real Single Precision implementation of `lansf`
    slansf,
    f32,
    slassq
);
lansf_wrapper!(
    /// Real Double Precision implementation of `lansf`
    dlansf,
    f64,
    dlassq
);
