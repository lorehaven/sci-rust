//! Norm of a Hermitian matrix in rectangular full packed format: `lanhf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Returns the value of the one norm, Frobenius norm, infinity norm or the
//! largest absolute value of any element of a complex Hermitian matrix `A` held
//! in RFP format.
//!
//! # Arguments
//! - `norm`: Which norm to compute.
//! - `transr`: [`Trans::ConjugateTranspose`] if `a` holds the conjugate transpose of the
//!   RFP array; any other value means the normal form (as `LSAME(TRANSR, 'C')`).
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
    unused_imports,
    clippy::int_plus_one,
    clippy::suboptimal_flops,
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
use num_core::complex::Complex;

use crate::helpers::blocks::vget;
use crate::lassq::{classq, zlassq};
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

macro_rules! lanhf_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lassq:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            norm: Norm, transr: Trans, uplo: Uplo, n: i32, a: &FortranArray<Complex<$r>>,
            work: &mut FortranArray<$r>,
        ) -> $r {
            let zero: $r = 0.0;
            let one: $r = 1.0;
            if n == 0 {
                return zero;
            }
            let ad = a.get_data();
            if n == 1 {
                return ad[0].re.abs();
            }
            let wd = work.get_data_mut();
            let n = n as isize;
            let noe = isize::from(n % 2 != 0);
            let ifm = isize::from(transr != Trans::ConjugateTranspose);
            let ilu = isize::from(uplo != Uplo::Upper);
            let lda: isize = if ifm == 1 {
                if noe == 1 { n } else { n + 1 }
            } else {
                (n + 1) / 2
            };
            let at = |i: isize, j: isize| ad[(i + j * lda) as usize];
            let (mut i, mut j, mut l): (isize, isize, isize) = (0, 0, 0);
            let (mut s, mut aa): ($r, $r) = (zero, zero);
            let mut value: $r = zero;
            let mut k: isize = 0;
            let upd = |value: &mut $r, temp: $r| {
                if *value < temp || temp.is_nan() {
                    *value = temp;
                }
            };
            match norm {
                Norm::Max => {
                    k = (n + 1) / 2;
                    let ab = |i: isize, j: isize| at(i, j).norm();
                    let dre = |i: isize, j: isize| at(i, j).re.abs();
                    if noe == 1 {
                        if ifm == 1 {
                            if ilu == 1 {
                                j = 0;
                                upd(&mut value, dre(j, j));
                                fdo!(i = 1, n - 1 => { upd(&mut value, ab(i, j)); });
                                fdo!(j = 1, k - 1 => {
                                    fdo!(i = 0, j - 2 => { upd(&mut value, ab(i, j)); });
                                    i = j - 1;
                                    upd(&mut value, dre(i, j));
                                    i = j;
                                    upd(&mut value, dre(i, j));
                                    fdo!(i = j + 1, n - 1 => { upd(&mut value, ab(i, j)); });
                                });
                            } else {
                                fdo!(j = 0, k - 2 => {
                                    fdo!(i = 0, k + j - 2 => { upd(&mut value, ab(i, j)); });
                                    i = k + j - 1;
                                    upd(&mut value, dre(i, j));
                                    i += 1;
                                    upd(&mut value, dre(i, j));
                                    fdo!(i = k + j + 1, n - 1 => { upd(&mut value, ab(i, j)); });
                                });
                                fdo!(i = 0, n - 2 => { upd(&mut value, ab(i, j)); });
                                upd(&mut value, dre(i, j));
                            }
                        } else if ilu == 1 {
                            fdo!(j = 0, k - 2 => {
                                fdo!(i = 0, j - 1 => { upd(&mut value, ab(i, j)); });
                                i = j;
                                upd(&mut value, dre(i, j));
                                i = j + 1;
                                upd(&mut value, dre(i, j));
                                fdo!(i = j + 2, k - 1 => { upd(&mut value, ab(i, j)); });
                            });
                            j = k - 1;
                            fdo!(i = 0, k - 2 => { upd(&mut value, ab(i, j)); });
                            i = k - 1;
                            upd(&mut value, dre(i, j));
                            fdo!(j = k, n - 1 => {
                                fdo!(i = 0, k - 1 => { upd(&mut value, ab(i, j)); });
                            });
                        } else {
                            fdo!(j = 0, k - 2 => {
                                fdo!(i = 0, k - 1 => { upd(&mut value, ab(i, j)); });
                            });
                            j = k - 1;
                            upd(&mut value, dre(0, j));
                            fdo!(i = 1, k - 1 => { upd(&mut value, ab(i, j)); });
                            fdo!(j = k, n - 1 => {
                                fdo!(i = 0, j - k - 1 => { upd(&mut value, ab(i, j)); });
                                i = j - k;
                                upd(&mut value, dre(i, j));
                                i = j - k + 1;
                                upd(&mut value, dre(i, j));
                                fdo!(i = j - k + 2, k - 1 => { upd(&mut value, ab(i, j)); });
                            });
                        }
                    } else if ifm == 1 {
                        if ilu == 1 {
                            j = 0;
                            upd(&mut value, dre(j, j));
                            upd(&mut value, dre(j + 1, j));
                            fdo!(i = 2, n => { upd(&mut value, ab(i, j)); });
                            fdo!(j = 1, k - 1 => {
                                fdo!(i = 0, j - 1 => { upd(&mut value, ab(i, j)); });
                                i = j;
                                upd(&mut value, dre(i, j));
                                i = j + 1;
                                upd(&mut value, dre(i, j));
                                fdo!(i = j + 2, n => { upd(&mut value, ab(i, j)); });
                            });
                        } else {
                            fdo!(j = 0, k - 2 => {
                                fdo!(i = 0, k + j - 1 => { upd(&mut value, ab(i, j)); });
                                i = k + j;
                                upd(&mut value, dre(i, j));
                                i += 1;
                                upd(&mut value, dre(i, j));
                                fdo!(i = k + j + 2, n => { upd(&mut value, ab(i, j)); });
                            });
                            fdo!(i = 0, n - 2 => { upd(&mut value, ab(i, j)); });
                            upd(&mut value, dre(i, j));
                            i = n;
                            upd(&mut value, dre(i, j));
                        }
                    } else if ilu == 1 {
                        j = 0;
                        upd(&mut value, dre(j, j));
                        fdo!(i = 1, k - 1 => { upd(&mut value, ab(i, j)); });
                        fdo!(j = 1, k - 1 => {
                            fdo!(i = 0, j - 2 => { upd(&mut value, ab(i, j)); });
                            i = j - 1;
                            upd(&mut value, dre(i, j));
                            i = j;
                            upd(&mut value, dre(i, j));
                            fdo!(i = j + 1, k - 1 => { upd(&mut value, ab(i, j)); });
                        });
                        j = k;
                        fdo!(i = 0, k - 2 => { upd(&mut value, ab(i, j)); });
                        i = k - 1;
                        upd(&mut value, dre(i, j));
                        fdo!(j = k + 1, n => {
                            fdo!(i = 0, k - 1 => { upd(&mut value, ab(i, j)); });
                        });
                    } else {
                        fdo!(j = 0, k - 1 => {
                            fdo!(i = 0, k - 1 => { upd(&mut value, ab(i, j)); });
                        });
                        j = k;
                        upd(&mut value, dre(0, j));
                        fdo!(i = 1, k - 1 => { upd(&mut value, ab(i, j)); });
                        fdo!(j = k + 1, n - 1 => {
                            fdo!(i = 0, j - k - 2 => { upd(&mut value, ab(i, j)); });
                            i = j - k - 1;
                            upd(&mut value, dre(i, j));
                            i = j - k;
                            upd(&mut value, dre(i, j));
                            fdo!(i = j - k + 1, k - 1 => { upd(&mut value, ab(i, j)); });
                        });
                        j = n;
                        fdo!(i = 0, k - 2 => { upd(&mut value, ab(i, j)); });
                        i = k - 1;
                        upd(&mut value, dre(i, j));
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
                                        aa = (at(i, j)).norm();
                                        s = s + aa;
                                        wd[i as usize] = wd[i as usize] + aa;
                                    });
                                    aa = (at(i, j)).re.abs();
                                    wd[(j + k) as usize] = s + aa;
                                    if i == k + k {
                                        break;
                                    }
                                    i += 1;
                                    aa = (at(i, j)).re.abs();
                                    wd[j as usize] = wd[j as usize] + aa;
                                    s = zero;
                                    fdo!(l = j + 1, k - 1 => {
                                        i += 1;
                                        aa = (at(i, j)).norm();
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
                                        aa = (at(i, j)).norm();
                                        s = s + aa;
                                        wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                    });
                                    if j > 0 {
                                        aa = (at(i, j)).re.abs();
                                        s = s + aa;
                                        wd[(i + k) as usize] = wd[(i + k) as usize] + s;
                                        i += 1;
                                    }
                                    aa = (at(i, j)).re.abs();
                                    wd[j as usize] = aa;
                                    s = zero;
                                    fdo!(l = j + 1, n - 1 => {
                                        i += 1;
                                        aa = (at(i, j)).norm();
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
                                    aa = (at(i, j)).norm();
                                    s = s + aa;
                                    wd[i as usize] = wd[i as usize] + aa;
                                });
                                aa = (at(i, j)).re.abs();
                                wd[(j + k) as usize] = s + aa;
                                i += 1;
                                aa = (at(i, j)).re.abs();
                                wd[j as usize] = wd[j as usize] + aa;
                                s = zero;
                                fdo!(l = j + 1, k - 1 => {
                                    i += 1;
                                    aa = (at(i, j)).norm();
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
                                    aa = (at(i, j)).norm();
                                    s = s + aa;
                                    wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                });
                                aa = (at(i, j)).re.abs();
                                s = s + aa;
                                wd[(i + k) as usize] = wd[(i + k) as usize] + s;
                                i += 1;
                                aa = (at(i, j)).re.abs();
                                wd[j as usize] = aa;
                                s = zero;
                                fdo!(l = j + 1, n - 1 => {
                                    i += 1;
                                    aa = (at(i, j)).norm();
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
                                        aa = (at(i, j)).norm();
                                        wd[(i + n1) as usize] = wd[(i + n1) as usize] + aa;
                                        s = s + aa;
                                    });
                                    wd[j as usize] = s;
                                });
                                s = (at(0, j)).re.abs();
                                fdo!(i = 1, k - 1 => {
                                    aa = (at(i, j)).norm();
                                    wd[(i + n1) as usize] = wd[(i + n1) as usize] + aa;
                                    s = s + aa;
                                });
                                wd[j as usize] = wd[j as usize] + s;
                                fdo!(j = k, n - 1 => {
                                    s = zero;
                                    fdo!(i = 0, j - k - 1 => {
                                        aa = (at(i, j)).norm();
                                        wd[i as usize] = wd[i as usize] + aa;
                                        s = s + aa;
                                    });
                                    aa = (at(i, j)).re.abs();
                                    s = s + aa;
                                    wd[(j - k) as usize] = wd[(j - k) as usize] + s;
                                    i += 1;
                                    s = (at(i, j)).re.abs();
                                    fdo!(l = j + 1, n - 1 => {
                                        i += 1;
                                        aa = (at(i, j)).norm();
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
                                        aa = (at(i, j)).norm();
                                        wd[i as usize] = wd[i as usize] + aa;
                                        s = s + aa;
                                    });
                                    aa = (at(i, j)).re.abs();
                                    s = s + aa;
                                    wd[j as usize] = s;
                                    i += 1;
                                    aa = (at(i, j)).re.abs();
                                    s = aa;
                                    fdo!(l = k + j + 1, n - 1 => {
                                        i += 1;
                                        aa = (at(i, j)).norm();
                                        s = s + aa;
                                        wd[l as usize] = wd[l as usize] + aa;
                                    });
                                    wd[(k + j) as usize] = wd[(k + j) as usize] + s;
                                });
                                s = zero;
                                fdo!(i = 0, k - 2 => {
                                    aa = (at(i, j)).norm();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                aa = (at(i, j)).re.abs();
                                s = s + aa;
                                wd[i as usize] = s;
                                fdo!(j = k, n - 1 => {
                                    s = zero;
                                    fdo!(i = 0, k - 1 => {
                                        aa = (at(i, j)).norm();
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
                                    aa = (at(i, j)).norm();
                                    wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                    s = s + aa;
                                });
                                wd[j as usize] = s;
                            });
                            aa = (at(0, j)).re.abs();
                            s = aa;
                            fdo!(i = 1, k - 1 => {
                                aa = (at(i, j)).norm();
                                wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                s = s + aa;
                            });
                            wd[j as usize] = wd[j as usize] + s;
                            fdo!(j = k + 1, n - 1 => {
                                s = zero;
                                fdo!(i = 0, j - 2 - k => {
                                    aa = (at(i, j)).norm();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                aa = (at(i, j)).re.abs();
                                s = s + aa;
                                wd[(j - k - 1) as usize] = wd[(j - k - 1) as usize] + s;
                                i += 1;
                                aa = (at(i, j)).re.abs();
                                s = aa;
                                fdo!(l = j + 1, n - 1 => {
                                    i += 1;
                                    aa = (at(i, j)).norm();
                                    wd[l as usize] = wd[l as usize] + aa;
                                    s = s + aa;
                                });
                                wd[j as usize] = wd[j as usize] + s;
                            });
                            s = zero;
                            fdo!(i = 0, k - 2 => {
                                aa = (at(i, j)).norm();
                                wd[i as usize] = wd[i as usize] + aa;
                                s = s + aa;
                            });
                            aa = (at(i, j)).re.abs();
                            s = s + aa;
                            wd[i as usize] = wd[i as usize] + s;
                        } else {
                            fdo!(i = k, n - 1 => { wd[i as usize] = zero; });
                            s = (ad[0]).re.abs();
                            fdo!(i = 1, k - 1 => {
                                aa = (ad[i as usize]).norm();
                                wd[(i + k) as usize] = wd[(i + k) as usize] + aa;
                                s = s + aa;
                            });
                            wd[k as usize] = wd[k as usize] + s;
                            fdo!(j = 1, k - 1 => {
                                s = zero;
                                fdo!(i = 0, j - 2 => {
                                    aa = (at(i, j)).norm();
                                    wd[i as usize] = wd[i as usize] + aa;
                                    s = s + aa;
                                });
                                aa = (at(i, j)).re.abs();
                                s = s + aa;
                                wd[(j - 1) as usize] = s;
                                i += 1;
                                aa = (at(i, j)).re.abs();
                                s = aa;
                                fdo!(l = k + j + 1, n - 1 => {
                                    i += 1;
                                    aa = (at(i, j)).norm();
                                    s = s + aa;
                                    wd[l as usize] = wd[l as usize] + aa;
                                });
                                wd[(k + j) as usize] = wd[(k + j) as usize] + s;
                            });
                            s = zero;
                            fdo!(i = 0, k - 2 => {
                                aa = (at(i, j)).norm();
                                wd[i as usize] = wd[i as usize] + aa;
                                s = s + aa;
                            });
                            aa = (at(i, j)).re.abs();
                            s = s + aa;
                            wd[i as usize] = s;
                            fdo!(j = k + 1, n => {
                                s = zero;
                                fdo!(i = 0, k - 1 => {
                                    aa = (at(i, j)).norm();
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
                    let mut scale: $r = zero;
                    s = one;
                    // DLASSQ on A(off) with stride inc
                    let sq = |cnt: isize, off: isize, inc: isize, scale: &mut $r, s: &mut $r| {
                        if cnt > 0 {
                            let x = vget(ad, off as usize, inc as usize, cnt as usize);
                            $lassq(cnt as i32, &x, 1, scale, s);
                        }
                    };
                    let dq = |l: isize, scale: &mut $r, s: &mut $r| {
                        let aa = ad[l as usize].re;
                        if aa != zero {
                            if *scale < aa {
                                *s = one + *s * ((*scale / aa) * (*scale / aa));
                                *scale = aa;
                            } else {
                                *s = *s + (aa / *scale) * (aa / *scale);
                            }
                        }
                    };
                    if noe == 1 {
                        if ifm == 1 {
                            if ilu == 0 {
                                fdo!(j = 0, k - 3 => { sq(k - j - 2, k + j + 1 + j * lda, 1, &mut scale, &mut s); });
                                fdo!(j = 0, k - 1 => { sq(k + j - 1, j * lda, 1, &mut scale, &mut s); });
                                s = s + s;
                                l = k - 1;
                                fdo!(i = 0, k - 2 => {
                                    dq(l, &mut scale, &mut s);
                                    dq(l + 1, &mut scale, &mut s);
                                    l += lda + 1;
                                });
                                dq(l, &mut scale, &mut s);
                            } else {
                                fdo!(j = 0, k - 1 => { sq(n - j - 1, j + 1 + j * lda, 1, &mut scale, &mut s); });
                                fdo!(j = 1, k - 2 => { sq(j, (1 + j) * lda, 1, &mut scale, &mut s); });
                                s = s + s;
                                dq(0, &mut scale, &mut s);
                                l = lda;
                                fdo!(i = 1, k - 1 => {
                                    dq(l, &mut scale, &mut s);
                                    dq(l + 1, &mut scale, &mut s);
                                    l += lda + 1;
                                });
                            }
                        } else if ilu == 0 {
                            fdo!(j = 1, k - 2 => { sq(j, (k + j) * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 2 => { sq(k, j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 2 => { sq(k - j - 1, j + 1 + (j + k - 1) * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            l = k * lda - lda;
                            dq(l, &mut scale, &mut s);
                            l += lda;
                            fdo!(j = k, n - 1 => {
                                dq(l, &mut scale, &mut s);
                                dq(l + 1, &mut scale, &mut s);
                                l += lda + 1;
                            });
                        } else {
                            fdo!(j = 1, k - 1 => { sq(j, j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = k, n - 1 => { sq(k, j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 3 => { sq(k - j - 2, j + 2 + j * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            l = 0;
                            fdo!(i = 0, k - 2 => {
                                dq(l, &mut scale, &mut s);
                                dq(l + 1, &mut scale, &mut s);
                                l += lda + 1;
                            });
                            dq(l, &mut scale, &mut s);
                        }
                    } else if ifm == 1 {
                        if ilu == 0 {
                            fdo!(j = 0, k - 2 => { sq(k - j - 1, k + j + 2 + j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 0, k - 1 => { sq(k + j, j * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            l = k;
                            fdo!(i = 0, k - 1 => {
                                dq(l, &mut scale, &mut s);
                                dq(l + 1, &mut scale, &mut s);
                                l += lda + 1;
                            });
                        } else {
                            fdo!(j = 0, k - 1 => { sq(n - j - 1, j + 2 + j * lda, 1, &mut scale, &mut s); });
                            fdo!(j = 1, k - 1 => { sq(j, j * lda, 1, &mut scale, &mut s); });
                            s = s + s;
                            l = 0;
                            fdo!(i = 0, k - 1 => {
                                dq(l, &mut scale, &mut s);
                                dq(l + 1, &mut scale, &mut s);
                                l += lda + 1;
                            });
                        }
                    } else if ilu == 0 {
                        fdo!(j = 1, k - 1 => { sq(j, (k + 1 + j) * lda, 1, &mut scale, &mut s); });
                        fdo!(j = 0, k - 1 => { sq(k, j * lda, 1, &mut scale, &mut s); });
                        fdo!(j = 0, k - 2 => { sq(k - j - 1, j + 1 + (j + k) * lda, 1, &mut scale, &mut s); });
                        s = s + s;
                        l = k * lda;
                        dq(l, &mut scale, &mut s);
                        l += lda;
                        fdo!(j = k + 1, n - 1 => {
                            dq(l, &mut scale, &mut s);
                            dq(l + 1, &mut scale, &mut s);
                            l += lda + 1;
                        });
                        dq(l, &mut scale, &mut s);
                    } else {
                        fdo!(j = 1, k - 1 => { sq(j, (j + 1) * lda, 1, &mut scale, &mut s); });
                        fdo!(j = k + 1, n => { sq(k, j * lda, 1, &mut scale, &mut s); });
                        fdo!(j = 0, k - 2 => { sq(k - j - 1, j + 1 + j * lda, 1, &mut scale, &mut s); });
                        s = s + s;
                        l = 0;
                        dq(l, &mut scale, &mut s);
                        l = lda;
                        fdo!(i = 0, k - 2 => {
                            dq(l, &mut scale, &mut s);
                            dq(l + 1, &mut scale, &mut s);
                            l += lda + 1;
                        });
                        dq(l, &mut scale, &mut s);
                    }
                    value = scale * s.sqrt();
                }
            }
            let _ = (&mut i, &mut j, &mut l, &mut k, &mut aa);
            value
        }
    };
}

lanhf_wrapper!(
    /// Complex Single Precision implementation of `lanhf`
    clanhf,
    f32,
    classq
);
lanhf_wrapper!(
    /// Complex Double Precision implementation of `lanhf`
    zlanhf,
    f64,
    zlassq
);
