//! Computes the number of eigenvalues of a symmetric tridiagonal matrix that
//! are less than or equal to a given value, and performs other tasks
//! required by the bisection routines.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laebz` contains the iteration loops used by [`crate::stebz`]: with `ijob
//! = 1` it counts the eigenvalues in given intervals, with `ijob = 2` it
//! bisects intervals until each is as small as the tolerances demand, and
//! with `ijob = 3` it bisects until each interval contains exactly the
//! eigenvalue with a given index. The forms are `slaebz` and `dlaebz`.
//!
//! # Arguments
//! See the reference documentation; `ab` and `nab` are `mmax` by 2 matrices
//! (as flat arrays with leading dimension `mmax`), `nval`, `c`, `work`,
//! `iwork` are vectors. `e` is accepted for compatibility and not read.
//!
//! # Returns
//! `info`: `0` on success; `-1` for an invalid `ijob`; `mmax + 1` if more
//! intervals were needed than `mmax` allows; otherwise the number of
//! intervals that did not converge. `mout` is the number of intervals (or
//! eigenvalues, for `ijob = 1`) found.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

macro_rules! laebz_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            ijob: i32,
            nitmax: i32,
            n: i32,
            mmax: i32,
            minp: i32,
            nbmin: i32,
            abstol: $t,
            reltol: $t,
            pivmin: $t,
            d: &FortranArray<$t>,
            _e: &FortranArray<$t>,
            e2: &FortranArray<$t>,
            nval: &mut FortranArray<i32>,
            ab: &mut FortranArray<$t>,
            c: &mut FortranArray<$t>,
            mout: &mut i32,
            nab: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> i32 {
            let (m, info) = laebz(
                ijob, nitmax, n, mmax, minp, nbmin, abstol, reltol, pivmin, d.get_data(),
                e2.get_data(), nval.get_data_mut(), ab.get_data_mut(), c.get_data_mut(),
                nab.get_data_mut(), work.get_data_mut(), iwork.get_data_mut(),
            );
            if let Some(m) = m {
                *mout = m;
            }
            info
        }
    };
}

laebz_wrapper!(
    /// Real Single Precision implementation of laebz
    slaebz,
    f32
);
laebz_wrapper!(
    /// Real Double Precision implementation of laebz
    dlaebz,
    f64
);

/// The kernel on flat slices (all indices below are 1-based `Fortran` ones
/// mapped by the closures). Returns `(mout, info)`; `mout` is `None` when
/// the reference leaves it untouched (`ijob` out of range).
pub(crate) fn laebz<R: RealScalar>(
    ijob: i32,
    nitmax: i32,
    n: i32,
    mmax: i32,
    minp: i32,
    nbmin: i32,
    abstol: R,
    reltol: R,
    pivmin: R,
    d: &[R],
    e2: &[R],
    nval: &mut [i32],
    ab: &mut [R],
    c: &mut [R],
    nab: &mut [i32],
    work: &mut [R],
    iwork: &mut [i32],
) -> (Option<i32>, i32) {
    let (zero, half) = (R::zero(), R::one() / (R::one() + R::one()));
    if !(1..=3).contains(&ijob) {
        return (None, -1);
    }
    let mm = mmax as usize;
    let nu = n as usize;
    // AB(ji, jp) and NAB(ji, jp), 1-based.
    let ix = |ji: usize, jp: usize| (ji - 1) + (jp - 1) * mm;

    if ijob == 1 {
        let mut mout = 0;
        for ji in 1..=minp as usize {
            for jp in 1..=2usize {
                let mut tmp1 = d[0] - ab[ix(ji, jp)];
                if tmp1.abs() < pivmin {
                    tmp1 = -pivmin;
                }
                nab[ix(ji, jp)] = 0;
                if tmp1 <= zero {
                    nab[ix(ji, jp)] = 1;
                }
                for j in 2..=nu {
                    tmp1 = d[j - 1] - e2[j - 2] / tmp1 - ab[ix(ji, jp)];
                    if tmp1.abs() < pivmin {
                        tmp1 = -pivmin;
                    }
                    if tmp1 <= zero {
                        nab[ix(ji, jp)] += 1;
                    }
                }
            }
            mout += nab[ix(ji, 2)] - nab[ix(ji, 1)];
        }
        return (Some(mout), 0);
    }

    // Initialize for loop: KF and KL have the following meaning: intervals
    // 1,...,KF-1 have converged; KF,...,KL are the intervals still active.
    let mut kf = 1usize;
    let mut kl = minp as usize;
    if ijob == 2 {
        for ji in 1..=minp as usize {
            c[ji - 1] = half * (ab[ix(ji, 1)] + ab[ix(ji, 2)]);
        }
    }
    let mut info = 0;
    'iter: for _jit in 1..=nitmax {
        if (kl + 1 - kf) as i32 >= nbmin && nbmin > 0 {
            // Begin of Parallel Version of the loop
            for ji in kf..=kl {
                work[ji - 1] = d[0] - c[ji - 1];
                iwork[ji - 1] = 0;
                if work[ji - 1] <= pivmin {
                    iwork[ji - 1] = 1;
                    work[ji - 1] = work[ji - 1].min(-pivmin);
                }
                for j in 2..=nu {
                    work[ji - 1] = d[j - 1] - e2[j - 2] / work[ji - 1] - c[ji - 1];
                    if work[ji - 1] <= pivmin {
                        iwork[ji - 1] += 1;
                        work[ji - 1] = work[ji - 1].min(-pivmin);
                    }
                }
            }
            if ijob <= 2 {
                // IJOB=2: Choose all intervals containing eigenvalues.
                let mut klnew = kl;
                for ji in kf..=kl {
                    // Insure that N(w) is monotone
                    iwork[ji - 1] = nab[ix(ji, 2)].min(nab[ix(ji, 1)].max(iwork[ji - 1]));
                    // Update the Queue -- add intervals if both halves
                    // contain eigenvalues.
                    if iwork[ji - 1] == nab[ix(ji, 2)] {
                        // No eigenvalue in the upper interval: just use the lower interval.
                        ab[ix(ji, 2)] = c[ji - 1];
                    } else if iwork[ji - 1] == nab[ix(ji, 1)] {
                        // No eigenvalue in the lower interval: just use the upper interval.
                        ab[ix(ji, 1)] = c[ji - 1];
                    } else {
                        klnew += 1;
                        if klnew <= mm {
                            // Eigenvalue in both intervals -- add upper to queue.
                            ab[ix(klnew, 2)] = ab[ix(ji, 2)];
                            nab[ix(klnew, 2)] = nab[ix(ji, 2)];
                            ab[ix(klnew, 1)] = c[ji - 1];
                            nab[ix(klnew, 1)] = iwork[ji - 1];
                            ab[ix(ji, 2)] = c[ji - 1];
                            nab[ix(ji, 2)] = iwork[ji - 1];
                        } else {
                            info = mmax + 1;
                        }
                    }
                }
                if info != 0 {
                    return (None, info);
                }
                kl = klnew;
            } else {
                // IJOB=3: Binary search. Keep only the interval containing
                // the desired eigenvalue.
                for ji in kf..=kl {
                    if iwork[ji - 1] <= nval[ji - 1] {
                        ab[ix(ji, 1)] = c[ji - 1];
                        nab[ix(ji, 1)] = iwork[ji - 1];
                    }
                    if iwork[ji - 1] >= nval[ji - 1] {
                        ab[ix(ji, 2)] = c[ji - 1];
                        nab[ix(ji, 2)] = iwork[ji - 1];
                    }
                }
            }
        } else {
            // End of Parallel Version of the loop; Serial Version.
            let mut klnew = kl;
            for ji in kf..=kl {
                // Compute N(w), the number of eigenvalues less than w
                let tmp1 = c[ji - 1];
                let mut tmp2 = d[0] - tmp1;
                let mut itmp1 = 0;
                if tmp2 <= pivmin {
                    itmp1 = 1;
                    tmp2 = tmp2.gmin(-pivmin);
                }
                for j in 2..=nu {
                    tmp2 = d[j - 1] - e2[j - 2] / tmp2 - tmp1;
                    if tmp2 <= pivmin {
                        itmp1 += 1;
                        tmp2 = tmp2.gmin(-pivmin);
                    }
                }
                if ijob <= 2 {
                    // IJOB=2: Choose all intervals containing eigenvalues.
                    itmp1 = nab[ix(ji, 2)].min(nab[ix(ji, 1)].max(itmp1));
                    if itmp1 == nab[ix(ji, 2)] {
                        ab[ix(ji, 2)] = tmp1;
                    } else if itmp1 == nab[ix(ji, 1)] {
                        ab[ix(ji, 1)] = tmp1;
                    } else if klnew < mm {
                        klnew += 1;
                        ab[ix(klnew, 2)] = ab[ix(ji, 2)];
                        nab[ix(klnew, 2)] = nab[ix(ji, 2)];
                        ab[ix(klnew, 1)] = tmp1;
                        nab[ix(klnew, 1)] = itmp1;
                        ab[ix(ji, 2)] = tmp1;
                        nab[ix(ji, 2)] = itmp1;
                    } else {
                        return (None, mmax + 1);
                    }
                } else {
                    // IJOB=3: Binary search.
                    if itmp1 <= nval[ji - 1] {
                        ab[ix(ji, 1)] = tmp1;
                        nab[ix(ji, 1)] = itmp1;
                    }
                    if itmp1 >= nval[ji - 1] {
                        ab[ix(ji, 2)] = tmp1;
                        nab[ix(ji, 2)] = itmp1;
                    }
                }
            }
            kl = klnew;
        }

        // Check for convergence
        let mut kfnew = kf;
        for ji in kf..=kl {
            let tmp1 = (ab[ix(ji, 2)] - ab[ix(ji, 1)]).abs();
            let tmp2 = ab[ix(ji, 2)].abs().gmax(ab[ix(ji, 1)].abs());
            if tmp1 < abstol.max(pivmin).max(reltol * tmp2) || nab[ix(ji, 1)] >= nab[ix(ji, 2)] {
                // Converged -- Swap with position KFNEW, then increment KFNEW
                if ji > kfnew {
                    let (t1, t2) = (ab[ix(ji, 1)], ab[ix(ji, 2)]);
                    let (i1, i2) = (nab[ix(ji, 1)], nab[ix(ji, 2)]);
                    ab[ix(ji, 1)] = ab[ix(kfnew, 1)];
                    ab[ix(ji, 2)] = ab[ix(kfnew, 2)];
                    nab[ix(ji, 1)] = nab[ix(kfnew, 1)];
                    nab[ix(ji, 2)] = nab[ix(kfnew, 2)];
                    ab[ix(kfnew, 1)] = t1;
                    ab[ix(kfnew, 2)] = t2;
                    nab[ix(kfnew, 1)] = i1;
                    nab[ix(kfnew, 2)] = i2;
                    if ijob == 3 {
                        nval.swap(ji - 1, kfnew - 1);
                    }
                }
                kfnew += 1;
            }
        }
        kf = kfnew;

        // Choose Midpoints
        for ji in kf..=kl {
            c[ji - 1] = half * (ab[ix(ji, 1)] + ab[ix(ji, 2)]);
        }

        // If no more intervals to refine, quit.
        if kf > kl {
            break 'iter;
        }
    }
    // Converged
    info = (kl as i32 + 1 - kf as i32).max(0);
    (Some(kl as i32), info)
}
