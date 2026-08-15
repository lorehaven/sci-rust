//! Unit tests for `laneg`, with expected values hand-computed by stepping
//! through the reference's exact arithmetic. `T = diag(1, 2, 3)` (a
//! diagonal matrix) has the trivial `L*D*Lᵀ` factorization `L = I`,
//! `D = T`, so `d = [1, 2, 3]`, `lld = [0, 0, 0]` - and `laneg`'s Sturm
//! count is then just the number of `{1, 2, 3}` less than `sigma`,
//! checked against two different twist indices `r` to confirm the count
//! doesn't depend on `r` (it's a numerical-stability choice, not part of
//! the mathematical answer).

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::laneg::dlaneg;

    const D: [f64; 3] = [1.0, 2.0, 3.0];
    const LLD: [f64; 3] = [0.0, 0.0, 0.0];

    fn run(sigma: f64, r: i32) -> i32 {
        let d = FortranArray::new(&D, &[3]);
        let lld = FortranArray::new(&LLD, &[3]);
        dlaneg(3, &d, &lld, sigma, 0.0, r)
    }

    /// `sigma = 2.5`: eigenvalues `{1, 2}` are below it, `{3}` is not, so
    /// the count is `2` - traced by hand for both `r = 1` and `r = 2`
    /// (see the module doc for the full trace) to confirm `r`-independence.
    #[test]
    fn hand_computed_count_matches_for_every_twist_index() {
        assert_eq!(run(2.5, 1), 2);
        assert_eq!(run(2.5, 2), 2);
        assert_eq!(run(2.5, 3), 2);
    }

    /// `sigma` below every eigenvalue: count `0`.
    #[test]
    fn sigma_below_everything_is_zero() {
        assert_eq!(run(0.5, 1), 0);
        assert_eq!(run(0.5, 3), 0);
    }

    /// `sigma` above every eigenvalue: count `3` (all of them).
    #[test]
    fn sigma_above_everything_is_all() {
        assert_eq!(run(10.0, 1), 3);
        assert_eq!(run(10.0, 3), 3);
    }

    /// `sigma` exactly on an eigenvalue: `T - sigma*I` is singular there,
    /// so that eigenvalue itself is not counted as "less than" `sigma`
    /// (matches `<` rather than `<=` throughout the reference).
    #[test]
    fn sigma_exactly_on_an_eigenvalue() {
        assert_eq!(run(2.0, 1), 1);
    }
}
