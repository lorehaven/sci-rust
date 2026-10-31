//! Unit tests for `lartg`, with expected values taken from reference LAPACK
//! `SLARTG`/`DLARTG`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]
    // The invariant checks below multiply and add deliberately unfused; an FMA
    // would change the residual we are measuring.
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::lartg::{clartg, dlartg, slartg, zlartg};
    use num_core::complex::Complex;

    /// The generated rotation must annihilate `g`: applying `[c s; -s c]` to
    /// `(f, g)` gives `(r, 0)`, and `c**2 + s**2 == 1` with `c >= 0`.
    fn check_invariants(f: f64, g: f64, c: f64, s: f64, r: f64) {
        // A loose relative tolerance so the same helper serves f32-derived and
        // f64 values; exactness against the reference is covered by the parity
        // harness, not here.
        let tol = 1e-6;
        assert!(c >= 0.0, "c must be non-negative, got {c}");
        assert!((c * c + s * s - 1.0).abs() < tol, "c^2 + s^2 != 1");
        // c*f + s*g == r, and -s*f + c*g == 0.
        assert!((c * f + s * g - r).abs() <= tol * r.abs().max(1.0));
        assert!((-s * f + c * g).abs() <= tol * g.abs().max(1.0));
    }

    /// When `g == 0` the rotation is the identity: `c = 1`, `s = 0`, `r = f`.
    #[test]
    fn g_zero_is_the_identity() {
        let (mut c, mut s, mut r) = (0.0_f64, 0.0, 0.0);
        dlartg(3.0, 0.0, &mut c, &mut s, &mut r);
        assert_eq!((c, s, r), (1.0, 0.0, 3.0));
    }

    /// When `f == 0` the rotation is a quarter turn: `c = 0`, `s = sign(g)`,
    /// `r = |g|`.
    #[test]
    fn f_zero_is_a_quarter_turn() {
        let (mut c, mut s, mut r) = (0.0_f64, 0.0, 0.0);
        dlartg(0.0, -2.0, &mut c, &mut s, &mut r);
        assert_eq!((c, s, r), (0.0, -1.0, 2.0));
    }

    /// A textbook in-range case: `(3, 4)` gives `r = 5`, `c = 3/5`, `s = 4/5`.
    #[test]
    fn general_in_range_case() {
        let (mut c, mut s, mut r) = (0.0_f64, 0.0, 0.0);
        dlartg(3.0, 4.0, &mut c, &mut s, &mut r);
        assert_eq!(r, 5.0);
        assert_eq!(c, 0.6);
        assert_eq!(s, 0.8);
        check_invariants(3.0, 4.0, c, s, r);
    }

    /// `r` carries the sign of `f`: with `f < 0`, `r` is negative.
    #[test]
    fn r_takes_the_sign_of_f() {
        let (mut c, mut s, mut r) = (0.0_f64, 0.0, 0.0);
        dlartg(-3.0, 4.0, &mut c, &mut s, &mut r);
        assert_eq!(r, -5.0);
        assert!(c >= 0.0);
        check_invariants(-3.0, 4.0, c, s, r);
    }

    /// The rescaling branch: components far below the safe range still produce
    /// a valid rotation.
    #[test]
    fn tiny_components_use_the_rescaling_branch() {
        let (mut c, mut s, mut r) = (0.0_f32, 0.0, 0.0);
        slartg(3e-30, 4e-30, &mut c, &mut s, &mut r);
        // c and s are scale-invariant: still 0.6 / 0.8.
        assert!((c - 0.6).abs() < 1e-6);
        assert!((s - 0.8).abs() < 1e-6);
        check_invariants(3e-30, 4e-30, f64::from(c), f64::from(s), f64::from(r));
    }

    /// The rescaling branch also handles components far above the safe range.
    #[test]
    fn huge_components_use_the_rescaling_branch() {
        let (mut c, mut s, mut r) = (0.0_f64, 0.0, 0.0);
        dlartg(3e300, 4e300, &mut c, &mut s, &mut r);
        assert!((c - 0.6).abs() < 1e-12);
        assert!((s - 0.8).abs() < 1e-12);
        check_invariants(3e300, 4e300, c, s, r);
    }

    /// The defining relation of the complex generator:
    /// `c*f + s*g == r` and `-conj(s)*f + c*g == 0`, with `c` real `>= 0` and
    /// `c**2 + |s|**2 == 1`.
    fn check_complex_invariants(
        f: Complex<f64>,
        g: Complex<f64>,
        c: f64,
        s: Complex<f64>,
        r: Complex<f64>,
    ) {
        let tol = 1e-12;
        assert!(c >= 0.0, "c must be non-negative, got {c}");
        assert!((c * c + s.norm_sqr() - 1.0).abs() < tol, "c^2 + |s|^2 != 1");
        let top = Complex::new(c, 0.0) * f + s * g;
        let bot = -s.conj() * f + Complex::new(c, 0.0) * g;
        assert!(
            (top - r).norm() <= tol * r.norm().max(1.0),
            "c*f + s*g != r"
        );
        assert!(
            bot.norm() <= tol * g.norm().max(1.0),
            "-conj(s)*f + c*g != 0"
        );
    }

    /// `clartg` with `g == 0` is the identity: `c = 1`, `s = 0`, `r = f`.
    #[test]
    fn complex_g_zero_is_the_identity() {
        let f = Complex::new(2.0_f32, -3.0);
        let (mut c, mut s, mut r) = (0.0_f32, Complex::new(0.0, 0.0), Complex::new(0.0, 0.0));
        clartg(f, Complex::new(0.0, 0.0), &mut c, &mut s, &mut r);
        assert_eq!(c, 1.0);
        assert_eq!(s, Complex::new(0.0, 0.0));
        assert_eq!(r, f);
    }

    /// A general complex case satisfies the generator's defining relations.
    #[test]
    fn complex_general_case_satisfies_invariants() {
        let f = Complex::new(3.0_f64, 4.0);
        let g = Complex::new(-1.0, 2.0);
        let (mut c, mut s, mut r) = (0.0_f64, Complex::new(0.0, 0.0), Complex::new(0.0, 0.0));
        zlartg(f, g, &mut c, &mut s, &mut r);
        check_complex_invariants(f, g, c, s, r);
    }

    /// A complex case in the rescaling regime (tiny `f`, huge `g`) still
    /// produces a valid rotation.
    #[test]
    fn complex_rescaling_branch_satisfies_invariants() {
        let f = Complex::new(1e-300_f64, -2e-300);
        let g = Complex::new(3e300, 4e300);
        let (mut c, mut s, mut r) = (0.0_f64, Complex::new(0.0, 0.0), Complex::new(0.0, 0.0));
        zlartg(f, g, &mut c, &mut s, &mut r);
        check_complex_invariants(f, g, c, s, r);
    }
}
