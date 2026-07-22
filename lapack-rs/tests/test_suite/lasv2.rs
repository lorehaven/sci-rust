//! Unit tests for `lasv2`, with expected values taken from reference LAPACK
//! `SLASV2`/`DLASV2`.

#[cfg(test)]
mod tests {
    // Exact comparisons where every value is exactly representable.
    #![allow(clippy::float_cmp)]
    #![allow(clippy::suboptimal_flops)]

    use lapack_rs::lasv2::{dlasv2, slasv2};

    /// Runs `dlasv2` and returns all six outputs as a tuple
    /// `(ssmin, ssmax, snr, csr, snl, csl)`.
    fn run(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
        let (mut mn, mut mx, mut sr, mut cr, mut sl, mut cl) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        dlasv2(
            f, g, h, &mut mn, &mut mx, &mut sr, &mut cr, &mut sl, &mut cl,
        );
        (mn, mx, sr, cr, sl, cl)
    }

    /// The rotations reconstruct the matrix:
    /// `diag(ssmax, ssmin) = [csl snl; -snl csl] [f g; 0 h] [csr -snr; snr csr]`.
    fn reconstructs(f: f64, g: f64, h: f64) {
        let (mn, mx, sr, cr, sl, cl) = run(f, g, h);
        // U * A, with U = [csl snl; -snl csl].
        let m00 = cl * f;
        let m01 = cl * g + sl * h;
        let m10 = -sl * f;
        let m11 = -sl * g + cl * h;
        // (U^T A) * V, with V = [csr -snr; snr csr].
        let d00 = m00 * cr + m01 * sr;
        let d01 = -m00 * sr + m01 * cr;
        let d10 = m10 * cr + m11 * sr;
        let d11 = -m10 * sr + m11 * cr;
        assert!((d00 - mx).abs() < 1e-12, "top-left should be ssmax");
        assert!((d11 - mn).abs() < 1e-12, "bottom-right should be ssmin");
        assert!(d01.abs() < 1e-12, "off-diagonal should vanish");
        assert!(d10.abs() < 1e-12, "off-diagonal should vanish");
    }

    /// A diagonal matrix (`g == 0`) has its |diagonal| entries as singular
    /// values and the identity rotation.
    #[test]
    fn diagonal_matrix() {
        let (mut mn, mut mx, mut sr, mut cr, mut sl, mut cl) = (0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0);
        slasv2(
            3.0, 0.0, 4.0, &mut mn, &mut mx, &mut sr, &mut cr, &mut sl, &mut cl,
        );
        // H is larger, so a swap occurs; magnitudes are 4 (max) and 3 (min).
        assert_eq!((mn.abs(), mx.abs()), (3.0, 4.0));
    }

    /// `|ssmin| * |ssmax| = |det|` and `ssmin^2 + ssmax^2 = ||A||_F^2`.
    #[test]
    fn singular_value_invariants() {
        let (f, g, h) = (2.0_f64, 3.0, 4.0);
        let (mn, mx, ..) = run(f, g, h);
        assert!((mn.abs() * mx.abs() - (f * h).abs()).abs() < 1e-12);
        let fro = f * f + g * g + h * h;
        assert!((mn * mn + mx * mx - fro).abs() < 1e-12);
    }

    /// The singular vectors are unit vectors.
    #[test]
    fn rotations_are_unit_vectors() {
        let (_, _, sr, cr, sl, cl) = run(-2.0, 5.0, 1.5);
        assert!((sr * sr + cr * cr - 1.0).abs() < 1e-12);
        assert!((sl * sl + cl * cl - 1.0).abs() < 1e-12);
    }

    /// The full decomposition reconstructs several matrices, including swapped
    /// (`|h| > |f|`) and dominant-off-diagonal cases.
    #[test]
    fn decomposition_reconstructs_matrix() {
        reconstructs(2.0, 3.0, 4.0);
        reconstructs(4.0, 3.0, 2.0);
        reconstructs(-1.0, 5.0, -2.0);
        reconstructs(1.0, 0.0, 1.0);
        reconstructs(0.5, 100.0, 0.25);
    }
}
