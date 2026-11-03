//! The functions of each basis, under NumPy's names (generated from one template).

#![allow(clippy::module_name_repetitions)]

/// `numpy.polynomial.polynomial`: powers of x.
pub mod polynomial {
    use crate::error::{NumError, Result};
    use crate::math::RealOrComplex;
    use crate::ndarray::NdArray;
    use crate::polynomial::{FitStatus, Kind};

    const K: Kind = Kind::Polynomial;

    /// `polydomain`: the default domain.
    pub const POLYDOMAIN: [f64; 2] = [-1.0, 1.0];

    /// `polyzero`: the zero series.
    pub const POLYZERO: [f64; 1] = [0.0];

    /// `polyone`: the series 1.
    pub const POLYONE: [f64; 1] = [1.0];

    /// `polyx`: the series x.
    pub const POLYX: [f64; 2] = [0.0, 1.0];

    /// `polyline(off, scl)`: the series `off + scl*x`.
    #[must_use]
    pub fn polyline(off: f64, scl: f64) -> Vec<f64> {
        K.line(off, scl)
    }

    /// `polyadd(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn polyadd(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::add(c1, c2)
    }

    /// `polysub(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn polysub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::sub(c1, c2)
    }

    /// `polymulx(c)`: multiplication by x.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn polymulx(c: &[f64]) -> Result<Vec<f64>> {
        K.mulx(c)
    }

    /// `polymul(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn polymul(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        K.mul(c1, c2)
    }

    /// `polydiv(c1, c2)`: quotient and remainder.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor.
    pub fn polydiv(c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        K.div(c1, c2)
    }

    /// `polypow(c, pow, maxpower)`.
    ///
    /// # Errors
    /// `ValueError` if the power is above `maxpower` (16 unless `None` is passed).
    pub fn polypow(c: &[f64], pow: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        K.pow(c, pow, maxpower)
    }

    /// `polyval(x, c)`: the series at the points of `x`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn polyval(x: &NdArray<f64>, c: &[f64]) -> Result<NdArray<f64>> {
        if c.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(x.map(|&v| K.val(v, c)))
    }

    /// `polyvander(x, deg)`: the matrix of the basis at the points; one more axis than `x`.
    ///
    /// # Errors
    /// Never for a valid shape.
    pub fn polyvander(x: &NdArray<f64>, deg: usize) -> Result<NdArray<f64>> {
        let rows = K.vander(&x.to_vec(), deg);
        let mut shape = x.shape().to_vec();
        shape.push(deg + 1);
        NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
    }

    /// `polyder(c, m, scl)`: the derivative.
    #[must_use]
    pub fn polyder(c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        K.der(c, m, scl)
    }

    /// `polyint(c, m, k, lbnd, scl)`: the integral.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn polyint(c: &[f64], m: usize, k: &[f64], lbnd: f64, scl: f64) -> Result<Vec<f64>> {
        K.integ(c, m, k, lbnd, scl)
    }

    /// `polyfromroots(roots)`: the monic series with these roots.
    ///
    /// # Errors
    /// Never for finite roots.
    pub fn polyfromroots(roots: &[f64]) -> Result<Vec<f64>> {
        K.fromroots(roots)
    }

    /// `polycompanion(c)`: the companion matrix.
    ///
    /// # Errors
    /// `ValueError` if the series has less than degree 1.
    pub fn polycompanion(c: &[f64]) -> Result<NdArray<f64>> {
        crate::array2(K.companion(c)?)
    }

    /// `polyroots(c)`: the roots of the series.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn polyroots(c: &[f64]) -> Result<RealOrComplex> {
        K.roots(c)
    }

    /// `polyfit(x, y, deg, rcond, w)`: least-squares fit of degree `deg`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn polyfit(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?.0)
    }

    /// `polyfit(..., full=True)`: the coefficients and the status.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn polyfit_full(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)
    }

    /// `polyfit(..., deg=[...])`: a fit with only the listed degrees.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn polyfit_degrees(
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, deg, rcond, w)?.0)
    }
}

/// `numpy.polynomial.chebyshev`: Chebyshev series.
pub mod chebyshev {
    use crate::error::{NumError, Result};
    use crate::math::RealOrComplex;
    use crate::ndarray::NdArray;
    use crate::polynomial::{FitStatus, Kind};

    const K: Kind = Kind::Chebyshev;

    /// `chebdomain`: the default domain.
    pub const CHEBDOMAIN: [f64; 2] = [-1.0, 1.0];

    /// `chebzero`: the zero series.
    pub const CHEBZERO: [f64; 1] = [0.0];

    /// `chebone`: the series 1.
    pub const CHEBONE: [f64; 1] = [1.0];

    /// `chebx`: the series x.
    pub const CHEBX: [f64; 2] = [0.0, 1.0];

    /// `chebline(off, scl)`: the series `off + scl*x`.
    #[must_use]
    pub fn chebline(off: f64, scl: f64) -> Vec<f64> {
        K.line(off, scl)
    }

    /// `chebadd(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn chebadd(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::add(c1, c2)
    }

    /// `chebsub(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn chebsub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::sub(c1, c2)
    }

    /// `chebmulx(c)`: multiplication by x.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn chebmulx(c: &[f64]) -> Result<Vec<f64>> {
        K.mulx(c)
    }

    /// `chebmul(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn chebmul(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        K.mul(c1, c2)
    }

    /// `chebdiv(c1, c2)`: quotient and remainder.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor.
    pub fn chebdiv(c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        K.div(c1, c2)
    }

    /// `chebpow(c, pow, maxpower)`.
    ///
    /// # Errors
    /// `ValueError` if the power is above `maxpower` (16 unless `None` is passed).
    pub fn chebpow(c: &[f64], pow: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        K.pow(c, pow, maxpower)
    }

    /// `chebval(x, c)`: the series at the points of `x`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn chebval(x: &NdArray<f64>, c: &[f64]) -> Result<NdArray<f64>> {
        if c.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(x.map(|&v| K.val(v, c)))
    }

    /// `chebvander(x, deg)`: the matrix of the basis at the points; one more axis than `x`.
    ///
    /// # Errors
    /// Never for a valid shape.
    pub fn chebvander(x: &NdArray<f64>, deg: usize) -> Result<NdArray<f64>> {
        let rows = K.vander(&x.to_vec(), deg);
        let mut shape = x.shape().to_vec();
        shape.push(deg + 1);
        NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
    }

    /// `chebder(c, m, scl)`: the derivative.
    #[must_use]
    pub fn chebder(c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        K.der(c, m, scl)
    }

    /// `chebint(c, m, k, lbnd, scl)`: the integral.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn chebint(c: &[f64], m: usize, k: &[f64], lbnd: f64, scl: f64) -> Result<Vec<f64>> {
        K.integ(c, m, k, lbnd, scl)
    }

    /// `chebfromroots(roots)`: the monic series with these roots.
    ///
    /// # Errors
    /// Never for finite roots.
    pub fn chebfromroots(roots: &[f64]) -> Result<Vec<f64>> {
        K.fromroots(roots)
    }

    /// `chebcompanion(c)`: the companion matrix.
    ///
    /// # Errors
    /// `ValueError` if the series has less than degree 1.
    pub fn chebcompanion(c: &[f64]) -> Result<NdArray<f64>> {
        crate::array2(K.companion(c)?)
    }

    /// `chebroots(c)`: the roots of the series.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn chebroots(c: &[f64]) -> Result<RealOrComplex> {
        K.roots(c)
    }

    /// `chebfit(x, y, deg, rcond, w)`: least-squares fit of degree `deg`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn chebfit(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?.0)
    }

    /// `chebfit(..., full=True)`: the coefficients and the status.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn chebfit_full(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)
    }

    /// `chebfit(..., deg=[...])`: a fit with only the listed degrees.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn chebfit_degrees(
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, deg, rcond, w)?.0)
    }

    /// `chebweight(x)`: the weight function of the basis.
    #[must_use]
    pub fn chebweight(x: &NdArray<f64>) -> NdArray<f64> {
        x.map(|&v| K.weight(v))
    }

    /// `poly2cheb(pol)`: power-basis coefficients in this basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn poly2cheb(pol: &[f64]) -> Result<Vec<f64>> {
        K.power_to_basis(pol)
    }

    /// `cheb2poly(c)`: coefficients in the power basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn cheb2poly(c: &[f64]) -> Result<Vec<f64>> {
        K.to_poly(c)
    }

    /// `chebgauss(deg)`: nodes and weights of Gauss-Chebyshev quadrature.
    ///
    /// # Errors
    /// `ValueError` unless `deg` is positive.
    pub fn chebgauss(deg: usize) -> Result<(NdArray<f64>, NdArray<f64>)> {
        if deg == 0 {
            return Err(NumError::value("deg must be a positive integer"));
        }
        let n = deg as f64;
        let x = (0..deg)
            .map(|i| (std::f64::consts::PI * (2 * i + 1) as f64 / (2.0 * n)).cos())
            .collect();
        Ok((
            NdArray::from_values(x),
            NdArray::from_values(vec![std::f64::consts::PI / n; deg]),
        ))
    }

    /// `chebpts1(npts)`: Chebyshev points of the first kind.
    ///
    /// # Errors
    /// `ValueError` unless `npts >= 1`.
    pub fn chebpts1(npts: usize) -> Result<NdArray<f64>> {
        if npts < 1 {
            return Err(NumError::value("npts must be >= 1"));
        }
        let n = npts as f64;
        Ok(NdArray::from_values(
            (0..npts)
                .map(|i| (0.5 * std::f64::consts::PI / n * (2.0 * i as f64 - n + 1.0)).sin())
                .collect(),
        ))
    }

    /// `chebpts2(npts)`: Chebyshev points of the second kind.
    ///
    /// # Errors
    /// `ValueError` unless `npts >= 2`.
    pub fn chebpts2(npts: usize) -> Result<NdArray<f64>> {
        if npts < 2 {
            return Err(NumError::value("npts must be >= 2"));
        }
        let x = crate::linspace(-std::f64::consts::PI, 0.0, npts, true);
        Ok(x.map(|v| v.cos()))
    }

    /// `chebinterpolate(func, deg)`: the series of degree `deg` that interpolates `func` at the Chebyshev points.
    ///
    /// # Errors
    /// Never.
    pub fn chebinterpolate(func: impl Fn(f64) -> f64, deg: usize) -> Result<Vec<f64>> {
        let order = deg + 1;
        let xcheb = chebpts1(order)?.to_vec();
        let y: Vec<f64> = xcheb.iter().map(|&v| func(v)).collect();
        let m = K.vander(&xcheb, deg);
        let mut c: Vec<f64> = (0..order)
            .map(|j| m.iter().zip(&y).map(|(row, yi)| row[j] * yi).sum())
            .collect();
        c[0] /= order as f64;
        for v in &mut c[1..] {
            *v /= 0.5 * order as f64;
        }
        Ok(c)
    }
}

/// `numpy.polynomial.legendre`: Legendre series.
pub mod legendre {
    use crate::error::{NumError, Result};
    use crate::math::RealOrComplex;
    use crate::ndarray::NdArray;
    use crate::polynomial::{FitStatus, Kind};

    const K: Kind = Kind::Legendre;

    /// `legdomain`: the default domain.
    pub const LEGDOMAIN: [f64; 2] = [-1.0, 1.0];

    /// `legzero`: the zero series.
    pub const LEGZERO: [f64; 1] = [0.0];

    /// `legone`: the series 1.
    pub const LEGONE: [f64; 1] = [1.0];

    /// `legx`: the series x.
    pub const LEGX: [f64; 2] = [0.0, 1.0];

    /// `legline(off, scl)`: the series `off + scl*x`.
    #[must_use]
    pub fn legline(off: f64, scl: f64) -> Vec<f64> {
        K.line(off, scl)
    }

    /// `legadd(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn legadd(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::add(c1, c2)
    }

    /// `legsub(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn legsub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::sub(c1, c2)
    }

    /// `legmulx(c)`: multiplication by x.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn legmulx(c: &[f64]) -> Result<Vec<f64>> {
        K.mulx(c)
    }

    /// `legmul(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn legmul(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        K.mul(c1, c2)
    }

    /// `legdiv(c1, c2)`: quotient and remainder.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor.
    pub fn legdiv(c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        K.div(c1, c2)
    }

    /// `legpow(c, pow, maxpower)`.
    ///
    /// # Errors
    /// `ValueError` if the power is above `maxpower` (16 unless `None` is passed).
    pub fn legpow(c: &[f64], pow: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        K.pow(c, pow, maxpower)
    }

    /// `legval(x, c)`: the series at the points of `x`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn legval(x: &NdArray<f64>, c: &[f64]) -> Result<NdArray<f64>> {
        if c.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(x.map(|&v| K.val(v, c)))
    }

    /// `legvander(x, deg)`: the matrix of the basis at the points; one more axis than `x`.
    ///
    /// # Errors
    /// Never for a valid shape.
    pub fn legvander(x: &NdArray<f64>, deg: usize) -> Result<NdArray<f64>> {
        let rows = K.vander(&x.to_vec(), deg);
        let mut shape = x.shape().to_vec();
        shape.push(deg + 1);
        NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
    }

    /// `legder(c, m, scl)`: the derivative.
    #[must_use]
    pub fn legder(c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        K.der(c, m, scl)
    }

    /// `legint(c, m, k, lbnd, scl)`: the integral.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn legint(c: &[f64], m: usize, k: &[f64], lbnd: f64, scl: f64) -> Result<Vec<f64>> {
        K.integ(c, m, k, lbnd, scl)
    }

    /// `legfromroots(roots)`: the monic series with these roots.
    ///
    /// # Errors
    /// Never for finite roots.
    pub fn legfromroots(roots: &[f64]) -> Result<Vec<f64>> {
        K.fromroots(roots)
    }

    /// `legcompanion(c)`: the companion matrix.
    ///
    /// # Errors
    /// `ValueError` if the series has less than degree 1.
    pub fn legcompanion(c: &[f64]) -> Result<NdArray<f64>> {
        crate::array2(K.companion(c)?)
    }

    /// `legroots(c)`: the roots of the series.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn legroots(c: &[f64]) -> Result<RealOrComplex> {
        K.roots(c)
    }

    /// `legfit(x, y, deg, rcond, w)`: least-squares fit of degree `deg`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn legfit(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?.0)
    }

    /// `legfit(..., full=True)`: the coefficients and the status.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn legfit_full(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)
    }

    /// `legfit(..., deg=[...])`: a fit with only the listed degrees.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn legfit_degrees(
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, deg, rcond, w)?.0)
    }

    /// `legweight(x)`: the weight function of the basis.
    #[must_use]
    pub fn legweight(x: &NdArray<f64>) -> NdArray<f64> {
        x.map(|&v| K.weight(v))
    }

    /// `leggauss(deg)`: nodes and weights of Gauss quadrature.
    ///
    /// # Errors
    /// `ValueError` unless `deg` is positive.
    pub fn leggauss(deg: usize) -> Result<(NdArray<f64>, NdArray<f64>)> {
        let (x, w) = K.gauss(deg)?;
        Ok((NdArray::from_values(x), NdArray::from_values(w)))
    }

    /// `poly2leg(pol)`: power-basis coefficients in this basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn poly2leg(pol: &[f64]) -> Result<Vec<f64>> {
        K.power_to_basis(pol)
    }

    /// `leg2poly(c)`: coefficients in the power basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn leg2poly(c: &[f64]) -> Result<Vec<f64>> {
        K.to_poly(c)
    }
}

/// `numpy.polynomial.laguerre`: Laguerre series.
pub mod laguerre {
    use crate::error::{NumError, Result};
    use crate::math::RealOrComplex;
    use crate::ndarray::NdArray;
    use crate::polynomial::{FitStatus, Kind};

    const K: Kind = Kind::Laguerre;

    /// `lagdomain`: the default domain.
    pub const LAGDOMAIN: [f64; 2] = [0.0, 1.0];

    /// `lagzero`: the zero series.
    pub const LAGZERO: [f64; 1] = [0.0];

    /// `lagone`: the series 1.
    pub const LAGONE: [f64; 1] = [1.0];

    /// `lagx`: the series x.
    pub const LAGX: [f64; 2] = [1.0, -1.0];

    /// `lagline(off, scl)`: the series `off + scl*x`.
    #[must_use]
    pub fn lagline(off: f64, scl: f64) -> Vec<f64> {
        K.line(off, scl)
    }

    /// `lagadd(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn lagadd(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::add(c1, c2)
    }

    /// `lagsub(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn lagsub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::sub(c1, c2)
    }

    /// `lagmulx(c)`: multiplication by x.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn lagmulx(c: &[f64]) -> Result<Vec<f64>> {
        K.mulx(c)
    }

    /// `lagmul(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn lagmul(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        K.mul(c1, c2)
    }

    /// `lagdiv(c1, c2)`: quotient and remainder.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor.
    pub fn lagdiv(c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        K.div(c1, c2)
    }

    /// `lagpow(c, pow, maxpower)`.
    ///
    /// # Errors
    /// `ValueError` if the power is above `maxpower` (16 unless `None` is passed).
    pub fn lagpow(c: &[f64], pow: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        K.pow(c, pow, maxpower)
    }

    /// `lagval(x, c)`: the series at the points of `x`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn lagval(x: &NdArray<f64>, c: &[f64]) -> Result<NdArray<f64>> {
        if c.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(x.map(|&v| K.val(v, c)))
    }

    /// `lagvander(x, deg)`: the matrix of the basis at the points; one more axis than `x`.
    ///
    /// # Errors
    /// Never for a valid shape.
    pub fn lagvander(x: &NdArray<f64>, deg: usize) -> Result<NdArray<f64>> {
        let rows = K.vander(&x.to_vec(), deg);
        let mut shape = x.shape().to_vec();
        shape.push(deg + 1);
        NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
    }

    /// `lagder(c, m, scl)`: the derivative.
    #[must_use]
    pub fn lagder(c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        K.der(c, m, scl)
    }

    /// `lagint(c, m, k, lbnd, scl)`: the integral.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn lagint(c: &[f64], m: usize, k: &[f64], lbnd: f64, scl: f64) -> Result<Vec<f64>> {
        K.integ(c, m, k, lbnd, scl)
    }

    /// `lagfromroots(roots)`: the monic series with these roots.
    ///
    /// # Errors
    /// Never for finite roots.
    pub fn lagfromroots(roots: &[f64]) -> Result<Vec<f64>> {
        K.fromroots(roots)
    }

    /// `lagcompanion(c)`: the companion matrix.
    ///
    /// # Errors
    /// `ValueError` if the series has less than degree 1.
    pub fn lagcompanion(c: &[f64]) -> Result<NdArray<f64>> {
        crate::array2(K.companion(c)?)
    }

    /// `lagroots(c)`: the roots of the series.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn lagroots(c: &[f64]) -> Result<RealOrComplex> {
        K.roots(c)
    }

    /// `lagfit(x, y, deg, rcond, w)`: least-squares fit of degree `deg`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn lagfit(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?.0)
    }

    /// `lagfit(..., full=True)`: the coefficients and the status.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn lagfit_full(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)
    }

    /// `lagfit(..., deg=[...])`: a fit with only the listed degrees.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn lagfit_degrees(
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, deg, rcond, w)?.0)
    }

    /// `lagweight(x)`: the weight function of the basis.
    #[must_use]
    pub fn lagweight(x: &NdArray<f64>) -> NdArray<f64> {
        x.map(|&v| K.weight(v))
    }

    /// `laggauss(deg)`: nodes and weights of Gauss quadrature.
    ///
    /// # Errors
    /// `ValueError` unless `deg` is positive.
    pub fn laggauss(deg: usize) -> Result<(NdArray<f64>, NdArray<f64>)> {
        let (x, w) = K.gauss(deg)?;
        Ok((NdArray::from_values(x), NdArray::from_values(w)))
    }

    /// `poly2lag(pol)`: power-basis coefficients in this basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn poly2lag(pol: &[f64]) -> Result<Vec<f64>> {
        K.power_to_basis(pol)
    }

    /// `lag2poly(c)`: coefficients in the power basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn lag2poly(c: &[f64]) -> Result<Vec<f64>> {
        K.to_poly(c)
    }
}

/// `numpy.polynomial.hermite`: Hermite series (physicists').
pub mod hermite {
    use crate::error::{NumError, Result};
    use crate::math::RealOrComplex;
    use crate::ndarray::NdArray;
    use crate::polynomial::{FitStatus, Kind};

    const K: Kind = Kind::Hermite;

    /// `hermdomain`: the default domain.
    pub const HERMDOMAIN: [f64; 2] = [-1.0, 1.0];

    /// `hermzero`: the zero series.
    pub const HERMZERO: [f64; 1] = [0.0];

    /// `hermone`: the series 1.
    pub const HERMONE: [f64; 1] = [1.0];

    /// `hermx`: the series x.
    pub const HERMX: [f64; 2] = [0.0, 0.5];

    /// `hermline(off, scl)`: the series `off + scl*x`.
    #[must_use]
    pub fn hermline(off: f64, scl: f64) -> Vec<f64> {
        K.line(off, scl)
    }

    /// `hermadd(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermadd(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::add(c1, c2)
    }

    /// `hermsub(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermsub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::sub(c1, c2)
    }

    /// `hermmulx(c)`: multiplication by x.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermmulx(c: &[f64]) -> Result<Vec<f64>> {
        K.mulx(c)
    }

    /// `hermmul(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermmul(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        K.mul(c1, c2)
    }

    /// `hermdiv(c1, c2)`: quotient and remainder.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor.
    pub fn hermdiv(c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        K.div(c1, c2)
    }

    /// `hermpow(c, pow, maxpower)`.
    ///
    /// # Errors
    /// `ValueError` if the power is above `maxpower` (16 unless `None` is passed).
    pub fn hermpow(c: &[f64], pow: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        K.pow(c, pow, maxpower)
    }

    /// `hermval(x, c)`: the series at the points of `x`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermval(x: &NdArray<f64>, c: &[f64]) -> Result<NdArray<f64>> {
        if c.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(x.map(|&v| K.val(v, c)))
    }

    /// `hermvander(x, deg)`: the matrix of the basis at the points; one more axis than `x`.
    ///
    /// # Errors
    /// Never for a valid shape.
    pub fn hermvander(x: &NdArray<f64>, deg: usize) -> Result<NdArray<f64>> {
        let rows = K.vander(&x.to_vec(), deg);
        let mut shape = x.shape().to_vec();
        shape.push(deg + 1);
        NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
    }

    /// `hermder(c, m, scl)`: the derivative.
    #[must_use]
    pub fn hermder(c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        K.der(c, m, scl)
    }

    /// `hermint(c, m, k, lbnd, scl)`: the integral.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn hermint(c: &[f64], m: usize, k: &[f64], lbnd: f64, scl: f64) -> Result<Vec<f64>> {
        K.integ(c, m, k, lbnd, scl)
    }

    /// `hermfromroots(roots)`: the monic series with these roots.
    ///
    /// # Errors
    /// Never for finite roots.
    pub fn hermfromroots(roots: &[f64]) -> Result<Vec<f64>> {
        K.fromroots(roots)
    }

    /// `hermcompanion(c)`: the companion matrix.
    ///
    /// # Errors
    /// `ValueError` if the series has less than degree 1.
    pub fn hermcompanion(c: &[f64]) -> Result<NdArray<f64>> {
        crate::array2(K.companion(c)?)
    }

    /// `hermroots(c)`: the roots of the series.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn hermroots(c: &[f64]) -> Result<RealOrComplex> {
        K.roots(c)
    }

    /// `hermfit(x, y, deg, rcond, w)`: least-squares fit of degree `deg`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn hermfit(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?.0)
    }

    /// `hermfit(..., full=True)`: the coefficients and the status.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn hermfit_full(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)
    }

    /// `hermfit(..., deg=[...])`: a fit with only the listed degrees.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn hermfit_degrees(
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, deg, rcond, w)?.0)
    }

    /// `hermweight(x)`: the weight function of the basis.
    #[must_use]
    pub fn hermweight(x: &NdArray<f64>) -> NdArray<f64> {
        x.map(|&v| K.weight(v))
    }

    /// `hermgauss(deg)`: nodes and weights of Gauss quadrature.
    ///
    /// # Errors
    /// `ValueError` unless `deg` is positive.
    pub fn hermgauss(deg: usize) -> Result<(NdArray<f64>, NdArray<f64>)> {
        let (x, w) = K.gauss(deg)?;
        Ok((NdArray::from_values(x), NdArray::from_values(w)))
    }

    /// `poly2herm(pol)`: power-basis coefficients in this basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn poly2herm(pol: &[f64]) -> Result<Vec<f64>> {
        K.power_to_basis(pol)
    }

    /// `herm2poly(c)`: coefficients in the power basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn herm2poly(c: &[f64]) -> Result<Vec<f64>> {
        K.to_poly(c)
    }
}

/// `numpy.polynomial.hermite_e`: Hermite series (probabilists').
pub mod hermite_e {
    use crate::error::{NumError, Result};
    use crate::math::RealOrComplex;
    use crate::ndarray::NdArray;
    use crate::polynomial::{FitStatus, Kind};

    const K: Kind = Kind::HermiteE;

    /// `hermedomain`: the default domain.
    pub const HERMEDOMAIN: [f64; 2] = [-1.0, 1.0];

    /// `hermezero`: the zero series.
    pub const HERMEZERO: [f64; 1] = [0.0];

    /// `hermeone`: the series 1.
    pub const HERMEONE: [f64; 1] = [1.0];

    /// `hermex`: the series x.
    pub const HERMEX: [f64; 2] = [0.0, 1.0];

    /// `hermeline(off, scl)`: the series `off + scl*x`.
    #[must_use]
    pub fn hermeline(off: f64, scl: f64) -> Vec<f64> {
        K.line(off, scl)
    }

    /// `hermeadd(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermeadd(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::add(c1, c2)
    }

    /// `hermesub(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermesub(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        crate::polynomial::sub(c1, c2)
    }

    /// `hermemulx(c)`: multiplication by x.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermemulx(c: &[f64]) -> Result<Vec<f64>> {
        K.mulx(c)
    }

    /// `hermemul(c1, c2)`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermemul(c1: &[f64], c2: &[f64]) -> Result<Vec<f64>> {
        K.mul(c1, c2)
    }

    /// `hermediv(c1, c2)`: quotient and remainder.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor.
    pub fn hermediv(c1: &[f64], c2: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        K.div(c1, c2)
    }

    /// `hermepow(c, pow, maxpower)`.
    ///
    /// # Errors
    /// `ValueError` if the power is above `maxpower` (16 unless `None` is passed).
    pub fn hermepow(c: &[f64], pow: usize, maxpower: Option<usize>) -> Result<Vec<f64>> {
        K.pow(c, pow, maxpower)
    }

    /// `hermeval(x, c)`: the series at the points of `x`.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn hermeval(x: &NdArray<f64>, c: &[f64]) -> Result<NdArray<f64>> {
        if c.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(x.map(|&v| K.val(v, c)))
    }

    /// `hermevander(x, deg)`: the matrix of the basis at the points; one more axis than `x`.
    ///
    /// # Errors
    /// Never for a valid shape.
    pub fn hermevander(x: &NdArray<f64>, deg: usize) -> Result<NdArray<f64>> {
        let rows = K.vander(&x.to_vec(), deg);
        let mut shape = x.shape().to_vec();
        shape.push(deg + 1);
        NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
    }

    /// `hermeder(c, m, scl)`: the derivative.
    #[must_use]
    pub fn hermeder(c: &[f64], m: usize, scl: f64) -> Vec<f64> {
        K.der(c, m, scl)
    }

    /// `hermeint(c, m, k, lbnd, scl)`: the integral.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn hermeint(c: &[f64], m: usize, k: &[f64], lbnd: f64, scl: f64) -> Result<Vec<f64>> {
        K.integ(c, m, k, lbnd, scl)
    }

    /// `hermefromroots(roots)`: the monic series with these roots.
    ///
    /// # Errors
    /// Never for finite roots.
    pub fn hermefromroots(roots: &[f64]) -> Result<Vec<f64>> {
        K.fromroots(roots)
    }

    /// `hermecompanion(c)`: the companion matrix.
    ///
    /// # Errors
    /// `ValueError` if the series has less than degree 1.
    pub fn hermecompanion(c: &[f64]) -> Result<NdArray<f64>> {
        crate::array2(K.companion(c)?)
    }

    /// `hermeroots(c)`: the roots of the series.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn hermeroots(c: &[f64]) -> Result<RealOrComplex> {
        K.roots(c)
    }

    /// `hermefit(x, y, deg, rcond, w)`: least-squares fit of degree `deg`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn hermefit(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?.0)
    }

    /// `hermefit(..., full=True)`: the coefficients and the status.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn hermefit_full(
        x: &[f64],
        y: &[f64],
        deg: usize,
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<(Vec<f64>, FitStatus)> {
        K.fit(x, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)
    }

    /// `hermefit(..., deg=[...])`: a fit with only the listed degrees.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths.
    pub fn hermefit_degrees(
        x: &[f64],
        y: &[f64],
        deg: &[usize],
        rcond: Option<f64>,
        w: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        Ok(K.fit(x, y, deg, rcond, w)?.0)
    }

    /// `hermeweight(x)`: the weight function of the basis.
    #[must_use]
    pub fn hermeweight(x: &NdArray<f64>) -> NdArray<f64> {
        x.map(|&v| K.weight(v))
    }

    /// `hermegauss(deg)`: nodes and weights of Gauss quadrature.
    ///
    /// # Errors
    /// `ValueError` unless `deg` is positive.
    pub fn hermegauss(deg: usize) -> Result<(NdArray<f64>, NdArray<f64>)> {
        let (x, w) = K.gauss(deg)?;
        Ok((NdArray::from_values(x), NdArray::from_values(w)))
    }

    /// `poly2herme(pol)`: power-basis coefficients in this basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn poly2herme(pol: &[f64]) -> Result<Vec<f64>> {
        K.power_to_basis(pol)
    }

    /// `herme2poly(c)`: coefficients in the power basis.
    ///
    /// # Errors
    /// `ValueError` for an empty series.
    pub fn herme2poly(c: &[f64]) -> Result<Vec<f64>> {
        K.to_poly(c)
    }
}
