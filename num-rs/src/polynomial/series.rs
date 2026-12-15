//! The classes of `numpy.polynomial`: a series with a domain and a window.

use crate::error::{ErrorKind, NumError, Result};
use crate::math::RealOrComplex;
use crate::ndarray::NdArray;

use std::cell::Cell;
use std::fmt;

use super::{FitStatus, Kind, series, trimseq};

/// The default printing style of series: `numpy.polynomial.set_default_printstyle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrintStyle {
    /// `"ascii"`: `1.0 + 2.0 x**1`.
    Ascii,
    /// `"unicode"`: `1.0 + 2.0·x¹` (the default off Windows).
    Unicode,
}

thread_local! {
    static STYLE: Cell<PrintStyle> = const { Cell::new(PrintStyle::Unicode) };
}

/// `numpy.polynomial.set_default_printstyle(style)`.
///
/// # Errors
/// `ValueError` unless `style` is `"ascii"` or `"unicode"`.
pub fn set_default_printstyle(style: &str) -> Result<()> {
    let style = match style {
        "ascii" => PrintStyle::Ascii,
        "unicode" => PrintStyle::Unicode,
        _ => {
            return Err(NumError::value(
                "Unsupported format string 'ascii' or 'unicode' expected",
            ));
        }
    };
    STYLE.with(|s| s.set(style));
    Ok(())
}

/// The style [`set_default_printstyle`] set (`Unicode` at first).
#[must_use]
pub fn default_printstyle() -> PrintStyle {
    STYLE.with(Cell::get)
}

/// `numpy.polynomial.polyutils.format_float(x, parens)`: a coefficient as the polynomial printers write it.
#[must_use]
pub fn format_float(x: f64, parens: bool) -> String {
    use crate::printing::{
        FloatMode, FloatStyle, Sign, Trim, format_float_positional, format_float_scientific,
        get_printoptions,
    };
    let o = get_printoptions();
    if x.is_nan() {
        return o.nanstr;
    }
    if x.is_infinite() {
        return o.infstr;
    }
    let precision = i64::try_from(o.precision).unwrap_or(8);
    let limit = 10.0_f64.powi(
        i32::try_from((-(precision - 1)).div_euclid(2))
            .unwrap_or(0)
            .min(0),
    );
    let exp_format = x != 0.0 && (x.abs() >= 1e8 || x.abs() < limit);
    let fixed = o.floatmode == FloatMode::Fixed;
    let style = FloatStyle {
        precision: Some(o.precision),
        unique: !fixed,
        trim: if fixed { Trim::Keep } else { Trim::Zero },
        sign_plus: o.sign == Sign::Plus,
        ..FloatStyle::default()
    };
    if exp_format {
        let s = format_float_scientific(x, &style);
        if parens { format!("({s})") } else { s }
    } else {
        format_float_positional(x, &style)
    }
}

/// `numpy.polynomial.polyutils.getdomain(x)`: the smallest interval that holds the points.
#[must_use]
pub fn getdomain(x: &[f64]) -> [f64; 2] {
    let min = x.iter().copied().fold(f64::INFINITY, f64::min);
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    [min, max]
}

/// `numpy.polynomial.polyutils.mapparms(old, new)`: the offset and scale of the linear map between two intervals.
#[must_use]
pub fn mapparms(old: [f64; 2], new: [f64; 2]) -> (f64, f64) {
    let oldlen = old[1] - old[0];
    let newlen = new[1] - new[0];
    (
        (old[1] * new[0] - old[0] * new[1]) / oldlen,
        newlen / oldlen,
    )
}

/// `numpy.polynomial.polyutils.mapdomain(x, old, new)`.
#[must_use]
pub fn mapdomain(x: f64, old: [f64; 2], new: [f64; 2]) -> f64 {
    let (off, scl) = mapparms(old, new);
    off + scl * x
}

/// `numpy.polynomial.polyutils.trimcoef(c, tol)`: drops trailing coefficients not above `tol`.
///
/// # Errors
/// `ValueError` if `tol` is negative or `c` is empty.
pub fn trimcoef(c: &[f64], tol: f64) -> Result<Vec<f64>> {
    if tol < 0.0 {
        return Err(NumError::value("tol must be non-negative"));
    }
    let c = series(c)?;
    Ok(c.iter()
        .rposition(|v| v.abs() > tol)
        .map_or_else(|| vec![0.0], |i| c[..=i].to_vec()))
}

/// A series in one of the bases, with a domain and a window (`Polynomial`, `Chebyshev`, `Legendre`, `Laguerre`,
/// `Hermite`, `HermiteE`).
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    kind: Kind,
    coef: Vec<f64>,
    domain: [f64; 2],
    window: [f64; 2],
    symbol: String,
}

fn window_of(kind: Kind) -> [f64; 2] {
    kind.domain()
}

impl Series {
    /// `Class(coef)`: the default domain and window.
    ///
    /// # Errors
    /// `ValueError` if `coef` is empty.
    pub fn new(kind: Kind, coef: &[f64]) -> Result<Self> {
        Self::with(kind, coef, kind.domain(), window_of(kind))
    }

    /// `Class(coef, domain, window)`.
    ///
    /// # Errors
    /// `ValueError` if `coef` is empty.
    pub fn with(kind: Kind, coef: &[f64], domain: [f64; 2], window: [f64; 2]) -> Result<Self> {
        if coef.is_empty() {
            return Err(NumError::value("Coefficient array is empty"));
        }
        Ok(Self {
            kind,
            coef: coef.to_vec(),
            domain,
            window,
            symbol: "x".to_string(),
        })
    }

    fn like(&self, coef: Vec<f64>) -> Self {
        Self {
            kind: self.kind,
            coef,
            domain: self.domain,
            window: self.window,
            symbol: self.symbol.clone(),
        }
    }

    fn check(&self, other: &Self) -> Result<()> {
        if self.kind != other.kind {
            return Err(NumError::new(ErrorKind::Type, "Polynomial types differ"));
        }
        if self.domain != other.domain {
            return Err(NumError::new(ErrorKind::Type, "Domains differ"));
        }
        if self.window != other.window {
            return Err(NumError::new(ErrorKind::Type, "Windows differ"));
        }
        Ok(())
    }

    /// The basis.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// `coef`.
    #[must_use]
    pub fn coef(&self) -> &[f64] {
        &self.coef
    }

    /// `domain`.
    #[must_use]
    pub const fn domain(&self) -> [f64; 2] {
        self.domain
    }

    /// `window`.
    #[must_use]
    pub const fn window(&self) -> [f64; 2] {
        self.window
    }

    /// `symbol`: the name of the variable in the printed forms (`"x"`).
    #[must_use]
    pub fn symbol(&self) -> &str {
        &self.symbol
    }

    /// The same series with another `symbol`.
    #[must_use]
    pub fn with_symbol(mut self, symbol: &str) -> Self {
        self.symbol = symbol.to_string();
        self
    }

    /// `repr(p)`: `Chebyshev([1., 2.], domain=[-1.,  1.], window=[-1.,  1.], symbol='x')`.
    #[must_use]
    pub fn repr(&self) -> String {
        let inner = |a: &[f64]| {
            let text = crate::printing::array_repr(&NdArray::from_values(a.to_vec()));
            text.strip_prefix("array(")
                .and_then(|t| t.strip_suffix(')'))
                .unwrap_or(&text)
                .to_string()
        };
        format!(
            "{}({}, domain={}, window={}, symbol='{}')",
            self.kind.class_name(),
            inner(&self.coef),
            inner(&self.domain),
            inner(&self.window),
            self.symbol
        )
    }

    /// `str(p)` in the given style.
    #[must_use]
    pub fn to_string_styled(&self, style: PrintStyle) -> String {
        const SUPERSCRIPT: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
        const SUBSCRIPT: [char; 10] = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
        let digits = |text: &str, table: &[char; 10]| -> String {
            text.chars()
                .map(|c| c.to_digit(10).map_or(c, |d| table[d as usize]))
                .collect()
        };
        let term = |power: &str, arg: &str| -> String {
            match (self.kind.basis_name(), style) {
                (None, PrintStyle::Unicode) if power == "1" => format!("·{arg}"),
                (None, PrintStyle::Ascii) if power == "1" => format!(" {arg}"),
                (None, PrintStyle::Unicode) => format!("·{arg}{}", digits(power, &SUPERSCRIPT)),
                (None, PrintStyle::Ascii) => format!(" {arg}**{power}"),
                (Some(b), PrintStyle::Unicode) => {
                    format!("·{b}{}({arg})", digits(power, &SUBSCRIPT))
                }
                (Some(b), PrintStyle::Ascii) => format!(" {b}_{power}({arg})"),
            }
        };
        let linewidth = crate::printing::get_printoptions().linewidth.max(1);
        let (off, scale) = self.mapparms();
        let f = |x: f64| format_float(x, false);
        let (mut scaled_symbol, needs_parens) = if off == 0.0 && scale == 1.0 {
            (self.symbol.clone(), false)
        } else if scale == 1.0 {
            (format!("{} + {}", f(off), self.symbol), true)
        } else if off == 0.0 {
            (format!("{}{}", f(scale), self.symbol), true)
        } else {
            (format!("{} + {}{}", f(off), f(scale), self.symbol), true)
        };
        if needs_parens {
            scaled_symbol = format!("({scaled_symbol})");
        }
        let mut out = format_float(self.coef[0], false);
        let rest = &self.coef[1..];
        for (i, &coef) in rest.iter().enumerate() {
            out.push(' ');
            let sign_and_value = if coef >= 0.0 {
                format!("+ {}", format_float(coef, true))
            } else {
                format!("- {}", format_float(-coef, true))
            };
            let mut next_term = format!(
                "{sign_and_value}{}",
                term(&(i + 1).to_string(), &scaled_symbol)
            );
            let mut line_len =
                out.rsplit('\n').next().unwrap_or("").chars().count() + next_term.chars().count();
            if i < rest.len() - 1 {
                line_len += 2;
            }
            if line_len >= linewidth {
                next_term = next_term.replacen(' ', "\n", 1);
            }
            out.push_str(&next_term);
        }
        out
    }

    /// `degree()`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.coef.len() - 1
    }

    /// `mapparms()`.
    #[must_use]
    pub fn mapparms(&self) -> (f64, f64) {
        mapparms(self.domain, self.window)
    }

    /// `p(x)` at a point.
    #[must_use]
    pub fn eval(&self, x: f64) -> f64 {
        self.kind
            .val(mapdomain(x, self.domain, self.window), &self.coef)
    }

    /// `p(x)` at the points of an array.
    #[must_use]
    pub fn call(&self, x: &NdArray<f64>) -> NdArray<f64> {
        let mapped: Vec<f64> = x
            .c_data()
            .iter()
            .map(|&v| mapdomain(v, self.domain, self.window))
            .collect();
        NdArray::from_vec(self.kind.vals(&mapped, &self.coef), x.shape())
            .unwrap_or_else(|_| unreachable!("one value per point"))
    }

    /// `p + q`.
    ///
    /// # Errors
    /// `TypeError` if the kinds, domains or windows differ.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.check(other)?;
        Ok(self.like(super::add(&self.coef, &other.coef)?))
    }

    /// `p - q`.
    ///
    /// # Errors
    /// `TypeError` if the kinds, domains or windows differ.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.check(other)?;
        Ok(self.like(super::sub(&self.coef, &other.coef)?))
    }

    /// `p * q`.
    ///
    /// # Errors
    /// `TypeError` if the kinds, domains or windows differ.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.check(other)?;
        Ok(self.like(self.kind.mul(&self.coef, &other.coef)?))
    }

    /// `divmod(p, q)`.
    ///
    /// # Errors
    /// `ZeroDivisionError` for a zero divisor, `TypeError` if the kinds, domains or windows differ.
    pub fn divmod(&self, other: &Self) -> Result<(Self, Self)> {
        self.check(other)?;
        let (q, r) = self.kind.div(&self.coef, &other.coef)?;
        Ok((self.like(q), self.like(r)))
    }

    /// `p ** n`.
    ///
    /// # Errors
    /// `ValueError` if `n` is above 100.
    pub fn pow(&self, n: usize) -> Result<Self> {
        Ok(self.like(self.kind.pow(&self.coef, n, Some(100))?))
    }

    /// `p.deriv(m)`.
    #[must_use]
    pub fn deriv(&self, m: usize) -> Self {
        let (_, scl) = self.mapparms();
        self.like(self.kind.der(&self.coef, m, scl))
    }

    /// `p.integ(m, k, lbnd)`.
    ///
    /// # Errors
    /// `ValueError` for more constants than integrations.
    pub fn integ(&self, m: usize, k: &[f64], lbnd: Option<f64>) -> Result<Self> {
        let (off, scl) = self.mapparms();
        let lbnd = lbnd.map_or(0.0, |l| off + scl * l);
        Ok(self.like(self.kind.integ(&self.coef, m, k, lbnd, 1.0 / scl)?))
    }

    /// `p.roots()`.
    ///
    /// # Errors
    /// `LinAlgError` if the eigenvalues do not converge.
    pub fn roots(&self) -> Result<RealOrComplex> {
        let r = self.kind.roots(&self.coef)?;
        let map = |x: f64| mapdomain(x, self.window, self.domain);
        Ok(match r {
            RealOrComplex::Real(a) => RealOrComplex::Real(a.map(|&v| map(v))),
            RealOrComplex::Complex(a) => {
                let (off, scl) = mapparms(self.window, self.domain);
                RealOrComplex::Complex(a.map(|z| num_core::Complex {
                    re: off + scl * z.re,
                    im: scl * z.im,
                }))
            }
        })
    }

    /// `p.trim(tol)`.
    ///
    /// # Errors
    /// `ValueError` for a negative `tol`.
    pub fn trim(&self, tol: f64) -> Result<Self> {
        Ok(self.like(trimcoef(&self.coef, tol)?))
    }

    /// `p.truncate(size)`.
    ///
    /// # Errors
    /// `ValueError` if `size` is zero.
    pub fn truncate(&self, size: usize) -> Result<Self> {
        if size < 1 {
            return Err(NumError::value("size must be a positive integer"));
        }
        Ok(self.like(self.coef[..size.min(self.coef.len())].to_vec()))
    }

    /// `p.cutdeg(deg)`.
    ///
    /// # Errors
    /// Never, kept for symmetry with `truncate`.
    pub fn cutdeg(&self, deg: usize) -> Result<Self> {
        self.truncate(deg + 1)
    }

    /// `p.linspace(n, domain)`: `n` points of the domain and the values there.
    ///
    /// # Errors
    /// `ValueError` as `linspace`.
    pub fn linspace(
        &self,
        n: usize,
        domain: Option<[f64; 2]>,
    ) -> Result<(NdArray<f64>, NdArray<f64>)> {
        let d = domain.unwrap_or(self.domain);
        let x = crate::linspace(d[0], d[1], n, true);
        let y = self.call(&x);
        Ok((x, y))
    }

    /// `Class.identity(domain, window)`.
    ///
    /// # Errors
    /// Never.
    pub fn identity(
        kind: Kind,
        domain: Option<[f64; 2]>,
        window: Option<[f64; 2]>,
    ) -> Result<Self> {
        let domain = domain.unwrap_or_else(|| kind.domain());
        let window = window.unwrap_or_else(|| window_of(kind));
        let (off, scl) = mapparms(window, domain);
        Self::with(kind, &kind.line(off, scl), domain, window)
    }

    /// `Class.basis(deg, domain, window)`.
    ///
    /// # Errors
    /// Never.
    pub fn basis(
        kind: Kind,
        deg: usize,
        domain: Option<[f64; 2]>,
        window: Option<[f64; 2]>,
    ) -> Result<Self> {
        let mut coef = vec![0.0; deg];
        coef.push(1.0);
        Self::with(
            kind,
            &coef,
            domain.unwrap_or_else(|| kind.domain()),
            window.unwrap_or_else(|| window_of(kind)),
        )
    }

    /// `p.convert(domain, kind, window)`: the same function in another basis, domain and window.
    ///
    /// # Errors
    /// Never.
    pub fn convert(
        &self,
        kind: Kind,
        domain: Option<[f64; 2]>,
        window: Option<[f64; 2]>,
    ) -> Result<Self> {
        // p(identity): evaluate this series at the identity series of the target (Horner-like through its own basis).
        let target = Self::identity(kind, domain, window)?;
        let x = &target;
        let c = &self.coef;
        let (off, scl) = self.mapparms();
        // arg = mapdomain(x, self.domain, self.window) = off + scl * x
        let arg = {
            let scaled: Vec<f64> = x.coef.iter().map(|v| v * scl).collect();
            let mut s = Self {
                kind,
                coef: scaled,
                domain: x.domain,
                window: x.window,
                symbol: "x".to_string(),
            };
            s.coef = trimseq(super::add(&s.coef, &[off])?);
            s
        };
        // val(arg, c) with series arithmetic in the target basis
        let mut out = Self {
            kind,
            coef: vec![0.0],
            domain: arg.domain,
            window: arg.window,
            symbol: "x".to_string(),
        };
        let own = self.kind;
        let ops = Ops { kind, arg: &arg };
        out.coef = ops.val(own, c)?;
        Ok(out)
    }

    /// `Class.cast(series)`.
    ///
    /// # Errors
    /// Never.
    pub fn cast(
        kind: Kind,
        other: &Self,
        domain: Option<[f64; 2]>,
        window: Option<[f64; 2]>,
    ) -> Result<Self> {
        other.convert(kind, domain, window)
    }

    /// `Class.fromroots(roots, domain, window)`; `domain` None is the interval of the roots.
    ///
    /// # Errors
    /// Never.
    pub fn fromroots(
        kind: Kind,
        roots: &[f64],
        domain: Option<[f64; 2]>,
        window: Option<[f64; 2]>,
    ) -> Result<Self> {
        let domain = domain.unwrap_or_else(|| getdomain(roots));
        let window = window.unwrap_or_else(|| window_of(kind));
        let (off, scl) = mapparms(domain, window);
        let rnew: Vec<f64> = roots.iter().map(|r| off + scl * r).collect();
        let deg = i32::try_from(roots.len()).unwrap_or(i32::MAX);
        let coef: Vec<f64> = kind
            .fromroots(&rnew)?
            .iter()
            .map(|v| v / scl.powi(deg))
            .collect();
        Self::with(kind, &coef, domain, window)
    }

    /// `Class.fit(x, y, deg, domain, rcond, full, w, window)`; `domain` None is the interval of `x`.
    ///
    /// # Errors
    /// `TypeError` for mismatched lengths, `LinAlgError` if the least squares fails.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        kind: Kind,
        x: &[f64],
        y: &[f64],
        deg: usize,
        domain: Option<[f64; 2]>,
        rcond: Option<f64>,
        w: Option<&[f64]>,
        window: Option<[f64; 2]>,
    ) -> Result<(Self, FitStatus)> {
        let mut domain = domain.unwrap_or_else(|| getdomain(x));
        if domain[0] == domain[1] {
            domain[0] -= 1.0;
            domain[1] += 1.0;
        }
        let window = window.unwrap_or_else(|| window_of(kind));
        let xnew: Vec<f64> = x.iter().map(|&v| mapdomain(v, domain, window)).collect();
        let (coef, status) = kind.fit(&xnew, y, &(0..=deg).collect::<Vec<_>>(), rcond, w)?;
        Ok((Self::with(kind, &coef, domain, window)?, status))
    }
}

/// Evaluation of a series of one basis with the arithmetic of another (the core of `convert`).
struct Ops<'a> {
    kind: Kind,
    arg: &'a Series,
}

impl Ops<'_> {
    /// `val(arg, c)` for the basis `own`, with `arg` a series of `self.kind`: the same recurrences as `Kind::val`, done on
    /// series.
    fn val(&self, own: Kind, c: &[f64]) -> Result<Vec<f64>> {
        let k = self.kind;
        let x = &self.arg.coef;
        let times = |a: &[f64], b: &[f64]| k.mul(a, b);
        let scale = |a: &[f64], f: f64| a.iter().map(|v| v * f).collect::<Vec<_>>();
        let divide = |a: &[f64], f: f64| a.iter().map(|v| v / f).collect::<Vec<_>>();
        let n = c.len();
        if own == Kind::Polynomial {
            let mut c0 = vec![c[n - 1]];
            for i in 2..=n {
                c0 = super::add(&[c[n - i]], &times(&c0, x)?)?;
            }
            return Ok(c0);
        }
        let (mut c0, mut c1);
        if n == 1 {
            c0 = vec![c[0]];
            c1 = vec![0.0];
        } else if n == 2 {
            c0 = vec![c[0]];
            c1 = vec![c[1]];
        } else {
            let mut nd = n;
            c0 = vec![c[n - 2]];
            c1 = vec![c[n - 1]];
            for i in 3..=n {
                let tmp = c0;
                nd -= 1;
                let (m, d) = ((nd - 1) as f64, nd as f64);
                match own {
                    Kind::Chebyshev => {
                        c0 = super::sub(&[c[n - i]], &c1)?;
                        c1 = super::add(&tmp, &times(&c1, &scale(x, 2.0))?)?;
                    }
                    Kind::Legendre => {
                        c0 = super::sub(&[c[n - i]], &scale(&c1, m / d))?;
                        c1 = super::add(&tmp, &scale(&times(&c1, x)?, (2 * nd - 1) as f64 / d))?;
                    }
                    Kind::Laguerre => {
                        let t = super::sub(&scale(&[(2 * nd - 1) as f64], 1.0), x)?;
                        c0 = super::sub(&[c[n - i]], &divide(&scale(&c1, m), d))?;
                        c1 = super::add(&tmp, &divide(&times(&c1, &t)?, d))?;
                    }
                    Kind::Hermite => {
                        c0 = super::sub(&[c[n - i]], &scale(&c1, 2.0 * m))?;
                        c1 = super::add(&tmp, &times(&c1, &scale(x, 2.0))?)?;
                    }
                    _ => {
                        c0 = super::sub(&[c[n - i]], &scale(&c1, m))?;
                        c1 = super::add(&tmp, &times(&c1, x)?)?;
                    }
                }
            }
        }
        match own {
            Kind::Laguerre => {
                let one_minus = super::sub(&[1.0], x)?;
                super::add(&c0, &times(&c1, &one_minus)?)
            }
            Kind::Hermite => super::add(&c0, &times(&c1, &scale(x, 2.0))?),
            _ => super::add(&c0, &times(&c1, x)?),
        }
    }
}

impl fmt::Display for Series {
    /// `str(p)` in the default style (see [`set_default_printstyle`]).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_styled(default_printstyle()))
    }
}
