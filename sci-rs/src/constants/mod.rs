//! `scipy.constants`: physical constants (CODATA 2022 and the editions before it, as SciPy carries them), unit conversion
//! factors in SI units, the SI and binary prefixes, and the four conversion functions.
//!
//! The names are SciPy's, so `scipy.constants.c` is [`c`], `scipy.constants.Boltzmann` is [`Boltzmann`]. The derived constants are
//! written with the arithmetic of SciPy's `_constants.py` in the same order, so that they are the same doubles.
//!
//! ```
//! use sci_rs::constants;
//!
//! assert_eq!(constants::c, 299_792_458.0);
//! assert_eq!(constants::value("elementary charge").unwrap(), 1.602176634e-19);
//! assert_eq!(constants::unit("proton mass").unwrap(), "kg");
//! ```

#![allow(non_upper_case_globals)]

mod codata;

use std::collections::HashMap;
use std::sync::OnceLock;

use num_rs::error::{ErrorKind, NumError, Result};
use num_rs::ndarray::NdArray;

/// The name, the value, the unit and the uncertainty of an entry of `physical_constants`.
pub type PhysicalConstant = (&'static str, f64, &'static str, f64);

fn index() -> &'static HashMap<&'static str, usize> {
    static INDEX: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    INDEX.get_or_init(|| {
        codata::TABLE
            .iter()
            .enumerate()
            .map(|(i, row)| (row.0, i))
            .collect()
    })
}

fn row(key: &str) -> Result<&'static codata::Row> {
    index()
        .get(key)
        .map(|&i| &codata::TABLE[i])
        .ok_or_else(|| NumError::new(ErrorKind::Key, format!("'{key}'")))
}

/// `scipy.constants.physical_constants[key]`: the value, the unit and the uncertainty.
///
/// # Errors
/// `KeyError` if `key` is not one of the names.
pub fn physical_constants(key: &str) -> Result<(f64, &'static str, f64)> {
    row(key).map(|r| (r.1, r.2, r.3))
}

/// Every entry of `scipy.constants.physical_constants`, in the order of SciPy's dictionary.
pub fn physical_constants_all() -> impl Iterator<Item = PhysicalConstant> {
    codata::TABLE.iter().map(|r| (r.0, r.1, r.2, r.3))
}

/// The edition of CODATA the current constants come from, `"CODATA 2022"`.
#[must_use]
pub const fn current_codata() -> &'static str {
    codata::CURRENT
}

/// Whether SciPy warns (`ConstantWarning`) about `key`: it is in an older edition and not in the current one, and is not an
/// alias.
///
/// # Errors
/// `KeyError` if `key` is not one of the names.
pub fn is_obsolete(key: &str) -> Result<bool> {
    row(key).map(|r| r.4 & 2 != 0)
}

/// `scipy.constants.value(key)`: the value of the constant (no warning is given for an obsolete one: see [`is_obsolete`]).
///
/// # Errors
/// `KeyError` if `key` is not one of the names.
pub fn value(key: &str) -> Result<f64> {
    row(key).map(|r| r.1)
}

/// `scipy.constants.unit(key)`: the unit of the constant.
///
/// # Errors
/// `KeyError` if `key` is not one of the names.
pub fn unit(key: &str) -> Result<&'static str> {
    row(key).map(|r| r.2)
}

/// `scipy.constants.precision(key)`: the relative uncertainty of the constant.
///
/// # Errors
/// `KeyError` if `key` is not one of the names.
pub fn precision(key: &str) -> Result<f64> {
    row(key).map(|r| r.3 / r.1)
}

/// `scipy.constants.find(sub)`: the names of the current constants that contain `sub` (case does not matter), sorted; all of
/// them for `None`.
#[must_use]
pub fn find(sub: Option<&str>) -> Vec<&'static str> {
    let sub = sub.map(str::to_lowercase);
    let mut keys: Vec<&'static str> = codata::TABLE
        .iter()
        .filter(|r| r.4 & 1 != 0)
        .map(|r| r.0)
        .filter(|key| {
            sub.as_ref()
                .is_none_or(|s| key.to_lowercase().contains(s.as_str()))
        })
        .collect();
    keys.sort_unstable();
    keys
}

// ---------------------------------------------------------------------------------------------------------------------
// the constants

/// `scipy.constants.pi`.
pub const pi: f64 = std::f64::consts::PI;
/// `scipy.constants.golden`: `(1 + sqrt(5)) / 2`.
pub const golden: f64 = std::f64::consts::GOLDEN_RATIO;
/// `scipy.constants.golden_ratio`.
pub const golden_ratio: f64 = golden;

macro_rules! constants {
    ($($(#[$doc:meta])* $name:ident: $t:ty = $value:expr;)*) => {$(
        $(#[$doc])*
        pub const $name: $t = $value;
    )*};
}

constants! {
    /// `scipy.constants.quetta`.
    quetta: f64 = 1e30;
    /// `scipy.constants.ronna`.
    ronna: f64 = 1e27;
    /// `scipy.constants.yotta`.
    yotta: f64 = 1e24;
    /// `scipy.constants.zetta`.
    zetta: f64 = 1e21;
    /// `scipy.constants.exa`.
    exa: f64 = 1e18;
    /// `scipy.constants.peta`.
    peta: f64 = 1e15;
    /// `scipy.constants.tera`.
    tera: f64 = 1e12;
    /// `scipy.constants.giga`.
    giga: f64 = 1e9;
    /// `scipy.constants.mega`.
    mega: f64 = 1e6;
    /// `scipy.constants.kilo`.
    kilo: f64 = 1e3;
    /// `scipy.constants.hecto`.
    hecto: f64 = 1e2;
    /// `scipy.constants.deka`.
    deka: f64 = 1e1;
    /// `scipy.constants.deci`.
    deci: f64 = 1e-1;
    /// `scipy.constants.centi`.
    centi: f64 = 1e-2;
    /// `scipy.constants.milli`.
    milli: f64 = 1e-3;
    /// `scipy.constants.micro`.
    micro: f64 = 1e-6;
    /// `scipy.constants.nano`.
    nano: f64 = 1e-9;
    /// `scipy.constants.pico`.
    pico: f64 = 1e-12;
    /// `scipy.constants.femto`.
    femto: f64 = 1e-15;
    /// `scipy.constants.atto`.
    atto: f64 = 1e-18;
    /// `scipy.constants.zepto`.
    zepto: f64 = 1e-21;
    /// `scipy.constants.yocto`.
    yocto: f64 = 1e-24;
    /// `scipy.constants.ronto`.
    ronto: f64 = 1e-27;
    /// `scipy.constants.quecto`.
    quecto: f64 = 1e-30;
}

// Python's integers do not overflow: `yobi` is 2^80, which only a float or a 128-bit integer holds
constants! {
    /// `scipy.constants.kibi`: 2^10.
    kibi: u64 = 1 << 10;
    /// `scipy.constants.mebi`: 2^20.
    mebi: u64 = 1 << 20;
    /// `scipy.constants.gibi`: 2^30.
    gibi: u64 = 1 << 30;
    /// `scipy.constants.tebi`: 2^40.
    tebi: u64 = 1 << 40;
    /// `scipy.constants.pebi`: 2^50.
    pebi: u64 = 1 << 50;
    /// `scipy.constants.exbi`: 2^60.
    exbi: u64 = 1 << 60;
    /// `scipy.constants.zebi`: 2^70.
    zebi: u128 = 1 << 70;
    /// `scipy.constants.yobi`: 2^80.
    yobi: u128 = 1 << 80;
}

constants! {
    /// `scipy.constants.c`: the speed of light in vacuum.
    c: f64 = codata::C;
    /// `scipy.constants.speed_of_light`.
    speed_of_light: f64 = codata::C;
    /// `scipy.constants.mu_0`: the vacuum magnetic permeability.
    mu_0: f64 = codata::MU_0;
    /// `scipy.constants.epsilon_0`: the vacuum electric permittivity.
    epsilon_0: f64 = codata::EPSILON_0;
    /// `scipy.constants.h`: the Planck constant.
    h: f64 = codata::H;
    /// `scipy.constants.Planck`.
    Planck: f64 = codata::H;
    /// `scipy.constants.hbar`: the reduced Planck constant.
    hbar: f64 = codata::HBAR;
    /// `scipy.constants.G`: the Newtonian constant of gravitation.
    G: f64 = codata::BIG_G;
    /// `scipy.constants.gravitational_constant`.
    gravitational_constant: f64 = codata::BIG_G;
    /// `scipy.constants.g`: the standard acceleration of gravity.
    g: f64 = codata::SMALL_G;
    /// `scipy.constants.e`: the elementary charge.
    e: f64 = codata::E;
    /// `scipy.constants.elementary_charge`.
    elementary_charge: f64 = codata::E;
    /// `scipy.constants.R`: the molar gas constant.
    R: f64 = codata::BIG_R;
    /// `scipy.constants.gas_constant`.
    gas_constant: f64 = codata::BIG_R;
    /// `scipy.constants.alpha`: the fine-structure constant.
    alpha: f64 = codata::ALPHA;
    /// `scipy.constants.fine_structure`.
    fine_structure: f64 = codata::ALPHA;
    /// `scipy.constants.N_A`: the Avogadro constant.
    N_A: f64 = codata::N_A;
    /// `scipy.constants.Avogadro`.
    Avogadro: f64 = codata::N_A;
    /// `scipy.constants.k`: the Boltzmann constant.
    k: f64 = codata::K;
    /// `scipy.constants.Boltzmann`.
    Boltzmann: f64 = codata::K;
    /// `scipy.constants.sigma`: the Stefan-Boltzmann constant.
    sigma: f64 = codata::SIGMA;
    /// `scipy.constants.Stefan_Boltzmann`.
    Stefan_Boltzmann: f64 = codata::SIGMA;
    /// `scipy.constants.Wien`: the Wien wavelength displacement law constant.
    Wien: f64 = codata::WIEN;
    /// `scipy.constants.Rydberg`: the Rydberg constant.
    Rydberg: f64 = codata::RYDBERG;

    /// `scipy.constants.gram`.
    gram: f64 = 1e-3;
    /// `scipy.constants.metric_ton`.
    metric_ton: f64 = 1e3;
    /// `scipy.constants.grain`.
    grain: f64 = 64.79891e-6;
    /// `scipy.constants.lb`: the avoirdupois pound.
    lb: f64 = 7000.0 * grain;
    /// `scipy.constants.pound`.
    pound: f64 = lb;
    /// `scipy.constants.blob`: lbf s^2 / in.
    blob: f64 = pound * g / 0.0254;
    /// `scipy.constants.slinch`.
    slinch: f64 = blob;
    /// `scipy.constants.slug`: lbf s^2 / ft.
    slug: f64 = blob / 12.0;
    /// `scipy.constants.oz`.
    oz: f64 = pound / 16.0;
    /// `scipy.constants.ounce`.
    ounce: f64 = oz;
    /// `scipy.constants.stone`.
    stone: f64 = 14.0 * pound;
    /// `scipy.constants.long_ton`.
    long_ton: f64 = 2240.0 * pound;
    /// `scipy.constants.short_ton`.
    short_ton: f64 = 2000.0 * pound;
    /// `scipy.constants.troy_ounce`.
    troy_ounce: f64 = 480.0 * grain;
    /// `scipy.constants.troy_pound`.
    troy_pound: f64 = 12.0 * troy_ounce;
    /// `scipy.constants.carat`.
    carat: f64 = 200e-6;

    /// `scipy.constants.m_e`: the electron mass.
    m_e: f64 = codata::M_E;
    /// `scipy.constants.electron_mass`.
    electron_mass: f64 = codata::M_E;
    /// `scipy.constants.m_p`: the proton mass.
    m_p: f64 = codata::M_P;
    /// `scipy.constants.proton_mass`.
    proton_mass: f64 = codata::M_P;
    /// `scipy.constants.m_n`: the neutron mass.
    m_n: f64 = codata::M_N;
    /// `scipy.constants.neutron_mass`.
    neutron_mass: f64 = codata::M_N;
    /// `scipy.constants.m_u`: the atomic mass constant.
    m_u: f64 = codata::M_U;
    /// `scipy.constants.u`.
    u: f64 = codata::M_U;
    /// `scipy.constants.atomic_mass`.
    atomic_mass: f64 = codata::M_U;

    /// `scipy.constants.degree`: radians.
    degree: f64 = pi / 180.0;
    /// `scipy.constants.arcmin`.
    arcmin: f64 = degree / 60.0;
    /// `scipy.constants.arcminute`.
    arcminute: f64 = arcmin;
    /// `scipy.constants.arcsec`.
    arcsec: f64 = arcmin / 60.0;
    /// `scipy.constants.arcsecond`.
    arcsecond: f64 = arcsec;

    /// `scipy.constants.minute`: seconds.
    minute: f64 = 60.0;
    /// `scipy.constants.hour`.
    hour: f64 = 60.0 * minute;
    /// `scipy.constants.day`.
    day: f64 = 24.0 * hour;
    /// `scipy.constants.week`.
    week: f64 = 7.0 * day;
    /// `scipy.constants.year`: 365 days.
    year: f64 = 365.0 * day;
    /// `scipy.constants.Julian_year`: 365.25 days.
    Julian_year: f64 = 365.25 * day;

    /// `scipy.constants.inch`: metres.
    inch: f64 = 0.0254;
    /// `scipy.constants.foot`.
    foot: f64 = 12.0 * inch;
    /// `scipy.constants.yard`.
    yard: f64 = 3.0 * foot;
    /// `scipy.constants.mile`.
    mile: f64 = 1760.0 * yard;
    /// `scipy.constants.mil`.
    mil: f64 = inch / 1000.0;
    /// `scipy.constants.pt`: the typographic point.
    pt: f64 = inch / 72.0;
    /// `scipy.constants.point`.
    point: f64 = pt;
    /// `scipy.constants.survey_foot`.
    survey_foot: f64 = 1200.0 / 3937.0;
    /// `scipy.constants.survey_mile`.
    survey_mile: f64 = 5280.0 * survey_foot;
    /// `scipy.constants.nautical_mile`.
    nautical_mile: f64 = 1852.0;
    /// `scipy.constants.fermi`.
    fermi: f64 = 1e-15;
    /// `scipy.constants.angstrom`.
    angstrom: f64 = 1e-10;
    /// `scipy.constants.micron`.
    micron: f64 = 1e-6;
    /// `scipy.constants.au`: the astronomical unit.
    au: f64 = 149_597_870_700.0;
    /// `scipy.constants.astronomical_unit`.
    astronomical_unit: f64 = au;
    /// `scipy.constants.light_year`.
    light_year: f64 = Julian_year * c;
    /// `scipy.constants.parsec`.
    parsec: f64 = au / arcsec;

    /// `scipy.constants.atm`: the standard atmosphere, pascals.
    atm: f64 = codata::ATM;
    /// `scipy.constants.atmosphere`.
    atmosphere: f64 = codata::ATM;
    /// `scipy.constants.bar`.
    bar: f64 = 1e5;
    /// `scipy.constants.torr`.
    torr: f64 = atm / 760.0;
    /// `scipy.constants.mmHg`.
    mmHg: f64 = torr;
    /// `scipy.constants.psi`.
    psi: f64 = pound * g / (inch * inch);

    /// `scipy.constants.hectare`: square metres.
    hectare: f64 = 1e4;
    /// `scipy.constants.acre`.
    acre: f64 = 43560.0 * (foot * foot);

    /// `scipy.constants.litre`: cubic metres.
    litre: f64 = 1e-3;
    /// `scipy.constants.liter`.
    liter: f64 = litre;
    /// `scipy.constants.gallon`: the US gallon.
    gallon: f64 = 231.0 * (inch * inch * inch);
    /// `scipy.constants.gallon_US`.
    gallon_US: f64 = gallon;
    /// `scipy.constants.fluid_ounce`.
    fluid_ounce: f64 = gallon_US / 128.0;
    /// `scipy.constants.fluid_ounce_US`.
    fluid_ounce_US: f64 = fluid_ounce;
    /// `scipy.constants.bbl`: the oil barrel.
    bbl: f64 = 42.0 * gallon_US;
    /// `scipy.constants.barrel`.
    barrel: f64 = bbl;
    /// `scipy.constants.gallon_imp`: the imperial gallon.
    gallon_imp: f64 = 4.54609e-3;
    /// `scipy.constants.fluid_ounce_imp`.
    fluid_ounce_imp: f64 = gallon_imp / 160.0;

    /// `scipy.constants.kmh`: metres per second.
    kmh: f64 = 1e3 / hour;
    /// `scipy.constants.mph`.
    mph: f64 = mile / hour;
    /// `scipy.constants.mach`.
    mach: f64 = 340.5;
    /// `scipy.constants.speed_of_sound`.
    speed_of_sound: f64 = 340.5;
    /// `scipy.constants.knot`.
    knot: f64 = nautical_mile / hour;

    /// `scipy.constants.zero_Celsius`: kelvin.
    zero_Celsius: f64 = 273.15;
    /// `scipy.constants.degree_Fahrenheit`: kelvin, for differences only.
    degree_Fahrenheit: f64 = 1.0 / 1.8;

    /// `scipy.constants.eV`: joules.
    eV: f64 = codata::E;
    /// `scipy.constants.electron_volt`.
    electron_volt: f64 = codata::E;
    /// `scipy.constants.calorie`.
    calorie: f64 = 4.184;
    /// `scipy.constants.calorie_th`.
    calorie_th: f64 = 4.184;
    /// `scipy.constants.calorie_IT`.
    calorie_IT: f64 = 4.1868;
    /// `scipy.constants.erg`.
    erg: f64 = 1e-7;
    /// `scipy.constants.Btu_th`.
    Btu_th: f64 = pound * degree_Fahrenheit * calorie_th / gram;
    /// `scipy.constants.Btu`.
    Btu: f64 = pound * degree_Fahrenheit * calorie_IT / gram;
    /// `scipy.constants.Btu_IT`.
    Btu_IT: f64 = Btu;
    /// `scipy.constants.ton_TNT`.
    ton_TNT: f64 = 1e9 * calorie_th;

    /// `scipy.constants.hp`: watts.
    hp: f64 = 550.0 * foot * pound * g;
    /// `scipy.constants.horsepower`.
    horsepower: f64 = hp;

    /// `scipy.constants.dyn`: newtons.
    r#dyn: f64 = 1e-5;
    /// `scipy.constants.dyne`.
    dyne: f64 = 1e-5;
    /// `scipy.constants.lbf`.
    lbf: f64 = pound * g;
    /// `scipy.constants.pound_force`.
    pound_force: f64 = lbf;
    /// `scipy.constants.kgf`.
    kgf: f64 = g;
    /// `scipy.constants.kilogram_force`.
    kilogram_force: f64 = g;
}

// ---------------------------------------------------------------------------------------------------------------------
// conversions

fn to_kelvin(v: f64, scale: &str) -> Result<f64> {
    match scale.to_lowercase().as_str() {
        "celsius" | "c" => Ok(v + zero_Celsius),
        "kelvin" | "k" => Ok(v),
        "fahrenheit" | "f" => Ok((v - 32.0) * 5.0 / 9.0 + zero_Celsius),
        "rankine" | "r" => Ok(v * 5.0 / 9.0),
        _ => Err(NumError::new(
            ErrorKind::NotImplemented,
            format!(
                "old_scale='{scale}' is unsupported: supported scales are Celsius, Kelvin, Fahrenheit, and Rankine"
            ),
        )),
    }
}

fn from_kelvin(t: f64, scale: &str) -> Result<f64> {
    match scale.to_lowercase().as_str() {
        "celsius" | "c" => Ok(t - zero_Celsius),
        "kelvin" | "k" => Ok(t),
        "fahrenheit" | "f" => Ok((t - zero_Celsius) * 9.0 / 5.0 + 32.0),
        "rankine" | "r" => Ok(t * 9.0 / 5.0),
        _ => Err(NumError::new(
            ErrorKind::NotImplemented,
            format!(
                "new_scale='{scale}' is unsupported: supported scales are 'Celsius', 'Kelvin', 'Fahrenheit', and 'Rankine'"
            ),
        )),
    }
}

/// `scipy.constants.convert_temperature(val, old_scale, new_scale)`: temperatures between the Celsius, Kelvin, Fahrenheit and
/// Rankine scales (`"Celsius"`/`"C"`, `"Kelvin"`/`"K"`, `"Fahrenheit"`/`"F"`, `"Rankine"`/`"R"`, in any case).
///
/// # Errors
/// `NotImplementedError` for a scale that is not one of them.
pub fn convert_temperature(
    val: &NdArray<f64>,
    old_scale: &str,
    new_scale: &str,
) -> Result<NdArray<f64>> {
    // both scales are checked before the values are touched, as SciPy checks them on the way
    to_kelvin(0.0, old_scale)?;
    from_kelvin(0.0, new_scale)?;
    Ok(val.map(|&v| {
        let kelvin = to_kelvin(v, old_scale).unwrap_or(f64::NAN);
        from_kelvin(kelvin, new_scale).unwrap_or(f64::NAN)
    }))
}

/// `scipy.constants.lambda2nu(lambda_)`: wavelength to optical frequency, `c / lambda`.
#[must_use]
pub fn lambda2nu(lambda: &NdArray<f64>) -> NdArray<f64> {
    lambda.map(|&l| c / l)
}

/// `scipy.constants.nu2lambda(nu)`: optical frequency to wavelength, `c / nu`.
#[must_use]
pub fn nu2lambda(nu: &NdArray<f64>) -> NdArray<f64> {
    nu.map(|&n| c / n)
}
