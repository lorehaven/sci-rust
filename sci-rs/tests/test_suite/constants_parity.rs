//! `sci_rs::constants` against `scipy.constants`.

use sci_rs::constants as sc;

use super::golden::{Case, arr, check, float, string, strings};
use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn keys() -> Vec<String> {
    super::golden::golden()
        .keys()
        .filter_map(|k| k.strip_prefix("constants.table:"))
        .map(ToString::to_string)
        .collect()
}

fn vec1(v: &[f64]) -> NdArray<f64> {
    NdArray::from_values(v.to_vec())
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    macro_rules! floats {
        ($($name:ident),*) => {$(
            cases.push(case(concat!("constants.", stringify!($name)).replace("r#", ""), || sc::$name.py_repr()));
        )*};
    }
    macro_rules! ints {
        ($($name:ident),*) => {$(
            cases.push(case(concat!("constants.", stringify!($name)), || sc::$name.to_string()));
        )*};
    }
    floats!(
        Avogadro,
        Boltzmann,
        Btu,
        Btu_IT,
        Btu_th,
        G,
        Julian_year,
        N_A,
        Planck,
        R,
        Rydberg,
        Stefan_Boltzmann,
        Wien,
        acre,
        alpha,
        angstrom,
        arcmin,
        arcminute,
        arcsec,
        arcsecond,
        astronomical_unit,
        atm,
        atmosphere,
        atomic_mass,
        atto,
        au,
        bar,
        barrel,
        bbl,
        blob,
        c,
        calorie,
        calorie_IT,
        calorie_th,
        carat,
        centi,
        day,
        deci,
        degree,
        degree_Fahrenheit,
        deka,
        r#dyn,
        dyne,
        e,
        eV,
        electron_mass,
        electron_volt,
        elementary_charge,
        epsilon_0,
        erg,
        exa,
        femto,
        fermi,
        fine_structure,
        fluid_ounce,
        fluid_ounce_US,
        fluid_ounce_imp,
        foot,
        g,
        gallon,
        gallon_US,
        gallon_imp,
        gas_constant,
        giga,
        golden,
        golden_ratio,
        grain,
        gram,
        gravitational_constant,
        h,
        hbar,
        hectare,
        hecto,
        horsepower,
        hour,
        hp,
        inch,
        k,
        kgf,
        kilo,
        kilogram_force,
        kmh,
        knot,
        lb,
        lbf,
        light_year,
        liter,
        litre,
        long_ton,
        m_e,
        m_n,
        m_p,
        m_u,
        mach,
        mega,
        metric_ton,
        micro,
        micron,
        mil,
        mile,
        milli,
        minute,
        mmHg,
        mph,
        mu_0,
        nano,
        nautical_mile,
        neutron_mass,
        ounce,
        oz,
        parsec,
        peta,
        pi,
        pico,
        point,
        pound,
        pound_force,
        proton_mass,
        psi,
        pt,
        quecto,
        quetta,
        ronna,
        ronto,
        short_ton,
        sigma,
        slinch,
        slug,
        speed_of_light,
        speed_of_sound,
        stone,
        survey_foot,
        survey_mile,
        tera,
        ton_TNT,
        torr,
        troy_ounce,
        troy_pound,
        u,
        week,
        yard,
        year,
        yocto,
        yotta,
        zepto,
        zero_Celsius,
        zetta
    );
    ints!(exbi, gibi, kibi, mebi, pebi, tebi, yobi, zebi);
    for key in keys() {
        let k = key.clone();
        cases.push(case(format!("constants.value:{key}"), move || {
            float(sc::value(&k))
        }));
        let k = key.clone();
        cases.push(case(format!("constants.unit:{key}"), move || {
            string(sc::unit(&k))
        }));
        let k = key.clone();
        cases.push(case(format!("constants.precision:{key}"), move || {
            float(sc::precision(&k))
        }));
        let k = key.clone();
        cases.push(case(format!("constants.table:{key}"), move || {
            sc::physical_constants(&k).map_or_else(
                |e| e.kind().name().to_string(),
                |(v, u, s)| format!("({}, {}, {})", v.py_repr(), u.py_repr(), s.py_repr()),
            )
        }));
    }
    for sub in [
        None,
        Some(""),
        Some("boltzmann"),
        Some("RADIUS"),
        Some("mass"),
        Some("constant in"),
        Some("xyzzy"),
        Some("electron"),
        Some("Hz"),
    ] {
        let label = sub.map_or_else(|| "None".to_string(), ToString::to_string);
        cases.push(case(format!("constants.find:{label}"), move || {
            strings(&sc::find(sub))
        }));
    }
    cases.push(case("constants.value_missing", || {
        float(sc::value("no such constant"))
    }));
    cases.push(case("constants.unit_missing", || {
        string(sc::unit("no such constant"))
    }));
    cases.push(case("constants.precision_missing", || {
        float(sc::precision("no such constant"))
    }));
    let t = [-40.0, 0.0, 36.6, 100.0, 273.15];
    for a in [
        "C",
        "celsius",
        "K",
        "Kelvin",
        "F",
        "fahrenheit",
        "R",
        "Rankine",
    ] {
        for b in ["C", "K", "F", "r", "Fahrenheit"] {
            cases.push(case(
                format!("constants.convert_temperature:{a}->{b}"),
                move || arr(sc::convert_temperature(&vec1(&t), a, b)),
            ));
        }
    }
    cases.push(case("constants.convert_temperature_bad_old", move || {
        arr(sc::convert_temperature(&vec1(&t), "X", "K"))
    }));
    cases.push(case("constants.convert_temperature_bad_new", move || {
        arr(sc::convert_temperature(&vec1(&t), "K", "X"))
    }));
    cases.push(case("constants.convert_temperature_scalar", || {
        let scalar = NdArray::from_vec(vec![25.0], &[]).unwrap();
        arr(sc::convert_temperature(&scalar, "C", "F"))
    }));
    cases.push(case("constants.lambda2nu", || {
        super::golden::rep(&sc::lambda2nu(&vec1(&[
            1.0,
            2.0,
            500e-9,
            sc::speed_of_light,
            0.0,
        ])))
    }));
    cases.push(case("constants.nu2lambda", || {
        super::golden::rep(&sc::nu2lambda(&vec1(&[
            1.0,
            2.0,
            6e14,
            sc::speed_of_light,
            0.0,
        ])))
    }));
    cases.push(case("constants.lambda2nu_2d", || {
        let m = NdArray::from_vec(vec![1.0, 2.0, 4.0, 8.0], &[2, 2]).unwrap();
        super::golden::rep(&sc::lambda2nu(&m))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check("constants.", &all_cases());
}
