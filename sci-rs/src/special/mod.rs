//! `scipy.special`: special functions of a real argument.
//!
//! Every function takes and returns `f64` (the scalar form of SciPy's ufuncs); [`map`] and [`map2`] apply one to arrays. They are
//! computed in pure Rust from series, continued fractions and asymptotic expansions, to an accuracy of a few units in the last
//! place, which is what the tests against SciPy check (twelve significant digits).

mod bessel;
mod cdfinv;
mod cephes;
mod cephes_tables;
mod cgamma;
mod czeros;
mod dist;
mod ellip_harm;
mod elliptic;
mod erf;
mod expint;
mod extras;
mod faddeeva;
mod faddeeva_tables;
mod gamma;
mod hermite_asy;
mod hyp2f1;
mod hyper;
mod igam;
mod incomplete;
mod kelvin;
mod legendre;
mod mathieu;
mod misc;
mod more;
mod more2;
mod ortho;
mod pbd;
mod spheroidal;
mod zeros;

pub use bessel::*;
pub use cdfinv::*;
pub use cgamma::loggamma_complex;
pub use czeros::{erf_zeros, fresnel_zeros, fresnelc_zeros, fresnels_zeros, it2struve0};
pub use dist::*;
pub use ellip_harm::{ellip_harm, ellip_harm_2, ellip_normal};
pub use elliptic::*;
pub use erf::*;
pub use expint::*;
pub use extras::*;
pub use gamma::*;
pub use hyper::*;
pub use incomplete::*;
pub use kelvin::*;
pub use legendre::*;
pub use mathieu::{
    mathieu_a, mathieu_b, mathieu_cem, mathieu_even_coef, mathieu_modcem1, mathieu_modcem2,
    mathieu_modsem1, mathieu_modsem2, mathieu_odd_coef, mathieu_sem,
};
pub use misc::*;
pub use more::*;
pub use more2::{hyperu, itairy, log_wright_bessel, modfresnelm, modfresnelp};
pub use ortho::*;
pub use pbd::{pbdn_seq, pbdv, pbdv_seq, pbvv, pbvv_seq, pbwa};
pub use spheroidal::{
    obl_ang1, obl_ang1_cv, obl_cv, obl_cv_seq, obl_rad1, obl_rad1_cv, obl_rad2, obl_rad2_cv,
    pro_ang1, pro_ang1_cv, pro_cv, pro_cv_seq, pro_rad1, pro_rad1_cv, pro_rad2, pro_rad2_cv,
};
pub use zeros::*;

use num_rs::ndarray::NdArray;

use crate::Result;

/// A one-argument function applied to every element of an array (the ufunc form).
#[must_use]
pub fn map(x: &NdArray<f64>, f: impl Fn(f64) -> f64) -> NdArray<f64> {
    x.map(|&v| f(v))
}

/// A two-argument function applied to two arrays, broadcast against each other.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn map2(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    f: impl Fn(f64, f64) -> f64,
) -> Result<NdArray<f64>> {
    a.zip_with(b, |&x, &y| f(x, y))
}
