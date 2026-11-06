//! Prints `sci_rs::special` values for the lines "name x" on stdin; `sci-rs/tools/compare_special.py` drives it against SciPy.
use sci_rs::special as sp;
use std::io::BufRead;

fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut it = line.split_whitespace();
        let name = it.next().unwrap();
        let a: Vec<f64> = it.map(|v| v.parse().unwrap()).collect();
        if let Some(which) = name.strip_prefix("roots_") {
            // "roots_<kind>_x n [alpha]" / "roots_<kind>_w n [alpha]": the n-th node or weight list is printed in full
            let (kind, part) = which.rsplit_once('_').unwrap();
            let n = a[0] as usize;
            let q = match kind {
                "legendre" => sp::roots_legendre(n),
                "hermite" => sp::roots_hermite(n),
                "laguerre" => sp::roots_laguerre(n),
                "genlaguerre" => sp::roots_genlaguerre(n, a[1]),
                _ => panic!("{name}"),
            }
            .unwrap();
            let v = if part == "x" { q.x } else { q.w };
            println!(
                "{}",
                v.iter()
                    .map(|t| format!("{t:?}"))
                    .collect::<Vec<_>>()
                    .join(",")
            );
            continue;
        }
        let v = match name {
            "j0" => sp::j0(a[0]),
            "j1" => sp::j1(a[0]),
            "y0" => sp::y0(a[0]),
            "y1" => sp::y1(a[0]),
            "i0" => sp::i0(a[0]),
            "i0e" => sp::i0e(a[0]),
            "i1" => sp::i1(a[0]),
            "i1e" => sp::i1e(a[0]),
            "k0" => sp::k0(a[0]),
            "k0e" => sp::k0e(a[0]),
            "k1" => sp::k1(a[0]),
            "k1e" => sp::k1e(a[0]),
            "ndtri" => sp::ndtri(a[0]),
            "erfinv" => sp::erfinv(a[0]),
            "erfcinv" => sp::erfcinv(a[0]),
            "psi" => sp::psi(a[0]),
            "ellipk" => sp::ellipk(a[0]),
            "ellipkm1" => sp::ellipkm1(a[0]),
            "ellipe" => sp::ellipe(a[0]),
            "erfcx" => sp::erfcx(a[0]),
            "erfi" => sp::erfi(a[0]),
            "dawsn" => sp::dawsn(a[0]),
            "gamma" => sp::gamma(a[0]),
            "gammaln" => sp::gammaln(a[0]),
            "loggamma" => sp::loggamma(a[0]),
            "sici_si" => sp::sici(a[0]).0,
            "sici_ci" => sp::sici(a[0]).1,
            "erf" => sp::erf(a[0]),
            "erfc" => sp::erfc(a[0]),
            "ndtr" => sp::ndtr(a[0]),
            "log_ndtr" => sp::log_ndtr(a[0]),
            "spence" => sp::spence(a[0]),
            "fresnel_s" => sp::fresnel(a[0]).0,
            "fresnel_c" => sp::fresnel(a[0]).1,
            "airy_ai" => sp::airy(a[0]).0,
            "airy_aip" => sp::airy(a[0]).1,
            "airy_bi" => sp::airy(a[0]).2,
            "airy_bip" => sp::airy(a[0]).3,
            "zeta" => sp::zeta(a[0]),
            "zetac" => sp::zetac(a[0]),
            "hurwitz" => sp::hurwitz_zeta(a[0], a[1]),
            "gammainc" => sp::gammainc(a[0], a[1]),
            "gammaincc" => sp::gammaincc(a[0], a[1]),
            "gammaincinv" => sp::gammaincinv(a[0], a[1]),
            "gammainccinv" => sp::gammainccinv(a[0], a[1]),
            "hyp2f1" => sp::hyp2f1(a[0], a[1], a[2], a[3]),
            _ => panic!("{name}"),
        };
        println!("{v:?}");
    }
}
