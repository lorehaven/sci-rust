#!/usr/bin/env python3
"""Writes benches/catalog.rs and benches/catalog.py from one list of cases, so that the two sides time the same thing under the
same name: `python3 tools/gen_catalog.py` from num-rs/.

A case is (group, name, size, python expression, rust expression). The expressions use the inputs both files build
(deterministically, from the same formulas): v3 v5 v6 (vectors of 1e3, 1e5, 1e6 floats in -6..6), u3 u5 u6 (positive),
s3 s5 s6 (small), i5 i6 (integers), sorted6, A64 A128 A256 A512 (diagonally dominant matrices), S128 S256 (symmetric
positive definite), T200 (200x50), M1k (1000x1000), nan6 (1e6 floats, a tenth NaN), mk6 (a mask of 1e6, every 7th set), and
r6 (1e6 floats in [0, 1) from a multiplicative hash: all different), and the strings words5 (1e5 words). The widened part
of the catalog (from "# ---- widened") adds more inputs, all defined by the same index formulas on both sides: i3 p3 p5 p6
(integers, p = i + 1), q3 q5 q6 (1 + v / 1000), f* (float32), ba* bb* (bool masks i % 3 == 0, i % 5 < 2), nan3 nan5, z* (complex128:
v + 1j v / 10), more matrices, and so on - see the heads below.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

C = []


def case(group, name, size, py, rs):
    C.append((group, name, size, py, rs))


for n, tag in ((1000, "3"), (100_000, "5"), (1_000_000, "6")):
    sz = f"{n}"
    case("elementwise", f"add {sz}", n, f"v{tag} + v{tag}", f"&v{tag} + &v{tag}")
    case("elementwise", f"multiply {sz}", n, f"v{tag} * v{tag}", f"&v{tag} * &v{tag}")
    case("elementwise", f"divide {sz}", n, f"v{tag} / u{tag}", f"&v{tag} / &u{tag}")
    case("elementwise", f"sqrt {sz}", n, f"np.sqrt(u{tag})", f"sqrt_f(&u{tag})")
    case("elementwise", f"exp {sz}", n, f"np.exp(s{tag})", f"exp(&s{tag})")
    case("elementwise", f"sin {sz}", n, f"np.sin(v{tag})", f"sin(&v{tag})")
    case("elementwise", f"power {sz}", n, f"np.power(u{tag}, 2.5)", f"power(&u{tag}, &half_pow).unwrap()")
    case("elementwise", f"absolute {sz}", n, f"np.abs(v{tag})", f"absolute(&v{tag})")
    case("elementwise", f"maximum {sz}", n, f"np.maximum(v{tag}, u{tag})", f"maximum(&v{tag}, &u{tag}).unwrap()")
    case("elementwise", f"clip {sz}", n, f"np.clip(v{tag}, -3.0, 3.0)", f"clip(&v{tag}, &-3.0, &3.0)")
case("elementwise", "power arrays 1000000", 1_000_000, "np.power(u6, s6)", "power(&u6, &s6).unwrap()")
case("elementwise", "add astype f32 1000000", 1_000_000, "v6.astype(np.float32)", "v6.astype::<f32>().unwrap()")
case("elementwise", "isnan 1000000", 1_000_000, "np.isnan(nan6)", "isnan(&nan6)")
case("broadcast", "add (1000,1000)+(1000,) ", 1_000_000, "M1k + v3", "&M1k + &v3")
case("broadcast", "multiply (1000,1)*(1,1000)", 1_000_000, "v3[:, None] * v3[None, :]",
     "&v3.reshape(&[1000, 1]).unwrap() * &v3.reshape(&[1, 1000]).unwrap()")

for n, tag in ((100_000, "5"), (1_000_000, "6")):
    case("reductions", f"sum {n}", n, f"v{tag}.sum()", f"v{tag}.sum(None).unwrap()")
    case("reductions", f"mean {n}", n, f"v{tag}.mean()", f"v{tag}.mean(None).unwrap()")
    case("reductions", f"var {n}", n, f"v{tag}.var()", f"v{tag}.var(None).unwrap()")
    case("reductions", f"std {n}", n, f"v{tag}.std()", f"std(&v{tag}, None, 0).unwrap()")
    case("reductions", f"min {n}", n, f"v{tag}.min()", f"v{tag}.min(None).unwrap()")
    case("reductions", f"max {n}", n, f"v{tag}.max()", f"v{tag}.max(None).unwrap()")
    case("reductions", f"argmax {n}", n, f"v{tag}.argmax()", f"v{tag}.argmax(None).unwrap()")
    case("reductions", f"cumsum {n}", n, f"v{tag}.cumsum()", f"v{tag}.cumsum(None).unwrap()")
    case("reductions", f"any {n}", n, f"(v{tag} > 100).any()", f"greater(&v{tag}, &hundred).unwrap().any(None).unwrap()")
case("reductions", "sum axis0 1000x1000", 1_000_000, "M1k.sum(axis=0)", "M1k.sum(Some(0)).unwrap()")
case("reductions", "sum axis1 1000x1000", 1_000_000, "M1k.sum(axis=1)", "M1k.sum(Some(1)).unwrap()")
case("reductions", "mean axis0 1000x1000", 1_000_000, "M1k.mean(axis=0)", "M1k.mean(Some(0)).unwrap()")
case("reductions", "max axis1 1000x1000", 1_000_000, "M1k.max(axis=1)", "M1k.max(Some(1)).unwrap()")

for n, tag in ((100_000, "5"), (1_000_000, "6")):
    case("sorting", f"sort {n}", n, f"np.sort(v{tag})", f"v{tag}.sorted(0).unwrap()")
    case("sorting", f"argsort {n}", n, f"np.argsort(v{tag})", f"v{tag}.argsort(0).unwrap()")
case("sorting", "sort random 1000000", 1_000_000, "np.sort(r6)", "r6.sorted(0).unwrap()")
case("sorting", "unique 100000 ints", 100_000, "np.unique(i5)", "unique(&i5)")
case("sorting", "searchsorted 100000 in 1000000", 100_000, "np.searchsorted(sorted6, v5)", "sorted6.searchsorted(&v5, false).unwrap()")
case("sorting", "partition 1000000", 1_000_000, "np.partition(v6, 500000)", "v6.partition(500_000, 0).unwrap()")

for n in (64, 256, 512):
    case("linalg", f"matmul {n}", n, f"A{n} @ A{n}", f"matmul(&A{n}, &A{n}).unwrap()")
case("linalg", "dot vectors 1000000", 1_000_000, "np.dot(v6, v6)", "dot(&v6, &v6).unwrap()")
for n in (128, 512):
    case("linalg", f"solve {n}", n, f"np.linalg.solve(A{n}, b{n})", f"linalg::solve(&A{n}, &b{n}).unwrap()")
for n in (128, 256):
    case("linalg", f"inv {n}", n, f"np.linalg.inv(A{n})", f"linalg::inv(&A{n}).unwrap()")
case("linalg", "det 256", 256, "np.linalg.det(A256)", "linalg::det(&A256).unwrap()")
case("linalg", "svd 128", 128, "np.linalg.svd(A128, full_matrices=False)", "linalg::svd(&A128, false, true, false).unwrap()")
case("linalg", "eig 128", 128, "np.linalg.eig(A128)", "linalg::eig(&A128).unwrap()")
case("linalg", "qr 256", 256, "np.linalg.qr(A256)", "linalg::qr(&A256, linalg::QrMode::Reduced).unwrap()")
case("linalg", "eigh 256", 256, "np.linalg.eigh(S256)", "linalg::eigh(&S256, 'L').unwrap()")
case("linalg", "cholesky 256", 256, "np.linalg.cholesky(S256)", "linalg::cholesky(&S256, false).unwrap()")
case("linalg", "lstsq 200x50", 200, "np.linalg.lstsq(T200, bT, rcond=None)", "linalg::lstsq(&T200, &bT, None).unwrap()")
case("linalg", "pinv 128", 128, "np.linalg.pinv(A128)", "linalg::pinv(&A128, None, false).unwrap()")
case("linalg", "norm 1000000", 1_000_000, "np.linalg.norm(v6)", "linalg::norm(&v6, None, None, false).unwrap()")
case("linalg", "einsum ij,jk->ik 128", 128, "np.einsum('ij,jk->ik', A128, A128)", "einsum(\"ij,jk->ik\", &[&A128, &A128]).unwrap()")
case("linalg", "einsum trace ii 1000", 1000, "np.einsum('ii', M1k)", "einsum(\"ii\", &[&M1k]).unwrap()")

case("fft", "fft 1024", 1024, "np.fft.fft(v3[:1024] if False else v5[:1024])", "fft::fft(&v5.slice(&[Idx::range(0, 1024)]).unwrap().copy(), None, -1, fft::Norm::Backward).unwrap()")
case("fft", "fft 65536", 65_536, "np.fft.fft(v5[:65536])", "fft::fft(&v5.slice(&[Idx::range(0, 65_536)]).unwrap().copy(), None, -1, fft::Norm::Backward).unwrap()")
case("fft", "fft 1048576", 1_048_576, "np.fft.fft(v7)", "fft::fft(&v7, None, -1, fft::Norm::Backward).unwrap()")
case("fft", "rfft 1048576", 1_048_576, "np.fft.rfft(v7)", "fft::rfft(&v7, None, -1, fft::Norm::Backward).unwrap()")
case("fft", "fft2 256x256", 65_536, "np.fft.fft2(A256)", "fft::fft2(&A256, None, None, fft::Norm::Backward).unwrap()")
case("fft", "fft 1000 (not a power of two)", 1000, "np.fft.fft(v3)", "fft::fft(&v3, None, -1, fft::Norm::Backward).unwrap()")

case("manipulation", "transpose copy 1000x1000", 1_000_000, "M1k.T.copy()", "M1k.t().copy()")
case("manipulation", "concatenate 2x1000000", 2_000_000, "np.concatenate([v6, v6])", "concatenate(&[&v6, &v6], 0).unwrap()")
case("manipulation", "stack 2x1000000", 2_000_000, "np.stack([v6, v6])", "stack(&[&v6, &v6], 0).unwrap()")
case("manipulation", "tile 1000 x 100", 100_000, "np.tile(v3, 100)", "tile(&v3, &[100])")
case("manipulation", "repeat 100000 x 5", 500_000, "np.repeat(v5, 5)", "repeat(&v5, 5, None).unwrap()")
case("manipulation", "flip 1000000", 1_000_000, "np.flip(v6).copy()", "flip(&v6, None).unwrap().copy()")
case("manipulation", "roll 1000000", 1_000_000, "np.roll(v6, 1234)", "roll(&v6, 1234, None).unwrap()")
case("manipulation", "take 100000 of 1000000", 100_000, "np.take(v6, idx5)", "v6.take(&idx5, None).unwrap()")
case("manipulation", "boolean mask 1000000", 1_000_000, "v6[mk6]", "v6.compress(&mk6, None).unwrap()")
case("manipulation", "where 1000000", 1_000_000, "np.where(v6 > 0, v6, 0.0)", "r#where(&greater(&v6, &zero).unwrap(), &v6, &zero).unwrap()")
case("manipulation", "reshape copy 1000x1000 -> 500x2000", 1_000_000, "M1k.T.reshape(500, 2000)", "M1k.t().reshape(&[500, 2000]).unwrap()")

case("statistics", "median 1000000", 1_000_000, "np.median(v6)", "median(&v6, None).unwrap()")
case("statistics", "percentile 1000000", 1_000_000, "np.percentile(v6, 90)", "percentile(&v6, &q90, None, QuantileMethod::Linear).unwrap()")
case("statistics", "cov 100x10000", 1_000_000, "np.cov(R100)", "cov(&R100, None, true, false, None, None, None).unwrap()")
case("statistics", "corrcoef 100x10000", 1_000_000, "np.corrcoef(R100)", "corrcoef(&R100, None, true).unwrap()")
case("statistics", "histogram 1000000 100 bins", 1_000_000, "np.histogram(v6, bins=100)", "histogram(&v6, &Bins::Count(100), None).unwrap()")
case("statistics", "bincount 1000000", 1_000_000, "np.bincount(i6)", "bincount(&i6, 0).unwrap()")

case("random", "default_rng random 1000000", 1_000_000, "rng.random(1_000_000)", "rng.random(&[1_000_000])")
case("random", "default_rng standard_normal 1000000", 1_000_000, "rng.standard_normal(1_000_000)", "rng.standard_normal(&[1_000_000])")
case("random", "default_rng integers 1000000", 1_000_000, "rng.integers(0, 1000, 1_000_000)", "rng.integers::<i64>(0, 1000, &[1_000_000], false).unwrap()")
case("random", "RandomState rand 1000000", 1_000_000, "rs.random_sample(1_000_000)", "rs.random_sample(&[1_000_000])")
case("random", "RandomState randn 1000000", 1_000_000, "rs.standard_normal(1_000_000)", "rs.standard_normal(&[1_000_000])")
case("random", "default_rng permutation 100000", 100_000, "rng.permutation(100_000)", "rng.permutation(100_000)")

case("polynomial", "polyval deg 5, 1000000", 1_000_000, "np.polyval(c5, v6)", "polyval(&c5, &v6)")
case("polynomial", "polyfit deg 5, 10000", 10_000, "np.polyfit(x4, y4, 5)", "polyfit(&x4, &y4, 5, None, None, None).unwrap()")

case("nanfuncs", "nansum 1000000", 1_000_000, "np.nansum(nan6)", "nansum(&nan6, None).unwrap()")
case("nanfuncs", "nanmean 1000000", 1_000_000, "np.nanmean(nan6)", "nanmean(&nan6, None).unwrap()")
case("nanfuncs", "nanmax 1000000", 1_000_000, "np.nanmax(nan6)", "nanmax(&nan6, None).unwrap()")

case("ma", "sum 1000000 masked", 1_000_000, "ma6.sum()", "ma6.sum(None).unwrap()")
case("ma", "mean 1000000 masked", 1_000_000, "ma6.mean()", "ma6.mean(None).unwrap()")
case("ma", "add 1000000 masked", 1_000_000, "ma6 + ma6", "(&ma6 + &ma6).unwrap()")
case("ma", "sqrt 1000000 masked", 1_000_000, "np.ma.sqrt(ma6)", "ma::sqrt(&ma6).unwrap()")
case("ma", "divide 1000000 masked", 1_000_000, "ma6 / ma6", "(&ma6 / &ma6).unwrap()")
case("ma", "filled 1000000 masked", 1_000_000, "ma6.filled(0.0)", "ma6.filled(Some(0.0))")

case("strings", "strings.upper 100000", 100_000, "np.strings.upper(words5)", "words5p.upper()")
case("strings", "strings.find 100000", 100_000, "np.strings.find(words5, 'ab')", "words5p.find(\"ab\", 0, None)")
case("strings", "strings.add 100000", 100_000, "np.strings.add(words5, words5)", "words5p.add(&words5p).unwrap()")

case("strings", "strings.strip 100000", 100_000, "np.strings.strip(words5)", "words5p.strip(None)")
case("strings", "strings.replace 100000", 100_000, "np.strings.replace(words5, 'Xy', 'Z')", "words5p.replace(\"Xy\", \"Z\", -1)")
case("strings", "strings.isalpha 100000", 100_000, "np.strings.isalpha(words5)", "words5p.isalpha()")
case("strings", "strings.count 100000", 100_000, "np.strings.count(words5, '1')", "words5p.count(\"1\", 0, None)")
case("strings", "strings.center 100000", 100_000, "np.strings.center(words5, 12, '*')", "words5p.center(12, \"*\").unwrap()")
case("strings", "strings.startswith 100000", 100_000, "np.strings.startswith(words5, 'ab')", "words5p.startswith(\"ab\")")

# ---- widened: the parts of NumPy's API the catalog above skips. Inputs are the ones the heads build.
_existing = {c[1] for c in C}


def add(group, name, size, py, rs):
    """Like case(), but a name the catalog already has is skipped (the cases above stay as they are)."""
    if name not in _existing:
        _existing.add(name)
        case(group, name, size, py, rs)


def T(tpl, tag):
    return tpl.replace("{t}", tag)


SIZES = ((1000, "3"), (100_000, "5"), (1_000_000, "6"))
BIG = SIZES[1:]

# --- elementwise float64 ufuncs, at three sizes
UFUNCS = [
    ("log", "np.log(u{t})", "log(&u{t})"),
    ("log2", "np.log2(u{t})", "log2(&u{t})"),
    ("log10", "np.log10(u{t})", "log10(&u{t})"),
    ("log1p", "np.log1p(u{t})", "log1p(&u{t})"),
    ("expm1", "np.expm1(s{t})", "expm1(&s{t})"),
    ("exp2", "np.exp2(s{t})", "exp2(&s{t})"),
    ("cos", "np.cos(v{t})", "cos(&v{t})"),
    ("tan", "np.tan(s{t})", "tan(&s{t})"),
    ("arctan", "np.arctan(v{t})", "arctan(&v{t})"),
    ("tanh", "np.tanh(v{t})", "tanh(&v{t})"),
    ("sinh", "np.sinh(s{t})", "sinh(&s{t})"),
    ("cbrt", "np.cbrt(v{t})", "cbrt(&v{t})"),
    ("arctan2", "np.arctan2(v{t}, u{t})", "arctan2(&v{t}, &u{t}).unwrap()"),
    ("hypot", "np.hypot(v{t}, u{t})", "hypot(&v{t}, &u{t}).unwrap()"),
    ("floor", "np.floor(s{t})", "floor(&s{t})"),
    ("ceil", "np.ceil(s{t})", "ceil(&s{t})"),
    ("rint", "np.rint(s{t})", "rint(&s{t})"),
    ("sign", "np.sign(v{t})", "sign(&v{t})"),
    ("square", "np.square(v{t})", "square(&v{t})"),
    ("reciprocal", "np.reciprocal(u{t})", "reciprocal(&u{t})"),
    ("negative", "np.negative(v{t})", "negative(&v{t})"),
    ("mod", "np.mod(v{t}, u{t})", "remainder(&v{t}, &u{t}).unwrap()"),
    ("fmod", "np.fmod(v{t}, u{t})", "fmod(&v{t}, &u{t}).unwrap()"),
    ("floor_divide", "np.floor_divide(v{t}, u{t})", "floor_divide(&v{t}, &u{t}).unwrap()"),
    ("minimum", "np.minimum(v{t}, u{t})", "minimum(&v{t}, &u{t}).unwrap()"),
    ("copysign", "np.copysign(v{t}, u{t})", "copysign(&v{t}, &u{t}).unwrap()"),
    ("subtract", "v{t} - u{t}", "&v{t} - &u{t}"),
    ("add scalar", "v{t} + 2.5", "&v{t} + &half_pow"),
]
for n, tag in SIZES:
    for name, py, rs_ in UFUNCS:
        add("elementwise", f"{name} {n}", n, T(py, tag), T(rs_, tag))
for n, tag in SIZES[:2]:
    add("elementwise", f"clip int64 {n}", n, T("np.clip(i{t}, 100, 900)", tag), T("clip(&i{t}, &100, &900)", tag))

# --- float32
F32 = [
    ("add f32", "f{t} + f{t}", "&f{t} + &f{t}"),
    ("multiply f32", "f{t} * f{t}", "&f{t} * &f{t}"),
    ("divide f32", "f{t} / uf{t}", "&f{t} / &uf{t}"),
    ("sqrt f32", "np.sqrt(uf{t})", "sqrt_f32(&uf{t})"),
    ("exp f32", "np.exp(sf{t})", "exp(&sf{t})"),
    ("sin f32", "np.sin(f{t})", "sin(&f{t})"),
    ("log f32", "np.log(uf{t})", "log(&uf{t})"),
    ("absolute f32", "np.abs(f{t})", "absolute(&f{t})"),
    ("maximum f32", "np.maximum(f{t}, uf{t})", "maximum(&f{t}, &uf{t}).unwrap()"),
]
for n, tag in BIG:
    for name, py, rs_ in F32:
        add("elementwise", f"{name} {n}", n, T(py, tag), T(rs_, tag))
    add("reductions", f"sum f32 {n}", n, T("f{t}.sum()", tag), T("f{t}.sum(None).unwrap()", tag))
    add("reductions", f"max f32 {n}", n, T("f{t}.max()", tag), T("f{t}.max(None).unwrap()", tag))
    add("reductions", f"cumsum f32 {n}", n, T("f{t}.cumsum()", tag), T("f{t}.cumsum(None).unwrap()", tag))

# --- int64
I64 = [
    ("add int64", "i{t} + i{t}", "&i{t} + &i{t}"),
    ("multiply int64", "i{t} * i{t}", "&i{t} * &i{t}"),
    ("floor_divide int64", "i{t} // p{t}", "floor_divide(&i{t}, &p{t}).unwrap()"),
    ("remainder int64", "i{t} % p{t}", "remainder(&i{t}, &p{t}).unwrap()"),
    ("true_divide int64", "i{t} / p{t}", "divide(&i{t}, &p{t}).unwrap()"),
    ("maximum int64", "np.maximum(i{t}, p{t})", "maximum(&i{t}, &p{t}).unwrap()"),
    ("square int64", "np.square(i{t})", "square(&i{t})"),
    ("astype f64 from int64", "i{t}.astype(np.float64)", "i{t}.astype::<f64>().unwrap()"),
    ("sum int64", "i{t}.sum()", "i{t}.sum(None).unwrap()"),
    ("max int64", "i{t}.max()", "i{t}.max(None).unwrap()"),
    ("cumsum int64", "i{t}.cumsum()", "i{t}.cumsum(None).unwrap()"),
    ("argmax int64", "i{t}.argmax()", "i{t}.argmax(None).unwrap()"),
]
for n, tag in BIG:
    for name, py, rs_ in I64:
        add("reductions" if name.split()[0] in ("sum", "max", "cumsum", "argmax") else "elementwise",
            f"{name} {n}", n, T(py, tag), T(rs_, tag))
    add("elementwise", f"astype int64 from f64 {n}", n, T("v{t}.astype(np.int64)", tag), T("v{t}.astype::<i64>().unwrap()", tag))
    add("elementwise", f"copy {n}", n, T("v{t}.copy()", tag), T("v{t}.copy()", tag))

# --- complex128
C128 = [
    ("add c128", "z{t} + z{t}", "&z{t} + &z{t}"),
    ("multiply c128", "z{t} * z{t}", "&z{t} * &z{t}"),
    ("conjugate c128", "np.conj(z{t})", "conj(&z{t})"),
    ("angle c128", "np.angle(z{t})", "angle(&z{t}, false)"),
]
for n, tag in BIG:
    for name, py, rs_ in C128:
        add("elementwise", f"{name} {n}", n, T(py, tag), T(rs_, tag))
    add("reductions", f"sum c128 {n}", n, T("z{t}.sum()", tag), T("z{t}.sum(None).unwrap()", tag))

# --- broadcasting
add("broadcast", "add (256,256)+(256,)", 65_536, "A256 + b256", "&A256 + &b256")
add("broadcast", "add (1000,1000)+(1000,1)", 1_000_000, "M1k + v3[:, None]", "&M1k + &v3.reshape(&[1000, 1]).unwrap()")
add("broadcast", "subtract (1000,1000)-(1000,)", 1_000_000, "M1k - v3", "&M1k - &v3")
add("broadcast", "divide (1000,1000)/(1000,)", 1_000_000, "M1k / u3", "&M1k / &u3")
add("broadcast", "maximum (1000,1000),(1000,)", 1_000_000, "np.maximum(M1k, v3)", "maximum(&M1k, &v3).unwrap()")
add("broadcast", "multiply scalar 1000000", 1_000_000, "v6 * 2.5", "&v6 * &half_pow")
add("broadcast", "where (1000,1000) vs scalar", 1_000_000, "np.where(M1k > 0, M1k, 0.0)",
    "r#where(&greater(&M1k, &zero).unwrap(), &M1k, &zero).unwrap()")

# --- logic: comparisons, logical operators, predicates
LOGIC = [
    ("greater", "v{t} > u{t}", "greater(&v{t}, &u{t}).unwrap()"),
    ("less_equal", "v{t} <= u{t}", "less_equal(&v{t}, &u{t}).unwrap()"),
    ("equal", "v{t} == u{t}", "equal(&v{t}, &u{t}).unwrap()"),
    ("not_equal", "v{t} != u{t}", "not_equal(&v{t}, &u{t}).unwrap()"),
    ("logical_and", "np.logical_and(ba{t}, bb{t})", "logical_and(&ba{t}, &bb{t}).unwrap()"),
    ("logical_or", "np.logical_or(ba{t}, bb{t})", "logical_or(&ba{t}, &bb{t}).unwrap()"),
    ("logical_xor", "np.logical_xor(ba{t}, bb{t})", "logical_xor(&ba{t}, &bb{t}).unwrap()"),
    ("logical_not", "np.logical_not(ba{t})", "logical_not(&ba{t})"),
    ("isclose", "np.isclose(v{t}, u{t})", "isclose(&v{t}, &u{t}, 1e-5, 1e-8, false).unwrap()"),
    ("allclose", "np.allclose(v{t}, v{t})", "allclose(&v{t}, &v{t}, 1e-5, 1e-8, false).unwrap()"),
    ("array_equal", "np.array_equal(v{t}, v{t})", "array_equal(&v{t}, &v{t}, false)"),
]
for n, tag in BIG:
    for name, py, rs_ in LOGIC:
        add("logic", f"{name} {n}", n, T(py, tag), T(rs_, tag))
for n, tag in SIZES[:1]:
    for name, py, rs_ in LOGIC[:4] + LOGIC[4:8]:
        add("logic", f"{name} {n}", n, T(py, tag), T(rs_, tag))
for n, tag in (SIZES[0], SIZES[1]):
    add("logic", f"isfinite {n}", n, T("np.isfinite(nan{t})", tag), T("isfinite(&nan{t})", tag))
    add("logic", f"isinf {n}", n, T("np.isinf(nan{t})", tag), T("isinf(&nan{t})", tag))
    add("logic", f"isnan {n}", n, T("np.isnan(nan{t})", tag), T("isnan(&nan{t})", tag))
add("logic", "isfinite 1000000", 1_000_000, "np.isfinite(nan6)", "isfinite(&nan6)")
add("logic", "isinf 1000000", 1_000_000, "np.isinf(nan6)", "isinf(&nan6)")
add("logic", "nan_to_num 1000000", 1_000_000, "np.nan_to_num(nan6)", "nan_to_num(&nan6, 0.0, None, None)")
add("logic", "all 1000000", 1_000_000, "(v6 > -100).all()", "greater(&v6, &mhundred).unwrap().all(None).unwrap()")
add("logic", "all 100000", 100_000, "(v5 > -100).all()", "greater(&v5, &mhundred).unwrap().all(None).unwrap()")
for n, tag in SIZES[:2]:
    add("manipulation", f"where {n}", n, T("np.where(v{t} > 0, v{t}, 0.0)", tag),
        T("r#where(&greater(&v{t}, &zero).unwrap(), &v{t}, &zero).unwrap()", tag))
add("logic", "where 3 arrays 1000000", 1_000_000, "np.where(ba6, v6, u6)", "r#where(&ba6, &v6, &u6).unwrap()")

# --- bitwise on int64
BIT = [
    ("bitwise_and", "np.bitwise_and(i{t}, p{t})", "bitwise_and(&i{t}, &p{t}).unwrap()"),
    ("bitwise_or", "np.bitwise_or(i{t}, p{t})", "bitwise_or(&i{t}, &p{t}).unwrap()"),
    ("bitwise_xor", "np.bitwise_xor(i{t}, p{t})", "bitwise_xor(&i{t}, &p{t}).unwrap()"),
    ("invert", "np.invert(i{t})", "invert(&i{t})"),
    ("left_shift by 3", "np.left_shift(i{t}, 3)", "left_shift(&i{t}, &three).unwrap()"),
    ("right_shift by 3", "np.right_shift(i{t}, 3)", "right_shift(&i{t}, &three).unwrap()"),
    ("bitwise_count", "np.bitwise_count(i{t})", "bitwise_count(&i{t})"),
]
for n, tag in BIG:
    for name, py, rs_ in BIT:
        add("bitwise", f"{name} {n}", n, T(py, tag), T(rs_, tag))
add("bitwise", "packbits 1000000", 1_000_000, "np.packbits(ba6)", "packbits(&ba6, None, BitOrder::Big).unwrap()")
add("bitwise", "bitwise_and bool 1000000", 1_000_000, "np.bitwise_and(ba6, bb6)", "bitwise_and(&ba6, &bb6).unwrap()")

# --- reductions
for n, tag in SIZES[:1]:
    add("reductions", f"sum {n}", n, T("v{t}.sum()", tag), T("v{t}.sum(None).unwrap()", tag))
    add("reductions", f"mean {n}", n, T("v{t}.mean()", tag), T("v{t}.mean(None).unwrap()", tag))
    add("reductions", f"var {n}", n, T("v{t}.var()", tag), T("v{t}.var(None).unwrap()", tag))
    add("reductions", f"std {n}", n, T("v{t}.std()", tag), T("std(&v{t}, None, 0).unwrap()", tag))
    add("reductions", f"min {n}", n, T("v{t}.min()", tag), T("v{t}.min(None).unwrap()", tag))
    add("reductions", f"max {n}", n, T("v{t}.max()", tag), T("v{t}.max(None).unwrap()", tag))
    add("reductions", f"argmax {n}", n, T("v{t}.argmax()", tag), T("v{t}.argmax(None).unwrap()", tag))
    add("reductions", f"cumsum {n}", n, T("v{t}.cumsum()", tag), T("v{t}.cumsum(None).unwrap()", tag))
    add("reductions", f"any {n}", n, T("(v{t} > 100).any()", tag), T("greater(&v{t}, &hundred).unwrap().any(None).unwrap()", tag))
RED = [
    ("prod", "q{t}.prod()", "q{t}.prod(None).unwrap()"),
    ("cumprod", "q{t}.cumprod()", "q{t}.cumprod(None).unwrap()"),
    ("argmin", "v{t}.argmin()", "v{t}.argmin(None).unwrap()"),
    ("ptp", "np.ptp(v{t})", "ptp(&v{t}, None).unwrap()"),
    ("count_nonzero", "np.count_nonzero(v{t})", "count_nonzero(&v{t}, None).unwrap()"),
    ("diff", "np.diff(v{t})", "diff(&v{t}, 1, -1).unwrap()"),
    ("average", "np.average(v{t})", "average(&v{t}, None, None).unwrap()"),
]
for n, tag in SIZES:
    for name, py, rs_ in RED:
        add("reductions", f"{name} {n}", n, T(py, tag), T(rs_, tag))
add("reductions", "diff n=2 1000000", 1_000_000, "np.diff(v6, n=2)", "diff(&v6, 2, -1).unwrap()")
add("reductions", "average weighted 1000000", 1_000_000, "np.average(v6, weights=u6)", "average(&v6, None, Some(&u6)).unwrap()")
add("reductions", "median 1000", 1000, "np.median(v3)", "median(&v3, None).unwrap()")
add("reductions", "median 100000", 100_000, "np.median(v5)", "median(&v5, None).unwrap()")
MATS = (("A256", "256x256", 65_536), ("M1k", "1000x1000", 1_000_000))
AX = [
    ("sum axis0", "{M}.sum(axis=0)", "{M}.sum(Some(0)).unwrap()"),
    ("sum axis1", "{M}.sum(axis=1)", "{M}.sum(Some(1)).unwrap()"),
    ("mean axis0", "{M}.mean(axis=0)", "{M}.mean(Some(0)).unwrap()"),
    ("mean axis1", "{M}.mean(axis=1)", "{M}.mean(Some(1)).unwrap()"),
    ("min axis0", "{M}.min(axis=0)", "{M}.min(Some(0)).unwrap()"),
    ("max axis0", "{M}.max(axis=0)", "{M}.max(Some(0)).unwrap()"),
    ("max axis1", "{M}.max(axis=1)", "{M}.max(Some(1)).unwrap()"),
    ("var axis0", "{M}.var(axis=0)", "{M}.var(Some(0)).unwrap()"),
    ("var axis1", "{M}.var(axis=1)", "{M}.var(Some(1)).unwrap()"),
    ("std axis0", "{M}.std(axis=0)", "std(&{M}, Some(0), 0).unwrap()"),
    ("std axis1", "{M}.std(axis=1)", "std(&{M}, Some(1), 0).unwrap()"),
    ("argmax axis1", "{M}.argmax(axis=1)", "{M}.argmax(Some(1)).unwrap()"),
    ("argmin axis0", "{M}.argmin(axis=0)", "{M}.argmin(Some(0)).unwrap()"),
    ("cumsum axis0", "{M}.cumsum(axis=0)", "{M}.cumsum(Some(0)).unwrap()"),
    ("cumsum axis1", "{M}.cumsum(axis=1)", "{M}.cumsum(Some(1)).unwrap()"),
    ("median axis1", "np.median({M}, axis=1)", "median(&{M}, Some(1)).unwrap()"),
    ("ptp axis0", "np.ptp({M}, axis=0)", "ptp(&{M}, Some(0)).unwrap()"),
]
for M, tag, n in MATS:
    for name, py, rs_ in AX:
        add("reductions", f"{name} {tag}", n, py.replace("{M}", M), rs_.replace("{M}", M))

# --- nan functions
NANF = [
    ("nansum", "np.nansum(nan{t})", "nansum(&nan{t}, None).unwrap()"),
    ("nanmean", "np.nanmean(nan{t})", "nanmean(&nan{t}, None).unwrap()"),
    ("nanmax", "np.nanmax(nan{t})", "nanmax(&nan{t}, None).unwrap()"),
    ("nanmin", "np.nanmin(nan{t})", "nanmin(&nan{t}, None).unwrap()"),
    ("nanstd", "np.nanstd(nan{t})", "nanstd(&nan{t}, None, 0).unwrap()"),
    ("nanvar", "np.nanvar(nan{t})", "nanvar(&nan{t}, None, 0).unwrap()"),
    ("nanargmax", "np.nanargmax(nan{t})", "nanargmax(&nan{t}, None).unwrap()"),
    ("nanargmin", "np.nanargmin(nan{t})", "nanargmin(&nan{t}, None).unwrap()"),
    ("nanprod", "np.nanprod(nan{t})", "nanprod(&nan{t}, None).unwrap()"),
    ("nancumsum", "np.nancumsum(nan{t})", "nancumsum(&nan{t}, None).unwrap()"),
    ("nanmedian", "np.nanmedian(nan{t})", "nanmedian(&nan{t}, None).unwrap()"),
]
for n, tag in SIZES:
    for name, py, rs_ in NANF:
        add("nanfuncs", f"{name} {n}", n, T(py, tag) if tag != "6" else py.replace("{t}", "6"),
            T(rs_, tag))
add("nanfuncs", "nanpercentile 100000", 100_000, "np.nanpercentile(nan5, 90)", "nanpercentile(&nan5, &q90, None, QuantileMethod::Linear).unwrap()")
add("nanfuncs", "nansum axis0 1000x1000", 1_000_000, "np.nansum(nanM, axis=0)", "nansum(&nanM, Some(0)).unwrap()")
add("nanfuncs", "nansum axis1 1000x1000", 1_000_000, "np.nansum(nanM, axis=1)", "nansum(&nanM, Some(1)).unwrap()")
add("nanfuncs", "nanmean axis0 1000x1000", 1_000_000, "np.nanmean(nanM, axis=0)", "nanmean(&nanM, Some(0)).unwrap()")
add("nanfuncs", "nanmean axis1 1000x1000", 1_000_000, "np.nanmean(nanM, axis=1)", "nanmean(&nanM, Some(1)).unwrap()")
add("nanfuncs", "nanmax axis1 1000x1000", 1_000_000, "np.nanmax(nanM, axis=1)", "nanmax(&nanM, Some(1)).unwrap()")
add("nanfuncs", "nanstd axis0 1000x1000", 1_000_000, "np.nanstd(nanM, axis=0)", "nanstd(&nanM, Some(0), 0).unwrap()")

# --- sorting
add("sorting", "sort 1000", 1000, "np.sort(v3)", "v3.sorted(0).unwrap()")
add("sorting", "argsort 1000", 1000, "np.argsort(v3)", "v3.argsort(0).unwrap()")
for n, tag in BIG:
    add("sorting", f"sort int64 {n}", n, T("np.sort(i{t})", tag), T("i{t}.sorted(0).unwrap()", tag))
    add("sorting", f"argsort int64 {n}", n, T("np.argsort(i{t})", tag), T("i{t}.argsort(0).unwrap()", tag))
    add("sorting", f"sort f32 {n}", n, T("np.sort(f{t})", tag), T("f{t}.sorted(0).unwrap()", tag))
add("sorting", "sort presorted 1000000", 1_000_000, "np.sort(sorted6)", "sorted6.sorted(0).unwrap()")
add("sorting", "sort reversed 1000000", 1_000_000, "np.sort(rev6)", "rev6.sorted(0).unwrap()")
add("sorting", "argsort presorted 1000000", 1_000_000, "np.argsort(sorted6)", "sorted6.argsort(0).unwrap()")
add("sorting", "argsort random 1000000", 1_000_000, "np.argsort(r6)", "r6.argsort(0).unwrap()")
add("sorting", "sort axis1 1000x1000", 1_000_000, "np.sort(M1k, axis=1)", "M1k.sorted(1).unwrap()")
add("sorting", "sort axis0 1000x1000", 1_000_000, "np.sort(M1k, axis=0)", "M1k.sorted(0).unwrap()")
add("sorting", "argsort axis1 256x256", 65_536, "np.argsort(A256, axis=1)", "A256.argsort(1).unwrap()")
add("sorting", "partition 100000", 100_000, "np.partition(v5, 50000)", "v5.partition(50_000, 0).unwrap()")
add("sorting", "argpartition 1000000", 1_000_000, "np.argpartition(v6, 500000)", "v6.argpartition(500_000, 0).unwrap()")
add("sorting", "lexsort 2 keys 100000", 100_000, "np.lexsort((s5, v5))", "lexsort(&[&s5, &v5], -1).unwrap()")
add("sorting", "searchsorted 1000 in 100000", 1000, "np.searchsorted(sorted5, v3)", "sorted5.searchsorted(&v3, false).unwrap()")
add("sorting", "searchsorted right 100000 in 1000000", 100_000, "np.searchsorted(sorted6, v5, side='right')",
    "sorted6.searchsorted(&v5, true).unwrap()")

# --- sets and unique
add("sets", "unique 1000000 ints", 1_000_000, "np.unique(i6)", "unique(&i6)")
add("sets", "unique_values 100000 ints", 100_000, "np.unique_values(i5)", "unique_values(&i5)")
add("sets", "unique_counts 100000 ints", 100_000, "np.unique_counts(i5)", "unique_counts(&i5)")
add("sets", "unique_inverse 100000 ints", 100_000, "np.unique_inverse(i5)", "unique_inverse(&i5)")
add("sets", "unique_all 100000 ints", 100_000, "np.unique_all(i5)", "unique_all(&i5)")
add("sets", "isin 100000 in 1000", 100_000, "np.isin(i5, i3)", "isin(&i5, &i3, false).unwrap()")
add("sets", "isin 1000000 in 1000", 1_000_000, "np.isin(i6, i3)", "isin(&i6, &i3, false).unwrap()")
add("sets", "isin invert 100000 in 1000", 100_000, "np.isin(i5, i3, invert=True)", "isin(&i5, &i3, true).unwrap()")
add("sets", "isin floats 100000 in 1000", 100_000, "np.isin(v5, v3)", "isin(&v5, &v3, false).unwrap()")
add("sets", "union1d 100000", 100_000, "np.union1d(i5, k5)", "union1d(&i5, &k5)")
add("sets", "intersect1d 100000", 100_000, "np.intersect1d(i5, k5)", "intersect1d(&i5, &k5)")
add("sets", "setdiff1d 100000", 100_000, "np.setdiff1d(k5, i5)", "setdiff1d(&k5, &i5)")
add("sets", "setxor1d 100000", 100_000, "np.setxor1d(i5, k5)", "setxor1d(&i5, &k5)")

# --- manipulation and indexing
add("manipulation", "concatenate axis0 2x256x256", 131_072, "np.concatenate([A256, A256], axis=0)", "concatenate(&[&A256, &A256], 0).unwrap()")
add("manipulation", "concatenate axis1 2x256x256", 131_072, "np.concatenate([A256, A256], axis=1)", "concatenate(&[&A256, &A256], 1).unwrap()")
add("manipulation", "concatenate 2x1000", 2000, "np.concatenate([v3, v3])", "concatenate(&[&v3, &v3], 0).unwrap()")
add("manipulation", "stack 2x100000", 200_000, "np.stack([v5, v5])", "stack(&[&v5, &v5], 0).unwrap()")
add("manipulation", "vstack 2x256x256", 131_072, "np.vstack([A256, A256])", "vstack(&[&A256, &A256]).unwrap()")
add("manipulation", "hstack 2x256x256", 131_072, "np.hstack([A256, A256])", "hstack(&[&A256, &A256]).unwrap()")
add("manipulation", "column_stack 2x100000", 200_000, "np.column_stack([v5, v5])", "column_stack(&[&v5, &v5]).unwrap()")
add("manipulation", "append 2x1000000", 2_000_000, "np.append(v6, v6)", "append(&v6, &v6, None).unwrap()")
add("manipulation", "tile 256x256 x (2,2)", 262_144, "np.tile(A256, (2, 2))", "tile(&A256, &[2, 2])")
add("manipulation", "repeat axis0 256x256 x 3", 196_608, "np.repeat(A256, 3, axis=0)", "repeat(&A256, 3, Some(0)).unwrap()")
add("manipulation", "repeat axis1 256x256 x 3", 196_608, "np.repeat(A256, 3, axis=1)", "repeat(&A256, 3, Some(1)).unwrap()")
add("manipulation", "resize 100000 -> 300000", 300_000, "np.resize(v5, 300000)", "resize(&v5, &[300_000]).unwrap()")
add("manipulation", "roll axis1 1000x1000", 1_000_000, "np.roll(M1k, 10, axis=1)", "roll(&M1k, 10, Some(1)).unwrap()")
add("manipulation", "roll 100000", 100_000, "np.roll(v5, 1234)", "roll(&v5, 1234, None).unwrap()")
add("manipulation", "pad constant 100000", 100_200, "np.pad(v5, (100, 100))", "pad(&v5, &[(100, 100)], &PadMode::Constant(0.0)).unwrap()")
add("manipulation", "pad edge 256x256", 67_600, "np.pad(A256, 2, mode='edge')", "pad(&A256, &[(2, 2), (2, 2)], &PadMode::Edge).unwrap()")
add("manipulation", "pad reflect 100000", 100_200, "np.pad(v5, (100, 100), mode='reflect')", "pad(&v5, &[(100, 100)], &PadMode::Reflect).unwrap()")
add("manipulation", "take_along_axis 256x256", 65_536, "np.take_along_axis(A256, ix256, axis=1)", "take_along_axis(&A256, &ix256, 1).unwrap()")
add("manipulation", "extract 1000000", 1_000_000, "np.extract(ba6, v6)", "extract(&ba6, &v6).unwrap()")
add("manipulation", "nonzero 1000000", 1_000_000, "np.nonzero(v6)", "nonzero(&v6).unwrap()")
add("manipulation", "flatnonzero 1000000", 1_000_000, "np.flatnonzero(v6)", "flatnonzero(&v6)")
add("manipulation", "broadcast_to copy 1000 -> 1000x1000", 1_000_000, "np.broadcast_to(v3, (1000, 1000)).copy()",
    "broadcast_to(&v3, &[1000, 1000]).unwrap().copy()")
add("manipulation", "flatten transposed 1000x1000", 1_000_000, "M1k.T.flatten()", "M1k.t().flatten()")
add("manipulation", "swapaxes copy 1000x1000", 1_000_000, "M1k.swapaxes(0, 1).copy()", "M1k.swapaxes(0, 1).unwrap().copy()")
add("manipulation", "rot90 copy 1000x1000", 1_000_000, "np.rot90(M1k).copy()", "rot90(&M1k, 1, (0, 1)).unwrap().copy()")
add("manipulation", "flipud copy 1000x1000", 1_000_000, "np.flipud(M1k).copy()", "flipud(&M1k).unwrap().copy()")
add("manipulation", "tril 1000x1000", 1_000_000, "np.tril(M1k)", "tril(&M1k, 0).unwrap()")
add("manipulation", "triu 1000x1000", 1_000_000, "np.triu(M1k)", "triu(&M1k, 0).unwrap()")
add("manipulation", "transpose copy 64x64", 4096, "A64.T.copy()", "A64.t().copy()")
add("manipulation", "transpose copy 256x256", 65_536, "A256.T.copy()", "A256.t().copy()")
add("manipulation", "transpose copy 1024x1024", 1_048_576, "A1024.T.copy()", "A1024.t().copy()")
add("manipulation", "take 100000 of 1000000 axis0 1000x1000", 100_000, "np.take(M1k, idx1k, axis=0)",
    "take(&M1k, &idx1k, Some(0)).unwrap()")

# --- creation
add("creation", "arange 1000000", 1_000_000, "np.arange(0.0, 1000000.0, 1.0)", "arange(0.0, 1_000_000.0, 1.0).unwrap()")
add("creation", "linspace 1000000", 1_000_000, "np.linspace(0.0, 1.0, 1000000)", "linspace(0.0, 1.0, 1_000_000, true)")
add("creation", "logspace 100000", 100_000, "np.logspace(0.0, 3.0, 100000)", "logspace(0.0, 3.0, 100_000, true, 10.0)")
add("creation", "geomspace 100000", 100_000, "np.geomspace(1.0, 1000.0, 100000)", "geomspace(1.0, 1000.0, 100_000, true).unwrap()")
add("creation", "ones 1000000", 1_000_000, "np.ones(1000000)", "ones::<f64>(&[1_000_000])")
add("creation", "full 1000000", 1_000_000, "np.full(1000000, 3.5)", "full(&[1_000_000], 3.5_f64)")
add("creation", "eye 1000", 1_000_000, "np.eye(1000)", "eye::<f64>(1000, None, 0)")
add("creation", "identity 1000", 1_000_000, "np.identity(1000)", "identity::<f64>(1000)")
add("creation", "tri 1000", 1_000_000, "np.tri(1000)", "tri::<f64>(1000, None, 0)")
add("creation", "meshgrid 1000x1000", 2_000_000, "np.meshgrid(v3, v3)", "meshgrid(&v3, &v3)")
add("creation", "diag 1000 from vector", 1_000_000, "np.diag(v3)", "diag(&v3, 0).unwrap()")
add("creation", "vander 100000 x 5", 500_000, "np.vander(v5, 5)", "vander(&v5, Some(5), false).unwrap()")

# --- linalg
add("linalg", "matmul 128", 128, "A128 @ A128", "matmul(&A128, &A128).unwrap()")
add("linalg", "matmul 1024", 1024, "A1024 @ A1024", "matmul(&A1024, &A1024).unwrap()")
add("linalg", "matmul f32 256", 256, "F256 @ F256", "matmul(&F256, &F256).unwrap()")
add("linalg", "matmul matrix-vector 1000x1000", 1000, "M1k @ v3", "matmul(&M1k, &v3).unwrap()")
add("linalg", "dot 256", 256, "np.dot(A256, A256)", "dot(&A256, &A256).unwrap()")
add("linalg", "inner vectors 1000000", 1_000_000, "np.inner(v6, v6)", "inner(&v6, &v6).unwrap()")
add("linalg", "vdot vectors 1000000", 1_000_000, "np.vdot(v6, v6)", "vdot(&v6, &v6).unwrap()")
add("linalg", "outer 1000", 1000, "np.outer(v3, v3)", "outer(&v3, &v3).unwrap()")
add("linalg", "tensordot axes=1 256", 256, "np.tensordot(A256, A256, axes=1)", "tensordot(&A256, &A256, &Axes::Last(1)).unwrap()")
add("linalg", "kron 32x32", 32, "np.kron(A32, A32)", "kron(&A32, &A32).unwrap()")
add("linalg", "trace 1000x1000", 1000, "np.trace(M1k)", "trace(&M1k, 0, 0, 1).unwrap()")
add("linalg", "matrix_power 64 ^8", 64, "np.linalg.matrix_power(A64, 8)", "linalg::matrix_power(&A64, 8).unwrap()")
add("linalg", "matrix_power 256 ^5", 256, "np.linalg.matrix_power(A256, 5)", "linalg::matrix_power(&A256, 5).unwrap()")
add("linalg", "solve 64", 64, "np.linalg.solve(A64, b64)", "linalg::solve(&A64, &b64).unwrap()")
add("linalg", "solve 256", 256, "np.linalg.solve(A256, b256)", "linalg::solve(&A256, &b256).unwrap()")
add("linalg", "solve 1024", 1024, "np.linalg.solve(A1024, b1024)", "linalg::solve(&A1024, &b1024).unwrap()")
add("linalg", "inv 64", 64, "np.linalg.inv(A64)", "linalg::inv(&A64).unwrap()")
add("linalg", "inv 512", 512, "np.linalg.inv(A512)", "linalg::inv(&A512).unwrap()")
add("linalg", "det 64", 64, "np.linalg.det(A64)", "linalg::det(&A64).unwrap()")
add("linalg", "det 512", 512, "np.linalg.det(A512)", "linalg::det(&A512).unwrap()")
add("linalg", "slogdet 256", 256, "np.linalg.slogdet(A256)", "linalg::slogdet(&A256).unwrap()")
add("linalg", "svd 64", 64, "np.linalg.svd(A64, full_matrices=False)", "linalg::svd(&A64, false, true, false).unwrap()")
add("linalg", "svd 256", 256, "np.linalg.svd(A256, full_matrices=False)", "linalg::svd(&A256, false, true, false).unwrap()")
add("linalg", "svdvals 256", 256, "np.linalg.svdvals(A256)", "linalg::svdvals(&A256).unwrap()")
add("linalg", "svdvals 512", 512, "np.linalg.svdvals(A512)", "linalg::svdvals(&A512).unwrap()")
add("linalg", "eig 64", 64, "np.linalg.eig(A64)", "linalg::eig(&A64).unwrap()")
add("linalg", "eig 256", 256, "np.linalg.eig(A256)", "linalg::eig(&A256).unwrap()")
add("linalg", "eigvals 128", 128, "np.linalg.eigvals(A128)", "linalg::eigvals(&A128).unwrap()")
add("linalg", "eigh 64", 64, "np.linalg.eigh(S64)", "linalg::eigh(&S64, 'L').unwrap()")
add("linalg", "eigh 128", 128, "np.linalg.eigh(S128)", "linalg::eigh(&S128, 'L').unwrap()")
add("linalg", "eigh 512", 512, "np.linalg.eigh(S512)", "linalg::eigh(&S512, 'L').unwrap()")
add("linalg", "eigvalsh 256", 256, "np.linalg.eigvalsh(S256)", "linalg::eigvalsh(&S256, 'L').unwrap()")
add("linalg", "qr 64", 64, "np.linalg.qr(A64)", "linalg::qr(&A64, linalg::QrMode::Reduced).unwrap()")
add("linalg", "qr 512", 512, "np.linalg.qr(A512)", "linalg::qr(&A512, linalg::QrMode::Reduced).unwrap()")
add("linalg", "cholesky 64", 64, "np.linalg.cholesky(S64)", "linalg::cholesky(&S64, false).unwrap()")
add("linalg", "cholesky 512", 512, "np.linalg.cholesky(S512)", "linalg::cholesky(&S512, false).unwrap()")
add("linalg", "lstsq 1000x100", 1000, "np.linalg.lstsq(T1000, v3, rcond=None)", "linalg::lstsq(&T1000, &v3, None).unwrap()")
add("linalg", "pinv 64", 64, "np.linalg.pinv(A64)", "linalg::pinv(&A64, None, false).unwrap()")
add("linalg", "pinv 256", 256, "np.linalg.pinv(A256)", "linalg::pinv(&A256, None, false).unwrap()")
add("linalg", "matrix_rank 128", 128, "np.linalg.matrix_rank(A128)", "linalg::matrix_rank(&A128, None, false).unwrap()")
add("linalg", "norm 1000", 1000, "np.linalg.norm(v3)", "linalg::norm(&v3, None, None, false).unwrap()")
add("linalg", "norm 100000", 100_000, "np.linalg.norm(v5)", "linalg::norm(&v5, None, None, false).unwrap()")
add("linalg", "norm matrix 256x256", 65_536, "np.linalg.norm(A256)", "linalg::norm(&A256, None, None, false).unwrap()")
add("linalg", "norm matrix 1-norm 1000x1000", 1_000_000, "np.linalg.norm(M1k, 1)", "linalg::norm(&M1k, Some(NormOrd::P(1.0)), None, false).unwrap()")
add("linalg", "norm matrix 2-norm 256x256", 256, "np.linalg.norm(A256, 2)", "linalg::norm(&A256, Some(NormOrd::P(2.0)), None, false).unwrap()")
add("linalg", "einsum i,i-> 1000000", 1_000_000, "np.einsum('i,i->', v6, v6)", "einsum(\"i,i->\", &[&v6, &v6]).unwrap()")
add("linalg", "einsum ij->j 1000x1000", 1_000_000, "np.einsum('ij->j', M1k)", "einsum(\"ij->j\", &[&M1k]).unwrap()")
add("linalg", "einsum ij,j->i 1000x1000", 1_000_000, "np.einsum('ij,j->i', M1k, v3)", "einsum(\"ij,j->i\", &[&M1k, &v3]).unwrap()")
add("linalg", "einsum i,j->ij 1000", 1_000_000, "np.einsum('i,j->ij', v3, v3)", "einsum(\"i,j->ij\", &[&v3, &v3]).unwrap()")
add("linalg", "einsum ij,jk->ik 256", 256, "np.einsum('ij,jk->ik', A256, A256)", "einsum(\"ij,jk->ik\", &[&A256, &A256]).unwrap()")

# --- fft
FFT = "None, -1, fft::Norm::Backward"
add("fft", "fft 100000", 100_000, "np.fft.fft(v5)", f"fft::fft(&v5, {FFT}).unwrap()")
add("fft", "fft prime 10007", 10_007, "np.fft.fft(w10007)", f"fft::fft(&w10007, {FFT}).unwrap()")
add("fft", "ifft 1024", 1024, "np.fft.ifft(w1k)", f"fft::ifft(&w1k, {FFT}).unwrap()")
add("fft", "ifft 65536", 65_536, "np.fft.ifft(w64k)", f"fft::ifft(&w64k, {FFT}).unwrap()")
add("fft", "fft c128 1024", 1024, "np.fft.fft(zf1k)", f"fft::fft(&zf1k, {FFT}).unwrap()")
add("fft", "fft c128 65536", 65_536, "np.fft.fft(zf64k)", f"fft::fft(&zf64k, {FFT}).unwrap()")
add("fft", "fft c128 1048576", 1_048_576, "np.fft.fft(z7)", f"fft::fft(&z7, {FFT}).unwrap()")
add("fft", "ifft c128 1048576", 1_048_576, "np.fft.ifft(z7)", f"fft::ifft(&z7, {FFT}).unwrap()")
add("fft", "rfft 1024", 1024, "np.fft.rfft(w1k)", f"fft::rfft(&w1k, {FFT}).unwrap()")
add("fft", "rfft 65536", 65_536, "np.fft.rfft(w64k)", f"fft::rfft(&w64k, {FFT}).unwrap()")
add("fft", "rfft 100000", 100_000, "np.fft.rfft(v5)", f"fft::rfft(&v5, {FFT}).unwrap()")
add("fft", "irfft 65536", 65_536, "np.fft.irfft(rf64k)", f"fft::irfft(&rf64k, {FFT}).unwrap()")
add("fft", "irfft 1048576", 1_048_576, "np.fft.irfft(rf1m)", f"fft::irfft(&rf1m, {FFT}).unwrap()")
add("fft", "fft axis0 256x256", 65_536, "np.fft.fft(A256, axis=0)", "fft::fft(&A256, None, 0, fft::Norm::Backward).unwrap()")
add("fft", "fft axis1 256x256", 65_536, "np.fft.fft(A256, axis=1)", "fft::fft(&A256, None, 1, fft::Norm::Backward).unwrap()")
add("fft", "fft2 64x64", 4096, "np.fft.fft2(A64)", "fft::fft2(&A64, None, None, fft::Norm::Backward).unwrap()")
add("fft", "fft2 1000x1000", 1_000_000, "np.fft.fft2(M1k)", "fft::fft2(&M1k, None, None, fft::Norm::Backward).unwrap()")
add("fft", "ifft2 256x256", 65_536, "np.fft.ifft2(A256)", "fft::ifft2(&A256, None, None, fft::Norm::Backward).unwrap()")
add("fft", "rfft2 256x256", 65_536, "np.fft.rfft2(A256)", "fft::rfft2(&A256, None, None, fft::Norm::Backward).unwrap()")
add("fft", "rfft2 1024x1024", 1_048_576, "np.fft.rfft2(A1024)", "fft::rfft2(&A1024, None, None, fft::Norm::Backward).unwrap()")
add("fft", "fftn 32x32x32", 32_768, "np.fft.fftn(cube32)", "fft::fftn(&cube32, None, None, fft::Norm::Backward).unwrap()")
add("fft", "fftn 64x64x64", 262_144, "np.fft.fftn(cube64)", "fft::fftn(&cube64, None, None, fft::Norm::Backward).unwrap()")
add("fft", "rfftn 64x64x64", 262_144, "np.fft.rfftn(cube64)", "fft::rfftn(&cube64, None, None, fft::Norm::Backward).unwrap()")
add("fft", "fftfreq 1000000", 1_000_000, "np.fft.fftfreq(1000000)", "fft::fftfreq(1_000_000, 1.0).unwrap()")
add("fft", "rfftfreq 1000000", 1_000_000, "np.fft.rfftfreq(1000000)", "fft::rfftfreq(1_000_000, 1.0).unwrap()")
add("fft", "fftshift 1000000", 1_000_000, "np.fft.fftshift(v6)", "fft::fftshift(&v6, None).unwrap()")
add("fft", "fftshift 1000x1000", 1_000_000, "np.fft.fftshift(M1k)", "fft::fftshift(&M1k, None).unwrap()")

# --- statistics
add("statistics", "median 1000", 1000, "np.median(v3)", "median(&v3, None).unwrap()")
add("statistics", "median 100000", 100_000, "np.median(v5)", "median(&v5, None).unwrap()")
add("statistics", "percentile 1000", 1000, "np.percentile(v3, 90)", "percentile(&v3, &q90, None, QuantileMethod::Linear).unwrap()")
add("statistics", "percentile 100000", 100_000, "np.percentile(v5, 90)", "percentile(&v5, &q90, None, QuantileMethod::Linear).unwrap()")
add("statistics", "quantile 3 levels 1000000", 1_000_000, "np.quantile(v6, qs3)", "quantile(&v6, &qs3, None, QuantileMethod::Linear).unwrap()")
add("statistics", "histogram 1000 100 bins", 1000, "np.histogram(v3, bins=100)", "histogram(&v3, &Bins::Count(100), None).unwrap()")
add("statistics", "histogram 100000 100 bins", 100_000, "np.histogram(v5, bins=100)", "histogram(&v5, &Bins::Count(100), None).unwrap()")
add("statistics", "histogram 1000000 1000 bins", 1_000_000, "np.histogram(v6, bins=1000)", "histogram(&v6, &Bins::Count(1000), None).unwrap()")
add("statistics", "histogram weighted 1000000 100 bins", 1_000_000, "np.histogram(v6, bins=100, weights=u6)",
    "histogram_weighted(&v6, &Bins::Count(100), None, false, Some(&u6)).unwrap()")
add("statistics", "histogram2d 100000 50x50 bins", 100_000, "np.histogram2d(v5, u5, bins=(50, 50))",
    "histogram2d(&v5, &u5, (Bins::Count(50), Bins::Count(50)), None, false, None).unwrap()")
add("statistics", "digitize 100000 into 100 bins", 100_000, "np.digitize(v5, b101)", "digitize(&v5, &b101, false).unwrap()")
add("statistics", "digitize 1000000 into 100 bins", 1_000_000, "np.digitize(v6, b101)", "digitize(&v6, &b101, false).unwrap()")
add("statistics", "bincount 100000", 100_000, "np.bincount(i5)", "bincount(&i5, 0).unwrap()")
add("statistics", "bincount weighted 1000000", 1_000_000, "np.bincount(i6, weights=u6)", "bincount_weighted(&i6, &u6, 0).unwrap()")
add("statistics", "cov 10x10000", 100_000, "np.cov(R10)", "cov(&R10, None, true, false, None, None, None).unwrap()")
add("statistics", "corrcoef 10x10000", 100_000, "np.corrcoef(R10)", "corrcoef(&R10, None, true).unwrap()")
add("statistics", "cov two vectors 100000", 100_000, "np.cov(v5, u5)", "cov(&v5, Some(&u5), true, false, None, None, None).unwrap()")
add("statistics", "corrcoef two vectors 100000", 100_000, "np.corrcoef(v5, u5)", "corrcoef(&v5, Some(&u5), true).unwrap()")

# --- numerics: convolution, interpolation, integration
add("numerics", "convolve 100000 x 6 full", 100_000, "np.convolve(v5, c5, mode='full')", "convolve(&v5, &c5, ConvolveMode::Full).unwrap()")
add("numerics", "convolve 100000 x 101 same", 100_000, "np.convolve(v5, k101, mode='same')", "convolve(&v5, &k101, ConvolveMode::Same).unwrap()")
add("numerics", "convolve 10000 x 10000 full", 10_000, "np.convolve(x4, y4, mode='full')", "convolve(&x4, &y4, ConvolveMode::Full).unwrap()")
add("numerics", "correlate 100000 x 101 same", 100_000, "np.correlate(v5, k101, mode='same')", "correlate(&v5, &k101, ConvolveMode::Same).unwrap()")
add("numerics", "correlate 100000 x 101 valid", 100_000, "np.correlate(v5, k101, mode='valid')", "correlate(&v5, &k101, ConvolveMode::Valid).unwrap()")
add("numerics", "interp 100000 in 1000", 100_000, "np.interp(v5, xg, v3)", "interp(&v5, &xg, &v3, None, None).unwrap()")
add("numerics", "trapezoid 1000000", 1_000_000, "np.trapezoid(v6)", "trapezoid(&v6, None, 1.0, -1).unwrap()")

# --- windows
for n in (100_000, 1_000_000):
    for nm in ("hamming", "hanning", "blackman", "bartlett"):
        add("windows", f"{nm} {n}", n, f"np.{nm}({n})", f"{nm}({n})")
    add("windows", f"kaiser {n}", n, f"np.kaiser({n}, 8.6)", f"kaiser({n}, 8.6)")

# --- random
G = [
    ("normal", "rng.normal(1.0, 2.0, {n})", "rng.normal(1.0, 2.0, &[{n}]).unwrap()"),
    ("uniform", "rng.uniform(-1.0, 1.0, {n})", "rng.uniform(-1.0, 1.0, &[{n}]).unwrap()"),
    ("standard_exponential", "rng.standard_exponential({n})", "rng.standard_exponential(&[{n}])"),
    ("exponential", "rng.exponential(2.0, {n})", "rng.exponential(2.0, &[{n}]).unwrap()"),
    ("gamma", "rng.gamma(2.0, 1.5, {n})", "rng.gamma(2.0, 1.5, &[{n}]).unwrap()"),
    ("beta", "rng.beta(2.0, 5.0, {n})", "rng.beta(2.0, 5.0, &[{n}]).unwrap()"),
    ("lognormal", "rng.lognormal(0.0, 1.0, {n})", "rng.lognormal(0.0, 1.0, &[{n}]).unwrap()"),
    ("poisson lam 5", "rng.poisson(5.0, {n})", "rng.poisson(5.0, &[{n}]).unwrap()"),
    ("poisson lam 100", "rng.poisson(100.0, {n})", "rng.poisson(100.0, &[{n}]).unwrap()"),
    ("binomial n 10", "rng.binomial(10, 0.3, {n})", "rng.binomial(10, 0.3, &[{n}]).unwrap()"),
    ("binomial n 1000", "rng.binomial(1000, 0.5, {n})", "rng.binomial(1000, 0.5, &[{n}]).unwrap()"),
    ("integers", "rng.integers(0, 1000, {n})", "rng.integers::<i64>(0, 1000, &[{n}], false).unwrap()"),
    ("standard_normal", "rng.standard_normal({n})", "rng.standard_normal(&[{n}])"),
    ("random", "rng.random({n})", "rng.random(&[{n}])"),
]
for n in (1000, 100_000):
    for name, py, rs_ in G:
        add("random", f"default_rng {name} {n}", n, py.replace("{n}", str(n)), rs_.replace("{n}", str(n)))
for name, py, rs_ in G[0:12] + [
    ("chisquare", "rng.chisquare(3.0, {n})", "rng.chisquare(3.0, &[{n}]).unwrap()"),
    ("laplace", "rng.laplace(0.0, 1.0, {n})", "rng.laplace(0.0, 1.0, &[{n}]).unwrap()"),
    ("gumbel", "rng.gumbel(0.0, 1.0, {n})", "rng.gumbel(0.0, 1.0, &[{n}]).unwrap()"),
    ("logistic", "rng.logistic(0.0, 1.0, {n})", "rng.logistic(0.0, 1.0, &[{n}]).unwrap()"),
    ("weibull", "rng.weibull(1.5, {n})", "rng.weibull(1.5, &[{n}]).unwrap()"),
    ("standard_cauchy", "rng.standard_cauchy({n})", "rng.standard_cauchy(&[{n}])"),
    ("standard_t", "rng.standard_t(5.0, {n})", "rng.standard_t(5.0, &[{n}]).unwrap()"),
    ("standard_gamma", "rng.standard_gamma(0.5, {n})", "rng.standard_gamma(0.5, &[{n}]).unwrap()"),
    ("geometric", "rng.geometric(0.2, {n})", "rng.geometric(0.2, &[{n}]).unwrap()"),
    ("negative_binomial", "rng.negative_binomial(5.0, 0.5, {n})", "rng.negative_binomial(5.0, 0.5, &[{n}]).unwrap()"),
    ("hypergeometric", "rng.hypergeometric(100, 200, 50, {n})", "rng.hypergeometric(100, 200, 50, &[{n}]).unwrap()"),
    ("rayleigh", "rng.rayleigh(1.0, {n})", "rng.rayleigh(1.0, &[{n}]).unwrap()"),
    ("pareto", "rng.pareto(3.0, {n})", "rng.pareto(3.0, &[{n}]).unwrap()"),
]:
    add("random", f"default_rng {name} 1000000", 1_000_000, py.replace("{n}", "1000000"), rs_.replace("{n}", "1_000_000"))
add("random", "default_rng random float32 1000000", 1_000_000, "rng.random(1000000, dtype=np.float32)", "rng.random_f32(&[1_000_000])")
add("random", "default_rng standard_normal float32 1000000", 1_000_000, "rng.standard_normal(1000000, dtype=np.float32)",
    "rng.standard_normal_f32(&[1_000_000])")
add("random", "default_rng choice with replacement 100000 of 1000", 100_000, "rng.choice(1000, 100000)",
    "rng.choice_indices(1000, &[100_000], true, None, true).unwrap()")
add("random", "default_rng choice weighted 100000 of 100", 100_000, "rng.choice(100, 100000, p=pr100)",
    "rng.choice_indices(100, &[100_000], true, Some(pr100.as_slice()), true).unwrap()")
add("random", "default_rng choice without replacement 1000 of 1000000", 1000, "rng.choice(1000000, 1000, replace=False)",
    "rng.choice_indices(1_000_000, &[1000], false, None, true).unwrap()")
add("random", "default_rng permutation 1000000", 1_000_000, "rng.permutation(1_000_000)", "rng.permutation(1_000_000)")
add("random", "default_rng shuffle 100000", 100_000, "rng.shuffle(sh5)", "rng.shuffle(&mut sh5v)")
add("random", "default_rng shuffle 1000000", 1_000_000, "rng.shuffle(sh6)", "rng.shuffle(&mut sh6v)")
RS = [
    ("uniform", "rs.uniform(-1.0, 1.0, 1000000)", "rs.uniform(-1.0, 1.0, &[1_000_000]).unwrap()"),
    ("normal", "rs.normal(1.0, 2.0, 1000000)", "rs.normal(1.0, 2.0, &[1_000_000]).unwrap()"),
    ("randint", "rs.randint(0, 1000, 1000000)", "rs.randint::<i64>(0, 1000, &[1_000_000]).unwrap()"),
    ("exponential", "rs.exponential(2.0, 1000000)", "rs.exponential(2.0, &[1_000_000]).unwrap()"),
    ("gamma", "rs.gamma(2.0, 1.5, 1000000)", "rs.gamma(2.0, 1.5, &[1_000_000]).unwrap()"),
    ("beta", "rs.beta(2.0, 5.0, 1000000)", "rs.beta(2.0, 5.0, &[1_000_000]).unwrap()"),
    ("poisson", "rs.poisson(5.0, 1000000)", "rs.poisson(5.0, &[1_000_000]).unwrap()"),
    ("binomial", "rs.binomial(10, 0.3, 1000000)", "rs.binomial(10, 0.3, &[1_000_000]).unwrap()"),
]
for name, py, rs_ in RS:
    add("random", f"RandomState {name} 1000000", 1_000_000, py, rs_)
add("random", "RandomState rand 1000", 1000, "rs.random_sample(1000)", "rs.random_sample(&[1000])")
add("random", "RandomState permutation 100000", 100_000, "rs.permutation(100000)", "rs.permutation(100_000)")
add("random", "RandomState shuffle 100000", 100_000, "rs.shuffle(sh5)", "rs.shuffle(&mut sh5v)")

# --- polynomial
add("polynomial", "polyval deg 5, 1000", 1000, "np.polyval(c5, v3)", "polyval(&c5, &v3)")
add("polynomial", "polyval deg 5, 100000", 100_000, "np.polyval(c5, v5)", "polyval(&c5, &v5)")
add("polynomial", "polyval deg 20, 100000", 100_000, "np.polyval(cr21, s5)", "polyval(&cr21, &s5)")
add("polynomial", "polyval deg 20, 1000000", 1_000_000, "np.polyval(cr21, s6)", "polyval(&cr21, &s6)")
add("polynomial", "polyfit deg 3, 1000", 1000, "np.polyfit(x3, y3, 3)", "polyfit(&x3, &y3, 3, None, None, None).unwrap()")
add("polynomial", "polyfit deg 10, 100000", 100_000, "np.polyfit(x5, y5, 10)", "polyfit(&x5, &y5, 10, None, None, None).unwrap()")
add("polynomial", "roots deg 20", 21, "np.roots(cr21)", "roots(&cr21).unwrap()")
add("polynomial", "roots deg 50", 51, "np.roots(cr51)", "roots(&cr51).unwrap()")
add("polynomial", "roots deg 100", 101, "np.roots(cr101)", "roots(&cr101).unwrap()")
add("polynomial", "polymul deg 100 x deg 100", 101, "np.polymul(cr101, cr101)", "polymul(&cr101, &cr101)")
add("polynomial", "polydiv deg 100 by deg 20", 101, "np.polydiv(cr101, cr21)", "polydiv(&cr101, &cr21)")
add("polynomial", "polyder deg 100", 101, "np.polyder(cr101)", "polyder(&cr101, 1).unwrap()")
add("polynomial", "polyint deg 100", 101, "np.polyint(cr101)", "polyint(&cr101, 1, None).unwrap()")
for n, tag in SIZES[1:]:
    add("polynomial", f"Polynomial call deg 5, {n}", n, T("P5(s{t})", tag), T("P5.call(&s{t})", tag))
    add("polynomial", f"Chebyshev call deg 5, {n}", n, T("C5(s{t})", tag), T("C5.call(&s{t})", tag))
add("polynomial", "Legendre call deg 5, 100000", 100_000, "L5(s5)", "L5.call(&s5)")
add("polynomial", "Hermite call deg 5, 100000", 100_000, "H5(s5)", "H5.call(&s5)")
add("polynomial", "polynomial.polyval deg 20, 100000", 100_000, "np.polynomial.polynomial.polyval(s5, cr21)",
    "polynomial::polynomial::polyval(&s5, &cr21v).unwrap()")
add("polynomial", "chebval deg 20, 100000", 100_000, "np.polynomial.chebyshev.chebval(s5, cr21)", "polynomial::chebyshev::chebval(&s5, &cr21v).unwrap()")
add("polynomial", "legval deg 20, 100000", 100_000, "np.polynomial.legendre.legval(s5, cr21)", "polynomial::legendre::legval(&s5, &cr21v).unwrap()")
add("polynomial", "hermval deg 20, 100000", 100_000, "np.polynomial.hermite.hermval(s5, cr21)", "polynomial::hermite::hermval(&s5, &cr21v).unwrap()")
add("polynomial", "polynomial.polyvander deg 10, 100000", 100_000, "np.polynomial.polynomial.polyvander(s5, 10)",
    "polynomial::polynomial::polyvander(&s5, 10).unwrap()")
add("polynomial", "chebvander deg 10, 100000", 100_000, "np.polynomial.chebyshev.chebvander(s5, 10)", "polynomial::chebyshev::chebvander(&s5, 10).unwrap()")
add("polynomial", "polynomial.polyfit deg 5, 10000", 10_000, "np.polynomial.polynomial.polyfit(x4, y4, 5)",
    "polynomial::polynomial::polyfit(&x4v, &y4v, 5, None, None).unwrap()")
add("polynomial", "chebfit deg 5, 10000", 10_000, "np.polynomial.chebyshev.chebfit(x4, y4, 5)",
    "polynomial::chebyshev::chebfit(&x4v, &y4v, 5, None, None).unwrap()")
add("polynomial", "chebfit deg 10, 1000", 1000, "np.polynomial.chebyshev.chebfit(x3, y3, 10)",
    "polynomial::chebyshev::chebfit(&x3v, &y3v, 10, None, None).unwrap()")

# --- masked arrays
for n, M in ((100_000, "ma5"),):
    add("ma", f"sum {n} masked", n, f"{M}.sum()", f"{M}.sum(None).unwrap()")
    add("ma", f"mean {n} masked", n, f"{M}.mean()", f"{M}.mean(None).unwrap()")
    add("ma", f"add {n} masked", n, f"{M} + {M}", f"(&{M} + &{M}).unwrap()")
    add("ma", f"sqrt {n} masked", n, f"np.ma.sqrt({M})", f"ma::sqrt(&{M}).unwrap()")
    add("ma", f"var {n} masked", n, f"{M}.var()", f"{M}.var(None, 0).unwrap()")
MA = [
    ("multiply", "ma6 * ma6", "(&ma6 * &ma6).unwrap()"),
    ("subtract", "ma6 - ma6", "(&ma6 - &ma6).unwrap()"),
    ("log", "np.ma.log(ma6)", "ma::log(&ma6).unwrap()"),
    ("exp", "np.ma.exp(ma6)", "ma::exp(&ma6).unwrap()"),
    ("sin", "np.ma.sin(ma6)", "ma::sin(&ma6).unwrap()"),
    ("absolute", "np.ma.absolute(ma6)", "ma::absolute(&ma6).unwrap()"),
    ("floor", "np.ma.floor(ma6)", "ma::floor(&ma6).unwrap()"),
    ("maximum", "np.ma.maximum(ma6, ma6)", "ma::maximum(&ma6, &ma6).unwrap()"),
    ("greater", "np.ma.greater(ma6, ma6)", "ma::greater(&ma6, &ma6).unwrap()"),
    ("var", "ma6.var()", "ma6.var(None, 0).unwrap()"),
    ("std", "ma6.std()", "ma6.std(None, 0).unwrap()"),
    ("min", "ma6.min()", "ma6.min(None).unwrap()"),
    ("max", "ma6.max()", "ma6.max(None).unwrap()"),
    ("ptp", "ma6.ptp()", "ma6.ptp(None).unwrap()"),
    ("argmax", "ma6.argmax()", "ma6.argmax(None).unwrap()"),
    ("cumsum", "ma6.cumsum()", "ma6.cumsum(None).unwrap()"),
    ("count", "ma6.count()", "ma6.count(None).unwrap()"),
    ("compressed", "ma6.compressed()", "ma6.compressed()"),
    ("anom", "ma6.anom()", "ma6.anom(None).unwrap()"),
    ("median", "np.ma.median(ma6)", "ma6.median(None).unwrap()"),
    ("sort", "np.ma.sort(ma6)", "ma6.sort(-1, true).unwrap()"),
    ("average", "np.ma.average(ma6)", "ma::average(&ma6, None, None).unwrap()"),
    ("concatenate", "np.ma.concatenate([ma6, ma6])", "ma::concatenate(&[&ma6, &ma6], 0).unwrap()"),
]
for name, py, rs_ in MA:
    add("ma", f"{name} 1000000 masked", 1_000_000, py, rs_)
add("ma", "masked_greater 1000000", 1_000_000, "np.ma.masked_greater(v6, 3.0)", "ma::masked_greater(&v6, 3.0).unwrap()")
add("ma", "masked_invalid 1000000", 1_000_000, "np.ma.masked_invalid(nan6)", "ma::masked_invalid(&nan6).unwrap()")
add("ma", "sum axis0 1000x1000 masked", 1_000_000, "maM.sum(axis=0)", "maM.sum(Some(0)).unwrap()")
add("ma", "mean axis1 1000x1000 masked", 1_000_000, "maM.mean(axis=1)", "maM.mean(Some(1)).unwrap()")
add("ma", "std axis0 1000x1000 masked", 1_000_000, "maM.std(axis=0)", "maM.std(Some(0), 0).unwrap()")

# --- strings
STR = [
    ("lower", "np.strings.lower({w})", "{w}p.lower()"),
    ("capitalize", "np.strings.capitalize({w})", "{w}p.capitalize()"),
    ("title", "np.strings.title({w})", "{w}p.title()"),
    ("swapcase", "np.strings.swapcase({w})", "{w}p.swapcase()"),
    ("lstrip", "np.strings.lstrip({w})", "{w}p.lstrip(None)"),
    ("rstrip", "np.strings.rstrip({w})", "{w}p.rstrip(None)"),
    ("ljust", "np.strings.ljust({w}, 12, '*')", "{w}p.ljust(12, \"*\").unwrap()"),
    ("rjust", "np.strings.rjust({w}, 12, '*')", "{w}p.rjust(12, \"*\").unwrap()"),
    ("zfill", "np.strings.zfill({w}, 12)", "{w}p.zfill(12)"),
    ("multiply", "np.strings.multiply({w}, 3)", "{w}p.multiply(3)"),
    ("str_len", "np.strings.str_len({w})", "{w}p.str_len()"),
    ("isdigit", "np.strings.isdigit({w})", "{w}p.isdigit()"),
    ("isalnum", "np.strings.isalnum({w})", "{w}p.isalnum()"),
    ("isupper", "np.strings.isupper({w})", "{w}p.isupper()"),
    ("islower", "np.strings.islower({w})", "{w}p.islower()"),
    ("endswith", "np.strings.endswith({w}, '7')", "{w}p.endswith(\"7\")"),
    ("rfind", "np.strings.rfind({w}, 'y')", "{w}p.rfind(\"y\", 0, None)"),
    ("equal", "np.strings.equal({w}, {w})", "{w}p.equal(&{w}p).unwrap()"),
    ("not_equal", "np.strings.not_equal({w}, {w})", "{w}p.not_equal(&{w}p).unwrap()"),
    ("less", "np.strings.less({w}, {w})", "{w}p.less(&{w}p).unwrap()"),
    ("greater_equal", "np.strings.greater_equal({w}, {w})", "{w}p.greater_equal(&{w}p).unwrap()"),
]
for name, py, rs_ in STR:
    add("strings", f"strings.{name} 100000", 100_000, py.replace("{w}", "words5"), rs_.replace("{w}", "words5"))
for name, py, rs_ in STR[:3] + [("find", "np.strings.find({w}, 'ab')", "{w}p.find(\"ab\", 0, None)"),
                               ("add", "np.strings.add({w}, {w})", "{w}p.add(&{w}p).unwrap()"),
                               ("replace", "np.strings.replace({w}, 'Xy', 'Z')", "{w}p.replace(\"Xy\", \"Z\", -1)"),
                               ("upper", "np.strings.upper({w})", "{w}p.upper()"),
                               ("startswith", "np.strings.startswith({w}, 'ab')", "{w}p.startswith(\"ab\")")]:
    add("strings", f"strings.{name} 1000", 1000, py.replace("{w}", "words3"), rs_.replace("{w}", "words3"))

# --- datetime64 / timedelta64 (73049 days: 1900-01-01 .. 2099-12-31)
ND = 73_049
add("datetime", "datetime64 + timedelta64", ND, "dt73 + td73", "dt73.add(&td73).unwrap()")
add("datetime", "datetime64 - datetime64", ND, "dt73 - dt73", "dt73.sub(&dt73).unwrap()")
add("datetime", "datetime64 - timedelta64", ND, "dt73 - td73", "dt73.sub_timedelta(&td73).unwrap()")
add("datetime", "datetime64 less", ND, "dt73 < dt73", "dt73.less(&dt73).unwrap()")
add("datetime", "datetime64 astype M", ND, "dt73.astype('datetime64[M]')", "dt73.astype(Unit::Month).unwrap()")
add("datetime", "timedelta64 add", ND, "td73 + td73", "td73.add(&td73).unwrap()")
add("datetime", "timedelta64 abs", ND, "np.abs(td73)", "td73.abs()")
add("datetime", "timedelta64 floor_divide", ND, "td73 // 7", "td73.floor_divide(&seven).unwrap()")
add("datetime", "is_busday", ND, "np.is_busday(dt73)", "num_rs::datetime::is_busday(&dt73, &cal).unwrap()")

assert len({c[1] for c in C}) == len(C), "case names must be unique"

# ----------------------------------------------------------------------------------------------------------- python

PY_HEAD = '''#!/usr/bin/env python3
"""The NumPy side of the catalog: times the cases of benches/catalog.rs (generated by tools/gen_catalog.py - do not edit) on
the same inputs and writes `case<TAB>group<TAB>size<TAB>numpy_ns` (nanoseconds per call, the median of the samples).

    python3 benches/catalog.py [--filter a/b/c] [--out catalog_numpy.tsv]
"""
import argparse
import sys
import time

import numpy as np

SAMPLES = 9
TARGET_NS = 2_000_000  # a sample runs the case for at least this long


def vector(n):
    return ((np.arange(n) * 7) % 13).astype(float) - 6.0


def matrix(n):
    i, j = np.indices((n, n))
    base = ((i * 31 + j * 17) % 23) / 23.0 - 0.5
    return np.where(i == j, base + n, base)


def sym(n):
    m = matrix(n)
    return m + m.T


v3, v5, v6, v7 = vector(1000), vector(100_000), vector(1_000_000), vector(1 << 20)
u3, u5, u6 = v3 + 10.0, v5 + 10.0, v6 + 10.0
s3, s5, s6 = v3 / 10.0, v5 / 10.0, v6 / 10.0
i5 = (np.arange(100_000) * 7919) % 1000
i6 = (np.arange(1_000_000) * 7919) % 1000
sorted6 = np.sort(v6)
r6 = ((np.arange(1_000_000, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(4294967296)).astype(float) / 4294967296.0
A64, A128, A256, A512 = matrix(64), matrix(128), matrix(256), matrix(512)
S128, S256 = sym(128), sym(256)
b128, b512 = vector(128), vector(512)
T200 = matrix(200)[:, :50].copy()
bT = vector(200)
M1k = matrix(1000)
nan6 = v6.copy()
nan6[::10] = np.nan
mk6 = (np.arange(1_000_000) % 7) == 0
hundred = 100.0
R100 = (matrix(1000)[:100, :].copy() if False else np.tile(matrix(100), (1, 100)) + np.arange(10_000).reshape(1, -1) % 5)
idx5 = (np.arange(100_000) * 31) % 1_000_000
c5 = np.array([0.5, -1.0, 2.0, 0.25, -0.75, 1.0])
x4 = np.linspace(-1.0, 1.0, 10_000)
y4 = np.sin(3.0 * x4) + 0.1 * np.cos(17.0 * x4)
words5 = np.array([("ab" if k % 3 == 0 else "Xy") + str(k % 97) for k in range(100_000)])
ma6 = np.ma.array(v6, mask=mk6)
rng = np.random.default_rng(1)
rs = np.random.RandomState(1)

# ---- widened: more inputs
i3 = (np.arange(1000) * 7919) % 1000
p3, p5, p6 = i3 + 1, i5 + 1, i6 + 1
q3, q5, q6 = 1.0 + v3 / 1000.0, 1.0 + v5 / 1000.0, 1.0 + v6 / 1000.0
f3, f5, f6 = v3.astype(np.float32), v5.astype(np.float32), v6.astype(np.float32)
uf5, uf6 = u5.astype(np.float32), u6.astype(np.float32)
sf5, sf6 = s5.astype(np.float32), s6.astype(np.float32)


def mask_a(n):
    return (np.arange(n) % 3) == 0


def mask_b(n):
    return (np.arange(n) % 5) < 2


ba3, ba5, ba6 = mask_a(1000), mask_a(100_000), mask_a(1_000_000)
bb3, bb5, bb6 = mask_b(1000), mask_b(100_000), mask_b(1_000_000)


def nanvec(n):
    x = vector(n)
    x[::10] = np.nan
    return x


nan3, nan5 = nanvec(1000), nanvec(100_000)


def cvec(n):
    re = vector(n)
    return re + 1j * (re / 10.0)


z5, z6 = cvec(100_000), cvec(1_000_000)
zf1k, zf64k, z7 = cvec(1024), cvec(65536), cvec(1 << 20)
three = 3
mhundred = -100.0
A32, A1024 = matrix(32), matrix(1024)
S64, S512 = sym(64), sym(512)
b64, b256, b1024 = vector(64), vector(256), vector(1024)
T1000 = M1k[:, :100].copy()
F256 = A256.astype(np.float32)
sorted5 = np.sort(v5)
rev6 = sorted6[::-1].copy()
k5 = (np.arange(100_000) * 104729) % 1500
xg = np.linspace(-6.0, 6.0, 1000)
b101 = np.linspace(-6.0, 6.0, 101)
qs3 = np.array([0.1, 0.5, 0.9])
k101 = vector(101)
R10 = R100[:10].copy()
w1k, w64k = v5[:1024].copy(), v5[:65536].copy()
rf64k, rf1m = np.fft.rfft(w64k), np.fft.rfft(v7)
cube32 = v5[:32768].reshape(32, 32, 32).copy()
cube64 = v7[:262144].reshape(64, 64, 64).copy()
nanM = M1k.copy()
nanM.reshape(-1)[::10] = np.nan
ix256 = np.argsort(A256, axis=1)
cr21, cr51, cr101 = [((np.arange(n) * 5) % 11).astype(float) - 4.5 for n in (21, 51, 101)]
x3 = np.linspace(-1.0, 1.0, 1000)
y3 = np.sin(3.0 * x3) + 0.1 * np.cos(17.0 * x3)
x5 = np.linspace(-1.0, 1.0, 100_000)
y5 = np.sin(3.0 * x5) + 0.1 * np.cos(17.0 * x5)
P5 = np.polynomial.Polynomial(c5)
C5 = np.polynomial.Chebyshev(c5)
L5 = np.polynomial.Legendre(c5)
H5 = np.polynomial.Hermite(c5)
words3 = words5[:1000].copy()
mk5 = (np.arange(100_000) % 7) == 0
ma5 = np.ma.array(v5, mask=mk5)
maM = np.ma.array(M1k, mask=mk6.reshape(1000, 1000))
pr100 = np.arange(1, 101) / 5050.0
idx1k = idx5 % 1000
w10007 = v5[:10007].copy()
seven = 7
sh5 = np.arange(100_000, dtype=np.int64)
sh6 = np.arange(1_000_000, dtype=np.int64)
dt73 = np.arange('1900-01-01', '2100-01-01', dtype='datetime64[D]')
td73 = ((np.arange(len(dt73)) * 13) % 1000).astype('timedelta64[D]')
'''

PY_TAIL = '''

def median_ns(fn):
    fn()
    t0 = time.perf_counter_ns()
    fn()
    est = max(time.perf_counter_ns() - t0, 1)
    iters = max(1, min(1000, TARGET_NS // est))
    samples = []
    for _ in range(SAMPLES):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter_ns() - t0) / iters)
    return sorted(samples)[len(samples) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()
    wanted = [f for f in args.filter.split("/") if f]
    out = sys.stdout if args.out == "-" else open(args.out, "w")
    for group, name, size, fn in CASES:
        if wanted and not any(w in name or w == group for w in wanted):
            continue
        try:
            ns = median_ns(fn)
            out.write(f"{name}\\t{group}\\t{size}\\t{ns:.1f}\\n")
        except Exception as e:  # noqa: BLE001 - a case that NumPy cannot run is reported, not fatal
            out.write(f"{name}\\t{group}\\t{size}\\tfailed: {type(e).__name__}\\n")
        out.flush()


if __name__ == "__main__":
    main()
'''

with open(os.path.join(HERE, "..", "benches", "catalog.py"), "w") as f:
    f.write(PY_HEAD)
    f.write("\nCASES = [\n")
    for group, name, size, py, rs_ in C:
        f.write(f"    ({group!r}, {name!r}, {size}, lambda: {py}),\n")
    f.write("]\n")
    f.write(PY_TAIL)

# ------------------------------------------------------------------------------------------------------------ rust

RS_HEAD = '''//! The Rust side of the catalog: times the cases of benches/catalog.py (generated by tools/gen_catalog.py - do not edit) on
//! the same inputs and writes `case<TAB>group<TAB>size<TAB>rust_ns` (nanoseconds per call, the median of the samples).
//!
//! `cargo bench -p scirust-num --bench catalog -- [--filter a/b/c] [--out catalog_rust.tsv]`

#![allow(non_snake_case, unused_variables, clippy::all)]

use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use num_core::Complex;
use num_rs::datetime::{BusDayCalendar, Unit, arange_datetime, timedelta64};
use num_rs::fft;
use num_rs::linalg::NormOrd;
use num_rs::ma;
use num_rs::polynomial::{self, Kind, Series};
use num_rs::prelude::*;
use num_rs::random::{RandomState, default_rng};
use num_rs::strings;
use num_rs::{Axes, BitOrder, ConvolveMode, PadMode, QuantileMethod, einsum, linalg};

const SAMPLES: usize = 9;
const TARGET_NS: f64 = 2_000_000.0;

fn vector(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n], |ix| ((ix[0] * 7) % 13) as f64 - 6.0)
}

fn matrix(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n, n], |ix| {
        let (i, j) = (ix[0], ix[1]);
        let base = ((i * 31 + j * 17) % 23) as f64 / 23.0 - 0.5;
        if i == j { base + n as f64 } else { base }
    })
}

fn sym(n: usize) -> NdArray<f64> {
    let m = matrix(n);
    &m + &m.t()
}

fn sqrt_f(x: &NdArray<f64>) -> NdArray<f64> {
    x.map(|v| v.sqrt())
}

fn sqrt_f32(x: &NdArray<f32>) -> NdArray<f32> {
    x.map(|v| v.sqrt())
}

fn mask_a(n: usize) -> NdArray<bool> {
    NdArray::from_fn(&[n], |ix| ix[0] % 3 == 0)
}

fn mask_b(n: usize) -> NdArray<bool> {
    NdArray::from_fn(&[n], |ix| ix[0] % 5 < 2)
}

fn nanvec(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n], |ix| if ix[0] % 10 == 0 { f64::NAN } else { ((ix[0] * 7) % 13) as f64 - 6.0 })
}

fn cvec(n: usize) -> NdArray<Complex<f64>> {
    NdArray::from_fn(&[n], |ix| {
        let re = ((ix[0] * 7) % 13) as f64 - 6.0;
        Complex::new(re, re / 10.0)
    })
}

fn polycoef(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n], |ix| ((ix[0] * 5) % 11) as f64 - 4.5)
}

fn median_ns(mut f: impl FnMut()) -> f64 {
    f();
    let t0 = Instant::now();
    f();
    let est = (t0.elapsed().as_nanos() as f64).max(1.0);
    let iters = ((TARGET_NS / est) as usize).clamp(1, 1000);
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[SAMPLES / 2]
}

fn main() {
    let mut filter = String::new();
    let mut out_path = String::from("-");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--filter" => filter = args.next().unwrap_or_default(),
            "--out" => out_path = args.next().unwrap_or_default(),
            _ => {}
        }
    }
    let wanted: Vec<&str> = filter.split('/').filter(|s| !s.is_empty()).collect();
    let mut out: Box<dyn Write> = if out_path == "-" {
        Box::new(std::io::stdout())
    } else {
        Box::new(std::fs::File::create(&out_path).expect("cannot create the output file"))
    };
    let selected = |name: &str, group: &str| wanted.is_empty() || wanted.iter().any(|w| name.contains(w) || *w == group);

    let (v3, v5, v6, v7) = (vector(1000), vector(100_000), vector(1_000_000), vector(1 << 20));
    let (u3, u5, u6) = (v3.map(|v| v + 10.0), v5.map(|v| v + 10.0), v6.map(|v| v + 10.0));
    let (s3, s5, s6) = (v3.map(|v| v / 10.0), v5.map(|v| v / 10.0), v6.map(|v| v / 10.0));
    let i5 = NdArray::from_fn(&[100_000], |ix| ((ix[0] * 7919) % 1000) as i64);
    let i6 = NdArray::from_fn(&[1_000_000], |ix| ((ix[0] * 7919) % 1000) as i64);
    let sorted6 = v6.sorted(0).unwrap();
    let r6 = NdArray::from_fn(&[1_000_000], |ix| ((ix[0] as u64 * 2_654_435_761) % 4_294_967_296) as f64 / 4_294_967_296.0);
    let (A64, A128, A256, A512) = (matrix(64), matrix(128), matrix(256), matrix(512));
    let (S128, S256) = (sym(128), sym(256));
    let (b128, b512) = (vector(128), vector(512));
    let T200 = matrix(200).slice(&[Idx::all(), Idx::range(0, 50)]).unwrap().copy();
    let bT = vector(200);
    let M1k = matrix(1000);
    let nan6 = NdArray::from_fn(&[1_000_000], |ix| if ix[0] % 10 == 0 { f64::NAN } else { ((ix[0] * 7) % 13) as f64 - 6.0 });
    let mk6: Vec<bool> = (0..1_000_000).map(|i| i % 7 == 0).collect();
    let q90 = NdArray::from_vec(vec![90.0], &[]).unwrap();
    let hundred = NdArray::from_vec(vec![100.0], &[]).unwrap();
    let zero = NdArray::from_vec(vec![0.0], &[]).unwrap();
    let half_pow = NdArray::from_vec(vec![2.5], &[]).unwrap();
    let R100 = NdArray::from_fn(&[100, 10_000], |ix| {
        let (i, j) = (ix[0], ix[1]);
        let base = ((i * 31 + (j % 100) * 17) % 23) as f64 / 23.0 - 0.5;
        (if i == j % 100 { base + 100.0 } else { base }) + (j % 5) as f64
    });
    let idx5: Vec<isize> = (0..100_000).map(|i| ((i * 31) % 1_000_000) as isize).collect();
    let c5 = NdArray::from_values(vec![0.5, -1.0, 2.0, 0.25, -0.75, 1.0]);
    let x4 = NdArray::from_fn(&[10_000], |ix| -1.0 + 2.0 * ix[0] as f64 / 9_999.0);
    let y4 = x4.map(|&x| (3.0 * x).sin() + 0.1 * (17.0 * x).cos());
    let words: Vec<String> = (0..100_000).map(|k| format!("{}{}", if k % 3 == 0 { "ab" } else { "Xy" }, k % 97)).collect();
    let words5 = strings::str_array(&words);
    let words5p = strings::StringArray::from_array(&words5);
    let ma6 = ma::MaskedArray::new(v6.copy(), Some(NdArray::from_vec(mk6.clone(), &[1_000_000]).unwrap())).unwrap();
    let mut rng = default_rng(Some(1));
    let mut rs = RandomState::new(1).unwrap();

    // ---- widened: more inputs (the same formulas as catalog.py)
    let i3 = NdArray::from_fn(&[1000], |ix| ((ix[0] * 7919) % 1000) as i64);
    let (p3, p5, p6) = (i3.map(|v| v + 1), i5.map(|v| v + 1), i6.map(|v| v + 1));
    let (q3, q5, q6) = (v3.map(|v| 1.0 + v / 1000.0), v5.map(|v| 1.0 + v / 1000.0), v6.map(|v| 1.0 + v / 1000.0));
    let (f3, f5, f6) = (v3.astype::<f32>().unwrap(), v5.astype::<f32>().unwrap(), v6.astype::<f32>().unwrap());
    let (uf5, uf6) = (u5.astype::<f32>().unwrap(), u6.astype::<f32>().unwrap());
    let (sf5, sf6) = (s5.astype::<f32>().unwrap(), s6.astype::<f32>().unwrap());
    let (ba3, ba5, ba6) = (mask_a(1000), mask_a(100_000), mask_a(1_000_000));
    let (bb3, bb5, bb6) = (mask_b(1000), mask_b(100_000), mask_b(1_000_000));
    let (nan3, nan5) = (nanvec(1000), nanvec(100_000));
    let (z5, z6) = (cvec(100_000), cvec(1_000_000));
    let (zf1k, zf64k, z7) = (cvec(1024), cvec(65_536), cvec(1 << 20));
    let three = NdArray::from_vec(vec![3_i64], &[]).unwrap();
    let mhundred = NdArray::from_vec(vec![-100.0], &[]).unwrap();
    let (A32, A1024) = (matrix(32), matrix(1024));
    let (S64, S512) = (sym(64), sym(512));
    let (b64, b256, b1024) = (vector(64), vector(256), vector(1024));
    let T1000 = M1k.slice(&[Idx::all(), Idx::range(0, 100)]).unwrap().copy();
    let F256 = A256.astype::<f32>().unwrap();
    let sorted5 = v5.sorted(0).unwrap();
    let rev6 = flip(&sorted6, None).unwrap().copy();
    let k5 = NdArray::from_fn(&[100_000], |ix| ((ix[0] * 104729) % 1500) as i64);
    let xg = linspace(-6.0, 6.0, 1000, true);
    let b101 = linspace(-6.0, 6.0, 101, true);
    let qs3 = NdArray::from_values(vec![0.1, 0.5, 0.9]);
    let k101 = vector(101);
    let R10 = R100.slice(&[Idx::range(0, 10), Idx::all()]).unwrap().copy();
    let w1k = v5.slice(&[Idx::range(0, 1024)]).unwrap().copy();
    let w64k = v5.slice(&[Idx::range(0, 65_536)]).unwrap().copy();
    let rf64k = fft::rfft(&w64k, None, -1, fft::Norm::Backward).unwrap();
    let rf1m = fft::rfft(&v7, None, -1, fft::Norm::Backward).unwrap();
    let cube32 = v5.slice(&[Idx::range(0, 32_768)]).unwrap().copy().reshape(&[32, 32, 32]).unwrap().copy();
    let cube64 = v7.slice(&[Idx::range(0, 262_144)]).unwrap().copy().reshape(&[64, 64, 64]).unwrap().copy();
    let nanM = {
        let mut d = M1k.to_vec();
        for k in (0..d.len()).step_by(10) {
            d[k] = f64::NAN;
        }
        NdArray::from_vec(d, &[1000, 1000]).unwrap()
    };
    let ix256 = A256.argsort(1).unwrap();
    let (cr21, cr51, cr101) = (polycoef(21), polycoef(51), polycoef(101));
    let (cr21v, c5v) = (cr21.to_vec(), c5.to_vec());
    let x3 = linspace(-1.0, 1.0, 1000, true);
    let y3 = x3.map(|&x| (3.0 * x).sin() + 0.1 * (17.0 * x).cos());
    let x5 = linspace(-1.0, 1.0, 100_000, true);
    let y5 = x5.map(|&x| (3.0 * x).sin() + 0.1 * (17.0 * x).cos());
    let (x4v, y4v) = (x4.to_vec(), y4.to_vec());
    let (x3v, y3v) = (x3.to_vec(), y3.to_vec());
    let P5 = Series::new(Kind::Polynomial, &c5v).unwrap();
    let C5 = Series::new(Kind::Chebyshev, &c5v).unwrap();
    let L5 = Series::new(Kind::Legendre, &c5v).unwrap();
    let H5 = Series::new(Kind::Hermite, &c5v).unwrap();
    let words3p = strings::StringArray::from_strs(&words[..1000]);
    let mk5: Vec<bool> = (0..100_000).map(|i| i % 7 == 0).collect();
    let ma5 = ma::MaskedArray::new(v5.copy(), Some(NdArray::from_vec(mk5.clone(), &[100_000]).unwrap())).unwrap();
    let maM = ma::MaskedArray::new(M1k.copy(), Some(NdArray::from_vec(mk6.clone(), &[1000, 1000]).unwrap())).unwrap();
    let idx1k: Vec<isize> = idx5.iter().map(|&i| i % 1000).collect();
    let w10007 = v5.slice(&[Idx::range(0, 10_007)]).unwrap().copy();
    let seven = NdArray::from_vec(vec![7_i64], &[]).unwrap();
    let pr100: Vec<f64> = (1..=100).map(|i| i as f64 / 5050.0).collect();
    let mut sh5v: Vec<i64> = (0..100_000).collect();
    let mut sh6v: Vec<i64> = (0..1_000_000).collect();
    let dt73 = arange_datetime("1900-01-01", "2100-01-01", 1, Unit::Day).unwrap();
    let td73 = timedelta64(&(0..dt73.as_i64().size()).map(|i| ((i * 13) % 1000) as i64).collect::<Vec<_>>(), Unit::Day);
    let cal = BusDayCalendar::new(None, &[]).unwrap();

    macro_rules! run {
        ($group:expr, $name:expr, $size:expr, $e:expr) => {
            if selected($name, $group) {
                let ns = median_ns(|| {
                    black_box($e);
                });
                writeln!(out, "{}\\t{}\\t{}\\t{:.1}", $name, $group, $size, ns).unwrap();
                out.flush().unwrap();
            }
        };
    }

'''

with open(os.path.join(HERE, "..", "benches", "catalog.rs"), "w") as f:
    f.write(RS_HEAD)
    for group, name, size, py, rs_ in C:
        f.write(f'    run!("{group}", "{name}", {size}, {rs_});\n')
    f.write("}\n")
print(len(C), "cases")
