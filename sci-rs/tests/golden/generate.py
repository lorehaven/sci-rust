#!/usr/bin/env python3
"""Writes scipy_cases.tsv: what SciPy does in each case that tests/test_suite/*_parity.rs runs through sci-rs.

    python3 tests/golden/generate.py        # from sci-rs; rewrites tests/golden/scipy_cases.tsv

Each case is a name and a few statements that leave their result in `r`; the file holds the result as Python prints it
(arrays through `tolist()`, NumPy scalars through `item()`), or the name of the exception the statements raised. The same case,
by name, is written out in Rust in the parity test of its module, and the test fails if the two do not agree. Cases whose name
has a `:` (`value:Boltzmann constant`) are one per key of a table: the Rust side reads the keys from this file.
"""
import io
import os
import sys
import warnings

import numpy as np
import scipy
import scipy.constants as sc
import scipy.linalg as sl

np.seterr(all="ignore")
warnings.simplefilter("ignore")

CASES = []


def case(name, code):
    CASES.append((name, code))


# --- constants -------------------------------------------------------------------------------------------------------------
for _n in sorted(sc.__all__):
    _v = getattr(sc, _n)
    if isinstance(_v, (int, float)):
        case(f"constants.{_n}", f"r=sc.{_n}")
for _key in sc.physical_constants:
    case(f"constants.value:{_key}", f"r=sc.value({_key!r})")
    case(f"constants.unit:{_key}", f"r=sc.unit({_key!r})")
    case(f"constants.precision:{_key}", f"r=sc.precision({_key!r})")
    case(f"constants.table:{_key}", f"r=sc.physical_constants[{_key!r}]")
for _sub in [None, "", "boltzmann", "RADIUS", "mass", "constant in", "xyzzy", "electron", "Hz"]:
    case(f"constants.find:{_sub}", f"r=sc.find({_sub!r})")
case("constants.value_missing", "r=sc.value('no such constant')")
case("constants.unit_missing", "r=sc.unit('no such constant')")
case("constants.precision_missing", "r=sc.precision('no such constant')")
_T = "T=np.array([-40.0,0.0,36.6,100.0,273.15]); "
for _a in ["C", "celsius", "K", "Kelvin", "F", "fahrenheit", "R", "Rankine"]:
    for _b in ["C", "K", "F", "r", "Fahrenheit"]:
        case(f"constants.convert_temperature:{_a}->{_b}", _T + f"r=sc.convert_temperature(T,{_a!r},{_b!r})")
case("constants.convert_temperature_bad_old", _T + "r=sc.convert_temperature(T,'X','K')")
case("constants.convert_temperature_bad_new", _T + "r=sc.convert_temperature(T,'K','X')")
case("constants.convert_temperature_scalar", "r=sc.convert_temperature(np.array(25.0),'C','F')")
case("constants.lambda2nu", "r=sc.lambda2nu(np.array([1.0,2.0,500e-9,sc.speed_of_light,0.0]))")
case("constants.nu2lambda", "r=sc.nu2lambda(np.array([1.0,2.0,6e14,sc.speed_of_light,0.0]))")
case("constants.lambda2nu_2d", "r=sc.lambda2nu(np.array([[1.0,2.0],[4.0,8.0]]))")


# --- linalg: special matrices ----------------------------------------------------------------------------------------------
F = "c=np.array([1.0,2.0,3.0]); r=np.array([9.0,4.0,5.0,6.0]); ci=np.array([1,2,3]); ri=np.array([7,4,5,6]); "
case("linalg.toeplitz_c_r", F + "r=sl.toeplitz(c,r)")
case("linalg.toeplitz_c", F + "r=sl.toeplitz(c)")
case("linalg.toeplitz_int", F + "r=sl.toeplitz(ci,ri)")
case("linalg.toeplitz_scalar", "r=sl.toeplitz(np.array(5.0))")
case("linalg.circulant", F + "r=sl.circulant(c)")
case("linalg.circulant_int", F + "r=sl.circulant(ci)")
case("linalg.circulant_one", "r=sl.circulant(np.array([4.0]))")
case("linalg.hankel_c", F + "r=sl.hankel(c)")
case("linalg.hankel_c_r", F + "r=sl.hankel(c,r)")
case("linalg.hankel_int", F + "r=sl.hankel(ci,ri)")
for _n in [0, 1, 2, 3, 4, 8, 16]:
    case(f"linalg.hadamard_{_n}", f"r=sl.hadamard({_n})")
case("linalg.leslie", "r=sl.leslie(np.array([0.1,2.0,1.0,0.1]),np.array([0.2,0.8,0.7]))")
case("linalg.leslie_bad_lengths", "r=sl.leslie(np.array([0.1,2.0]),np.array([0.2,0.8,0.7]))")
case("linalg.leslie_empty_s", "r=sl.leslie(np.array([0.1]),np.array([]))")
BD = "a=np.array([[1.0,2.0],[3.0,4.0]]); b=np.array([[5.0]]); v=np.array([6.0,7.0,8.0]); "
case("linalg.block_diag", BD + "r=sl.block_diag(a,b,v)")
case("linalg.block_diag_scalar", "r=sl.block_diag(np.array(1.0),np.array([[2.0,3.0]]))")
case("linalg.block_diag_one", BD + "r=sl.block_diag(a)")
case("linalg.block_diag_none", "r=sl.block_diag()")
case("linalg.block_diag_rect", "r=sl.block_diag(np.ones((2,3)),np.ones((1,2)))")
case("linalg.companion", "r=sl.companion(np.array([1.0,-10.0,31.0,-30.0]))")
case("linalg.companion_scaled", "r=sl.companion(np.array([2.0,1.0,4.0]))")
case("linalg.companion_short", "r=sl.companion(np.array([1.0]))")
case("linalg.companion_zero_lead", "r=sl.companion(np.array([0.0,1.0,2.0]))")
for _n in [1, 2, 3, 5]:
    case(f"linalg.helmert_{_n}", f"r=sl.helmert({_n})")
    case(f"linalg.helmert_full_{_n}", f"r=sl.helmert({_n},full=True)")
for _n in [0, 1, 2, 4, 6]:
    case(f"linalg.hilbert_{_n}", f"r=sl.hilbert({_n})")
for _n in [1, 2, 3, 5, 8, 14]:
    case(f"linalg.invhilbert_{_n}", f"r=sl.invhilbert({_n})")
    case(f"linalg.invhilbert_exact_{_n}", f"r=sl.invhilbert({_n},exact=True)")
for _k in ["symmetric", "lower", "upper"]:
    for _n in [1, 2, 4, 7]:
        case(f"linalg.pascal_{_k}_{_n}", f"r=sl.pascal({_n},kind={_k!r})")
        case(f"linalg.pascal_float_{_k}_{_n}", f"r=sl.pascal({_n},kind={_k!r},exact=False)")
        case(f"linalg.invpascal_{_k}_{_n}", f"r=sl.invpascal({_n},kind={_k!r})")
        case(f"linalg.invpascal_float_{_k}_{_n}", f"r=sl.invpascal({_n},kind={_k!r},exact=False)")
case("linalg.pascal_bad_kind", "r=sl.pascal(3,kind='x')")
case("linalg.invpascal_bad_kind", "r=sl.invpascal(3,kind='x')")
for _n in [1, 2, 3, 4, 5, 8]:
    for _sc in [None, "sqrtn", "n"]:
        case(f"linalg.dft_{_n}_{_sc}", f"r=c2(sl.dft({_n},scale={_sc!r}))")
case("linalg.dft_bad_scale", "r=sl.dft(3,scale='x')")
case("linalg.fiedler", "r=sl.fiedler(np.array([1.0,4.0,12.0,45.0,77.0]))")
case("linalg.fiedler_one", "r=sl.fiedler(np.array([2.0]))")
for _k in [0, 1, 2, 3, 4, 5, 6, 7]:
    _a = ", ".join(str(float(i + 1) * (1 if i % 2 == 0 else -1.5)) for i in range(_k))
    case(f"linalg.fiedler_companion_{_k}", f"r=sl.fiedler_companion(np.array([{_a}]))")
case("linalg.fiedler_companion_zero_lead", "r=sl.fiedler_companion(np.array([0.0,1.0,2.0,3.0]))")
for _mode in ["full", "valid", "same"]:
    for _a, _n in [([1.0, 2.0, 3.0], 4), ([1.0, 2.0, 3.0, 4.0, 5.0], 2), ([1.0, 2.0, 3.0], 3), ([7.0], 3), ([1.0, 2.0], 1)]:
        case(f"linalg.convolution_matrix_{_mode}_{len(_a)}_{_n}", f"r=sl.convolution_matrix(np.array({_a}),{_n},mode={_mode!r})")
case("linalg.convolution_matrix_bad_mode", "r=sl.convolution_matrix(np.array([1.0]),2,mode='x')")
case("linalg.convolution_matrix_bad_n", "r=sl.convolution_matrix(np.array([1.0]),0)")
case("linalg.convolution_matrix_empty", "r=sl.convolution_matrix(np.array([]),2)")


def c2(x):
    x = np.asarray(x)
    return (x.real.tolist(), x.imag.tolist())


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, tuple):
        return tuple(plain(i) for i in x)
    if isinstance(x, list):
        return [plain(i) for i in x]
    return x


def run(code):
    env = {"np": np, "sc": sc, "sl": sl, "io": io, "c2": c2}
    try:
        exec(code, env)
        return repr(plain(env["r"]))
    except Exception as e:  # noqa: BLE001 - the exception's name is the result
        return type(e).__name__


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "scipy_cases.tsv")
    names = [n for n, _ in CASES]
    assert len(names) == len(set(names)), "duplicate case names: " + str({n for n in names if names.count(n) > 1})
    with open(out, "w") as f:
        f.write(f"# generated by generate.py with Python {sys.version.split()[0]}, NumPy {np.__version__} and SciPy {scipy.__version__}; do not edit\n")
        for name, code in CASES:
            result = run(code)
            assert "\t" not in result and "\n" not in result, name
            assert "\t" not in name and "\n" not in name, name
            f.write(f"{name}\t{result}\n")
    print(f"wrote {out}: {len(CASES)} cases")


if __name__ == "__main__":
    main()
