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
import scipy.special as sp
import scipy.fft as sp_fft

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


# --- linalg: LU, Cholesky, solvers (la.*: floats to 10 significant digits, as num-rs's la_ cases) ---------------------------
MATS = (
    "A=np.array([[4.0,1.0],[2.0,3.0]]); S=np.array([[4.0,1.0],[1.0,3.0]]); M3=np.array([[2.0,0.0,1.0],[1.0,3.0,2.0],[0.0,1.0,4.0]]); "
    "T=np.array([[1.0,2.0],[3.0,4.0],[5.0,7.0]]); W=np.array([[1.0,2.0,3.0],[4.0,5.0,7.0]]); K=np.array([[1.0,2.0],[2.0,4.0]]); "
    "B4=np.array([[1.0,2.0,3.0,4.0],[8.0,7.0,6.0,5.0],[2.0,9.0,1.0,3.0],[5.0,1.0,8.0,2.0]]); "
    "SP=np.array([[4.0,1.0,0.5],[1.0,3.0,0.2],[0.5,0.2,2.0]]); SI=np.array([[1.0,2.0],[2.0,1.0]]); "
    "N1=np.array([[5.0]]); U3=np.array([[2.0,1.0,3.0],[0.0,4.0,5.0],[0.0,0.0,6.0]]); L3=U3.T.copy(); b2=np.array([1.0,2.0]); "
    "b3=np.array([1.0,2.0,3.0]); B23=np.array([[1.0,0.0],[2.0,1.0],[3.0,4.0]]); b4=np.array([1.0,0.0,2.0,1.0]); "
)
for _m in ["A", "M3", "T", "W", "K", "B4", "N1"]:
    case(f"la.lu_{_m}", MATS + f"r=sl.lu({_m})")
    case(f"la.lu_permuted_{_m}", MATS + f"r=sl.lu({_m},permute_l=True)")
    case(f"la.lu_indices_{_m}", MATS + f"r=sl.lu({_m},p_indices=True)")
    case(f"la.lu_factor_{_m}", MATS + f"r=sl.lu_factor({_m})")
for _m, _b in [("A", "b2"), ("M3", "b3"), ("B4", "b4"), ("M3", "B23")]:
    for _t in [0, 1, 2]:
        case(f"la.lu_solve_{_m}_{_b}_t{_t}", MATS + f"r=sl.lu_solve(sl.lu_factor({_m}),{_b},trans={_t})")
case("la.lu_solve_shape", MATS + "r=sl.lu_solve(sl.lu_factor(A),b3)")
case("la.lu_nan", "r=sl.lu(np.array([[1.0,np.nan],[0.0,1.0]]))")
case("la.lu_1d", "r=sl.lu(np.array([1.0,2.0]))")
for _m in ["A", "M3", "K", "B4", "N1", "T", "SI"]:
    case(f"la.det_{_m}", MATS + f"r=sl.det({_m})")
    case(f"la.inv_{_m}", MATS + f"r=sl.inv({_m})")
for _m, _b in [("A", "b2"), ("M3", "b3"), ("B4", "b4"), ("M3", "B23"), ("K", "b2"), ("A", "b3")]:
    for _kw in ["", ",assume_a='sym'", ",assume_a='pos'", ",transposed=True", ",assume_a='general'"]:
        case(f"la.solve_{_m}_{_b}{_kw.replace(',', '_').replace('=', '').replace(chr(39), '')}", MATS + f"r=sl.solve({_m},{_b}{_kw})")
case("la.solve_sym_SP", MATS + "r=sl.solve(SP,b3,assume_a='sym')")
case("la.solve_pos_SP", MATS + "r=sl.solve(SP,b3,assume_a='pos')")
case("la.solve_pos_notpd", MATS + "r=sl.solve(SI,b2,assume_a='pos')")
case("la.solve_sym_SI", MATS + "r=sl.solve(SI,b2,assume_a='sym')")
for _m in ["U3", "L3"]:
    for _b in ["b3", "B23"]:
        for _kw in ["", ",trans=1", ",unit_diagonal=True", ",trans=1,unit_diagonal=True"]:
            for _lo in ["False", "True"]:
                case(f"la.solve_triangular_{_m}_{_b}_{_lo}{_kw.replace(',', '_').replace('=', '')}", MATS + f"r=sl.solve_triangular({_m},{_b},lower={_lo}{_kw})")
case("la.solve_triangular_singular", MATS + "r=sl.solve_triangular(np.array([[1.0,2.0],[0.0,0.0]]),b2)")
for _m in ["S", "SP", "SI", "A", "N1"]:
    for _lo in ["False", "True"]:
        case(f"la.cholesky_{_m}_{_lo}", MATS + f"r=sl.cholesky({_m},lower={_lo})")
        case(f"la.cho_factor_{_m}_{_lo}", MATS + f"r=sl.cho_factor({_m},lower={_lo})")
for _lo in ["False", "True"]:
    case(f"la.cho_solve_SP_{_lo}", MATS + f"r=sl.cho_solve(sl.cho_factor(SP,lower={_lo}),b3)")
    case(f"la.cho_solve_S_mat_{_lo}", MATS + f"r=sl.cho_solve(sl.cho_factor(S,lower={_lo}),np.array([[1.0,2.0],[3.0,4.0]]))")


MATS2 = MATS + "R3=np.array([[1.0,2.0,3.0],[2.0,4.0,6.0],[1.0,0.0,1.0]]); ROT=np.array([[0.0,-1.0],[1.0,0.0]]); DEF=np.array([[2.0,1.0,0.0],[0.0,2.0,1.0],[0.0,0.0,2.0]]); b5=np.array([1.0,2.0,3.0,4.0]); "
for _m in ["A", "M3", "T", "W", "B4", "K"]:
    case(f"la.svd_{_m}", MATS2 + f"r=sl.svd({_m})")
    case(f"la.svd_econ_{_m}", MATS2 + f"r=sl.svd({_m},full_matrices=False)")
    case(f"la.svd_novec_{_m}", MATS2 + f"r=sl.svd({_m},compute_uv=False)")
    case(f"la.svdvals_{_m}", MATS2 + f"r=sl.svdvals({_m})")
    case(f"la.orth_{_m}", MATS2 + f"r=sl.orth({_m})")
    case(f"la.null_space_{_m}", MATS2 + f"r=sl.null_space({_m})")
    case(f"la.pinv_{_m}", MATS2 + f"r=sl.pinv({_m},return_rank=True)")
for _m in ["R3", "DEF"]:
    case(f"la.svdvals_{_m}", MATS2 + f"r=sl.svdvals({_m})")
    case(f"la.orth_{_m}", MATS2 + f"r=sl.orth({_m})")
    case(f"la.null_space_{_m}", MATS2 + f"r=sl.null_space({_m})")
    case(f"la.pinv_{_m}", MATS2 + f"r=sl.pinv({_m},return_rank=True)")
case("la.pinv_atol", MATS2 + "r=sl.pinv(K,atol=1e-3,rtol=0.5,return_rank=True)")
case("la.orth_rcond", MATS2 + "r=sl.orth(B4,rcond=0.3)")
case("la.null_space_rcond", MATS2 + "r=sl.null_space(B4,rcond=0.3)")
for _m, _p, _q in [(3, 3, 3), (2, 4, 4), (4, 2, 4), (3, 3, 2)]:
    case(f"la.diagsvd_{_m}x{_p}_{_q}", f"r=sl.diagsvd(np.array([3.0,2.0,1.0][:{min(_m, _p)}]),{_m},{_p})")
for _a, _b in [("T", "b3"), ("W", "b2"), ("A", "b2"), ("M3", "B23"), ("K", "b2"), ("T", "B23"), ("B4", "b4")]:
    case(f"la.lstsq_{_a}_{_b}", MATS2 + f"r=sl.lstsq({_a},{_b})")
case("la.lstsq_cond", MATS2 + "r=sl.lstsq(K,b2,cond=1e-3)")
case("la.lstsq_shape", MATS2 + "r=sl.lstsq(T,b2)")
for _m in ["A", "M3", "ROT", "B4", "DEF", "K", "N1"]:
    case(f"la.eig_{_m}", MATS2 + f"w,v=sl.eig({_m}); r=(c2(w),c2(v))")
    case(f"la.eigvals_{_m}", MATS2 + f"r=c2(sl.eigvals({_m}))")
case("la.eig_notsquare", MATS2 + "r=sl.eig(T)")
for _m in ["S", "SP", "SI", "A", "B4", "N1"]:
    for _lo in ["True", "False"]:
        case(f"la.eigh_{_m}_{_lo}", MATS2 + f"w,v=sl.eigh({_m},lower={_lo}); r=(w,v)")
        case(f"la.eigvalsh_{_m}_{_lo}", MATS2 + f"r=sl.eigvalsh({_m},lower={_lo})")
for _m in ["A", "M3", "T", "W", "B4", "K"]:
    for _mode in ["full", "economic", "r"]:
        case(f"la.qr_{_m}_{_mode}", MATS2 + f"r=sl.qr({_m},mode={_mode!r})")
for _o in [None, "'fro'", "'nuc'", "1", "-1", "2", "-2", "np.inf", "-np.inf"]:
    for _m in ["A", "T", "B4"]:
        case(f"la.norm_{_m}_{_o}", MATS2 + f"r=sl.norm({_m},ord={_o})")
case("la.norm_vec", MATS2 + "r=sl.norm(b3)")
case("la.norm_vec_1", MATS2 + "r=sl.norm(b3,1)")
case("la.norm_vec_inf", MATS2 + "r=sl.norm(b3,np.inf)")


MATS3 = MATS2 + "HALF=np.array([[0.1,0.2],[0.0,0.1]]); BIGM=np.array([[1.0,2.0],[3.0,4.0]])*10.0; NIL=np.array([[0.0,1.0,0.0],[0.0,0.0,1.0],[0.0,0.0,0.0]]); DG=np.diag([1.0,-2.0,0.5]); SM=np.array([[0.3,0.1,0.0],[0.1,0.2,0.1],[0.0,0.1,0.4]]); "
for _m in ["A", "M3", "ROT", "B4", "DEF", "K", "N1", "HALF", "BIGM", "NIL", "DG", "SM", "S", "SP"]:
    case(f"la.expm_{_m}", MATS3 + f"r=sl.expm({_m})")
for _f in ["cosm", "sinm", "tanm", "coshm", "sinhm", "tanhm"]:
    for _m in ["A", "SM", "HALF", "DG", "ROT", "N1"]:
        case(f"la.{_f}_{_m}", MATS3 + f"r=sl.{_f}({_m})")
case("la.expm_notsquare", MATS3 + "r=sl.expm(T)")
for _m in ["A", "M3", "ROT", "B4", "DEF", "S", "N1", "SP"]:
    case(f"la.schur_{_m}", MATS3 + f"r=sl.schur({_m})")
    case(f"la.rsf2csf_{_m}", MATS3 + f"t,z=sl.schur({_m}); T,Z=sl.rsf2csf(t,z); r=(c2(T),c2(Z))")
    case(f"la.hessenberg_{_m}", MATS3 + f"r=sl.hessenberg({_m},calc_q=True)")
    case(f"la.hessenberg_noq_{_m}", MATS3 + f"r=sl.hessenberg({_m})")
case("la.khatri_rao", "r=sl.khatri_rao(np.array([[1.0,2.0],[3.0,4.0]]),np.array([[5.0,6.0],[7.0,8.0],[9.0,1.0]]))")
case("la.khatri_rao_cols", "r=sl.khatri_rao(np.ones((2,2)),np.ones((2,3)))")
case("la.khatri_rao_1d", "r=sl.khatri_rao(np.ones(2),np.ones((2,3)))")


for _m in ["A", "M3", "T", "W", "B4", "K", "R3"]:
    for _mode in ["full", "economic", "r"]:
        case(f"la.qrp_{_m}_{_mode}", MATS3 + f"r=sl.qr({_m},mode={_mode!r},pivoting=True)")
        case(f"la.rq_{_m}_{_mode}", MATS3 + f"r=sl.rq({_m},mode={_mode!r})")
    for _side in ["right", "left"]:
        case(f"la.polar_{_m}_{_side}", MATS3 + f"r=sl.polar({_m},side={_side!r})")
    case(f"la.bandwidth_{_m}", MATS3 + f"r=sl.bandwidth({_m})")
    case(f"la.issymmetric_{_m}", MATS3 + f"r=sl.issymmetric({_m})")
case("la.polar_bad_side", MATS3 + "r=sl.polar(A,side='up')")
case("la.issymmetric_tol", MATS3 + "r=sl.issymmetric(np.array([[1.0,2.0],[2.0000001,1.0]]),atol=1e-6)")
case("la.issymmetric_tol_no", MATS3 + "r=sl.issymmetric(np.array([[1.0,2.0],[2.1,1.0]]),atol=1e-6)")
case("la.bandwidth_tri", "r=sl.bandwidth(np.array([[1.0,2.0,0.0],[3.0,4.0,5.0],[0.0,6.0,7.0]]))")
case("la.orthogonal_procrustes_A_S", MATS3 + "r=sl.orthogonal_procrustes(A,S*2.0)")
case("la.orthogonal_procrustes_M3_SP", MATS3 + "r=sl.orthogonal_procrustes(M3,np.array([[4.0,1.0,0.5],[1.0,3.0,0.2],[0.5,0.2,2.0]])*2.0)")
case("la.orthogonal_procrustes_T_T", MATS3 + "r=sl.orthogonal_procrustes(T,T[::-1])")
case("la.orthogonal_procrustes_shape", MATS3 + "r=sl.orthogonal_procrustes(A,M3)")


MATS4 = MATS3 + "NEGD=np.diag([-1.0,-4.0]); NEG1=np.array([[-9.0]]); LY=np.array([[-3.0,-2.0,0.0],[-1.0,-1.0,3.0],[3.0,-5.0,-1.0]]); LYB=np.array([[1.0]]); LYQ=np.array([[1.0],[2.0],[3.0]]); AS=np.array([[-1.0,2.0],[0.0,-3.0]]); QS=np.array([[1.0,0.5],[0.5,2.0]]); AD=np.array([[0.2,0.5],[-0.3,0.4]]); AD3=np.array([[0.1,0.2,0.0],[0.3,0.1,0.1],[0.0,0.2,0.3]]); "
_ANY = "any=lambda x: c2(x) if np.iscomplexobj(x) else x; "
for _m in ["A", "S", "ROT", "M3", "K", "DEF", "DG", "NEGD", "B4", "SM", "N1", "NEG1", "R3"]:
    case(f"la.sqrtm_{_m}", MATS4 + _ANY + f"r=any(sl.sqrtm({_m}))")
for _f in ["np.exp", "np.sin", "np.cos", "lambda x: x**2", "np.sqrt"]:
    for _m in ["A", "SM", "ROT", "M3", "DEF", "S"]:
        case(f"la.funm_{_f.replace(' ', '_').replace(':', '').replace('*', 'p')}_{_m}", MATS4 + _ANY + f"r=any(sl.funm({_m},{_f},disp=False)[0])")
for _m in ["A", "S", "M3", "DG", "SM", "ROT", "B4"]:
    case(f"la.signm_{_m}", MATS4 + f"r=sl.signm({_m})")
case("la.solve_sylvester", MATS4 + "r=sl.solve_sylvester(LY,LYB,LYQ)")
case("la.solve_sylvester_2", MATS4 + "r=sl.solve_sylvester(AS,A,QS)")
case("la.solve_sylvester_shape", MATS4 + "r=sl.solve_sylvester(AS,A,LYQ)")
for _a, _q in [("AS", "QS"), ("LY", "np.eye(3)"), ("A", "S"), ("M3", "SP"), ("ROT", "S")]:
    case(f"la.solve_continuous_lyapunov_{_a}", MATS4 + f"r=sl.solve_continuous_lyapunov({_a},{_q})")
case("la.solve_continuous_lyapunov_shape", MATS4 + "r=sl.solve_continuous_lyapunov(A,M3)")
for _a, _q in [("AD", "S"), ("AD3", "SP"), ("AD", "np.eye(2)")]:
    for _meth in ["None", "'direct'", "'bilinear'"]:
        case(f"la.solve_discrete_lyapunov_{_a}_{_q.replace('.', '').replace('(', '').replace(')', '').replace(chr(39), '')}_{_meth.replace(chr(39), '')}", MATS4 + f"r=sl.solve_discrete_lyapunov({_a},{_q},method={_meth})")
case("la.solve_discrete_lyapunov_bad_method", MATS4 + "r=sl.solve_discrete_lyapunov(AD,S,method='x')")


TOE = "c=np.array([4.0,1.0,0.5,0.2]); rr=np.array([4.0,2.0,0.3,0.1]); bv=np.array([1.0,2.0,3.0,4.0]); bm=np.array([[1.0,0.0],[2.0,1.0],[3.0,4.0],[4.0,2.0]]); "
case("la.solve_toeplitz_c", TOE + "r=sl.solve_toeplitz(c,bv)")
case("la.solve_toeplitz_cr", TOE + "r=sl.solve_toeplitz((c,rr),bv)")
case("la.solve_toeplitz_mat", TOE + "r=sl.solve_toeplitz((c,rr),bm)")
case("la.solve_toeplitz_n1", "r=sl.solve_toeplitz(np.array([2.0]),np.array([4.0]))")
case("la.solve_toeplitz_singular", "r=sl.solve_toeplitz(np.array([0.0,1.0]),np.array([1.0,1.0]))")
case("la.solve_toeplitz_shape", TOE + "r=sl.solve_toeplitz(c,np.array([1.0,2.0]))")
case("la.solve_circulant", TOE + "r=sl.solve_circulant(c,bv)")
case("la.solve_circulant_singular", "r=sl.solve_circulant(np.array([1.0,1.0,1.0]),np.array([1.0,2.0,3.0]))")
case("la.solve_circulant_ignore", "r=sl.solve_circulant(np.array([1.0,1.0,1.0]),np.array([1.0,2.0,3.0]),singular='nowarn')")
case("la.solve_circulant_shape", TOE + "r=sl.solve_circulant(c,np.array([1.0,2.0]))")
SUB = "A2=np.array([[1.0,0.0],[0.0,1.0],[0.0,0.0],[0.0,0.0]]); B2=np.array([[1.0,0.0],[0.0,0.5],[0.0,0.5],[0.0,0.0]]); B1=np.array([[1.0],[1.0],[0.0],[0.0]]); C1=np.array([[0.0],[0.0],[1.0],[0.0]]); "
for _a, _b in [("A2", "B2"), ("A2", "B1"), ("B1", "A2"), ("A2", "C1"), ("B2", "B2"), ("B1", "C1")]:
    case(f"la.subspace_angles_{_a}_{_b}", SUB + f"r=sl.subspace_angles({_a},{_b})")
case("la.subspace_angles_rows", SUB + "r=sl.subspace_angles(A2,np.ones((3,1)))")
case("la.subspace_angles_1d", SUB + "r=sl.subspace_angles(np.ones(3),np.ones((3,1)))")


BAND = (
    "T3=np.array([[0.0,1.0,1.0,1.0],[4.0,4.0,4.0,4.0],[1.0,1.0,1.0,0.0]]); "
    "B21=np.array([[0.0,1.0,2.0,1.0,3.0],[5.0,6.0,7.0,8.0,9.0],[1.0,2.0,1.0,2.0,0.0],[1.0,1.0,1.0,0.0,0.0]]); "
    "B12=np.array([[0.0,0.0,1.0,2.0,1.0],[0.0,2.0,1.0,1.0,3.0],[7.0,8.0,9.0,6.0,5.0],[1.0,2.0,3.0,1.0,0.0]]); "
    "B00=np.array([[2.0,3.0,4.0]]); bt=np.array([1.0,2.0,3.0,4.0]); b5=np.array([1.0,2.0,3.0,4.0,5.0]); b3=np.array([1.0,2.0,3.0]); "
    "bt2=np.array([[1.0,0.0],[2.0,1.0],[3.0,4.0],[4.0,2.0]]); "
    "SU=np.array([[0.0,0.5,0.2,0.1],[4.0,5.0,6.0,7.0]]); SL=np.array([[4.0,5.0,6.0,7.0],[0.5,0.2,0.1,0.0]]); "
    "PU=np.array([[0.0,0.0,0.4,0.3,0.2],[0.0,0.5,0.3,0.2,0.1],[5.0,6.0,7.0,8.0,9.0]]); PL=np.array([[5.0,6.0,7.0,8.0,9.0],[0.5,0.3,0.2,0.1,0.0],[0.4,0.3,0.2,0.0,0.0]]); "
    "PN=np.array([[0.0,3.0,3.0],[1.0,1.0,1.0]]); EU=np.array([[0.0,1.0,0.5,0.2],[2.0,3.0,4.0,5.0]]); EL=np.array([[2.0,3.0,4.0,5.0],[1.0,0.5,0.2,0.0]]); "
    "E3U=np.array([[0.0,0.0,0.3,0.2,0.1],[0.0,1.0,0.5,0.2,0.4],[2.0,3.0,4.0,5.0,6.0]]); "
    "dd=np.array([2.0,3.0,4.0,5.0]); ee=np.array([1.0,0.5,0.2]); "
)
for _nm, _lu, _ab, _b in [("tri", "(1,1)", "T3", "bt"), ("tri_mat", "(1,1)", "T3", "bt2"), ("b21", "(2,1)", "B21", "b5"), ("b12", "(1,2)", "B12", "b5"), ("diag", "(0,0)", "B00", "b3")]:
    case(f"la.solve_banded_{_nm}", BAND + f"r=sl.solve_banded({_lu},{_ab},{_b})")
case("la.solve_banded_1x1", BAND + "r=sl.solve_banded((1,1),np.array([[0.0],[2.0],[0.0]]),np.array([4.0]))")
case("la.solve_banded_singular", BAND + "r=sl.solve_banded((1,1),np.zeros((3,2)),np.array([1.0,2.0]))")
case("la.solve_banded_shape", BAND + "r=sl.solve_banded((1,1),T3,b3)")
case("la.solve_banded_bad_lu", BAND + "r=sl.solve_banded((1,2),T3,bt)")
for _nm, _ab, _lo, _b in [("tri_u", "SU", "False", "bt"), ("tri_l", "SL", "True", "bt"), ("pent_u", "PU", "False", "b5"), ("pent_l", "PL", "True", "b5"), ("pent_mat", "PU", "False", "np.ones((5,2))*np.arange(1,6)[:,None]")]:
    case(f"la.solveh_banded_{_nm}", BAND + f"r=sl.solveh_banded({_ab},{_b},lower={_lo})")
case("la.solveh_banded_notpd", BAND + "r=sl.solveh_banded(PN,np.array([1.0,2.0,3.0]))")
case("la.solveh_banded_shape", BAND + "r=sl.solveh_banded(PU,bt)")
for _lo, _ab in [("False", "PU"), ("True", "PL")]:
    case(f"la.cholesky_banded_{_lo}", BAND + f"r=sl.cholesky_banded({_ab},lower={_lo})")
    case(f"la.cho_solve_banded_{_lo}", BAND + f"r=sl.cho_solve_banded((sl.cholesky_banded({_ab},lower={_lo}),{_lo}),b5)")
case("la.cholesky_banded_notpd", BAND + "r=sl.cholesky_banded(PN)")
for _lo, _ab in [("False", "EU"), ("True", "EL"), ("False", "E3U")]:
    case(f"la.eig_banded_{_lo}_{_ab}", BAND + f"r=sl.eig_banded({_ab},lower={_lo})")
    case(f"la.eigvals_banded_{_lo}_{_ab}", BAND + f"r=sl.eigvals_banded({_ab},lower={_lo})")
case("la.eigh_tridiagonal", BAND + "r=sl.eigh_tridiagonal(dd,ee)")
case("la.eigvalsh_tridiagonal", BAND + "r=sl.eigvalsh_tridiagonal(dd,ee)")
case("la.eigh_tridiagonal_index", BAND + "r=sl.eigh_tridiagonal(dd,ee,select='i',select_range=(1,2))")
case("la.eigh_tridiagonal_value", BAND + "r=sl.eigh_tridiagonal(dd,ee,select='v',select_range=(1.5,4.5))")
case("la.eigvalsh_tridiagonal_index", BAND + "r=sl.eigvalsh_tridiagonal(dd,ee,select='i',select_range=(0,1))")
case("la.eigvalsh_tridiagonal_value", BAND + "r=sl.eigvalsh_tridiagonal(dd,ee,select='v',select_range=(1.5,4.5))")
case("la.eigh_tridiagonal_n1", "r=sl.eigh_tridiagonal(np.array([3.0]),np.array([]))")
case("la.eigh_tridiagonal_length", BAND + "r=sl.eigh_tridiagonal(dd,np.array([1.0,2.0]))")


BAL = (
    "BA=np.array([[1.0,2.0,0.0],[9.0,84.0,0.0],[0.0,0.0,1.0]]); BB=np.array([[1.0,500.0,0.0],[0.002,1.0,100.0],[0.0,0.01,1.0]]); "
    "BP=np.array([[1.0,0.0,0.0,0.0],[2.0,3.0,0.0,0.0],[4.0,5.0,6.0,7.0],[8.0,9.0,0.0,1.0]]); BC=np.array([[1.0,1e4],[1e-4,1.0]]); "
    "I1=np.array([[2.0,1.0,0.0,1.0],[1.0,0.0,3.0,2.0],[0.0,3.0,1.0,1.0],[1.0,2.0,1.0,0.0]]); I2=np.array([[0.0,1.0,2.0],[1.0,0.0,3.0],[2.0,3.0,0.0]]); "
    "I3=np.array([[1.0,2.0,3.0,4.0],[2.0,-5.0,6.0,7.0],[3.0,6.0,9.0,-1.0],[4.0,7.0,-1.0,2.0]]); ID=np.diag([1.0,-2.0,3.0]); "
)
for _m in ["BA", "BB", "BP", "BC", "I1"]:
    for _p, _s in [("True", "True"), ("True", "False"), ("False", "True"), ("False", "False")]:
        case(f"la.matrix_balance_{_m}_{_p}_{_s}", BAL + f"r=sl.matrix_balance({_m},permute={_p},scale={_s})")
        case(f"la.matrix_balance_sep_{_m}_{_p}_{_s}", BAL + f"r=sl.matrix_balance({_m},permute={_p},scale={_s},separate=True)")
case("la.matrix_balance_notsquare", BAL + "r=sl.matrix_balance(np.ones((2,3)))")
for _m in ["I1", "I2", "I3", "ID", "S", "SP", "N1", "M3"]:
    for _lo in ["True", "False"]:
        case(f"la.ldl_{_m}_{_lo}", BAL + MATS + f"r=sl.ldl({_m} + {_m}.T if '{_m}' in ('M3',) else {_m},lower={_lo})")
case("la.ldl_notsquare", BAL + "r=sl.ldl(np.ones((2,3)))")
TOEP = "tc=np.array([1.0,2.0,3.0,4.0]); tr=np.array([1.0,5.0,6.0]); tx=np.array([1.0,2.0,3.0]); txm=np.array([[1.0,0.0],[2.0,1.0],[3.0,4.0]]); "
case("la.matmul_toeplitz_c", TOEP + "r=sl.matmul_toeplitz(tc,np.array([1.0,2.0,3.0,4.0]))")
case("la.matmul_toeplitz_cr", TOEP + "r=sl.matmul_toeplitz((tc,tr),tx)")
case("la.matmul_toeplitz_mat", TOEP + "r=sl.matmul_toeplitz((tc,tr),txm)")
case("la.matmul_toeplitz_shape", TOEP + "r=sl.matmul_toeplitz((tc,tr),np.array([1.0,2.0]))")


for _m in ["A", "S", "M3", "ROT", "DEF", "B4", "NEGD", "N1", "SM", "HALF", "BIGM", "DG", "SP", "NEG1"]:
    case(f"la.logm_{_m}", MATS4 + _ANY + f"r=any(sl.logm({_m}))")
case("la.logm_upper", MATS4 + _ANY + "r=any(sl.logm(np.array([[2.0,1.0,0.5],[0.0,3.0,1.0],[0.0,0.0,4.0]])))")
case("la.logm_singular", MATS4 + _ANY + "r=any(sl.logm(K))")
case("la.logm_notsquare", MATS4 + "r=sl.logm(T)")
for _p in ["0.5", "-0.5", "1.5", "0.25", "2", "-1", "0.3333333333333333", "-2.5"]:
    for _m in ["A", "S", "M3", "ROT", "DEF", "SM", "NEGD", "B4"]:
        case(f"la.fractional_matrix_power_{_p}_{_m}", MATS4 + _ANY + f"r=any(sl.fractional_matrix_power({_m},{_p}))")
case("la.fractional_matrix_power_singular", MATS4 + _ANY + "r=any(sl.fractional_matrix_power(K,0.5))")
case("la.fractional_matrix_power_singular_neg", MATS4 + _ANY + "r=any(sl.fractional_matrix_power(K,-0.5))")


for _a, _e in [("A", "S"), ("M3", "SP"), ("ROT", "A"), ("BIGM", "A"), ("DG", "SM"), ("N1", "N1")]:
    case(f"la.expm_frechet_{_a}_{_e}", MATS4 + f"r=sl.expm_frechet({_a},{_e})")
case("la.expm_frechet_shape", MATS4 + "r=sl.expm_frechet(A,M3)")
for _m in ["A", "S", "M3", "ROT", "HALF", "SM", "N1", "DG"]:
    case(f"la.expm_frechet_kronform_{_m}", MATS4 + f"r=sl.expm_frechet_kronform({_m}) if hasattr(sl,'expm_frechet_kronform') else __import__('scipy.linalg._expm_frechet',fromlist=['x']).expm_frechet_kronform({_m})")
    case(f"la.expm_cond_{_m}", MATS4 + f"r=sl.expm_cond({_m})")


Q4 = "Q4=np.array([[4.0,1.0,0.0,0.0],[1.0,3.0,1.0,0.0],[0.0,1.0,2.0,1.0],[0.0,0.0,1.0,5.0]]); "
QZP = [("A", "S"), ("M3", "SP"), ("ROT", "A"), ("B4", "Q4"), ("DG", "SM"), ("N1", "N1"), ("LY", "M3")]
for _a, _b in QZP:
    case(f"la.qz_{_a}_{_b}", MATS4 + Q4 + f"r=sl.qz({_a},{_b})")
    for _s in ["lhp", "rhp", "iuc", "ouc"]:
        case(f"la.ordqz_{_s}_{_a}_{_b}", MATS4 + Q4 + f"AA,BB,al,be,Q,Z=sl.ordqz({_a},{_b},sort={_s!r}); r=(AA,BB,c2(al),be,Q,Z)")
_HX = ("def _hh(v):\n    v = np.array(v, dtype=float); return np.eye(len(v)) - 2*np.outer(v, v)/v.dot(v)\n"
       "X6 = _hh([1, 2, 3, 4, 5, 6]) @ _hh([2, -1, 0, 3, 1, -2]); ")
for _p, _q in [(3, 3), (2, 4), (4, 2), (1, 5), (5, 3), (3, 2)]:
    for _sw in (False, True):
        case(f"la.cossin_{_p}_{_q}_{'sw' if _sw else 'def'}", _HX + f"r=sl.cossin(X6, p={_p}, q={_q}, swap_sign={_sw})")
case("la.cossin_bad", _HX + "r=sl.cossin(X6, p=6, q=2)")
_QA = "QA=np.array([[1.0,2,3],[4,5,7],[2,1,9],[0.5,3,1]]); QC=np.array([[1.0,2,3,4],[0,1,0,2]]); QL=np.array([[1.0,2],[3,4],[5,6]]); "
_QI = "def _inv(q,r):\n    return [(q@r).tolist(), (q.T@q).tolist(), list(q.shape), list(r.shape), float(abs(np.tril(r,-1)).max()) if r.shape[0]>1 else 0.0]\n"
case("la.qrx_multiply_right", _QA + "r=[list(map(lambda z: z.tolist(), sl.qr_multiply(QA, QC)))]")
case("la.qrx_multiply_left", _QA + "r=[list(map(lambda z: z.tolist(), sl.qr_multiply(QA, QL, mode='left')))]")
case("la.qrx_multiply_pivot", _QA + "_c,_r,_p=sl.qr_multiply(QA, QC, pivoting=True); r=[_c.tolist(), _r.tolist(), _p.tolist()]")
case("la.qrx_multiply_bad", _QA + "r=sl.qr_multiply(QA, QL)")
for _mode in ("full", "economic"):
    case(f"la.qrx_update_{_mode}", _QI + _QA + f"q,r_=sl.qr(QA, mode='{_mode}'); r=[_inv(*sl.qr_update(q, r_, np.ones(4), np.array([1.0, 0, 2]))), _inv(*sl.qr_update(q, r_, np.array([0.5, -1.0, 2, 0.1]), np.array([-1.0, 2, 0.5])))]")
    case(f"la.qrx_insert_{_mode}", _QI + _QA + f"q,r_=sl.qr(QA, mode='{_mode}'); r=[_inv(*sl.qr_insert(q, r_, np.array([1.0, 2, 3]), k, 'row')) for k in (0, 1, 4)] + [_inv(*sl.qr_insert(q, r_, np.array([1.0, 2, 3, 4]), k, 'col')) for k in (0, 2, 3)] + [_inv(*sl.qr_insert(q, r_, np.array([[1.0, 2], [3, 4], [5, 6], [7, 8]]), 1, 'col'))]")
    case(f"la.qrx_delete_{_mode}", _QI + _QA + f"q,r_=sl.qr(QA, mode='{_mode}'); r=[_inv(*sl.qr_delete(q, r_, k, 1, 'row')) for k in (0, 1, 3)] + [_inv(*sl.qr_delete(q, r_, k, 1, 'col')) for k in (0, 1, 2)] + [_inv(*sl.qr_delete(q, r_, 0, 2, 'row')), _inv(*sl.qr_delete(q, r_, 1, 2, 'col'))]")
case("la.cwt", "A=np.arange(36.0).reshape(12, 3) * 0.37 - 2.0; r=[sl.clarkson_woodruff_transform(A, k, rng=seed).tolist() for k, seed in ((4, 0), (5, 42), (3, 12345))]")
_IDA = ("import scipy.linalg.interpolative as li_; A=np.array([[sum(np.cos(0.7*(i+1)*(l+1))*np.sin(0.3*(j+1)*(l+2)) for l in range(3)) + 1e-5*np.sin(i*j+1.3) for j in range(6)] for i in range(8)]); ")
case("la.interp_decomp", _IDA + "r=[[int(k), idx.tolist(), proj.tolist()] for k, idx, proj in (li_.interp_decomp(A, e, rand=False) + () for e in ())] + [list(map(lambda z: z.tolist() if hasattr(z, 'tolist') else int(z), li_.interp_decomp(A, e, rand=False))) for e in (1e-1, 1e-3, 1e-9)] + [list(map(lambda z: z.tolist(), li_.interp_decomp(A, k, rand=False))) for k in (2, 3, 4, 6)]")
case("la.interp_reconstruct", _IDA + "idx, proj = li_.interp_decomp(A, 3, rand=False); B = li_.reconstruct_skel_matrix(A, 3, idx); r=[B.tolist(), li_.reconstruct_interp_matrix(idx, proj).tolist(), li_.reconstruct_matrix_from_id(B, idx, proj).tolist()]")
case("la.interp_svd", "def _chk(U, S, V):\n    return [S.tolist(), (U @ np.diag(S) @ V.conj().T).tolist(), (U.T @ U).tolist()]\n" + _IDA + "idx, proj = li_.interp_decomp(A, 3, rand=False); B = li_.reconstruct_skel_matrix(A, 3, idx); r=[_chk(*li_.id_to_svd(B, idx, proj)), _chk(*li_.svd(A, 3, rand=False)), _chk(*li_.svd(A, 1e-3, rand=False)), _chk(*li_.svd(A, 5, rand=False))]")
case("la.interp_norm", _IDA + "r=[float(li_.estimate_spectral_norm(A, its=300)), float(li_.estimate_spectral_norm_diff(A, 0.9 * A + 0.01, its=300)), float(li_.estimate_spectral_norm(A[:, :2], its=300))]")
case("la.qz_shape", MATS4 + "r=sl.qz(A,M3)")
case("la.ordqz_bad_sort", MATS4 + "r=sl.ordqz(A,S,sort='x')")


ARE = (
    "ca=np.array([[4.0,3.0],[-4.5,-3.5]]); cb=np.array([[1.0],[-1.0]]); cq=np.array([[9.0,6.0],[6.0,4.0]]); cr=np.array([[1.0]]); "
    "da=np.array([[0.0,1.0],[0.0,-1.0]]); db=np.array([[1.0,0.0],[2.0,1.0]]); dq=np.array([[-4.0,-4.0],[-4.0,7.0]])*(1.0/11.0); dr=np.array([[9.0,3.0],[3.0,1.0]]); "
    "ga=np.array([[0.0,1.0,0.0],[0.0,0.0,1.0],[-1.0,-2.0,-3.0]]); gb=np.array([[0.0],[0.0],[1.0]]); gq=np.diag([10.0,1.0,0.1]); gr=np.array([[2.0]]); "
    "ge=np.array([[2.0,0.0],[0.0,1.0]]); cs=np.array([[0.1],[0.2]]); ds=np.array([[0.1,0.0],[0.0,0.2]]); "
)
for _kw in ["", ",balanced=False", ",e=ge", ",s=cs", ",e=ge,s=cs"]:
    _nm = _kw.replace(",", "_").replace("=", "")
    case(f"la.solve_continuous_are_small{_nm}", MATS4 + ARE + f"r=sl.solve_continuous_are(ca,cb,cq,cr{_kw})")
case("la.solve_continuous_are_3", MATS4 + ARE + "r=sl.solve_continuous_are(ga,gb,gq,gr)")
case("la.solve_continuous_are_3_unbalanced", MATS4 + ARE + "r=sl.solve_continuous_are(ga,gb,gq,gr,balanced=False)")
case("la.solve_continuous_are_singular_r", MATS4 + ARE + "r=sl.solve_continuous_are(ca,cb,cq,np.array([[0.0]]))")
case("la.solve_continuous_are_nonsym_q", MATS4 + ARE + "r=sl.solve_continuous_are(ca,cb,np.array([[1.0,2.0],[0.0,1.0]]),cr)")
case("la.solve_continuous_are_shape", MATS4 + ARE + "r=sl.solve_continuous_are(ca,gb,cq,cr)")
for _kw in ["", ",balanced=False", ",e=ge", ",s=ds", ",e=ge,s=ds"]:
    _nm = _kw.replace(",", "_").replace("=", "")
    case(f"la.solve_discrete_are_small{_nm}", MATS4 + ARE + f"r=sl.solve_discrete_are(da,db,dq,dr{_kw})")
case("la.solve_discrete_are_3", MATS4 + ARE + "r=sl.solve_discrete_are(ga*0.5,gb,gq,gr)")
case("la.solve_discrete_are_shape", MATS4 + ARE + "r=sl.solve_discrete_are(da,gb,dq,dr)")


for _m in ["S", "SP", "K", "A", "N1", "ID", "R3"]:
    for _lo in ["True", "False"]:
        case(f"la.pinvh_{_m}_{_lo}", MATS4 + BAL + f"S2=({_m}+{_m}.T)/2 if '{_m}' in ('A','R3') else {_m}; r=sl.pinvh(S2,lower={_lo},return_rank=True)")
    case(f"la.ishermitian_{_m}", MATS4 + BAL + f"r=sl.ishermitian({_m})")
case("la.pinvh_tol", MATS4 + "r=sl.pinvh(K,atol=1e-3,rtol=0.5,return_rank=True)")
case("la.pinvh_negtol", MATS4 + "r=sl.pinvh(S,atol=-1.0)")
for _m in ["A", "M3", "ROT", "B4", "DG"]:
    case(f"la.cdf2rdf_{_m}", MATS4 + f"w,v=np.linalg.eig({_m}); r=sl.cdf2rdf(w,v)")
case("la.cdf2rdf_odd", "r=sl.cdf2rdf(np.array([1j,2.0,3.0]),np.eye(3,dtype=complex))")


# --- special: scalar functions on grids (sp.*: full precision, compared with a relative tolerance on the Rust side) -----------------------------------------------
INF, NAN = float("inf"), float("nan")
G_GAMMA = [-170.5, -10.5, -3.7, -2.5, -1.5, -0.5, -1e-10, 1e-10, 0.1, 0.25, 0.5, 0.75, 0.999, 1.0, 1.001, 1.5, 1.75, 2.0, 2.2, 3.0, 4.5, 5.0, 10.0, 14.9, 15.0, 20.5, 50.0, 100.5, 143.2, 170.6, 171.0, 171.5, 172.0, 1e5, INF, -INF, NAN, 0.0, -0.0, -1.0, -2.0, -100.0]
G_POS = [1e-10, 0.001, 0.1, 0.5, 1.0, 1.5, 2.0, 3.7, 10.0, 25.0, 100.0, 1000.0]
for _f in ["gamma", "gammaln", "gammasgn", "rgamma", "loggamma", "psi", "digamma"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({G_GAMMA!r}))")
for _n in [1, 2, 3, 5]:
    case(f"sp.polygamma_{_n}", f"r=sp.polygamma({_n},np.array({[0.1, 0.5, 1.0, 2.5, 10.0, 100.0, -0.5, -1.5]!r}))")
case("sp.zeta", f"r=sp.zeta(np.array({[1.5, 2.0, 3.0, 4.0, 10.0, 30.0, 60.0, 100.0, 1.0001, 1.1, 0.5, 0.0, -1.0, -2.0, -3.0, -4.5, -10.0, INF, NAN]!r}))")
case("sp.zetac", f"r=sp.zetac(np.array({[1.5, 2.0, 3.0, 4.0, 10.0, 30.0, 60.0, 100.0, 1.0001, 0.5, 0.0, -1.0, -2.0, -3.0, -4.5, INF, NAN]!r}))")
case("sp.zeta_hurwitz", f"r=sp.zeta(np.array({[2.0, 3.0, 5.5, 2.0, 4.0, 10.0]!r}),np.array({[0.5, 0.5, 1.5, 10.0, 2.5, 0.1]!r}))")
_PAIRS = [(0.5, 0.5), (1.0, 1.0), (2.0, 3.0), (0.1, 10.0), (10.0, 20.0), (100.0, 200.0), (1e-5, 1e5), (-0.5, 2.5), (-1.5, 0.5), (0.0, 1.0), (-1.0, 3.0), (170.0, 2.0), (300.0, 400.0), (INF, 1.0), (NAN, 1.0)]
case("sp.beta", f"r=sp.beta(np.array({[a for a, b in _PAIRS]!r}),np.array({[b for a, b in _PAIRS]!r}))")
case("sp.betaln", f"r=sp.betaln(np.array({[a for a, b in _PAIRS]!r}),np.array({[b for a, b in _PAIRS]!r}))")
_PP = [(0.5, 3.0), (1.0, 4.0), (2.5, 0.5), (5.0, -2.0), (10.0, 5.5), (-2.0, 3.0), (0.0, 2.0), (0.0, 0.0), (3.0, 0.0), (100.0, 10.0), (-0.5, -2.0)]
case("sp.poch", f"r=sp.poch(np.array({[a for a, b in _PP]!r}),np.array({[b for a, b in _PP]!r}))")
for _d in [1, 2, 3, 5]:
    case(f"sp.multigammaln_{_d}", f"r=sp.multigammaln(np.array({[2.5, 3.0, 10.0, 50.0]!r}),{_d})")
case("sp.multigammaln_bad", "r=sp.multigammaln(0.5,3)")


_POLYS = "[sp.chebyt, sp.chebyu, sp.chebyc, sp.chebys, sp.legendre, sp.hermite, sp.hermitenorm, sp.laguerre, sp.sh_legendre, sp.sh_chebyt, sp.sh_chebyu]"
case("sp.x_poly", f"r=[[f(n).coeffs.tolist() for n in range(0, 9)] for f in {_POLYS}] + [[f(n, *a).coeffs.tolist() for n in range(0, 7)] for f, a in ((sp.genlaguerre, (0.7,)), (sp.gegenbauer, (1.3,)), (sp.jacobi, (0.5, 1.5)), (sp.jacobi, (-0.3, 2.0)), (sp.sh_jacobi, (2.5, 1.5)))]")
case("sp.x_zeros2", "r=[[a.real.tolist() for a in f(6)] for f in (sp.y0_zeros, sp.y1_zeros, sp.y1p_zeros)] + [[a.tolist() for a in sp.jnyn_zeros(n, 5)] for n in (0, 1, 3)] + [[a.tolist() for a in sp.kelvin_zeros(4)]] + [[a.tolist() for a in sp.jnjnp_zeros(nt)] for nt in (4, 12, 30)]")
case("sp.x_legendre", "r=[[np.asarray(sp.legendre_p(n, z, diff_n=2)).tolist() for n in (0, 1, 3, 7) for z in (0.3, -0.8, 1.7)], [np.asarray(sp.legendre_p_all(5, z, diff_n=2)).tolist() for z in (0.4, -0.6)], [np.asarray(sp.assoc_legendre_p(n, m, z, norm=nm, diff_n=2)).tolist() for n, m in ((3, 1), (3, -1), (4, 2), (5, 0), (2, 3), (6, -4)) for z in (0.3, -0.7) for nm in (False, True)], [np.asarray(sp.assoc_legendre_p(n, m, z, diff_n=1)).tolist() for n, m in ((2, 2), (3, 0), (4, 2)) for z in (1.5, -2.2)], [np.asarray(sp.assoc_legendre_p(n, m, z, branch_cut=3, diff_n=1)).tolist() for n, m in ((3, 1), (2, 2), (4, 3)) for z in (1.5, -2.2)], [float(np.asarray(sp.assoc_legendre_p(n, m, z)).ravel()[0]) for n, m in ((3, 1), (4, 2), (2, 0)) for z in (1.0, -1.0)], [np.asarray(sp.assoc_legendre_p_all(4, 3, z, norm=nm, diff_n=1)).ravel().tolist() for z in (0.35, -0.5) for nm in (False, True)], [np.asarray(sp.sph_legendre_p(n, m, t, diff_n=2)).tolist() for n, m in ((3, 1), (3, -1), (5, 2), (4, 4), (2, 0)) for t in (0.7, 2.5)], [np.asarray(sp.sph_legendre_p_all(4, 3, t, diff_n=2)).ravel().tolist() for t in (0.7, 2.5)], [float(sp.assoc_laguerre(x, n, k)) for x, n, k in ((0.7, 3, 1.5), (2.5, 0, 0.5), (1.0, 4, 2.0), (6.0, 5, 0.0))]]")
case("sp.y_itairy", "r=[list(map(float, sp.itairy(x))) for x in (0.0, 0.3, 1.5, -1.5, -2.2, 2.0)]")
case("sp.x_special3", "r=[[[[float(np.real(u)), float(np.imag(u))] for u in sp.modfresnelp(x)] for x in (0.0, 0.2, 0.7, 1.5, 3.0, 6.0)], [[[float(np.real(u)), float(np.imag(u))] for u in sp.modfresnelm(x)] for x in (0.0, 0.7, 2.5)], [float(sp.hyperu(a, b, x)) for a, b, x in ((0.5, 1.5, 2.0), (1.2, 2.3, 0.4), (0.5, 1.0, 2.0), (2.5, 0.7, 1.3), (1.0, 3.0, 5.0), (0.3, 2.0, 0.05), (3.0, 3.0, 0.8), (0.8, -0.5, 1.7))], [float(sp.log_wright_bessel(a, b, x)) for a, b, x in ((0.5, 1.0, 2.0), (1.5, 0.7, 3.0), (0.2, 2.0, 0.5), (2.0, 1.0, 5.0))]]")
case("sp.x_airy_zeros", "r=[[a.tolist() for a in sp.ai_zeros(6)], [a.tolist() for a in sp.bi_zeros(6)]] + [f(5).tolist() for f in (sp.ber_zeros, sp.bei_zeros, sp.ker_zeros, sp.kei_zeros, sp.berp_zeros, sp.beip_zeros, sp.kerp_zeros, sp.keip_zeros)]")
case("sp.q_integrals", "r=[[[float(v) for v in f(x)] if f not in (sp.itstruve0, sp.itmodstruve0) else float(f(x)) for x in (0.3, 1.0, 2.5, 6.0)] for f in (sp.iti0k0, sp.it2i0k0, sp.itj0y0, sp.it2j0y0, sp.itstruve0, sp.itmodstruve0)]")
case("sp.x_riccati", "r=[[a.tolist() for a in f(5, x)] for f in (sp.riccati_jn, sp.riccati_yn) for x in (0.5, 2.0, 7.3)]")
case("sp.x_lmbda", "r=[[a.tolist() for a in sp.lmbda(v, x)] for v in (0.0, 2.5, 3.0) for x in (0.7, 2.0, 5.0)]")
case("sp.x_hankelp", "r=[[float(np.real(z)), float(np.imag(z))] for f in (sp.h1vp, sp.h2vp) for v, x, n in ((0.0, 1.5, 1), (1.5, 2.0, 1), (2.0, 3.0, 2), (0.5, 4.0, 3), (1.0, 2.5, 0)) for z in [f(v, x, n)]]")
case("sp.x_small", "r=[[float(sp.besselpoly(a, l, nu)) for a, l, nu in ((1.0, 0.0, 0.0), (0.5, 1.0, 2.0), (2.0, 0.5, 1.5), (1.5, 0.2, 0.3), (3.0, 2.0, 0.0))], [float(sp.diric(x, n)) for x, n in ((0.3, 5), (1.0, 4), (np.pi, 5), (2 * np.pi, 5), (2 * np.pi, 4), (0.0, 3), (1.0, 0), (1.0, 2.5))], [float(sp.nbdtri(k, n, p)) for k, n, p in ((2, 3, 0.4), (5, 2, 0.9), (0, 4, 0.1))], sp.bernoulli(10).tolist(), sp.euler(10).tolist(), [float(sp.stirling2(n, k)) for n, k in ((5, 2), (10, 3), (0, 0), (6, 6), (4, 7), (12, 5))], [float(sp.softplus(x)) for x in (-40.0, -1.0, 0.0, 2.0, 50.0)], [float(sp.sinc(x)) for x in (0.0, 0.3, -1.5, 2.0)], sp.softmax(np.array([1.0, 2.0, -1.0, 0.5])).tolist(), sp.log_softmax(np.array([1.0, 2.0, -1.0, 0.5])).tolist(), float(sp.logsumexp(np.array([1000.0, 1000.5, 999.0]))), float(sp.logsumexp(np.array([-1000.0, -1001.0]))), [float(sp.expm1(x)) for x in (1e-10, 1.0)], [float(sp.log1p(x)) for x in (1e-10, 1.0)]]")
# hypergeometric family (sp.x_*: compared to 1e-9 and a small absolute tolerance)
_H1 = [(0.5, 1.5, -3.0), (1.0, 2.0, 0.5), (2.5, 1.5, 4.0), (-2.0, 3.0, 1.7), (0.3, 4.5, -10.0), (1.5, 1.5, 2.0), (3.0, 2.0, -0.2), (0.7, 0.2, 5.0), (1.2, 3.4, 20.0), (-0.5, 2.5, -6.0)]
case("sp.x_hyp1f1", f"r=sp.hyp1f1(np.array({[a for a, b, x in _H1]!r}),np.array({[b for a, b, x in _H1]!r}),np.array({[x for a, b, x in _H1]!r}))")
_H0 = [(1.5, 0.3), (2.0, -0.7), (0.5, 4.0), (3.5, -9.0), (1.0, 25.0), (2.5, 0.0), (4.0, 100.0), (1.2, -40.0)]
case("sp.x_hyp0f1", f"r=sp.hyp0f1(np.array({[a for a, z in _H0]!r}),np.array({[z for a, z in _H0]!r}))")
_H2 = [(0.5, 1.5, 2.5, 0.3), (1.0, 1.0, 2.0, 0.5), (0.5, 0.5, 1.0, 0.9), (2.0, 3.0, 4.5, 0.99), (1.0, 2.0, 3.0, 0.999), (0.3, 0.7, 2.0, -0.5), (1.5, 2.5, 0.5, -3.0),
       (0.5, 1.0, 1.5, -10.0), (-3.0, 2.0, 1.5, 0.8), (1.0, 1.0, 2.0, -0.99), (0.25, 0.75, 1.25, 0.95), (2.0, 2.0, 5.0, 0.0), (1.0, 2.0, 5.0, 1.0), (0.5, 0.5, 3.0, 1.0), (3.0, 1.0, 2.0, 0.6),
       (1.5, 1.5, 3.0, 0.9999)]
case("sp.x_hyp2f1", f"r=sp.hyp2f1(np.array({[a for a, b, c, x in _H2]!r}),np.array({[b for a, b, c, x in _H2]!r}),np.array({[c for a, b, c, x in _H2]!r}),np.array({[x for a, b, c, x in _H2]!r}))")
_LP = [(0, 0.0, 0.3), (0, 2.0, 0.3), (1, 2.0, 0.3), (2, 3.5, 0.3), (2, 2.0, -0.6), (3, 5.0, 0.9), (1, 0.5, -0.8), (0, 3.7, 0.2), (2, 4.0, 1.0), (0, 1.5, 1.0), (4, 6.0, 0.1), (-1, 3.0, 0.4)]
case("sp.x_lpmv", f"r=sp.lpmv(np.array({[float(m) for m, v, x in _LP]!r}),np.array({[v for m, v, x in _LP]!r}),np.array({[x for m, v, x in _LP]!r}))")
_SH = [(0, 0, 0.3, 0.4), (1, 0, 0.5, 1.0), (1, 1, 0.5, 1.0), (1, -1, 0.5, 1.0), (3, 2, 1.1, 2.0), (3, -2, 1.1, 2.0), (5, 3, 2.5, -1.0), (8, 4, 0.7, 0.3), (10, 0, 1.3, 0.0), (4, 5, 1.0, 1.0)]
case("sp.x_sph_harm_y", f"r=sp.sph_harm_y(np.array({[n for n, m, t, p in _SH]!r}),np.array({[m for n, m, t, p in _SH]!r}),np.array({[t for n, m, t, p in _SH]!r}),np.array({[p for n, m, t, p in _SH]!r}))\nr=(r.real.tolist(),r.imag.tolist())")
_WZ = [0.0 + 0.0j, 1.0 + 0.5j, -1.0 + 0.5j, 0.1 + 0.1j, 2.0 + 0.0j, 3.0 + 1.0j, 5.0 + 0.2j, 0.5 - 0.5j, -2.0 - 1.0j, 10.0 + 3.0j, 0.0 + 4.0j, 7.5 + 0.0j, 1.0 + 2.0j, 0.3 + 7.0j, -4.0 + 4.0j]
case("sp.x_wofz", f"r=sp.wofz(np.array({_WZ!r}))\nr=(r.real.tolist(),r.imag.tolist())")


_KV = [0.0, 0.1, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 8.0]
for _f in ["ber", "bei", "ker", "kei"]:
    case(f"sp.x_{_f}", f"r=sp.{_f}(np.array({_KV!r}))")
_SV = [(0.0, 0.5), (1.0, 1.0), (0.5, 2.5), (2.0, 3.0), (-0.5, 1.5), (3.0, 6.0), (1.5, 0.0), (0.0, 8.0)]
case("sp.x_struve", f"r=sp.struve(np.array({[v for v, x in _SV]!r}),np.array({[x for v, x in _SV]!r}))")
case("sp.x_modstruve", f"r=sp.modstruve(np.array({[v for v, x in _SV]!r}),np.array({[x for v, x in _SV]!r}))")
for _x in [0.4, 1.7, -0.5, 0.0, 5.0]:
    case(f"sp.x_lqn_{_x}", f"_q,_d=sp.lqn(5, {_x}); r=[_q.tolist(), _d.tolist()]")
case("sp.x_zeros", "r=[sp.jn_zeros(n, 4).tolist() for n in (0, 1, 3, 7)] + [sp.yn_zeros(n, 3).tolist() for n in (0, 2)] + [sp.jnp_zeros(n, 3).tolist() for n in (0, 1, 4)] + [sp.ynp_zeros(n, 3).tolist() for n in (0, 1)]")
case("sp.x_agm", "r=sp.agm(np.array([1.0, 2.0, 0.5, 10.0, 1e-3, 0.0, -1.0, -2.0, 3.0]), np.array([2.0, 2.0, 7.0, 1e-2, 5.0, 1.0, -3.0, 1.0, 3.0])).tolist()")
case("sp.x_exprel", "r=sp.exprel(np.array([-30.0, -1.0, -1e-10, 0.0, 1e-10, 0.5, 1.0, 10.0, 700.0])).tolist()")
case("sp.x_kn", "r=[sp.kn(n, np.array([0.1, 0.5, 1.0, 2.5, 8.0])).tolist() for n in (0, 1, 2, 5)]")
case("sp.x_ndtri_exp", "r=sp.ndtri_exp(np.array([-1e-10, -1e-3, -0.05, -0.5, -1.5, -2.5, -5.0, -20.0, -100.0, -1000.0, 0.0, 0.5])).tolist()")
case("sp.x_owens_t", "_h=np.array([0.0, 0.5, 1.0, 2.0, 3.5, -1.0, 0.7, 1.5, 0.0, 2.5]); _a=np.array([0.5, 0.5, 2.0, 0.3, 1.0, 1.5, -0.8, 10.0, 3.0, 0.0]); r=sp.owens_t(_h, _a).tolist()")
case("sp.x_voigt", "r=[sp.voigt_profile(np.array([-3.0, -1.0, 0.0, 0.5, 2.0, 6.0]), s, g).tolist() for s, g in ((1.0, 0.5), (0.3, 2.0), (2.0, 0.0), (0.0, 1.5), (1.0, 1e-3))]")
case("sp.x_hankel", "r=[[f(v, x).real.tolist() for v in (0.0, 1.0, 2.5)] + [f(v, x).imag.tolist() for v in (0.0, 1.0, 2.5)] for f in (sp.hankel1, sp.hankel2, sp.hankel1e, sp.hankel2e) for x in (np.array([0.5, 1.0, 3.0, 12.0]),)]")
case("sp.x_kelvin_deriv", "_x=np.array([0.1, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0]); r=[sp.berp(_x).tolist(), sp.beip(_x).tolist(), sp.kerp(_x).tolist(), sp.keip(_x).tolist(), [[c.real, c.imag] for c in sp.kelvin(2.0)]]")
case("sp.x_wrightomega", "r=sp.wrightomega(np.array([-1000.0, -50.0, -10.0, -2.0, -0.5, 0.0, 1.0, 1.0 + 1e-8, 3.0, 20.0, 1e3, 1e8])).tolist()")
case("sp.x_wright_bessel", "r=[sp.wright_bessel(a, b, x).tolist() for a, b in ((0.5, 1.0), (1.0, 2.0), (2.5, 0.3), (0.1, 0.0))] if False else [sp.wright_bessel(np.array([0.5, 1.0, 2.5, 0.1, 1.5]), np.array([1.0, 2.0, 0.3, 0.5, 4.0]), np.array([0.0, 0.5, -2.0, 4.0, 9.0])).tolist()]")
case("sp.x_smirnov", "r=[[float(sp.smirnov(n, d)) for d in (0.0, 0.05, 0.2, 0.5, 0.9, 1.0)] for n in (1, 2, 5, 10, 40)] + [[float(sp.smirnovi(n, p)) for p in (0.99, 0.5, 0.1, 0.01, 1e-5)] for n in (3, 10, 40)]")
case("sp.y_inverse", "r=[float(v) for v in (sp.bdtrik(0.4, 10, 0.3), sp.bdtrik(0.9, 25, 0.6), sp.bdtrin(3.0, 0.4, 0.3), sp.bdtrin(1.0, 0.1, 0.05), sp.pdtrik(0.4, 3.2), sp.pdtrik(0.95, 12.0), sp.gdtria(0.4, 2.0, 1.5), sp.gdtria(0.9, 0.7, 3.0), sp.gdtrib(1.2, 0.4, 1.5), sp.gdtrib(0.3, 0.8, 9.0), sp.gdtrix(1.2, 2.0, 0.4), sp.gdtrix(0.5, 3.5, 0.99), sp.chdtriv(0.4, 3.0), sp.chdtriv(0.05, 12.0), sp.stdtridf(0.65, 0.5), sp.stdtridf(0.975, 2.0), sp.fdtridfd(3.0, 0.4, 1.2), sp.fdtridfd(5.0, 0.9, 3.0), sp.btdtria(0.4, 2.0, 0.3), sp.btdtria(0.9, 0.5, 0.8), sp.btdtrib(1.5, 0.4, 0.3), sp.btdtrib(3.0, 0.8, 0.5), sp.nbdtrik(0.4, 3.0, 0.5), sp.nbdtrik(0.9, 7.5, 0.3), sp.nbdtrin(4.0, 0.4, 0.5), sp.nbdtrin(10.0, 0.7, 0.2))]")
case("sp.y_chndtr", "r=[[float(sp.chndtr(x, df, nc)) for x, df, nc in ((3.0, 4.0, 1.5), (0.5, 1.0, 0.1), (10.0, 3.0, 5.0), (50.0, 10.0, 30.0), (1.0, 2.0, 0.0), (25.0, 6.5, 12.0))], [float(sp.chndtrix(p, df, nc)) for p, df, nc in ((0.4, 4.0, 1.5), (0.95, 2.0, 7.0), (0.05, 8.0, 3.0))], [float(sp.chndtridf(x, p, nc)) for x, p, nc in ((3.0, 0.4, 1.5), (12.0, 0.5, 4.0))], [float(sp.chndtrinc(x, df, p)) for x, df, p in ((3.0, 4.0, 0.4), (9.0, 3.0, 0.2))]]")
G_ERF = [-30.0, -10.0, -5.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, -0.1, -1e-10, 0.0, 1e-10, 0.1, 0.5, 1.0, 1.5, 1.9999, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 27.0, 30.0, INF, -INF, NAN]
for _f in ["erf", "erfc", "erfcx", "erfi", "dawsn"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({G_ERF!r}))")
G_ERFINV = [-1.0, -0.999999, -0.99, -0.9, -0.5, -0.1, -1e-10, 0.0, 1e-10, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999, 1 - 1e-10, 1 - 1e-15, 1.0, 1.5, NAN]
case("sp.erfinv", f"r=sp.erfinv(np.array({G_ERFINV!r}))")
G_ERFCINV = [0.0, 1e-300, 1e-100, 1e-20, 1e-10, 0.01, 0.1, 0.5, 1.0, 1.5, 1.9, 2 - 1e-10, 2.0, 3.0, -1.0, NAN]
case("sp.erfcinv", f"r=sp.erfcinv(np.array({G_ERFCINV!r}))")
G_NDTR = [-40.0, -20.0, -10.0, -5.0, -2.0, -1.0, -1e-5, 0.0, 1e-5, 1.0, 2.0, 5.0, 10.0, 38.0, INF, -INF, NAN]
for _f in ["ndtr", "log_ndtr"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({G_NDTR!r}))")
G_NDTRI = [0.0, 1e-300, 1e-20, 1e-10, 1e-3, 0.1, 0.3, 0.5, 0.7, 0.9, 0.999, 1 - 1e-10, 1.0, -1.0, 2.0, NAN]
case("sp.ndtri", f"r=sp.ndtri(np.array({G_NDTRI!r}))")
G_FRESNEL = [-10.0, -3.0, -1.5, -1.0, -0.1, 0.0, 0.1, 0.5, 1.0, 1.4999, 1.5, 1.5001, 2.0, 3.0, 5.0, 10.0, 50.0, INF, -INF, NAN]
case("sp.fresnel", f"r=sp.fresnel(np.array({G_FRESNEL!r}))")


G_SIG = [-800.0, -40.0, -5.0, -1.0, -1e-10, 0.0, 1e-10, 1.0, 5.0, 40.0, 800.0, INF, -INF, NAN]
case("sp.expit", f"r=sp.expit(np.array({G_SIG!r}))")
case("sp.log_expit", f"r=sp.log_expit(np.array({G_SIG!r}))")
case("sp.logit", f"r=sp.logit(np.array({[-0.5, 0.0, 1e-300, 1e-10, 0.1, 0.3, 0.4999999999, 0.5, 0.6, 0.7, 0.9, 1 - 1e-10, 1.0, 1.5, NAN]!r}))")
_XY = [(0.0, 0.0), (0.0, 2.0), (0.0, -1.0), (0.0, NAN), (2.0, 3.0), (2.0, 0.0), (2.0, -1.0), (-2.0, 3.0), (1e-300, 1e-300), (INF, 2.0), (3.0, INF), (NAN, 1.0), (1.5, 0.5), (0.5, 1.5), (4.0, 4.0)]
for _f in ["xlogy", "xlog1py", "rel_entr", "kl_div", "huber", "pseudo_huber", "powm1", "boxcox", "boxcox1p", "inv_boxcox", "inv_boxcox1p"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b in _XY]!r}),np.array({[b for a, b in _XY]!r}))")
case("sp.entr", f"r=sp.entr(np.array({[-1.0, 0.0, 1e-300, 0.1, 0.5, 1.0, 2.0, 100.0, INF, NAN]!r}))")
G_EXP = [-1075.0, -3.5, 0.0, 1.0, 3.5, 100.0, 308.0, 309.0, INF, -INF, NAN]
case("sp.exp2", f"r=sp.exp2(np.array({G_EXP!r}))")
case("sp.exp10", f"r=sp.exp10(np.array({G_EXP!r}))")
case("sp.cosm1", f"r=sp.cosm1(np.array({[-1e5, -1.0, -1e-5, 0.0, 1e-5, 1.0, 100.0, INF, NAN]!r}))")
G_DEG = [-720.0, -450.0, -360.0, -270.0, -180.0, -90.0, -45.0, -1e-10, 0.0, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0, 270.0, 360.0, 450.0, 720.0, 1e6, INF, NAN]
for _f in ["sindg", "cosdg", "tandg", "cotdg"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({G_DEG!r}))")
case("sp.radian", "r=sp.radian(np.array([0.0,45.0,180.0,10.0]),np.array([0.0,30.0,0.0,59.0]),np.array([0.0,0.0,30.0,59.5]))")
case("sp.round", f"r=sp.round(np.array({[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.4999, 1e20, INF, NAN]!r}))")
_NK = [(5.0, 2.0), (10.0, 5.0), (0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (5.0, 6.0), (-5.0, 2.0), (5.0, -1.0), (30.0, 15.0), (100.0, 50.0), (1000.0, 3.0), (5.5, 2.0), (5.0, 2.5), (-3.5, 2.0), (1e5, 2.0), (60.0, 30.0), (200.0, 100.0), (NAN, 1.0)]
case("sp.binom", f"r=sp.binom(np.array({[a for a, b in _NK]!r}),np.array({[b for a, b in _NK]!r}))")
case("sp.comb", f"r=sp.comb(np.array({[a for a, b in _NK]!r}),np.array({[b for a, b in _NK]!r}))")
case("sp.comb_rep", f"r=sp.comb(np.array({[a for a, b in _NK]!r}),np.array({[b for a, b in _NK]!r}),repetition=True)")
case("sp.perm", f"r=sp.perm(np.array({[a for a, b in _NK]!r}),np.array({[b for a, b in _NK]!r}))")
case("sp.comb_exact", "r=[int(sp.comb(n,k,exact=True)) for n,k in [(5,2),(10,5),(0,0),(5,0),(5,5),(5,6),(30,15),(100,50),(1000,3),(60,30)]]")
case("sp.comb_exact_rep", "r=[int(sp.comb(n,k,exact=True,repetition=True)) for n,k in [(5,2),(10,5),(0,0),(5,0),(0,5),(30,15)]]")
case("sp.perm_exact", "r=[int(sp.perm(n,k,exact=True)) for n,k in [(5,2),(10,5),(0,0),(5,0),(5,5),(5,6),(30,15)]]")
case("sp.factorial", f"r=sp.factorial(np.array({[-1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 170.0, 171.0, 2.5, NAN]!r}))")
case("sp.factorial_exact", "r=[int(sp.factorial(n,exact=True)) for n in [0,1,2,5,10,20,25,30,34]]")
case("sp.factorial2", "r=sp.factorial2(np.array([-1, 0, 1, 2, 5, 10, 20, 21, 100, 170])).tolist()")
case("sp.factorialk", "r=sp.factorialk(np.array([-1, 0, 1, 2, 5, 10, 20, 21, 30]),3).tolist()")


_GA = [(0.5, 0.0), (0.5, 0.1), (0.5, 1.0), (0.5, 5.0), (1.0, 1.0), (2.0, 0.5), (2.0, 5.0), (5.0, 2.0), (5.0, 5.0), (5.0, 20.0), (10.0, 10.0), (50.0, 49.0), (50.0, 60.0), (100.0, 100.0), (1000.0, 950.0), (1000.0, 1050.0), (1e5, 1e5), (1e-3, 1e-3), (1e-10, 5.0), (0.0, 1.0), (3.0, INF), (INF, 3.0), (-1.0, 1.0), (1.0, -1.0), (NAN, 1.0), (30.0, 1e-3), (2.5, 40.0)]
case("sp.gammainc", f"r=sp.gammainc(np.array({[a for a, x in _GA]!r}),np.array({[x for a, x in _GA]!r}))")
case("sp.gammaincc", f"r=sp.gammaincc(np.array({[a for a, x in _GA]!r}),np.array({[x for a, x in _GA]!r}))")
_GI = [(0.5, 0.1), (0.5, 0.5), (0.5, 0.9), (1.0, 0.5), (2.0, 0.01), (2.0, 0.99), (5.0, 0.5), (5.0, 1e-5), (5.0, 1 - 1e-5), (10.0, 0.3), (50.0, 0.5), (100.0, 0.999), (1000.0, 0.5), (0.1, 0.5), (0.01, 0.1), (3.0, 0.0), (3.0, 1.0), (0.0, 0.5), (-1.0, 0.5), (3.0, 1.5), (3.0, NAN)]
case("sp.gammaincinv", f"r=sp.gammaincinv(np.array({[a for a, y in _GI]!r}),np.array({[y for a, y in _GI]!r}))")
case("sp.gammainccinv", f"r=sp.gammainccinv(np.array({[a for a, y in _GI]!r}),np.array({[y for a, y in _GI]!r}))")
_BI = [(0.5, 0.5, 0.0), (0.5, 0.5, 0.3), (0.5, 0.5, 1.0), (1.0, 1.0, 0.4), (2.0, 3.0, 0.5), (2.0, 3.0, 0.9), (10.0, 5.0, 0.7), (5.0, 10.0, 0.3), (100.0, 200.0, 0.33), (100.0, 200.0, 0.4), (1000.0, 1000.0, 0.5), (1000.0, 1000.0, 0.52), (0.1, 0.1, 0.5), (0.1, 5.0, 0.01), (50.0, 0.5, 0.99), (1e-3, 1e-3, 0.5), (0.0, 1.0, 0.5), (1.0, 0.0, 0.5), (-1.0, 1.0, 0.5), (1.0, 1.0, 1.5), (NAN, 1.0, 0.5), (3.0, 4.0, 1e-10), (3.0, 4.0, 1 - 1e-10)]
for _f in ["betainc", "betaincc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b, x in _BI]!r}),np.array({[b for a, b, x in _BI]!r}),np.array({[x for a, b, x in _BI]!r}))")
_BII = [(0.5, 0.5, 0.1), (0.5, 0.5, 0.5), (1.0, 1.0, 0.4), (2.0, 3.0, 0.5), (2.0, 3.0, 0.99), (10.0, 5.0, 0.7), (5.0, 10.0, 0.01), (100.0, 200.0, 0.5), (1000.0, 1000.0, 0.2), (0.1, 0.1, 0.5), (0.1, 5.0, 0.3), (50.0, 0.5, 0.9), (1e-3, 1e-3, 0.4), (3.0, 4.0, 0.0), (3.0, 4.0, 1.0), (0.0, 1.0, 0.5), (3.0, 4.0, 1.5), (3.0, 4.0, 1e-8), (3.0, 4.0, 1 - 1e-8)]
for _f in ["betaincinv", "betainccinv"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b, x in _BII]!r}),np.array({[b for a, b, x in _BII]!r}),np.array({[x for a, b, x in _BII]!r}))")


_EM = [-1e10, -100.0, -10.0, -1.0, -0.5, -1e-5, 0.0, 1e-10, 1e-5, 0.1, 0.5, 0.9, 0.99, 0.999999, 1 - 1e-12, 1.0, 1.5, NAN]
for _f in ["ellipk", "ellipe"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({_EM!r}))")
case("sp.ellipkm1", f"r=sp.ellipkm1(np.array({[0.0, 1e-300, 1e-20, 1e-10, 0.01, 0.5, 1.0, 2.0, 100.0, 1e10, -1.0, NAN]!r}))")
_EP = [(0.3, 0.5), (1.0, 0.5), (1.5, 0.9), (1.5707963267948966, 0.5), (2.0, 0.5), (3.0, 0.2), (10.0, 0.5), (-1.0, 0.7), (0.5, -2.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0), (1.2, 2.0), (0.0, 0.5), (12.566370614359172, 0.5), (0.5, 0.999999), (NAN, 0.5), (1.0, NAN)]
for _f in ["ellipkinc", "ellipeinc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b in _EP]!r}),np.array({[b for a, b in _EP]!r}))")
_EJ = [(0.3, 0.5), (1.0, 0.5), (2.0, 0.9), (0.0, 0.5), (1.0, 0.00001), (1.0, 0.99999), (1.0, 0.0), (1.0, 1.0), (5.0, 0.5), (-1.0, 0.5), (1.0, 2.0), (1.0, -1.0), (0.5, 0.0001), (0.5, 0.9999), (10.0, 0.3), (NAN, 0.5)]
case("sp.ellipj", f"r=sp.ellipj(np.array({[a for a, b in _EJ]!r}),np.array({[b for a, b in _EJ]!r}))")
_RC = [(0.0, 1.0), (1.0, 1.0), (2.0, 3.0), (0.25, 2.0), (3.0, 0.5), (1e-5, 1e5), (1e5, 1e-5), (4.0, -2.0), (0.0, 0.0), (-1.0, 1.0), (1.0, 0.0), (INF, 1.0)]
case("sp.elliprc", f"r=sp.elliprc(np.array({[a for a, b in _RC]!r}),np.array({[b for a, b in _RC]!r}))")
_R3 = [(0.0, 1.0, 2.0), (1.0, 1.0, 1.0), (1.0, 2.0, 3.0), (0.5, 0.5, 4.0), (1e-5, 1e5, 1.0), (2.0, 3.0, 4.0), (0.0, 0.0, 1.0), (0.0, 2.0, 2.0), (1e3, 1e-3, 1.0), (-1.0, 1.0, 1.0), (NAN, 1.0, 1.0), (1.0, 2.0, 0.0)]
case("sp.elliprf", f"r=sp.elliprf(np.array({[a for a, b, c in _R3]!r}),np.array({[b for a, b, c in _R3]!r}),np.array({[c for a, b, c in _R3]!r}))")
case("sp.elliprd", f"r=sp.elliprd(np.array({[a for a, b, c in _R3]!r}),np.array({[b for a, b, c in _R3]!r}),np.array({[c for a, b, c in _R3]!r}))")
case("sp.elliprg", f"r=sp.elliprg(np.array({[a for a, b, c in _R3]!r}),np.array({[b for a, b, c in _R3]!r}),np.array({[c for a, b, c in _R3]!r}))")
_R4 = [(0.0, 1.0, 2.0, 3.0), (2.0, 3.0, 4.0, 5.0), (1.0, 1.0, 1.0, 1.0), (0.5, 1.0, 2.0, 0.25), (1e-3, 1.0, 100.0, 10.0), (2.0, 3.0, 4.0, -1.0), (2.0, 3.0, 4.0, -0.5), (0.0, 2.0, 3.0, -2.0), (1.0, 2.0, 3.0, 0.0), (-1.0, 2.0, 3.0, 1.0), (5.0, 5.0, 5.0, 2.0)]
case("sp.elliprj", f"r=sp.elliprj(np.array({[a for a, b, c, d in _R4]!r}),np.array({[b for a, b, c, d in _R4]!r}),np.array({[c for a, b, c, d in _R4]!r}),np.array({[d for a, b, c, d in _R4]!r}))")


_BV = [0.0, 0.3, 0.5, 1.0, 2.0, 3.7, 10.0, 25.5, 100.0, -0.5, -1.0, -2.3, -10.5]
_BX = [1e-5, 0.1, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0, 1000.0, 10000.0, 0.0, -1.0, INF, NAN]
_BP = [(v, x) for v in _BV for x in _BX]
for _f in ["jv", "yv", "iv", "kv", "jve", "yve", "ive", "kve"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[v for v, x in _BP]!r}),np.array({[x for v, x in _BP]!r}))")
for _f in ["j0", "j1", "y0", "y1", "i0", "i1", "k0", "k1", "i0e", "i1e", "k0e", "k1e"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({_BX + [-5.0, 700.0, 800.0]!r}))")
_BN = [(n, x) for n in [0, 1, 2, 5, 10, 50, -1, -3] for x in [0.0, 0.1, 1.0, 5.0, 20.0, 100.0, -2.0, 1e4]]
case("sp.jn", f"r=sp.jn(np.array({[n for n, x in _BN]!r}),np.array({[x for n, x in _BN]!r}))")
case("sp.yn", f"r=sp.yn(np.array({[n for n, x in _BN]!r}),np.array({[x for n, x in _BN]!r}))")
for _f in ["jvp", "yvp", "ivp", "kvp"]:
    for _n in [1, 2, 3]:
        case(f"sp.{_f}_{_n}", f"r=np.array([sp.{_f}(v,x,{_n}) for v,x in {[(0.0, 1.0), (0.5, 2.0), (1.0, 0.7), (2.5, 5.0), (10.0, 12.0), (3.3, 30.0), (0.0, 0.1)]!r}])")
_SN = [(n, x) for n in [0, 1, 2, 5, 10] for x in [0.0, 0.1, 1.0, 5.0, 20.0, 100.0, -2.0]]
for _f in ["spherical_jn", "spherical_yn", "spherical_in", "spherical_kn"]:
    case(f"sp.{_f}", f"r=np.array([sp.{_f}(n,x) for n,x in {_SN!r}])")
_AX = [-1000.0, -50.0, -10.0, -5.0, -2.5, -2.0, -1.9, -1.0, -0.1, -1e-10, 0.0, 1e-10, 0.1, 1.0, 1.9, 2.0, 2.5, 5.0, 10.0, 50.0, 100.0, 105.0, 120.0, INF, -INF, NAN]
case("sp.airy", f"r=sp.airy(np.array({_AX!r}))")
case("sp.airye", f"r=sp.airye(np.array({_AX[:-3] + [NAN]!r}))")


_EX = [-50.0, -5.0, -1.0, -0.1, -1e-10, 0.0, 1e-10, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 40.0, 41.0, 100.0, 700.0, 720.0, INF, -INF, NAN]
for _f in ["exp1", "expi"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({_EX!r}))")
for _n in [0, 1, 2, 3, 5, 10]:
    case(f"sp.expn_{_n}", f"r=sp.expn({_n},np.array({_EX!r}))")
case("sp.sici", f"r=sp.sici(np.array({_EX!r}))")
case("sp.shichi", f"r=sp.shichi(np.array({_EX!r}))")
case("sp.spence", f"r=sp.spence(np.array({[-1.0, 0.0, 1e-10, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 10.0, 100.0, 1e10, INF, NAN]!r}))")
_LW = [-0.36787944117144233, -0.3, -0.2, -0.1, -1e-10, 1e-10, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1e10, 1e100, 2.718281828459045]
for _k in [0, -1, 1]:
    case(f"sp.lambertw_{_k}", f"r=c2(sp.lambertw(np.array({_LW!r}),{_k}))")
case("sp.lambertw_complex", "r=c2(sp.lambertw(np.array([-1.0+0j,-2.0+0j,1j,-1j,1+1j,-1-5j,0.5-0.5j,-10+0j]),0))")
_BD = [(0.0, 5.0, 0.3), (2.0, 5.0, 0.3), (2.5, 5.0, 0.3), (4.0, 5.0, 0.3), (5.0, 5.0, 0.3), (-1.0, 5.0, 0.3), (10.0, 100.0, 0.05), (50.0, 100.0, 0.5), (3.0, 10.0, 0.0), (3.0, 10.0, 1.0), (3.0, 10.0, 1.5), (3.0, 4.5, 0.5)]
for _f in ["bdtr", "bdtrc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b, c in _BD]!r}),np.array({[b for a, b, c in _BD]!r}),np.array({[c for a, b, c in _BD]!r}))")
_BDI = [(2.0, 5.0, 0.5), (0.0, 5.0, 0.1), (4.0, 5.0, 0.9), (10.0, 100.0, 0.3), (50.0, 100.0, 0.5), (2.0, 5.0, 0.0), (2.0, 5.0, 1.0), (6.0, 5.0, 0.5)]
case("sp.bdtri", f"r=sp.bdtri(np.array({[a for a, b, c in _BDI]!r}),np.array({[b for a, b, c in _BDI]!r}),np.array({[c for a, b, c in _BDI]!r}))")
_PD = [(0.0, 1.0), (2.0, 1.0), (2.5, 3.0), (10.0, 5.0), (10.0, 50.0), (100.0, 100.0), (-1.0, 2.0), (3.0, 0.0), (3.0, -1.0), (1000.0, 950.0)]
for _f in ["pdtr", "pdtrc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b in _PD]!r}),np.array({[b for a, b in _PD]!r}))")
case("sp.pdtri", f"r=sp.pdtri(np.array({[0.0, 2.0, 10.0, 100.0, 3.0, 3.0]!r}),np.array({[0.5, 0.3, 0.9, 0.1, 0.0, 1.0]!r}))")
_CH = [(1.0, 0.5), (2.0, 2.0), (5.0, 3.0), (10.0, 20.0), (100.0, 90.0), (3.5, 1.2), (1.0, 0.0), (0.5, 1.0), (5.0, -1.0)]
for _f in ["chdtr", "chdtrc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b in _CH]!r}),np.array({[b for a, b in _CH]!r}))")
case("sp.chdtri", f"r=sp.chdtri(np.array({[1.0, 2.0, 5.0, 10.0, 100.0, 3.5]!r}),np.array({[0.5, 0.05, 0.3, 0.01, 0.9, 0.2]!r}))")
_FD = [(1.0, 1.0, 1.0), (5.0, 10.0, 2.0), (10.0, 5.0, 0.5), (2.0, 100.0, 3.0), (50.0, 50.0, 1.2), (3.5, 7.5, 1.7), (5.0, 10.0, 0.0), (0.5, 1.0, 1.0)]
for _f in ["fdtr", "fdtrc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b, c in _FD]!r}),np.array({[b for a, b, c in _FD]!r}),np.array({[c for a, b, c in _FD]!r}))")
case("sp.fdtri", f"r=sp.fdtri(np.array({[5.0, 10.0, 2.0, 50.0, 3.5]!r}),np.array({[10.0, 5.0, 100.0, 50.0, 7.5]!r}),np.array({[0.5, 0.95, 0.99, 0.3, 0.8]!r}))")
_GD = [(1.0, 1.0, 1.0), (2.0, 3.0, 1.5), (0.5, 0.5, 2.0), (3.0, 10.0, 4.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 1.0)]
for _f in ["gdtr", "gdtrc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b, c in _GD]!r}),np.array({[b for a, b, c in _GD]!r}),np.array({[c for a, b, c in _GD]!r}))")
_ST = [(1.0, 0.0), (1.0, 1.0), (1.0, -2.0), (5.0, 2.0), (5.0, -2.0), (30.0, 1.0), (2.5, 0.5), (100.0, 3.0), (3.0, INF), (3.0, -INF), (0.0, 1.0)]
case("sp.stdtr", f"r=sp.stdtr(np.array({[a for a, b in _ST]!r}),np.array({[b for a, b in _ST]!r}))")
case("sp.stdtrit", f"r=sp.stdtrit(np.array({[1.0, 1.0, 5.0, 5.0, 30.0, 2.5, 100.0, 3.0, 3.0, 3.0]!r}),np.array({[0.5, 0.75, 0.95, 0.05, 0.6, 0.99, 0.3, 0.0, 1.0, 1e-6]!r}))")
_NB = [(0.0, 3.0, 0.4), (2.0, 3.0, 0.4), (10.0, 3.0, 0.4), (5.0, 1.0, 0.5), (50.0, 10.0, 0.3), (-1.0, 3.0, 0.4)]
for _f in ["nbdtr", "nbdtrc"]:
    case(f"sp.{_f}", f"r=sp.{_f}(np.array({[a for a, b, c in _NB]!r}),np.array({[b for a, b, c in _NB]!r}),np.array({[c for a, b, c in _NB]!r}))")

_OX = [-1.0, -0.7, -0.3, 0.0, 0.2, 0.6, 0.9, 1.0, 1.5, 3.0]
_ON = [0, 1, 2, 3, 5, 10, 20]
for _f in ["legendre", "chebyt", "chebyu", "chebyc", "chebys", "hermite", "hermitenorm", "laguerre", "sh_legendre", "sh_chebyt", "sh_chebyu"]:
    case(f"sp.eval_{_f}", f"r=np.array([sp.eval_{_f}(n,x) for n in {_ON!r} for x in {_OX!r}])")
case("sp.eval_genlaguerre", f"r=np.array([sp.eval_genlaguerre(n,0.7,x) for n in {_ON!r} for x in {_OX!r}])")
case("sp.eval_gegenbauer", f"r=np.array([sp.eval_gegenbauer(n,0.8,x) for n in {_ON!r} for x in {_OX!r}])")
case("sp.eval_jacobi", f"r=np.array([sp.eval_jacobi(n,0.5,1.5,x) for n in {_ON!r} for x in {_OX!r}])")
case("sp.eval_sh_jacobi", f"r=np.array([sp.eval_sh_jacobi(n,2.0,1.5,x) for n in {_ON!r} for x in {_OX!r}])")
_RN = [1, 2, 3, 5, 10, 20]
for _f in ["legendre", "sh_legendre", "chebyt", "chebyu", "chebyc", "chebys", "hermite", "hermitenorm", "laguerre"]:
    case(f"sp.roots_{_f}", f"r=np.concatenate([np.concatenate(getattr(sp,'roots_{_f}')(n)[:2]) for n in {_RN!r}])")
case("sp.roots_genlaguerre", f"r=np.concatenate([np.concatenate(sp.roots_genlaguerre(n,0.7)[:2]) for n in {_RN!r}])")
case("sp.roots_jacobi", f"r=np.concatenate([np.concatenate(sp.roots_jacobi(n,0.5,1.5)[:2]) for n in {_RN!r}])")
case("sp.roots_gegenbauer", f"r=np.concatenate([np.concatenate(sp.roots_gegenbauer(n,0.8)[:2]) for n in {_RN!r}])")
for _f in ["sh_chebyt", "sh_chebyu"]:
    case(f"sp.roots_{_f}", f"r=np.concatenate([np.concatenate(getattr(sp,'roots_{_f}')(n)[:2]) for n in {_RN!r}])")
case("sp.roots_sh_jacobi", f"r=np.concatenate([np.concatenate(sp.roots_sh_jacobi(n,2.0,1.5)[:2]) for n in {_RN!r}])")
case("sp.y_nctdtr", "r=[[float(sp.nctdtr(df, nc, t)) for df, nc, t in ((5.0, 1.0, 2.0), (14.0, 0.24, 0.5), (3.0, -1.5, -0.7), (30.0, 2.0, 3.1), (8.5, 0.0, 1.2), (2.2, 4.0, 6.0))], [float(sp.nrdtrimn(p, sd, x)) for p, sd, x in ((0.3, 1.0, 2.0), (0.9, 2.5, -1.0), (0.5, 3.0, 4.0))], [float(sp.nrdtrisd(m, p, x)) for m, p, x in ((1.0, 0.7, 3.0), (3.0, 0.3, 1.0), (1.0, 0.01, -4.0), (0.0, 0.2, -1.0))], [float(sp.tklmbda(x, l)) for x, l in ((0.5, 0.3), (-0.4, 0.3), (1.2, 0.0), (0.2, 1.5), (-2.0, -0.5), (0.9, 2.0), (0.1, 3.13))]]")
case("sp.y_ncfdtr", "r=[[float(sp.ncfdtr(a, b, c, f)) for a, b, c, f in ((4.0, 6.0, 1.5, 2.2), (27.0, 27.0, 0.416, 1.1), (3.0, 10.0, 0.0, 0.8), (1.5, 2.5, 3.0, 4.0), (10.0, 4.0, 8.0, 3.5))]]")
case("sp.y_noncinv", "r=[[float(sp.nctdtridf(p, nc, t)) for p, nc, t in ((0.78, 1.0, 2.0), (0.6, 1.0, 2.0), (0.7, 0.5, 2.0))], [float(sp.nctdtrinc(df, p, t)) for df, p, t in ((5.0, 0.78, 2.0), (14.0, 0.4, 0.3))], [float(sp.nctdtrit(df, nc, p)) for df, nc, p in ((5.0, 1.0, 0.78), (14.0, 0.24, 0.05), (3.0, -1.5, 0.4))], [float(sp.ncfdtri(a, b, c, p)) for a, b, c, p in ((4.0, 6.0, 1.5, 0.71), (27.0, 27.0, 0.416, 0.5), (10.0, 4.0, 8.0, 0.9))], [float(sp.ncfdtridfd(a, p, c, f)) for a, p, c, f in ((4.0, 0.6, 1.5, 2.2), (10.0, 0.5, 1.0, 1.5), (3.0, 0.7, 2.0, 2.5))], [float(sp.ncfdtridfn(p, b, c, f)) for p, b, c, f in ((0.71, 6.0, 1.5, 2.2), (0.5, 8.0, 2.0, 1.1))], [float(sp.ncfdtrinc(a, b, p, f)) for a, b, p, f in ((4.0, 6.0, 0.71, 2.2), (10.0, 4.0, 0.3, 3.5), (10.0, 4.0, 0.6, 3.5))]]")


_FX = [[0.3, -1.2, 2.5, 0.0, 1.1, -0.7, 3.3, 0.9], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]
_FM = [[0.3, -1.2, 2.5, 0.0, 1.1], [1.0, 0.5, -0.25, 2.0, 4.0], [2.0, -3.0]]
for _f in ["dct", "dst", "idct", "idst"]:
    for _t in [1, 2, 3, 4]:
        for _nm in [None, "ortho", "forward"]:
            _xs = _FX + _FM
            case(f"ft.{_f}_{_t}_{_nm}", f"r=[sp_fft.{_f}(np.array(x),{_t},norm={_nm!r}).tolist() for x in {_xs!r}]")
_HX = "(lambda i: (np.array([(k * 7 % 5) - 2.0 for k in range(i)]) + 1j * np.array([(k * 3 % 4) - 1.5 for k in range(i)])))"
_HR = "np.array([((k * k) % 7) - 3.0 for k in range(12)]).reshape(3, 4)"
_HR3 = "np.array([((k * 5) % 11) - 5.0 for k in range(24)]).reshape(2, 3, 4)"
for _nm in ("backward", "ortho", "forward"):
    case(f"ft.hfft_nd_{_nm}", f"_x={_HX}(12).reshape(3, 4); _y={_HX}(24).reshape(2, 3, 4); r=[sp_fft.hfft2(_x, norm='{_nm}').tolist(), sp_fft.hfft2(_x, s=(4, 6), norm='{_nm}').tolist(), sp_fft.hfftn(_y, norm='{_nm}').tolist(), sp_fft.hfftn(_y, axes=(0, 2), norm='{_nm}').tolist(), sp_fft.hfftn(_y, s=(3, 5), axes=(1, 2), norm='{_nm}').tolist(), sp_fft.hfft2(_x, axes=(0, 1), norm='{_nm}').tolist()]")
    case(f"ft.ihfft_nd_{_nm}", f"_c=lambda y: [np.real(y).tolist(), np.imag(y).tolist()]; _x={_HR}; _y={_HR3}; r=[_c(sp_fft.ihfft2(_x, norm='{_nm}')), _c(sp_fft.ihfft2(_x, s=(4, 6), norm='{_nm}')), _c(sp_fft.ihfftn(_y, norm='{_nm}')), _c(sp_fft.ihfftn(_y, axes=(0, 2), norm='{_nm}')), _c(sp_fft.ihfftn(_y, s=(3, 5), axes=(1, 2), norm='{_nm}'))]")
case("ft.fht", "_r = np.logspace(-3, 1, 32); _d = np.log(_r[1] / _r[0]); _a = _r ** 1.5 * np.exp(-_r ** 2 / 2); _a2 = np.sin(3 * _r) * np.exp(-_r) + 0.1 * _r\n_off = [sp_fft.fhtoffset(_d, mu, initial=ini, bias=b) for mu, ini, b in ((0.0, 0.0, 0.0), (0.5, -2.0, 0.3), (1.5, 1.0, -0.2), (-0.5, 0.0, 0.0))]\n_o = [sp_fft.fht(_a, _d, 0.0), sp_fft.fht(_a, _d, 0.5, offset=_off[1], bias=0.3), sp_fft.fht(_a2, _d, 1.5, offset=0.2), sp_fft.fht(_a2[:31], _d, 1.0, offset=-0.3, bias=0.5), sp_fft.ifht(_a, _d, 0.0), sp_fft.ifht(_a2, _d, 1.5, offset=0.2, bias=-0.1), sp_fft.ifht(sp_fft.fht(_a, _d, 0.7, offset=0.4, bias=0.2), _d, 0.7, offset=0.4, bias=0.2)]\nr = [[v.tolist() for v in _o], [float(v) for v in _off]]")
case("ft.dct_axis0", "r=sp_fft.dct(np.arange(12.0).reshape(3,4)**2,2,axis=0)")
case("ft.dst_axis_last", "r=sp_fft.dst(np.arange(12.0).reshape(3,4)**2,3,axis=-1,norm='ortho')")
case("ft.dctn", "r=sp_fft.dctn(np.arange(12.0).reshape(3,4)**2,2)")
case("ft.idctn", "r=sp_fft.idctn(np.arange(12.0).reshape(3,4)**2,2,norm='ortho')")
case("ft.dstn", "r=sp_fft.dstn(np.arange(12.0).reshape(3,4)**2,1)")
case("ft.idstn", "r=sp_fft.idstn(np.arange(12.0).reshape(3,4)**2,4,norm='ortho')")
case("ft.dct_bad_type", "r=sp_fft.dct(np.arange(4.0),5)")
case("ft.dct1_single", "r=sp_fft.dct(np.array([1.0]),1)")
case("ft.next_fast_len", "r=[[sp_fft.next_fast_len(n, True), sp_fft.next_fast_len(n, False)] for n in [1,2,7,11,13,17,97,127,1021,10007,100003]]")
case("ft.prev_fast_len", "r=[[sp_fft.prev_fast_len(n, True), sp_fft.prev_fast_len(n, False)] for n in [1,2,7,11,13,17,97,127,1021,10007,100003]]")


import scipy.integrate as si
_QUADS = [
    ("sin", "np.sin(x)", "0", "np.pi"),
    ("gauss", "np.exp(-x*x)", "-np.inf", "np.inf"),
    ("invsqrt", "1/np.sqrt(x)", "0", "1"),
    ("log", "np.log(x)", "0", "1"),
    ("xexp", "x*np.exp(-x)", "0", "np.inf"),
    ("expneg", "np.exp(x)", "-np.inf", "0"),
    ("cos100", "np.cos(100*x)", "0", "1"),
    ("kink", "abs(x-0.3)", "0", "1"),
    ("lorentz", "1/(1+x*x)", "-np.inf", "np.inf"),
    ("reversed", "np.sin(x)", "np.pi", "0"),
    ("pow09", "x**-0.9", "0", "1"),
    ("expsin", "np.exp(-x)*np.sin(x)", "0", "np.inf"),
    ("peak", "1/((x-0.3)**2+0.0001)", "0", "1"),
    ("poly", "x**5-3*x**2+1", "-1", "2"),
    ("sqrtsing", "np.sqrt(abs(x-0.5))", "0", "1"),
    ("zero", "np.sin(x)", "1", "1"),
]
for _n, _f, _a, _b in _QUADS:
    case(f"it.quad_{_n}", f"r=si.quad(lambda x: {_f}, {_a}, {_b})[0]")
case("it.dblquad", "r=si.dblquad(lambda y, x: x*y*np.exp(-x*y), 0, 1, lambda x: 0, lambda x: 1+x)[0]")
case("it.tplquad", "r=si.tplquad(lambda z, y, x: x*y*z+np.sin(z), 0, 1, lambda x: 0, lambda x: 1, lambda x, y: 0, lambda x, y: x+y)[0]")
case("it.nquad", "r=si.nquad(lambda a, b, c: np.exp(-a*b)*c, [[0, 1], [0, 2], [1, 3]])[0]")
_IY = [0.3, -1.2, 2.5, 0.0, 1.1, -0.7, 3.3, 0.9, 1.7, -2.2, 0.4]
_IX = [0.0, 0.3, 0.5, 1.1, 1.2, 2.0, 2.4, 3.1, 3.3, 4.0, 4.1]
for _n in [1, 2, 3, 4, 5, 8, 11]:
    case(f"it.trapezoid_{_n}", f"r=si.trapezoid({_IY[:_n]!r}, x={_IX[:_n]!r})")
    case(f"it.trapezoid_dx_{_n}", f"r=si.trapezoid({_IY[:_n]!r}, dx=0.25)")
    case(f"it.simpson_{_n}", f"r=si.simpson({_IY[:_n]!r}, x={_IX[:_n]!r})")
    case(f"it.simpson_dx_{_n}", f"r=si.simpson({_IY[:_n]!r}, dx=0.25)")
    case(f"it.cumtrapz_{_n}", f"r=si.cumulative_trapezoid({_IY[:_n]!r}, x={_IX[:_n]!r}, initial=0)")
    case(f"it.cumtrapz_dx_{_n}", f"r=si.cumulative_trapezoid({_IY[:_n]!r}, dx=0.5)")
    case(f"it.cumsimps_{_n}", f"r=si.cumulative_simpson({_IY[:_n]!r}, x={_IX[:_n]!r}, initial=0)")
    case(f"it.cumsimps_dx_{_n}", f"r=si.cumulative_simpson({_IY[:_n]!r}, dx=0.5)")
for _n in [1, 2, 3, 5, 9, 17, 4, 6]:
    case(f"it.romb_{_n}", f"r=si.romb(np.sin(np.linspace(0,2,{_n})), dx=2/({_n}-1) if {_n}>1 else 1.0)")
case("it.simpson_2d", "r=si.simpson(np.arange(12.0).reshape(3,4)**2, axis=1)")
case("it.trapezoid_axis0", "r=si.trapezoid(np.arange(12.0).reshape(3,4)**2, axis=0)")
for _k in [1, 2, 5, 10]:
    case(f"it.fixed_quad_{_k}", f"r=si.fixed_quad(lambda x: np.exp(x)*np.cos(3*x), 0.2, 1.7, n={_k})[0]")


_ODES = {
    "decay": ("lambda t, y: [-0.5*y[0]]", (0.0, 5.0), [2.0]),
    "osc": ("lambda t, y: [y[1], -y[0]]", (0.0, 10.0), [1.0, 0.0]),
    "lv": ("lambda t, y: [1.5*y[0]-y[0]*y[1], -3*y[1]+y[0]*y[1]]", (0.0, 8.0), [10.0, 5.0]),
    "vdp": ("lambda t, y: [y[1], (1-y[0]**2)*y[1]-y[0]]", (0.0, 12.0), [2.0, 0.0]),
    "back": ("lambda t, y: [-y[0]+np.sin(t)]", (6.0, 0.0), [1.0]),
    "lorenz": ("lambda t, y: [10*(y[1]-y[0]), y[0]*(28-y[2])-y[1], y[0]*y[1]-8/3*y[2]]", (0.0, 2.0), [1.0, 1.0, 1.0]),
    "robertson": ("lambda t, y: [-0.04*y[0]+1e4*y[1]*y[2], 0.04*y[0]-1e4*y[1]*y[2]-3e7*y[1]**2, 3e7*y[1]**2]", (0.0, 40.0), [1.0, 0.0, 0.0]),
    "stiffvdp": ("lambda t, y: [y[1], 50*(1-y[0]**2)*y[1]-y[0]]", (0.0, 30.0), [2.0, 0.0]),
}
for _n, (_f, _span, _y0) in _ODES.items():
    for _m in ["RK23", "RK45", "DOP853", "Radau", "BDF"]:
        if _n in ("robertson", "stiffvdp") and _m in ("RK23", "RK45", "DOP853"):
            continue
        case(f"it.ivp_{_n}_{_m}", f"_s=si.solve_ivp({_f}, {_span!r}, {_y0!r}, method={_m!r}); r=[_s.t.tolist(), _s.y.tolist(), _s.nfev, _s.status]")
        # the error estimates of Radau are at the level of rounding on these, so its steps depend on the order of the operations
        if not (_m == "Radau" and _n in ("osc", "vdp", "lorenz", "stiffvdp")):
          case(f"it.ivp_{_n}_{_m}_tight", f"_s=si.solve_ivp({_f}, {_span!r}, {_y0!r}, method={_m!r}, rtol=1e-9, atol=1e-12); r=[_s.t.tolist(), _s.y.tolist(), _s.nfev, _s.status]")
        _te = [round(_span[0] + (_span[1] - _span[0]) * k / 7, 6) for k in range(8)]
        case(f"it.ivp_{_n}_{_m}_teval", f"_s=si.solve_ivp({_f}, {_span!r}, {_y0!r}, method={_m!r}, t_eval={_te!r}, rtol=1e-6, atol=1e-9); r=[_s.t.tolist(), _s.y.tolist(), _s.nfev]")
case("it.odeint_osc", "r=si.odeint(lambda y, t: [y[1], -y[0]], [1.0, 0.0], [0.0, 1.0, 2.5, 4.0, 10.0], rtol=1e-12, atol=1e-12).tolist()")
case("it.odeint_lv", "r=si.odeint(lambda y, t: [1.5*y[0]-y[0]*y[1], -3*y[1]+y[0]*y[1]], [10.0, 5.0], [0.0, 0.5, 1.0, 3.0, 8.0], rtol=1e-12, atol=1e-12).tolist()")
case("it.odeint_back", "r=si.odeint(lambda y, t: [-y[0]+np.sin(t)], [1.0], [6.0, 4.0, 1.0, 0.0], rtol=1e-12, atol=1e-12).tolist()")
case("it.odeint_stiff", "r=si.odeint(lambda y, t: [-0.04*y[0]+1e4*y[1]*y[2], 0.04*y[0]-1e4*y[1]*y[2]-3e7*y[1]**2, 3e7*y[1]**2], [1.0, 0.0, 0.0], [0.0, 0.4, 4.0, 40.0], rtol=1e-10, atol=1e-12).tolist()")
case("it.ivp_first_step", "_s=si.solve_ivp(lambda t, y: [-y[0]], (0, 4), [1.0], first_step=0.1, max_step=0.5); r=[_s.t.tolist(), _s.y.tolist(), _s.nfev]")
for _n in (2, 3, 4, 5, 6, 7):
    case(f"it.newton_cotes_{_n}", f"_an, _bn = si.newton_cotes({_n}, 1); r=[_an.tolist(), float(_bn)]")
case("it.newton_cotes_free", "_an, _bn = si.newton_cotes(np.array([0, 0.5, 2, 3]), 0); r=[_an.tolist(), float(_bn)]")
case("it.q_quad_vec", "_v, _e = si.quad_vec(lambda x: np.array([np.sin(x), np.exp(-x), x**2]), 0, 3, epsabs=1e-12, epsrel=1e-12); r=_v.tolist()")
case("it.q_quad_vec_osc", "_v, _e = si.quad_vec(lambda x: np.array([np.cos(20*x), np.sqrt(x)]), 0, 2, epsabs=1e-12, epsrel=1e-12); r=_v.tolist()")
case("it.q_tanhsinh_sqrt", "r=float(si.tanhsinh(lambda x: 1/np.sqrt(x), 0, 1).integral)")
case("it.q_tanhsinh_log", "r=float(si.tanhsinh(lambda x: np.log(x), 0, 1).integral)")
case("it.q_tanhsinh_smooth", "r=float(si.tanhsinh(lambda x: np.exp(-x**2), -2, 3).integral)")
case("it.q_tanhsinh_inf", "r=float(si.tanhsinh(lambda x: np.exp(-x), 0, np.inf).integral)")
case("it.q_tanhsinh_both", "r=float(si.tanhsinh(lambda x: 1/(1+x**2), -np.inf, np.inf).integral)")
case("it.q_nsum_finite", "r=float(si.nsum(lambda k: 1/k**2, 1, 50).sum)")
case("it.q_nsum_inf", "r=float(si.nsum(lambda k: 1/k**2, 1, np.inf).sum)")
case("it.q_nsum_geo", "r=float(si.nsum(lambda k: 0.5**k, 0, np.inf).sum)")
case("it.ivp_bad_teval", "r=si.solve_ivp(lambda t, y: [-y[0]], (0, 4), [1.0], t_eval=[5.0])")
case("it.ivp_zero_span", "_s=si.solve_ivp(lambda t, y: [-y[0]], (1, 1), [1.0]); r=[_s.t.tolist(), _s.y.tolist(), _s.nfev, _s.status]")


import scipy.optimize as so
_FNS = [
    ("cubic", "lambda x: x**3 - 2*x - 5", 2.0, 3.0),
    ("cosx", "lambda x: np.cos(x) - x", 0.0, 1.0),
    ("expm2", "lambda x: np.exp(x) - 2", 0.0, 3.0),
    ("shift", "lambda x: (x - 1.5)**3", 0.0, 4.0),
    ("steep", "lambda x: np.arctan(10*(x - 0.3))", -1.0, 2.0),
    ("wide", "lambda x: x**5 - 100", 0.0, 100.0),
    ("endroot", "lambda x: x*(x - 1)", 0.5, 3.0),
    ("tanh", "lambda x: x/(1 + abs(x)) - 0.4", -3.0, 5.0),
    ("negrev", "lambda x: 1 - x**2", 3.0, 0.0),
]
for _n, _f, _a, _b in _FNS:
    for _m in ["bisect", "ridder", "brentq", "brenth"]:
        case(f"op.root_{_n}_{_m}", f"_x,_r=so.{_m}({_f}, {_a}, {_b}, full_output=True); r=[_x,_r.iterations,_r.function_calls]")
case("op.global_min", "_f1=lambda x: np.cos(14.5*x[0]-0.3)+(x[0]+0.2)*x[0]\n_ras=lambda x: 20+x[0]**2+x[1]**2-10*(np.cos(2*np.pi*x[0])+np.cos(2*np.pi*x[1]))\n_sh=lambda x: (x[0]-1.3)**2+(x[1]+0.7)**2+3*np.sin(3*x[0])**2*0.1\n_b=[(-5.12,5.12)]*2\n_bh=so.basinhopping(_f1,[1.0],niter=100,seed=1,minimizer_kwargs={'method':'BFGS'}); _da=so.dual_annealing(_ras,_b,seed=1); _di=so.direct(_ras,_b); _sg=so.shgo(_ras,_b,n=64,sampling_method='sobol'); _sg2=so.shgo(_sh,[(-3,3),(-3,3)],n=64,sampling_method='sobol')\nr=[[float(_bh.x[0]),float(_bh.fun)],[float(v) for v in _da.x]+[float(_da.fun)],[float(v) for v in _di.x]+[float(_di.fun)],[float(v) for v in _sg.x]+[float(_sg.fun)],[float(v) for v in _sg2.x]+[float(_sg2.fun)]]")
case("op.root_samesign", "r=so.brentq(lambda x: x*x+1, -1, 1)")
case("op.root_nonconv", "r=so.brentq(lambda x: x**3-2, 0, 5, maxiter=2)")
_NEWT = [
    ("cubic", "lambda x: x**3 - 2*x - 5", "lambda x: 3*x**2 - 2", "lambda x: 6*x", 2.0),
    ("cosx", "lambda x: np.cos(x) - x", "lambda x: -np.sin(x) - 1", "lambda x: -np.cos(x)", 1.0),
    ("expm2", "lambda x: np.exp(x) - 2", "lambda x: np.exp(x)", "lambda x: np.exp(x)", 3.0),
]
for _n, _f, _d, _d2, _x0 in _NEWT:
    case(f"op.newton_{_n}", f"_x,_r=so.newton({_f}, {_x0}, fprime={_d}, full_output=True); r=[_x,_r.iterations,_r.function_calls]")
    case(f"op.halley_{_n}", f"_x,_r=so.newton({_f}, {_x0}, fprime={_d}, fprime2={_d2}, full_output=True); r=[_x,_r.iterations,_r.function_calls]")
    case(f"op.secant_{_n}", f"_x,_r=so.newton({_f}, {_x0}, full_output=True); r=[_x,_r.iterations,_r.function_calls]")
    case(f"op.secant_x1_{_n}", f"_x,_r=so.newton({_f}, {_x0}, x1={_x0}+0.5, full_output=True); r=[_x,_r.iterations,_r.function_calls]")
_MINS = [
    ("quad", "lambda x: (x - 2)**2 + 1"),
    ("quart", "lambda x: x*x*x*x - 3*x*x*x + 2"),
    ("cosh", "lambda x: (x - 0.7)*(x - 0.7)*(1 + (x - 0.7)*(x - 0.7)) + 0.1*x"),
    ("sinx", "lambda x: np.sin(x) + 0.1*x*x"),
    ("abs", "lambda x: abs(x - 1.3) + 0.5"),
]
for _n, _f in _MINS:
    case(f"op.brent_{_n}", f"_x,_fv,_it,_nf=so.brent({_f}, full_output=True); r=[_x,_fv,_it,_nf]")
    case(f"op.brent_pair_{_n}", f"_x,_fv,_it,_nf=so.brent({_f}, brack=(-1.0, 2.0), full_output=True); r=[_x,_fv,_it,_nf]")
    case(f"op.golden_{_n}", f"_x,_fv,_nf=so.golden({_f}, full_output=True); r=[_x,_fv,_nf]")
    case(f"op.golden_pair_{_n}", f"_x,_fv,_nf=so.golden({_f}, brack=(-1.0, 2.0), full_output=True); r=[_x,_fv,_nf]")
    case(f"op.fminbound_{_n}", f"_x,_fv,_ierr,_nf=so.fminbound({_f}, -3.0, 4.0, full_output=True); r=[_x,_fv,_ierr,_nf]")
    case(f"op.bracket_{_n}", f"r=list(so.bracket({_f}))")
case("op.brent_triple", "_x,_fv,_it,_nf=so.brent(lambda x: (x-1)**2, brack=(-2, 0.5, 3), full_output=True); r=[_x,_fv,_it,_nf]")
case("op.brent_bad_triple", "r=so.brent(lambda x: (x-1)**2, brack=(-2, 1.5, 0.5))")
case("op.fminbound_bad", "r=so.fminbound(lambda x: x*x, 2, 1)")


def _rosen(x):
    s = 0.0
    for i in range(len(x) - 1):
        a = x[i + 1] - x[i] * x[i]
        b = 1 - x[i]
        s += 100 * a * a + b * b
    return s


def _rosen_der(x):
    n = len(x)
    g = [0.0] * n
    for i in range(n - 1):
        a = x[i + 1] - x[i] * x[i]
        g[i] += -400 * a * x[i] - 2 * (1 - x[i])
        g[i + 1] += 200 * a
    return np.array(g)


def _quad3(x):
    return (x[0] - 1) * (x[0] - 1) + 2 * (x[1] + 2) * (x[1] + 2) + 3 * (x[2] - 0.5) * (x[2] - 0.5) + x[0] * x[1]


def _quad3_der(x):
    return np.array([2 * (x[0] - 1) + x[1], 4 * (x[1] + 2) + x[0], 6 * (x[2] - 0.5)])


def _beale(x):
    a = 1.5 - x[0] + x[0] * x[1]
    b = 2.25 - x[0] + x[0] * x[1] * x[1]
    c = 2.625 - x[0] + x[0] * x[1] * x[1] * x[1]
    return a * a + b * b + c * c


def _booth(x):
    a = x[0] + 2 * x[1] - 7
    b = 2 * x[0] + x[1] - 5
    return a * a + b * b


def _himmel(x):
    a = x[0] * x[0] + x[1] - 11
    b = x[0] + x[1] * x[1] - 7
    return a * a + b * b


_MPROBS = {
    "rosen2": ("_rosen", "_rosen_der", [-1.2, 1.0]),
    "rosen5": ("_rosen", "_rosen_der", [1.3, 0.7, 0.8, 1.9, 1.2]),
    "quad3": ("_quad3", "_quad3_der", [0.0, 0.0, 0.0]),
    "beale": ("_beale", None, [1.0, 1.0]),
    "booth": ("_booth", None, [0.0, 0.0]),
    "himmel": ("_himmel", None, [0.0, 0.0]),
}
_MENV = {"_rosen": _rosen, "_rosen_der": _rosen_der, "_quad3": _quad3, "_quad3_der": _quad3_der, "_beale": _beale, "_booth": _booth, "_himmel": _himmel}
_REPORT = "r=[_r.x.tolist(), float(_r.fun), int(_r.nit), int(_r.nfev), int(_r.status)]"
for _n, (_f, _d, _x0) in _MPROBS.items():
    case(f"op.nm_{_n}", f"_r=so.minimize({_f}, {_x0!r}, method='Nelder-Mead'); {_REPORT}")
    case(f"op.nm_adaptive_{_n}", f"_r=so.minimize({_f}, {_x0!r}, method='Nelder-Mead', options={{'adaptive': True}}); {_REPORT}")
    case(f"op.nm_tight_{_n}", f"_r=so.minimize({_f}, {_x0!r}, method='Nelder-Mead', options={{'xatol': 1e-9, 'fatol': 1e-9, 'maxiter': 5000, 'maxfev': 5000}}); {_REPORT}")
    case(f"op.powell_{_n}", f"_r=so.minimize({_f}, {_x0!r}, method='Powell'); {_REPORT}")
    case(f"op.bfgs_{_n}", f"_r=so.minimize({_f}, {_x0!r}, method='BFGS'); {_REPORT[:-1]}, int(_r.njev)]; r.append(_r.jac.tolist())")
    case(f"op.cg_{_n}", f"_r=so.minimize({_f}, {_x0!r}, method='CG'); {_REPORT[:-1]}, int(_r.njev)]")
    if _d:
        case(f"op.bfgs_jac_{_n}", f"_r=so.minimize({_f}, {_x0!r}, jac={_d}, method='BFGS'); {_REPORT[:-1]}, int(_r.njev)]; r.append(_r.jac.tolist())")
        case(f"op.cg_jac_{_n}", f"_r=so.minimize({_f}, {_x0!r}, jac={_d}, method='CG'); {_REPORT[:-1]}, int(_r.njev)]")
case("op.nm_bounds", f"_r=so.minimize(_rosen, [-1.2, 1.0], method='Nelder-Mead', bounds=[(-2, 0.5), (-1, 2)]); {_REPORT}")
case("op.powell_bounds", f"_r=so.minimize(_quad3, [0.0, 0.0, 0.0], method='Powell', bounds=[(-1, 0.5), (-1, 3), (0, 2)]); {_REPORT}")
case("op.nm_simplex", f"_r=so.minimize(_booth, [0.0, 0.0], method='Nelder-Mead', options={{'initial_simplex': [[0, 0], [1, 0], [0, 1]]}}); {_REPORT}")
_SLQ = {'ftol': 1e-12, 'maxiter': 500}
_MENV['_SLQ'] = _SLQ
case("op.x_classes", "from scipy.optimize import LinearConstraint, NonlinearConstraint, BFGS, SR1, LbfgsInvHessProduct\n_lc = LinearConstraint(np.array([[1.0, 2], [3, 4]]), [-np.inf, 0.5], [3.0, np.inf]); _nc = NonlinearConstraint(lambda x: np.array([x[0]**2 + x[1], x[0] - x[1]]), [0.0, -1.0], [2.0, np.inf])\n_u = np.array([0.5, 0.2]); _v = np.array([1.0, 0.1]); _u2 = np.array([0.3, -0.1]); _v2 = np.array([0.4, 0.2]); _v3 = np.array([-1.0, 0.1])\ndef _run(m, n, t, pairs):\n    m.initialize(n, t)\n    for a, b in pairs: m.update(a, b)\n    return m.get_matrix().tolist()\n_u3 = np.array([0.5, 0.2, 0.1]); _v3b = np.array([1.0, 0.1, 0.4]); _u4 = np.array([0.3, -0.1, 0.7]); _v4 = np.array([0.4, 0.2, 0.9])\n_b = BFGS(); _b.initialize(2, 'hess'); _b.update(_u, _v); _b.update(_u2, _v2)\n_lb = LbfgsInvHessProduct(np.array([[0.5, 0.2], [0.3, -0.1], [0.2, 0.4]]), np.array([[1.0, 0.1], [0.4, 0.2], [0.5, 0.9]]))\nr = [[x.tolist() for x in _lc.residual(np.array([1.0, 0.5]))], [x.tolist() for x in _lc.residual(np.array([-2.0, 0.1]))], _run(BFGS(), 2, 'hess', [(_u, _v), (_u2, _v2)]), _b.dot(np.array([1.0, 2.0])).tolist(), _run(BFGS(exception_strategy='damp_update'), 2, 'inv_hess', [(_u, _v3), (_u2, _v2)]), _run(BFGS(), 2, 'inv_hess', [(_u, _v), (_u2, _v2)]), _run(BFGS(init_scale=2.0), 2, 'hess', [(_u, _v3), (_u2, _v2)]), _run(SR1(), 3, 'hess', [(_u3, _v3b), (_u4, _v4)]), _run(SR1(), 3, 'inv_hess', [(_u3, _v3b), (_u4, _v4)]), _lb.todense().tolist(), _lb.matvec(np.array([1.0, 2.0])).tolist(), [x.tolist() for x in (np.array(_nc.fun(np.array([0.5, 0.2]))) - np.array(_nc.lb), np.array(_nc.ub) - np.array(_nc.fun(np.array([0.5, 0.2]))))]]")
case("op.x_elementwise", "from scipy.optimize import elementwise as _e\n_f = lambda x: x**3 - 2*x - 5; _g = lambda x: np.exp(x) - 100; _h = lambda x: (x - 3)**2; _k = lambda x: (x - 3)**2 + np.sin(x)\n_br = lambda r: [[float(v) for v in r.bracket], [float(v) for v in r.f_bracket], int(r.nit), int(r.nfev), int(r.status)]\nr = [_br(_e.bracket_root(_f, 2.0, 3.0)), _br(_e.bracket_root(_f, 0.0)), _br(_e.bracket_root(lambda x: x**2 + 1, 0.0, xmin=-3, xmax=4)), _br(_e.bracket_root(_g, -1.0, 0.5, xmax=3.0, factor=1.5)), _br(_e.bracket_root(_g, 10.0)), _br(_e.bracket_root(_f, 1.0, 1.5, xmin=0.5, xmax=2.0)), _br(_e.bracket_minimum(_h, 0.0)), _br(_e.bracket_minimum(_k, 5.0, xmin=0.5, xmax=9.0)), _br(_e.bracket_minimum(_h, 8.0, xmin=1.0)), _br(_e.bracket_minimum(_h, 0.0, xl0=-0.5, xr0=0.25, factor=3.0)), _br(_e.bracket_minimum(lambda x: x, 1.0, xmin=-5.0, xmax=5.0)), [[float(_e.find_root(_f, (2.0, 3.0)).x), float(_e.find_root(lambda x: np.cos(x) - x, (0.0, 1.0)).x), float(_e.find_root(_g, (0.0, 10.0)).x)], int(_e.find_root(lambda x: x**2 + 1, (0.0, 3.0)).status)], [[float(_e.find_minimum(lambda x: (x - 1.5)**2 + 0.3, (0.0, 1.0, 4.0)).x), float(_e.find_minimum(lambda x: np.cos(x) + x/5, (1.0, 3.0, 5.0)).x), float(_e.find_minimum(lambda x: (x - 1.5)**2 + 0.3, (0.0, 1.0, 4.0)).f_x)]]]")
case("op.cons_legacy", "_f = lambda x: (x[0]-1)**2 + (x[1]-2.5)**2\n_a = so.fmin_slsqp(_f, [2.0, 0.0], ieqcons=[lambda x: x[0]-2*x[1]+2, lambda x: -x[0]-2*x[1]+6, lambda x: -x[0]+2*x[1]+2], bounds=[(0, None), (0, None)], iprint=0, acc=1e-12)\n_b = so.fmin_slsqp(lambda x: x[0]**2 + x[1]**2, [2.0, 0.0], eqcons=[lambda x: x[0]+x[1]-1], iprint=0, acc=1e-12)\n_c = so.fmin_cobyla(lambda x: (x[0]-2)**2 + (x[1]-2)**2, [0.0, 0.0], [lambda x: 1.5 - x[0] - x[1]], rhoend=1e-10)\n_d = so.fmin_tnc(lambda x: (x[0]-3)**2 + (x[1]+1)**2 + x[0]*x[1], [0.0, 0.0], approx_grad=True, bounds=[(0, 2), (-0.5, 4)], ftol=1e-12, xtol=1e-12, pgtol=1e-10)[0]\n_e = so.fmin_ncg(so.rosen, [-1.2, 1.0, 0.8], so.rosen_der, avextol=1e-10, disp=False)\nr = [_a.tolist(), _b.tolist(), _c.tolist(), _d.tolist(), _e.tolist(), [so.toms748(lambda x: x**3 - 2*x - 5, 2.0, 3.0), so.toms748(lambda x: np.cos(x) - x, 0.0, 1.0), so.toms748(lambda x: np.exp(x) - 3, 0.0, 3.0)]]")
case("op.cons_docs", "_r=so.minimize(lambda x: (x[0]-1)**2+(x[1]-2.5)**2, [2.0, 0.0], method='SLSQP', bounds=[(0, None), (0, None)], constraints=[{'type': 'ineq', 'fun': lambda x: np.array([x[0]-2*x[1]+2, -x[0]-2*x[1]+6, -x[0]+2*x[1]+2])}], options=_SLQ); r=[_r.x.tolist(), float(_r.fun)]")
case("op.cons_eq", "_r=so.minimize(lambda x: x[0]**2+x[1]**2, [2.0, 0.0], method='SLSQP', constraints=[{'type': 'eq', 'fun': lambda x: np.array([x[0]+x[1]-1])}], options=_SLQ); r=[_r.x.tolist(), float(_r.fun)]")
case("op.cons_box", "_r=so.minimize(lambda x: -x[0]*x[1]*x[2], [1.0, 1.0, 1.0], method='SLSQP', constraints=[{'type': 'eq', 'fun': lambda x: np.array([2*(x[0]*x[1]+x[1]*x[2]+x[0]*x[2])-6])}], options=_SLQ); r=[_r.x.tolist(), float(_r.fun)]")
case("op.cons_disc", "_r=so.minimize(lambda x: (1-x[0])**2+100*(x[1]-x[0]**2)**2, [0.0, 0.0], method='SLSQP', constraints=[{'type': 'ineq', 'fun': lambda x: np.array([1-x[0]**2-x[1]**2])}], options=_SLQ); r=[_r.x.tolist(), float(_r.fun)]")
case("op.cons_mixed", "_r=so.minimize(lambda x: (x[0]-1)**2+(x[1]-2)**2+(x[2]-3)**2, [0.0, 0.0, 0.0], method='SLSQP', bounds=[(0, 5)]*3, constraints=[{'type': 'eq', 'fun': lambda x: np.array([x[0]+x[1]+x[2]-3])}, {'type': 'ineq', 'fun': lambda x: np.array([x[0]-1.5])}], options=_SLQ); r=[_r.x.tolist(), float(_r.fun)]")
for _m, _tol in [("Nelder-Mead", 1e-8), ("Powell", 1e-9), ("CG", 1e-7), ("BFGS", 1e-8)]:
    case(f"op.fe_min_{_m}", f"_r=so.minimize(_rosen, [-1.2, 1.0], method='{_m}', tol={_tol}); r=[_r.x.tolist(), float(_r.fun), int(_r.nit), int(_r.nfev)]")
case("op.lbfgsb_fe_min", "_r=so.minimize(_rosen, [-1.2, 1.0], method='L-BFGS-B', jac=_rosen_der, bounds=[(-2, 0.5), (-1, 2)], tol=1e-10); r=[_r.x.tolist(), float(_r.fun)]")
case("op.fe_scalar", "r=[[float(v) for v in (lambda z: (z.x, z.fun))(so.minimize_scalar(lambda x: (x-1.3)**2*(x+2)**2 + x, bracket=(0, 2)))], [float(v) for v in (lambda z: (z.x, z.fun))(so.minimize_scalar(lambda x: np.sin(x) + 0.1*x**2, method='bounded', bounds=(-4, 1)))], [float(v) for v in (lambda z: (z.x, z.fun))(so.minimize_scalar(lambda x: (x-0.7)**4 + x, method='golden', bracket=(-1, 2)))]]")
case("op.fe_root_scalar", "r=[[float(z.root), int(z.iterations)] for z in (so.root_scalar(lambda x: x**3 - 2*x - 5, bracket=[2, 3], method='brentq'), so.root_scalar(lambda x: np.cos(x) - x, bracket=[0, 1], method='bisect'), so.root_scalar(lambda x: np.exp(x) - 3, bracket=[0, 2], method='ridder', xtol=1e-10), so.root_scalar(lambda x: x**2 - 2, bracket=[0, 3], method='brenth'), so.root_scalar(lambda x: x**3 - 2, x0=1.0, fprime=lambda x: 3*x**2, method='newton'), so.root_scalar(lambda x: x**3 - 2, x0=1.0, x1=2.0, method='secant'))]")
case("op.fe_root", "_r=so.root(lambda x: [x[0]**2 + x[1]**2 - 4, x[0] - x[1] - 1], [2.0, 0.5]); r=[_r.x.tolist(), bool(_r.success)]")
case("op.lbfgsb_rosen2", "_r=so.minimize(_rosen, [-1.2, 1.0], method='L-BFGS-B', jac=_rosen_der, options={'gtol': 1e-9, 'ftol': 1e-14}); r=[_r.x.tolist(), float(_r.fun)]")
_NLF = "lambda x: np.array([x[0] + 0.5 * (x[0] - x[1]) ** 3 - 1.0, 0.5 * (x[1] - x[0]) ** 3 + x[1]])"
_NLG = "lambda x: -np.array([x[0] + 0.5 * (x[0] - x[1]) ** 3 - 1.0, 0.5 * (x[1] - x[0]) ** 3 + x[1]])"
case("op.leg_fmin", "_a=so.fmin(_rosen, [-1.2, 1.0, 0.8], full_output=True, disp=False); _b=so.fmin(_rosen, [1.3, 0.7], xtol=1e-8, ftol=1e-8, full_output=True, disp=False); _c=so.fmin_powell(_rosen, [-1.2, 1.0], full_output=True, disp=False); r=[[_a[0].tolist(), float(_a[1]), int(_a[2]), int(_a[3]), int(_a[4])], [_b[0].tolist(), float(_b[1]), int(_b[2]), int(_b[3]), int(_b[4])], [_c[0].tolist(), float(_c[1])]]")
case("op.leg_fmin_grad", "_a=so.fmin_bfgs(_rosen, [-1.2, 1.0, 0.8], fprime=_rosen_der, gtol=1e-8, disp=False); _b=so.fmin_bfgs(_rosen, [-1.2, 1.0], disp=False); _c=so.fmin_cg(_rosen, [-1.2, 1.0], fprime=_rosen_der, gtol=1e-8, disp=False); _d=so.fmin_cg(_rosen, [1.3, 0.7], disp=False); r=[_a.tolist(), _b.tolist(), _c.tolist(), _d.tolist()]")
case("op.lbfgsb_leg", "_a=so.fmin_l_bfgs_b(_rosen, [-1.2, 1.0], fprime=_rosen_der, factr=10.0, pgtol=1e-9); _b=so.fmin_l_bfgs_b(_rosen, [-1.2, 1.0], approx_grad=True, bounds=[(-2, 0.5), (-1, 2)], factr=10.0, pgtol=1e-9); r=[[_a[0].tolist(), float(_a[1])], [_b[0].tolist(), float(_b[1])]]")
case("op.leg_grad", "_x=np.array([-1.2, 1.0, 0.7]); r=[so.approx_fprime(_x, _rosen).tolist(), so.approx_fprime(_x, _rosen, 1e-6).tolist(), float(so.check_grad(_rosen, _rosen_der, _x)), float(so.check_grad(_rosen, lambda x: 2 * _rosen_der(x), _x)), so.rosen_hess_prod(_x, np.array([0.3, -1.0, 2.0])).tolist()]")
case("op.leg_linesearch", "_x=np.array([-1.2, 1.0]); _g=_rosen_der(_x); _a=so.line_search(_rosen, _rosen_der, _x, -_g); _b=so.line_search(_rosen, _rosen_der, _x, -_g, c2=0.5, amax=1.0); _c=so.line_search(lambda x: float(x @ x), lambda x: 2 * x, np.array([3.0, -1.0]), np.array([-1.0, 0.5])); r=[[None if v is None else (v.tolist() if hasattr(v, 'tolist') else float(v)) for v in t] for t in (_a, _b, _c)]")
case("op.leg_fixed_point", "_f=lambda x: np.sqrt(10 / (x + 3)); _g=lambda x: np.array([np.sqrt(10 / (x[1] + 3)), np.sqrt(10 / (x[0] + 3))]); r=[so.fixed_point(_f, np.array([1.0])).tolist(), so.fixed_point(_f, np.array([1.0]), method='iteration', xtol=1e-10).tolist(), so.fixed_point(_g, np.array([1.0, 2.0])).tolist(), so.fixed_point(lambda x: np.cos(x), np.array([0.5]), xtol=1e-12).tolist()]")
case("op.leg_fixed_point_fail", "r=so.fixed_point(lambda x: 2 * x + 1, np.array([1.0]), maxiter=20, method='iteration')")
case("op.leg_brute", "_a=so.brute(_rosen, ((-2.0, 2.0), (-1.0, 3.0)), Ns=11, full_output=True, finish=so.fmin); _b=so.brute(_rosen, ((-2.0, 2.0), (-1.0, 3.0)), Ns=11, full_output=True, finish=None); _c=so.brute(lambda x: (x[0] - 0.3) ** 2, ((-1.0, 1.0),), Ns=9, full_output=True, finish=None); r=[[np.atleast_1d(_a[0]).tolist(), float(_a[1])], [np.atleast_1d(_b[0]).tolist(), float(_b[1])], [np.atleast_1d(_c[0]).tolist(), float(_c[1])]]")
case("op.leg_nonlin", f"_F={_NLF}; _G={_NLG}; r=[so.broyden1(_F, [0.0, 0.0], f_tol=1e-12).tolist(), so.broyden2(_F, [0.0, 0.0], f_tol=1e-12).tolist(), so.anderson(_F, [0.0, 0.0], M=5, f_tol=1e-12).tolist(), so.anderson(_F, [0.0, 0.0], M=3, w0=0.1, f_tol=1e-12).tolist(), so.diagbroyden(_F, [0.0, 0.0], f_tol=1e-12).tolist(), so.linearmixing(_F, [0.0, 0.0], alpha=-0.5, f_tol=1e-12).tolist(), so.excitingmixing(_G, [0.0, 0.0], alpha=0.3, f_tol=1e-12).tolist(), so.linearmixing(_G, [0.0, 0.0], f_tol=1e-12).tolist(), so.broyden1(_G, [0.0, 0.0], f_tol=1e-12).tolist(), so.broyden1(_F, [2.0, -1.0], f_tol=1e-12, alpha=0.1).tolist()]")
case("op.cons_newton_krylov", "r=[so.newton_krylov(lambda x: np.array([2*x[0] + x[1]**3 - 3, x[0]**3 + 2*x[1] - 3]), [0.0, 0.0], f_tol=1e-12).tolist(), so.newton_krylov(lambda x: np.array([x[0]**2 + x[1]**2 - 4, x[0] - x[1]]), [1.0, 0.5], f_tol=1e-12).tolist(), so.newton_krylov(lambda x: np.cos(x) - x, [0.5], f_tol=1e-12).tolist()]")
case("op.leg_nonlin_fail", "r=so.linearmixing(lambda x: np.array([x[0] ** 2 + 1.0]), [1.0], maxiter=5)")
case("op.lbfgsb_quad3_bounded", "_r=so.minimize(_quad3, [0.0, 0.0, 0.0], method='L-BFGS-B', jac=_quad3_der, bounds=[(-1, 0.5), (-1, 3), (0, 0.3)], options={'gtol': 1e-9, 'ftol': 1e-14}); r=[_r.x.tolist(), float(_r.fun)]")
case("op.lbfgsb_himmel_bounded", "_r=so.minimize(_himmel, [0.0, 0.0], method='L-BFGS-B', bounds=[(0, 2), (0, 2)], options={'gtol': 1e-9, 'ftol': 1e-14}); r=[_r.x.tolist(), float(_r.fun)]")
case("op.lbfgsb_booth_fd", "_r=so.minimize(_booth, [-3.0, 4.0], method='L-BFGS-B', options={'gtol': 1e-9, 'ftol': 1e-14}); r=[_r.x.tolist(), float(_r.fun)]")


_CX = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
_CY = [3.02, 2.46, 1.98, 1.67, 1.41, 1.28, 1.13, 1.09, 0.98, 0.96]
_CS = [0.1, 0.1, 0.2, 0.2, 0.1, 0.3, 0.1, 0.2, 0.1, 0.4]
def _expmodel(x, a, b, c):
    return a * np.exp(-b * np.asarray(x)) + c
def _polymodel(x, a, b, c):
    x = np.asarray(x)
    return a * x * x + b * x + c
_MENV.update({"_expmodel": _expmodel, "_polymodel": _polymodel})
def _cf(model, extra=""):
    return f"_p,_c=so.curve_fit({model}, {_CX!r}, {_CY!r}, p0=[2.0, 1.0, 1.0]{extra}); r=[_p.tolist(), _c.tolist()]"
case("op.lsq_curve_fit_exp", _cf("_expmodel"))
case("op.lsq_curve_fit_poly", _cf("_polymodel"))
case("op.lsq_curve_fit_sigma", _cf("_expmodel", f", sigma={_CS!r}"))
case("op.lsq_curve_fit_abs", _cf("_expmodel", f", sigma={_CS!r}, absolute_sigma=True"))
case("op.lsq_curve_fit_bounds", _cf("_expmodel", ", bounds=([0, 0, 0], [2.5, 3, 5])"))
case("op.lsq_leastsq_rosen", "_x,_ier=so.leastsq(lambda p: [10*(p[1]-p[0]**2), 1-p[0]], [-1.2, 1.0]); r=_x.tolist()")
case("op.lsq_least_squares_bounded", "_r=so.least_squares(lambda p: [10*(p[1]-p[0]**2), 1-p[0]], [-1.2, 1.0], bounds=([-2, -2], [0.5, 2])); r=[_r.x.tolist(), float(_r.cost)]")
case("op.lsq_least_squares_trf", "_r=so.least_squares(lambda p: [p[0]*np.exp(-p[1]*np.array(%r))[i]+p[2]-%r[i] for i in range(10)], [2.0, 1.0, 1.0]); r=[_r.x.tolist(), float(_r.cost)]" % (_CX, _CY))
case("op.lsq_fsolve_2", "_x=so.fsolve(lambda x: [x[0]+0.5*(x[0]-x[1])**3-1.0, 0.5*(x[1]-x[0])**3+x[1]], [1.0, 1.0]); r=_x.tolist()")
case("op.lsq_fsolve_3", "_x=so.fsolve(lambda x: [3*x[0]-np.cos(x[1]*x[2])-0.5, x[0]**2-81*(x[1]+0.1)**2+np.sin(x[2])+1.06, np.exp(-x[0]*x[1])+20*x[2]+(10*np.pi-3)/3], [0.1, 0.1, -0.1]); r=_x.tolist()")
case("op.lsq_root_hybr", "_r=so.root(lambda x: [x[0]**2 - x[1] - 1, x[0] + x[1]**2 - 3], [1.0, 1.0]); r=[_r.x.tolist(), bool(_r.success)]")
_NA = [[1.0, 0.5, 0.2], [0.3, 1.2, 0.1], [0.7, 0.4, 1.5], [0.2, 0.9, 0.6], [1.1, 0.3, 0.8]]
case("op.nnls_a", f"_x,_n=so.nnls(np.array({_NA!r}), np.array([1.0, 2.0, 0.5, 1.5, 0.3])); r=[_x.tolist(), float(_n)]")
case("op.nnls_b", f"_x,_n=so.nnls(np.array({_NA!r}), np.array([1.0, 2.0, 3.0, 4.0, 5.0])); r=[_x.tolist(), float(_n)]")
case("op.nnls_c", f"_x,_n=so.nnls(np.array({_NA!r}), np.array([-1.0, -2.0, 0.5, -1.5, 0.3])); r=[_x.tolist(), float(_n)]")
case("op.lsq_lsq_linear", f"_r=so.lsq_linear(np.array({_NA!r}), np.array([1.0, 2.0, 0.5, 1.5, 0.3])); r=[_r.x.tolist(), float(_r.cost)]")
case("op.lsq_lsq_linear_bounded", f"_r=so.lsq_linear(np.array({_NA!r}), np.array([1.0, 2.0, 0.5, 1.5, 0.3]), bounds=([0.0, 0.0, -1.0], [0.4, 2.0, 0.3])); r=[_r.x.tolist(), float(_r.cost)]")
_LPS = {
    "classic": ([-1, -2], [[1, 1], [1, -1], [-1, 2]], [4, 2, 6], None, None, None),
    "bounds": ([1, 1], [[-1, -2]], [-3], None, None, [(0, 4), (0, 4)]),
    "eq": ([1, 2, 3], [[1, 0, 1]], [4], [[1, 1, 1]], [5], [(0, None), (0, None), (0, None)]),
    "free": ([1, -2], [[1, 1], [-1, 1]], [5, 3], None, None, [(None, None), (0, 4)]),
    "infeasible": ([1, 1], [[1, 1], [-1, -1]], [1, -3], None, None, None),
    "unbounded": ([-1, -1], [[1, -1]], [1], None, None, None),
    "negb": ([2, 3], [[-1, -1], [-1, 2]], [-4, 2], None, None, None),
    "diet": ([2.0, 3.5, 8.0, 1.5], [[-0.5, -0.3, -0.1, -0.4], [-0.1, -0.5, -0.4, -0.2], [-0.2, -0.2, -0.5, -0.1]], [-1.0, -0.8, -0.9], None, None, None),
    "ub_only": ([-3, -2], [[2, 1]], [10], None, None, [(None, 3), (0, 5)]),
}
for _n, (_c, _au, _bu, _ae, _be, _bd) in _LPS.items():
    case(f"op.linprog_{_n}", f"_r=so.linprog({_c!r}, A_ub={_au!r}, b_ub={_bu!r}, A_eq={_ae!r}, b_eq={_be!r}, bounds={_bd!r}); r=[int(_r.status), (_r.x.tolist() if _r.status==0 else None), (float(_r.fun) if _r.status==0 else None)]")
_CM = {
    "sq": [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]],
    "tall": [[4.0, 1.0], [2.0, 0.0], [3.0, 2.0], [1.0, 5.0]],
    "wide": [[4.0, 1.0, 3.0, 7.0], [2.0, 0.0, 5.0, 1.0]],
    "five": [[7.0, 5.0, 9.0, 8.0, 11.0], [9.0, 12.0, 7.0, 11.0, 9.0], [8.0, 5.0, 4.0, 6.0, 9.0], [7.0, 3.0, 10.0, 6.0, 8.0], [10.0, 6.0, 12.0, 8.0, 7.0]],
}
for _n, _m in _CM.items():
    for _mx in (False, True):
        case(f"op.lsa_{_n}_{'max' if _mx else 'min'}", f"_r,_c=so.linear_sum_assignment(np.array({_m!r}), maximize={_mx}); r=[_r.tolist(), _c.tolist()]")
_ISO = [[1.0, 3.0, 2.0, 4.0, 3.5, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0], [3.0, 1.0, 2.0, 1.5, 4.0, 3.9, 6.0], [2.0]]
for _k, _y in enumerate(_ISO):
    case(f"op.isotonic_{_k}", f"r=so.isotonic_regression({_y!r}).x.tolist()")
    case(f"op.isotonic_dec_{_k}", f"r=so.isotonic_regression({_y!r}, increasing=False).x.tolist()")
    case(f"op.isotonic_w_{_k}", f"r=so.isotonic_regression({_y!r}, weights={[1.0 + (i % 3) for i in range(len(_y))]!r}).x.tolist()")
case("op.rosen", "r=[so.rosen(np.array(v)) for v in ([1.0, 1.0], [-1.2, 1.0, 0.5, 2.0], [0.3, 0.2])]")
case("op.rosen_der", "r=[so.rosen_der(np.array(v)).tolist() for v in ([1.0, 1.0], [-1.2, 1.0, 0.5, 2.0], [0.3, 0.2])]")
case("op.rosen_hess", "r=[so.rosen_hess(np.array(v)).tolist() for v in ([1.0, 1.0], [-1.2, 1.0, 0.5, 2.0], [0.3, 0.2])]")


import scipy.interpolate as sip
_IPX = [0.0, 0.4, 1.1, 1.5, 2.7, 3.0, 3.8, 5.0, 5.2]
_IPY = [1.0, 0.5, -0.3, 0.8, 1.9, 1.2, -0.5, 0.1, 0.7]
def _ip_grid(x):
    a, b = x[0] - 0.5, x[-1] + 0.5
    step = (b - a) / 16
    return [a + i * step for i in range(16)] + [b]
def _ip_report(f, x):
    t = _ip_grid(x)
    out = [np.asarray([f(v) for v in t]).tolist()]
    return out
_MENV.update({"sip": sip, "_ip_grid": _ip_grid})
_BCS = {
    "nak": "'not-a-knot'", "natural": "'natural'", "clamped": "'clamped'",
    "mixed": "((1, 0.5), (2, -1.0))", "mixed2": "((2, 0.3), (1, -2.0))", "periodic": "'periodic'",
}
for _n in [2, 3, 4, 6, 9]:
    for _bn, _bc in _BCS.items():
        _x = _IPX[:_n]
        _y = _IPY[:_n]
        if _bn == "periodic":
            if _n < 3: continue
            _y = _y[:-1] + [_y[0]]
        case(f"ip.cs_{_n}_{_bn}", f"_x={_x!r}; _cs=sip.CubicSpline(_x, {_y!r}, bc_type={_bc}); _t=_ip_grid(_x); r=[_cs(_t).tolist(), _cs(_t, 1).tolist(), _cs(_t, 2).tolist(), _cs(_t, 3).tolist(), float(_cs.integrate(_x[0], _x[-1])), float(_cs.integrate(_x[0]+0.1, _x[-1]-0.2)), float(_cs.integrate(_x[-1]+0.3, _x[0]-0.4)), _cs.antiderivative()(_t).tolist(), _cs.derivative(2)(_t).tolist(), _cs.roots(extrapolate=False).tolist()]")
for _n in [2, 3, 4, 6, 9]:
    _x = _IPX[:_n]; _y = _IPY[:_n]
    case(f"ip.pchip_{_n}", f"_x={_x!r}; _p=sip.PchipInterpolator(_x, {_y!r}); _t=_ip_grid(_x); r=[_p(_t).tolist(), _p(_t, 1).tolist(), float(_p.integrate(_x[0], _x[-1]))]")
    case(f"ip.akima_{_n}", f"_x={_x!r}; _p=sip.Akima1DInterpolator(_x, {_y!r}); _t=_ip_grid(_x); r=[_p(_t).tolist(), _p(_t, 1).tolist()]")
    case(f"ip.makima_{_n}", f"_x={_x!r}; _p=sip.Akima1DInterpolator(_x, {_y!r}, method='makima', extrapolate=True); _t=_ip_grid(_x); r=[_p(_t).tolist(), _p(_t, 1).tolist()]")
    case(f"ip.hermite_{_n}", f"_x={_x!r}; _p=sip.CubicHermiteSpline(_x, {_y!r}, [0.5*v for v in {_y!r}]); _t=_ip_grid(_x); r=[_p(_t).tolist(), _p(_t, 2).tolist()]")
_SPX = [0.0, 0.5, 1.1, 1.7, 2.2, 3.0, 3.4, 4.1, 5.0, 5.6]
_SPY = [0.3, -0.4, 0.9, 0.2, -0.7, 0.5, 1.2, -0.3, -1.1, 0.6]
_SPQ = [-0.5, 0.0, 0.3, 1.1, 2.5, 4.4, 5.6, 6.1]
for _k in [1, 2, 3, 4, 5]:
    case(f"ip.splrep_{_k}", f"_t,_c,_kk=sip.splrep({_SPX!r}, {_SPY!r}, k={_k}, s=0); r=[_t.tolist(), _c.tolist(), int(_kk), [sip.splev({_SPQ!r}, (_t, _c, _kk), der=d).tolist() for d in range(0, {_k} + 1)], float(sip.splint(0.4, 4.9, (_t, _c, _kk))), [x.tolist() for x in sip.splder((_t, _c, _kk))[:2]], [x.tolist() if hasattr(x, 'tolist') else x for x in sip.splantider((_t, _c, _kk))]]")
def _try(f):
    try:
        return f()
    except Exception as e:
        return type(e).__name__
_MENV['_try'] = _try
_RX = [0.0, 0.5, 1.2, 2.0, 2.6, 3.5, 4.0]
_RY = [0.0, 1.0, 1.5, 2.7, 3.0, 4.4]
_RZ = [[float(np.sin(x) * np.cos(0.7 * y) + 0.1 * x * y) for y in _RY] for x in _RX]
for _kx, _ky in [(3, 3), (1, 1), (2, 3), (5, 4), (3, 1)]:
    case(f"ip.rbs_{_kx}{_ky}", f"_r=sip.RectBivariateSpline({_RX!r}, {_RY!r}, {_RZ!r}, kx={_kx}, ky={_ky}); r=[_r([-0.5, 0.3, 1.7, 3.9, 4.0], [0.2, 2.2, 4.0, 5.0]).tolist(), _r.ev([0.3, 1.7, 3.9], [0.2, 2.2, 4.0]).tolist(), _try(lambda: _r.ev([0.3, 1.7], [0.2, 2.2], dx=1).tolist()), _try(lambda: _r.ev([0.3, 1.7], [0.2, 2.2], dy=1).tolist()), _try(lambda: _r.ev([0.3, 1.7], [0.2, 2.2], dx=1, dy=1).tolist())]")
_GP = [[0.12, 0.83], [0.91, 0.27], [0.38, 0.52], [0.77, 0.94], [0.05, 0.14], [0.62, 0.41], [0.29, 0.68], [0.84, 0.05], [0.47, 0.36], [0.96, 0.79], [0.21, 0.97], [0.58, 0.11], [0.33, 0.21], [0.71, 0.63], [0.52, 0.88], [0.15, 0.49]]
_GV = [float(np.sin(3 * p[0]) + np.cos(2 * p[1]) + p[0] * p[1]) for p in _GP]
_GQ = [[0.5, 0.5], [0.2, 0.2], [0.8, 0.7], [0.45, 0.9], [0.99, 0.99], [0.02, 0.5], [0.6, 0.3]]
case("ip.griddata", f"r=[sip.griddata(np.array({_GP!r}), np.array({_GV!r}), np.array({_GQ!r}), method='linear').tolist(), sip.griddata(np.array({_GP!r}), np.array({_GV!r}), np.array({_GQ!r}), method='linear', fill_value=-1.0).tolist(), sip.griddata(np.array({_GP!r}), np.array({_GV!r}), np.array({_GQ!r}), method='nearest').tolist()]")
case("ip.ius", f"_q=np.array({_SPQ!r}); r=[[(lambda f: [f(_q).tolist(), f.get_knots().tolist(), f.get_coeffs().tolist(), f.derivative()(_q).tolist(), f.derivative(2)(_q).tolist() if k >= 2 else [], float(f.integral(0.3, 4.9)), f.antiderivative()(_q).tolist(), f.roots().tolist() if k == 3 else []])(sip.InterpolatedUnivariateSpline({_SPX!r}, {_SPY!r}, k=k)) for k in (1, 2, 3, 4, 5)]]")
case("ip.spalde", f"_t=sip.splrep({_SPX!r}, {_SPY!r}); r=[sip.spalde(x, _t).tolist() for x in (0.0, 1.0, 2.5, 5.6)]")
case("ip.interp_misc", f"r=[sip.pchip_interpolate({_SPX!r}, {_SPY!r}, {_SPQ!r}).tolist(), sip.pchip_interpolate({_SPX!r}, {_SPY!r}, {_SPQ!r}, der=1).tolist(), sip.barycentric_interpolate({_SPX!r}[:6], {_SPY!r}[:6], {_SPQ!r}).tolist(), sip.krogh_interpolate({_SPX!r}[:6], {_SPY!r}[:6], {_SPQ!r}).tolist(), sip.interpn(({_RX!r}, {_RY!r}), np.array({_RZ!r}), [[0.3, 0.2], [1.7, 2.2], [3.9, 4.0], [5.0, 1.0]], bounds_error=False).tolist(), sip.interpn(({_RX!r}, {_RY!r}), np.array({_RZ!r}), [[0.3, 0.2], [1.7, 2.2], [3.9, 4.0]], method='nearest').tolist()]")
case("ip.nd_interp", f"_q=np.array({_GQ!r}); r=[sip.LinearNDInterpolator(np.array({_GP!r}), np.array({_GV!r}))(_q).tolist(), sip.LinearNDInterpolator(np.array({_GP!r}), np.array({_GV!r}), fill_value=-1.0)(_q).tolist(), sip.NearestNDInterpolator(np.array({_GP!r}), np.array({_GV!r}))(_q).tolist()]")
case("ip.sproot", f"_tck=sip.splrep({_SPX!r}, {_SPY!r}, k=3, s=0); r=sip.sproot(_tck).tolist()")
case("ip.cs_bad_x", "r=sip.CubicSpline([0.0, 1.0, 1.0], [1.0, 2.0, 3.0])")
case("ip.cs_bad_periodic", "r=sip.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], bc_type='periodic')")
case("ip.cs_bad_len", "r=sip.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0])")


_BX = [0.0, 0.4, 1.1, 1.5, 2.7, 3.0, 3.8, 5.0]
_BY = [1.0, 0.5, -0.3, 0.8, 1.9, 1.2, -0.5, 0.1]
def _bgrid(x):
    a, b = x[0] - 0.6, x[-1] + 0.6
    step = (b - a) / 20
    return [a + i * step for i in range(20)] + [b]
_MENV["_bgrid"] = _bgrid
_SX = [0.0, 0.4, 1.1, 1.5, 2.3, 3.0, 3.2, 4.1, 4.4, 5.0, 5.9, 6.5]
_SY = [0.1, 0.9, 1.2, 0.7, -0.2, -0.6, 0.1, 0.8, 1.3, 0.9, 0.2, -0.4]
for _lam in (1e-4, 1e-2, 1.0, 100.0):
    case(f"ip.smooth_{_lam}", f"_b=sip.make_smoothing_spline({_SX!r}, {_SY!r}, lam={_lam!r}); _tg=_bgrid([0.0, 6.5]); r=[_b.c.tolist(), _b(_tg).tolist(), _b(_tg, 2).tolist()]")
_FHX = [0.0, 0.35, 0.8, 1.1, 1.9, 2.4, 3.0, 3.3, 4.1, 4.6, 5.2, 6.0]
case("ip.floater_hormann", f"_x=np.array({_FHX!r}); _y=np.exp(-_x / 3) * np.sin(1.5 * _x); _q=np.array([-0.5, 0.0, 0.2, 1.1, 2.7, 3.3, 5.5, 6.0, 7.0]); r=[sip.FloaterHormannInterpolator(_x, _y, d=d)(_q).tolist() for d in (0, 1, 3, 5, 11)] + [sip.FloaterHormannInterpolator(_x, _y, d=3).weights.tolist()]")
case("ip.aaa", "_z=np.linspace(-1, 1, 61); _q=np.array([-0.95, -0.5, -0.123, 0.0, 0.37, 0.81, 1.0]); r=[]\nfor _f, kw in ((np.exp(_z) / (1 + 25 * _z ** 2), {}), (np.exp(_z) / (1 + 25 * _z ** 2), dict(rtol=1e-6)), (np.abs(_z) + 0.1, dict(max_terms=12)), (np.tanh(5 * _z), dict(rtol=1e-9))):\n    _a = sip.AAA(_z, _f, clean_up=False, **kw)\n    r.append([_a.support_points.tolist(), _a.support_values.tolist(), _a(_q).tolist(), _a.errors.tolist()])")
_RP2 = [[0.0, 0.0], [1.0, 0.2], [0.4, 1.1], [1.5, 1.4], [0.7, 0.5], [-0.3, 0.9], [1.1, -0.4], [0.2, -0.6]]
_RV2 = [0.5, 1.3, -0.4, 0.9, 2.0, -1.1, 0.3, 0.7]
case("ip.rbf_legacy", f"_x1=np.array([0.0, 0.5, 1.2, 2.0, 2.9, 3.5, 4.4]); _d1=np.sin(_x1) + 0.2 * _x1; _q1=np.array([0.25, 1.0, 2.5, 4.0, -0.5]); _P=np.array({_RP2!r}); _v=np.array({_RV2!r}); _q2=np.array([[0.5, 0.5], [1.0, 1.0], [-0.1, 0.3], [0.9, -0.2]]); r=[[sip.Rbf(_x1, _d1, function=f, **kw)(_q1).tolist(), sip.Rbf(_P[:, 0], _P[:, 1], _v, function=f, **kw)(_q2[:, 0], _q2[:, 1]).tolist(), float(sip.Rbf(_x1, _d1, function=f, **kw).epsilon)] for f in ('multiquadric', 'inverse', 'gaussian', 'linear', 'cubic', 'quintic', 'thin_plate') for kw in ({{}}, dict(epsilon=1.3), dict(smooth=0.1))]")
case("ip.insert", "_x=np.array([0.0, 0.7, 1.4, 2.2, 3.1, 3.8, 4.5, 5.3, 6.0]); _y=np.cos(_x) + 0.1 * _x; r=[]\nfor _k in (1, 2, 3, 4):\n    _t = sip.splrep(_x, _y, k=_k)\n    for _x0, _m in ((2.5, 1), (2.5, 2), (1.4, 1), (4.0, 3 if _k > 3 else 1), (0.3, 1), (5.9, 2 if _k > 2 else 1)):\n        try:\n            _n = sip.insert(_x0, _t, m=_m); r.append([_n[0].tolist(), _n[1].tolist()[:len(_n[0]) - _k - 1], int(_n[2])])\n        except Exception as e:\n            r.append(type(e).__name__)")
case("ip.smooth_w", f"_b=sip.make_smoothing_spline({_SX!r}, {_SY!r}, w=[1+(i%3) for i in range(12)], lam=0.05); r=[_b.c.tolist()]")
_BXI = [0.0, 1.0, 2.5, 4.0]
for _nm, _yi in (("2", [[1, 2], [0, -1], [3, 0.5], [2, 1]]), ("3", [[1, 2, 0.5], [0, -1, 1], [3, 0.5, -2], [2, 1, 0]]), ("1", [[1], [0], [3], [2]])):
    case(f"ip.bpoly_deriv{_nm}", f"_p=sip.BPoly.from_derivatives({_BXI!r}, {_yi!r}); _tg=_bgrid([0.0, 4.0]); r=[_p.c.tolist(), _p(_tg).tolist(), _p.derivative()(_tg).tolist(), float(_p.integrate(0.3, 3.7)), float(_p.integrate(-1.0, 5.0))]")
case("ip.bpoly_power", "_pp=sip.PPoly([[1.0, -0.5, 2.0], [0.3, 0.2, -1.0], [2.0, 1.0, 0.0], [-1.0, 0.5, 1.0]], [0.0, 1.0, 2.5, 4.0]); _p=sip.BPoly.from_power_basis(_pp); _tg=_bgrid([0.0, 4.0]); r=[_p.c.tolist(), _p(_tg).tolist(), _pp(_tg).tolist()]")
for _k in [0, 1, 2, 3, 4, 5]:
    for _n in [8, 6]:
        case(f"ip.bs_k{_k}_{_n}", f"_x={_BX[:_n]!r}; _b=sip.make_interp_spline(_x, {_BY[:_n]!r}, k={_k}); _t=_bgrid(_x); r=[_b.t.tolist(), _b.c.tolist(), _b(_t).tolist(), _b(_t, 1).tolist() if {_k}>0 else [], (float(_b.integrate(_x[0], _x[-1])) if {_k}>0 else 0.0), (float(_b.integrate(0.3, 2.2)) if {_k}>0 else 0.0), (_b.antiderivative()(_t).tolist() if {_k}>0 else []), _b.derivative()(_t).tolist() if {_k}>0 else []]")
case("ip.bs_natural", f"_x={_BX!r}; _b=sip.make_interp_spline(_x, {_BY!r}, k=3, bc_type='natural'); _t=_bgrid(_x); r=[_b.c.tolist(), _b(_t).tolist(), _b(_t, 2).tolist()]")
case("ip.bs_clamped", f"_x={_BX!r}; _b=sip.make_interp_spline(_x, {_BY!r}, k=3, bc_type='clamped'); _t=_bgrid(_x); r=[_b.c.tolist(), _b(_t).tolist(), _b(_t, 1).tolist()]")
case("ip.bs_deriv_bc", f"_x={_BX!r}; _b=sip.make_interp_spline(_x, {_BY!r}, k=3, bc_type=([(1, 0.5)], [(2, -1.0)])); _t=_bgrid(_x); r=[_b.c.tolist(), _b(_t).tolist()]")
case("ip.bs_k5_deriv_bc", f"_x={_BX!r}; _b=sip.make_interp_spline(_x, {_BY!r}, k=5, bc_type=([(1, 0.5), (2, 0.0)], [(1, -1.0), (2, 0.5)])); _t=_bgrid(_x); r=[_b.c.tolist(), _b(_t).tolist()]")
case("ip.bs_lsq", "_x=[i*5/11 for i in range(12)]; _y=[0.1, 0.9, 1.2, 0.7, -0.2, -0.6, 0.1, 0.8, 1.3, 0.9, 0.2, -0.4]; _t=[0,0,0,0,1.5,3.0,5,5,5,5]; _b=sip.make_lsq_spline(_x, _y, _t, 3); _tg=_bgrid([0.0, 5.0]); r=[_b.c.tolist(), _b(_tg).tolist()]")
case("ip.bs_lsq_w", "_x=[i*5/11 for i in range(12)]; _y=[0.1, 0.9, 1.2, 0.7, -0.2, -0.6, 0.1, 0.8, 1.3, 0.9, 0.2, -0.4]; _t=[0,0,0,0,1.5,3.0,5,5,5,5]; _b=sip.make_lsq_spline(_x, _y, _t, 3, w=[1+(i%3) for i in range(12)]); r=[_b.c.tolist()]")
case("ip.bs_extrap", f"_x={_BX!r}; _b=sip.make_interp_spline(_x, {_BY!r}, k=3); _b.extrapolate=False; r=_b(_bgrid(_x)).tolist()")
_IKX = [3.0, 0.0, 1.2, 2.0, 4.5, 5.0]
_IKY = [1.5, 0.2, -0.7, 0.9, 2.1, 1.1]
_IKN = [0.0, 0.1, 1.2, 1.6, 2.5, 3.9, 4.55, 5.0]
for _kd in ["linear", "nearest", "nearest-up", "previous", "next", "zero", "slinear", "quadratic", "cubic"]:
    case(f"ip.i1d_{_kd}", f"_f=sip.interp1d({_IKX!r}, {_IKY!r}, kind='{_kd}'); r=_f({_IKN!r}).tolist()")
    case(f"ip.i1d_{_kd}_fill", f"_f=sip.interp1d({_IKX!r}, {_IKY!r}, kind='{_kd}', bounds_error=False, fill_value=-9.0); r=_f({_IKN!r} + [-1.0, 6.0]).tolist()")
    case(f"ip.i1d_{_kd}_pair", f"_f=sip.interp1d({_IKX!r}, {_IKY!r}, kind='{_kd}', bounds_error=False, fill_value=(-1.0, 7.0)); r=_f({_IKN!r} + [-1.0, 6.0]).tolist()")
    case(f"ip.i1d_{_kd}_extrap", f"_f=sip.interp1d({_IKX!r}, {_IKY!r}, kind='{_kd}', fill_value='extrapolate'); r=_f({_IKN!r} + [-1.0, 6.0]).tolist()")
    case(f"ip.i1d_{_kd}_oob", f"_f=sip.interp1d({_IKX!r}, {_IKY!r}, kind='{_kd}'); r=_f([-1.0, 2.0])")
case("ip.i1d_nan", f"_f=sip.interp1d({_IKX!r}, {_IKY!r}); r=_f([float('nan'), 2.0]).tolist()")
case("ip.lagrange", "r=sip.lagrange([0.0, 1.0, 2.5, 4.0], [1.0, -0.5, 2.0, 0.3]).coeffs.tolist()")
case("ip.barycentric", "_p=sip.BarycentricInterpolator([0.0, 1.0, 2.5, 4.0, 5.5], [1.0, -0.5, 2.0, 0.3, 1.1]); r=_p([0.0, 0.5, 1.0, 3.3, 5.5, 6.0, -1.0]).tolist()")
case("ip.krogh", "_p=sip.KroghInterpolator([0.0, 1.0, 2.5, 4.0, 5.5], [1.0, -0.5, 2.0, 0.3, 1.1]); r=_p([0.0, 0.5, 1.0, 3.3, 5.5, 6.0, -1.0]).tolist()")
_RG = [[0.0, 1.0, 2.5, 4.0], [0.5, 1.0, 2.0, 3.5, 5.0]]
_RV = [[gx * gy + gx * gx - 0.3 * gy for gy in _RG[1]] for gx in _RG[0]]
_RP = [[0.5, 0.7], [1.0, 1.0], [2.0, 3.0], [3.9, 4.9], [0.0, 5.0], [1.7, 2.2]]
case("ip.rgi_linear", f"_f=sip.RegularGridInterpolator({_RG!r}, np.array({_RV!r})); r=_f({_RP!r}).tolist()")
case("ip.rgi_nearest", f"_f=sip.RegularGridInterpolator({_RG!r}, np.array({_RV!r}), method='nearest'); r=_f({_RP!r}).tolist()")
case("ip.rgi_fill", f"_f=sip.RegularGridInterpolator({_RG!r}, np.array({_RV!r}), bounds_error=False, fill_value=-7.0); r=_f({_RP!r} + [[-1.0, 2.0], [2.0, 9.0]]).tolist()")
case("ip.rgi_extrap", f"_f=sip.RegularGridInterpolator({_RG!r}, np.array({_RV!r}), bounds_error=False, fill_value=None); r=_f({_RP!r} + [[-1.0, 2.0], [2.0, 9.0]]).tolist()")
case("ip.rgi_oob", f"_f=sip.RegularGridInterpolator({_RG!r}, np.array({_RV!r})); r=_f([[9.0, 1.0]])")
_G3 = [[0.0, 1.0, 2.0], [0.0, 0.5, 1.5, 2.0], [1.0, 3.0]]
_V3 = [[[a + 2 * b - 0.5 * c * a for c in _G3[2]] for b in _G3[1]] for a in _G3[0]]
case("ip.rgi_3d", f"_f=sip.RegularGridInterpolator({_G3!r}, np.array({_V3!r})); r=_f([[0.5, 0.7, 2.0], [1.9, 1.9, 1.1], [1.0, 0.5, 3.0]]).tolist()")
_RBX = [[0.0, 0.1], [1.0, 0.3], [0.4, 1.2], [1.5, 1.4], [0.9, 0.8], [0.2, 0.55], [1.2, 0.0], [0.7, 0.35]]
_RBD = [x * 2 - y + x * y for x, y in _RBX]
_RBQ = [[0.5, 0.5], [1.0, 1.0], [0.1, 1.3], [0.9, 0.3]]
for _kn, _eps in [("linear", None), ("thin_plate_spline", None), ("cubic", None), ("quintic", None), ("multiquadric", 1.5), ("inverse_multiquadric", 1.5), ("inverse_quadratic", 1.5), ("gaussian", 1.5)]:
    _e = "" if _eps is None else f", epsilon={_eps}"
    case(f"ip.rbf_{_kn}", f"_f=sip.RBFInterpolator({_RBX!r}, {_RBD!r}, kernel='{_kn}'{_e}); r=_f({_RBQ!r}).tolist()")
    case(f"ip.rbf_{_kn}_smooth", f"_f=sip.RBFInterpolator({_RBX!r}, {_RBD!r}, kernel='{_kn}', smoothing=0.1{_e}); r=_f({_RBQ!r}).tolist()")
    case(f"ip.rbf_{_kn}_deg", f"_f=sip.RBFInterpolator({_RBX!r}, {_RBD!r}, kernel='{_kn}', degree=2{_e}); r=_f({_RBQ!r}).tolist()")
case("ip.rbf_no_eps", f"r=sip.RBFInterpolator({_RBX!r}, {_RBD!r}, kernel='gaussian')")


import scipy.stats as st
_MENV["st"] = st
_STD = {
    "ks": [-0.2, 0.05, 0.13, 0.27, 0.43, 0.61, 0.77, 0.93, 1.2],
    "real": [-4.0, -2.0, -1.0, -0.3, 0.0, 0.4, 1.2, 3.0],
    "pos": [-1.0, 0.05, 0.2, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0],
    "unit": [-0.2, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98, 1.2],
    "neg": [1.0, -4.0, -2.0, -1.0, -0.5, -0.1],
    "landau": [-4.5, -3.0, -1.5, -0.3, 0.0, 0.7, 2.0, 12.0, 300.0],
    "pareto": [0.5, 1.0001, 1.2, 1.7, 2.5, 4.0, 9.0],
    "mid": [-1.0, 0.3, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0],
    "wrap": [-1.0, 0.2, 1.0, 2.0, 3.1, 4.0, 5.5, 6.2, 7.0],
}
_QS = [0.0, 0.001, 0.05, 0.3, 0.5, 0.8, 0.99, 0.9999, 1.0, 1.5]
_CONT = [
    ("norm", "norm", "", "real"), ("expon", "expon", "", "pos"), ("uniform", "uniform", "", "unit"),
    ("lognorm", "lognorm", "0.8", "pos"), ("gamma", "gamma", "2.5", "pos"), ("gamma_small", "gamma", "0.6", "pos"),
    ("chi2", "chi2", "4.5", "pos"), ("beta", "beta", "2.0, 3.5", "unit"), ("beta_u", "beta", "0.5, 0.7", "unit"),
    ("t", "t", "5.3", "real"), ("t_heavy", "t", "1.5", "real"), ("t_big", "t", "120.0", "real"),
    ("f", "f", "5.0, 8.5", "pos"), ("f2", "f", "3.0, 12.0", "pos"),
    ("cauchy", "cauchy", "", "real"), ("laplace", "laplace", "", "real"), ("logistic", "logistic", "", "real"),
    ("gumbel_r", "gumbel_r", "", "real"), ("gumbel_l", "gumbel_l", "", "real"),
    ("weibull_min", "weibull_min", "1.7", "pos"), ("weibull_max", "weibull_max", "1.7", "neg"),
    ("pareto", "pareto", "5.2", "pareto"), ("rayleigh", "rayleigh", "", "pos"), ("halfnorm", "halfnorm", "", "pos"),
    ("invgamma", "invgamma", "3.4", "pos"),
    ("maxwell", "maxwell", "", "pos"), ("chi", "chi", "3.3", "pos"), ("lomax", "lomax", "5.5", "pos"),
    ("powerlaw", "powerlaw", "1.7", "unit"), ("triang", "triang", "0.3", "unit"), ("arcsine", "arcsine", "", "unit"),
    ("cosine", "cosine", "", "real"),
    ("anglit", "anglit", "", "unit"),
    ("semicircular", "semicircular", "", "unit"),
    ("gompertz", "gompertz", "0.8", "pos"),
    ("fisk", "fisk", "3.2", "pos"),
    ("burr", "burr", "10.5, 4.3", "pos"),
    ("burr12", "burr12", "10.0, 4.0", "mid"),
    ("invweibull", "invweibull", "5.5", "pos"),
    ("halfcauchy", "halfcauchy", "", "pos"),
    ("halflogistic", "halflogistic", "", "pos"),
    ("hypsecant", "hypsecant", "", "real"),
    ("levy", "levy", "", "pos"),
    ("invgauss", "invgauss", "0.6", "pos"),
    ("wald", "wald", "", "pos"),
    ("exponpow", "exponpow", "2.7", "pos"),
    ("fatiguelife", "fatiguelife", "0.9", "pos"),
    ("foldnorm", "foldnorm", "1.2", "pos"),
    ("dgamma", "dgamma", "1.1", "real"),
    ("dweibull", "dweibull", "2.07", "real"),
    ("loglaplace", "loglaplace", "3.25", "pos"),
    ("truncexpon", "truncexpon", "4.7", "pos"),
    ("gennorm", "gennorm", "1.3", "real"),
    ("genpareto", "genpareto", "0.3", "pos"),
    ("genpareto_neg", "genpareto", "-0.3", "pos"),
    ("powernorm", "powernorm", "4.5", "real"),
    ("moyal", "moyal", "", "real"),
    ("nakagami", "nakagami", "4.97", "pos"),
    ("mielke", "mielke", "10.4, 3.6", "pos"),
    ("recipinvgauss", "recipinvgauss", "0.63", "mid"),
    ("genextreme", "genextreme", "0.3", "real"),
    ("genextreme_neg", "genextreme", "-0.4", "real"),
    ("gengamma", "gengamma", "4.42, 3.12", "pos"),
    ("gengamma_neg", "gengamma", "4.42, -3.12", "pos"),
    ("exponweib", "exponweib", "2.89, 1.95", "pos"),
    ("genlogistic", "genlogistic", "0.41", "real"),
    ("genhalflogistic", "genhalflogistic", "0.77", "pos"),
    ("halfgennorm", "halfgennorm", "0.68", "pos"),
    ("loggamma", "loggamma", "0.414", "real"),
    ("johnsonsu", "johnsonsu", "2.55, 2.25", "real"),
    ("johnsonsb", "johnsonsb", "4.32, 3.18", "unit"),
    ("skewnorm", "skewnorm", "4.0", "real"),
    ("truncnorm", "truncnorm", "-1.2, 2.0", "real"),
    ("vonmises", "vonmises", "3.99", "real"),
    ("wrapcauchy", "wrapcauchy", "0.4", "wrap"),
    ("rdist", "rdist", "3.8", "unit"),
    ("loguniform", "loguniform", "0.2, 5.0", "pos"),
    ("powerlognorm", "powerlognorm", "2.14, 0.446", "pos"),
    ("exponnorm", "exponnorm", "1.5", "real"),
    ("bradford", "bradford", "0.299", "unit"),
    ("gibrat", "gibrat", "", "pos"),
    ("laplace_asymmetric", "laplace_asymmetric", "2.0", "real"),
    ("trapezoid", "trapezoid", "0.3, 0.8", "unit"),
    ("alpha", "alpha", "3.57", "pos"),
    ("betaprime", "betaprime", "5.0, 6.5", "pos"),
    ("levy_l", "levy_l", "", "neg"),
    ("foldcauchy", "foldcauchy", "4.7", "pos"),
    ("skewcauchy", "skewcauchy", "0.5", "real"),
    ("kappa3", "kappa3", "1.5", "pos"),
    ("truncpareto", "truncpareto", "2.1, 5.0", "pos"),
    ("truncweibull_min", "truncweibull_min", "2.5, 0.4, 4.0", "pos"),
    ("genexpon", "genexpon", "9.1, 16.2, 3.3", "pos"),
    ("ncx2", "ncx2", "21, 1.06", "pos"),
    ("rice", "rice", "0.77", "pos"),
    ("ncf", "ncf", "27, 27, 0.416", "pos"),
    ("tukeylambda", "tukeylambda", "3.13", "real"),
    ("argus", "argus", "1.0", "unit"),
    ("pearson3", "pearson3", "0.5", "real"),
    ("norminvgauss", "norminvgauss", "2.0, 0.5", "real"),
    ("crystalball", "crystalball", "2.0, 3.0", "real"),
    ("nct", "nct", "14, 0.24", "real"),
    ("kstwobign", "kstwobign", "", "pos"),
    ("landau", "landau", "", "landau"),
    ("irwinhall", "irwinhall", "5", "pos"),
    ("vonmises_line", "vonmises_line", "3.99", "real"),
    ("ksone", "ksone", "10", "ks"),
    ("ksone_big", "ksone", "50", "ks"),
    ("kstwo", "kstwo", "10", "ks"),
    ("kstwo_b", "kstwo", "37", "ks"),
    ("kappa4", "kappa4", "0.5, -0.3", "real"),
    ("kappa4_b", "kappa4", "0.7, 0.5", "real"),
    ("kappa4_c", "kappa4", "-0.4, 0.6", "real"),
    ("jf_skew_t", "jf_skew_t", "2.5, 3.0", "real"),
    ("jf_skew_t_b", "jf_skew_t", "0.8, 1.5", "real"),
    ("dpareto_lognorm", "dpareto_lognorm", "0.3, 0.7, 3.5, 2.0", "pos"),
    ("dpareto_lognorm_b", "dpareto_lognorm", "-0.2, 0.5, 1.5, 0.8", "pos"),
    ("genhyperbolic", "genhyperbolic", "0.5, 2.0, 1.0", "real"),
    ("genhyperbolic_b", "genhyperbolic", "-1.5, 1.2, -0.4", "real"),
    ("genhyperbolic_c", "genhyperbolic", "2.0, 3.0, 0.0", "real"),
    ("gausshyper", "gausshyper", "1.5, 2.0, 0.8, 0.5", "unit"),
    ("gausshyper_b", "gausshyper", "2.0, 1.2, -0.5, 2.0", "unit"),
    ("geninvgauss", "geninvgauss", "0.7, 1.3", "pos"),
    ("geninvgauss_neg", "geninvgauss", "-1.4, 2.2", "pos"),
    ("rel_breitwigner", "rel_breitwigner", "36.5", "pos"),
    ("rel_breitwigner_small", "rel_breitwigner", "0.8", "pos"),
    ("irwinhall_small", "irwinhall", "2", "mid"),
]
for _label, _sc, _shape, _grid in _CONT:
    for _suffix, _loc, _scale in [("", 0.0, 1.0), ("_ls", 0.3, 1.7)]:
        _xs = [_loc + _scale * z for z in _STD[_grid]]
        _args = (_shape + ", " if _shape else "")
        _d = f"st.{_sc}({_args}loc={_loc!r}, scale={_scale!r})"
        case(f"st.c_{_label}{_suffix}", f"_d={_d}; _x=np.array({_xs!r}); _q=np.array({_QS!r}); r=[_d.pdf(_x).tolist(), _d.logpdf(_x).tolist(), _d.cdf(_x).tolist(), _d.logcdf(_x).tolist(), _d.sf(_x).tolist(), _d.logsf(_x).tolist(), _d.ppf(_q).tolist(), [float(_d.isf(v)) for v in _q]]")
        case(f"st.s_{_label}{_suffix}", f"_d={_d}; r=[[float(v) for v in _d.stats('mvsk')], float(_d.median()), [float(v) for v in _d.interval(0.9)]]")
        case(f"st.e_{_label}{_suffix}", f"_d={_d}; r=float(_d.entropy())")
        case(f"st.m_{_label}{_suffix}", f"_d={_d}; r=[float(_d.moment(n)) for n in (1, 2, 3, 4)]")
_DISC = [
    ("binom", "binom", "12, 0.35", [-1.0, 0.0, 1.0, 2.5, 4.0, 7.0, 12.0, 13.0]),
    ("binom_sparse", "binom", "50, 0.02", [0.0, 1.0, 2.0, 5.0, 9.0, 50.0]),
    ("bernoulli", "bernoulli", "0.3", [-1.0, 0.0, 1.0, 2.0]),
    ("poisson", "poisson", "3.7", [-1.0, 0.0, 1.0, 3.0, 3.5, 6.0, 12.0, 30.0]),
    ("poisson_big", "poisson", "40.0", [10.0, 30.0, 40.0, 41.0, 55.0, 80.0]),
    ("geom", "geom", "0.23", [0.0, 1.0, 2.0, 5.0, 11.0, 40.0]),
    ("nbinom", "nbinom", "4.5, 0.4", [-1.0, 0.0, 1.0, 5.0, 9.0, 25.0]),
    ("hypergeom", "hypergeom", "30, 12, 9", [-1.0, 0.0, 1.0, 3.0, 5.0, 9.0, 10.0]),
    ("randint", "randint", "3, 11", [2.0, 3.0, 4.0, 7.5, 10.0, 11.0]),
    ("logser", "logser", "0.65", [0.0, 1.0, 2.0, 4.0, 7.0, 20.0]),
    ("planck", "planck", "0.45", [-1.0, 0.0, 1.0, 3.0, 8.0, 25.0]),
    ("betabinom", "betabinom", "12, 2.5, 1.5", [-1.0, 0.0, 1.0, 4.0, 8.0, 12.0, 13.0]),
    ("zipf", "zipf", "6.5", [0.0, 1.0, 2.0, 3.0, 6.0, 15.0]),
    ("dlaplace", "dlaplace", "0.8", [-6.0, -3.0, -1.0, 0.0, 1.0, 2.0, 5.0, 9.0]),
    ("boltzmann", "boltzmann", "1.4, 19", [-1.0, 0.0, 1.0, 3.0, 7.0, 18.0, 19.0]),
    ("yulesimon", "yulesimon", "11.5", [0.0, 1.0, 2.0, 3.0, 7.0, 30.0]),
    ("zipfian", "zipfian", "1.25, 10", [0.0, 1.0, 2.0, 5.0, 10.0, 11.0]),
    ("skellam", "skellam", "15, 8", [-12.0, -5.0, -1.0, 0.0, 3.0, 8.0, 20.0]),
    ("poisson_binom", "poisson_binom", "[0.1, 0.4, 0.7, 0.2, 0.9]", [-1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 6.0]),
    ("nchypergeom_fisher", "nchypergeom_fisher", "140, 80, 60, 0.5", [10.0, 20.0, 28.0, 32.0, 36.0, 40.0, 44.0, 60.0]),
    ("nchypergeom_wallenius", "nchypergeom_wallenius", "140, 80, 60, 0.5", [10.0, 20.0, 28.0, 32.0, 36.0, 40.0, 44.0, 60.0]),
    ("nchypergeom_wallenius_b", "nchypergeom_wallenius", "30, 10, 15, 2.5", [0.0, 2.0, 4.0, 6.0, 7.0, 10.0, 11.0]),
    ("betanbinom", "betanbinom", "5, 5.5, 3.0", [-1.0, 0.0, 1.0, 3.0, 6.0, 12.0, 30.0]),
    ("betanbinom_b", "betanbinom", "4, 4.5, 2.0", [0.0, 1.0, 2.0, 5.0, 10.0, 25.0]),
    ("nhypergeom", "nhypergeom", "30, 12, 4", [-1.0, 0.0, 1.0, 3.0, 5.0, 9.0, 12.0, 13.0]),
]
_QD = [0.0, 0.001, 0.05, 0.3, 0.5, 0.8, 0.99, 0.9999, 1.0, 1.5]
for _label, _sc, _args, _ks in _DISC:
    for _suffix, _loc in [("", 0), ("_loc", 2)]:
        _kk = [k + _loc for k in _ks]
        _d = f"st.{_sc}({_args}, loc={_loc})"
        case(f"st.d_{_label}{_suffix}", f"_d={_d}; _k=np.array({_kk!r}); _q=np.array({_QD!r}); r=[_d.pmf(_k).tolist(), _d.logpmf(_k).tolist(), _d.cdf(_k).tolist(), _d.logcdf(_k).tolist(), _d.sf(_k).tolist(), _d.logsf(_k).tolist(), _d.ppf(_q).tolist(), [float(_d.isf(v)) for v in _q]]")
        case(f"st.ds_{_label}{_suffix}", f"_d={_d}; r=[[float(v) for v in _d.stats('mvsk')], float(_d.median()), [float(v) for v in _d.interval(0.9)]]")
        case(f"st.de_{_label}{_suffix}", f"_d={_d}; r=float(_d.entropy())")


_SA = [2.1, 3.4, 1.9, 5.6, 4.4, 3.8, 2.7, 6.1, 4.9, 3.3, 2.2, 5.0]
_SB = [3.0, 4.2, 5.1, 6.3, 4.8, 5.7, 3.9, 6.8, 5.2, 4.6]
_ST = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 7.0, 7.0]
_SC = [2.5, 3.1, 2.4, 5.2, 4.9, 3.5, 3.3, 5.8, 5.3, 3.0, 2.9, 5.5]
_SL = [1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0, 0.3, 1.8, 2.6, 3.3, 1.4, 0.7, 2.9, 2.1, 1.6, 0.8, 2.3, 1.0, 3.0]
def _R(code):
    return code
_DESC = {
    "describe": "_r=st.describe(_SA); r=[int(_r.nobs), [float(v) for v in _r.minmax], float(_r.mean), float(_r.variance), float(_r.skewness), float(_r.kurtosis)]",
    "describe_unbiased": "_r=st.describe(_SA, ddof=0, bias=False); r=[int(_r.nobs), float(_r.mean), float(_r.variance), float(_r.skewness), float(_r.kurtosis)]",
    "skew": "r=[float(st.skew(_SA)), float(st.skew(_SA, bias=False)), float(st.skew(_ST)), float(st.skew(_SB, bias=False))]",
    "kurtosis": "r=[float(st.kurtosis(_SA)), float(st.kurtosis(_SA, fisher=False)), float(st.kurtosis(_SA, bias=False)), float(st.kurtosis(_ST, fisher=False, bias=False))]",
    "moment": "r=[float(st.moment(_SA, m)) for m in (0, 1, 2, 3, 4, 5, 6)] + [float(st.moment(_SA, 3, center=2.0))]",
    "mode": "_m=st.mode(_ST); r=[float(_m.mode), int(_m.count)]",
    "variation": "r=[float(st.variation(_SA)), float(st.variation(_SA, ddof=1))]",
    "sem": "r=[float(st.sem(_SA)), float(st.sem(_SA, ddof=0))]",
    "zscore": "r=[st.zscore(_SA).tolist(), st.zscore(_SA, ddof=1).tolist()]",
    "means": "r=[float(st.gmean(_SA)), float(st.hmean(_SA)), float(st.pmean(_SA, 2.0)), float(st.pmean(_SA, -1.5)), float(st.pmean(_SA, 0.0))]",
    "tstats": "r=[float(st.tmean(_SA, (2.5, 5.5))), float(st.tvar(_SA, (2.5, 5.5))), float(st.tstd(_SA, (2.5, 5.5))), float(st.tsem(_SA, (2.5, 5.5))), float(st.tmin(_SA, 2.5)), float(st.tmax(_SA, 5.5)), float(st.tmean(_SA, (2.1, 5.0), (False, False)))]",
    "trim": "r=[float(st.trim_mean(_SA, 0.1)), float(st.trim_mean(_SA, 0.25)), sorted(st.trimboth(_SA, 0.1).tolist())]",
    "iqr": "r=[float(st.iqr(_SA)), float(st.iqr(_SA, rng=(10, 90))), float(st.iqr(_SA, scale='normal')), float(st.iqr(_SL))]",
    "mad": "r=[float(st.median_abs_deviation(_SA)), float(st.median_abs_deviation(_SA, scale='normal')), float(st.median_abs_deviation(_ST))]",
    "scoreatpercentile": "r=[float(st.scoreatpercentile(_SA, p)) for p in (0, 10, 33.3, 50, 90, 100)] + [float(st.scoreatpercentile(_SA, 33.3, interpolation_method='lower')), float(st.scoreatpercentile(_SA, 33.3, interpolation_method='higher'))]",
    "percentileofscore": "r=[float(st.percentileofscore(_ST, s, kind=k)) for s in (0.5, 3, 4, 7, 8) for k in ('rank', 'strict', 'weak', 'mean')]",
    "rankdata": "r=[st.rankdata(_ST, method=m).tolist() for m in ('average', 'min', 'max', 'dense', 'ordinal')]",
    "tiecorrect": "r=[float(st.tiecorrect(st.rankdata(_ST))), float(st.tiecorrect(st.rankdata(_SA)))]",
    "entropy": "r=[float(st.entropy([0.2, 0.3, 0.5])), float(st.entropy([1, 2, 3, 4], base=2)), float(st.entropy([0.2, 0.3, 0.5], [0.4, 0.4, 0.2])), float(st.entropy([0.0, 1.0]))]",
    "circ": "r=[float(st.circmean(_SA, high=7.0)), float(st.circvar(_SA, high=7.0)), float(st.circstd(_SA, high=7.0)), float(st.circmean([0.1, 6.2, 0.2]))]",
    "gstd": "r=[float(st.gstd(_SA)), float(st.gstd(_SB, ddof=0))]",
    "kstat": "r=[float(st.kstat(_SA, n)) for n in (1, 2, 3, 4)]",
}
for _n, _c in _DESC.items():
    case(f"st.f_{_n}", _c)
_MENV.update({"_SA": _SA, "_SB": _SB, "_ST": _ST, "_SC": _SC, "_SL": _SL})
_TESTS = {
    "ttest_1samp": "r=[[float(v) for v in (lambda x: (x.statistic, x.pvalue, x.df))(st.ttest_1samp(_SA, 3.0, alternative=a))] for a in ('two-sided', 'less', 'greater')]",
    "ttest_ind": "r=[[float(v) for v in (lambda x: (x.statistic, x.pvalue, x.df))(st.ttest_ind(_SA, _SB, equal_var=e, alternative=a))] for e in (True, False) for a in ('two-sided', 'less', 'greater')]",
    "ttest_rel": "r=[[float(v) for v in (lambda x: (x.statistic, x.pvalue, x.df))(st.ttest_rel(_SA, _SC, alternative=a))] for a in ('two-sided', 'less', 'greater')]",
    "ttest_from_stats": "_x=st.ttest_ind_from_stats(3.2, 1.1, 12, 4.1, 1.6, 10, equal_var=False); _y=st.ttest_ind_from_stats(3.2, 1.1, 12, 4.1, 1.6, 10); r=[float(_x.statistic), float(_x.pvalue), float(_y.statistic), float(_y.pvalue)]",
    "chisquare": "r=[[float(v) for v in st.chisquare(o, f)] for o, f in (([16, 18, 16, 14, 12, 12], None), ([16, 18, 16, 14, 12, 12], [16, 16, 16, 16, 16, 8]), ([5, 10, 25], [10, 10, 20]))] + [[float(v) for v in st.chisquare([16, 18, 16, 14, 12, 12], ddof=1)]]",
    "power_divergence": "r=[[float(v) for v in st.power_divergence([16, 18, 16, 14, 12, 12], [16, 16, 16, 16, 16, 8], lambda_=l)] for l in (0, -1, 2/3, -0.5, 2.0, 1)]",
    "chi2_contingency": "r=[[float(_x.statistic), float(_x.pvalue), int(_x.dof), _x.expected_freq.tolist()] for _x in (st.chi2_contingency([[10, 20], [25, 15]]), st.chi2_contingency([[10, 20], [25, 15]], correction=False), st.chi2_contingency([[10, 20, 30], [6, 9, 17], [5, 8, 20]]), st.chi2_contingency([[3, 4]]))]",
    "fisher_exact": "r=[[float(v) for v in st.fisher_exact(t, alternative=a)] for t in ([[8, 2], [1, 5]], [[10, 3], [4, 12]], [[0, 5], [4, 1]], [[6, 6], [6, 6]]) for a in ('two-sided', 'less', 'greater')]",
    "pearsonr": "r=[[float(v) for v in st.pearsonr(_SA, _SC)], [float(v) for v in st.pearsonr(_SA, _SB[:10] + [0, 0])], [float(v) for v in st.pearsonr([1.0, 2.0, 3.0, 4.5], [2.0, 4.1, 6.3, 9.0])], [float(v) for v in st.pearsonr([1.0, 2.0], [3.0, 5.0])]]",
    "spearmanr": "r=[[float(v) for v in st.spearmanr(_SA, _SC)], [float(v) for v in st.spearmanr(_ST, list(reversed(_ST)))], [float(v) for v in st.spearmanr(_SA, _SB[:10] + [1.0, 9.0])]]",
    "kendalltau": "r=[[float(v) for v in st.kendalltau(_SA, _SC)], [float(v) for v in st.kendalltau(_ST, _ST[::-1])], [float(v) for v in st.kendalltau(_SL, _SL[1:] + _SL[:1])], [float(v) for v in st.kendalltau([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 3.0, 2.0, 5.0, 4.0])]]",
    "linregress": "r=[[float(v) for v in (lambda z: (z.slope, z.intercept, z.rvalue, z.pvalue, z.stderr, z.intercept_stderr))(st.linregress(_SA, _SC))], [float(v) for v in (lambda z: (z.slope, z.intercept, z.rvalue, z.pvalue, z.stderr, z.intercept_stderr))(st.linregress(_SA, _SB[:10] + [1.0, 9.0]))]]",
    "mannwhitneyu": "r=[[float(v) for v in st.mannwhitneyu(x, y, alternative=a)] for x, y in (([1.1, 2.3, 3.7, 4.2, 5.9], [2.8, 6.1, 7.4, 8.0, 9.9, 3.3]), (_SA, _SB), (_ST, [2.0, 3.0, 5.0, 6.0, 6.0, 9.0])) for a in ('two-sided', 'less', 'greater')] + [[float(v) for v in st.mannwhitneyu(_SA, _SB, use_continuity=False)]]",
    "wilcoxon": "r=[[float(v) for v in st.wilcoxon(x, y, alternative=a)] for x, y in ((_SA, _SC), (_SA[:8], _SB[:8]), (_SL[:12], _SL[12:24])) for a in ('two-sided', 'less', 'greater')] + [[float(v) for v in st.wilcoxon(_SA, _SC, correction=True, method='asymptotic')], [float(v) for v in st.wilcoxon(_SA, _SC, method='asymptotic')], [float(v) for v in st.wilcoxon([1.5, 2.5, 0.5, 3.5, -0.5, 4.0, 0.0, 2.0, 1.0, 3.0, -1.0])]]",
    "kruskal": "r=[[float(v) for v in st.kruskal(_SA, _SB)], [float(v) for v in st.kruskal(_SA, _SB, _ST)], [float(v) for v in st.kruskal(_SL[:8], _SL[8:16], _SL[16:])]]",
    "f_oneway": "r=[[float(v) for v in st.f_oneway(_SA, _SB)], [float(v) for v in st.f_oneway(_SA, _SB, _ST)], [float(v) for v in st.f_oneway(_SL[:8], _SL[8:16], _SL[16:])]]",
    "bartlett": "r=[[float(v) for v in st.bartlett(_SA, _SB)], [float(v) for v in st.bartlett(_SA, _SB, _ST)]]",
    "levene": "r=[[float(v) for v in st.levene(_SA, _SB, center=c)] for c in ('median', 'mean')] + [[float(v) for v in st.levene(_SA, _SB, _ST, center='median')]]",
    "normality": "r=[[float(v) for v in st.skewtest(_SL)], [float(v) for v in st.kurtosistest(_SL)], [float(v) for v in st.normaltest(_SL)], [float(v) for v in st.jarque_bera(_SL)], [float(v) for v in st.skewtest(_SL + _SA)], [float(v) for v in st.normaltest(_SL + _SA)]]",
    "shapiro": "r=[[float(v) for v in st.shapiro(x)] for x in (_SA, _SB, _SL, _ST, _SA[:3], _SA[:4], _SA[:5], _SA[:6], _SL + _SA, [1.0, 2.0, 4.0], [1.0, 2.0, 3.0], list(range(1, 30)), [0.1 * i * i for i in range(1, 15)], _SL[:11], _SL[:12])]",
    "friedman": "r=[[float(v) for v in st.friedmanchisquare(_SA[:8], _SB[:8], _SC[:8])], [float(v) for v in st.friedmanchisquare([1.0, 2.0, 2.0, 3.0, 4.0], [2.0, 2.0, 1.0, 5.0, 3.0], [3.0, 1.0, 1.0, 4.0, 4.0], [1.0, 3.0, 2.0, 2.0, 5.0])]]",
    "page_trend": "_d=[[1,2,3,4],[2,1,4,3],[1,3,2,4]]; _e=[[1.5,2,3,4.5,3],[2,1,4,3,5],[1,3,2,4,2.5],[4,3,2,1,5]]; r=[[float(v) for v in (lambda x: (x.statistic, x.pvalue))(st.page_trend_test(d, method=m))] for d in (_d, _e) for m in ('asymptotic', 'exact')] + [[float(v) for v in (lambda x: (x.statistic, x.pvalue))(st.page_trend_test(_d, predicted_ranks=[2, 1, 3, 4], method='exact'))]]",
    "wasserstein_nd": "_u=[[0,0],[1,1],[2,0.5]]; _v=[[0.5,0],[1,2],[3,1.5]]; _u2=[[0.1,0.2],[1.3,0.4],[2.2,1.5],[0.7,2.1]]; r=[float(st.wasserstein_distance_nd(_u,_v)), float(st.wasserstein_distance_nd(_u2,_v)), float(st.wasserstein_distance_nd(_u2,_v,[1,2,3,4],[3,1,2])), float(st.wasserstein_distance_nd(_u,_u))]",
    "tukey": "_a=[24.5,23.5,26.4,27.1,29.9]; _b=[28.4,34.2,29.5,32.2,30.1]; _c=[26.1,28.3,24.3,26.2,27.8]; _r=st.tukey_hsd(_a,_b,_c); _ci=_r.confidence_interval(0.9); _d=st.studentized_range\nr=[_r.statistic.tolist(), _r.pvalue.tolist(), _ci.low.tolist(), _ci.high.tolist(), [float(_d.cdf(q,k,v)) for q,k,v in [(2.5,2,5),(3.0,4,10),(4.0,3,3),(1.0,5,30),(6.0,8,2),(3.5,3.5,12)]], [float(_d.pdf(q,k,v)) for q,k,v in [(2.5,2,5),(3.0,4,10),(3.5,3.5,12)]], [float(_d.ppf(p,k,v)) for p,k,v in [(0.95,3,12),(0.99,5,20),(0.1,3.5,12)]], [float(_d.sf(q,k,v)) for q,k,v in [(3.0,4,10),(5.0,6,15)]]]",
    "theilslopes": "r=[[float(v) for v in st.theilslopes(_SA)], [float(v) for v in st.theilslopes(_SC, _SA)], [float(v) for v in st.theilslopes(_SB, list(range(10)), alpha=0.9)], [float(v) for v in st.theilslopes([1.0, 3.0, 2.0, 5.0, 4.0, 4.0], [1.0, 1.0, 2.0, 3.0, 3.0, 4.0])]]",
    "ranksums": "r=[[float(v) for v in st.ranksums(_SA, _SB)], [float(v) for v in st.ranksums(_ST, [2.0, 3.0, 5.0, 6.0, 6.0, 9.0])]]",
    "mood": "r=[[float(v) for v in st.mood([1.2, 0.4, 2.2, 1.7, 3.1], [2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0])], [float(v) for v in st.mood(_SA, _SC)]]",
    "fligner": "r=[[float(v) for v in st.fligner(_SA, _SB, center=c)] for c in ('median', 'mean')] + [[float(v) for v in st.fligner(_SA, _SB, _ST, center='median')]]",
    "pointbiserial": "r=[float(v) for v in st.pointbiserialr([0, 1, 0, 1, 1, 0, 1, 0, 1, 1], _SB)]",
    "siegel": "r=[[float(v) for v in st.siegelslopes(_SA)], [float(v) for v in st.siegelslopes(_SC, _SA)], [float(v) for v in st.siegelslopes([1.0, 3.0, 2.0, 5.0, 4.0, 4.0], [1.0, 1.0, 2.0, 3.0, 3.0, 4.0])]]",
    "distances": "r=[float(st.wasserstein_distance(_SA, _SB)), float(st.energy_distance(_SA, _SB)), float(st.wasserstein_distance(_ST, _SC)), float(st.energy_distance(_ST, _SC)), float(st.wasserstein_distance([1, 2, 3.5], [2, 4, 4.5, 0]))]",
    "qmc": "import scipy.stats.qmc as _q; _h=_q.Halton(4, scramble=False); _a=_h.random(12); _b=_q.Halton(2, scramble=False).random(9); r=[_a.tolist(), _q.Halton(3, scramble=False).fast_forward(7).random(4).tolist(), [float(_q.discrepancy(_a, method=m)) for m in ('CD', 'WD', 'MD', 'L2-star')], [float(_q.discrepancy(_b, method=m)) for m in ('CD', 'WD', 'MD', 'L2-star')], _q.scale([[0.1, 0.9], [0.5, 0.25]], [1.0, -2.0], [3.0, 6.0]).tolist(), _q.scale([[1.5, 3.0], [2.0, 1.0]], [1.0, -2.0], [3.0, 6.0], reverse=True).tolist()]",
    "boxcox": "_x=[1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0]; _y,_l=st.boxcox(np.array(_x)); r=[_y.tolist(), float(_l), float(st.boxcox_llf(0.3, np.array(_x))), st.boxcox(np.array(_x), lmbda=0.5).tolist(), st.boxcox(np.array(_x), lmbda=0.0).tolist()]",
    "yeojohnson": "_x=[-1.2, 0.4, 2.2, -1.7, 3.1, 2.4, -0.9, 1.5, 2.8, 3.6, -1.1, 2.0]; _y,_l=st.yeojohnson(np.array(_x)); r=[_y.tolist(), float(_l), float(st.yeojohnson_llf(0.4, np.array(_x))), st.yeojohnson(np.array(_x), lmbda=0.4).tolist(), st.yeojohnson(np.array(_x), lmbda=0.0).tolist(), st.yeojohnson(np.array(_x), lmbda=2.0).tolist()]",
    "sigmaclip": "_x=[1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0, 40.0, -30.0]; _r=st.sigmaclip(np.array(_x), 2, 2); _r2=st.sigmaclip(np.array(_x)); r=[_r.clipped.tolist(), float(_r.lower), float(_r.upper), _r2.clipped.tolist(), float(_r2.lower), float(_r2.upper)]",
    "zmap": "r=[st.zmap(np.array(_SA), np.array(_SB)).tolist(), st.zmap(np.array(_SB[:4]), np.array(_SA), ddof=1).tolist()]",
    "binfreq": "_x=np.array([1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0]); r=[[a.cumcount.tolist(), float(a.lowerlimit), float(a.binsize), int(a.extrapoints)] for a in (st.cumfreq(_x, numbins=5), st.cumfreq(_x, numbins=3))] + [[a.frequency.tolist(), float(a.lowerlimit), float(a.binsize), int(a.extrapoints)] for a in (st.relfreq(_x, numbins=5), st.relfreq(_x, numbins=7))]",
    "binstat": "_x=np.array([1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0]); r=[[b.statistic.tolist(), b.bin_edges.tolist(), b.binnumber.tolist()] for b in (st.binned_statistic(_x, _x**2, s, bins=4) for s in ('mean', 'sum', 'count', 'median', 'std', 'min', 'max'))] + [st.binned_statistic(_x, _x, 'mean', bins=12).statistic.tolist()]",
    "binomtest": "r=[[float(st.binomtest(k, n, p, alternative=a).pvalue) for a in ('two-sided', 'less', 'greater')] for k, n, p in ((7, 20, 0.5), (3, 20, 0.5), (10, 20, 0.5), (0, 10, 0.3), (10, 10, 0.9), (55, 100, 0.4))]",
    "ks": "_n=st.norm(loc=2.0, scale=1.0).cdf; r=[[float(v) for v in f] for f in (st.ks_1samp(_SL, _n, method='asymp'), st.ks_1samp(_SL, _n), st.ks_1samp(_SA, _n, method='exact'), st.ks_2samp(_SA, _SB, method='asymp'), st.ks_2samp(_SA, _SL, method='asymp'), st.ks_2samp(_SA, _SB), st.ks_2samp(_SA, _SL), st.ks_2samp(_SL[:7], _SA), st.ks_2samp(_SB, _SB[::-1]))]",
    "alexandergovern": "_f=lambda *g: (lambda z: [float(z.statistic), float(z.pvalue)])(st.alexandergovern(*map(np.array, g))); r=[_f(_SA, _SB), _f(_SA, _SB, _ST), _f(_SL[:8], _SL[8:16], _SL[16:])]",
    "brunnermunzel": "r=[[float(v) for v in st.brunnermunzel(x, y, alternative=a, distribution=d)] for x, y in ((_SA, _SB), (_SA, _SC), (_ST, [2.0, 3.0, 5.0, 6.0, 6.0, 9.0])) for a in ('two-sided', 'less', 'greater') for d in ('t', 'normal')]",
    "combine": "_p=[0.01, 0.2, 0.3, 0.045, 0.6]; r=[[float(v) for v in st.combine_pvalues(_p, method=m)] for m in ('fisher', 'pearson', 'mudholkar_george', 'tippett', 'stouffer')] + [[float(v) for v in st.combine_pvalues(_p, method='stouffer', weights=[1, 2, 3, 2, 1])]]",
    "fdr": "_p=[0.01, 0.2, 0.3, 0.045, 0.6, 0.001, 0.04, 0.9]; r=[st.false_discovery_control(_p).tolist(), st.false_discovery_control(_p, method='by').tolist()]",
    "obrien": "r=[[v.tolist() for v in st.obrientransform(_SA, _SB)], st.obrientransform(_ST)[0].tolist()]",
    "gzscore": "r=[st.gzscore(_SA).tolist(), st.gzscore(_SB, ddof=1).tolist()]",
    "expectile": "r=[float(st.expectile(_SA, alpha=a)) for a in (0.0, 0.1, 0.5, 0.75, 1.0)] + [float(st.expectile(_SA, alpha=0.3, weights=[1+(i%3) for i in range(12)]))]",
    "directional": "_d=[[1.0, 0.2, 0.1], [0.8, 0.5, -0.3], [0.3, 1.2, 0.5], [-0.2, 0.9, 1.0]]; _r=st.directional_stats(_d); r=[_r.mean_direction.tolist(), float(_r.mean_resultant_length)]",
    "diffentropy": "r=[float(st.differential_entropy(x, method=m, **k)) for x in (_SL, _SA + _SB) for m in ('vasicek', 'van es') for k in ({}, {'window_length': 2}, {'base': 2.0})]",
    "ms_stats": "import scipy.stats.mstats as _m; _a=np.ma.array(_SA, mask=[0,0,1,0,0,0,0,1,0,0,0,0]); _f=float; r=[_f(_m.gmean(_a)), _f(_m.hmean(_a)), [_f(_m.skew(_a, bias=b)) for b in (True, False)], [_f(_m.kurtosis(_a, fisher=f, bias=b)) for f in (True, False) for b in (True, False)], [_f(_m.moment(_a, k)) for k in (2, 3, 4)], _f(_m.variation(_a)), _f(_m.sem(_a)), _f(_m.sem(_a, ddof=0)), _f(_m.tmean(_a, (2.5, 5.5))), _f(_m.tmean(_a, (2.5, 5.5), (False, True))), _f(_m.tmean(_a, (None, 5.0))), _f(_m.tvar(_a, (2.5, 5.5))), _f(_m.tvar(_a, (2.5, 5.5), ddof=0)), _f(_m.tsem(_a, (2.5, 5.5))), _f(_m.tmin(_a, 2.5)), _f(_m.tmin(_a, 2.7, inclusive=False)), _f(_m.tmax(_a, 5.0)), _f(_m.tmax(_a, 4.9, inclusive=False))]",
    "ms_tests": "import scipy.stats.mstats as _m; _a=np.ma.array(_SA, mask=[0,0,1,0,0,0,0,1,0,0,0,0]); _b=np.ma.array(_SC, mask=[0,0,0,0,1,0,0,0,0,0,1,0]); _l=np.ma.array(_SL, mask=[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0]); _f=lambda r: [float(v) for v in r]; _g=np.ma.array(_SB, mask=[0,0,0,1,0,0,0,0,0,0]); _bin=np.ma.array([0,1,0,1,1,0,1,0,1,1,0,1], mask=[0,0,0,0,0,0,1,0,0,0,0,0]); _r=_m.linregress(_a, _b); r=[_f(_m.pearsonr(_a, _b)), [float(v) for v in (_r.slope, _r.intercept, _r.rvalue, _r.pvalue, _r.stderr)], _f(_m.pointbiserialr(_bin, _a)), _f(_m.ttest_1samp(_a, 3.0)), [_f(_m.ttest_ind(_a, _g, equal_var=e)) for e in (True, False)], _f(_m.ttest_rel(_a, _b)), _f(_m.skewtest(_l)), _f(_m.kurtosistest(_l)), _f(_m.normaltest(_l)), _f(_m.kruskal(_a, _g)), _f(_m.f_oneway(_a, _g, _b))]",
    "ms_delegates": "import scipy.stats.mstats as _m; _a=np.ma.array(_SA, mask=[0,0,1,0,0,0,0,1,0,0,0,0]); _b=np.ma.array(_SC, mask=[0,0,0,0,1,0,0,0,0,0,1,0]); _g=np.ma.array(_SB, mask=[0,0,0,1,0,0,0,0,0,0]); _e=np.ma.array([10.0, 12.0, 8.0, 15.0, 9.0], mask=[0,0,0,0,0]); _e2=np.ma.array([10.8, 10.8, 10.8, 10.8, 10.8], mask=[0,0,0,0,0]); _p=lambda r: [float(r[0]), float(r[1])]\n_x=np.ma.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 0.0], mask=[0,0,0,0,0,0,1])\nr=[_p(_m.brunnermunzel(_a, _g)), _p(_m.brunnermunzel(_a, _g, alternative='less', distribution='normal')), _p(_m.chisquare(_e)), _p(_m.chisquare(_e, _e2)), _p(_m.chisquare(_e, _e2, ddof=1)), _p(_m.kendalltau(_a, _b)), _p(_m.spearmanr(_a, _b)), _p(_m.mannwhitneyu(_a, _g)), _p(_m.mannwhitneyu(_a, _g, use_continuity=False)), _p(_m.ks_1samp(_a, st.norm(4, 1.5).cdf)), _p(_m.kstest(_a, st.norm(3.5, 1.2).cdf)), _p(_m.ks_2samp(_a, _g)), _p(_m.ks_twosamp(_a, _b)), [float(v[0]) for v in _m.mode(_x)], _m.rankdata(_a).tolist(), _m.rankdata(_a, use_missing=True).tolist(), _m.argstoarray(_a, _g).tolist(), [float(v) for v in _m.theilslopes(_b, _a)], [float(v) for v in _m.siegelslopes(_b, _a)]]",
    "probplot": "_pp = st.probplot(np.array(_SA)); _pn = st.probplot(np.array(_SL), fit=False); _g = st.probplot(np.array(_SB), dist='expon'); _f = lambda p: [p[0][0].tolist(), p[0][1].tolist(), [float(v) for v in p[1]]]\nr = [_f(_pp), [_pn[0].tolist(), _pn[1].tolist()], [_g[0][0].tolist()[:3], [float(v) for v in _g[1]]], [v.tolist() for v in st.ppcc_plot(np.array(_SA), -1.0, 2.0, N=9)], [v.tolist() for v in st.boxcox_normplot(np.array(_SA), -1.5, 2.0, N=8)], [v.tolist() for v in st.yeojohnson_normplot(np.array(_SL) - 1.5, -1.0, 3.0, N=7)]]",
    "normmax": "r = [float(st.ppcc_max(np.array(_SA))), float(st.ppcc_max(np.array(_SL), brack=(-0.5, 0.5))), float(st.boxcox_normmax(np.array(_SA))), float(st.boxcox_normmax(np.array(_SA), method='mle')), float(st.boxcox_normmax(np.array(_SL))), float(st.boxcox_normmax(np.array(_SL), method='mle')), float(st.yeojohnson_normmax(np.array(_SA))), float(st.yeojohnson_normmax(np.array(_SL) - 1.5)), float(st.yeojohnson_normmax(np.array([-3.0, -1.0, -2.2, -0.5, -4.1])))]",
    "summaries": "_x = np.array([0.1, 0.4, 0.5, 0.9, 0.35, 0.7, 0.2, 0.55, 0.8, 0.62]); _y = np.array([1.0, 2.0, 2.5, 0.5, 1.5, 2.2, 1.2, 0.9, 2.9, 1.7]); _z = np.array([0.3, 0.8, 0.1, 0.5, 0.9, 0.2, 0.4, 0.6, 0.7, 0.45]); _v = np.array([3.0, 1.0, 4.0, 1.5, 9.0, 2.6, 5.0, 0.5, 7.0, 6.0])\n_o = []\nfor _s in ('mean', 'sum', 'count', 'median', 'std', 'min', 'max'):\n    _b = st.binned_statistic_2d(_x, _y, _v, _s, bins=[3, 2]); _o.append([_b.statistic.ravel().tolist(), _b.x_edge.tolist(), _b.y_edge.tolist(), _b.binnumber.tolist()])\n_d = st.binned_statistic_dd(np.stack([_x, _y, _z]).T, _v, 'mean', bins=[2, 2, 3]); _o.append([_d.statistic.ravel().tolist(), [e.tolist() for e in _d.bin_edges], _d.binnumber.tolist()])\n_e = st.ecdf(np.array([3.0, 1.0, 2.0, 2.0, 5.0, 3.0, 3.0])); _o.append([_e.cdf.quantiles.tolist(), _e.cdf.probabilities.tolist(), _e.sf.probabilities.tolist()])\n_ps = [0.0, 0.1, 0.25, 0.5, 0.77, 0.9, 1.0]\nfor _m in ('inverted_cdf', 'averaged_inverted_cdf', 'closest_observation', 'interpolated_inverted_cdf', 'hazen', 'weibull', 'linear', 'median_unbiased', 'normal_unbiased', 'harrell-davis'):\n    _o.append(st.quantile(_x, np.array(_ps), method=_m).tolist())\n_bm = st.bayes_mvs(_x, 0.9); _bm2 = st.bayes_mvs(np.array(_SL), 0.5)\n_o.append([[float(b.statistic), float(b.minmax[0]), float(b.minmax[1])] for b in _bm + _bm2])\nr = _o",
    "qmc_geometric": "import scipy.stats.qmc as _q; _a = _q.Halton(4, scramble=False).random(12); _b = _q.Halton(2, scramble=False).random(9); _c = np.array([[0.1, 0.2], [0.8, 0.3], [0.4, 0.9], [0.55, 0.5], [0.95, 0.95]])\nr = [float(_q.geometric_discrepancy(x, m, mt)) for x in (_a, _b, _c) for m in ('mindist', 'mst') for mt in ('euclidean', 'cityblock', 'chebyshev')]",
    "ms_rest": "import scipy.stats.mstats as _m; _a=np.ma.array([2.1, 3.4, 1.9, 5.6, 4.4, 3.8, 2.7, 6.1, 4.9, 3.3, 2.2, 5.0], mask=[0,0,1,0,0,0,0,1,0,0,0,0]); _b=np.ma.array([2.5, 3.1, 2.4, 5.2, 4.9, 3.5, 3.3, 5.8, 5.3, 3.0, 2.9, 5.5], mask=[0,0,0,0,1,0,0,0,0,0,1,0]); _g=np.ma.array([3.0, 4.2, 5.1, 6.3, 4.8, 5.7, 3.9, 6.8, 5.2, 4.6, 1.7, 8.2], mask=[0,0,0,1,0,0,0,0,0,0,0,0]); _c=np.ma.array([0.3,0.9,0.1,0.5,0.8,0.2,0.7,0.4,0.6,1.1,1.4,0.05], mask=[0,0,0,0,0,0,1,0,0,0,0,0]); _f=float\n_d=_m.describe(_a); _d2=_m.describe(_a, ddof=1, bias=False)\n_x=np.ma.array(np.array([[1.2,3.4,2.2],[2.5,3.1,2.9],[1.9,4.4,3.3],[3.7,3.0,2.1],[2.8,5.2,4.8],[4.1,3.9,3.6],[3.3,6.1,2.7],[5.0,4.7,5.5]]), mask=[[0,0,0],[0,1,0],[0,0,0],[0,0,1],[0,0,0],[1,0,0],[0,0,0],[0,0,0]])\n_ks=_m.kendalltau_seasonal(_x); _sn=_m.sen_seasonal_slopes(_x)\n_ob=_m.obrientransform(_a.copy(), _g.copy()); _ci=_m.mquantiles_cimj(_a, [0.25,0.5,0.75], alpha=0.1)\nr=[[int(_d[0]), [_f(_d[1][0]), _f(_d[1][1])], _f(_d[2]), _f(_d[3]), _f(_d[4]), _f(_d[5])], [int(_d2[0]), _f(_d2[2]), _f(_d2[3]), _f(_d2[4]), _f(_d2[5])], [_f(_m.scoreatpercentile(_a, p)) for p in (10, 40, 90)], _f(_m.scoreatpercentile(_a.copy(), 50, limit=(2.0, 5.5), alphap=0.5, betap=0.5)), [_f(v) for v in _m.friedmanchisquare(_a, _b, _c)], [x.tolist() for x in _ob.T], [_f(v) for v in _sn[0]] + [_f(_sn[1])], [_f(v) for v in _ks['seasonal tau']], [_f(_ks[k]) for k in ('global tau', 'global tau (alt)', 'global p-value (indep)', 'global p-value (dep)', 'chi2 total', 'chi2 trend')], [_f(v) for v in _ks['seasonal p-value']], _f(_m.compare_medians_ms(_a, _g)), [_f(v) for v in _ci[0]], [_f(v) for v in _ci[1]], [_f(v) for v in _m.rsh(_a.compressed())], [_f(v) for v in _m.rsh(_a, points=[2.0, 3.5, 5.0])]]",
    "ms_trim": "import scipy.stats.mstats as _m; _a=np.ma.array(_SA, mask=[0,0,1,0,0,0,0,1,0,0,0,0]); r=[_m.trima(_a, (2.5, 5.5)).tolist(), _m.trima(_a, (2.5, 5.5), (False, False)).tolist(), _m.trima(_a, (None, 4.0)).tolist(), _m.trimr(_a, (0.2, 0.1)).tolist(), _m.trimr(_a, (0.2, 0.1), (False, False)).tolist(), _m.trimr(_a, (None, 0.3)).tolist(), _m.trimtail(_a, 0.25).tolist(), _m.trimtail(_a, 0.25, 'right').tolist(), _m.trimboth(_a, 0.15).tolist(), _m.trim(_a, (2.5, 5.5)).tolist(), _m.trim(_a, (0.1, 0.2), relative=True).tolist(), _m.winsorize(_a, (0.2, 0.1)).tolist(), _m.winsorize(_a, (0.15, 0.15), (False, False)).tolist(), _m.winsorize(_a, (None, 0.25)).tolist()]",
    "ms_trimmed": "import scipy.stats.mstats as _m; _a=np.ma.array(_SA, mask=[0,0,1,0,0,0,0,1,0,0,0,0]); _f=float; _c=_m.trimmed_mean_ci(_a, (0.2, 0.2)); r=[_f(_m.trimmed_mean(_a)), _f(_m.trimmed_mean(_a, (0.2, 0.1))), _f(_m.trimmed_mean(_a, (2.5, 5.5), relative=False)), _f(_m.trimmed_var(_a, (0.2, 0.2))), _f(_m.trimmed_var(_a, (0.2, 0.2), ddof=1)), _f(_m.trimmed_std(_a, (0.1, 0.2))), _f(_m.trimmed_stde(_a, (0.2, 0.2))), [_f(v) for v in _c], [_f(v) for v in _m.trimmed_mean_ci(_a, (0.1, 0.3), alpha=0.1)]]",
    "ms_quant": "import scipy.stats.mstats as _m; _a=np.ma.array(_SA, mask=[0,0,1,0,0,0,0,1,0,0,0,0]); _p=[0.1, 0.25, 0.5, 0.9]; _f=lambda v: [float(x) for x in v]; r=[_f(_m.mquantiles(_a)), _f(_m.mquantiles(_a, _p, alphap=0.0, betap=0.0)), _f(_m.mquantiles(_a, _p, alphap=0.5, betap=0.5)), _f(_m.hdquantiles(_a, _p)), [_f(v) for v in _m.hdquantiles(_a, _p, var=True)], float(_m.hdmedian(_a)), _f(_m.hdquantiles_sd(_a, _p)), _f(_m.mjci(_a, _p)), _f(_m.median_cihs(_a)), _f(_m.median_cihs(_a, 0.1)), _f(_m.idealfourths(_a)), _m.plotting_positions(_a).tolist(), _m.plotting_positions(_a, 0.3, 0.3).tolist(), _m.msign(np.ma.array([-2.0, 0.0, 3.0, 1.0], mask=[0, 0, 0, 1])).tolist()]",
    "ms_ties": "import scipy.stats.mstats as _m; _t=np.ma.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 7.0, 7.0, 9.0], mask=[0,0,0,0,0,0,1,0,0,0,0,1]); _z=_m.zscore(_t); _w=_m.zmap(np.ma.array([1.0, 4.0, 6.0], mask=[0, 1, 0]), _t, ddof=1); r=[[x.tolist() for x in _m.find_repeats(_t)], [[int(k), int(v)] for k, v in sorted(_m.count_tied_groups(_t).items())], [[int(k), int(v)] for k, v in sorted(_m.count_tied_groups(_t, use_missing=True).items())], _z.tolist(), _w.tolist()]",
    "anderson": "import warnings as _w\nwith _w.catch_warnings():\n    _w.simplefilter('ignore')\n    r=[]\n    for _x in (_SA, _SB, _SL, _ST, _SL + _SA):\n        for _d in ('norm', 'expon'):\n            _a=st.anderson(np.array(_x), _d); _b=st.anderson(np.array(_x), _d, method='interpolate'); r.append([float(_a.statistic), _a.critical_values.tolist(), _a.significance_level.tolist(), float(_b.pvalue)])",
    "epps": "r=[[float(v) for v in st.epps_singleton_2samp(a, b, **kw)] for a, b, kw in ((_SA, _SB, {}), (_SA, _SC, {}), (_SL, _SA, {}), (_SA, _SB, dict(t=(0.3, 0.7, 1.1))), (_SL + _SA, [v + 0.7 for v in _SL] + _SB, {}), (_SA, _SC, dict(t=(0.5,))))]",
    "median_test": "r=[]\nfor _s in ((_SA, _SB), (_SA, _SB, _SC), (_SL, _SA), (_ST, [2.0, 3.0, 5.0, 6.0, 6.0, 9.0])):\n    for _t in ('below', 'above', 'ignore'):\n        for _c in (True, False):\n            _m=st.median_test(*_s, ties=_t, correction=_c); r.append([float(_m.statistic), float(_m.pvalue), float(_m.median), _m.table.tolist()])",
    "quantile_test": "r=[[float(v) for v in (lambda z: (z.statistic, z.statistic_type, z.pvalue))(st.quantile_test(x, q=q, p=p, alternative=a))] for x, q, p in ((_SA, 3.5, 0.5), (_ST, 3.0, 0.3), (_SL, 2.0, 0.6), (_SB, 5.0, 0.2)) for a in ('two-sided', 'less', 'greater')]",
    "cramervonmises": "r=[[float(v) for v in (lambda z: (z.statistic, z.pvalue))(st.cramervonmises(np.array(x), c))] for x, c in ((_SL, st.norm(1.9, 0.9).cdf), (_SL, st.uniform(0, 4).cdf), (_SA, st.norm(4, 1.5).cdf), (_SB, st.expon(3, 2.5).cdf), (_SL + _SA, st.norm(2.5, 1.4).cdf), (_SA[:6], st.norm(3.5, 1.5).cdf))]",
    "cvm2": "r=[[float(v) for v in (lambda z: (z.statistic, z.pvalue))(st.cramervonmises_2samp(np.array(a), np.array(b), method=m))] for a, b, m in ((_SA, _SB, 'exact'), (_SA, _SB, 'asymptotic'), (_SA, _SC, 'exact'), (_SL, _SA, 'asymptotic'), (_ST, _SB, 'asymptotic'), (_ST, _SB, 'exact'), (_SA[:5], _SB[:4], 'exact'), (_SL, _SB, 'auto'), (_SA[:7], _SB[:6], 'auto'))]",
    "ansari": "r=[[float(v) for v in st.ansari(np.array(a), np.array(b), alternative=alt, method=m)] for a, b in ((_SA, _SB), (_SA, _SC), (_SL, _SA), (_ST, _SB), (_SA[:7], _SB[:4])) for alt in ('two-sided', 'less', 'greater') for m in ('auto', 'asymptotic', 'exact')]",
    "trim1": "r=[sorted(float(v) for v in st.trim1(a, p, tail=t)) for a, p, t in ((_SA, 0.2, 'left'), (_SA, 0.2, 'right'), (_SL, 0.1, 'right'), (_SL, 0.35, 'left'), (_SB, 0.05, 'right'), (_SB, 1.0, 'left'))]",
    "poisson_means": "r=[[float(v) for v in st.poisson_means_test(k1, n1, k2, n2, diff=d, alternative=a)] for k1, n1, k2, n2, d in ((10, 20, 15, 25, 0), (50, 7.5, 30, 6.2, 0), (3, 4, 8, 3, 0), (20, 10, 10, 9, 0.5), (0, 5, 4, 6, 0), (6, 2, 1, 3, 3)) for a in ('two-sided', 'less', 'greater')]",
    "logrank": "r=[[float(v) for v in (lambda z: (z.statistic, z.pvalue))(st.logrank(st.CensoredData(uncensored=u1, right=c1), st.CensoredData(uncensored=u2, right=c2), alternative=a))] for u1, c1, u2, c2 in (([1.0, 3.0, 4.0, 7.0, 9.0], [5.0, 8.0], [2.0, 6.0, 6.0, 10.0, 12.0], [11.0, 13.0]), (_SA[:6], [4.5, 5.5], _SB[:6], [4.0]), (_SL[:12], [], _SL[12:], [1.0, 2.0, 3.0]), ([2.0, 2.0, 3.0, 5.0], [3.0], [1.0, 4.0, 4.0, 6.0, 7.0], [4.0, 9.0])) for a in ('two-sided', 'less', 'greater')]",
    "anderson_ksamp": "import warnings as _w\nwith _w.catch_warnings():\n    _w.simplefilter('ignore')\n    r=[]\n    for _S in ((_SA, _SB), (_SA, _SB, _SC), (_SL, _SA), (_ST, _SB, [2.0, 3.0, 5.0, 6.0, 6.0, 9.0]), (_SA, [v + 4.0 for v in _SB]), (_SA, [v * 2.5 for v in _SC])):\n        for _v in ('midrank', 'right', 'continuous'):\n            _r = st.anderson_ksamp([np.array(v) for v in _S], variant=_v)\n            r.append([float(_r.statistic), float(_r.pvalue)])",
    "somersd": "r=[[float(v) for v in (lambda z: (z.statistic, z.pvalue))(st.somersd(np.array(x), np.array(y), alternative=a))] for x, y in ((_SA, _SC), (_ST, [1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0]), ([1, 2, 3, 1, 2, 3, 1, 2, 3, 3], [1, 1, 2, 2, 3, 1, 2, 3, 3, 2]), ([[3, 1, 2], [0, 4, 1], [2, 2, 5]], None), ([[10, 3], [2, 8]], None), ([[4, 0, 1, 2], [1, 3, 2, 0]], None)) for a in ('two-sided', 'less', 'greater')]",
    "lmoment": "r=[[float(v) for v in st.lmoment(np.array(x), order=o, standardize=z)] for x, o, z in ((_SA, [1, 2, 3, 4], True), (_SL, [1, 2, 3, 4], False), (_SB, [1, 2, 3, 4, 5, 6], True), (_ST, [1, 3], True), (_SA[:3], [1, 2, 3, 4], True), (_SL, [2, 5], True))]",
    "spearmanrho": "r=[[float(v) for v in (lambda z: (z.statistic, z.pvalue))(st.spearmanrho(np.array(x), np.array(y), alternative=a))] for x, y in ((_SA, _SC), (_ST, [1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0]), (_SL, _SL[::-1]), (_SB, _SB[3:] + _SB[:3])) for a in ('two-sided', 'less', 'greater')]",
    "mv_dirichlet": "r=[]\nfor _a, _xs in (([1.5, 2.5, 3.0], [[0.2, 0.3, 0.5], [0.6, 0.1, 0.3], [0.05, 0.9, 0.05]]), ([0.8, 1.2], [[0.3, 0.7], [0.9, 0.1]]), ([4.0, 1.0, 2.0, 6.5], [[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])):\n    _d = st.dirichlet(_a)\n    r.append([float(_d.pdf(np.array(_x))) for _x in _xs]); r.append([float(_d.logpdf(np.array(_x))) for _x in _xs])\n    r.append(_d.mean().tolist()); r.append(_d.var().tolist()); r.append(_d.cov().ravel().tolist()); r.append([float(_d.entropy())])",
    "mv_multinomial": "r=[]\nfor _n, _p, _xs in ((10, [0.2, 0.3, 0.5], [[2, 3, 5], [0, 0, 10], [4, 4, 2]]), (7, [0.5, 0.5], [[3, 4], [7, 0]]), (12, [0.1, 0.2, 0.3, 0.4], [[1, 2, 4, 5], [3, 3, 3, 3]])):\n    _d = st.multinomial(_n, _p)\n    r.append([float(_d.pmf(np.array(_x))) for _x in _xs]); r.append([float(_d.logpmf(np.array(_x))) for _x in _xs])\n    r.append(_d.mean().tolist()); r.append(_d.cov().ravel().tolist()); r.append([float(_d.entropy())])",
    "mv_dirmult": "r=[]\nfor _a, _n, _xs in (([1.5, 2.5, 3.0], 10, [[2, 3, 5], [0, 0, 10], [4, 4, 2]]), ([0.8, 1.2], 7, [[3, 4], [7, 0]]), ([4.0, 1.0, 2.0, 6.5], 12, [[1, 2, 4, 5], [3, 3, 3, 3]])):\n    _d = st.dirichlet_multinomial(_a, _n)\n    r.append([float(_d.pmf(np.array(_x))) for _x in _xs]); r.append([float(_d.logpmf(np.array(_x))) for _x in _xs])\n    r.append(_d.mean().tolist()); r.append(_d.var().tolist()); r.append(_d.cov().ravel().tolist())",
    "mv_normal": "r=[]\nfor _m, _c, _xs in (([0.0, 1.0], [[2.0, 0.3], [0.3, 1.0]], [[0.0, 0.0], [1.0, 2.0], [-1.5, 0.5]]), ([1.0, -1.0, 0.5], [[2.0, 0.5, 0.1], [0.5, 1.5, 0.3], [0.1, 0.3, 1.0]], [[1.0, -1.0, 0.5], [0.0, 0.0, 0.0], [2.0, -2.0, 1.0]]), ([2.0], [[0.7]], [[1.0], [2.5]])):\n    _d = st.multivariate_normal(_m, _c)\n    r.append([float(_d.pdf(np.array(_x))) for _x in _xs]); r.append([float(_d.logpdf(np.array(_x))) for _x in _xs]); r.append([float(_d.entropy())])",
    "mv_matrix": "_S = np.array([[2.0, 0.3], [0.3, 1.0]]); _X = np.array([[1.5, 0.2], [0.2, 0.8]]); _X2 = np.array([[0.9, -0.1], [-0.1, 2.4]]); _C = np.array([[1.0, 0.2, 0], [0.2, 2.0, 0.4], [0, 0.4, 1.5]]); _M = np.array([[0.5, 1.0, -0.3], [0.2, 0.1, 0.9]]); _Y = np.array([[0.4, 1.2, -0.1], [0.0, 0.3, 1.1]]); _Y2 = np.array([[1.4, 0.2, 0.5], [-1.0, 0.8, 0.3]])\n_w = st.wishart(df=5, scale=_S); _iw = st.invwishart(df=8, scale=_S); _mn = st.matrix_normal(mean=_M, rowcov=_S, colcov=_C); _mt = st.matrix_t(mean=_M, row_spread=_S, col_spread=_C, df=7); _mh = st.multivariate_hypergeom(m=[5, 4, 6], n=7); _ni = st.normal_inverse_gamma(mu=0.5, lmbda=2.0, a=3.0, b=1.5)\nr = [[float(_w.pdf(_X)), float(_w.logpdf(_X2)), _w.mean().tolist(), _w.var().tolist(), _w.mode().tolist(), float(_w.entropy())], [float(_iw.pdf(_X)), float(_iw.logpdf(_X2)), _iw.mean().tolist(), _iw.var().tolist(), _iw.mode().tolist(), float(_iw.entropy())], [float(_mn.pdf(_Y)), float(_mn.logpdf(_Y2)), float(_mn.entropy())], [float(_mt.pdf(_Y)), float(_mt.logpdf(_Y2))], [float(_mh.pmf([2, 2, 3])), float(_mh.logpmf([1, 2, 4])), float(_mh.pmf([0, 0, 7])), _mh.mean().tolist(), _mh.var().tolist(), _mh.cov().tolist()], [float(_ni.pdf(x=0.2, s2=0.8)), float(_ni.logpdf(x=-1.0, s2=0.3)), [float(v) for v in _ni.mean()], [float(v) for v in _ni.var()]]]",
    "kde": "_x = np.array([[1.0, 2.1, 2.9, 4.2, 5.0, 6.3, 3.3], [0.5, 1.1, 0.2, 2.2, 1.9, 3.1, 1.0]]); _k = st.gaussian_kde(_x); _p = np.array([[2.0, 3.0, 5.5], [1.0, 2.0, 0.5]]); _k1 = st.gaussian_kde(_x[0], bw_method='silverman'); _k2 = st.gaussian_kde(_x, weights=np.linspace(1, 3, 7), bw_method=0.4); _k3 = st.gaussian_kde(_x[1])\nr = [[float(_k.factor), _k.covariance.tolist(), float(_k.neff), _k.pdf(_p).tolist(), _k.logpdf(_p).tolist()], [float(_k1.factor), _k1.covariance.tolist(), _k1.pdf([2.0, 3.0, -1.0]).tolist(), float(_k1.integrate_box_1d(1.0, 4.0)), float(_k1.integrate_kde(_k3))], [float(_k2.factor), float(_k2.neff), _k2.covariance.tolist(), _k2.pdf(_p).tolist()], [float(_k.integrate_gaussian(np.array([2.0, 1.0]), np.array([[1.0, 0.1], [0.1, 0.5]]))), float(_k2.integrate_kde(_k))]]",
    "mv_t": "r=[]\nfor _m, _c, _df, _xs in (([0.0, 1.0], [[2.0, 0.3], [0.3, 1.0]], 5.0, [[0.0, 0.0], [1.0, 2.0], [-1.5, 0.5]]), ([1.0, -1.0, 0.5], [[2.0, 0.5, 0.1], [0.5, 1.5, 0.3], [0.1, 0.3, 1.0]], 2.5, [[1.0, -1.0, 0.5], [0.0, 0.0, 0.0], [2.0, -2.0, 1.0]]), ([2.0], [[0.7]], 12.0, [[1.0], [2.5]])):\n    _d = st.multivariate_t(_m, _c, df=_df)\n    r.append([float(_d.pdf(np.array(_x))) for _x in _xs]); r.append([float(_d.logpdf(np.array(_x))) for _x in _xs])",
    "contingency_basic": "from scipy.stats import contingency as _ct\n_a2 = np.array([[3.0, 1.0, 2.0], [0.0, 4.0, 1.0], [2.0, 2.0, 5.0], [1.0, 3.0, 2.0]]); _a3 = np.arange(24.0).reshape(2, 3, 4) + 1.0\nr = [[m.ravel().tolist() for m in _ct.margins(_a2)], _ct.expected_freq(_a2).ravel().tolist(), [m.ravel().tolist() for m in _ct.margins(_a3)], _ct.expected_freq(_a3).ravel().tolist()]\nfor _t in (np.array([[10, 20, 30], [6, 9, 17]]), np.array([[12, 5], [3, 9]]), np.array([[3, 1, 2], [0, 4, 1], [2, 2, 5], [1, 3, 2]])):\n    for _m in ('cramer', 'tschuprow', 'pearson'):\n        for _c in (False, True):\n            r.append(float(_ct.association(_t, method=_m, correction=_c)))\n_x = [1, 2, 1, 3, 2, 2, 3, 1, 1, 3]; _y = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]; _z = [5, 5, 6, 6, 5, 6, 5, 6, 5, 5]\n_c2 = _ct.crosstab(_x, _y); _c3 = _ct.crosstab(_x, _y, _z)\nr.append([[l.tolist() for l in _c2.elements], _c2.count.ravel().tolist()]); r.append([[l.tolist() for l in _c3.elements], _c3.count.ravel().tolist()])",
    "relative_risk": "r=[]\nfor _a in ((7, 34, 15, 34), (10, 40, 3, 25), (0, 20, 5, 20), (4, 20, 0, 30), (0, 10, 0, 10), (30, 100, 20, 100)):\n    _rr = st.contingency.relative_risk(*_a)\n    r.append([float(_rr.relative_risk)] + [float(v) for v in _rr.confidence_interval(0.95)] + [float(v) for v in _rr.confidence_interval(0.8)])",
    "odds_ratio": "r=[]\nfor _t in ([[10, 20], [15, 12]], [[5, 15], [20, 3]], [[0, 7], [4, 9]], [[8, 0], [5, 6]], [[3, 4], [0, 0]], [[100, 30], [40, 50]]):\n    for _k in ('conditional', 'sample'):\n        _o = st.contingency.odds_ratio(np.array(_t), kind=_k)\n        _row = [float(_o.statistic)]\n        for _a in ('two-sided', 'less', 'greater'):\n            _row += [float(v) for v in _o.confidence_interval(0.9, alternative=_a)]\n        r.append(_row)",
    "chatterjee": "r=[[float(v) for v in st.chatterjeexi(np.array(x), np.array(y), y_continuous=c)] for x, y in ((_SA, _SC), (_SA, _SA[::-1]), (_SL, _SL[::-1]), (_ST, _ST[::-1]), (_SB, _SB[3:] + _SB[:3])) for c in (True, False)]",
    "kolmogorov": "import scipy.special as _sp; r=[[float(_sp.kolmogorov(y)) for y in (0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.3, 2.0, 3.0, 5.0)], [float(_sp.kolmogi(p)) for p in (0.99, 0.5, 0.1, 0.05, 0.001)]]",
}
for _n, _c in _TESTS.items():
    case(f"st.t_{_n}", _c)


import scipy.signal as ss
_MENV["ss"] = ss
_WIN = [("boxcar", "'boxcar'"), ("triang", "'triang'"), ("parzen", "'parzen'"), ("bohman", "'bohman'"), ("blackman", "'blackman'"),
        ("nuttall", "'nuttall'"), ("blackmanharris", "'blackmanharris'"), ("flattop", "'flattop'"), ("bartlett", "'bartlett'"),
        ("hann", "'hann'"), ("hamming", "'hamming'"), ("cosine", "'cosine'"), ("lanczos", "'lanczos'"), ("barthann", "'barthann'"),
        ("tukey", "('tukey', 0.35)"), ("kaiser", "('kaiser', 8.6)"), ("gaussian", "('gaussian', 2.5)"),
        ("general_gaussian", "('general_gaussian', 1.5, 3.0)"), ("exponential", "('exponential', None, 3.0)"),
        ("chebwin", "('chebwin', 60)"), ("chebwin100", "('chebwin', 100.5)"), ("taylor", "('taylor', 4, 30, True)"), ("taylor_raw", "('taylor', 6, 45, False)"),
        ("dpss", "('dpss', 0.9)")]
for _n, _w in _WIN:
    for _fb in (True, False):
        case(f"sg.win_{_n}_{'periodic' if _fb else 'sym'}", f"r=[ss.get_window({_w}, m, fftbins={_fb}).tolist() for m in (1, 2, 3, 5, 8, 9, 16)]")
case("sg.win_kbd", "r=[ss.windows.kaiser_bessel_derived(m, b).tolist() for m in (2, 4, 10, 16) for b in (4.0, 8.0)] + [ss.windows.kaiser_bessel_derived(0, 4.0).tolist()]")
case("sg.win_kbd_bad", "r=ss.windows.kaiser_bessel_derived(5, 4.0)")
for _norm in ("'approximate'", "'subsample'", "2"):
    for _sym in (True, False):
        case(f"sg.win_dpss_multi_{_norm.strip(chr(39))}_{'sym' if _sym else 'periodic'}", f"r=[ss.windows.dpss(m, nw, Kmax=3, sym={_sym}, norm={_norm}).tolist() for m, nw in ((8, 2.5), (9, 2.0), (16, 3.5), (33, 4.0))] + [ss.windows.dpss(12, 3.0, sym={_sym}, norm={_norm}).tolist()]")
_SX = [0.5, -0.3, 1.2, 0.8, -1.5, 0.2, 0.9, 1.7, -0.4, 0.1, -0.8, 1.1, 0.6, -1.9, 0.3, 0.7, 1.4, -0.2, -1.1, 0.0, 0.4, 1.0, -0.6, 0.9, 1.3, -1.2, 0.5, 0.2, -0.7, 1.6]
_LB = [0.2, 0.4, 0.3, 0.1]
_LA = [1.0, -0.5, 0.2]
case("sg.lfilter", f"r=ss.lfilter({_LB!r}, {_LA!r}, {_SX!r}).tolist()")
case("sg.lfilter_norm", f"r=ss.lfilter([2.0, 1.0], [2.0, -1.0], {_SX!r}).tolist()")
case("sg.lfilter_fir", f"r=ss.lfilter({_LB!r}, [1.0], {_SX!r}).tolist()")
case("sg.lfilter_zi_state", f"_y, _zf=ss.lfilter({_LB!r}, {_LA!r}, {_SX!r}, zi=[0.1, -0.2, 0.3]); r=[_y.tolist(), _zf.tolist()]")
case("sg.lfilter_zi", f"r=[ss.lfilter_zi({_LB!r}, {_LA!r}).tolist(), ss.lfilter_zi([1.0, 2.0], [1.0, -0.5]).tolist(), ss.lfilter_zi([0.5, 0.5], [1.0]).tolist()]")
case("sg.filtfilt", f"r=[ss.filtfilt({_LB!r}, {_LA!r}, {_SX!r}).tolist(), ss.filtfilt([0.5, 0.5], [1.0], {_SX!r}, padlen=5).tolist()]")
_SOS = [[0.2, 0.4, 0.2, 1.0, -0.4, 0.1], [1.0, 2.0, 1.0, 1.0, -0.2, 0.3]]
case("sg.sosfilt", f"r=ss.sosfilt({_SOS!r}, {_SX!r}).tolist()")
case("sg.sosfilt_zi", f"r=ss.sosfilt_zi({_SOS!r}).tolist()")
case("sg.sosfiltfilt", f"r=ss.sosfiltfilt({_SOS!r}, {_SX!r}).tolist()")
_CA = [1.0, 2.0, 3.0, -1.0, 0.5, 2.5, 1.5]
_CB = [0.5, -1.0, 2.0, 0.25]
for _m in ("full", "same", "valid"):
    case(f"sg.convolve_{_m}", f"r=[ss.convolve({_CA!r}, {_CB!r}, mode='{_m}').tolist(), ss.convolve({_CB!r}, {_CA!r}, mode='{_m}').tolist()]")
    case(f"sg.correlate_{_m}", f"r=[ss.correlate({_CA!r}, {_CB!r}, mode='{_m}').tolist(), ss.correlate({_CB!r}, {_CA!r}, mode='{_m}').tolist()]")
    case(f"sg.fftconvolve_{_m}", f"r=[ss.fftconvolve({_CA!r}, {_CB!r}, mode='{_m}').tolist(), ss.fftconvolve({_SX!r}, {_CB!r}, mode='{_m}').tolist()]")
case("sg.deconvolve", "_q,_r=ss.deconvolve([1.0, 5.0, 17.0, 31.0, 38.0, 26.0, 8.0], [1.0, 2.0, 3.0]); r=[_q.tolist(), _r.tolist()]")
case("sg.deconvolve_rem", "_q,_r=ss.deconvolve([2.0, 3.0, 5.0, 7.0, 11.0], [1.0, 0.5]); r=[_q.tolist(), _r.tolist()]")
_TFS = [([1.0], [1.0, 0.5, 1.0]), ([1.0, 2.0, 3.0], [1.0, 4.0, 5.0, 2.0]), ([0.5, 0.0, 1.0, 2.0], [1.0, 3.0, 3.0, 1.0]), ([2.0, 1.0], [1.0, 0.0, 2.0])]
case("sg.tf_xform", f"r=[[[v.tolist() for v in f(b, a, *args)] for f, args in ((ss.lp2lp, (1.7,)), (ss.lp2hp, (1.7,)), (ss.lp2hp, (1.0,)), (ss.lp2bp, (1.3, 0.6)), (ss.lp2bs, (1.3, 0.6)), (ss.bilinear, (2.0,)), (ss.bilinear, (10.0,)))] for b, a in {_TFS!r}] + [[v.tolist() for v in ss.normalize([0.0, 0.0, 2.0, 4.0], [2.0, 6.0, 8.0])], [v.tolist() for v in ss.normalize([1e-15, 3.0, 1.0], [0.0, 0.5, 1.0])]]")
case("sg.notch_peak", "r=[[v.tolist() for v in f(w0, q, fs)] for f in (ss.iirnotch, ss.iirpeak) for w0, q, fs in ((0.3, 30.0, 2.0), (60.0, 10.0, 500.0), (1000.0, 2.5, 8000.0))]")
_ZP = "[0.5j, -0.5j, -1.0], [0.6+0.3j, 0.6-0.3j, -0.2], 0.7"
case("sg.zpk_resp", f"_cx=lambda h: [np.real(h).tolist(), np.imag(h).tolist()]; _w,_h=ss.freqz_zpk({_ZP}, worN=9); _w2,_h2=ss.freqz_zpk({_ZP}, worN=6, whole=True); _w3,_h3=ss.freqs_zpk([-0.5, 2.0], [-1.0+1j, -1.0-1j, -3.0], 2.0, worN=np.array([0.1, 1.0, 3.0, 10.0])); _w4,_h4=ss.sosfreqz({_SOS!r}, worN=9); _w5,_h5=ss.sosfreqz({_SOS!r}, worN=6, whole=True); r=[_w.tolist(), _cx(_h), _w2.tolist(), _cx(_h2), _cx(_h3), _w4.tolist(), _cx(_h4), _cx(_h5)]")
_IMG = [[(((i * 3 + j * 5) % 7) - 3.0) for j in range(6)] for i in range(5)]
_KER = [[1.0, 2.0, -1.0], [0.5, 0.0, 1.5]]
_KE = [[1.0, -2.0], [0.5, 3.0]]
case("sg.conv2d", f"_a=np.array({_IMG!r}); r=[ss.convolve2d(_a, np.array(k), mode=m, boundary=b, fillvalue=f).tolist() for k in ({_KER!r}, {_KE!r}, [[2.0]]) for m in ('full', 'same') for b, f in (('fill', 0.0), ('fill', 1.5), ('wrap', 0.0), ('symm', 0.0))] + [ss.convolve2d(_a, np.array(k), mode='valid').tolist() for k in ({_KER!r}, {_KE!r})] + [ss.convolve2d(np.array({_KER!r}), np.array({_IMG!r}), mode='valid').tolist()]")
case("sg.corr2d", f"_a=np.array({_IMG!r}); r=[ss.correlate2d(_a, np.array(k), mode=m, boundary=b, fillvalue=f).tolist() for k in ({_KER!r}, {_KE!r}, [[2.0]]) for m in ('full', 'same') for b, f in (('fill', 0.0), ('fill', 1.5), ('wrap', 0.0), ('symm', 0.0))] + [ss.correlate2d(_a, np.array(k), mode='valid').tolist() for k in ({_KER!r}, {_KE!r})]")
case("sg.filt2d", f"_a=np.array({_IMG!r}); r=[ss.medfilt2d(_a, 3).tolist(), ss.medfilt2d(_a, (3, 5)).tolist(), ss.medfilt2d(_a, 1).tolist(), [ss.order_filter(_a, np.ones((3, 3)), k).tolist() for k in (0, 4, 8)], ss.order_filter(_a, np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]]), 2).tolist()]")
_WX = [1.2, 0.4, 2.2, 1.7, 3.1, 2.4, 0.9, 1.5, 2.8, 3.6, 1.1, 2.0, 0.3, 1.8, 2.6]
case("sg.wiener", f"_x=np.array({_WX!r}); r=[ss.wiener(_x, 5).tolist(), ss.wiener(_x, 3, 0.4).tolist(), ss.wiener(_x, 7).tolist()]")
_PK = [1.0, 3.0, 2.0, 2.0, 5.0, 4.0, 0.5, 0.5, 6.0, 1.0, 7.0, 7.0, 3.0, 8.0, 2.0, 2.5, 1.0]
case("sg.argrel", f"_x=np.array({_PK!r}); r=[[ss.argrelmax(_x, order=o, mode=m)[0].tolist(), ss.argrelmin(_x, order=o, mode=m)[0].tolist(), ss.argrelextrema(_x, np.greater_equal, order=o, mode=m)[0].tolist()] for o in (1, 2, 3) for m in ('clip', 'wrap')]")
case("sg.corrlags", "r=[ss.correlation_lags(a, b, mode=m).tolist() for a, b in ((7, 4), (4, 7), (6, 6), (5, 3), (8, 2)) for m in ('full', 'same', 'valid')]")
case("sg.misc2", "_v=ss.vectorstrength(np.array([0.1, 0.35, 0.62, 0.9, 1.15, 1.4]), 0.27); _v2=ss.vectorstrength(np.array([0.0, 0.5, 1.0]), 1.0); _t=np.linspace(-0.002, 0.002, 9); _g=ss.gausspulse(_t, fc=1000, bw=0.5, retquad=True, retenv=True); _g2=ss.gausspulse(_t, fc=800, bw=0.3, bwr=-3, retquad=True, retenv=True); _c=ss.czt_points(6); _c2=ss.czt_points(5, 0.9*np.exp(-0.3j), 1.2*np.exp(0.1j)); r=[[float(_v[0]), float(_v[1]), float(_v2[0]), float(_v2[1])], ss.gauss_spline(np.array([-2.0, -0.5, 0.0, 0.3, 1.7]), 3).tolist(), ss.gauss_spline(np.array([-2.0, -0.5, 0.0, 0.3, 1.7]), 0).tolist(), [g.tolist() for g in _g], [g.tolist() for g in _g2], [_c.real.tolist(), _c.imag.tolist(), _c2.real.tolist(), _c2.imag.tolist()]]")
case("sg.cola", "_h=ss.get_window('hann', 8, fftbins=True); r=[[bool(ss.check_COLA(w, n, o)) for w, n, o in ((ss.get_window('hann', 8), 8, 4), (ss.get_window('hann', 8), 8, 2), (ss.get_window('hann', 8), 8, 6), (ss.get_window('boxcar', 6), 6, 3), (ss.get_window('boxcar', 6), 6, 2), (ss.get_window('hamming', 10), 10, 5), (ss.get_window('hamming', 10), 10, 7))], [bool(ss.check_NOLA(w, n, o)) for w, n, o in ((ss.get_window('hann', 8), 8, 4), (ss.get_window('hann', 8), 8, 2), (ss.get_window('hann', 8), 8, 7), (ss.get_window('boxcar', 6), 6, 3), (np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 6, 3), (ss.get_window('hamming', 10), 10, 7))]]")
_C = "lambda v: [np.real(v).tolist(), np.imag(v).tolist()]"
_RESB = [([1.0, 2.0], [1.0, 3.0, 2.0]), ([1.0, 0.0, 1.0], [1.0, 3.0, 3.0, 1.0]), ([1.0], [1.0, 0.0, 1.0]), ([2.0, 3.0, 1.0], [1.0, 2.0, 1.0]), ([1.0, 2.0, 3.0], [1.0, -1.0, -2.0, 0.0]), ([3.0, 1.0], [2.0, 0.0, 5.0, 1.0]), ([1.0, 1.0, 1.0, 1.0], [1.0, 2.0])]
case("sg.unique_roots", f"_c={_C}; _p=np.array([1.0, 2.0, 2.0004, 3+1j, 3+1.0005j, -1, -1, 0.5-2j]); r=[[_c(u), m.tolist()] for rt in ('min', 'max', 'avg') for tol in (1e-3, 1e-5, 0.2) for u, m in [ss.unique_roots(_p, tol=tol, rtype=rt)]]")
case("sg.residue", f"_c={_C}; r=[[_c(x) for x in ss.residue(b, a, tol=t, rtype=rt)[:2]] + [ss.residue(b, a, tol=t, rtype=rt)[2].tolist()] for b, a in {_RESB!r} for t, rt in ((1e-3, 'avg'), (1e-3, 'min'), (1e-2, 'max'))]")
case("sg.residuez", f"_c={_C}; r=[[_c(x) for x in ss.residuez(b, a, tol=t, rtype=rt)[:2]] + [ss.residuez(b, a, tol=t, rtype=rt)[2].tolist()] for b, a in (([1.0, 2.0], [1.0, -0.5, 0.06]), ([1.0, 0.0, 1.0], [1.0, -1.5, 0.75, -0.125]), ([1.0], [1.0, 0.0, 0.25]), ([2.0, 3.0, 1.0, 4.0], [1.0, -0.3, 0.02]), ([1.0, 2.0, 3.0], [2.0, -1.0, -2.0, 0.0])) for t, rt in ((1e-3, 'avg'), (1e-2, 'min'))]")
_INV = [([1.0, 2.0], [1.0, 3.0, 2.0]), ([1.0, 0.0, 1.0], [1.0, 3.0, 3.0, 1.0]), ([1.0], [1.0, 0.0, 1.0]), ([2.0, 3.0, 1.0], [1.0, 2.0, 1.0])]
case("sg.invres", f"_c={_C}; r=[[_c(x) for x in ss.invres(*ss.residue(b, a))] for b, a in {_INV!r}] + [[_c(x) for x in ss.invresz(*ss.residuez(b, a))] for b, a in {_INV!r}] + [[_c(x) for x in ss.invres([1.0, -0.5j, 0.5j], [-1.0, 1j, -1j], [0.5])], [_c(x) for x in ss.invresz([0.3, 0.7], [0.5, -0.25], [])], [_c(x) for x in ss.invres([2.0, 1.0, 3.0], [-1.0, -1.0, -2.0], [])]]")
case("sg.iirdesign", "r=[[x.tolist() for x in ss.iirdesign(wp, ws, gp, gs, ftype=f, fs=fs)] for f in ('butter', 'cheby1', 'cheby2', 'ellip') for wp, ws, gp, gs, fs in ((0.2, 0.3, 3.0, 40.0, None), (0.3, 0.2, 1.0, 30.0, None), ([0.3, 0.6], [0.2, 0.7], 2.0, 35.0, None), ([0.2, 0.7], [0.3, 0.6], 1.5, 30.0, None), (1000.0, 1500.0, 3.0, 40.0, 8000.0))] + [[x.tolist() for x in ss.iirdesign(wp, ws, 3.0, 40.0, analog=True, ftype=f)] for f in ('butter', 'cheby1', 'ellip') for wp, ws in ((20.0, 50.0), (80.0, 30.0))]")
case("sg.zpk_ss", "_c=lambda v: [np.real(v).tolist(), np.imag(v).tolist()]; _z=(np.array([-0.5, 0.3+0.4j, 0.3-0.4j]), np.array([-1.0, -2.0+1j, -2.0-1j, -3.0]), 2.5); _a=ss.zpk2ss(*_z); _b=ss.ss2zpk(*ss.tf2ss([1.0, 2.0, 3.0], [1.0, 4.0, 5.0, 2.0])); r=[[x.tolist() for x in _a], [_c(_b[0]), _c(_b[1]), float(_b[2])]]")
case("sg.abcd", "_n=ss.abcd_normalize; r=[[x.tolist() for x in _n(A=[[1.0, 2.0], [3.0, 4.0]], B=[[1.0], [0.0]], C=[[1.0, 0.0]])], [x.tolist() for x in _n(A=[[1.0, 2.0], [3.0, 4.0]], B=[[1.0], [0.0]], D=[[2.0]])], [x.tolist() for x in _n(B=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], C=[[1.0, 0.0, 1.0]])], [x.tolist() for x in _n(D=[[1.0, 2.0], [0.0, 1.0]], A=[[0.5]], C=[[1.0], [2.0]], B=[[1.0, 0.0]])]]")
case("sg.abcd_bad_q", "r=ss.abcd_normalize(A=[[1.0, 2.0], [3.0, 4.0]], B=[[1.0], [0.0]])")
case("sg.abcd_bad_p", "r=ss.abcd_normalize(A=[[1.0, 2.0], [3.0, 4.0]], C=[[1.0, 0.0]])")
case("sg.abcd_bad_shape", "r=ss.abcd_normalize(A=[[1.0, 2.0], [3.0, 4.0]], B=[[1.0], [0.0], [1.0]], C=[[1.0, 0.0]])")
case("sg.cont2discrete", "_c=lambda v: [np.real(v).tolist(), np.imag(v).tolist()]; _m=[('zoh', None), ('foh', None), ('impulse', None), ('gbt', 0.3), ('bilinear', None), ('euler', None), ('backward_diff', None)]; _t=([1.0, 2.0], [1.0, 3.0, 2.0]); _t2=([2.0], [1.0, 0.5, 4.0]); r=[[ [x.tolist() for x in ss.cont2discrete(t, dt, method=m, alpha=a)[:2]] for m, a in _m] for t in (_t, _t2) for dt in (0.1, 0.5)] + [[[x.tolist() for x in ss.cont2discrete(ss.tf2ss(*_t), 0.2, method=m, alpha=a)[:4]] for m, a in _m]] + [[ [_c(x) for x in ss.cont2discrete((np.array([-0.5]), np.array([-1.0, -3.0]), 2.0), 0.1, method=m, alpha=a)[:2]] + [float(ss.cont2discrete((np.array([-0.5]), np.array([-1.0, -3.0]), 2.0), 0.1, method=m, alpha=a)[2])] for m, a in _m if m != 'impulse']]")
case("sg.freqresp_bode", "_w=np.array([0.1, 0.5, 1.0, 2.0, 5.0, 20.0]); _c=lambda v: [np.real(v).tolist(), np.imag(v).tolist()]; _ts=[([1.0, 2.0], [1.0, 3.0, 2.0]), ([1.0], [1.0, 0.2, 1.0]), ([1.0, 0.0, 1.0], [1.0, 1.0, 2.0, 1.0])]; _wd=np.array([0.1, 0.5, 1.0, 2.0, 3.0]); r=[[_c(ss.freqresp(t, _w)[1]), [x.tolist() for x in ss.bode(t, _w)[1:]]] for t in _ts] + [[_c(ss.dfreqresp((t[0], t[1], 0.1), _wd)[1]), [x.tolist() for x in ss.dbode((t[0], t[1], 0.1), _wd)]] for t in ([([0.2, 0.4, 0.3], [1.0, -0.5, 0.2]), ([1.0], [1.0, -0.9]), ([1.0, 1.0], [1.0, 0.5, 0.5])])]")
_SYS = [([1.0, 2.0], [1.0, 3.0, 2.0]), ([2.0], [1.0, 0.4, 4.0]), ([1.0, 0.0, 1.0], [1.0, 1.0, 2.0, 1.0])]
case("sg.lsim", f"_T=np.linspace(0, 5, 26); _U=np.sin(_T); _T2=np.linspace(0.5, 5, 19); r=[[ [np.asarray(v).tolist() for v in ss.lsim(sy, u, t, X0=x0, interp=ip)] for u, t, x0, ip in ((_U, _T, None, True), (_U, _T, None, False), (_U, _T, [1.0] + [0.0] * (len(sy[1]) - 2), True), (np.sin(_T2), _T2, None, True), (0.0, _T, [1.0] + [-0.5] * (len(sy[1]) - 2), True), (np.zeros(26), _T, [0.5] * (len(sy[1]) - 1), True))] for sy in {_SYS!r}]")
case("sg.step_impulse", f"_T=np.linspace(0, 6, 31); r=[[[np.asarray(v).tolist() for v in f(sy, **kw)] for f, kw in ((ss.step, dict(T=_T)), (ss.step, dict(N=40)), (ss.step, dict(T=_T, X0=[0.3] * (len(sy[1]) - 1))), (ss.impulse, dict(T=_T)), (ss.impulse, dict(N=40)))] for sy in {_SYS!r}]")
case("sg.dlsim", "_u=np.sin(np.arange(20.0)); _t=np.arange(0, 2.0, 0.1); _sys=[([0.2, 0.4, 0.3], [1.0, -0.5, 0.2], 0.1), ([1.0], [1.0, -0.9], 0.1), ([1.0, 1.0], [1.0, 0.5, 0.5], 0.1)]; r=[[np.asarray(ss.dlsim(sy, _u)[1]).tolist(), np.asarray(ss.dlsim(sy, np.sin(2 * _t[:20]), t=_t[:20], x0=[0.5] * (len(sy[1]) - 1))[1]).tolist(), np.asarray(ss.dlsim(sy, _u[:15], t=np.arange(15) * 0.15)[1]).tolist(), [np.asarray(v).tolist() for v in ss.dlsim((*ss.tf2ss(sy[0], sy[1]), sy[2]), _u[:8], x0=[0.1] * (len(sy[1]) - 1))]] for sy in _sys]")
case("sg.dstep_dimpulse", "_sys=[([0.2, 0.4, 0.3], [1.0, -0.5, 0.2], 0.1), ([1.0], [1.0, -0.9], 0.05), ([1.0, 1.0], [1.0, 0.5, 0.5], 0.2)]; r=[[[np.asarray(ss.dstep(sy, n=12)[0]).tolist(), np.asarray(ss.dstep(sy, n=12)[1][0]).tolist()], [np.asarray(ss.dimpulse(sy, n=12)[0]).tolist(), np.asarray(ss.dimpulse(sy, n=12)[1][0]).tolist()], np.asarray(ss.dstep(sy, t=np.arange(10) * 0.5 * sy[2], x0=[0.2] * (len(sy[1]) - 1))[1][0]).tolist(), np.asarray(ss.dimpulse(sy, x0=[0.2] * (len(sy[1]) - 1), n=9)[1][0]).tolist()] for sy in _sys]")
case("sg.freqz", f"_w,_h=ss.freqz({_LB!r}, {_LA!r}, worN=9); _w2,_h2=ss.freqz({_LB!r}, [1.0], worN=6, whole=True); r=[_w.tolist(), _h.real.tolist(), _h.imag.tolist(), _w2.tolist(), _h2.real.tolist(), _h2.imag.tolist()]")


_BT = {"low": (0.3, 2.0), "high": (0.35, 2.5), "bandpass": ((0.2, 0.5), (1.5, 4.0)), "bandstop": ((0.25, 0.6), (1.2, 3.5))}
_FT = [("butter", "ss.butter({n}, {w}, btype='{b}', analog={a}, output='%s')"), ("cheby1", "ss.cheby1({n}, 1.5, {w}, btype='{b}', analog={a}, output='%s')"), ("cheby2", "ss.cheby2({n}, 40, {w}, btype='{b}', analog={a}, output='%s')"),
       ("ellip", "ss.ellip({n}, 1.5, 40, {w}, btype='{b}', analog={a}, output='%s')"), ("bessel", "ss.bessel({n}, {w}, btype='{b}', analog={a}, output='%s')"),
       ("bessel_delay", "ss.bessel({n}, {w}, btype='{b}', analog={a}, output='%s', norm='delay')"), ("bessel_mag", "ss.bessel({n}, {w}, btype='{b}', analog={a}, output='%s', norm='mag')")]
for _ft, _tmpl in _FT:
    for _b, (_wd, _wa) in _BT.items():
        for _a in (False, True):
            for _n in (1, 2, 3, 4, 5, 6, 7):
                _w = _wa if _a else _wd
                _call = _tmpl.format(n=_n, w=_w, b=_b, a=_a)
                case(f"sg.iir_{_ft}_{_b}_{'analog' if _a else 'digital'}_{_n}", f"_b,_a=" + (_call % 'ba') + f"; r=[_b.tolist(), _a.tolist()]")
                if not (_ft == 'cheby2' and _b == 'bandpass' and _a and _n == 7):  # SciPy raises IndexError here
                    case(f"sg.iirsos_{_ft}_{_b}_{'analog' if _a else 'digital'}_{_n}", f"_s=" + (_call % 'sos') + "; r=_s.tolist()")
case("sg.tf2zpk", "_z,_p,_k=ss.tf2zpk([3.0, 0.0, 0.0], [1.0, 5.0, 13.0]); r=[[[v.real, v.imag] for v in sorted(_z.tolist(), key=lambda v: (round(v.real, 9), round(v.imag, 9)))], [[v.real, v.imag] for v in sorted(_p.tolist(), key=lambda v: (round(v.real, 9), round(v.imag, 9)))], float(_k)]")
case("sg.zpk2tf", "_b,_a=ss.zpk2tf([2.0, 6.0], [1.0, 8.0], 5.0); r=[_b.tolist(), _a.tolist()]")
case("sg.tf2sos", "r=ss.tf2sos([1.0, -3.5, -2.0], [1.0, 3.0, -15.0, -19.0, 30.0], analog=True).tolist()")
case("sg.tf2sos_digital", "r=ss.tf2sos([0.1, 0.3, 0.3, 0.1], [1.0, -0.9, 0.5, -0.1]).tolist()")
case("sg.zpk2sos_pairings", "r=[ss.zpk2sos([0.5+0.5j, 0.5-0.5j, -0.7, 0.9], [0.3+0.6j, 0.3-0.6j, -0.2+0.1j, -0.2-0.1j, 0.4], 0.5, pairing=p).tolist() for p in ('nearest', 'keep_odd')]")
case("sg.sos2zpk", f"_z,_p,_k=ss.sos2zpk({_SOS!r}); r=[[[v.real, v.imag] for v in sorted(_z.tolist(), key=lambda v: (round(v.real, 9), round(v.imag, 9)))], [[v.real, v.imag] for v in sorted(_p.tolist(), key=lambda v: (round(v.real, 9), round(v.imag, 9)))], float(_k)]")


_PX = [0.0, 1.0, 0.0, 2.0, 2.0, 2.0, 1.0, 3.0, 0.0, 1.0, 1.0, 0.0, 4.0, 3.0, 2.0, 3.0, 2.0, 1.0, 0.0, 5.0, 0.0]
_PY = [0.3, 1.7, 0.9, 2.6, 1.1, 1.2, 0.2, 3.3, 2.2, 2.4, 0.8, 1.9, 1.6, 4.1, 0.4, 0.9, 2.8, 0.1, 1.5, 3.0, 2.0, 0.6]
_PKEYS = ['peak_heights', 'left_thresholds', 'right_thresholds', 'prominences', 'left_bases', 'right_bases', 'widths', 'width_heights', 'left_ips', 'right_ips', 'plateau_sizes', 'left_edges', 'right_edges']
def _fp(x, fn, **kw):
    pk, pr = fn(x, **kw)
    return [pk.tolist()] + [pr[k].tolist() if k in pr else [] for k in _PKEYS]
_MENV["_fp"] = _fp
_FPC = {"default": "", "height": "height=1.5", "height_pair": "height=(1.0, 3.0)", "threshold": "threshold=0.5", "threshold_pair": "threshold=(0.5, 1.5)",
        "distance": "distance=3", "prominence": "prominence=1.0", "prominence_pair": "prominence=(1.0, 3.0)", "width": "width=1.0",
        "width_pair": "width=(1.0, 3.0), rel_height=0.7", "plateau": "plateau_size=2", "plateau_pair": "plateau_size=(1, 2)", "wlen": "prominence=0.5, wlen=5",
        "combo": "height=1.0, distance=2, prominence=0.5, width=0.5", "combo2": "height=0.5, threshold=0.1, plateau_size=1, width=0.1"}
for _n, _kw in _FPC.items():
    case(f"sg.peaks_{_n}_int", f"r=_fp(np.array(_PX), ss.find_peaks, {_kw})")
    case(f"sg.peaks_{_n}_float", f"r=_fp(np.array(_PY), ss.find_peaks, {_kw})")
case("sg.peak_prom_widths", "_p=np.array([3, 7, 12, 19]); _pr=ss.peak_prominences(_PX, _p); _w=ss.peak_widths(_PX, _p, rel_height=0.5); _w2=ss.peak_widths(_PX, _p, rel_height=1.0); r=[[v.tolist() for v in _pr], [v.tolist() for v in _w], [v.tolist() for v in _w2], [v.tolist() for v in ss.peak_prominences(_PX, _p, wlen=6)]]")
case("sg.savgol_coeffs", "r=[ss.savgol_coeffs(w, o, deriv=d).tolist() for w, o, d in ((5, 2, 0), (5, 2, 1), (7, 3, 2), (9, 4, 0), (11, 2, 1), (4, 1, 0))] + [ss.savgol_coeffs(7, 2, deriv=1, delta=0.5, use='dot').tolist(), ss.savgol_coeffs(7, 2, pos=2).tolist()]")
for _m in ("interp", "mirror", "nearest", "constant", "wrap"):
    case(f"sg.savgol_{_m}", f"r=[ss.savgol_filter(_PY, w, o, deriv=d, delta=0.5, mode='{_m}', cval=1.0).tolist() for w, o, d in ((5, 2, 0), (7, 3, 1), (9, 2, 2), (5, 4, 0))]")
_FW = [("lp", "ss.firwin(21, 0.3)"), ("lp_even", "ss.firwin(20, 0.3)"), ("hp", "ss.firwin(21, 0.4, pass_zero=False)"), ("bp", "ss.firwin(31, [0.2, 0.5], pass_zero=False)"),
       ("bs", "ss.firwin(31, [0.2, 0.5])"), ("kaiser", "ss.firwin(25, 0.35, window=('kaiser', 6.0))"), ("noscale", "ss.firwin(21, 0.3, scale=False)"),
       ("fs", "ss.firwin(21, 1500, fs=8000)"), ("hann", "ss.firwin(15, 0.5, window='hann')"), ("multi", "ss.firwin(41, [0.1, 0.3, 0.6, 0.8], pass_zero=True)")]
for _n, _c in _FW:
    case(f"sg.firwin_{_n}", f"r={_c}.tolist()")
case("sg.firwin_bad", "r=ss.firwin(20, 0.4, pass_zero=False)")
case("sg.detrend", "r=[ss.detrend(_PY).tolist(), ss.detrend(_PY, type='constant').tolist(), ss.detrend(_PX[:5]).tolist()]")
case("sg.hilbert", "_h=ss.hilbert(_PY); _h2=ss.hilbert(_PX); r=[_h.real.tolist(), _h.imag.tolist(), _h2.real.tolist(), _h2.imag.tolist()]")
case("sg.medfilt", "r=[ss.medfilt(_PY, k).tolist() for k in (1, 3, 5, 7)]")
case("sg.resample", "r=[ss.resample(x, n).tolist() for x, n in ((_PY, 11), (_PY, 22), (_PY, 40), (_PX, 10), (_PX, 21), (_PX, 50), (_PY[:7], 8), (_PY[:7], 3))]")
_SPX = [np.sin(0.3*i) + 0.5*np.cos(1.1*i) + 0.1*((i*7919) % 13 - 6) for i in range(200)]
_MENV["_SPX"] = np.array([float(v) for v in _SPX])
_MENV["_PX"] = np.array(_PX)
_MENV["_PY"] = np.array(_PY)
for _w in ("hann", "boxcar", "hamming", "blackman"):
    for _sc in ("density", "spectrum"):
        case(f"sg.welch_{_w}_{_sc}", f"_f,_p=ss.welch(_SPX, fs=2.5, window='{_w}', nperseg=64, scaling='{_sc}'); r=[_f.tolist(), _p.tolist()]")
        case(f"sg.periodogram_{_w}_{_sc}", f"_f,_p=ss.periodogram(_SPX, fs=2.5, window='{_w}', scaling='{_sc}'); r=[_f.tolist(), _p.tolist()]")
_SPY2 = [v * 0.7 + (0.3 if i % 5 == 0 else -0.1) + (0.5 if i % 11 == 3 else 0.0) for i, v in enumerate(list(_SPX)[::-1])]
_MENV["_SPY2"] = _SPY2
case("sg.csd", f"_f,_p=ss.csd(_SPX, _SPY2, fs=2.5, nperseg=64); _f2,_p2=ss.csd(_SPX, _SPY2, nperseg=50, noverlap=10, nfft=128, detrend='linear', scaling='spectrum'); r=[_f.tolist(), _p.real.tolist(), _p.imag.tolist(), _f2.tolist(), _p2.real.tolist(), _p2.imag.tolist()]")
case("sg.coherence", "_f,_c=ss.coherence(np.array(_SPX), np.array(_SPY2), fs=2.5, nperseg=64); _f2,_c2=ss.coherence(np.array(_SPX), np.array(_SPY2), nperseg=33, noverlap=20); r=[_f.tolist(), _c.tolist(), _f2.tolist(), _c2.tolist()]")
case("sg.spectrogram", "_f,_t,_S=ss.spectrogram(_SPX, fs=2.5, window='hann', nperseg=40, noverlap=20); _f2,_t2,_S2=ss.spectrogram(_SPX, window=('tukey', 0.25), nperseg=32, nfft=64, scaling='spectrum'); r=[_f.tolist(), _t.tolist(), _S.tolist(), _f2.tolist(), _t2.tolist(), _S2.tolist()]")
case("sg.lombscargle", "_t=np.array([0.1, 0.5, 1.1, 1.9, 2.3, 3.7, 4.0, 5.2, 6.1, 7.7]); _y=np.sin(2.0*_t)+0.3*np.cos(5.0*_t); r=ss.lombscargle(_t, _y, np.array([0.5, 1.0, 2.0, 3.3, 5.0, 8.0]), precenter=False, normalize=False).tolist()")
case("sg.kaiser", "r=[ss.kaiserord(60, 0.1)[0], ss.kaiserord(60, 0.1)[1], ss.kaiserord(30, 0.05)[0], ss.kaiserord(30, 0.05)[1], ss.kaiserord(15, 0.2)[0], ss.kaiserord(15, 0.2)[1], ss.kaiser_atten(21, 0.1), ss.kaiser_atten(65, 0.02), [ss.kaiser_beta(a) for a in (10.0, 21.0, 30.0, 50.0, 60.0, 90.0)]]")
case("sg.freqs", "_w,_h=ss.freqs([1.0, 2.0], [1.0, 3.0, 5.0], [0.5, 1.0, 2.0, 10.0]); _w2,_h2=ss.freqs([2.0, 0.0, 1.0], [1.0, 0.5, 4.0, 1.0], [0.1, 3.0]); r=[_h.real.tolist(), _h.imag.tolist(), _h2.real.tolist(), _h2.imag.tolist()]")
case("sg.firwin2", "r=[ss.firwin2(11, [0, 0.3, 0.5, 1], [1, 1, 0, 0]).tolist(), ss.firwin2(12, [0, 0.4, 0.6, 1], [0, 1, 1, 0], window='blackman').tolist(), ss.firwin2(21, [0, 0.25, 0.25, 0.75, 0.75, 1], [0, 0, 1, 1, 0, 0], nfreqs=129, window=('kaiser', 5.0)).tolist(), ss.firwin2(9, [0, 1], [1, 1]).tolist()]")
case("sg.tf2ss", "r=[[x.tolist() for x in ss.tf2ss(n, d)] for n, d in (([1.0, 2.0], [1.0, 3.0, 5.0]), ([2.0, 1.0, 4.0], [1.0, 3.0, 5.0]), ([3.0], [2.0, 1.0]), ([1.0, 0.5, 2.0], [2.0, 1.0, 3.0, 4.0]))]")
case("sg.ss2tf", "r=[[x.tolist() for x in ss.ss2tf(*ss.tf2ss(n, d))] for n, d in (([1.0, 2.0], [1.0, 3.0, 5.0]), ([2.0, 1.0, 4.0], [1.0, 3.0, 5.0]), ([1.0, 0.5, 2.0], [2.0, 1.0, 3.0, 4.0]))] + [[x.tolist() for x in ss.ss2tf([[0.0, 1.0], [-2.0, -3.0]], [[0.0], [1.0]], [[1.0, 0.0]], [[0.5]])]]")
import scipy.differentiate as sdf_
_MENV["sdf_"] = sdf_
_DER = [("sin", "np.sin", 1.0, ""), ("exp", "np.exp", 0.5, ""), ("cube0", "lambda x: x**3", 0.0, ""), ("log_r", "np.log", 1.0, ", step_direction=1, initial_step=0.1"), ("sqrt_l", "np.sqrt", 0.5, ", step_direction=-1, initial_step=0.25"), ("ord4", "np.sin", 0.3, ", order=4"), ("ord10", "np.exp", -1.0, ", order=10"), ("maxit", "np.sin", 2.0, ", maxiter=2"), ("tight", "np.cos", 0.7, ", tolerances=dict(atol=0, rtol=1e-12)"), ("ratio", "lambda x: np.cos(x)/(1+x**2)", 2.0, ""), ("fac3", "np.tanh", 0.4, ", step_factor=3.0, initial_step=0.3"), ("poly", "lambda x: x**4 - 3*x**2 + x", 1.5, ", order=6")]
for _n, _f, _x, _kw in _DER:
    case(f"di.derivative_{_n}", f"_r=sdf_.derivative({_f}, {_x!r}{_kw}); r=[float(_r.df), int(_r.status), int(_r.nit), int(_r.nfev)]")
case("di.hessian", "_h1 = sdf_.hessian(lambda x: x[0]**2 * x[1] + np.sin(x[0] * x[1]) + np.exp(x[1]), np.array([0.5, 1.2])).ddf; _h2 = sdf_.hessian(lambda x: np.sum(x**3, axis=0) + x[0] * x[1] * x[2], np.array([0.7, -0.4, 1.3])).ddf; _h3 = sdf_.hessian(lambda x: np.cos(x[0]) * np.exp(-x[0]**2), np.array([0.3])).ddf; r = [_h1.tolist(), _h2.tolist(), _h3.tolist()]")
case("di.jacobian", "_r=sdf_.jacobian(lambda x: np.stack([x[0]*x[1], np.sin(x[0])+x[1]**2, np.exp(x[0]*x[1])]), np.array([0.5, 1.2])); r=_r.df.tolist()")
_ORD = [([0.2], [0.3], 3, 40, False, None), ([0.3], [0.2], 1, 30, False, None), ([0.2, 0.5], [0.1, 0.6], 2, 35, False, None), ([0.1, 0.6], [0.2, 0.5], 1.5, 40, False, None),
        ([100.0], [200.0], 3, 30, True, None), ([40.0, 60.0], [20.0, 80.0], 2, 40, True, None), ([100.0], [150.0], 2, 50, False, 1000.0), ([20.0, 30.0], [10.0, 40.0], 1, 20, False, 200.0)]
for _f in ["buttord", "cheb1ord", "cheb2ord", "ellipord"]:
    case(f"sg.{_f}", "r=[[int(o), np.atleast_1d(w).tolist()] for o, w in (ss.%s(wp if len(wp) > 1 else wp[0], ws if len(ws) > 1 else ws[0], gp, gs, analog=an, fs=fs) for wp, ws, gp, gs, an, fs in %r)]" % (_f, _ORD))
case("sg.upfirdn", "r=[ss.upfirdn([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0, 5.0], up, down).tolist() for up, down in ((1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (4, 5))]")
case("sg.resample_poly", f"_x=np.sin(0.3*np.arange(40))+0.2*np.cos(1.7*np.arange(40)); r=[ss.resample_poly(_x, up, down).tolist() for up, down in ((2, 1), (1, 2), (3, 2), (2, 3), (5, 4), (4, 6))]")
case("sg.lfiltic", "r=[ss.lfiltic([1.0, 0.5, 0.25], [1.0, -0.3, 0.2], [0.4, 0.1], [0.5, 0.3]).tolist(), ss.lfiltic([1.0, 0.5], [2.0, -0.6, 0.4, 0.1], [0.4, 0.1, -0.2]).tolist(), ss.lfiltic([0.3, 0.2, 0.1, 0.05], [1.0, -0.5], [0.7], [0.2, 0.4, 0.6]).tolist()]")
def _cz(Z):
    return [Z.real.tolist(), Z.imag.tolist()]
_MENV["_cz"] = _cz
case("sg.stft", "_x=np.array(_SPX); _f,_t,_Z=ss.stft(_x, fs=2.0, nperseg=16); _f2,_t2,_Z2=ss.stft(_x, nperseg=16, noverlap=4, boundary=None, padded=False, window='hamming', nfft=32, detrend='constant'); _f3,_t3,_Z3=ss.stft(_x, nperseg=25, window=('tukey', 0.3)); r=[_f.tolist(), _t.tolist(), _cz(_Z), _f2.tolist(), _t2.tolist(), _cz(_Z2), _t3.tolist(), _cz(_Z3)]")
case("sg.istft", "_x=np.array(_SPX); _a=ss.istft(ss.stft(_x, nperseg=16)[2], nperseg=16); _b=ss.istft(ss.stft(_x, fs=4.0, nperseg=32, noverlap=24, window='hamming')[2], fs=4.0, nperseg=32, noverlap=24, window='hamming'); _c=ss.istft(ss.stft(_x, nperseg=20, nfft=40, boundary=None, padded=False)[2], nperseg=20, nfft=40, boundary=False); r=[_a[0].tolist(), _a[1].tolist(), _b[0].tolist(), _b[1].tolist(), _c[0].tolist(), _c[1].tolist()]")
case("sg.group_delay", "r=[ss.group_delay(([1.0, 0.5, 0.25], [1.0, -0.3, 0.2]), w=[0.1, 0.5, 1.0, 2.0, 3.0])[1].tolist(), ss.group_delay(([0.2, 0.4, 0.2], [1.0]), w=[0.0, 0.7, 1.4, 2.8])[1].tolist(), ss.group_delay(([1.0, -0.9], [1.0, -0.5, 0.06]), w=[0.3, 1.1, 2.2])[1].tolist()]")
import scipy.fftpack as fp_
_MENV["fp_"] = fp_
_FPX = [[1.0, 2.0, 0.5, -1.0, 3.0, 2.0], [1.0, 2.0, 0.5, -1.0, 3.0, 2.0, 0.7], [0.5, -0.25, 1.5, 2.0], [2.0, 1.0, -1.0, 0.0, 1.5, 3.0, -2.0, 0.25]]
case("ft.fftpack_rfft", f"r=[[fp_.rfft(np.array(x)).tolist(), fp_.irfft(np.array(x)).tolist(), fp_.irfft(fp_.rfft(np.array(x))).tolist()] for x in {_FPX!r}]")
case("ft.fftpack_diff", f"r=[[fp_.diff(np.array(x), o, p).tolist() for o, p in ((1, 6.283185307179586), (2, 6.283185307179586), (3, 5.0), (-1, 6.283185307179586), (-2, 4.0), (0, 6.283185307179586))] for x in {_FPX!r}]")
case("ft.fftpack_pseudo", f"r=[[fp_.tilbert(np.array(x), 1.5).tolist(), fp_.itilbert(np.array(x), 0.7, 5.0).tolist(), fp_.hilbert(np.array(x)).tolist(), fp_.ihilbert(np.array(x)).tolist(), fp_.cs_diff(np.array(x), 1.0, 2.0).tolist(), fp_.sc_diff(np.array(x), 0.5, 1.5, 4.0).tolist(), fp_.ss_diff(np.array(x), 1.0, 2.0).tolist(), fp_.cc_diff(np.array(x), 0.3, 1.1, 7.0).tolist(), fp_.shift(np.array(x), 0.3).tolist(), fp_.shift(np.array(x), -1.2, 5.0).tolist()] for x in {_FPX!r}]")
case("sg.welch_options", "r=[[v.tolist() for v in ss.welch(_SPX, nperseg=50, noverlap=10, nfft=128, detrend='linear')], [v.tolist() for v in ss.welch(_SPX, nperseg=33, detrend=False)], [v.tolist() for v in ss.welch(_SPX[:100], nperseg=256)]]")
case("sg.periodogram_nfft", "r=[[v.tolist() for v in ss.periodogram(_SPX[:51], nfft=64)], [v.tolist() for v in ss.periodogram(_SPX[:50], detrend='linear')]]")
_TT = [i * 0.37 for i in range(40)]
case("sg.waveforms", f"_t=np.array({_TT!r}); r=[ss.sawtooth(_t).tolist(), ss.sawtooth(_t, 0.3).tolist(), ss.sawtooth(_t, 0.0).tolist(), ss.square(_t).tolist(), ss.square(_t, 0.25).tolist(), ss.unit_impulse(6, 2).tolist(), ss.unit_impulse(4).tolist()]")
_CT = [i * 0.1 for i in range(30)]
for _m in ("linear", "quadratic", "logarithmic", "hyperbolic"):
    case(f"sg.chirp_{_m}", f"_t=np.array({_CT!r}); r=[ss.chirp(_t, 1.0, 3.0, 5.0, method='{_m}').tolist(), ss.chirp(_t, 2.0, 3.0, 0.5, method='{_m}', phi=30).tolist()]")
_SIG = [0.5, -0.3, 1.2, 0.8, -1.5, 0.2, 0.9, 1.7, -0.4, 0.1, -0.8, 1.1, 0.6, -1.9, 0.3, 0.7]
case("sg.x_basic", "from scipy.signal import windows as _w\n_sos = np.array([[0.2, 0.4, 0.2, 1.0, -0.4, 0.1], [1.0, 2.0, 1.0, 1.0, -0.2, 0.3], [0.5, 0.1, 0.0, 1.0, 0.3, 0.0]])\n_b, _a = ss.sos2tf(_sos)\nr = [[_b.tolist(), _a.tolist()]]\nr.append([ss.findfreqs([1.0, 2.0], [1.0, 3.0, 2.0], 7).tolist(), ss.findfreqs([2.0, 5.0, 3.0], [1.0, 0.0, 4.0, 1.0], 5).tolist(), ss.findfreqs([1.0], [1.0, 0.0], 4).tolist()])\nr.append([float(ss.band_stop_obj(wp, 0, np.array([0.2, 0.7]), np.array([0.3, 0.6]), 1.0, 40.0, t)) for wp in (0.25, 0.18) for t in ('butter', 'cheby', 'ellip')] + [float(ss.band_stop_obj(0.65, 1, np.array([0.2, 0.7]), np.array([0.3, 0.6]), 2.0, 30.0, t)) for t in ('butter', 'cheby', 'ellip')])\n_t = np.linspace(0, 2, 9)\nr.append([ss.sweep_poly(_t, [0.5, 1.0, 3.0]).tolist(), ss.sweep_poly(_t, [2.0, -1.0], phi=30).tolist(), ss.sweep_poly(_t, [4.0]).tolist()])\nr.append([ss.firwin_2d((5, 7), ('hamming', 'hann'), fc=0.4).tolist(), ss.firwin_2d((5, 7), ('hamming', 'hann'), fc=0.3, pass_zero=True, scale=False).tolist(), ss.firwin_2d((6, 5), 'hamming', fc=0.4, circular=True).tolist(), ss.firwin_2d((7, 7), 'hann', fc=0.25, circular=True).tolist()])\n_s, _st = ss.max_len_seq(5); _s2, _st2 = ss.max_len_seq(8, length=40, state=[1, 0, 1, 1, 0, 0, 1, 0]); _s3, _st3 = ss.max_len_seq(4, taps=[4, 1]); _s4, _st4 = ss.max_len_seq(12, length=100)\nr.append([[_s.tolist(), _st.tolist()], [_s2.tolist(), _st2.tolist()], [_s3.tolist(), _st3.tolist()], [_s4.tolist(), _st4.tolist()]])\n_h = ss.hilbert2(np.array([[0.5, -0.3, 1.2, 0.8, -1.5], [0.2, 0.9, 1.7, -0.4, 0.1], [-0.8, 1.1, 0.6, -1.9, 0.3], [0.7, 0.2, -0.6, 1.4, 0.9]])); _h2 = ss.hilbert2(np.array([[0.5, -0.3, 1.2], [0.2, 0.9, 1.7]]), N=(4, 6))\nr.append([[_h.real.tolist(), _h.imag.tolist()], [_h2.real.tolist(), _h2.imag.tolist()]])\nr.append([[ss.iircomb(w, q, ft, fs=fs, pass_zero=pz)[i].tolist() for i in (0, 1)] for w, q, ft, fs, pz in ((60.0, 30.0, 'notch', 600.0, False), (50.0, 10.0, 'peak', 1000.0, False), (100.0, 20.0, 'notch', 1000.0, True), (125.0, 15.0, 'peak', 1000.0, True))])\n_hh = ss.firwin(31, 0.3); _hh2 = ss.firwin(40, 0.4)\nr.append([ss.minimum_phase(_hh).tolist(), ss.minimum_phase(_hh, half=False).tolist(), ss.minimum_phase(_hh2, n_fft=1024).tolist()])")
case("sg.x_minphase_hilbert", "_hh = ss.firwin(31, 0.3); _hh2 = ss.firwin(40, 0.4); r = [ss.minimum_phase(_hh, method='hilbert', n_fft=2048).tolist(), ss.minimum_phase(_hh2, method='hilbert').tolist()]")
case("sg.x_conv2", "_a = np.arange(20.0).reshape(4, 5) ** 1.3; _b = np.sin(np.arange(35.0).reshape(5, 7)) * 3\nr = [ss.sepfir2d(_a, np.array([0.2, 0.5, 0.3]), np.array([0.1, 0.8, 0.4])).tolist(), ss.sepfir2d(_b, np.array([1.0, -2.0, 1.0, 0.5, 0.25]), np.array([0.5, 1.0, 0.5])).tolist(), ss.sepfir2d(_a, np.array([0.7]), np.array([1.0, 2.0, 3.0])).tolist(), [str(ss.choose_conv_method(np.ones(n1), np.ones(n2), mode=m)) for n1, n2 in ((10, 5), (1000, 300), (50, 40), (5000, 5000), (100, 3), (7, 40), (2000, 2000)) for m in ('full', 'valid', 'same')]]")
case("sg.x_systems", "_w = np.array([0.5, 1.0, 2.0]); _o = []\nfor _s in (ss.lti([1.0, 2.0], [1.0, 3.0, 2.0]), ss.lti([-0.5], [-1.0, -2.0], 3.0), ss.lti(ss.tf2ss([2.0, 1.0], [1.0, 0.5, 4.0])[0], ss.tf2ss([2.0, 1.0], [1.0, 0.5, 4.0])[1], ss.tf2ss([2.0, 1.0], [1.0, 0.5, 4.0])[2], ss.tf2ss([2.0, 1.0], [1.0, 0.5, 4.0])[3])):\n    _h = _s.freqresp(w=_w)[1]; _b = _s.bode(w=_w); _t = _s.to_tf(); _z = _s.to_zpk(); _ss = _s.to_ss(); _st = _s.step(N=6); _im = _s.impulse(N=6)\n    _o.append([_h.real.tolist(), _h.imag.tolist(), _b[1].tolist(), _b[2].tolist(), np.atleast_1d(_t.num).tolist(), np.atleast_1d(_t.den).tolist(), _z.zeros.real.tolist(), _z.zeros.imag.tolist(), _z.poles.real.tolist(), _z.poles.imag.tolist(), float(_z.gain), _ss.A.tolist(), _ss.B.ravel().tolist(), _ss.C.ravel().tolist(), float(np.ravel(_ss.D)[0]), _st[0].tolist(), _st[1].tolist(), _im[0].tolist(), _im[1].tolist()])\nfor _d in (ss.dlti([0.5, 0.2], [1.0, -0.6, 0.1], dt=0.1), ss.dlti([0.2], [-0.5, 0.3], 1.5, dt=0.25)):\n    _h = _d.freqresp(w=_w)[1]; _b = _d.bode(w=_w); _t = _d.to_tf(); _st = _d.step(n=6); _im = _d.impulse(n=6)\n    _o.append([_h.real.tolist(), _h.imag.tolist(), _b[1].tolist(), _b[2].tolist(), np.atleast_1d(_t.num).tolist(), np.atleast_1d(_t.den).tolist(), _st[0].tolist(), np.ravel(_st[1][0]).tolist(), _im[0].tolist(), np.ravel(_im[1][0]).tolist()])\n_zz = ss.ZerosPolesGain([-0.5], [-1.0, -2.0], 3.0); _tf = ss.TransferFunction([1.0, 2.0], [1.0, 3.0, 2.0])\n_o.append([_zz.to_tf().num.tolist(), _zz.to_tf().den.tolist(), _zz.to_ss().A.tolist(), _tf.to_zpk().zeros.real.tolist(), _tf.poles.real.tolist(), _tf.zeros.real.tolist(), _tf.to_ss().B.ravel().tolist()])\nr = _o")
case("sg.x_filters3", "_sg = np.sin(np.arange(12) * 0.5) + 0.1 * np.arange(12) % 0.7\nr = [ss.firls(7, [0, 0.3, 0.4, 1], [1, 1, 0, 0]).tolist(), ss.firls(11, [0, 0.2, 0.3, 0.6, 0.7, 1.0], [0, 0, 1, 1, 0, 0], weight=[1, 2, 1]).tolist(), ss.firls(21, [0, 100, 150, 400], [1, 1, 0, 0], fs=800).tolist(), ss.firls(9, [0, 0.5, 0.6, 1], [0, 1, 1, 0.5]).tolist(), [list(map(lambda v: v.tolist(), ss.gammatone(f, 'fir', order=o, numtaps=nt, fs=fs))) for f, o, nt, fs in ((1000, 4, 40, 16000), (500, 2, None, 8000), (2000, 6, 20, 16000))], [list(map(lambda v: v.tolist(), ss.gammatone(f, 'iir', fs=fs))) for f, fs in ((1000, 16000), (300, 8000), (0.2, 2.0))], ss.whittaker_henderson(_sg, lamb=3.0).x.tolist(), ss.whittaker_henderson(_sg, lamb=0.5, order=3).x.tolist(), ss.whittaker_henderson(_sg, lamb=10.0, order=1, weights=np.linspace(0.5, 2, 12)).x.tolist(), ss.whittaker_henderson(_sg, lamb=0.0).x.tolist()]")
case("sg.x_transforms", "_x = np.array([0.5-0.2j, -0.3+0.8j, 1.2, 0.8+0.1j, -1.5, 0.2-0.7j, 0.9, 1.7+0.3j])\n_c1 = ss.czt(_x); _c2 = ss.czt(_x, m=11, w=0.95*np.exp(-0.3j), a=1.1*np.exp(0.2j)); _c3 = ss.czt(_x.real, m=5); _z1 = ss.zoom_fft(_x, [0.2, 0.8], m=9, fs=2); _z2 = ss.zoom_fft(_x.real, 0.5, m=6, fs=2, endpoint=True); _z3 = ss.zoom_fft(_x, [0.1, 0.45], fs=1.0)\n_pl = ss.ZoomFFT(8, [0.2, 0.8], m=9).points()\n_cz = ss.CZT(8, m=11, w=0.95*np.exp(-0.3j), a=1.1*np.exp(0.2j))\nr = [[v.real.tolist(), v.imag.tolist()] for v in (_c1, _c2, _c3, _z1, _z2, _z3, _pl, _cz.points())]\nr.append([[complex(_cz.w).real, complex(_cz.w).imag, complex(_cz.a).real, complex(_cz.a).imag]])\n_sig = np.array(" + repr(_SIG) + ")\nr.append([ss.oaconvolve(_sig, [0.5, 0.25, 0.1], mode=m).tolist() for m in ('full', 'same', 'valid')])\nfor _args in ({}, dict(bp_in=(2, 6)), dict(bp_in=(-3, 4), n_out=10, squared=True), dict(bp_in=(1, None), residual='all'), dict(bp_in=(0, 5), residual=None), dict(n_out=24)):\n    _res = ss.envelope(_sig, **_args)\n    r.append([a.tolist() for a in _res] if isinstance(_res, np.ndarray) and _res.ndim == 2 else _res.tolist())")
case("sg.decimate", "r=[ss.decimate(_SPX, q).tolist() for q in (2, 3, 5)]")


import scipy.spatial as sps
import scipy.spatial.distance as spd
import scipy.cluster.hierarchy as sch
import scipy.cluster.vq as scv
_MENV.update({"sps": sps, "spd": spd, "sch": sch, "scv": scv})
_DU = [1.0, 0.0, 3.5, 2.0, 0.5]
_DV = [0.5, 1.5, 3.0, 0.0, 2.0]
_BU = [1, 0, 1, 1, 0, 0, 1, 0]
_BV = [1, 1, 0, 1, 0, 1, 0, 0]
_DNAMES = ["braycurtis", "canberra", "chebyshev", "cityblock", "correlation", "cosine", "euclidean", "sqeuclidean"]
for _n in _DNAMES:
    case(f"sd.{_n}", f"r=[float(spd.{_n}({_DU!r}, {_DV!r})), float(spd.{_n}({_DV!r}, {_DU!r})), float(spd.{_n}({_DU!r}, {_DU!r}))]")
for _n in ["dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule", "hamming"]:
    case(f"sd.{_n}", f"r=[float(spd.{_n}({_BU!r}, {_BV!r})), float(spd.{_n}({_BV!r}, {_BU!r}))]")
case("sd.minkowski", f"r=[float(spd.minkowski({_DU!r}, {_DV!r}, p)) for p in (1, 1.5, 2, 3, 7.5)] + [float(spd.minkowski({_DU!r}, {_DV!r}, 3, w=[1, 2, 0.5, 1, 3]))]")
case("sd.hamming_w", f"r=float(spd.hamming({_DU!r}, {_DV!r}, w=[1, 2, 0.5, 1, 3]))")
case("sd.jensenshannon", "r=[float(spd.jensenshannon([0.1, 0.4, 0.5], [0.3, 0.3, 0.4])), float(spd.jensenshannon([1.0, 2.0, 3.0], [3.0, 2.0, 1.0], base=2.0))]")
_VI = [[2.0, 0.5, 0.0, 0.1, 0.0], [0.5, 1.5, 0.2, 0.0, 0.0], [0.0, 0.2, 1.0, 0.3, 0.0], [0.1, 0.0, 0.3, 1.2, 0.4], [0.0, 0.0, 0.0, 0.4, 0.8]]
case("sd.mahalanobis", f"r=float(spd.mahalanobis({_DU!r}, {_DV!r}, {_VI!r}))")
case("sd.seuclidean", f"r=float(spd.seuclidean({_DU!r}, {_DV!r}, [1.0, 2.0, 0.5, 4.0, 1.5]))")
_XD = [[1.0, 0.0, 3.5, 2.0], [0.5, 1.5, 3.0, 0.1], [2.0, 2.5, 0.5, 1.0], [0.1, 0.2, 0.3, 4.0], [3.0, 1.0, 1.0, 1.0], [1.5, 2.0, 2.5, 0.5]]
_XB = [[1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 0, 1], [1, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1], [1, 0, 0, 0, 1, 1]]
for _n in _DNAMES:
    case(f"sd.pdist_{_n}", f"r=[spd.pdist({_XD!r}, '{_n}').tolist(), spd.cdist({_XD!r}, {_XD[::-1][:4]!r}, '{_n}').tolist()]")
for _n in ["dice", "jaccard", "rogerstanimoto", "russellrao", "sokalsneath", "yule", "hamming"]:
    case(f"sd.pdist_{_n}", f"r=[spd.pdist(np.array({_XB!r}, dtype=bool), '{_n}').tolist(), spd.cdist(np.array({_XB!r}, dtype=bool), np.array({_XB[::-1][:3]!r}, dtype=bool), '{_n}').tolist()]")
case("sd.pdist_minkowski", f"r=[spd.pdist({_XD!r}, 'minkowski', p=p).tolist() for p in (1.5, 3.0)]")
case("sd.squareform", f"_c=spd.pdist({_XD!r}); _m=spd.squareform(_c); r=[_m.tolist(), spd.squareform(_m).tolist()]")
case("sd.squareform_bad", "r=spd.squareform([1.0, 2.0])")
case("sd.distance_matrix", f"r=[sps.distance_matrix({_XD!r}, {_XD[::-1][:3]!r}).tolist(), sps.distance_matrix({_XD!r}, {_XD[:2]!r}, p=1).tolist()]")
_KD = [[0.12, 0.83, 0.45], [0.91, 0.27, 0.66], [0.38, 0.52, 0.10], [0.77, 0.94, 0.31], [0.05, 0.14, 0.88], [0.62, 0.41, 0.57], [0.29, 0.68, 0.73], [0.84, 0.05, 0.19], [0.47, 0.36, 0.95], [0.96, 0.79, 0.52], [0.21, 0.97, 0.64], [0.58, 0.11, 0.42]]
_KQ = [[0.5, 0.5, 0.5], [0.1, 0.9, 0.2], [1.2, 0.3, 0.7]]
_HP = [[0.12, 0.83], [0.91, 0.27], [0.38, 0.52], [0.77, 0.94], [0.05, 0.14], [0.62, 0.41], [0.29, 0.68], [0.84, 0.05], [0.47, 0.36], [0.96, 0.79], [0.21, 0.97], [0.58, 0.11], [0.33, 0.21], [0.71, 0.63], [0.52, 0.88], [0.15, 0.49]]
_PA = [[1.0, 3.0], [1.5, 4.2], [2.7, 3.8], [3.1, 1.2], [0.4, 0.9], [2.0, 2.0]]
_PB = [[2.1, 1.0], [3.3, 1.7], [2.8, 3.1], [0.7, 3.4], [0.2, 0.3], [1.5, 1.8]]
case("sd.procrustes", f"_a,_b,_d=sps.procrustes({_PA!r}, {_PB!r}); _a2,_b2,_d2=sps.procrustes({_HP[:8]!r}, np.array({_HP[4:12]!r})[:, ::-1] * 2.5 + 1.0); r=[_a.tolist(), _b.tolist(), float(_d), float(_d2)]")
case("sd.halfspace", "from scipy.spatial import HalfspaceIntersection as _H\n_srt = lambda a: sorted([[round(float(v) + 0.0, 8) + 0.0 for v in row] for row in a])\n_cases = [([[-1, 0, 0.], [0, -1, 0], [1, 0, -2], [0, 1, -3], [1, 1, -4.]], [0.5, 0.5]), ([[-1, 0, 0, 0.], [0, -1, 0, 0], [0, 0, -1, 0], [1, 1, 1, -1.]], [0.1, 0.1, 0.1]), ([[1, 0, -1.], [-1, 0, -1], [0, 1, -1], [0, -1, -1], [1, 1, -1.5]], [0.0, 0.0]), ([[1, 0, 0, -1.], [-1, 0, 0, -1], [0, 1, 0, -2], [0, -1, 0, -2], [0, 0, 1, -0.5], [0, 0, -1, -0.5]], [0.0, 0.0, 0.0])]\nr = [_srt(_H(np.array(h), np.array(ip)).intersections) for h, ip in _cases]")
case("sd.valid_dm", "import scipy.spatial.distance as _d\n_D1 = np.array([[0.0, 1.5, 2.0], [1.5, 0.0, 0.7], [2.0, 0.7, 0.0]]); _D2 = np.array([[0.0, 1.5, 2.0], [1.4, 0.0, 0.7], [2.0, 0.7, 0.0]]); _D3 = np.array([[1e-9, 1.5], [1.5, 0.0]]); _D4 = np.array([[0.0, 1.5], [1.5 + 1e-9, 0.0]])\n_ys = [[1.0, 2.0, 3.0], [1.0, 2.0], [], [1.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.5] * 10, [0.5] * 7]\nr = [[bool(_d.is_valid_dm(d)) for d in (_D1, _D2, _D3, _D4, np.zeros((2, 3)))], [bool(_d.is_valid_dm(d, tol=1e-6)) for d in (_D1, _D2, _D3, _D4)], [bool(_d.is_valid_y(np.array(y))) for y in _ys], [_d.num_obs_dm(_D1), _d.num_obs_dm(_D3)], [_d.num_obs_y(np.array(y)) for y in _ys[:1] + _ys[3:6]]]")
case("sd.hausdorff", f"r=[list(map(float, sps.distance.directed_hausdorff({_PA!r}, {_PB!r})[:1])) + list(map(int, sps.distance.directed_hausdorff({_PA!r}, {_PB!r})[1:])), list(map(float, sps.distance.directed_hausdorff({_PB!r}, {_PA!r})[:1])) + list(map(int, sps.distance.directed_hausdorff({_PB!r}, {_PA!r})[1:]))]")
case("sd.slerp", "_s=np.array([1.0, 0.0, 0.0]); _e=np.array([0.0, 0.6, 0.8]); r=[sps.geometric_slerp(_s, _e, np.linspace(0, 1, 6)).tolist(), sps.geometric_slerp(_s, _e, np.array([-0.5, 0.25, 1.5])).tolist(), sps.geometric_slerp([1.0, 0.0], [0.0, 1.0], np.array([0.0, 0.3, 0.5, 1.0])).tolist(), sps.geometric_slerp(_s, _s, np.array([0.1, 0.9])).tolist()]")
case("sd.hull", f"_h=sps.ConvexHull({_HP!r}); r=[sorted(_h.vertices.tolist()), float(_h.area), float(_h.volume), sorted(sorted(e) for e in _h.simplices.tolist())]")
case("sd.hull_sq", "_h=sps.ConvexHull([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.7]]); r=[sorted(_h.vertices.tolist()), float(_h.area), float(_h.volume)]")
_VP = [[0.12, 0.83], [0.91, 0.27], [0.38, 0.52], [0.77, 0.94], [0.05, 0.14], [0.62, 0.41], [0.29, 0.68], [0.84, 0.05], [0.47, 0.36], [0.96, 0.79], [0.21, 0.97], [0.58, 0.11], [0.33, 0.21], [0.71, 0.66]]
_MX = [[1.0, 2.0, 3.0], [0.0, -1.0, 4.5], [2.5, 2.5, 2.5], [-1.0, 0.5, 0.0]]
_MY = [[0.5, 2.5, 1.0], [1.0, 1.0, 1.0], [2.5, 0.0, 2.5], [3.0, -0.5, 0.25]]
case("sd.minkowski_distance", f"r=[[sps.minkowski_distance(np.array({_MX!r}), np.array({_MY!r}), p).tolist(), sps.minkowski_distance_p(np.array({_MX!r}), np.array({_MY!r}), p).tolist()] for p in (1, 2, 3, 0.5, 1.5, np.inf)]")
case("sd.rectangle", "_a=sps.Rectangle([2.0, 1.0, 3.0], [0.0, 0.5, -1.0]); _b=sps.Rectangle([5.0, 0.0, 1.0], [3.5, 2.0, 0.0]); _x=[1.0, 3.0, -2.0]; _s=_a.split(1, 0.8); r=[float(_a.volume()), [[float(_a.min_distance_point(_x, p)), float(_a.max_distance_point(_x, p)), float(_a.min_distance_rectangle(_b, p)), float(_a.max_distance_rectangle(_b, p))] for p in (1, 2, 3, np.inf)], [[r_.maxes.tolist(), r_.mins.tolist()] for r_ in _s], [float(_a.min_distance_point([1.0, 0.7, 0.0], 2))]]")
case("sd.tsearch", f"_t=sps.Delaunay({_VP!r}); _q=[[0.5, 0.5], [0.1, 0.1], [0.9, 0.9], [0.3, 0.3], [2.0, 2.0], [0.97, 0.5], [0.6, 0.55], [0.2, 0.9], [-0.5, 0.5]]; r=[None if k < 0 else sorted(_t.simplices[k].tolist()) for k in sps.tsearch(_t, np.array(_q)).tolist()]")
case("sd.voronoi", f"_v=sps.Voronoi({_VP!r}); _k=lambda c: tuple(round(x, 8) for x in c); _c=lambda i: [float('inf'), float('inf')] if i < 0 else _v.vertices[i].tolist(); r=[sorted(_v.vertices.tolist(), key=_k), sorted(([sorted(map(int, rp)), sorted((_c(i) for i in rv), key=_k)] for rp, rv in zip(_v.ridge_points, _v.ridge_vertices)), key=lambda e: e[0]), [sorted((_c(i) for i in _v.regions[_v.point_region[j]]), key=_k) for j in range({len(_VP)})]]")
case("sd.delaunay", f"_d=sps.Delaunay({_HP!r}); r=[sorted(sorted(s) for s in _d.simplices.tolist()), [int(_d.find_simplex(q) >= 0) for q in [[0.5, 0.5], [0.1, 0.1], [0.9, 0.9], [0.3, 0.3], [2.0, 2.0], [0.97, 0.5]]]]")
case("sd.kdtree_query", f"_t=sps.KDTree({_KD!r}); r=[[ [np.atleast_1d(a).tolist() for a in _t.query(q, k=k, p=p)] for q in {_KQ!r}] for k, p in ((1, 2), (3, 2), (4, 1), (5, float('inf')), (20, 3))]")
case("sd.kdtree_bound", f"_t=sps.KDTree({_KD!r}); r=[[a.tolist() for a in _t.query(q, k=4, distance_upper_bound=0.5)] for q in {_KQ!r}]")
case("sd.kdtree_ball", f"_t=sps.KDTree({_KD!r}); r=[[sorted(_t.query_ball_point(q, rad, p=p)) for q in {_KQ!r}] for rad, p in ((0.3, 2), (0.6, 2), (0.6, 1), (0.5, float('inf')))]")
case("sd.kdtree_pairs", f"_t=sps.KDTree({_KD!r}); r=[sorted([list(map(int, pr)) for pr in _t.query_pairs(rad)]) for rad in (0.3, 0.5)]")
case("sd.kdtree_count", f"_t=sps.KDTree({_KD!r}); _u=sps.KDTree({_KQ!r}); r=[int(_t.count_neighbors(_u, rad)) for rad in (0.2, 0.5, 0.9)]")
_CP = [[0.1, 0.2], [0.35, 0.3], [0.9, 0.85], [1.2, 0.9], [0.15, 1.4], [0.5, 1.1], [1.6, 0.2], [1.55, 0.55], [0.75, 0.05]]
for _m in ("single", "complete", "average", "weighted", "centroid", "median", "ward"):
    case(f"sc.linkage_{_m}", f"_y=spd.pdist({_CP!r}); _z=sch.linkage(_y, '{_m}'); r=[_z.tolist(), sch.leaves_list(_z).tolist(), sch.fcluster(_z, 0.6, 'distance').tolist(), sch.fcluster(_z, 3, 'maxclust').tolist(), sch.cut_tree(_z, n_clusters=3).ravel().tolist(), sch.cophenet(_z).tolist()]")
_HZ = "_y=spd.pdist(%r); _z=sch.linkage(_y, 'average'); _r=sch.inconsistent(_z, 2); " % (_CP,)
case("sc.h_wrappers", f"_y=spd.pdist({_CP!r}); r=[getattr(sch, m)(_y).tolist() for m in ('single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward')]")
case("sc.h_inconsistent", _HZ + "r=[sch.inconsistent(_z, d).tolist() for d in (1, 2, 3, 4)] + [sch.maxdists(_z).tolist(), sch.maxinconsts(_z, _r).tolist()] + [sch.maxRstat(_z, _r, i).tolist() for i in range(4)]")
case("sc.h_fcluster", _HZ + "_mc=_r[:, 3]; r=[sch.fcluster(_z, t, 'inconsistent', depth=d).tolist() for t, d in ((0.8, 2), (1.1, 3), (0.5, 1), (2.0, 4))] + [sch.fcluster(_z, t, 'distance').tolist() for t in (0.2, 0.5, 5.0)] + [sch.fcluster(_z, k, 'maxclust').tolist() for k in (1, 2, 4, 9)] + [sch.fcluster(_z, t, 'monocrit', monocrit=_mc).tolist() for t in (0.5, 1.0)] + [sch.fcluster(_z, k, 'maxclust_monocrit', monocrit=_mc).tolist() for k in (2, 3)]")
case("sc.optimal_order", f"_y=spd.pdist({_CP!r})\nr=[]\nfor _m in ('single',):\n    _z=sch.linkage(_y,_m); _o=sch.optimal_leaf_ordering(_z,_y); r.append([_o.tolist(), sch.leaves_list(_o).tolist()])")
case("sc.dendro", "_pts = %r\nr = []\nfor _m in ('average', 'single', 'complete', 'ward'):\n    _y = spd.pdist(_pts); _z = sch.linkage(_y, _m)\n    for _kw in ({}, dict(count_sort='ascending'), dict(count_sort='descending'), dict(distance_sort='ascending'), dict(distance_sort='descending')):\n        _d = sch.dendrogram(_z, no_plot=True, **_kw)\n        r.append([_d['icoord'], [[float(v) for v in row] for row in _d['dcoord']], _d['ivl'], _d['leaves']])" % (_CP,))
case("sc.h_valid", _HZ + "_bad=_z.copy(); _bad[2, 0] = -1.0; _bad2=_z.copy(); _bad2[3, 1] = _bad2[3, 0]; _bad3=_z.copy(); _bad3[1, 0] = 15.0; _c=sch.linkage(_y, 'centroid'); r=[bool(sch.is_valid_linkage(_z)), bool(sch.is_valid_linkage(_bad)), bool(sch.is_valid_linkage(_bad2)), bool(sch.is_valid_linkage(_bad3)), bool(sch.is_valid_im(_r)), bool(sch.is_valid_im(-_r)), bool(sch.is_monotonic(_z)), bool(sch.is_monotonic(sch.linkage(_y, 'median'))), bool(sch.is_monotonic(_c)), int(sch.num_obs_linkage(_z)), bool(sch.correspond(_z, _y))]")
case("sc.h_mlab", _HZ + "_m=sch.to_mlab_linkage(_z); r=[_m.tolist(), sch.from_mlab_linkage(_m).tolist()]")
case("sc.h_isomorphic", "r=[bool(sch.is_isomorphic(a, b)) for a, b in (([1, 1, 2, 2], [3, 3, 1, 1]), ([1, 1, 2, 2], [1, 2, 1, 2]), ([1, 2, 3], [3, 1, 2]), ([1, 1, 2], [1, 2, 2]), ([5, 5, 5], [1, 1, 1]), ([1, 2, 1, 2], [4, 3, 4, 3]))]")
case("sc.h_leaders", _HZ + "r=[[x.tolist() for x in sch.leaders(_z, sch.fcluster(_z, k, 'maxclust'))] for k in (2, 3, 4, 9)]")
case("sc.h_tree", _HZ + "_t=sch.to_tree(_z); r=[_t.get_id(), _t.get_count(), float(_t.dist), _t.pre_order(), _t.get_left().pre_order(), _t.get_right().pre_order(), _t.get_left().get_count(), bool(_t.get_left().is_leaf()), _t.get_right().get_right().get_id()]")
case("sc.h_disjoint", "_d=sch.DisjointSet(range(8)); _ops=[_d.merge(0, 1), _d.merge(2, 3), _d.merge(1, 0), _d.merge(4, 5), _d.merge(3, 1), _d.merge(6, 7)]; r=[[bool(v) for v in _ops], _d.n_subsets, bool(_d.connected(0, 3)), bool(_d.connected(0, 4)), _d.subset_size(2), _d.subset_size(6), sorted(sorted(s) for s in _d.subsets())]")
case("sc.h_fclusterdata", f"_x=np.array({_CP!r}); r=[sch.fclusterdata(_x, 0.4).tolist(), sch.fclusterdata(_x, 0.8, criterion='distance').tolist(), sch.fclusterdata(_x, 3, criterion='maxclust', method='ward').tolist(), sch.fclusterdata(_x, 1.0, criterion='inconsistent', depth=3, method='average').tolist()]")
_VO = [[0.5, 1.2], [1.5, 0.3], [0.2, 0.9], [2.0, 1.8], [1.1, 1.6], [0.9, 0.1], [1.9, 0.4]]
_VC = [[0.4, 1.0], [1.8, 0.5], [1.5, 1.7]]
case("sc.vq", f"_c,_d=scv.vq({_VO!r}, {_VC!r}); r=[_c.tolist(), _d.tolist()]")
case("sc.whiten", f"r=scv.whiten(np.array({_VO!r})).tolist()")
case("sc.kmeans", f"_cb,_dist=scv.kmeans(np.array({_VO!r}), np.array({_VC!r})); r=[_cb.tolist(), float(_dist)]")
case("sc.kmeans2", f"_cb,_lab=scv.kmeans2(np.array({_VO!r}), np.array({_VC!r}), iter=5, minit='matrix'); r=[_cb.tolist(), _lab.tolist()]")


import scipy.ndimage as ndi
_MENV["ndi"] = ndi
_IM = [[((i * 7 + j * 3) % 11) * 0.5 + (0.3 if (i + j) % 3 == 0 else 0.0) for j in range(7)] for i in range(6)]
_ND_MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]
_V1 = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
for _m in _ND_MODES:
    case(f"nd.correlate1d_{_m}", f"r=[ndi.correlate1d(np.array({_V1!r}), w, mode='{_m}', cval=2.0, origin=o).tolist() for w, o in (([1.0, 2.0, 3.0], 0), ([1.0, 2.0, 3.0, 4.0], 0), ([0.5, -1.0, 2.0], 1), ([1.0, 0.0, -1.0, 2.0, 3.0], -1), ([2.0], 0))]")
    case(f"nd.convolve1d_{_m}", f"r=[ndi.convolve1d(np.array({_V1!r}), w, mode='{_m}', cval=2.0, origin=o).tolist() for w, o in (([1.0, 2.0, 3.0], 0), ([1.0, 2.0, 3.0, 4.0], 0), ([0.5, -1.0, 2.0], 1), ([1.0, 0.0, -1.0, 2.0, 3.0], 0))]")
    case(f"nd.correlate_{_m}", f"_a=np.array({_IM!r}); r=[ndi.correlate(_a, np.array(w), mode='{_m}', cval=1.0).tolist() for w in ([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], [[1, 0], [0, -1]], [[1, 2, 3, 4, 5]], [[1.0], [2.0], [3.0]])]")
    case(f"nd.convolve_{_m}", f"_a=np.array({_IM!r}); r=[ndi.convolve(_a, np.array(w), mode='{_m}', cval=1.0).tolist() for w in ([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], [[1, 0], [0, -1]], [[1, 2, 3, 4, 5]])]")
    case(f"nd.gaussian_{_m}", f"_a=np.array({_IM!r}); r=[ndi.gaussian_filter1d(_a, 1.3, axis=1, order=o, mode='{_m}', cval=1.0).tolist() for o in (0, 1, 2, 3)] + [ndi.gaussian_filter(_a, 0.8, mode='{_m}', cval=1.0).tolist(), ndi.gaussian_filter(_a, 1.5, order=1, mode='{_m}', truncate=2.0).tolist()]")
    case(f"nd.uniform_{_m}", f"_a=np.array({_IM!r}); r=[ndi.uniform_filter(_a, s, mode='{_m}', cval=1.0).tolist() for s in (1, 2, 3, 4, 5)] + [ndi.uniform_filter1d(_a, 3, axis=0, mode='{_m}', cval=1.0, origin=-1).tolist()]")
    case(f"nd.derivative_{_m}", f"_a=np.array({_IM!r}); r=[ndi.sobel(_a, axis=0, mode='{_m}', cval=1.0).tolist(), ndi.sobel(_a, axis=1, mode='{_m}', cval=1.0).tolist(), ndi.prewitt(_a, axis=1, mode='{_m}', cval=1.0).tolist(), ndi.laplace(_a, mode='{_m}', cval=1.0).tolist()]")
    case(f"nd.rank_{_m}", f"_a=np.array({_IM!r}); r=[ndi.minimum_filter(_a, size=(3, 3), mode='{_m}', cval=1.0).tolist(), ndi.maximum_filter(_a, size=(2, 4), mode='{_m}', cval=1.0).tolist(), ndi.median_filter(_a, size=(3, 3), mode='{_m}', cval=1.0).tolist(), ndi.percentile_filter(_a, 30, size=(3, 2), mode='{_m}', cval=1.0).tolist(), ndi.rank_filter(_a, -2, size=(3, 3), mode='{_m}', cval=1.0).tolist()]")
_BI = [[0, 1, 1, 0, 0, 0, 1, 1],
       [0, 1, 0, 0, 1, 0, 1, 1],
       [0, 0, 0, 1, 1, 0, 0, 0],
       [1, 1, 0, 0, 0, 0, 1, 0],
       [1, 0, 0, 1, 1, 1, 1, 1],
       [1, 0, 0, 1, 0, 0, 0, 1],
       [0, 0, 0, 1, 1, 1, 1, 1]]
_A2 = [[((i * 3 + j * 5) % 7) + 1.0 for j in range(8)] for i in range(7)]
case("nd.watershed", "r=[]\ndef _mkcase(sh,k,hi=5):\n    n=int(np.prod(sh))\n    img=np.array([((i*i*31+i*17+k*13+(i>>2)*7)%97)%hi for i in range(n)])\n    mk=np.zeros(n,np.int32)\n    for l in range(1,2+(k%3)+1):\n        mk[(l*37+k*11+5)%n]=-l if (k>=3 and l%2==0) else l\n    return img,mk\nfor _sh in ((9,),(6,5),(4,7),(3,4,5),(2,3,3,2)):\n    for _k in range(6):\n        _i,_m=_mkcase(_sh,_k)\n        r.append(ndi.watershed_ift(_i.astype(np.uint8).reshape(_sh),_m.reshape(_sh)).ravel().tolist())\n_i,_m=_mkcase((5,6),1)\nr.append(ndi.watershed_ift(_i.astype(np.uint8).reshape(5,6),_m.reshape(5,6),structure=np.ones((3,3))).ravel().tolist())\n_i,_m=_mkcase((5,5),2,hi=300)\nr.append(ndi.watershed_ift(_i.astype(np.uint16).reshape(5,5),_m.reshape(5,5)).ravel().tolist())\nfor _bad in (lambda: ndi.watershed_ift(_i.astype(np.float64).reshape(5,5),_m.reshape(5,5)), lambda: ndi.watershed_ift(np.zeros((3,3),np.uint8),np.zeros((3,4),np.int32))):\n    try: _bad(); r.append('ok')\n    except Exception as e: r.append(type(e).__name__)")
case("nd.fourier", "_z1 = (np.arange(8.0) - 2.5) * (1 + 0.3j) + 0.5j; _z2 = (np.arange(24.0).reshape(4, 6) - 7.0) * (0.4 - 0.2j) + 1.5j; _z3 = (np.arange(60.0).reshape(3, 4, 5) - 20.0) * 0.1 + 0.2j * np.arange(60.0).reshape(3, 4, 5)\n_o = []\nfor _x, _a in ((_z1, 1.3), (_z2, [1.0, 2.0]), (_z3, [0.7, 1.1, 1.6])):\n    _o += [ndi.fourier_gaussian(_x, _a), ndi.fourier_uniform(_x, _a), ndi.fourier_shift(_x, _a), ndi.fourier_ellipsoid(_x, _a)]\n_o += [ndi.fourier_gaussian(_z2, 1.2, n=10, axis=1), ndi.fourier_shift(_z2, [0.5, 2.5], n=9, axis=0), ndi.fourier_uniform(_z2, [2.0, 1.5], n=-1, axis=0), ndi.fourier_ellipsoid(_z3, 1.5, n=7, axis=-1), ndi.fourier_ellipsoid(_z2, 2.0, n=-1, axis=-1)]\nr = [[o.real.tolist(), o.imag.tolist()] for o in _o]")
case("nd.structure", "_c=ndi.generate_binary_structure; _x=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]); r=[_c(r_, c_).astype(float).tolist() for r_, c_ in ((1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (0, 1), (2, 0))] + [ndi.iterate_structure(s_, k).astype(float).tolist() for s_, k in ((_x, 1), (_x, 2), (_x, 3), (np.ones((3, 3)), 2), (_c(3, 1), 2), (np.array([[0, 1, 1]]), 3))]")
case("nd.hitmiss", f"_b=np.array({_BI!r}); r=[ndi.binary_hit_or_miss(_b).astype(float).tolist(), ndi.binary_hit_or_miss(_b, [[0, 1, 0], [1, 1, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 1], [0, 1, 1]]).astype(float).tolist(), ndi.binary_hit_or_miss(_b, np.ones((3, 3))).astype(float).tolist(), ndi.binary_hit_or_miss(_b, [[1, 1]]).astype(float).tolist(), ndi.binary_hit_or_miss(1 - _b, [[1, 1, 1]], [[0, 0, 0]]).astype(float).tolist()]")
case("nd.propagation", f"_b=np.array({_BI!r}); _s=np.zeros((7, 8), int); _s[0, 1]=1; _s2=np.zeros((7, 8), int); _s2[4, 3]=1; r=[ndi.binary_propagation(_s, mask=_b).astype(float).tolist(), ndi.binary_propagation(_s2, mask=_b).astype(float).tolist(), ndi.binary_propagation(_s2, structure=np.ones((3, 3)), mask=_b).astype(float).tolist(), ndi.binary_propagation(_s).astype(float).tolist(), ndi.binary_propagation(_s, structure=[[0, 1, 0], [0, 1, 0], [0, 0, 0]], mask=_b).astype(float).tolist()]")
case("nd.generic_filter", f"_a=np.array({_IM!r}); r=[ndi.generic_filter(_a, lambda v: v.max() - v.min(), size=s, mode=m, cval=1.0).tolist() for s in ((3, 3), (2, 4), (1, 5)) for m in ('reflect', 'constant', 'nearest', 'mirror', 'wrap')] + [ndi.generic_filter(_a, lambda v: float((v * np.arange(1, len(v) + 1)).sum()), footprint=[[1, 0, 1], [0, 1, 0], [1, 1, 0]], mode='nearest').tolist()]")
case("nd.generic_filter1d", f"_a=np.array({_IM!r}); _f=lambda i, o: o.__setitem__(slice(None), i[:-2] + 2 * i[1:-1] + i[2:]); r=[ndi.generic_filter1d(_a, _f, 3, axis=ax, mode=m, cval=0.5, origin=o).tolist() for ax in (0, 1) for m in ('reflect', 'constant', 'wrap') for o in (0, 1, -1)]")
case("nd.minmax1d", f"_a=np.array({_IM!r}); r=[f(_a, size=s, axis=ax, mode=m, cval=1.0, origin=o).tolist() for f in (ndi.minimum_filter1d, ndi.maximum_filter1d) for s in (1, 2, 3, 4) for ax in (0, 1) for m in ('reflect', 'constant', 'nearest') for o in (0, 1) if o <= (s - 1) // 2]")
case("nd.generic_deriv", f"_a=np.array({_IM!r}); _d2=lambda i, ax, o, m, c: ndi.correlate1d(i, [1, -2, 1], ax, o, m, c); r=[ndi.generic_gradient_magnitude(_a, ndi.sobel, mode=m, cval=1.0).tolist() for m in ('reflect', 'constant', 'wrap')] + [ndi.generic_laplace(_a, _d2, mode=m, cval=1.0).tolist() for m in ('reflect', 'constant', 'nearest')] + [ndi.generic_gradient_magnitude(_a, ndi.prewitt).tolist()]")
case("nd.geometric", f"_a=np.array({_IM!r}); r=[ndi.geometric_transform(_a, lambda c: (c[0] * 0.8 + 0.5, c[1] * 1.1 - 0.3), order=o, mode=m, cval=-1.0).tolist() for o in (0, 1, 3) for m in ('constant', 'nearest', 'mirror')] + [ndi.geometric_transform(_a, lambda c: (c[1] * 0.7, c[0] * 0.9), order=1).tolist()]")
case("nd.labeled", f"_l, _n=ndi.label(np.array({_BI!r})); _a=np.array({_A2!r}); _i=list(range(1, _n + 2)); r=[ndi.labeled_comprehension(_a, _l, _i, f, float, -1.0).tolist() for f in (np.sum, np.max, np.median, lambda v: v.max() - v.min(), len)] + [[list(map(int, p)) for p in ndi.maximum_position(_a, _l, list(range(1, _n + 1)))], [list(map(int, p)) for p in ndi.minimum_position(_a, _l, list(range(1, _n + 1)))]]")
case("nd.value_indices", f"_a=np.array({_A2!r}).astype(int); _v=ndi.value_indices(_a); _w=ndi.value_indices(_a, ignore_value=3); r=[[[float(k), [x.tolist() for x in v]] for k, v in sorted(d.items())] for d in (_v, _w)]")
case("nd.dist_bf", f"_b=np.array({_BI!r}); r=[ndi.distance_transform_bf(_b, metric=m).astype(float).tolist() for m in ('euclidean', 'taxicab', 'chessboard')] + [ndi.distance_transform_bf(np.array([[1, 1, 0, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1]]), metric='euclidean').tolist()]")
_NDM = ["constant", "nearest", "reflect", "mirror", "wrap", "grid-wrap", "grid-constant"]
_CO = [[-1.5, -0.3, 0.0, 0.7, 2.4, 3.0, 5.0, 5.5, 7.2], [0.5, 6.2, -2.0, 3.3, 8.1, 3.0, 6.0, -0.5, 2.2]]
for _m in _NDM:
    for _o in [0, 1, 2, 3, 4, 5]:
        case(f"nd.interp_{_m}_{_o}", f"_a=np.array({_IM!r}); _k=dict(order={_o}, mode='{_m}', cval=1.5); r=[ndi.map_coordinates(_a, np.array({_CO!r}), **_k).tolist(), ndi.shift(_a, (1.3, -2.2), **_k).tolist(), ndi.zoom(_a, 1.7, **_k).tolist(), ndi.zoom(_a, (0.6, 0.45), **_k).tolist(), ndi.rotate(_a, 30.0, **_k).tolist(), ndi.rotate(_a, -75.0, reshape=False, **_k).tolist(), ndi.affine_transform(_a, np.array([[0.9, 0.2], [-0.3, 1.1]]), offset=(0.5, -1.0), output_shape=(5, 8), **_k).tolist()]")
for _m in _NDM:
    for _o in [2, 3, 4, 5]:
        case(f"nd.spline_{_m}_{_o}", f"_a=np.array({_IM!r}); r=[ndi.spline_filter(_a, order={_o}, mode='{_m}').tolist(), ndi.spline_filter1d(_a, order={_o}, axis=0, mode='{_m}').tolist()]")
case("nd.zoom_grid", f"_a=np.array({_IM!r}); r=[ndi.zoom(_a, 1.7, order=3, mode='constant', grid_mode=True, cval=0.5).tolist(), ndi.zoom(_a, (0.5, 2.0), order=1, mode='nearest', grid_mode=True).tolist()]")
for _m in ["reflect", "constant", "nearest", "mirror", "wrap"]:
    case(f"nd.grey_{_m}", f"_a=np.array({_IM!r}); _k=dict(mode='{_m}', cval=1.0); r=[ndi.grey_erosion(_a, size=(3, 3), **_k).tolist(), ndi.grey_dilation(_a, size=(3, 5), **_k).tolist(), ndi.grey_opening(_a, size=(3, 3), **_k).tolist(), ndi.grey_closing(_a, size=(3, 3), **_k).tolist(), ndi.morphological_gradient(_a, size=(3, 3), **_k).tolist(), ndi.morphological_laplace(_a, size=(3, 3), **_k).tolist(), ndi.white_tophat(_a, size=(3, 3), **_k).tolist(), ndi.black_tophat(_a, size=(5, 3), **_k).tolist()]")
    case(f"nd.gaussderiv_{_m}", f"_a=np.array({_IM!r}); r=[ndi.gaussian_laplace(_a, 1.2, mode='{_m}', cval=1.0).tolist(), ndi.gaussian_gradient_magnitude(_a, 0.9, mode='{_m}', cval=1.0).tolist()]")
case("nd.measure2", f"_a=np.array({_IM!r}); _l,_n=ndi.label(np.array({_BI!r})); _a2=np.array({[[ (i*3+j*5)%7 + 1.0 for j in range(8)] for i in range(7)]!r}); _idx=list(range(1, _n+1)); r=[ndi.standard_deviation(_a2, _l, _idx), ndi.median(_a2, _l, _idx), [[float(e[0]), float(e[1]), list(e[2]), list(e[3])] for e in zip(*ndi.extrema(_a2, _l, _idx))], [h.tolist() for h in ndi.histogram(_a2, 1.0, 7.0, 4, _l, _idx)]]")
case("nd.label", f"_a=np.array({_BI!r}); _l1,_n1=ndi.label(_a); _l2,_n2=ndi.label(_a, structure=np.ones((3, 3))); r=[_l1.tolist(), int(_n1), _l2.tolist(), int(_n2), ndi.label([0, 1, 1, 0, 1, 0, 1])[0].tolist()]")
case("nd.morphology", f"_a=np.array({_BI!r}); _f=np.ones((3, 3)); r=[ndi.binary_erosion(_a).astype(int).tolist(), ndi.binary_dilation(_a).astype(int).tolist(), ndi.binary_opening(_a).astype(int).tolist(), ndi.binary_closing(_a).astype(int).tolist(), ndi.binary_erosion(_a, structure=_f).astype(int).tolist(), ndi.binary_dilation(_a, structure=_f).astype(int).tolist()]")
_HOLES = [[0,0,0,0,0,0],[0,1,1,1,1,0],[0,1,0,0,1,0],[0,1,1,1,1,0],[0,0,0,0,0,0],[0,1,1,1,0,0],[0,1,0,1,0,0]]
case("nd.fill_holes", f"r=ndi.binary_fill_holes(np.array({_HOLES!r})).astype(int).tolist()")
case("nd.edt", f"r=[ndi.distance_transform_edt(np.array({_BI!r})).tolist(), ndi.distance_transform_edt(np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1])).tolist()]")
case("nd.measurements", f"_a=np.array({_IM!r}); _l,_n=ndi.label(np.array({_BI!r})); _a2=_a[:, :1].repeat(8, axis=1)[:7] if False else np.array({[[ (i*3+j*5)%7 + 1.0 for j in range(8)] for i in range(7)]!r}); _idx=list(range(1, _n+1)); r=[ndi.sum(_a2, _l, _idx), ndi.mean(_a2, _l, _idx), ndi.variance(_a2, _l, _idx), ndi.minimum(_a2, _l, _idx), ndi.maximum(_a2, _l, _idx), [list(c) for c in ndi.center_of_mass(_a2, _l, _idx)], [[(s.start, s.stop) for s in o] for o in ndi.find_objects(_l)]]")

import scipy.sparse as sps_
import scipy.sparse.linalg as spl
_MENV.update({"sps_": sps_, "spl": spl})
_SA = [[4.0, 0.0, 1.0, 0.0, 0.0, 2.0], [0.0, 5.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 6.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 7.0, 0.0, 1.0], [0.0, 0.0, 2.0, 0.0, 8.0, 0.0], [2.0, 0.0, 0.0, 1.0, 0.0, 9.0]]
_SN = [[4.0, -1.0, 0.0, 0.0, 2.0, 0.0], [1.0, 5.0, 0.0, 1.0, 0.0, 0.0], [0.0, 3.0, 6.0, 0.0, 2.0, 0.0], [0.0, 0.0, -2.0, 7.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0, 8.0, 0.0], [0.0, 0.0, 1.0, 0.0, 3.0, 9.0]]
_SB = [[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 1.0], [0.0, 0.0, 0.0, 4.0], [5.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 0.0], [1.0, 1.0, 0.0, 3.0]]
_SV = [1.0, -2.0, 3.0, 0.5, -1.5, 2.5]
case("sx.yen", """from scipy.sparse import csgraph as _cg
_G = np.array([[0,3,2.2,0,0,0],[0,0,0,4.1,2.3,0],[0,1.3,0,2.7,3.5,0],[0,0,0,0,0,2.9],[0,0,0,1.1,0,5.4],[0,0,0,0,0,0.]])
_H = np.array([[0,7.1,9.3,0,0,14.7],[7.1,0,10.2,15.4,0,0],[9.3,10.2,0,11.6,2.5,0],[0,15.4,11.6,0,6.3,0],[0,0,2.5,6.3,0,9.1],[14.7,0,0,0,9.1,0]])
r = []
for _g, _s, _t, _k, _d in ((_G, 0, 5, 4, True), (_G, 0, 5, 3, False), (_G, 0, 5, 10, True), (_H, 0, 4, 5, False), (_H, 0, 4, 3, True), (_G, 5, 0, 2, True)):
    _o = _cg.yen(sps_.csr_array(_g), _s, _t, _k, directed=_d, return_predecessors=True) if _g is not _G or _s != 5 else (np.array([]), np.zeros((0, 6), dtype=int))
    r.append([_o[0].tolist(), _o[1].tolist()])""")
case("sx.graph_orders", """from scipy.sparse import csgraph as _cg
_G = [np.array(m, dtype=float) for m in ([[0,1,0,0,1,0],[1,0,1,0,0,0],[0,1,0,1,0,1],[0,0,1,0,1,0],[1,0,0,1,0,0],[0,0,1,0,0,0]], [[0,1,1,0,0,0,0],[0,0,0,1,0,0,0],[0,0,0,0,1,1,0],[0,0,0,0,0,0,1],[0,0,0,0,0,0,0],[0,0,0,0,0,0,1],[0,0,0,0,0,0,0]], [[1,0,0,1],[0,1,0,0],[1,0,1,0],[0,1,0,1]], [[0,0,2,0,0],[0,0,0,0,1],[2,0,0,3,0],[0,0,3,0,0],[0,1,0,0,0]])]
r = [[_cg.reverse_cuthill_mckee(sps_.csr_matrix(g)).tolist(), _cg.reverse_cuthill_mckee(sps_.csr_matrix(g + g.T), symmetric_mode=True).tolist()] for g in _G]
_B = [np.array(m, dtype=float) for m in ([[1,1,0,0],[1,0,1,0],[0,1,1,1],[0,0,0,1],[0,0,0,0]], [[1,0,0],[1,1,0],[0,1,1],[0,0,1]], [[0,0,1,0,1],[1,0,0,0,0],[0,1,0,1,0]], [[1,1],[1,1]])]
r.append([[int((_cg.maximum_bipartite_matching(sps_.csr_matrix(b), t) >= 0).sum()) for t in ('row', 'column')] for b in _B])
_W = [np.array(m, dtype=float) for m in ([[3,1,0,0],[2,0,5,0],[0,4,1,2],[0,0,0,7]], [[5,2.5,0],[1,0,4.5],[0,3.5,2]], [[1.5,0,0,2.5,9],[0,3,4.25,0,1],[6,0,0,1.75,2]], [[2.5,0],[0,4],[1.5,3.5]])]
for w in _W:
    for mx in (False, True):
        a, b = _cg.min_weight_full_bipartite_matching(sps_.csr_matrix(w), maximize=mx)
        r.append([a.tolist(), b.tolist()])
_Q = sps_.csr_matrix(np.array([[1.0, 0, 2], [0, 3, 0]]))
r.append([sps_.matrix_transpose(_Q).toarray().tolist(), sps_.swapaxes(sps_.csr_array(_Q), 0, 1).toarray().tolist(), sps_.permute_dims(sps_.csr_array(_Q), (1, 0)).toarray().tolist(), sps_.permute_dims(sps_.csr_array(_Q), (0, 1)).toarray().tolist()])""")
case("sx.csr_arrays", f"_m=sps_.csr_matrix({_SN!r}); _c=sps_.csc_matrix({_SN!r}); r=[_m.indptr.tolist(), _m.indices.tolist(), _m.data.tolist(), _c.indptr.tolist(), _c.indices.tolist(), _c.data.tolist(), int(_m.nnz), _m.toarray().tolist()]")
case("sx.coo_duplicates", "_m=sps_.coo_matrix(([1.0, 2.0, 3.0, 4.0, -1.0], ([0, 1, 0, 2, 1], [1, 2, 1, 0, 2])), shape=(3, 3)).tocsr(); r=[_m.indptr.tolist(), _m.indices.tolist(), _m.data.tolist(), _m.toarray().tolist()]")
case("sx.ops", f"_a=sps_.csr_matrix({_SN!r}); _b=sps_.csr_matrix({_SA!r}); _d=np.array({_SB!r}); r=[_a.T.toarray().tolist(), (_a @ np.array({_SV!r})).tolist(), (_a @ _d).tolist(), (_a @ _b).toarray().tolist(), (_a + _b).toarray().tolist(), (_a - _b).toarray().tolist(), _a.multiply(_b).toarray().tolist(), (_a * 2.5).toarray().tolist(), [_a.diagonal(k).tolist() for k in (0, 1, -2, 5)], _a.sum(axis=0).tolist()[0], _a.sum(axis=1).tolist() and np.asarray(_a.sum(axis=1)).ravel().tolist(), float(_a.sum()), (_a.T @ np.array({_SV!r})).tolist()]")
case("sx.constructors", f"_a=sps_.csr_matrix({_SN!r}); r=[sps_.eye(4, 5, k=1).toarray().tolist(), sps_.eye(3).toarray().tolist(), sps_.diags([[1.0, 2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], [0, 1, -1], shape=(3, 3)).toarray().tolist(), sps_.kron(sps_.csr_matrix([[1.0, 2.0], [0.0, 3.0]]), sps_.csr_matrix([[0.0, 1.0], [1.0, 1.0]])).toarray().tolist(), sps_.hstack([_a, sps_.csr_matrix({_SB!r})]).toarray().tolist(), sps_.vstack([_a, sps_.csr_matrix({_SN[:2]!r})]).toarray().tolist(), sps_.tril(_a, k=-1).toarray().tolist(), sps_.triu(_a, k=1).toarray().tolist(), sps_.tril(_a).toarray().tolist()]")
case("sx.spsolve", f"_a=sps_.csc_matrix({_SN!r}); r=[spl.spsolve(_a, np.array({_SV!r})).tolist(), spl.spsolve(sps_.csc_matrix({_SA!r}), np.array({_SV!r})).tolist()]")
case("sx.iterative", f"_s=sps_.csr_matrix({_SA!r}); _n=sps_.csr_matrix({_SN!r}); _b=np.array({_SV!r}); r=[spl.cg(_s, _b, rtol=1e-12, atol=0)[0].tolist(), spl.bicgstab(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.gmres(_n, _b, rtol=1e-12, atol=0, restart=6)[0].tolist(), spl.cg(_s, _b, rtol=1e-12, atol=0)[1], spl.bicgstab(_n, _b, rtol=1e-12, atol=0)[1]]")
_BSP = [[1.0, 2.0, 0.0, 0.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 6.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
case("sx.dia", f"r=[[(lambda d: [d.offsets.tolist(), d.data.tolist(), int(d.nnz), d.toarray().tolist(), d.tocsr().toarray().tolist()])(sps_.dia_matrix(np.array(a))) for a in ({_SA!r}, {_SN!r}, {_SB!r}, {_BSP!r})]]")
case("sx.lil", f"_o=[]\nfor a in ({_SA!r}, {_SN!r}, {_SB!r}, {_BSP!r}):\n    l=sps_.lil_matrix(np.array(a)); _o.append([l.rows.tolist(), l.data.tolist(), int(l.nnz), l.toarray().tolist()])\n_l=sps_.lil_matrix(np.array({_SN!r})); _l[0, 1]=7.5; _l[2, 2]=0.0; _l[5, 0]=-1.0; _l[3, 3]=0.0; _o.append([_l.rows.tolist(), _l.data.tolist(), int(_l.nnz), [float(_l[0, 1]), float(_l[2, 2]), float(_l[5, 5]), float(_l[1, 0])]])\nr=_o")
case("sx.dok", f"_o=[]\nfor a in ({_SA!r}, {_SN!r}, {_SB!r}, {_BSP!r}):\n    k=sps_.dok_matrix(np.array(a)); _o.append([sorted([int(i), int(j), float(v)] for (i, j), v in k.items()), int(k.nnz), k.toarray().tolist()])\n_k=sps_.dok_matrix(np.array({_SN!r})); _k[0, 1]=7.5; _k[2, 2]=0.0; _k[5, 0]=-1.0; _o.append([sorted([int(i), int(j), float(v)] for (i, j), v in _k.items()), int(_k.nnz), [float(_k[0, 1]), float(_k[2, 2]), float(_k[5, 5]), float(_k[1, 0])]])\nr=_o")
case("sx.bsr", f"r=[[(lambda b: [b.indptr.tolist(), b.indices.tolist(), b.data.tolist(), int(b.nnz), b.toarray().tolist()])(sps_.bsr_matrix(np.array(a), blocksize=bs)) for a, bs in (({_SN!r}, (2, 3)), ({_SN!r}, (3, 3)), ({_SA!r}, (1, 1)), ({_SB!r}, (3, 2)), ({_BSP!r}, (2, 2)), ({_BSP!r}, (3, 2)))]]")
_SI = [[(_SA[i][j] - (5.5 if i == j else 0.0)) for j in range(6)] for i in range(6)]
_SLO = [[(_SN[i][j] if j <= i else 0.0) for j in range(6)] for i in range(6)]
case("sx.block", f"_a=sps_.csr_matrix({_SN!r}); _b=sps_.csr_matrix({_SB!r}); _c=sps_.csr_matrix([[1.0, 2.0], [0.0, 3.0]]); r=[sps_.block_diag([_a, _b, _c]).toarray().tolist(), sps_.bmat([[_c, None, _c], [None, _c, None]]).toarray().tolist(), sps_.bmat([[_a, _b]]).toarray().tolist(), sps_.identity(4).toarray().tolist(), sps_.kronsum(_c, sps_.csr_matrix([[0.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 3.0, 4.0]])).toarray().tolist(), sps_.spdiags([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]], [0, 1, -2], 4, 5).toarray().tolist(), sps_.spdiags([[1.0, 2.0, 3.0, 4.0, 5.0]], [2], 4, 5).toarray().tolist()]")
case("sx.find", f"_f=sps_.find(sps_.csr_matrix({_SN!r})); r=sorted([int(a), int(b), float(c)] for a, b, c in zip(*_f))")
case("sx.linalg_misc", f"_a=sps_.csr_matrix({_SN!r}); _s=sps_.csr_matrix({_SA!r}); _l=sps_.csr_matrix({_SLO!r}); _b=np.array({_SV!r}); r=[spl.inv(_a.tocsc()).toarray().tolist(), spl.matrix_power(_a, 0).toarray().tolist(), spl.matrix_power(_a, 1).toarray().tolist(), spl.matrix_power(_a, 5).toarray().tolist(), spl.expm((_s * 0.1).tocsc()).toarray().tolist(), spl.expm_multiply(_s * 0.1, _b).tolist(), spl.expm_multiply(_a * 0.05, _b).tolist(), spl.spsolve_triangular(_l, _b, lower=True).tolist(), spl.spsolve_triangular(_l.T.tocsr(), _b, lower=False).tolist(), [bool(v) for v in spl.is_sptriangular(_l)], [bool(v) for v in spl.is_sptriangular(_l.T.tocsr())], [bool(v) for v in spl.is_sptriangular(_a)], [int(v) for v in spl.spbandwidth(_a)], [int(v) for v in spl.spbandwidth(_l)], [float(spl.norm(_a, o)) for o in ('fro', 1, -1, np.inf, -np.inf)], spl.splu(_a.tocsc()).solve(_b).tolist(), spl.factorized(_a.tocsc())(_b).tolist()]")
case("sx.krylov2", f"_s=sps_.csr_matrix({_SA!r}); _n=sps_.csr_matrix({_SN!r}); _b=np.array({_SV!r}); r=[spl.tfqmr(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.tfqmr(_s, _b, rtol=1e-12, atol=0)[0].tolist(), spl.qmr(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.qmr(_s, _b, rtol=1e-12, atol=0)[0].tolist(), spl.lgmres(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.lgmres(_s, _b, rtol=1e-12, atol=0, inner_m=3, outer_k=2)[0].tolist()]")
case("sx.linearoperator", f"_s=sps_.csr_matrix({_SA!r}); _n=sps_.csr_matrix({_SN!r}); _b=np.array({_SV!r}); _rc = sps_.csr_matrix(np.array([[1.0, 0, 2, 0, 0, 1], [0, 3, 0, 1, 0, 0], [2, 0, 0, 0, 4, 0], [0, 0, 1, 0, 0, 5]]))\n_ls = spl.aslinearoperator(_s); _ln = spl.aslinearoperator(_n); _lr = spl.aslinearoperator(_rc); _ld = spl.aslinearoperator(_n.toarray())\n_X = np.array([[1.0, 0.5], [0, 1], [2, -1], [0.5, 0], [1, 1], [-1, 2]])\n_c = spl.LinearOperator((6, 6), matvec=lambda x: 2.0 * x, rmatvec=lambda x: 2.0 * x)\nr = [list(_ls.shape), _ls.matvec(_b).tolist(), _ln.rmatvec(_b).tolist(), _lr.matvec(_b).tolist(), _lr.rmatvec(np.array([1.0, -1.0, 2.0, 0.5])).tolist(), _ln.matmat(_X).tolist(), _ln.T.matvec(_b).tolist(), (_ls @ _ln).matvec(_b).tolist(), (_ls + _ln).matvec(_b).tolist(), (3.0 * _ls).matvec(_b).tolist(), (_ls @ _c).rmatvec(_b).tolist(), _ld.matvec(_b).tolist(), _ld.rmatvec(_b).tolist(), (_lr @ _ls).matvec(_b).tolist(), list((_lr @ _ls).shape)]")
case("sx.krylov3", f"import scipy.linalg as _sl\n_s=sps_.csr_matrix({_SA!r}); _n=sps_.csr_matrix({_SN!r}); _b=np.array({_SV!r}); _t=sps_.csr_matrix(np.array([[1.0, 2], [3, 4], [5, 6]])); _tb=np.array([1.0, 2, 3])\nr=[spl.lsmr(_t, _tb, atol=1e-14, btol=1e-14)[0].tolist(), spl.lsmr(_t, _tb, damp=0.5, atol=1e-14, btol=1e-14)[0].tolist(), spl.lsmr(_n, _b, atol=1e-14, btol=1e-14)[0].tolist(), spl.gcrotmk(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.gcrotmk(_s, _b, rtol=1e-12, atol=0, m=4, k=2)[0].tolist(), spl.spilu(_n.tocsc(), drop_tol=1e-14, fill_factor=100).solve(_b).tolist(), spl.splu(_n.tocsc()).solve(_b).tolist()]\n_w1, _v1 = spl.lobpcg(_s, np.random.default_rng(0).standard_normal((6, 2)), largest=True, tol=1e-12, maxiter=300); _w2, _v2 = spl.lobpcg(_s, np.random.default_rng(1).standard_normal((6, 3)), largest=False, tol=1e-12, maxiter=300)\nr.append([_w1.tolist(), _w2.tolist()])\nr.append([spl.funm_multiply_krylov(_sl.expm, _s, _b).tolist(), spl.funm_multiply_krylov(_sl.sqrtm, _s, _b).tolist(), spl.funm_multiply_krylov(_sl.expm, _s, _b, t=-0.3).tolist()])\nfor _g, _bc in (((3, 4), 'neumann'), ((3, 4), 'dirichlet'), ((3, 4), 'periodic'), ((3, 3, 4), 'neumann'), ((5,), 'dirichlet'), ((4, 5), 'periodic')):\n    _L = spl.LaplacianNd(_g, boundary_conditions=_bc); r.append([_L.toarray().tolist(), _L.eigenvalues().tolist(), _L.eigenvalues(3).tolist()])")
case("sx.krylov", f"_s=sps_.csr_matrix({_SA!r}); _n=sps_.csr_matrix({_SN!r}); _i=sps_.csr_matrix({_SI!r}); _r=sps_.csr_matrix({_SB!r}); _b=np.array({_SV!r}); r=[spl.bicg(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.bicg(_s, _b, rtol=1e-12, atol=0)[0].tolist(), spl.cgs(_n, _b, rtol=1e-12, atol=0)[0].tolist(), spl.minres(_s, _b, rtol=1e-12)[0].tolist(), spl.minres(_i, _b, rtol=1e-12)[0].tolist(), spl.lsqr(_n, _b, atol=1e-14, btol=1e-14, iter_lim=60)[0].tolist(), spl.lsqr(_r, _b, atol=1e-14, btol=1e-14, iter_lim=60)[0].tolist(), spl.lsqr(_r.T.tocsr(), np.array({_SV[:4]!r}), atol=1e-14, btol=1e-14, iter_lim=60)[0].tolist()]")
_ES = [[(2.0 + 0.3 * i if i == j else (1.0 if abs(i - j) == 1 else (0.5 if abs(i - j) == 5 else 0.0))) for j in range(30)] for i in range(30)]
_SG = [[(((i * 3 + j * 5) % 7) - 3.0) * (1.0 if (i + 2 * j) % 3 else 0.0) for j in range(8)] for i in range(12)]
import scipy.io as sio_
import scipy.sparse as sps2_
def _mmw(a, **kw):
    b = io.BytesIO()
    kw.pop('fn')(b, sps2_.coo_matrix(a) if kw.pop('sparse') else np.array(a), **kw)
    lines = b.getvalue().decode().splitlines()
    return [lines[0], [float(x) for l in lines[2:] for x in l.split()]]
def _mmr(text, fn):
    m = fn(io.BytesIO(text.encode()))
    return (m.toarray() if hasattr(m, 'toarray') else m).tolist()
_MENV.update({"_mmw": _mmw, "_mmr": _mmr})
_MMA = [[0.0, 1.5, 0.0], [2.25, 0.0, -3.0], [0.0, 0.0, 1e-07]]
_MMS = [[2.0, 1.0, 0.0], [1.0, 3.0, 4.0], [0.0, 4.0, 5.0]]
_MMK = [[0.0, -1.0, 2.0], [1.0, 0.0, 3.0], [-2.0, -3.0, 0.0]]
_MMR_ = [[1.0, 2.0], [3.5, 4.0], [5.0, 6.0]]
_HBS = ['Default title                                                           0       \n             4             1             1             2\nRUA                        3             4             6             0\n(40I2)          (40I2)          (3E25.16)           \n 1 3 4 6 7\n 1 3 2 1 3 2\n  1.5000000000000000E+00  4.0000000000000000E+00  3.2500000000000000E+00\n  2.0000000000000000E+00  5.5000000000000000E+00 -1.0000000000000000E+00\n', 'Default title                                                           0       \n             6             1             1             4\nRUA                       12            12            12             0\n(26I3)          (26I3)          (3E25.16)           \n  1  2  3  4  5  6  7  8  9 10 11 12 13\n  1  2  3  4  5  6  7  8  9 10 11 12\n  1.0000000000000000E-03  2.0000000000000000E-03  3.0000000000000001E-03\n  4.0000000000000001E-03  5.0000000000000001E-03  6.0000000000000001E-03\n  7.0000000000000001E-03  8.0000000000000002E-03  9.0000000000000011E-03\n  1.0000000000000000E-02  1.0999999999999999E-02  1.2000000000000000E-02\n', 'Default title                                                           0       \n             3             1             1             1\nRUA                        2             3             2             0\n(40I2)          (40I2)          (3E25.16)           \n 1 2 2 3\n 2 1\n  1.0000000000000000E+10  7.0000000000000000E+00\n']
_ARFF = '% comment\n@RELATION foo\n@ATTRIBUTE width  NUMERIC\n@ATTRIBUTE height REAL\n@ATTRIBUTE color  {red,green,blue}\n@ATTRIBUTE n INTEGER\n@ATTRIBUTE when DATE "yyyy-MM-dd"\n@DATA\n5.0,3.25,blue,1,2020-01-05\n4.5,?,green,2,2021-12-31\n?,1,red,?,2022-03-04\n'
_MMI = ['%%MatrixMarket matrix coordinate real general\n% c\n3 4 5\n1 1 1\n', '%%MatrixMarket matrix array real symmetric\n3 3\n1\n2\n3\n4\n5\n6\n', '%%MatrixMarket matrix coordinate integer symmetric\n%a\n%b\n5 5 2\n1 1 1\n2 1 3\n']
import scipy.io as sio_m

_MATV = {"a": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), "bb": np.array([1, -2, 3], dtype=np.int32), "s": "hello", "c": np.array([1 + 2j, 3 - 1j]), "t": np.array([True, False]), "u8": np.arange(6, dtype=np.uint8).reshape(2, 3), "st": {"x": 1.5, "y": "ab"}, "cl": np.array([np.array([[1.0]]), "zz"], dtype=object), "e": np.zeros((0, 3)), "f32": np.array([[0.5], [2.25]], dtype=np.float32), "i16": np.array([-300, 7], dtype=np.int16), "big": np.arange(40, dtype=np.float64).reshape(5, 8)}
_fx = io.BytesIO(); sio_m.savemat(_fx, _MATV); _fz = io.BytesIO(); sio_m.savemat(_fz, _MATV, do_compression=True)
_here = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(_here, "matlab_fixture.mat"), "wb").write(_fx.getvalue()); open(os.path.join(_here, "matlab_fixture_z.mat"), "wb").write(_fz.getvalue())
def _fl(v):
    if isinstance(v, np.ndarray):
        if v.dtype.names:
            return [x for k in range(v.size) for n in v.dtype.names for x in _fl(v.ravel(order="F")[k][n])]
        if v.dtype == object:
            return [x for e in v.ravel(order="F") for x in _fl(e)]
        if v.dtype.kind == "U":
            return [float(ord(c)) for c in "".join(v.ravel(order="F"))]
        if v.dtype.kind == "c":
            return [float(t) for t in v.ravel(order="F").real] + [float(t) for t in v.ravel(order="F").imag]
        return [float(t) for t in v.ravel(order="F")]
    return [float(v)]
_MENV.update({"sio_m": sio_m, "_fx": _fx, "_fz": _fz, "_fl": _fl, "_MATV": _MATV})
case("io.matlab", "r=[[ [k, _fl(v)] for k, v in sio_m.loadmat(io.BytesIO(b)).items() if not k.startswith('__')] for b in (_fx.getvalue(), _fz.getvalue())]")
case("io.matlab_save", "_b=io.BytesIO(); sio_m.savemat(_b, _MATV); r=[float(t) for t in _b.getvalue()[116:]]")
case("io.matlab_whos", "r=[[list(x[:1]) + [[int(d) for d in x[1]]] + [x[2]] for x in sio_m.whosmat(io.BytesIO(b))] for b in (_fx.getvalue(), _fz.getvalue())]")
case("io.matlab_version", "r=list(sio_m.matlab.matfile_version(io.BytesIO(_fx.getvalue())))")
case("io.matlab_varmats", "r=[[n, len(v.getvalue()), sum(v.getvalue()[128:])] for n, v in sio_m.matlab.varmats_from_mat(io.BytesIO(_fx.getvalue()))]")
case("io.hb_write", "import scipy.sparse as _sps\n_ms=[[[1.5,0,2],[4,5.5,0]], [[0,1e-3,0],[2e10,0,-3.5]], (np.arange(1,41).reshape(5,8)*1.0).tolist(), [[0,0],[0,0.25e-300]]]\nr=[]\nfor _m in _ms:\n    _f=io.StringIO(); sio_m.hb_write(_f, _sps.csc_matrix(np.array(_m,dtype=float))); r.append(_f.getvalue())")
case("sx.csgraph_masked", "import scipy.sparse.csgraph as _cg\nfrom scipy.sparse import csr_array as _ca\n_d=np.array([[0,1,np.inf],[np.nan,0,2],[3,0,0.]])\n_m1=_cg.csgraph_masked_from_dense(_d); _m2=_cg.csgraph_masked_from_dense(_d,null_value=3,nan_null=False,infinity_null=False); _m3=_cg.csgraph_to_masked(_ca(np.array([[0,2.],[1,0]])))\n_c=_cg.csgraph_from_masked(_m1)\nr=[_m1.mask.tolist(), _m2.mask.tolist(), _m3.mask.tolist(), _m3.data.tolist(), _c.toarray().tolist()]")
case("sx.onenormest", "import scipy.sparse.linalg as _sl\nfrom scipy.sparse import csr_array as _ca\nr=[float(_sl.onenormest(_ca(np.array(a)))) for a in ([[1.0,-2,0],[0,3,4],[5,0,-6]], [[0.5,0],[0,0.25]])]")
case("sp.x_pbdn_pbwa", "r=[]\nfor _n,_z in ((2,1.0+0j),(0,0.5+0j),(-1,1.0+0j),(5,-1.5+0j),(4,3.0+0j),(6,0j)):\n    _d,_p=sp.pbdn_seq(_n,_z); r.append([[v.real for v in _d],[v.imag for v in _d],[v.real for v in _p],[v.imag for v in _p]])\nfor _a,_x in ((1.5,.7),(.3,-.5),(-2,3),(5,5),(-5,-5),(0,0),(-4.9,4.9),(5.1,1),(1,-5.1)):\n    r.append([float(t) for t in sp.pbwa(_a,_x)])")
case("sp.x_ellip_harm", "r=[]\nfor _h,_k in ((1.0,3.0),(0.4,2.5)):\n    for _n in range(0,6):\n        for _p in range(1,2*_n+2):\n            r.append([float(sp.ellip_harm(_h,_k,_n,_p,_s)) for _s in (1.7,3.5,6.0)]+[float(sp.ellip_harm_2(_h,_k,_n,_p,_s)) for _s in (1.8,3.5,6.0)]+[float(sp.ellip_normal(_h,_k,_n,_p))])\nr.append([float(sp.ellip_harm(1.0,3.0,2,7,2.0)), float(sp.ellip_harm(1.0,3.0,2,0,2.0)), float(sp.ellip_harm(1.0,3.0,2,3,1.2))])")
case("sp.x_mathieu_radial", "r=[]\nfor _f in (sp.mathieu_modcem1, sp.mathieu_modcem2, sp.mathieu_modsem1, sp.mathieu_modsem2):\n    for _m,_q in ((0,1.0),(1,1.0),(2,3.0),(3,2.0),(4,5.0),(5,0.7),(6,10.0)):\n        r.append([float(t) for _x in (0.0,0.3,1.0,-0.6) for t in _f(_m,_q,_x)])\n    r.append([float(t) for t in _f(-1,1.0,0.5)+_f(1.5,1.0,0.5)+_f(2,-1.0,0.5)+_f(2,0.0,0.5)])")
case("sp.x_spheroidal_ang", "r=[]\nfor _m,_n,_c in ((0,0,1.0),(0,2,2.0),(1,3,3.0),(2,4,1.5),(1,2,2.0),(0,1,2.0),(3,5,4.0),(0,6,8.0)):\n    for _x in (-0.7,-0.2,0.0,0.4,0.85):\n        _a=sp.pro_ang1(_m,_n,_c,_x); _b=sp.obl_ang1(_m,_n,_c,_x); _ca=sp.pro_ang1_cv(_m,_n,_c,sp.pro_cv(_m,_n,_c),_x); _cb=sp.obl_ang1_cv(_m,_n,_c,sp.obl_cv(_m,_n,_c),_x)\n        r.append([float(t) for t in _a+_b+_ca+_cb])\nr.append([float(t) for t in sp.pro_ang1(0,2,1.0,1.0)+sp.pro_ang1(0,2,1.0,1.5)+sp.pro_ang1(3,2,1.0,0.3)+sp.obl_ang1(-1,2,1.0,0.3)])")
case("sp.x_spheroidal_rad1", "r=[]\nfor _m,_n,_c in ((0,0,1.0),(0,2,2.0),(1,3,3.0),(2,4,1.5),(1,2,2.0),(0,1,2.0),(3,5,4.0),(0,6,8.0)):\n    for _x in (1.05,1.3,2.0,4.5):\n        _a=sp.pro_rad1(_m,_n,_c,_x); _ca=sp.pro_rad1_cv(_m,_n,_c,sp.pro_cv(_m,_n,_c),_x)\n        r.append([float(t) for t in _a+_ca])\n    for _x in (0.1,0.5,1.2,3.0):\n        _b=sp.obl_rad1(_m,_n,_c,_x); _cb=sp.obl_rad1_cv(_m,_n,_c,sp.obl_cv(_m,_n,_c),_x)\n        r.append([float(t) for t in _b+_cb])\nr.append([float(t) for t in sp.pro_rad1(0,2,1.0,1.0)+sp.pro_rad1(0,2,1.0,0.5)+sp.obl_rad1(0,2,1.0,-0.5)+sp.pro_rad1(3,2,1.0,1.5)+sp.pro_rad1(0,2,0.0,1.5)+sp.obl_rad1(0,2,1.0,0.0)])")
case("sp.x_spheroidal_rad2", "r=[]\nfor _m,_n,_c in ((0,0,1.0),(0,2,2.0),(1,3,3.0),(2,4,1.5),(1,2,2.0),(0,1,2.0),(3,5,4.0),(0,6,8.0)):\n    for _x in (3.0,4.5,8.0):\n        _a=sp.pro_rad2(_m,_n,_c,_x); _ca=sp.pro_rad2_cv(_m,_n,_c,sp.pro_cv(_m,_n,_c),_x); _b=sp.obl_rad2(_m,_n,_c,_x); _cb=sp.obl_rad2_cv(_m,_n,_c,sp.obl_cv(_m,_n,_c),_x)\n        r.append([float(t) for t in _a+_ca+_b+_cb])")
case("sp.x_spheroidal_cv", "r=[]\nfor _m,_n,_c in ((0,0,1.0),(0,1,2.0),(1,3,3.0),(2,2,0.5),(2,6,5.0),(0,4,10.0),(3,9,7.5),(1,1,0.0),(2,2,100.0),(0,12,20.0)):\n    r.append([float(sp.pro_cv(_m,_n,_c)), float(sp.obl_cv(_m,_n,_c)), sp.pro_cv_seq(_m,_n,_c).tolist(), sp.obl_cv_seq(_m,_n,_c).tolist()])\nr.append([float(sp.pro_cv(3,2,1.0)), float(sp.obl_cv(3,2,1.0)), sp.pro_cv_seq(3,2,1.0).tolist()])")
case("sp.x_pbd", "_pts=[(1.5,0.7),(2.3,-1.2),(0.4,2.5),(-0.6,1.1),(3.0,0.9),(2.0,-0.5),(0.0,1.3),(5.5,3.0),(-1.5,-2.0)]\nr=[[float(t) for t in sp.pbdv(v,x)] for v,x in _pts]+[[float(t) for t in sp.pbvv(v,x)] for v,x in _pts if v!=int(v)]+[[float(t) for t in sp.pbvv(v,x)] for v,x in ((2.0,0.5),(1.0,-0.7),(0.0,1.1))]+[[a.tolist() for a in sp.pbdv_seq(3.4,1.2)], [a.tolist() for a in sp.pbvv_seq(2.5,0.8)], [a.tolist() for a in sp.pbdv_seq(2.0,-0.4)]]")
case("sp.x_mathieu", "r=[[float(sp.mathieu_a(m, q)) for m, q in [(0,1.5),(1,1.5),(2,1.5),(3,0.7),(4,3.0),(5,10.0),(6,-2.0),(3,-1.0),(0,0.0),(2,25.0)]], [float(sp.mathieu_b(m, q)) for m, q in [(1,1.5),(2,1.5),(3,2.5),(4,0.5),(5,10.0),(2,-1.0),(1,-1.0),(0,1.0),(-1,1.0)]]]")
case("nd.cdt_vectorized", "_a=np.array([[1,1,1,1],[1,1,0,1],[1,1,1,1],[0,1,1,1]]); _b=np.arange(20.).reshape(4,5)**1.3\nr=[ndi.distance_transform_cdt(_a).tolist(), ndi.distance_transform_cdt(_a, metric='taxicab').tolist(), ndi.distance_transform_cdt(np.ones((3,3))).tolist(), ndi.vectorized_filter(_b, np.median, size=3, mode='reflect').tolist(), ndi.vectorized_filter(_b, np.max, size=(2,3), mode='constant', cval=1.0).tolist()]")
import scipy.sparse as _sps_n
_nz = _sps_n.csr_array(np.array([[1.0, 0, 2], [0, 0, 3], [4.5, 0, 0], [0, -1.0, 0]]))
for _c, _fn in ((False, "sparse_fixture.npz"), (True, "sparse_fixture_z.npz")):
    _sps_n.save_npz(os.path.join(_here, _fn), _nz, compressed=_c)
case("sx.npz", "_rt=lambda c: (lambda b: (_sps_n.save_npz(b, _nz, compressed=c), _sps_n.load_npz(io.BytesIO(b.getvalue())).toarray().tolist())[1])(io.BytesIO()); r=[_nz.toarray().tolist(), _sps_n.load_npz(os.path.join(_here, 'sparse_fixture.npz')).toarray().tolist(), _sps_n.load_npz(os.path.join(_here, 'sparse_fixture_z.npz')).toarray().tolist(), _rt(False), _rt(True)]")
_MENV.update({"_nz": _nz, "_here": _here, "_sps_n": _sps_n, "os": os})
case("st.t_rv_histogram", "_r=st.rv_histogram((np.array([1.0,2.0,3.0,2.0]),np.array([0.0,2.0,3.0,5.0,8.0])), density=False); _u=st.rv_histogram((np.array([2.0,3.0,0.0,2.0]),np.array([0.0,2.5,5.0,7.5,10.0]))); _xs=[-1.0,0.0,0.5,2.0,2.5,4.0,6.0,8.0,9.0]; _qs=[0.0,0.1,0.5,0.9,1.0]\nr=[[float(_r.pdf(x)) for x in _xs],[float(_r.cdf(x)) for x in _xs],[float(_r.ppf(q)) for q in _qs],[float(v) for v in _r.stats(moments='mvsk')],float(_r.entropy()),[float(_u.pdf(x)) for x in _xs],[float(_u.cdf(x)) for x in _xs],[float(_u.ppf(q)) for q in _qs],float(_u.mean()),float(_u.std())]")
case("sp.x_mathieu_fun", "_c=[(0,1.5,30),(1,1.5,30),(2,0.7,75),(3,2.5,20),(4,3.0,110),(5,0.4,200),(2,-1.0,40),(1,-1.5,10),(3,-0.5,300),(0,0.0,45),(6,8.0,15)]\n_s=[(1,1.5,30),(2,1.5,60),(3,2.5,20),(4,0.5,100),(2,-1.0,35),(1,-1.5,50),(5,6.0,70)]\nr=[[[float(t) for t in sp.mathieu_cem(m,q,x)] for m,q,x in _c],[[float(t) for t in sp.mathieu_sem(m,q,x)] for m,q,x in _s]]")
case("sg.x_splines1d", "import scipy.signal as _sg\n_sigs=[[1.0],[2.0,-1.0],[1.0,3.0,2.0,5.0,4.0],[0.5,1.5,-0.5,2.0,3.5,1.0,-1.0,0.0,2.5,4.0,3.0,1.0]]\n_x=[-1.5,-0.2,0.0,0.4,1.0,1.7,2.5,3.0,4.2,6.0,13.0]\nr=[[ _sg.cspline1d(np.array(s)).tolist() for s in _sigs],[_sg.qspline1d(np.array(s)).tolist() for s in _sigs],[_sg.cspline1d(np.array(s), l).tolist() for s in _sigs[2:] for l in (0.3, 2.0)],[_sg.cspline1d_eval(_sg.cspline1d(np.array(s)), np.array(_x)).tolist() for s in _sigs[2:]],[_sg.qspline1d_eval(_sg.qspline1d(np.array(s)), np.array(_x), dx=0.5, x0=-1.0).tolist() for s in _sigs[2:]]]")
case("it.ode_class", "_f=lambda t, y: [y[1], -y[0]]\n_ts=(1.0, 2.5, 4.0, 10.0)\n_o=si.ode(_f).set_integrator('dopri5', rtol=1e-11, atol=1e-12).set_initial_value([1.0, 0.0], 0.0)\n_a=[_o.integrate(t).tolist() for t in _ts]\n_o=si.ode(_f).set_integrator('dop853', rtol=1e-12, atol=1e-13).set_initial_value([0.5, 1.0], 2.0)\n_b=[_o.integrate(t).tolist() for t in (1.0, 0.0, -1.5)]\n_c=si.complex_ode(lambda t, y: [1j * y[0], -2j * y[1]]).set_integrator('dopri5', rtol=1e-11, atol=1e-12).set_initial_value([1.0, 1.0 + 1.0j], 0.0)\n_d=[[[z.real, z.imag] for z in _c.integrate(t)] for t in (0.5, 1.0, 3.0)]\nr=[_a, _b, _d, bool(_o.successful())]")
case("st.t_randmat", "_g=lambda: np.random.default_rng(20240607)\n_o=st.ortho_group.rvs(4, random_state=_g()); _o2=st.ortho_group.rvs(3, size=2, random_state=_g()); _so=st.special_ortho_group.rvs(3, size=2, random_state=_g()); _u=st.unitary_group.rvs(3, random_state=_g()); _u2=st.unitary_group.rvs(2, size=2, random_state=_g()); _d=st.uniform_direction.rvs(4, size=3, random_state=_g()); _rc=st.random_correlation.rvs([0.5, 0.8, 1.2, 1.5], random_state=_g()); _cc=lambda a: [[float(z.real), float(z.imag)] for z in np.asarray(a).ravel()]\nr=[_o.tolist(), _o2.tolist(), _so.tolist(), _cc(_u), _cc(_u2), _d.tolist(), _rc.tolist()]")
import scipy.stats.qmc as _qmc
_MENV["_qmc"] = _qmc
case("st.t_qmc_engines", "_lh=_qmc.LatinHypercube(3, rng=777); _a=_lh.random(5).tolist(); _b=_lh.random(2).tolist(); _lh.reset(); _c=_lh.random(3).tolist(); _d=_qmc.LatinHypercube(2, scramble=False, rng=5).random(4).tolist()\n_so=_qmc.Sobol(3, scramble=False); _e=_so.random(8).tolist(); _so2=_qmc.Sobol(5, scramble=False, bits=12); _so2.fast_forward(3); _f=_so2.random(4).tolist()\n_sc=_qmc.Sobol(4, rng=99); _g=_sc.random(4).tolist(); _h=_sc.random(4).tolist(); _sc.reset(); _i=_sc.random_base2(2).tolist()\n_sd=_qmc.Sobol(30, rng=3).random(2).tolist()\n_pd=_qmc.PoissonDisk(2, radius=0.15, rng=21); _j=_pd.random(6).tolist(); _k=_pd.random(5).tolist(); _l=_qmc.PoissonDisk(2, radius=0.2, hypersphere='surface', rng=8).fill_space().tolist(); _m=_qmc.PoissonDisk(3, radius=0.3, ncandidates=10, rng=4).fill_space().tolist()\n_mn=_qmc.MultinomialQMC([0.2, 0.3, 0.5], 16, engine=_qmc.Sobol(1, rng=12)).random(3).tolist()\n_mv=_qmc.MultivariateNormalQMC([1.0, -1.0], [[2.0, 0.5], [0.5, 1.0]], engine=_qmc.Sobol(2, rng=6)).random(4).tolist(); _mv2=_qmc.MultivariateNormalQMC([0.0, 1.0, 2.0], inv_transform=False, engine=_qmc.Sobol(4, rng=2)).random(3).tolist()\nr=[_a, _b, _c, _d, _e, _f, _g, _h, _i, _sd, _j, _k, _l, _m, _mn, _mv, _mv2]")
case("sx.random", "_r=lambda: np.random.default_rng(5)\n_a=sps_.random_array((4,5),density=0.3,rng=_r()); _b=sps_.random(7,3,density=0.5,rng=_r()); _c=sps_.rand(6,6,density=0.25,rng=_r()); _d=sps_.random_array((3,4),density=0.0,rng=_r())\nr=[[_x.coords[0].tolist(), _x.coords[1].tolist(), _x.data.tolist()] for _x in (_a,)]+[[_x.row.tolist(), _x.col.tolist(), _x.data.tolist()] for _x in (_b,_c)]+[[_d.coords[0].tolist(), _d.coords[1].tolist(), _d.data.tolist()]]")
case("st.t_resampling", "_x=[1.2,3.4,2.2,5.1,4.4,3.9,2.8]; _y=[2.5,6.1,4.9,5.5,7.2,6.6]; _sa=lambda a,b,axis: np.mean(a,axis=axis)-np.mean(b,axis=axis)\n_g=lambda: np.random.default_rng(31)\n_p1=st.permutation_test((_x[:4], _y[:4]), _sa, alternative='two-sided', rng=_g())\n_p2=st.permutation_test((_x, _y), _sa, n_resamples=500, alternative='greater', rng=_g())\n_p3=st.permutation_test((_x[:3], _y[:3], [0.5, 1.5, 2.5]), lambda a,b,c,axis: np.var(np.stack([np.mean(a,axis=axis),np.mean(b,axis=axis),np.mean(c,axis=axis)]),axis=0), alternative='less', rng=_g())\n_b1=st.bws_test([1,2,3,4,6,7,8],[5,9,10,11,12,13,14]); _b2=st.bws_test(_x,_y,alternative='less',method=st.PermutationMethod(n_resamples=300, rng=_g())); _b3=st.bws_test(_x,_y,alternative='greater',method=st.PermutationMethod(n_resamples=300, rng=_g()))\n_rg=_g(); _mc=st.monte_carlo_test(_x, lambda size: _rg.normal(3.0, 1.5, size=size), lambda a,axis: np.mean(a,axis=axis), n_resamples=400, alternative='two-sided')\n_rg=_g(); _mc2=st.monte_carlo_test((_x,_y), (lambda size: _rg.normal(size=size), lambda size: _rg.exponential(size=size)), _sa, n_resamples=300, alternative='greater')\n_bs=[st.bootstrap((_x,), lambda a,axis: np.mean(a,axis=axis), n_resamples=300, method=m, rng=_g()) for m in ('BCa','percentile','basic')]\n_bs2=st.bootstrap((_x,_y), _sa, n_resamples=200, method='BCa', rng=_g(), alternative='less'); _bs3=st.bootstrap((_x[:6],_y), lambda a,b,axis: np.corrcoef(a,b[..., :6])[0,1] if False else np.mean(a,axis=axis)*np.mean(b,axis=axis), n_resamples=150, rng=_g(), confidence_level=0.9)\n_bp=st.bootstrap((_x[:6], _y), lambda a,b,axis: np.median(a-b,axis=axis) if False else np.mean(a*b,axis=axis), n_resamples=120, paired=True, method='percentile', rng=_g())\n_pt=lambda t: [float(t.statistic), float(t.pvalue), sorted(float(v) for v in np.ravel(t.null_distribution))]\n_bt=lambda t: [float(t.confidence_interval.low), float(t.confidence_interval.high), float(t.standard_error), [float(v) for v in t.bootstrap_distribution[:5]]]\nr=[_pt(_p1),_pt(_p2),_pt(_p3),_pt(_b1),_pt(_b2),_pt(_b3),_pt(_mc),_pt(_mc2)]+[_bt(t) for t in _bs]+[_bt(_bs2),_bt(_bs3),_bt(_bp)]")
case("st.t_sobol_indices", "_f=lambda x: np.stack([np.sin(x[0]) + 7*np.sin(x[1])**2 + 0.1*x[2]**4*np.sin(x[0]), x[0]*x[1] + x[2]])\n_d=[st.uniform(loc=-np.pi, scale=2*np.pi)]*3\n_a=st.sobol_indices(func=_f, n=2**8, dists=_d, rng=17)\n_g=lambda x: x[0]*2 + x[1]*x[2]**2\n_b=st.sobol_indices(func=_g, n=2**7, dists=[st.norm(), st.uniform(0, 2), st.expon()], rng=5)\nr=[np.atleast_2d(_a.first_order).tolist(), np.atleast_2d(_a.total_order).tolist(), _b.first_order.tolist(), _b.total_order.tolist()]")
case("st.t_censored", "_inf=float('inf')\n_d=st.CensoredData(uncensored=[1,2,3],left=[0.5],right=[4,5],interval=[[1,2],[3,3],[2.5,6],[-_inf,7],[8,_inf]])\n_a=st.CensoredData.left_censored([1,2,3,4],[True,False,False,True]); _b=st.CensoredData.right_censored([1,2,3,4],[True,False,False,True]); _c=st.CensoredData.interval_censored([1,2,3,-_inf],[1,3,3.5,9])\n_p=lambda x: [x._uncensored.tolist(), x._left.tolist(), x._right.tolist(), x._interval.tolist()]\nr=[_p(_d), len(_d), _d.num_censored(), _d._uncensor().tolist(), _p(_a), _p(_b), _p(_c), _p(_d._supported(1.0, 5.5)), _p(_d - 1.5), _p(_d / 2)]")
case("st.t_covariance", "_x=np.array([[1.0,2.0,3.0],[0.5,-1.0,2.5],[2.0,0.0,-1.0]]); _L=np.array([[2.0,0,0],[0.5,1.5,0],[-0.3,0.4,1.2]]); _w=np.array([3.0,0.0,1.5]); _V=np.array([[0.6,0.8,0],[-0.8,0.6,0],[0,0,1.0]])\n_cs=[st.Covariance.from_diagonal([4.0,0.0,2.25]), st.Covariance.from_cholesky(_L), st.Covariance.from_eigendecomposition((_w,_V))]\nr=[[c.covariance.tolist(), float(c.log_pdet), int(c.rank), c.whiten(_x).tolist(), c.colorize(_x).tolist(), list(c.shape)] for c in _cs]")
import scipy.stats.sampling as _smp
_MENV["_smp"] = _smp
case("st.t_sampling", "from math import erf, exp, sqrt, pi\nclass _D:\n    def pdf(self, x): return exp(-0.5*x*x)/sqrt(2*pi)\n    def cdf(self, x): return 0.5*(1+erf(x/sqrt(2)))\n_h=_smp.NumericalInverseHermite(_D(), domain=(-8.0, 8.0), u_resolution=1e-12)\n_g=_smp.DiscreteGuideTable([0.1, 0.25, 0.05, 0.4, 0.2])\n_ru=_smp.RatioUniforms(lambda x: np.exp(-0.5*x*x), umax=1.0, vmin=-0.86, vmax=0.86, random_state=np.random.default_rng(11))\n_us=[0.01, 0.1, 0.3, 0.5, 0.77, 0.9, 0.99]\nr=[[float(_h.ppf(u)) for u in _us], [int(_g.ppf(u)) for u in [0.0, 0.05, 0.1, 0.11, 0.35, 0.4, 0.41, 0.8, 0.81, 0.999, 1.0]], _ru.rvs(size=10).tolist()]")
case("ft.fftpack_convolve", "from scipy.fftpack import convolve as _cv\ndef _kf(k): return float(k)**1.5/3+0.1\n_xs=[np.array([1.,2,-1,0.5,3,2,-2,1]), np.array([0.5,1.5,-2,3,1,-1,2])]\nr=[]\nfor _x in _xs:\n    for _d in (0,1,2,3,4):\n        _om=_cv.init_convolution_kernel(len(_x),_kf,_d); r.append([_om.tolist(), _cv.convolve(_x,_om).tolist(), _cv.convolve(_x,_om,swap_real_imag=1).tolist(), _cv.convolve_z(_x,_om,_om[::-1]*0.3+0.1).tolist()])\nr.append(_cv.init_convolution_kernel(8,_kf,0,zero_nyquist=1).tolist())")
case("sg.x_symiir1", "import scipy.signal as _sg\n_x=np.random.default_rng(1).normal(size=60)\nr=[_sg.symiirorder1(_x, c0, z).tolist() for c0, z in ((0.7, 0.4), (1.0, -0.6), (0.3, 0.0))]+[_sg.symiirorder1(_x[:38], 0.5, 0.5).tolist(), _sg.symiirorder1(_x, 0.5, -0.55).tolist()]")
case("sg.x_symiir1_short", "import scipy.signal as _sg\nr=_sg.symiirorder1(np.arange(8.0), 0.7, 0.4).tolist()")
case("sg.x_symiir1_edge", "import scipy.signal as _sg\n_x=np.random.default_rng(2).normal(size=80)\nr=[]\nfor n,z in ((37,0.5),(38,0.5),(72,-0.7),(73,-0.7),(1,0.0)):\n    try: r.append(_sg.symiirorder1(_x[:n],0.5,z).tolist())\n    except ValueError: r.append('ValueError')")
case("sg.x_symiir1_bad", "import scipy.signal as _sg\nr=_sg.symiirorder1(np.arange(80.0), 0.7, 1.5).tolist()")
case("sp.x_sph_harm_all", "r=[[[ [float(z.real), float(z.imag)] for z in row] for row in sp.sph_harm_y_all(n, m, th, ph)] for n, m, th, ph in ((2, 2, 0.7, 0.3), (3, 1, 1.2, -2.0), (1, 3, 2.5, 4.0), (0, 0, 0.1, 0.2))]")
case("sp.x_czeros", "def _cz(a): return [[float(z.real), float(z.imag)] for z in a]\nr=[_cz(sp.erf_zeros(12)), _cz(sp.fresnelc_zeros(12)), _cz(sp.fresnels_zeros(12)), [_cz(a) for a in sp.fresnel_zeros(5)]]")
case("sp.y_it2struve0", "r=[float(sp.it2struve0(x)) for x in (0.0, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0, 29.0, 31.0, 40.0, -0.9, -4.0)]")
case("op.x_inverse_jacobian", "from scipy.optimize import InverseJacobian as _IJ\nfrom scipy.optimize._nonlin import Jacobian as _J\nclass _MyJ(_J):\n    def __init__(self): self.A=np.array([[2.0,1.0],[0.5,3.0]]); self.shape=(2,2); self.dtype=float\n    def matvec(self, v): return self.A@v\n    def solve(self, v): return np.linalg.solve(self.A, v)\n_ij=_IJ(_MyJ())\nr=[_ij.matvec(np.array([1.0,2.0])).tolist(), list(_ij.shape)]")
case("st.t_vmf", "_g=lambda: np.random.default_rng(77)\n_m2=np.array([0.6,0.8]); _m3=np.array([0.0,0.6,0.8]); _m4=np.array([0.5,0.5,0.5,0.5]); _m5=np.array([-0.2,0.4,0.0,0.8,np.sqrt(1-0.04-0.16-0.64)])\nr=[st.vonmises_fisher.rvs(_m2, 3.0, size=4, random_state=_g()).tolist(), st.vonmises_fisher.rvs(_m3, 2.5, size=4, random_state=_g()).tolist(), st.vonmises_fisher.rvs(_m4, 8.0, size=4, random_state=_g()).tolist(), st.vonmises_fisher.rvs(_m5, 0.7, size=3, random_state=_g()).tolist(), st.vonmises_fisher.rvs(np.array([-1.0,0,0,0]), 20.0, size=2, random_state=_g()).tolist()]")
case("rot.rigid", "from scipy.spatial.transform import RigidTransform as _T, Rotation as _R\n_a=_T.from_components([1,2,3], _R.from_euler('xyz',[10,20,30],degrees=True)); _b=_T.from_components([-0.5,0.25,2], _R.from_euler('zyx',[-40,5,100],degrees=True)); _c=_T.from_translation([0.1,0.2,0.3]); _d=_T.from_rotation(_R.from_rotvec([0.0,0.0,np.pi]))\n_pt=[1.0,-2.0,0.5]\nr=[_a.as_matrix().tolist(), _a.apply(_pt).tolist(), _a.inv().as_matrix().tolist(), (_a*_b).as_matrix().tolist(), _a.as_exp_coords().tolist(), _T.from_exp_coords([0.1,0.2,0.3,1,2,3]).as_matrix().tolist(), _a.as_dual_quat().tolist(), _T.from_dual_quat(_b.as_dual_quat()).as_matrix().tolist(), (_a**0.5).as_matrix().tolist(), (_b**-1.5).as_matrix().tolist(), _c.as_matrix().tolist(), _d.as_exp_coords().tolist(), _T.from_matrix(_a.as_matrix()).as_matrix().tolist(), _T.identity().as_matrix().tolist(), _d.as_dual_quat().tolist()]")
case("rot.spline", "from scipy.spatial.transform import RotationSpline as _RS, Rotation as _R\n_t=[0.0,1.0,2.5,3.0,5.0]; _rs=_R.from_euler('xyz',[[0,0,0],[30,10,-20],[80,-40,15],[100,60,70],[10,170,-120]],degrees=True)\n_sp=_RS(_t,_rs); _sp2=_RS([0.0,2.0],_rs[:2]); _sp3=_RS([0,1,3],_rs[[0,2,4]])\n_ts=[0.0,0.4,1.0,1.7,2.5,2.9,4.0,5.0,5.5,-0.5]\nr=[[_sp(x).as_quat().tolist() for x in _ts],[_sp(x,1).tolist() for x in _ts],[_sp(x,2).tolist() for x in _ts],[_sp2(x).as_quat().tolist() for x in (0.0,0.5,2.0,3.0)],[_sp2(x,1).tolist() for x in (0.5,1.5)],[_sp3(x).as_quat().tolist() for x in (0.0,0.7,2.0,3.0)],[_sp3(x,2).tolist() for x in (0.7,2.0)]]")
case("st.t_newdist", "X=st.Normal(mu=1.0,sigma=2.0); xs=np.array([-2.,0.3,1.,2.5,4.]); ps=[0.1,0.5,0.9]\nA=abs(X); E=st.exp(X); L=st.log(E); T=st.truncate(X,lb=-1.0,ub=3.0); O=st.order_statistic(X,r=2,n=5); M=st.Mixture([st.Normal(mu=0.0,sigma=1.0),st.Normal(mu=3.0,sigma=0.5)],weights=[0.3,0.7]); B=st.Binomial(n=10,p=0.3); G=st.make_distribution(st.gamma)(a=2.5) if False else None\nf=lambda a: [float(v) for v in np.atleast_1d(a)]\ndef rep(D, pts, discrete=False):\n    return [f((D.pmf if discrete else D.pdf)(pts)), f(D.cdf(pts)), f(D.icdf(ps)), float(D.mean()), float(D.variance()), [float(v) for v in D.support()], float(D.entropy())]\nr=[rep(X,xs), rep(A,[0.5,1.,3.]), rep(E,[0.5,1.,3.]), rep(L,[0.5,1.,3.]), rep(T,[-1.5,0.,2.9]), rep(O,[0.3,1.,2.]), rep(M,[0.,2.,3.]), rep(B,[0,3,10],True)]")
case("sg.x_spline2d", "import scipy.signal as _sg\n_g=np.random.default_rng(3)\n_a=_g.normal(size=(14,16)); _b=_g.normal(size=(22,12))\nr=[_sg.cspline2d(_a).tolist(), _sg.cspline2d(_b, 0.001).tolist(), _sg.qspline2d(_a).tolist(), _sg.qspline2d(_b, -1.0).tolist(), _sg.cspline2d(_a, 0.0, 1e-4).tolist()]")
case("sg.x_spline2d_short", "import scipy.signal as _sg\nr=_sg.cspline2d(np.random.default_rng(3).normal(size=(6,7))).tolist()")
case("ip.nd_splines", "import scipy.interpolate as _ip\nt=(np.array([0,0,0,0,1,2,3,3,3,3.]),np.array([0,0,0,1,2,2,2.]))\nc=np.arange(6*4,dtype=float).reshape(6,4)*0.1+np.sin(np.arange(24)).reshape(6,4)\nb=_ip.NdBSpline(t,c,(3,2))\npts=[[0.5,0.3],[2.5,1.7],[1.0,1.0],[3.0,2.0],[0.0,0.0],[3.5,2.5],[-0.5,1.0]]\ncp=np.arange(3*2*2*3,dtype=float).reshape(3,2,2,3)*0.3-1.0\np=_ip.NdPPoly(cp,[np.array([0,1,2.]),np.array([0,1,3,4.])])\nq=_ip.NdPPoly(cp,[np.array([0,1,2.]),np.array([0,1,3,4.])],extrapolate=False)\nppts=[[0.5,0.3],[1.5,3.2],[2.0,4.0],[0.0,0.0],[2.5,1.0],[-1.0,5.0]]\nr=[b(pts).tolist(), b(pts,nu=(1,0)).tolist(), b(pts,nu=(0,2)).tolist(), b(pts,nu=(2,1)).tolist(), p(ppts).tolist(), p(ppts,nu=(1,0)).tolist(), p(ppts,nu=(1,1)).tolist(), p(ppts,nu=(0,1)).tolist(), q(ppts).tolist()]")
case("op.x_milp", "from scipy.optimize import milp as _milp, LinearConstraint as _LC, Bounds as _B\ndef _run(c, integ, A, lb, ub, bnds=None):\n    r=_milp(c, integrality=integ, constraints=_LC(np.array(A,dtype=float), lb, ub), bounds=bnds)\n    return [int(r.status), None if r.x is None else r.x.tolist(), None if r.x is None else float(r.fun)]\nr=[_run([-1,-1.5],[1,1],[[-1,1],[8,2]],[-np.inf,-np.inf],[1,19]), _run([-8,-5,-3],[1,1,0],[[1,1,1],[3,2,0]],[-np.inf,-np.inf],[6.5,12.5]), _run([3,2],[1,0],[[1,1],[1,-1]],[2.5,-1],[np.inf,4]), _run([-1,-2],[1,1],[[1,1]],[-np.inf],[2.5],_B([0,0],[3,3])), _run([1,1],[1,1],[[2,2]],[3],[3]), _run([-1],[0],[[1]],[-np.inf],[np.inf]), _run([2,3,4],[1,1,1],[[3,2,1],[2,5,3]],[10,15],[np.inf,np.inf])]")
case("op.x_qap", "from scipy.optimize import quadratic_assignment as _qa\n_g=np.random.default_rng(9)\n_A=_g.integers(0,6,size=(8,8)).astype(float); _A=_A+_A.T; _B=_g.integers(0,6,size=(8,8)).astype(float); _B=_B+_B.T\n_o=lambda r: [r.col_ind.tolist(), float(r.fun), int(r.nit)]\nr=[_o(_qa(_A,_B)), _o(_qa(_A,_B,options={'maximize':True})), _o(_qa(_A,_B,options={'partial_match':np.array([[0,3],[4,1]])})), _o(_qa(_A,_B,options={'P0':'randomized','rng':np.random.default_rng(5)})), _o(_qa(_A,_B,options={'tol':1e-6,'maxiter':100})), _o(_qa(_A,_B,method='2opt',options={'rng':np.random.default_rng(2)})), _o(_qa(_A,_B,method='2opt',options={'rng':np.random.default_rng(3),'maximize':True,'partial_match':np.array([[1,1]]),'partial_guess':np.array([[0,5],[2,2]])}))]")
case("sg.x_find_peaks_cwt", "import scipy.signal as _sg\n_t=np.arange(0,400)\n_g=np.random.default_rng(4)\n_x=np.sin(_t/9.0)+0.6*np.sin(_t/23.0+1)+0.25*_g.normal(size=400)\n_y=np.exp(-((_t-100)/6.0)**2)+0.7*np.exp(-((_t-210)/10.0)**2)+0.5*np.exp(-((_t-330)/4.0)**2)+0.05*_g.normal(size=400)\nr=[_sg.find_peaks_cwt(_x, np.arange(1,10)).tolist(), _sg.find_peaks_cwt(_y, np.arange(1,12)).tolist(), _sg.find_peaks_cwt(_y, np.arange(2,15), min_snr=2.0, noise_perc=20).tolist(), _sg.find_peaks_cwt(_y, [3,5,8], gap_thresh=2, min_length=2, window_size=40).tolist(), _sg.find_peaks_cwt(np.zeros(50), np.arange(1,5)).tolist()]")
case("io.netcdf", "from scipy.io import netcdf_file as _nc\ndef _mk(version, two_rec=False):\n    f=io.BytesIO(); n=_nc(f,'w',version=version,mmap=False)\n    n.history='test file'; n.version_x=np.array([1,2],dtype='i')\n    n.createDimension('t',None); n.createDimension('x',3); n.createDimension('y',2)\n    v=n.createVariable('a','d',('y','x')); v[:]=np.arange(6.0).reshape(2,3); v.units='m'; v.scale=np.float32(2.5)\n    w=n.createVariable('b','i',('x',)); w[:]=[1,2,3]\n    c=n.createVariable('s','c',('x',)); c[:]=np.array([b'a',b'b',b'c'])\n    r=n.createVariable('r','f',('t','x')); r[:]=np.arange(6,dtype='f').reshape(2,3)\n    if two_rec:\n        q=n.createVariable('q','h',('t',)); q[:]=[7,8]\n    h=n.createVariable('h','h',('x',)); h[:]=[1,2,3]\n    n.flush(); b=f.getvalue(); n.close(); return b\ndef _rd(b):\n    m=_nc(io.BytesIO(b),'r',mmap=False)\n    return [[[k, -1 if v is None else v] for k, v in m.dimensions.items()], [[k, m.variables[k].typecode(), list(m.variables[k].dimensions), [float(t) for t in np.ravel(m.variables[k][:].view(np.uint8) if m.variables[k].typecode()=='c' else m.variables[k][:])]] for k in m.variables]]\n_b1=_mk(1); _b2=_mk(2); _b3=_mk(1, True)\nr=[[float(t) for t in _b1], [float(t) for t in _b2], [float(t) for t in _b3], _rd(_b1), _rd(_b3)]")
case("sp.x_lqmn", "r=[[a.tolist() for a in sp.lqmn(m, n, x)] for m, n, x in ((2,3,0.4),(1,2,1.7),(3,4,-0.7),(0,3,3.2),(3,4,-2.5),(2,0,0.9),(4,5,0.05),(2,3,10.0))]")
case("st.t_weightedtau", "_g=np.random.default_rng(5)\n_x=_g.normal(size=9); _y=_x+_g.normal(size=9)\n_xt=_g.integers(0,5,size=12).astype(float); _yt=_xt+_g.integers(-2,3,size=12)\n_f=lambda r: float(r.statistic)\nr=[_f(st.weightedtau(_x,_y)), _f(st.weightedtau(_x,_y,rank=False)), _f(st.weightedtau(_x,_y,additive=False)), _f(st.weightedtau(_xt,_yt)), _f(st.weightedtau(_xt,_yt,additive=False)), _f(st.weightedtau(_xt,_yt,rank=False)), _f(st.weightedtau(_xt,_yt,rank=np.arange(12)[::-1])), _f(st.weightedtau(_xt,_yt,weigher=lambda r: 1/(r+2))), _f(st.weightedtau(_xt,_yt,weigher=lambda r: 0.5**r, additive=False)), _f(st.weightedtau([12,2,1,12,2.],[1,4,7,1,0.],rank=np.array([2,0,4,1,3]))), float(st.weightedtau([1,1,1],[1,2,3]).statistic), float(st.weightedtau([1,2],[1,2]).statistic), float(st.weightedtau(_x,_y).pvalue)]")
case("sp.x_mathieu_coef", "def _c(f, m, q):\n    try: return [float(t) for t in f(m, q)]\n    except ValueError: return 'ValueError'\nr=[_c(sp.mathieu_even_coef, m, q) for m, q in ((0,0.1),(2,0.1),(4,1.5),(6,5.0),(0,25.0),(8,10.0),(0,1.0),(2,0.0),(0,-1.0),(3,1.5),(1,0.0),(5,10.0))]+[_c(sp.mathieu_odd_coef, m, q) for m, q in ((1,0.1),(3,1.5),(5,5.0),(1,25.0),(7,10.0),(1,1.0),(1,-0.5),(2,0.5),(0,0.5),(4,25.0),(6,2.0))]")
case("st.t_update_disc", "_g=np.random.default_rng(1); _s=_g.random((7,3)); _x=_g.random(3)\nr=[float(_qmc.update_discrepancy(_x,_s,v)) for v in (0.0,0.123,float(_qmc.discrepancy(_s)))]+[float(_qmc.update_discrepancy(_g.random(3),_g.random((4,3)),0.5))]")
case("sg.remez", "import scipy.signal as _sgr\nr=[]\nfor _nt,_b,_d,_w,_t,_gd,_fs in ((21,[0,0.2,0.3,0.5],[1,0],None,'bandpass',16,None),(20,[0,0.2,0.3,0.5],[1,0],None,'bandpass',16,None),(24,[0,0.1,0.2,0.4,0.45,0.5],[0,1,0],[1,3,1],'bandpass',16,None),(31,[0,0.15,0.25,0.5],[1,0],[1,10],'bandpass',32,None),(37,[0,100,150,300,350,500],[0,1,0],None,'bandpass',16,1000.0),(21,[0.1,0.4],[1],None,'differentiator',16,None),(20,[0.05,0.45],[1],None,'differentiator',16,None),(21,[0.1,0.45],[1],None,'hilbert',16,None),(22,[0.05,0.5],[1],None,'hilbert',16,None),(15,[0,0.1,0.15,0.5],[1,0],None,'bandpass',20,None),(9,[0,0.3,0.4,0.5],[0,1],[1,2],'bandpass',16,None)):\n    r.append(_sgr.remez(_nt,_b,_d,weight=_w,type=_t,grid_density=_gd,fs=_fs).tolist())\nfor _bad in (lambda: _sgr.remez(21,[0,0.2,0.3],[1,0]), lambda: _sgr.remez(21,[0,0.2,0.3,0.6],[1,0]), lambda: _sgr.remez(21,[0,0.2,0.3,0.5],[1,0],weight=[1])):\n    try: _bad(); r.append('ok')\n    except Exception as e: r.append(type(e).__name__)")
case("sg.place_poles", "import scipy.signal as _sgs\nimport warnings as _w\n_w.simplefilter('ignore')\n_A=np.array([[1.380,-0.2077,6.715,-5.676],[-0.5814,-4.290,0,0.6750],[1.067,4.273,-6.654,5.893],[0.0480,4.273,1.343,-2.104]])\n_B=np.array([[0,5.679],[1.136,1.136],[0,0],[-3.146,0]])\n_A2=np.array([[0,1,0],[0,0,1],[-1,-2,-3.0]]); _B2=np.array([[0,0],[1,0],[0,1.0]])\n_A3=np.array([[1.0,2],[3,4]]); _B3=np.array([[1.0,0],[0,2]])\n_A4=np.diag([1.0,2,3,4,5])+np.diag([0.5]*4,1); _B4=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[0,1,1.0]])\nr=[]\nfor _a,_b,_p,_m in ((_A,_B,[-1,-2,-3,-4],'YT'),(_A,_B,[-1,-2,-3,-4],'KNV0'),(_A,_B,[-5.2,-2.1,-8.0,-3.3],'YT'),(_A2,_B2,[-1,-2,-4],'YT'),(_A2,_B2,[-1,-2,-4],'KNV0'),(_A3,_B3,[-2,-5],'YT'),(_A4,_B4,[-1,-2,-3,-4,-5],'YT'),(_A4,_B4,[-1,-2,-3,-4,-5],'KNV0'),(_A4,_B4,[-1.5,-2.5,-0.5,-6,-3],'YT')):\n    _f=_sgs.place_poles(_a,_b,_p,method=_m)\n    r.append([_f.gain_matrix.tolist(), [[float(c.real),float(c.imag)] for c in _f.computed_poles], np.asarray(_f.requested_poles).real.tolist(), np.real(_f.X).tolist(), float(_f.rtol), None if np.isnan(_f.nb_iter) else int(_f.nb_iter)])\nfor _bad in (lambda: _sgs.place_poles(_A2,_B2,[-1,-2]), lambda: _sgs.place_poles(_A2,_B2,[-1,-1,-1]), lambda: _sgs.place_poles(_A2,_B2,[-1,-2,-3],method='X')):\n    try: _bad(); r.append('ok')\n    except Exception as e: r.append(type(e).__name__)")
case("sg.y_symiir2", "import scipy.signal as _sg\n_g=np.random.default_rng(1); _x=_g.normal(size=60); _a=_g.normal(size=(30,34)); _b=_g.normal(size=(40,28))\nr=[_sg.symiirorder2(_x,r_,o_).tolist() for r_,o_ in ((0.5,0.7),(0.3,1.2),(0.6,2.5),(0.4,0.1))]+[_sg.cspline2d(_a,0.5).tolist(), _sg.cspline2d(_b,0.05).tolist(), _sg.spline_filter(_a).tolist(), _sg.spline_filter(_b,0.2).tolist(), _sg.spline_filter(_a,0.0).tolist()]")
case("ip.bivariate_lsq", 'import scipy.interpolate as _sb\n_rg=np.random.default_rng(0)\n_x=_rg.random(120)*4; _y=_rg.random(120)*3; _z=np.sin(_x)*np.cos(_y)+0.01*_rg.standard_normal(120); _w=0.5+_rg.random(120)\nr=[]\n_pts=[(1.5,1.2),(0.3,2.7),(3.9,0.1),(2.0,2.0),(-0.5,1.0),(4.5,3.5)]\nfor _tx,_ty,_kx,_ky,_ww in (([1,2,3.0],[1,2.0],3,3,None),([1.5,2.5],[1.0,2.0],3,3,_w),([2.0],[1.5],2,2,None),([1,2,3.0],[1.0,2.0],1,1,None),([1.3,2.6],[0.8,1.6,2.3],4,3,None)):\n    _s=_sb.LSQBivariateSpline(_x,_y,_z,_tx,_ty,w=_ww,bbox=[0,4,0,3],kx=_kx,ky=_ky)\n    _kn=_s.get_knots()\n    _tck=(_s.tck[0],_s.tck[1],_s.tck[2],_kx,_ky)\n    r.append([[k.tolist() for k in _kn], _s.get_coeffs().tolist(), float(_s.get_residual()), [float(_s(a,b)[0,0]) for a,b in _pts], [float(_s(a,b,dx=1)[0,0]) for a,b in _pts] if _kx>1 else [], [float(_s(a,b,dy=1)[0,0]) for a,b in _pts] if _ky>1 else [], float(_s.integral(0.5,3.5,0.2,2.5)), [float(_sb.bisplev(a,b,_tck)) for a,b in _pts], [float(_sb.bisplev(a,b,_tck,dx=1,dy=1)) for a,b in _pts] if _kx>1 and _ky>1 else []])')
case("ip.surfit", "import scipy.interpolate as _si, warnings\nwarnings.simplefilter('ignore')\n_g=np.random.default_rng(21)\n_x=_g.random(150)*4; _y=_g.random(150)*3; _z=np.sin(_x)*np.cos(_y)+0.02*_g.standard_normal(150); _w=0.5+_g.random(150)\n_pts=[(1.5,1.2),(0.3,2.7),(3.9,0.1),(2.0,2.0)]\ndef _row(tx,ty,c,kx,ky,fp,ier):\n    t=(tx,ty,c,kx,ky)\n    return [tx.tolist(),ty.tolist(),c.tolist(),float(fp),int(ier),[float(_si.bisplev(a,b,t)) for a,b in _pts],[float(_si.bisplev(a,b,t,dx=1)) for a,b in _pts] if kx>1 else []]\nr=[]\nfor _kx,_ky,_s,_ww in ((3,3,None,None),(3,3,0.5,None),(3,3,0.1,None),(3,3,0.05,_w),(2,4,0.15,None),(4,2,0.15,None),(1,1,0.6,None),(5,3,0.08,None),(3,3,0.0,None)):\n    _sp=_si.SmoothBivariateSpline(_x,_y,_z,w=_ww,kx=_kx,ky=_ky,s=_s)\n    _ier=_si._fitpack2._surfit_smth(_x,_y,_z,_ww,None,None,None,None,_kx,_ky,_s,1e-16)[6]\n    r.append(_row(_sp.tck[0],_sp.tck[1],_sp.tck[2],_kx,_ky,_sp.fp,_ier))\nfor _kw in ({},{'s':0.3},{'kx':2,'ky':4,'s':0.2},{'kx':4,'ky':2,'s':0.2,'nxest':14,'nyest':12},{'s':0.0},{'w':_w,'s':0.1},{'xb':-0.5,'xe':4.5,'yb':-0.2,'ye':3.3,'s':0.3}):\n    _t,_fp,_ier,_m=_si.bisplrep(_x,_y,_z,full_output=1,**_kw)\n    r.append(_row(_t[0],_t[1],_t[2],_t[3],_t[4],_fp,_ier))\n_xx=_x+1.0; _yy=_y+2.0\nfor _tx,_ty,_kx,_ky in (([1.5,2.5,3.5],[2.8,3.5,4.2],3,3),([2.0,3.0],[3.0,4.0],2,3)):\n    _sp=_si.LSQBivariateSpline(_xx,_yy,_z,_tx,_ty,kx=_kx,ky=_ky)\n    r.append(_row(_sp.tck[0],_sp.tck[1],_sp.tck[2],_kx,_ky,_sp.fp,0)[:3]+[float(_sp.fp)])\n_gx=np.linspace(0,1,8); _X,_Y=np.meshgrid(_gx,_gx); _X=_X.ravel(); _Y=_Y.ravel(); _Z=np.sin(3*_X)+_Y**2\n_sp=_si.LSQBivariateSpline(_X,_Y,_Z,[0.18,0.2,0.22],[0.55,0.6,0.65],kx=3,ky=3)\nr.append([_sp.tck[0].tolist(),_sp.tck[1].tolist(),_sp.tck[2].tolist(),float(_sp.fp),[float(_sp(a,b)[0,0]) for a,b in _pts]])\n")
case("ip.sphere_fit", "import scipy.interpolate as _si, warnings\nwarnings.simplefilter('ignore')\n_g=np.random.default_rng(31)\n_n=120\n_th=np.arccos(1-2*_g.random(_n)); _ph=2*np.pi*_g.random(_n)\n_r=1+0.3*np.cos(_th)+0.2*np.sin(_th)*np.cos(_ph)+0.1*np.sin(2*_th)*np.sin(2*_ph)+0.01*_g.standard_normal(_n)\n_w=0.5+_g.random(_n)\n_pts=[(0.5,1.0),(1.2,3.0),(2.0,5.5),(2.9,0.2),(1.57,6.0)]\ndef _row(sp,ier):\n    return [sp.tck[0].tolist(),sp.tck[1].tolist(),sp.tck[2].tolist(),float(sp.fp),int(ier),[float(sp.ev(a,b)) for a,b in _pts],[float(sp.ev(a,b,1,1)) for a,b in _pts]]\nr=[]\nfor _s,_ww in ((50.0,None),(1.0,None),(0.2,None),(0.05,None),(0.05,_w),(0.0,None)):\n    try:\n        _sp=_si.SmoothSphereBivariateSpline(_th,_ph,_r,w=_ww,s=_s)\n        _ier=_si._fitpack2._spherfit_smth(_th,_ph,_r,_ww,_s,1e-16)[6]\n        r.append(_row(_sp,_ier))\n    except ValueError:\n        r.append('error')\nfor _tt,_tp,_ww in (([1.0,2.0],[1.5,3.1,4.7],None),([1.57],[1.0,2.5,4.0,5.5],_w),([],[1.5,3.1,4.7],None),([0.8,1.6,2.4],[1.0,2.0,3.0,4.0,5.0],None)):\n    _sp=_si.LSQSphereBivariateSpline(_th,_ph,_r,_tt,_tp,w=_ww)\n    _nt,_np=8+len(_tt),8+len(_tp)\n    _a=np.zeros(_nt); _b=np.zeros(_np); _a[4:-4]=_tt; _b[4:-4]=_tp; _a[-4:]=np.pi; _b[-4:]=2*np.pi\n    _ier=_si._fitpack2._spherfit_lsq(_th,_ph,_r,_nt,_a,_np,_b,_ww,1e-16)[4]\n    r.append(_row(_sp,_ier))\n")
case("ip.sphere_rect", "import scipy.interpolate as _si, warnings\nwarnings.simplefilter('ignore')\n_g=np.random.default_rng(41)\n_u=np.linspace(0.15,np.pi-0.15,9); _v=np.linspace(-np.pi+0.1,np.pi-0.3,14)\n_U,_V=np.meshgrid(_u,_v,indexing='ij')\n_r=1+0.3*np.cos(_U)+0.2*np.sin(_U)*np.cos(_V)+0.1*np.sin(2*_U)*np.sin(2*_V)+0.01*_g.standard_normal(_U.shape)\n_pts=[(0.5,1.0),(1.2,-2.0),(2.0,2.5),(2.9,0.2),(1.57,3.0)]\nr=[]\nfor _kw in ({'s':0.0},{'s':0.5},{'s':0.05},{'s':0.02},{'s':0.05,'pole_values':(1.3,0.7)},{'s':0.05,'pole_values':(1.3,0.7),'pole_exact':True},{'s':0.0,'pole_values':1.3,'pole_exact':True},{'s':0.05,'pole_flat':True}):\n    try:\n        _sp=_si.RectSphereBivariateSpline(_u,_v,_r,**_kw)\n        r.append([_sp.tck[0].tolist(),_sp.tck[1].tolist(),_sp.tck[2].tolist(),float(_sp.fp),[float(_sp.ev(a,b)) for a,b in _pts],[float(_sp.ev(a,b,1,1)) for a,b in _pts]])\n    except ValueError:\n        r.append('error')\n")
case("ip.clough_tocher", 'import scipy.interpolate as _ci\nr=[]\nfor _seed,_n in ((1,30),(2,60),(5,12)):\n    _rg=np.random.default_rng(_seed)\n    _p=_rg.random((_n,2)); _v=np.sin(3*_p[:,0])*np.cos(2*_p[:,1])+0.2*_p[:,0]*_p[:,1]\n    _c=_ci.CloughTocher2DInterpolator(_p,_v)\n    _q=_rg.random((80,2))*1.2-0.1\n    r.append([_c.grad.reshape(-1,2).tolist(), [float(_c(a,b)) for a,b in _q]])')
case("ip.univariate_spline", 'import scipy.interpolate as _si\n_rg=np.random.default_rng(8)\n_x=np.sort(_rg.random(45))*4; _y=np.sin(2*_x)*np.exp(-_x/3)+0.04*_rg.standard_normal(45)\n_w=0.5+_rg.random(45)\nr=[]\ndef _row(u, g):\n    return [u.get_knots().tolist(), u.get_coeffs().tolist(), float(u.get_residual()), u(g).tolist(), u(g, nu=1).tolist(), float(u.integral(0.3, 2.9))]\n_g=np.linspace(0.1,3.8,9)\nfor _k,_s,_ww in ((3,None,None),(3,0.05,None),(3,0.01,None),(3,0.2,_w),(2,0.03,None),(4,0.05,None),(1,0.1,None),(3,0.0,None),(5,0.02,None)):\n    _u=_si.UnivariateSpline(_x,_y,w=_ww,k=_k,s=_s)\n    r.append(_row(_u,_g))\nfor _t,_k,_ww in (([0.8,1.5,2.2,3.0],3,None),([1.0,2.0],2,_w),([0.5,1.0,1.5,2.0,2.5,3.0,3.5],3,None),([2.0],1,None)):\n    _u=_si.LSQUnivariateSpline(_x,_y,_t,w=_ww,k=_k)\n    r.append(_row(_u,_g))')
case("ip.splprep", 'import scipy.interpolate as _si\n_rg=np.random.default_rng(2)\n_th=np.linspace(0,2*np.pi,30)\n_px=[np.cos(_th)+0.05*_rg.standard_normal(30), np.sin(_th)*1.5+0.05*_rg.standard_normal(30)]\n_pz=[np.cos(2*_th)*_th+0.03*_rg.standard_normal(30), np.sin(_th)+0.03*_rg.standard_normal(30), _th*0.3+0.03*_rg.standard_normal(30)]\nr=[]\n_g=np.linspace(0,1,7)\nfor _x,_k,_s in ((_px,3,None),(_px,3,0.05),(_px,3,0.1),(_px,3,0.3),(_px,3,0.0),(_px,2,0.08),(_pz,3,0.05),(_pz,4,0.2),(_pz,3,None)):\n    (_t,_c,_kk),_u=_si.splprep(_x,k=_k,s=_s)\n    _pt=_si.splev(_g,(_t,_c,_kk))\n    r.append([_t.tolist(),[a.tolist() for a in _c[:len(_x)]],_u.tolist(),[a.tolist() for a in _pt]])')
case("ip.splrep_repro", 'import scipy.interpolate as _si\n_rg=np.random.default_rng(4)\n_x=np.linspace(0,3,25); _y=np.sin(_x)+0.05*_rg.standard_normal(25)\n_x2=np.sort(_rg.random(40))*5; _y2=np.cos(_x2)*np.exp(-_x2/4)+0.03*_rg.standard_normal(40)\n_w2=0.5+_rg.random(40)\nr=[]\nfor _xx,_yy,_ww,_k,_s in ((_x,_y,None,3,0.05),(_x,_y,None,3,0.01),(_x,_y,None,3,0.2),(_x2,_y2,None,3,0.02),(_x2,_y2,_w2,3,0.5),(_x2,_y2,None,2,0.03),(_x2,_y2,None,4,0.02),(_x2,_y2,None,1,0.05),(_x,_y,None,3,0.0)):\n    _b=_si.make_splrep(_xx,_yy,w=_ww,k=_k,s=_s) if _s>0 else _si.make_splrep(_xx,_yy,k=_k,s=_s)\n    _g=list(_si.generate_knots(_xx,_yy,w=_ww,k=_k,s=_s))\n    r.append([_b.t.tolist(),_b.c.tolist(),[a.tolist() for a in _g]])\n_th=np.linspace(0,2*np.pi,30)\n_px=[np.cos(_th)+0.05*_rg.standard_normal(30), np.sin(_th)*1.5+0.05*_rg.standard_normal(30)]\nfor _s in (0.0,0.1,0.5):\n    _sp,_u=_si.make_splprep(_px,s=_s,k=3)\n    r.append([_sp.t.tolist(),_sp.c.tolist(),_u.tolist(),_sp(np.linspace(0,1,7)).tolist()])')
case("it.solve_bvp", "import scipy.integrate as _si2\ndef _pack(res, xs):\n    return [res.x.tolist(), res.y.tolist(), res.yp.tolist(), res.rms_residuals.tolist(), int(res.niter), int(res.status), None if res.p is None else res.p.tolist(), res.sol(xs).tolist(), res.sol(xs,1).tolist()]\nr=[]\n# Bratu problem y'' = -exp(y)\ndef _f1(x, y): return np.vstack((y[1], -np.exp(y[0])))\ndef _b1(ya, yb): return np.array([ya[0], yb[0]])\n_x=np.linspace(0,1,5)\n_xs=np.linspace(0,1,9)\n_r=_si2.solve_bvp(_f1,_b1,_x,np.zeros((2,5))); r.append(_pack(_r,_xs))\n_y3=np.zeros((2,5)); _y3[0]=3.0\n_r=_si2.solve_bvp(_f1,_b1,_x,_y3); r.append(_pack(_r,_xs))\n# unknown parameter: y'' + k^2 y = 0, y(0)=y(1)=0, y'(0)=k\ndef _f2(x, y, p): return np.vstack((y[1], -p[0]**2*y[0]))\ndef _b2(ya, yb, p): return np.array([ya[0], yb[0], ya[1]-p[0]])\n_x2=np.linspace(0,1,5); _y2=np.zeros((2,5)); _y2[0]=1; _y2[1]=0\n_r=_si2.solve_bvp(_f2,_b2,_x2,_y2,p=[6]); r.append(_pack(_r,_xs))\n# singular term: y1'=y2, y2'=-y1 with S y/x (Bessel J0)\ndef _f3(x, y): return np.vstack((y[1], -y[0]))\ndef _b3(ya, yb): return np.array([ya[1], yb[0]-0.5])\n_S=np.array([[0,0],[0,-1.0]])\n_x3=np.linspace(0,1,7); _y3b=np.zeros((2,7)); _y3b[0]=1\n_r=_si2.solve_bvp(_f3,_b3,_x3,_y3b,S=_S,tol=1e-6); r.append(_pack(_r,_xs))\n# tolerance and node limit\n_r=_si2.solve_bvp(_f1,_b1,_x,np.zeros((2,5)),tol=1e-6); r.append(_pack(_r,_xs))\n_r=_si2.solve_bvp(_f1,_b1,_x,np.zeros((2,5)),tol=1e-8,max_nodes=20); r.append([int(_r.status), _r.x.tolist(), int(_r.niter)])")
case("it.ode_solver", "from scipy.integrate import RK45 as _RK45, RK23 as _RK23, DOP853 as _D8, Radau as _Rad, BDF as _BDF, LSODA as _LS\n_f=lambda t, y: [y[1], -y[0] - 0.1 * y[1]]\ndef _run(cls):\n    s=cls(_f, 0.0, [1.0, 0.0], 5.0, rtol=1e-6, atol=1e-9); rows=[]\n    while s.status == 'running':\n        s.step(); d=s.dense_output(); rows.append([float(s.t), [float(v) for v in s.y], [float(v) for v in d(0.5 * (s.t_old + s.t))]])\n    return [s.status, rows[:6], rows[-2:], len(rows)]\n_sol=si.solve_ivp(_f, (0, 5), [1.0, 0.0], method='DOP853', dense_output=True, rtol=1e-6, atol=1e-9)\n_sol2=si.solve_ivp(_f, (5, 0), [0.3, -0.2], method='RK45', dense_output=True, rtol=1e-6, atol=1e-9)\n_l=_LS(_f, 0.0, [1.0, 0.0], 5.0, rtol=1e-9, atol=1e-12)\nwhile _l.status == 'running': _l.step()\nr=[_run(c) for c in (_RK45, _RK23, _D8, _Rad, _BDF)]+[[_sol.sol(t).tolist() for t in (0.0, 0.7, 2.5, 4.99, 5.0)], [_sol2.sol(t).tolist() for t in (5.0, 3.3, 0.1, 0.0)], [_l.status, [float(v) for v in _l.y]]]")
case("sd.spherical_voronoi", "from scipy.spatial import SphericalVoronoi as _SV\n_g=np.random.default_rng(12)\n_p=_g.normal(size=(14,3)); _p/=np.linalg.norm(_p,axis=1)[:,None]\n_q=_g.normal(size=(9,3)); _q=2.5*_q/np.linalg.norm(_q,axis=1)[:,None]+np.array([1.0,-2.0,0.5])\n_t=np.sort(_g.uniform(0,2*np.pi,size=7)); _c=np.c_[np.cos(_t),np.sin(_t)]\n_t2=np.sort(_g.uniform(0,2.5,size=6)); _c2=3.0*np.c_[np.cos(_t2),np.sin(_t2)]+np.array([0.5,0.5])\ndef _sv(P,rad,cen):\n    v=_SV(P,radius=rad,center=cen); v.sort_vertices_of_regions() if P.shape[1]==3 else None\n    verts=v.vertices\n    reg=[sorted([[round(float(c),9) for c in verts[i]] for i in r]) for r in v.regions]\n    return [sorted([[round(float(c),9) for c in row] for row in verts]), reg, (lambda a: [float(t) for t in (sorted(a) if P.shape[1]==2 else a)])(v.calculate_areas())]\nr=[_sv(_p,1.0,None), _sv(_q,2.5,np.array([1.0,-2.0,0.5])), _sv(_c,1.0,None), _sv(_c2,3.0,np.array([0.5,0.5]))]")
case("sx.expand_dims", "import scipy.sparse as _sp\n_a=_sp.coo_array(np.array([[0,2.0,0],[1.5,0,3.0]]))\n_o=lambda x: [list(x.shape), [c.tolist() for c in x.coords], x.data.tolist()]\nr=[_o(_sp.expand_dims(_a,axis=a)) for a in (0,1,2,-1,-2,-3)]+[_o(_sp.expand_dims(_sp.expand_dims(_a,axis=0),axis=-1))]")
case("st.t_estimated_cdf", "_x=np.array([0.1, 0.4, 0.5, 0.9, 0.35, 0.7, 0.2, 0.55, 0.8, 0.62, 0.5, 0.4]); _y=np.array([-1.0, 0.1, 0.2, 0.4, 0.45, 0.5, 0.6, 0.62, 0.9, 1.5])\nr=[st.estimated_cdf(_x, _y, method=m).tolist() for m in ('inverted_cdf', 'averaged_inverted_cdf', 'closest_observation', 'interpolated_inverted_cdf', 'hazen', 'weibull', 'linear', 'median_unbiased', 'normal_unbiased')]")
case("st.t_exact_tables", "r=[]\nfor _t in ([[7,17],[15,5]],[[2,5],[8,3]],[[3,0],[1,6]],[[10,4],[3,12]]):\n    for _a in ('two-sided','less','greater'):\n        _b=st.barnard_exact(_t,_a); _c=st.boschloo_exact(_t,_a); _d=st.barnard_exact(_t,_a,pooled=False)\n        r.append([float(_b.statistic),float(_b.pvalue),float(_c.statistic),float(_c.pvalue),float(_d.statistic),float(_d.pvalue)])")
case("st.t_fit", "from scipy.optimize import differential_evolution as _de\n_d=np.array([1.2, 2.7, 3.1, 0.4, 5.6, 4.4, 2.2, 3.8, 1.9, 6.3, 2.5, 3.3, 4.9, 0.9, 3.0])\n_opt=lambda f, bounds, **k: _de(f, bounds, seed=3, tol=1e-9, atol=0, maxiter=3000, **{a:b for a,b in k.items() if a!='args'}) if False else _de(f, bounds, seed=3, tol=1e-9, maxiter=3000, **k)\nr=[]\nfor _dist,_b in ((st.norm,[(-5,10),(0.1,10)]),(st.laplace,[(-5,10),(0.1,10)]),(st.logistic,[(-5,10),(0.1,10)]),(st.gumbel_r,[(-5,10),(0.1,10)])):\n    _f=st.fit(_dist,_d,_b,optimizer=_opt); r.append([[float(v) for v in _f.params], float(_dist.nnlf(_f.params,_d))])")
case("st.t_random_table", "r=[]\nfor _row,_col in (([3,4,5],[2,6,4]),([1,5],[2,3,1]),([30,40,50],[20,60,40]),([300,400,500],[200,600,400]),([4,0,3],[2,5])):\n    _t=st.random_table(_row,_col)\n    for _m in (None,'boyett','patefield'):\n        if _m=='patefield' and 0 in _row: continue\n        _x=_t.rvs(size=3,random_state=np.random.default_rng(11),method=_m)\n        r.append([_x.astype(int).tolist(), float(_t.logpmf(_x[0])), float(_t.pmf(_x[1]))])\n    r.append(_t.mean().tolist())\nr.append(float(st.random_table([3,4,5],[2,6,4]).logpmf(np.array([[1,1,1],[1,3,0],[0,2,3]]))))\nr.append(float(st.random_table([3,4,5],[2,6,4]).logpmf(np.array([[1,1,1],[1,3,0],[0,2,4]]))))")
case("st.t_levy_stable", "import warnings as _w2\n_w2.simplefilter('ignore')\nr=[]\n_xg=[-30.0,-8.0,-3.0,-1.2,-0.4,0.0,0.3,1.0,2.5,6.0,25.0]\nfor _a,_b in ((1.5,0.5),(0.7,0.3),(1.2,-0.6),(1.0,0.4),(1.0,-0.4),(1.8,0.9),(0.5,1.0),(0.5,0.0),(1.0,0.0),(2.0,0.0),(0.6,-0.5),(1.3,0.0),(0.9,0.5)):\n    _d=st.levy_stable(_a,_b)\n    r.append([[float(v) for v in _d.pdf(_xg)],[float(v) for v in _d.cdf(_xg)],[float(v) for v in _d.sf(_xg)],[float(v) for v in _d.ppf([0.05,0.3,0.5,0.8,0.95])],[float(v) for v in _d.stats('mvsk')]])")
case("st.t_dunnett", "_ctrl=np.array([24.1,22.8,25.0,23.4,26.2,24.7,23.9,25.5])\n_a=np.array([26.3,27.1,25.8,28.0,26.9,27.5]); _b=np.array([24.0,25.2,23.7,24.9,25.6,24.4,23.8]); _c=np.array([29.0,30.2,28.1,27.7,29.5]); _d=np.array([25.0,24.1,26.0,25.3])\nr=[]\nfor _grp in ((_a,_b,_c),(_a,_b),(_c,),(_a,_b,_c,_d)):\n    for _alt in ('two-sided','less','greater'):\n        _res=st.dunnett(*_grp,control=_ctrl,alternative=_alt,rng=np.random.default_rng(5))\n        _ci=_res.confidence_interval(0.95)\n        r.append([_res.statistic.tolist(),_res.pvalue.tolist(),np.asarray(_ci.low,dtype=float).tolist(),np.asarray(_ci.high,dtype=float).tolist()])")
case("st.t_gof_stat", "_dn=np.array([1.2, 2.7, 3.1, 0.4, 5.6, 4.4, 2.2, 3.8, 1.9, 6.3, 2.5, 3.3, 4.9, 0.9, 3.0, 4.1, 2.0, 3.6, 5.2, 2.8])\n_de=np.array([0.3, 1.9, 0.8, 2.6, 0.1, 1.4, 4.2, 0.6, 0.2, 3.1, 0.9, 1.1, 0.5, 2.2, 0.7])\nr=[]\nfor _dist,_d in ((st.norm,_dn),(st.expon,_de)):\n    for _s in ('ad','ks','cvm','filliben'):\n        _g=st.goodness_of_fit(_dist,_d,statistic=_s,n_mc_samples=9,rng=np.random.default_rng(1))\n        r.append([float(_g.statistic),[float(v) for v in _g.fit_result.params]])")
case("st.t_gof_p", "_dn=np.array([1.2, 2.7, 3.1, 0.4, 5.6, 4.4, 2.2, 3.8, 1.9, 6.3, 2.5, 3.3, 4.9, 0.9, 3.0, 4.1, 2.0, 3.6, 5.2, 2.8])\n_de=np.array([0.3, 1.9, 0.8, 2.6, 0.1, 1.4, 4.2, 0.6, 0.2, 3.1, 0.9, 1.1, 0.5, 2.2, 0.7])\n_sk=np.array([0.1,0.2,0.2,0.3,0.5,0.8,1.5,2.9,6.0,9.5,0.15,0.25,0.4,0.6,1.1,3.3,12.0,0.35,0.7,2.0])\nr=[]\nfor _dist,_d in ((st.norm,_dn),(st.expon,_de),(st.norm,_sk)):\n    for _s in ('ad','ks','cvm','filliben'):\n        _g=st.goodness_of_fit(_dist,_d,statistic=_s,n_mc_samples=1999,rng=np.random.default_rng(1))\n        r.append(float(_g.pvalue))")
case("st.t_mgc", "import warnings as _w3\n_w3.simplefilter('ignore')\ndef _mx(n,p,k): return np.array([[(((i+1)*(j+3)*37+i*i*11+k*101+j*j*7)%257)/257.0 for j in range(p)] for i in range(n)])\nr=[]\nfor _n,_p,_q,_k,_dep in ((12,1,1,1,False),(15,1,1,2,True),(20,2,1,3,True),(10,2,2,4,False),(14,1,2,5,True)):\n    _x=_mx(_n,_p,_k)\n    _y=_mx(_n,_q,_k+7)\n    if _dep: _y=_y*0.1+(_x[:,[0]*_q]**2)\n    _m=st.multiscale_graphcorr(_x,_y,reps=25,random_state=11)\n    r.append([float(_m.statistic),float(_m.pvalue),_m.mgc_dict['mgc_map'].tolist(),np.atleast_1d(_m.mgc_dict['opt_scale']).astype(int).tolist(),_m.mgc_dict['null_dist'].tolist()])\n_x=_mx(9,2,3); _y=_mx(7,2,9)+0.4\n_m=st.multiscale_graphcorr(_x,_y,reps=15,random_state=3)\nr.append([float(_m.statistic),float(_m.pvalue),_m.mgc_dict['mgc_map'].tolist(),np.atleast_1d(_m.mgc_dict['opt_scale']).astype(int).tolist(),_m.mgc_dict['null_dist'].tolist()])\n_x=np.floor(_mx(12,1,2)*4); _y=np.floor(_mx(12,1,5)*3)\n_m=st.multiscale_graphcorr(_x,_y,reps=15,random_state=5)\nr.append([float(_m.statistic),float(_m.pvalue),_m.mgc_dict['mgc_map'].tolist(),np.atleast_1d(_m.mgc_dict['opt_scale']).astype(int).tolist(),_m.mgc_dict['null_dist'].tolist()])\nfor _bad in (lambda: st.multiscale_graphcorr(_mx(4,1,1),_mx(4,1,2),reps=5), lambda: st.multiscale_graphcorr(_mx(8,2,1),_mx(8,3,2)[:7],reps=5)):\n    try: _bad(); r.append('ok')\n    except Exception as e: r.append(type(e).__name__)")
case("st.t_power", "_rg=lambda: np.random.default_rng(42)\n_g=_rg(); _t=lambda a,b,axis: st.ttest_ind(a,b,axis=axis)\n_p1=st.power(_t, (lambda size: _g.normal(0.0,1.0,size=size), lambda size: _g.normal(0.8,1.0,size=size)), (12,12), significance=0.05, n_resamples=500)\n_g=_rg(); _p2=st.power(lambda a,axis: st.ttest_1samp(a,0.0,axis=axis), lambda size: _g.standard_t(5,size=size)+0.3, 20, significance=0.1, n_resamples=300)\nr=[[float(_p1.power), [float(v) for v in _p1.pvalues[:6]]], [float(_p2.power), [float(v) for v in _p2.pvalues[:6]]]]")
case("sg.x_stft_class", "import scipy.signal as _sg\nfrom scipy.signal import ShortTimeFFT as _ST, closest_STFT_dual_window as _cd\n_x=np.random.default_rng(8).normal(size=40)\n_w=_sg.get_window('hann',9)\n_cx=lambda a: [[ [float(z.real), float(z.imag)] for z in row] for row in np.atleast_2d(a)]\ndef _one(win, hop, mode, **kw):\n    S=_ST(win, hop, 10.0, fft_mode=mode, **kw)\n    X=S.stft(_x); y=S.istft(X)[:len(_x)]\n    return [S.p_min, S.p_max(40), S.k_min, S.k_max(40), list(S.lower_border_end), list(S.upper_border_begin(40)), S.f.tolist(), S.t(40).tolist(), S.delta_t, S.delta_f, S.dual_win.tolist(), _cx(X), np.real(y).tolist(), np.abs(S.spectrogram(_x)).tolist(), _cx(S.stft(_x,padding='even')), _cx(S.stft(_x,padding='edge',p0=1,p1=6)), _cx(S.stft(_x,padding='odd'))]\nr=[_one(_w,3,'onesided'), _one(_w,4,'twosided'), _one(_w,2,'centered',mfft=12), _one(_w,3,'onesided2X',scale_to='psd'), _one(_sg.get_window('hann',8),3,'onesided',scale_to='magnitude',phase_shift=2), _one(_sg.get_window('hamming',7),2,'onesided',phase_shift=None), [[v.tolist(), float(a)] for v,a in (_cd(_w,3), _cd(_w,2,desired_dual=np.arange(9.0)+1.0), _cd(_w,4,scaled=False))]]")
case("it.cubature", "from scipy.integrate import cubature as _cb\ndef _go(f, a, b, **kw):\n    r=_cb(f, a, b, **kw); return [float(r.estimate), float(r.error), r.status, int(r.subdivisions)]\nr=[_go(lambda x: np.sin(x[:,0])*np.exp(x[:,0]), [0.0], [3.0]), _go(lambda x: np.sin(x[:,0])*x[:,1], [0.0,0.0], [2.0,3.0], rule='genz-malik'), _go(lambda x: np.exp(-x[:,0]**2-x[:,1]**2), [0.0,0.0], [np.inf,np.inf]), _go(lambda x: np.exp(-x[:,0]**2), [-np.inf], [np.inf]), _go(lambda x: 1/(1+x[:,0]**2+x[:,1]**2+x[:,2]**2), [0.0,0.0,0.0], [1.0,1.0,1.0], rule='gk15'), _go(lambda x: np.abs(x[:,0]-0.3), [0.0], [1.0], points=[np.array([0.3])]), _go(lambda x: x[:,0]*x[:,1], [1.0,3.0], [0.0,1.0]), _go(lambda x: np.log(x[:,0])*np.log(x[:,1]), [0.0,0.0], [1.0,1.0], rtol=1e-6, max_subdivisions=40)]")
case("it.qmc_quad", "from scipy.integrate import qmc_quad as _qq\nimport scipy.stats.qmc as _qm\nf1=lambda x: np.exp(-x[0]**2-x[1]**2)\nr1=_qq(f1,[0,0],[1,2],n_estimates=4,n_points=256,qrng=_qm.Sobol(2,rng=3))\nr2=_qq(lambda x: np.sin(x[0])*x[1],[2.0,0.0],[0.0,3.0],n_estimates=3,n_points=128,qrng=_qm.Sobol(2,rng=9))\nr3=_qq(lambda x: x[0]**2+x[1]*x[2],[0,0,0],[1,1,1],n_estimates=5,n_points=64,qrng=_qm.Sobol(3,rng=1))\nr=[[float(q.integral), float(q.standard_error)] for q in (r1,r2,r3)]")
case("it.lebedev", "from scipy.integrate import lebedev_rule as _lr\nr=[]\nfor n in (3,5,7,9,15,23,29,41,59,89,131):\n    x,w=_lr(n); r.append([x.shape[1], float(w.sum()), x[:, :4].tolist(), x[:, -3:].tolist(), w[:4].tolist(), w[-2:].tolist(), float(np.sum(w*(x[0]**2+x[1]**2-x[2]**2))), float(np.sum(w*x[0]**4))])\ntry: _lr(4)\nexcept NotImplementedError: r.append('NotImplementedError')")
_MENV["_IDL_DIR"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "idl")
case("io.readsav", "import os, warnings\nwarnings.simplefilter('ignore')\nimport scipy.io as so_io\n_dd=_IDL_DIR\ndef _R(v):\n    if v is None: return None\n    if isinstance(v,bytes): return ['b',list(v)]\n    if isinstance(v,str): return ['s',[ord(c) for c in v]]\n    if isinstance(v,np.recarray) or isinstance(v,np.record):\n        a=np.atleast_1d(v) if isinstance(v,np.record) else v\n        return ['S',list(a.shape),list(a.dtype.names),[[_R(rec[n]) for n in a.dtype.names] for rec in a.reshape(-1)]]\n    if isinstance(v,np.ndarray):\n        return ['A',list(v.shape),[_R(e) for e in v.reshape(-1)]]\n    if isinstance(v,(complex,np.complexfloating)): return ['c',float(v.real),float(v.imag)]\n    if isinstance(v,(np.integer,int)): return int(v)\n    return float(v)\nr=[]\nfor _f in sorted(f for f in os.listdir(_dd) if f.endswith('.sav')):\n    _d=so_io.readsav(os.path.join(_dd,_f),python_dict=True)\n    r.append([_f,[[k,_R(v)] for k,v in _d.items()]])")
case("io.formats", ("import io as _io, struct as _st\nfrom scipy.io import arff as _arff, mminfo as _mi, hb_read as _hbr, FortranFile as _FF\nimport tempfile as _tf, os as _os\n_d = _tf.mkdtemp(); _hb = []\nfor _i, _t in enumerate(__HBS__):\n    _p = _os.path.join(_d, f'{_i}.hb'); open(_p, 'w').write(_t); _hb.append(_hbr(_p).toarray().tolist())\n_data, _meta = _arff.loadarff(_io.StringIO(__ARFF__))\n_rows = [[(float(v) if isinstance(v, (float, np.floating)) else (v.decode() if isinstance(v, bytes) else str(v))) for v in row] for row in _data.tolist()]\n_mmi = [list(_mi(_io.BytesIO(t.encode()))) for t in __MMI__]\n_fp = _os.path.join(_d, 'f.bin'); _f = _FF(_fp, 'w'); _f.write_record(np.array([1.5, -2.0, 3.25])); _f.write_record(np.array([1, 2, 3, -4], dtype='i4')); _f.write_record(np.array([7], dtype='i4'), np.array([0.5])); _f.close()\n_by = open(_fp, 'rb').read()\n_rd = _FF(_fp, 'r'); _a = _rd.read_reals('f8').tolist(); _c = _rd.read_ints('i4').tolist(); _e = _rd.read_record('i4', 'f8')\nr = [_hb, _rows, [meta_n for meta_n in _meta.names()], [str(t) for t in _meta.types()], _mmi, list(_by), _a, _c, [_e[0].tolist(), _e[1].tolist()]]").replace("__HBS__", repr(_HBS)).replace("__ARFF__", repr(_ARFF)).replace("__MMI__", repr(_MMI)))
case("io.mmwrite_coo", f"import scipy.io as _sio; _w=_sio.mmwrite; r=[_mmw({_MMA!r}, sparse=True, field='real', fn=_w), _mmw({_MMS!r}, sparse=True, field='real', symmetry='symmetric', fn=_w), _mmw({_MMK!r}, sparse=True, field='real', symmetry='skew-symmetric', fn=_w), _mmw([[1, 0], [0, 3]], sparse=True, field='integer', fn=_w)]")
case("io.mmwrite_array", f"import scipy.io as _sio; _w=_sio.mmwrite; r=[_mmw({_MMR_!r}, sparse=False, fn=_w), _mmw({_MMS!r}, sparse=False, symmetry='symmetric', fn=_w), _mmw({_MMK!r}, sparse=False, symmetry='skew-symmetric', fn=_w)]")
_MMT = {"coo": "%%MatrixMarket matrix coordinate real general\n% c\n3 4 3\n1 1 1.5\n3 4 -2\n2 2 1e3\n", "sym": "%%MatrixMarket matrix coordinate real symmetric\n3 3 4\n1 1 4\n2 1 1\n3 2 -1.5\n3 3 2\n", "skew": "%%MatrixMarket matrix coordinate real skew-symmetric\n3 3 2\n2 1 5\n3 1 -2\n", "arr": "%%MatrixMarket matrix array real general\n2 3\n1\n2\n3\n4\n5\n6\n", "arrsym": "%%MatrixMarket matrix array real symmetric\n3 3\n1\n2\n3\n4\n5\n6\n", "int": "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 2 7\n2 1 -3\n", "dup": "%%MatrixMarket matrix coordinate real general\n2 2 3\n1 1 1\n1 1 2\n2 2 4\n"}
for _k, _t in _MMT.items():
    case(f"io.mmread_{_k}", f"import scipy.io as _sio; r=_mmr({_t!r}, _sio.mmread)")
case("io.mmread_bad", "import scipy.io as _sio; r=_mmr('hello\\n1 1\\n', _sio.mmread)")
import scipy.io.wavfile as wav_
def _wavw(rate, a, fw):
    b = io.BytesIO(); fw(b, rate, a); return list(b.getvalue())
def _wavr(rate, a, fw, fr):
    b = io.BytesIO(); fw(b, rate, a); b.seek(0)
    r, d = fr(b); return [int(r), list(d.shape), str(d.dtype), d.ravel().tolist()]
_MENV.update({"_wavw": _wavw, "_wavr": _wavr})
_WV = {"i16": "np.array([[0, 1], [-2, 300], [32767, -32768]], dtype=np.int16)", "u8": "np.array([0, 128, 255, 7, 9], dtype=np.uint8)", "i32": "np.array([1, -2, 2147483647, -5], dtype=np.int32)", "f32": "np.array([0.5, -1.0, 0.25], dtype=np.float32)", "f64": "np.array([[0.5, 0.125], [-1.0, 2.5]], dtype=np.float64)"}
for _k, _v in _WV.items():
    case(f"io.wav_write_{_k}", f"import scipy.io.wavfile as _wv; r=_wavw(8000, {_v}, _wv.write)")
    case(f"io.wav_read_{_k}", f"import scipy.io.wavfile as _wv; r=_wavr(22050, {_v}, _wv.write, _wv.read)")
import scipy.sparse.csgraph as csg_
def _cg(edges, n):
    r, c, d = zip(*edges)
    return sps_.csr_matrix((d, (r, c)), shape=(n, n))
def _canon(lab):
    seen = {}
    return [seen.setdefault(int(v), len(seen)) for v in lab]
def _pm(a):
    return [[int(v) for v in row] for row in a]
_MENV.update({"csg_": csg_, "_cg": _cg, "_canon": _canon, "_pm": _pm})
_GE = [(0,1,4.0),(0,2,1.5),(1,3,2.5),(2,1,0.5),(2,3,6.0),(3,4,1.0),(4,5,3.0),(5,3,2.0),(6,7,1.0),(7,8,2.0),(8,6,4.0),(4,8,7.5),(1,5,9.0)]
_GN = [(0,1,2.0),(1,2,-1.0),(0,2,4.0),(2,3,2.5),(3,4,-0.5),(1,4,5.0)]
_GS = [(0,1,2.0),(1,0,2.0),(1,2,3.5),(2,1,3.5),(0,2,1.25),(2,0,1.25),(2,3,0.75),(3,2,0.75),(3,4,6.0),(4,3,6.0),(1,4,4.5),(4,1,4.5)]
_GF = [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),(3,2,9),(2,4,14),(4,3,7),(3,5,20),(4,5,4)]
case("sx.cg_components", f"_g=_cg({_GE!r}, 10); r=[[int(v) for v in (lambda z: (z[0], *_canon(z[1])))(csg_.connected_components(_g, directed=d, connection=c))] for d, c in ((True, 'weak'), (True, 'strong'), (False, 'weak'))]")
case("sx.cg_paths", f"_g=_cg({_GE!r}, 10); r=[csg_.shortest_path(_g, method=m, directed=d).tolist() for m in ('D', 'FW', 'BF', 'J') for d in (True, False)] + [csg_.shortest_path(_g, method='D', unweighted=True).tolist(), _pm(csg_.dijkstra(_g, return_predecessors=True)[1]), _pm(csg_.floyd_warshall(_g, return_predecessors=True)[1]), _pm(csg_.bellman_ford(_g, return_predecessors=True)[1])]")
case("sx.cg_negative", f"_g=_cg({_GN!r}, 5); r=[csg_.shortest_path(_g, method=m).tolist() for m in ('FW', 'BF', 'J')] + [_pm(csg_.bellman_ford(_g, return_predecessors=True)[1])]")
case("sx.cg_mst", f"_g=_cg({_GE!r}, 10); _t=csg_.minimum_spanning_tree(_g).tocoo(); r=sorted([int(a), int(b), float(w)] for a, b, w in zip(_t.row, _t.col, _t.data))")
case("sx.cg_laplacian", f"_g=_cg({_GS!r}, 5); r=[csg_.laplacian(_g).toarray().tolist(), csg_.laplacian(_g, normed=True).toarray().tolist()]")
case("sx.cg_flow", f"_g=_cg({_GF!r}, 6).astype(np.int32); r=[int(csg_.maximum_flow(_g, 0, 5).flow_value), int(csg_.maximum_flow(_g, 0, 4).flow_value), int(csg_.maximum_flow(_g, 1, 3).flow_value)]")
case("sx.cg_orders", f"_g=_cg({_GE!r}, 10); _s=_cg({_GS!r}, 5); r=[[a.tolist() if k == 0 else _pm([a])[0] for k, a in enumerate(csg_.breadth_first_order(_g, s, directed=d))] for s in (0, 6) for d in (True, False)] + [[a.tolist() if k == 0 else _pm([a])[0] for k, a in enumerate(csg_.depth_first_order(_g, s, directed=d))] for s in (0, 6) for d in (True, False)] + [[a.tolist() if k == 0 else _pm([a])[0] for k, a in enumerate(csg_.depth_first_order(_s, 0))]]")
def _pn(a):
    return [[int(v) for v in row] for row in np.atleast_2d(a)]
_MENV["_pn"] = _pn
case("sx.cg_wrappers", f"_g=_cg({_GE!r}, 10); _D,_P=csg_.dijkstra(_g, indices=[0, 3], return_predecessors=True); _D2,_P2=csg_.dijkstra(_g, directed=False, return_predecessors=True); _D3,_P3=csg_.bellman_ford(_g, indices=[1], return_predecessors=True); _D4,_P4=csg_.floyd_warshall(_g, directed=False, return_predecessors=True); _D5=csg_.johnson(_g, indices=[2, 6]); r=[_D.tolist(), _pn(_P), _D2.tolist(), _pn(_P2), _D3.tolist(), _pn(_P3), _D4.tolist(), _D5.tolist(), csg_.dijkstra(_g, indices=0, limit=4.0).tolist(), csg_.dijkstra(_g, unweighted=True, indices=[0]).tolist()]")
case("sx.cg_trees", f"_g=_cg({_GE!r}, 10); r=[csg_.breadth_first_tree(_g, s, directed=d).toarray().tolist() for s in (0, 6) for d in (True, False)] + [csg_.depth_first_tree(_g, s, directed=d).toarray().tolist() for s in (0, 6) for d in (True, False)]")
case("sx.cg_dense", f"_g=_cg({_GE!r}, 10); _D,_P=csg_.shortest_path(_g, return_predecessors=True); r=[csg_.csgraph_to_dense(_g, null_value=np.inf).tolist(), csg_.csgraph_to_dense(_g).tolist(), csg_.csgraph_from_dense(np.array([[0, 2.0, np.inf], [np.nan, 0, 1], [3, 0, 0]])).toarray().tolist(), csg_.csgraph_from_dense(np.array([[np.inf, 2.0], [5.0, 0]]), null_value=np.inf, infinity_null=False).toarray().tolist(), csg_.construct_dist_matrix(_g, _P).tolist(), csg_.construct_dist_matrix(_g, _P, null_value=-1.0).tolist(), csg_.reconstruct_path(_g, _P[0], directed=True).toarray().tolist(), csg_.reconstruct_path(_g, _P[6], directed=False).toarray().tolist()]")
case("sx.cg_rank", f"r=[int(csg_.structural_rank(_cg({_GE!r}, 10))), int(csg_.structural_rank(_cg({_GS!r}, 5))), int(csg_.structural_rank(sps_.csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])))), int(csg_.structural_rank(sps_.csr_matrix(np.ones((3, 5)))))]")
case("sx.eigsh", f"_a=sps_.csr_matrix({_ES!r}); r=[spl.eigsh(_a, k=3, which=w, tol=1e-12)[0].tolist() for w in ('LA', 'SA', 'LM')] + [spl.eigsh(_a, k=5, which='LA', tol=1e-12)[0].tolist()]")
_EG = [[(0.5 * (i + 1) if i == j else (1.0 if j == i + 1 else (-0.7 if j == i - 1 else (0.3 if (i * 5 + j) % 11 == 0 else 0.0)))) for j in range(30)] for i in range(30)]
_MENV["_cplx"] = lambda v: sorted([[round(float(z.real), 7), round(float(z.imag), 7)] for z in v])
case("sx.eigs", f"_a=sps_.csr_matrix({_EG!r}); r=[_cplx(spl.eigs(_a, k=3, which=w, tol=1e-12)[0]) for w in ('LM', 'LR', 'SR')]")
case("sx.svds", f"_a=sps_.csr_matrix({_SG!r}); r=sorted(spl.svds(_a, k=3, tol=1e-12)[1].tolist(), reverse=True)")
case("sx.spsolve_banded", "_n=60; _a=sps_.diags([[-1.0]*(_n-1), [4.0+0.01*i for i in range(_n)], [-1.5]*(_n-2), [0.5]*(_n-1)], [-1, 0, 2, 1], format='csc'); r=spl.spsolve(_a, np.array([float((i*7)%5)-2 for i in range(_n)])).tolist()")
case("sx.norms", f"_n=sps_.csr_matrix({_SN!r}); r=[float(spl.norm(_n, 'fro')), float(spl.norm(_n, 1))]")


from scipy.spatial.transform import Rotation as _Rot, Slerp as _Slerp
_MENV.update({"_Rot": _Rot, "_Slerp": _Slerp})
_RQ = [[0.1, 0.2, 0.3, 0.9], [-0.5, 0.4, 0.1, 0.7], [0.0, 0.0, 0.0, 1.0], [1e-4, -2e-4, 3e-4, 1.0], [0.6, -0.3, 0.2, -0.4], [0.0, 0.0, 1.0, 0.0]]
_SEQS = ["xyz", "zyx", "XYZ", "ZYX", "zxz", "ZXZ", "xyx", "yxy", "XYX", "YZY", "yzx", "ZXY"]
case("rot.basic", f"_r=_Rot.from_quat({_RQ!r}); r=[_r.as_quat(canonical=True).tolist(), _r.as_matrix().tolist(), _r.as_rotvec().tolist(), _r.magnitude().tolist(), _r.inv().as_quat(canonical=True).tolist()]")
for _sq in _SEQS:
    case(f"rot.euler_{_sq}", f"_r=_Rot.from_quat({_RQ[:2] + _RQ[3:5]!r}); r=[_r.as_euler('{_sq}').tolist(), _r.as_euler('{_sq}', degrees=True).tolist()]")
    case(f"rot.from_euler_{_sq}", f"_a=np.array([[0.3, -0.7, 1.1], [1.5, 0.2, -2.4], [-0.9, 0.6, 0.4]]); _r=_Rot.from_euler('{_sq}', _a); r=[_r.as_quat(canonical=True).tolist(), _r.as_matrix().tolist(), _Rot.from_euler('{_sq}', [20, 40, -60], degrees=True).as_quat(canonical=True).tolist()]")
case("rot.matrix", f"_r=_Rot.from_quat({_RQ!r}); _m=_r.as_matrix(); r=[_Rot.from_matrix(_m).as_quat(canonical=True).tolist()]")
case("rot.rotvec", "r=[_Rot.from_rotvec(v).as_quat(canonical=True).tolist() for v in ([0.1, 0.2, 0.3], [1e-4, 0.0, -2e-4], [0.0, 0.0, 0.0], [2.0, -1.0, 0.5], [0.0, 3.0, 0.0])] + [_Rot.from_rotvec([2.0, -1.0, 0.5]).as_rotvec().tolist()]")
case("rot.apply", f"_r=_Rot.from_quat({_RQ[:2]!r}); r=[_r.apply([1.0, 2.0, 3.0]).tolist(), _r.apply([[0.5, -1.0, 2.0], [0.0, 0.0, 1.0]]).tolist(), _r.inv().apply([1.0, 2.0, 3.0]).tolist()]")
case("rot.mul", f"_a=_Rot.from_quat({_RQ[0]!r}); _b=_Rot.from_quat({_RQ[1]!r}); r=[(_a * _b).as_quat(canonical=True).tolist(), (_b * _a).as_quat(canonical=True).tolist(), (_a * _a.inv()).magnitude().item()]")
case("rot.mean", f"_r=_Rot.from_quat({[_RQ[0], _RQ[1], _RQ[4]]!r}); r=_r.mean().as_quat(canonical=True).tolist()")
case("rot.slerp", f"_k=_Rot.from_quat({[_RQ[0], _RQ[1], _RQ[4]]!r}); _s=_Slerp([0.0, 1.0, 2.5], _k); r=[_s(t).as_quat(canonical=True).tolist() for t in (0.0, 0.3, 1.0, 1.7, 2.5)]")


# --- golden gaps: scipy.fft and scipy.fftpack named directly, windows named directly, the linkage wrappers, scipy.io.matlab ----------
def _ftr(n, s=7, m=11, off=5):
    return np.array([((k * s) % m - off) / 4 for k in range(n)], dtype=float)
def _ftz(n):
    return _ftr(n) + 1j * np.array([((k * 5) % 9 - 4) / 2 for k in range(n)], dtype=float)
def _cx(y):
    y = np.asarray(y)
    return [np.real(y).tolist(), np.imag(y).tolist()]
_MENV.update({"_ftr": _ftr, "_ftz": _ftz, "_cx": _cx})
for _nm in ("backward", "ortho", "forward"):
    case(f"ft.n_fft_1d_{_nm}", f"_n='{_nm}'; r=[_cx(sp_fft.fft(_ftz(8), norm=_n)), _cx(sp_fft.fft(_ftz(7), n=5, norm=_n)), _cx(sp_fft.fft(_ftr(6), n=10, norm=_n)), _cx(sp_fft.ifft(_ftz(9), norm=_n)), _cx(sp_fft.ifft(_ftz(6), n=8, norm=_n)), _cx(sp_fft.ifft(_ftr(5), norm=_n)), _cx(sp_fft.fft(_ftz(12).reshape(3, 4), axis=0, norm=_n)), _cx(sp_fft.fft(_ftr(12).reshape(3, 4), n=6, axis=-1, norm=_n)), _cx(sp_fft.ifft(_ftz(12).reshape(3, 4), axis=0, norm=_n)), _cx(sp_fft.fft(_ftz(1), norm=_n))]")
    case(f"ft.n_rfft_1d_{_nm}", f"_n='{_nm}'; r=[_cx(sp_fft.rfft(_ftr(8), norm=_n)), _cx(sp_fft.rfft(_ftr(7), n=4, norm=_n)), _cx(sp_fft.rfft(_ftr(5), n=9, norm=_n)), _cx(sp_fft.rfft(_ftr(12).reshape(3, 4), axis=0, norm=_n)), sp_fft.irfft(sp_fft.rfft(_ftr(8), norm=_n), norm=_n).tolist(), sp_fft.irfft(_ftz(5), norm=_n).tolist(), sp_fft.irfft(_ftz(5), n=7, norm=_n).tolist(), sp_fft.irfft(_ftz(6), n=4, norm=_n).tolist(), sp_fft.irfft(_ftz(12).reshape(3, 4), axis=0, norm=_n).tolist(), sp_fft.irfft(_ftz(12).reshape(3, 4), n=5, norm=_n).tolist()]")
    case(f"ft.n_hfft_1d_{_nm}", f"_n='{_nm}'; r=[sp_fft.hfft(_ftz(5), norm=_n).tolist(), sp_fft.hfft(_ftz(5), n=7, norm=_n).tolist(), sp_fft.hfft(_ftz(6), n=4, norm=_n).tolist(), _cx(sp_fft.ihfft(_ftr(8), norm=_n)), _cx(sp_fft.ihfft(_ftr(7), n=5, norm=_n)), _cx(sp_fft.ihfft(_ftr(12).reshape(3, 4), axis=0, norm=_n)), sp_fft.hfft(_ftz(12).reshape(3, 4), axis=0, norm=_n).tolist()]")
    case(f"ft.n_fftn_{_nm}", f"_n='{_nm}'; _x=_ftz(24).reshape(2, 3, 4); _xr=_ftr(24).reshape(2, 3, 4); r=[_cx(sp_fft.fft2(_x, norm=_n)), _cx(sp_fft.fft2(_x, s=(2, 5), norm=_n)), _cx(sp_fft.fft2(_x, axes=(0, 2), norm=_n)), _cx(sp_fft.fftn(_x, norm=_n)), _cx(sp_fft.fftn(_x, s=(3, 3, 5), norm=_n)), _cx(sp_fft.fftn(_x, axes=(0, 1), norm=_n)), _cx(sp_fft.ifft2(_x, norm=_n)), _cx(sp_fft.ifftn(_x, s=(2, 2), axes=(1, 2), norm=_n)), _cx(sp_fft.ifftn(_x, norm=_n)), _cx(sp_fft.fft2(_xr, norm=_n)), _cx(sp_fft.fftn(_xr, norm=_n)), _cx(sp_fft.ifft2(_xr, s=(4, 3), norm=_n))]")
    case(f"ft.n_rfftn_{_nm}", f"_n='{_nm}'; _x=_ftz(24).reshape(2, 3, 4); _xr=_ftr(24).reshape(2, 3, 4); r=[_cx(sp_fft.rfft2(_xr, norm=_n)), _cx(sp_fft.rfft2(_xr, s=(2, 5), norm=_n)), _cx(sp_fft.rfftn(_xr, norm=_n)), _cx(sp_fft.rfftn(_xr, axes=(0, 2), norm=_n)), _cx(sp_fft.rfftn(_xr, s=(3, 3, 6), norm=_n)), sp_fft.irfft2(_x, norm=_n).tolist(), sp_fft.irfft2(_x, s=(3, 6), norm=_n).tolist(), sp_fft.irfftn(_x, norm=_n).tolist(), sp_fft.irfftn(_x, s=(2, 3, 5), norm=_n).tolist(), sp_fft.irfftn(_x, axes=(0, 1), norm=_n).tolist(), sp_fft.irfftn(sp_fft.rfftn(_xr, norm=_n), s=_xr.shape, norm=_n).tolist()]")
case("ft.n_freq_shift", "r=[[sp_fft.fftfreq(n, d).tolist() for n in (1, 2, 3, 4, 7, 8, 9, 10) for d in (1.0, 0.25)], [sp_fft.rfftfreq(n, d).tolist() for n in (1, 2, 3, 4, 7, 8, 9, 10) for d in (1.0, 0.25)], [sp_fft.fftshift(_ftr(n)).tolist() for n in (1, 2, 3, 6, 7)], [sp_fft.ifftshift(_ftr(n)).tolist() for n in (1, 2, 3, 6, 7)], [sp_fft.fftshift(_ftr(20).reshape(4, 5), axes=a).tolist() for a in (None, 0, 1, (0, 1), -1)], [sp_fft.ifftshift(_ftr(20).reshape(4, 5), axes=a).tolist() for a in (None, 0, 1, (0, 1), -1)], _cx(sp_fft.fftshift(_ftz(7))), _cx(sp_fft.ifftshift(_ftz(6)))]")
case("ft.n_freq_bad", "r=sp_fft.fftfreq(0)")
case("ft.n_rfreq_bad", "r=sp_fft.rfftfreq(0)")
case("ft.n_fft_empty", "r=_cx(sp_fft.fft(_ftr(0)))")
case("ft.n_fft_bad_axis", "r=_cx(sp_fft.fft(_ftr(4), axis=1))")
case("ft.n_fft_bad_n", "r=_cx(sp_fft.fft(_ftr(4), n=0))")
case("ft.p_fft", "_x=_ftz(12).reshape(3, 4); _x3=_ftz(24).reshape(2, 3, 4); _xr=_ftr(24).reshape(2, 3, 4); r=[_cx(fp_.fft(_ftz(8))), _cx(fp_.fft(_ftr(7), 5)), _cx(fp_.fft(_ftz(6), 9)), _cx(fp_.ifft(_ftz(6), 8)), _cx(fp_.ifft(_ftr(9))), _cx(fp_.fft(_x, axis=0)), _cx(fp_.ifft(_x, axis=0)), _cx(fp_.fft2(_x3)), _cx(fp_.fft2(_x3, shape=(2, 5))), _cx(fp_.fft2(_x3, axes=(0, 2))), _cx(fp_.ifft2(_x3)), _cx(fp_.ifft2(_xr, shape=(4, 3))), _cx(fp_.fftn(_x3)), _cx(fp_.fftn(_x3, shape=(3, 3, 5))), _cx(fp_.fftn(_x3, axes=(0, 1))), _cx(fp_.ifftn(_x3)), _cx(fp_.ifftn(_x3, shape=(2, 2), axes=(1, 2))), _cx(fp_.fftn(_xr))]")
case("ft.p_freq_shift", "r=[[fp_.fftfreq(n, d).tolist() for n in (1, 2, 3, 4, 7, 8, 9) for d in (1.0, 0.25)], [fp_.rfftfreq(n, d).tolist() for n in (1, 2, 3, 4, 7, 8, 9) for d in (1.0, 0.25)], [fp_.fftshift(_ftr(n)).tolist() for n in (1, 2, 3, 6, 7)], [fp_.ifftshift(_ftr(n)).tolist() for n in (1, 2, 3, 6, 7)], [fp_.fftshift(_ftr(20).reshape(4, 5), a).tolist() for a in (None, 0, 1, (0, 1))], [fp_.ifftshift(_ftr(20).reshape(4, 5), a).tolist() for a in (None, 0, 1, (0, 1))], [fp_.next_fast_len(n) for n in (0, 1, 2, 7, 11, 13, 17, 31, 97, 127, 331, 1021, 4001)]]")
for _nm in (None, "ortho"):
    case(f"ft.p_dct_{_nm}", f"_nm={_nm!r}; _t=(1, 2, 3, 4) if _nm is None else (2, 3, 4); _g=np.arange(12.0).reshape(3, 4) ** 2 - 5; r=[[fp_.dct(_ftr(8), t, norm=_nm).tolist(), fp_.dct(_ftr(7), t, norm=_nm).tolist(), fp_.dct(_g, t, axis=0, norm=_nm).tolist(), fp_.idct(_ftr(8), t, norm=_nm).tolist(), fp_.idct(_g, t, norm=_nm).tolist(), fp_.dst(_ftr(8), t, norm=_nm).tolist(), fp_.dst(_ftr(5), t, norm=_nm).tolist(), fp_.dst(_g, t, axis=0, norm=_nm).tolist(), fp_.idst(_ftr(8), t, norm=_nm).tolist(), fp_.idst(_g, t, norm=_nm).tolist()] for t in _t]")
    case(f"ft.p_dctn_{_nm}", f"_nm={_nm!r}; _t=(1, 2, 3, 4) if _nm is None else (2, 3, 4); _g=np.arange(12.0).reshape(3, 4) ** 2 - 5; _h=_ftr(24).reshape(2, 3, 4); r=[[fp_.dctn(_g, t, norm=_nm).tolist(), fp_.dctn(_h, t, axes=(0, 2), norm=_nm).tolist(), fp_.idctn(_g, t, norm=_nm).tolist(), fp_.idctn(_h, t, norm=_nm).tolist(), fp_.dstn(_g, t, norm=_nm).tolist(), fp_.dstn(_h, t, axes=(1, 2), norm=_nm).tolist(), fp_.idstn(_g, t, norm=_nm).tolist(), fp_.idstn(_h, t, norm=_nm).tolist()] for t in _t]")


_WMS = (0, 1, 2, 3, 4, 7, 8, 15, 16)
_WNAMED = ["barthann", "bartlett", "blackman", "blackmanharris", "bohman", "boxcar", "cosine", "flattop", "hamming", "hann", "lanczos", "nuttall", "parzen", "triang"]
for _sym in (True, False):
    _calls = [f"ss.windows.{_n}(m, sym={_sym})" for _n in _WNAMED]
    _calls += [f"ss.windows.chebwin(m, 70.0, sym={_sym})", f"ss.windows.exponential(m, None, 2.5, sym={_sym})", f"ss.windows.gaussian(m, 2.0, sym={_sym})", f"ss.windows.general_cosine(m, [0.5, 0.3, 0.15, 0.05], sym={_sym})", f"ss.windows.general_gaussian(m, 1.5, 3.0, sym={_sym})", f"ss.windows.general_hamming(m, 0.6, sym={_sym})", f"ss.windows.kaiser(m, 5.0, sym={_sym})", f"ss.windows.taylor(m, 4, 30, True, sym={_sym})", f"ss.windows.taylor(m, 6, 45, False, sym={_sym})", f"ss.windows.tukey(m, 0.4, sym={_sym})"]
    _calls += [f"ss.windows.get_window({_w}, max(m, 1), fftbins={not _sym})" for _w in ("'hann'", "'boxcar'", "('kaiser', 6.0)", "('tukey', 0.3)", "('gaussian', 3.0)", "('general_gaussian', 1.5, 3.0)", "('chebwin', 80)", "'triang'")]
    case(f"sg.winf_{'sym' if _sym else 'periodic'}", "r=[[" + ", ".join(f"({_c}).tolist()" for _c in _calls) + "] for m in " + repr(_WMS) + "]")


_CP2 = [[0.0, 0.0], [1.0, 0.2], [0.4, 1.3], [2.2, 1.1], [1.9, 2.4], [0.1, 2.0], [3.1, 0.3]]
case("sc.n_wrappers", "r=[[sch.single(_y).tolist(), sch.complete(_y).tolist(), sch.average(_y).tolist(), sch.weighted(_y).tolist(), sch.centroid(_y).tolist(), sch.median(_y).tolist(), sch.ward(_y).tolist()] for _y in (spd.pdist(%r), spd.pdist(%r))]" % (_CP, _CP2))
case("sc.n_clusternode", "_t=sch.to_tree(sch.average(spd.pdist(%r))); _l=_t.get_left(); _rr=_t.get_right(); r=[isinstance(_t, sch.ClusterNode), isinstance(_l, sch.ClusterNode), _t.is_leaf(), _l.is_leaf(), _t.get_count(), _l.get_count(), _rr.get_count(), float(_t.dist), _t.pre_order(), _l.pre_order(), _rr.pre_order(), _t.get_id(), _l.get_id(), _rr.get_id()]" % (_CP,))
_MFUNC = bytes.fromhex("4d41544c414220352e30204d41542d66696c652c20506c6174666f726d3a20474c4e5838362c2043726561746564206f6e3a20467269204665622032302031353a32363a35392032303039202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200001494d0f000000f5000000789c9d923d8ec23010852728206810d47b86c5010a101525e5de0039608425ff299e14dc8263712c32d8ec662344004b13fb8bf5de1b4d3204804b07a057edfdaa4610563772522b62141e0fa5d90dabf3b9a6eb3cd185f7e9cd9b785d95e6a8785e588be1de0bc70b8eb6803b1b9446a888409928add91eb9d92b0194bf81bffcf441feb8963f8accac4316c2bf6759b6e0f19efcb216bfe49f5f02ec43dd3aea7e92f7e63788fc559b07e0c9893021a904fc2ef25fb6f4d56dcc879893f18bfa5e434feca576d407e95d8b7ed5d013b3a3d582e97c3e9d31bf93ee949752edc3313ea58d1f90d1cfe8d9ade5890e3e5727b94235")
_MOBJ = bytes.fromhex("4d41544c414220352e30204d41542d66696c652c20506c6174666f726d3a20474c4e5838362c2043726561746564206f6e3a20467269204665622032302031353a32363a35392032303039202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200001494d0f000000aa000000789ce36300022606063620c501c4cc0c10c00ae53322612e202e492d2ec94fca4a4d2e81a8038983f466e6e564e6a582f4b180d581c46d8038b5a2a008a23233afa0b4c415c44d2c4a2f868a15bbe6169454025979a5b98e10e1b2d4a2e2ccfc3ca83bf880d88001e13e163cee03010120ab02aacf83803e71147d10be428582ad82a79f8fa79f6bbca75f406848707cb561ad3545ee40d6c746401f1394458e3e460af40100346521e3")
open(os.path.join(_here, "matlab_func_fixture.mat"), "wb").write(_MFUNC); open(os.path.join(_here, "matlab_object_fixture.mat"), "wb").write(_MOBJ)
_MENV.update({"_MFUNC": _MFUNC, "_MOBJ": _MOBJ})
_MATNS = {"p": np.arange(6.0).reshape(2, 3), "q": "text", "z": np.array([1 + 1j, 2 - 1j]), "k": np.array([[1, 2], [3, 4]], dtype=np.int16), "st": {"a": 1.0, "b": "xy"}}
_MENV["_MATNS"] = _MATNS
case("io.matlab_ns_load", "_m=sio_m.matlab; r=[[[k, _fl(v)] for k, v in _m.loadmat(io.BytesIO(b), variable_names=vn).items() if not k.startswith('__')] for b in (_fx.getvalue(), _fz.getvalue()) for vn in (['a', 'st', 's'], ['e', 'cl'], ['nothing'])]")
case("io.matlab_ns_whos", "_m=sio_m.matlab; r=[[[x[0], [int(d) for d in x[1]], x[2]] for x in _m.whosmat(io.BytesIO(b))] for b in (_fx.getvalue(), _fz.getvalue(), _MFUNC, _MOBJ)]")
case("io.matlab_ns_save", "_m=sio_m.matlab; _b=io.BytesIO(); _m.savemat(_b, _MATNS); _l=_m.loadmat(io.BytesIO(_b.getvalue())); r=[[float(t) for t in _b.getvalue()[116:]], [[k, _fl(v)] for k, v in _l.items() if not k.startswith('__')], [[x[0], [int(d) for d in x[1]], x[2]] for x in _m.whosmat(io.BytesIO(_b.getvalue()))]]")
case("io.matlab_ns_object", "_m=sio_m.matlab; _dt=np.dtype([('x', 'O'), ('y', 'O')]); _a=np.zeros((1, 1), dtype=_dt); _a[0, 0]['x']=np.array([[1.0, 2.0]]); _a[0, 0]['y']=np.array([[3.0]]); _o=_m.MatlabObject(_a, 'myclass'); _b=io.BytesIO(); _m.savemat(_b, {'o': _o, 'v': np.arange(3.0)}); _l=_m.loadmat(io.BytesIO(_b.getvalue())); r=[[float(t) for t in _b.getvalue()[116:]], isinstance(_l['o'], _m.MatlabObject), _l['o'].classname, _fl(_l['o']), [[x[0], [int(d) for d in x[1]], x[2]] for x in _m.whosmat(io.BytesIO(_b.getvalue()))]]")
case("io.matlab_ns_real_object", "_m=sio_m.matlab; _l=_m.loadmat(io.BytesIO(_MOBJ)); _o=_l['testobject']; r=[isinstance(_o, _m.MatlabObject), _o.classname, list(_o.dtype.names), _fl(_o), list(_o.shape)]")
case("io.matlab_ns_function", "_m=sio_m.matlab; _l=_m.loadmat(io.BytesIO(_MFUNC)); _f=_l['testfunc']; r=[isinstance(_f, _m.MatlabFunction), list(_f.shape), [k for k in _l if not k.startswith('__')], sio_m.matlab.matfile_version(io.BytesIO(_MFUNC))[0]]")
case("io.matlab_ns_mat_struct", "_m=sio_m.matlab; _s=_m.loadmat(io.BytesIO(_fx.getvalue()), struct_as_record=False, squeeze_me=True)['st']; r=[isinstance(_s, _m.mat_struct), list(_s._fieldnames), float(_s.x), _s.y]")


def _zpk(z, p, k):
    pair = lambda v: sorted([round(float(x.real), 9) + 0.0, round(float(x.imag), 9) + 0.0] for x in np.atleast_1d(v))
    return [pair(z), pair(p), float(k)]
_MENV["_zpk"] = _zpk
case("sg.n_analog", "r=[[_zpk(*ss.buttap(n)) for n in range(1, 7)], [_zpk(*ss.cheb1ap(n, rp)) for n in (1, 2, 3, 4, 5) for rp in (0.5, 3.0)], [_zpk(*ss.cheb2ap(n, rs)) for n in (1, 2, 3, 4, 5) for rs in (20.0, 40.0)], [_zpk(*ss.ellipap(n, rp, rs)) for n in (1, 2, 3, 4, 5) for rp, rs in ((1.0, 40.0), (0.5, 20.0))], [_zpk(*ss.besselap(n, nm)) for n in range(1, 7) for nm in ('phase', 'delay', 'mag')]]")
case("sg.n_lp2", "r=[[_zpk(*f(*zpk, *a)) for f, a in ((ss.lp2lp_zpk, (2.0,)), (ss.lp2hp_zpk, (2.0,)), (ss.lp2bp_zpk, (2.0, 0.5)), (ss.lp2bs_zpk, (2.0, 0.5)), (ss.bilinear_zpk, (8.0,)))] for zpk in (ss.cheb1ap(4, 1.0), ss.cheb2ap(3, 30.0), ss.buttap(3), ss.besselap(4, 'delay'))]")
case("sg.n_iirfilter", "r=[]\nfor ft, kw in (('butter', {}), ('cheby1', dict(rp=1.0)), ('cheby2', dict(rs=40.0)), ('ellip', dict(rp=1.0, rs=40.0)), ('bessel', {})):\n    for bt, wn in (('lowpass', 0.3), ('highpass', 0.4), ('bandpass', [0.2, 0.5]), ('bandstop', [0.25, 0.6])):\n        for n in (1, 3, 4):\n            r.append(_zpk(*ss.iirfilter(n, wn, btype=bt, ftype=ft, output='zpk', **kw)))\nr.append(_zpk(*ss.iirfilter(3, [20.0, 70.0], btype='bandpass', analog=True, ftype='butter', output='zpk')))\nr.append(_zpk(*ss.iirfilter(4, 300.0, btype='lowpass', ftype='cheby1', rp=2.0, fs=1000.0, output='zpk')))\nr.append([[x.tolist() for x in ss.iirfilter(3, 0.35, btype='lowpass', ftype='butter')], ss.iirfilter(4, [0.2, 0.5], btype='bandpass', ftype='cheby1', rp=1.0, output='sos').tolist()])")
case("sg.n_freqz_sos", "_sos=ss.iirfilter(4, [0.2, 0.5], btype='bandpass', ftype='cheby1', rp=1.0, output='sos'); r=[[[float(v) for v in a] for a in (lambda w, h: (w, h.real, h.imag))(*ss.freqz_sos(_sos, worN=n, whole=wh))] for n in (8, 33) for wh in (False, True)]")
case("sg.n_statespace", "_a=[[0.0, 1.0], [-2.0, -3.0]]; _b=[[0.0], [1.0]]; _c=[[1.0, 0.5]]; _d=[[0.25]]; _s=ss.StateSpace(_a, _b, _c, _d); _t=ss.ss2tf(_s.A, _s.B, _s.C, _s.D); _s3=ss.StateSpace([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-6.0, -11.0, -6.0]], [[0.0], [0.0], [1.0]], [[2.0, 1.0, 0.0]], [[0.0]]); _t3=ss.ss2tf(_s3.A, _s3.B, _s3.C, _s3.D); r=[[_s.A.tolist(), _s.B.ravel().tolist(), _s.C.ravel().tolist(), float(_s.D[0, 0]), _t[0][0].tolist(), _t[1].tolist()], [_s3.A.tolist(), _s3.B.ravel().tolist(), _s3.C.ravel().tolist(), float(_s3.D[0, 0]), _t3[0][0].tolist(), _t3[1].tolist()]]")
case("sp.n_cbrt", "r=sp.cbrt(np.array([0.0, -0.0, 1.0, -1.0, 8.0, -8.0, 27.0, 2.0, 0.001, 1e-300, 1e300, -1e-5, 125.0001, 1e15, float('inf'), float('-inf'), float('nan')])).tolist()")
case("nd.n_sum_labels", f"_a=np.array({[[(i * 3 + j * 5) % 7 + 1.0 for j in range(8)] for i in range(7)]!r}); _l,_n=ndi.label(np.array({_BI!r})); r=[ndi.sum_labels(_a, _l, list(range(1, _n + 1))).tolist(), ndi.sum_labels(_a, _l, [2, 1, 3]).tolist(), float(ndi.sum_labels(_a, _l, 1)), ndi.sum_labels(_a, _l, [99]).tolist()]")
case("st.t_kstest", "_n=st.norm(loc=2.0, scale=1.0).cdf; _x=np.array([1.2, 2.9, 0.4, 3.3, 2.1, 1.8, 4.2, 2.6, 1.1, 3.8, 2.35, 0.9]); r=[[float(v) for v in (lambda q: (q.statistic, q.pvalue))(st.kstest(_x, _n, method=m))] for m in ('auto', 'exact', 'asymp')]")
case("st.t_contingency_chi2", "from scipy.stats.contingency import chi2_contingency as _c2; r=[[float(_x.statistic), float(_x.pvalue), int(_x.dof), _x.expected_freq.tolist()] for _x in (_c2([[10, 20], [25, 15]]), _c2([[10, 20], [25, 15]], correction=False), _c2([[10, 20, 30], [6, 9, 17], [5, 8, 20]]), _c2([[3, 4]]))]")


_AD = [[1.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 0.0], [4.0, 0.0, 5.0, 6.0]]
case("sx.n_arrays", f"_d={_AD!r}; _a=sps_.csr_array([[1.0, 2.0], [0.0, 3.0]]); _b=sps_.csr_array([[0.0, 1.0], [1.0, 1.0]]); r=[sps_.csc_array(_d).toarray().tolist(), sps_.bsr_array(_d, blocksize=(1, 2)).toarray().tolist(), sps_.dia_array(_d).toarray().tolist(), sps_.dok_array(_d).toarray().tolist(), sps_.lil_array(_d).toarray().tolist(), sps_.eye_array(3, 4, k=1).toarray().tolist(), sps_.eye_array(4).toarray().tolist(), sps_.diags_array([[1.0, 2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], offsets=[0, 1, -1], shape=(3, 3)).toarray().tolist(), sps_.block_array([[_a, None], [None, _b]]).toarray().tolist(), sps_.block_array([[_a, _b], [_b, None]]).toarray().tolist()]")

case("ip.n_bspline", "_b=sip.BSpline([0, 0, 0, 0, 1, 2.5, 4, 4, 4, 4], [1.0, -0.5, 2.0, 0.3, 1.5, -1.0], 3); _t=np.linspace(-0.5, 4.5, 13); _d=_b.derivative(); _a=_b.antiderivative(); r=[_b.t.tolist(), _b.c.tolist(), _b.k, _b(_t).tolist(), _b(_t, 1).tolist(), _b(_t, 2).tolist(), _d.c[:5].tolist(), _d(_t).tolist(), _a.t.tolist(), _a(_t).tolist(), float(_b.integrate(0.3, 3.5)), float(_b.integrate(-1.0, 5.0)), float(_b.integrate(3.5, 0.3))]")

def c2(x):
    x = np.asarray(x)
    return (x.real.tolist(), x.imag.tolist())


def sig(x, digits=12, tiny=0.0):
    """Floats to `digits` significant digits (tiny ones to zero): the last digits of a LAPACK result depend on the BLAS."""
    if isinstance(x, float):
        return 0.0 if abs(x) < tiny else float(f"{x:.{digits - 1}e}")
    if isinstance(x, (list, tuple)):
        return type(x)(sig(i, digits, tiny) for i in x)
    return x


# --- golden gaps (second pass): the implemented names that no case called --------------------------------------------------
# What a case here compares is what SciPy and sci-rs both settle: values of deterministic methods, and for samplers whose
# streams differ (UNU.RAN) properties of a sample (its size, mean and variance within a margin, as booleans).
import scipy.stats.sampling as _smg
import scipy.stats.qmc as _qmg
_MENV.update({"_smg": _smg, "_qmg": _qmg})
_GF = "f=lambda a: [float(v) for v in np.atleast_1d(a)]\n"
_GX = "xs=np.array([-3.0, -0.4, 0.3, 1.7]); ps=[0.1, 0.5, 0.7, 0.95]\n"
_GREP = "rep=lambda D: [f(D.pdf(xs)), f(D.cdf(xs)), f(D.icdf(ps)), float(D.mean()), float(D.variance()), float(D.entropy()), [float(v) for v in D.support()]]\n"
case("gap.st_methods", "_x=[1.2,3.4,2.2,5.1,4.4,3.9,2.8]; _g=lambda: np.random.default_rng(31)\n_bm=st.BootstrapMethod(n_resamples=300, method='percentile'); _bd=st.BootstrapMethod(); _mm=st.MonteCarloMethod(n_resamples=400); _md=st.MonteCarloMethod()\n_b=st.bootstrap((_x,), lambda a,axis: np.mean(a,axis=axis), n_resamples=_bm.n_resamples, method=_bm.method, rng=_g())\n_rg=_g(); _mc=st.monte_carlo_test(_x, lambda size: _rg.normal(3.0, 1.5, size=size), lambda a,axis: np.mean(a,axis=axis), n_resamples=_mm.n_resamples)\nr=[[_bm.n_resamples,_bm.method,_bd.n_resamples,_bd.method,_mm.n_resamples,_md.n_resamples],[float(_b.confidence_interval.low),float(_b.confidence_interval.high),float(_b.standard_error)],[float(_mc.statistic),float(_mc.pvalue)]]")
case("gap.st_logistic_uniform", _GF + _GX + _GREP + "r=[rep(st.Logistic()), rep(st.Uniform(a=-1.0, b=3.0))]")
case("gap.st_abs", _GF + _GX + _GREP + "r=[rep(st.abs(st.Normal(mu=1.0, sigma=2.0))), rep(st.abs(st.Normal(mu=-0.5, sigma=1.5)))]")
case("gap.st_erlang", _GF + "_e=st.erlang(3, loc=0.5, scale=2.0); _q=[0.05, 0.3, 0.5, 0.9]; _xs=[-1.0, 0.5, 1.0, 3.0, 8.0]\nr=[f(_e.pdf(_xs)), f(_e.cdf(_xs)), f(_e.sf(_xs)), f(_e.ppf(_q)), f(_e.isf(_q)), [float(v) for v in _e.stats('mvsk')], float(st.erlang.entropy(2, scale=1.5))]")
case("gap.st_mvsdist", _GF + "_n=[1.5,2.5,2.0,4.5,3.1,3.9,2.2,5.0]; _b=[((i*37)%101)/10.0 for i in range(1100)]\nrep=lambda g: [float(g.mean()), float(g.std()), [float(v) for v in g.interval(0.9)], float(g.pdf(2.0)), float(g.cdf(3.0))]\nr=[[rep(g) for g in st.mvsdist(_n)], [rep(g) for g in st.mvsdist(_b)]]")
case("gap.st_rv_continuous", _GF + "class _Tri(st.rv_continuous):\n    def _pdf(self, x): return 2.0*x\n_t=_Tri(a=0.0, b=1.0, name='tri'); _xs=[-0.5, 0.2, 0.5, 0.9, 1.5]; _q=[0.1, 0.5, 0.7, 0.95]\nr=[f(_t.pdf(_xs)), f(_t.cdf(_xs)), f(_t.sf(_xs)), f(_t.logpdf([0.3, 0.8])), f(_t.ppf(_q)), f(_t.isf(_q)), float(_t.mean()), float(_t.var()), [float(v) for v in _t.support()]]")
case("gap.st_rv_discrete", _GF + "_d=st.rv_discrete(values=([1, 2, 4, 7], [0.1, 0.2, 0.3, 0.4])); _k=[0, 1, 2, 3, 4, 7, 8]\nr=[f(_d.pmf(_k)), f(_d.cdf(_k)), f(_d.sf(_k)), f(_d.ppf([0.05, 0.1, 0.3, 0.31, 0.6, 0.61, 0.99])), float(_d.mean()), float(_d.var()), [float(v) for v in _d.support()]]")
_GU = "class _N:\n    def pdf(self, x): return float(np.exp(-0.5*x*x)/np.sqrt(2*np.pi))\n    def dpdf(self, x): return float(-x*np.exp(-0.5*x*x)/np.sqrt(2*np.pi))\n    def cdf(self, x): return float(0.5*(1+sp.erf(x/np.sqrt(2))))\n_us=[0.001, 0.01, 0.2, 0.5, 0.77, 0.9, 0.999]\n"
case("gap.sm_numinvpoly", _GU + "_s=_smg.NumericalInversePolynomial(_N(), domain=(-9.0, 9.0), u_resolution=1e-12)\nr=[[float(_s.ppf(u)) for u in _us], [float(_s.cdf(x)) for x in (-2.0, 0.0, 0.5, 3.0)], bool(_s.u_error()[0] < 1e-9)]")
case("gap.sm_tdr", _GU + "_s=_smg.TransformedDensityRejection(_N(), domain=(-9.0, 9.0), random_state=np.random.default_rng(3)); _v=_s.rvs(2000)\nr=[list(_v.shape), bool(abs(_v.mean()) < 0.15), bool(abs(_v.var() - 1.0) < 0.2), bool(_v.min() > -9.0 and _v.max() < 9.0)]")
case("gap.sm_sru", _GU + "_s=_smg.SimpleRatioUniforms(_N(), mode=0.0, domain=(-9.0, 9.0), random_state=np.random.default_rng(4)); _v=_s.rvs(2000)\nr=[list(_v.shape), bool(abs(_v.mean()) < 0.15), bool(abs(_v.var() - 1.0) < 0.2), bool(_v.min() > -9.0 and _v.max() < 9.0)]")
case("gap.sm_alias", "_pv=[0.1, 0.25, 0.05, 0.4, 0.2]; _s=_smg.DiscreteAliasUrn(_pv, random_state=np.random.default_rng(5)); _k=_s.rvs(5000)\nr=[list(_k.shape), int(_k.min()), int(_k.max()), bool(np.abs(np.bincount(_k)/5000.0 - np.array(_pv)).max() < 0.03)]")
case("gap.sm_fgi", "_us=[0.001, 0.01, 0.2, 0.5, 0.77, 0.9, 0.999]; _s=_smg.FastGeneratorInversion(st.norm(loc=1.0, scale=2.0))\n_s.random_state=np.random.default_rng(6); _v=_s.rvs(2000)\nr=[[float(_s.ppf(u)) for u in _us], float(_s.loc), float(_s.scale), bool(abs(_v.mean() - 1.0) < 0.3), bool(abs(_v.std() - 2.0) < 0.3), bool(_s.evaluate_error()[0] < 1e-8)]")
_GN = "_F=lambda x: np.array([2*x[0] + x[1]**3 - 3, x[0]**3 + 2*x[1] - 3])\n"
case("gap.op_broyden_krylov", _GN + "_ns=so._nonlin.nonlin_solve\nr=[_ns(_F, [0.0, 0.0], jacobian=so.BroydenFirst(), f_tol=1e-12).tolist(), _ns(_F, [0.0, 0.0], jacobian=so.KrylovJacobian(), f_tol=1e-12).tolist(), _ns(_F, [2.0, -1.0], jacobian=so.BroydenFirst(alpha=0.1), f_tol=1e-12).tolist()]")
case("gap.op_result_classes", "_o=so.OptimizeResult(x=np.array([1.0, 2.0]), fun=3.0, nit=4, nfev=9, njev=2, status=0, success=True, message='ok')\n_, _rr = so.brentq(lambda x: x**3 - 2, 0, 5, full_output=True); _r2 = so.RootResults(root=1.5, iterations=3, function_calls=7, flag=0, method='x')\n_m=so.minimize(lambda x: (x[0]-1)**2 + (x[1]+2)**2, [0.0, 0.0], method='BFGS')\nr=[[_o.x.tolist(), _o.fun, _o.nit, _o.nfev, _o.njev, _o.status, _o.success, _o.message, _o.get('jac'), _o['success']], [isinstance(_rr, so.RootResults), _rr.root, _rr.iterations, _rr.function_calls, _rr.converged], [_r2.root, _r2.iterations, _r2.function_calls, _r2.converged], [isinstance(_m, so.OptimizeResult), bool(_m.success), [round(float(v), 6) for v in _m.x]]]")
case("gap.op_hessian_update", "_h=so.BFGS(); _h.initialize(2, 'hess'); _h.update(np.array([0.5, 0.2]), np.array([1.0, 0.1])); _h.update(np.array([-0.3, 0.4]), np.array([0.2, 0.9]))\n_i=so.BFGS(); _i.initialize(2, 'inv_hess'); _i.update(np.array([0.5, 0.2]), np.array([1.0, 0.1]))\nr=[isinstance(_h, so.HessianUpdateStrategy), _h.get_matrix().tolist(), _h.dot(np.array([1.0, 2.0])).tolist(), _i.get_matrix().tolist(), isinstance(so.SR1(), so.HessianUpdateStrategy)]")
_GO = "_f=lambda t, y: [y[1], -y[0] - 0.1 * y[1]]\n_s=si.RK45(_f, 0.0, [1.0, 0.0], 5.0, rtol=1e-6, atol=1e-9); _ts=[_s.t]; _ints=[]\nfor _ in range(6):\n    _s.step(); _d=_s.dense_output(); _ints.append(_d); _ts.append(_s.t)\n"
case("gap.it_ode_classes", _GO + "_sol=si.OdeSolution(_ts, _ints); _mid=0.5*(_ts[3]+_ts[4])\nr=[isinstance(_s, si.OdeSolver), isinstance(_d, si.DenseOutput), isinstance(_sol, si.OdeSolution), _ts, [float(_d.t_min), float(_d.t_max)], _d(0.5*(_d.t_min+_d.t_max)).tolist(), [_sol(t).tolist() for t in (0.0, _ts[2], _mid, _ts[-1])], _sol(np.array([0.1, 0.2, _ts[5]+0.01])).tolist()]")
case("gap.ms_aliases", "import scipy.stats.mstats as _m\n_a=np.ma.array([1.2,3.4,2.2,5.1,4.4,3.9,2.8,6.0], mask=[0,0,1,0,0,0,0,0]); _b=np.ma.array([2.5,6.1,4.9,5.5,7.2,6.6,3.0], mask=[0,0,0,1,0,0,0]); _f=lambda t: [float(t[0]), float(t[1])]\nr=[_f(_m.ttest_onesamp(_a, 3.0)), _f(_m.ttest_onesamp(_a, 3.0, alternative='less')), _f(_m.kruskalwallis(_a, _b)), [None if v is np.ma.masked else float(v) for v in _m.meppf(_a)], [None if v is np.ma.masked else float(v) for v in _m.meppf(_a, alpha=0.3, beta=0.7)]]")
case("gap.ip_bivariate", "_k=sip.BivariateSpline._from_tck((np.array([0, 0, 1, 1.0]), np.array([0, 0, 1, 1.0]), np.array([0, 1, 2, 4.0]), 1, 1)); _c=sip.BivariateSpline._from_tck((np.array([0, 0, 0, 0, 0.5, 1, 1, 1, 1.0]), np.array([0, 0, 0, 0, 1, 1, 1, 1.0]), np.arange(20.0)/7.0, 3, 3))\nr=[[float(_k.ev(a, b)) for a, b in ((0.3, 0.6), (0.0, 1.0), (1.0, 0.2))], float(_k.integral(0, 1, 0, 1)), [k.tolist() for k in _k.get_knots()], _k.get_coeffs().tolist(), [float(_c.ev(a, b)) for a, b in ((0.3, 0.6), (0.7, 0.2))], [float(_c.ev(a, b, dx=1)) for a, b in ((0.3, 0.6), (0.7, 0.2))], float(_c.integral(0.1, 0.8, 0.2, 0.9)), isinstance(_k, sip.BivariateSpline)]")
case("gap.io_netcdf_variable", "from scipy.io import netcdf_file as _nc, netcdf_variable as _nv\n_f=io.BytesIO(); _n=_nc(_f, 'w', version=1, mmap=False); _n.createDimension('t', None); _n.createDimension('x', 3); _n.createDimension('y', 2)\n_a=_n.createVariable('a', 'd', ('y', 'x')); _a[:]=np.arange(6.0).reshape(2, 3); _a.units='m'\n_r=_n.createVariable('r', 'f', ('t', 'x')); _r[:]=np.arange(6, dtype='f').reshape(2, 3); _b=_n.createVariable('b', 'i', ('x',)); _b[:]=[1, 2, 3]\n_n.flush(); _bytes=_f.getvalue(); _n.close(); _m=_nc(io.BytesIO(_bytes), 'r', mmap=False)\nr=[[isinstance(v, _nv), v.typecode(), list(v.dimensions), list(v.shape), bool(v.isrec), [float(t) for t in np.ravel(v[:])]] for v in (_m.variables['a'], _m.variables['r'], _m.variables['b'])]")
case("gap.io_arff_metadata", "import io as _io\nfrom scipy.io import arff as _arff\n_d, _m = _arff.loadarff(_io.StringIO('% comment\\n@RELATION foo\\n@ATTRIBUTE width  NUMERIC\\n@ATTRIBUTE height REAL\\n@ATTRIBUTE color  {red,green,blue}\\n@ATTRIBUTE n INTEGER\\n@ATTRIBUTE when DATE \"yyyy-MM-dd\"\\n@DATA\\n5.0,3.25,blue,1,2020-01-05\\n4.5,?,green,2,2021-12-31\\n?,1,red,?,2022-03-04\\n'))\nr=[isinstance(_m, _arff.MetaData), _m.name, list(_m.names()), list(_m.types()), list(_m['color'][1]), _m['width'][0], _m['when'][0]]")
case("gap.sx_superlu", "_a=sps_.csc_matrix(np.array([[4.0, 1, 0, 0], [1, 3, 1, 0], [0, 1, 2, 1], [0, 0, 1, 5]])); _lu=spl.splu(_a)\nr=[isinstance(_lu, spl.SuperLU), list(_lu.shape), _lu.solve(np.array([1.0, 2, 3, 4])).tolist(), _lu.solve(np.array([0.0, 0, 1, 0])).tolist(), (_a @ _lu.solve(np.array([1.0, 2, 3, 4]))).tolist()]")
_GK = "_d=[[0.1, 0.2], [0.9, 0.4], [0.5, 0.5], [0.3, 0.8], [0.7, 0.1], [0.45, 0.95], [0.05, 0.6]]; _t=sps.cKDTree(_d)\n"
case("gap.sd_ckdtree", _GK + "_q=[[0.52, 0.437], [0.013, 0.021], [1.0, 0.973]]\nr=[[[[np.atleast_1d(a).tolist() for a in _t.query(q, k=k, p=p)] for q in _q] for k, p in ((1, 2), (3, 2), (4, 1), (2, float('inf')))], [sorted(_t.query_ball_point(q, 0.4)) for q in _q], sorted([list(map(int, p)) for p in _t.query_pairs(0.52)]), int(_t.count_neighbors(sps.cKDTree(_q), 0.8)), _t.n, _t.m]")
case("gap.st_qmc_engine", "_so=_qmg.Sobol(3, scramble=False); _a=_so.random(5).tolist(); _so.reset(); _so.fast_forward(2); _b=_so.random(3).tolist()\n_lh=_qmg.LatinHypercube(2, rng=11); _c=_lh.random(4); _lh.reset(); _d=_lh.random(4)\nr=[isinstance(_so, _qmg.QMCEngine), isinstance(_lh, _qmg.QMCEngine), _a, _b, [int(_so.num_generated), int(_lh.num_generated)], bool(np.array_equal(_c, _d)), [sorted(int(v) for v in np.floor(_c[:, j]*4)) for j in range(2)]]")
case("gap.la_linalgerror", "def _e(f):\n    try:\n        f(); return 'none'\n    except sl.LinAlgError as e:\n        return type(e).__name__\nr=[_e(lambda: sl.inv(np.zeros((2, 2)))), _e(lambda: sl.solve(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([1.0, 2.0]))), _e(lambda: sl.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))), _e(lambda: sl.inv(np.eye(2)))]")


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


def run(code, name=''):
    env = {**globals().get("_MENV", {}), "np": np, "sc": sc, "sl": sl, "sp": sp, "sp_fft": sp_fft, "si": si, "so": so, "io": io, "c2": c2, "inf": float("inf"), "nan": float("nan")}
    try:
        exec(code, env)
        value = plain(env["r"])
        return repr(sig(value, 10, 1e-12) if name.startswith("la.") else value)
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
            result = run(code, name)
            assert "\t" not in result and "\n" not in result, name
            assert "\t" not in name and "\n" not in name, name
            f.write(f"{name}\t{result}\n")
    print(f"wrote {out}: {len(CASES)} cases")


if __name__ == "__main__":
    main()
