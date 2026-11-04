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
    env = {"np": np, "sc": sc, "sl": sl, "io": io, "c2": c2}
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
