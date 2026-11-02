#!/usr/bin/env python3
"""Generate `benches/catalog/generated.rs`: one Rust-vs-Fortran benchmark case
per routine, built from the reference Fortran sources and the Rust signatures.

For every routine in `SRC/`, `BLAS/SRC/` and `TESTING/MATGEN/` the generator

  * parses the Fortran header and declarations (argument types, ranks) and the
    `\\param` documentation (array dimensions),
  * parses the Rust signature published by rustdoc (`/tmp/lapack-rs-translate/
    gen/sigs.json`, built by `translate/sigs.py --build`),
  * picks sizes and values for every argument (see `scalar_value`/`fill`), and
  * emits the Fortran call (FFI) and the Rust call over identical data.

Routines it cannot build a call for are listed in `catalog/skipped.txt` with
the reason. The harness (`benches/catalog.rs`) qualifies every case in a child
process before timing it, so a case the generator got wrong is reported, not
fatal.

Usage:  python3 tools/gen_bench_catalog.py [--only REGEX]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.dirname(HERE)
REPO = os.path.dirname(CRATE)
REF = os.path.join(REPO, "external", "lapack")
WORK = "/tmp/lapack-rs-translate"
sys.path.insert(0, os.path.join(HERE, "translate"))

# ---------------------------------------------------------------- inputs


def ensure_work_dir():
    os.makedirs(f"{WORK}/split", exist_ok=True)
    os.makedirs(f"{WORK}/gen", exist_ok=True)
    for d in ("SRC", "BLAS/SRC", "TESTING/MATGEN"):
        for f in glob.glob(f"{REF}/{d}/*.f"):
            dst = f"{WORK}/split/{os.path.basename(f)}"
            if not os.path.exists(dst):
                shutil.copy(f, dst)


ensure_work_dir()
from gen_fn import Routine, split_top  # noqa: E402

SIGS = json.load(open(f"{WORK}/gen/sigs.json"))


def _plain(decl):
    """Kernels that take views (`&impl AsMat<T>`) accept a `FortranArray` too: the catalog calls them with one."""
    decl = re.sub(r"&mut impl AsMatMut<([^<>]*(?:<[^<>]*>)?)>", r"&mut FortranArray<\1>", decl)
    decl = re.sub(r"&impl AsMat<([^<>]*(?:<[^<>]*>)?)>", r"&FortranArray<\1>", decl)
    return re.sub(r"<(?:Complex<(f32|f64)>|(f32|f64)) as Scalar>::Real", lambda m: m.group(1) or m.group(2), decl)


for _k, _v in SIGS.items():
    SIGS[_k] = [_v[0], _plain(_v[1])] + list(_v[2:])


def source_files():
    out = []
    for d in ("SRC", "BLAS/SRC", "TESTING/MATGEN"):
        out += sorted(glob.glob(f"{REF}/{d}/*.f"))
    return out


# --------------------------------------------------------------- docs


def parse_docs(path):
    """name -> (intent, dimension text or None) from the `\\param` blocks."""
    docs = {}
    cur = None
    for line in open(path, errors="replace"):
        m = re.match(r"\*>\s*\\param\[(\w+(?:,\w+)?)\]\s+(\w+)", line)
        if m:
            cur = m.group(2).upper()
            docs[cur] = [m.group(1), None, ""]
            continue
        if cur and line.startswith("*>"):
            d = re.search(r"dimension\s*(\(.*)", line, re.I)
            if d and docs[cur][1] is None:
                docs[cur][1] = d.group(1)
            docs[cur][2] += line[2:]
        elif cur and not line.startswith("*>"):
            if line.startswith("*  ====") or line.strip() == "*":
                pass
    # BLAS wording: "dimension at least ( ( n*( n + 1 ) )/2 )", possibly on the next line
    for d in docs.values():
        if d[1] is None:
            m = re.search(r"dimension\s*(?:at\s+least)?\s*(\(.*)", re.sub(r"\s+", " ", d[2]), re.I)
            if m:
                d[1] = m.group(1)
    return docs


def paren_content(s):
    """Content of the leading balanced parenthesis of `s`."""
    depth = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return s[1:i]
    return None


# ----------------------------------------------------------- categories

LEVEL1 = {
    "axpy", "copy", "dot", "dotc", "dotu", "scal", "swap", "asum", "nrm2", "iamax",
    "rot", "rotm", "dsdot", "sdsdot", "axpby", "csrot", "zdrot", "csscal", "zdscal",
    "cabs1", "rotg", "rotmg", "dzasum", "scasum",
}
LEVEL2 = {
    "gemv", "gbmv", "symv", "hemv", "sbmv", "hbmv", "spmv", "hpmv", "trmv", "tbmv",
    "tpmv", "trsv", "tbsv", "tpsv", "ger", "geru", "gerc", "syr", "her", "spr", "hpr",
    "syr2", "her2", "spr2", "hpr2", "skewsymv", "skewsyr2",
}
LEVEL3 = {
    "gemm", "symm", "hemm", "syrk", "herk", "syr2k", "her2k", "trmm", "trsm", "gemmtr",
    "skewsymm", "skewsyr2k",
}
HEAVY = re.compile(
    r"^(geev|geevx|gees|geesx|gesvd|gesdd|gesvdx|gesvj|gejsv|gesvdq|syev|syevd|syevr|syevx|"
    r"heev|heevd|heevr|heevx|gelsd|gelss|gelsy|gglse|ggglm|ggev|ggev3|ggevx|gges|gges3|ggesx|"
    r"hseqr|spev|spevd|spevx|hpev|hpevd|hpevx|sbev|sbevd|sbevx|hbev|hbevd|hbevx|stev|stevd|"
    r"stevr|stevx|stedc|stemr|steqr|stein|trevc|trevc3|hsein|tgevc|tgsen|trsen|ggsvd3|"
    r"gghrd|gghd3|hgeqz|laqz0|syevd_2stage|syev_2stage|heevd_2stage|gesvdx|bdsqr|bdsdc|"
    r"bdsvdx|gbbrd|gebrd|sytrd|hetrd|gehrd|orghr|ormhr|sygvd|hegvd|sygv|hegv|sygvx|hegvx|"
    r"spgv|spgvd|spgvx|sbgv|sbgvd|sbgvx|gesvdx|getrf|gesv|gesvx)$"
)
BAND_NAMES = {"KL", "KU", "KD", "KA", "KB"}


def root_of(name):
    """BLAS/LAPACK name without its precision prefix(es)."""
    n = name.lower()
    for pre in ("ds", "sd", "zc", "cz", "dz", "sc", "zd", "cs"):
        if n.startswith(pre) and n[2:] in LEVEL1 | LEVEL2 | LEVEL3:
            return n[2:]
    return n[1:]


def size_for(name):
    r = root_of(name)
    if r in LEVEL1:
        return 100_000
    if r in LEVEL2:
        return 1000
    if r in LEVEL3:
        return 200
    if HEAVY.match(r):
        return 64
    return 128


# ------------------------------------------------------- scalar values


class Ctx:
    """Everything known about one routine while it is being generated."""

    def __init__(self, rt, docs, n):
        self.rt = rt
        self.docs = docs
        self.n = n
        self.bw = min(8, n - 1)
        self.lw = max(4096, 8 * n * n + 64 * n)  # workspace length
        self.liw = 40 * n + 200
        self.env = {}


INT_VALUES = {
    "NRHS": "8", "NB": "32", "NBMIN": "8", "NX": "16", "ILO": "1", "IL": "1", "IJOB": "1",
    "ITYPE": "1", "ISGN": "1", "INCX": "1", "INCY": "1", "INCV": "1", "INCW": "1",
    "ITER": "0", "IDIST": "2", "MODE": "3", "NS": "4", "IBEG": "1", "ISPEC": "1",
    "NPIV": "0", "NSHIFT": "4", "KTOP": "1", "NW": "8", "NSVAL": "4", "NU": "1",
    "NRHS_": "8", "ORDER": "1", "INFO": "0", "KBOT": "N", "J": "1", "I": "1",
    "N1": "N/2", "N2": "N-N/2", "N3": "0", "NCC": "0", "NCVT": "N", "NRU": "N",
    "IHI": "N", "IU": "N", "ICOMPQ": "0", "QSIZ": "N", "CUTPNT": "N/2", "TLVLS": "1",
    "CURLVL": "1", "CURPBM": "1", "SMLSIZ": "25", "NL": "N/2", "NR": "N-N/2",
    "SQRE": "0", "ISIGN": "1", "IWANTZ": "1", "IPIV_": "1", "KNOTS": "0", "MM": "N",
    "NSPLIT": "0", "ISPLIT_": "0", "IFIRST": "1", "ILAST": "N", "IRANGE": "1",
    "IRSIGN": "1", "MSTEP": "1", "INCX1": "1", "INCX2": "1", "NN": "N", "NVAL": "N", "TYPE": "1", "PRTYPE": "1", "KOUNT": "0",
}

REAL_VALUES = {
    "ALPHA": "1.25", "BETA": "0.5", "ABSTOL": "0.0", "VL": "-1.0e3", "VU": "1.0e3",
    "ANORM": "1.0", "RCOND": "1.0e-10", "TOL": "1.0e-12", "TOLB": "1.0e-12",
    "SIGMA": "0.5", "RHO": "0.5", "SCALE": "1.0", "EPS": "1.0e-15", "SFMIN": "1.0e-300",
    "THRESH": "0.1", "C": "0.6", "S": "0.8", "CS": "0.6", "SN": "0.8", "COND": "10.0",
    "DMAX": "1.0", "ANRM": "1.0", "BIGNUM": "1.0e30", "SMLNUM": "1.0e-30", "TOLR": "0.0",
    "WX": "0.5", "WY": "0.5", "SPARSE": "0.0", "CUTOFF": "0.0", "PIVMIN": "1.0e-30", "SPDIAM": "10.0",
    "SAFMIN": "1.0e-300", "DLAMBDA": "1.0", "SSMIN": "0.0", "TAU": "1.5", "X": "0.5",
    "Y": "0.25", "Z": "0.125", "F": "0.5", "G": "0.25", "H": "0.75", "A": "0.5", "B": "0.25",
    "R": "1.0", "DELTA": "0.5", "P": "0.5", "Q": "0.25", "T": "0.5", "PHI": "0.5",
    "CND": "10.0", "TMAX": "1.0e3", "FACTOR": "1.0", "ORGNRM": "1.0",
}

CHAR_VALUES = {
    "UPLO": "L", "TRANS": "N", "TRANSA": "N", "TRANSB": "N", "TRANSR": "N", "TRANA": "N",
    "TRANB": "N", "DIAG": "N", "SIDE": "L", "NORM": "1", "JOBZ": "V", "COMPZ": "I",
    "COMPQ": "I", "JOBVL": "V", "JOBVR": "V", "JOBU": "S", "JOBVT": "S", "JOBV": "V",
    "JOBA": "A", "JOBU_": "U", "RANGE": "A", "ORDER": "B", "EQUED": "N", "FACT": "N",
    "VECT": "Q", "STOREV": "C", "DIRECT": "F", "SORT": "N", "SENSE": "N", "BALANC": "N",
    "JOB": "E", "HOWMNY": "A", "PACK": "N", "DIST": "U", "SYM": "S", "PIVTNG": "N",
    "GRADE": "N", "RSIGN": "T", "INIT": "I", "SIM": "F", "UPPER": "F", "NORMIN": "N",
    "CMACH": "E", "JOBVS": "V", "JOBQ": "Q", "JOBR": "R", "JOBT": "T", "COMPUTEV": "V",
    "ID": "N", "TYP": "N", "JOBVSL": "V", "JOBVSR": "V", "JOBP": "P", "JOBY": "Y",
    "JOBS": "S", "JOBD": "D", "JOBF": "F", "JOBCOMP": "C", "TRANSG": "N", "EIGSUP": "N",
    "LOWER": "L", "REPORT": "N", "SIGNS": "O", "ITRANSA": "N", "REP": "R", "RANK": "N",
}



# ---------------------------------------------------- argument contracts
#
# The generic values above are right for most routines. The routines below document
# a stricter contract (a valid `JOB`, a permutation, sorted data, dimensions that
# only fit a smaller `N`, ...); calling them with the generic values makes the
# reference stop in XERBLA or run off its arrays, which says nothing about speed.
# Keys are routine names without the precision prefix.


def _lg(n):
    return max(1, (n - 1).bit_length())


# Internal steps whose arguments describe a state only their driver can build.
SKIP_ROUTINES = {
    "tgsja": "needs the K, L and triangular factors that ?ggsvp3 produces",
    "lals0": "internal step of lalsa: needs the divide-and-conquer tree state",
    "lalsa": "internal step of lalsd: needs the divide-and-conquer tree state",
    "laed0_merge_pair": "one merge step of laed0_br: its arguments describe the merge tree",
}

SCALAR_OVERRIDES = {
    "gebal": {"JOB": "B"}, "gebak": {"JOB": "B"}, "ggbal": {"JOB": "B"}, "ggbak": {"JOB": "B"},
    "lagts": {"JOB": "1"},
    "lahilb": {"N": "6"},
    "lascl": {"TYPE": "G"},
    "gejsv": {"JOBA": "C", "JOBU": "U", "JOBV": "V", "JOBR": "N", "JOBT": "N", "JOBP": "N"},
    "laqz0": {"WANTS": "S", "WANTQ": "I", "WANTZ": "I", "REC": "0"},
    "syconv": {"WAY": "C"}, "syconvf": {"WAY": "C"}, "syconvf_rook": {"WAY": "C"},
    "trsen": {"COMPQ": "V"},
    "lacon": {"KASE": "0"},
    "laein": {"WI": "0.0"},
    # xLAQZ2/3/4 are numbered differently in the real and complex families
    "dlaqz4": {"NSHIFTS": "4", "NBLOCK_DESIRED": "32"}, "slaqz4": {"NSHIFTS": "4", "NBLOCK_DESIRED": "32"},
    "claqz3": {"NSHIFTS": "4", "NBLOCK_DESIRED": "32"}, "zlaqz3": {"NSHIFTS": "4", "NBLOCK_DESIRED": "32"},
    **{nm: {"K": "10", "ISTARTM": "1", "ISTOPM": lambda n: str(n), "IHI": lambda n: str(n), "NQ": lambda n: str(n),
            "QSTART": "1", "NZ": lambda n: str(n), "ZSTART": "1"} for nm in ("dlaqz2", "slaqz2", "claqz1", "zlaqz1")},
    "larfb_gett": {"IDENT": "N"},
    "la_geamv": {"TRANS": "111"}, "la_gbamv": {"TRANS": "111"},
    "la_syamv": {"UPLO": "122"}, "la_heamv": {"UPLO": "122"},
    "hbtrd": {"VECT": "N"}, "sbtrd": {"VECT": "N"}, "hbgst": {"VECT": "N"}, "sbgst": {"VECT": "N"},
    "ggsvd3": {"JOBU": "U", "JOBV": "V", "JOBQ": "Q"}, "ggsvp3": {"JOBU": "U", "JOBV": "V", "JOBQ": "Q"},
    "tgsja": {"JOBU": "U", "JOBV": "V", "JOBQ": "Q"},
    "laqp2": {"OFFSET": "0"},
    "hb2st_kernels": {"TTYPE": "1", "ST": "2", "ED": "33", "SWEEP": "1", "IB": "32"},
    "sb2st_kernels": {"TTYPE": "1", "ST": "2", "ED": "33", "SWEEP": "1", "IB": "32"},
    "larrf_tgk": {"REP": "L"},
    "larrd": {"PIVMIN": "1e-30", "NSPLIT": "1", "RELTOL": "1e-4", "RANGE": "A", "ORDER": "B"},
    "tgex2": {"J1": "1", "N1": "1", "N2": "1"},
    "lacn2": {"KASE": "0"}, "gtts2": {"ITRANS": "0"},
    "ormr3": {"K": lambda n: str(n // 2), "L": lambda n: str(n // 2)},
    "ormrz": {"K": lambda n: str(n // 2), "L": lambda n: str(n // 2)},
    "unmr3": {"K": lambda n: str(n // 2), "L": lambda n: str(n // 2)},
    "unmrz": {"K": lambda n: str(n // 2), "L": lambda n: str(n // 2)},
    "latm2": {"IGRADE": "0", "IPVTNG": "0"},
    "lakf2": {"M": "8", "N": "8", "LDA": "8", "LDB": "8", "LDZ": "128"},
    "larrb_tgk": {"OFFSET": "0"},
    "lasq3": {"I0": "1", "N0": lambda n: str(n), "PP": "0", "TTYPE": "0", "NFAIL": "0", "NDIV": "0"},
    "bbcsd": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 4)},
    "orbdb": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 4)},
    "unbdb": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 4)},
    "orbdb1": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 4)},
    "unbdb1": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 4)},
    "orbdb2": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 2)},
    "unbdb2": {"P": lambda n: str(n // 2), "Q": lambda n: str(n // 2)},
    "gelq": {"TSIZE": lambda n: str(n * n + 64)},
    "geqr": {"TSIZE": lambda n: str(n * n + 64)},
    "gemlq": {"TSIZE": lambda n: str(n * n + 64)},
    "gemqr": {"TSIZE": lambda n: str(n * n + 64)},
    "getsqrhrt": {"MB1": lambda n: str(2 * n)},
    "ungtsqr": {"MB": lambda n: str(2 * n)}, "orgtsqr": {"MB": lambda n: str(2 * n)},
    "ungtsqr_row": {"MB": lambda n: str(2 * n)}, "orgtsqr_row": {"MB": lambda n: str(2 * n)},
    "gesdd": {"JOBZ": "A"},
    "gesvdx": {"JOBU": "V", "JOBVT": "V"},
    "gesvdq": {"JOBR": "N"},
    "gesvj": {"JOBA": "G", "JOBU": "U", "JOBV": "V"},
    "sytrf_aa_2stage": {"LTB": lambda n: str((3 * 64 + 1) * n)},
    "hetrf_aa_2stage": {"LTB": lambda n: str((3 * 64 + 1) * n)},
    "sytrs_aa_2stage": {"LTB": lambda n: str((3 * 64 + 1) * n)},
    "hetrs_aa_2stage": {"LTB": lambda n: str((3 * 64 + 1) * n)},
    "sysv_aa_2stage": {"LTB": lambda n: str((3 * 64 + 1) * n)},
    "hesv_aa_2stage": {"LTB": lambda n: str((3 * 64 + 1) * n)},
    "la_gerfsx_extended": {"TRANS_TYPE": "111", "PREC_TYPE": "213"},
    "la_gbrfsx_extended": {"TRANS_TYPE": "111", "PREC_TYPE": "213"},
    "lasd1": {"NR": lambda n: str(n - n // 2 - 1)}, "lasd2": {"NR": lambda n: str(n - n // 2 - 1)},
    "lasd3": {"NR": lambda n: str(n - n // 2 - 1)}, "lasd6": {"NR": lambda n: str(n - n // 2 - 1)},
    "lasd7": {"NR": lambda n: str(n - n // 2 - 1)}, "lals0": {"NR": lambda n: str(n - n // 2 - 1)},
    "laqps": {"OFFSET": "0"},
    "larzb": {"DIRECT": "B", "STOREV": "R"}, "larzt": {"DIRECT": "B", "STOREV": "R"},
    "lasr": {"PIVOT": "V"},
    "lasrt": {"ID": "I"},
    "trexc": {"COMPQ": "V"},
    "lahilb": {"N": "8", "LDA": "8", "LDX": "8", "LDB": "8"},
    "latme": {"KL": lambda n: str(n - 1), "KU": lambda n: str(n - 1)},
    "gesvdmr3": {"JOBU": "V", "JOBV": "V", "JOBVT": "V"},
    "latdf": {"N": "8", "LDZ": "8"},
    "lasy2": {"N1": "2", "N2": "2"},
    "lasyf_aa": {"J1": "1"}, "lahef_aa": {"J1": "1"},
    "lamrg": {"DTRD1": "1", "DTRD2": "1", "STRD1": "1", "STRD2": "1"},
    "larrb": {"OFFSET": "0"}, "larrj": {"OFFSET": "0"},
    "bdsvdmr3": {"LDZ": lambda n: str(2 * n)}, "bdsvdmr3_work": {"LDZ": lambda n: str(2 * n)},
    "bdsvdx": {"LDZ": lambda n: str(2 * n)},
    "sytrd_2stage": {"VECT": "N", "LHOUS2": lambda n: str(8 * n * n)},
    "hetrd_2stage": {"VECT": "N", "LHOUS2": lambda n: str(8 * n * n)},
    "lasq4": {"I0": "1", "N0": lambda n: str(n), "N0IN": lambda n: str(n), "PP": "0", "TTYPE": "0"},
}

# Array dimensions the documentation gives in terms of arguments the generator cannot evaluate.
DIM_OVERRIDES = {
    "opmtr": {"AP": lambda n, sc: [n * (n + 1) // 2]},
    "upmtr": {"AP": lambda n, sc: [n * (n + 1) // 2]},
    "tftri": {"A": lambda n, sc: [n * (n + 1) // 2]},
    "laed3": {"S": lambda n, sc: [(n // 2 + 1) * n], "Q2": lambda n, sc: [n * n]},
    "larot": {"A": lambda n, sc: [2 * n * n]},
    "sfrk": {"C": lambda n, sc: [n * (n + 1) // 2]},
    "hfrk": {"C": lambda n, sc: [n * (n + 1) // 2]},
    "trttf": {"ARF": lambda n, sc: [n * (n + 1) // 2]},
    "bdtgk": {"DTGK": lambda n, sc: [4 * n], "ETGK": lambda n, sc: [4 * n], "GERSCH": lambda n, sc: [4 * n]},
    "bdsvdx": {"Z": lambda n, sc: [2 * n, n + 1]},
    "larrb": {"WGAP": lambda n, sc: [n]},
    "steqr_boundary_br": {"Q": lambda n, sc: [n, n]},
    "laed0": {"IWORK": lambda n, sc: [6 + 6 * n + 5 * n * _lg(n)],
              "WORK": lambda n, sc: [1 + 3 * n + 2 * n * _lg(n) + 3 * n * n]},
}

# Initial contents. `{ty}` is the element type, `{total}` the length, `{n}` the order.
FILL_OVERRIDES = {
    "laed1": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)", "INDXQ": "perm_halves({total}, {n} / 2)"},
    "laed7": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)", "INDXQ": "perm_halves({total}, {n} / 2)"},
    "laed8": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)", "INDXQ": "perm_halves({total}, {n} / 2)"},
    "laed0": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)"},
    "laed2": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)", "INDXQ": "perm_halves({total}, {n} / 2)"},
    "laed7_br": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)", "INDXQ": "perm_halves({total}, {n} / 2)"},
    "laed8_br": {"D": "ascending_halves::<{ty}>({total}, {n} / 2)", "INDXQ": "perm_halves({total}, {n} / 2)"},
    "lapmt": {"K": "(1..={total} as i32).collect::<Vec<i32>>()"},
    "lapmr": {"K": "(1..={total} as i32).collect::<Vec<i32>>()"},
    "lamrg": {"A": "ascending_halves::<{ty}>({total}, {n} / 2)"},
    "lasd1": {"D": "ascending_mid::<{ty}>({total}, {n} / 2)", "IDXQ": "perm_mid({total}, {n} / 2)"},
    "lasd2": {"D": "ascending_mid::<{ty}>({total}, {n} / 2)", "IDXQ": "perm_mid({total}, {n} / 2)"},
    "larrb": {"D": "ascending_range::<{ty}>({total}, 10.0, 20.0)", "LLD": "constant_vec::<{ty}>({total}, 1e-4)",
              "W": "ascending_range::<{ty}>({total}, 10.0, 20.0)", "WGAP": "constant_vec::<{ty}>({total}, 0.05)",
              "WERR": "constant_vec::<{ty}>({total}, 1e-3)"},
    "larrj": {"D": "ascending_range::<{ty}>({total}, 10.0, 20.0)", "E2": "constant_vec::<{ty}>({total}, 1e-8)",
              "W": "ascending_range::<{ty}>({total}, 10.0, 20.0)", "WERR": "constant_vec::<{ty}>({total}, 1e-3)"},
    "lasq2": {"Z": "positive_vec::<{ty}>({total})"},
    "stein": {"W": "ascending_halves::<{ty}>({total}, {total})", "IBLOCK": "vec![1i32; {total}]",
              "ISPLIT": "split_one({total}, {n})"},
    "disna": {"D": "ascending_halves::<{ty}>({total}, {total})"},
    "gemlq": {"T": "qr_header::<{ty}>({total}, 32, 32)"},
    "gemqr": {"T": "qr_header::<{ty}>({total}, 32, 32)"},
    "sytrs_aa_2stage": {"TB": "qr_header::<{ty}>({total}, 64, 0)", "IPIV2": "(1..={total} as i32).collect::<Vec<i32>>()"},
    "hetrs_aa_2stage": {"TB": "qr_header::<{ty}>({total}, 64, 0)", "IPIV2": "(1..={total} as i32).collect::<Vec<i32>>()"},
    "laed4": {"D": "ascending_halves::<{ty}>({total}, {total})", "Z": "constant_vec::<{ty}>({total}, 0.088)"},
    "laed4_br": {"D": "ascending_halves::<{ty}>({total}, {total})", "Z": "constant_vec::<{ty}>({total}, 0.088)"},
    "laed9": {"DLAMBDA": "ascending_halves::<{ty}>({total}, {total})", "W": "constant_vec::<{ty}>({total}, 0.088)"},
    "laed9_br": {"DLAMBDA": "ascending_halves::<{ty}>({total}, {total})", "W": "constant_vec::<{ty}>({total}, 0.088)"},
    "laed3": {"INDX": "(1..={total} as i32).collect::<Vec<i32>>()", "CTOT": "vec![({n} / 4) as i32; 4]",
              "DLAMBDA": "ascending_halves::<{ty}>({total}, {total})", "W": "constant_vec::<{ty}>({total}, 0.088)"},
    "lasd3": {"IDXC": "(1..={total} as i32).collect::<Vec<i32>>()", "CTOT": "vec![({n} / 4) as i32; 4]",
              "DSIGMA": "ascending_halves::<{ty}>({total}, {total})", "Z": "constant_vec::<{ty}>({total}, 0.088)"},
    "lasd8": {"DSIGMA": "ascending_halves::<{ty}>({total}, {total})", "Z": "constant_vec::<{ty}>({total}, 0.088)"},
    "tgsyl": {"A": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)", "D": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)",
              "B": "upper_tri::<{ty}>({n}, 3.0 * ({n} as f64 + 1.0))", "E": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)"},
    "tgsy2": {"A": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)", "D": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)",
              "B": "upper_tri::<{ty}>({n}, 3.0 * ({n} as f64 + 1.0))", "E": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)"},
    "larrd": {"GERS": "alternating_vec::<{ty}>({total}, 0.0, 40.0)", "E2": "constant_vec::<{ty}>({total}, 1e-4)",
              "ISPLIT": "split_one({total}, {n})"},
    "tgex2": {"A": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)", "B": "upper_tri::<{ty}>({n}, 3.0 * ({n} as f64 + 1.0))"},
    "laqp2": {"VN1": "positive_vec::<{ty}>({total})", "VN2": "positive_vec::<{ty}>({total})"},
    "tgevc": {"S": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)", "P": "upper_tri::<{ty}>({n}, {n} as f64 + 1.0)"},
    "pftrf": {"A": "rfp_dominant::<{ty}>({n})"}, "tftri": {"A": "rfp_dominant::<{ty}>({n})"},
    "lasq3": {"Z": "positive_vec::<{ty}>({total})"},
    "lasq4": {"Z": "positive_vec::<{ty}>({total})"},
}


def scalar_value(ctx, name, typ):
    """Rust expression for the scalar argument `name` (uppercase)."""
    n = ctx.n
    ov = {**SCALAR_OVERRIDES.get(root_of(ctx.rt.name), {}), **SCALAR_OVERRIDES.get(ctx.rt.name.lower(), {})}
    if name in ov:
        v = ov[name]
        return v(n) if callable(v) else v
    if typ == "s" and name == "JOBZ" and "2stage" in ctx.rt.name.lower():
        return "N"
    if typ == "i":
        if name in ("N", "M", "P", "Q") or name in ("M1", "M2", "NP"):
            return str(n)
        if name == "K":
            d = ctx.docs.get("K", ["", None, ""])[2].lower()
            return str(ctx.bw) if ("diagonal" in d or "band" in d) else str(n)
        if name in BAND_NAMES:
            return str(ctx.bw)
        if name.startswith("LD"):
            if name in ("LDAB", "LDBB", "LDAFB", "LDBAND"):
                return str(3 * ctx.bw + 1)
            return str(n)
        if name in ("LWORK", "LZWORK", "LRWORK", "LCWORK") or name == "LDWORK" or name == "LWKOPT":
            return str(ctx.lw)
        if name in ("LIWORK", "LIWORKS"):
            return str(ctx.liw)
        if name == "N_ERR_BNDS":
            return "3"
        if name in ("N_PARAMS",):
            return "0"
        if name == "INCX" or name == "INCY":
            return "1"
        v = INT_VALUES.get(name)
        if v is not None:
            return v.replace("N", str(n)) if "N" in v and not v.isdigit() else v
        return str(n)
    if typ == "r":
        return REAL_VALUES.get(name, "0.5")
    if typ == "c":
        return "(0.75, 0.25)"
    if typ == "l":
        return "0"
    if typ == "s":
        return CHAR_VALUES.get(name, "N")
    raise ValueError(typ)


# ----------------------------------------------------------- expressions

SAFE = re.compile(r"^[A-Z0-9_+\-*/(), ]*$")


def eval_dim(expr, env):
    e = expr.strip().upper().replace(" ", "")
    if e in ("*", ""):
        return None
    if not SAFE.match(e):
        return None
    e = re.sub(r"\bMAX\(", "max(", e)
    e = re.sub(r"\bMIN\(", "min(", e)
    e = re.sub(r"\bABS\(", "abs(", e)
    e = e.replace("**", "**")
    e = re.sub(r"(?<![\w.])(\d+)/(\d+)", r"(\1//\2)", e)
    e = e.replace("/", "//")
    try:
        # names are resolved through env
        return int(eval(e, {"__builtins__": {}, "max": max, "min": min, "abs": abs}, env))
    except Exception:
        return None


KEYWORDS = {"in", "type", "ref", "fn", "loop", "match", "mod", "move", "box", "as", "do", "final",
            "abstract", "become", "override", "priv", "typeof", "unsized", "virtual", "yield", "try",
            "where", "while", "use", "self", "super", "struct", "static", "impl", "enum", "else",
            "const", "break", "continue", "crate", "dyn", "extern", "false", "true", "for", "if",
            "let", "mut", "pub", "return", "trait", "unsafe", "async", "await", "macro"}


def rid(name):
    """Fortran name -> a Rust identifier that is not a keyword."""
    n = name.lower()
    return n + "_" if n in KEYWORDS or n == "d" else n  # `d` is the data parameter of the generated closures


EXPLICIT_ENUMS = {
    "BandVect": {"N": "NoQ", "V": "Form", "U": "Update"},
    "GsvdVec": {"N": "None", "U": "Compute", "V": "Compute", "Q": "Compute", "I": "Identity"},
    "Signs": {"D": "Default", "O": "Other"},
    "BidiagVect": {"N": "None", "Q": "Q", "P": "P", "B": "Both"},
    "Ident": {"I": "Identity", "N": "General"},
    "DisnaJob": {"E": "Eigen", "L": "Left", "R": "Right"},
}


# integer-coded options of the `?la_*amv` family (BLAS_NO_TRANS = 111, BLAS_UPPER = 121, ...)
INT_ENUMS = {
    "Trans": {"111": "NoTranspose", "112": "Transpose", "113": "ConjugateTranspose"},
    "Uplo": {"121": "Upper", "122": "Lower"},
}


def rust_ty(t, prec):
    r = "f32" if prec in "sc" else "f64"
    return {"i": "i32", "r": r, "c": f"Complex<{r}>", "l": "i32"}[t]


# --------------------------------------------------------------- driver


class Skip(Exception):
    pass


def parse_rust_sig(decl):
    m = re.match(r"pub fn (\w+)(<.*?>)?\s*\(", decl.strip(), re.S)
    if not m:
        raise Skip("unparsed Rust signature")
    rest = decl.strip()[m.end():]
    depth, end = 1, None
    for i, ch in enumerate(rest):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        raise Skip("unparsed Rust signature")
    params = []
    for p in split_top(rest[:end]):
        p = p.strip()
        if not p:
            continue
        if ":" not in p:
            raise Skip("unparsed Rust parameter")
        nm, ty = p.split(":", 1)
        params.append((nm.strip().replace("mut ", ""), ty.strip()))
    ret = rest[end + 1:].strip()
    ret = ret[2:].strip() if ret.startswith("->") else ""
    return m.group(1), m.group(2), params, ret


def gen_case(fname, out_skips):
    base = os.path.basename(fname)[:-2]
    prec = base[0].lower()
    rt = Routine(os.path.basename(fname))
    name = rt.name.lower()
    docs = parse_docs(fname)
    if name not in SIGS:
        raise Skip("no Rust function")
    if root_of(name) in SKIP_ROUTINES:
        raise Skip(SKIP_ROUTINES[root_of(name)])
    mod, decl = SIGS[name][0], SIGS[name][1]
    rname, generics, rparams, rret = parse_rust_sig(decl)
    if generics and not re.search(r"\bFn\(", generics):
        raise Skip("generic callback parameter")
    if rt.rettype == "s":
        raise Skip("character result")
    cbs = []  # selection callbacks, never called with SORT = 'N'
    for a in rt.args:
        if a.startswith(("SELECT", "SELCT", "FCN", "SELE")) and rt.vars.get(a, ("l", 0))[1] == 0:
            rt.vars.setdefault(a, ("l", 0))
            if "SORT" not in rt.args or not a.startswith(("SELECT", "SELCT")):
                raise Skip("callback argument")
            cbs.append(a)
    n = size_for(name)
    ctx = Ctx(rt, docs, n)

    # ---- scalars
    scal = {}   # NAME -> (type, rust literal expression, is_out)
    arrays = {}  # NAME -> dict
    r_ty = rust_ty("r", prec)
    for a in rt.args:
        t, rank = rt.vars[a]
        intent = docs.get(a, ["in", None, ""])[0]
        out = "out" in intent or a == "INFO"
        if a in cbs:
            continue
        if rank == 0:
            scal[a] = (t, scalar_value(ctx, a, t), out)
        else:
            arrays[a] = {"type": t, "rank": rank, "intent": intent}
    # environment for dimension expressions
    env = {}
    for a, (t, v, o) in scal.items():
        if t == "i":
            try:
                env[a] = int(eval(v, {"__builtins__": {}}))
            except Exception:
                pass
    env.setdefault("N", n)
    env.setdefault("M", n)
    env.setdefault("NRHS", 8)
    # dimensions
    for a, info in arrays.items():
        dims = None
        dd = docs.get(a)
        if dd and dd[1]:
            inner = paren_content(dd[1])
            if inner is not None:
                parts = [p for p in split_top(inner)]
                vals = [eval_dim(p, env) for p in parts]
                if all(v is not None for v in vals):
                    dims = vals
                else:
                    # '*' as last dimension of a matrix: one column per N
                    if len(parts) == 2 and parts[1].strip() == "*":
                        r0 = eval_dim(parts[0], env)
                        if r0 is not None:
                            dims = [r0, n]
        if dims is None:
            dm = rt.vardims.get(a)
            if dm:
                vals = [eval_dim(p, env) for p in dm]
                if len(vals) == 2 and vals[1] is None:
                    vals[1] = n
                if len(vals) == 1 and vals[0] is None:
                    vals[0] = n
                if all(v is not None for v in vals):
                    dims = vals
        if dims is None:
            raise Skip(f"array {a} dimensions")
        if a in ("WORK", "ZWORK", "CWORK", "DWORK", "SWORK"):
            dims = [ctx.lw] if len(dims) == 1 else dims
        if a == "RWORK" and len(dims) == 1:
            dims = [max(dims[0], ctx.lw)]
        if a == "IWORK" and len(dims) == 1:
            dims = [max(dims[0], ctx.liw)]
        if a in ("WORK", "RWORK", "ZWORK") and len(dims) == 1:
            dims = [max(dims[0], ctx.lw)]
        dov = DIM_OVERRIDES.get(root_of(name), {}).get(a)
        if dov:
            dims = dov(n, {k: v[1] for k, v in scal.items()})
        if len(dims) > 2:
            raise Skip(f"array {a} rank")
        info["dims"] = dims

    # ---- Rust parameters
    rust_args = []
    fnames = list(rt.args)
    for idx, (pn, pt) in enumerate(rparams):
        up = pn.upper().rstrip("_").lstrip("_")
        if pn == "type_":
            up = "TYPE"
        if pn == "r_":
            up = "R"
        if up.endswith("_OUT") and up[:-4] in fnames:
            up = up[:-4]
        if up not in fnames and len(rparams) == len(fnames):
            up = fnames[idx]  # same arity: match by position (BLAS CA/CB vs alpha/beta)
        rust_args.append((pn, up, pt))
        # the element type of an array follows the Rust signature (mixed precision, real workspaces)
        mt = re.search(r"FortranArray<((?:Complex<)?f(?:32|64)>?)>", pt)
        if mt and up in arrays:
            ety = mt.group(1)
            arrays[up]["type"] = "c" if ety.startswith("Complex") else "r"
            arrays[up]["prec"] = "s" if "f32" in ety else "d"
    # Rust parameters named differently from the Fortran argument (`a` for `AP`, `kind` for `TYPE`):
    # pair the leftovers in order
    used = {up for _, up, _ in rust_args if up in fnames}
    last = -1
    for i, (pn, up, pt) in enumerate(rust_args):
        if up in fnames:
            last = fnames.index(up)
            continue
        if pn == "isave":
            continue  # state array the Fortran routine keeps in SAVE variables
        for j in range(last + 1, len(fnames)):
            if fnames[j] not in used and fnames[j] not in cbs:
                rust_args[i] = (pn, fnames[j], pt)
                used.add(fnames[j])
                last = j
                break
    return dict(rt=rt, name=name, prec=prec, n=n, scal=scal, arrays=arrays, rparams=rust_args,
                rret=rret, rname=rname, mod=mod, ctx=ctx, docs=docs, cbs=cbs, generics=generics)


# --------------------------------------------------------------- fill


def fill_expr(case, a, info):
    """Rust expression producing the initial Vec for array `a`."""
    t = info["type"]
    dims = info["dims"]
    total = 1
    for d in dims:
        total *= d
    nm = a
    n = case["n"]
    bw = case["ctx"].bw
    prec = info.get("prec", case["prec"])
    fov = FILL_OVERRIDES.get(root_of(case["name"]), {}).get(nm)
    if fov:
        return fov.format(ty=rust_ty("r" if t == "r" else t, prec), total=total, n=n)
    if t == "i":
        if nm == "IPIV" or nm.endswith("PIV") and nm != "JPVT":
            return f"(1..={total} as i32).collect::<Vec<i32>>()"
        if nm == "ISEED":
            return "vec![1, 2, 3, 5]"
        return f"vec![0i32; {total}]"
    if t == "l":
        return f"vec![0i32; {total}]"
    kind = "real" if t == "r" else "cplx"
    rows = dims[0]
    cols = dims[1] if len(dims) == 2 else 1
    if nm in ("WORK", "RWORK", "ZWORK", "CWORK", "SWORK", "DWORK") or nm.endswith("WORK"):
        return f"zeros::<{rust_ty(t, prec)}>({total})"
    if nm in ("AB", "AFB", "BB", "A_B", "ABP") and len(dims) == 2:
        return f"band_dominant::<{rust_ty(t, prec)}>({rows}, {cols}, {bw}, {n})"
    if nm in ("AP", "BP", "AFP", "ARF", "A_P") and len(dims) == 1:
        return f"packed_dominant::<{rust_ty(t, prec)}>({total}, {n})"
    if nm in ("D", "DS", "DD", "DE") and len(dims) == 1:
        return f"diag_vec::<{rust_ty(t, prec)}>({total}, {n})"
    if nm in ("DL", "DU", "E", "DU2", "SD", "SE", "TAU", "TAUP", "TAUQ", "TAUA", "TAUB") and len(dims) == 1:
        return f"small_vec::<{rust_ty(t, prec)}>({total})"
    if len(dims) == 2 and rows == cols and rows >= 2 and nm in (
        "A", "B", "C", "AF", "H", "T", "S", "Q", "Z", "U", "V", "X", "W", "L", "R", "P",
    ) and not nm.endswith("WORK"):
        return f"dominant::<{rust_ty(t, prec)}>({rows})"
    return f"random_vec::<{rust_ty(t, prec)}>({total})"


# ------------------------------------------------------------- emit


def fortran_ffi_ty(t, prec, rank, out):
    base = {"i": "i32", "r": rust_ty("r", prec), "c": rust_ty("c", prec), "l": "i32"}.get(t)
    if rank > 0:
        return f"*mut {base}"
    return f"*mut {base}" if out else f"*const {base}"


def emit_case(case):
    rt = case["rt"]
    name = case["name"]
    prec = case["prec"]
    n = case["n"]
    scal = case["scal"]
    arrays = case["arrays"]
    L = []
    w = L.append

    # ---- FFI declaration
    ffi_args = []
    nchar = 0
    for a in rt.args:
        t, rank = rt.vars[a]
        if rank == 0 and t == "s":
            ffi_args.append(f"{rid(a)}: *const c_char")
            nchar += 1
        elif a in case["cbs"]:
            ffi_args.append(f"{rid(a)}: *const std::ffi::c_void")
        elif rank == 0:
            ffi_args.append(f"{rid(a)}: {fortran_ffi_ty(t, prec, 0, scal[a][2])}")
        else:
            ffi_args.append(f"{rid(a)}: {fortran_ffi_ty(arrays[a]['type'], arrays[a].get('prec', prec), rank, False)}")
    ffi_args += [f"len{k}: usize" for k in range(nchar)]
    ret = ""
    if rt.is_func and rt.rettype:
        ret = {"r": f" -> {rust_ty('r', prec)}", "c": f" -> {rust_ty('c', prec)}", "i": " -> i32", "l": " -> i32"}[rt.rettype]
    ffi_decl = f"        pub fn {name}_({', '.join(ffi_args)}){ret};"

    # ---- data
    w(f"fn case_{name}(rn_: &mut Runner) {{")
    w(f"    let n_: usize = {n};")
    for a, (t, v, out) in scal.items():
        la = rid(a)
        if t == "i":
            w(f"    let {la}: i32 = {v};")
        elif t == "r":
            w(f"    let {la}: {rust_ty('r', prec)} = {v};")
        elif t == "c":
            w(f"    let {la}: {rust_ty('c', prec)} = Complex::new({v[1:-1].split(',')[0].strip()}, {v[1:-1].split(',')[1].strip()});")
        elif t == "l":
            w(f"    let {la}: i32 = {v};")
        elif t == "s":
            w(f"    let {la}: c_char = b'{v}' as c_char;")
    # fortran/rust data structs
    fstruct, rstruct, finit, rinit = [], [], [], []
    for a, info in arrays.items():
        la = rid(a)
        t = info["type"]
        dims = info["dims"]
        w(f"    let {la}_init = {fill_expr(case, a, info)};")
        if t == "i":
            et = "i32"
        elif t == "l":
            et = "i32"
        else:
            et = rust_ty(t, info.get("prec", prec))
        fstruct.append(f"{la}: Vec<{et}>")
        finit.append(f"{la}: {'padi' if t in 'il' else 'pad'}({la}_init.clone())")
        shape = ", ".join(str(d) for d in dims)
        # Rust side
        rkind = None
        for pn, up, pt in case["rparams"]:
            if up == a:
                rkind = pt
        if rkind is None:
            # array not part of the Rust signature (e.g. LWORK-only workspaces)
            continue
        if "FortranArray" in rkind:
            rstruct.append(f"{la}: Fa<{et}>")
            rinit.append(f"{la}: fa(&{la}_init, &[{shape}])")
        elif "[bool]" in rkind:
            rstruct.append(f"{la}: Vec<bool>")
            rinit.append(f"{la}: {la}_init.iter().map(|&v| v != 0).collect()")
        elif re.search(r"\[i32; (\d+)\]", rkind):
            k = int(re.search(r"\[i32; (\d+)\]", rkind).group(1))
            rstruct.append(f"{la}: [i32; {k}]")
            rinit.append(f"{la}: [{', '.join(f'{la}_init[{q}]' for q in range(k))}]")
        elif rkind.startswith("&") and "[" in rkind:
            rstruct.append(f"{la}: Vec<{et}>")
            rinit.append(f"{la}: {la}_init.clone()")
        else:
            raise Skip(f"Rust array type {rkind}")
    w("    #[derive(Clone)]")
    w(f"    struct F {{ {', '.join(fstruct) if fstruct else '_u: ()'} }}")
    w("    #[derive(Clone)]")
    w(f"    struct R {{ {', '.join(rstruct) if rstruct else '_u: ()'} }}")
    w(f"    let fdat_ = F {{ {', '.join(finit) if finit else '_u: ()'} }};")
    w(f"    let rdat_ = R {{ {', '.join(rinit) if rinit else '_u: ()'} }};")

    # ---- Fortran call
    outs = [a for a, (t, v, o) in scal.items() if o and t != "s"]
    fcall = []
    for a in rt.args:
        t, rank = rt.vars[a]
        la = rid(a)
        if a in case["cbs"]:
            fcall.append("dummy_select as *const std::ffi::c_void")
        elif rank > 0:
            fcall.append(f"d.{la}.as_mut_ptr()")
        elif t == "s":
            fcall.append(f"&{la}")
        elif scal[a][2]:
            fcall.append(f"&mut {la}_o")
        else:
            fcall.append(f"&{la}")
    fcall += ["1"] * nchar
    info_expr = "info_o" if "INFO" in scal else "0"
    w("    let ff = |d: &mut F| -> i32 {")
    for a in outs:
        w(f"        let mut {rid(a)}_o = {rid(a)};")
    call = f"ffi::{name}_({', '.join(fcall)})"
    if ret:
        w(f"        let v = unsafe {{ {call} }};")
        w("        black_box(v);")
    else:
        w(f"        unsafe {{ {call} }};")
    w(f"        {info_expr}")
    w("    };")

    # ---- Rust call
    rargs = []
    pre = []
    for pn, up, pt in case["rparams"]:
        la = pn
        if up in arrays:
            mfix = re.search(r"\[(?:f32|f64); (\d+)\]", pt)
            if mfix:
                rargs.append(f"(&{'mut ' if pt.startswith('&mut') else ''}d.{rid(up)}[..{mfix.group(1)}]).try_into().unwrap()")
            elif pt.startswith("&mut"):
                if re.search(r"\[i32; \d+\]", pt) or "FortranArray" in pt:
                    rargs.append(f"&mut d.{rid(up)}")
                else:
                    rargs.append(f"&mut d.{rid(up)}[..]")
            else:
                rargs.append(f"&d.{rid(up)}" if "FortranArray" in pt else f"&d.{rid(up)}[..]")
            continue
        if up in case["cbs"]:
            m_ = re.search(r"FnMut\(([^)]*)\)", pt) or re.search(r"Fn\(([^)]*)\)", case["generics"] or "")
            if not m_:
                raise Skip(f"callback type {pt}")
            clo = "|" + ", ".join("_" for _ in m_.group(1).split(",")) + "| false"
            rargs.append(f"&mut {clo}" if "dyn" in pt else clo)
            continue
        if pn == "isave" and up not in scal:
            rargs.append("&mut [0i32; 3]")
            continue
        if up not in scal:
            raise Skip(f"Rust parameter {pn} has no Fortran counterpart")
        t, v, out = scal[up]
        la2 = rid(up)
        if pt in ("i32", "f32", "f64") or pt.startswith("Complex"):
            rargs.append(la2)
        elif pt == "usize":
            rargs.append(f"{la2} as usize")
        elif pt == "char" and t == "s":
            rargs.append(f"({la2} as u8 as char)")
        elif pt == "bool":
            if t == "s":
                rargs.append(f"(({la2} as u8 as char).to_ascii_uppercase() != 'N')")
            elif t == "l":
                rargs.append(f"({la2} != 0)")
            else:
                raise Skip(f"bool from {t}")
        elif pt.startswith("&mut "):
            inner_t = pt[5:].strip()
            if inner_t == "bool":
                pre.append(f"let mut {pn}_r = {la2} != 0;")
            elif t == "s" and re.match(r"^[A-Z]\w+$", inner_t) and inner_t not in EXPLICIT_ENUMS:
                pre.append(f"let mut {pn}_r = {inner_t}::from_char({la2} as u8 as char).unwrap();")
            elif inner_t in ("i32", "f32", "f64") or inner_t.startswith("Complex"):
                pre.append(f"let mut {pn}_r = {la2};")
            else:
                raise Skip(f"Rust output type {inner_t}")
            rargs.append(f"&mut {pn}_r")
        elif pt.startswith("Option<"):
            tn = pt[7:-1]
            rargs.append(f"{tn}::from_char({la2} as u8 as char)")
        elif pt in EXPLICIT_ENUMS and t == "s":
            var = EXPLICIT_ENUMS[pt].get(v.upper())
            if var is None:
                raise Skip(f"{pt} value {v}")
            rargs.append(f"{pt}::{var}")
        elif t == "i" and pt in INT_ENUMS:
            var = INT_ENUMS[pt].get(v)
            if var is None:
                raise Skip(f"{pt} value {v}")
            rargs.append(f"{pt}::{var}")
        elif re.match(r"^[A-Z]\w+$", pt) and t == "s":
            rargs.append(f"{pt}::from_char({la2} as u8 as char).unwrap()")
        else:
            raise Skip(f"Rust parameter type {pt} ({pn})")
    w("    let rf = |d: &mut R| -> i32 {")
    for p in pre:
        w(f"        {p}")
    rcall = f"lapack_rs::{case['mod'].replace('/', '::')}::{case['rname']}({', '.join(rargs)})"
    rr = case["rret"]
    if rr.startswith("Result<"):
        inner = rr[7:-1].strip()
        # an Ok(i32) is INFO unless the routine has another integer output (K, RANK, ...)
        other_out = any(o and t == "i" and a != "INFO" for a, (t, v, o) in scal.items())
        if inner == "i32" and not other_out:
            w(f"        match {rcall} {{ Ok(v) => v, Err(_) => -1000 }}")
        else:
            w(f"        match {rcall} {{ Ok(_) => 0, Err(_) => -1000 }}")
    elif rr.startswith("("):
        w(f"        black_box({rcall});")
        w("        0")
    elif rr == "i32" and "INFO" in scal:
        w(f"        {rcall}")
    elif rr:
        w(f"        black_box({rcall});")
        w("        0")
    else:
        w(f"        {rcall};")
        w("        0")
    w("    };")

    # ---- checksums
    def is_result(a):
        return "WORK" not in a and a not in ("ISUPPZ", "IBLOCK", "ISPLIT", "ISAVE")
    # both sums cover the same arrays: those the Rust function also takes
    def in_rust(a):
        return any(up == a and "FortranArray" in pt for _, up, pt in case["rparams"])

    fsum = " + ".join(
        f"sum_abs(&d.{rid(a)})" for a, i in arrays.items() if i["type"] in "rc" and is_result(a) and in_rust(a)
    ) or "0.0"
    rsum = " + ".join(
        f"sum_abs(d.{rid(a)}.get_data())" for a, i in arrays.items()
        if i["type"] in "rc" and is_result(a) and any(up == a and "FortranArray" in pt for _, up, pt in case["rparams"])
    ) or "0.0"
    w(f"    let cf = |d: &F| -> f64 {{ {fsum} }};")
    w(f"    let cr = |d: &R| -> f64 {{ {rsum} }};")
    w(f'    rn_.run("{name}", n_, fdat_, rdat_, ff, rf, cf, cr);')
    w("}")
    return "\n".join(L), ffi_decl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    args = ap.parse_args()
    cases, decls, names, skips = [], [], [], []
    compile_skips = {}
    cs_path = os.path.join(CRATE, "benches", "catalog", "compile_skips.txt")
    if os.path.exists(cs_path):
        for line in open(cs_path):
            if line.strip():
                k, _, why = line.rstrip("\n").partition("\t")
                compile_skips[k] = why
    for f in source_files():
        base = os.path.basename(f)[:-2]
        if args.only and not re.search(args.only, base):
            continue
        if base.lower() in compile_skips:
            skips.append((base, "compile: " + compile_skips[base.lower()]))
            continue
        try:
            case = gen_case(f, skips)
            code, decl = emit_case(case)
            cases.append(code)
            decls.append(decl)
            names.append(case["name"])
        except Skip as e:
            skips.append((base, str(e)))
        except Exception as e:  # noqa: BLE001
            skips.append((base, f"generator error: {type(e).__name__}: {e}"))
    outdir = os.path.join(CRATE, "benches", "catalog")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "generated.rs"), "w") as fh:
        fh.write("// @generated by tools/gen_bench_catalog.py -- do not edit.\n\n")
        fh.write("mod ffi {\n    use std::os::raw::c_char;\n\n    use num_core::complex::Complex;\n\n")
        fh.write("    #[allow(dead_code)]\n    unsafe extern \"C\" {\n")
        fh.write("\n".join(decls))
        fh.write("\n    }\n}\n\n")
        fh.write("\n\n".join(cases))
        fh.write("\n\npub const CASES: &[(&str, fn(&mut Runner))] = &[\n")
        for nm in names:
            fh.write(f'    ("{nm}", case_{nm}),\n')
        fh.write("];\n")
    with open(os.path.join(outdir, "skipped.txt"), "w") as fh:
        for b, why in sorted(skips):
            fh.write(f"{b}\t{why}\n")
    print(f"{len(names)} cases, {len(skips)} skipped")


if __name__ == "__main__":
    main()
