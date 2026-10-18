#!/usr/bin/env python3
"""Generates the control flow of `gesdd` from the reference Fortran.

Usage: gen_gesdd.py <reference-tree> <out-dir>

`GESDD` is a tangle of branches whose every statement addresses
sub-blocks of `WORK`/`A`/`U`/`VT`; translating it by hand twice (real and
complex) would be both error-prone and impossible to audit against the
reference. This script reads `dgesdd.f` and `zgesdd.f` and emits
`real_gen.rs` / `complex_gen.rs`: the workspace-size computation and the
branch structure, with each `CALL` turned into a call on the run-time
wrappers in `runtime.rs`. Only the statements between well-known markers are
translated; the argument checks, scaling and epilogue are written by hand in
`mod.rs`.
"""
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- reading ---


def load_statements(path):
    """Fortran fixed-form source -> list of (label, text) statements."""
    out = []
    for raw in Path(path).read_text().splitlines():
        if not raw.strip() or raw[0] in "*Cc!":
            continue
        if raw.lstrip().startswith("!"):
            continue
        label = raw[:5].strip()
        body = raw[6:].rstrip()
        if len(raw) > 5 and raw[5] not in " 0" and out:
            out[-1] = (out[-1][0], out[-1][1] + " " + body.strip())
        else:
            out.append((label, body.strip()))
    return out


# ------------------------------------------------------------ expressions ---

REL = {".GE.": ">=", ".GT.": ">", ".LE.": "<=", ".LT.": "<", ".EQ.": "==", ".NE.": "!="}
LOGIC = {".AND.": "&&", ".OR.": "||", ".NOT.": "!"}
TOKEN = re.compile(
    r"\s*(\.[A-Z]+\.|[A-Za-z_][A-Za-z_0-9]*|\d+|//|[-+*/(),])"
)


def tokenize(s):
    pos, toks = 0, []
    s = s.strip()
    while pos < len(s):
        m = TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"cannot tokenize {s!r} at {pos}")
        toks.append(m.group(1))
        pos = m.end()
    return toks


class Expr:
    """Translates an integer/logical Fortran expression to Rust."""

    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def parse(self):
        out = self.translate_until(None)
        return out

    def translate_until(self, closer):
        out = []
        while self.peek() is not None and self.peek() != closer:
            tok = self.take()
            if tok in REL:
                out.append(REL[tok])
            elif tok in LOGIC:
                out.append(LOGIC[tok])
            elif tok == "(":
                inner = self.translate_until(")")
                self.take()
                out.append("(" + inner + ")")
            elif tok in ("MAX", "MIN") and self.peek() == "(":
                self.take()
                args = self.split_args()
                fn = "imax" if tok == "MAX" else "imin"
                out.append(f"{fn}(&[{', '.join(args)}])")
            elif tok == "INT" and self.peek() == "(":
                self.take()
                args = self.split_args()
                out.append("(" + args[0] + ")")
            elif re.match(r"[A-Za-z_]", tok):
                out.append(tok.lower())
            else:
                out.append(tok)
        return " ".join(out)

    def split_args(self):
        """After an opening paren: comma-separated args up to the closer."""
        args, cur, depth = [], [], 0
        sub = []
        while True:
            tok = self.take()
            if tok == "(":
                depth += 1
            elif tok == ")":
                if depth == 0:
                    break
                depth -= 1
            if tok == "," and depth == 0:
                args.append(cur)
                cur = []
            else:
                cur.append(tok)
        args.append(cur)
        return [Expr(a).parse() for a in args]


def expr(s):
    return Expr(tokenize(s)).parse()


def split_top(s):
    """Splits on top-level commas (ignores commas inside parentheses/quotes)."""
    args, cur, depth, quote = [], "", 0, False
    for ch in s:
        if ch == "'":
            quote = not quote
        if not quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append(cur.strip())
                cur = ""
                continue
        cur += ch
    args.append(cur.strip())
    return args


# ------------------------------------------------------------------ calls ---

ROUTINES = {
    "GEQRF": ("geqrf", ["i", "i", "M", "i", "V", "S", "i", "X"]),
    "GELQF": ("gelqf", ["i", "i", "M", "i", "V", "S", "i", "X"]),
    "ORGQR": ("orgqr", ["i", "i", "i", "M", "i", "V", "S", "i", "X"]),
    "UNGQR": ("orgqr", ["i", "i", "i", "M", "i", "V", "S", "i", "X"]),
    "ORGLQ": ("orglq", ["i", "i", "i", "M", "i", "V", "S", "i", "X"]),
    "UNGLQ": ("orglq", ["i", "i", "i", "M", "i", "V", "S", "i", "X"]),
    "GEBRD": ("gebrd", ["i", "i", "M", "i", "R", "R", "V", "V", "S", "i", "X"]),
    "ORGBR": ("orgbr", ["vect", "i", "i", "i", "M", "i", "V", "S", "i", "X"]),
    "UNGBR": ("orgbr", ["vect", "i", "i", "i", "M", "i", "V", "S", "i", "X"]),
    "ORMBR": ("ormbr", ["vect", "side", "trans", "i", "i", "i", "M", "i", "V", "M", "i", "S", "i", "X"]),
    "UNMBR": ("ormbr", ["vect", "side", "trans", "i", "i", "i", "M", "i", "V", "M", "i", "S", "i", "X"]),
    "BDSDC": ("bdsdc", ["uplo", "compq", "i", "R", "R", "M", "i", "M", "i", "X", "X", "S", "X", "INFO"]),
    "LACP2": ("lacp2", ["uplof", "i", "i", "M", "i", "M", "i"]),
    "LACRM": ("lacrm", ["i", "i", "M", "i", "M", "i", "M", "i", "S"]),
    "LARCM": ("larcm", ["i", "i", "M", "i", "M", "i", "M", "i", "S"]),
    "LACPY": ("lacpy", ["uplof", "i", "i", "M", "i", "M", "i"]),
    "LASET": ("laset", ["uplof", "i", "i", "sc", "sc", "M", "i"]),
    "GEMM": ("gemm", ["trans", "trans", "i", "i", "i", "sc", "M", "i", "M", "i", "sc", "M", "i"]),
}

# Work-space query routines and the Rust size functions that replace them.
QUERY = {
    "GEQRF": "geqrf",
    "GELQF": "gelqf",
    "ORGQR": "orgqr",
    "UNGQR": "orgqr",
    "ORGLQ": "orglq",
    "UNGLQ": "orglq",
    "GEBRD": "gebrd",
    "ORGBR": "orgbr",
    "UNGBR": "orgbr",
    "ORMBR": "ormbr",
    "UNMBR": "ormbr",
}
QUERY_ARGS = {  # which Fortran args feed the size function
    "geqrf": [0, 1],
    "gelqf": [0, 1],
    "orgqr": [0, 1, 2],
    "orglq": [0, 1, 2],
    "gebrd": [0, 1],
    "orgbr": [0, 1, 2, 3],
}

ARRAY_LD = {"A": "lda", "U": "ldu", "VT": "ldvt"}


def handle(arg, kind, flavor):
    """A matrix / vector argument -> Rust `H` expression."""
    a = arg.strip().upper()
    if re.fullmatch(r"C?DUM(\(\s*1\s*\))?", a):
        return "H::dum()"
    if a == "S":
        return "H::s(0)"
    m = re.fullmatch(r"(WORK|RWORK)\(\s*(.+)\s*\)", a)
    if m:
        which = "w" if m.group(1) == "WORK" else "rw"
        return f"H::{which}(at({expr(m.group(2))}))"
    m = re.fullmatch(r"(A|U|VT)\(\s*(.+?)\s*,\s*(.+?)\s*\)", a)
    if m:
        arr = m.group(1)
        return f"H::{arr.lower()}(off({expr(m.group(2))}, {expr(m.group(3))}, {ARRAY_LD[arr]}))"
    if a in ARRAY_LD:
        return f"H::{a.lower()}(0)"
    raise ValueError(f"unhandled array argument {arg!r}")


CHARS = {
    "uplo": {"U": "Uplo::Upper", "L": "Uplo::Lower"},
    "uplof": {"F": "None", "U": "Some(Uplo::Upper)", "L": "Some(Uplo::Lower)"},
    "vect": {"P": "Vect::P", "Q": "Vect::Q"},
    "side": {"L": "Side::Left", "R": "Side::Right"},
    "compq": {"N": "Compz::NoVectors", "I": "Compz::Identity"},
    "trans": {"N": "Trans::NoTranspose", "T": "Trans::Transpose", "C": "Trans::ConjugateTranspose"},
}
CONSTS = {"ZERO": "zero", "ONE": "one", "CZERO": "zero", "CONE": "one"}


def translate_call(name, argtxt, flavor):
    base = name[1:]  # strip precision letter
    if base not in ROUTINES:
        raise ValueError(f"no spec for CALL {name}")
    method, kinds = ROUTINES[base]
    args = split_top(argtxt)
    assert len(args) == len(kinds), (name, args, kinds)
    out = []
    lwork_expr = None
    info_target = None
    for arg, kind in zip(args, kinds):
        if kind == "i":
            out.append(expr(arg))
        elif kind in ("M", "V", "R"):
            out.append(handle(arg, kind, flavor))
        elif kind == "S":
            continue  # scratch: only its length (the next arg) matters
        elif kind == "X":
            continue
        elif kind == "INFO":
            info_target = "info"
        elif kind == "sc":
            out.append(CONSTS[arg.strip().upper()])
        else:  # character option
            out.append(CHARS[kind][arg.strip().strip("'").upper()])
    call = f"c.{method}({', '.join(out)})?"
    if info_target:
        return f"{info_target} = {call};"
    return call + ";"


# ------------------------------------------------------------- statements ---


class Gen:
    def __init__(self, stmts, flavor):
        self.s = stmts
        self.flavor = flavor
        self.lines = []
        self.ind = 2
        self.assigned = set()
        self.pending_query = None

    def emit(self, text):
        self.lines.append("    " * self.ind + text)

    def run(self, lo, hi, workspace):
        i = lo
        while i < hi:
            label, text = self.s[i]
            self.statement(label, text, workspace)
            i += 1

    def statement(self, label, text, workspace):
        t = text.strip()
        up = t.upper()
        if label and up == "CONTINUE":
            self.emit("i += step;")
            self.ind -= 1
            self.emit("}")
            self.emit("}")
            return
        m = re.fullmatch(r"IF\s*\((.*)\)\s*THEN", up)
        if m:
            self.emit(f"if {expr(m.group(1))} {{")
            self.ind += 1
            return
        m = re.fullmatch(r"ELSE\s*IF\s*\((.*)\)\s*THEN", up)
        if m:
            self.ind -= 1
            self.emit(f"}} else if {expr(m.group(1))} {{")
            self.ind += 1
            return
        if up == "ELSE":
            self.ind -= 1
            self.emit("} else {")
            self.ind += 1
            return
        if up in ("END IF", "ENDIF"):
            self.ind -= 1
            self.emit("}")
            return
        m = re.fullmatch(r"DO\s+(\d+)\s+(\w+)\s*=\s*(.*)", up)
        if m:
            var = m.group(2).lower()
            bounds = split_top(m.group(3))
            lo_, hi_ = expr(bounds[0]), expr(bounds[1])
            step = expr(bounds[2]) if len(bounds) > 2 else "1"
            self.assigned.add(var)
            self.emit(f"{{ let step: i32 = {step}; {var} = {lo_}; let hi: i32 = {hi_};")
            self.emit(f"while if step > 0 {{ {var} <= hi }} else {{ {var} >= hi }} {{")
            self.ind += 1
            return
        m = re.fullmatch(r"IF\s*\((.*?)\)\s*(CALL\s.*|[A-Z_0-9]+\s*=.*)", up)
        if m and not up.endswith("THEN"):
            # single-line IF: `IF( cond ) stmt`; find the matching paren.
            depth, k = 0, up.index("(")
            for k2, ch in enumerate(up[k:], start=k):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
            cond, rest = up[k + 1 : k2], up[k2 + 1 :].strip()
            self.emit(f"if {expr(cond)} {{")
            self.ind += 1
            self.statement("", rest, workspace)
            self.ind -= 1
            self.emit("}")
            return
        m = re.fullmatch(r"CALL\s+(\w+)\s*\((.*)\)", up)
        if m:
            name, args = m.group(1), m.group(2)
            if workspace and split_top(args)[-2].strip() == "-1":
                self.pending_query = (name, split_top(args))
                return
            self.emit(translate_call(name, args, self.flavor))
            return
        m = re.fullmatch(r"(\w+)\s*=\s*INT\(\s*C?DUM\(\s*1\s*\)\s*\)", up)
        if m and self.pending_query:
            name, args = self.pending_query
            self.pending_query = None
            key = QUERY[name[1:]]
            if key == "orgbr":
                vect = CHARS["vect"][args[0].strip().strip("'").upper()]
                sel = [vect] + [expr(args[k]) for k in (1, 2, 3)]
            elif key == "ormbr":
                ch = [CHARS[w][args[k].strip().strip("'").upper()] for k, w in ((0, "vect"), (1, "side"), (2, "trans"))]
                sel = ch + [expr(args[k]) for k in (3, 4)]
            else:
                sel = [expr(args[k]) for k in QUERY_ARGS[key]]
            var = m.group(1).lower()
            self.assigned.add(var)
            self.emit(f"{var} = (f.{key})({', '.join(sel)});")
            return
        m = re.fullmatch(r"(MNTHR\d?)\s*=\s*INT\(\s*MINMN\*([\d.]+)[DE]\+?0\s*/\s*([\d.]+)[DE]\+?0\s*\)", up)
        if m:
            var = m.group(1).lower()
            self.assigned.add(var)
            self.emit(f"{var} = j.mnthr({m.group(2)}, {m.group(3)});")
            return
        m = re.fullmatch(r"(\w+)\s*=\s*(.*)", up)
        if m:
            var = m.group(1).lower()
            rhs = m.group(2)
            self.assigned.add(var)
            self.emit(f"{var} = {expr(rhs)};")
            return
        raise ValueError(f"unhandled statement: {text!r}")


def find(stmts, pred, start=0):
    for i in range(start, len(stmts)):
        if pred(stmts[i][1].upper()):
            return i
    raise KeyError


def generate(path, flavor):
    stmts = load_statements(path)
    # Workspace section: the last `MINWRK = 1` before
    # `MAXWRK = MAX( MAXWRK, MINWRK )` .. that statement.
    w_hi = find(stmts, lambda t: t.startswith("MAXWRK = MAX( MAXWRK, MINWRK )")) + 1
    w_lo = max(i for i in range(w_hi) if stmts[i][1].upper() == "MINWRK = 1")
    # Main section: `IF( M.GE.N ) THEN` after the scaling prologue ..
    prologue = find(stmts, lambda t: t.startswith("ISCL = 0"))
    b_lo = find(stmts, lambda t: t == "IF( M.GE.N ) THEN", prologue)
    # .. up to the epilogue.
    b_hi = find(stmts, lambda t: t == "IF( ISCL.EQ.1 ) THEN", b_lo)

    wg = Gen(stmts, flavor)
    wg.run(w_lo, w_hi, workspace=True)
    bg = Gen(stmts, flavor)
    bg.run(b_lo, b_hi, workspace=False)
    return wg, bg


HEADER = """\
//! @generated by `tools/gen_gesdd.py` from the reference `{src}` - do not edit.
//!
//! The workspace-size computation and the branch structure of `gesdd` for
//! {kind} data. Every `CALL` of the reference is a call on one of the
//! run-time wrappers in `runtime.rs` (or, for the building blocks shared
//! with `gesvd`, in `crate::gesvd::runtime`).
#![allow(
    unused_assignments,
    unused_mut,
    unused_variables,
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    clippy::style,
    clippy::complexity,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::collapsible_else_if
)]

use super::runtime::{{{ctxs}}};
use super::{{Jobs, Ws, WsFns}};
use crate::error::Result;
use crate::gesvd::runtime::{{H, at, imax, imin, off}};
use crate::options::{{Compz, Side, Trans, Uplo, Vect}};

"""


def render(wg, bg, flavor, src):
    cplx = flavor == "complex"
    out = HEADER.format(src=src, kind="complex" if cplx else "real",
                        ctxs="CxCtx, DdCtx" if cplx else "DdCtx")
    # --- workspace ---
    out += """/// The reference's work-space calculation.
pub(super) fn workspace(j: &Jobs, f: &WsFns) -> Ws {
    let Jobs {
        wntqa, wntqs, wntqas, wntqo, wntqn, m, n, minmn, ..
    } = *j;
"""
    ws_vars = ["minwrk", "maxwrk", "mnthr", "mnthr1", "mnthr2", "bdspac", "wrkbl"]
    for v in sorted(set(wg.assigned) | set(ws_vars)):
        out += f"    let mut {v}: i32 = 0;\n"
    if cplx:
        out += "    mnthr1 = j.mnthr(17.0, 9.0);\n    mnthr2 = j.mnthr(5.0, 3.0);\n"
    out += "    {\n"
    out += "\n".join(wg.lines) + "\n"
    out += "    }\n"
    out += "    Ws { minwrk, maxwrk, mnthr, mnthr1, mnthr2, bdspac, wrkbl }\n}\n\n"
    # --- paths ---
    bound = "DdCtx + CxCtx" if cplx else "DdCtx"
    out += f"""/// The branches of `gesdd`: returns `(info, ie)`.
pub(super) fn paths<C: {bound}>(
    c: &mut C,
    j: &Jobs,
    ws: &Ws,
    zero: C::T,
    one: C::T,
) -> Result<(i32, i32)> {{
    let Jobs {{
        wntqa, wntqs, wntqas, wntqo, wntqn, m, n, minmn, lda, ldu, ldvt, lwork, ..
    }} = *j;
    let Ws {{ mnthr, mnthr1, mnthr2, bdspac, wrkbl, .. }} = *ws;
    let mut info: i32 = 0;
"""
    for v in sorted(set(bg.assigned) - {"mnthr", "mnthr1", "mnthr2", "bdspac", "wrkbl", "info"}):
        out += f"    let mut {v}: i32 = 0;\n"
    out += "    {\n"
    out += "\n".join(bg.lines) + "\n"
    out += "    }\n"
    out += "    Ok((info, ie))\n}\n"
    return out


def main():
    ref, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    for flavor, src in (("real", "dgesdd.f"), ("complex", "zgesdd.f")):
        wg, bg = generate(ref / "SRC" / src, flavor)
        text = render(wg, bg, flavor, src)
        (outdir / f"{flavor}_gen.rs").write_text(text)
        print(f"wrote {outdir / (flavor + '_gen.rs')}: {len(text.splitlines())} lines")


if __name__ == "__main__":
    main()
