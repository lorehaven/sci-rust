#!/usr/bin/env python3
"""Shrink the sub-array windows of the translated routines.

The translator hands a callee `CALL F( ..., A( I, J ), LDA, ... )` a *copy* of
the sub-array (`vwin`/`mwin` in `src/helpers/win.rs`) and copies the changes
back afterwards. For arguments whose extent it could not work out it copies
everything from the start address to the end of the array, so a call on a
small leaf block costs as much as the whole matrix, and a strided vector
(`dlartv( nr, ab(..), inca, ... )`) is copied with all the gaps in between.

This pass rewrites those call sites, in place:

  * **Extent from the callee's documentation.** The `\\param` dimensions of the
    Fortran routine (`B(LDB, NRHS)`, `X(1+(N-1)*abs(INCX))`) are evaluated with
    the call's own arguments; the window length becomes `min(old, needed)`.
    A few BLAS routines whose documentation names an intermediate (`ka`) are
    tabulated; where the extent depends on a flag the larger case is used.
  * **Strided vectors.** For the vector routines listed in `STRIDED`, a vector
    argument with a non-unit increment is gathered into a compact array
    (`swin`), the callee is called with increment `signum(inc)`, and the
    changed elements are scattered back (`sput_`).

Both keep the semantics exactly (the parity tests stay bit-exact); they only
copy less. Run:  python3 tools/tighten_windows.py [files...]   (default: all of src/)
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.dirname(HERE)
REPO = os.path.dirname(CRATE)
REF = os.path.join(REPO, "external", "lapack")
SIGS = json.load(open("/tmp/lapack-rs-translate/gen/sigs.json"))

# --- strided vector callees: name root -> (n arg, [(vector arg, increment arg)])
STRIDED = {
    "copy": (0, [(1, 2), (3, 4)]),
    "swap": (0, [(1, 2), (3, 4)]),
    "scal": (0, [(2, 3)]),
    "axpy": (0, [(2, 3), (4, 5)]),
    "rot": (0, [(1, 2), (3, 4)]),
    "dot": (0, [(1, 2), (3, 4)]),
    "lacgv": (0, [(1, 2)]),
    "largv": (0, [(1, 2), (3, 4), (5, 6)]),
    "lartv": (0, [(1, 2), (3, 4), (5, 7), (6, 7)]),
    "lar2v": (0, [(1, 4), (2, 4), (3, 4), (5, 7), (6, 7)]),
}

# --- BLAS routines whose documentation names an intermediate: conservative columns
#     (argument name -> expression over the call's arguments, in Rust param names)
BLAS_COLS = {
    "gemm": {"a": "max(m, k)", "b": "max(n, k)", "c": "n"},
    "symm": {"a": "max(m, n)", "b": "n", "c": "n"},
    "hemm": {"a": "max(m, n)", "b": "n", "c": "n"},
    "trmm": {"a": "max(m, n)", "b": "n"},
    "trsm": {"a": "max(m, n)", "b": "n"},
    "syrk": {"a": "max(n, k)", "c": "n"},
    "herk": {"a": "max(n, k)", "c": "n"},
    "syr2k": {"a": "max(n, k)", "b": "max(n, k)", "c": "n"},
    "her2k": {"a": "max(n, k)", "b": "max(n, k)", "c": "n"},
    "gemv": {"a": "n"},
    "ger": {"a": "n"},
    "geru": {"a": "n"},
    "gerc": {"a": "n"},
}

# --- extents the documentation does not give, read off the routines' workspace
#     layouts (`n`/`smlsiz` of the caller are allowed here, see `Env`)
EXTENTS = {
    "laed8_br": {"d": ["n"], "q": ["ldq", "n"], "indxq": ["n"], "z": ["n"], "dlambda": ["n"],
                 "q2": ["ldq2", "n"], "w": ["n"], "perm": ["n"], "givcol": ["2", "n"],
                 "givnum": ["2", "n"], "indxp": ["n"], "indx": ["n"]},
    "laed9_br": {"qin": ["ldqin", "k"], "qout": ["ldqout", "k"], "dlambda": ["k"], "w": ["k"],
                 "delta": ["k"], "wprod": ["k"], "wsgn": ["k"], "tau": ["k"], "near": ["2", "k"]},
    "laed7_br": {"d": ["n"], "indxq": ["n"], "blo": ["n"], "bhi": ["n"], "work": ["14*n"],
                 "iwork": ["5*n"]},
    "steqr_boundary_br": {"d": ["n"], "e": ["n"], "blo": ["n"], "bhi": ["n"], "q": ["ldq*n"],
                          "work": ["2*n"]},
    "laed0_merge_pair": {"work": ["max(16*n, 2*n + smlsiz*smlsiz + 2*smlsiz - 2)"],
                         "iwork": ["max(1, 7*n)"]},
    "laed0_br": {"d": ["n"], "e": ["n"], "work": ["max(16*n, 2*n + smlsiz*smlsiz + 2*smlsiz - 2)"],
                 "iwork": ["max(1, 7*n)"]},
    # workspaces whose length is only compared with a minimum or used to pick a block size
    # (the optimal length is below these caps, so more room changes nothing)
    "orgqr": {"work": ["max(1, n)*64"]}, "ungqr": {"work": ["max(1, n)*64"]},
    "orglq": {"work": ["max(1, m)*64"]}, "unglq": {"work": ["max(1, m)*64"]},
    "bbcsd": {"work": ["10*q + 16"]},
    "orbdb5": {"work": ["n"]}, "unbdb5": {"work": ["n"]}, "orbdb6": {"work": ["n"]}, "unbdb6": {"work": ["n"]},
    "orbdb": {"work": ["16*m + 16"]}, "unbdb": {"work": ["16*m + 16"]},
    "latm2": {"iwork": ["max(m, n)"]}, "latm3": {"iwork": ["max(m, n)"]},
    # norm routines: WORK is only used (N long) for the 1/infinity norms
    "lange": {"work": ["max(m, n)"]}, "langb": {"work": ["n"]}, "lansy": {"work": ["n"]},
    "lanhe": {"work": ["n"]}, "lansb": {"work": ["n"]}, "lanhb": {"work": ["n"]},
    "lansp": {"work": ["n"]}, "lanhp": {"work": ["n"]}, "lantr": {"work": ["max(m, n)"]},
    "lantb": {"work": ["n"]}, "lantp": {"work": ["n"]}, "langt": {"work": ["n"]},
    # DLAROT touches A(1 + inext + (nl-1)*iinc) at most: a row pair (stride lda) or a column pair
    "larot": {"a": ["__LAROT__"]},
}

PRECS = "sdcz"


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def balanced(s, i):
    """Index just past the parenthesis group that opens at s[i]."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced")


# ------------------------------------------------------------------ docs

_dims_cache = {}


def _fortran_header_args(path):
    """Argument names (lowercase) of the first SUBROUTINE/FUNCTION in the file."""
    txt = open(path, errors="replace").read()
    code = "\n".join(l for l in txt.split("\n") if not re.match(r"^[*cC!]", l) and not l.lstrip().startswith("!"))
    code = re.sub(r"\n {5}\S\s*", " ", code)
    code = re.sub(r"&\s*\n\s*&?", " ", code)
    m = re.search(r"\b(?:subroutine|function)\s+\w+\s*\(([^)]*)\)", code, re.I)
    return [x.strip().lower() for x in m.group(1).split(",") if x.strip()] if m else []


def doc_dims(callee):
    """Fortran param name -> list of dimension strings (unconditional ones only),
    plus the routine's Fortran argument order, as (dims, order)."""
    if callee in _dims_cache:
        return _dims_cache[callee]
    res, order = {}, []
    for d in ("SRC", "BLAS/SRC", "TESTING/MATGEN"):
        for ext in ("f", "f90"):
            path = f"{REF}/{d}/{callee}.{ext}"
            if not os.path.exists(path):
                continue
            order = _fortran_header_args(path)
            texts, cur = {}, None
            for line in open(path, errors="replace"):
                m = re.match(r"[*!]>\s*\\param\[(\w+(?:,\w+)?)\]\s+(\w+)", line)
                if m:
                    cur = m.group(2).lower()
                    texts[cur] = ""
                    continue
                if cur and re.match(r"[*!]>", line):
                    texts[cur] += line[2:]
                elif cur and not re.match(r"[*!]", line):
                    cur = None
            for nm, txt in texts.items():
                flat = " ".join(txt.split())
                entries = []
                for dmatch in re.finditer(r"dimension(?:\s+at\s+least)?\s*\(", flat, re.I):
                    i0 = dmatch.end() - 1
                    depth, inner, tail = 0, None, ""
                    for i in range(i0, len(flat)):
                        depth += flat[i] == "("
                        depth -= flat[i] == ")"
                        if depth == 0:
                            inner, tail = flat[i0 + 1:i], flat[i + 1:]
                            break
                    if inner is None:
                        entries = None
                        break
                    cm = re.match(r"\s*,?\s*(?:and\s+)?(?:only\s+)?if\s+(\w+)\s*=\s*(\d+)\b", tail, re.I)
                    if cm:
                        entries.append((split_top(inner), (cm.group(1).lower(), cm.group(2))))
                    elif re.match(r"\s*[,;]?\s*(if|when|otherwise|else|where|unless|and\s+is)\b", tail, re.I):
                        entries = None  # a condition we cannot evaluate
                        break
                    else:
                        entries.append((split_top(inner), None))
                if entries:
                    res[nm] = entries
            break
        if order:
            break
    _dims_cache[callee] = (res, order)
    return _dims_cache[callee]


def pick_dims(entries, fnames, args):
    """The documented extent that applies to this call, or None."""
    if not entries:
        return None
    if len(entries) == 1 and entries[0][1] is None:
        return entries[0][0]
    for dims, cond in entries:
        if cond is None:
            continue
        name, val = cond
        if name in fnames:
            actual = args[fnames.index(name)].strip()
            if actual == val:
                return dims
    # a flag held in a variable: the case that references the array (`= 1`) is
    # the larger one, and a window can only be too big, never too small
    if all(c is None or c[0] == "icompq" for _, c in entries):
        for dims, cond in entries:
            if cond and cond[0] in fnames and not args[fnames.index(cond[0])].strip().isdigit() and cond[1] == "1":
                return dims
    return None


def rust_params(callee):
    sig = SIGS.get(callee)
    if not sig:
        return None
    decl = sig[1]
    m = re.match(r"pub fn \w+(<.*?>)?\s*\(", decl.strip(), re.S)
    if not m:
        return None
    rest = decl.strip()[m.end():]
    end = balanced("(" + rest, 0) - 1
    names = []
    for p in split_top(rest[: end - 1]):
        if ":" in p:
            names.append(p.split(":", 1)[0].strip().replace("mut ", "").lower())
    return names


class Env(dict):
    """Argument texts by (lowercase Fortran) name, falling back to a local of the
    calling function with the same name (documented extents such as `NLVL`, which
    the callee derives from its arguments exactly as the caller did)."""

    FALLBACK = {"nlvl", "smlsiz"}
    table_mode = False

    def __init__(self, items, caller_body):
        super().__init__(items)
        self.body = caller_body

    def __contains__(self, k):
        if dict.__contains__(self, k):
            return True
        if k in self.FALLBACK and re.search(r"let mut " + k + r"\b", self.body) is not None:
            return True
        # hand-written extents may name the caller's own `n` (a parameter or a local)
        return self.table_mode and k == "n" and re.search(r"\bn: i32|let mut n:", self.body) is not None

    def __getitem__(self, k):
        return dict.__getitem__(self, k) if dict.__contains__(self, k) else k


def to_rust(expr, env):
    """A Fortran dimension expression as Rust over the call's argument texts, or None."""
    e = expr.strip()
    if e in ("*", ""):
        return None
    toks = re.findall(r"[A-Za-z_]\w*|\d+|\*\*|[-+*/(),]", e.replace(" ", ""))
    if "".join(toks) != e.replace(" ", ""):
        return None
    out = []
    for t in toks:
        tl = t.lower()
        if re.fullmatch(r"\d+", t) or t in "-+*/(),":
            out.append(t)
        elif tl == "max":
            out.append("i32::max")
        elif tl == "min":
            out.append("i32::min")
        elif tl == "abs":
            out.append("i32::abs")
        elif tl in env:
            out.append(f"({env[tl]})")
        else:
            return None
    res = "".join(out)
    # Fortran MAX/MIN take any number of arguments; Rust's take two
    for m in re.finditer(r"i32::(?:max|min)\(", res):
        if len(split_top(res[m.end() - 1 + 1: balanced(res, m.end() - 1) - 1])) != 2:
            return None
    return res


# ------------------------------------------------------------- rewriting

WIN_DEF = re.compile(r"let (?:mut )?(w\d+_) =\s*(vwin|mwin)\(")


def block_end(text, pos):
    """Index of the `}` closing the block that contains `pos`."""
    depth = 0
    for j in range(pos, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            if depth == 0:
                return j
            depth -= 1
    return len(text)


def find_call(text, pos, wname, limit=None):
    """The first call after `pos` that takes `&[mut] wname` as an argument.
    Returns (callee, call_start, args_start, args_end, args) or None."""
    pat = re.compile(r"&(?:mut )?" + re.escape(wname) + r"\b")
    for m in pat.finditer(text, pos, limit if limit is not None else len(text)):
        # scan back to the opening parenthesis of the enclosing call
        depth = 0
        i = m.start() - 1
        while i >= 0:
            ch = text[i]
            if ch == ")":
                depth += 1
            elif ch == "(":
                if depth == 0:
                    break
                depth -= 1
            elif ch in ";{}" and depth == 0:
                i = -1
                break
            i -= 1
        if i < 0:
            continue
        j = i - 1
        while j >= 0 and (text[j].isalnum() or text[j] == "_"):
            j -= 1
        callee = text[j + 1:i]
        if callee in ("vput_", "mput_", "clone", "sput_", ""):
            continue
        end = balanced(text, i)
        args = split_top(text[i + 1:end - 1])
        return callee, j + 1, i + 1, end - 1, args
    return None


def process(text):
    changed = 0
    out = []
    pos = 0
    # work left to right on definitions; rewrite by building replacement edits
    edits = []  # (start, end, replacement)
    strided = {}  # (args_start, args_end) -> {'args', 'edits', 'done', 'mods', 'vecs'}
    for m in WIN_DEF.finditer(text):
        wname, kind = m.group(1), m.group(2)
        call_open = m.end() - 1
        win_end = balanced(text, call_open)
        win_args = split_top(text[call_open + 1:win_end - 1])
        already = "i32::min(" in text[m.start():win_end]
        bend = block_end(text, win_end)
        call = find_call(text, win_end, wname, bend)
        if not call:
            continue
        callee, cstart, astart, aend, args = call
        # window argument index
        idx = None
        for k, a in enumerate(args):
            if re.fullmatch(r"&(?:mut )?" + re.escape(wname), a.strip()):
                idx = k
        if idx is None:
            continue
        root = callee[1:] if callee[:1] in PRECS else callee
        names = rust_params(callee)
        if names is None or len(names) != len(args):
            continue
        root_ = callee[1:] if callee[:1] in PRECS else callee
        dd, order = doc_dims(callee)
        if not dd and not order:
            dd, order = doc_dims(root_)
        fnames = order if len(order) == len(names) else names
        env = {fnames[k]: args[k] for k in range(len(args)) if not args[k].strip().startswith("&")}
        env.update({names[k]: args[k] for k in range(len(args)) if not args[k].strip().startswith("&")})
        fn_start = text.rfind("\npub fn ", 0, m.start())
        env = Env(env, text[max(fn_start, 0):m.start()])
        # ---- strided vector: gather into a compact array
        gemv_vec = None
        if kind == "vwin" and root == "gemv" and idx in (6, 9) and len(args) == 11:
            tr = args[0].strip()
            if tr.endswith("NoTranspose") or tr.endswith("::Transpose") or tr.endswith("ConjugateTranspose"):
                notrans = tr.endswith("NoTranspose")
                # x has n entries for 'N' and m otherwise; y the other way round
                cnt = args[2] if (idx == 6) == notrans else args[1]
                gemv_vec = (cnt.strip(), args[7 if idx == 6 else 10].strip(), 7 if idx == 6 else 10)
        elif kind == "vwin" and root in ("larf", "larf1f", "larf1l") and len(args) >= 8 and idx == 3:
            sd = args[0].strip()
            if sd.endswith("Left") or sd.endswith("Right"):
                gemv_vec = (args[1 if sd.endswith("Left") else 2].strip(), args[4].strip(), 4)
        elif kind == "vwin" and root in ("larfg", "larfgp") and len(args) == 5 and idx == 2:
            gemv_vec = (f"({args[0].strip()}) - 1", args[3].strip(), 3)
        st = STRIDED.get(root) if root in os.environ.get('STRIDED_ROOTS', ','.join(STRIDED)).split(',') else None
        if gemv_vec is not None and gemv_vec[1] != "1" and "&" not in gemv_vec[0] + gemv_vec[1]:
            n_text, inc_text, inc_i = gemv_vec
            se = strided.setdefault((astart, aend), {"args": args, "edits": [], "done": set(), "mods": {}, "vecs": [(idx, inc_i)]})
            se["edits"].append((m.start(2), m.end(2), "swin"))
            se["edits"].append((call_open + 1, win_end - 1, ", ".join(win_args[:2] + [n_text, inc_text])))
            for mp in re.finditer(r"vput_\(", text[aend:bend]):
                s0 = aend + mp.start() + len("vput_")
                e0 = balanced(text, s0)
                pa = split_top(text[s0 + 1:e0 - 1])
                if len(pa) == 5 and pa[3].strip() in (f"&{wname}", f"&mut {wname}"):
                    se["edits"].append((aend + mp.start(), aend + mp.start() + len("vput_"), "sput_"))
                    se["edits"].append((s0 + 1, e0 - 1, ", ".join(pa[:2] + [n_text, inc_text] + pa[3:])))
                    break
            se["done"].add(idx)
            se["mods"][inc_i] = f"i32::signum({inc_text})"
            continue
        if kind == "vwin" and st:
            n_i, vecs = st
            hit = [(v, i) for v, i in vecs if v == idx]
            if hit:
                inc_i = hit[0][1]
                inc_text, n_text = args[inc_i].strip(), args[n_i].strip()
                if inc_text != "1" and "&" not in inc_text + n_text and not n_text.startswith("*"):
                    se = strided.setdefault((astart, aend), {"args": args, "edits": [], "done": set(), "mods": {}, "vecs": vecs})
                    se["edits"].append((m.start(2), m.end(2), "swin"))
                    se["edits"].append((call_open + 1, win_end - 1, ", ".join(win_args[:2] + [n_text, inc_text])))
                    for mp in re.finditer(r"vput_\(", text[aend:bend]):
                        s0 = aend + mp.start() + len("vput_")
                        e0 = balanced(text, s0)
                        pa = split_top(text[s0 + 1:e0 - 1])
                        if len(pa) == 5 and pa[3].strip() in (f"&{wname}", f"&mut {wname}"):
                            se["edits"].append((aend + mp.start(), aend + mp.start() + len("vput_"), "sput_"))
                            se["edits"].append((s0 + 1, e0 - 1, ", ".join(pa[:2] + [n_text, inc_text] + pa[3:])))
                            break
                    se["done"].add(idx)
                    se["mods"][inc_i] = f"i32::signum({inc_text})"
                    continue
        if already:
            continue
        # ---- needed extent
        needed = None
        pname = names[idx]
        if kind == "mwin" and root in BLAS_COLS and pname in BLAS_COLS[root]:
            needed = to_rust(BLAS_COLS[root][pname], env)
        else:
            dims = pick_dims(dd.get(fnames[idx]) or dd.get(pname), fnames, args)
            tab = EXTENTS.get(root_, {}).get(pname)
            if tab is not None:
                env.table_mode = True
                if tab == ["__LAROT__"]:
                    dims = None
                    lrows, nl, lda = (env.get(k) for k in ("lrows", "nl", "lda"))
                    if lrows and nl and lda and kind == "vwin":
                        needed = f"i32::max(1, if {lrows} {{ 2 + (({nl}) - 1) * ({lda}) }} else {{ 1 + ({lda}) + (({nl}) - 1) }})"
                else:
                    dims = tab
            # a vector with an increment: the strided extent, whatever the docs say
            # (some BLAS docs still read "dimension (N)")
            fn = fnames[idx]
            if kind == "vwin" and fn[-1:] in "xyz" and f"inc{fn[-1]}" in fnames and "n" in fnames and not ({"m", "k", "trans", "side", "kl", "ku", "uplo"} & set(fnames)):
                dims = [f"1 + (N - 1)*abs(INC{fn[-1].upper()})"]
            if kind == "vwin" and root_ in ("gemv", "gbmv") and fnames[idx] in ("x", "y") and fnames[:1] == ["trans"]:
                tr = args[0].strip()
                if tr.endswith("NoTranspose") or tr.endswith("Transpose"):
                    notrans = tr.endswith("NoTranspose")
                    cnt = ("N" if notrans else "M") if fnames[idx] == "x" else ("M" if notrans else "N")
                    if root_ == "gbmv":
                        cnt = None  # band storage: leave to the documentation
                    if cnt:
                        dims = [f"1 + ({cnt} - 1)*abs(INC{fnames[idx].upper()})"]
            if kind == "vwin" and root_ in ("larf", "larf1f", "larf1l") and pname == "v":
                sd = env.get("side", "")
                if sd.endswith("Left"):
                    dims = ["1 + (M - 1)*abs(INCV)"]
                elif sd.endswith("Right"):
                    dims = ["1 + (N - 1)*abs(INCV)"]
            if kind == "vwin" and root_ in ("larf", "larf1f", "larf1l") and pname == "work":
                sd = env.get("side", "")
                if sd.endswith("Left"):
                    dims = ["N"]
                elif sd.endswith("Right"):
                    dims = ["M"]
            if dims:
                if kind == "mwin" and len(dims) == 2:
                    needed = to_rust(dims[1], env)
                elif kind == "vwin" and len(dims) == 1:
                    needed = to_rust(dims[0], env)
        if needed is None:
            continue
        if kind == "vwin":
            # vwin(arr, off, len): tighten len; the matching vput_ has the same len text
            old = win_args[2]
            new = f"i32::min({old}, i32::max(1, {needed}))"
            edits.append((m.end() - 1 + 1, win_end - 1, ", ".join(win_args[:2] + [new])))
            # the put-back
            mp = re.compile(r"vput_\(\s*" + re.escape(win_args[0]) + r",").search(text, aend)
            # find the vput_ whose window arg is this one
            for mp in re.finditer(r"vput_\(", text[aend:bend]):
                s0 = aend + mp.start() + len("vput_")
                e0 = balanced(text, s0)
                pa = split_top(text[s0 + 1:e0 - 1])
                if len(pa) == 5 and pa[3].strip() in (f"&{wname}", f"&mut {wname}"):
                    edits.append((s0 + 1, e0 - 1, ", ".join(pa[:2] + [new] + pa[3:])))
                    break
                if mp.start() > 6000:
                    break
        else:
            old = win_args[3]
            new = f"i32::min({old}, i32::max(1, {needed}))"
            edits.append((call_open + 1, win_end - 1, ", ".join(win_args[:3] + [new])))
            for mp in re.finditer(r"mput_\(", text[aend:bend]):
                s0 = aend + mp.start() + len("mput_")
                e0 = balanced(text, s0)
                pa = split_top(text[s0 + 1:e0 - 1])
                if len(pa) == 6 and pa[4].strip() in (f"&{wname}", f"&mut {wname}") and pa[3].strip() == old.strip():
                    edits.append((s0 + 1, e0 - 1, ", ".join(pa[:3] + [new] + pa[4:])))
                    break
                if mp.start() > 6000:
                    break
            else:
                # no write-back found: read-only window, definition alone is enough
                pass
        changed += 1
    for (a0, a1), se in strided.items():
        # every vector sharing a modified increment must have been gathered too
        need = {v for v, i in se["vecs"] if i in se["mods"] and v < len(se["args"])}
        if not need <= se["done"]:
            continue
        edits.extend(se["edits"])
        edits.append((a0, a1, ", ".join(se["mods"].get(k, a) for k, a in enumerate(se["args"]))))
        changed += len(se["done"])
    # apply edits (non-overlapping check)
    edits.sort()
    res, last = [], 0
    for s, e, r in edits:
        if s < last:
            print('overlapping edit skipped', file=sys.stderr)
            continue
        res.append(text[last:s])
        res.append(r)
        last = e
    res.append(text[last:])
    return "".join(res), changed


def main():
    files = sys.argv[1:] or sorted(glob.glob(f"{CRATE}/src/*.rs"))
    total = 0
    for f in files:
        t = open(f).read()
        if "vwin(" not in t and "mwin(" not in t:
            continue
        new, n = process(t)
        if n:
            open(f, "w").write(new)
            total += n
            print(f"{os.path.relpath(f, CRATE)}: {n} windows tightened")
    print("total", total)


if __name__ == "__main__":
    main()
