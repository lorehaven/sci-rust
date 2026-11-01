#!/usr/bin/env python3
"""Call level-2 BLAS on the parent matrix in place instead of through a window copy.

`tighten_windows.py` leaves a matrix operand as a block copy:

    let w2_ = mwin(a, OFF, LD, COLS);                         // read operand
    dgemv(Trans::Transpose, m, n, alpha, &w2_, lda, x, incx, beta, y, incy)?;

    let mut w4_ = mwin(a, OFF, LD, COLS);   let w4_o = w4_.clone();   // written operand
    dger(m, n, alpha, x, incx, y, incy, &mut w4_, lda)?;
    mput_(a, OFF, LD, COLS, &w4_, &w4_o);

Copying the block (and comparing it back for the write) makes every step of a
reflector loop O(n^2) in memory traffic. This pass addresses the parent's
storage instead: `gemv_s` / `ger_s` take slices and an offset, `symv` / `syr2`
take a view (`MatRef` / `MatMut`). The vector operands stay as they are (small
windows or whole work arrays that never alias the matrix).

Handles `?gemv`, `?ger`/`?gerc`/`?geru`, `?symv`/`?hemv`, `?syr2`/`?her2`.

Usage: python3 tools/inplace_blas.py src/lagge.rs src/lagsy.rs src/laghe.rs
"""

from __future__ import annotations

import re
import sys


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


CALL = re.compile(r"\b([sdcz])(gemv|gerc|geru|ger|symv|hemv|syr2|her2)\(")

# name -> (argument count, index of the matrix operand, writes the matrix)
SHAPE = {
    "gemv": (11, 4, False),
    "ger": (9, 7, True),
    "gerc": (9, 7, True),
    "geru": (9, 7, True),
    "symv": (10, 3, False),
    "hemv": (10, 3, False),
    "syr2": (9, 7, True),
    "her2": (9, 7, True),
}


def find_def(text, name, before):
    pat = re.compile(r"let (?:mut )?" + re.escape(name) + r" =\s*mwin\(")
    found = None
    for m in pat.finditer(text, 0, before):
        found = m
    return found


def vec(expr):
    return re.sub(r"^&(mut )?", "", expr.strip())


def process(text):
    out, pos, changed = [], 0, 0
    for m in CALL.finditer(text):
        if m.start() < pos:
            continue
        func = m.group(2)
        nargs, ai, write = SHAPE[func]
        op = m.end() - 1
        cend = balanced(text, op)
        args = split_top(text[op + 1 : cend - 1])
        if len(args) != nargs:
            continue
        am = re.fullmatch(r"&(?:mut )?(w\d+_)", args[ai])
        if not am:
            continue
        mw = am.group(1)
        d = find_def(text, mw, m.start())
        if d is None:
            continue
        dend = balanced(text, d.end() - 1)
        dargs = split_top(text[d.end() : dend - 1])
        if len(dargs) != 4 or not re.fullmatch(r"\w+", dargs[0]):
            continue
        parent, off, ld, _cols = dargs
        semi = re.match(r"\s*;", text[dend:])
        if not semi:
            continue
        dend2 = dend + semi.end()
        drop_to = dend2
        qm = re.match(r"\s*\??\s*;", text[cend:])
        if not qm:
            continue
        call_end = cend + qm.end()
        tail = text[cend:call_end].strip()
        new_pos = call_end
        if write:
            cl = re.compile(r"\s*let " + mw + r"o = " + mw + r"\.clone\(\);").match(text, dend2)
            if not cl:
                continue
            drop_to = cl.end()
            mm = re.compile(r"\s*mput_\(").match(text, call_end)
            if not mm:
                continue
            mend = balanced(text, mm.end() - 1)
            margs = split_top(text[mm.end() : mend - 1])
            if margs[0] != parent or margs[4] != "&" + mw or margs[5] != "&" + mw + "o":
                continue
            ms = re.match(r"\s*;", text[mend:])
            if not ms:
                continue
            new_pos = mend + ms.end()
        pre = f"let ao_ = ({off}).max(0) as usize; "
        if func == "gemv":
            t, mm_, n_, alpha, _a, lda, x, incx, beta, y, incy = args
            new = (
                f"{{ {pre}gemv_s({t}, {mm_}, {n_}, {alpha}, {parent}.get_data(), ao_, {lda}, "
                f"{vec(x)}.get_data(), 0, {incx}, {beta}, {vec(y)}.get_data_mut(), 0, {incy}){tail} }}"
            )
        elif func in ("ger", "gerc", "geru"):
            mm_, n_, alpha, x, incx, y, incy, _a, lda = args
            conj = "true" if func == "gerc" else "false"
            new = (
                f"{{ {pre}ger_s({conj}, {mm_}, {n_}, {alpha}, {vec(x)}.get_data(), 0, {incx}, "
                f"{vec(y)}.get_data(), 0, {incy}, {parent}.get_data_mut(), ao_, {lda}){tail} }}"
            )
        elif func in ("symv", "hemv"):
            uplo, n_, alpha, _a, lda, x, incx, beta, y, incy = args
            herm = "true" if func == "hemv" else "false"
            new = (
                f"{{ {pre}symv({herm}, {uplo}, {n_}, {alpha}, "
                f"&MatRef::new(&{parent}.get_data()[ao_..], ({ld}) as usize, ({n_}) as usize, ({n_}) as usize), "
                f"{lda}, {x}, {incx}, {beta}, {y}, {incy}){tail} }}"
            )
        else:
            uplo, n_, alpha, x, incx, y, incy, _a, lda = args
            herm = "true" if func == "her2" else "false"
            new = (
                f"{{ {pre}syr2({herm}, {uplo}, {n_}, {alpha}, {x}, {incx}, {y}, {incy}, "
                f"&mut MatMut::new(&mut {parent}.get_data_mut()[ao_..], ({ld}) as usize, ({n_}) as usize, ({n_}) as usize), "
                f"{lda}){tail} }}"
            )
        out.append(text[pos : d.start()])
        out.append(text[drop_to : m.start()])
        out.append(new)
        pos = new_pos
        changed += 1
    out.append(text[pos:])
    return "".join(out), changed


def main():
    for f in sys.argv[1:]:
        t = open(f).read()
        new, n = process(t)
        if n:
            for imp in (
                "use crate::blas::gemv::gemv_s;",
                "use crate::blas::ger::ger_s;",
                "use crate::blas::symv::symv;",
                "use crate::blas::syr2::syr2;",
            ):
                if imp not in new:
                    new = new.replace("use crate::options::", imp + "\nuse crate::options::", 1)
            open(f, "w").write(new)
        print(f"{f}: {n} calls rewritten")


if __name__ == "__main__":
    main()
