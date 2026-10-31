#!/usr/bin/env python3
"""Call `?largv`, `?lartv` and `?rot` on in-place views instead of window copies.

`tighten_windows.py` makes each window as small as it can; for the plane
rotation kernels (`DLARGV`, `DLARTV`, `DROT`, ...) that are called thousands
of times on tiny strided pieces of one band matrix, even a small copy per
call costs more than the rotation. This pass rewrites such a call

    let mut w2_ = swin(ab, off1, n, inc1); let mut w4_ = swin(ab, off2, n, inc2);
    ... dlartv(n, &mut w2_, signum(inc1), &mut w4_, ..., &w6_, &w8_, ...);
    sput_(...); sput_(...);

into

    let ab_c = cells_of(ab.get_data_mut());
    dlartv_k(n, &mut CellView::new(ab_c, off1), inc1, &mut CellView::new(ab_c, off2), inc2, ...);

so the kernel reads and writes the parent array directly (see
`src/helpers/cells.rs`). Scalar arguments that read the same arrays
(`work[j]`) are evaluated first.

Usage: python3 tools/view_windows.py src/gbbrd.rs
"""

from __future__ import annotations

import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tighten_windows import balanced, split_top  # noqa: E402

CALL = re.compile(r"\b([sdcz])(largv|lartv|rot|drot|srot|larot)\(|\b(csrot|zdrot)\(")
DEF = re.compile(r"let (?:mut )?(w\d+_) =\s*(swin|vwin)\(")


def kernel_for(name):
    if name.endswith("largv"):
        return name + "_k"
    if name.endswith("lartv"):
        return name + "_k"
    return None


def process(text):
    out = []
    pos = 0
    changed = 0
    for m in CALL.finditer(text):
        name = (m.group(0)[:-1])
        if m.start() < pos:
            continue
        if name.endswith("larot"):
            kind = "larot"
        elif name.endswith("largv") or name.endswith("lartv"):
            kind = "lar"
        elif name.endswith("rot"):
            kind = "rot"
        else:
            continue
        op = m.end() - 1
        cend = balanced(text, op)
        args = split_top(text[op + 1:cend - 1])
        wins = {}
        for i, a in enumerate(args):
            wm = re.fullmatch(r"&(?:mut )?(w\d+_)", a.strip())
            if wm:
                wins[i] = wm.group(1)
        if not wins:
            continue
        # window definitions (search back within the enclosing block)
        defs = {}
        first = None
        ok = True
        for i, w in wins.items():
            dm = None
            for d in DEF.finditer(text, 0, m.start()):
                if d.group(1) == w:
                    dm = d
            if dm is None:
                ok = False
                break
            dstart = dm.start()
            dend = balanced(text, dm.end() - 1)
            dargs = split_top(text[dm.end():dend - 1])
            defs[i] = (dm.group(2), dargs, dstart, dend)
            first = dstart if first is None else min(first, dstart)
        if not ok:
            continue
        # everything between the first definition and the call must be window plumbing
        between = text[first:m.start()]
        resid = re.sub(r"let (?:mut )?w\d+_ =\s*(?:swin|vwin)\(.*?\);", "", between, flags=re.S)
        resid = re.sub(r"let w\d+_o = w\d+_\.clone\(\);", "", resid)
        resid = re.sub(r"let w\d+_n = [^;]*;", "", resid)
        if resid.strip():
            continue
        # the matching put-backs after the call
        end = cend
        tail = text[cend:]
        rest = tail
        consumed = 0
        puts = 0
        while True:
            pm = re.match(r"\s*;?\s*((?:sput_|vput_)\()", rest)
            if not pm:
                break
            po = pm.end() - 1
            pe = balanced(rest, po)
            semi = re.match(r"\s*;", rest[pe:])
            consumed_here = pe + (semi.end() if semi else 0)
            rest = rest[consumed_here:]
            consumed += consumed_here
            puts += 1
        # trailing `?;` or `;` after the call itself
        cm = re.match(r"\s*\??\s*;", tail)
        if puts and cm and not tail[: cm.end()].strip().startswith(";") and False:
            pass
        call_semi = re.match(r"\s*\??\s*;", text[cend:])
        if not call_semi:
            continue
        qmark = "?" if "?" in call_semi.group(0) else ""
        end = cend + call_semi.end()
        rest = text[end:]
        puts = 0
        consumed = 0
        while True:
            pm = re.match(r"\s*((?:sput_|vput_)\()", rest)
            if not pm:
                break
            po = pm.end() - 1
            pe = balanced(rest, po)
            semi = re.match(r"\s*;", rest[pe:])
            step = pe + (semi.end() if semi else 0)
            rest = rest[step:]
            consumed += step
            puts += 1
        if puts != sum(1 for i in wins if True) - sum(1 for i, (k, *_r) in defs.items() if False):
            # read-only windows have no put-back; every written window has one
            pass
        end += consumed
        # ---- build the replacement
        arrays = {}
        views = []
        offs = []
        newargs = list(args)
        pre = []
        inc_override = {}
        for i, w in wins.items():
            kind_w, dargs, _s, _e = defs[i]
            arr = dargs[0].strip()
            if not re.fullmatch(r"\w+", arr):
                ok = False
                break
            off = dargs[1].strip()
            if kind_w == "swin":
                inc_text = dargs[3].strip()
            else:
                inc_text = None  # contiguous window: the call's own increment
            arrays.setdefault(arr, f"{arr}_c")
            vname = f"{w}v"
            offs.append(f"let {w}o = {off};")
            views.append(f"let mut {vname} = CellView::new({arr}_c, {w}o);")
            mut = args[i].strip().startswith("&mut")
            newargs[i] = f"&mut {vname}" if mut else f"&{vname}"
            if inc_text is not None:
                # the increment argument that followed this window
                for j in (i + 1, i + 2):
                    if j < len(args) and "signum" in args[j]:
                        inc_override[j] = inc_text
                        break
        if not ok:
            continue
        for j, t in inc_override.items():
            newargs[j] = t
        # scalar arguments that read the arrays go before the borrows
        scal = []
        for j, a in enumerate(newargs):
            if j not in wins and re.search(r"\b(" + "|".join(arrays) + r")\[", a):
                scal.append(f"let a{j}_ = {a};")
                newargs[j] = f"a{j}_"
        base = name
        if kind == "larot":
            callee = "larot_k"
            wi = next(iter(wins))
            arr = re.search(r"CellView::new\((\w+)_c, (w\d+_)o\)", "\n".join(views))
            newargs[wi] = f"{arr.group(1)}_c, {arr.group(2)}o"
            views = []
        elif kind == "lar":
            callee = f"{base}_k"
        else:
            callee = "rot_v"
            if base in ("csrot", "zdrot"):
                newargs[6] = f"Complex::new({newargs[6]}, 0.0)"
            # rot_v(n, x, incx, y, incy, c, s)
        code = ["{"] + scal + offs
        code += [f"let {a}_c = cells_of({a}.get_data_mut());" for a in arrays]
        code += views
        prefix = {"lar": "crate::largv::", "larot": "crate::larot::"}.get(kind, "crate::blas::rot::")
        code.append(f"{prefix}{callee}({', '.join(newargs)}){qmark};")
        code.append("}")
        out.append(text[pos:first])
        out.append("\n".join(code))
        pos = end
        changed += 1
    out.append(text[pos:])
    return "".join(out), changed


def main():
    for f in sys.argv[1:]:
        t = open(f).read()
        new, n = process(t)
        if n:
            for imp in ("use crate::helpers::cells::{CellView, cells_of};",):
                if imp not in new:
                    new = new.replace("use fortran_array::prelude::*;", "use fortran_array::prelude::*;\n" + imp, 1)
            open(f, "w").write(new)
        print(f"{f}: {n} calls rewritten")


if __name__ == "__main__":
    main()
