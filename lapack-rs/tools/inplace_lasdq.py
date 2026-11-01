#!/usr/bin/env python3
"""Hand `?lasdq` its `VT`, `U` and `C` blocks as views of the parent arrays.

`?lalsd` and `?lalsa` pass `?lasdq` windows copied out of `work` and `b` and copy
them back with `mput_`. `U` is not referenced (`nru = 0`; the reference passes the
same storage for it), so it gets a dummy; `VT` and `C` become `MatMut` views.

Usage: python3 tools/inplace_lasdq.py src/lals.rs
"""

from __future__ import annotations

import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_blas import balanced, split_top  # noqa: E402
from inplace_win import find_def  # noqa: E402

CALL = re.compile(r"\b([sd])lasdq\(")


def window(text, var, before):
    d = find_def(text, var, before)
    if d is None:
        return None
    dend = balanced(text, d.end() - 1)
    dargs = split_top(text[d.end() : dend - 1])
    semi = re.match(r"\s*;", text[dend:])
    cl = re.compile(r"\s*let " + var + r"o = " + var + r"\.clone\(\);").match(text, dend + (semi.end() if semi else 0))
    if len(dargs) != 4 or not semi or not cl:
        return None
    return d.start(), cl.end(), dargs


def both_blocks(text, m, cend, args):
    """`nru > 0`, `ncc = 0`: `VT` and `U` are two blocks of one array, `C` is empty."""
    if args[5] != "0":
        return None
    ms = [re.fullmatch(r"&mut (w\d+_)", args[i]) for i in (8, 10, 12)]
    if not all(ms):
        return None
    vars_ = [x.group(1) for x in ms]
    ws = [window(text, v, m.start()) for v in vars_]
    if not all(ws) or ws[0][2][0] != ws[1][2][0]:
        return None
    puts = []
    for var, (_s, _e, dargs) in zip(vars_, ws):
        pm = re.compile(r"mput_\(\s*" + re.escape(dargs[0]) + r",[^;]*?&" + var + r",\s*&" + var + r"o,?\s*\);\s*").search(text, cend, cend + 4000)
        if not pm:
            return None
        puts.append(pm)
    (par, ovt, ldvt, cvt), (_p, ou, ldu, cu) = ws[0][2], ws[1][2]
    newargs = list(args)
    newargs[8] = f"&mut MatMut::new(vtb_, ({ldvt}) as usize, ({ldvt}) as usize, ({cvt}) as usize)"
    newargs[10] = f"&mut MatMut::new(ub_, ({ldu}) as usize, ({ldu}) as usize, ({cu}) as usize)"
    newargs[12] = "&mut MatMut::new(&mut dc_, 1, 1, 1)"
    call = (
        f"{{ let (vtb_, ub_) = crate::helpers::win::split2_mut({par}.get_data_mut(), ({ovt}).max(0) as usize, ({ou}).max(0) as usize); "
        f"let mut dc_ = [Default::default(); 1]; {m.group(0)}{', '.join(newargs)})"
    )
    qm = re.match(r"\s*\??\s*;", text[cend:])
    call_end = cend + qm.end()
    return (m.start(), call_end, call + text[cend:call_end].strip().rstrip(";") + " };", ws, puts)


def process(text):
    changed, edits = 0, []
    for m in CALL.finditer(text):
        op = m.end() - 1
        cend = balanced(text, op)
        args = split_top(text[op + 1 : cend - 1])
        if len(args) != 15:
            continue
        if args[4] != "0":
            both = both_blocks(text, m, cend, args)
            if both:
                edits.append(both)
                changed += 1
            continue
        ms = [re.fullmatch(r"&mut (w\d+_)", args[i]) for i in (8, 10)]
        if not all(ms):
            continue
        cm = re.fullmatch(r"&mut (w\d+_)", args[12])
        vars_ = [x.group(1) for x in ms] + ([cm.group(1)] if cm else [])
        ws = [window(text, v, m.start()) for v in vars_]
        if not all(ws):
            continue
        # the mput_ of each window, somewhere after the call
        tail_end = cend + 4000
        puts = []
        for var, (_s, _e, dargs) in zip(vars_, ws):
            pm = re.compile(r"mput_\(\s*" + re.escape(dargs[0]) + r",[^;]*?&" + var + r",\s*&" + var + r"o,?\s*\);\s*").search(text, cend, tail_end)
            if not pm:
                break
            puts.append(pm)
        if len(puts) != len(vars_):
            continue
        (vp, vo, vl, _vc) = ws[2 - 2][2]
        cw = ws[2][2] if cm else None
        new_vt = f"&mut MatMut::new(&mut {vp}.get_data_mut()[a0_..], ({vl}) as usize, ({vl}) as usize, ({_vc}) as usize)"
        new_c = (
            f"&mut MatMut::new(&mut {cw[0]}.get_data_mut()[a1_..], ({cw[2]}) as usize, ({cw[2]}) as usize, ({cw[3]}) as usize)"
            if cw
            else args[12]
        )
        co = cw[1] if cw else "0"
        newargs = list(args)
        newargs[8], newargs[10], newargs[12] = new_vt, "&mut MatMut::new(&mut du_, 1, 1, 1)", new_c
        call = (
            f"{{ let a0_ = ({vo}).max(0) as usize; let a1_ = ({co}).max(0) as usize; let mut du_ = [Default::default(); 1]; "
            f"{m.group(0)}{', '.join(newargs)})"
        )
        qm = re.match(r"\s*\??\s*;", text[cend:])
        call_end = cend + qm.end()
        edits.append((m.start(), call_end, call + text[cend:call_end].strip().rstrip(";") + " };", ws, puts))
        changed += 1
    if not changed:
        return text, 0
    # apply from the end
    out = text
    for start, end, new, ws, puts in sorted(edits, key=lambda e: -e[0]):
        cuts = [(w[0], w[1]) for w in ws] + [(p.start(), p.end()) for p in puts]
        cuts.append((start, end))
        repl = {(start, end): new}
        for a, b in sorted(cuts, key=lambda c: -c[0]):
            out = out[:a] + repl.get((a, b), "") + out[b:]
    return out, changed


def main():
    for f in sys.argv[1:]:
        t = open(f).read()
        new, n = process(t)
        if n:
            open(f, "w").write(new)
        print(f"{f}: {n} calls rewritten")


if __name__ == "__main__":
    main()
