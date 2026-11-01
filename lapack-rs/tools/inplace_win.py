#!/usr/bin/env python3
"""Pass matrix windows of a parent array as views instead of block copies.

`tighten_windows.py` hands `?laset`, `?lacpy`, `?lascl` and `?gemm` a copy of the
block they work on (`mwin`) and copies a written block back with `mput_`, which
compares it with a second copy. The kernels take views, so this pass hands them
a `MatRef` / `MatMut` over the parent's storage:

    let mut w2_ = mwin(work, OFF, LD, COLS); let w2_o = w2_.clone();
    dlaset(None, n, n, zero, one, &mut w2_, n);
    mput_(work, OFF, LD, COLS, &w2_, &w2_o);
  becomes
    { let a1_ = (OFF).max(0) as usize;
      dlaset(None, n, n, zero, one, &mut MatMut::new(&mut work.get_data_mut()[a1_..], LD, LD, COLS), n); }

Only calls whose window parents are all different from each other and from the
other array arguments are rewritten (two views of one array cannot be borrowed
at once), and a written window needs its `mput_` right after the call.

Usage: python3 tools/inplace_win.py src/lals.rs
"""

from __future__ import annotations

import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_blas import balanced, split_top  # noqa: E402

CALL = re.compile(r"\b([sdcz])(laset|lacpy|lascl|gemm)\(")
# name -> (argument count, {index: writes})
SHAPE = {
    "laset": (7, {5: True}),
    "lacpy": (7, {3: False, 5: True}),
    "lascl": (9, {7: True}),
    "gemm": (13, {6: False, 8: False, 11: True}),
}


def find_def(text, name, before):
    pat = re.compile(r"let (?:mut )?" + re.escape(name) + r" =\s*mwin\(")
    found = None
    for m in pat.finditer(text, 0, before):
        found = m
    return found


def process(text):
    out, pos, changed = [], 0, 0
    for m in CALL.finditer(text):
        if m.start() < pos:
            continue
        nargs, wins = SHAPE[m.group(2)]
        op = m.end() - 1
        cend = balanced(text, op)
        args = split_top(text[op + 1 : cend - 1])
        if len(args) != nargs:
            continue
        qm = re.match(r"\s*\??\s*;", text[cend:])
        if not qm:
            continue
        call_end = cend + qm.end()
        tail = text[cend:call_end].strip()
        infos = []  # (idx, write, var, def match, parent, off, ld, cols, def_end, clone_end)
        ok = True
        for idx, write in wins.items():
            am = re.fullmatch(r"&(mut )?(w\d+_)", args[idx])
            if not am or bool(am.group(1)) != write:
                ok = False
                break
            var = am.group(2)
            d = find_def(text, var, m.start())
            if d is None:
                ok = False
                break
            dend = balanced(text, d.end() - 1)
            dargs = split_top(text[d.end() : dend - 1])
            semi = re.match(r"\s*;", text[dend:])
            if len(dargs) != 4 or not re.fullmatch(r"\w+", dargs[0]) or not semi:
                ok = False
                break
            dend2 = dend + semi.end()
            clone_end = dend2
            if write:
                cl = re.compile(r"\s*let " + var + r"o = " + var + r"\.clone\(\);").match(text, dend2)
                if not cl:
                    ok = False
                    break
                clone_end = cl.end()
            infos.append((idx, write, var, d, dargs, dend2, clone_end))
        if not ok:
            continue
        parents = [i[4][0] for i in infos]
        if len(set(parents)) != len(parents):
            continue
        if any(re.fullmatch(r"(&(mut )?)?(" + "|".join(parents) + r")", a) for k, a in enumerate(args) if k not in wins):
            continue
        # written windows: mput_ right after the call
        new_pos = call_end
        drop = []
        for idx, write, var, d, dargs, dend2, clone_end in infos:
            if write:
                mm = re.compile(r"\s*mput_\(").match(text, new_pos)
                if not mm:
                    ok = False
                    break
                mend = balanced(text, mm.end() - 1)
                margs = split_top(text[mm.end() : mend - 1])
                if margs[0] != dargs[0] or margs[4] != "&" + var or margs[5] != "&" + var + "o":
                    ok = False
                    break
                ms = re.match(r"\s*;", text[mend:])
                if not ms:
                    ok = False
                    break
                new_pos = mend + ms.end()
        if not ok:
            continue
        binds, newargs = [], list(args)
        for n, (idx, write, var, d, dargs, dend2, clone_end) in enumerate(infos):
            parent, off, ld, cols = dargs
            binds.append(f"let a{n}_ = ({off}).max(0) as usize; ")
            if write:
                newargs[idx] = (
                    f"&mut MatMut::new(&mut {parent}.get_data_mut()[a{n}_..], ({ld}) as usize, ({ld}) as usize, ({cols}) as usize)"
                )
            else:
                newargs[idx] = (
                    f"&MatRef::new(&{parent}.get_data()[a{n}_..], ({ld}) as usize, ({ld}) as usize, ({cols}) as usize)"
                )
        new = f"{{ {''.join(binds)}{m.group(0)}{', '.join(newargs)}){tail} }}"
        # splice: drop each definition (and clone), keep the text between them
        spans = sorted((d.start(), clone_end) for _i, _w, _v, d, _a, _e, clone_end in infos)
        cur = pos
        for a, b in spans:
            out.append(text[cur:a])
            cur = b
        out.append(text[cur : m.start()])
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
            open(f, "w").write(new)
        print(f"{f}: {n} calls rewritten")


if __name__ == "__main__":
    main()
