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

CALL = re.compile(r"\b([sdcz])(laset|lacpy|lascl|gemm|lasr)\(")
# name -> (argument count, {index: writes})
SHAPE = {
    "laset": (7, {5: True}),
    "lacpy": (7, {3: False, 5: True}),
    "lascl": (9, {7: True}),
    "gemm": (13, {6: False, 8: False, 11: True}),
    "lasr": (9, {7: True}),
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
        groups = {}
        for k, par in enumerate(parents):
            groups.setdefault(par, []).append(k)
        if any(len(g) > 2 for g in groups.values()):
            continue
        if any(re.fullmatch(r"(&(mut )?)?(" + "|".join(parents) + r")", a) for k, a in enumerate(args) if k not in wins):
            continue
        # written windows: the mput_ follows the call (possibly after a few unrelated statements)
        new_pos = call_end
        puts = []
        for idx, write, var, d, dargs, dend2, clone_end in infos:
            if not write:
                continue
            pm = re.compile(
                r"\s*mput_\(\s*" + re.escape(dargs[0]) + r",[^;]*?&" + var + r",\s*&" + var + r"o,?\s*\);"
            ).search(text, call_end, call_end + 700)
            if not pm or re.search(r"\b" + var + r"\b", text[call_end : pm.start()]):
                ok = False
                break
            puts.append((pm.start(), pm.end()))
        if not ok:
            continue
        binds, newargs = [], list(args)
        views = {}

        def view(k, data):
            idx, write, var, d, dargs, dend2, clone_end = infos[k]
            parent, off, ld, cols = dargs
            dims = f"l{k}_, l{k}_, c{k}_"
            return f"&mut MatMut::new({data}, {dims})" if write else f"&MatRef::new({data}, {dims})"

        for k, info in enumerate(infos):
            dargs = info[4]
            binds.append(
                f"let (o{k}_, l{k}_, c{k}_) = ((({dargs[1]}).max(0) as usize).min({dargs[0]}.get_data().len()), ({dargs[2]}) as usize, ({dargs[3]}) as usize); "
            )
        for par, g in groups.items():
            if len(g) == 1:
                k = g[0]
                idx, write, var, d, dargs, dend2, clone_end = infos[k]
                parent, off = dargs[0], dargs[1]
                data = f"&mut {parent}.get_data_mut()[o{k}_..]" if write else f"&{parent}.get_data()[o{k}_..]"
                newargs[idx] = view(k, data)
            else:
                k1, k2 = g
                parent = par
                binds.append(
                    f"let (s{k1}_, s{k2}_) = crate::helpers::win::split2_mut({parent}.get_data_mut(), "
                    f"o{k1}_, o{k2}_); "
                )
                for k in (k1, k2):
                    write = infos[k][1]
                    newargs[infos[k][0]] = view(k, f"s{k}_" if write else f"&*s{k}_")
        new = f"{{ {''.join(binds)}{m.group(0)}{', '.join(newargs)}){tail} }}"
        # splice: drop each definition (and clone), keep the text between them
        spans = sorted([(d.start(), clone_end) for _i, _w, _v, d, _a, _e, clone_end in infos])
        cur = pos
        for a, b in spans:
            out.append(text[cur:a])
            cur = b
        out.append(text[cur : m.start()])
        out.append(new)
        cur = call_end
        for a, b in sorted(puts):
            out.append(text[cur:a])
            cur = b
        pos = cur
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
