#!/usr/bin/env python3
"""Turns kernel calls on `CellView`s (bounds-defaulting views) into the `*_c` forms that check once and
then index plainly: rot_v -> rot_cells, [sdcz]lartv_k -> [sdcz]lartv_c, [sdcz]largv_k -> [sdcz]largv_c.

usage: cells_calls.py FILE
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args  # noqa: E402

DEF = r"let (?:mut )?%s = CellView::new\((\w+), ((?:[^;]|\n)*?)\);"


def lookup(text, upto, var):
    ms = list(re.finditer(DEF % re.escape(var), text[max(0, upto - 3000):upto]))
    if not ms:
        return None
    m = ms[-1]
    base = max(0, upto - 3000)
    return m.group(1), m.group(2).strip(), base + m.start(), base + m.end()


def main(path):
    text = open(path).read()
    done = 0
    pat = re.compile(r"crate::(?:blas::rot::rot_v|largv::[sdcz]lar(?:tv|gv)_k)\(")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        args, end = call_args(text, m.end() - 1)
        name = m.group(0)[:-1]
        views = []
        ok = True
        spec = []
        for a in args:
            vm = re.fullmatch(r"&(?:mut )?(w\d+_v)", a.strip())
            spec.append(vm.group(1) if vm else None)
        defs = {}
        for v in spec:
            if v:
                d = lookup(text, m.start(), v)
                if d is None:
                    ok = False
                defs[v] = d
        if not ok:
            pos = m.end()
            continue
        if name.endswith("rot_v"):
            # n, x, incx, y, incy, c, s
            if spec[1] is None or spec[3] is None or defs[spec[1]][0] != defs[spec[3]][0]:
                pos = m.end()
                continue
            ax, ox = defs[spec[1]][0], defs[spec[1]][1]
            oy = defs[spec[3]][1]
            new = f"crate::blas::rot::rot_cells({args[0]}, {ax}, ({ox}, {args[2]}), ({oy}, {args[4]}), {args[5]}, {args[6]})"
        elif "lartv" in name:
            # n, x, incx, y, incy, c, s, incc
            if None in (spec[1], spec[3], spec[5], spec[6]):
                pos = m.end()
                continue
            dx, dy, dc, ds = (defs[spec[i]] for i in (1, 3, 5, 6))
            new = (f"crate::largv::{name.split('::')[-1][:-2]}_c({args[0]}, ({dx[0]}, {dx[1]}, {args[2]}), "
                   f"({dy[0]}, {dy[1]}, {args[4]}), ({dc[0]}, {dc[1]}), ({ds[0]}, {ds[1]}), {args[7]})")
        else:
            # largv: n, x, incx, y, incy, c, incc
            if None in (spec[1], spec[3], spec[5]):
                pos = m.end()
                continue
            dx, dy, dc = (defs[spec[i]] for i in (1, 3, 5))
            new = (f"crate::largv::{name.split('::')[-1][:-2]}_c({args[0]}, ({dx[0]}, {dx[1]}, {args[2]}), "
                   f"({dy[0]}, {dy[1]}, {args[4]}), ({dc[0]}, {dc[1]}, {args[6]}))")
        # drop the view definitions (from the last to the first so offsets stay valid)
        text = text[:m.start()] + new + text[end:]
        shift = 0
        for v, d in sorted(((v, d) for v, d in defs.items()), key=lambda t: -t[1][2]):
            text = text[:d[2]] + text[d[3]:]
        done += 1
        pos = m.start() + 1
    open(path, "w").write(text)
    print(path, "calls converted:", done)


if __name__ == "__main__":
    main(sys.argv[1])
