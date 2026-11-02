#!/usr/bin/env python3
"""Rewrites translated `swin`/`vwin` + `?rot` + `sput_`/`vput_` triples that rotate two vectors of one
array into a single in-place `rot_cells` call (no window copies).

usage: inplace_rot.py FILE
"""
import re
import sys


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [x.strip() for x in out]


def call_args(text, open_idx):
    """text[open_idx] == '('; returns (args, index after the closing paren)."""
    depth, i = 0, open_idx
    while True:
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return split_top(text[open_idx + 1:i]), i + 1
        i += 1


def main(path):
    text = open(path).read()
    pat = re.compile(r"\b[sdcz]rot\(")
    pos, done, kept = 0, 0, 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        pos = m.end()
        rargs, rend = call_args(text, m.end() - 1)
        if len(rargs) != 7 or rargs[1] != "&mut w2_" or rargs[3] != "&mut w4_":
            continue
        start = text.rfind("let w2_n", 0, m.start())
        if start < 0:
            continue
        head = text[start:m.start()]
        w = {}
        for nm in ("w2_", "w4_"):
            mm = re.search(r"let mut %s = (swin|vwin)\(" % nm, head)
            if not mm:
                break
            args, _ = call_args(head, mm.end() - 1)
            w[nm] = (mm.group(1), args)
        if len(w) != 2:
            continue
        (k2, a2), (k4, a4) = w["w2_"], w["w4_"]
        if k2 != k4 or a2[0] != a4[0]:
            kept += 1
            continue
        if k2 == "vwin":
            if rargs[2].strip("() ") != "1" or rargs[4].strip("() ") != "1":
                kept += 1
                continue
            s2 = s4 = "1"
        else:
            s2 = f"i32::abs({a2[3]})"
            s4 = f"i32::abs({a4[3]})"
        # the two write-backs follow the rotation
        p = rend
        for _ in range(2):
            pm = re.compile(r"[sv]put_\(").search(text, p)
            _, p = call_args(text, pm.end() - 1)
        end = p
        while text[end] in " \t":
            end += 1
        assert text[end] == ";", text[end - 20:end + 20]
        end += 1
        arr = a2[0]
        new = (f"let (xo_, yo_) = ({a2[1]}, {a4[1]}); "
               f"rot_cells({rargs[0]}, std::cell::Cell::from_mut({arr}.get_data_mut()).as_slice_of_cells(), "
               f"(xo_, {s2}), (yo_, {s4}), {rargs[5]}, {rargs[6]});")
        text = text[:start] + new + text[end:]
        pos = start + len(new)
        done += 1
    text = text.replace("use crate::blas::rot::{crot, drot, srot, zrot};",
                        "use crate::blas::rot::{crot, drot, rot_cells, srot, zrot};", 1)
    open(path, "w").write(text)
    print(f"{path}: {done} rewritten, {kept} kept")


if __name__ == "__main__":
    main(sys.argv[1])
