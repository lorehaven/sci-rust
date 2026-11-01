#!/usr/bin/env python3
"""Apply `?larf1f` to the parent matrix in place instead of through a window copy.

`tighten_windows.py` leaves a reflector application as

    let mut w4_ = mwin(x11, OFF, LD, COLS);   let w4_o = w4_.clone();
    ... slarf1f(side, m, n, &w2_, incv, tau, &mut w4_, ldc, &mut w6_)?;
    mput_(x11, OFF, LD, COLS, &w4_, &w4_o);

which copies the block of `x11` twice and compares it element by element. This
pass calls the slice-level core on the parent's storage instead:

    larf1f_s(side, m, n, w2_.get_data(), 0, incv, tau, x11.get_data_mut(), OFF as usize,
             ldc, w6_.get_data_mut(), TRANS)?;

(`w2_`, the reflector, and `w6_`, the workspace, stay small vector windows.)

Usage: python3 tools/inplace_larf.py src/csd.rs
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

CALL = re.compile(r"\b([sdcz])larf1f\(")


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
        op = m.end() - 1
        cend = balanced(text, op)
        args = split_top(text[op + 1 : cend - 1])
        if len(args) != 9:
            continue
        cm = re.fullmatch(r"&mut (w\d+_)", args[6])
        vm = re.fullmatch(r"&(w\d+_)", args[3])
        wm = re.fullmatch(r"&mut (w\d+_)", args[8])
        if not (cm and vm and wm):
            continue
        cw = cm.group(1)
        d = find_def(text, cw, m.start())
        if d is None:
            continue
        dend = balanced(text, d.end() - 1)
        dargs = split_top(text[d.end() : dend - 1])
        if len(dargs) != 4 or not re.fullmatch(r"\w+", dargs[0]):
            continue
        parent, off, ld, cols = dargs
        # the clone line that follows the definition
        cl = re.compile(r"\s*let " + cw + r"o = " + cw + r"\.clone\(\);")
        clm = cl.match(text, dend)
        semi = re.match(r"\s*;", text[dend:])
        if not semi:
            continue
        dend2 = dend + semi.end()
        clm = cl.match(text, dend2)
        if not clm:
            continue
        # the matching mput_ after the call
        pm = re.compile(r"\s*;?\s*mput_\(")
        tail_start = cend
        qm = re.match(r"\s*\??\s*;", text[cend:])
        if not qm:
            continue
        call_end = cend + qm.end()
        mm = re.compile(r"\s*mput_\(").match(text, call_end)
        if not mm:
            continue
        mend = balanced(text, mm.end() - 1)
        margs = split_top(text[mm.end() : mend - 1])
        if margs[0] != parent or margs[4] != "&" + cw or margs[5] != "&" + cw + "o":
            continue
        ms = re.match(r"\s*;", text[mend:])
        if not ms:
            continue
        mend2 = mend + ms.end()
        prefix = m.group(1)
        trans = "Trans::Transpose" if prefix in "sd" else "Trans::ConjugateTranspose"
        new_call = (
            f"{{ let co_ = ({off}).max(0) as usize; "
            f"larf1f_s({args[0]}, {args[1]}, {args[2]}, {vm.group(1)}.get_data(), 0, {args[4]}, "
            f"{args[5]}, {parent}.get_data_mut(), co_, {args[7]}, "
            f"{wm.group(1)}.get_data_mut(), {trans}){text[cend:call_end].strip()} }}"
        )
        # splice: drop the definition + clone before the call, replace call, drop mput_
        out.append(text[pos : d.start()])
        out.append(text[clm.end() : m.start()])
        out.append(new_call)
        pos = mend2
        changed += 1
    out.append(text[pos:])
    return "".join(out), changed


def main():
    for f in sys.argv[1:]:
        t = open(f).read()
        new, n = process(t)
        if n:
            if "use crate::larf1f::larf1f_s" not in new:
                new = new.replace("use crate::options::", "use crate::larf1f::larf1f_s;\nuse crate::options::", 1)
            open(f, "w").write(new)
        print(f"{f}: {n} calls rewritten")


if __name__ == "__main__":
    main()
