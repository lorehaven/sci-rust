#!/usr/bin/env python3
"""Turns the window copies around `?lar1v_tgk` calls in `bdsvdmr3.rs` into in-place views.

Each call sits in a block of straight-line statements: the `vwin` windows, the call, the `vput_`
write-backs. The block is rebuilt with `rview`/`wview` views of the callers' arrays instead.

usage: inplace_lar1v.py src/bdsvdmr3.rs
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args, split_top  # noqa: E402


def enclosing_block(text, i):
    depth, j = 0, i
    while True:
        j -= 1
        if text[j] == "}":
            depth += 1
        elif text[j] == "{":
            if depth == 0:
                break
            depth -= 1
    start, depth, k = j, 0, j
    while True:
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return start, k
        k += 1


def statements(body):
    out, depth, cur = [], 0, ""
    for ch in body:
        cur += ch
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ";" and depth == 0:
            out.append(cur)
            cur = ""
    if cur.strip():
        out.append(cur)
    return out


def rebuild(text, call_at):
    bs, be = enclosing_block(text, call_at)
    stmts = statements(text[bs + 1:be])
    ci = next(i for i, s in enumerate(stmts) if re.search(r"\b[sd]lar1v_tgk\(", s))
    m = re.search(r"\b([sd])lar1v_tgk\(", stmts[ci])
    args, _ = call_args(stmts[ci], m.end() - 1)
    names = [re.fullmatch(r"&(mut )?(w\d+_)", a) for a in args]
    wins = {mm.group(2): bool(mm.group(1)) for mm in names if mm}
    defs, drop = {}, set()
    for i, s in enumerate(stmts[:ci]):
        dm = re.match(r"\s*let (mut )?(w\d+_) =\s*vwin\(", s)
        if dm and dm.group(2) in wins:
            dargs, _ = call_args(s, dm.end() - 1)
            defs[dm.group(2)] = (wins[dm.group(2)], dargs[0], dargs[1])
            drop.add(i)
        dm = re.match(r"\s*let (w\d+)_([no]) = ", s)
        if dm and dm.group(1) + "_" in wins:
            drop.add(i)
    if set(defs) != set(wins):
        print("  missing defs:", sorted(set(wins) - set(defs)))
        return None
    for i, s in enumerate(stmts[ci + 1:], ci + 1):
        pm = re.match(r"\s*vput_\(", s)
        if pm:
            pargs, _ = call_args(s, pm.end() - 1)
            if len(pargs) == 5 and pargs[3].lstrip("&").strip() in wins and wins[pargs[3].lstrip("&").strip()]:
                drop.add(i)
    # `wK_n` of a window is also read by the length expression of its own definition only
    setup = [f"let o{w} = {off};" for w, (_, _, off) in defs.items()]
    work_mut = [w for w, (mut, arr, _) in defs.items() if mut and arr == "work"]
    if work_mut:
        setup.append(f"let (wh_, wt_) = work.get_data_mut().split_at_mut(o{work_mut[0]} as usize);")
    for w, (mut, arr, off) in defs.items():
        if mut:
            src = "wt_" if (arr == "work" and work_mut) else f"{arr}.get_data_mut()"
            setup.append(f"let mut {w} = wview({src}, {'0' if src == 'wt_' else 'o' + w});")
        else:
            src = "&*wh_" if (arr == "work" and work_mut) else f"{arr}.get_data()"
            setup.append(f"let {w} = rview({src}, o{w});")
    kept = []
    for i, s in enumerate(stmts):
        if i in drop:
            continue
        if i == ci:
            s = s.replace(m.group(0), f"{m.group(1)}lar1v_tgk_v(", 1)
            kept.append("\n".join(setup) + "\n")
        kept.append(s)
    return bs, be, "{" + "".join(kept) + "}"


def main(path):
    text = open(path).read()
    done = 0
    for fn in ("slarrv_tgk", "dlarrv_tgk"):
        a = text.index(f"pub fn {fn}(")
        b = text.index("\npub fn ", a + 10)
        pos = a
        pat = re.compile(r"\b[sd]lar1v_tgk\(")
        while True:
            m = pat.search(text, pos, b)
            if not m:
                break
            pos = m.end()
            r = rebuild(text, m.start())
            if r is None:
                print("kept a call at", text.count("\n", 0, m.start()) + 1)
                continue
            bs, be, new = r
            text = text[:bs] + new + text[be + 1:]
            b += len(new) - (be + 1 - bs)
            pos = bs + len(new)
            done += 1
    text = text.replace("use crate::helpers::win::{", "use crate::helpers::win::{rview, wview, ", 1)
    open(path, "w").write(text)
    print("rewritten", done)


if __name__ == "__main__":
    main(sys.argv[1])
