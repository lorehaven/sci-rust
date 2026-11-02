#!/usr/bin/env python3
"""Hands a callee the parent array itself where the generator copied a read-only window at offset 0.

    let w2_ = vwin(iwork, 0, MIN(iwork.len() - 0, max(m, n)));  ... f(.., &w2_, ..)
  becomes
    f(.., &*iwork, ..)

Only for read-only windows (no `mut`, no write-back) used once, as `&wN_` argument; the callee must not
depend on the length of the array it is handed (it indexes). `--callees REGEX` names the callees.

usage: direct_win.py FILE --callees '[sdcz]latm[23]'
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args  # noqa: E402
from inplace_lar1v import enclosing_block  # noqa: E402


def stmt_end(text, i):
    depth = 0
    while True:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ";" and depth == 0:
            return i + 1
        i += 1


def main(path, callees):
    text = open(path).read()
    pat = re.compile(r"let (w\d+_) =\s*vwin\(")
    callee = re.compile(callees)
    done, pos = 0, 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        pos = m.end()
        w = m.group(1)
        args, aend = call_args(text, m.end() - 1)
        if args[1].strip("() ") != "0":
            continue
        end = stmt_end(text, aend)
        bs, be = enclosing_block(text, m.start())
        rest = text[end:be]
        uses = [u for u in re.finditer(r"\b%s\b" % w, rest)]
        if len(uses) != 1 or not rest[:uses[0].start()].rstrip().endswith("&") and rest[uses[0].start() - 1] != "&":
            continue
        # the use must be a call argument of an accepted callee
        u = uses[0].start()
        head = rest[:u]
        cm = None
        for cm_ in re.finditer(r"\b([sdcz]\w+)\(", head):
            cm = cm_
        if not cm or not callee.fullmatch(cm.group(1)):
            continue
        new_rest = rest[:u - 1] + f"&*{args[0]}" + rest[u + len(w):]
        text = text[:m.start()] + new_rest + text[be:]
        # (the definition is dropped: text[m.start():end] removed)
        done += 1
        pos = m.start()
    open(path, "w").write(text)
    print("direct", done)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[sys.argv.index("--callees") + 1])
