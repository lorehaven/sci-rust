#!/usr/bin/env python3
"""Workspace windows that are pure scratch for the callee get a fresh buffer instead of a copy.

    let w4_n = LEN; let mut w4_ = vwin(work, OFF, w4_n); let w4_o = w4_.clone();
    callee(.., &mut w4_); vput_(work, OFF, w4_n, &w4_, &w4_o);
  becomes
    let w4_n = (LEN).min(CAP); let mut w4_ = FortranArray::new(&vec![Default::default(); w4_n], &[w4_n]);
    callee(.., &mut w4_);

for callees named by `--callees` (they write the workspace before they read it and do not hand results
back through it). CAP is a Rust expression for the most the callee can use; keep it at or above the point
where the callee stops changing its mind because of the workspace length.

usage: scratch_generic.py FILE --callees '[sdcz]gemqrt' --cap 'nb * m.max(n).max(nrhs) + 64' [--array work] [--only-fn REGEX]
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args  # noqa: E402
from inplace_lar1v import enclosing_block, statements  # noqa: E402


def rebuild(text, call_at, callee_re, cap, array):
    try:
        bs, be = enclosing_block(text, call_at)
    except IndexError:
        return None
    stmts = statements(text[bs + 1:be])
    ci = next((i for i, s in enumerate(stmts) if re.search(r"\b%s\(" % callee_re, s)), None)
    if ci is None:
        return None
    m = re.search(r"\b%s\(" % callee_re, stmts[ci])
    args, _ = call_args(stmts[ci], m.end() - 1)
    muts = [re.fullmatch(r"&mut (w\d+_)", a) for a in args]
    wins = [x.group(1) for x in muts if x]
    drop, changed = set(), {}
    for w in wins:
        dn = dm = do = None
        for i, s in enumerate(stmts[:ci]):
            if re.match(r"\s*let %sn = " % w, s):
                dn = i
            if re.match(r"\s*let mut %s =\s*vwin\(%s," % (w, array), s):
                dm = i
            if re.match(r"\s*let %so = %s\.clone\(\);" % (w, w), s):
                do = i
        if dn is None or dm is None or do is None:
            continue
        puts = [i for i, s in enumerate(stmts[ci + 1:], ci + 1) if re.match(r"\s*vput_\(%s,.*&%s, &%so\);" % (array, w, w), s, re.S)]
        if len(puts) != 1:
            continue
        ln = re.match(r"\s*let %sn = (.*);\s*$" % w, stmts[dn], re.S).group(1)
        changed[dn] = f"let {w}n = (({ln})).min({cap});"
        changed[dm] = (f"let mut {w} = FortranArray::new(&vec![Default::default(); {w}n as usize], "
                       f"&[{w}n as usize]);")
        drop.update({do, puts[0]})
    if not changed:
        return None
    out = []
    for i, s in enumerate(stmts):
        if i in drop:
            continue
        out.append(changed.get(i, s))
    return bs, be, "{" + "".join(out) + "}"


def main(path, callees, cap, array, only_fn):
    text = open(path).read()
    parts = re.split(r"(?m)^(?=pub fn )", text)
    total = 0
    for k, part in enumerate(parts):
        fm = re.match(r"pub fn (\w+)", part)
        if not fm or (only_fn and not re.fullmatch(only_fn, fm.group(1))):
            continue
        pos = 0
        pat = re.compile(r"\b%s\(" % callees)
        while True:
            m = pat.search(part, pos)
            if not m:
                break
            pos = m.end()
            r = rebuild(part, m.start(), callees, cap, array)
            if r is None:
                continue
            bs, be, new = r
            part = part[:bs] + new + part[be + 1:]
            pos = bs + len(new)
            total += 1
        parts[k] = part
    open(path, "w").write("".join(parts))
    print("scratch windows rewritten at", total, "calls")


if __name__ == "__main__":
    a = sys.argv
    get = lambda f, d=None: a[a.index(f) + 1] if f in a else d
    main(a[1], get("--callees"), get("--cap"), get("--array", "work"), get("--only-fn"))
