#!/usr/bin/env python3
"""Hands BLAS-1 style kernels (which take views) in-place views instead of window copies.

    let w2_ = vwin(work, OFF, LEN); let mut w4_ = swin(vt, OFF2, n, INC); let w4_o = w4_.clone();
    dcopy(n, &w2_, 1, &mut w4_, i32::signum(INC));  sput_(vt, OFF2, n, INC, &w4_, &w4_o);
  becomes
    let ow2_ = OFF; let ow4_ = OFF2;
    dcopy(n, &rview(work.get_data(), ow2_), 1, &mut wview(vt.get_data_mut(), ow4_), INC);

A strided `swin` window keeps its stride in the call. Calls are skipped when a parent array would be
borrowed twice with a write, when a window is used elsewhere, or when the parent also is a plain argument.

usage: views_generic.py FILE [--only-fn REGEX]
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args  # noqa: E402
from inplace_lar1v import enclosing_block, statements  # noqa: E402

# callee -> [(argument index of the vector/matrix, index of its increment or None)]
KERNELS = [
    (r"[sdcz]copy", [(1, 2), (3, 4)]),
    (r"[sdcz]swap", [(1, 2), (3, 4)]),
    (r"[sdcz]axpy", [(2, 3), (4, 5)]),
    (r"[sdcz]dot[cu]?", [(1, 2), (3, 4)]),
    (r"(?:[sdcz]|cs|zd)scal", [(2, 3)]),
    (r"(?:[sd]|sc|dz)nrm2", [(1, 2)]),
    (r"(?:[sd]|sc|dz)asum", [(1, 2)]),
    (r"i[sdcz]amax", [(1, 2)]),
    (r"[sdcz]lassq", [(1, 2)]),
    (r"[sdcz]lange", [(3, None), (5, None)]),
    (r"[sdcz]larfgp", [(2, 3)]),
    (r"[sdcz]lasr", [(5, None), (6, None), (7, None)]),
    (r"[sdcz]lascl2", [(2, None), (3, None)]),
    (r"[sdcz]gemm", [(6, None), (8, None), (11, None)]),
    (r"[sdcz]lacpy", [(3, None), (5, None)]),
    (r"[sdcz]laset", [(5, None)]),
    (r"[sdcz]lascl", [(7, None)]),
    (r"[sdcz]tr[ms]m", [(7, None), (9, None)]),
    (r"[sdcz](?:syrk|herk)", [(5, None), (8, None)]),
    (r"[sdcz]tr[ms]v", [(4, None), (6, 7)]),
    (r"[cz]lacgv", [(1, 2)]),
    (r"[sd]laln2", [(5, None), (9, None), (13, None)]),
    (r"[sdcz]gemv", [(4, None), (6, 7), (9, 10)]),
    (r"[sdcz]ger[cu]?", [(3, 4), (5, 6), (7, None)]),
    (r"[sd]lasda", [(i, None) for i in (4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22)]),
    (r"[sdcz]lals0", [(5, None), (7, None), (9, None), (11, None), (13, None), (15, None), (16, None), (17, None), (18, None), (22, None)]),
    (r"[sdcz]lalsa", [(4, None), (6, None), (8, None), (10, None), (11, None), (12, None), (13, None), (14, None), (15, None), (16, None), (17, None), (19, None), (20, None), (21, None), (22, None), (23, None), (24, None)]),
]


SKIPS = {}


def skip(code):
    SKIPS[code] = SKIPS.get(code, 0) + 1
    return None


def rebuild(text, call_at, name, spec):
    try:
        bs, be = enclosing_block(text, call_at)
    except IndexError:
        return skip(1)
    stmts = statements(text[bs + 1:be])
    ci = next((i for i, s in enumerate(stmts) if re.search(r"\b%s\(" % name, s)), None)
    if ci is None:
        return skip(2)
    m = re.search(r"\b%s\(" % name, stmts[ci])
    args, _ = call_args(stmts[ci], m.end() - 1)
    wins = {}
    for idx, inc in spec:
        if idx >= len(args):
            return skip(3)
        am = re.fullmatch(r"&(mut )?(w\d+_)", args[idx].strip())
        if not am:
            if re.fullmatch(r"&(mut )?w\d+_", args[idx].strip()) is None and "w" in args[idx] and re.search(r"\bw\d+_\b", args[idx]):
                return skip(4)
            continue
        wins[am.group(2)] = (bool(am.group(1)), idx, inc)
    if not wins:
        return skip(5)
    defs, own = {}, {w: set() for w in wins}
    for i, s in enumerate(stmts[:ci]):
        for w in wins:
            dm = re.match(r"\s*let (?:mut )?%s =\s*(vwin|swin|mwin)\(" % w, s)
            if dm:
                dargs, _ = call_args(s, dm.end() - 1)
                defs[w] = (dm.group(1), dargs)
                own[w].add(i)
            if re.match(r"\s*let %sn = |\s*let %so = " % (w, w), s):
                own[w].add(i)
    if set(defs) != set(wins):
        return skip(6)
    # every other mention of a window must be its write-back
    for i, s in enumerate(stmts):
        if i == ci:
            continue
        for w in wins:
            if i in own[w]:
                continue
            if re.search(r"\b%s\b" % w, s):
                if re.match(r"\s*[svm]put_\(", s) and i > ci and re.search(r"&%s\b" % w, s):
                    own[w].add(i)
                else:
                    return skip(7)
    # borrow rules. Per parent: windows of vectors that lie side by side are cut out of it in pieces;
    # otherwise a single written window works in place and the other windows stay copies.
    parents = {}
    for w in wins:
        parents.setdefault(defs[w][1][0].strip(), []).append(w)
    split, retain = {}, set()
    for arr, ws in parents.items():
        for a in args:
            if re.fullmatch(r"(&mut )?\*?%s" % re.escape(arr), a.strip()) or (
                not re.fullmatch(r"&(mut )?w\d+_", a.strip()) and re.search(r"\b%s\.get_data" % re.escape(arr), a)
            ):
                return skip(8)
        muts = [w for w in ws if wins[w][0]]
        if len(ws) > 1 and muts:
            if all(defs[w][0] == "vwin" for w in ws) or (
                arr in ("work", "iwork", "rwork") and all(defs[w][0] in ("vwin", "mwin") for w in ws)
            ):
                # contiguous runs of one workspace: cut out exactly (the parent is one-dimensional)
                split[arr] = ws
            elif len(muts) == 1:
                retain.update(w for w in ws if w != muts[0])
            else:
                retain.update(ws)
    conv = [w for w in wins if w not in retain]
    if not conv:
        return skip(9)
    drop = set()
    for w in conv:
        drop |= own[w]
    # the length variables of the windows cut out by range stay (the cut reads them)
    for ws in split.values():
        for w in ws:
            drop -= {i for i in own[w] if re.match(r"\s*let %sn = " % w, stmts[i])}
    pre, new_args = [], list(args)
    for w in conv:
        mut, idx, inc = wins[w]
        kind, dargs = defs[w]
        pre.append(f"let o{w} = {dargs[1]};")
        if kind == "mwin":
            pre.append(f"let l{w} = {dargs[2]}; let c{w} = {dargs[3]};")
    for arr, ws in split.items():
        names = ", ".join(f"p{w}" for w in ws)
        rng = []
        for w in ws:
            kind, dargs = defs[w]
            if w not in [c for c in conv]:
                continue
            ln = dargs[2] if kind == "vwin" else f"l{w} * c{w}"
            pre.append(f"let n{w} = {ln};")
            rng.append(f"(o{w}, n{w})")
        pre.append(f"let [{names}] = split_ranges({arr}.get_data_mut(), [{', '.join(rng)}]);")
    for w in conv:
        mut, idx, inc = wins[w]
        kind, dargs = defs[w]
        arr = dargs[0].strip()
        if arr in split:
            src, off = (f"p{w}" if mut else f"&*p{w}"), "0"
        else:
            src = f"{arr}.get_data_mut()" if mut else f"{arr}.get_data()"
            off = f"o{w}"
        fn_ = "wview" if mut else "rview"
        mfn = "mwview" if mut else "mview"
        if kind in ("vwin", "swin"):
            expr = f"{fn_}({src}, {off})"
            if kind == "swin" and inc is not None:
                new_args[inc] = dargs[3].strip()
        else:
            expr = f"{mfn}({src}, {off}, l{w}, c{w})"
        new_args[idx] = f"&mut {expr}" if mut else f"&{expr}"
    call = stmts[ci][:m.end()] + ", ".join(new_args) + stmts[ci][m.end() + len(", ".join(args)) + 0:]
    # rebuild the call text safely: replace the argument list
    _, cend = call_args(stmts[ci], m.end() - 1)
    call = stmts[ci][:m.end()] + ", ".join(new_args) + stmts[ci][cend - 1:]
    out = []
    for i, s in enumerate(stmts):
        if i in drop:
            continue
        if i == ci:
            out.append("\n".join(pre) + "\n" + call)
        else:
            out.append(s)
    return bs, be, "{" + "".join(out) + "}"


def main(path, only_fn):
    text = open(path).read()
    parts = re.split(r"(?m)^(?=pub fn )", text)
    total = 0
    for k, part in enumerate(parts):
        fm = re.match(r"pub fn (\w+)", part)
        if not fm or (only_fn and not re.fullmatch(only_fn, fm.group(1))):
            continue
        for pat, spec in KERNELS:
            cre = re.compile(r"\b(%s)\(" % pat)
            pos = 0
            while True:
                m = cre.search(part, pos)
                if not m:
                    break
                pos = m.end()
                if part[max(0, m.start() - 3):m.start()] == "fn ":
                    continue
                r = rebuild(part, m.start(), m.group(1), spec)
                if r is None:
                    continue
                bs, be, new = r
                part = part[:bs] + new + part[be + 1:]
                pos = bs + len(new)
                total += 1
        parts[k] = part
    open(path, "w").write("".join(parts))
    print(path, "calls on views:", total)
    if "--why" in sys.argv:
        print("skips", sorted(SKIPS.items()))


if __name__ == "__main__":
    get = lambda f, d=None: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    main(sys.argv[1], get("--only-fn"))
