#!/usr/bin/env python3
"""Window copies in `gesvdmr3.rs` that the callee does not need.

* a workspace window of `?gebrd`, `?ormbr`/`?unmbr`, `?geqrf`, `?gelqf`, `?ormqr`/`?unmqr`, `?ormlq`/`?unmlq`
  is pure scratch: the call gets a fresh buffer instead of a copy of the parent's workspace (no copy in, no
  write-back). It is bounded by what the blocked algorithms can use (they stop growing their block at
  `64 * (m + n) + 4160` entries), so its length still picks the same block size.
* `tau` read windows stop at `m + n + 8` entries, not at the end of the workspace.
* the `Z` window handed to `?bdsvdmr3` has `n + 1` columns, its workspace window is bounded like that
  of the driver itself.

usage: scratch_win.py src/gesvdmr3.rs
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args  # noqa: E402

SCRATCH = re.compile(r"\b[sdcz](gebrd|ormbr|unmbr|geqrf|gelqf|ormqr|unmqr|ormlq|unmlq)\(")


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


def feeding_call(text, pos, w):
    """name of the first call after `pos` that takes `&mut w`"""
    for m in re.finditer(r"\b([sdcz]\w+)\(", text[pos:pos + 6000]):
        args, _ = call_args(text, pos + m.end() - 1)
        if any(re.fullmatch(r"&(mut )?%s" % w, a) for a in args):
            return m.group(1), pos + m.start()
    return None, None


def main(path):
    full = open(path).read()
    # the workspace queries keep their windows: only the drivers are rewritten
    parts = re.split(r"(?m)^(?=pub fn )", full)
    done = []
    totals = [0, 0, 0]
    for part in parts:
        if re.match(r"pub fn [sdcz]gesvdmr3\(", part):
            part, t = rewrite(part)
            totals = [a + b for a, b in zip(totals, t)]
        done.append(part)
    open(path, "w").write("".join(done))
    print("scratch %d, tau %d, z %d" % tuple(totals))


def rewrite(text):
    n_scratch = n_tau = n_z = 0
    # 1. scratch windows
    pat = re.compile(r"let (w\d+_)n = \(\(lwork - itemp\) \+ 1\)\.max\(1\);")
    pos = 0
    while True:
        m = pat.search(text, pos)
        if not m:
            break
        w = m.group(1)
        # the window definition must follow directly
        dm = re.compile(r"\s*let mut %s =\s*vwin\(work, \(itemp - 1\), %sn\);\s*let %so = %s\.clone\(\);" % (w, w, w, w)).match(text, m.end())
        callee, cpos = feeding_call(text, m.end(), w) if dm else (None, None)
        if not dm or not callee or not SCRATCH.match(callee + "("):
            pos = m.end()
            continue
        put = re.compile(r"vput_\(work, \(itemp - 1\), %sn, &%s, &%so\);" % (w, w, w)).search(text, cpos)
        if not put:
            pos = m.end()
            continue
        new_def = (f"let {w}n = (((lwork - itemp) + 1).max(1)).min(wcap_);\n"
                   f"let mut {w} = FortranArray::new(&vec![Default::default(); {w}n as usize], &[{w}n as usize]);")
        text = text[:put.start()] + text[put.end():]
        text = text[:m.start()] + new_def + text[dm.end():]
        n_scratch += 1
        pos = m.start() + len(new_def)
    # 2. tau windows
    tau = re.compile(r"(let w\d+_ =\s*vwin\(\s*work,\s*\((it\w+) - 1\),\s*)work\.len\(\) as i32 - \(\2 - 1\)(,?\s*\);)")
    text, n_tau = tau.subn(lambda m: f"{m.group(1)}(work.len() as i32 - ({m.group(2)} - 1)).min(tcap_){m.group(3)}", text)
    # 3. Z window of bdsvdmr3
    z = re.compile(r"(\(n \* 2\)\.max\(1\),\s*\(\(\(work\.len\(\) as i32 - \(itgkz - 1\)\)\.max\(1\)\s*\+ \(n \* 2\)\.max\(1\) - 1\)\s*/ \(n \* 2\)\.max\(1\)\)\s*\.max\(1\))(,?\s*\);)")
    text, n_z = z.subn(lambda m: m.group(1) + ".min(n + 1)" + m.group(2), text)
    text = re.sub(r"let (w\d+_)n = \(\(lwork - itemp\) \+ 1\)\.max\(1\);(\s*let mut \1 = vwin\(work, \(itemp - 1\), \1n\);)",
                  lambda m: f"let {m.group(1)}n = (((lwork - itemp) + 1).max(1)).min(bcap_);{m.group(2)}", text)
    # constants at the top of each driver
    def head(m):
        return "\n    let wcap_: i32 = 64 * (m + n) + 4160;\n    let tcap_: i32 = m + n + 8;\n    let bcap_: i32 = 5 * m.max(n) * m.max(n) + 48 * m.max(n) + 128;\n"
    r = text.index(") -> Result<")
    b = text.index("{\n", r) + 1
    text = text[:b] + head(re.match(r"", "")).replace("\n    let", "\n    let", 1) + text[b:]
    return text, (n_scratch, n_tau, n_z)


main(sys.argv[1])
