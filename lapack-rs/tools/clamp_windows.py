#!/usr/bin/env python3
"""Bound the window copies the generator made as long as "the rest of the parent array".

`tighten_windows.py` could not tell how much of an assumed-size argument (`WORK(*)`,
`D(*)`) a callee uses, so those windows run to the end of the parent array. A call
that touches `4 * n` elements of a 100 000-element workspace then copies (and
compares) the whole tail every time. The routines using this pass only ever touch
O(order) elements of such arguments, so each window is clamped to `factor * n + 64` (32 by default: the two-by-two blocks
of the bidiagonal routines work on matrices of order 2n):

    vwin(work, off, work.len() as i32 - off)  ->  vwin(work, off, min(work.len() as i32 - off, cap_))

`cap_` is defined at the top of each function the pass touched, from its order `n`.

Usage: python3 tools/clamp_windows.py src/bdsvdmr3.rs [--order n] [--factor 32] [--arrays work,d,l] [--only-fn REGEX]
"""

from __future__ import annotations

import re
import sys

def pattern(arrays):
    names = "|".join(arrays) if arrays else r"\w+"
    return re.compile(rf"\b({names})\.len\(\) as i32\s*-\s*\(")


def balanced_paren(s, i):
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced")


def clamp(text, pat):
    out, pos, n = [], 0, 0
    for m in pat.finditer(text):
        if m.start() < pos:
            continue
        end = balanced_paren(text, m.end() - 1)
        out.append(text[pos : m.start()])
        out.append(f"i32::min({text[m.start() : end]}, cap_)")
        pos = end
        n += 1
    out.append(text[pos:])
    return "".join(out), n


def main():
    path = sys.argv[1]
    order = sys.argv[sys.argv.index("--order") + 1] if "--order" in sys.argv else "n"
    factor = sys.argv[sys.argv.index("--factor") + 1] if "--factor" in sys.argv else "32"
    arrays = sys.argv[sys.argv.index("--arrays") + 1].split(",") if "--arrays" in sys.argv else None
    pat = pattern(arrays)
    only = re.compile(sys.argv[sys.argv.index("--only-fn") + 1]) if "--only-fn" in sys.argv else None
    text = open(path).read()
    # split into top-level functions
    parts = re.split(r"(?m)^(?=(?:///[^\n]*\n|#\[[^\n]*\n)*pub fn )", text)
    new_parts, total = [], 0
    for p in parts:
        if "pub fn " not in p.split("\n", 12)[-1] and "pub fn " not in p[:400]:
            new_parts.append(p)
            continue
        name = re.search(r"pub fn (\w+)", p)
        if only and not (name and only.search(name.group(1))):
            new_parts.append(p)
            continue
        body, k = clamp(p, pat)
        if k:
            # insert cap_ after the opening brace of the signature
            sig = re.search(r"\)\s*->\s*[^{]*\{\n", body) or re.search(r"\)\s*\{\n", body)
            body = body[: sig.end()] + f"    let cap_: i32 = {factor} * ({order}).max(0) + 64;\n" + body[sig.end() :]
            total += k
        new_parts.append(body)
    open(path, "w").write("".join(new_parts))
    print(f"{path}: {total} windows clamped")


if __name__ == "__main__":
    main()
