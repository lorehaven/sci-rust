#!/usr/bin/env python3
"""Lets BLAS kernels take views: `&FortranArray<T>` parameters become `&impl AsMat<T>`, `&mut FortranArray<T>`
become `&mut impl AsMatMut<T>`, and a kernel with a body of its own starts with `let x = &x.as_mat();`.

usage: genericize_blas.py FILE...
"""
import re
import sys

ONLY = None

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from inplace_rot import call_args  # noqa: E402


def fn_body(text, i):
    """(start, end) of the {..} body after position i"""
    b = text.index("{", i)
    depth, j = 0, b
    while True:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return b, j + 1
        j += 1


def process(text):
    out, pos, n = [], 0, 0
    for m in re.finditer(r"(?:pub(?:\(crate\))? )?fn ([$]?\w+)(<[^()]*?>)?\s*\(", text):
        if m.start() < pos or (ONLY and not re.fullmatch(ONLY, m.group(1))):
            continue
        args, aend = call_args(text, m.end() - 1)
        new_args, inject, changed = [], [], False
        for a in args:
            am = re.fullmatch(r"(?:mut )?(\w+):\s*&(mut )?(?:FortranArray|Fa)<(.+)>", a.strip(), re.S)
            if am:
                nm, mut, ty = am.groups()
                if mut:
                    new_args.append(f"{nm}: &mut impl AsMatMut<{ty}>")
                    inject.append(f"let {nm} = &mut {nm}.as_mat_mut();")
                else:
                    new_args.append(f"{nm}: &impl AsMat<{ty}>")
                    inject.append(f"let {nm} = &{nm}.as_mat();")
                changed = True
            else:
                new_args.append(a.strip())
        if not changed:
            continue
        bs, be = fn_body(text, aend)
        body = text[bs:be]
        sig = text[m.start():m.end()] + ",\n    ".join(new_args) + ",\n)" + text[aend:bs]
        if body.count("\n") > 5:
            body = "{\n    " + "\n    ".join(inject) + body[1:]
        out.append(text[pos:m.start()] + sig + body)
        pos = be
        n += 1
    out.append(text[pos:])
    return "".join(out), n


ONLY = None
if "--only" in sys.argv:
    i = sys.argv.index("--only")
    ONLY = sys.argv[i + 1]
    del sys.argv[i:i + 2]

for path in sys.argv[1:]:
    t = open(path).read()
    t2, n = process(t)
    open(path, "w").write(t2)
    print(path, n)
