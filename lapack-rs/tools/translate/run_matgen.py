"""Translate TESTING/MATGEN routines. Usage: run_matgen.py <routine> [<routine> ...]  (e.g. larot latm1)"""
import sys, re, traceback
sys.path.insert(0, '.')
from asm_generic import *

MATGEN = '/mnt/extdrive/projects/lorehaven/sci-rust/external/lapack/TESTING/MATGEN/'

def doc_from(src_file, returns_info=False):
    """Purpose + argument docs of a MATGEN routine, as `//!` lines."""
    t = open(MATGEN + src_file).read().split('\n')
    purpose, params = [], []
    mode = None
    for l in t:
        if l.startswith('*> \\par Purpose'):
            mode = 'p'; continue
        if l.startswith('*> \\param'):
            m = re.match(r'\*> \\param\[(\w+(?:,\w+)?)\]\s+(\w+)', l)
            params.append([m.group(2).lower(), m.group(1), []])
            mode = 'a'; continue
        if l.startswith('*> \\author') or l.startswith('*> \\ingroup') or l.startswith('*> \\par'):
            mode = None if mode == 'a' or l.startswith('*> \\ingroup') else mode
            if l.startswith('*> \\par') and mode == 'p':
                mode = None
            continue
        if mode in ('p', 'a') and l.startswith('*>'):
            body = l[2:].rstrip()
            if body.strip() in ('\\verbatim', '\\endverbatim'):
                continue
            if mode == 'p':
                purpose.append(body.strip())
            else:
                txt = body.strip()
                if re.match(r'^\w+ is (INTEGER|REAL|DOUBLE PRECISION|COMPLEX\*?\d*|LOGICAL|CHARACTER\*?\d*)\b', txt, re.I) and not params[-1][2]:
                    txt = re.sub(r'^\w+ is ', 'Type: ', txt)
                    params[-1][2].append(txt)
                elif txt:
                    params[-1][2].append(txt)
    while purpose and not purpose[-1]:
        purpose.pop()
    while purpose and not purpose[0]:
        purpose.pop(0)
    out = ['//! # Purpose', '//!']
    out += [('//! ' + x).rstrip() for x in purpose]
    out += ['//!', '//! # Arguments']
    for nm, io, lines in params:
        if nm == 'info':
            continue
        rn_ = {'type': 'type_', 'r': 'r_'}.get(nm, nm)
        head = f'//! - `{rn_}`: `[{io}]`'
        out.append(head)
        out += [('//!   ' + x).rstrip() for x in lines]
    out += ['//!', '//! # Errors',
            '//! An illegal argument is reported as `Err(LapackError::invalid_argument(i, ..))`, where `i` is the',
            "//! position the reference reports through `INFO = -i` (and `XERBLA`)."]
    if returns_info:
        out += ['//!', '//! # Returns',
                '//! `Ok(info)`: `0` on success, otherwise the positive `INFO` the reference reports for a failure of one of the generators it calls.']
    return '\n'.join(out) + '\n'

def prep_latme():
    """LATME's `EI` is a CHARACTER array; the translator models it as the array of character codes."""
    for p in 'sd':
        t = open(MATGEN + f'{p}latme.f').read()
        t = re.sub(r'CHARACTER\s+EI\( \* \)', 'INTEGER            EI( * )', t)
        def codes(m):
            ch = m.group(2)
            return f'( {m.group(1)}.EQ.{ord(ch.upper())} .OR. {m.group(1)}.EQ.{ord(ch.lower())} )'
        t = re.sub(r"LSAME\(\s*(EI\(\s*[A-Z0-9+\-]+\s*\))\s*,\s*'(\w| )'\s*\)", lambda m: codes(m) if m.group(2) != ' ' else f'( {m.group(1)}.EQ.32 )', t)
        open(f'/tmp/lapack-rs-translate/split/{p}latme.f', 'w').write(t)

def run(root, precs, title, kw_by_prec=None, **kw):
    if root == 'latme':
        prep_latme()
    kw.setdefault('drop', ('INFO',))
    src = f'{precs[0]}{root}.f'
    item = dict(src=root, kwargs=kw)
    build(root, title, doc_from(src, 'INFO' in kw.get('returns', ())), [item], precs)
    post(root)

def strip_unneeded_mut(s):
    """Scalar parameters are `mut` in the generated signature; keep that only where the body assigns them."""
    parts = re.split(r'(?m)^(?=pub fn )', s)
    out = []
    for part in parts:
        m = re.match(r'pub fn \w+\((.*?)\) -> .*? \{\n', part)
        if m:
            body = part[m.end():]
            def fix(pm):
                nm = pm.group(1)
                if re.search(r'(?<![\w.])' + nm + r'\s*([-+*/]?=)(?!=)', body):
                    return pm.group(0)
                return f'{nm}:'
            sig = re.sub(r'\bmut (\w+):(?= (?:i32|f32|f64|bool|Complex<f\d\d>)\b)', fix, m.group(1))
            part = part[:m.start(1)] + sig + part[m.end(1):]
        out.append(part)
    return ''.join(out)

def post(root):
    """Patch what the generic translator cannot express."""
    f = f'/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/{root}.rs'
    s = open(f).read()
    # LARNV takes its seed as [i32; 4]; the generators hold it in a FortranArray
    s, n = re.subn(r'\b([sdcz])larnv\((\w+), &mut iseed, ', r'larnv_seed(\1larnv, \2, iseed, ', s)
    if n:
        s = s.replace('type Fa<T> = FortranArray<T>;', 'use crate::helpers::seed::larnv_seed;\n\ntype Fa<T> = FortranArray<T>;', 1)
    s = strip_unneeded_mut(s)
    if root == 'latme':
        # EI is a character array in the reference
        s = re.sub(r'ei: &Fa<i32>(.*?\{\n)', lambda m: 'ei: &[char]' + m.group(1) + '    let ei_codes: Vec<i32> = ei.iter().map(|&c| c as i32).collect();\n    let ei = &FortranArray::new(&ei_codes, &[ei_codes.len()]);\n', s)
    open(f, 'w').write(s)

if __name__ == '__main__':
    spec = {}
    exec(open('matgen_spec.py').read())
    for r in sys.argv[1:]:
        try:
            precs, title, kw = SPEC[r]
            run(r, precs, title, **kw)
        except Exception:
            traceback.print_exc(limit=3)
            print('FAILED', r)
