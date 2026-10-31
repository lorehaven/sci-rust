#!/usr/bin/env python3
"""usage: mut.py <src file> <test filter> <mutants file> ; mutants file: 'old ||| new' per line"""
import sys, re, subprocess, shutil
src, flt, mf = sys.argv[1:4]
bak = '/tmp/lapack-rs-translate/mut_backup.rs'
shutil.copy(src, bak)
orig = open(bak).read()
for line in open(mf).read().strip().split('\n'):
    if '|||' not in line: continue
    old, new = [x.strip() for x in line.split('|||')]
    toks = re.findall(r'\w+|[^\w\s]', old)
    parts = []
    for t in toks:
        parts.append((r',?\s*' + re.escape(t)) if t == ')' else re.escape(t))
    pat = re.compile(r'\s*'.join(parts))
    if not pat.search(orig):
        print(f"NOPATTERN: {old}", flush=True); continue
    open(src, 'w').write(pat.sub(new, orig, count=1))
    try:
        p = subprocess.run(['cargo', 'test', '--test', 'fortran_parity', flt], capture_output=True, text=True, timeout=300)
        out = p.stdout + p.stderr
        res = ' '.join(l.strip() for l in out.split('\n') if l.startswith('test ') and flt.split('_')[0] in l and ' ... ' in l) or ('COMPILE-ERROR' if 'error' in out else '?')
    except subprocess.TimeoutExpired:
        res = 'TIMEOUT'
    print(f"{old[:70]!r} => {res}", flush=True)
shutil.copy(bak, src)
print("RESTORED", flush=True)
