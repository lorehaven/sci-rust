#!/usr/bin/env python3
"""Index public fn signatures from rustdoc HTML: sigs.py name [name...] or build cache."""
import re, sys, glob, json, os, html
CACHE = '/tmp/lapack-rs-translate/gen/sigs.json'
def build():
    out = {}
    for f in glob.glob('/mnt/extdrive/projects/lorehaven/sci-rust/target/doc/lapack_rs/**/fn.*.html', recursive=True):
        t = open(f, encoding='utf-8', errors='ignore').read()
        m = re.search(r'<pre class="rust item-decl"><code>(.*?)</code></pre>', t, re.S)
        if not m:
            continue
        d = re.sub(r'<[^>]+>', '', m.group(1))
        d = html.unescape(d)
        d = re.sub(r'\s+', ' ', d).strip()
        nm = re.search(r'fn (\w+)', d).group(1)
        mod = f.split('lapack_rs/')[1].rsplit('/', 1)[0]
        out[nm] = (mod, d)
    json.dump(out, open(CACHE, 'w'))
    return out
EXTRA = {}

def load():
    base = json.load(open(CACHE)) if os.path.exists(CACHE) else build()
    base = dict(base)
    base.update(EXTRA)
    rp = '/tmp/lapack-rs-translate/gen/rets.json'
    if os.path.exists(rp):
        for k, v in json.load(open(rp)).items():
            if k in base and len(base[k]) == 2:
                base[k] = (base[k][0], base[k][1], v)
    return base
if __name__ == '__main__':
    if sys.argv[1] == '--build':
        o = build(); print(len(o), 'signatures'); sys.exit()
    o = load()
    for n in sys.argv[1:]:
        print(n, '->', o.get(n, '(none)'))
