#!/usr/bin/env python3
"""usage: addffi.py <mod name> <file with decl lines>  -- inserts after the extern block opener."""
import sys
p='/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs'
s=open(p).read()
dec=open(sys.argv[2]).read()
i=s.index(f"mod {sys.argv[1]} {{")
j=s.index('unsafe extern "C" {\n',i)+len('unsafe extern "C" {\n')
s=s[:j]+dec+s[j:]
open(p,'w').write(s)
