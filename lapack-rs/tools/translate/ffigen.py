#!/usr/bin/env python3
"""usage: ffigen.py "<routine templates comma sep with X for prefix, e.g. Xsptrd>" "<types: sdcz|sd|cz>" "<args spec>" [ret]
arg spec: name:kind,... kinds: c(char) i(const i32) im(mut i32) T Tm (elem const/mut) R Rm (real const/mut) l (logical const i32)
Real-only precisions use T=R. Appends FFI decls and build.rs sources."""
import sys,re
ROOT='/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/'
names=sys.argv[1].split(',');types=sys.argv[2];spec=sys.argv[3];ret=sys.argv[4] if len(sys.argv)>4 else None
TY={'s':('f32','f32'),'d':('f64','f64'),'c':('Complex<f32>','f32'),'z':('Complex<f64>','f64')}
out=[];src=[]
for nm in names:
    for p in types:
        t,r=TY[p]
        args=[];nc=0
        for a in spec.split(','):
            n,k=a.split(':')
            ty={'c':'*const c_char','i':'*const i32','im':'*mut i32','l':'*const i32','T':f'*const {t}','Tm':f'*mut {t}','R':f'*const {r}','Rm':f'*mut {r}','Ts':t,'Rs':r,'Sm':'*mut f32','Cm':'*mut Complex<f32>'}[k]
            if k=='c': nc+=1
            args.append(f"            {n}: {ty},\n")
        for i in range(nc): args.append(f"            l{i+1}: usize,\n")
        rt=''
        if ret: rt=' -> '+{'R':r,'T':t,'i':'i32'}[ret]
        fn=nm.replace('X',p,1) if 'X' in nm else p+nm
        out.append(f"        pub fn {fn}_(\n"+"".join(args)+f"        ){rt};\n")
        src.append(f'    "SRC/{fn}.f",\n')
open('/tmp/_ffi.txt','w').write(''.join(out))
p=ROOT+'tests/fortran_parity.rs';s=open(p).read()
i=s.index("mod ffi_gen {");j=s.index('unsafe extern "C" {\n',i)+len('unsafe extern "C" {\n')
s=s[:j]+''.join(out)+s[j:];open(p,'w').write(s)
p=ROOT+'build.rs';s=open(p).read()
k='    "SRC/dlaic1.f",\n'
add=''.join(x for x in src if x not in s)
s=s.replace(k,k+add,1);open(p,'w').write(s)
print(len(out),'decls')
