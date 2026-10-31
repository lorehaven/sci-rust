import subprocess
subprocess.check_call(['python3','assemble_rfp.py'])
p='/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/rfpdrv.rs'
s=open(p).read()
i=s.rindex('#[allow(',0,s.index('fn pftrf_real'))
j=s.index('#[allow(clippy::wildcard_imports)]\nmod real_s')
s=s[:i]+open('/tmp/lapack-rs-translate/gen/rfp_bodies.rs').read()+'\n'+s[j:]
open(p,'w').write(s)
