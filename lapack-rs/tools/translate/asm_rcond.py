#!/usr/bin/env python3
import sys
sys.path.insert(0, '.')
from gen_fn import *
from adapters_std import make

names_real = ['la_gercond', 'la_gbrcond', 'la_porcond', 'la_syrcond']
names_cplx = ['la_gercond_c', 'la_gercond_x', 'la_gbrcond_c', 'la_gbrcond_x', 'la_porcond_c', 'la_porcond_x',
              'la_syrcond_c', 'la_syrcond_x', 'la_hercond_c', 'la_hercond_x']
out = []
for prec, names in (('s', names_real), ('d', names_real), ('c', names_cplx), ('z', names_cplx)):
    for nm in names:
        if nm.startswith('la_hercond') and prec in 'sd':
            continue
        rt = Routine(f'{prec}{nm}.f')
        rt.vars.pop('LSAME', None)
        rt.vars.pop('NORMIN', None)
        rt.body_ll = [x for x in rt.body_ll if not x[1].upper().startswith('NORMIN')]
        rt.vars.pop('SLAMCH', None); rt.vars.pop('DLAMCH', None)
        # INFO becomes a local, workspace arrays are written
        if 'INFO' in rt.args:
            rt.args.remove('INFO')
            rt.vars['INFO'] = ('i', 0)
        arrs = {a for a in ('WORK', 'IWORK', 'RWORK') if a in rt.args}
        out.append(translate(rt, prec, make(prec), out_arrays=arrs))
open('/tmp/lapack-rs-translate/gen/rcond_bodies.rs', 'w').write('\n'.join(out))
print(len(out), 'functions')
