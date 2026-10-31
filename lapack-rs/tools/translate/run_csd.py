import sys
sys.path.insert(0,'.')
from asm_generic import *
doc = '''//! # Purpose
//! The CS decomposition of a partitioned orthogonal (unitary) matrix and the bidiagonalization steps it needs: `orbdb1`..`orbdb6` (`unbdb1`..`unbdb6`), `orbdb` (`unbdb`), `bbcsd`, `orcsd2by1` (`uncsd2by1`) and `orcsd` (`uncsd`).
//!
//! # Arguments
//! As in the reference; character options are typed (`trans`: [`Trans`], `signs`: [`Signs`], the `job*` flags are `bool` for `'Y'`), and `work`'s length is `lwork`.
//!
//! # Errors
//! The dimension arguments and the length of `work`.
//!
//! # Returns
//! `bbcsd`, `orcsd`, `orcsd2by1` (and the complex forms): `Ok(info)`, positive when the iteration did not converge; the others `Ok(())`.
'''
W = dict(drop=('LWORK', 'INFO'), prologue=['lwork = work.len() as i32;'])
def item(r, c, **kw):
    out = []
    out.append(dict(src=r, precs='sd', kwargs=kw or W, query=True))
    if c:
        ck = dict(kw or W)
        if c.startswith('uncsd'):
            ck['drop'] = ('LWORK', 'LRWORK')
            ck['prologue'] = ['lwork = work.len() as i32;', 'lrwork = rwork.len() as i32;']
        out.append(dict(src=c, precs='cz', kwargs=ck, query=True))
    return out
items = []
for r, c in (('orbdb6', 'unbdb6'), ('orbdb5', 'unbdb5'), ('orbdb1', 'unbdb1'), ('orbdb2', 'unbdb2'), ('orbdb3', 'unbdb3'), ('orbdb4', 'unbdb4'), ('orbdb', 'unbdb')):
    items += item(r, c)
items.append(dict(src='bbcsd', precs='sd', kwargs=dict(drop=('LWORK',), returns=('INFO',), prologue=['lwork = work.len() as i32;']), query=True))
items.append(dict(src='bbcsd', precs='cz', kwargs=dict(drop=('LRWORK',), returns=('INFO',), prologue=['lrwork = rwork.len() as i32;']), query=True, qkw=dict(qwork='rwork', qlw='lrwork')))
for r, c in (('orcsd2by1', 'uncsd2by1'), ('orcsd', 'uncsd')):
    items += item(r, c, drop=('LWORK',), returns=('INFO',), prologue=['lwork = work.len() as i32;'])
build('csd', 'CS decomposition of a partitioned orthogonal or unitary matrix: `orcsd`, `uncsd` and friends.', doc, items, 'sdcz')
