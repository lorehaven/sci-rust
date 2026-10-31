import sys
sys.path.insert(0,'.')
from asm_generic import *
kw = dict()
names = ['bdtgk']
items = [dict(src=n, kwargs=dict(kw)) for n in names]
build('tgk_try', 'try', '//! try\n', items, 'sd')
