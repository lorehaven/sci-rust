"""Cases of spawn: (name, code); the result of the code is left in `r`."""

CASES = [
    ('rand2_mt_jumped', 'r=np.random.MT19937(5).jumped().random_raw(4).tolist()'),
    ('rand2_mt_jumped_twice', 'r=np.random.MT19937(5).jumped(2).random_raw(4).tolist()'),
    ('rand2_mt_jumped_midstream', 'm=np.random.MT19937(9); m.random_raw(700); r=m.jumped().random_raw(3).tolist()'),
    ('rand2_mt_state_key', "st=np.random.MT19937(5).state['state']; r=[st['key'][:3].tolist(), int(st['pos'])]"),
    ('rand2_generator_spawn', 'kids=np.random.default_rng(7).spawn(3); r=[k.integers(0,100,4).tolist() for k in kids]'),
    ('rand2_generator_spawn_twice', 'g=np.random.default_rng(7); g.spawn(2); kids=g.spawn(2); r=[k.random(2).tolist() for k in kids]'),
    ('rand2_mt_spawn', 'g=np.random.Generator(np.random.MT19937(3)); r=[k.random(2).tolist() for k in g.spawn(2)]'),
    ('rand2_philox_spawn', 'g=np.random.Generator(np.random.Philox(3)); r=[k.random(2).tolist() for k in g.spawn(2)]'),
    ('rand2_sfc64_spawn', 'g=np.random.Generator(np.random.SFC64(3)); r=[k.random(2).tolist() for k in g.spawn(2)]'),
    ('rand2_dxsm_spawn', 'g=np.random.Generator(np.random.PCG64DXSM(3)); r=[k.random(2).tolist() for k in g.spawn(2)]'),
    ('rand2_bitgen_spawn_seeds', 'b=np.random.PCG64(11); r=[c.random_raw(2).tolist() for c in b.spawn(2)]'),
    ('rand2_spawn_without_seedseq', 'g=np.random.RandomState(1); r=g._bit_generator.spawn(1)'),
    ('rand2_sfc64_state', "st=np.random.SFC64(4).state['state']['state']; r=[int(x) for x in st]"),
    ('rand2_philox_state', "st=np.random.Philox(4).state['state']; r=[st['counter'].tolist(), st['key'].tolist()]"),
    ('rand2_dxsm_state', "st=np.random.PCG64DXSM(4).state['state']; r=[str(st['state']), str(st['inc'])]"),
]
