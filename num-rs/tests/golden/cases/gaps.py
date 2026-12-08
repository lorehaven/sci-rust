"""Cases for implemented names that no other case reaches (see external/numpy-tracker/golden-gaps.md); the result of the
code is left in `r`. Names that the installed NumPy does not have (`minmax`, `top_k`, `ma.minmax`, `ma.unwrap`,
`ma.assert_array_equal`) are not here."""

_ALIASES = "(np.bool, np.byte, np.ubyte, np.short, np.ushort, np.intc, np.uintc, np.int_, np.uint, np.long, np.ulong, np.longlong, np.ulonglong, np.intp, np.uintp, np.half, np.single, np.double, np.csingle, np.cdouble)"

MA2 = "x=np.ma.MaskedArray([[1.0,2.0,3.0],[4.0,5.0,6.0]], mask=[[0,1,0],[0,0,1]]); "

_BITS = "a=np.array([12,10,6]); b=np.array([10,6,3]); "

CASES = [
    # --- constants and scalar types
    ("gap_np_constants", "r=(np.e, np.euler_gamma, np.little_endian, bool(np.False_), bool(np.True_))"),
    ("gap_np_newaxis", "a=np.arange(3); r=(a[np.newaxis].shape, a[:, np.newaxis].shape)"),
    ("gap_np_scalar_alias_names", "r=[np.dtype(t).name for t in " + _ALIASES + "]"),
    ("gap_np_scalar_alias_sizes", "r=[np.dtype(t).itemsize for t in " + _ALIASES + "]"),
    ("gap_np_scalar_alias_kinds", "r=[np.dtype(t).kind for t in " + _ALIASES + "]"),
    ("gap_np_sctypedict", "r=[np.dtype(np.sctypeDict[k]).name for k in ('byte','ubyte','short','intc','int_','uint','half','single','double','csingle','cdouble','float64','int8','uint64')]"),
    ("gap_np_typecodes", "r=sorted(np.typecodes.items())"),
    ("gap_np_scalartype", "names={t.__name__ for t in np.ScalarType}; r=[n in names for n in ('int8','uint16','float32','complex128','bool','float16','int64')]"),
    ("gap_np_string_scalars", "r=(np.str_('ab')+'cd', np.str_('h\u00e9llo').upper(), len(np.bytes_(b'abcd')), (np.bytes_(b'ab')+b'c').decode(), np.str_('h\u00e9llo').__len__())"),
    ("gap_np_character_hierarchy", "r=[np.issubdtype(np.str_,np.character), np.issubdtype(np.bytes_,np.character), np.issubdtype(np.str_,np.flexible), np.issubdtype(np.bytes_,np.flexible), np.issubdtype(np.void,np.flexible)]"),
    ("gap_np_dtype_ordering", "d=np.dtype; r=[d('i4')<d('i8'), d('i8')<=d('i4'), d('f8')>d('f4'), d('f4')>=d('f8'), d('i4')<d('f4'), d('i4')<d('f8'), d('u8')<d('i8'), d('i4')<=d('i4'), d('c8')>d('f8'), d('i1').__gt__(d('i1')), d('i1').__ge__(d('i1')), d('b1')<d('u1')]"),
    ("gap_np_dtype_dunders", "d=np.dtype; r=[d('i4').__lt__(d('i8')), d('i8').__lt__(d('i4')), d('f4').__le__(d('f4')), d('f8').__le__(d('f4')), d('i1').__lt__(d('i2')), d('u2').__le__(d('i4')), d('i4').__lt__(d('i4'))]"),
    ("gap_np_flatiter", "a=np.arange(6).reshape(2,3); it=a.flat; it[1]=9; r=(isinstance(it, np.flatiter), len(it), it[2].item(), it.copy().tolist(), a.tolist())"),
    ("gap_np_datetime64", "a=np.datetime64('2020-02-29T13:45'); b=np.datetime64('2020-03-01T00:00'); r=[str(a), str(a+np.timedelta64(90,'m')), (b-a).astype('int64').item(), bool(a<b), isinstance(a, np.datetime64)]"),
    ("gap_np_newbyteorder", "r=[np.dtype('f8').newbyteorder().name, np.dtype('i4').newbyteorder('=').itemsize, np.dtype('i4').newbyteorder('<').str, np.dtype('c16').newbyteorder('=').str]"),
    ("gap_np_ndarray_ctor", "r=(np.ndarray((2,3),dtype=np.int64).shape, np.ndarray((0,)).size, np.ndarray((2,3)).dtype.name)"),
    # --- ufunc class
    ("gap_np_ufunc_methods", "r=(np.ufunc.reduce(np.add, np.arange(5)), np.ufunc.accumulate(np.multiply, np.arange(1,5)).tolist(), np.ufunc.outer(np.multiply, np.arange(1,3), np.arange(1,4)).tolist())"),
    ("gap_np_ufunc_types", "r=('ll->l' in np.ufunc.types.__get__(np.add), np.ufunc.ntypes.__get__(np.add) >= 1)"),
    # --- aliases of functions
    ("gap_np_mod", "r=(np.mod(np.array([7,-7,5,-5]),3).tolist(), np.mod(np.array([7.5,-7.5]),2.0).tolist())"),
    ("gap_np_min", "a=np.array([[3,1,2],[9,7,8]]); r=(np.min(a).item(), np.min(a,axis=0).tolist(), np.min(a,axis=1).tolist())"),
    ("gap_np_round", "r=(np.round(np.array([1.234,5.678,-2.5,0.5]),1).tolist(), np.round(np.array([1234.5,-0.5,2.5]),0).tolist(), np.round(np.array([1234.0,5678.0]),-2).tolist())"),
    ("gap_np_concat", "a=np.arange(6).reshape(2,3); r=(np.concat([a,a]).tolist(), np.concat([a,a],axis=1).tolist())"),
    ("gap_np_permute_dims", "b=np.arange(24).reshape(2,3,4); r=(np.permute_dims(b,(2,0,1)).shape, np.permute_dims(b,(1,2,0))[2,1,0].item(), np.permute_dims(b[0]).tolist())"),
    # --- index tricks
    ("gap_np_mgrid", "r=(np.mgrid[0.0:3.0,0.0:2.0].tolist(), np.mgrid[0:1:3j].tolist(), np.mgrid[1:2.5:0.5].tolist())"),
    ("gap_np_ogrid", "g=np.ogrid[0.0:3.0,0.0:2.0]; r=([x.tolist() for x in g], np.ogrid[0:4:2j][0:2].tolist())"),
    ("gap_np_r_", "r=(np.r_[1,2,0:3].tolist(), np.r_[np.array([1,2]),np.array([3])].tolist(), np.r_[0:1:3j].tolist())"),
    ("gap_np_c_", "r=(np.c_[[1,2],[3,4]].tolist(), np.c_[np.array([[1],[2]]),np.array([[3],[4]])].tolist())"),
    ("gap_np_s_", "a=np.arange(10); r=(a[np.s_[2:8:2]].tolist(), a[np.s_[::-3]].tolist(), np.arange(12).reshape(3,4)[np.s_[1:,::2]].tolist())"),
    ("gap_np_index_exp", "a=np.arange(12).reshape(3,4); r=(a[np.index_exp[1:3]].tolist(), a[np.index_exp[:,1:3]].tolist(), len(np.index_exp[1:3]))"),
    # --- errstate
    ("gap_np_errstate", "def run(mode):\n    try:\n        with np.errstate(all=mode):\n            x=np.array([1.0,0.0])/np.array([0.0,0.0])\n        return x.tolist()\n    except FloatingPointError as e:\n        return str(e)\nr=[run('ignore'),run('raise')]"),
    ("gap_np_errstate_divide_only", "def run(**kw):\n    try:\n        with np.errstate(divide='ignore',**kw):\n            x=np.array([1.0,0.0])/np.array([0.0,0.0])\n        return x.tolist()\n    except FloatingPointError as e:\n        return str(e)\nr=[run(invalid='raise'),run(invalid='ignore')]"),
    # --- ndarray methods
    ("gap_np_ndarray_contains", "a=np.arange(6).reshape(2,3); r=(np.ndarray.__contains__(a,4), np.ndarray.__contains__(a,9), np.ndarray.__contains__(a,0))"),
    ("gap_np_ndarray_copy_dunders", "a=np.arange(4); c=np.ndarray.__copy__(a); d=np.ndarray.__deepcopy__(a,{}); a[0]=9; r=(c.tolist(), d.tolist(), a.tolist())"),
    ("gap_np_ndarray_inplace_bits", _BITS + "x=a.copy(); np.ndarray.__iand__(x,b); y=a.copy(); np.ndarray.__ior__(y,b); z=a.copy(); np.ndarray.__ixor__(z,b); r=(x.tolist(),y.tolist(),z.tolist())"),
    ("gap_np_ndarray_ipow", "w=np.array([1,2,3]); np.ndarray.__ipow__(w,2); v=np.array([1.5,2.0]); np.ndarray.__ipow__(v,3.0); r=(w.tolist(), v.tolist())"),
    ("gap_np_ndarray_invert_pos", _BITS + "r=(np.ndarray.__invert__(a).tolist(), np.ndarray.__pos__(a).tolist(), np.ndarray.__invert__(np.array([True,False])).tolist())"),
    ("gap_np_ndarray_partition", "x=np.array([9,3,7,1,8,2,5]); np.ndarray.partition(x,3); r=(x[3].item(), sorted(x[:3].tolist()), sorted(x[4:].tolist()))"),
    ("gap_np_ndarray_partition_axis", "x=np.array([[5,1,4,2],[9,8,7,6]]); np.ndarray.partition(x,1,axis=1); r=(x[:,1].tolist(), [sorted(row[:1].tolist()) for row in x], [sorted(row[2:].tolist()) for row in x])"),
    ("gap_np_ndarray_argpartition", "x=np.array([9,3,7,1,8,2,5]); i=np.ndarray.argpartition(x,3); y=x[i]; r=(sorted(i.tolist()), y[3].item(), sorted(y[:3].tolist()), sorted(y[4:].tolist()))"),
    ("gap_np_ndarray_resize_shrink", "x=np.arange(6); np.ndarray.resize(x,(2,2),refcheck=False); r=(x.shape, x.tolist())"),
    ("gap_np_ndarray_resize_grow", "x=np.arange(6); np.ndarray.resize(x,(2,5),refcheck=False); r=(x.shape, x.tolist())"),
    ("gap_np_ndarray_resize_grow_float", "x=np.array([1.5,2.5,3.5]); np.ndarray.resize(x,(2,3),refcheck=False); r=(x.shape, x.tolist())"),
    ("gap_np_ndarray_resize_flatten_2d", "x=np.arange(6).reshape(2,3).copy(); np.ndarray.resize(x,(4,),refcheck=False); r=(x.shape, x.tolist())"),
    ("gap_np_resize_grow", "r=(np.resize(np.arange(6),(2,5)).tolist(), np.resize(np.array([1.5,2.5,3.5]),(2,3)).tolist())"),
    ("gap_np_resize_shrink", "r=(np.resize(np.arange(6),(2,2)).tolist(), np.resize(np.arange(6).reshape(2,3),(4,)).tolist())"),
    ("gap_np_vdot_complex", "a=np.array([1+2j,3-1j,-2+0.5j]); b=np.array([0.5+0.5j,2+1j,4-3j]); r=(np.vdot(a,b).item(), np.vdot(b,a).item(), np.sum(np.conj(a)*b).item())"),
    ("gap_np_vdot_complex_flatten", "a=np.array([[1+1j,2],[3j,4]]); b=np.array([1,1j,2,-1j]); r=np.vdot(a,b).item()"),
    ("gap_np_vdot_complex_special", "a=np.array([complex(np.nan,1),complex(1,np.inf)]); b=np.array([2+1j,1-1j]); r=[repr(np.vdot(a,b).item()), repr(np.sum(np.conj(a)*b).item())]"),
    ("gap_np_vdot_real_int", "r=(np.vdot(np.array([1,2,3]),np.array([4,5,6])).item(), np.vdot(np.array([1.5,2.5]),np.array([2,4])).item())"),
    ("gap_np_vecdot_complex", "a=np.array([[1+2j,3-1j],[2j,1]]); b=np.array([0.5+0.5j,2+1j]); r=(np.vecdot(a,b).tolist(), np.vecdot(b,a).tolist(), np.vecdot(a,b,axis=0).tolist())"),
    ("gap_np_inner_dot_no_conjugate", "a=np.array([1+2j,3-1j]); b=np.array([0.5+0.5j,2+1j]); r=(np.inner(a,b).item(), np.dot(a,b).item(), np.sum(a*b).item())"),
    # --- numpy.ma
    ("gap_ma_error_names", "r=[np.ma.MAError.__name__, np.ma.MaskError.__name__, np.dtype(np.ma.MaskType).name]"),
    ("gap_ma_print_option", "r=(str(np.ma.masked_print_option), str(np.ma.masked_singleton), np.ma.masked_singleton is np.ma.masked)"),
    ("gap_ma_constructors", "x=np.ma.MaskedArray(np.array([1.0,2.0,3.0]),mask=[False,True,False]); y=np.ma.masked_array([4.0,5.0],mask=[True,False]); z=np.ma.MaskedArray.__new__(np.ma.MaskedArray,np.array([7.0,8.0]),mask=[False,True]); r=[[v.filled(-1.0).tolist(), np.ma.getmaskarray(v).tolist()] for v in (x,y,z)]"),
    ("gap_ma_mask_property", "y=np.ma.masked_array([4.0,5.0,6.0],mask=[True,False,False]); r=(np.ma.masked_array.mask.__get__(y).tolist(), np.ma.MaskedArray.recordmask.__get__(y).tolist())"),
    ("gap_ma_array_attributes", MA2 + "r=(np.ma.MaskedArray.ndim.__get__(x), np.ma.MaskedArray.size.__get__(x), np.ma.MaskedArray.itemsize.__get__(x), np.ma.MaskedArray.data.__get__(x).tolist(), np.ma.MaskedArray.flags.__get__(x).c_contiguous, np.ma.MaskedArray.real.__get__(x).filled(-1.0).tolist())"),
    ("gap_ma_base", MA2 + "o=np.ma.MaskedArray(np.array([1.0,2.0,3.0,4.0]),mask=[0,1,0,0]); s=o[1:]; t=o[::2]; e=np.ma.array(np.arange(6.0).reshape(2,3)); r=[[b.shape, b.tolist()] for b in (x.base, o.base, s.base, t.base, e.T.base, np.ma.array([1,2,3]).base)]"),
    ("gap_ma_resize_method_raises", MA2 + "\ntry:\n    np.ma.MaskedArray.resize(x,(2,2))\n    r='no error'\nexcept Exception as e:\n    r=(type(e).__name__, str(e))"),
    ("gap_ma_resize_function", MA2 + "g=np.ma.resize(x,(3,4)); h=np.ma.resize(x,(2,2)); r=[[v.filled(-1.0).tolist(), np.ma.getmaskarray(v).tolist()] for v in (g,h)]"),
    ("gap_ma_product", MA2 + "r=(np.ma.MaskedArray.product(x).item(), np.ma.MaskedArray.product(x,axis=0).filled(-1.0).tolist(), np.ma.MaskedArray.product(x,axis=1).filled(-1.0).tolist())"),
    ("gap_ma_contains", MA2 + "r=(np.ma.MaskedArray.__contains__(x,2.0), np.ma.MaskedArray.__contains__(x,3.0), np.ma.MaskedArray.__contains__(x,9.0), np.ma.MaskedArray.__contains__(x,6.0))"),
    ("gap_ma_copies", MA2 + "c=np.ma.MaskedArray.__copy__(x); d=np.ma.MaskedArray.__deepcopy__(x,{}); x[0,0]=99.0; r=[[v.filled(-1.0).tolist(), np.ma.getmaskarray(v).tolist()] for v in (c,d,x)]"),
    ("gap_ma_rdivmod", MA2 + "q,m=np.ma.MaskedArray.__rdivmod__(x,7.0); r=[q.filled(-1.0).tolist(), m.filled(-1.0).tolist(), np.ma.getmaskarray(q).tolist()]"),
    ("gap_ma_setmask", MA2 + "np.ma.MaskedArray.__setmask__(x,[[True,True,True],[False,False,False]]); r=[x.filled(-1.0).tolist(), np.ma.getmaskarray(x).tolist()]"),
    ("gap_ma_squeeze", "y=np.ma.MaskedArray(np.arange(3.0).reshape(1,3,1),mask=[[[False],[True],[False]]]); a=np.ma.MaskedArray.squeeze(y); b=np.ma.MaskedArray.squeeze(y,axis=0); r=[a.shape, a.filled(-1.0).tolist(), b.shape, np.ma.getmaskarray(b).tolist()]"),
    ("gap_ma_ids", MA2 + "a=np.ma.ids(x); b=np.ma.MaskedArray.ids(x); r=(len(a), a[0]!=a[1], len(b), b[0]!=b[1])"),
    ("gap_ma_indices", "r=[np.ma.indices((2,3),dtype=float).filled(-1.0).tolist(), np.ma.indices((2,),dtype=float).filled(-1.0).tolist()]"),
    # --- numpy.dtypes (the parametric classes)
    ("gap_dtypes_flexible_classes", "D=np.dtypes; ds=[np.dtype('U3'),np.dtype('S4'),np.dtype('V8'),D.StringDType(),np.dtype('M8[s]'),np.dtype('m8[ms]')]; cs=[D.StrDType,D.BytesDType,D.VoidDType,D.StringDType,D.DateTime64DType,D.TimeDelta64DType]; r=[(d.kind, d.name.split('[')[0].rstrip('0123456789') if d.kind in 'USVT' else d.name.split('[')[0]) for d,c in zip(ds,cs)]"),
    ("gap_dtypes_abstract_classes", "T=['?','i1','i8','u1','u8','f2','f4','f8','c8','c16']\ndef find(n):\n    for t in T:\n        for c in type(np.dtype(t)).__mro__:\n            if c.__name__ == n:\n                return c\nI=np.dtypes.IntegerAbstractDType if hasattr(np.dtypes,'IntegerAbstractDType') else find('_IntegerAbstractDType')\nF=np.dtypes.FloatingAbstractDType if hasattr(np.dtypes,'FloatingAbstractDType') else find('_FloatAbstractDType')\nC=np.dtypes.ComplexFloatingAbstractDType if hasattr(np.dtypes,'ComplexFloatingAbstractDType') else find('_ComplexAbstractDType')\nr=[[issubclass(type(np.dtype(t)), k) for t in T] for k in (I,F,C)]"),
    # --- numpy.random
    ("gap_rand_state_normal_rand", "s=np.random.RandomState(11); r=[s.standard_normal(3).tolist(), s.rand(2,2).tolist()]"),
    ("approx_gap_rand_state_gamma_mvn", "s=np.random.RandomState(11); r=[s.standard_gamma(2.0,3).tolist(), s.multivariate_normal([0.0,1.0],[[1.0,0.5],[0.5,2.0]],2).tolist()]"),
    ("gap_rand_global_rand", "np.random.seed(5); r=np.random.rand(2,3).tolist()"),
    ("gap_rand_bit_generator", "bg=np.random.PCG64(5); g=np.random.Generator(np.random.PCG64(5)); r=(isinstance(bg, np.random.BitGenerator), bg.random_raw(3).tolist(), g.bit_generator.random_raw(3).tolist())"),
    # --- numpy.testing
    ("gap_testing_assert_warns", "def w():\n    with np.errstate(divide='warn'):\n        return np.divide(np.array([1.0]),np.array([0.0]))\ndef t(f,*a):\n    try:\n        f(*a)\n        return 'ok'\n    except AssertionError:\n        return 'AssertionError'\nr=[t(np.testing.assert_warns,RuntimeWarning,w), t(np.testing.assert_warns,RuntimeWarning,lambda: 1)]"),
    ("gap_testing_assert_no_warnings", "def w():\n    with np.errstate(divide='warn'):\n        return np.divide(np.array([1.0]),np.array([0.0]))\ndef t(f,*a):\n    try:\n        f(*a)\n        return 'ok'\n    except AssertionError:\n        return 'AssertionError'\nr=[t(np.testing.assert_no_warnings,w), t(np.testing.assert_no_warnings,lambda: 1)]"),
    ("gap_testing_assert_array_compare", "def t(f,*a,**k):\n    try:\n        f(*a,**k)\n        return 'ok'\n    except AssertionError as e:\n        return str(e)\nx=np.array([1.0,2.0,3.0]); y=np.array([1.0,2.5,3.0])\nr=[t(np.testing.assert_array_compare,lambda a,b: a==b,x,y), t(np.testing.assert_array_compare,lambda a,b: a==b,x,x), t(np.testing.assert_array_compare,lambda a,b: a<=b,x,y,header='not ordered')]"),
    # --- numpy.char, numpy.lib, numpy.linalg, numpy.version
    ("gap_char_asarray", "c=np.char.asarray(['Ab','cD','ef']); r=(isinstance(c, np.char.chararray), c.upper().tolist(), (c+'x').tolist(), (c*2).tolist(), c.shape, c.startswith('c').tolist())"),
    ("gap_lib_npyio_npzfile", "b=io.BytesIO(); np.savez(b, a=np.arange(3), c=np.ones((2,2))); b.seek(0); z=np.load(b); r=(np.lib.npyio.__name__, isinstance(z, np.lib.npyio.NpzFile), sorted(z.files), z['a'].tolist(), z['c'].tolist())"),
    ("gap_linalg_error", "try:\n    np.linalg.inv(np.zeros((2,2)))\n    r='no error'\nexcept np.linalg.LinAlgError as e:\n    r=(type(e).__name__, str(e), isinstance(e, ValueError))"),
    ("gap_version_git_revision", "g=np.version.git_revision; r=(isinstance(g, str), len(g) in (0, 40))"),
]
