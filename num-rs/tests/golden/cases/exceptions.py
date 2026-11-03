"""Cases of exceptions: (name, code); the result of the code is left in `r`."""

CASES = [
    ('exceptions_axis_error', 'r=str(np.exceptions.AxisError(2,1))'),
    ('exceptions_axis_error_negative', 'r=str(np.exceptions.AxisError(-3,2))'),
    ('exceptions_axis_error_prefix', "r=str(np.exceptions.AxisError(2,1,'sum'))"),
    ('exceptions_axis_error_fields', 'e=np.exceptions.AxisError(5,3); r=[e.axis, e.ndim]'),
    ('exceptions_axis_error_from', 'r=type(np.exceptions.AxisError(1,1)).__name__'),
    ('exceptions_dtype_promotion', "r=str(np.exceptions.DTypePromotionError('cannot promote'))"),
    ('exceptions_too_hard', "r=str(np.exceptions.TooHardError('too hard'))"),
    ('exceptions_complex_warning', "r=str(np.exceptions.ComplexWarning('lost'))"),
    ('exceptions_visible_deprecation', "r=str(np.exceptions.VisibleDeprecationWarning('old'))"),
    ('exceptions_module_deprecation', "r=str(np.exceptions.ModuleDeprecationWarning('going'))"),
    ('exceptions_rank_warning', "r=str(np.exceptions.RankWarning('poor'))"),
    ('exceptions_kinds', 'r=[np.exceptions.DTypePromotionError.__mro__[1].__name__, np.exceptions.TooHardError.__mro__[1].__name__]'),
    ('version_strings', 'r=[np.version.version, np.version.short_version, np.version.full_version, np.version.release, np.__version__]'),
    ('dtype_order', "names=['bool', 'int8', 'int16', 'uint8', 'uint16', 'int64', 'float16', 'float32', 'float64', 'complex64', 'complex128']; r=[[int(x<y)+2*int(x<=y)+4*int(x>y)+8*int(x>=y) for y in map(np.dtype,names)] for x in map(np.dtype,names)]"),
    ('iterable_cases', "r=[np.iterable(x) for x in ([1,2],np.arange(3),5,'ab',(1,2),range(3),2.5)]"),
]
