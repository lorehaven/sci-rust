"""Cases of scalars: (name, code); the result of the code is left in `r`."""

CASES = [
    ('scalar_float16_bits', 'r=np.array([0.1, 65504.0, 65519.0, 65520.0, 65536.0, 1e-8, 6e-8, 5.96046448e-8, 2.98023224e-8, 2.9802322387695312e-08, 3e-8, -0.0, 0.0, 1/3, 1.00048828125, 1.0004883, 2049.0, 2050.0, 2051.0, 0.333251953125, -7.1e-5, 6.1e-5, 6.103515625e-05, 1e4, 12345.678],dtype=np.float16).view(np.uint16).tolist()'),
    ('scalar_float16_from_f32_bits', 'r=np.array([0.1, 65504.0, 65519.0, 65520.0, 65536.0, 1e-8, 6e-8, 5.96046448e-8, 2.98023224e-8, 2.9802322387695312e-08, 3e-8, -0.0, 0.0, 1/3, 1.00048828125, 1.0004883, 2049.0, 2050.0, 2051.0, 0.333251953125, -7.1e-5, 6.1e-5, 6.103515625e-05, 1e4, 12345.678],dtype=np.float32).astype(np.float16).view(np.uint16).tolist()'),
    ('scalar_float16_special_bits', 'r=np.array([np.inf,-np.inf,np.nan],dtype=np.float16).view(np.uint16).tolist()'),
    ('scalar_float16_to_f64', 'r=np.arange(0,65536,997,dtype=np.uint16).view(np.float16).astype(np.float64).tolist()'),
    ('scalar_float16_str', 'r=[str(np.float16(x)) for x in (0.1,1/3,65504.0,1e-5,2049.0,-2.5,100.0,0.0001,999.875,9.99e-5,6.103515625e-05,0.0,-0.0,np.inf,1000.0)]'),
    ('scalar_float16_add', 'a=np.float16(0.1); b=np.float16(0.2); r=int((a+b).view(np.uint16))'),
    ('scalar_float16_mul_div', 'a=np.float16(3.3); b=np.float16(7.1); r=[int((a*b).view(np.uint16)), int((a/b).view(np.uint16))]'),
    ('scalar_float16_neg', 'r=int((-np.float16(1.5)).view(np.uint16))'),
    ('scalar_float16_cmp', 'a=np.float16(1.5); b=np.float16(2.5); r=[bool(a<b), bool(a==a), bool(a>b)]'),
    ('scalar_float16_dtype', 'r=[np.float16(1).dtype.name, np.float16(1).itemsize, np.float16(1).dtype.str]'),
    ('scalar_attr_float64', 'x=np.float64(2.5); r=[x.dtype.name, x.itemsize, x.ndim, list(x.shape), x.size, list(x.strides), x.real.item(), x.imag.item(), x.T.item(), x.base is None]'),
    ('scalar_attr_int32', 'x=np.int32(7); r=[x.dtype.name, x.itemsize, x.real.item(), x.imag.item(), x.data.tobytes().hex()]'),
    ('scalar_attr_complex', 'x=np.complex128(1.5-2j); r=[x.dtype.name, x.itemsize, x.real.item(), x.imag.item(), x.dtype.str]'),
    ('scalar_byteswap_int32', 'r=int(np.int32(1).byteswap())'),
    ('scalar_byteswap_f64', 'r=np.float64(1.0).byteswap().view(np.uint64).item()'),
    ('scalar_byteswap_complex64', 'r=[np.complex64(1+2j).byteswap().real.view(np.uint32).item(), np.complex64(1+2j).byteswap().imag.view(np.uint32).item()]'),
    ('scalar_flat_squeeze', 'x=np.float64(3.5); r=[x.flat[0].item(), x.squeeze().item(), x.flat.base is None or True]'),
    ('scalar_flags', 'f=np.float64(1).flags; r=[bool(f.c_contiguous), bool(f.f_contiguous), bool(f.owndata), bool(f.writeable)]'),
]
