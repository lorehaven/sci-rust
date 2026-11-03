"""Cases of npz2: (name, code); the result of the code is left in `r`."""

CASES = [
    ('npz2_load_compressed', "b=io.BytesIO(); np.savez_compressed(b,np.arange(1000.0),k=np.zeros((50,50)),w=np.arange(300).reshape(10,30)%7); b.seek(0); z=np.load(b); r=[sorted(z.files), float(z['arr_0'].sum()), z['k'].shape[0], z['w'].tolist()[3]]"),
    ('npz2_compressed_bytes', 'b=io.BytesIO(); np.savez_compressed(b,np.arange(1000.0),k=np.zeros((50,50)),w=np.arange(300).reshape(10,30)%7); r=b.getvalue().hex()'),
]
