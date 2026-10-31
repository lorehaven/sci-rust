import sys
which = sys.argv[1]   # gelsy | gelss | gelsd | gelst
tmpl = '''
fn check_@W@_@P@(name: &str, seed: u64) {
    use lapack_rs::@W@ as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut nz = 0usize;
    for (m, n, nrhs) in [(0usize, 0usize, 1usize), (1, 1, 1), (3, 3, 2), (6, 3, 2), (3, 6, 2), (9, 9, 4), (20, 7, 3), (7, 20, 3), (30, 30, 5)] {
        for variant in 0..@NV@u64 {
            let mut rng = Rng::new(seed + (m * 31 + n * 7) as u64 + variant * 1000);
            let (lda, ldb) = (m.max(1) + (variant as usize % 2), m.max(n).max(1));
            let mut a0: Vec<T> = (0..lda * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
            match variant {
                1 => {
                    // rank deficient: last column = first column
                    if n >= 2 { for i in 0..m { a0[i + (n - 1) * lda] = a0[i]; } }
                }
                2 => {
                    for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e-30)); }
                }
                3 => {
                    for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e30)); }
                }
                _ => {}
            }
            let (mi, ni, nrhsi, ldai, ldbi) = (m as i32, n as i32, nrhs as i32, lda as i32, ldb as i32);
            let rcond: R = if variant == 4 { -1.0 } else { 1e-3 };
@CALL@
        }
    }
    assert!(nz > 5, "{name}: vacuous");
}
'''
