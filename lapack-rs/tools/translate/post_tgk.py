import re
f = '/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/bdsvdmr3.rs'
s = open(f).read()
# LARNV takes its seed as [i32; 4]; ours is a 4-element array of the translated routine
s = re.sub(r'\b([sd])larnv\((\d), &mut iseed, ', r'larnv_seed(\1larnv, \2, &mut iseed, ', s)
if 'fn larnv_seed' not in s:
    s = s.replace("type Fa<T> = FortranArray<T>;", '''type Fa<T> = FortranArray<T>;

/// `*LARNV` with the 4-element seed held in a `FortranArray`, as the reference
/// threads it between routines.
fn larnv_seed<T: Number>(
    f: impl Fn(i32, &mut [i32; 4], i32, &mut Fa<T>) -> (),
    idist: i32,
    iseed: &mut Fa<i32>,
    n: i32,
    x: &mut Fa<T>,
) {
    let mut s = [iseed[1_i32], iseed[2_i32], iseed[3_i32], iseed[4_i32]];
    f(idist, &mut s, n, x);
    for (k, v) in s.iter().enumerate() {
        iseed[k as i32 + 1] = *v;
    }
}''', 1)
s = s.replace('r__out', 'r_out')
open(f, 'w').write(s)
