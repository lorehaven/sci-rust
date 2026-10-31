import re
ROOT = '/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/'
for f in ('rfsx.rs', 'svxx.rs'):
    s = open(ROOT + f).read()
    s = s.replace('ilatrans(trans)', 'ilatrans(trans.to_char())')
    s = re.sub(r'\b([sdcz])lacpy\(uplo,', r'\1lacpy(Some(uplo),', s)
    # the complex syequb/heequb scratch is real (3n); the driver's WORK is complex
    s = re.sub(r'(\b[cz](?:sy|he)equb\(uplo, n, a, lda, s, &mut scond, &mut amax, )&mut w2_\)',
               r'\1&mut FortranArray::new(&vec![zero; 3 * (n.max(1) as usize)], &[3 * (n.max(1) as usize)]))', s)
    open(ROOT + f, 'w').write(s)
