//! Unit tests for `lasdt`, with expected values hand-computed by stepping
//! through the reference's exact integer arithmetic.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lasdt::dlasdt;

    /// `n = 9`, `msub = 2`: `maxn = 9`, `temp = log2(9/3) = log2(3) ≈
    /// 1.585`, `lvl = int(1.585) + 1 = 2`.
    ///
    /// Root: `i = 9/2 = 4`, `inode[1] = 5`, `ndiml[1] = 4`, `ndimr[1] = 4`.
    /// Level 2 (`nlvl = 1`, one iteration): `il = 2`, `ir = 3`,
    /// `ncrnt = 1`.
    /// - `ndiml[2] = ndiml[1]/2 = 2`, `ndimr[2] = 4-2-1 = 1`,
    ///   `inode[2] = 5-1-1 = 3`.
    /// - `ndiml[3] = ndimr[1]/2 = 2`, `ndimr[3] = 4-2-1 = 1`,
    ///   `inode[3] = 5+2+1 = 8`.
    ///
    /// `llst = 2`, `nd = 2*2-1 = 3`.
    #[test]
    fn hand_computed_nine_elements() {
        let mut lvl = 0;
        let mut nd = 0;
        let mut inode = FortranArray::new(&[0_i32; 9], &[9]);
        let mut ndiml = FortranArray::new(&[0_i32; 9], &[9]);
        let mut ndimr = FortranArray::new(&[0_i32; 9], &[9]);
        dlasdt(9, &mut lvl, &mut nd, &mut inode, &mut ndiml, &mut ndimr, 2);

        assert_eq!(lvl, 2);
        assert_eq!(nd, 3);
        assert_eq!((inode[1], ndiml[1], ndimr[1]), (5, 4, 4));
        assert_eq!((inode[2], ndiml[2], ndimr[2]), (3, 2, 1));
        assert_eq!((inode[3], ndiml[3], ndimr[3]), (8, 2, 1));
    }

    /// `n = 1`, `msub = 0`: a single trivial node covering the whole
    /// (one-element) problem. `maxn = 1`, `temp = log2(1/1) = 0`,
    /// `lvl = 1`; `i = 1/2 = 0`, `inode[1] = 1`, `ndiml[1] = ndimr[1] = 0`;
    /// the level-construction loop runs zero times (`nlvl` ranges over
    /// `1..lvl = 1..1`, empty), so `nd = 1*2-1 = 1`.
    #[test]
    fn single_element_is_a_single_node() {
        let mut lvl = 0;
        let mut nd = 0;
        let mut inode = FortranArray::new(&[0_i32], &[1]);
        let mut ndiml = FortranArray::new(&[0_i32], &[1]);
        let mut ndimr = FortranArray::new(&[0_i32], &[1]);
        dlasdt(1, &mut lvl, &mut nd, &mut inode, &mut ndiml, &mut ndimr, 0);

        assert_eq!(lvl, 1);
        assert_eq!(nd, 1);
        assert_eq!((inode[1], ndiml[1], ndimr[1]), (1, 0, 0));
    }

    /// Every populated node's left/right child sizes plus itself account
    /// for exactly the elements the reference says that node's `inode`
    /// centers - checked at the root, where this reduces to
    /// `ndiml[1] + ndimr[1] + 1 == n`, for several `n`/`msub` combinations.
    #[test]
    fn root_partition_sums_to_n() {
        for (n, msub) in [(9, 2), (20, 4), (100, 25), (7, 1), (2, 1)] as [(i32, i32); 5] {
            let nu = usize::try_from(n).unwrap();
            let mut lvl = 0;
            let mut nd = 0;
            let mut inode = FortranArray::new(&vec![0_i32; nu], &[nu]);
            let mut ndiml = FortranArray::new(&vec![0_i32; nu], &[nu]);
            let mut ndimr = FortranArray::new(&vec![0_i32; nu], &[nu]);
            dlasdt(
                n, &mut lvl, &mut nd, &mut inode, &mut ndiml, &mut ndimr, msub,
            );
            assert_eq!(ndiml[1] + ndimr[1] + 1, n, "n={n} msub={msub}");
            assert!(nd >= 1, "n={n} msub={msub}");
            assert!(lvl >= 1, "n={n} msub={msub}");
        }
    }
}
