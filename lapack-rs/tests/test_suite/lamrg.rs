//! Unit tests for `lamrg`, with expected values taken from reference LAPACK
//! `SLAMRG`/`DLAMRG`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lamrg::dlamrg;

    #[test]
    fn merges_two_ascending_runs() {
        // Run 1: [1, 3, 5]; Run 2: [2, 4, 6].
        let a = FortranArray::new(&[1.0_f64, 3.0, 5.0, 2.0, 4.0, 6.0], &[6]);
        let mut index = FortranArray::new(&[0_i32; 6], &[6]);
        dlamrg(3, 3, &a, 1, 1, &mut index);
        assert_eq!(index.get_data(), &[1, 4, 2, 5, 3, 6]);
        // Verify a[index[..]] is sorted ascending.
        let sorted: Vec<f64> = index.get_data().iter().map(|&i| a[i]).collect();
        assert_eq!(sorted, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn merges_two_descending_runs() {
        // Run 1: [5, 3, 1] read backwards (dtrd1=-1); Run 2: [6, 4, 2]
        // read backwards (dtrd2=-1).
        let a = FortranArray::new(&[5.0_f64, 3.0, 1.0, 6.0, 4.0, 2.0], &[6]);
        let mut index = FortranArray::new(&[0_i32; 6], &[6]);
        dlamrg(3, 3, &a, -1, -1, &mut index);
        let sorted: Vec<f64> = index.get_data().iter().map(|&i| a[i]).collect();
        assert_eq!(sorted, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn one_run_empty() {
        let a = FortranArray::new(&[1.0_f64, 2.0, 3.0], &[3]);
        let mut index = FortranArray::new(&[0_i32; 3], &[3]);
        dlamrg(3, 0, &a, 1, 1, &mut index);
        assert_eq!(index.get_data(), &[1, 2, 3]);
    }

    #[test]
    fn both_runs_empty_is_a_no_op() {
        let a = FortranArray::new(&[0.0_f64; 1], &[1]);
        let mut index = FortranArray::new(&[-1_i32; 1], &[1]);
        dlamrg(0, 0, &a, 1, 1, &mut index);
        assert_eq!(index.get_data(), &[-1]);
    }

    #[test]
    fn ties_prefer_the_first_run() {
        // Equal values: A(IND1) <= A(IND2) takes run 1 first.
        let a = FortranArray::new(&[1.0_f64, 1.0], &[2]);
        let mut index = FortranArray::new(&[0_i32; 2], &[2]);
        dlamrg(1, 1, &a, 1, 1, &mut index);
        assert_eq!(index.get_data(), &[1, 2]);
    }
}
