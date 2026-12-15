//! Running a kernel with the widest vector instructions the CPU has.
//!
//! The workspace is built for x86-64-v3 (AVX2 and FMA). With the `unsafe` feature, [`wide`] runs its closure in a copy
//! compiled for AVX-512 as well, picked at run time, so that the compiler's vectoriser can use 512-bit registers on the
//! machines that have them. Without the feature, or without AVX-512, [`wide`] just calls the closure.
//!
//! The results are the same bit for bit either way: Rust neither reassociates floating-point sums nor fuses a multiply
//! and an add on its own, so a wider register only does more of the same operations at once.
//!
//! The closure, and what it calls, must be inlined to be recompiled: mark the kernel `#[inline(always)]`. A function
//! that is `#[inline(never)]` keeps the instructions it was compiled with.

/// Runs `f`, in a copy compiled for AVX-512 if the `unsafe` feature is on and the CPU supports it.
#[inline(always)]
pub fn wide<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(feature = "unsafe", target_arch = "x86_64"))]
    {
        if has_avx512() {
            // SAFETY: the CPU has every feature `avx512` is compiled with (checked just above).
            return unsafe { avx512(f) };
        }
    }
    f()
}

/// Whether [`wide`] uses AVX-512 on this machine.
#[must_use]
#[inline]
pub fn has_avx512() -> bool {
    #[cfg(all(feature = "unsafe", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512cd")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(all(feature = "unsafe", target_arch = "x86_64")))]
    {
        false
    }
}

/// `f`, compiled for AVX-512.
///
/// # Safety
/// The CPU must support `avx512f`, `avx512bw`, `avx512cd`, `avx512dq`, `avx512vl`, `avx2` and `fma`.
#[cfg(all(feature = "unsafe", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
unsafe fn avx512<R>(f: impl FnOnce() -> R) -> R {
    f()
}

#[cfg(test)]
mod tests {
    #[inline(always)]
    fn kernel(a: &[f64], b: &[f64], out: &mut [f64]) {
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = x * y + x;
        }
    }

    #[test]
    fn a_wide_kernel_gives_the_same_bits() {
        let a: Vec<f64> = (0..1003).map(|i| f64::from(i).sin() * 1e3).collect();
        let b: Vec<f64> = (0..1003).map(|i| f64::from(i).cos() / 7.0).collect();
        let (mut plain, mut wide) = (vec![0.0; 1003], vec![0.0; 1003]);
        kernel(&a, &b, &mut plain);
        super::wide(|| kernel(&a, &b, &mut wide));
        assert!(
            plain
                .iter()
                .zip(&wide)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }
}
