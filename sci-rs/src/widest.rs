//! [`widened!`]: a kernel compiled twice, the second time for AVX-512, the copy being picked at run time.
//!
//! It does what [`num_core::simd::wide`] does, for a named function in place of a closure (the macro of `num-rs`). A closure that `wide` takes has two
//! callers (the AVX-512 copy and the plain one), so the compiler leaves a large one out of line, where it is compiled without
//! AVX-512; here the body is a function marked `#[inline(always)]`, which is inlined into both. Closures and functions that
//! the body calls have to be inlined too to gain anything.
//!
//! Without the `unsafe` feature the macro only defines the function.

/// `fn name[generics](arguments) -> type { body }`, with the attributes and visibility given.
macro_rules! widened {
    (
        $(#[$meta:meta])*
        $vis:vis fn $name:ident $([$($generics:tt)*])? ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block
    ) => {
        $(#[$meta])*
        $vis fn $name $(<$($generics)*>)? ($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn body $(<$($generics)*>)? ($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(all(feature = "unsafe", target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma")]
                fn avx512 $(<$($generics)*>)? ($($arg: $ty),*) $(-> $ret)? {
                    body($($arg),*)
                }
                if num_core::simd::has_avx512() {
                    // SAFETY: the CPU has every feature `avx512` is compiled with (`has_avx512` has just checked them).
                    return unsafe { avx512($($arg),*) };
                }
            }
            body($($arg),*)
        }
    };
}

pub(crate) use widened;
