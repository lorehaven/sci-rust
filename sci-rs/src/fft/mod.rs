//! `scipy.fft`: the discrete Fourier transforms (those of `numpy.fft`, re-exported), the discrete cosine and sine transforms of types
//! 1 to 4, and the helpers for choosing a transform length.

mod fftlog;
mod hermitian;
mod realtransforms;

/// The elements of a transform result in C order, without a copy when the array is the only owner of its buffer.
pub(crate) fn take<T: Clone>(a: num_rs::ndarray::NdArray<T>) -> Vec<T> {
    a.into_data().into_parts().0
}

pub use fftlog::{fht, fhtoffset, ifht};
pub use hermitian::{hfft2, hfftn, ihfft2, ihfftn};
pub use num_rs::fft::{
    Norm, fft, fft2, fftfreq, fftn, fftshift, hfft, ifft, ifft2, ifftn, ifftshift, ihfft, irfft,
    irfft2, irfftn, rfft, rfft2, rfftfreq, rfftn,
};
pub use realtransforms::{dct, dctn, dst, dstn, idct, idctn, idst, idstn};

/// Whether `n` has no prime factor outside `primes`.
fn smooth(mut n: usize, primes: &[usize]) -> bool {
    for &p in primes {
        while n.is_multiple_of(p) {
            n /= p;
        }
    }
    n == 1
}

/// `scipy.fft.next_fast_len(target, real)`: the smallest length not below `target` that the transforms handle quickly (a product of
/// 2, 3 and 5, and for complex transforms also 7 and 11; 0 for a target of 0).
#[must_use]
pub fn next_fast_len(target: usize, real: bool) -> usize {
    if target == 0 {
        return 0;
    }
    let primes: &[usize] = if real { &[2, 3, 5] } else { &[2, 3, 5, 7, 11] };
    let mut n = target.max(1);
    while !smooth(n, primes) {
        n += 1;
    }
    n
}

/// `scipy.fft.prev_fast_len(target, real)`: the largest fast length not above `target` (0 for a target of 0).
#[must_use]
pub fn prev_fast_len(target: usize, real: bool) -> usize {
    let primes: &[usize] = if real { &[2, 3, 5] } else { &[2, 3, 5, 7, 11] };
    let mut n = target;
    while n > 1 && !smooth(n, primes) {
        n -= 1;
    }
    n
}
