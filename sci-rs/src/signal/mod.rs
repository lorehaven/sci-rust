//! `scipy.signal`: window functions, linear filtering, convolution.

mod design;
mod filter;
mod iir;
mod misc;
mod order;
mod peaks;
mod spectral;
mod windows;

pub use design::{StateSpace, firwin2, freqs, kaiser_atten, kaiser_beta, kaiserord, ss2tf, tf2ss};
pub use filter::{
    Filtered, Mode, Sos, convolve, correlate, deconvolve, fftconvolve, filtfilt, freqz, lfilter,
    lfilter_zi, sosfilt, sosfilt_zi, sosfiltfilt,
};
pub use iir::{
    BandType, BesselNorm, FilterType, Pairing, Wn, Zpk, bessel, besselap, bilinear_zpk, buttap,
    butter, cheb1ap, cheb2ap, cheby1, cheby2, ellip, ellipap, iirfilter_ba, iirfilter_sos,
    iirfilter_zpk, lp2bp_zpk, lp2bs_zpk, lp2hp_zpk, lp2lp_zpk, sos2zpk, tf2sos, tf2zpk, zpk2sos,
    zpk2tf,
};
pub use misc::{
    ChirpMethod, SavgolMode, Scaling, SegmentDetrend, Trend, chirp, decimate, detrend, firwin,
    full_convolve, hilbert, medfilt, periodogram, resample, savgol_coeffs, savgol_filter, sawtooth,
    square, unit_impulse, welch,
};
pub use order::{buttord, cheb1ord, cheb2ord, ellipord, lfiltic, resample_poly, upfirdn};
pub use peaks::{
    Bounds, PeakConditions, Peaks, Prominences, Widths, find_peaks, peak_prominences, peak_widths,
};
pub use spectral::{
    SpectralOptions, Stft, coherence, csd, group_delay, istft, lombscargle, spectrogram, stft,
};
pub use windows::{
    DpssNorm, Window, barthann, bartlett, blackman, blackmanharris, bohman, boxcar, chebwin,
    cosine, dpss, exponential, flattop, gaussian, general_cosine, general_gaussian,
    general_hamming, get_window, hamming, hann, kaiser, kaiser_bessel_derived, lanczos, nuttall,
    parzen, taylor, triang, tukey,
};
