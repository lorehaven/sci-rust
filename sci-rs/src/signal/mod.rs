//! `scipy.signal`: window functions, linear filtering, convolution.

mod design;
mod filter;
mod iir;
mod lti;
mod misc;
mod more;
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
pub use lti::{
    Abcd, DesignFamily, DiscreteMethod, PartialFractions, RootReduce, Simulation, abcd_normalize,
    bode, cont2discrete, cont2discrete_tf, cont2discrete_zpk, dbode, dfreqresp, dimpulse,
    dimpulse_tf, dlsim, dlsim_tf, dstep, dstep_tf, freqresp, iirdesign, iirdesign_zpk, impulse,
    impulse_tf, invres, invresz, lsim, lsim_tf, residue, residuez, ss2zpk, step, step_tf,
    unique_roots, zpk2ss,
};
pub use misc::{
    ChirpMethod, SavgolMode, Scaling, SegmentDetrend, Trend, chirp, decimate, detrend, firwin,
    full_convolve, hilbert, medfilt, periodogram, resample, savgol_coeffs, savgol_filter, sawtooth,
    square, unit_impulse, welch,
};
pub use more::{
    Boundary, argrelextrema, argrelmax, argrelmin, bilinear, check_cola, check_nola, convolve2d,
    correlate2d, correlation_lags, czt_points, freqs_zpk, freqz_zpk, gauss_spline, gausspulse,
    iirnotch, iirpeak, lp2bp, lp2bs, lp2hp, lp2lp, medfilt2d, normalize, order_filter, sosfreqz,
    vectorstrength, wiener,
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
