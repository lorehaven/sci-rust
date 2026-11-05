//! `scipy.signal`: window functions, linear filtering, convolution.

mod design;
mod extras;
mod filter;
mod iir;
mod lti;
mod misc;
mod more;
mod order;
mod peaks;
mod place_poles;
mod remez;
mod spectral;
mod splines;
mod stft_class;
mod systems;
mod windows;

pub use design::{StateSpace, firwin2, freqs, kaiser_atten, kaiser_beta, kaiserord, ss2tf, tf2ss};
pub use extras::{
    BadCoefficients, BandStopType, ConvMethod, Czt, EnvelopeResidual, FindFreqsKind, GammatoneKind,
    MinPhaseMethod, band_stop_obj, choose_conv_method, czt, envelope, findfreqs, firls, firwin_2d,
    gammatone, hilbert2, iircomb, max_len_seq, minimum_phase, oaconvolve, sepfir2d, sos2tf,
    sweep_poly, whittaker_henderson, zoom_fft, zoom_fft_plan,
};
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
    Bounds, PeakConditions, Peaks, Prominences, Widths, find_peaks, find_peaks_cwt,
    peak_prominences, peak_widths,
};
pub use place_poles::{PlaceMethod, PolePlacement, place_poles};
pub use remez::{RemezType, remez};
pub use spectral::{
    SpectralOptions, Stft, coherence, csd, group_delay, istft, lombscargle, spectrogram, stft,
};
pub use splines::{
    cspline1d, cspline1d_eval, cspline2d, qspline1d, qspline1d_eval, qspline2d, spline_filter,
    symiirorder1, symiirorder2,
};
pub use stft_class::{FftMode, Padding, ShortTimeFft, StftScaling, closest_stft_dual_window};
pub use systems::{LtiSystem, TransferFunction, ZerosPolesGain};
pub use windows::{
    DpssNorm, Window, barthann, bartlett, blackman, blackmanharris, bohman, boxcar, chebwin,
    cosine, dpss, exponential, flattop, gaussian, general_cosine, general_gaussian,
    general_hamming, get_window, hamming, hann, kaiser, kaiser_bessel_derived, lanczos, nuttall,
    parzen, taylor, triang, tukey,
};
