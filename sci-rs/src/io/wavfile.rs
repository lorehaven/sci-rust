//! `scipy.io.wavfile`: `read` and `write` of WAV data held in memory, for the sample types SciPy writes: `uint8`, `int16`, `int32`
//! (PCM) and `float32`, `float64` (IEEE float). The bytes written are SciPy's, including the `fact` chunk of the float formats.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The samples of a WAV file, interleaved by channel.
#[derive(Clone, Debug, PartialEq)]
pub enum WavData {
    /// 8-bit unsigned PCM.
    U8(Vec<u8>),
    /// 16-bit signed PCM.
    I16(Vec<i16>),
    /// 32-bit signed PCM.
    I32(Vec<i32>),
    /// 32-bit IEEE float.
    F32(Vec<f32>),
    /// 64-bit IEEE float.
    F64(Vec<f64>),
}

impl WavData {
    fn len(&self) -> usize {
        match self {
            WavData::U8(v) => v.len(),
            WavData::I16(v) => v.len(),
            WavData::I32(v) => v.len(),
            WavData::F32(v) => v.len(),
            WavData::F64(v) => v.len(),
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            WavData::U8(v) => v.clone(),
            WavData::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            WavData::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            WavData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            WavData::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    fn sample_bytes(&self) -> usize {
        match self {
            WavData::U8(_) => 1,
            WavData::I16(_) => 2,
            WavData::I32(_) | WavData::F32(_) => 4,
            WavData::F64(_) => 8,
        }
    }

    fn is_float(&self) -> bool {
        matches!(self, WavData::F32(_) | WavData::F64(_))
    }
}

/// `scipy.io.wavfile.write(file, rate, data)` to bytes; `channels` is the second dimension of `data` (1 for a vector).
///
/// # Errors
/// `ValueError` if the samples do not divide into whole frames, or the file would exceed 4 GiB.
pub fn write(rate: u32, channels: u16, data: &WavData) -> Result<Vec<u8>> {
    if channels == 0 || !data.len().is_multiple_of(usize::from(channels)) {
        return Err(value_error("the samples do not fill whole frames"));
    }
    let sb = data.sample_bytes();
    let block = usize::from(channels) * sb;
    let payload = data.bytes();
    let fmt_len: u32 = if data.is_float() { 18 } else { 16 };
    let total =
        4 + (8 + fmt_len as usize) + if data.is_float() { 12 } else { 0 } + 8 + payload.len();
    if total > u32::MAX as usize {
        return Err(value_error("Data exceeds wave file size limit"));
    }
    let mut out = Vec::with_capacity(total + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&fmt_len.to_le_bytes());
    out.extend_from_slice(&(if data.is_float() { 3u16 } else { 1 }).to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * block as u32).to_le_bytes());
    out.extend_from_slice(&(block as u16).to_le_bytes());
    out.extend_from_slice(&((sb * 8) as u16).to_le_bytes());
    if data.is_float() {
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(b"fact");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&((data.len() / usize::from(channels)) as u32).to_le_bytes());
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// `scipy.io.wavfile.read(file)` from bytes: the sample rate, the number of channels and the samples.
///
/// # Errors
/// `ValueError` for data that is not RIFF/WAVE, has no `fmt ` or `data` chunk, or has an unsupported format.
pub fn read(bytes: &[u8]) -> Result<(u32, u16, WavData)> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(value_error("File format is not RIFF/WAVE"));
    }
    let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    let u32_at =
        |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4) as usize;
        let body = pos + 8;
        match id {
            b"fmt " => {
                if body + 16 > bytes.len() {
                    return Err(value_error("truncated fmt chunk"));
                }
                fmt = Some((
                    u16_at(body),
                    u16_at(body + 2),
                    u32_at(body + 4),
                    u16_at(body + 14),
                ));
            }
            b"data" => {
                let (tag, ch, rate, bits) =
                    fmt.ok_or_else(|| value_error("No fmt chunk before data"))?;
                let end = (body + size).min(bytes.len());
                let raw = &bytes[body..end];
                let data = match (tag, bits) {
                    (1, 8) => WavData::U8(raw.to_vec()),
                    (1, 16) => WavData::I16(
                        raw.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| i16::from_le_bytes(*c))
                            .collect(),
                    ),
                    (1, 32) => WavData::I32(
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| i32::from_le_bytes(*c))
                            .collect(),
                    ),
                    (3, 32) => WavData::F32(
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect(),
                    ),
                    (3, 64) => WavData::F64(
                        raw.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| f64::from_le_bytes(*c))
                            .collect(),
                    ),
                    _ => {
                        return Err(value_error(format!(
                            "Unknown wave file format: tag {tag}, {bits} bits"
                        )));
                    }
                };
                return Ok((rate, ch, data));
            }
            _ => {}
        }
        pos = body + size + (size % 2);
    }
    Err(value_error("No data chunk found"))
}
