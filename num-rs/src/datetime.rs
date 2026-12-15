//! `datetime64` and `timedelta64`: dates, times and spans of time as integers in a unit, with NumPy's rules for
//! parsing, printing, converting between units, arithmetic, and business days.
//!
//! A [`DatetimeArray`] is an array of `i64` counts of its [`Unit`] since 1970-01-01 (`NaT` is `i64::MIN`); a
//! [`TimedeltaArray`] counts units of time. Multiples of a unit (`datetime64[5s]`) are not supported.

use std::cmp::Ordering;

use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;

/// "Not a Time".
pub const NAT: i64 = i64::MIN;

/// The units of `datetime64` and `timedelta64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unit {
    /// Years (`Y`).
    Year,
    /// Months (`M`).
    Month,
    /// Weeks (`W`).
    Week,
    /// Days (`D`).
    Day,
    /// Hours (`h`).
    Hour,
    /// Minutes (`m`).
    Minute,
    /// Seconds (`s`).
    Second,
    /// Milliseconds (`ms`).
    Milli,
    /// Microseconds (`us`).
    Micro,
    /// Nanoseconds (`ns`).
    Nano,
    /// Picoseconds (`ps`).
    Pico,
    /// Femtoseconds (`fs`).
    Femto,
    /// Attoseconds (`as`).
    Atto,
}

impl Unit {
    /// The code NumPy writes: `Y`, `M`, `W`, `D`, `h`, `m`, `s`, `ms`, `us`, `ns`, `ps`, `fs`, `as`.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Year => "Y",
            Self::Month => "M",
            Self::Week => "W",
            Self::Day => "D",
            Self::Hour => "h",
            Self::Minute => "m",
            Self::Second => "s",
            Self::Milli => "ms",
            Self::Micro => "us",
            Self::Nano => "ns",
            Self::Pico => "ps",
            Self::Femto => "fs",
            Self::Atto => "as",
        }
    }

    /// The unit with this code.
    ///
    /// # Errors
    /// `TypeError` for an unknown code.
    pub fn parse(code: &str) -> Result<Self> {
        Ok(match code {
            "Y" => Self::Year,
            "M" => Self::Month,
            "W" => Self::Week,
            "D" => Self::Day,
            "h" => Self::Hour,
            "m" => Self::Minute,
            "s" => Self::Second,
            "ms" => Self::Milli,
            "us" | "\u{3bc}s" => Self::Micro,
            "ns" => Self::Nano,
            "ps" => Self::Pico,
            "fs" => Self::Femto,
            "as" => Self::Atto,
            _ => {
                return Err(NumError::new(
                    ErrorKind::Type,
                    format!("Invalid datetime unit \"{code}\" in metadata"),
                ));
            }
        })
    }

    /// How many of the next finer unit make one of this (for the units of fixed length), as a count of the unit below.
    const fn per_day(self) -> Option<i128> {
        Some(match self {
            Self::Week => return None,
            Self::Day => 1,
            Self::Hour => 24,
            Self::Minute => 1_440,
            Self::Second => 86_400,
            Self::Milli => 86_400_000,
            Self::Micro => 86_400_000_000,
            Self::Nano => 86_400_000_000_000,
            Self::Pico => 86_400_000_000_000_000,
            Self::Femto => 86_400_000_000_000_000_000,
            Self::Atto => 86_400_000_000_000_000_000_000,
            Self::Year | Self::Month => return None,
        })
    }

    const fn is_calendar(self) -> bool {
        matches!(self, Self::Year | Self::Month)
    }
}

// ---- the calendar ----------------------------------------------------------------------------------------------------

/// Days from 1970-01-01 to the given civil date (proleptic Gregorian).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The civil date of a day count since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

const fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => 28 + i64::from(is_leap(y)),
    }
}

/// A count of `unit` since the epoch as days (floor) and the part of a day left over, in nanosecond-free integers.
fn to_days(value: i64, unit: Unit) -> (i64, i128) {
    match unit {
        Unit::Year => (days_from_civil(1970 + value, 1, 1), 0),
        Unit::Month => (
            days_from_civil(1970 + value.div_euclid(12), value.rem_euclid(12) + 1, 1),
            0,
        ),
        Unit::Week => (value * 7, 0),
        _ => {
            let per = unit.per_day().unwrap_or(1);
            let v = i128::from(value);
            (v.div_euclid(per) as i64, v.rem_euclid(per))
        }
    }
}

/// Converts a datetime count between units (a finer unit multiplies, a coarser one floors).
fn convert_datetime(value: i64, from: Unit, to: Unit) -> Result<i64> {
    if value == NAT || from == to {
        return Ok(value);
    }
    let overflow = || NumError::new(ErrorKind::Overflow, "Overflow when converting datetimes");
    match to {
        Unit::Year => {
            let (days, _) = to_days(value, from);
            let (y, _, _) = civil_from_days(days);
            Ok(y - 1970)
        }
        Unit::Month => {
            if from == Unit::Year {
                return Ok(value * 12);
            }
            let (days, _) = to_days(value, from);
            let (y, m, _) = civil_from_days(days);
            Ok((y - 1970) * 12 + m - 1)
        }
        Unit::Week => {
            let (days, _) = to_days(value, from);
            Ok(days.div_euclid(7))
        }
        _ => {
            let target = to.per_day().unwrap_or(1);
            let (days, rest) = if from.is_calendar() {
                to_days(value, from)
            } else if from == Unit::Week {
                (value * 7, 0)
            } else {
                (0, 0)
            };
            if from.is_calendar() || from == Unit::Week {
                return i64::try_from(i128::from(days) * target).map_err(|_| overflow());
            }
            let _ = rest;
            let source = from.per_day().unwrap_or(1);
            let v = i128::from(value);
            let out = if target >= source {
                v * (target / source)
            } else {
                v.div_euclid(source / target)
            };
            i64::try_from(out).map_err(|_| overflow())
        }
    }
}

/// The counts of `data` (in `from`, a unit of a day or finer) as counts of months or years, for a whole array at once, or `None`
/// if the units are not of that kind or a value is far from 1970 (more than about 2.9 million years).
fn calendar_counts(data: &[i64], from: Unit, to: Unit) -> Option<Vec<i64>> {
    if from.is_calendar() || from == Unit::Week || !to.is_calendar() {
        return None;
    }
    let year = to == Unit::Year;
    match from {
        Unit::Day => calendar_kernel::<1>(data, year),
        Unit::Hour => calendar_kernel::<24>(data, year),
        Unit::Minute => calendar_kernel::<1_440>(data, year),
        Unit::Second => calendar_kernel::<86_400>(data, year),
        Unit::Milli => calendar_kernel::<86_400_000>(data, year),
        Unit::Micro => calendar_kernel::<86_400_000_000>(data, year),
        Unit::Nano => calendar_kernel::<86_400_000_000_000>(data, year),
        _ => None,
    }
}

/// How many days before 1970-01-01 the shifted calendar of [`calendar_kernel`] starts (0000-03-01).
const CIVIL_SHIFT: i64 = 719_468;

/// [`calendar_counts`] for counts of `PER` to the day. The date comes from the 32-bit algorithm of Neri and Schneider (counting
/// from 0000-03-01, in which a year ends in February), which has no branch and no 64-bit division, so that the loop vectorises.
/// In it the month number runs from 3 (March) to 14 (February), and the months since 1970 are `(Y - 1970) * 12 + M - 1`
/// whichever year the January is counted to.
fn calendar_kernel<const PER: i64>(data: &[i64], year: bool) -> Option<Vec<i64>> {
    let shifted = |v: i64| v.div_euclid(PER).wrapping_add(CIVIL_SHIFT);
    // every day number from 0000-03-01 to about 2.9 million years after it (4 N + 3 must fit in 32 bits)
    let in_range = data.iter().fold(true, |ok, &v| {
        ok & ((v == NAT) | ((shifted(v) as u64) < 1 << 30))
    });
    if !in_range {
        return None;
    }
    Some(
        data.iter()
            .map(|&v| {
                let n = if v == NAT { 0 } else { shifted(v) as u32 };
                let n1 = 4 * n + 3;
                let (c, rest) = (n1 / 146_097, n1 % 146_097);
                let n2 = 4 * (rest / 4) + 3;
                let p2 = 2_939_745_u64 * u64::from(n2);
                let y = 100 * i64::from(c) + (p2 >> 32) as i64;
                let ny = ((p2 & 0xFFFF_FFFF) as u32 / 2_939_745) / 4;
                let m = i64::from((2_141 * ny + 197_913) >> 16);
                let out = if year {
                    y + i64::from(ny >= 306) - 1970
                } else {
                    (y - 1970) * 12 + m - 1
                };
                if v == NAT { NAT } else { out }
            })
            .collect(),
    )
}

/// Converts a timedelta count between units (month and year spans cannot become days or finer, nor the other way).
fn convert_timedelta(value: i64, from: Unit, to: Unit) -> Result<i64> {
    if value == NAT || from == to {
        return Ok(value);
    }
    let overflow = || NumError::new(ErrorKind::Overflow, "Overflow when converting timedeltas");
    match (from, to) {
        (Unit::Year, Unit::Month) => return value.checked_mul(12).ok_or_else(overflow),
        (Unit::Month, Unit::Year) => return Ok(value.div_euclid(12)),
        (a, b) if a.is_calendar() || b.is_calendar() => {
            return Err(NumError::new(
                ErrorKind::Type,
                format!(
                    "Cannot cast NumPy timedelta64 scalar from metadata [{}] to [{}] according to the rule 'same_kind'",
                    a.code(),
                    b.code()
                ),
            ));
        }
        _ => {}
    }
    let per = |u: Unit| {
        if u == Unit::Week {
            1
        } else {
            u.per_day().unwrap_or(1)
        }
    };
    // weeks are seven days
    let (num, den): (i128, i128) = {
        let f = if from == Unit::Week { 1 } else { per(from) };
        let t = if to == Unit::Week { 1 } else { per(to) };
        let (fw, tw) = (
            if from == Unit::Week { 7 } else { 1 },
            if to == Unit::Week { 7 } else { 1 },
        );
        // value * (t/f) in days-per-unit terms: value[from] days = value * fw / f ; in `to` units = days * t / tw
        (i128::from(fw) * t, f * i128::from(tw))
    };
    let v = i128::from(value) * num;
    i64::try_from(v.div_euclid(den)).map_err(|_| overflow())
}

/// `x / k` (toward zero) of every value, `NaT` staying `NaT`, for a `k` that is not zero: the high half of the product with
/// `u64::MAX / |k|` is the quotient of the magnitudes or one less, which the remainder tells.
fn divide_all(values: &[i64], k: i64) -> Vec<i64> {
    let d = k.unsigned_abs();
    let inverse = u64::MAX / d;
    values
        .iter()
        .map(|&x| {
            let n = x.unsigned_abs();
            let mut q = ((u128::from(n) * u128::from(inverse)) >> 64) as u64;
            q += u64::from(n - q * d >= d);
            let q = q as i64;
            let signed = if (x < 0) == (k < 0) {
                q
            } else {
                q.wrapping_neg()
            };
            if x == NAT { NAT } else { signed }
        })
        .collect()
}

fn finer(a: Unit, b: Unit) -> Unit {
    a.max(b)
}

// ---- parsing and printing --------------------------------------------------------------------------------------------

/// The unit a datetime string is written in, and its value in that unit.
fn parse_datetime(text: &str) -> Result<(i64, Unit)> {
    let bad = || NumError::value(format!("Error parsing datetime string \"{text}\""));
    let t = text.trim();
    if t == "NaT" {
        return Ok((NAT, Unit::Second));
    }
    let (date, time) = match t.split_once(['T', ' ']) {
        Some((d, rest)) => (d, Some(rest)),
        None => (t, None),
    };
    let mut parts = date.splitn(3, '-');
    let year: i64 = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
    let month = parts
        .next()
        .map(|m| m.parse::<i64>().map_err(|_| bad()))
        .transpose()?;
    let day = parts
        .next()
        .map(|d| d.parse::<i64>().map_err(|_| bad()))
        .transpose()?;
    if let Some(m) = month
        && !(1..=12).contains(&m)
    {
        return Err(NumError::value(format!(
            "Month out of range in datetime string \"{text}\""
        )));
    }
    if let (Some(m), Some(d)) = (month, day)
        && (d < 1 || d > days_in_month(year, m))
    {
        return Err(NumError::value(format!(
            "Day out of range in datetime string \"{text}\""
        )));
    }
    let Some(time) = time else {
        return Ok(match (month, day) {
            (None, _) => (year - 1970, Unit::Year),
            (Some(m), None) => ((year - 1970) * 12 + m - 1, Unit::Month),
            (Some(m), Some(d)) => (days_from_civil(year, m, d), Unit::Day),
        });
    };
    let (m, d) = (month.ok_or_else(bad)?, day.ok_or_else(bad)?);
    let days = days_from_civil(year, m, d);
    let (clock, fraction) = match time.split_once('.') {
        Some((c, f)) => (c, Some(f)),
        None => (time, None),
    };
    let mut fields = clock.splitn(3, ':');
    let hour: i64 = fields.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
    let minute = fields
        .next()
        .map(|v| v.parse::<i64>().map_err(|_| bad()))
        .transpose()?;
    let second = fields
        .next()
        .map(|v| v.parse::<i64>().map_err(|_| bad()))
        .transpose()?;
    if !(0..24).contains(&hour)
        || minute.is_some_and(|v| !(0..60).contains(&v))
        || second.is_some_and(|v| !(0..61).contains(&v))
    {
        return Err(NumError::value(format!(
            "Hour, minute or second out of range in datetime string \"{text}\""
        )));
    }
    let base_minutes = days * 1_440 + hour * 60 + minute.unwrap_or(0);
    match (minute, second, fraction) {
        (None, _, _) => Ok((days * 24 + hour, Unit::Hour)),
        (Some(_), None, _) => Ok((base_minutes, Unit::Minute)),
        (Some(_), Some(s), None) => Ok((base_minutes * 60 + s, Unit::Second)),
        (Some(_), Some(s), Some(f)) => {
            let digits = f.len();
            let unit = match digits {
                1..=3 => Unit::Milli,
                4..=6 => Unit::Micro,
                7..=9 => Unit::Nano,
                10..=12 => Unit::Pico,
                13..=15 => Unit::Femto,
                16..=18 => Unit::Atto,
                _ => return Err(bad()),
            };
            let width = match unit {
                Unit::Milli => 3,
                Unit::Micro => 6,
                Unit::Nano => 9,
                Unit::Pico => 12,
                Unit::Femto => 15,
                _ => 18,
            };
            let padded = format!("{f:0<width$}");
            let frac: i128 = padded.parse().map_err(|_| bad())?;
            let scale = 10_i128.pow(u32::try_from(width).unwrap_or(0));
            let whole = i128::from(base_minutes * 60 + s) * scale + frac;
            Ok((i64::try_from(whole).map_err(|_| bad())?, unit))
        }
    }
}

fn format_datetime(value: i64, unit: Unit) -> String {
    if value == NAT {
        return "NaT".to_string();
    }
    let (days, rest) = to_days(value, unit);
    let (y, m, d) = civil_from_days(days);
    let ymd = format!("{y:04}-{m:02}-{d:02}");
    match unit {
        Unit::Year => format!("{y:04}"),
        Unit::Month => format!("{y:04}-{m:02}"),
        Unit::Week | Unit::Day => ymd,
        _ => {
            let per = unit.per_day().unwrap_or(1);
            let per_hour = per / 24;
            let per_minute = per / 1_440;
            let per_second = per / 86_400;
            let hour = rest / per_hour;
            let minute = (rest % per_hour) / per_minute.max(1);
            let second = if per_second > 0 {
                (rest % per_minute.max(1)) / per_second
            } else {
                0
            };
            let sub = if per_second > 0 { rest % per_second } else { 0 };
            match unit {
                Unit::Hour => format!("{ymd}T{hour:02}"),
                Unit::Minute => format!("{ymd}T{hour:02}:{minute:02}"),
                Unit::Second => format!("{ymd}T{hour:02}:{minute:02}:{second:02}"),
                _ => {
                    let width = match unit {
                        Unit::Milli => 3,
                        Unit::Micro => 6,
                        Unit::Nano => 9,
                        Unit::Pico => 12,
                        Unit::Femto => 15,
                        _ => 18,
                    };
                    format!("{ymd}T{hour:02}:{minute:02}:{second:02}.{sub:0width$}")
                }
            }
        }
    }
}

// ---- datetime arrays -------------------------------------------------------------------------------------------------

/// An array of `datetime64` in one unit.
#[derive(Clone, Debug, PartialEq)]
pub struct DatetimeArray {
    values: NdArray<i64>,
    unit: Unit,
}

/// An array of `timedelta64` in one unit.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedeltaArray {
    values: NdArray<i64>,
    unit: Unit,
}

/// `numpy.datetime64(strings, unit)`: dates parsed from ISO 8601 text (`NaT` is not a time). With `unit` None the unit is the
/// finest the strings need.
///
/// # Errors
/// `ValueError` for text that is not a date, `TypeError` for an unknown unit.
pub fn datetime64(items: &[&str], unit: Option<Unit>) -> Result<DatetimeArray> {
    let parsed = items
        .iter()
        .map(|s| parse_datetime(s))
        .collect::<Result<Vec<_>>>()?;
    let target = unit.unwrap_or_else(|| {
        parsed
            .iter()
            .filter(|(v, _)| *v != NAT)
            .map(|&(_, u)| u)
            .max()
            .unwrap_or(Unit::Second)
    });
    let values = parsed
        .iter()
        .map(|&(v, u)| convert_datetime(v, u, target))
        .collect::<Result<Vec<_>>>()?;
    Ok(DatetimeArray {
        values: NdArray::from_values(values),
        unit: target,
    })
}

/// `numpy.timedelta64(values, unit)`.
#[must_use]
pub fn timedelta64(values: &[i64], unit: Unit) -> TimedeltaArray {
    TimedeltaArray {
        values: NdArray::from_values(values.to_vec()),
        unit,
    }
}

/// `numpy.isnat(x)`: where a datetime is `NaT`.
#[must_use]
pub fn isnat(x: &DatetimeArray) -> NdArray<bool> {
    x.values.map(|&v| v == NAT)
}

/// `numpy.isnat` of timedeltas.
#[must_use]
pub fn isnat_timedelta(x: &TimedeltaArray) -> NdArray<bool> {
    x.values.map(|&v| v == NAT)
}

/// `numpy.datetime_as_string(arr, unit)`: ISO 8601 text of each date, to `unit` if given.
///
/// # Errors
/// `TypeError` if `unit` is coarser than the dates hold.
pub fn datetime_as_string(arr: &DatetimeArray, unit: Option<Unit>) -> Result<NdArray<String>> {
    arr.datetime_as_string(unit)
}

/// `numpy.datetime_data(dtype)`: the unit and the count of a datetime dtype.
#[must_use]
pub fn datetime_data(unit: Unit) -> (&'static str, u32) {
    (unit.code(), 1)
}

impl DatetimeArray {
    /// The unit.
    #[must_use]
    pub const fn unit(&self) -> Unit {
        self.unit
    }

    /// The counts of the unit since 1970-01-01 (`i64::MIN` for `NaT`): `a.astype(np.int64)`.
    #[must_use]
    pub fn as_i64(&self) -> &NdArray<i64> {
        &self.values
    }

    /// `a.astype('datetime64[unit]')`.
    ///
    /// # Errors
    /// `OverflowError` if a value does not fit.
    pub fn astype(&self, unit: Unit) -> Result<Self> {
        if unit == self.unit {
            // the same unit: a copy
            return Ok(Self {
                values: NdArray::from_vec(self.values.to_vec(), self.values.shape())?,
                unit,
            });
        }
        if let Some(data) = calendar_counts(&self.values.c_data(), self.unit, unit) {
            return Ok(Self {
                values: NdArray::from_vec(data, self.values.shape())?,
                unit,
            });
        }
        let data = self
            .values
            .c_data()
            .iter()
            .map(|&v| convert_datetime(v, self.unit, unit))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            values: NdArray::from_vec(data, self.values.shape())?,
            unit,
        })
    }

    /// `str(a)` of each element.
    #[must_use]
    pub fn to_strings(&self) -> NdArray<String> {
        self.values.map(|&v| format_datetime(v, self.unit))
    }

    /// `numpy.datetime_as_string(arr, unit)`: the dates as ISO 8601 text, in `unit` (or the array's own).
    ///
    /// # Errors
    /// `TypeError` if the unit is coarser than the data (casting `same_kind` does not truncate).
    pub fn datetime_as_string(&self, unit: Option<Unit>) -> Result<NdArray<String>> {
        match unit {
            None => Ok(self.to_strings()),
            Some(u) if u >= self.unit => Ok(self.astype(u)?.to_strings()),
            Some(u) => Err(NumError::new(
                ErrorKind::Type,
                format!(
                    "Cannot create a datetime string as units '{}' from a NumPy datetime with units '{}' according to the rule 'same_kind'",
                    u.code(),
                    self.unit.code()
                ),
            )),
        }
    }

    fn zip(&self, other: &Self, f: impl Fn(i64, i64) -> bool) -> Result<NdArray<bool>> {
        let unit = finer(self.unit, other.unit);
        let (a, b) = (self.astype(unit)?, other.astype(unit)?);
        a.values
            .zip_with(&b.values, |&x, &y| x != NAT && y != NAT && f(x, y))
    }

    /// `a == b` (a `NaT` equals nothing).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn equal(&self, other: &Self) -> Result<NdArray<bool>> {
        self.zip(other, |x, y| x == y)
    }

    /// `a < b`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn less(&self, other: &Self) -> Result<NdArray<bool>> {
        self.zip(other, |x, y| x < y)
    }

    /// `a - b`: the time between two dates, in the finer unit.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for a month or year unit mixed with another.
    pub fn sub(&self, other: &Self) -> Result<TimedeltaArray> {
        let unit = finer(self.unit, other.unit);
        let (a, b) = (self.astype(unit)?, other.astype(unit)?);
        let values =
            a.values.zip_with(
                &b.values,
                |&x, &y| if x == NAT || y == NAT { NAT } else { x - y },
            )?;
        Ok(TimedeltaArray { values, unit })
    }

    /// `a + d`: the dates moved by timedeltas.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn add(&self, d: &TimedeltaArray) -> Result<Self> {
        self.shifted(d, 1)
    }

    /// `a - d`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn sub_timedelta(&self, d: &TimedeltaArray) -> Result<Self> {
        self.shifted(d, -1)
    }

    fn shifted(&self, d: &TimedeltaArray, sign: i64) -> Result<Self> {
        let unit = finer(self.unit, d.unit);
        let (a, b);
        let av = if self.unit == unit {
            &self.values
        } else {
            a = self.astype(unit)?;
            &a.values
        };
        let dv = if d.unit == unit {
            &d.values
        } else {
            b = d.astype(unit)?;
            &b.values
        };
        let values = av.zip_with(dv, |&x, &y| {
            if x == NAT || y == NAT {
                NAT
            } else {
                x + sign * y
            }
        })?;
        Ok(Self { values, unit })
    }
}

impl TimedeltaArray {
    /// The unit.
    #[must_use]
    pub const fn unit(&self) -> Unit {
        self.unit
    }

    /// The counts of the unit (`i64::MIN` for `NaT`).
    #[must_use]
    pub fn as_i64(&self) -> &NdArray<i64> {
        &self.values
    }

    /// `a.astype('timedelta64[unit]')`.
    ///
    /// # Errors
    /// `TypeError` between month or year units and day or finer ones.
    pub fn astype(&self, unit: Unit) -> Result<Self> {
        if unit == self.unit {
            // the same unit: a copy
            return Ok(Self {
                values: NdArray::from_vec(self.values.to_vec(), self.values.shape())?,
                unit,
            });
        }
        let data = self
            .values
            .to_vec()
            .iter()
            .map(|&v| convert_timedelta(v, self.unit, unit))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            values: NdArray::from_vec(data, self.values.shape())?,
            unit,
        })
    }

    /// `str(a)` of each element: `5 days` style as NumPy prints (`5 days`, `3 hours`, `NaT`).
    #[must_use]
    pub fn to_strings(&self) -> NdArray<String> {
        let name = match self.unit {
            Unit::Year => "years",
            Unit::Month => "months",
            Unit::Week => "weeks",
            Unit::Day => "days",
            Unit::Hour => "hours",
            Unit::Minute => "minutes",
            Unit::Second => "seconds",
            Unit::Milli => "milliseconds",
            Unit::Micro => "microseconds",
            Unit::Nano => "nanoseconds",
            Unit::Pico => "picoseconds",
            Unit::Femto => "femtoseconds",
            Unit::Atto => "attoseconds",
        };
        self.values.map(|&v| {
            if v == NAT {
                "NaT".to_string()
            } else {
                format!("{v} {name}")
            }
        })
    }

    fn pair(&self, other: &Self) -> Result<(Self, Self)> {
        let unit = if self.unit.is_calendar() == other.unit.is_calendar() {
            finer(self.unit, other.unit)
        } else {
            return Err(NumError::new(
                ErrorKind::Type,
                "Cannot get a common metadata divisor for NumPy datetime metadata",
            ));
        };
        Ok((self.astype(unit)?, other.astype(unit)?))
    }

    /// `a + b`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn add(&self, other: &Self) -> Result<Self> {
        let (a, b) = self.pair(other)?;
        let values =
            a.values.zip_with(
                &b.values,
                |&x, &y| if x == NAT || y == NAT { NAT } else { x + y },
            )?;
        Ok(Self {
            values,
            unit: a.unit,
        })
    }

    /// `a - b`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        let (a, b) = self.pair(other)?;
        let values =
            a.values.zip_with(
                &b.values,
                |&x, &y| if x == NAT || y == NAT { NAT } else { x - y },
            )?;
        Ok(Self {
            values,
            unit: a.unit,
        })
    }

    /// `a * n`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn multiply(&self, n: &NdArray<i64>) -> Result<Self> {
        let values = self
            .values
            .zip_with(n, |&x, &k| if x == NAT { NAT } else { x * k })?;
        Ok(Self {
            values,
            unit: self.unit,
        })
    }

    /// `a // n`: division by integers, truncated toward zero as NumPy does.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn floor_divide(&self, n: &NdArray<i64>) -> Result<Self> {
        // one divisor for all (the usual case) is turned into a multiplication once, instead of a division an element
        let one = (n.size() == 1 && n.ndim() <= self.values.ndim())
            .then(|| n.c_data()[0])
            .filter(|&k| k != 0);
        let values = if let Some(k) = one {
            let quotients = divide_all(&self.values.c_data(), k);
            NdArray::from_vec(quotients, self.values.shape())?
        } else {
            self.values
                .zip_with(n, |&x, &k| if x == NAT || k == 0 { NAT } else { x / k })?
        };
        Ok(Self {
            values,
            unit: self.unit,
        })
    }

    /// `a / b` for two timedeltas: the ratio, as floats (NaN for `NaT` or division by zero).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn divide(&self, other: &Self) -> Result<NdArray<f64>> {
        let (a, b) = self.pair(other)?;
        a.values.zip_with(&b.values, |&x, &y| {
            if x == NAT || y == NAT {
                f64::NAN
            } else {
                x as f64 / y as f64
            }
        })
    }

    /// `numpy.abs(a)`.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            values: self.values.map(|&v| if v == NAT { NAT } else { v.abs() }),
            unit: self.unit,
        }
    }

    /// `a < b`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn less(&self, other: &Self) -> Result<NdArray<bool>> {
        let (a, b) = self.pair(other)?;
        a.values
            .zip_with(&b.values, |&x, &y| x != NAT && y != NAT && x < y)
    }

    /// `a == b`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast, `TypeError` for incompatible units.
    pub fn equal(&self, other: &Self) -> Result<NdArray<bool>> {
        let (a, b) = self.pair(other)?;
        a.values
            .zip_with(&b.values, |&x, &y| x != NAT && y != NAT && x == y)
    }
}

/// `numpy.arange(start, stop, step)` of datetimes: `start, start + step, ...` below `stop`.
///
/// # Errors
/// `ValueError` for a zero step.
pub fn arange_datetime(start: &str, stop: &str, step: i64, unit: Unit) -> Result<DatetimeArray> {
    if step == 0 {
        return Err(NumError::value("Maximum allowed size exceeded"));
    }
    let (s0, u0) = parse_datetime(start)?;
    let (s1, u1) = parse_datetime(stop)?;
    let (a, b) = (
        convert_datetime(s0, u0, unit)?,
        convert_datetime(s1, u1, unit)?,
    );
    let mut out = Vec::new();
    let mut v = a;
    while (step > 0 && v < b) || (step < 0 && v > b) {
        out.push(v);
        v += step;
    }
    Ok(DatetimeArray {
        values: NdArray::from_values(out),
        unit,
    })
}

// ---- business days ---------------------------------------------------------------------------------------------------

/// `numpy.busdaycalendar(weekmask, holidays)`: which days of the week are business days, and the holidays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusDayCalendar {
    /// Monday first.
    weekmask: [bool; 7],
    /// Sorted, distinct days since the epoch.
    holidays: Vec<i64>,
}

/// Parses a weekmask: `"1111100"` or day names (`"Mon Tue Wed Thu Fri"`).
fn parse_weekmask(mask: &str) -> Result<[bool; 7]> {
    let m = mask.trim();
    if m.len() == 7 && m.chars().all(|c| c == '0' || c == '1') {
        let mut out = [false; 7];
        for (slot, c) in out.iter_mut().zip(m.chars()) {
            *slot = c == '1';
        }
        return Ok(out);
    }
    let mut out = [false; 7];
    for name in m.split_whitespace() {
        let i = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            .iter()
            .position(|d| *d == name)
            .ok_or_else(|| {
                NumError::value(format!("Invalid business day weekmask string: {mask}"))
            })?;
        out[i] = true;
    }
    Ok(out)
}

impl BusDayCalendar {
    /// `busdaycalendar(weekmask, holidays)` (`weekmask` default `"1111100"`).
    ///
    /// # Errors
    /// `ValueError` for an invalid weekmask or holiday text, or a weekmask with no business day.
    pub fn new(weekmask: Option<&str>, holidays: &[&str]) -> Result<Self> {
        let weekmask = parse_weekmask(weekmask.unwrap_or("1111100"))?;
        if !weekmask.iter().any(|&b| b) {
            return Err(NumError::value(
                "a business day weekmask must have at least one business day",
            ));
        }
        let mut days: Vec<i64> = holidays
            .iter()
            .map(|h| parse_datetime(h).and_then(|(v, u)| convert_datetime(v, u, Unit::Day)))
            .collect::<Result<_>>()?;
        days.retain(|&d| d != NAT);
        days.sort_unstable();
        days.dedup();
        // NumPy keeps only the holidays that fall on business days
        days.retain(|&d| weekmask[usize::try_from((d + 3).rem_euclid(7)).unwrap_or(0)]);
        Ok(Self {
            weekmask,
            holidays: days,
        })
    }

    /// `calendar.weekmask`: Monday first.
    #[must_use]
    pub const fn weekmask(&self) -> [bool; 7] {
        self.weekmask
    }

    /// `calendar.holidays`: the holidays that are on business days, sorted, as dates.
    #[must_use]
    pub fn holidays(&self) -> DatetimeArray {
        DatetimeArray {
            values: NdArray::from_values(self.holidays.clone()),
            unit: Unit::Day,
        }
    }

    fn is_business(&self, day: i64) -> bool {
        self.weekmask[usize::try_from((day + 3).rem_euclid(7)).unwrap_or(0)]
            && self.holidays.binary_search(&day).is_err()
    }
}

fn days_of(a: &DatetimeArray) -> Result<NdArray<i64>> {
    Ok(a.astype(Unit::Day)?.values)
}

/// `numpy.is_busday(dates, weekmask, holidays)`.
///
/// # Errors
/// `ValueError` as for [`BusDayCalendar::new`].
pub fn is_busday(dates: &DatetimeArray, cal: &BusDayCalendar) -> Result<NdArray<bool>> {
    Ok(days_of(dates)?.map(|&d| d != NAT && cal.is_business(d)))
}

/// `numpy.busday_count(begindates, enddates, ...)`: business days in `[begin, end)` (negative if `end < begin`).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn busday_count(
    begin: &DatetimeArray,
    end: &DatetimeArray,
    cal: &BusDayCalendar,
) -> Result<NdArray<i64>> {
    days_of(begin)?.zip_with(&days_of(end)?, |&a, &b| {
        if a == NAT || b == NAT {
            return 0;
        }
        let count = |from: i64, to: i64| (from..to).filter(|&d| cal.is_business(d)).count() as i64;
        if a <= b { count(a, b) } else { -count(b, a) }
    })
}

/// How `busday_offset` moves a date that is not a business day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roll {
    /// An error.
    Raise,
    /// `NaT`.
    Nat,
    /// The next business day (`forward`, `following`).
    Forward,
    /// The previous business day (`backward`, `preceding`).
    Backward,
    /// The next business day, unless that is in the next month, then the previous one.
    ModifiedFollowing,
    /// The previous business day, unless that is in the previous month, then the next one.
    ModifiedPreceding,
}

impl Roll {
    /// The roll with this NumPy name.
    ///
    /// # Errors
    /// `ValueError` for an unknown name.
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "raise" => Self::Raise,
            "nat" => Self::Nat,
            "forward" | "following" => Self::Forward,
            "backward" | "preceding" => Self::Backward,
            "modifiedfollowing" => Self::ModifiedFollowing,
            "modifiedpreceding" => Self::ModifiedPreceding,
            _ => {
                return Err(NumError::value(format!(
                    "Invalid business day roll parameter \"{name}\""
                )));
            }
        })
    }
}

/// `numpy.busday_offset(dates, offsets, roll, ...)`: the date `offsets` business days away.
///
/// # Errors
/// `ValueError` for a date that is not a business day with `Roll::Raise`, or shapes that do not broadcast.
pub fn busday_offset(
    dates: &DatetimeArray,
    offsets: &NdArray<i64>,
    roll: Roll,
    cal: &BusDayCalendar,
) -> Result<DatetimeArray> {
    let days = days_of(dates)?;
    let out = days.zip_with(offsets, |&d, &k| {
        if d == NAT {
            return Ok(NAT);
        }
        let mut day = d;
        if !cal.is_business(day) {
            let step_to = |dir: i64, from: i64| {
                let mut x = from;
                while !cal.is_business(x) {
                    x += dir;
                }
                x
            };
            day = match roll {
                Roll::Raise => {
                    return Err(NumError::value("Non-business day date in busday_offset"));
                }
                Roll::Nat => return Ok(NAT),
                Roll::Forward => step_to(1, day),
                Roll::Backward => step_to(-1, day),
                Roll::ModifiedFollowing => {
                    let f = step_to(1, day);
                    if civil_from_days(f).1 != civil_from_days(day).1 {
                        step_to(-1, day)
                    } else {
                        f
                    }
                }
                Roll::ModifiedPreceding => {
                    let b = step_to(-1, day);
                    if civil_from_days(b).1 != civil_from_days(day).1 {
                        step_to(1, day)
                    } else {
                        b
                    }
                }
            };
        }
        let mut left = k.abs();
        let dir = if k >= 0 { 1 } else { -1 };
        while left > 0 {
            day += dir;
            if cal.is_business(day) {
                left -= 1;
            }
        }
        Ok(day)
    })?;
    let values = out.to_vec().into_iter().collect::<Result<Vec<_>>>()?;
    Ok(DatetimeArray {
        values: NdArray::from_vec(values, out.shape())?,
        unit: Unit::Day,
    })
}

impl PartialOrd for DatetimeArray {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let unit = finer(self.unit, other.unit);
        let (a, b) = (self.astype(unit).ok()?, other.astype(unit).ok()?);
        a.values.to_vec().partial_cmp(&b.values.to_vec())
    }
}

#[cfg(test)]
mod calendar_tests {
    use super::*;

    const UNITS: [Unit; 7] = [
        Unit::Day,
        Unit::Hour,
        Unit::Minute,
        Unit::Second,
        Unit::Milli,
        Unit::Micro,
        Unit::Nano,
    ];

    fn per_day(u: Unit) -> i64 {
        i64::try_from(u.per_day().unwrap()).unwrap()
    }

    fn check(data: &[i64], from: Unit) {
        for to in [Unit::Month, Unit::Year] {
            let want: Vec<i64> = data
                .iter()
                .map(|&v| convert_datetime(v, from, to).unwrap())
                .collect();
            if let Some(got) = calendar_counts(data, from, to) {
                assert_eq!(got, want, "{from:?} to {to:?}, {} values", data.len());
            } else {
                // only a value far from 1970 may be refused
                assert!(data.iter().any(|&v| {
                    v != NAT
                        && !((-CIVIL_SHIFT..(1 << 30) - CIVIL_SHIFT)
                            .contains(&v.div_euclid(per_day(from))))
                }));
            }
        }
    }

    #[test]
    fn every_day_from_the_start_of_the_calendar_matches_the_slow_conversion() {
        let days: Vec<i64> = (-CIVIL_SHIFT - 3..800_000).collect();
        check(&days, Unit::Day);
        // the same days at finer units, at several times of the day
        for &u in &UNITS[1..] {
            let p = per_day(u);
            let v: Vec<i64> = (-800_000_i64..800_000)
                .step_by(7)
                .map(|d| d.saturating_mul(p).saturating_add(p / 3))
                .filter(|&x| x != NAT)
                .collect();
            check(&v, u);
            let edge: Vec<i64> = (-800_000_i64..800_000)
                .step_by(11)
                .flat_map(|d| [d.saturating_mul(p), d.saturating_mul(p).saturating_sub(1)])
                .filter(|&x| x != NAT)
                .collect();
            check(&edge, u);
        }
    }

    #[test]
    fn the_edges_of_the_range_nat_and_far_dates() {
        let limit = (1_i64 << 30) - CIVIL_SHIFT;
        let v = [
            NAT,
            0,
            -CIVIL_SHIFT,
            -CIVIL_SHIFT - 1,
            limit - 1,
            limit,
            59,
            60,
            -1,
            4_000_000_000_000,
            -4_000_000_000_000,
        ];
        check(&v, Unit::Day);
        check(&[NAT; 5], Unit::Day);
        check(&[NAT, 0, 1_000_000_000_000_000_000], Unit::Nano);
        // inside the range the fast path is taken
        assert!(
            calendar_counts(
                &[NAT, 0, -CIVIL_SHIFT, limit - 1, 59],
                Unit::Day,
                Unit::Month
            )
            .is_some()
        );
        assert!(calendar_counts(&[limit], Unit::Day, Unit::Month).is_none());
        // a unit the kernel does not take
        assert!(calendar_counts(&[1], Unit::Week, Unit::Month).is_none());
        assert!(calendar_counts(&[1], Unit::Month, Unit::Year).is_none());
        assert!(calendar_counts(&[1], Unit::Day, Unit::Hour).is_none());
    }

    #[test]
    fn lengths_up_to_a_block_and_beyond() {
        for n in (0..=257).chain([1000, 4097]) {
            let v: Vec<i64> = (0..n as i64)
                .map(|i| {
                    if i % 17 == 5 {
                        NAT
                    } else {
                        (i * 7919) % 90_000 - 20_000
                    }
                })
                .collect();
            check(&v, Unit::Day);
        }
    }

    #[test]
    fn astype_to_months_and_the_same_unit() {
        let a = arange_datetime("1969-12-25", "1970-03-05", 1, Unit::Day).unwrap();
        let months = a.astype(Unit::Month).unwrap().as_i64().to_vec();
        assert_eq!(months[0], -1);
        assert_eq!(months.iter().filter(|&&m| m == 0).count(), 31);
        assert_eq!(months.iter().filter(|&&m| m == -1).count(), 7);
        let back = a.astype(Unit::Day).unwrap();
        assert_eq!(back.as_i64().to_vec(), a.as_i64().to_vec());
        let empty = arange_datetime("1970-01-01", "1970-01-01", 1, Unit::Day).unwrap();
        assert_eq!(empty.astype(Unit::Year).unwrap().as_i64().size(), 0);
    }
}

#[cfg(test)]
mod division_tests {
    use super::*;

    #[test]
    fn division_by_one_divisor_is_the_division() {
        let edges = [
            0,
            1,
            2,
            6,
            7,
            8,
            1 << 32,
            i64::MAX - 1,
            i64::MAX,
            123_456_789_012_345,
        ];
        let values: Vec<i64> = edges.iter().flat_map(|&v| [v, -v]).chain([NAT]).collect();
        for k in [
            1,
            -1,
            2,
            -3,
            7,
            1000,
            1 << 40,
            i64::MAX,
            i64::MIN,
            -i64::MAX,
        ] {
            let want: Vec<i64> = values
                .iter()
                .map(|&x| if x == NAT { NAT } else { x / k })
                .collect();
            assert_eq!(divide_all(&values, k), want, "{k}");
        }
        assert!(divide_all(&[], 3).is_empty());
    }
}
