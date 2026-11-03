//! `datetime` against NumPy: the cases of `tests/golden/cases/datetime.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::datetime::*;
use num_rs::prelude::*;
use python_array::prelude::PyRepr;

pub type Case = (&'static str, Box<dyn Fn() -> String>);

/// `tolist()` of an array, as Python prints it.
fn rep<T: PyRepr + Clone>(a: &NdArray<T>) -> String {
    fn level<T: PyRepr>(shape: &[usize], data: &[T], at: &mut usize) -> String {
        match shape {
            [] => {
                *at += 1;
                data[*at - 1].py_repr()
            }
            [n, rest @ ..] => {
                let items: Vec<String> = (0..*n).map(|_| level(rest, data, at)).collect();
                format!("[{}]", items.join(", "))
            }
        }
    }
    level(a.shape(), &a.to_vec(), &mut 0)
}

fn arr<T: PyRepr + Clone>(r: Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

fn name<T>(r: Result<T>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |_| "no error".into())
}

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

fn arr_s(r: Result<DatetimeArray>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |a| rep(&a.datetime_as_string(None).unwrap()),
    )
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "dt_parse_2020",
            Box::new(|| {
                let a = datetime64(&["2020"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02",
            Box::new(|| {
                let a = datetime64(&["2020-02"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29",
            Box::new(|| {
                let a = datetime64(&["2020-02-29"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29T13",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29T13:45",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29T13:45:30",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29T13:45:30.5",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.5"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29T13:45:30.123456",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2020-02-29T13:45:30.123456789",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456789"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_1969-12-31",
            Box::new(|| {
                let a = datetime64(&["1969-12-31"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_1900-03-01",
            Box::new(|| {
                let a = datetime64(&["1900-03-01"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_1970-01-01",
            Box::new(|| {
                let a = datetime64(&["1970-01-01"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_2262-04-11",
            Box::new(|| {
                let a = datetime64(&["2262-04-11"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_Y",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Year)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_Y",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Year)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_M",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Month)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_M",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Month)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_W",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Week)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_W",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Week)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_D",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Day)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_D",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Day)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_h",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Hour)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_h",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Hour)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_m",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Minute)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_m",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Minute)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_s",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Second)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_s",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Second)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_ms",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Milli)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_ms",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Milli)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_us",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Micro)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_us",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Micro)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_astype_ns",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30.123456"], Some(Unit::Micro))
                    .unwrap()
                    .astype(Unit::Nano)
                    .unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_astype_negative_ns",
            Box::new(|| {
                let a = datetime64(&["1969-07-20T20:17:40.500"], Some(Unit::Milli))
                    .unwrap()
                    .astype(Unit::Nano)
                    .unwrap();
                format!("{:?}", a.as_i64().to_vec())
            }),
        ),
        (
            "dt_parse_unit_given",
            Box::new(|| {
                let a = datetime64(&["2020-02-29"], Some(Unit::Hour)).unwrap();
                format!(
                    "[{:?}, {}]",
                    a.as_i64().to_vec(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_parse_mixed",
            Box::new(|| {
                let a = datetime64(&["2020-02-29", "2020-02-29T13:45"], None).unwrap();
                format!(
                    "['datetime64[{}]', {:?}]",
                    a.unit().code(),
                    a.as_i64().to_vec()
                )
            }),
        ),
        (
            "dt_parse_bad_2020-13",
            Box::new(|| name(datetime64(&["2020-13"], None))),
        ),
        (
            "dt_parse_bad_2021-02-29",
            Box::new(|| name(datetime64(&["2021-02-29"], None))),
        ),
        (
            "dt_parse_bad_2020-02-30",
            Box::new(|| name(datetime64(&["2020-02-30"], None))),
        ),
        (
            "dt_parse_bad_2020-1-1x",
            Box::new(|| name(datetime64(&["2020-1-1x"], None))),
        ),
        (
            "dt_parse_bad_hello",
            Box::new(|| name(datetime64(&["hello"], None))),
        ),
        (
            "dt_parse_bad_2020-02-29T25",
            Box::new(|| name(datetime64(&["2020-02-29T25"], None))),
        ),
        (
            "dt_as_string_unit",
            Box::new(|| {
                let a = datetime64(&["2020-02-29T13:45:30"], Some(Unit::Second)).unwrap();
                format!(
                    "[{}]",
                    [Unit::Second, Unit::Milli, Unit::Nano]
                        .iter()
                        .map(|u| rep(&a.datetime_as_string(Some(*u)).unwrap()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "dt_data",
            Box::new(|| {
                format!(
                    "[{}]",
                    [
                        Unit::Year,
                        Unit::Month,
                        Unit::Week,
                        Unit::Day,
                        Unit::Hour,
                        Unit::Minute,
                        Unit::Second,
                        Unit::Milli,
                        Unit::Micro,
                        Unit::Nano,
                        Unit::Pico,
                        Unit::Femto,
                        Unit::Atto
                    ]
                    .iter()
                    .map(|u| {
                        let (c, n) = datetime_data(*u);
                        format!("['{c}', {n}]")
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "dt_isnat",
            Box::new(|| {
                rep(&isnat(
                    &datetime64(&["2020-01-01", "NaT"], Some(Unit::Day)).unwrap(),
                ))
            }),
        ),
        (
            "dt_sub",
            Box::new(|| {
                let a = datetime64(&["2020-03-15"], Some(Unit::Day))
                    .unwrap()
                    .sub(&datetime64(&["2019-12-31T12:00"], Some(Unit::Minute)).unwrap())
                    .unwrap();
                format!(
                    "['timedelta64[{}]', {:?}, {}]",
                    a.unit().code(),
                    a.as_i64().to_vec(),
                    rep(&a.to_strings())
                )
            }),
        ),
        (
            "dt_add_td",
            Box::new(|| {
                let a = datetime64(&["2020-02-28"], Some(Unit::Day))
                    .unwrap()
                    .add(&timedelta64(&[3], Unit::Hour))
                    .unwrap();
                format!(
                    "['datetime64[{}]', {}]",
                    a.unit().code(),
                    rep(&a.datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "dt_sub_td",
            Box::new(|| {
                rep(&datetime64(&["2020-03-01"], Some(Unit::Day))
                    .unwrap()
                    .sub_timedelta(&timedelta64(&[1], Unit::Day))
                    .unwrap()
                    .datetime_as_string(None)
                    .unwrap())
            }),
        ),
        (
            "dt_add_month",
            Box::new(|| {
                rep(&datetime64(&["2020-01-31"], Some(Unit::Day))
                    .unwrap()
                    .astype(Unit::Month)
                    .unwrap()
                    .add(&timedelta64(&[1], Unit::Month))
                    .unwrap()
                    .datetime_as_string(None)
                    .unwrap())
            }),
        ),
        (
            "dt_compare",
            Box::new(|| {
                let a = datetime64(&["2020-01-01", "2020-01-02", "NaT"], Some(Unit::Day)).unwrap();
                let b = datetime64(
                    &["2020-01-01T00:00", "2020-01-01T23:00", "2020-01-01"],
                    Some(Unit::Minute),
                )
                .unwrap();
                format!(
                    "[{}, {}]",
                    rep(&a.equal(&b).unwrap()),
                    rep(&a.less(&b).unwrap())
                )
            }),
        ),
        (
            "dt_arange",
            Box::new(|| {
                rep(&arange_datetime("2020-01-29", "2020-02-03", 2, Unit::Day)
                    .unwrap()
                    .datetime_as_string(None)
                    .unwrap())
            }),
        ),
        (
            "dt_arange_months",
            Box::new(|| {
                rep(&arange_datetime("2020-01", "2020-06", 2, Unit::Month)
                    .unwrap()
                    .datetime_as_string(None)
                    .unwrap())
            }),
        ),
        (
            "td_str",
            Box::new(|| {
                format!(
                    "[{}]",
                    timedelta64(&[5, -3, i64::MIN], Unit::Day)
                        .to_strings()
                        .to_vec()
                        .iter()
                        .map(|s| format!("'{s}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "td_str_h",
            Box::new(|| {
                format!(
                    "[{}]",
                    timedelta64(&[7], Unit::Hour)
                        .to_strings()
                        .to_vec()
                        .iter()
                        .map(|s| format!("'{s}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "td_str_s",
            Box::new(|| {
                format!(
                    "[{}]",
                    timedelta64(&[7], Unit::Second)
                        .to_strings()
                        .to_vec()
                        .iter()
                        .map(|s| format!("'{s}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "td_str_ms",
            Box::new(|| {
                format!(
                    "[{}]",
                    timedelta64(&[7], Unit::Milli)
                        .to_strings()
                        .to_vec()
                        .iter()
                        .map(|s| format!("'{s}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "td_add",
            Box::new(|| {
                let a = timedelta64(&[5], Unit::Day)
                    .add(&timedelta64(&[2], Unit::Hour))
                    .unwrap();
                format!(
                    "['timedelta64[{}]', {:?}]",
                    a.unit().code(),
                    a.as_i64().to_vec()
                )
            }),
        ),
        (
            "td_sub_weeks",
            Box::new(|| {
                let a = timedelta64(&[2], Unit::Week)
                    .sub(&timedelta64(&[3], Unit::Day))
                    .unwrap();
                format!(
                    "['timedelta64[{}]', {:?}]",
                    a.unit().code(),
                    a.as_i64().to_vec()
                )
            }),
        ),
        (
            "td_year_month",
            Box::new(|| {
                let a = timedelta64(&[2], Unit::Year)
                    .add(&timedelta64(&[3], Unit::Month))
                    .unwrap();
                format!(
                    "['timedelta64[{}]', {:?}]",
                    a.unit().code(),
                    a.as_i64().to_vec()
                )
            }),
        ),
        (
            "td_month_day_error",
            Box::new(|| name(timedelta64(&[2], Unit::Month).add(&timedelta64(&[3], Unit::Day)))),
        ),
        (
            "td_astype",
            Box::new(|| {
                format!(
                    "[{:?}, {:?}, {:?}]",
                    timedelta64(&[90], Unit::Minute)
                        .astype(Unit::Hour)
                        .unwrap()
                        .as_i64()
                        .to_vec(),
                    timedelta64(&[90], Unit::Minute)
                        .astype(Unit::Second)
                        .unwrap()
                        .as_i64()
                        .to_vec(),
                    timedelta64(&[-90], Unit::Minute)
                        .astype(Unit::Hour)
                        .unwrap()
                        .as_i64()
                        .to_vec()
                )
            }),
        ),
        (
            "td_multiply",
            Box::new(|| {
                format!(
                    "{:?}",
                    timedelta64(&[5, -2], Unit::Day)
                        .multiply(&NdArray::from_values(vec![3_i64, 4]))
                        .unwrap()
                        .as_i64()
                        .to_vec()
                )
            }),
        ),
        (
            "td_floor_divide",
            Box::new(|| {
                format!(
                    "{:?}",
                    timedelta64(&[7, -7, 7], Unit::Day)
                        .floor_divide(&NdArray::from_values(vec![2_i64, 2, -2]))
                        .unwrap()
                        .as_i64()
                        .to_vec()
                )
            }),
        ),
        (
            "td_divide",
            Box::new(|| {
                rep(&timedelta64(&[6, 3], Unit::Hour)
                    .divide(&timedelta64(&[2, 0], Unit::Hour))
                    .unwrap())
            }),
        ),
        (
            "td_abs",
            Box::new(|| {
                format!(
                    "{:?}",
                    timedelta64(&[5, -3], Unit::Day).abs().as_i64().to_vec()
                )
            }),
        ),
        (
            "td_compare",
            Box::new(|| {
                let a = timedelta64(&[1, 5], Unit::Day);
                let b = timedelta64(&[24, 24], Unit::Hour);
                format!(
                    "[{}, {}]",
                    rep(&a.equal(&b).unwrap()),
                    rep(&a.less(&b).unwrap())
                )
            }),
        ),
        (
            "td_isnat",
            Box::new(|| rep(&isnat_timedelta(&timedelta64(&[1, i64::MIN], Unit::Second)))),
        ),
        (
            "bd_is_busday",
            Box::new(|| {
                rep(&is_busday(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &BusDayCalendar::new(None, &[]).unwrap(),
                )
                .unwrap())
            }),
        ),
        (
            "bd_is_busday_holidays",
            Box::new(|| {
                rep(&is_busday(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                )
                .unwrap())
            }),
        ),
        (
            "bd_is_busday_weekmask",
            Box::new(|| {
                rep(&is_busday(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &BusDayCalendar::new(Some("Mon Wed Fri"), &[]).unwrap(),
                )
                .unwrap())
            }),
        ),
        (
            "bd_is_busday_weekmask_bits",
            Box::new(|| {
                rep(&is_busday(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &BusDayCalendar::new(Some("0111110"), &[]).unwrap(),
                )
                .unwrap())
            }),
        ),
        (
            "bd_count",
            Box::new(|| {
                rep(&busday_count(
                    &datetime64(&["2011-03-01", "2011-03-21", "2011-07-04"], Some(Unit::Day))
                        .unwrap(),
                    &datetime64(&["2011-03-21", "2011-03-01", "2011-07-12"], Some(Unit::Day))
                        .unwrap(),
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                )
                .unwrap())
            }),
        ),
        (
            "bd_offset_raise_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::Raise,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_raise_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::Raise,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_raise_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::Raise,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_nat_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::Nat,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_nat_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::Nat,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_nat_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::Nat,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_forward_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::Forward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_forward_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::Forward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_forward_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::Forward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_following_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::Forward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_following_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::Forward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_following_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::Forward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_backward_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::Backward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_backward_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::Backward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_backward_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::Backward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_preceding_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::Backward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_preceding_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::Backward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_preceding_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::Backward,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_modifiedfollowing_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::ModifiedFollowing,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_modifiedfollowing_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::ModifiedFollowing,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_modifiedfollowing_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::ModifiedFollowing,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_modifiedpreceding_0",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![0_i64]),
                    Roll::ModifiedPreceding,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_modifiedpreceding_3",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![3_i64]),
                    Roll::ModifiedPreceding,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_modifiedpreceding_-2",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(
                        &[
                            "2011-03-18",
                            "2011-03-19",
                            "2011-03-20",
                            "2011-03-21",
                            "2011-07-01",
                            "2011-07-04",
                            "2011-07-05",
                            "2011-12-31",
                            "NaT",
                        ],
                        Some(Unit::Day),
                    )
                    .unwrap(),
                    &NdArray::from_values(vec![-2_i64]),
                    Roll::ModifiedPreceding,
                    &BusDayCalendar::new(None, &["2011-07-01", "2011-07-04"]).unwrap(),
                ))
            }),
        ),
        (
            "bd_offset_array",
            Box::new(|| {
                arr_s(busday_offset(
                    &datetime64(&["2011-03-21", "2011-03-22"], Some(Unit::Day)).unwrap(),
                    &NdArray::from_values(vec![1_i64, -1]),
                    Roll::Raise,
                    &BusDayCalendar::new(None, &[]).unwrap(),
                ))
            }),
        ),
        ("bd_roll_bad", Box::new(|| name(Roll::parse("sideways")))),
        (
            "bd_calendar",
            Box::new(|| {
                let c = BusDayCalendar::new(
                    Some("Mon Tue Wed Thu Fri Sat"),
                    &["2011-07-04", "2011-07-01", "2011-07-02", "2011-07-03"],
                )
                .unwrap();
                format!(
                    "[{}, {}]",
                    rep(&NdArray::from_values(c.weekmask().to_vec())),
                    rep(&c.holidays().datetime_as_string(None).unwrap())
                )
            }),
        ),
        (
            "bd_calendar_empty_mask",
            Box::new(|| name(BusDayCalendar::new(Some("0000000"), &[]))),
        ),
        (
            "bd_calendar_bad_mask",
            Box::new(|| name(BusDayCalendar::new(Some("Mon Xyz"), &[]))),
        ),
    ]
}
