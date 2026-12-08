//! `sci_rs::io` against `scipy.io`.

use python_array::prelude::PyRepr;
use sci_rs::io;

use super::golden::{Case, check_by};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn list(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(PyRepr::py_repr)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn matrix(m: &[Vec<f64>]) -> String {
    format!(
        "[{}]",
        m.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
    )
}

/// The header and every number after the comment line, as the Python side prints them.
fn digest(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let nums: Vec<f64> = lines[2..]
        .iter()
        .flat_map(|l| {
            l.split_whitespace()
                .map(|t| t.parse::<f64>().expect("number"))
        })
        .collect();
    format!("[{}, {}]", lines[0].py_repr(), list(&nums))
}

fn write(a: &[Vec<f64>], sparse: bool, field: &str, symmetry: &str) -> String {
    digest(&io::mmwrite(a, sparse, field, symmetry, "").expect("mmwrite"))
}

fn rows(v: &[&[f64]]) -> Vec<Vec<f64>> {
    v.iter().map(|r| r.to_vec()).collect()
}

const HB_TEXTS: [&str; 3] = [
    "Default title                                                           0       \n             4             1             1             2\nRUA                        3             4             6             0\n(40I2)          (40I2)          (3E25.16)           \n 1 3 4 6 7\n 1 3 2 1 3 2\n  1.5000000000000000E+00  4.0000000000000000E+00  3.2500000000000000E+00\n  2.0000000000000000E+00  5.5000000000000000E+00 -1.0000000000000000E+00\n",
    "Default title                                                           0       \n             6             1             1             4\nRUA                       12            12            12             0\n(26I3)          (26I3)          (3E25.16)           \n  1  2  3  4  5  6  7  8  9 10 11 12 13\n  1  2  3  4  5  6  7  8  9 10 11 12\n  1.0000000000000000E-03  2.0000000000000000E-03  3.0000000000000001E-03\n  4.0000000000000001E-03  5.0000000000000001E-03  6.0000000000000001E-03\n  7.0000000000000001E-03  8.0000000000000002E-03  9.0000000000000011E-03\n  1.0000000000000000E-02  1.0999999999999999E-02  1.2000000000000000E-02\n",
    "Default title                                                           0       \n             3             1             1             1\nRUA                        2             3             2             0\n(40I2)          (40I2)          (3E25.16)           \n 1 2 2 3\n 2 1\n  1.0000000000000000E+10  7.0000000000000000E+00\n",
];
const ARFF_TEXT: &str = "% comment\n@RELATION foo\n@ATTRIBUTE width  NUMERIC\n@ATTRIBUTE height REAL\n@ATTRIBUTE color  {red,green,blue}\n@ATTRIBUTE n INTEGER\n@ATTRIBUTE when DATE \"yyyy-MM-dd\"\n@DATA\n5.0,3.25,blue,1,2020-01-05\n4.5,?,green,2,2021-12-31\n?,1,red,?,2022-03-04\n";
const MM_TEXTS: [&str; 3] = [
    "%%MatrixMarket matrix coordinate real general\n% c\n3 4 5\n1 1 1\n",
    "%%MatrixMarket matrix array real symmetric\n3 3\n1\n2\n3\n4\n5\n6\n",
    "%%MatrixMarket matrix coordinate integer symmetric\n%a\n%b\n5 5 2\n1 1 1\n2 1 3\n",
];

#[allow(clippy::needless_range_loop)]
fn formats_case() -> String {
    use io::{ArffValue, FortranFile};
    let dense = |m: &sci_rs::sparse::CscMatrix| -> String {
        let mut rows = vec![vec![0.0; m.ncols]; m.nrows];
        for j in 0..m.ncols {
            for k in m.indptr[j]..m.indptr[j + 1] {
                rows[m.indices[k]][j] = m.data[k];
            }
        }
        matrix(&rows)
    };
    let hb: Vec<String> = HB_TEXTS
        .iter()
        .map(|t| dense(&io::hb_read(t).unwrap()))
        .collect();
    let (data, meta) = io::loadarff(ARFF_TEXT).unwrap();
    let rows: Vec<String> = data
        .iter()
        .map(|r| {
            let cells: Vec<String> = r
                .iter()
                .map(|v| match v {
                    ArffValue::Num(x) => x.py_repr(),
                    ArffValue::Text(t) => format!("'{t}'"),
                })
                .collect();
            format!("[{}]", cells.join(", "))
        })
        .collect();
    let names: Vec<String> = meta
        .attributes
        .iter()
        .map(|a| format!("'{}'", a.0))
        .collect();
    let types: Vec<String> = meta
        .attributes
        .iter()
        .map(|a| match &a.1 {
            io::ArffType::Numeric => "'numeric'".to_string(),
            io::ArffType::Date => "'date'".to_string(),
            io::ArffType::Nominal(_) => "'nominal'".to_string(),
        })
        .collect();
    let mmi: Vec<String> = MM_TEXTS
        .iter()
        .map(|t| {
            let i = io::mminfo(t).unwrap();
            format!(
                "[{}, {}, {}, '{}', '{}', '{}']",
                i.rows, i.cols, i.entries, i.format, i.field, i.symmetry
            )
        })
        .collect();
    let mut f = FortranFile::new();
    f.write_reals(&[1.5, -2.0, 3.25]).unwrap();
    f.write_ints(&[1, 2, 3, -4]).unwrap();
    f.write_record(&[&7_i32.to_le_bytes(), &0.5_f64.to_le_bytes()])
        .unwrap();
    let bytes: Vec<String> = f.bytes().iter().map(ToString::to_string).collect();
    let mut rd = FortranFile::from_bytes(f.bytes().to_vec());
    let a = rd.read_reals().unwrap();
    let c: Vec<String> = rd
        .read_ints()
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect();
    let e = rd.read_bytes().unwrap();
    let ei = i32::from_le_bytes([e[0], e[1], e[2], e[3]]);
    let ef = f64::from_le_bytes([e[4], e[5], e[6], e[7], e[8], e[9], e[10], e[11]]);
    format!(
        "[[{}], [{}], [{}], [{}], [{}], [{}], {}, [{}], [[{}], {}]]",
        hb.join(", "),
        rows.join(", "),
        names.join(", "),
        types.join(", "),
        mmi.join(", "),
        bytes.join(", "),
        list(&a),
        c.join(", "),
        ei,
        list(&[ef])
    )
}

fn wav_samples(k: &str) -> (u16, io::wavfile::WavData) {
    use io::wavfile::WavData::{F32, F64, I16, I32, U8};
    match k {
        "i16" => (2, I16(vec![0, 1, -2, 300, 32767, -32768])),
        "u8" => (1, U8(vec![0, 128, 255, 7, 9])),
        "i32" => (1, I32(vec![1, -2, i32::MAX, -5])),
        "f32" => (1, F32(vec![0.5, -1.0, 0.25])),
        _ => (2, F64(vec![0.5, 0.125, -1.0, 2.5])),
    }
}

fn wav_cases(cases: &mut Vec<Case>) {
    use io::wavfile::{WavData, read, write};
    for k in ["i16", "u8", "i32", "f32", "f64"] {
        cases.push(case(format!("io.wav_write_{k}"), move || {
            let (ch, d) = wav_samples(k);
            let bytes = write(8000, ch, &d).expect("write");
            format!(
                "[{}]",
                bytes
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }));
        cases.push(case(format!("io.wav_read_{k}"), move || {
            let (ch, d) = wav_samples(k);
            let (rate, c, back) = read(&write(22050, ch, &d).expect("write")).expect("read");
            let frames = match &back {
                WavData::U8(v) => v.len(),
                WavData::I16(v) => v.len(),
                WavData::I32(v) => v.len(),
                WavData::F32(v) => v.len(),
                WavData::F64(v) => v.len(),
            } / usize::from(c);
            let shape = if c == 1 {
                format!("[{frames}]")
            } else {
                format!("[{frames}, {c}]")
            };
            let (name, vals) = match &back {
                WavData::U8(v) => ("uint8", v.iter().map(|x| f64::from(*x)).collect::<Vec<_>>()),
                WavData::I16(v) => ("int16", v.iter().map(|x| f64::from(*x)).collect()),
                WavData::I32(v) => ("int32", v.iter().map(|x| f64::from(*x)).collect()),
                WavData::F32(v) => ("float32", v.iter().map(|x| f64::from(*x)).collect()),
                WavData::F64(v) => ("float64", v.clone()),
            };
            let ints = name.starts_with("uint") || name.starts_with("int");
            let body: Vec<String> = vals
                .iter()
                .map(|v| {
                    if ints {
                        format!("{}", *v as i64)
                    } else {
                        v.py_repr()
                    }
                })
                .collect();
            format!("[{rate}, {shape}, '{name}', [{}]]", body.join(", "))
        }));
    }
}

fn all_cases() -> Vec<Case> {
    let a = rows(&[&[0.0, 1.5, 0.0], &[2.25, 0.0, -3.0], &[0.0, 0.0, 1e-7]]);
    let s = rows(&[&[2.0, 1.0, 0.0], &[1.0, 3.0, 4.0], &[0.0, 4.0, 5.0]]);
    let k = rows(&[&[0.0, -1.0, 2.0], &[1.0, 0.0, 3.0], &[-2.0, -3.0, 0.0]]);
    let r = rows(&[&[1.0, 2.0], &[3.5, 4.0], &[5.0, 6.0]]);
    let (a2, s2, k2, r2, s3, k3) = (a.clone(), s.clone(), k.clone(), r, s, k);
    let mut cases = vec![
        case("io.formats", formats_case),
        case("io.readsav", readsav_case),
        case("io.mmwrite_coo", move || {
            format!(
                "[{}, {}, {}, {}]",
                write(&a2, true, "real", "auto"),
                write(&s2, true, "real", "symmetric"),
                write(&k2, true, "real", "skew-symmetric"),
                write(&rows(&[&[1.0, 0.0], &[0.0, 3.0]]), true, "integer", "auto"),
            )
        }),
        case("io.mmwrite_array", move || {
            format!(
                "[{}, {}, {}]",
                write(&r2, false, "real", "auto"),
                write(&s3, false, "real", "symmetric"),
                write(&k3, false, "real", "skew-symmetric"),
            )
        }),
    ];
    let texts = [
        (
            "coo",
            "%%MatrixMarket matrix coordinate real general\n% c\n3 4 3\n1 1 1.5\n3 4 -2\n2 2 1e3\n",
        ),
        (
            "sym",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 4\n1 1 4\n2 1 1\n3 2 -1.5\n3 3 2\n",
        ),
        (
            "skew",
            "%%MatrixMarket matrix coordinate real skew-symmetric\n3 3 2\n2 1 5\n3 1 -2\n",
        ),
        (
            "arr",
            "%%MatrixMarket matrix array real general\n2 3\n1\n2\n3\n4\n5\n6\n",
        ),
        (
            "arrsym",
            "%%MatrixMarket matrix array real symmetric\n3 3\n1\n2\n3\n4\n5\n6\n",
        ),
        (
            "int",
            "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 2 7\n2 1 -3\n",
        ),
        (
            "dup",
            "%%MatrixMarket matrix coordinate real general\n2 2 3\n1 1 1\n1 1 2\n2 2 4\n",
        ),
    ];
    for (name, text) in texts {
        cases.push(case(format!("io.mmread_{name}"), move || {
            matrix(&io::mmread(text).expect("mmread").dense)
        }));
    }
    cases.push(case("io.mmread_bad", || {
        io::mmread("hello\n1 1\n")
            .map_or_else(|e| e.kind().name().to_string(), |m| matrix(&m.dense))
    }));
    wav_cases(&mut cases);
    matlab_cases(&mut cases);
    matlab_namespace_cases(&mut cases);
    cases.push(case("io.hb_write", hb_write_case));
    cases.push(case("io.netcdf", netcdf_case));
    cases
}

fn hb_write_case() -> String {
    let mats: [Vec<Vec<f64>>; 4] = [
        vec![vec![1.5, 0.0, 2.0], vec![4.0, 5.5, 0.0]],
        vec![vec![0.0, 1e-3, 0.0], vec![2e10, 0.0, -3.5]],
        (0..5)
            .map(|i| (0..8).map(|j| f64::from(i * 8 + j + 1)).collect())
            .collect(),
        vec![vec![0.0, 0.0], vec![0.0, 0.25e-300]],
    ];
    format!(
        "[{}]",
        mats.iter()
            .map(|m| io::hb_write(&sci_rs::sparse::CscMatrix::from_dense(m)).py_repr())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn netcdf_case() -> String {
    use io::netcdf::{NcAttr, NcType, NetcdfFile};
    let build = |version: u8, two_rec: bool| -> Vec<u8> {
        let mut n = NetcdfFile::new(version).expect("n");
        n.attributes
            .push(("history".into(), NcAttr::Text("test file".into())));
        n.attributes.push((
            "version_x".into(),
            NcAttr::Numbers(NcType::Int, vec![1.0, 2.0]),
        ));
        n.create_dimension("t", None).expect("t");
        n.create_dimension("x", Some(3)).expect("x");
        n.create_dimension("y", Some(2)).expect("y");
        n.create_variable(
            "a",
            NcType::Double,
            &["y", "x"],
            (0..6).map(f64::from).collect(),
        )
        .expect("a");
        n.variables[0]
            .attributes
            .push(("units".into(), NcAttr::Text("m".into())));
        n.variables[0]
            .attributes
            .push(("scale".into(), NcAttr::Numbers(NcType::Float, vec![2.5])));
        n.create_variable("b", NcType::Int, &["x"], vec![1.0, 2.0, 3.0])
            .expect("b");
        n.create_variable("s", NcType::Char, &["x"], vec![97.0, 98.0, 99.0])
            .expect("s");
        n.create_variable(
            "r",
            NcType::Float,
            &["t", "x"],
            (0..6).map(f64::from).collect(),
        )
        .expect("r");
        if two_rec {
            n.create_variable("q", NcType::Short, &["t"], vec![7.0, 8.0])
                .expect("q");
        }
        n.create_variable("h", NcType::Short, &["x"], vec![1.0, 2.0, 3.0])
            .expect("h");
        n.to_bytes()
    };
    let (b1, b2, b3) = (build(1, false), build(2, false), build(1, true));
    let bytes = |b: &[u8]| list(&b.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
    let read = |b: &[u8]| {
        let f = NetcdfFile::from_bytes(b).expect("read");
        let dims: Vec<String> = f
            .dimensions
            .iter()
            .map(|(k, v)| {
                format!(
                    "[{}, {}]",
                    k.py_repr(),
                    v.map_or(-1, |l| i64::try_from(l).unwrap_or(0))
                )
            })
            .collect();
        let vars: Vec<String> = f
            .variables
            .iter()
            .map(|v| {
                format!(
                    "[{}, {}, [{}], {}]",
                    v.name.py_repr(),
                    v.typ.typecode().to_string().py_repr(),
                    v.dimensions
                        .iter()
                        .map(|d| d.py_repr())
                        .collect::<Vec<_>>()
                        .join(", "),
                    list(&v.data)
                )
            })
            .collect();
        format!("[[{}], [{}]]", dims.join(", "), vars.join(", "))
    };
    format!(
        "[{}, {}, {}, {}, {}]",
        bytes(&b1),
        bytes(&b2),
        bytes(&b3),
        read(&b1),
        read(&b3)
    )
}

const IDL_FILES: &[(&str, &[u8])] = &[
    (
        "array_float32_1d.sav",
        include_bytes!("../golden/idl/array_float32_1d.sav"),
    ),
    (
        "array_float32_2d.sav",
        include_bytes!("../golden/idl/array_float32_2d.sav"),
    ),
    (
        "array_float32_3d.sav",
        include_bytes!("../golden/idl/array_float32_3d.sav"),
    ),
    (
        "array_float32_4d.sav",
        include_bytes!("../golden/idl/array_float32_4d.sav"),
    ),
    (
        "array_float32_5d.sav",
        include_bytes!("../golden/idl/array_float32_5d.sav"),
    ),
    (
        "array_float32_6d.sav",
        include_bytes!("../golden/idl/array_float32_6d.sav"),
    ),
    (
        "array_float32_7d.sav",
        include_bytes!("../golden/idl/array_float32_7d.sav"),
    ),
    (
        "array_float32_8d.sav",
        include_bytes!("../golden/idl/array_float32_8d.sav"),
    ),
    (
        "array_float32_pointer_1d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_1d.sav"),
    ),
    (
        "array_float32_pointer_2d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_2d.sav"),
    ),
    (
        "array_float32_pointer_3d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_3d.sav"),
    ),
    (
        "array_float32_pointer_4d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_4d.sav"),
    ),
    (
        "array_float32_pointer_5d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_5d.sav"),
    ),
    (
        "array_float32_pointer_6d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_6d.sav"),
    ),
    (
        "array_float32_pointer_7d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_7d.sav"),
    ),
    (
        "array_float32_pointer_8d.sav",
        include_bytes!("../golden/idl/array_float32_pointer_8d.sav"),
    ),
    (
        "identification.sav",
        include_bytes!("../golden/idl/identification.sav"),
    ),
    (
        "invalid_pointer.sav",
        include_bytes!("../golden/idl/invalid_pointer.sav"),
    ),
    (
        "null_pointer.sav",
        include_bytes!("../golden/idl/null_pointer.sav"),
    ),
    (
        "scalar_byte.sav",
        include_bytes!("../golden/idl/scalar_byte.sav"),
    ),
    (
        "scalar_byte_descr.sav",
        include_bytes!("../golden/idl/scalar_byte_descr.sav"),
    ),
    (
        "scalar_complex32.sav",
        include_bytes!("../golden/idl/scalar_complex32.sav"),
    ),
    (
        "scalar_complex64.sav",
        include_bytes!("../golden/idl/scalar_complex64.sav"),
    ),
    (
        "scalar_float32.sav",
        include_bytes!("../golden/idl/scalar_float32.sav"),
    ),
    (
        "scalar_float64.sav",
        include_bytes!("../golden/idl/scalar_float64.sav"),
    ),
    (
        "scalar_heap_pointer.sav",
        include_bytes!("../golden/idl/scalar_heap_pointer.sav"),
    ),
    (
        "scalar_int16.sav",
        include_bytes!("../golden/idl/scalar_int16.sav"),
    ),
    (
        "scalar_int32.sav",
        include_bytes!("../golden/idl/scalar_int32.sav"),
    ),
    (
        "scalar_int64.sav",
        include_bytes!("../golden/idl/scalar_int64.sav"),
    ),
    (
        "scalar_string.sav",
        include_bytes!("../golden/idl/scalar_string.sav"),
    ),
    (
        "scalar_uint16.sav",
        include_bytes!("../golden/idl/scalar_uint16.sav"),
    ),
    (
        "scalar_uint32.sav",
        include_bytes!("../golden/idl/scalar_uint32.sav"),
    ),
    (
        "scalar_uint64.sav",
        include_bytes!("../golden/idl/scalar_uint64.sav"),
    ),
    (
        "struct_arrays.sav",
        include_bytes!("../golden/idl/struct_arrays.sav"),
    ),
    (
        "struct_arrays_byte_idl80.sav",
        include_bytes!("../golden/idl/struct_arrays_byte_idl80.sav"),
    ),
    (
        "struct_arrays_replicated.sav",
        include_bytes!("../golden/idl/struct_arrays_replicated.sav"),
    ),
    (
        "struct_arrays_replicated_3d.sav",
        include_bytes!("../golden/idl/struct_arrays_replicated_3d.sav"),
    ),
    (
        "struct_inherit.sav",
        include_bytes!("../golden/idl/struct_inherit.sav"),
    ),
    (
        "struct_pointer_arrays.sav",
        include_bytes!("../golden/idl/struct_pointer_arrays.sav"),
    ),
    (
        "struct_pointer_arrays_replicated.sav",
        include_bytes!("../golden/idl/struct_pointer_arrays_replicated.sav"),
    ),
    (
        "struct_pointer_arrays_replicated_3d.sav",
        include_bytes!("../golden/idl/struct_pointer_arrays_replicated_3d.sav"),
    ),
    (
        "struct_pointers.sav",
        include_bytes!("../golden/idl/struct_pointers.sav"),
    ),
    (
        "struct_pointers_replicated.sav",
        include_bytes!("../golden/idl/struct_pointers_replicated.sav"),
    ),
    (
        "struct_pointers_replicated_3d.sav",
        include_bytes!("../golden/idl/struct_pointers_replicated_3d.sav"),
    ),
    (
        "struct_scalars.sav",
        include_bytes!("../golden/idl/struct_scalars.sav"),
    ),
    (
        "struct_scalars_replicated.sav",
        include_bytes!("../golden/idl/struct_scalars_replicated.sav"),
    ),
    (
        "struct_scalars_replicated_3d.sav",
        include_bytes!("../golden/idl/struct_scalars_replicated_3d.sav"),
    ),
    (
        "various_compressed.sav",
        include_bytes!("../golden/idl/various_compressed.sav"),
    ),
];

fn idl_text(v: &io::IdlValue) -> String {
    use io::IdlValue as V;
    let ints = |b: &[u8]| {
        format!(
            "[{}]",
            b.iter().map(u8::to_string).collect::<Vec<_>>().join(", ")
        )
    };
    match v {
        V::Null | V::Pointer(_) => "None".to_string(),
        V::Byte(x) => x.to_string(),
        V::Int16(x) => x.to_string(),
        V::Int32(x) => x.to_string(),
        V::Int64(x) => x.to_string(),
        V::UInt16(x) => x.to_string(),
        V::UInt32(x) => x.to_string(),
        V::UInt64(x) => x.to_string(),
        V::Float32(x) => f64::from(*x).py_repr(),
        V::Float64(x) => x.py_repr(),
        V::Complex64(re, im) => format!(
            "['c', {}, {}]",
            f64::from(*re).py_repr(),
            f64::from(*im).py_repr()
        ),
        V::Complex128(re, im) => format!("['c', {}, {}]", re.py_repr(), im.py_repr()),
        V::EmptyString => "['s', []]".to_string(),
        V::Bytes(b) => format!("['b', {}]", ints(b)),
        V::Array { shape, data } => format!(
            "['A', {}, [{}]]",
            dims(shape),
            data.iter().map(idl_text).collect::<Vec<_>>().join(", ")
        ),
        V::Struct {
            shape,
            names,
            records,
        } => format!(
            "['S', {}, [{}], [{}]]",
            dims(shape),
            names
                .iter()
                .map(|n| format!("'{n}'"))
                .collect::<Vec<_>>()
                .join(", "),
            records
                .iter()
                .map(|r| format!(
                    "[{}]",
                    r.iter().map(idl_text).collect::<Vec<_>>().join(", ")
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn dims(shape: &[usize]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn readsav_case() -> String {
    let files: Vec<String> = IDL_FILES
        .iter()
        .map(|(name, bytes)| {
            let vars = io::readsav(bytes).expect("readsav");
            format!(
                "['{name}', [{}]]",
                vars.iter()
                    .map(|(k, v)| format!("['{k}', {}]", idl_text(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect();
    format!("[{}]", files.join(", "))
}

const MAT_FIXTURE: &[u8] = include_bytes!("../golden/matlab_fixture.mat");
const MAT_FIXTURE_Z: &[u8] = include_bytes!("../golden/matlab_fixture_z.mat");

fn matlab_vars() -> Vec<(&'static str, io::matlab::MatValue)> {
    use io::matlab::{MatClass, MatNumeric, MatStruct, MatValue};
    let num = |class, shape: &[usize], real: &[f64], imag: Option<&[f64]>| {
        MatValue::Numeric(MatNumeric {
            class,
            shape: shape.to_vec(),
            real: real.to_vec(),
            imag: imag.map(<[f64]>::to_vec),
        })
    };
    vec![
        (
            "a",
            num(
                MatClass::Double,
                &[2, 3],
                &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
                None,
            ),
        ),
        ("bb", num(MatClass::Int32, &[1, 3], &[1.0, -2.0, 3.0], None)),
        ("s", MatValue::string("hello")),
        (
            "c",
            num(MatClass::Double, &[1, 2], &[1.0, 3.0], Some(&[2.0, -1.0])),
        ),
        ("t", num(MatClass::Logical, &[1, 2], &[1.0, 0.0], None)),
        (
            "u8",
            num(
                MatClass::UInt8,
                &[2, 3],
                &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0],
                None,
            ),
        ),
        (
            "st",
            MatValue::Struct(MatStruct {
                shape: vec![1, 1],
                fields: vec!["x".into(), "y".into()],
                elements: vec![vec![
                    num(MatClass::Double, &[1, 1], &[1.5], None),
                    MatValue::string("ab"),
                ]],
            }),
        ),
        (
            "cl",
            MatValue::Cell {
                shape: vec![1, 2],
                items: vec![
                    num(MatClass::Double, &[1, 1], &[1.0], None),
                    MatValue::string("zz"),
                ],
            },
        ),
        ("e", num(MatClass::Double, &[0, 3], &[], None)),
        ("f32", num(MatClass::Single, &[2, 1], &[0.5, 2.25], None)),
        ("i16", num(MatClass::Int16, &[1, 2], &[-300.0, 7.0], None)),
        (
            "big",
            num(
                MatClass::Double,
                &[5, 8],
                &(0..8)
                    .flat_map(|j| (0..5).map(move |i| f64::from(i * 8 + j)))
                    .collect::<Vec<_>>(),
                None,
            ),
        ),
    ]
}

fn matlab_cases(cases: &mut Vec<Case>) {
    let quote = |s: &str| s.py_repr();
    cases.push(case("io.matlab", move || {
        let one = |bytes: &[u8]| {
            let vars = io::loadmat(bytes, None).expect("loadmat");
            format!(
                "[{}]",
                vars.iter()
                    .map(|(n, v)| format!("[{}, {}]", quote(n), list(&v.flatten())))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        format!("[{}, {}]", one(MAT_FIXTURE), one(MAT_FIXTURE_Z))
    }));
    cases.push(case("io.matlab_save", || {
        let vars = matlab_vars();
        let refs: Vec<(&str, &io::matlab::MatValue)> = vars.iter().map(|(n, v)| (*n, v)).collect();
        let bytes = io::savemat(&refs, false).expect("savemat");
        list(
            &bytes[116..]
                .iter()
                .map(|&b| f64::from(b))
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("io.matlab_whos", || {
        let one = |bytes: &[u8]| {
            format!(
                "[{}]",
                io::whosmat(bytes)
                    .expect("whosmat")
                    .iter()
                    .map(|(n, shape, class)| format!(
                        "[{}, [{}], {}]",
                        quote_str(n),
                        shape
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", "),
                        quote_str(class)
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        format!("[{}, {}]", one(MAT_FIXTURE), one(MAT_FIXTURE_Z))
    }));
    cases.push(case("io.matlab_version", || {
        let (a, b) = io::matlab::matfile_version(MAT_FIXTURE).expect("version");
        list(&[f64::from(a), f64::from(b)])
    }));
    cases.push(case("io.matlab_varmats", || {
        let v = io::matlab::varmats_from_mat(MAT_FIXTURE).expect("varmats");
        format!(
            "[{}]",
            v.iter()
                .map(|(n, b)| format!(
                    "[{}, {}, {}]",
                    quote_str(n),
                    b.len(),
                    b[128..].iter().map(|&x| u64::from(x)).sum::<u64>()
                ))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
}

const MAT_FUNC_FIXTURE: &[u8] = include_bytes!("../golden/matlab_func_fixture.mat");
const MAT_OBJECT_FIXTURE: &[u8] = include_bytes!("../golden/matlab_object_fixture.mat");

/// `[name, [dims], class]` of each variable, as the cases print `whosmat`.
fn whos_text(bytes: &[u8]) -> String {
    format!(
        "[{}]",
        io::whosmat(bytes)
            .expect("whosmat")
            .iter()
            .map(|(n, shape, class)| format!(
                "[{}, [{}], {}]",
                quote_str(n),
                shape
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                quote_str(class)
            ))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn named_flat(vars: &[(String, io::matlab::MatValue)]) -> String {
    format!(
        "[{}]",
        vars.iter()
            .map(|(n, v)| format!("[{}, {}]", quote_str(n), list(&v.flatten())))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn bytes_list(bytes: &[u8]) -> String {
    list(&bytes.iter().map(|&b| f64::from(b)).collect::<Vec<_>>())
}

fn matlab_namespace_cases(cases: &mut Vec<Case>) {
    use io::matlab::{MatClass, MatNumeric, MatStruct, MatValue, MatlabObject};
    let num = |class, shape: &[usize], real: &[f64], imag: Option<&[f64]>| {
        MatValue::Numeric(MatNumeric {
            class,
            shape: shape.to_vec(),
            real: real.to_vec(),
            imag: imag.map(<[f64]>::to_vec),
        })
    };
    cases.push(case("io.matlab_ns_load", || {
        let mut parts = Vec::new();
        for bytes in [MAT_FIXTURE, MAT_FIXTURE_Z] {
            for names in [&["a", "st", "s"][..], &["e", "cl"], &["nothing"]] {
                parts.push(named_flat(
                    &io::matlab::loadmat(bytes, Some(names)).expect("loadmat"),
                ));
            }
        }
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("io.matlab_ns_whos", || {
        let parts: Vec<String> = [
            MAT_FIXTURE,
            MAT_FIXTURE_Z,
            MAT_FUNC_FIXTURE,
            MAT_OBJECT_FIXTURE,
        ]
        .iter()
        .map(|b| whos_text(b))
        .collect();
        format!("[{}]", parts.join(", "))
    }));
    let numc = num;
    cases.push(case("io.matlab_ns_save", move || {
        let vars: Vec<(&str, MatValue)> = vec![
            (
                "p",
                numc(
                    MatClass::Double,
                    &[2, 3],
                    &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0],
                    None,
                ),
            ),
            ("q", MatValue::string("text")),
            (
                "z",
                numc(MatClass::Double, &[1, 2], &[1.0, 2.0], Some(&[1.0, -1.0])),
            ),
            (
                "k",
                numc(MatClass::Int16, &[2, 2], &[1.0, 3.0, 2.0, 4.0], None),
            ),
            (
                "st",
                MatValue::Struct(MatStruct {
                    shape: vec![1, 1],
                    fields: vec!["a".into(), "b".into()],
                    elements: vec![vec![
                        numc(MatClass::Double, &[1, 1], &[1.0], None),
                        MatValue::string("xy"),
                    ]],
                }),
            ),
        ];
        let refs: Vec<(&str, &MatValue)> = vars.iter().map(|(n, v)| (*n, v)).collect();
        let bytes = io::matlab::savemat(&refs, false).expect("savemat");
        let back = io::matlab::loadmat(&bytes, None).expect("loadmat");
        format!(
            "[{}, {}, {}]",
            bytes_list(&bytes[116..]),
            named_flat(&back),
            whos_text(&bytes)
        )
    }));
    let numo = num;
    cases.push(case("io.matlab_ns_object", move || {
        let obj = MatValue::Object(Box::new(MatlabObject {
            classname: "myclass".into(),
            fields: MatStruct {
                shape: vec![1, 1],
                fields: vec!["x".into(), "y".into()],
                elements: vec![vec![
                    numo(MatClass::Double, &[1, 2], &[1.0, 2.0], None),
                    numo(MatClass::Double, &[1, 1], &[3.0], None),
                ]],
            },
        }));
        let v = numo(MatClass::Double, &[1, 3], &[0.0, 1.0, 2.0], None);
        let bytes = io::matlab::savemat(&[("o", &obj), ("v", &v)], false).expect("savemat");
        let back = io::matlab::loadmat(&bytes, None).expect("loadmat");
        let o = &back[0].1;
        let (is_object, classname) = match o {
            MatValue::Object(o) => ("True", o.classname.clone()),
            _ => ("False", String::new()),
        };
        format!(
            "[{}, {}, {}, {}, {}]",
            bytes_list(&bytes[116..]),
            is_object,
            quote_str(&classname),
            list(&o.flatten()),
            whos_text(&bytes)
        )
    }));
    cases.push(case("io.matlab_ns_real_object", || {
        let back = io::matlab::loadmat(MAT_OBJECT_FIXTURE, None).expect("loadmat");
        let o = &back[0].1;
        let MatValue::Object(obj) = o else {
            return "not an object".to_string();
        };
        let names: Vec<String> = obj.fields.fields.iter().map(|f| quote_str(f)).collect();
        format!(
            "[True, {}, [{}], {}, [{}]]",
            quote_str(&obj.classname),
            names.join(", "),
            list(&o.flatten()),
            o.shape()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("io.matlab_ns_function", || {
        let back = io::matlab::loadmat(MAT_FUNC_FIXTURE, None).expect("loadmat");
        let f = &back[0].1;
        let is_fn = matches!(f, MatValue::Function(_));
        let (major, _) = io::matlab::matfile_version(MAT_FUNC_FIXTURE).expect("version");
        format!(
            "[{}, [{}], [{}], {major}]",
            if is_fn { "True" } else { "False" },
            f.shape()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", "),
            back.iter()
                .map(|(n, _)| quote_str(n))
                .collect::<Vec<_>>()
                .join(", "),
        )
    }));
    cases.push(case("io.matlab_ns_mat_struct", || {
        let back = io::matlab::loadmat(MAT_FIXTURE, Some(&["st"])).expect("loadmat");
        let MatValue::Struct(st) = &back[0].1 else {
            return "not a struct".to_string();
        };
        let x = st.get("x").map(MatValue::flatten).unwrap_or_default();
        let y = match st.get("y") {
            Some(MatValue::Char { text, .. }) => text.clone(),
            _ => String::new(),
        };
        format!(
            "[True, [{}], {}, {}]",
            st.fields
                .iter()
                .map(|f| quote_str(f))
                .collect::<Vec<_>>()
                .join(", "),
            x[0].py_repr(),
            quote_str(&y)
        )
    }));
}

fn quote_str(s: &str) -> String {
    s.py_repr()
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("io."), &all_cases());
}
