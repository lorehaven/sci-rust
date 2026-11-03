//! `spawn` against NumPy: the cases of `tests/golden/cases/spawn.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;
use num_rs::random::{
    BitGenerator, Generator, MT19937, PCG64, PCG64DXSM, Philox, SFC64, Spawnable, default_rng,
};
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

fn u64l(v: Vec<u64>) -> String {
    format!("{v:?}")
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "rand2_mt_jumped",
            Box::new(|| {
                let mut j = MT19937::from_seed(5).jumped(1);
                u64l((0..4).map(|_| u64::from(j.next_u32())).collect())
            }),
        ),
        (
            "rand2_mt_jumped_twice",
            Box::new(|| {
                let mut j = MT19937::from_seed(5).jumped(2);
                u64l((0..4).map(|_| u64::from(j.next_u32())).collect())
            }),
        ),
        (
            "rand2_mt_jumped_midstream",
            Box::new(|| {
                let mut m = MT19937::from_seed(9);
                for _ in 0..700 {
                    m.next_u32();
                }
                let mut j = m.jumped(1);
                u64l((0..3).map(|_| u64::from(j.next_u32())).collect())
            }),
        ),
        (
            "rand2_mt_state_key",
            Box::new(|| {
                let m = MT19937::from_seed(5);
                let (k, pos) = m.state();
                format!("[{:?}, {pos}]", &k[..3])
            }),
        ),
        (
            "rand2_generator_spawn",
            Box::new(|| {
                let mut g = default_rng(Some(7));
                format!(
                    "[{}]",
                    g.spawn(3)
                        .unwrap()
                        .iter_mut()
                        .map(|k| rep(&k.integers::<i64>(0, 100, &[4], false).unwrap()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_generator_spawn_twice",
            Box::new(|| {
                let mut g = default_rng(Some(7));
                g.spawn(2).unwrap();
                format!(
                    "[{}]",
                    g.spawn(2)
                        .unwrap()
                        .iter_mut()
                        .map(|k| rep(&k.random(&[2])))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_mt_spawn",
            Box::new(|| {
                let mut g = Generator::new(MT19937::from_seed(3));
                format!(
                    "[{}]",
                    g.spawn(2)
                        .unwrap()
                        .iter_mut()
                        .map(|k| rep(&k.random(&[2])))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_philox_spawn",
            Box::new(|| {
                let mut g = Generator::new(Philox::from_seed(3));
                format!(
                    "[{}]",
                    g.spawn(2)
                        .unwrap()
                        .iter_mut()
                        .map(|k| rep(&k.random(&[2])))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_sfc64_spawn",
            Box::new(|| {
                let mut g = Generator::new(SFC64::from_seed(3));
                format!(
                    "[{}]",
                    g.spawn(2)
                        .unwrap()
                        .iter_mut()
                        .map(|k| rep(&k.random(&[2])))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_dxsm_spawn",
            Box::new(|| {
                let mut g = Generator::new(PCG64DXSM::from_seed(3));
                format!(
                    "[{}]",
                    g.spawn(2)
                        .unwrap()
                        .iter_mut()
                        .map(|k| rep(&k.random(&[2])))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_bitgen_spawn_seeds",
            Box::new(|| {
                let mut b = PCG64::from_seed(11);
                format!(
                    "[{}]",
                    b.spawn(2)
                        .unwrap()
                        .iter_mut()
                        .map(|c| u64l((0..2).map(|_| c.next_u64()).collect()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand2_spawn_without_seedseq",
            Box::new(|| name(MT19937::legacy_seed(1).unwrap().spawn(1))),
        ),
        (
            "rand2_sfc64_state",
            Box::new(|| format!("{:?}", SFC64::from_seed(4).state())),
        ),
        (
            "rand2_philox_state",
            Box::new(|| {
                let p = Philox::from_seed(4);
                let (c, k, _, _) = p.state();
                format!("[{:?}, {:?}]", c, k)
            }),
        ),
        (
            "rand2_dxsm_state",
            Box::new(|| {
                let (s, i) = PCG64DXSM::from_seed(4).state();
                format!("['{s}', '{i}']")
            }),
        ),
    ]
}
