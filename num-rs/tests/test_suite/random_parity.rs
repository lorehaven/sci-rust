//! `numpy.random` against NumPy: the cases of `generate.py` named `rand_*`.
#![allow(unused_variables)]

use num_rs::prelude::*;
use num_rs::random;
use num_rs::random::{
    BitGenerator, CovMethod, Generator, MT19937, PCG64, PCG64DXSM, Philox, RandomState, SFC64,
    SeedSequence, default_rng,
};
use python_array::prelude::PyRepr;

pub type Case = (&'static str, Box<dyn Fn() -> String>);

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

/// `tolist()` of a float32 array: Python prints each element as the double it widens to.
fn rep32(a: &NdArray<f32>) -> String {
    rep(&a.map(|&v| f64::from(v)))
}

fn arr<T: PyRepr + Clone>(r: Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

fn u32l(v: Vec<u32>) -> String {
    format!("{v:?}")
}

fn u64l(v: Vec<u64>) -> String {
    format!("{v:?}")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

trait Pipe: Sized {
    fn pipe(self) -> NdArray<i64>;
}

impl Pipe for Vec<i64> {
    fn pipe(self) -> NdArray<i64> {
        NdArray::from_values(self)
    }
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "rand_seedseq_u32",
            Box::new(|| u32l(SeedSequence::new(12345).generate_state_u32(6))),
        ),
        (
            "rand_seedseq_u64",
            Box::new(|| u64l(SeedSequence::new(12345).generate_state_u64(4))),
        ),
        (
            "rand_seedseq_zero",
            Box::new(|| u32l(SeedSequence::new(0).generate_state_u32(4))),
        ),
        (
            "rand_seedseq_big",
            Box::new(|| u32l(SeedSequence::new((1u128 << 100) + 7).generate_state_u32(4))),
        ),
        (
            "rand_seedseq_sequence",
            Box::new(|| {
                u32l(SeedSequence::from_sequence(&[1, 2, 3, 4, 5, 6]).generate_state_u32(4))
            }),
        ),
        (
            "rand_seedseq_spawn",
            Box::new(|| {
                let mut s = SeedSequence::new(42);
                format!(
                    "[{}]",
                    s.spawn(3)
                        .iter()
                        .map(|c| u32l(c.generate_state_u32(2)))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand_seedseq_spawn_twice",
            Box::new(|| {
                let mut s = SeedSequence::new(42);
                s.spawn(2);
                format!(
                    "[{}]",
                    s.spawn(2)
                        .iter()
                        .map(|c| u32l(c.generate_state_u32(2)))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand_seedseq_pool",
            Box::new(|| u32l(SeedSequence::new(7).pool().to_vec())),
        ),
        (
            "rand_pcg64_raw",
            Box::new(|| {
                let mut p = PCG64::from_seed(12345);
                u64l((0..5).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_pcg64_u32",
            Box::new(|| {
                let mut p = PCG64::from_seed(1);
                let a = p.next_u32();
                let b = p.next_u32();
                format!("[{a}, {b}]")
            }),
        ),
        (
            "rand_pcg64_state",
            Box::new(|| {
                let (s, i) = PCG64::from_seed(99).state();
                format!("['{s}', '{i}']")
            }),
        ),
        (
            "rand_pcg64_advance",
            Box::new(|| {
                let mut p = PCG64::from_seed(5);
                p.advance(1000);
                u64l((0..3).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_pcg64_advance_matches",
            Box::new(|| {
                let mut p = PCG64::from_seed(5);
                for _ in 0..1000 {
                    p.next_u64();
                }
                u64l((0..3).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_pcg64_jumped",
            Box::new(|| {
                let mut p = PCG64::from_seed(5).jumped(2);
                u64l((0..3).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_mt_raw",
            Box::new(|| {
                let mut p = MT19937::from_seed(12345);
                u64l((0..5).map(|_| p.next_u32() as u64).collect())
            }),
        ),
        (
            "rand_mt_raw_past_block",
            Box::new(|| {
                let mut p = MT19937::from_seed(3);
                for _ in 0..620 {
                    p.next_u32();
                }
                u64l((0..10).map(|_| p.next_u32() as u64).collect())
            }),
        ),
        (
            "rand_default_random",
            Box::new(|| rep(&default_rng(Some(12345)).random(&[5]))),
        ),
        (
            "rand_default_random_2d",
            Box::new(|| rep(&default_rng(Some(1)).random(&[2, 3]))),
        ),
        (
            "rand_default_random_f32",
            Box::new(|| rep32(&default_rng(Some(1)).random_f32(&[4]))),
        ),
        (
            "rand_default_random_0d",
            Box::new(|| rep(&default_rng(Some(1)).random(&[]))),
        ),
        (
            "rand_default_uniform",
            Box::new(|| rep(&default_rng(Some(2)).uniform(-3.0, 5.0, &[6]).unwrap())),
        ),
        (
            "rand_default_uniform_overflow",
            Box::new(|| arr(default_rng(Some(2)).uniform(-1e308, 1e308, &[2]))),
        ),
        (
            "rand_default_integers",
            Box::new(|| {
                rep(&default_rng(Some(3))
                    .integers::<i64>(0, 10, &[12], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_endpoint",
            Box::new(|| {
                rep(&default_rng(Some(3))
                    .integers::<i64>(1, 6, &[12], true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_wide",
            Box::new(|| {
                rep(&default_rng(Some(3))
                    .integers::<i64>(-(1 << 40), 1 << 40, &[5], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_full",
            Box::new(|| {
                rep(&default_rng(Some(3))
                    .integers::<i64>(i128::from(i64::MIN), i128::from(i64::MAX), &[3], true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_u64",
            Box::new(|| {
                rep(&default_rng(Some(3))
                    .integers::<u64>(0, i128::from(u64::MAX), &[3], true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_i32",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<i32>(-50, 50, &[8], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_u32_full",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<u32>(0, 1 << 32, &[4], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_i16",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<i16>(-500, 500, &[9], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_u8",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<u8>(0, 200, &[13], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_u8_full",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<u8>(0, 256, &[7], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_bool",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<bool>(0, 2, &[40], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_one",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<i64>(7, 8, &[3], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_2d",
            Box::new(|| {
                rep(&default_rng(Some(4))
                    .integers::<i64>(0, 100, &[2, 3], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_integers_low_high",
            Box::new(|| arr(default_rng(Some(4)).integers::<i64>(5, 5, &[], false))),
        ),
        (
            "rand_default_integers_closed_low_high",
            Box::new(|| arr(default_rng(Some(4)).integers::<i64>(6, 5, &[], true))),
        ),
        (
            "rand_default_integers_bounds",
            Box::new(|| arr(default_rng(Some(4)).integers::<u8>(0, 300, &[], false))),
        ),
        (
            "rand_default_normal",
            Box::new(|| rep(&default_rng(Some(5)).standard_normal(&[8]))),
        ),
        (
            "rand_default_normal_many",
            Box::new(|| {
                rep(&default_rng(Some(5))
                    .standard_normal(&[20000])
                    .sum(None)
                    .unwrap())
            }),
        ),
        (
            "rand_default_normal_f32",
            Box::new(|| rep32(&default_rng(Some(5)).standard_normal_f32(&[6]))),
        ),
        (
            "rand_default_normal_f32_many",
            Box::new(|| {
                rep(&default_rng(Some(5))
                    .standard_normal_f32(&[20000])
                    .map(|&v| f64::from(v))
                    .sum(None)
                    .unwrap())
            }),
        ),
        (
            "rand_default_normal_loc",
            Box::new(|| rep(&default_rng(Some(5)).normal(10.0, 2.0, &[5]).unwrap())),
        ),
        (
            "rand_default_normal_neg",
            Box::new(|| arr(default_rng(Some(5)).normal(0.0, -1.0, &[2]))),
        ),
        (
            "rand_default_exponential",
            Box::new(|| rep(&default_rng(Some(6)).standard_exponential(&[8]))),
        ),
        (
            "rand_default_exponential_many",
            Box::new(|| {
                rep(&default_rng(Some(6))
                    .standard_exponential(&[20000])
                    .sum(None)
                    .unwrap())
            }),
        ),
        (
            "rand_default_exponential_f32",
            Box::new(|| rep32(&default_rng(Some(6)).standard_exponential_f32(&[5]))),
        ),
        (
            "rand_default_exponential_scale",
            Box::new(|| rep(&default_rng(Some(6)).exponential(3.0, &[4]).unwrap())),
        ),
        (
            "rand_default_gamma_small",
            Box::new(|| rep(&default_rng(Some(7)).standard_gamma(0.5, &[6]).unwrap())),
        ),
        (
            "rand_default_gamma_one",
            Box::new(|| rep(&default_rng(Some(7)).standard_gamma(1.0, &[3]).unwrap())),
        ),
        (
            "rand_default_gamma_large",
            Box::new(|| rep(&default_rng(Some(7)).standard_gamma(2.5, &[6]).unwrap())),
        ),
        (
            "rand_default_gamma_scale",
            Box::new(|| rep(&default_rng(Some(7)).gamma(3.0, 2.0, &[4]).unwrap())),
        ),
        (
            "rand_default_gamma_f32",
            Box::new(|| rep32(&default_rng(Some(7)).standard_gamma_f32(2.5, &[4]).unwrap())),
        ),
        (
            "rand_default_gamma_f32_small",
            Box::new(|| rep32(&default_rng(Some(7)).standard_gamma_f32(0.4, &[4]).unwrap())),
        ),
        (
            "rand_default_gamma_neg",
            Box::new(|| arr(default_rng(Some(7)).standard_gamma(-1.0, &[]))),
        ),
        (
            "rand_default_beta",
            Box::new(|| rep(&default_rng(Some(8)).beta(2.0, 3.0, &[5]).unwrap())),
        ),
        (
            "rand_default_beta_small",
            Box::new(|| rep(&default_rng(Some(8)).beta(0.5, 0.7, &[5]).unwrap())),
        ),
        (
            "rand_default_chisquare",
            Box::new(|| rep(&default_rng(Some(9)).chisquare(3.0, &[5]).unwrap())),
        ),
        (
            "rand_default_f",
            Box::new(|| rep(&default_rng(Some(9)).f(3.0, 7.0, &[5]).unwrap())),
        ),
        (
            "rand_default_t",
            Box::new(|| rep(&default_rng(Some(9)).standard_t(5.0, &[5]).unwrap())),
        ),
        (
            "rand_default_cauchy",
            Box::new(|| rep(&default_rng(Some(9)).standard_cauchy(&[5]))),
        ),
        (
            "rand_default_pareto",
            Box::new(|| rep(&default_rng(Some(10)).pareto(3.0, &[5]).unwrap())),
        ),
        (
            "rand_default_weibull",
            Box::new(|| rep(&default_rng(Some(10)).weibull(1.5, &[5]).unwrap())),
        ),
        (
            "rand_default_power",
            Box::new(|| rep(&default_rng(Some(10)).power(2.5, &[5]).unwrap())),
        ),
        (
            "rand_default_laplace",
            Box::new(|| rep(&default_rng(Some(10)).laplace(1.0, 2.0, &[5]).unwrap())),
        ),
        (
            "rand_default_gumbel",
            Box::new(|| rep(&default_rng(Some(10)).gumbel(1.0, 2.0, &[5]).unwrap())),
        ),
        (
            "rand_default_logistic",
            Box::new(|| rep(&default_rng(Some(10)).logistic(1.0, 2.0, &[5]).unwrap())),
        ),
        (
            "rand_default_lognormal",
            Box::new(|| rep(&default_rng(Some(10)).lognormal(0.5, 0.25, &[5]).unwrap())),
        ),
        (
            "rand_default_rayleigh",
            Box::new(|| rep(&default_rng(Some(10)).rayleigh(2.0, &[5]).unwrap())),
        ),
        (
            "rand_default_poisson_small",
            Box::new(|| rep(&default_rng(Some(11)).poisson(3.5, &[12]).unwrap())),
        ),
        (
            "rand_default_poisson_large",
            Box::new(|| rep(&default_rng(Some(11)).poisson(120.0, &[12]).unwrap())),
        ),
        (
            "rand_default_poisson_zero",
            Box::new(|| rep(&default_rng(Some(11)).poisson(0.0, &[3]).unwrap())),
        ),
        (
            "rand_default_negative_binomial",
            Box::new(|| {
                rep(&default_rng(Some(11))
                    .negative_binomial(5.0, 0.4, &[8])
                    .unwrap())
            }),
        ),
        (
            "rand_default_shuffle",
            Box::new(|| {
                let mut a: Vec<i64> = (0..10).collect();
                default_rng(Some(12)).shuffle(&mut a);
                format!("{a:?}")
            }),
        ),
        (
            "rand_default_shuffle_axis1",
            Box::new(|| {
                let a = arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap();
                default_rng(Some(12)).shuffle_axis(&a, 1).unwrap();
                rep(&a)
            }),
        ),
        (
            "rand_default_shuffle_axis0",
            Box::new(|| {
                let a = arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap();
                default_rng(Some(12)).shuffle_axis(&a, 0).unwrap();
                rep(&a)
            }),
        ),
        (
            "rand_default_permutation",
            Box::new(|| format!("{:?}", default_rng(Some(12)).permutation(10))),
        ),
        (
            "rand_default_choice_replace",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(10, &[6], true, None, true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_choice_noreplace",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(10, &[6], false, None, true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_choice_noshuffle",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(10, &[6], false, None, false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_choice_p",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(4, &[8], true, Some(&[0.1, 0.2, 0.3, 0.4]), true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_choice_p_noreplace",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(5, &[3], false, Some(&[0.1, 0.2, 0.3, 0.2, 0.2]), true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_choice_big",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(100_000, &[30000], false, None, true)
                    .unwrap()
                    .to_vec()[..5]
                    .to_vec()
                    .pipe())
            }),
        ),
        (
            "rand_default_choice_floyd",
            Box::new(|| {
                rep(&default_rng(Some(13))
                    .choice_indices(1000, &[40], false, None, true)
                    .unwrap()
                    .to_vec()[..8]
                    .to_vec()
                    .pipe())
            }),
        ),
        (
            "rand_default_choice_too_many",
            Box::new(|| arr(default_rng(Some(13)).choice_indices(3, &[5], false, None, true))),
        ),
        (
            "rand_default_choice_bad_p",
            Box::new(|| {
                arr(default_rng(Some(13)).choice_indices(
                    3,
                    &[2],
                    true,
                    Some(&[0.5, 0.2, 0.2]),
                    true,
                ))
            }),
        ),
        (
            "rand_default_bytes",
            Box::new(|| hex(&default_rng(Some(14)).bytes(7)).py_repr()),
        ),
        (
            "rand_default_mt_random",
            Box::new(|| rep(&Generator::new(MT19937::from_seed(5)).random(&[4]))),
        ),
        (
            "rand_default_mt_integers",
            Box::new(|| {
                rep(&Generator::new(MT19937::from_seed(5))
                    .integers::<i64>(0, 1000, &[6], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_mt_normal",
            Box::new(|| rep(&Generator::new(MT19937::from_seed(5)).standard_normal(&[4]))),
        ),
        (
            "rand_state_random_sample",
            Box::new(|| rep(&RandomState::new(123).unwrap().random_sample(&[5]))),
        ),
        (
            "rand_state_random_sample_2d",
            Box::new(|| rep(&RandomState::new(123).unwrap().random_sample(&[2, 2]))),
        ),
        (
            "rand_state_randn",
            Box::new(|| rep(&RandomState::new(123).unwrap().standard_normal(&[7]))),
        ),
        (
            "rand_state_randn_odd_then_more",
            Box::new(|| {
                let mut s = RandomState::new(123).unwrap();
                let mut a = s.standard_normal(&[3]).to_vec();
                a.extend(s.standard_normal(&[3]).to_vec());
                rep(&NdArray::from_values(a))
            }),
        ),
        (
            "rand_state_normal",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .normal(5.0, 2.0, &[4])
                    .unwrap())
            }),
        ),
        (
            "rand_state_uniform",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .uniform(-1.0, 1.0, &[4])
                    .unwrap())
            }),
        ),
        (
            "rand_state_randint",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .randint::<i64>(0, 10, &[12])
                    .unwrap())
            }),
        ),
        (
            "rand_state_randint_wide",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .randint::<i64>(0, 1 << 40, &[5])
                    .unwrap())
            }),
        ),
        (
            "rand_state_randint_u8",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .randint::<u8>(0, 200, &[9])
                    .unwrap())
            }),
        ),
        (
            "rand_state_randint_i32",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .randint::<i32>(-5, 5, &[9])
                    .unwrap())
            }),
        ),
        (
            "rand_state_exponential",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .exponential(2.0, &[4])
                    .unwrap())
            }),
        ),
        (
            "rand_state_standard_exponential",
            Box::new(|| rep(&RandomState::new(123).unwrap().standard_exponential(&[4]))),
        ),
        (
            "rand_state_gamma",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .gamma(2.5, 2.0, &[4])
                    .unwrap())
            }),
        ),
        (
            "rand_state_gamma_small",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .gamma(0.5, 1.0, &[4])
                    .unwrap())
            }),
        ),
        (
            "rand_state_chisquare",
            Box::new(|| rep(&RandomState::new(123).unwrap().chisquare(4.0, &[4]).unwrap())),
        ),
        (
            "rand_state_cauchy",
            Box::new(|| rep(&RandomState::new(123).unwrap().standard_cauchy(&[4]))),
        ),
        (
            "rand_state_lognormal",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .lognormal(0.0, 0.5, &[4])
                    .unwrap())
            }),
        ),
        (
            "rand_state_pareto",
            Box::new(|| rep(&RandomState::new(123).unwrap().pareto(3.0, &[4]).unwrap())),
        ),
        (
            "rand_state_weibull",
            Box::new(|| rep(&RandomState::new(123).unwrap().weibull(1.5, &[4]).unwrap())),
        ),
        (
            "rand_state_power",
            Box::new(|| rep(&RandomState::new(123).unwrap().power(2.5, &[4]).unwrap())),
        ),
        (
            "rand_state_poisson",
            Box::new(|| rep(&RandomState::new(123).unwrap().poisson(4.0, &[8]).unwrap())),
        ),
        (
            "rand_state_shuffle",
            Box::new(|| {
                let mut a: Vec<i64> = (0..10).collect();
                RandomState::new(123).unwrap().shuffle(&mut a);
                format!("{a:?}")
            }),
        ),
        (
            "rand_state_permutation",
            Box::new(|| format!("{:?}", RandomState::new(123).unwrap().permutation(10))),
        ),
        (
            "rand_state_choice",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .choice_indices(10, &[5], true, None)
                    .unwrap())
            }),
        ),
        (
            "rand_state_choice_noreplace",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .choice_indices(10, &[5], false, None)
                    .unwrap())
            }),
        ),
        (
            "rand_state_choice_p",
            Box::new(|| {
                rep(&RandomState::new(123)
                    .unwrap()
                    .choice_indices(4, &[6], true, Some(&[0.1, 0.2, 0.3, 0.4]))
                    .unwrap())
            }),
        ),
        (
            "rand_state_bytes",
            Box::new(|| hex(&RandomState::new(123).unwrap().bytes(9)).py_repr()),
        ),
        (
            "rand_state_seed_array",
            Box::new(|| {
                rep(&RandomState::from_array(&[1, 2, 3])
                    .unwrap()
                    .random_sample(&[3]))
            }),
        ),
        (
            "rand_state_reseed",
            Box::new(|| {
                let mut s = RandomState::new(5).unwrap();
                s.random_sample(&[3]);
                s.seed(5).unwrap();
                rep(&s.random_sample(&[2]))
            }),
        ),
        (
            "rand_state_seed_range",
            Box::new(|| {
                RandomState::new(1 << 32)
                    .map_or_else(|e| e.kind().name().to_string(), |_| "no error".into())
            }),
        ),
        (
            "rand_state_mt_hex",
            Box::new(|| {
                let mut m = MT19937::legacy_seed(42).unwrap();
                format!("{:?}", (0..3).map(|_| m.next_u32()).collect::<Vec<_>>())
            }),
        ),
        (
            "rand_default_binomial_inversion",
            Box::new(|| rep(&default_rng(Some(21)).binomial(20, 0.3, &[12]).unwrap())),
        ),
        (
            "rand_default_binomial_btpe",
            Box::new(|| rep(&default_rng(Some(21)).binomial(1000, 0.4, &[12]).unwrap())),
        ),
        (
            "rand_default_binomial_btpe_many",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .binomial(500, 0.35, &[5000])
                    .unwrap()
                    .sum(None)
                    .unwrap())
            }),
        ),
        (
            "rand_default_binomial_high_p",
            Box::new(|| rep(&default_rng(Some(21)).binomial(1000, 0.9, &[12]).unwrap())),
        ),
        (
            "rand_default_binomial_high_p_small",
            Box::new(|| rep(&default_rng(Some(21)).binomial(20, 0.8, &[12]).unwrap())),
        ),
        (
            "rand_default_binomial_zero",
            Box::new(|| rep(&default_rng(Some(21)).binomial(0, 0.5, &[3]).unwrap())),
        ),
        (
            "rand_default_binomial_bad_p",
            Box::new(|| arr(default_rng(Some(21)).binomial(5, 1.5, &[]))),
        ),
        (
            "rand_default_hypergeometric_small",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .hypergeometric(10, 15, 5, &[12])
                    .unwrap())
            }),
        ),
        (
            "rand_default_hypergeometric_hrua",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .hypergeometric(100, 150, 50, &[12])
                    .unwrap())
            }),
        ),
        (
            "rand_default_hypergeometric_hrua_big",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .hypergeometric(1000, 3000, 800, &[3000])
                    .unwrap()
                    .sum(None)
                    .unwrap())
            }),
        ),
        (
            "rand_default_hypergeometric_bad",
            Box::new(|| arr(default_rng(Some(21)).hypergeometric(3, 3, 10, &[]))),
        ),
        (
            "rand_default_geometric_high",
            Box::new(|| rep(&default_rng(Some(21)).geometric(0.5, &[12]).unwrap())),
        ),
        (
            "rand_default_geometric_low",
            Box::new(|| rep(&default_rng(Some(21)).geometric(0.05, &[12]).unwrap())),
        ),
        (
            "rand_default_logseries",
            Box::new(|| rep(&default_rng(Some(21)).logseries(0.6, &[12]).unwrap())),
        ),
        (
            "rand_default_zipf",
            Box::new(|| rep(&default_rng(Some(21)).zipf(2.5, &[12]).unwrap())),
        ),
        (
            "rand_default_vonmises",
            Box::new(|| rep(&default_rng(Some(21)).vonmises(0.5, 2.0, &[8]).unwrap())),
        ),
        (
            "rand_default_vonmises_small",
            Box::new(|| rep(&default_rng(Some(21)).vonmises(0.5, 1e-6, &[4]).unwrap())),
        ),
        (
            "rand_default_vonmises_tiny",
            Box::new(|| rep(&default_rng(Some(21)).vonmises(0.5, 1e-9, &[4]).unwrap())),
        ),
        (
            "rand_default_vonmises_big",
            Box::new(|| rep(&default_rng(Some(21)).vonmises(0.5, 1e7, &[4]).unwrap())),
        ),
        (
            "rand_default_wald",
            Box::new(|| rep(&default_rng(Some(21)).wald(1.5, 2.0, &[8]).unwrap())),
        ),
        (
            "rand_default_triangular",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .triangular(0.0, 1.0, 4.0, &[8])
                    .unwrap())
            }),
        ),
        (
            "rand_default_noncentral_chisquare",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .noncentral_chisquare(3.0, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_default_noncentral_chisquare_low_df",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .noncentral_chisquare(0.7, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_default_noncentral_f",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .noncentral_f(3.0, 7.0, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_default_multinomial",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multinomial(20, &[0.2, 0.3, 0.5], &[])
                    .unwrap())
            }),
        ),
        (
            "rand_default_multinomial_size",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multinomial(1000, &[0.1, 0.2, 0.3, 0.4], &[3])
                    .unwrap())
            }),
        ),
        (
            "rand_default_multinomial_bad",
            Box::new(|| arr(default_rng(Some(21)).multinomial(5, &[0.7, 0.7, 0.1], &[]))),
        ),
        (
            "rand_default_mvhg",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multivariate_hypergeometric(&[10, 20, 30], 25, &[3], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_mvhg_count",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multivariate_hypergeometric(&[10, 20, 30], 25, &[3], true)
                    .unwrap())
            }),
        ),
        (
            "rand_default_mvhg_more_than_half",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multivariate_hypergeometric(&[10, 20, 30], 50, &[], false)
                    .unwrap())
            }),
        ),
        (
            "rand_default_mvhg_bad",
            Box::new(|| {
                arr(default_rng(Some(21)).multivariate_hypergeometric(&[1, 2], 5, &[], false))
            }),
        ),
        (
            "rand_default_dirichlet",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .dirichlet(&[1.0, 2.0, 3.0], &[2])
                    .unwrap())
            }),
        ),
        (
            "rand_default_dirichlet_small",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .dirichlet(&[0.05, 0.02, 0.03], &[2])
                    .unwrap())
            }),
        ),
        (
            "approx_rand_default_mvn",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multivariate_normal(
                        &[1.0, 2.0],
                        &array2(vec![vec![2.0, 0.5], vec![0.5, 1.0]]).unwrap(),
                        &[4],
                        CovMethod::Svd,
                    )
                    .unwrap()
                    .map(|&v| sg12(v)))
            }),
        ),
        (
            "approx_rand_default_mvn_eigh",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multivariate_normal(
                        &[1.0, 2.0],
                        &array2(vec![vec![2.0, 0.5], vec![0.5, 1.0]]).unwrap(),
                        &[3],
                        CovMethod::Eigh,
                    )
                    .unwrap()
                    .map(|&v| sg12(v)))
            }),
        ),
        (
            "approx_rand_default_mvn_cholesky",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .multivariate_normal(
                        &[1.0, 2.0],
                        &array2(vec![vec![2.0, 0.5], vec![0.5, 1.0]]).unwrap(),
                        &[3],
                        CovMethod::Cholesky,
                    )
                    .unwrap()
                    .map(|&v| sg12(v)))
            }),
        ),
        (
            "rand_default_permuted_flat",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .permuted(
                        &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(),
                        None,
                    )
                    .unwrap())
            }),
        ),
        (
            "rand_default_permuted_axis0",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .permuted(
                        &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(),
                        Some(0),
                    )
                    .unwrap())
            }),
        ),
        (
            "rand_default_permuted_axis1",
            Box::new(|| {
                rep(&default_rng(Some(21))
                    .permuted(
                        &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(),
                        Some(1),
                    )
                    .unwrap())
            }),
        ),
        (
            "rand_state_binomial",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .binomial(50, 0.3, &[8])
                    .unwrap())
            }),
        ),
        (
            "rand_state_geometric",
            Box::new(|| rep(&RandomState::new(7).unwrap().geometric(0.2, &[8]).unwrap())),
        ),
        (
            "rand_state_hypergeometric",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .hypergeometric(100, 150, 50, &[8])
                    .unwrap())
            }),
        ),
        (
            "rand_state_logseries",
            Box::new(|| rep(&RandomState::new(7).unwrap().logseries(0.6, &[8]).unwrap())),
        ),
        (
            "rand_state_zipf",
            Box::new(|| rep(&RandomState::new(7).unwrap().zipf(2.5, &[8]).unwrap())),
        ),
        (
            "rand_state_vonmises",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .vonmises(0.5, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_triangular",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .triangular(0.0, 1.0, 4.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_wald",
            Box::new(|| rep(&RandomState::new(7).unwrap().wald(1.5, 2.0, &[6]).unwrap())),
        ),
        (
            "rand_state_multinomial",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .multinomial(20, &[0.2, 0.3, 0.5], &[2])
                    .unwrap())
            }),
        ),
        (
            "rand_state_dirichlet",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .dirichlet(&[1.0, 2.0, 3.0], &[2])
                    .unwrap())
            }),
        ),
        (
            "rand_state_beta",
            Box::new(|| rep(&RandomState::new(7).unwrap().beta(2.0, 3.0, &[6]).unwrap())),
        ),
        (
            "rand_state_beta_small",
            Box::new(|| rep(&RandomState::new(7).unwrap().beta(0.5, 0.6, &[6]).unwrap())),
        ),
        (
            "rand_state_f",
            Box::new(|| rep(&RandomState::new(7).unwrap().f(3.0, 7.0, &[6]).unwrap())),
        ),
        (
            "rand_state_standard_t",
            Box::new(|| rep(&RandomState::new(7).unwrap().standard_t(5.0, &[6]).unwrap())),
        ),
        (
            "rand_state_laplace",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .laplace(1.0, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_gumbel",
            Box::new(|| rep(&RandomState::new(7).unwrap().gumbel(1.0, 2.0, &[6]).unwrap())),
        ),
        (
            "rand_state_logistic",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .logistic(1.0, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_rayleigh",
            Box::new(|| rep(&RandomState::new(7).unwrap().rayleigh(2.0, &[6]).unwrap())),
        ),
        (
            "rand_state_negative_binomial",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .negative_binomial(5.0, 0.4, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_noncentral_chisquare",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .noncentral_chisquare(3.0, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_noncentral_f",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .noncentral_f(3.0, 7.0, 2.0, &[6])
                    .unwrap())
            }),
        ),
        (
            "rand_state_random_integers",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .random_integers(1, 6, &[8])
                    .unwrap())
            }),
        ),
        (
            "rand_state_tomaxint",
            Box::new(|| {
                rep(&RandomState::new(7)
                    .unwrap()
                    .randint::<i64>(0, i128::from(i64::MAX), &[3])
                    .unwrap())
            }),
        ),
        (
            "rand_dxsm_raw",
            Box::new(|| {
                let mut p = PCG64DXSM::from_seed(12345);
                u64l((0..5).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_dxsm_advance",
            Box::new(|| {
                let mut p = PCG64DXSM::from_seed(5);
                p.advance(1000);
                u64l((0..3).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_dxsm_jumped",
            Box::new(|| {
                let mut p = PCG64DXSM::from_seed(5).jumped(1);
                u64l((0..3).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_dxsm_u32",
            Box::new(|| {
                rep(&Generator::new(PCG64DXSM::from_seed(3))
                    .integers::<u32>(0, 1 << 32, &[4], false)
                    .unwrap())
            }),
        ),
        (
            "rand_dxsm_normal",
            Box::new(|| rep(&Generator::new(PCG64DXSM::from_seed(3)).standard_normal(&[4]))),
        ),
        (
            "rand_sfc64_raw",
            Box::new(|| {
                let mut p = SFC64::from_seed(12345);
                u64l((0..5).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_sfc64_normal",
            Box::new(|| rep(&Generator::new(SFC64::from_seed(3)).standard_normal(&[4]))),
        ),
        (
            "rand_sfc64_integers_u8",
            Box::new(|| {
                rep(&Generator::new(SFC64::from_seed(3))
                    .integers::<u8>(0, 200, &[9], false)
                    .unwrap())
            }),
        ),
        (
            "rand_philox_raw",
            Box::new(|| {
                let mut p = Philox::from_seed(12345);
                u64l((0..9).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_philox_jumped",
            Box::new(|| {
                let mut p = Philox::from_seed(12345).jumped(2);
                u64l((0..5).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_philox_advance",
            Box::new(|| {
                let mut p = Philox::from_seed(12345);
                p.advance([7, 0, 0, 0]);
                u64l((0..5).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_philox_counter_key",
            Box::new(|| {
                let mut p = Philox::with_key_and_counter([1, 2], [5, 0, 0, 0]);
                u64l((0..5).map(|_| p.next_u64()).collect())
            }),
        ),
        (
            "rand_philox_random",
            Box::new(|| rep(&Generator::new(Philox::from_seed(3)).random(&[4]))),
        ),
        (
            "rand_philox_u32",
            Box::new(|| {
                rep(&Generator::new(Philox::from_seed(3))
                    .integers::<i32>(0, 1000, &[7], false)
                    .unwrap())
            }),
        ),
        (
            "rand_state_get_state",
            Box::new(|| {
                let (k, pos, h, g) = RandomState::new(9).unwrap().get_state();
                format!(
                    "['MT19937', {:?}, {pos}, {}, {}]",
                    &k[..3],
                    i32::from(h),
                    g.py_repr()
                )
            }),
        ),
        (
            "rand_state_set_state",
            Box::new(|| {
                let mut s = RandomState::new(9).unwrap();
                s.standard_normal(&[3]);
                let (k, pos, h, g) = s.get_state();
                let a = s.standard_normal(&[4]).to_vec();
                s.set_state(&k, pos, h, g).unwrap();
                let b = s.standard_normal(&[4]).to_vec();
                (a == b).py_repr()
            }),
        ),
        (
            "rand_state_state_after_gauss",
            Box::new(|| {
                let mut s = RandomState::new(9).unwrap();
                s.standard_normal(&[3]);
                let (_, pos, h, g) = s.get_state();
                format!("[{pos}, {}, {}]", i32::from(h), g.py_repr())
            }),
        ),
        (
            "rand_global_random_sample",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(Ok(random::random_sample(&[4])))
            }),
        ),
        (
            "rand_global_rand",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::rand(&[4]))
            }),
        ),
        (
            "rand_global_randn",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::randn(&[4]))
            }),
        ),
        (
            "rand_global_ranf",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::ranf(&[4]))
            }),
        ),
        (
            "rand_global_sample",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::sample(&[4]))
            }),
        ),
        (
            "rand_global_standard_normal",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::standard_normal(&[4]))
            }),
        ),
        (
            "rand_global_standard_exponential",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::standard_exponential(&[4]))
            }),
        ),
        (
            "rand_global_standard_cauchy",
            Box::new(|| {
                random::seed(7).unwrap();
                rep(&random::standard_cauchy(&[4]))
            }),
        ),
        (
            "rand_global_normal",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::normal(1.0, 2.0, &[4]))
            }),
        ),
        (
            "rand_global_uniform",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::uniform(-1.0, 3.0, &[4]))
            }),
        ),
        (
            "rand_global_exponential",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::exponential(2.0, &[4]))
            }),
        ),
        (
            "rand_global_standard_gamma",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::standard_gamma(2.5, &[4]))
            }),
        ),
        (
            "rand_global_gamma",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::gamma(2.5, 1.5, &[4]))
            }),
        ),
        (
            "rand_global_beta",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::beta(2.0, 3.0, &[4]))
            }),
        ),
        (
            "rand_global_chisquare",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::chisquare(3.0, &[4]))
            }),
        ),
        (
            "rand_global_f",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::f(3.0, 5.0, &[4]))
            }),
        ),
        (
            "rand_global_standard_t",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::standard_t(4.0, &[4]))
            }),
        ),
        (
            "rand_global_lognormal",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::lognormal(0.5, 0.25, &[4]))
            }),
        ),
        (
            "rand_global_pareto",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::pareto(3.0, &[4]))
            }),
        ),
        (
            "rand_global_weibull",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::weibull(1.5, &[4]))
            }),
        ),
        (
            "rand_global_power",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::power(2.0, &[4]))
            }),
        ),
        (
            "rand_global_laplace",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::laplace(0.0, 1.5, &[4]))
            }),
        ),
        (
            "rand_global_gumbel",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::gumbel(0.0, 1.5, &[4]))
            }),
        ),
        (
            "rand_global_logistic",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::logistic(0.0, 1.5, &[4]))
            }),
        ),
        (
            "rand_global_rayleigh",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::rayleigh(2.0, &[4]))
            }),
        ),
        (
            "rand_global_vonmises",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::vonmises(0.5, 2.0, &[4]))
            }),
        ),
        (
            "rand_global_wald",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::wald(1.0, 2.0, &[4]))
            }),
        ),
        (
            "rand_global_triangular",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::triangular(0.0, 1.0, 3.0, &[4]))
            }),
        ),
        (
            "rand_global_noncentral_chisquare",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::noncentral_chisquare(3.0, 2.0, &[4]))
            }),
        ),
        (
            "rand_global_noncentral_f",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::noncentral_f(3.0, 5.0, 2.0, &[4]))
            }),
        ),
        (
            "rand_global_poisson",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::poisson(4.5, &[4]))
            }),
        ),
        (
            "rand_global_negative_binomial",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::negative_binomial(5.0, 0.4, &[4]))
            }),
        ),
        (
            "rand_global_binomial",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::binomial(10, 0.3, &[4]))
            }),
        ),
        (
            "rand_global_hypergeometric",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::hypergeometric(7, 5, 6, &[4]))
            }),
        ),
        (
            "rand_global_geometric",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::geometric(0.3, &[4]))
            }),
        ),
        (
            "rand_global_logseries",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::logseries(0.6, &[4]))
            }),
        ),
        (
            "rand_global_zipf",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::zipf(2.5, &[4]))
            }),
        ),
        (
            "rand_global_multinomial",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::multinomial(10, &[0.2, 0.3, 0.5], &[2]))
            }),
        ),
        (
            "rand_global_dirichlet",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::dirichlet(&[1.0, 2.0, 3.0], &[2]))
            }),
        ),
        (
            "rand_global_multivariate_normal",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::multivariate_normal(
                    &[0.0, 1.0],
                    &NdArray::from_vec(vec![1.0, 0.5, 0.5, 2.0], &[2, 2]).unwrap(),
                    &[3],
                ))
            }),
        ),
        (
            "rand_global_random_integers",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::random_integers(1, 6, &[4]))
            }),
        ),
        (
            "rand_global_randint",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::randint::<i64>(0, 10, &[4]))
            }),
        ),
        (
            "rand_global_permutation",
            Box::new(|| {
                random::seed(7).unwrap();
                format!(
                    "[{}]",
                    random::permutation(6)
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "rand_global_choice",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::choice(5, &[4], false, None))
            }),
        ),
        (
            "rand_global_choice_p",
            Box::new(|| {
                random::seed(7).unwrap();
                arr(random::choice(4, &[5], true, Some(&[0.1, 0.2, 0.3, 0.4])))
            }),
        ),
        (
            "rand_global_bytes",
            Box::new(|| {
                random::seed(7).unwrap();
                random::bytes(6)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    .py_repr()
            }),
        ),
        (
            "rand_global_shuffle",
            Box::new(|| {
                random::seed(7).unwrap();
                {
                    let mut v: Vec<i64> = (0..8).collect();
                    random::shuffle(&mut v);
                    format!(
                        "[{}]",
                        v.iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            }),
        ),
        (
            "rand_global_get_state",
            Box::new(|| {
                random::seed(7).unwrap();
                let (k, pos, h, g) = random::get_state();
                format!(
                    "['MT19937', {:?}, {pos}, {}, {}]",
                    &k[..3],
                    i32::from(h),
                    g.py_repr()
                )
            }),
        ),
        (
            "rand_global_set_state",
            Box::new(|| {
                random::seed(7).unwrap();
                random::randn(&[3]);
                let (k, pos, h, g) = random::get_state();
                let a = random::randn(&[4]).to_vec();
                random::set_state(&k, pos, h, g).unwrap();
                let b = random::randn(&[4]).to_vec();
                (a == b).py_repr()
            }),
        ),
    ]
}

fn sg12(v: f64) -> f64 {
    format!("{v:.11e}").parse().unwrap_or(f64::NAN)
}
