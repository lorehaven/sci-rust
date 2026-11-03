//! Bit generators and `SeedSequence`.

use std::collections::hash_map::RandomState as OsRandom;
use std::hash::{BuildHasher, Hasher};

use crate::error::{NumError, Result};

/// A source of random bits: what NumPy's `BitGenerator` hands to a `Generator`.
pub trait BitGenerator {
    /// The next 32 random bits.
    fn next_u32(&mut self) -> u32;
    /// The next 64 random bits.
    fn next_u64(&mut self) -> u64;
    /// The next double in `[0, 1)` (53 bits).
    fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
    /// The next float in `[0, 1)` (24 bits).
    fn next_float(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

/// `numpy.random.SeedSequence`: mixes entropy into the state of a bit generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence {
    entropy: Vec<u32>,
    spawn_key: Vec<u32>,
    pool_size: usize,
    n_children_spawned: u32,
    pool: Vec<u32>,
}

fn int_to_words(mut n: u128) -> Vec<u32> {
    if n == 0 {
        return vec![0];
    }
    let mut words = Vec::new();
    while n > 0 {
        words.push((n & 0xFFFF_FFFF) as u32);
        n >>= 32;
    }
    words
}

impl SeedSequence {
    /// `SeedSequence(entropy)` from an integer.
    #[must_use]
    pub fn new(entropy: u128) -> Self {
        Self::from_words(&int_to_words(entropy), &[], 4, 0)
    }

    /// `SeedSequence([a, b, ...])` from a sequence of non-negative integers (each one or more 32-bit words, lowest first).
    #[must_use]
    pub fn from_sequence(entropy: &[u128]) -> Self {
        let words: Vec<u32> = entropy.iter().flat_map(|&n| int_to_words(n)).collect();
        Self::from_words(&words, &[], 4, 0)
    }

    /// `SeedSequence(None)`: entropy from the operating system.
    #[must_use]
    pub fn from_os_entropy() -> Self {
        let state = OsRandom::new();
        let words: Vec<u32> = (0..4)
            .map(|i| {
                let mut h = state.build_hasher();
                h.write_u32(i);
                (h.finish() & 0xFFFF_FFFF) as u32
            })
            .collect();
        Self::from_words(&words, &[], 4, 0)
    }

    /// `SeedSequence(entropy, spawn_key=..., pool_size=..., n_children_spawned=...)` from words.
    #[must_use]
    pub fn from_words(
        entropy: &[u32],
        spawn_key: &[u32],
        pool_size: usize,
        n_children_spawned: u32,
    ) -> Self {
        let mut run = entropy.to_vec();
        if !spawn_key.is_empty() && run.len() < pool_size {
            run.resize(pool_size, 0);
        }
        run.extend_from_slice(spawn_key);
        let mut pool = vec![0_u32; pool_size];
        let mut hash_const = INIT_A;
        for (i, slot) in pool.iter_mut().enumerate() {
            *slot = hashmix(run.get(i).copied().unwrap_or(0), &mut hash_const);
        }
        for i_src in 0..pool_size {
            for i_dst in 0..pool_size {
                if i_src != i_dst {
                    let h = hashmix(pool[i_src], &mut hash_const);
                    pool[i_dst] = mix(pool[i_dst], h);
                }
            }
        }
        for &word in run.iter().skip(pool_size) {
            for slot in &mut pool {
                let h = hashmix(word, &mut hash_const);
                *slot = mix(*slot, h);
            }
        }
        Self {
            entropy: entropy.to_vec(),
            spawn_key: spawn_key.to_vec(),
            pool_size,
            n_children_spawned,
            pool,
        }
    }

    /// `generate_state(n_words, np.uint32)`.
    #[must_use]
    pub fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        let mut hash_const = INIT_B;
        (0..n_words)
            .map(|i| {
                let mut data = self.pool[i % self.pool.len()] ^ hash_const;
                hash_const = hash_const.wrapping_mul(MULT_B);
                data = data.wrapping_mul(hash_const);
                data ^ (data >> XSHIFT)
            })
            .collect()
    }

    /// `generate_state(n_words, np.uint64)`.
    #[must_use]
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let words = self.generate_state_u32(2 * n_words);
        (0..n_words)
            .map(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32))
            .collect()
    }

    /// `spawn(n_children)`: independent child sequences.
    pub fn spawn(&mut self, n_children: usize) -> Vec<Self> {
        let children = (0..n_children)
            .map(|i| {
                let mut key = self.spawn_key.clone();
                key.push(self.n_children_spawned + u32::try_from(i).unwrap_or(u32::MAX));
                Self::from_words(&self.entropy, &key, self.pool_size, 0)
            })
            .collect();
        self.n_children_spawned += u32::try_from(n_children).unwrap_or(u32::MAX);
        children
    }

    /// `pool`: the mixed entropy.
    #[must_use]
    pub fn pool(&self) -> &[u32] {
        &self.pool
    }

    /// `spawn_key`.
    #[must_use]
    pub fn spawn_key(&self) -> &[u32] {
        &self.spawn_key
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// PCG64
// ---------------------------------------------------------------------------------------------------------------------

const PCG_MULT: u128 = (2_549_297_995_355_413_924_u128 << 64) + 4_865_540_595_714_422_341_u128;

/// `numpy.random.PCG64`: the default bit generator (PCG XSL RR 128/64).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PCG64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
    seed_seq: Option<SeedSequence>,
}

impl PCG64 {
    /// `PCG64(seed)` from a `SeedSequence`.
    #[must_use]
    pub fn new(seed: &SeedSequence) -> Self {
        let val = seed.generate_state_u64(4);
        let s = (u128::from(val[0]) << 64) | u128::from(val[1]);
        let i = (u128::from(val[2]) << 64) | u128::from(val[3]);
        let mut rng = Self::from_state_and_stream(s, i);
        rng.seed_seq = Some(seed.clone());
        rng
    }

    /// `PCG64(int)`.
    #[must_use]
    pub fn from_seed(seed: u128) -> Self {
        Self::new(&SeedSequence::new(seed))
    }

    /// `pcg64_srandom_r(initstate, initseq)`.
    #[must_use]
    pub fn from_state_and_stream(initstate: u128, initseq: u128) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
            seed_seq: None,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    /// `advance(delta)`: as if `delta` draws had happened.
    pub fn advance(&mut self, delta: u128) -> &mut Self {
        let (mut delta, mut cur_mult, mut cur_plus) = (delta, PCG_MULT, self.inc);
        let (mut acc_mult, mut acc_plus) = (1_u128, 0_u128);
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta /= 2;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
        self
    }

    /// `jumped(jumps)`: a copy advanced by `jumps` times the jump size (about 2^128 / golden ratio).
    #[must_use]
    pub fn jumped(&self, jumps: u128) -> Self {
        let mut other = self.clone();
        other.advance(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835_u128.wrapping_mul(jumps));
        other
    }

    /// `state`: the state and the increment.
    #[must_use]
    pub const fn state(&self) -> (u128, u128) {
        (self.state, self.inc)
    }

    /// Sets the state and the increment (`state = {...}`).
    pub fn set_state(&mut self, state: u128, inc: u128) {
        self.state = state;
        self.inc = inc;
        self.has_uint32 = false;
        self.uinteger = 0;
    }
}

impl BitGenerator for PCG64 {
    fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// MT19937
// ---------------------------------------------------------------------------------------------------------------------

const MT_N: usize = 624;
const MT_M: usize = 397;

/// `numpy.random.MT19937`: the Mersenne Twister.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MT19937 {
    key: [u32; MT_N],
    pos: usize,
    seed_seq: Option<SeedSequence>,
}

impl MT19937 {
    /// `MT19937(seed)` from a `SeedSequence`.
    #[must_use]
    pub fn new(seed: &SeedSequence) -> Self {
        let val = seed.generate_state_u32(MT_N);
        let mut key = [0_u32; MT_N];
        key[0] = 0x8000_0000;
        key[1..].copy_from_slice(&val[1..]);
        Self {
            key,
            pos: MT_N - 1,
            seed_seq: Some(seed.clone()),
        }
    }

    /// `MT19937(int)`.
    #[must_use]
    pub fn from_seed(seed: u128) -> Self {
        Self::new(&SeedSequence::new(seed))
    }

    /// `RandomState(seed)`'s seeding: `init_genrand` of a 32-bit integer.
    ///
    /// # Errors
    /// `ValueError` if the seed does not fit 32 bits.
    pub fn legacy_seed(seed: u64) -> Result<Self> {
        if seed > u64::from(u32::MAX) {
            return Err(NumError::value("Seed must be between 0 and 2**32 - 1"));
        }
        let mut key = [0_u32; MT_N];
        let mut s = seed as u32;
        for (pos, slot) in key.iter_mut().enumerate() {
            *slot = s;
            s = 1_812_433_253_u32
                .wrapping_mul(s ^ (s >> 30))
                .wrapping_add(pos as u32 + 1);
        }
        Ok(Self {
            key,
            pos: MT_N,
            seed_seq: None,
        })
    }

    /// `RandomState(array)`'s seeding: `init_by_array`.
    ///
    /// # Errors
    /// `ValueError` for an empty array.
    pub fn legacy_seed_array(init_key: &[u32]) -> Result<Self> {
        if init_key.is_empty() {
            return Err(NumError::value("Seed must be non-empty"));
        }
        let mut mt = Self::legacy_seed(19_650_218)?;
        let key = &mut mt.key;
        let (mut i, mut j) = (1_usize, 0_usize);
        for _ in 0..MT_N.max(init_key.len()) {
            let prev = key[i - 1];
            key[i] = (key[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= MT_N {
                key[0] = key[MT_N - 1];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
        }
        for _ in 0..MT_N - 1 {
            let prev = key[i - 1];
            key[i] = (key[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= MT_N {
                key[0] = key[MT_N - 1];
                i = 1;
            }
        }
        key[0] = 0x8000_0000;
        mt.pos = MT_N;
        Ok(mt)
    }

    fn generate(&mut self) {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        let k = &mut self.key;
        let twist = |y: u32| (y >> 1) ^ (0_u32.wrapping_sub(y & 1) & MATRIX_A);
        for i in 0..MT_N - MT_M {
            let y = (k[i] & UPPER) | (k[i + 1] & LOWER);
            k[i] = k[i + MT_M] ^ twist(y);
        }
        for i in MT_N - MT_M..MT_N - 1 {
            let y = (k[i] & UPPER) | (k[i + 1] & LOWER);
            k[i] = k[i + MT_M - MT_N] ^ twist(y);
        }
        let y = (k[MT_N - 1] & UPPER) | (k[0] & LOWER);
        k[MT_N - 1] = k[MT_M - 1] ^ twist(y);
        self.pos = 0;
    }

    fn get_coef(poly: &[u32], deg: usize) -> bool {
        poly[deg >> 5] & (1 << (deg & 31)) != 0
    }

    fn gen_next(&mut self) {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX_A: u32 = 0x9908_b0df;
        let num = self.pos;
        let mag = |y: u32| if y & 1 == 1 { MATRIX_A } else { 0 };
        let k = &mut self.key;
        if num < MT_N - MT_M {
            let y = (k[num] & UPPER) | (k[num + 1] & LOWER);
            k[num] = k[num + MT_M] ^ (y >> 1) ^ mag(y);
            self.pos += 1;
        } else if num < MT_N - 1 {
            let y = (k[num] & UPPER) | (k[num + 1] & LOWER);
            k[num] = k[num + MT_M - MT_N] ^ (y >> 1) ^ mag(y);
            self.pos += 1;
        } else if num == MT_N - 1 {
            let y = (k[MT_N - 1] & UPPER) | (k[0] & LOWER);
            k[MT_N - 1] = k[MT_M - 1] ^ (y >> 1) ^ mag(y);
            self.pos = 0;
        }
    }

    fn add_state(&mut self, other: &Self) {
        let (pt1, pt2) = (self.pos, other.pos);
        let wrap = |i: usize, p: usize| (i + p) % MT_N;
        for i in 0..MT_N {
            // the element of the sequence `i` steps on from each position
            self.key[wrap(i, pt1)] ^= other.key[wrap(i, pt2)];
        }
    }

    fn jump_state(&mut self) {
        let poly = &super::mt_poly::POLY_COEF;
        if self.pos >= MT_N {
            self.pos = 0;
        }
        let mut i = 19_936;
        while !Self::get_coef(poly, i) {
            i -= 1;
        }
        let mut temp = self.clone();
        if i > 0 {
            temp.gen_next();
            i -= 1;
            while i > 0 {
                if Self::get_coef(poly, i) {
                    temp.add_state(self);
                }
                temp.gen_next();
                i -= 1;
            }
            if Self::get_coef(poly, 0) {
                temp.add_state(self);
            }
        }
        *self = temp;
    }

    /// `jumped(jumps)`: a copy advanced by `jumps` times 2^128 draws.
    #[must_use]
    pub fn jumped(&self, jumps: usize) -> Self {
        let mut other = self.clone();
        for _ in 0..jumps {
            other.jump_state();
        }
        other
    }

    /// `state`: the key and the position.
    #[must_use]
    pub fn state(&self) -> (&[u32], usize) {
        (&self.key, self.pos)
    }

    /// Sets the key and the position.
    ///
    /// # Errors
    /// `ValueError` unless the key has 624 words and the position is at most 624.
    pub fn set_state(&mut self, key: &[u32], pos: usize) -> Result<()> {
        if key.len() != MT_N || pos > MT_N {
            return Err(NumError::value(
                "state must be 624 words and a position of at most 624",
            ));
        }
        self.key.copy_from_slice(key);
        self.pos = pos;
        Ok(())
    }
}

impl BitGenerator for MT19937 {
    fn next_u32(&mut self) -> u32 {
        if self.pos == MT_N {
            self.generate();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn next_u64(&mut self) -> u64 {
        let hi = u64::from(self.next_u32());
        (hi << 32) | u64::from(self.next_u32())
    }

    fn next_double(&mut self) -> f64 {
        let a = self.next_u32() >> 5;
        let b = self.next_u32() >> 6;
        (f64::from(a) * 67_108_864.0 + f64::from(b)) / 9_007_199_254_740_992.0
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// PCG64DXSM
// ---------------------------------------------------------------------------------------------------------------------

const PCG_CHEAP_MULT: u128 = 0xda94_2042_e4dd_58b5;

/// `numpy.random.PCG64DXSM`: PCG with the DXSM output function and a cheap multiplier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PCG64DXSM {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
    seed_seq: Option<SeedSequence>,
}

impl PCG64DXSM {
    /// `PCG64DXSM(seed)` from a `SeedSequence`.
    #[must_use]
    pub fn new(seed: &SeedSequence) -> Self {
        let val = seed.generate_state_u64(4);
        let s = (u128::from(val[0]) << 64) | u128::from(val[1]);
        let i = (u128::from(val[2]) << 64) | u128::from(val[3]);
        // NumPy seeds this generator with the default multiplier (`pcg64_srandom_r`), and steps it with the cheap one.
        let inc = (i << 1) | 1;
        let first = inc;
        let state = first
            .wrapping_add(s)
            .wrapping_mul(PCG_MULT)
            .wrapping_add(inc);
        Self {
            state,
            inc,
            has_uint32: false,
            uinteger: 0,
            seed_seq: Some(seed.clone()),
        }
    }

    /// `PCG64DXSM(int)`.
    #[must_use]
    pub fn from_seed(seed: u128) -> Self {
        Self::new(&SeedSequence::new(seed))
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_CHEAP_MULT)
            .wrapping_add(self.inc);
    }

    /// `advance(delta)`.
    pub fn advance(&mut self, delta: u128) -> &mut Self {
        let (mut delta, mut cur_mult, mut cur_plus) = (delta, PCG_CHEAP_MULT, self.inc);
        let (mut acc_mult, mut acc_plus) = (1_u128, 0_u128);
        while delta > 0 {
            if delta & 1 == 1 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta /= 2;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
        self
    }

    /// `jumped(jumps)`.
    #[must_use]
    pub fn jumped(&self, jumps: u128) -> Self {
        let mut other = self.clone();
        other.advance(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835_u128.wrapping_mul(jumps));
        other
    }

    /// `state`: the state and the increment.
    #[must_use]
    pub const fn state(&self) -> (u128, u128) {
        (self.state, self.inc)
    }
}

impl BitGenerator for PCG64DXSM {
    fn next_u64(&mut self) -> u64 {
        let mut hi = (self.state >> 64) as u64;
        let lo = (self.state as u64) | 1;
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(0xda94_2042_e4dd_58b5);
        hi ^= hi >> 48;
        hi = hi.wrapping_mul(lo);
        self.step();
        hi
    }

    fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SFC64
// ---------------------------------------------------------------------------------------------------------------------

/// `numpy.random.SFC64`: Chris Doty-Humphrey's small fast chaotic generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SFC64 {
    s: [u64; 4],
    has_uint32: bool,
    uinteger: u32,
    seed_seq: Option<SeedSequence>,
}

impl SFC64 {
    /// `SFC64(seed)` from a `SeedSequence`.
    #[must_use]
    pub fn new(seed: &SeedSequence) -> Self {
        let val = seed.generate_state_u64(3);
        let mut rng = Self {
            s: [val[0], val[1], val[2], 1],
            has_uint32: false,
            uinteger: 0,
            seed_seq: Some(seed.clone()),
        };
        for _ in 0..12 {
            rng.next();
        }
        rng
    }

    /// `SFC64(int)`.
    #[must_use]
    pub fn from_seed(seed: u128) -> Self {
        Self::new(&SeedSequence::new(seed))
    }

    /// `state`: the four words of the state.
    #[must_use]
    pub const fn state(&self) -> [u64; 4] {
        self.s
    }

    fn next(&mut self) -> u64 {
        let tmp = self.s[0].wrapping_add(self.s[1]).wrapping_add(self.s[3]);
        self.s[3] = self.s[3].wrapping_add(1);
        self.s[0] = self.s[1] ^ (self.s[1] >> 11);
        self.s[1] = self.s[2].wrapping_add(self.s[2] << 3);
        self.s[2] = self.s[2].rotate_left(24).wrapping_add(tmp);
        tmp
    }
}

impl BitGenerator for SFC64 {
    fn next_u64(&mut self) -> u64 {
        self.next()
    }

    fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Philox
// ---------------------------------------------------------------------------------------------------------------------

/// `numpy.random.Philox`: the counter-based Philox-4x64-10 generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Philox {
    ctr: [u64; 4],
    key: [u64; 2],
    buffer: [u64; 4],
    buffer_pos: usize,
    has_uint32: bool,
    uinteger: u32,
    seed_seq: Option<SeedSequence>,
}

impl Philox {
    /// `Philox(seed)` from a `SeedSequence`, counter zero.
    #[must_use]
    pub fn new(seed: &SeedSequence) -> Self {
        let key = seed.generate_state_u64(2);
        let mut rng = Self::with_key_and_counter([key[0], key[1]], [0; 4]);
        rng.seed_seq = Some(seed.clone());
        rng
    }

    /// `Philox(int)`.
    #[must_use]
    pub fn from_seed(seed: u128) -> Self {
        Self::new(&SeedSequence::new(seed))
    }

    /// `Philox(key=..., counter=...)`.
    #[must_use]
    pub fn with_key_and_counter(key: [u64; 2], ctr: [u64; 4]) -> Self {
        Self {
            ctr,
            key,
            buffer: [0; 4],
            buffer_pos: 4,
            has_uint32: false,
            uinteger: 0,
            seed_seq: None,
        }
    }

    /// `state`: the counter, the key, the buffer and the position in it.
    #[must_use]
    pub const fn state(&self) -> ([u64; 4], [u64; 2], [u64; 4], usize) {
        (self.ctr, self.key, self.buffer, self.buffer_pos)
    }

    fn rounds(&self) -> [u64; 4] {
        let mut ctr = self.ctr;
        let mut key = self.key;
        for round in 0..10 {
            if round > 0 {
                key[0] = key[0].wrapping_add(0x9E37_79B9_7F4A_7C15);
                key[1] = key[1].wrapping_add(0xBB67_AE85_84CA_A73B);
            }
            let p0 = u128::from(0xD2E7_470E_E14C_6C93_u64) * u128::from(ctr[0]);
            let p1 = u128::from(0xCA5A_8263_9512_1157_u64) * u128::from(ctr[2]);
            let (hi0, lo0) = ((p0 >> 64) as u64, p0 as u64);
            let (hi1, lo1) = ((p1 >> 64) as u64, p1 as u64);
            ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        }
        ctr
    }

    /// `jumped(jumps)`: a copy as if `jumps * 2**128` draws had been made.
    #[must_use]
    pub fn jumped(&self, jumps: u64) -> Self {
        let mut other = self.clone();
        for _ in 0..jumps {
            other.ctr[2] = other.ctr[2].wrapping_add(1);
            if other.ctr[2] == 0 {
                other.ctr[3] = other.ctr[3].wrapping_add(1);
            }
        }
        other.buffer_pos = 4;
        other.has_uint32 = false;
        other.uinteger = 0;
        other
    }

    /// `advance(delta)`: adds `delta` (as four 64-bit words, lowest first) to the counter.
    pub fn advance(&mut self, delta: [u64; 4]) -> &mut Self {
        let mut carry = false;
        for (i, &step) in delta.iter().enumerate() {
            if carry {
                self.ctr[i] = self.ctr[i].wrapping_add(1);
                carry = self.ctr[i] == 0;
            }
            let orig = self.ctr[i];
            self.ctr[i] = self.ctr[i].wrapping_add(step);
            if self.ctr[i] < orig && !carry {
                carry = true;
            }
        }
        self.buffer_pos = 4;
        self.has_uint32 = false;
        self.uinteger = 0;
        self
    }
}

impl BitGenerator for Philox {
    fn next_u64(&mut self) -> u64 {
        if self.buffer_pos < 4 {
            let out = self.buffer[self.buffer_pos];
            self.buffer_pos += 1;
            return out;
        }
        for i in 0..4 {
            self.ctr[i] = self.ctr[i].wrapping_add(1);
            if self.ctr[i] != 0 {
                break;
            }
        }
        self.buffer = self.rounds();
        self.buffer_pos = 1;
        self.buffer[0]
    }

    fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xFFFF_FFFF) as u32
    }
}

/// A bit generator that is made from a `SeedSequence`, and can make independent ones from its own (`spawn`).
pub trait Spawnable: BitGenerator + Sized {
    /// `Type(seed_seq)`.
    fn from_seed_sequence(seed: &SeedSequence) -> Self;

    /// `bit_generator.seed_seq`: the sequence it was made from (none when it was seeded another way).
    fn seed_seq(&mut self) -> Option<&mut SeedSequence>;

    /// `bit_generator.spawn(n_children)`: new generators with independent streams.
    ///
    /// # Errors
    /// `TypeError` if the generator was not made from a `SeedSequence`.
    fn spawn(&mut self, n_children: usize) -> Result<Vec<Self>> {
        let children = self
            .seed_seq()
            .ok_or_else(|| {
                NumError::new(
                    crate::error::ErrorKind::Type,
                    "The underlying SeedSequence does not implement spawn.",
                )
            })?
            .spawn(n_children);
        Ok(children.iter().map(Self::from_seed_sequence).collect())
    }
}

macro_rules! spawnable {
    ($($t:ty),*) => {$(impl Spawnable for $t {
        fn from_seed_sequence(seed: &SeedSequence) -> Self { Self::new(seed) }
        fn seed_seq(&mut self) -> Option<&mut SeedSequence> { self.seed_seq.as_mut() }
    })*};
}
spawnable!(PCG64, PCG64DXSM, MT19937, Philox, SFC64);
