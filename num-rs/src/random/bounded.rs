//! Bounded integers: masked rejection and Lemire's method, as in `distributions.c`.

use super::bitgen::BitGenerator;

pub(super) fn gen_mask(max: u64) -> u64 {
    let mut mask = max;
    for shift in [1, 2, 4, 8, 16, 32] {
        mask |= mask >> shift;
    }
    mask
}

/// `random_interval(bitgen, max)`: a value in `[0, max]` by masked rejection.
pub(super) fn interval<B: BitGenerator>(b: &mut B, max: u64) -> u64 {
    if max == 0 {
        return 0;
    }
    let mask = gen_mask(max);
    if max <= 0xFFFF_FFFF {
        loop {
            let v = u64::from(b.next_u32()) & mask;
            if v <= max {
                return v;
            }
        }
    }
    loop {
        let v = b.next_u64() & mask;
        if v <= max {
            return v;
        }
    }
}

fn lemire64<B: BitGenerator>(b: &mut B, rng: u64) -> u64 {
    let rng_excl = rng.wrapping_add(1);
    let mut m = u128::from(b.next_u64()) * u128::from(rng_excl);
    let mut leftover = m as u64;
    if leftover < rng_excl {
        let threshold = (u64::MAX - rng) % rng_excl;
        while leftover < threshold {
            m = u128::from(b.next_u64()) * u128::from(rng_excl);
            leftover = m as u64;
        }
    }
    (m >> 64) as u64
}

fn lemire32<B: BitGenerator>(b: &mut B, rng: u32) -> u32 {
    let rng_excl = rng.wrapping_add(1);
    let mut m = u64::from(b.next_u32()) * u64::from(rng_excl);
    let mut leftover = m as u32;
    if leftover < rng_excl {
        let threshold = (u32::MAX - rng) % rng_excl;
        while leftover < threshold {
            m = u64::from(b.next_u32()) * u64::from(rng_excl);
            leftover = m as u32;
        }
    }
    (m >> 32) as u32
}

/// A buffer of the pieces of a 32-bit draw (`buffered_uint16`, `buffered_uint8`).
#[derive(Default)]
pub(super) struct Buffer {
    buf: u32,
    count: u32,
}

impl Buffer {
    fn u16<B: BitGenerator>(&mut self, b: &mut B) -> u16 {
        if self.count == 0 {
            self.buf = b.next_u32();
            self.count = 1;
        } else {
            self.buf >>= 16;
            self.count -= 1;
        }
        self.buf as u16
    }

    fn u8<B: BitGenerator>(&mut self, b: &mut B) -> u8 {
        if self.count == 0 {
            self.buf = b.next_u32();
            self.count = 3;
        } else {
            self.buf >>= 8;
            self.count -= 1;
        }
        self.buf as u8
    }

    fn bit<B: BitGenerator>(&mut self, b: &mut B) -> bool {
        if self.count == 0 {
            self.buf = b.next_u32();
            self.count = 31;
        } else {
            self.buf >>= 1;
            self.count -= 1;
        }
        self.buf & 1 != 0
    }
}

/// `random_bounded_uint64_fill`: `cnt` values of `off + [0, rng]`.
pub(super) fn fill_u64<B: BitGenerator>(
    b: &mut B,
    off: u64,
    rng: u64,
    cnt: usize,
    masked: bool,
) -> Vec<u64> {
    if rng == 0 {
        return vec![off; cnt];
    }
    if rng <= 0xFFFF_FFFF {
        if rng == 0xFFFF_FFFF {
            return (0..cnt)
                .map(|_| off.wrapping_add(u64::from(b.next_u32())))
                .collect();
        }
        let mask = gen_mask(rng);
        return (0..cnt)
            .map(|_| {
                let v = if masked {
                    loop {
                        let v = u64::from(b.next_u32()) & mask;
                        if v <= rng {
                            break v;
                        }
                    }
                } else {
                    u64::from(lemire32(b, rng as u32))
                };
                off.wrapping_add(v)
            })
            .collect();
    }
    if rng == u64::MAX {
        return (0..cnt).map(|_| off.wrapping_add(b.next_u64())).collect();
    }
    let mask = gen_mask(rng);
    (0..cnt)
        .map(|_| {
            let v = if masked {
                loop {
                    let v = b.next_u64() & mask;
                    if v <= rng {
                        break v;
                    }
                }
            } else {
                lemire64(b, rng)
            };
            off.wrapping_add(v)
        })
        .collect()
}

/// `random_bounded_uint32_fill`.
pub(super) fn fill_u32<B: BitGenerator>(
    b: &mut B,
    off: u32,
    rng: u32,
    cnt: usize,
    masked: bool,
) -> Vec<u32> {
    if rng == 0 {
        return vec![off; cnt];
    }
    if rng == u32::MAX {
        return (0..cnt).map(|_| off.wrapping_add(b.next_u32())).collect();
    }
    let mask = gen_mask(u64::from(rng)) as u32;
    (0..cnt)
        .map(|_| {
            let v = if masked {
                loop {
                    let v = b.next_u32() & mask;
                    if v <= rng {
                        break v;
                    }
                }
            } else {
                lemire32(b, rng)
            };
            off.wrapping_add(v)
        })
        .collect()
}

/// `random_bounded_uint16_fill`.
pub(super) fn fill_u16<B: BitGenerator>(
    b: &mut B,
    off: u16,
    rng: u16,
    cnt: usize,
    masked: bool,
) -> Vec<u16> {
    let mut buf = Buffer::default();
    if rng == 0 {
        return vec![off; cnt];
    }
    if rng == u16::MAX {
        return (0..cnt).map(|_| off.wrapping_add(buf.u16(b))).collect();
    }
    let mask = gen_mask(u64::from(rng)) as u16;
    let excl = rng + 1;
    (0..cnt)
        .map(|_| {
            let v = if masked {
                loop {
                    let v = buf.u16(b) & mask;
                    if v <= rng {
                        break v;
                    }
                }
            } else {
                let mut m = u32::from(buf.u16(b)) * u32::from(excl);
                let mut leftover = m as u16;
                if leftover < excl {
                    let threshold = (u16::MAX - rng) % excl;
                    while leftover < threshold {
                        m = u32::from(buf.u16(b)) * u32::from(excl);
                        leftover = m as u16;
                    }
                }
                (m >> 16) as u16
            };
            off.wrapping_add(v)
        })
        .collect()
}

/// `random_bounded_uint8_fill`.
pub(super) fn fill_u8<B: BitGenerator>(
    b: &mut B,
    off: u8,
    rng: u8,
    cnt: usize,
    masked: bool,
) -> Vec<u8> {
    let mut buf = Buffer::default();
    if rng == 0 {
        return vec![off; cnt];
    }
    if rng == u8::MAX {
        return (0..cnt).map(|_| off.wrapping_add(buf.u8(b))).collect();
    }
    let mask = gen_mask(u64::from(rng)) as u8;
    let excl = rng + 1;
    (0..cnt)
        .map(|_| {
            let v = if masked {
                loop {
                    let v = buf.u8(b) & mask;
                    if v <= rng {
                        break v;
                    }
                }
            } else {
                let mut m = u16::from(buf.u8(b)) * u16::from(excl);
                let mut leftover = m as u8;
                if leftover < excl {
                    let threshold = (u8::MAX - rng) % excl;
                    while leftover < threshold {
                        m = u16::from(buf.u8(b)) * u16::from(excl);
                        leftover = m as u8;
                    }
                }
                (m >> 8) as u8
            };
            off.wrapping_add(v)
        })
        .collect()
}

/// `random_bounded_bool_fill`.
pub(super) fn fill_bool<B: BitGenerator>(b: &mut B, off: bool, rng: bool, cnt: usize) -> Vec<bool> {
    let mut buf = Buffer::default();
    (0..cnt)
        .map(|_| if rng { buf.bit(b) } else { off })
        .collect()
}

/// `random_bounded_uint64(bitgen, off, rng, mask, use_masked)` for one value (used by `choice` and `shuffle`).
pub(super) fn one_u64<B: BitGenerator>(b: &mut B, off: u64, rng: u64, masked: bool) -> u64 {
    if rng == 0 {
        return off;
    }
    if rng <= 0xFFFF_FFFF {
        if rng == 0xFFFF_FFFF {
            return off + u64::from(b.next_u32());
        }
        if masked {
            let mask = gen_mask(rng);
            return off
                + loop {
                    let v = u64::from(b.next_u32()) & mask;
                    if v <= rng {
                        break v;
                    }
                };
        }
        return off + u64::from(lemire32(b, rng as u32));
    }
    if rng == u64::MAX {
        return off.wrapping_add(b.next_u64());
    }
    if masked {
        let mask = gen_mask(rng);
        return off
            + loop {
                let v = b.next_u64() & mask;
                if v <= rng {
                    break v;
                }
            };
    }
    off + lemire64(b, rng)
}
