//! DEFLATE (RFC 1951), for the compressed members of `.npz` files: a decoder for any stream, and an encoder that uses
//! LZ77 matches with the fixed Huffman code.

use crate::error::{NumError, Result};

fn bad(what: &str) -> NumError {
    NumError::value(format!("invalid compressed data: {what}"))
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
}

impl Bits<'_> {
    fn read(&mut self, n: u32) -> Result<u32> {
        let mut value = 0;
        for i in 0..n {
            let byte = *self
                .data
                .get(self.pos)
                .ok_or_else(|| bad("unexpected end"))?;
            value |= u32::from((byte >> self.bit) & 1) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.pos += 1;
            }
        }
        Ok(value)
    }
}

/// A canonical Huffman code: the number of codes of each length and the symbols in code order.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Self {
        let mut counts = [0_u16; 16];
        for &l in lengths {
            counts[usize::from(l)] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0_u16; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0_u16; lengths.len()];
        for (symbol, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[usize::from(offsets[usize::from(l)])] = symbol as u16;
                offsets[usize::from(l)] += 1;
            }
        }
        Self { counts, symbols }
    }

    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16> {
        let (mut code, mut first, mut index) = (0_i32, 0_i32, 0_i32);
        for len in 1..16 {
            code |= bits.read(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self
                    .symbols
                    .get((index + (code - first)) as usize)
                    .copied()
                    .ok_or_else(|| bad("symbol"));
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(bad("code"))
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Decompresses a raw DEFLATE stream.
///
/// # Errors
/// `ValueError` for a stream that is not valid DEFLATE.
pub fn inflate(data: &[u8]) -> Result<Vec<u8>> {
    let mut bits = Bits {
        data,
        pos: 0,
        bit: 0,
    };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = bits.read(1)?;
        match bits.read(2)? {
            0 => {
                if bits.bit != 0 {
                    bits.bit = 0;
                    bits.pos += 1;
                }
                let head = data
                    .get(bits.pos..bits.pos + 4)
                    .ok_or_else(|| bad("stored block"))?;
                let len = usize::from(u16::from_le_bytes([head[0], head[1]]));
                bits.pos += 4;
                out.extend_from_slice(
                    data.get(bits.pos..bits.pos + len)
                        .ok_or_else(|| bad("stored block"))?,
                );
                bits.pos += len;
            }
            kind @ (1 | 2) => {
                let (lit, dist) = if kind == 1 {
                    let mut lengths = [0_u8; 288];
                    lengths[..144].fill(8);
                    lengths[144..256].fill(9);
                    lengths[256..280].fill(7);
                    lengths[280..].fill(8);
                    (Huffman::new(&lengths), Huffman::new(&[5; 30]))
                } else {
                    let hlit = bits.read(5)? as usize + 257;
                    let hdist = bits.read(5)? as usize + 1;
                    let hclen = bits.read(4)? as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut cl = [0_u8; 19];
                    for &o in ORDER.iter().take(hclen) {
                        cl[o] = bits.read(3)? as u8;
                    }
                    let code_lengths = Huffman::new(&cl);
                    let mut lengths = vec![0_u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let symbol = code_lengths.decode(&mut bits)?;
                        let (value, repeat) = match symbol {
                            0..=15 => (symbol as u8, 1),
                            16 => (
                                *lengths
                                    .get(i.wrapping_sub(1))
                                    .ok_or_else(|| bad("repeat"))?,
                                3 + bits.read(2)? as usize,
                            ),
                            17 => (0, 3 + bits.read(3)? as usize),
                            _ => (0, 11 + bits.read(7)? as usize),
                        };
                        for _ in 0..repeat {
                            *lengths.get_mut(i).ok_or_else(|| bad("lengths"))? = value;
                            i += 1;
                        }
                    }
                    (
                        Huffman::new(&lengths[..hlit]),
                        Huffman::new(&lengths[hlit..]),
                    )
                };
                loop {
                    let symbol = lit.decode(&mut bits)?;
                    match symbol {
                        0..=255 => out.push(symbol as u8),
                        256 => break,
                        _ => {
                            let s = usize::from(symbol) - 257;
                            let len =
                                usize::from(*LENGTH_BASE.get(s).ok_or_else(|| bad("length"))?)
                                    + bits.read(u32::from(LENGTH_EXTRA[s]))? as usize;
                            let d = usize::from(dist.decode(&mut bits)?);
                            let distance =
                                usize::from(*DIST_BASE.get(d).ok_or_else(|| bad("distance"))?)
                                    + bits.read(u32::from(DIST_EXTRA[d]))? as usize;
                            if distance > out.len() {
                                return Err(bad("distance too far back"));
                            }
                            for _ in 0..len {
                                out.push(out[out.len() - distance]);
                            }
                        }
                    }
                }
            }
            _ => return Err(bad("block type")),
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, value: u32, count: u32) {
        for i in 0..count {
            self.acc |= ((value >> i) & 1) << self.n;
            self.n += 1;
            if self.n == 8 {
                self.out.push(self.acc as u8);
                self.acc = 0;
                self.n = 0;
            }
        }
    }

    /// A Huffman code: its bits go in from the most significant down.
    fn code(&mut self, code: u32, len: u32) {
        for i in (0..len).rev() {
            self.put((code >> i) & 1, 1);
        }
    }

    fn literal(&mut self, symbol: u32) {
        match symbol {
            0..=143 => self.code(0x30 + symbol, 8),
            144..=255 => self.code(0x190 + symbol - 144, 9),
            256..=279 => self.code(symbol - 256, 7),
            _ => self.code(0xC0 + symbol - 280, 8),
        }
    }
}

/// Compresses data into a raw DEFLATE stream (LZ77 with hash chains, fixed Huffman codes).
#[must_use]
pub fn deflate(data: &[u8]) -> Vec<u8> {
    let mut w = BitWriter {
        out: Vec::new(),
        acc: 0,
        n: 0,
    };
    w.put(1, 1);
    w.put(1, 2);
    const WINDOW: usize = 32_768;
    let mut head = vec![usize::MAX; 1 << 15];
    let mut prev = vec![usize::MAX; data.len()];
    let hash = |i: usize| {
        ((usize::from(data[i]) << 10) ^ (usize::from(data[i + 1]) << 5) ^ usize::from(data[i + 2]))
            & 0x7FFF
    };
    let mut i = 0;
    while i < data.len() {
        let (mut best_len, mut best_dist) = (0, 0);
        if i + 3 <= data.len() {
            let h = hash(i);
            let mut candidate = head[h];
            let mut chain = 0;
            while candidate != usize::MAX && i - candidate <= WINDOW && chain < 64 {
                let max = (data.len() - i).min(258);
                let mut l = 0;
                while l < max && data[candidate + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = i - candidate;
                    if l == max {
                        break;
                    }
                }
                candidate = prev[candidate];
                chain += 1;
            }
            prev[i] = head[h];
            head[h] = i;
        }
        if best_len >= 3 {
            let s = LENGTH_BASE
                .iter()
                .rposition(|&b| usize::from(b) <= best_len)
                .unwrap_or(0);
            w.literal(257 + s as u32);
            w.put(
                (best_len - usize::from(LENGTH_BASE[s])) as u32,
                u32::from(LENGTH_EXTRA[s]),
            );
            let d = DIST_BASE
                .iter()
                .rposition(|&b| usize::from(b) <= best_dist)
                .unwrap_or(0);
            w.code(d as u32, 5);
            w.put(
                (best_dist - usize::from(DIST_BASE[d])) as u32,
                u32::from(DIST_EXTRA[d]),
            );
            for j in (i + 1..i + best_len).take_while(|j| j + 3 <= data.len()) {
                let h = hash(j);
                prev[j] = head[h];
                head[h] = j;
            }
            i += best_len;
        } else {
            w.literal(u32::from(data[i]));
            i += 1;
        }
    }
    w.literal(256);
    if w.n > 0 {
        w.out.push(w.acc as u8);
    }
    w.out
}
