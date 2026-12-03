//! Offline RFC 8032 Ed25519 signature verification, SHA-256 / SHA-512,
//! `flare-publisher-local.json` profile parsing, `trust.toml` validation,
//! and Flare `.safetensors` runtime package manifest verification.
//!
//! Zero external crates: pure Rust `std` implementation verified against RFC 8032 vectors.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

// ============================================================================
// SHA-256 (FIPS 180-4)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(LUT[(b >> 4) as usize] as char);
        s.push(LUT[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    let bytes = s.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err("Odd hex length".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("Invalid hex char: {}", b as char)),
    }
}

// ============================================================================
// SHA-512 (FIPS 180-4) for RFC 8032 Ed25519
// ============================================================================

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908,
        0xbb67ae8584caa73b,
        0x3c6ef372fe94f82b,
        0xa54ff53a5f1d36f1,
        0x510e527fade682d1,
        0x9b05688c2b3e6c1f,
        0x1f83d9abfb41bd6b,
        0x5be0cd19137e2179,
    ];
    let bit_len: u128 = (data.len() as u128).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 128) != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(128) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                chunk[8 * i],
                chunk[8 * i + 1],
                chunk[8 * i + 2],
                chunk[8 * i + 3],
                chunk[8 * i + 4],
                chunk[8 * i + 5],
                chunk[8 * i + 6],
                chunk[8 * i + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 64];
    for (i, word) in h.iter().enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ============================================================================
// Pure-Rust RFC 8032 Ed25519 Verification (GF(2^255 - 19) using 4x u64 limbs)
// ============================================================================

/// 256-bit unsigned integer in little-endian u64 limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct U256([u64; 4]);

/// Prime p = 2^255 - 19
const FE_P: U256 = U256([
    0xffff_ffff_ffff_ffed,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0x7fff_ffff_ffff_ffff,
]);

/// Curve25519 order L = 2^252 + 27742317777372353535851937790883648493
const SCALAR_L: U256 = U256([
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
]);

/// d = -121665 / 121666 mod p
const ED_D: Fe = Fe([
    0x75eb_4dca_1359_78a3,
    0x0070_0a4d_4141_d8ab,
    0x8cc7_4079_7779_e898,
    0x5203_6cee_2b6f_fe73,
]);

/// sqrt(-1) mod p = 2^((p-1)/4) mod p
const SQRT_M1: Fe = Fe([
    0xc4ee_1b27_4a0e_a0b0,
    0x2f43_1806_ad2f_e478,
    0x2b4d_0099_3dfb_d7a7,
    0x2b83_2480_4fc1_df0b,
]);

/// Base point B (x, y)
const BASE_X: Fe = Fe([
    0xc956_2d60_8f25_d51a,
    0x692c_c760_9525_a7b2,
    0xc0a4_e231_fdd6_dc5c,
    0x2169_36d3_cd6e_53fe,
]);
const BASE_Y: Fe = Fe([
    0x6666_6666_6666_6658,
    0x6666_6666_6666_6666,
    0x6666_6666_6666_6666,
    0x6666_6666_6666_6666,
]);

impl U256 {
    fn from_le_bytes(b: &[u8; 32]) -> Self {
        let mut limbs = [0u64; 4];
        for i in 0..4 {
            limbs[i] = u64::from_le_bytes([
                b[8 * i],
                b[8 * i + 1],
                b[8 * i + 2],
                b[8 * i + 3],
                b[8 * i + 4],
                b[8 * i + 5],
                b[8 * i + 6],
                b[8 * i + 7],
            ]);
        }
        U256(limbs)
    }

    fn cmp_u(&self, other: &Self) -> std::cmp::Ordering {
        for i in (0..4).rev() {
            if self.0[i] != other.0[i] {
                return self.0[i].cmp(&other.0[i]);
            }
        }
        std::cmp::Ordering::Equal
    }

    fn sub_no_borrow(&self, other: &Self) -> Self {
        let mut out = [0u64; 4];
        let mut borrow = 0u128;
        for i in 0..4 {
            let lhs = self.0[i] as u128;
            let rhs = (other.0[i] as u128) + borrow;
            if lhs >= rhs {
                out[i] = (lhs - rhs) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + lhs - rhs) as u64;
                borrow = 1;
            }
        }
        U256(out)
    }
}

/// Field element mod p = 2^255 - 19, stored canonical in [0, p-1].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Fe([u64; 4]);

impl Fe {
    const ZERO: Fe = Fe([0, 0, 0, 0]);
    const ONE: Fe = Fe([1, 0, 0, 0]);

    fn from_u256_canonical(v: U256) -> Option<Self> {
        if v.cmp_u(&FE_P) != std::cmp::Ordering::Less {
            return None;
        }
        Some(Fe(v.0))
    }

    fn reduce_512(t: [u64; 8]) -> Self {
        // Since 2^256 = 38 mod p, fold high 256 bits * 38 into low 256 bits.
        let mut acc = [0u128; 5];
        for i in 0..4 {
            acc[i] = (t[i] as u128) + (t[i + 4] as u128) * 38;
        }
        // Propagate carries
        let mut carry = 0u128;
        for i in 0..4 {
            let v = acc[i] + carry;
            acc[i] = v & 0xffff_ffff_ffff_ffff;
            carry = v >> 64;
        }
        acc[4] = carry;
        // Fold top limb + top bit of limb 3: 2^255 = 19 mod p
        let top_bits = (acc[4] << 1) | (acc[3] >> 63);
        acc[3] &= 0x7fff_ffff_ffff_ffff;
        let mut c = top_bits * 19;
        for i in 0..4 {
            let v = acc[i] + c;
            acc[i] = v & 0xffff_ffff_ffff_ffff;
            c = v >> 64;
        }
        // One more top-bit fold if limb 3 overflowed bit 63
        let extra = (c << 1) | (acc[3] >> 63);
        acc[3] &= 0x7fff_ffff_ffff_ffff;
        if extra > 0 {
            let mut c2 = extra * 19;
            for i in 0..4 {
                let v = acc[i] + c2;
                acc[i] = v & 0xffff_ffff_ffff_ffff;
                c2 = v >> 64;
            }
        }
        let mut res = U256([acc[0] as u64, acc[1] as u64, acc[2] as u64, acc[3] as u64]);
        while res.cmp_u(&FE_P) != std::cmp::Ordering::Less {
            res = res.sub_no_borrow(&FE_P);
        }
        Fe(res.0)
    }

    fn add(self, rhs: Self) -> Self {
        let mut sum = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..4 {
            let v = (self.0[i] as u128) + (rhs.0[i] as u128) + carry;
            sum[i] = v as u64;
            carry = v >> 64;
        }
        sum[4] = carry as u64;
        Self::reduce_512(sum)
    }

    fn sub(self, rhs: Self) -> Self {
        let a = U256(self.0);
        let b = U256(rhs.0);
        if a.cmp_u(&b) != std::cmp::Ordering::Less {
            Fe(a.sub_no_borrow(&b).0)
        } else {
            // a + p - b
            let diff = b.sub_no_borrow(&a);
            Fe(FE_P.sub_no_borrow(&diff).0)
        }
    }

    fn neg(self) -> Self {
        if self == Fe::ZERO {
            Fe::ZERO
        } else {
            Fe(FE_P.sub_no_borrow(&U256(self.0)).0)
        }
    }

    fn mul(self, rhs: Self) -> Self {
        let mut prod = [0u128; 8];
        for i in 0..4 {
            let mut carry = 0u128;
            for j in 0..4 {
                let p = (self.0[i] as u128) * (rhs.0[j] as u128) + prod[i + j] + carry;
                prod[i + j] = p & 0xffff_ffff_ffff_ffff;
                carry = p >> 64;
            }
            prod[i + 4] += carry;
        }
        let mut t = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..8 {
            let v = prod[i] + carry;
            t[i] = v as u64;
            carry = v >> 64;
        }
        Self::reduce_512(t)
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow_u256(self, exp: U256) -> Self {
        let mut res = Fe::ONE;
        let mut base = self;
        for limb in exp.0.iter() {
            for bit in 0..64 {
                if ((limb >> bit) & 1) == 1 {
                    res = res.mul(base);
                }
                base = base.sq();
            }
        }
        res
    }

    fn inv(self) -> Self {
        // p - 2 = 2^255 - 21
        const P_MINUS_2: U256 = U256([
            0xffff_ffff_ffff_ffeb,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x7fff_ffff_ffff_ffff,
        ]);
        self.pow_u256(P_MINUS_2)
    }

    fn is_odd(self) -> bool {
        (self.0[0] & 1) == 1
    }
}

/// Extended twisted Edwards point (X : Y : Z : T) with x = X/Z, y = Y/Z, x*y = T/Z.
#[derive(Debug, Clone, Copy)]
struct EdPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl EdPoint {
    fn identity() -> Self {
        Self {
            x: Fe::ZERO,
            y: Fe::ONE,
            z: Fe::ONE,
            t: Fe::ZERO,
        }
    }

    fn basepoint() -> Self {
        Self {
            x: BASE_X,
            y: BASE_Y,
            z: Fe::ONE,
            t: BASE_X.mul(BASE_Y),
        }
    }

    fn add(self, other: Self) -> Self {
        let a = (self.y.sub(self.x)).mul(other.y.sub(other.x));
        let b = (self.y.add(self.x)).mul(other.y.add(other.x));
        let two = Fe([2, 0, 0, 0]);
        let c = self.t.mul(two).mul(ED_D).mul(other.t);
        let d = self.z.mul(two).mul(other.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn scalar_mul_le(self, scalar_bytes: &[u8]) -> Self {
        let mut res = Self::identity();
        let mut addend = self;
        for &byte in scalar_bytes {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    res = res.add(addend);
                }
                addend = addend.add(addend);
            }
        }
        res
    }

    fn decompress(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) == 1;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;
        let y = Fe::from_u256_canonical(U256::from_le_bytes(&y_bytes))?;

        // x^2 = (y^2 - 1) / (d*y^2 + 1) mod p
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = ED_D.mul(y2).add(Fe::ONE);
        let x2 = u.mul(v.inv());

        // Candidate root: x = x2^((p + 3) / 8)
        const P_PLUS_3_DIV_8: U256 = U256([
            0xffff_ffff_ffff_fffe,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x0fff_ffff_ffff_ffff,
        ]);
        let mut x = x2.pow_u256(P_PLUS_3_DIV_8);
        if x.sq() != x2 {
            x = x.mul(SQRT_M1);
            if x.sq() != x2 {
                return None;
            }
        }
        if x == Fe::ZERO && sign {
            return None;
        }
        if x.is_odd() != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn equals(self, other: Self) -> bool {
        self.x.mul(other.z) == other.x.mul(self.z) && self.y.mul(other.z) == other.y.mul(self.z)
    }
}

/// Verify an RFC 8032 Ed25519 signature (`64` bytes) under a `32`-byte public key.
pub fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[0..32]);
    s_bytes.copy_from_slice(&signature[32..64]);

    // Check S < L strictly (prevents signature malleability)
    if U256::from_le_bytes(&s_bytes).cmp_u(&SCALAR_L) != std::cmp::Ordering::Less {
        return false;
    }

    let a_pt = match EdPoint::decompress(public_key) {
        Some(p) => p,
        None => return false,
    };
    let r_pt = match EdPoint::decompress(&r_bytes) {
        Some(p) => p,
        None => return false,
    };

    // h = SHA512(R || A || M)
    let mut hash_input = Vec::with_capacity(64 + message.len());
    hash_input.extend_from_slice(&r_bytes);
    hash_input.extend_from_slice(public_key);
    hash_input.extend_from_slice(message);
    let h_digest = sha512(&hash_input);

    // Check [S]B == R + [h]A (since order(B) = L, scalar_mul_le on 64-byte h is exact mod L)
    let lhs = EdPoint::basepoint().scalar_mul_le(&s_bytes);
    let rhs = r_pt.add(a_pt.scalar_mul_le(&h_digest));
    lhs.equals(rhs)
}

// ============================================================================
// Flare Publisher Key JSON (`flare-publisher-local.json`) & Package Verifier
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublisherProfile {
    pub name: String,
    pub namespace: String,
    pub public_key: [u8; 32],
    pub development: bool,
}

/// Minimal zero-dependency JSON parser for `flare-publisher-local.json`
/// (`[{ "name": "...", "namespace": "...", "public_key": [32 u8 ints], "development": bool }]`).
pub fn parse_publisher_keys_json(json_text: &str) -> Result<Vec<PublisherProfile>, String> {
    let mut profiles = Vec::new();
    let trimmed = json_text.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Err("publisher.json must be a JSON array".into());
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    let mut obj_start: Option<usize> = None;

    for (idx, ch) in inner.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(start) = obj_start.take() {
                        profiles.push(parse_single_publisher_obj(&inner[start..=idx])?);
                    }
                }
            }
            _ => {}
        }
    }
    if profiles.is_empty() {
        return Err("publisher.json contains zero publisher profiles".into());
    }
    Ok(profiles)
}

fn parse_single_publisher_obj(obj: &str) -> Result<PublisherProfile, String> {
    let name = extract_json_string(obj, "name")?;
    let namespace = extract_json_string(obj, "namespace")?;
    let pk_vec = extract_json_u8_array(obj, "public_key")?;
    if pk_vec.len() != 32 {
        return Err(format!(
            "public_key must contain exactly 32 byte integers, got {}",
            pk_vec.len()
        ));
    }
    let mut public_key = [0u8; 32];
    public_key.copy_from_slice(&pk_vec);
    let development = extract_json_bool(obj, "development").unwrap_or(false);
    Ok(PublisherProfile {
        name,
        namespace,
        public_key,
        development,
    })
}

fn find_json_field<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = obj.find(&needle)?;
    let rest = &obj[pos + needle.len()..];
    let colon = rest.find(':')?;
    Some(rest[colon + 1..].trim_start())
}

fn extract_json_string(obj: &str, key: &str) -> Result<String, String> {
    let rest = find_json_field(obj, key).ok_or_else(|| format!("Missing JSON field '{key}'"))?;
    if !rest.starts_with('"') {
        return Err(format!("Field '{key}' is not a JSON string"));
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
        } else if c == '"' {
            return Ok(out);
        } else {
            out.push(c);
        }
    }
    Err(format!("Unterminated string for '{key}'"))
}

fn extract_json_bool(obj: &str, key: &str) -> Option<bool> {
    let rest = find_json_field(obj, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_json_u8_array(obj: &str, key: &str) -> Result<Vec<u8>, String> {
    let rest = find_json_field(obj, key).ok_or_else(|| format!("Missing JSON field '{key}'"))?;
    if !rest.starts_with('[') {
        return Err(format!("Field '{key}' is not a JSON array"));
    }
    let end = rest
        .find(']')
        .ok_or_else(|| format!("Unterminated array for '{key}'"))?;
    let inner = &rest[1..end];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let val: u16 = p
            .parse()
            .map_err(|_| format!("Invalid integer in '{key}': {p}"))?;
        if val > 255 {
            return Err(format!("Byte out of range in '{key}': {val}"));
        }
        out.push(val as u8);
    }
    Ok(out)
}

/// Parse the JSON header of a `.safetensors` file (first 8-byte LE u64 length + UTF-8 JSON).
pub fn read_safetensors_header_json(path: &Path) -> Result<String, String> {
    let raw = fs::read(path).map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
    if raw.len() < 8 {
        return Err("safetensors file too short (< 8 bytes)".into());
    }
    let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    if raw.len() < 8 + header_len {
        return Err("safetensors header length exceeds file size".into());
    }
    String::from_utf8(raw[8..8 + header_len].to_vec())
        .map_err(|e| format!("Invalid UTF-8 in safetensors header: {e}"))
}

/// Extract flat string key-value pairs from `"__metadata__": { ... }` inside a safetensors header.
pub fn parse_safetensors_metadata(header_json: &str) -> Result<BTreeMap<String, String>, String> {
    let rest = find_json_field(header_json, "__metadata__")
        .ok_or_else(|| "Missing __metadata__ block in safetensors manifest".to_string())?;
    if !rest.starts_with('{') {
        return Err("__metadata__ is not a JSON object".into());
    }
    // Find matching closing brace
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    let mut end_idx = None;
    for (idx, ch) in rest.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let block = &rest[1..end_idx.ok_or("Unterminated __metadata__ object")?];

    let mut map = BTreeMap::new();
    let mut chars = block.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() || c == ',' {
            chars.next();
            continue;
        }
        let key = parse_quoted(&mut chars)?;
        while let Some(&c2) = chars.peek() {
            if c2.is_whitespace() || c2 == ':' {
                chars.next();
            } else {
                break;
            }
        }
        let val = parse_quoted(&mut chars)?;
        map.insert(key, val);
    }
    Ok(map)
}

fn parse_quoted<I: Iterator<Item = char>>(chars: &mut std::iter::Peekable<I>) -> Result<String, String> {
    match chars.next() {
        Some('"') => {}
        other => return Err(format!("Expected '\"', got {other:?}")),
    }
    let mut out = String::new();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
        } else if c == '"' {
            return Ok(out);
        } else {
            out.push(c);
        }
    }
    Err("Unterminated quoted JSON string".into())
}

#[derive(Debug, Clone)]
pub struct VerifiedPackageReport {
    pub publisher_namespace: String,
    pub adapter_id: String,
    pub coda_mode: String,
    pub verified_payload_files: usize,
}

/// Verify a signed Flare runtime package offline against `flare-publisher-local.json`
/// and optional `trust.toml`.
pub fn verify_flare_runtime_package(
    manifest_path: &Path,
    publisher_keys_path: &Path,
    trust_store_path: Option<&Path>,
) -> Result<VerifiedPackageReport, String> {
    let pub_json = fs::read_to_string(publisher_keys_path)
        .map_err(|e| format!("Failed reading {}: {e}", publisher_keys_path.display()))?;
    let publishers = parse_publisher_keys_json(&pub_json)?;

    let header_json = read_safetensors_header_json(manifest_path)?;
    let meta = parse_safetensors_metadata(&header_json)?;

    let namespace = meta
        .get("flare.publisher.namespace")
        .ok_or("Missing flare.publisher.namespace in manifest")?;
    let sig_hex = meta
        .get("flare.signature.ed25519")
        .ok_or("Missing flare.signature.ed25519 in manifest")?;
    let signed_payload = meta
        .get("flare.signature.canonical_payload")
        .ok_or("Missing flare.signature.canonical_payload in manifest")?;
    let adapter_id = meta
        .get("flare.loop.adapter_id")
        .ok_or("Missing flare.loop.adapter_id in manifest")?;
    let coda_mode = meta
        .get("flare.loop.coda_mode")
        .ok_or("Missing flare.loop.coda_mode in manifest")?;

    let profile = publishers
        .iter()
        .find(|p| &p.namespace == namespace)
        .ok_or_else(|| format!("Publisher namespace '{namespace}' not found in publisher keys"))?;

    if let Some(trust_path) = trust_store_path {
        let trust_text = fs::read_to_string(trust_path)
            .map_err(|e| format!("Failed reading {}: {e}", trust_path.display()))?;
        let pk_hex = hex_encode(&profile.public_key);
        if !trust_text.contains(namespace) || !trust_text.contains(&pk_hex) {
            return Err(format!(
                "Publisher '{namespace}' ({pk_hex}) not approved in {}",
                trust_path.display()
            ));
        }
    }

    let sig_vec = hex_decode(sig_hex)?;
    if sig_vec.len() != 64 {
        return Err(format!("Invalid Ed25519 signature length: {}", sig_vec.len()));
    }
    let mut sig = [0u8; 64];
    sig.copy_from_slice(&sig_vec);

    // Reconstruct canonical signing payload from all non-signature metadata entries sorted by key
    let mut canonical_lines = Vec::new();
    for (k, v) in &meta {
        if k.starts_with("flare.signature.") {
            continue;
        }
        canonical_lines.push(format!("{k}={v}"));
    }
    let expected_canonical = canonical_lines.join("\n");
    if &expected_canonical != signed_payload {
        return Err("Manifest metadata tampered: canonical payload mismatch".into());
    }

    if !ed25519_verify(&profile.public_key, expected_canonical.as_bytes(), &sig) {
        return Err("Ed25519 signature verification FAILED".into());
    }

    // Verify SHA-256 of every listed sibling payload file relative to manifest directory
    let pkg_dir = manifest_path
        .parent()
        .ok_or("Manifest path has no parent directory")?;
    let mut verified_count = 0usize;
    for (k, expected_hex) in &meta {
        if let Some(rel_path) = k.strip_prefix("flare.payload.sha256.") {
            let full_path = pkg_dir.join(rel_path);
            let bytes = fs::read(&full_path)
                .map_err(|e| format!("Missing payload file {}: {e}", full_path.display()))?;
            let actual_hex = hex_encode(&sha256(&bytes));
            if &actual_hex != expected_hex {
                return Err(format!(
                    "Payload SHA-256 mismatch for {rel_path}: expected {expected_hex}, got {actual_hex}"
                ));
            }
            verified_count += 1;
        }
    }

    Ok(VerifiedPackageReport {
        publisher_namespace: namespace.clone(),
        adapter_id: adapter_id.clone(),
        coda_mode: coda_mode.clone(),
        verified_payload_files: verified_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rfc8032_ed25519_vector_1_and_2() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let pk1: [u8; 32] = hex_decode(
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let sig1: [u8; 64] = hex_decode(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert!(ed25519_verify(&pk1, b"", &sig1));
        // Mutating 1 bit must fail
        assert!(!ed25519_verify(&pk1, b"x", &sig1));

        // RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
        let pk2: [u8; 32] = hex_decode(
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        )
        .unwrap()
        .try_into()
        .unwrap();
        let sig2: [u8; 64] = hex_decode(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        .unwrap()
        .try_into()
        .unwrap();
        assert!(ed25519_verify(&pk2, &[0x72], &sig2));
        let mut bad_sig2 = sig2;
        bad_sig2[0] ^= 0x01;
        assert!(!ed25519_verify(&pk2, &[0x72], &bad_sig2));
    }

    #[test]
    fn test_parse_publisher_keys_json() {
        let json = r#"[
            {
                "name": "Local Looped Flare Publisher",
                "namespace": "local-loop-dev",
                "public_key": [215,90,152,1,130,177,10,183,213,75,254,211,201,100,7,58,14,225,114,243,218,166,35,37,175,2,26,104,247,7,81,26],
                "development": true
            }
        ]"#;
        let parsed = parse_publisher_keys_json(json).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].namespace, "local-loop-dev");
        assert!(parsed[0].development);
        assert_eq!(parsed[0].public_key[0], 215);
        assert_eq!(parsed[0].public_key[31], 26);
    }
}
