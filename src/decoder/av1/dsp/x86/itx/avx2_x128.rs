// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! AVX2 16-bit lane flavor with 8 lanes (`__m128i`, VEX encoded), for
//! the transform sizes with a dimension of 8 (8x8, 8x16, 16x8, 8x32,
//! 32x8; see `s16`).

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{_mm_loadu_si128, _mm_storeu_si128};
use simd_tokens::{simd_entry, SimdToken};

use super::kernels::{itx_iadst16, itx_iadst8, itx_idct16, itx_idct32, itx_idct8};
use super::s16::s16_driver;
use super::{dc_only_value, BlockInfo};
use crate::decoder::av1::dsp::itx::Tx1d;

type V = __m128i;
const L: usize = 8;

/// The 16-bit clamping range (implied by the saturating operations).
#[derive(Copy, Clone)]
struct Rc;

#[inline]
#[target_feature(enable = "avx2")]
fn zero() -> V {
    _mm_setzero_si128()
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat(x: i16) -> V {
    _mm_set1_epi16(x)
}

#[inline]
#[target_feature(enable = "avx2")]
fn or(a: V, b: V) -> V {
    _mm_or_si128(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn is_zero(a: V) -> bool {
    _mm_testz_si128(a, a) != 0
}

/// One more than the highest non-zero lane of `a` (0 if all are zero).
#[inline]
#[target_feature(enable = "avx2")]
fn last_lane(a: V) -> usize {
    let m = !(_mm_movemask_epi8(_mm_cmpeq_epi16(a, zero())) as u32) & 0xffff;
    if m == 0 {
        0
    } else {
        (31 - m.leading_zeros() as usize) / 2 + 1
    }
}

/// `Round2(a * K, 12)`.
#[inline]
#[target_feature(enable = "avx2")]
fn m1<const K: i32>(a: V) -> V {
    match K {
        4096 => a,
        -4096 => neg(a),
        // (a * 8K + 2^14) >> 15 == (a * K + 2^11) >> 12.
        _ => _mm_mulhrs_epi16(a, _mm_set1_epi16((K * 8) as i16)),
    }
}

/// `Round2(a * KA + b * KB, 12)` (saturated to 16 bits).
#[inline]
#[target_feature(enable = "avx2")]
fn m2<const KA: i32, const KB: i32>(a: V, b: V) -> V {
    let k = _mm_set1_epi32((KB << 16) | (KA & 0xffff));
    let r = _mm_set1_epi32(2048);
    let lo = _mm_madd_epi16(_mm_unpacklo_epi16(a, b), k);
    let hi = _mm_madd_epi16(_mm_unpackhi_epi16(a, b), k);
    let lo = _mm_srai_epi32::<12>(_mm_add_epi32(lo, r));
    let hi = _mm_srai_epi32::<12>(_mm_add_epi32(hi, r));
    _mm_packs_epi32(lo, hi)
}

#[inline]
#[target_feature(enable = "avx2")]
fn clamp(_r: Rc, a: V) -> V {
    a
}

#[inline]
#[target_feature(enable = "avx2")]
fn nclamp(_r: Rc, a: V) -> V {
    _mm_subs_epi16(zero(), a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn add(_r: Rc, a: V, b: V) -> V {
    _mm_adds_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub(_r: Rc, a: V, b: V) -> V {
    _mm_subs_epi16(a, b)
}

/// `-a`, saturated (see `avx2_x256::neg`).
#[inline]
#[target_feature(enable = "avx2")]
fn neg(a: V) -> V {
    _mm_subs_epi16(zero(), a)
}

itx_iadst8!("avx2");
itx_iadst16!("avx2");
itx_idct8!("avx2");
itx_idct16!("avx2");
itx_idct32!("avx2");

/// 1D DCT / ADST of length `N` with only the first `nz` inputs non-zero.
#[inline]
#[target_feature(enable = "avx2")]
fn tx1d<const N: usize>(kind: Tx1d, t: &mut [V], nz: usize) {
    match (kind, N) {
        (Tx1d::Adst, 8) => {
            if let Some(t) = t.first_chunk_mut() {
                iadst8(t, nz, Rc);
            }
        }
        (Tx1d::Adst, 16) => {
            if let Some(t) = t.first_chunk_mut() {
                iadst16(t, nz, Rc);
            }
        }
        (_, 8) => {
            if let Some(t) = t.first_chunk_mut() {
                idct8(t, nz, Rc);
            }
        }
        (_, 16) => {
            if let Some(t) = t.first_chunk_mut() {
                idct16(t, nz, Rc);
            }
        }
        _ => {
            if let Some(t) = t.first_chunk_mut() {
                idct32(t, nz, Rc);
            }
        }
    }
}

/// `Round2(identity_H(v), 4)` on `i32` lanes (`H == 1 << log2h`,
/// `log2h` in `3..=5`; inputs fit in 16 bits).
#[inline]
#[target_feature(enable = "avx2")]
fn col_identity32_rnd4(v: V, log2h: usize) -> V {
    let y = match log2h {
        3 => _mm_add_epi32(v, v),
        4 => {
            let p = _mm_mullo_epi32(v, _mm_set1_epi32(3394));
            let s = _mm_srai_epi32::<12>(_mm_add_epi32(p, _mm_set1_epi32(2048)));
            _mm_add_epi32(_mm_add_epi32(v, v), s)
        }
        _ => _mm_slli_epi32::<2>(v),
    };
    _mm_srai_epi32::<4>(_mm_add_epi32(y, _mm_set1_epi32(8)))
}

/// `Round2(v, s)` for `s` in `0..=2` or 4 (exact, no overflow).
#[inline]
#[target_feature(enable = "avx2")]
fn rnd16(v: V, s: u32) -> V {
    match s {
        0 => v,
        1 => _mm_mulhrs_epi16(v, _mm_set1_epi16(1 << 14)),
        2 => _mm_mulhrs_epi16(v, _mm_set1_epi16(1 << 13)),
        _ => _mm_mulhrs_epi16(v, _mm_set1_epi16(1 << 11)),
    }
}

/// The lanes of `v` as two `i32` vectors (lanes 0..4, 4..8).
#[inline]
#[target_feature(enable = "avx2")]
fn widen_i16(v: V) -> (V, V) {
    (
        _mm_cvtepi16_epi32(v),
        _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v)),
    )
}

/// Inverse of [`widen_i16`], with saturation.
#[inline]
#[target_feature(enable = "avx2")]
fn narrow(lo: V, hi: V) -> V {
    _mm_packs_epi32(lo, hi)
}

/// `c[off..off + 8]` narrowed to 16 bits with saturation.
#[inline]
#[target_feature(enable = "avx2")]
fn load_i32(c: &[i32], off: usize) -> V {
    match c.get(off..).and_then(|s| s.first_chunk::<8>()) {
        Some(a) => match (a.first_chunk::<4>(), a.last_chunk::<4>()) {
            (Some(lo), Some(hi)) => narrow(_mm_loadu_si128(lo), _mm_loadu_si128(hi)),
            _ => zero(),
        },
        None => zero(),
    }
}

/// Adds `|v|` to the absolute sums `acc` (saturating; `|i16::MIN|` is
/// 32768 as `u16`).
#[inline]
#[target_feature(enable = "avx2")]
fn l1_add(acc: V, v: V) -> V {
    _mm_adds_epu16(acc, _mm_abs_epi16(v))
}

/// Whether every lane of the absolute sums `l1` is at most
/// `S16_ROW_L1_MAX`.
#[inline]
#[target_feature(enable = "avx2")]
fn l1_ok(l1: V) -> bool {
    let lim = _mm_set1_epi16(super::S16_ROW_L1_MAX);
    _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_max_epu16(l1, lim), lim)) == 0xffff
}

/// Whether every lane (row) of `t` has an absolute sum of at most
/// `S16_ROW_L1_MAX`.
#[inline]
#[target_feature(enable = "avx2")]
fn l1_fits(t: &[V]) -> bool {
    l1_ok(t.iter().fold(zero(), |a, &v| l1_add(a, v)))
}

/// Transposes an 8x8 matrix of `i16` (`m[i]` lane `j` -> `out[j]` lane
/// `i`).
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(m: &[V; 8]) -> [V; 8] {
    let t0 = _mm_unpacklo_epi16(m[0], m[1]);
    let t1 = _mm_unpackhi_epi16(m[0], m[1]);
    let t2 = _mm_unpacklo_epi16(m[2], m[3]);
    let t3 = _mm_unpackhi_epi16(m[2], m[3]);
    let t4 = _mm_unpacklo_epi16(m[4], m[5]);
    let t5 = _mm_unpackhi_epi16(m[4], m[5]);
    let t6 = _mm_unpacklo_epi16(m[6], m[7]);
    let t7 = _mm_unpackhi_epi16(m[6], m[7]);
    let u0 = _mm_unpacklo_epi32(t0, t2);
    let u1 = _mm_unpackhi_epi32(t0, t2);
    let u2 = _mm_unpacklo_epi32(t1, t3);
    let u3 = _mm_unpackhi_epi32(t1, t3);
    let u4 = _mm_unpacklo_epi32(t4, t6);
    let u5 = _mm_unpackhi_epi32(t4, t6);
    let u6 = _mm_unpacklo_epi32(t5, t7);
    let u7 = _mm_unpackhi_epi32(t5, t7);
    [
        _mm_unpacklo_epi64(u0, u4),
        _mm_unpackhi_epi64(u0, u4),
        _mm_unpacklo_epi64(u1, u5),
        _mm_unpackhi_epi64(u1, u5),
        _mm_unpacklo_epi64(u2, u6),
        _mm_unpackhi_epi64(u2, u6),
        _mm_unpacklo_epi64(u3, u7),
        _mm_unpackhi_epi64(u3, u7),
    ]
}

/// Reverses the 8 lanes of `v`.
#[inline]
#[target_feature(enable = "avx2")]
fn reverse(v: V) -> V {
    let m = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    _mm_shuffle_epi8(v, m)
}

/// Zeroes `coeffs[..n]` (`n` a multiple of 4) with 128-bit stores to
/// avoid a `memset` call and `vzeroupper`.
#[inline]
#[target_feature(enable = "avx2")]
fn zero_coeffs(coeffs: &mut [i32], n: usize) {
    debug_assert!(n % 4 == 0 && n <= coeffs.len());
    let z = _mm_set1_epi32(std::hint::black_box(0));
    if let Some(s) = coeffs.get_mut(..n) {
        for chunk in s.as_chunks_mut::<4>().0 {
            _mm_storeu_si128(chunk, z);
        }
    }
}

/// Adds the 8 residuals `v` to `d` with clipping to `[0, max]`.
#[inline]
#[target_feature(enable = "avx2")]
fn add_px(d: &mut [u16; 8], v: V, max: i16) {
    let s = _mm_adds_epi16(_mm_loadu_si128(d), v);
    let s = _mm_min_epi16(_mm_max_epi16(s, zero()), _mm_set1_epi16(max));
    _mm_storeu_si128(d, s);
}

s16_driver!("avx2");
