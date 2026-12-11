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

//! AVX2 12-bit Wiener filter kernel (spec 7.17.4).
//!
//! The rectangle is processed in 16-column strips. For each strip, the
//! horizontal pass produces one vector of 16-bit intermediate values per
//! source row (minus their midpoint `8192`) and the vertical pass keeps
//! the last 6 (or 4 for 5-tap vertical filters) rows of them in registers,
//! so no intermediate buffer is needed. The last strip is shifted left to
//! end at the last column of the rectangle so its loads stay in bounds
//! whenever `w >= 16`.
//!
//! Both passes exploit filter symmetry (`f[t] == f[6 - t]`): symmetric
//! pair sums fit `i16` (`[0, 8190]` horizontally; `[-32768, 32766]`
//! vertically because intermediate values in `[-8192, 24575]` are stored
//! minus their midpoint `8192` in `[-16384, 16383]`), and `pmaddwd` forms
//! the 32-bit sums. In the horizontal pass (`InterRound0 = 5`), the clamp
//! range `[-16384, 16383]` equals `[-32768, 32767] >> 1`, so `packs_epi32`
//! after `>> 4` followed by `>> 1` performs both the rounding shift and
//! the clamp. Both passes keep natural column order without cross-lane
//! shuffles because `unpacklo`/`unpackhi` and `packs`/`packus` operate
//! within the same 128-bit lanes.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};

use super::row_chunk;
use crate::decoder::av1::dsp::lr::{wiener_coefficients, FILTER_BITS};

type V = __m256i;

/// Columns per strip.
const L16: usize = 16;
/// Samples read from each source row per strip (7-tap window over 16 columns).
const ROW16: usize = L16 + 6;
/// 12-bit Wiener rounding shifts (spec 7.11.3.2, `isCompound = 0`).
const ROUND0: u32 = 5;
const ROUND1: u32 = 9;
/// Midpoint of the 12-bit intermediate range `[-8192, 24575]`.
const MID: i32 = 8192;
/// Horizontal rounding constant minus midpoint (`(1 << 4) - (8192 << 5)`).
const RND0: i32 = (1 << (ROUND0 - 1)) - (MID << ROUND0);
/// Vertical rounding constant plus midpoint add-back (`(1 << 8) + (8192 << 7)`).
const RND1: i32 = (1 << (ROUND1 - 1)) + (MID << FILTER_BITS);

/// Two `i16` values packed as the `i32` pattern for `pmaddwd`.
#[inline(always)]
fn pair16(lo: i32, hi: i32) -> i32 {
    (lo & 0xffff) | (hi << 16)
}

/// The 16 samples at `row[o..]`.
#[inline]
#[target_feature(enable = "avx2")]
fn load16_at(row: &[u16; ROW16], o: usize) -> V {
    match row.get(o..).and_then(|s| s.first_chunk::<L16>()) {
        Some(s) => _mm256_loadu_si256(s),
        None => _mm256_setzero_si256(),
    }
}

/// Stores the `n` (at most 16) first 16-bit values of `v` at `dst[pos..]`.
#[inline]
#[target_feature(enable = "avx2")]
fn store_row_u16(dst: &mut [u16], pos: usize, n: usize, v: V) {
    let n = n.min(L16);
    if n == L16 {
        if let Some(d) = dst.get_mut(pos..).and_then(|d| d.first_chunk_mut::<L16>()) {
            _mm256_storeu_si256(d, v);
            return;
        }
    }
    let mut out = [0u16; L16];
    _mm256_storeu_si256(&mut out, v);
    if let Some(d) = pos.checked_add(n).and_then(|end| dst.get_mut(pos..end)) {
        d.copy_from_slice(&out[..n]);
    }
}

/// Constants of the 12-bit horizontal pass.
#[derive(Clone, Copy)]
struct H12 {
    /// `(f[0], f[1])` for 7-tap, or `(f[1], f[2])` for 5-tap.
    fa: V,
    /// `(f[2], f[3])` for 7-tap, or `(f[3], RND0 / 16)` for 5-tap.
    fb: V,
    /// `RND0` for 7-tap.
    rnd0: V,
    /// `16` for folding `RND0 = 16 * -16383` into `pmaddwd` in the 5-tap path.
    k16: V,
}

/// One vector of 12-bit horizontal pass outputs minus `MID`, in `[-16384, 16383]`.
#[inline]
#[target_feature(enable = "avx2")]
fn hpass_12<const H5: bool>(row: &[u16; ROW16], k: &H12) -> V {
    let s15 = _mm256_add_epi16(load16_at(row, 1), load16_at(row, 5));
    let s24 = _mm256_add_epi16(load16_at(row, 2), load16_at(row, 4));
    let p3 = load16_at(row, 3);
    let (lo, hi) = if H5 {
        (
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(s15, s24), k.fa),
                _mm256_madd_epi16(_mm256_unpacklo_epi16(p3, k.k16), k.fb),
            ),
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(s15, s24), k.fa),
                _mm256_madd_epi16(_mm256_unpackhi_epi16(p3, k.k16), k.fb),
            ),
        )
    } else {
        let s06 = _mm256_add_epi16(load16_at(row, 0), load16_at(row, 6));
        (
            _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(s06, s15), k.fa),
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(s24, p3), k.fb),
                ),
                k.rnd0,
            ),
            _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(s06, s15), k.fa),
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(s24, p3), k.fb),
                ),
                k.rnd0,
            ),
        )
    };
    _mm256_srai_epi16::<1>(_mm256_packs_epi32(
        _mm256_srai_epi32::<4>(lo),
        _mm256_srai_epi32::<4>(hi),
    ))
}

/// 12-bit vertical pass of one output row, clamped to `[0, 4095]`.
#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn vpass_12<const V7: bool>(
    s06: V,
    s15: V,
    s24: V,
    h3: V,
    va: V,
    vb: V,
    rnd1: V,
    rnd_mul: V,
    max_px: V,
) -> V {
    let (lo, hi) = if V7 {
        (
            _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(s06, s15), va),
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(s24, h3), vb),
                ),
                rnd1,
            ),
            _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(s06, s15), va),
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(s24, h3), vb),
                ),
                rnd1,
            ),
        )
    } else {
        (
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpacklo_epi16(s15, s24), va),
                _mm256_madd_epi16(_mm256_unpacklo_epi16(h3, rnd_mul), vb),
            ),
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_unpackhi_epi16(s15, s24), va),
                _mm256_madd_epi16(_mm256_unpackhi_epi16(h3, rnd_mul), vb),
            ),
        )
    };
    _mm256_min_epu16(
        _mm256_packus_epi32(_mm256_srai_epi32::<9>(lo), _mm256_srai_epi32::<9>(hi)),
        max_px,
    )
}

/// 12-bit Wiener filter specialized on `(V7, H5)`. The arguments must satisfy
/// the buffer contract checked by the caller.
#[target_feature(enable = "avx2")]
fn wiener_12_impl<const V7: bool, const H5: bool>(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    coeffs: &[[i32; 3]; 2],
) {
    let hf = wiener_coefficients(&coeffs[1]);
    let vf = wiener_coefficients(&coeffs[0]);
    const { assert!(RND0 % 16 == 0 && RND0 / 16 >= i16::MIN as i32) };
    let k = H12 {
        fa: _mm256_set1_epi32(if H5 { pair16(hf[1], hf[2]) } else { pair16(hf[0], hf[1]) }),
        fb: _mm256_set1_epi32(if H5 { pair16(hf[3], RND0 / 16) } else { pair16(hf[2], hf[3]) }),
        rnd0: _mm256_set1_epi32(RND0),
        k16: _mm256_set1_epi16(16),
    };
    const RND_UNIT: i32 = 1 << (ROUND1 - 1);
    const { assert!(RND1 % RND_UNIT == 0 && RND1 / RND_UNIT <= i16::MAX as i32) };
    let (va, vb) = if V7 {
        (
            _mm256_set1_epi32(pair16(vf[0], vf[1])),
            _mm256_set1_epi32(pair16(vf[2], vf[3])),
        )
    } else {
        (
            _mm256_set1_epi32(pair16(vf[1], vf[2])),
            _mm256_set1_epi32(pair16(vf[3], RND_UNIT)),
        )
    };
    let rnd1 = _mm256_set1_epi32(RND1);
    let rnd_mul = _mm256_set1_epi16((RND1 / RND_UNIT) as i16);
    let max_px = _mm256_set1_epi16(4095);
    let zero = _mm256_setzero_si256();
    let Some(src) = src.get(..h + 6) else {
        return;
    };
    let mut tmp = [0u16; ROW16];
    let mut x = 0;
    while x < w {
        let c0 = if x + L16 > w && w >= L16 { w - L16 } else { x };
        let n = (w - c0).min(L16);
        let mut hrow = |r: usize| hpass_12::<H5>(row_chunk(src[r], c0, &mut tmp), &k);
        if V7 {
            let (mut h0, mut h1, mut h2) = (hrow(0), hrow(1), hrow(2));
            let (mut h3, mut h4, mut h5) = (hrow(3), hrow(4), hrow(5));
            for r in 0..h {
                let h6 = hrow(r + 6);
                let s06 = _mm256_add_epi16(h0, h6);
                let s15 = _mm256_add_epi16(h1, h5);
                let s24 = _mm256_add_epi16(h2, h4);
                let v = vpass_12::<true>(s06, s15, s24, h3, va, vb, rnd1, rnd_mul, max_px);
                store_row_u16(dst, r * dst_stride + c0, n, v);
                (h0, h1, h2, h3, h4, h5) = (h1, h2, h3, h4, h5, h6);
            }
        } else {
            let (mut h1, mut h2) = (hrow(1), hrow(2));
            let (mut h3, mut h4) = (hrow(3), hrow(4));
            for r in 0..h {
                let h5 = hrow(r + 5);
                let s15 = _mm256_add_epi16(h1, h5);
                let s24 = _mm256_add_epi16(h2, h4);
                let v = vpass_12::<false>(zero, s15, s24, h3, va, vb, rnd1, rnd_mul, max_px);
                store_row_u16(dst, r * dst_stride + c0, n, v);
                (h1, h2, h3, h4) = (h2, h3, h4, h5);
            }
        }
        x += L16;
    }
}

/// 12-bit Wiener filter. The arguments must satisfy the buffer contract.
#[target_feature(enable = "avx2")]
pub(super) fn wiener_u16_12(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    coeffs: &[[i32; 3]; 2],
) {
    match (coeffs[0][0] != 0, coeffs[1][0] == 0) {
        (true, true) => wiener_12_impl::<true, true>(dst, dst_stride, src, w, h, coeffs),
        (true, false) => wiener_12_impl::<true, false>(dst, dst_stride, src, w, h, coeffs),
        (false, true) => wiener_12_impl::<false, true>(dst, dst_stride, src, w, h, coeffs),
        (false, false) => wiener_12_impl::<false, false>(dst, dst_stride, src, w, h, coeffs),
    }
}
