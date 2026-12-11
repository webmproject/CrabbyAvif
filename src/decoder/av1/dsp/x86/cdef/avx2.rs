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

//! AVX2 CDEF kernels: direction search of two 8x8 blocks per call (one
//! block per 128-bit lane) and the filter on 32 `u8` lanes (8-bit blocks
//! whose border is inside the frame) or 16 `i16` lanes (everything else).
//! See the parent module for an overview.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu2_m128i, _mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128, _mm_loadu_si64,
    _mm_storeu_si128, _mm_storeu_si32, _mm_storeu_si64,
};
use simd_tokens::{simd_entry, SimdToken};

use super::{
    at, k16_ok, k8_ok, tap_offsets, window, Px, K16_SENTINEL, TMP_LEN, TMP_STRIDE, WIN_LEN,
};
use crate::decoder::av1::dsp::cdef::{
    adjust_strength, cdef_direction, damping_adj, CdefKernels, CdefPlane, CdefUnit, PortableCdef,
    CDEF_BORDER, CDEF_HAVE_ALL, CDEF_HAVE_BOTTOM, CDEF_HAVE_LEFT, CDEF_HAVE_RIGHT, CDEF_HAVE_TOP,
    CDEF_PRI_TAPS, CDEF_UV_DIR,
};

// ---------------------------------------------------------------------------
// Loads and stores. A load / store out of the bounds of its slice reads 0 /
// writes nothing instead of panicking; the callers check the bounds of the
// blocks up front, and most of these checks are removed by the compiler.
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx2")]
fn ld8x8(s: &[u8], at: usize) -> __m128i {
    match s.get(at..).and_then(<[u8]>::first_chunk::<8>) {
        Some(c) => _mm_loadu_si64(c),
        None => _mm_setzero_si128(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ld8x16(s: &[u8], at: usize) -> __m128i {
    match s.get(at..).and_then(<[u8]>::first_chunk::<16>) {
        Some(c) => _mm_loadu_si128(c),
        None => _mm_setzero_si128(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ld8x32(s: &[u8], at: usize) -> __m256i {
    match s.get(at..).and_then(<[u8]>::first_chunk::<32>) {
        Some(c) => _mm256_loadu_si256(c),
        None => _mm256_setzero_si256(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ld16x8(s: &[u16], at: usize) -> __m128i {
    match s.get(at..).and_then(<[u16]>::first_chunk::<8>) {
        Some(c) => _mm_loadu_si128(c),
        None => _mm_setzero_si128(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ld16x16(s: &[u16], at: usize) -> __m256i {
    match s.get(at..).and_then(<[u16]>::first_chunk::<16>) {
        Some(c) => _mm256_loadu_si256(c),
        None => _mm256_setzero_si256(),
    }
}

/// Rows `at` (low lane) and `at + TMP_STRIDE` (high lane) of 8 samples.
#[inline]
#[target_feature(enable = "avx2")]
fn ld16x8x2(s: &[u16], at: usize) -> __m256i {
    let lo = s.get(at..).and_then(<[u16]>::first_chunk::<8>);
    let hi = s.get(at + TMP_STRIDE..).and_then(<[u16]>::first_chunk::<8>);
    match (lo, hi) {
        (Some(lo), Some(hi)) => _mm256_loadu2_m128i(hi, lo),
        _ => _mm256_setzero_si256(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st8x4(d: &mut [u8], at: usize, v: __m128i) {
    if let Some(c) = d.get_mut(at..).and_then(<[u8]>::first_chunk_mut::<4>) {
        _mm_storeu_si32(c, v);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st8x8(d: &mut [u8], at: usize, v: __m128i) {
    if let Some(c) = d.get_mut(at..).and_then(<[u8]>::first_chunk_mut::<8>) {
        _mm_storeu_si64(c, v);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st8x16(d: &mut [u8], at: usize, v: __m128i) {
    if let Some(c) = d.get_mut(at..).and_then(<[u8]>::first_chunk_mut::<16>) {
        _mm_storeu_si128(c, v);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st16x4(d: &mut [u16], at: usize, v: __m128i) {
    if let Some(c) = d.get_mut(at..).and_then(<[u16]>::first_chunk_mut::<4>) {
        _mm_storeu_si64(c, v);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st16x8(d: &mut [u16], at: usize, v: __m128i) {
    if let Some(c) = d.get_mut(at..).and_then(<[u16]>::first_chunk_mut::<8>) {
        _mm_storeu_si128(c, v);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn st16x16(d: &mut [u16], at: usize, v: __m256i) {
    if let Some(c) = d.get_mut(at..).and_then(<[u16]>::first_chunk_mut::<16>) {
        _mm256_storeu_si256(c, v);
    }
}

// ---------------------------------------------------------------------------
// Direction search.
// ---------------------------------------------------------------------------

/// Shifts each 128-bit lane of `$v` towards higher `i16` lanes by `$n`.
macro_rules! shl {
    ($v:expr, $n:literal) => {
        _mm256_bslli_epi128::<{ 2 * $n }>($v)
    };
}

/// Shifts each 128-bit lane of `$v` towards lower `i16` lanes by `$n`.
macro_rules! shr {
    ($v:expr, $n:literal) => {
        _mm256_bsrli_epi128::<{ 2 * $n }>($v)
    };
}

/// `sum_k p[k]^2 * wa[k] * wb[k]` folded to 4 `i32` per 128-bit lane, for
/// `|p| <= 1024` and `wa, wb <= 30` (so that `p * w` fits in `i16`).
#[inline]
#[target_feature(enable = "avx2")]
fn wsq(p: __m256i, wa: __m256i, wb: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_mullo_epi16(p, wa), _mm256_mullo_epi16(p, wb))
}

/// Spec 7.15.2 for two 8x8 blocks: `x[i]` holds row `i` of the first block
/// in the low and of the second block in the high 128-bit lane, as
/// `(px >> (bd - 8)) - 128`. Returns `(yDir, var)` of both blocks.
///
/// The partial sums `partial[d][k]` are kept as 8 (`k < 8`) + 8 (`k >= 8`)
/// `i16` lanes; every row (or pair sum of rows / of adjacent samples) is
/// added shifted by a row dependent number of lanes. Directions 3 and 4 are
/// accumulated mirrored (`partial[3][10 - k]`, `partial[4][14 - k]`), which
/// leaves their costs unchanged. Every partial sum has at most 8 terms in
/// `-128..128`, so it fits in `i16`; the costs (`< 2^30`) are computed in
/// `i32` with `pmaddwd`, the weights `840 / n` being split into two factors
/// `<= 30`.
#[inline]
#[target_feature(enable = "avx2")]
fn dir_costs(x: &[__m256i; 8]) -> [(usize, i32); 2] {
    let add = |a, b| _mm256_add_epi16(a, b);
    let [x0, x1, x2, x3, x4, x5, x6, x7] = *x;
    // Directions 0 and 4: shifts i and 7 - i.
    let p0_lo = add(
        add(add(x0, shl!(x1, 1)), add(shl!(x2, 2), shl!(x3, 3))),
        add(add(shl!(x4, 4), shl!(x5, 5)), add(shl!(x6, 6), shl!(x7, 7))),
    );
    let p0_hi = add(
        add(add(shr!(x1, 7), shr!(x2, 6)), add(shr!(x3, 5), shr!(x4, 4))),
        add(add(shr!(x5, 3), shr!(x6, 2)), shr!(x7, 1)),
    );
    let p4_lo = add(
        add(add(shl!(x0, 7), shl!(x1, 6)), add(shl!(x2, 5), shl!(x3, 4))),
        add(add(shl!(x4, 3), shl!(x5, 2)), add(shl!(x6, 1), x7)),
    );
    let p4_hi = add(
        add(add(shr!(x0, 1), shr!(x1, 2)), add(shr!(x2, 3), shr!(x3, 4))),
        add(add(shr!(x4, 5), shr!(x5, 6)), shr!(x6, 7)),
    );
    // Directions 5 and 7: rows 2k and 2k + 1 have the same shift (3 - k
    // and k); direction 6 is the column sum.
    let y = [add(x0, x1), add(x2, x3), add(x4, x5), add(x6, x7)];
    let p6 = add(add(y[0], y[1]), add(y[2], y[3]));
    let p5_lo = add(add(shl!(y[0], 3), shl!(y[1], 2)), add(shl!(y[2], 1), y[3]));
    let p5_hi = add(add(shr!(y[0], 5), shr!(y[1], 6)), shr!(y[2], 7));
    let p7_lo = add(add(y[0], shl!(y[1], 1)), add(shl!(y[2], 2), shl!(y[3], 3)));
    let p7_hi = add(add(shr!(y[1], 7), shr!(y[2], 6)), shr!(y[3], 5));
    // Directions 1 and 3: pair sums `q_i` of row i, packed as `h_i = [q_i,
    // q_{i + 4}]` (shift i), and `g_i = [q_{i + 4}, q_i]` (shift 3 - i).
    let h = [
        _mm256_hadd_epi16(x0, x4),
        _mm256_hadd_epi16(x1, x5),
        _mm256_hadd_epi16(x2, x6),
        _mm256_hadd_epi16(x3, x7),
    ];
    let p1_lo = add(add(h[0], shl!(h[1], 1)), add(shl!(h[2], 2), shl!(h[3], 3)));
    let p1_hi = add(add(shr!(h[1], 7), shr!(h[2], 6)), shr!(h[3], 5));
    let g = h.map(|v| _mm256_shuffle_epi32::<0b01_00_11_10>(v));
    let p3_lo = add(add(shl!(g[0], 3), shl!(g[1], 2)), add(shl!(g[2], 1), g[3]));
    let p3_hi = add(add(shr!(g[0], 5), shr!(g[1], 6)), shr!(g[2], 7));
    // Direction 2: row sums (permuted).
    let p2 = _mm256_hadd_epi16(_mm256_hadd_epi16(h[0], h[1]), _mm256_hadd_epi16(h[2], h[3]));

    let w = |a: [i16; 8]| {
        _mm256_setr_epi16(
            a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[0], a[1], a[2], a[3], a[4], a[5],
            a[6], a[7],
        )
    };
    // Directions 0 and 4: w = [840, 420, 280, 210, 168, 140, 120, 105] for
    // k < 8 and [120, 140, 168, 210, 280, 420, 840, 0] for k >= 8.
    let (dlo_a, dlo_b) = (
        w([28, 20, 14, 14, 12, 10, 10, 7]),
        w([30, 21, 20, 15, 14, 14, 12, 15]),
    );
    let (dhi_a, dhi_b) = (
        w([10, 10, 12, 14, 14, 20, 28, 0]),
        w([12, 14, 14, 15, 20, 21, 30, 0]),
    );
    // Odd directions: w = [420, 210, 140, 105, 105, 105, 105, 105] for
    // k < 8 and [140, 210, 420] for k = 8..11.
    let (olo_a, olo_b) = (
        w([20, 14, 10, 7, 7, 7, 7, 7]),
        w([21, 15, 14, 15, 15, 15, 15, 15]),
    );
    let (ohi_a, ohi_b) = (
        w([10, 14, 20, 0, 0, 0, 0, 0]),
        w([14, 15, 21, 0, 0, 0, 0, 0]),
    );
    // Directions 2 and 6: w = 105.
    let (hv_a, hv_b) = (_mm256_set1_epi16(7), _mm256_set1_epi16(15));
    let add32 = |a, b| _mm256_add_epi32(a, b);
    let diag = |lo, hi| add32(wsq(lo, dlo_a, dlo_b), wsq(hi, dhi_a, dhi_b));
    let odd = |lo, hi| add32(wsq(lo, olo_a, olo_b), wsq(hi, ohi_a, ohi_b));
    let c0 = diag(p0_lo, p0_hi);
    let c1 = odd(p1_lo, p1_hi);
    let c2 = wsq(p2, hv_a, hv_b);
    let c3 = odd(p3_lo, p3_hi);
    let c4 = diag(p4_lo, p4_hi);
    let c5 = odd(p5_lo, p5_hi);
    let c6 = wsq(p6, hv_a, hv_b);
    let c7 = odd(p7_lo, p7_hi);
    // cost[0..4] and cost[4..8] of each block.
    let lo = _mm256_hadd_epi32(_mm256_hadd_epi32(c0, c1), _mm256_hadd_epi32(c2, c3));
    let hi = _mm256_hadd_epi32(_mm256_hadd_epi32(c4, c5), _mm256_hadd_epi32(c6, c7));
    // The best cost, broadcast; for the best direction d, cost[d ^ 4] is
    // min(lo, hi) in lane d & 3 (it cannot exceed the best cost).
    let max_lh = _mm256_max_epi32(lo, hi);
    let min_lh = _mm256_min_epi32(lo, hi);
    let m = _mm256_max_epi32(max_lh, _mm256_shuffle_epi32::<0b01_00_11_10>(max_lh));
    let best = _mm256_max_epi32(m, _mm256_shuffle_epi32::<0b10_11_00_01>(m));
    let eq_lo = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(lo, best))) as u32;
    let eq_hi = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(hi, best))) as u32;
    let mut var = [0i32; 8];
    _mm256_storeu_si256(
        &mut var,
        _mm256_srai_epi32::<10>(_mm256_sub_epi32(max_lh, min_lh)),
    );
    // The first direction of maximal cost (spec: strict `>` from 0).
    let d0 = ((eq_lo & 15) | ((eq_hi & 15) << 4)).trailing_zeros() as usize & 7;
    let d1 = ((eq_lo >> 4) | (eq_hi & 0xf0)).trailing_zeros() as usize & 7;
    [(d0, var[d0 & 3]), (d1, var[4 + (d1 & 3)])]
}

/// Required slice length for `rows` rows of `cols` samples at row stride `stride`.
#[inline(always)]
fn block_len(rows: usize, stride: usize, cols: usize) -> Option<usize> {
    rows.checked_sub(1)?.checked_mul(stride)?.checked_add(cols)
}

/// `dsp::cdef::cdef_direction` of the two horizontally adjacent 8x8 blocks
/// whose top-left sample is `src[0]` (16 samples of 8 rows are read).
/// `None` if `src` is too short.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn dir_pair<T: Px>(src: &[T], stride: usize, bd: u32) -> Option<[(usize, i32); 2]> {
    let c128 = _mm256_set1_epi16(128);
    let mut x = [_mm256_setzero_si256(); 8];
    let len = block_len(8, stride, 16)?;
    if let Some(s) = T::u8s(src) {
        let s = s.get(..len)?;
        for (i, v) in x.iter_mut().enumerate() {
            *v = _mm256_sub_epi16(_mm256_cvtepu8_epi16(ld8x16(s, at(i, stride))), c128);
        }
    } else {
        let s = T::u16s(src)?.get(..len)?;
        let shift = _mm_cvtsi32_si128(bd.saturating_sub(8) as i32);
        for (i, v) in x.iter_mut().enumerate() {
            *v = _mm256_sub_epi16(_mm256_srl_epi16(ld16x16(s, at(i, stride)), shift), c128);
        }
    }
    Some(dir_costs(&x))
}

// ---------------------------------------------------------------------------
// 8-bit filter on 32 u8 lanes (blocks whose border is inside the frame).
// ---------------------------------------------------------------------------

/// Parameters of the `u8` lane filter.
struct K8 {
    pri_th: __m256i,
    sec_th: __m256i,
    pri_cnt: __m128i,
    sec_cnt: __m128i,
    pri_mask: __m256i,
    sec_mask: __m256i,
    /// `u8` pairs `(pri_taps[0], pri_taps[1])`.
    pri_w: __m256i,
    /// `u8` pairs `(2, 1)`.
    sec_w: __m256i,
}

impl K8 {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(pri: i32, sec: i32, damping: i32) -> Self {
        let taps = CDEF_PRI_TAPS[(pri & 1) as usize];
        let (pa, sa) = (damping_adj(pri, damping), damping_adj(sec, damping));
        Self {
            pri_th: _mm256_set1_epi8(pri as i8),
            sec_th: _mm256_set1_epi8(sec as i8),
            pri_cnt: _mm_cvtsi32_si128(pa as i32),
            sec_cnt: _mm_cvtsi32_si128(sa as i32),
            pri_mask: _mm256_set1_epi8((0xffu32 >> pa.min(8)) as u8 as i8),
            sec_mask: _mm256_set1_epi8((0xffu32 >> sa.min(8)) as u8 as i8),
            pri_w: _mm256_set1_epi16((taps[0] | (taps[1] << 8)) as i16),
            sec_w: _mm256_set1_epi16(2 | (1 << 8)),
        }
    }
}

/// Spec `constrain(p - x, th, damping)` on `u8` lanes with the damping
/// adjustment as shift count `cnt` and byte mask `mask` (`0xff >> adj`),
/// as `i8` (`|result| <= th < 16`).
#[inline]
#[target_feature(enable = "avx2")]
fn constrain8(p: __m256i, x: __m256i, th: __m256i, cnt: __m128i, mask: __m256i) -> __m256i {
    let a = _mm256_subs_epu8(p, x);
    let b = _mm256_subs_epu8(x, p);
    let sh = _mm256_and_si256(_mm256_srl_epi16(_mm256_or_si256(a, b), cnt), mask);
    let t = _mm256_subs_epu8(th, sh);
    _mm256_sub_epi8(_mm256_min_epu8(t, a), _mm256_min_epu8(t, b))
}

/// Lanes of rows `4 * i..4 * i + 4` of the window `w` of the `u8` block
/// copy (see `fill8`): for `W == 8` the 128-bit lanes hold rows `(4i,
/// 4i + 2)` and `(4i + 1, 4i + 3)`; for `W == 4` the 32-bit lanes hold the
/// first / second plane of rows `4i, 4i + 2` (low lane) and `4i + 1, 4i + 3`
/// (high lane).
#[inline]
#[target_feature(enable = "avx2")]
fn load8<const W: usize>(w: &[u8; WIN_LEN], i: usize) -> __m256i {
    let a = ld8x32(w, 4 * TMP_STRIDE * i);
    let b = ld8x32(w, 4 * TMP_STRIDE * i + 2 * TMP_STRIDE);
    if W == 8 {
        _mm256_unpacklo_epi64(a, b)
    } else {
        _mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(
            _mm256_castsi256_ps(a),
            _mm256_castsi256_ps(b),
        ))
    }
}

/// Filters the block copy `tmp` (`W x H`, see `fill8`) on `u8` lanes into
/// `out` (`H / 4` vectors in the layout of [`load8`]). `None` if a window
/// is out of bounds (never).
#[inline]
#[target_feature(enable = "avx2")]
fn run8<const W: usize, const H: usize, const PRI: bool, const SEC: bool>(
    tmp: &[u8; TMP_LEN],
    dir: usize,
    k: &K8,
    out: &mut [__m256i; 2],
) -> Option<()> {
    let offs = tap_offsets(dir);
    let c = window(tmp, 0)?;
    let pw = [
        [window(tmp, offs.pri[0])?, window(tmp, -offs.pri[0])?],
        [window(tmp, offs.pri[1])?, window(tmp, -offs.pri[1])?],
    ];
    let sw = [
        [
            window(tmp, offs.sec[0][0])?,
            window(tmp, -offs.sec[0][0])?,
            window(tmp, offs.sec[0][1])?,
            window(tmp, -offs.sec[0][1])?,
        ],
        [
            window(tmp, offs.sec[1][0])?,
            window(tmp, -offs.sec[1][0])?,
            window(tmp, offs.sec[1][1])?,
            window(tmp, -offs.sec[1][1])?,
        ],
    ];
    let z = _mm256_setzero_si256();
    for (i, o) in out.iter_mut().enumerate().take(H / 4) {
        let x = load8::<W>(c, i);
        let (mut mn, mut mx) = (x, x);
        let mut lo = z;
        let mut hi = z;
        if PRI {
            let mut s = [z; 2];
            for (t, sum) in s.iter_mut().enumerate() {
                let p0 = load8::<W>(pw[t][0], i);
                let p1 = load8::<W>(pw[t][1], i);
                if SEC {
                    mn = _mm256_min_epu8(mn, _mm256_min_epu8(p0, p1));
                    mx = _mm256_max_epu8(mx, _mm256_max_epu8(p0, p1));
                }
                *sum = _mm256_add_epi8(
                    constrain8(p0, x, k.pri_th, k.pri_cnt, k.pri_mask),
                    constrain8(p1, x, k.pri_th, k.pri_cnt, k.pri_mask),
                );
            }
            lo = _mm256_maddubs_epi16(k.pri_w, _mm256_unpacklo_epi8(s[0], s[1]));
            hi = _mm256_maddubs_epi16(k.pri_w, _mm256_unpackhi_epi8(s[0], s[1]));
        }
        if SEC {
            let mut s = [z; 2];
            for (t, sum) in s.iter_mut().enumerate() {
                for w in sw[t] {
                    let p = load8::<W>(w, i);
                    if PRI {
                        mn = _mm256_min_epu8(mn, p);
                        mx = _mm256_max_epu8(mx, p);
                    }
                    *sum = _mm256_add_epi8(*sum, constrain8(p, x, k.sec_th, k.sec_cnt, k.sec_mask));
                }
            }
            lo = _mm256_add_epi16(
                lo,
                _mm256_maddubs_epi16(k.sec_w, _mm256_unpacklo_epi8(s[0], s[1])),
            );
            hi = _mm256_add_epi16(
                hi,
                _mm256_maddubs_epi16(k.sec_w, _mm256_unpackhi_epi8(s[0], s[1])),
            );
        }
        // x + ((8 + sum - (sum < 0)) >> 4), then the clamp to [min, max]
        // (a no-op with a single strength, see `dsp::cdef::filter_fast`).
        let c8 = _mm256_set1_epi16(8);
        let round = |s| {
            _mm256_srai_epi16::<4>(_mm256_add_epi16(
                _mm256_add_epi16(s, c8),
                _mm256_srai_epi16::<15>(s),
            ))
        };
        let ylo = _mm256_add_epi16(_mm256_unpacklo_epi8(x, z), round(lo));
        let yhi = _mm256_add_epi16(_mm256_unpackhi_epi8(x, z), round(hi));
        let mut y = _mm256_packus_epi16(ylo, yhi);
        if PRI && SEC {
            y = _mm256_max_epu8(_mm256_min_epu8(y, mx), mn);
        }
        *o = y;
    }
    Some(())
}

/// Copies the `(H + 4) x 16` source of an 8-wide block (`src[0]` = top-left
/// border sample) into `tmp` (row stride [`TMP_STRIDE`]), or for `W == 4`
/// the `(H + 4) x 8` sources of the blocks of two planes side by side.
#[inline]
#[target_feature(enable = "avx2")]
fn fill8<const W: usize, const H: usize>(
    tmp: &mut [u8; TMP_LEN],
    src: [&[u8]; 2],
    src_stride: usize,
) {
    for r in 0..H + 4 {
        let v = if W == 8 {
            ld8x16(src[0], at(r, src_stride))
        } else {
            _mm_unpacklo_epi64(
                ld8x8(src[0], at(r, src_stride)),
                ld8x8(src[1], at(r, src_stride)),
            )
        };
        st8x16(tmp, r * TMP_STRIDE, v);
    }
}

/// The `u8` lane filter of an 8-bit `W x H` block (`W = 8`) or of the
/// blocks of up to two planes (`W = 4`) whose border is inside the frame
/// (`src[p][0]` = top-left border sample, `k8_ok` parameters). Returns
/// `false` if a slice is too short (never), with nothing written.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn filter8<const W: usize, const H: usize>(
    dst: [&mut [u8]; 2],
    dst_stride: usize,
    src: [&[u8]; 2],
    src_stride: usize,
    n: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: usize,
) -> bool {
    debug_assert!(k8_ok(pri, sec, damping));
    let Some(src_len) = block_len(H + 4, src_stride, if W == 8 { 16 } else { 8 }) else {
        return false;
    };
    let Some(dst_len) = block_len(H, dst_stride, W) else {
        return false;
    };
    let s1 = if n > 1 { src[1] } else { src[0] };
    let (Some(s0), Some(s1)) = (src[0].get(..src_len), s1.get(..src_len)) else {
        return false;
    };
    let [d0, d1] = dst;
    let Some(d0) = d0.get_mut(..dst_len) else {
        return false;
    };
    let mut d1 = if n > 1 {
        match d1.get_mut(..dst_len) {
            Some(d) => Some(d),
            None => return false,
        }
    } else {
        None
    };
    let mut tmp = [0u8; TMP_LEN];
    fill8::<W, H>(&mut tmp, [s0, s1], src_stride);
    let k = K8::new(pri, sec, damping);
    let mut out = [_mm256_setzero_si256(); 2];
    let ok = match (pri != 0, sec != 0) {
        (true, true) => run8::<W, H, true, true>(&tmp, dir, &k, &mut out),
        (true, false) => run8::<W, H, true, false>(&tmp, dir, &k, &mut out),
        _ => run8::<W, H, false, true>(&tmp, dir, &k, &mut out),
    };
    if ok.is_none() {
        return false;
    }
    for (i, &v) in out.iter().enumerate().take(H / 4) {
        let (lo, hi) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let r = 4 * i;
        if W == 8 {
            st8x8(d0, at(r, dst_stride), lo);
            st8x8(d0, at(r + 1, dst_stride), hi);
            st8x8(d0, at(r + 2, dst_stride), _mm_unpackhi_epi64(lo, lo));
            st8x8(d0, at(r + 3, dst_stride), _mm_unpackhi_epi64(hi, hi));
        } else {
            // 32-bit lanes: [p0 r, p1 r, p0 r + 2, p1 r + 2] (lo) and the
            // same for rows r + 1, r + 3 (hi).
            st8x4(d0, at(r, dst_stride), lo);
            st8x4(d0, at(r + 1, dst_stride), hi);
            st8x4(d0, at(r + 2, dst_stride), _mm_srli_si128::<8>(lo));
            st8x4(d0, at(r + 3, dst_stride), _mm_srli_si128::<8>(hi));
            if let Some(d1) = d1.as_deref_mut() {
                st8x4(d1, at(r, dst_stride), _mm_srli_si128::<4>(lo));
                st8x4(d1, at(r + 1, dst_stride), _mm_srli_si128::<4>(hi));
                st8x4(d1, at(r + 2, dst_stride), _mm_srli_si128::<12>(lo));
                st8x4(d1, at(r + 3, dst_stride), _mm_srli_si128::<12>(hi));
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Filter on 16 i16 lanes (any bit depth, unavailable samples allowed).
// ---------------------------------------------------------------------------

/// Parameters of the `i16` lane filter.
struct K16 {
    pri_th: __m256i,
    sec_th: __m256i,
    pri_cnt: __m128i,
    sec_cnt: __m128i,
    pri_t0: __m256i,
    pri_t1: __m256i,
}

impl K16 {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(pri: i32, sec: i32, damping: i32, bd: u32) -> Self {
        let taps = CDEF_PRI_TAPS[((pri >> bd.saturating_sub(8)) & 1) as usize];
        Self {
            pri_th: _mm256_set1_epi16(pri as i16),
            sec_th: _mm256_set1_epi16(sec as i16),
            pri_cnt: _mm_cvtsi32_si128(damping_adj(pri, damping) as i32),
            sec_cnt: _mm_cvtsi32_si128(damping_adj(sec, damping) as i32),
            pri_t0: _mm256_set1_epi16(taps[0] as i16),
            pri_t1: _mm256_set1_epi16(taps[1] as i16),
        }
    }
}

/// Spec `constrain(p - x, th, damping)` on `i16` lanes (`th < 1024`, `adj`
/// as shift count `cnt`). For the sentinel `p` ([`K16_SENTINEL`]) it is 0.
#[inline]
#[target_feature(enable = "avx2")]
fn constrain16(p: __m256i, x: __m256i, th: __m256i, cnt: __m128i) -> __m256i {
    let d = _mm256_sub_epi16(p, x);
    let ad = _mm256_abs_epi16(d);
    let t = _mm256_subs_epu16(th, _mm256_srl_epi16(ad, cnt));
    _mm256_sign_epi16(_mm256_min_epu16(ad, t), d)
}

/// Lanes of rows `2 * i, 2 * i + 1` of the window `w` of the `u16` block
/// copy (see `fill16`): for `W == 8` row `2i` in the low and `2i + 1` in
/// the high 128-bit lane; for `W == 4` the rows of the first plane in the
/// low and of the second plane in the high lane.
#[inline]
#[target_feature(enable = "avx2")]
fn load16<const W: usize>(w: &[u16; WIN_LEN], i: usize) -> __m256i {
    if W == 8 {
        ld16x8x2(w, 2 * TMP_STRIDE * i)
    } else {
        _mm256_unpacklo_epi64(
            ld16x16(w, 2 * TMP_STRIDE * i),
            ld16x16(w, 2 * TMP_STRIDE * i + TMP_STRIDE),
        )
    }
}

/// Filters the block copy `tmp` (`W x H`, see `fill16`) on `i16` lanes
/// into `out` (`H / 2` vectors in the layout of [`load16`]).
///
/// Unavailable samples hold [`K16_SENTINEL`] (`0x8000`): their constrain()
/// is 0, and as `u16` they never lower the `min_epu16` minimum and as `i16`
/// never raise the `max_epi16` maximum.
#[inline]
#[target_feature(enable = "avx2")]
fn run16<const W: usize, const H: usize, const PRI: bool, const SEC: bool>(
    tmp: &[u16; TMP_LEN],
    dir: usize,
    k: &K16,
    out: &mut [__m256i; 4],
) -> Option<()> {
    let offs = tap_offsets(dir);
    let c = window(tmp, 0)?;
    let pw = [
        [window(tmp, offs.pri[0])?, window(tmp, -offs.pri[0])?],
        [window(tmp, offs.pri[1])?, window(tmp, -offs.pri[1])?],
    ];
    let sw = [
        [
            window(tmp, offs.sec[0][0])?,
            window(tmp, -offs.sec[0][0])?,
            window(tmp, offs.sec[0][1])?,
            window(tmp, -offs.sec[0][1])?,
        ],
        [
            window(tmp, offs.sec[1][0])?,
            window(tmp, -offs.sec[1][0])?,
            window(tmp, offs.sec[1][1])?,
            window(tmp, -offs.sec[1][1])?,
        ],
    ];
    let z = _mm256_setzero_si256();
    for (i, o) in out.iter_mut().enumerate().take(H / 2) {
        let x = load16::<W>(c, i);
        let (mut mn, mut mx) = (x, x);
        let mut sum = z;
        if PRI {
            let mut s = [z; 2];
            for (t, st) in s.iter_mut().enumerate() {
                let p0 = load16::<W>(pw[t][0], i);
                let p1 = load16::<W>(pw[t][1], i);
                if SEC {
                    mn = _mm256_min_epu16(mn, _mm256_min_epu16(p0, p1));
                    mx = _mm256_max_epi16(mx, _mm256_max_epi16(p0, p1));
                }
                *st = _mm256_add_epi16(
                    constrain16(p0, x, k.pri_th, k.pri_cnt),
                    constrain16(p1, x, k.pri_th, k.pri_cnt),
                );
            }
            sum = _mm256_add_epi16(
                _mm256_mullo_epi16(s[0], k.pri_t0),
                _mm256_mullo_epi16(s[1], k.pri_t1),
            );
        }
        if SEC {
            let mut s = [z; 2];
            for (t, st) in s.iter_mut().enumerate() {
                for w in sw[t] {
                    let p = load16::<W>(w, i);
                    if PRI {
                        mn = _mm256_min_epu16(mn, p);
                        mx = _mm256_max_epi16(mx, p);
                    }
                    *st = _mm256_add_epi16(*st, constrain16(p, x, k.sec_th, k.sec_cnt));
                }
            }
            sum = _mm256_add_epi16(sum, _mm256_add_epi16(_mm256_slli_epi16::<1>(s[0]), s[1]));
        }
        let r = _mm256_srai_epi16::<4>(_mm256_add_epi16(
            _mm256_add_epi16(sum, _mm256_set1_epi16(8)),
            _mm256_srai_epi16::<15>(sum),
        ));
        let mut y = _mm256_add_epi16(x, r);
        if PRI && SEC {
            y = _mm256_min_epi16(_mm256_max_epi16(y, mn), mx);
        }
        *o = y;
    }
    Some(())
}

/// Copies the `(H + 4) x (W + 4)` source of a block into `tmp` (row stride
/// [`TMP_STRIDE`], for `W == 4` the blocks of two planes side by side), as
/// `u16`, with [`K16_SENTINEL`] for the samples outside the frame
/// according to `edges`.
#[inline]
#[target_feature(enable = "avx2")]
fn fill16<T: Px, const W: usize, const H: usize>(
    tmp: &mut [u16; TMP_LEN],
    src: [&[T]; 2],
    src_stride: usize,
    edges: u8,
) {
    let sent = _mm256_set1_epi16(K16_SENTINEL as i16);
    // Lanes of a row replaced by the sentinel: columns 0, 1 without a left
    // and columns W + 2, W + 3 without a right border (per plane).
    let mut mask = [0i16; 16];
    for (j, m) in mask.iter_mut().enumerate() {
        let col = if W == 8 { j } else { j & 7 };
        let left = col < 2 && edges & CDEF_HAVE_LEFT == 0;
        let right = (col == W + 2 || col == W + 3) && edges & CDEF_HAVE_RIGHT == 0;
        *m = -((left || right) as i16);
    }
    let mask = _mm256_loadu_si256(&mask);
    let (top, bottom) = (edges & CDEF_HAVE_TOP != 0, edges & CDEF_HAVE_BOTTOM != 0);
    for r in 0..H + 4 {
        let v = if (r < 2 && !top) || (r >= H + 2 && !bottom) {
            sent
        } else {
            let pos = at(r, src_stride);
            let v = if let (Some(s0), Some(s1)) = (T::u8s(src[0]), T::u8s(src[1])) {
                if W == 8 {
                    _mm256_cvtepu8_epi16(ld8x16(s0, pos))
                } else {
                    _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(ld8x8(s0, pos), ld8x8(s1, pos)))
                }
            } else if let (Some(s0), Some(s1)) = (T::u16s(src[0]), T::u16s(src[1])) {
                if W == 8 {
                    ld16x16(s0, pos)
                } else {
                    _mm256_set_m128i(ld16x8(s1, pos), ld16x8(s0, pos))
                }
            } else {
                sent
            };
            if edges & (CDEF_HAVE_LEFT | CDEF_HAVE_RIGHT) == CDEF_HAVE_LEFT | CDEF_HAVE_RIGHT {
                v
            } else {
                _mm256_blendv_epi8(v, sent, mask)
            }
        };
        st16x16(tmp, r * TMP_STRIDE, v);
    }
}

/// The `i16` lane filter of a `W x H` block (`W = 8`) or of the blocks of
/// up to two planes (`W = 4`), `src[p][0]` = top-left border sample,
/// `k16_ok` parameters, any `edges`. Returns `false` if a slice is too
/// short (never), with nothing written.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn filter16<T: Px, const W: usize, const H: usize>(
    dst: [&mut [T]; 2],
    dst_stride: usize,
    src: [&[T]; 2],
    src_stride: usize,
    n: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: usize,
    edges: u8,
    bd: u32,
) -> bool {
    debug_assert!(k16_ok(pri, sec, damping));
    let Some(src_len) = block_len(H + 4, src_stride, if W == 8 { 16 } else { 8 }) else {
        return false;
    };
    let Some(dst_len) = block_len(H, dst_stride, W) else {
        return false;
    };
    let s1 = if n > 1 { src[1] } else { src[0] };
    let (Some(s0), Some(s1)) = (src[0].get(..src_len), s1.get(..src_len)) else {
        return false;
    };
    let [d0, d1] = dst;
    let Some(d0) = d0.get_mut(..dst_len) else {
        return false;
    };
    let mut d1 = if n > 1 {
        match d1.get_mut(..dst_len) {
            Some(d) => Some(d),
            None => return false,
        }
    } else {
        None
    };
    let mut tmp = [0u16; TMP_LEN];
    fill16::<T, W, H>(&mut tmp, [s0, s1], src_stride, edges);
    let k = K16::new(pri, sec, damping, bd);
    let mut out = [_mm256_setzero_si256(); 4];
    let ok = match (pri != 0, sec != 0) {
        (true, true) => run16::<W, H, true, true>(&tmp, dir, &k, &mut out),
        (true, false) => run16::<W, H, true, false>(&tmp, dir, &k, &mut out),
        _ => run16::<W, H, false, true>(&tmp, dir, &k, &mut out),
    };
    if ok.is_none() {
        return false;
    }
    for (i, &v) in out.iter().enumerate().take(H / 2) {
        let r = 2 * i;
        if let Some(d0) = T::u8s_mut(d0) {
            let p = _mm256_packus_epi16(v, v);
            let (lo, hi) = (_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
            if W == 8 {
                st8x8(d0, at(r, dst_stride), lo);
                st8x8(d0, at(r + 1, dst_stride), hi);
            } else {
                st8x4(d0, at(r, dst_stride), lo);
                st8x4(d0, at(r + 1, dst_stride), _mm_srli_si128::<4>(lo));
                if let Some(d1) = d1.as_deref_mut().and_then(T::u8s_mut) {
                    st8x4(d1, at(r, dst_stride), hi);
                    st8x4(d1, at(r + 1, dst_stride), _mm_srli_si128::<4>(hi));
                }
            }
        } else if let Some(d0) = T::u16s_mut(d0) {
            let (lo, hi) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            if W == 8 {
                st16x8(d0, at(r, dst_stride), lo);
                st16x8(d0, at(r + 1, dst_stride), hi);
            } else {
                st16x4(d0, at(r, dst_stride), lo);
                st16x4(d0, at(r + 1, dst_stride), _mm_unpackhi_epi64(lo, lo));
                if let Some(d1) = d1.as_deref_mut().and_then(T::u16s_mut) {
                    st16x4(d1, at(r, dst_stride), hi);
                    st16x4(d1, at(r + 1, dst_stride), _mm_unpackhi_epi64(hi, hi));
                }
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Unit driver.
// ---------------------------------------------------------------------------

/// Direction search of the blocks of a unit row whose bit is set in `mask`
/// (`src[0]` = top-left sample of the row), two blocks at a time.
#[inline]
#[target_feature(enable = "avx2")]
fn dirs_row<T: Px>(
    src: &[T],
    stride: usize,
    bd: u32,
    mask: u8,
    dirs: &mut [u8; 8],
    vars: &mut [i32; 8],
) {
    for k in 0..4 {
        let m = (mask >> (2 * k)) & 3;
        if m == 0 {
            continue;
        }
        let res = match src.get(16 * k..) {
            Some(s) => dir_pair(s, stride, bd),
            None => None,
        };
        for j in 0..2 {
            if (m >> j) & 1 == 0 {
                continue;
            }
            let c = 2 * k + j;
            let (d, v) = match res {
                Some(r) => r[j],
                None => match (src.get(8 * c..), block_len(8, stride, 8)) {
                    (Some(s), Some(need)) if s.len() >= need => cdef_direction(s, stride, bd),
                    _ => (0, 0),
                },
            };
            dirs[c] = d as u8;
            vars[c] = v;
        }
    }
}

/// Cold fallback to the portable CDEF filter for out-of-range parameters.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn filter_portable<T: Px>(
    dst: [&mut [T]; 2],
    dst_stride: usize,
    src: [&[T]; 2],
    src_stride: usize,
    n: usize,
    w: usize,
    h: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: usize,
    edges: u8,
    bd: u32,
) {
    for (d, s) in dst.into_iter().zip(src).take(n) {
        <PortableCdef as CdefKernels<T>>::filter(
            d, dst_stride, s, src_stride, w, h, pri, sec, damping, dir, edges, bd,
        );
    }
}

/// Filters one `W x H` block of `n` (1 or 2, `W == 4` only) planes
/// (`src[p][0]` = top-left border sample).
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn block<T: Px, const W: usize, const H: usize>(
    dst: [&mut [T]; 2],
    dst_stride: usize,
    src: [&[T]; 2],
    src_stride: usize,
    n: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: usize,
    edges: u8,
    bd: u32,
) {
    let [d0, d1] = dst;
    if edges == CDEF_HAVE_ALL && k8_ok(pri, sec, damping) {
        if let (Some(a), Some(b), Some(s0), Some(s1)) = (
            T::u8s_mut(&mut *d0),
            T::u8s_mut(&mut *d1),
            T::u8s(src[0]),
            T::u8s(src[1]),
        ) {
            if filter8::<W, H>(
                [a, b],
                dst_stride,
                [s0, s1],
                src_stride,
                n,
                pri,
                sec,
                damping,
                dir,
            ) {
                return;
            }
        }
    }
    if k16_ok(pri, sec, damping)
        && filter16::<T, W, H>(
            [&mut *d0, &mut *d1],
            dst_stride,
            src,
            src_stride,
            n,
            pri,
            sec,
            damping,
            dir,
            edges,
            bd,
        )
    {
        return;
    }
    filter_portable(
        [d0, d1],
        dst_stride,
        src,
        src_stride,
        n,
        W,
        H,
        pri,
        sec,
        damping,
        dir,
        edges,
        bd,
    );
}

/// `(src, dst)` of a plane, from the unit's top-left border sample
/// / sample. `None` if the plane violates the `CdefPlane` contract.
#[inline(always)]
fn plane_bufs<'a, T: Px>(p: &'a mut CdefPlane<'_, T>) -> Option<(&'a [T], &'a mut [T])> {
    let b_off = CDEF_BORDER.checked_mul(p.src_stride.checked_add(1)?)?;
    let src = p.src.get(p.src_base.checked_sub(b_off)?..)?;
    let dst = p.dst.get_mut(p.dst_base..)?;
    Some((src, dst))
}

/// Chroma blocks (`W x H`) of the planes `ps` (`n` = 1 or 2 planes
/// with the same position and size, `W == 4` for 2).
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn uv_blocks<'a, T: Px, const W: usize, const H: usize>(
    p0: &mut CdefPlane<'a, T>,
    p1: Option<&mut CdefPlane<'a, T>>,
    noskip: &[u8; 8],
    dirs: &[[u8; 8]; 8],
    pri: i32,
    sec: i32,
    damping: i32,
    bd: u32,
) {
    let (ss, ds) = (p0.src_stride, p0.dst_stride);
    let (x0, y0, pw, ph) = (p0.x0, p0.y0, p0.plane_w, p0.plane_h);
    let Some((s0, d0)) = plane_bufs(p0) else {
        return;
    };
    let (n, s1, d1): (usize, &[T], &mut [T]) = match p1 {
        Some(p1) => match plane_bufs(p1) {
            Some((s, d)) => (2, s, d),
            None => return,
        },
        None => (1, s0, &mut []),
    };
    let col_edges: [u8; 8] = std::array::from_fn(|c| {
        let x = x0 + W * c;
        (x > 0) as u8 * CDEF_HAVE_LEFT | (x + W < pw) as u8 * CDEF_HAVE_RIGHT
    });
    for (r, (&row, row_dirs)) in noskip.iter().zip(dirs).enumerate() {
        let mut mask = row;
        let y = y0 + H * r;
        let row_edges = (y > 0) as u8 * CDEF_HAVE_TOP | (y + H < ph) as u8 * CDEF_HAVE_BOTTOM;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize & 7;
            mask &= mask - 1;
            let (so, dof) = (at(H * r, ss) + W * c, at(H * r, ds) + W * c);
            let (Some(bs0), Some(bd0)) = (s0.get(so..), d0.get_mut(dof..)) else {
                continue;
            };
            let (bs1, bd1): (&[T], &mut [T]) = if n > 1 {
                match (s1.get(so..), d1.get_mut(dof..)) {
                    (Some(s), Some(d)) => (s, d),
                    _ => continue,
                }
            } else {
                (bs0, &mut [])
            };
            block::<T, W, H>(
                [bd0, bd1],
                ds,
                [bs0, bs1],
                ss,
                n,
                pri,
                sec,
                damping,
                row_dirs[c] as usize,
                row_edges | col_edges[c],
                bd,
            );
        }
    }
}

/// Chroma of a unit with block size `W x H`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn uv_planes<'a, T: Px, const W: usize, const H: usize>(
    pu: &mut Option<CdefPlane<'a, T>>,
    pv: &mut Option<CdefPlane<'a, T>>,
    noskip: &[u8; 8],
    dirs: &[[u8; 8]; 8],
    pri: i32,
    sec: i32,
    damping: i32,
    bd: u32,
) {
    match (pu.as_mut(), pv.as_mut()) {
        (Some(u), Some(v))
            if W == 4
                && (u.src_stride, u.dst_stride, u.x0, u.y0, u.plane_w, u.plane_h)
                    == (v.src_stride, v.dst_stride, v.x0, v.y0, v.plane_w, v.plane_h) =>
        {
            uv_blocks::<T, W, H>(u, Some(v), noskip, dirs, pri, sec, damping, bd);
        }
        (u, v) => {
            for p in [u, v].into_iter().flatten() {
                uv_blocks::<T, W, H>(p, None, noskip, dirs, pri, sec, damping, bd);
            }
        }
    }
}

/// `dsp::cdef::cdef_unit` with the AVX2 kernels.
#[inline]
#[target_feature(enable = "avx2")]
fn unit<T: Px>(u: &mut CdefUnit<'_, T>) {
    let (y_pri, y_sec, uv_pri, uv_sec) = (u.y_pri, u.y_sec, u.uv_pri, u.uv_sec);
    let (damping, bd, ss_x, ss_y) = (u.damping, u.bd, u.ss_x, u.ss_y);
    let need_dir = y_pri != 0 || uv_pri != 0;
    let y_on = y_pri != 0 || y_sec != 0;
    let uv_on = uv_pri != 0 || uv_sec != 0;
    let uv_map = if uv_pri == 0 { [0; 8] } else { CDEF_UV_DIR[ss_x & 1][ss_y & 1] };
    let noskip = u.noskip;
    let [py, pu, pv] = &mut u.planes;
    let mut y_dirs = [[0u8; 8]; 8];
    let mut uv_dirs = [[0u8; 8]; 8];
    let mut vars = [[0i32; 8]; 8];
    if let Some(p) = py.as_mut() {
        let (ss, ds) = (p.src_stride, p.dst_stride);
        let (x0, y0, pw, ph) = (p.x0, p.y0, p.plane_w, p.plane_h);
        let Some((src, dst)) = plane_bufs(p) else {
            return;
        };
        if need_dir {
            for (r, &mask) in noskip.iter().enumerate() {
                if mask == 0 {
                    continue;
                }
                let row = src
                    .get(at(8 * r + CDEF_BORDER, ss) + CDEF_BORDER..)
                    .unwrap_or(&[]);
                dirs_row(row, ss, bd, mask, &mut y_dirs[r], &mut vars[r]);
                for (u, &y) in uv_dirs[r].iter_mut().zip(&y_dirs[r]) {
                    *u = uv_map[y as usize & 7] as u8;
                }
            }
        }
        if y_on {
            let col_edges: [u8; 8] = std::array::from_fn(|c| {
                let x = x0 + 8 * c;
                (x > 0) as u8 * CDEF_HAVE_LEFT | (x + 8 < pw) as u8 * CDEF_HAVE_RIGHT
            });
            let y_dir_mask = if y_pri == 0 { 0 } else { 7 };
            for (r, &row) in noskip.iter().enumerate() {
                let mut mask = row;
                let y = y0 + 8 * r;
                let row_edges =
                    (y > 0) as u8 * CDEF_HAVE_TOP | (y + 8 < ph) as u8 * CDEF_HAVE_BOTTOM;
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize & 7;
                    mask &= mask - 1;
                    let pri = if y_pri != 0 { adjust_strength(y_pri, vars[r][c]) } else { 0 };
                    if pri == 0 && y_sec == 0 {
                        continue;
                    }
                    let (so, dof) = (at(8 * r, ss) + 8 * c, at(8 * r, ds) + 8 * c);
                    let (Some(bs), Some(bd_)) = (src.get(so..), dst.get_mut(dof..)) else {
                        continue;
                    };
                    block::<T, 8, 8>(
                        [bd_, &mut []],
                        ds,
                        [bs, bs],
                        ss,
                        1,
                        pri,
                        y_sec,
                        damping,
                        y_dirs[r][c] as usize & y_dir_mask,
                        row_edges | col_edges[c],
                        bd,
                    );
                }
            }
        }
    }
    if uv_on {
        let (ns, dirs, damping) = (&noskip, &uv_dirs, damping - 1);
        let (pri, sec) = (uv_pri, uv_sec);
        match (ss_x, ss_y) {
            (1, 1) => uv_planes::<T, 4, 4>(pu, pv, ns, dirs, pri, sec, damping, bd),
            (1, 0) => uv_planes::<T, 4, 8>(pu, pv, ns, dirs, pri, sec, damping, bd),
            _ => uv_planes::<T, 8, 8>(pu, pv, ns, dirs, pri, sec, damping, bd),
        }
    }
}

/// `Dsp::cdef_unit` with the AVX2 kernels.
#[simd_entry]
#[target_feature(enable = "avx2")]
pub(super) fn cdef_unit<T: Px>(u: &mut CdefUnit<'_, T>, _token: impl SimdToken) {
    unit::<T>(u);
}
