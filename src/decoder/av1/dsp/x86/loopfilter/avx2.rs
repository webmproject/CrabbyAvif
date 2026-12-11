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

//! AVX2 deblocking loop filter kernels.
//!
//! An edge is filtered in groups of 32 lines (8-bit, one line per byte
//! lane of a 256-bit vector) or 16 lines (10 and 12-bit, one line per
//! 16-bit lane), i.e. 8 or 4 segments, with per lane masks for the filter
//! size and per lane thresholds for the level of each segment (as the
//! `std::simd` group kernels of `simd::loopfilter`). Every filter path
//! taken by a lane is computed for the whole group and blended in.
//!
//! The 8-bit arithmetic is the `u8` / saturating `i8` arithmetic of the
//! `std::simd` `lanes8` kernels (exact for the limits of
//! `loopfilter::filter_limits`); the 10 and 12-bit arithmetic is the
//! `i16` arithmetic of the `std::simd` 16-bit kernels. The flat filters
//! are evaluated with wrapping `u16` sums (exact, below `16 * 4095 + 8`).
//!
//! Lines are transposed with in-lane unpacks only (`punpck*`), so a group
//! is processed as two independent 128-bit lanes: 16 lines (8-bit) or 8
//! lines (16-bit) per lane, in order. The kernels are written against the
//! small set of primitives below (`V`, `M`, `MW`, `splat8`, `sel8`,
//! `le_u8`, ...).
//!
//! Each vertical load / store helper extracts fixed-width row heads
//! locally via `chunks_exact` (unrolled with `lines!` / `lines_w!`) so
//! LLVM folds them into pointer arithmetic without spilling a row-pointer
//! array across the filter, and vector arrays are built with unrolled
//! macros (`arr!`, `rep!`) so they stay in registers.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128, _mm_loadu_si32, _mm_loadu_si64,
    _mm_storeu_si128, _mm_storeu_si64,
};

use simd_tokens::{simd_entry, SimdToken};

use crate::decoder::av1::dsp::loopfilter::FilterLimits;

/// `[e(i0), e(i1), ..]` for the listed indices, unrolled (arrays of
/// vectors built in loops may be kept in memory).
macro_rules! arr {
    ([$($i:literal),*], $j:ident => $e:expr) => {
        [$({
            let $j: usize = $i;
            $e
        }),*]
    };
}

/// Runs the block `b(i)` for the listed indices, unrolled.
macro_rules! rep {
    ([$($i:literal),*], $j:ident => $b:block) => {
        $({
            let $j: usize = $i;
            $b
        })*
    };
}

/// `[e(0), .., e(N - 1)]` (one per line of an 8-bit group), unrolled.
macro_rules! lines {
    ($j:ident => $e:expr) => {
        arr!(
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ],
            $j => $e
        )
    };
}

/// `[e(0), .., e(N / 2 - 1)]` (one per line of a 16-bit group), unrolled.
macro_rules! lines_w {
    ($j:ident => $e:expr) => {
        arr!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], $j => $e)
    };
}

/// Vector of 8-bit or 16-bit lanes.
type V = __m256i;
/// Mask of 8-bit lanes.
type M = __m256i;
/// Mask of 16-bit lanes.
type MW = __m256i;
/// 8-bit lanes per vector.
const N: usize = 32;
/// 128-bit lanes per vector.
const LANES: usize = 2;

/// `vpshufb` indices on a broadcast 64-bit lane: 8-bit lane `i` takes
/// byte `i / 4`.
const EXPAND8: [u8; 32] = expand8_index();
/// `vpshufb` indices on a broadcast 32-bit lane: 16-bit lane `i` takes
/// byte `i / 4` (zero extended).
const EXPAND16: [u8; 32] = expand16_index();

const fn expand8_index() -> [u8; 32] {
    let mut r = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        // Lane `i / 16` was broadcast from the same 8 bytes: lane 0 takes
        // segments 0..4, lane 1 segments 4..8.
        r[i] = ((i / 16) * 4 + (i % 16) / 4) as u8;
        i += 1;
    }
    r
}

const fn expand16_index() -> [u8; 32] {
    let mut r = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        r[i] = if i % 2 == 0 { ((i / 16) * 2 + (i % 16) / 8) as u8 } else { 0x80 };
        i += 1;
    }
    r
}

#[inline]
#[target_feature(enable = "avx2")]
fn zero() -> V {
    _mm256_setzero_si256()
}

#[inline]
#[target_feature(enable = "avx2")]
fn ones() -> V {
    _mm256_set1_epi8(-1)
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat8(v: u8) -> V {
    _mm256_set1_epi8(v as i8)
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat16(v: i16) -> V {
    _mm256_set1_epi16(v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn and(a: V, b: V) -> V {
    _mm256_and_si256(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn or(a: V, b: V) -> V {
    _mm256_or_si256(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn xor(a: V, b: V) -> V {
    _mm256_xor_si256(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn max_u8(a: V, b: V) -> V {
    _mm256_max_epu8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn subs_u8(a: V, b: V) -> V {
    _mm256_subs_epu8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn adds_u8(a: V, b: V) -> V {
    _mm256_adds_epu8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn adds_i8(a: V, b: V) -> V {
    _mm256_adds_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn subs_i8(a: V, b: V) -> V {
    _mm256_subs_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn add8(a: V, b: V) -> V {
    _mm256_add_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub8(a: V, b: V) -> V {
    _mm256_sub_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn add16(a: V, b: V) -> V {
    _mm256_add_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub16(a: V, b: V) -> V {
    _mm256_sub_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn max16(a: V, b: V) -> V {
    _mm256_max_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn min16(a: V, b: V) -> V {
    _mm256_min_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn abs16(a: V) -> V {
    _mm256_abs_epi16(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn srli16<const S: i32>(a: V) -> V {
    _mm256_srli_epi16::<S>(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn slli16<const S: i32>(a: V) -> V {
    _mm256_slli_epi16::<S>(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn srai16<const S: i32>(a: V) -> V {
    _mm256_srai_epi16::<S>(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpacklo8(a: V, b: V) -> V {
    _mm256_unpacklo_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpackhi8(a: V, b: V) -> V {
    _mm256_unpackhi_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpacklo16(a: V, b: V) -> V {
    _mm256_unpacklo_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpackhi16(a: V, b: V) -> V {
    _mm256_unpackhi_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpacklo32(a: V, b: V) -> V {
    _mm256_unpacklo_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpackhi32(a: V, b: V) -> V {
    _mm256_unpackhi_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpacklo64(a: V, b: V) -> V {
    _mm256_unpacklo_epi64(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpackhi64(a: V, b: V) -> V {
    _mm256_unpackhi_epi64(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn packus16(a: V, b: V) -> V {
    _mm256_packus_epi16(a, b)
}

// Masks: all-ones / all-zeros lanes.

#[inline]
#[target_feature(enable = "avx2")]
fn le_u8(a: V, b: V) -> M {
    _mm256_cmpeq_epi8(_mm256_min_epu8(a, b), a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn gt_u8(a: V, b: V) -> M {
    xor(le_u8(a, b), ones())
}

#[inline]
#[target_feature(enable = "avx2")]
fn eq8(a: V, b: V) -> M {
    _mm256_cmpeq_epi8(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn ne8(a: V, b: V) -> M {
    xor(eq8(a, b), ones())
}

#[inline]
#[target_feature(enable = "avx2")]
fn le16(a: V, b: V) -> MW {
    xor(_mm256_cmpgt_epi16(a, b), ones())
}

#[inline]
#[target_feature(enable = "avx2")]
fn gt16(a: V, b: V) -> MW {
    _mm256_cmpgt_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn eq16(a: V, b: V) -> MW {
    _mm256_cmpeq_epi16(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn ne16(a: V, b: V) -> MW {
    xor(eq16(a, b), ones())
}

#[inline]
#[target_feature(enable = "avx2")]
fn m_and(a: M, b: M) -> M {
    _mm256_and_si256(a, b)
}

/// `a & !b`.
#[inline]
#[target_feature(enable = "avx2")]
fn m_andnot(a: M, b: M) -> M {
    _mm256_andnot_si256(b, a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn m_any(a: M) -> bool {
    _mm256_testz_si256(a, a) == 0
}

#[inline]
#[target_feature(enable = "avx2")]
fn m_none() -> M {
    zero()
}

/// `m ? a : b` per 8-bit lane.
#[inline]
#[target_feature(enable = "avx2")]
fn sel8(m: M, a: V, b: V) -> V {
    _mm256_blendv_epi8(b, a, m)
}

#[inline]
#[target_feature(enable = "avx2")]
fn mw_and(a: MW, b: MW) -> MW {
    _mm256_and_si256(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn mw_andnot(a: MW, b: MW) -> MW {
    _mm256_andnot_si256(b, a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn mw_any(a: MW) -> bool {
    _mm256_testz_si256(a, a) == 0
}

#[inline]
#[target_feature(enable = "avx2")]
fn mw_none() -> MW {
    zero()
}

/// `m ? a : b` per 16-bit lane.
#[inline]
#[target_feature(enable = "avx2")]
fn sel16(m: MW, a: V, b: V) -> V {
    _mm256_blendv_epi8(b, a, m)
}

// Construction, loads and stores.

#[inline]
#[target_feature(enable = "avx2")]
fn to_u32(v: V) -> [u32; N / 4] {
    let mut a = [0u32; N / 4];
    _mm256_storeu_si256(&mut a, v);
    a
}

#[inline]
#[target_feature(enable = "avx2")]
fn load32_u8(a: &[u8; 4]) -> __m128i {
    _mm_loadu_si32(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load64_u8(a: &[u8; 8]) -> __m128i {
    _mm_loadu_si64(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn store64_u8(a: &mut [u8; 8], v: __m128i) {
    _mm_storeu_si64(a, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_u8(a: &[u8; N]) -> V {
    _mm256_loadu_si256(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_u8(a: &mut [u8; N], v: V) {
    _mm256_storeu_si256(a, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load_u16(a: &[u16; N / 2]) -> V {
    _mm256_loadu_si256(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_u16(a: &mut [u16; N / 2], v: V) {
    _mm256_storeu_si256(a, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load128(a: &[u16; 8]) -> __m128i {
    _mm_loadu_si128(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn store128(a: &mut [u16; 8], v: __m128i) {
    _mm_storeu_si128(a, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn load64(a: &[u16; 4]) -> __m128i {
    _mm_loadu_si64(a)
}

#[inline]
#[target_feature(enable = "avx2")]
fn store64(a: &mut [u16; 4], v: __m128i) {
    _mm_storeu_si64(a, v)
}

/// The two 64-bit halves of `lo` and `hi` as one 128-bit vector.
#[inline]
#[target_feature(enable = "avx2")]
fn join64(lo: __m128i, hi: __m128i) -> __m128i {
    _mm_unpacklo_epi64(lo, hi)
}

/// The high 64-bit half of `v` (in the low half).
#[inline]
#[target_feature(enable = "avx2")]
fn high64(v: __m128i) -> __m128i {
    _mm_unpackhi_epi64(v, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn from_m128(a: [__m128i; LANES]) -> V {
    _mm256_set_m128i(a[1], a[0])
}

#[inline]
#[target_feature(enable = "avx2")]
fn to_m128(v: V) -> [__m128i; LANES] {
    [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)]
}

/// Lane `i` (8-bit) holds `a[i / 4]`.
#[inline]
#[target_feature(enable = "avx2")]
fn expand8(a: &[u8; N / 4]) -> V {
    let b = _mm256_broadcastq_epi64(_mm_loadu_si64(a));
    _mm256_shuffle_epi8(b, _mm256_loadu_si256(&EXPAND8))
}

/// Lane `i` (16-bit) holds `a[i / 4]`.
#[inline]
#[target_feature(enable = "avx2")]
fn expand16(a: &[u8; N / 8]) -> V {
    let b = _mm256_broadcastd_epi32(_mm_loadu_si32(a));
    _mm256_shuffle_epi8(b, _mm256_loadu_si256(&EXPAND16))
}

/// Extracts `N` immutable row heads of width `K` spaced by `stride`
/// from `win`.
#[inline(always)]
fn rows8<const K: usize>(win: &[u8], stride: usize) -> Option<[&[u8; K]; N]> {
    let (body, last) = win.split_at_checked((N - 1) * stride)?;
    let mut last = last.first_chunk::<K>();
    let mut it = body.chunks_exact(stride);
    Some(lines!(j => {
        if j + 1 < N {
            it.next()?.first_chunk::<K>()?
        } else {
            last.take()?
        }
    }))
}

/// Mutable version of [`rows8`].
#[inline(always)]
fn rows8_mut<const K: usize>(win: &mut [u8], stride: usize) -> Option<[&mut [u8; K]; N]> {
    let (body, last) = win.split_at_mut_checked((N - 1) * stride)?;
    let mut last = last.first_chunk_mut::<K>();
    let mut it = body.chunks_exact_mut(stride);
    Some(lines!(j => {
        if j + 1 < N {
            it.next()?.first_chunk_mut::<K>()?
        } else {
            last.take()?
        }
    }))
}

/// Extracts `NW` immutable row heads of width `K` spaced by `stride`
/// from `win`.
#[inline(always)]
fn rows16<const K: usize>(win: &[u16], stride: usize) -> Option<[&[u16; K]; NW]> {
    let (body, last) = win.split_at_checked((NW - 1) * stride)?;
    let mut last = last.first_chunk::<K>();
    let mut it = body.chunks_exact(stride);
    Some(lines_w!(j => {
        if j + 1 < NW {
            it.next()?.first_chunk::<K>()?
        } else {
            last.take()?
        }
    }))
}

/// Mutable version of [`rows16`].
#[inline(always)]
fn rows16_mut<const K: usize>(win: &mut [u16], stride: usize) -> Option<[&mut [u16; K]; NW]> {
    let (body, last) = win.split_at_mut_checked((NW - 1) * stride)?;
    let mut last = last.first_chunk_mut::<K>();
    let mut it = body.chunks_exact_mut(stride);
    Some(lines_w!(j => {
        if j + 1 < NW {
            it.next()?.first_chunk_mut::<K>()?
        } else {
            last.take()?
        }
    }))
}

/// Segments per 8-bit group.
const GS: usize = N / 4;
/// Lines per 16-bit group.
const NW: usize = N / 2;
/// Segments per 16-bit group.
const GSW: usize = N / 8;

/// Per lane thresholds of a group (8-bit or 16-bit lanes).
struct Th {
    limit: V,
    blimit: V,
    thresh: V,
}

// ---------------------------------------------------------------
// 8-bit lane helpers.
// ---------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx2")]
fn abd8(a: V, b: V) -> V {
    or(subs_u8(a, b), subs_u8(b, a))
}

/// Logical `a >> 1` per byte.
#[inline]
#[target_feature(enable = "avx2")]
fn shr1_u8(a: V) -> V {
    and(srli16::<1>(a), splat8(0x7f))
}

/// Arithmetic `a >> 3` per signed byte: `(a + 128) >> 3` is
/// `(a >> 3) + 16`.
#[inline]
#[target_feature(enable = "avx2")]
fn sar3_i8(a: V) -> V {
    sub8(
        and(srli16::<3>(xor(a, splat8(0x80))), splat8(0x1f)),
        splat8(16),
    )
}

/// Arithmetic `a >> 1` per signed byte.
#[inline]
#[target_feature(enable = "avx2")]
fn sar1_i8(a: V) -> V {
    sub8(
        and(srli16::<1>(xor(a, splat8(0x80))), splat8(0x7f)),
        splat8(64),
    )
}

/// Low bytes of each 128-bit lane, zero extended to 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn lo8(v: V) -> V {
    unpacklo8(v, zero())
}

/// High bytes of each 128-bit lane, zero extended to 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn hi8(v: V) -> V {
    unpackhi8(v, zero())
}

// ---------------------------------------------------------------
// Flat (wide) filters on 16-bit lanes, wrapping `u16` sums.
// ---------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx2")]
fn x3(a: V) -> V {
    add16(a, slli16::<1>(a))
}

/// Chroma 6 tap filter: outputs `p1..=q1` from `p2..=q2`.
#[inline]
#[target_feature(enable = "avx2")]
fn flat6(v: &[V; 6]) -> [V; 4] {
    let [p2, p1, p0, q0, q1, q2] = *v;
    let k4 = splat16(4);
    let p0q0 = add16(add16(p0, q0), splat16(2));
    let o0 = add16(add16(x3(p2), slli16::<1>(add16(p1, p0))), add16(q0, k4));
    let o1 = add16(add16(p2, slli16::<1>(add16(p1, p0q0))), q1);
    let o2 = add16(add16(p1, slli16::<1>(add16(p0q0, q1))), q2);
    let o3 = add16(add16(p0, slli16::<1>(add16(q0, q1))), add16(x3(q2), k4));
    [
        srli16::<3>(o0),
        srli16::<3>(o1),
        srli16::<3>(o2),
        srli16::<3>(o3),
    ]
}

/// 8 tap filter: outputs `p2..=q2` from `p3..=q3`.
#[inline]
#[target_feature(enable = "avx2")]
fn flat8(v: &[V; 8]) -> [V; 6] {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = *v;
    let mut t = add16(
        add16(x3(p3), slli16::<1>(p2)),
        add16(add16(p1, p0), add16(q0, splat16(4))),
    );
    let o0 = srli16::<3>(t);
    t = add16(sub16(t, add16(p3, p2)), add16(p1, q1));
    let o1 = srli16::<3>(t);
    t = add16(sub16(t, add16(p3, p1)), add16(p0, q2));
    let o2 = srli16::<3>(t);
    t = add16(sub16(t, add16(p3, p0)), add16(q0, q3));
    let o3 = srli16::<3>(t);
    t = add16(sub16(t, add16(p2, q0)), add16(q1, q3));
    let o4 = srli16::<3>(t);
    t = add16(sub16(t, add16(p1, q1)), add16(q2, q3));
    [o0, o1, o2, o3, o4, srli16::<3>(t)]
}

/// 16 tap filter: outputs `p5..=q5` from `p6..=q6`.
#[inline]
#[target_feature(enable = "avx2")]
fn flat16(v: &[V; 14]) -> [V; 12] {
    let [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = *v;
    let mut o = [zero(); 12];
    let mut t = add16(
        add16(sub16(slli16::<3>(p6), p6), slli16::<1>(add16(p5, p4))),
        add16(add16(add16(p3, p2), add16(p1, p0)), add16(q0, splat16(8))),
    );
    o[0] = srli16::<4>(t);
    t = add16(sub16(t, add16(p6, p6)), add16(p3, q1));
    o[1] = srli16::<4>(t);
    t = add16(sub16(t, add16(p6, p5)), add16(p2, q2));
    o[2] = srli16::<4>(t);
    t = add16(sub16(t, add16(p6, p4)), add16(p1, q3));
    o[3] = srli16::<4>(t);
    t = add16(sub16(t, add16(p6, p3)), add16(p0, q4));
    o[4] = srli16::<4>(t);
    t = add16(sub16(t, add16(p6, p2)), add16(q0, q5));
    o[5] = srli16::<4>(t);
    t = add16(sub16(t, add16(p6, p1)), add16(q1, q6));
    o[6] = srli16::<4>(t);
    t = add16(sub16(t, add16(p5, p0)), add16(q2, q6));
    o[7] = srli16::<4>(t);
    t = add16(sub16(t, add16(p4, q0)), add16(q3, q6));
    o[8] = srli16::<4>(t);
    t = add16(sub16(t, add16(p3, q1)), add16(q4, q6));
    o[9] = srli16::<4>(t);
    t = add16(sub16(t, add16(p2, q2)), add16(q5, q6));
    o[10] = srli16::<4>(t);
    t = add16(sub16(t, add16(p1, q3)), add16(q6, q6));
    o[11] = srli16::<4>(t);
    o
}

// ---------------------------------------------------------------
// 8-bit filter.
// ---------------------------------------------------------------

/// Filter mask, narrow filter and (for `SIZE == 6`) flat filter of
/// the lines in `s` (`s[7 + k]` holds the samples at signed offset
/// `k` from `q0`, `s[3..11]` populated). Returns the modified
/// radius so far (0 or 2), or 3 if the 8 or 16 tap filters remain
/// to be applied to the lanes of the returned flat mask.
#[inline]
#[target_feature(enable = "avx2")]
fn core8<const SIZE: usize>(s: &mut [V; 14], valid: M, wide: M, th: &Th) -> (usize, M) {
    let [_, _, _, p3, p2, p1, p0, q0, q1, q2, q3, _, _, _] = *s;
    let inner = max_u8(abd8(p1, p0), abd8(q1, q0));
    let mut m = inner;
    if SIZE >= 6 {
        let mut ext = max_u8(abd8(p2, p1), abd8(q2, q1));
        if SIZE >= 8 {
            ext = max_u8(ext, max_u8(abd8(p3, p2), abd8(q3, q2)));
        }
        m = max_u8(m, sel8(wide, ext, zero()));
    }
    let ad0 = abd8(p0, q0);
    let e = adds_u8(adds_u8(ad0, ad0), shr1_u8(abd8(p1, q1)));
    let filt = m_and(valid, m_and(le_u8(m, th.limit), le_u8(e, th.blimit)));
    if !m_any(filt) {
        return (0, m_none());
    }
    let flat = if SIZE >= 6 {
        let mut f = max_u8(inner, max_u8(abd8(p2, p0), abd8(q2, q0)));
        if SIZE >= 8 {
            f = max_u8(f, max_u8(abd8(p3, p0), abd8(q3, q0)));
        }
        m_and(filt, m_and(wide, le_u8(f, splat8(1))))
    } else {
        m_none()
    };

    let narrow = m_andnot(filt, flat);
    if m_any(narrow) {
        let k80 = splat8(0x80);
        let hev = gt_u8(inner, th.thresh);
        let (ps1, ps0, qs0, qs1) = (xor(p1, k80), xor(p0, k80), xor(q0, k80), xor(q1, k80));
        let base = sel8(hev, subs_i8(ps1, qs1), zero());
        let d = subs_i8(qs0, ps0);
        let f = adds_i8(adds_i8(adds_i8(base, d), d), d);
        let f1 = sar3_i8(adds_i8(f, splat8(4)));
        let f2 = sar3_i8(adds_i8(f, splat8(3)));
        s[7] = sel8(narrow, xor(subs_i8(qs0, f1), k80), q0);
        s[6] = sel8(narrow, xor(adds_i8(ps0, f2), k80), p0);
        let outer = m_andnot(narrow, hev);
        let f3 = sar1_i8(add8(f1, splat8(1)));
        s[8] = sel8(outer, xor(subs_i8(qs1, f3), k80), q1);
        s[5] = sel8(outer, xor(adds_i8(ps1, f3), k80), p1);
    }

    if SIZE >= 6 && m_any(flat) {
        if SIZE == 6 {
            let v = [p2, p1, p0, q0, q1, q2];
            let lo = flat6(&arr!([0, 1, 2, 3, 4, 5], i => lo8(v[i])));
            let hi = flat6(&arr!([0, 1, 2, 3, 4, 5], i => hi8(v[i])));
            rep!([0, 1, 2, 3], i => {
                s[5 + i] = sel8(flat, packus16(lo[i], hi[i]), s[5 + i]);
            });
            return (2, m_none());
        }
        return (3, flat);
    }
    (2, m_none())
}

/// 16 tap flatness of the lanes `f16` (flat lanes of size 16) with
/// `s[0..14]` populated; applies the 16 tap filter to the lanes
/// returned.
#[inline]
#[target_feature(enable = "avx2")]
fn flat2_8(s: &mut [V; 14], f16: M) -> M {
    let (p0, q0) = (s[6], s[7]);
    let mut f = max_u8(abd8(s[2], p0), abd8(s[11], q0));
    f = max_u8(f, max_u8(abd8(s[1], p0), abd8(s[12], q0)));
    f = max_u8(f, max_u8(abd8(s[0], p0), abd8(s[13], q0)));
    let flat2 = m_and(f16, le_u8(f, splat8(1)));
    if m_any(flat2) {
        let lo = flat16(&arr!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], i => lo8(s[i])));
        let hi = flat16(&arr!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], i => hi8(s[i])));
        rep!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], i => {
            s[1 + i] = sel8(flat2, packus16(lo[i], hi[i]), s[1 + i]);
        });
    }
    flat2
}

/// Applies the 8 tap filter to the lanes `m` of `s[3..11]`.
#[inline]
#[target_feature(enable = "avx2")]
fn flat8_8(s: &mut [V; 14], m: M) {
    let lo = flat8(&arr!([3, 4, 5, 6, 7, 8, 9, 10], i => lo8(s[i])));
    let hi = flat8(&arr!([3, 4, 5, 6, 7, 8, 9, 10], i => hi8(s[i])));
    rep!([0, 1, 2, 3, 4, 5], i => {
        s[4 + i] = sel8(m, packus16(lo[i], hi[i]), s[4 + i]);
    });
}

/// Per-segment thresholds when a group mixes filter levels (rare).
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn th8_mixed(lv: &[u8; GS], lut: &[FilterLimits; 64]) -> Th {
    let mut a = [[0u8; GS]; 3];
    for i in 0..GS {
        let f = lut[(lv[i] & 63) as usize];
        a[0][i] = f.limit as u8;
        a[1][i] = f.blimit as u8;
        a[2][i] = f.thresh as u8;
    }
    Th {
        limit: expand8(&a[0]),
        blimit: expand8(&a[1]),
        thresh: expand8(&a[2]),
    }
}

/// Lane masks (filtered, size above 4, size 16) and thresholds of
/// an 8-bit group.
#[inline]
#[target_feature(enable = "avx2")]
fn masks8<const SIZE: usize>(
    sz: &[u8; GS],
    lv: &[u8; GS],
    lut: &[FilterLimits; 64],
) -> (M, M, M, Th) {
    let th = if u64::from_ne_bytes(*lv) == u64::from_ne_bytes([lv[0]; GS]) {
        let f = lut[(lv[0] & 63) as usize];
        Th {
            limit: splat8(f.limit as u8),
            blimit: splat8(f.blimit as u8),
            thresh: splat8(f.thresh as u8),
        }
    } else {
        th8_mixed(lv, lut)
    };
    let sv = expand8(sz);
    let valid = ne8(sv, zero());
    let wide = if SIZE >= 6 { gt_u8(sv, splat8(4)) } else { m_none() };
    let w16 = if SIZE == 16 { eq8(sv, splat8(16)) } else { m_none() };
    (valid, wide, w16, th)
}

/// Reach of the samples read on each side for a group of maximum
/// size `SIZE` (the outer taps of size 16 included).
const fn reach(size: usize) -> usize {
    match size {
        4 => 2,
        6 => 3,
        8 => 4,
        _ => 7,
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn row8(win: &[u8], off: usize) -> V {
    match win.get(off..).and_then(|w| w.first_chunk::<N>()) {
        Some(a) => load_u8(a),
        None => zero(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_row8(win: &mut [u8], off: usize, v: V) {
    if let Some(a) = win.get_mut(off..).and_then(|w| w.first_chunk_mut::<N>()) {
        store_u8(a, v);
    }
}

/// One group of a horizontal edge whose first `q0` sample is
/// `pos`. Returns false (nothing done) if the rows it may access
/// are not all in `buf`.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn hgroup8<const SIZE: usize>(
    buf: &mut [u8],
    pos: usize,
    stride: usize,
    sz: &[u8; GS],
    lv: &[u8; GS],
    lut: &[FilterLimits; 64],
) -> bool {
    if stride > 0x0fff_ffff {
        return false;
    }
    let rr = reach(SIZE);
    let Some(start) = pos.checked_sub(rr * stride) else {
        return false;
    };
    let Some(win) = buf
        .get_mut(start..)
        .and_then(|w| w.get_mut(..(2 * rr - 1) * stride + N))
    else {
        return false;
    };
    let (valid, wide, w16, th) = masks8::<SIZE>(sz, lv, lut);
    // `s[i]` is row `i - 7` from the edge, i.e. row `i + rr - 7`
    // of `win`.
    let r = if SIZE == 16 { 4 } else { rr };
    let mut s = [zero(); 14];
    rep!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], i => {
        if i + r >= 7 && i < 7 + r {
            s[i] = row8(win, (i + rr - 7) * stride);
        }
    });
    let (mut m, flat) = core8::<SIZE>(&mut s, valid, wide, &th);
    if SIZE >= 8 && m == 3 {
        let mut f8 = flat;
        let f16 = m_and(flat, w16);
        if SIZE == 16 && m_any(f16) {
            rep!([0, 1, 2, 11, 12, 13], i => {
                s[i] = row8(win, i * stride);
            });
            let flat2 = flat2_8(&mut s, f16);
            if m_any(flat2) {
                m = 6;
                f8 = m_andnot(flat, flat2);
            }
        }
        if m_any(f8) {
            flat8_8(&mut s, f8);
        }
    }
    if m == 0 {
        return true;
    }
    rep!([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], i => {
        if i + m >= 7 && i < 7 + m {
            store_row8(win, (i + rr - 7) * stride, s[i]);
        }
    });
    true
}

/// Columns `0..4` of the `N` lines of `win`: line `16 l + j` in
/// byte `j` of 128-bit lane `l` of each column.
#[inline]
#[target_feature(enable = "avx2")]
fn cols4_8(win: &[u8], stride: usize) -> [V; 4] {
    let Some(rows) = rows8::<4>(win, stride) else {
        return [zero(); 4];
    };
    let r: [V; 16] = lines_w!(j => from_m128([load32_u8(rows[j]), load32_u8(rows[16 + j])]));
    // a[k]: columns 0..4 of lines 2k, 2k + 1 interleaved.
    let a: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => unpacklo8(r[2 * k], r[2 * k + 1]));
    // b[j]: 32-bit lane c holds column c of lines 4j..4j + 4.
    let b: [V; 4] = arr!([0, 1, 2, 3], j => unpacklo16(a[2 * j], a[2 * j + 1]));
    let (c0, c1) = (unpacklo32(b[0], b[1]), unpackhi32(b[0], b[1]));
    let (c2, c3) = (unpacklo32(b[2], b[3]), unpackhi32(b[2], b[3]));
    [
        unpacklo64(c0, c2),
        unpackhi64(c0, c2),
        unpacklo64(c1, c3),
        unpackhi64(c1, c3),
    ]
}

/// Inverse of [`cols4_8`].
#[inline]
#[target_feature(enable = "avx2")]
fn store_cols4_8(win: &mut [u8], stride: usize, c: &[V]) {
    let Some(rows) = rows8_mut::<4>(win, stride) else {
        return;
    };
    let (a0, a1) = (unpacklo8(c[0], c[1]), unpackhi8(c[0], c[1]));
    let (b0, b1) = (unpacklo8(c[2], c[3]), unpackhi8(c[2], c[3]));
    // Line `16 l + r` is 32-bit lane `4 l + r % 4` of `a[r / 4]`.
    let a = [
        to_u32(unpacklo16(a0, b0)),
        to_u32(unpackhi16(a0, b0)),
        to_u32(unpacklo16(a1, b1)),
        to_u32(unpackhi16(a1, b1)),
    ];
    for l in 0..LANES {
        rep!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], r => {
            *rows[16 * l + r] = a[r / 4][4 * l + r % 4].to_le_bytes();
        });
    }
}

/// Columns `0..8` of the `N` lines of `win` (see [`cols4_8`]).
#[inline]
#[target_feature(enable = "avx2")]
fn cols8_8(win: &[u8], stride: usize) -> [V; 8] {
    let Some(rows) = rows8::<8>(win, stride) else {
        return [zero(); 8];
    };
    let r: [V; 16] = lines_w!(j => from_m128([load64_u8(rows[j]), load64_u8(rows[16 + j])]));
    // a[k]: columns 0..8 of lines 2k, 2k + 1 interleaved.
    let a: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => unpacklo8(r[2 * k], r[2 * k + 1]));
    // b[2j + h]: 32-bit lane c holds column 4h + c of lines
    // 4j..4j + 4.
    let b: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (x, y) = (a[k & !1], a[k | 1]);
        if k % 2 == 0 { unpacklo16(x, y) } else { unpackhi16(x, y) }
    });
    // c[4g + k]: 64-bit lanes hold columns 2k, 2k + 1 of lines
    // 8g..8g + 8.
    let c: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (g, h) = (k / 4, (k / 2) % 2);
        let (x, y) = (b[4 * g + h], b[4 * g + h + 2]);
        if k % 2 == 0 { unpacklo32(x, y) } else { unpackhi32(x, y) }
    });
    arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (x, y) = (c[k / 2], c[4 + k / 2]);
        if k % 2 == 0 { unpacklo64(x, y) } else { unpackhi64(x, y) }
    })
}

/// Inverse of [`cols8_8`].
#[inline]
#[target_feature(enable = "avx2")]
fn store_cols8_8(win: &mut [u8], stride: usize, c: &[V]) {
    let Some(rows) = rows8_mut::<8>(win, stride) else {
        return;
    };
    // d[2i + h]: columns 2i, 2i + 1 of lines 8h..8h + 8.
    let d: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (x, y) = (c[k & !1], c[k | 1]);
        if k % 2 == 0 { unpacklo8(x, y) } else { unpackhi8(x, y) }
    });
    rep!([0, 1], h => {
        // Columns 0..4 / 4..8 of lines 8h + (0..4, 4..8).
        let (e0, e1) = (unpacklo16(d[h], d[2 + h]), unpackhi16(d[h], d[2 + h]));
        let (f0, f1) = (unpacklo16(d[4 + h], d[6 + h]), unpackhi16(d[4 + h], d[6 + h]));
        // Lines 8h + 2k, 8h + 2k + 1 in the 64-bit halves.
        let g = [unpacklo32(e0, f0), unpackhi32(e0, f0), unpacklo32(e1, f1), unpackhi32(e1, f1)];
        rep!([0, 1, 2, 3], k => {
            let [a0, a1] = to_m128(g[k]);
            let j = 8 * h + 2 * k;
            store64_u8(rows[j], a0);
            store64_u8(rows[j + 1], high64(a0));
            store64_u8(rows[16 + j], a1);
            store64_u8(rows[16 + j + 1], high64(a1));
        });
    });
}

/// One group of a vertical edge whose first `q0` sample is `pos`
/// (see [`hgroup8`]).
#[inline(never)]
#[target_feature(enable = "avx2")]
fn vgroup8<const SIZE: usize>(
    buf: &mut [u8],
    pos: usize,
    stride: usize,
    sz: &[u8; GS],
    lv: &[u8; GS],
    lut: &[FilterLimits; 64],
) -> bool {
    let rr = if SIZE == 6 { 4 } else { reach(SIZE) };
    if stride < 2 * rr || stride > 0x0fff_ffff {
        return false;
    }
    let Some(win) = pos
        .checked_sub(rr)
        .and_then(|start| buf.get_mut(start..))
        .and_then(|w| w.get_mut(..(N - 1) * stride + 2 * rr))
    else {
        return false;
    };
    let (valid, wide, w16, th) = masks8::<SIZE>(sz, lv, lut);
    // `s[i]` is column `i + rr - 7` of `win`.
    let mut s = [zero(); 14];
    if SIZE == 4 {
        s[5..9].copy_from_slice(&cols4_8(win, stride));
    } else if let Some(w) = win.get(rr - 4..) {
        s[3..11].copy_from_slice(&cols8_8(w, stride));
    }
    let (mut m, flat) = core8::<SIZE>(&mut s, valid, wide, &th);
    if SIZE >= 8 && m == 3 {
        let mut f8 = flat;
        let f16 = m_and(flat, w16);
        if SIZE == 16 && m_any(f16) {
            let lo = cols4_8(win, stride);
            let hi = win.get(10..).map_or([zero(); 4], |w| cols4_8(w, stride));
            s[0..3].copy_from_slice(&lo[0..3]);
            s[11..14].copy_from_slice(&hi[1..4]);
            let flat2 = flat2_8(&mut s, f16);
            if m_any(flat2) {
                m = 6;
                f8 = m_andnot(flat, flat2);
            }
        }
        if m_any(f8) {
            flat8_8(&mut s, f8);
        }
    }
    match m {
        0 => {}
        1 | 2 => {
            if let Some(w) = win.get_mut(rr - 2..) {
                store_cols4_8(w, stride, &s[5..9]);
            }
        }
        3 => {
            if let Some(w) = win.get_mut(rr - 4..) {
                store_cols8_8(w, stride, &s[3..11]);
            }
        }
        _ => {
            if let Some(w) = win.get_mut(rr - 6..) {
                store_cols4_8(w, stride, &s[1..5]);
            }
            if let Some(w) = win.get_mut(rr - 2..) {
                store_cols8_8(w, stride, &s[5..13]);
            }
        }
    }
    true
}

/// Group `g` (segments `G g..G g + G`) of `a`.
#[inline]
fn group<const G: usize>(a: &[u8], g: usize) -> Option<&[u8; G]> {
    a.get(g * G..)?.first_chunk::<G>()
}

/// The first group from `g` on that may have a non-zero size: skips
/// zero sizes 16 segments at a time (most segments of a horizontal edge
/// are zero).
#[inline]
fn skip_zero<const G: usize>(sizes: &[u8], mut g: usize) -> usize {
    while let Some(w) = sizes.get(g * G..).and_then(|s| s.first_chunk::<16>()) {
        let w = u128::from_le_bytes(*w);
        if w != 0 {
            return g + (w.trailing_zeros() as usize / 8) / G;
        }
        g += 16 / G;
    }
    g
}

/// Bitwise OR of an 8-segment group's sizes (all in `{0, 4, 6, 8, 16}`):
/// `0` = skip, `1..=4` = 4, `5..=7` = 6, `8..=15` = 8, `>= 16` = 16.
#[inline]
fn size_or8(sz: &[u8; GS]) -> u8 {
    let w = u64::from_ne_bytes(*sz);
    if w == 0 {
        return 0;
    }
    let w = (w | (w >> 32)) as u32;
    let w = (w | (w >> 16)) as u16;
    (w | (w >> 8)) as u8
}

/// Bitwise OR of a 4-segment group's sizes (see [`size_or8`]).
#[inline]
fn size_or16(sz: &[u8; GSW]) -> u8 {
    let w = u32::from_ne_bytes(*sz);
    if w == 0 {
        return 0;
    }
    let w = (w | (w >> 16)) as u16;
    (w | (w >> 8)) as u8
}

/// Filters the whole groups of an 8-bit vertical (`VERT`) or
/// horizontal edge (see `dsp::LoopFilterEdgeFn`) until a group
/// cannot be filtered in place; returns the number of segments
/// filtered.
#[inline]
#[target_feature(enable = "avx2")]
fn edge8<const VERT: bool>(
    buf: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
) -> usize {
    if stride == 0 || stride > 0x0fff_ffff {
        return 0;
    }
    let ngroups = sizes.len().min(levels.len()) / GS;
    if ngroups == 0 {
        return 0;
    }
    let step = if VERT { (4 * GS) * stride } else { 4 * GS };
    let Some(pos0) = y.checked_mul(stride).and_then(|v| v.checked_add(x)) else {
        return 0;
    };
    if (ngroups - 1)
        .checked_mul(step)
        .and_then(|d| pos0.checked_add(d))
        .is_none()
    {
        return 0;
    }
    let mut g = 0;
    while g < ngroups {
        let (Some(sz), Some(lv)) = (group::<GS>(sizes, g), group::<GS>(levels, g)) else {
            return g * GS;
        };
        let or = size_or8(sz);
        if or == 0 {
            g = skip_zero::<GS>(sizes, g + 1);
            continue;
        }
        let pos = pos0 + g * step;
        let ok = if VERT {
            match or {
                1..=4 => vgroup8::<4>(buf, pos, stride, sz, lv, lut),
                5..=7 => vgroup8::<6>(buf, pos, stride, sz, lv, lut),
                8..=15 => vgroup8::<8>(buf, pos, stride, sz, lv, lut),
                _ => vgroup8::<16>(buf, pos, stride, sz, lv, lut),
            }
        } else {
            match or {
                1..=4 => hgroup8::<4>(buf, pos, stride, sz, lv, lut),
                5..=7 => hgroup8::<6>(buf, pos, stride, sz, lv, lut),
                8..=15 => hgroup8::<8>(buf, pos, stride, sz, lv, lut),
                _ => hgroup8::<16>(buf, pos, stride, sz, lv, lut),
            }
        };
        if !ok {
            return g * GS;
        }
        g += 1;
    }
    ngroups * GS
}

// ---------------------------------------------------------------
// 10 and 12-bit filter (16-bit lanes).
// ---------------------------------------------------------------

/// Pixel constants of the 16-bit filter for one bit depth.
struct Px {
    /// `1 << (bd - 8)`: flatness threshold.
    flat: V,
    /// `[-(0x80 << (bd - 8)), (0x80 << (bd - 8)) - 1]`: signed
    /// clamping range of the narrow filter.
    lo: V,
    hi: V,
    /// `(1 << bd) - 1`.
    maxv: V,
}

#[inline]
#[target_feature(enable = "avx2")]
fn px<const BD: u32>() -> Px {
    let sh = BD - 8;
    Px {
        flat: splat16(1 << sh),
        lo: splat16(-(0x80 << sh)),
        hi: splat16((0x80 << sh) - 1),
        maxv: splat16(((1u32 << BD) - 1) as i16),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn abd16(a: V, b: V) -> V {
    abs16(sub16(a, b))
}

#[inline]
#[target_feature(enable = "avx2")]
fn clamp16(v: V, lo: V, hi: V) -> V {
    min16(max16(v, lo), hi)
}

/// 16-bit lane version of [`core8`].
#[inline]
#[target_feature(enable = "avx2")]
fn core16<const SIZE: usize>(
    s: &mut [V; 14],
    valid: MW,
    wide: MW,
    th: &Th,
    px: &Px,
) -> (usize, MW) {
    let [_, _, _, p3, p2, p1, p0, q0, q1, q2, q3, _, _, _] = *s;
    let inner = max16(abd16(p1, p0), abd16(q1, q0));
    let mut m = inner;
    if SIZE >= 6 {
        let mut ext = max16(abd16(p2, p1), abd16(q2, q1));
        if SIZE >= 8 {
            ext = max16(ext, max16(abd16(p3, p2), abd16(q3, q2)));
        }
        m = max16(m, sel16(wide, ext, zero()));
    }
    let e = add16(slli16::<1>(abd16(p0, q0)), srli16::<1>(abd16(p1, q1)));
    let filt = mw_and(valid, mw_and(le16(m, th.limit), le16(e, th.blimit)));
    if !mw_any(filt) {
        return (0, mw_none());
    }
    let flat = if SIZE >= 6 {
        let mut f = max16(inner, max16(abd16(p2, p0), abd16(q2, q0)));
        if SIZE >= 8 {
            f = max16(f, max16(abd16(p3, p0), abd16(q3, q0)));
        }
        mw_and(filt, mw_and(wide, le16(f, px.flat)))
    } else {
        mw_none()
    };

    let narrow = mw_andnot(filt, flat);
    if mw_any(narrow) {
        let (lo, hi, z, maxv) = (px.lo, px.hi, zero(), px.maxv);
        let hev = gt16(inner, th.thresh);
        let base = sel16(hev, clamp16(sub16(p1, q1), lo, hi), zero());
        let f = clamp16(add16(base, x3(sub16(q0, p0))), lo, hi);
        let f1 = srai16::<3>(min16(add16(f, splat16(4)), hi));
        let f2 = srai16::<3>(min16(add16(f, splat16(3)), hi));
        s[7] = sel16(narrow, clamp16(sub16(q0, f1), z, maxv), q0);
        s[6] = sel16(narrow, clamp16(add16(p0, f2), z, maxv), p0);
        let outer = mw_andnot(narrow, hev);
        let f3 = srai16::<1>(add16(f1, splat16(1)));
        s[8] = sel16(outer, clamp16(sub16(q1, f3), z, maxv), q1);
        s[5] = sel16(outer, clamp16(add16(p1, f3), z, maxv), p1);
    }

    if SIZE >= 6 && mw_any(flat) {
        if SIZE == 6 {
            let o = flat6(&[p2, p1, p0, q0, q1, q2]);
            rep!([0, 1, 2, 3], i => {
                s[5 + i] = sel16(flat, o[i], s[5 + i]);
            });
            return (2, mw_none());
        }
        return (3, flat);
    }
    (2, mw_none())
}

/// 16-bit lane version of [`flat2_8`].
#[inline]
#[target_feature(enable = "avx2")]
fn flat2_16(s: &mut [V; 14], f16: MW, px: &Px) -> MW {
    let (p0, q0) = (s[6], s[7]);
    let mut f = max16(abd16(s[2], p0), abd16(s[11], q0));
    f = max16(f, max16(abd16(s[1], p0), abd16(s[12], q0)));
    f = max16(f, max16(abd16(s[0], p0), abd16(s[13], q0)));
    let flat2 = mw_and(f16, le16(f, px.flat));
    if mw_any(flat2) {
        let o = flat16(s);
        rep!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], i => {
            s[1 + i] = sel16(flat2, o[i], s[1 + i]);
        });
    }
    flat2
}

/// 16-bit lane version of [`flat8_8`].
#[inline]
#[target_feature(enable = "avx2")]
fn flat8_16(s: &mut [V; 14], m: MW) {
    let o = flat8(&[s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10]]);
    rep!([0, 1, 2, 3, 4, 5], i => {
        s[4 + i] = sel16(m, o[i], s[4 + i]);
    });
}

/// 16-bit lane version of [`th8_mixed`].
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn th16_mixed<const BD: u32>(lv: &[u8; GSW], lut: &[FilterLimits; 64]) -> Th {
    const { assert!(BD == 10 || BD == 12) };
    let mut a = [[0u8; GSW]; 3];
    for i in 0..GSW {
        let f = lut[(lv[i] & 63) as usize];
        a[0][i] = f.limit as u8;
        a[1][i] = f.blimit as u8;
        a[2][i] = f.thresh as u8;
    }
    let (l, bl, th) = (expand16(&a[0]), expand16(&a[1]), expand16(&a[2]));
    if BD == 10 {
        Th {
            limit: slli16::<2>(l),
            blimit: slli16::<2>(bl),
            thresh: slli16::<2>(th),
        }
    } else {
        Th {
            limit: slli16::<4>(l),
            blimit: slli16::<4>(bl),
            thresh: slli16::<4>(th),
        }
    }
}

/// 16-bit lane version of [`masks8`].
#[inline]
#[target_feature(enable = "avx2")]
fn masks16<const SIZE: usize, const BD: u32>(
    sz: &[u8; GSW],
    lv: &[u8; GSW],
    lut: &[FilterLimits; 64],
) -> (MW, MW, MW, Th) {
    let th = if u32::from_ne_bytes(*lv) == u32::from_ne_bytes([lv[0]; GSW]) {
        let sh = BD - 8;
        let f = lut[(lv[0] & 63) as usize];
        Th {
            limit: splat16((f.limit << sh) as i16),
            blimit: splat16((f.blimit << sh) as i16),
            thresh: splat16((f.thresh << sh) as i16),
        }
    } else {
        th16_mixed::<BD>(lv, lut)
    };
    let sv = expand16(sz);
    let valid = ne16(sv, zero());
    let wide = if SIZE >= 6 { gt16(sv, splat16(4)) } else { mw_none() };
    let w16 = if SIZE == 16 { eq16(sv, splat16(16)) } else { mw_none() };
    (valid, wide, w16, th)
}

#[inline]
#[target_feature(enable = "avx2")]
fn row16(win: &[u16], off: usize) -> V {
    match win.get(off..).and_then(|w| w.first_chunk::<NW>()) {
        Some(a) => load_u16(a),
        None => zero(),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_row16(win: &mut [u16], off: usize, v: V) {
    if let Some(a) = win.get_mut(off..).and_then(|w| w.first_chunk_mut::<NW>()) {
        store_u16(a, v);
    }
}

/// 16-bit lane version of [`hgroup8`].
#[inline(never)]
#[target_feature(enable = "avx2")]
fn hgroup16<const SIZE: usize, const BD: u32>(
    buf: &mut [u16],
    pos: usize,
    stride: usize,
    sz: &[u8; GSW],
    lv: &[u8; GSW],
    lut: &[FilterLimits; 64],
) -> bool {
    if stride > 0x0fff_ffff {
        return false;
    }
    let rr = reach(SIZE);
    let Some(start) = pos.checked_sub(rr * stride) else {
        return false;
    };
    let Some(win) = buf
        .get_mut(start..)
        .and_then(|w| w.get_mut(..(2 * rr - 1) * stride + NW))
    else {
        return false;
    };
    let (valid, wide, w16, th) = masks16::<SIZE, BD>(sz, lv, lut);
    let px = px::<BD>();
    let r = if SIZE == 16 { 4 } else { rr };
    let mut s = [zero(); 14];
    rep!([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], i => {
        if i + r >= 7 && i < 7 + r {
            s[i] = row16(win, (i + rr - 7) * stride);
        }
    });
    let (mut m, flat) = core16::<SIZE>(&mut s, valid, wide, &th, &px);
    if SIZE >= 8 && m == 3 {
        let mut f8 = flat;
        let f16 = mw_and(flat, w16);
        if SIZE == 16 && mw_any(f16) {
            rep!([0, 1, 2, 11, 12, 13], i => {
                s[i] = row16(win, i * stride);
            });
            let flat2 = flat2_16(&mut s, f16, &px);
            if mw_any(flat2) {
                m = 6;
                f8 = mw_andnot(flat, flat2);
            }
        }
        if mw_any(f8) {
            flat8_16(&mut s, f8);
        }
    }
    if m == 0 {
        return true;
    }
    rep!([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], i => {
        if i + m >= 7 && i < 7 + m {
            store_row16(win, (i + rr - 7) * stride, s[i]);
        }
    });
    true
}

/// Transposes the 8x8 16-bit matrices held in each 128-bit lane of
/// 8 vectors.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose8x8(r: &[V; 8]) -> [V; 8] {
    let t: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (x, y) = (r[k & !1], r[k | 1]);
        if k % 2 == 0 { unpacklo16(x, y) } else { unpackhi16(x, y) }
    });
    let u: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (h, q) = (k / 4, k % 4);
        let (x, y) = (t[4 * h + q / 2], t[4 * h + 2 + q / 2]);
        if q % 2 == 0 { unpacklo32(x, y) } else { unpackhi32(x, y) }
    });
    arr!([0, 1, 2, 3, 4, 5, 6, 7], k => {
        let (x, y) = (u[k / 2], u[4 + k / 2]);
        if k % 2 == 0 { unpacklo64(x, y) } else { unpackhi64(x, y) }
    })
}

/// Columns `0..8` of the `NW` lines of `win` (line `8 l + j` in
/// 16-bit lane `j` of 128-bit lane `l`).
#[inline]
#[target_feature(enable = "avx2")]
fn cols8_16(win: &[u16], stride: usize) -> [V; 8] {
    let Some(rows) = rows16::<8>(win, stride) else {
        return [zero(); 8];
    };
    let r: [V; 8] = arr!([0, 1, 2, 3, 4, 5, 6, 7], d => {
        from_m128([load128(rows[d]), load128(rows[8 + d])])
    });
    transpose8x8(&r)
}

/// Inverse of [`cols8_16`].
#[inline]
#[target_feature(enable = "avx2")]
fn store_cols8_16(win: &mut [u16], stride: usize, c: &[V]) {
    let Some(rows) = rows16_mut::<8>(win, stride) else {
        return;
    };
    let r = transpose8x8(&arr!([0, 1, 2, 3, 4, 5, 6, 7], k => c[k]));
    rep!([0, 1, 2, 3, 4, 5, 6, 7], d => {
        let [a0, a1] = to_m128(r[d]);
        store128(rows[d], a0);
        store128(rows[8 + d], a1);
    });
}

/// Columns `0..4` of the `NW` lines of `win`.
#[inline]
#[target_feature(enable = "avx2")]
fn cols4_16(win: &[u16], stride: usize) -> [V; 4] {
    let Some(rows) = rows16::<4>(win, stride) else {
        return [zero(); 4];
    };
    // r[d]: lines 8l + d and 8l + d + 4 in the 64-bit halves of
    // 128-bit lane l.
    let r: [V; 4] = arr!([0, 1, 2, 3], d => {
        from_m128([
            join64(load64(rows[d]), load64(rows[4 + d])),
            join64(load64(rows[8 + d]), load64(rows[12 + d])),
        ])
    });
    let (t0, t1) = (unpacklo16(r[0], r[1]), unpackhi16(r[0], r[1]));
    let (t2, t3) = (unpacklo16(r[2], r[3]), unpackhi16(r[2], r[3]));
    let (u0, u1) = (unpacklo32(t0, t2), unpackhi32(t0, t2));
    let (u2, u3) = (unpacklo32(t1, t3), unpackhi32(t1, t3));
    [
        unpacklo64(u0, u2),
        unpackhi64(u0, u2),
        unpacklo64(u1, u3),
        unpackhi64(u1, u3),
    ]
}

/// Inverse of [`cols4_16`].
#[inline]
#[target_feature(enable = "avx2")]
fn store_cols4_16(win: &mut [u16], stride: usize, c: &[V]) {
    let Some(rows) = rows16_mut::<4>(win, stride) else {
        return;
    };
    let (u0, u1) = (unpacklo16(c[0], c[1]), unpackhi16(c[0], c[1]));
    let (u2, u3) = (unpacklo16(c[2], c[3]), unpackhi16(c[2], c[3]));
    // Lines (0, 1), (2, 3), (4, 5), (6, 7) of each 128-bit lane.
    let r = [
        unpacklo32(u0, u2),
        unpackhi32(u0, u2),
        unpacklo32(u1, u3),
        unpackhi32(u1, u3),
    ];
    rep!([0, 1, 2, 3], j => {
        let [a0, a1] = to_m128(r[j]);
        store64(rows[2 * j], a0);
        store64(rows[2 * j + 1], high64(a0));
        store64(rows[8 + 2 * j], a1);
        store64(rows[8 + 2 * j + 1], high64(a1));
    });
}

/// 16-bit lane version of [`vgroup8`].
#[inline(never)]
#[target_feature(enable = "avx2")]
fn vgroup16<const SIZE: usize, const BD: u32>(
    buf: &mut [u16],
    pos: usize,
    stride: usize,
    sz: &[u8; GSW],
    lv: &[u8; GSW],
    lut: &[FilterLimits; 64],
) -> bool {
    let rr = if SIZE == 6 { 4 } else { reach(SIZE) };
    if stride < 2 * rr || stride > 0x0fff_ffff {
        return false;
    }
    let Some(win) = pos
        .checked_sub(rr)
        .and_then(|start| buf.get_mut(start..))
        .and_then(|w| w.get_mut(..(NW - 1) * stride + 2 * rr))
    else {
        return false;
    };
    let (valid, wide, w16, th) = masks16::<SIZE, BD>(sz, lv, lut);
    let px = px::<BD>();
    let mut s = [zero(); 14];
    if SIZE == 4 {
        s[5..9].copy_from_slice(&cols4_16(win, stride));
    } else if let Some(w) = win.get(rr - 4..) {
        s[3..11].copy_from_slice(&cols8_16(w, stride));
    }
    let (mut m, flat) = core16::<SIZE>(&mut s, valid, wide, &th, &px);
    if SIZE >= 8 && m == 3 {
        let mut f8 = flat;
        let f16 = mw_and(flat, w16);
        if SIZE == 16 && mw_any(f16) {
            let lo = cols4_16(win, stride);
            let hi = win.get(10..).map_or([zero(); 4], |w| cols4_16(w, stride));
            s[0..3].copy_from_slice(&lo[0..3]);
            s[11..14].copy_from_slice(&hi[1..4]);
            let flat2 = flat2_16(&mut s, f16, &px);
            if mw_any(flat2) {
                m = 6;
                f8 = mw_andnot(flat, flat2);
            }
        }
        if mw_any(f8) {
            flat8_16(&mut s, f8);
        }
    }
    match m {
        0 => {}
        1 | 2 => {
            if let Some(w) = win.get_mut(rr - 2..) {
                store_cols4_16(w, stride, &s[5..9]);
            }
        }
        3 => {
            if let Some(w) = win.get_mut(rr - 4..) {
                store_cols8_16(w, stride, &s[3..11]);
            }
        }
        _ => {
            if let Some(w) = win.get_mut(rr - 6..) {
                store_cols4_16(w, stride, &s[1..5]);
            }
            if let Some(w) = win.get_mut(rr - 2..) {
                store_cols8_16(w, stride, &s[5..13]);
            }
        }
    }
    true
}

/// 16-bit lane version of [`edge8`] (bit depth `BD`, 10 or 12).
#[inline]
#[target_feature(enable = "avx2")]
fn edge16<const VERT: bool, const BD: u32>(
    buf: &mut [u16],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
) -> usize {
    const { assert!(BD == 10 || BD == 12) };
    if stride == 0 || stride > 0x0fff_ffff {
        return 0;
    }
    let ngroups = sizes.len().min(levels.len()) / GSW;
    if ngroups == 0 {
        return 0;
    }
    let step = if VERT { (4 * GSW) * stride } else { 4 * GSW };
    let Some(pos0) = y.checked_mul(stride).and_then(|v| v.checked_add(x)) else {
        return 0;
    };
    if (ngroups - 1)
        .checked_mul(step)
        .and_then(|d| pos0.checked_add(d))
        .is_none()
    {
        return 0;
    }
    let mut g = 0;
    while g < ngroups {
        let (Some(sz), Some(lv)) = (group::<GSW>(sizes, g), group::<GSW>(levels, g)) else {
            return g * GSW;
        };
        let or = size_or16(sz);
        if or == 0 {
            g = skip_zero::<GSW>(sizes, g + 1);
            continue;
        }
        let pos = pos0 + g * step;
        let ok = if VERT {
            match or {
                1..=4 => vgroup16::<4, BD>(buf, pos, stride, sz, lv, lut),
                5..=7 => vgroup16::<6, BD>(buf, pos, stride, sz, lv, lut),
                8..=15 => vgroup16::<8, BD>(buf, pos, stride, sz, lv, lut),
                _ => vgroup16::<16, BD>(buf, pos, stride, sz, lv, lut),
            }
        } else {
            match or {
                1..=4 => hgroup16::<4, BD>(buf, pos, stride, sz, lv, lut),
                5..=7 => hgroup16::<6, BD>(buf, pos, stride, sz, lv, lut),
                8..=15 => hgroup16::<8, BD>(buf, pos, stride, sz, lv, lut),
                _ => hgroup16::<16, BD>(buf, pos, stride, sz, lv, lut),
            }
        };
        if !ok {
            return g * GSW;
        }
        g += 1;
    }
    ngroups * GSW
}

/// 8-bit whole edge kernel (`VERT`: vertical edge) for the edge
/// contract of `dsp::LoopFilterEdgeFn`; returns the number of leading
/// segments filtered (the others are left to the caller).
#[allow(clippy::too_many_arguments)]
#[simd_entry]
#[target_feature(enable = "avx2")]
pub(super) fn edge_u8<const VERT: bool>(
    buf: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
    _token: impl SimdToken,
) -> usize {
    edge8::<VERT>(buf, stride, x, y, sizes, levels, lut)
}

/// 10 and 12-bit version of [`edge_u8`].
#[allow(clippy::too_many_arguments)]
#[simd_entry]
#[target_feature(enable = "avx2")]
pub(super) fn edge_u16<const VERT: bool, const BD: u32>(
    buf: &mut [u16],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
    _token: impl SimdToken,
) -> usize {
    edge16::<VERT, BD>(buf, stride, x, y, sizes, levels, lut)
}
