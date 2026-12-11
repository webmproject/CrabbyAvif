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

//! Shared helpers of the AVX2 intra predictors: pixel type downcasts,
//! loads widening to `u16` lanes, row access and the "unit" layout.
//!
//! Most predictors compute 16 output samples per 256-bit register of
//! `u16` lanes (a *unit*). For blocks narrower than 16 samples a unit
//! covers several rows: 4 rows of 4 samples (`W = 4`) or 2 rows of 8
//! samples (`W = 8`); for wider blocks it is 16 consecutive samples of one
//! row. [`col16`] and [`row16`] build the lanes of a unit from per-column
//! and per-row values, [`store16`] writes a unit back.

use std::any::Any;
use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128, _mm_loadu_si16, _mm_loadu_si32,
    _mm_loadu_si64, _mm_storeu_si128, _mm_storeu_si64,
};

use crate::decoder::av1::dsp::ipred::MAX_EDGE;
use crate::decoder::av1::pixel::Pixel;

/// `&[T; N]` as `&[u8; N]` if `T` is `u8` (resolved at compile time).
#[inline(always)]
pub(super) fn as_u8<T: Pixel, const N: usize>(a: &[T; N]) -> Option<&[u8; N]> {
    (a as &dyn Any).downcast_ref()
}

/// `&[T; N]` as `&[u16; N]` if `T` is `u16`.
#[inline(always)]
pub(super) fn as_u16<T: Pixel, const N: usize>(a: &[T; N]) -> Option<&[u16; N]> {
    (a as &dyn Any).downcast_ref()
}

/// `&mut [T; N]` as `&mut [u8; N]` if `T` is `u8`.
#[inline(always)]
pub(super) fn as_u8_mut<T: Pixel, const N: usize>(a: &mut [T; N]) -> Option<&mut [u8; N]> {
    (a as &mut dyn Any).downcast_mut()
}

/// `&mut [T; N]` as `&mut [u16; N]` if `T` is `u16`.
#[inline(always)]
pub(super) fn as_u16_mut<T: Pixel, const N: usize>(a: &mut [T; N]) -> Option<&mut [u16; N]> {
    (a as &mut dyn Any).downcast_mut()
}

/// True if the pixel type is `u8`.
#[inline(always)]
pub(super) fn is_u8<T: Pixel>() -> bool {
    std::mem::size_of::<T>() == 1
}

/// `N` samples from `s[off..]`, or `None` if out of bounds.
#[inline(always)]
pub(super) fn chunk<T, const N: usize>(s: &[T], off: usize) -> Option<&[T; N]> {
    s.get(off..)?.first_chunk::<N>()
}

/// Loads 4 samples as `u16` lanes 0..4 of an `__m128i`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load4<T: Pixel>(s: &[T; 4]) -> __m128i {
    if let Some(s) = as_u8(s) {
        _mm_cvtepu8_epi16(_mm_loadu_si32(s))
    } else if let Some(s) = as_u16(s) {
        _mm_loadu_si64(s)
    } else {
        _mm_setzero_si128()
    }
}

/// Loads 2 samples as `u16` lanes 0..2 of an `__m128i`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load2<T: Pixel>(s: &[T; 2]) -> __m128i {
    if let Some(s) = as_u8(s) {
        _mm_cvtepu8_epi16(_mm_loadu_si16(s))
    } else if let Some(s) = as_u16(s) {
        _mm_loadu_si32(s)
    } else {
        _mm_setzero_si128()
    }
}

/// Loads 8 samples as `u16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load8<T: Pixel>(s: &[T; 8]) -> __m128i {
    if let Some(s) = as_u8(s) {
        _mm_cvtepu8_epi16(_mm_loadu_si64(s))
    } else if let Some(s) = as_u16(s) {
        _mm_loadu_si128(s)
    } else {
        _mm_setzero_si128()
    }
}

/// Loads 16 samples as `u16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load16<T: Pixel>(s: &[T; 16]) -> __m256i {
    if let Some(s) = as_u8(s) {
        _mm256_cvtepu8_epi16(_mm_loadu_si128(s))
    } else if let Some(s) = as_u16(s) {
        _mm256_loadu_si256(s)
    } else {
        _mm256_setzero_si256()
    }
}

/// Lanes of unit `c` (`W >= 16`) or of every unit (`W < 16`) holding the
/// per-column values `e[base..base + W]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn col16<T: Pixel, const W: usize>(e: &[T; MAX_EDGE], base: usize, c: usize) -> __m256i {
    if W == 4 {
        if let Some(s) = chunk::<T, 4>(e, base) {
            return _mm256_broadcastq_epi64(load4(s));
        }
    } else if W == 8 {
        if let Some(s) = chunk::<T, 8>(e, base) {
            return _mm256_broadcastsi128_si256(load8(s));
        }
    } else if let Some(s) = chunk::<T, 16>(e, base + c * 16) {
        return load16(s);
    }
    _mm256_setzero_si256()
}

/// Lanes of the unit starting at row `i` holding the per-row values
/// `e[base + i..]` (each repeated over the `W` lanes of its row).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn row16<T: Pixel, const W: usize>(e: &[T; MAX_EDGE], base: usize, i: usize) -> __m256i {
    if W == 4 {
        if let Some(s) = chunk::<T, 4>(e, base + i) {
            return _mm256_shuffle_epi8(_mm256_broadcastq_epi64(load4(s)), exp4());
        }
    } else if W == 8 {
        if let Some(s) = chunk::<T, 2>(e, base + i) {
            return _mm256_shuffle_epi8(_mm256_broadcastd_epi32(load2(s)), exp8());
        }
    } else if let Some(&[s]) = chunk::<T, 1>(e, base + i) {
        return _mm256_set1_epi16(s.to_i32() as i16);
    }
    _mm256_setzero_si256()
}

/// `pshufb` control repeating `u16` lanes 0..4 (of each 128-bit half
/// holding lanes 0..4) 4 times: lanes `[0 x4, 1 x4 | 2 x4, 3 x4]`.
#[inline]
#[target_feature(enable = "avx2")]
fn exp4() -> __m256i {
    _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7,
        6, 7,
    )
}

/// `pshufb` control repeating `u16` lanes 0..2 8 times: `[0 x8 | 1 x8]`.
#[inline]
#[target_feature(enable = "avx2")]
fn exp8() -> __m256i {
    _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3,
    )
}

/// The rows of a `W x h` block (see [`rows`]).
pub(super) struct Rows<'a, T, const W: usize> {
    head: std::slice::ChunksExactMut<'a, T>,
    tail: Option<&'a mut [T; W]>,
}

impl<'a, T, const W: usize> Iterator for Rows<'a, T, W> {
    type Item = &'a mut [T; W];

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        match self.head.next() {
            Some(r) => {
                // The chunks have `stride >= W` samples (checked by `rows`).
                debug_assert!(r.len() >= W);
                r.first_chunk_mut::<W>()
            }
            None => self.tail.take(),
        }
    }
}

/// The `h` rows of `W` samples of the block at `dst` with row stride
/// `stride`, or `None` if `dst` is too small. Slicing `dst` up front keeps
/// the row loops free of per-row offset computations and bounds checks.
#[inline(always)]
pub(super) fn rows<T, const W: usize>(
    dst: &mut [T],
    stride: usize,
    h: usize,
) -> Option<Rows<'_, T, W>> {
    let ur = unit_rows(W);
    if W == 0 || stride < W || !(1..=64).contains(&h) || h % ur != 0 {
        return None;
    }
    let off = (h - 1).checked_mul(stride)?;
    let end = off.checked_add(W)?;
    let dst = dst.get_mut(..end)?;
    let (head, tail) = dst.split_at_mut(off);
    Some(Rows {
        head: head.chunks_exact_mut(stride),
        tail: tail.first_chunk_mut::<W>(),
    })
}

/// The next 4 rows.
#[inline(always)]
pub(super) fn next4<'a, T, const W: usize>(
    rows: &mut Rows<'a, T, W>,
) -> Option<[&'a mut [T; W]; 4]> {
    Some([rows.next()?, rows.next()?, rows.next()?, rows.next()?])
}

/// The next 2 rows.
#[inline(always)]
pub(super) fn next2<'a, T, const W: usize>(
    rows: &mut Rows<'a, T, W>,
) -> Option<[&'a mut [T; W]; 2]> {
    Some([rows.next()?, rows.next()?])
}

/// Stores 4 `u16` lanes (low 64 bits of `v`) as pixels.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store4<T: Pixel>(d: &mut [T; 4], v: __m128i) {
    if let Some(d) = as_u8_mut(d) {
        *d = _mm_cvtsi128_si32(_mm_packus_epi16(v, v)).to_le_bytes();
    } else if let Some(d) = as_u16_mut(d) {
        _mm_storeu_si64(d, v);
    }
}

/// Stores 8 `u16` lanes as pixels.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store8<T: Pixel>(d: &mut [T; 8], v: __m128i) {
    if let Some(d) = as_u8_mut(d) {
        _mm_storeu_si64(d, _mm_packus_epi16(v, v));
    } else if let Some(d) = as_u16_mut(d) {
        _mm_storeu_si128(d, v);
    }
}

/// Stores 16 `u16` lanes as pixels.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store16<T: Pixel>(d: &mut [T; 16], v: __m256i) {
    if let Some(d) = as_u8_mut(d) {
        let p = _mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi16(v, v));
        _mm_storeu_si128(d, _mm256_castsi256_si128(p));
    } else if let Some(d) = as_u16_mut(d) {
        _mm256_storeu_si256(d, v);
    }
}

/// Stores the unit `v` (`u16` lanes, values in pixel range) of a block
/// narrower than 16 samples into its next rows.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_unit<T: Pixel, const W: usize>(
    rows: &mut Rows<'_, T, W>,
    v: __m256i,
) -> Option<()> {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    if W == 4 {
        let [r0, r1, r2, r3] = next4(rows)?;
        store4(r0.first_chunk_mut()?, lo);
        store4(r1.first_chunk_mut()?, _mm_unpackhi_epi64(lo, lo));
        store4(r2.first_chunk_mut()?, hi);
        store4(r3.first_chunk_mut()?, _mm_unpackhi_epi64(hi, hi));
    } else {
        let [r0, r1] = next2(rows)?;
        store8(r0.first_chunk_mut()?, lo);
        store8(r1.first_chunk_mut()?, hi);
    }
    Some(())
}

/// Stores unit `c` (samples `16c..16c + 16`) of a row.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_col<T: Pixel, const W: usize>(
    row: &mut [T; W],
    c: usize,
    v: __m256i,
) -> Option<()> {
    store16(row.get_mut(16 * c..)?.first_chunk_mut::<16>()?, v);
    Some(())
}

/// Number of rows covered by a unit of a `W`-sample wide block.
pub(super) const fn unit_rows(w: usize) -> usize {
    if w < 16 {
        16 / w
    } else {
        1
    }
}
