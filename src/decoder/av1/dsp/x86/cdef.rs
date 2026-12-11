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

//! AVX2 kernels for the CDEF (direction search and filter).
//!
//! The whole [`CdefUnit`] (spec 7.15: direction search, strength
//! adjustment and filter of the 8x8 blocks of a 64x64 unit) runs inside one
//! `#[target_feature]` function per tier (`Dsp::cdef_unit`), so that the
//! token check and the call overhead are paid once per unit and all block
//! kernels are inlined. The driver mirrors `dsp::cdef::cdef_unit`.
//!
//! * Direction search: two horizontally adjacent 8x8 blocks per call, one
//!   block per 128-bit lane, see `avx2::dir_costs`.
//! * Filter, 8-bit blocks whose border is inside the frame: `u8` lanes
//!   (32 per AVX2 vector: four rows of an 8 wide block, or four rows of the
//!   4 wide blocks of both chroma planes), like the `std::simd` `u8_path`.
//! * Filter, all other blocks (10 / 12-bit, frame borders): `i16` lanes
//!   (16 per AVX2 vector: two rows of an 8 wide block, or two rows of the 4
//!   wide blocks of both chroma planes). Samples outside the frame hold
//!   [`K16_SENTINEL`] (`0x8000`) instead of `CDEF_VERY_LARGE`: like dav1d's
//!   padding value its constrain() is 0 (`|p - x| >= 2^14`, see
//!   `dsp::cdef`), unsigned `min` ignores it and signed `max` ignores it,
//!   so no masking is needed anywhere.
//!
//! Both filters first copy the block and its border into a local buffer
//! with row stride [`TMP_STRIDE`], so that every tap is read through a
//! fixed size window at a constant offset (`window`), and rows `r` and `r +
//! 1` (or `r + 2`) of a tap are combined from two contiguous loads.
//!
//! Parameters outside the exactness conditions of the fast paths (never
//! produced by conformant streams) use the portable kernel.
//!
//! [`Tier::Avx512`] also installs the AVX2 kernels: on the Ice Lake-SP
//! development host, 512-bit versions of these kernels (four blocks per
//! direction search, whole 8x8 blocks per filter vector) were faster in
//! isolation but slowed down the whole decoder (AVX-512 frequency
//! license), and the same kernels compiled with AVX-512VL / BW on 256-bit
//! vectors were slower than the AVX2 code.

mod avx2;

use simd_tokens::Avx2Token;

use super::Tier;
use crate::decoder::av1::dsp::cdef::{
    self, CdefUnit, CDEF_BORDER, CDEF_DIRECTIONS, FAST_MAX_STRENGTH,
};
use crate::decoder::av1::dsp::simd::cdef::SimdCdef;
use crate::decoder::av1::dsp::Dsp;
use crate::decoder::av1::pixel::Pixel;

/// Installs the 8-bit kernels of `tier` into `dsp`.
pub(super) fn init_u8(dsp: &mut Dsp<u8>, tier: Tier) {
    if tier.avx2().is_some() {
        dsp.cdef_unit = unit_avx2::<u8, 8>;
    }
}

/// Installs the kernels of `tier` for bit depth `bd` (10 or 12) into
/// `dsp`.
pub(super) fn init_u16(dsp: &mut Dsp<u16>, bd: u32, tier: Tier) {
    if tier.avx2().is_some() {
        dsp.cdef_unit = match bd {
            8 => unit_avx2::<u16, 8>,
            10 => unit_avx2::<u16, 10>,
            _ => unit_avx2::<u16, 12>,
        };
    }
}

/// `Dsp::cdef_unit` entry of the AVX2 kernels.
fn unit_avx2<T: Px, const BD: u32>(u: &mut CdefUnit<'_, T>) {
    match Avx2Token::try_new() {
        Some(token) => avx2::cdef_unit(u, token),
        None => cdef::cdef_unit::<T, SimdCdef<BD>>(u),
    }
}

/// Access to the samples of a [`Pixel`] slice as `u8` or `u16`.
pub(crate) trait Px: Pixel {
    fn u8s(s: &[Self]) -> Option<&[u8]>;
    fn u8s_mut(s: &mut [Self]) -> Option<&mut [u8]>;
    fn u16s(s: &[Self]) -> Option<&[u16]>;
    fn u16s_mut(s: &mut [Self]) -> Option<&mut [u16]>;
}

impl Px for u8 {
    #[inline(always)]
    fn u8s(s: &[Self]) -> Option<&[u8]> {
        Some(s)
    }
    #[inline(always)]
    fn u8s_mut(s: &mut [Self]) -> Option<&mut [u8]> {
        Some(s)
    }
    #[inline(always)]
    fn u16s(_: &[Self]) -> Option<&[u16]> {
        None
    }
    #[inline(always)]
    fn u16s_mut(_: &mut [Self]) -> Option<&mut [u16]> {
        None
    }
}

impl Px for u16 {
    #[inline(always)]
    fn u8s(_: &[Self]) -> Option<&[u8]> {
        None
    }
    #[inline(always)]
    fn u8s_mut(_: &mut [Self]) -> Option<&mut [u8]> {
        None
    }
    #[inline(always)]
    fn u16s(s: &[Self]) -> Option<&[u16]> {
        Some(s)
    }
    #[inline(always)]
    fn u16s_mut(s: &mut [Self]) -> Option<&mut [u16]> {
        Some(s)
    }
}

/// Row stride of the local copy of a block and its border.
const TMP_STRIDE: usize = 16;

/// Length of the local copy: 12 rows (`H + 2 * CDEF_BORDER`) and one row of
/// slack for the windows.
const TMP_LEN: usize = 13 * TMP_STRIDE;

/// Length of the window of the local copy read through one tap: covers all
/// loads of an `8 x 8` (or `4 x 8`) block (8 rows, read 2 or 4 rows at a
/// time with 32-byte / 16-sample loads).
const WIN_LEN: usize = 8 * TMP_STRIDE;

/// Index of the block's top-left sample in the local copy.
const TMP_BASE: usize = CDEF_BORDER * TMP_STRIDE + CDEF_BORDER;

// The windows of all taps (offsets up to `2 * TMP_STRIDE + 2`) fit.
const _: () = assert!(2 * TMP_BASE + WIN_LEN <= TMP_LEN);

/// Padding value of unavailable samples on `i16` lanes (see the module
/// documentation).
const K16_SENTINEL: u16 = 0x8000;

/// Window of the local block copy `tmp` seen through the tap at index
/// offset `off` (see [`tap_offsets`]). Always `Some` for tap offsets.
#[inline(always)]
fn window<E>(tmp: &[E; TMP_LEN], off: isize) -> Option<&[E; WIN_LEN]> {
    // Tap offsets are in `-TMP_BASE..=TMP_BASE`; the clamp lets the
    // compiler drop the bounds check.
    let start = TMP_BASE.wrapping_add_signed(off).min(TMP_LEN - WIN_LEN);
    tmp.get(start..)?.first_chunk::<WIN_LEN>()
}

/// Index of row `r` with row stride `stride` (wrapping: callers access
/// buffers only through bounds checked slices, and wrapped indices are
/// impossible for valid strides; this avoids overflow checks in the hot
/// loops).
#[inline(always)]
fn at(r: usize, stride: usize) -> usize {
    r.wrapping_mul(stride)
}

/// Tap offsets in the local block copy for direction `dir`.
struct TapOffsets {
    /// Primary tap `k` (direction `dir`, the other tap is at `-off`).
    pri: [isize; 2],
    /// Secondary taps `k` of directions `dir + 2` and `dir - 2`.
    sec: [[isize; 2]; 2],
}

#[inline(always)]
fn tap_offsets(dir: usize) -> TapOffsets {
    let off = |d: usize, k: usize| {
        let [dy, dx] = CDEF_DIRECTIONS[d & 7][k];
        dy * TMP_STRIDE as isize + dx
    };
    let (s0, s1) = ((dir + 2) & 7, (dir + 6) & 7);
    TapOffsets {
        pri: [off(dir, 0), off(dir, 1)],
        sec: [[off(s0, 0), off(s1, 0)], [off(s0, 1), off(s1, 1)]],
    }
}

/// The `u8` lane filter is exact (8-bit samples, all available) for
/// `damping <= 7` and strengths in `0..16`, not both 0: see the `std::simd`
/// `u8_path`.
#[inline(always)]
fn k8_ok(pri: i32, sec: i32, damping: i32) -> bool {
    (damping as u32) <= 7 && ((pri | sec) as u32) < 16 && (pri | sec) != 0
}

/// The `i16` lane filter is exact for `damping <= 13` and strengths below
/// [`FAST_MAX_STRENGTH`], not both 0 (see `dsp::cdef`).
#[inline(always)]
fn k16_ok(pri: i32, sec: i32, damping: i32) -> bool {
    damping <= 13
        && (0..FAST_MAX_STRENGTH).contains(&pri)
        && (0..FAST_MAX_STRENGTH).contains(&sec)
        && (pri | sec) != 0
}

#[cfg(test)]
mod tests;
