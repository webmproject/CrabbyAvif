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

//! AVX2 kernels for the inverse transforms.
//!
//! The kernels replace entries of the per `[tx_size][tx_type]` table of
//! [`Dsp`] (`itx`, 12 bits). Each installed entry decodes the block
//! parameters once ([`block_info`]) and runs the first kernel that
//! handles the block: 16-bit lanes (`s16`, for blocks whose rows and
//! columns have small absolute sums, i.e. most of them), else 32-bit
//! lanes (`hbd_avx2`, for rows within the exact `i32` range), else the
//! `std::simd` entry it replaced (also used for the 4-point sizes). The
//! 1D transforms are generated (`itx/gen_kernels_x86.py`) as macros
//! instantiated by each lane flavor.
//!
//! No AVX-512 kernels: 512-bit vectors lower the clock of the whole
//! decoder on the reference host, and the AVX-512VL instructions on
//! 256-bit vectors bring nothing to these kernels.

mod avx2_x128;
mod avx2_x256;
mod hbd_avx2;
mod kernels;
mod s16;

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm_loadu_si128, _mm_loadu_si32, _mm_loadu_si64, _mm_storeu_si128, _mm_storeu_si32,
    _mm_storeu_si64,
};
use simd_tokens::{simd_entry, Avx2Token, SimdToken};

use super::Tier;
use crate::decoder::av1::dsp::itx::{
    eob_bounds, flip_lr, flip_ud, round12, round2, tx1d_kinds, Tx1d, TRANSFORM_ROW_SHIFT,
    TX_HEIGHT_LOG2, TX_WIDTH_LOG2,
};
use crate::decoder::av1::dsp::simd::itx::{itx_table, ItxBuf};
use crate::decoder::av1::dsp::{Dsp, ItxFn};
use crate::decoder::av1::types::TxType;

/// Parameters of a non-lossless block with `eob >= 1`.
pub(super) struct BlockInfo {
    tx_type: TxType,
    /// For the blocks with only `Dequant[0][0]` non-zero whose residual
    /// is a constant (`DCT_DCT`, `H_DCT`, `V_DCT`, `IDTX` with `eob ==
    /// 1`): the width and height of the constant area at the top left.
    dc: Option<(usize, usize)>,
    row_kind: Tx1d,
    col_kind: Tx1d,
    /// Upper bounds on one more than the last non-zero row / column.
    eob_rows: usize,
    eob_cols: usize,
    log2w: usize,
    log2h: usize,
    rect2: bool,
    row_shift: u32,
    flip_ud: bool,
    flip_lr: bool,
}

/// Largest absolute input sum of a row (column) for which a transform on
/// 16-bit lanes is exact (see `simd::itx::large::S16_ROW_L1_MAX`).
const S16_ROW_L1_MAX: i16 = i16::MAX - 127;

/// [`BlockInfo`] of a block of transform size `s` (`TxSize as usize`)
/// for an [`ItxFn`] `eob_type` argument, or `None` if `eob == 0` or the
/// transform type is not defined for the size (which conformant streams
/// never use; the `std::simd` kernels handle them).
#[inline(always)]
fn block_info(eob_type: usize, s: usize) -> Option<BlockInfo> {
    let tx_type = *TxType::ALL.get((eob_type >> 16) & 15)?;
    let eob = eob_type & 0xffff;
    let log2w = *TX_WIDTH_LOG2.get(s)? as usize;
    let log2h = *TX_HEIGHT_LOG2.get(s)? as usize;
    let (tw, th) = (1usize << log2w.min(5), 1usize << log2h.min(5));
    let (col_kind, row_kind) = tx1d_kinds(tx_type);
    let legal = |k: Tx1d, log2n: usize| match k {
        Tx1d::Dct => true,
        Tx1d::Adst => log2n <= 4,
        Tx1d::Identity => log2n <= 5,
    };
    if eob == 0 || !legal(row_kind, log2w) || !legal(col_kind, log2h) {
        return None;
    }
    let dc = if eob == 1 {
        match tx_type {
            TxType::DCT_DCT => Some((1 << log2w, 1 << log2h)),
            TxType::H_DCT => Some((1 << log2w, 1)),
            TxType::V_DCT => Some((1, 1 << log2h)),
            TxType::IDTX => Some((1, 1)),
            _ => None,
        }
    } else {
        None
    };
    let (eob_rows, eob_cols) =
        if eob == 1 { (1, 1) } else { eob_bounds(eob, tw, th, row_kind, col_kind) };
    Some(BlockInfo {
        tx_type,
        dc,
        row_kind,
        col_kind,
        eob_rows,
        eob_cols,
        log2w,
        log2h,
        rect2: log2w.abs_diff(log2h) == 1,
        row_shift: *TRANSFORM_ROW_SHIFT.get(s)? as u32,
        flip_ud: log2h <= 4 && flip_ud(tx_type),
        flip_lr: log2w <= 4 && flip_lr(tx_type),
    })
}

/// Residual of a DC-only block (`b.dc` is `Some`) with `Dequant[0][0] ==
/// c0` (the portable DC-only path of `inv_txfm_add`).
#[inline(always)]
fn dc_only_value(c0: i32, b: &BlockInfo, bd: u32) -> i32 {
    let clamp = |v: i32, r: u32| v.clamp(-(1 << (r - 1)), (1 << (r - 1)) - 1);
    let col_range = (bd + 6).max(16);
    let identity = |dc: i32, log2n: usize| match log2n {
        2 => round12(dc as i64 * 5793),
        3 => dc * 2,
        4 => round12(dc as i64 * 11586),
        _ => dc * 4,
    };
    let mut dc = c0;
    if b.rect2 {
        dc = round12(dc as i64 * 2896);
    }
    dc = if matches!(b.tx_type, TxType::DCT_DCT | TxType::H_DCT) {
        clamp(round12(dc as i64 * 2896), bd + 8)
    } else {
        identity(dc, b.log2w)
    };
    dc = clamp(round2(dc, b.row_shift), col_range);
    dc = if matches!(b.tx_type, TxType::DCT_DCT | TxType::V_DCT) {
        clamp(round12(dc as i64 * 2896), col_range)
    } else {
        identity(dc, b.log2h)
    };
    round2(dc, 4)
}

/// [`ItxFn`] of the 12-bit AVX2 kernels for transform size `S` (`W x
/// H`): the 16-bit lane kernel `$s16::transform` (`NV` its block buffer
/// size), else the `i32` lane kernel (`NV32`), else the `std::simd`
/// entry.
macro_rules! hbd_entry {
    ($name:ident, $s16:ident) => {
        fn $name<
            const S: usize,
            const W: usize,
            const H: usize,
            const NV: usize,
            const NV32: usize,
        >(
            dst: &mut [u16],
            stride: usize,
            coeffs: &mut [i32; 1024],
            eob_type: usize,
            itx_buf: &mut ItxBuf,
        ) {
            if let (Some(token), Some(b), true) = (
                Avx2Token::try_new(),
                block_info(eob_type, S),
                stride >= W
                    && (H - 1)
                        .checked_mul(stride)
                        .and_then(|n| n.checked_add(W))
                        .is_some_and(|need| dst.len() >= need),
            ) {
                if $s16::transform::<W, H, NV>(dst, stride, coeffs, &b, token)
                    || hbd_avx2::transform::<12, W, H, NV32>(dst, stride, coeffs, &b, token)
                {
                    return;
                }
            }
            itx_table::<u16, 12>()[S][(eob_type >> 16) & 15](dst, stride, coeffs, eob_type, itx_buf)
        }
    };
}

hbd_entry!(hbd12_x128, avx2_x128);
hbd_entry!(hbd12_x256, avx2_x256);

/// The `std::simd` 12-bit table with the AVX2 kernels for the sizes of
/// at least 8x8 (16-bit lanes: 8 for the sizes with a dimension of 8, 16
/// otherwise).
const fn hbd12_avx2_table() -> [[ItxFn<u16>; 16]; 19] {
    let mut t = *itx_table::<u16, 12>();
    macro_rules! set {
        ($f:ident, $l:expr, $s:expr, $w:expr, $h:expr) => {
            t[$s] = [$f::<
                $s,
                $w,
                $h,
                { $w * if $h < 32 { $h } else { 32 } / $l },
                { $w * if $h < 32 { $h } else { 32 } / 8 },
            > as ItxFn<u16>; 16];
        };
    }
    set!(hbd12_x128, 8, 1, 8, 8);
    set!(hbd12_x128, 8, 7, 8, 16);
    set!(hbd12_x128, 8, 8, 16, 8);
    set!(hbd12_x128, 8, 15, 8, 32);
    set!(hbd12_x128, 8, 16, 32, 8);
    set!(hbd12_x256, 16, 2, 16, 16);
    set!(hbd12_x256, 16, 3, 32, 32);
    set!(hbd12_x256, 16, 4, 64, 64);
    set!(hbd12_x256, 16, 9, 16, 32);
    set!(hbd12_x256, 16, 10, 32, 16);
    set!(hbd12_x256, 16, 11, 32, 64);
    set!(hbd12_x256, 16, 12, 64, 32);
    set!(hbd12_x256, 16, 17, 16, 64);
    set!(hbd12_x256, 16, 18, 64, 16);
    t
}

static HBD12_AVX2: [[ItxFn<u16>; 16]; 19] = hbd12_avx2_table();

/// Installs the 8-bit kernels of `tier` into `dsp`.
pub(super) fn init_u8(dsp: &mut Dsp<u8>, tier: Tier) {
    // The `std::simd` 8-bit kernels (16-bit lanes, special paths for
    // the sparse blocks that dominate) are as fast as AVX2 versions.
    let _ = (dsp, tier);
}

/// Installs the kernels of `tier` for bit depth `bd` (10 or 12) into
/// `dsp`.
pub(super) fn init_u16(dsp: &mut Dsp<u16>, bd: u32, tier: Tier) {
    // 10 bits: the `std::simd` kernels have 16-bit lanes (for the rows
    // that allow them) and are as fast as the AVX2 `i32` kernels.
    if bd == 12 && tier.avx2().is_some() {
        dsp.itx = Some(&HBD12_AVX2);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn transpose4_128(m: [__m128i; 4]) -> [__m128i; 4] {
    let t0 = _mm_unpacklo_epi32(m[0], m[1]);
    let t1 = _mm_unpackhi_epi32(m[0], m[1]);
    let t2 = _mm_unpacklo_epi32(m[2], m[3]);
    let t3 = _mm_unpackhi_epi32(m[2], m[3]);
    [
        _mm_unpacklo_epi64(t0, t2),
        _mm_unpackhi_epi64(t0, t2),
        _mm_unpacklo_epi64(t1, t3),
        _mm_unpackhi_epi64(t1, t3),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn iwht4_128<const SHIFT: i32>(t: [__m128i; 4]) -> [__m128i; 4] {
    let mut a = if SHIFT == 0 { t[0] } else { _mm_srai_epi32::<SHIFT>(t[0]) };
    let mut c = if SHIFT == 0 { t[1] } else { _mm_srai_epi32::<SHIFT>(t[1]) };
    let mut d = if SHIFT == 0 { t[2] } else { _mm_srai_epi32::<SHIFT>(t[2]) };
    let mut b = if SHIFT == 0 { t[3] } else { _mm_srai_epi32::<SHIFT>(t[3]) };
    a = _mm_add_epi32(a, c);
    d = _mm_sub_epi32(d, b);
    let e = _mm_srai_epi32::<1>(_mm_sub_epi32(a, d));
    b = _mm_sub_epi32(e, b);
    c = _mm_sub_epi32(e, c);
    a = _mm_sub_epi32(a, b);
    d = _mm_add_epi32(d, c);
    [a, b, c, d]
}

/// Lossless 8-bit 4x4 Walsh-Hadamard reconstruction directly from `i16`
/// coefficients, widening to `i32` before `iwht4` for overflow-free exactness
/// and zeroing `coeffs[..16]` in place. Returns `false` if `dst` is too small.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn inv_wht4x4_add_u8_avx2_inner(
    dst: &mut [u8],
    stride: usize,
    coeffs: &mut [i16; 1024],
) -> bool {
    let Some(need) = stride.checked_mul(3).and_then(|n| n.checked_add(4)) else {
        return false;
    };
    if stride < 4 {
        return false;
    }
    let Some(dst) = dst.get_mut(..need) else {
        return false;
    };
    let Some(c) = coeffs.first_chunk_mut::<16>() else {
        return false;
    };
    let (c01, c23) = c.split_at_mut(8);
    let (c0, c1) = c01.split_at_mut(4);
    let (c2, c3) = c23.split_at_mut(4);
    let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
        c0.first_chunk_mut::<4>(),
        c1.first_chunk_mut::<4>(),
        c2.first_chunk_mut::<4>(),
        c3.first_chunk_mut::<4>(),
    ) else {
        return false;
    };
    let rows = [
        _mm_cvtepi16_epi32(_mm_loadu_si64(c0)),
        _mm_cvtepi16_epi32(_mm_loadu_si64(c1)),
        _mm_cvtepi16_epi32(_mm_loadu_si64(c2)),
        _mm_cvtepi16_epi32(_mm_loadu_si64(c3)),
    ];
    let (Some(c01), Some(c23)) = (c01.first_chunk_mut::<8>(), c23.first_chunk_mut::<8>()) else {
        return false;
    };
    let z128 = _mm_setzero_si128();
    _mm_storeu_si128(c01, z128);
    _mm_storeu_si128(c23, z128);
    let o = iwht4_128::<2>(transpose4_128(rows));
    let lo = _mm_set1_epi32(-(1 << 15));
    let hi = _mm_set1_epi32((1 << 15) - 1);
    let o = [
        _mm_min_epi32(_mm_max_epi32(o[0], lo), hi),
        _mm_min_epi32(_mm_max_epi32(o[1], lo), hi),
        _mm_min_epi32(_mm_max_epi32(o[2], lo), hi),
        _mm_min_epi32(_mm_max_epi32(o[3], lo), hi),
    ];
    let r = iwht4_128::<0>(transpose4_128(o));
    let r01 = _mm_packs_epi32(r[0], r[1]);
    let r23 = _mm_packs_epi32(r[2], r[3]);
    let (top, bot) = dst.split_at_mut(2 * stride);
    let (d0, d1) = top.split_at_mut(stride);
    let (d2, d3) = bot.split_at_mut(stride);
    let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
        d0.first_chunk_mut::<4>(),
        d1.first_chunk_mut::<4>(),
        d2.first_chunk_mut::<4>(),
        d3.first_chunk_mut::<4>(),
    ) else {
        return false;
    };
    let p0 = _mm_loadu_si32(d0);
    let p1 = _mm_loadu_si32(d1);
    let p2 = _mm_loadu_si32(d2);
    let p3 = _mm_loadu_si32(d3);
    let p01 = _mm_cvtepu8_epi16(_mm_unpacklo_epi32(p0, p1));
    let p23 = _mm_cvtepu8_epi16(_mm_unpacklo_epi32(p2, p3));
    let s01 = _mm_adds_epi16(p01, r01);
    let s23 = _mm_adds_epi16(p23, r23);
    let packed = _mm_packus_epi16(s01, s23);
    _mm_storeu_si32(d0, packed);
    *d1 = _mm_extract_epi32::<1>(packed).to_ne_bytes();
    *d2 = _mm_extract_epi32::<2>(packed).to_ne_bytes();
    *d3 = _mm_extract_epi32::<3>(packed).to_ne_bytes();
    true
}

/// Lossless 8/10/12-bit (`u16`) 4x4 Walsh-Hadamard reconstruction directly
/// from `i32` coefficients with exact `col_range = (bd + 6).max(16)` clamping,
/// zeroing `coeffs[..16]` in place. Returns `false` if `dst` is too small.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) fn inv_wht4x4_add_u16_avx2_inner(
    dst: &mut [u16],
    stride: usize,
    coeffs: &mut [i32; 1024],
    bd: u32,
) -> bool {
    let Some(need) = stride.checked_mul(3).and_then(|n| n.checked_add(4)) else {
        return false;
    };
    if stride < 4 {
        return false;
    }
    let Some(dst) = dst.get_mut(..need) else {
        return false;
    };
    let Some(c) = coeffs.first_chunk_mut::<16>() else {
        return false;
    };
    let (c01, c23) = c.split_at_mut(8);
    let (c0, c1) = c01.split_at_mut(4);
    let (c2, c3) = c23.split_at_mut(4);
    let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
        c0.first_chunk_mut::<4>(),
        c1.first_chunk_mut::<4>(),
        c2.first_chunk_mut::<4>(),
        c3.first_chunk_mut::<4>(),
    ) else {
        return false;
    };
    let rows = [
        _mm_loadu_si128(c0),
        _mm_loadu_si128(c1),
        _mm_loadu_si128(c2),
        _mm_loadu_si128(c3),
    ];
    let z128 = _mm_setzero_si128();
    _mm_storeu_si128(c0, z128);
    _mm_storeu_si128(c1, z128);
    _mm_storeu_si128(c2, z128);
    _mm_storeu_si128(c3, z128);
    let o = iwht4_128::<2>(transpose4_128(rows));
    let col_range = (bd + 6).max(16);
    let lo = _mm_set1_epi32(-(1 << (col_range - 1)));
    let hi = _mm_set1_epi32((1 << (col_range - 1)) - 1);
    let o = [
        _mm_min_epi32(_mm_max_epi32(o[0], lo), hi),
        _mm_min_epi32(_mm_max_epi32(o[1], lo), hi),
        _mm_min_epi32(_mm_max_epi32(o[2], lo), hi),
        _mm_min_epi32(_mm_max_epi32(o[3], lo), hi),
    ];
    let r = iwht4_128::<0>(transpose4_128(o));
    let (top, bot) = dst.split_at_mut(2 * stride);
    let (d0, d1) = top.split_at_mut(stride);
    let (d2, d3) = bot.split_at_mut(stride);
    let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
        d0.first_chunk_mut::<4>(),
        d1.first_chunk_mut::<4>(),
        d2.first_chunk_mut::<4>(),
        d3.first_chunk_mut::<4>(),
    ) else {
        return false;
    };
    let p0 = _mm_cvtepu16_epi32(_mm_loadu_si64(d0));
    let p1 = _mm_cvtepu16_epi32(_mm_loadu_si64(d1));
    let p2 = _mm_cvtepu16_epi32(_mm_loadu_si64(d2));
    let p3 = _mm_cvtepu16_epi32(_mm_loadu_si64(d3));
    let z = _mm_setzero_si128();
    let max = _mm_set1_epi32((1 << bd) - 1);
    let s0 = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(p0, r[0]), z), max);
    let s1 = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(p1, r[1]), z), max);
    let s2 = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(p2, r[2]), z), max);
    let s3 = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(p3, r[3]), z), max);
    let p01 = _mm_packus_epi32(s0, s1);
    let p23 = _mm_packus_epi32(s2, s3);
    _mm_storeu_si64(d0, p01);
    _mm_storeu_si64(d1, _mm_unpackhi_epi64(p01, p01));
    _mm_storeu_si64(d2, p23);
    _mm_storeu_si64(d3, _mm_unpackhi_epi64(p23, p23));
    true
}

/// Safe AVX2 entry point for [`inv_wht4x4_add_u8_avx2_inner`].
#[simd_entry]
#[target_feature(enable = "avx2")]
pub(crate) fn inv_wht4x4_add_u8_avx2(
    dst: &mut [u8],
    stride: usize,
    coeffs: &mut [i16; 1024],
    _token: impl SimdToken,
) -> bool {
    inv_wht4x4_add_u8_avx2_inner(dst, stride, coeffs)
}

/// Safe AVX2 entry point for [`inv_wht4x4_add_u16_avx2_inner`].
#[simd_entry]
#[target_feature(enable = "avx2")]
pub(crate) fn inv_wht4x4_add_u16_avx2(
    dst: &mut [u16],
    stride: usize,
    coeffs: &mut [i32; 1024],
    bd: u32,
    _token: impl SimdToken,
) -> bool {
    inv_wht4x4_add_u16_avx2_inner(dst, stride, coeffs, bd)
}

#[cfg(test)]
mod tests;
