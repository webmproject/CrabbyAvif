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
//! parameters once ([`block_info`]), runs the x86 kernel and falls back
//! to the `std::simd` entry it replaced for the blocks the kernel does
//! not handle (12-bit rows outside the exact `i32` range, and the 4-point
//! sizes). The 1D transforms are generated (`itx/gen_kernels_x86.py`) as
//! a macro instantiated for each lane flavor.
//!
//! No AVX-512 kernels: 512-bit vectors lower the clock of the whole
//! decoder on the reference host, and the AVX-512VL instructions on
//! 256-bit vectors bring nothing to these kernels.

mod hbd_avx2;
mod kernels;

use simd_tokens::Avx2Token;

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

/// [`ItxFn`] of the AVX2 high bit depth kernel for transform size `S` (`W x
/// H`, `NV == W * min(H, 32) / 8`), falling back to the `std::simd`
/// entry.
fn hbd_avx2_entry<
    const BD: u32,
    const S: usize,
    const W: usize,
    const H: usize,
    const NV: usize,
>(
    dst: &mut [u16],
    stride: usize,
    coeffs: &mut [i32; 1024],
    eob_type: usize,
    itx_buf: &mut ItxBuf,
) {
    if let (Some(token), Some(b)) = (Avx2Token::try_new(), block_info(eob_type, S)) {
        if hbd_avx2::transform::<BD, W, H, NV>(dst, stride, coeffs, &b, token) {
            return;
        }
    }
    itx_table::<u16, BD>()[S][(eob_type >> 16) & 15](dst, stride, coeffs, eob_type, itx_buf)
}

/// The `std::simd` table of `BD` with the AVX2 `i32` kernels for the
/// sizes of at least 8x8.
const fn hbd_avx2_table<const BD: u32>() -> [[ItxFn<u16>; 16]; 19] {
    let mut t = *itx_table::<u16, BD>();
    macro_rules! set {
        ($s:expr, $w:expr, $h:expr) => {
            t[$s] = [hbd_avx2_entry::<BD, $s, $w, $h, { $w * if $h < 32 { $h } else { 32 } / 8 }>
                as ItxFn<u16>; 16];
        };
    }
    set!(1, 8, 8);
    set!(2, 16, 16);
    set!(3, 32, 32);
    set!(4, 64, 64);
    set!(7, 8, 16);
    set!(8, 16, 8);
    set!(9, 16, 32);
    set!(10, 32, 16);
    set!(11, 32, 64);
    set!(12, 64, 32);
    set!(15, 8, 32);
    set!(16, 32, 8);
    set!(17, 16, 64);
    set!(18, 64, 16);
    t
}

static HBD12_AVX2: [[ItxFn<u16>; 16]; 19] = hbd_avx2_table::<12>();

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

#[cfg(test)]
mod tests;
