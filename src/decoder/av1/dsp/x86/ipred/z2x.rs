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

//! AVX-512 (BW + VL on 256-bit registers only) z2 prediction
//! (90 < pAngle < 180) of blocks with `w + h > 16`.
//!
//! Lane `(i, j)` uses the above edge where `(j << 6) - (i + 1) * dx >= -64`
//! and the left edge otherwise. The above samples of a row are contiguous
//! (unaligned loads from the prepared above buffer, one shift per row).
//! The left samples `left[((i << 6) - (j + 1) * dy) >> 6]` differ per lane
//! and are looked up with `vpermw` / `vpermt2w` in the left edge held in
//! up to 4 registers (`h <= 64`). No upsampling happens for these sizes.
//! Only 256-bit registers are used: 512-bit instructions lower the clock
//! frequency of the whole decoder on some CPUs.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::_mm256_loadu_si256;
use simd_tokens::{simd_entry, Avx512Token, SimdToken};

use super::common::*;
use super::dir::{filter_edge, load_edge, EdgeBuf, OFF};
use crate::decoder::av1::dsp::ipred::{
    edge_filter_strength, filter_corner, IntraEdges, IntraPredParams, DR_INTRA_DERIVATIVE,
};
use crate::decoder::av1::pixel::Pixel;

/// Edge buffer length for z2 (`w, h <= 64`, no upsampling): `OFF` (16)
/// before spec index 0, up to 64 edge samples, plus 16 samples slack.
const EB_Z2: usize = 96;

/// z2 prediction of a block with `w + h > 16`. Returns `false` if the
/// block is not handled here.
///
/// Kept on `avx2` (not `avx512f`) so LLVM does not lower the edge buffer
/// zeroing and `filter_edge` copies to 512-bit `zmm` moves (which trigger
/// the AVX-512 frequency license); only [`z2`] enables AVX-512BW/VL and
/// uses 256-bit `ymm` instructions exclusively.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn predict<T: Pixel>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
    angle: i32,
    token: Avx512Token,
) -> bool {
    let (w, h) = (p.w, p.h);
    let n = w + h;
    if n <= 16 || w > 64 || h > 64 || !(91..=179).contains(&angle) {
        return false;
    }
    let (Some(&dx), Some(&dy)) = (
        DR_INTRA_DERIVATIVE.get((180 - angle) as usize),
        DR_INTRA_DERIVATIVE.get((angle - 90) as usize),
    ) else {
        return false;
    };
    if dx <= 0 || dy <= 0 {
        return false;
    }
    let filter = p.enable_intra_edge_filter;
    let ft = p.smooth_filter_type;
    let corner = if filter && n >= 24 {
        T::from_i32(filter_corner(e.left[0], e.top_left, e.above[0]))
    } else {
        e.top_left
    };
    let mut above = [0u16; EB_Z2];
    let mut left = [0u16; EB_Z2];
    if load_edge::<T, EB_Z2>(&mut above, &e.above, corner, w).is_none()
        || load_edge::<T, EB_Z2>(&mut left, &e.left, corner, h).is_none()
    {
        return false;
    }
    if filter {
        if p.have_above {
            let strength = edge_filter_strength(w, h, ft, angle - 90);
            let num_px = (w as i32).min(p.max_x - p.x + 1) + 1;
            if filter_edge::<EB_Z2>(&mut above, num_px, strength).is_none() {
                return false;
            }
        }
        if p.have_left {
            let strength = edge_filter_strength(w, h, ft, angle - 180);
            let num_px = (h as i32).min(p.max_y - p.y + 1) + 1;
            if filter_edge::<EB_Z2>(&mut left, num_px, strength).is_none() {
                return false;
            }
        }
    }
    match w {
        4 => z2::<T, 4>(dst, stride, &above, &left, h, dx, dy, token),
        8 => z2::<T, 8>(dst, stride, &above, &left, h, dx, dy, token),
        16 => z2::<T, 16>(dst, stride, &above, &left, h, dx, dy, token),
        32 => z2::<T, 32>(dst, stride, &above, &left, h, dx, dy, token),
        64 => z2::<T, 64>(dst, stride, &above, &left, h, dx, dy, token),
        _ => None,
    }
    .is_some()
}

/// Left edge samples `0..h` (`h <= 64`) in registers.
#[derive(Clone, Copy)]
struct Left {
    t: [__m256i; 4],
}

impl Left {
    #[inline]
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
    fn new(buf: &EdgeBuf<EB_Z2>, h: usize) -> Option<Self> {
        let mut t = [_mm256_setzero_si256(); 4];
        for (q, t) in t.iter_mut().enumerate().take(h.div_ceil(16)) {
            *t = _mm256_loadu_si256(chunk::<u16, 16>(buf, OFF + 16 * q)?);
        }
        Some(Self { t })
    }

    /// Sample `k` (0..h; only the low bits of `k` are used).
    /// `H_REGS` is 1 (`h <= 16`), 2 (`h <= 32`), or 4 (`h <= 64`).
    #[inline]
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
    fn get<const H_REGS: usize>(&self, k: __m256i) -> __m256i {
        let [t0, t1, t2, t3] = self.t;
        if H_REGS <= 1 {
            _mm256_permutexvar_epi16(k, t0)
        } else if H_REGS <= 2 {
            _mm256_permutex2var_epi16(t0, k, t1)
        } else {
            let lo = _mm256_permutex2var_epi16(t0, k, t1);
            let hi = _mm256_permutex2var_epi16(t2, k, t3);
            _mm256_mask_blend_epi16(_mm256_test_epi16_mask(k, _mm256_set1_epi16(32)), lo, hi)
        }
    }
}

/// `Round2(a * (32 - s) + b * s, 5)` with `s10 = s << 10`.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
fn interp(a: __m256i, b: __m256i, s10: __m256i) -> __m256i {
    _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), s10))
}

/// Above based prediction of the 16-lane chunk `c` (`j0 < 16c + 16`, so
/// `j0 <= 16c + 15` and `rb + j0 >= -1`, giving `rb + 16c >= -16`).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
fn above_pred(above: &EdgeBuf<EB_Z2>, rb: i32, sa: __m256i, c: usize) -> Option<__m256i> {
    let b = (OFF as i32 + rb + 16 * c as i32) as usize;
    let a0 = _mm256_loadu_si256(chunk::<u16, 16>(above, b)?);
    let a1 = _mm256_loadu_si256(chunk::<u16, 16>(above, b + 1)?);
    Some(interp(a0, a1, sa))
}

/// Left based prediction of the lanes with `iy = (i << 6) - (j + 1) * dy`
/// (`iy >= -64` for the lanes that use it; `corner` is spec index -1).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
fn left_pred<const H_REGS: usize>(l: &Left, iy: __m256i, corner: __m256i) -> __m256i {
    let by = _mm256_srai_epi16::<6>(iy);
    let s10 = _mm256_slli_epi16::<10>(_mm256_and_si256(
        _mm256_srai_epi16::<1>(iy),
        _mm256_set1_epi16(0x1f),
    ));
    let a0 = _mm256_mask_blend_epi16(
        _mm256_cmplt_epi16_mask(by, _mm256_setzero_si256()),
        l.get::<H_REGS>(by),
        corner,
    );
    let a1 = l.get::<H_REGS>(_mm256_add_epi16(by, _mm256_set1_epi16(1)));
    interp(a0, a1, s10)
}

/// z2 prediction of a `W x h` block (`W + h > 16`, `h <= 64`) from the
/// prepared above / left buffers.
#[allow(clippy::too_many_arguments)]
#[simd_entry]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
fn z2<T: Pixel, const W: usize>(
    dst: &mut [T],
    stride: usize,
    above: &EdgeBuf<EB_Z2>,
    left: &EdgeBuf<EB_Z2>,
    h: usize,
    dx: i32,
    dy: i32,
    _token: impl SimdToken,
) -> Option<()> {
    let rows = rows::<T, W>(dst, stride, h)?;
    let l = Left::new(left, h)?;
    let corner = _mm256_set1_epi16(*left.get(OFF - 1)? as i16);
    match h {
        ..=16 => z2_rows::<T, W, 1>(rows, &l, corner, above, h, dx, dy),
        ..=32 => z2_rows::<T, W, 2>(rows, &l, corner, above, h, dx, dy),
        _ => z2_rows::<T, W, 4>(rows, &l, corner, above, h, dx, dy),
    }
}

/// Row loop of [`z2`] specialized by `H_REGS` (`h.div_ceil(16)`).
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
fn z2_rows<T: Pixel, const W: usize, const H_REGS: usize>(
    mut rows: Rows<'_, T, W>,
    l: &Left,
    corner: __m256i,
    above: &EdgeBuf<EB_Z2>,
    h: usize,
    dx: i32,
    dy: i32,
) -> Option<()> {
    let lanes = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    // Left lanes have (j + 1) * dy <= (i << 6) + 64 <= 4096: clamping j + 1
    // to `cap` keeps the products in i16 without changing those lanes.
    let cap = (4096 / dy + 1) as i16;
    let dyv = _mm256_set1_epi16(dy as i16);
    if W >= 16 {
        let mut prod = [_mm256_setzero_si256(); 4];
        for (c, prod) in prod.iter_mut().enumerate().take(W / 16) {
            let j1 = _mm256_add_epi16(lanes, _mm256_set1_epi16(16 * c as i16 + 1));
            *prod = _mm256_mullo_epi16(_mm256_min_epi16(j1, _mm256_set1_epi16(cap)), dyv);
        }
        for (i, row) in rows.enumerate() {
            let rdx = (i as i32 + 1) * dx;
            // First lane of the row using the above edge.
            let j0 = if rdx <= 64 { 0 } else { (((rdx - 64 + 63) >> 6) as usize).min(W) };
            let rb = (-rdx) >> 6;
            let sa = _mm256_set1_epi16(((((-rdx) >> 1) & 0x1f) << 10) as i16);
            for c in 0..W / 16 {
                let v = if j0 <= 16 * c {
                    above_pred(above, rb, sa, c)?
                } else if j0 >= 16 * c + 16 {
                    let iy = _mm256_sub_epi16(_mm256_set1_epi16((i << 6) as i16), prod[c]);
                    left_pred::<H_REGS>(l, iy, corner)
                } else {
                    let pa = above_pred(above, rb, sa, c)?;
                    let iy = _mm256_sub_epi16(_mm256_set1_epi16((i << 6) as i16), prod[c]);
                    let pl = left_pred::<H_REGS>(l, iy, corner);
                    let use_a = _mm256_cmpgt_epi16_mask(
                        _mm256_add_epi16(lanes, _mm256_set1_epi16(16 * c as i16)),
                        _mm256_set1_epi16(j0 as i16 - 1),
                    );
                    _mm256_mask_blend_epi16(use_a, pl, pa)
                };
                store_col(row, c, v)?;
            }
        }
    } else {
        // W = 4 or 8 (h >= 16): the above edge (spec -1..W) fits one
        // register as well.
        let ta = _mm256_loadu_si256(chunk::<u16, 16>(above, OFF - 1)?);
        let (row, col) = if W == 4 {
            (
                _mm256_srli_epi16::<2>(lanes),
                _mm256_and_si256(lanes, _mm256_set1_epi16(3)),
            )
        } else {
            (
                _mm256_srli_epi16::<3>(lanes),
                _mm256_and_si256(lanes, _mm256_set1_epi16(7)),
            )
        };
        let one = _mm256_set1_epi16(1);
        let prod = _mm256_mullo_epi16(
            _mm256_min_epi16(_mm256_add_epi16(col, one), _mm256_set1_epi16(cap)),
            dyv,
        );
        let dxv = _mm256_set1_epi16(dx as i16);
        // Above lanes have (i + 1) * dx <= W * 64: clamping i + 1 to `cap_x`
        // keeps the product in i16 (<= 2558) for any h <= 64 without changing
        // those lanes.
        let cap_x = _mm256_set1_epi16(((W as i32 * 64) / dx + 2) as i16);
        let mut i = 0;
        while i < h {
            let ri = _mm256_add_epi16(row, _mm256_set1_epi16(i as i16));
            // ix = (j << 6) - (i + 1) * dx.
            let ix = _mm256_sub_epi16(
                _mm256_slli_epi16::<6>(col),
                _mm256_mullo_epi16(_mm256_min_epi16(_mm256_add_epi16(ri, one), cap_x), dxv),
            );
            let bx = _mm256_srai_epi16::<6>(ix);
            let sx = _mm256_slli_epi16::<10>(_mm256_and_si256(
                _mm256_srai_epi16::<1>(ix),
                _mm256_set1_epi16(0x1f),
            ));
            // Spec index b is entry b + 1 of `ta`.
            let pa = interp(
                _mm256_permutexvar_epi16(_mm256_add_epi16(bx, one), ta),
                _mm256_permutexvar_epi16(_mm256_add_epi16(bx, _mm256_set1_epi16(2)), ta),
                sx,
            );
            let iy = _mm256_sub_epi16(_mm256_slli_epi16::<6>(ri), prod);
            let pl = left_pred::<H_REGS>(l, iy, corner);
            let use_a = _mm256_cmpgt_epi16_mask(ix, _mm256_set1_epi16(-65));
            store_unit(&mut rows, _mm256_mask_blend_epi16(use_a, pl, pa))?;
            i += unit_rows(W);
        }
    }
    Some(())
}
