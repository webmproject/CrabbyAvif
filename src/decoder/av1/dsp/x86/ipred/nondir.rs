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

//! AVX2 smooth (spec 7.11.2.6) and paeth (7.11.2.2) intra predictors.
//!
//! For 8-bit samples the smooth blends `w * a + (256 - w) * b` are exact
//! in `u16` lanes with `pmaddubsw` on `(a, b)` byte pairs and
//! `(w - 128, 128 - w)` weight pairs; 10/12-bit samples use `pmaddwd`.

use std::arch::x86_64::*;

use super::common::*;
use crate::decoder::av1::dsp::ipred::{
    IntraEdges, IntraPredParams, MAX_EDGE, PAETH_PRED, SMOOTH_H_PRED, SMOOTH_PRED, SMOOTH_V_PRED,
    SM_WEIGHTS_TX_16X16, SM_WEIGHTS_TX_32X32, SM_WEIGHTS_TX_4X4, SM_WEIGHTS_TX_64X64,
    SM_WEIGHTS_TX_8X8,
};
use crate::decoder::av1::pixel::Pixel;

/// Calls `$f::<..., W>(args)` for the runtime block width `$w`.
macro_rules! by_w {
    ($w:expr, $f:ident::<$($t:tt),*>($($a:expr),* $(,)?)) => {
        match $w {
            4 => $f::<$($t,)* 4>($($a),*),
            8 => $f::<$($t,)* 8>($($a),*),
            16 => $f::<$($t,)* 16>($($a),*),
            32 => $f::<$($t,)* 32>($($a),*),
            64 => $f::<$($t,)* 64>($($a),*),
            _ => None,
        }
    };
}
pub(super) use by_w;

/// Predicts the smooth and paeth modes. Returns `false` for other modes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn predict<T: Pixel>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
) -> bool {
    let (w, h) = (p.w, p.h);
    let (a, l) = (&e.above, &e.left);
    match p.mode {
        SMOOTH_PRED => by_w!(w, smooth::<T, 0>(dst, stride, a, l, h)),
        SMOOTH_V_PRED => by_w!(w, smooth::<T, 1>(dst, stride, a, l, h)),
        SMOOTH_H_PRED => by_w!(w, smooth::<T, 2>(dst, stride, a, l, h)),
        PAETH_PRED => by_w!(w, paeth::<T>(dst, stride, e.top_left, a, l, h)),
        _ => None,
    }
    .is_some()
}

// ---------------------------------------------------------------------------
// Smooth and paeth.
// ---------------------------------------------------------------------------

/// Concatenated smooth weights: `Sm_Weights_Tx_NxN` at `SM_W[n..2 * n]`.
const SM_W_TABLE: [u8; MAX_EDGE] = {
    const fn put(mut t: [u8; MAX_EDGE], src: &[u8], at: usize) -> [u8; MAX_EDGE] {
        let mut i = 0;
        while i < src.len() {
            t[at + i] = src[i];
            i += 1;
        }
        t
    }
    let t = put([0; MAX_EDGE], &SM_WEIGHTS_TX_4X4, 4);
    let t = put(t, &SM_WEIGHTS_TX_8X8, 8);
    let t = put(t, &SM_WEIGHTS_TX_16X16, 16);
    let t = put(t, &SM_WEIGHTS_TX_32X32, 32);
    put(t, &SM_WEIGHTS_TX_64X64, 64)
};
static SM_W: [u8; MAX_EDGE] = SM_W_TABLE;

/// `pmaddubsw` weight pairs `(w - 128, 128 - w)` (as `i8`, low byte first)
/// of the weights `w` of [`SM_W`].
static SM_PAIRS: [u16; MAX_EDGE] = {
    let mut t = [0u16; MAX_EDGE];
    let mut k = 0;
    while k < MAX_EDGE {
        let w = SM_W_TABLE[k] as i32;
        t[k] = (((128 - w) as u8 as u16) << 8) | ((w - 128) as u8 as u16);
        k += 1;
    }
    t
};

/// `w * a + (256 - w) * b` (exact, at most `255 * 256`) of 8-bit samples:
/// `ab` holds `a | b << 8`, `wp` the weight pairs (see [`SM_PAIRS`]) and
/// `c` `128 * (a + b)` plus any rounding constant, computed as
/// `(w - 128) * a + (128 - w) * b + 128 * (a + b)`.
#[inline]
#[target_feature(enable = "avx2")]
fn blend8(ab: __m256i, wp: __m256i, c: __m256i) -> __m256i {
    _mm256_add_epi16(_mm256_maddubs_epi16(ab, wp), c)
}

/// `a | b << 8` and `128 * (a + b) + r` of 8-bit `u16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn pair8(a: __m256i, b: __m256i, r: i16) -> (__m256i, __m256i) {
    (
        _mm256_or_si256(a, _mm256_slli_epi16::<8>(b)),
        _mm256_add_epi16(
            _mm256_slli_epi16::<7>(_mm256_add_epi16(a, b)),
            _mm256_set1_epi16(r),
        ),
    )
}

/// `w * a + (256 - w) * b` of `u16` lanes `a`, `b`, `w` as two vectors of
/// `i32` lanes (low and high halves of each 128-bit lane, as
/// `unpacklo` / `unpackhi`).
#[inline]
#[target_feature(enable = "avx2")]
fn blend16(a: __m256i, b: __m256i, w: __m256i) -> (__m256i, __m256i) {
    let w2 = _mm256_sub_epi16(_mm256_set1_epi16(256), w);
    let lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(w, w2));
    let hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(w, w2));
    (lo, hi)
}

/// `(lo + r) >> s` and `(hi + r) >> s` packed back to `u16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn round_pack<const S: i32>(lo: __m256i, hi: __m256i, r: i32) -> __m256i {
    let r = _mm256_set1_epi32(r);
    let lo = _mm256_srai_epi32::<S>(_mm256_add_epi32(lo, r));
    let hi = _mm256_srai_epi32::<S>(_mm256_add_epi32(hi, r));
    _mm256_packus_epi32(lo, hi)
}

/// One unit of smooth (`MODE` 0), smooth vertical (1) or smooth
/// horizontal (2) prediction from the above / left samples `a` / `l`, the
/// bottom-left / top-right samples `b` / `r`, the weights `wx` / `wy` and
/// their `pmaddubsw` pairs `wxp` / `wyp`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn smooth_unit<T: Pixel, const MODE: u8>(
    a: __m256i,
    b: __m256i,
    l: __m256i,
    r: __m256i,
    wx: __m256i,
    wy: __m256i,
    wxp: __m256i,
    wyp: __m256i,
) -> __m256i {
    if is_u8::<T>() {
        // All terms are 8-bit: exact in `u16` lanes with `pmaddubsw`. For
        // SMOOTH_PRED, `(vert + horz + 256) >> 9` is
        // `pavgw(vert + 255, horz) >> 8` (no overflow, at most 65535).
        match MODE {
            0 => {
                let (ab, cab) = pair8(a, b, 255);
                let (lr, clr) = pair8(l, r, 0);
                let vert = blend8(ab, wyp, cab);
                let horz = blend8(lr, wxp, clr);
                _mm256_srli_epi16::<8>(_mm256_avg_epu16(vert, horz))
            }
            1 => {
                let (ab, cab) = pair8(a, b, 128);
                _mm256_srli_epi16::<8>(blend8(ab, wyp, cab))
            }
            _ => {
                let (lr, clr) = pair8(l, r, 128);
                _mm256_srli_epi16::<8>(blend8(lr, wxp, clr))
            }
        }
    } else {
        match MODE {
            0 => {
                let (vlo, vhi) = blend16(a, b, wy);
                let (hlo, hhi) = blend16(l, r, wx);
                round_pack::<9>(_mm256_add_epi32(vlo, hlo), _mm256_add_epi32(vhi, hhi), 256)
            }
            1 => {
                let (lo, hi) = blend16(a, b, wy);
                round_pack::<8>(lo, hi, 128)
            }
            _ => {
                let (lo, hi) = blend16(l, r, wx);
                round_pack::<8>(lo, hi, 128)
            }
        }
    }
}

/// Smooth (`MODE` 0), smooth vertical (1) and smooth horizontal (2)
/// prediction.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn smooth<T: Pixel, const MODE: u8, const W: usize>(
    dst: &mut [T],
    stride: usize,
    above: &[T; MAX_EDGE],
    left: &[T; MAX_EDGE],
    h: usize,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let b = _mm256_set1_epi16(left.get(h - 1)?.to_i32() as i16);
    let r = _mm256_set1_epi16(above.get(W - 1)?.to_i32() as i16);
    if W >= 16 {
        for (i, row) in rows.enumerate() {
            let l = row16::<T, W>(left, 0, i);
            let wy = row16::<u8, W>(&SM_W, h, i);
            let wyp = row16::<u16, W>(&SM_PAIRS, h, i);
            for c in 0..W / 16 {
                let a = col16::<T, W>(above, 0, c);
                let wx = col16::<u8, W>(&SM_W, W, c);
                let wxp = col16::<u16, W>(&SM_PAIRS, W, c);
                store_col(row, c, smooth_unit::<T, MODE>(a, b, l, r, wx, wy, wxp, wyp))?;
            }
        }
    } else {
        let a = col16::<T, W>(above, 0, 0);
        let wx = col16::<u8, W>(&SM_W, W, 0);
        let wxp = col16::<u16, W>(&SM_PAIRS, W, 0);
        let mut i = 0;
        while i < h {
            let l = row16::<T, W>(left, 0, i);
            let wy = row16::<u8, W>(&SM_W, h, i);
            let wyp = row16::<u16, W>(&SM_PAIRS, h, i);
            store_unit(
                &mut rows,
                smooth_unit::<T, MODE>(a, b, l, r, wx, wy, wxp, wyp),
            )?;
            i += unit_rows(W);
        }
    }
    Some(())
}

/// One unit of paeth prediction.
#[inline]
#[target_feature(enable = "avx2")]
fn paeth_unit(a: __m256i, l: __m256i, tl: __m256i) -> __m256i {
    // All values fit in i16 (12-bit samples).
    let p_left = _mm256_abs_epi16(_mm256_sub_epi16(a, tl));
    let p_top = _mm256_abs_epi16(_mm256_sub_epi16(l, tl));
    let p_tl = _mm256_abs_epi16(_mm256_sub_epi16(
        _mm256_add_epi16(a, l),
        _mm256_add_epi16(tl, tl),
    ));
    let not_left = _mm256_or_si256(
        _mm256_cmpgt_epi16(p_left, p_top),
        _mm256_cmpgt_epi16(p_left, p_tl),
    );
    let use_tl = _mm256_cmpgt_epi16(p_top, p_tl);
    _mm256_blendv_epi8(l, _mm256_blendv_epi8(a, tl, use_tl), not_left)
}

/// Paeth prediction.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn paeth<T: Pixel, const W: usize>(
    dst: &mut [T],
    stride: usize,
    top_left: T,
    above: &[T; MAX_EDGE],
    left: &[T; MAX_EDGE],
    h: usize,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let tl = _mm256_set1_epi16(top_left.to_i32() as i16);
    if W >= 16 {
        for (i, row) in rows.enumerate() {
            let l = row16::<T, W>(left, 0, i);
            for c in 0..W / 16 {
                store_col(row, c, paeth_unit(col16::<T, W>(above, 0, c), l, tl))?;
            }
        }
    } else {
        let a = col16::<T, W>(above, 0, 0);
        let mut i = 0;
        while i < h {
            store_unit(&mut rows, paeth_unit(a, row16::<T, W>(left, 0, i), tl))?;
            i += unit_rows(W);
        }
    }
    Some(())
}
