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

//! AVX2 high bit depth inverse transforms with 8 `i32` lanes (installed
//! for 12 bits only: the 10-bit `std::simd` kernels, with 16-bit lanes,
//! are as fast).
//!
//! Rows are transformed 8 at a time (one row per lane, 8x8 tiles of the
//! coefficients transposed on load), the outputs are rounded, clamped,
//! transposed back and kept in a block buffer, then the columns are
//! transformed 8 at a time and added to the frame.
//!
//! The `i32` arithmetic is exact when the inputs and the clamping range
//! have at most 18 bits (checked by the kernel generator). This holds for
//! every column pass and the 10-bit row passes. 12-bit row passes are
//! exact on rows whose absolute input sum is at most `I32_ROW_L1_MAX`
//! (the same bound as the `std::simd` kernels); for other blocks
//! [`transform`] returns `false` and the caller uses the `std::simd`
//! kernel.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128, _mm_storeu_si128,
};
use simd_tokens::{simd_entry, SimdToken};

use super::kernels::{itx_iadst16, itx_iadst8, itx_idct16, itx_idct32, itx_idct64, itx_idct8};
use super::{dc_only_value, BlockInfo};
use crate::decoder::av1::dsp::itx::Tx1d;

type V = __m256i;

/// Signed clamping range (`lo`, `hi` in every lane).
#[derive(Copy, Clone)]
struct Rc {
    lo: V,
    hi: V,
}

impl Rc {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn bits(r: u32) -> Self {
        Rc {
            lo: _mm256_set1_epi32(-(1 << (r - 1))),
            hi: _mm256_set1_epi32((1 << (r - 1)) - 1),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn zero() -> V {
    _mm256_setzero_si256()
}

/// `Round2(a * K, 12)`.
#[inline]
#[target_feature(enable = "avx2")]
fn m1<const K: i32>(a: V) -> V {
    let p = _mm256_mullo_epi32(a, _mm256_set1_epi32(K));
    _mm256_srai_epi32::<12>(_mm256_add_epi32(p, _mm256_set1_epi32(2048)))
}

/// `Round2(a * KA + b * KB, 12)`.
#[inline]
#[target_feature(enable = "avx2")]
fn m2<const KA: i32, const KB: i32>(a: V, b: V) -> V {
    let pa = _mm256_mullo_epi32(a, _mm256_set1_epi32(KA));
    let pb = _mm256_mullo_epi32(b, _mm256_set1_epi32(KB));
    let s = _mm256_add_epi32(_mm256_add_epi32(pa, pb), _mm256_set1_epi32(2048));
    _mm256_srai_epi32::<12>(s)
}

#[inline]
#[target_feature(enable = "avx2")]
fn clamp(r: Rc, a: V) -> V {
    _mm256_min_epi32(_mm256_max_epi32(a, r.lo), r.hi)
}

#[inline]
#[target_feature(enable = "avx2")]
fn nclamp(r: Rc, a: V) -> V {
    clamp(r, neg(a))
}

#[inline]
#[target_feature(enable = "avx2")]
fn add(r: Rc, a: V, b: V) -> V {
    clamp(r, _mm256_add_epi32(a, b))
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub(r: Rc, a: V, b: V) -> V {
    clamp(r, _mm256_sub_epi32(a, b))
}

#[inline]
#[target_feature(enable = "avx2")]
fn neg(a: V) -> V {
    _mm256_sub_epi32(_mm256_setzero_si256(), a)
}

itx_idct8!("avx2");
itx_idct16!("avx2");
itx_idct32!("avx2");
itx_idct64!("avx2");
itx_iadst8!("avx2");
itx_iadst16!("avx2");

/// Identity transform of length `N` (7.13.2.11 - 7.13.2.14), exact for
/// inputs of up to 20 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn identity<const N: usize>(v: V) -> V {
    const { assert!(N == 8 || N == 16 || N == 32 || N == 64) };
    match N {
        8 => _mm256_add_epi32(v, v),
        16 => _mm256_add_epi32(_mm256_add_epi32(v, v), m1::<3394>(v)),
        // N = 32 shifts by 2 (AV1 identity is only defined up to 32, so
        // N = 64 is unreachable and only permitted so `tx1d::<64>`
        // compiles).
        _ => _mm256_slli_epi32::<2>(v),
    }
}

/// `Round2(v, S)` (`S > 0`).
#[inline]
#[target_feature(enable = "avx2")]
fn rnd<const S: i32>(v: V) -> V {
    const { assert!(S > 0 && S < 32) };
    let b = _mm256_add_epi32(v, _mm256_set1_epi32(1 << (S - 1)));
    _mm256_srai_epi32::<S>(b)
}

/// `Round2(v, row_shift)` for a `W x H` (`W, H >= 8`) block.
#[inline]
#[target_feature(enable = "avx2")]
fn rnd_row<const W: usize, const H: usize>(v: V) -> V {
    if (W == 8 && H == 8) || W * 2 == H || H * 2 == W {
        rnd::<1>(v)
    } else {
        rnd::<2>(v)
    }
}

/// Index + 1 of the last non-zero `i32` lane in `v` (0 if all zero).
#[inline]
#[target_feature(enable = "avx2")]
fn nz_lanes(v: V) -> usize {
    let z = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero())));
    32 - (!z as u32 & 0xff).leading_zeros() as usize
}

/// Transposes an 8x8 matrix of `i32` (`m[i]` lane `j` -> `out[j]` lane
/// `i`).
#[inline]
#[target_feature(enable = "avx2")]
fn transpose8(m: [V; 8]) -> [V; 8] {
    let t0 = _mm256_unpacklo_epi32(m[0], m[1]);
    let t1 = _mm256_unpackhi_epi32(m[0], m[1]);
    let t2 = _mm256_unpacklo_epi32(m[2], m[3]);
    let t3 = _mm256_unpackhi_epi32(m[2], m[3]);
    let t4 = _mm256_unpacklo_epi32(m[4], m[5]);
    let t5 = _mm256_unpackhi_epi32(m[4], m[5]);
    let t6 = _mm256_unpacklo_epi32(m[6], m[7]);
    let t7 = _mm256_unpackhi_epi32(m[6], m[7]);
    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);
    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

/// Loads 8 coefficients `c[off..off + 8]` (zero if out of bounds, which
/// does not happen for valid offsets).
#[inline]
#[target_feature(enable = "avx2")]
fn load8(c: &[i32], off: usize) -> V {
    match c.get(off..).and_then(|s| s.first_chunk::<8>()) {
        Some(a) => _mm256_loadu_si256(a),
        None => zero(),
    }
}

/// See `simd::itx::I32_ROW_L1_MAX`.
pub(super) const I32_ROW_L1_MAX: i32 = (1 << 17) - 128;

/// Whether every lane (row) of `t` has an absolute sum of at most
/// [`I32_ROW_L1_MAX`] (each term capped at `2^20` first).
#[inline]
#[target_feature(enable = "avx2")]
fn rows_fit_i32(t: &[V]) -> bool {
    let cap = _mm256_set1_epi32(1 << 20);
    let mut l1 = zero();
    for &v in t {
        l1 = _mm256_add_epi32(l1, _mm256_min_epu32(_mm256_abs_epi32(v), cap));
    }
    let over = _mm256_cmpgt_epi32(l1, _mm256_set1_epi32(I32_ROW_L1_MAX));
    _mm256_movemask_epi8(over) == 0
}

/// 1D transform of kind `kind` and length `N` with only the first `nz`
/// inputs non-zero.
#[inline]
#[target_feature(enable = "avx2")]
fn tx1d<const N: usize>(kind: Tx1d, t: &mut [V; N], nz: usize, r: Rc) {
    let t = t.as_mut_slice();
    match (kind, N) {
        (Tx1d::Adst, 8) => {
            if let Some(t) = t.first_chunk_mut() {
                iadst8(t, nz, r);
            }
        }
        (Tx1d::Adst, 16) => {
            if let Some(t) = t.first_chunk_mut() {
                iadst16(t, nz, r);
            }
        }
        (Tx1d::Identity, _) => {
            for v in &mut t[..nz.min(N)] {
                *v = identity::<N>(*v);
            }
        }
        (_, 8) => {
            if let Some(t) = t.first_chunk_mut() {
                idct8(t, nz, r);
            }
        }
        (_, 16) => {
            if let Some(t) = t.first_chunk_mut() {
                idct16(t, nz, r);
            }
        }
        (_, 32) => {
            if let Some(t) = t.first_chunk_mut() {
                idct32(t, nz, r);
            }
        }
        _ => {
            if let Some(t) = t.first_chunk_mut() {
                idct64(t, nz, r);
            }
        }
    }
}

/// Adds the 8 residuals `v` (`i32`) to `d` with clipping to `[0, max]`.
#[inline]
#[target_feature(enable = "avx2")]
fn add_px(d: &mut [u16; 8], v: V, max: V) {
    let p = _mm256_cvtepu16_epi32(_mm_loadu_si128(d));
    let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(p, v), zero()), max);
    let o = _mm_packus_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    _mm_storeu_si128(d, o);
}

/// Inverse transform + add of a `W x H` block (`W, H >= 8`) for bit depth
/// `BD` (10 or 12), see [`BlockInfo`]. `NV >= W * min(H, 32) / 8`.
/// Returns `false` (with `dst` and `coeffs` unchanged) for the blocks
/// that must use the `std::simd` kernel.
#[simd_entry]
#[target_feature(enable = "avx2")]
pub(super) fn transform<const BD: u32, const W: usize, const H: usize, const NV: usize>(
    dst: &mut [u16],
    stride: usize,
    coeffs: &mut [i32; 1024],
    b: &BlockInfo,
    _token: impl SimdToken,
) -> bool {
    const { assert!(W >= 8 && H >= 8 && NV * 8 >= W * if H < 32 { H } else { 32 }) };
    if stride < W
        || (H - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(W))
            .is_none_or(|need| dst.len() < need)
    {
        return false;
    }
    let tw = W.min(32);
    let max = _mm256_set1_epi32((1 << BD) - 1);
    if let Some((w, h)) = b.dc {
        let dc = dc_only_value(coeffs[0], b, BD);
        coeffs[0] = 0;
        if dc == 0 {
            return true;
        }
        let v = _mm256_set1_epi32(dc);
        for y in 0..h {
            let Some(row) = dst.get_mut(y * stride..y * stride + W) else {
                break;
            };
            if w == 1 {
                if let Some(p) = row.first_mut() {
                    *p = ((*p as i32 + dc).clamp(0, (1 << BD) - 1)) as u16;
                }
                continue;
            }
            for d in row.as_chunks_mut::<8>().0 {
                add_px(d, v, max);
            }
        }
        return true;
    }
    let row_clamp = Rc::bits(BD + 8);
    let col_clamp = Rc::bits((BD + 6).max(16));
    let wv = W / 8;
    let mut buf = [zero(); NV];
    // `eob_bounds` never exceeds the coefficient block; the clamps make
    // the indexing below provably in bounds.
    let (eob_rows, eob_cols) = (b.eob_rows.min(H.min(32)), b.eob_cols.min(tw));
    let ncols = eob_cols.div_ceil(8);
    let mut nz_rows = 0;

    // Row pass into `buf` (row-major, `wv` vectors per row).
    let rect2 = W * 2 == H || H * 2 == W;
    debug_assert_eq!(b.rect2, rect2);
    debug_assert_eq!(b.row_shift, if (W == 8 && H == 8) || rect2 { 1 } else { 2 });
    if b.row_kind == Tx1d::Identity {
        for i in 0..eob_rows {
            for g in 0..ncols {
                let mut v = load8(coeffs, i * tw + 8 * g);
                if rect2 {
                    v = m1::<2896>(v);
                }
                v = identity::<W>(v);
                buf[i * wv + g] = clamp(col_clamp, rnd_row::<W, H>(v));
            }
        }
        nz_rows = eob_rows;
    } else {
        for g in 0..eob_rows.div_ceil(8) {
            let i0 = 8 * g;
            let mut t = [zero(); W];
            let mut nzc = 0;
            let mut any = zero();
            for ct in 0..ncols {
                let rows: [V; 8] = std::array::from_fn(|l| load8(coeffs, (i0 + l) * tw + 8 * ct));
                let tile = rows.iter().fold(zero(), |a, &v| _mm256_or_si256(a, v));
                if _mm256_testz_si256(tile, tile) != 0 {
                    continue;
                }
                let tr = transpose8(rows);
                let last = nz_lanes(tile);
                for &v in &tr[..last] {
                    any = _mm256_or_si256(any, v);
                }
                t[8 * ct..8 * ct + 8].copy_from_slice(&tr);
                nzc = 8 * ct + last;
            }
            if nzc == 0 {
                continue;
            }
            if BD > 10 && !rows_fit_i32(&t[..nzc]) {
                return false;
            }
            nz_rows = i0 + nz_lanes(any);
            if rect2 {
                for v in &mut t[..nzc] {
                    *v = m1::<2896>(*v);
                }
            }
            tx1d::<W>(b.row_kind, &mut t, nzc, row_clamp);
            for ct in 0..wv {
                let o: [V; 8] =
                    std::array::from_fn(|k| clamp(col_clamp, rnd_row::<W, H>(t[8 * ct + k])));
                for (l, v) in transpose8(o).into_iter().enumerate() {
                    buf[(i0 + l) * wv + ct] = v;
                }
            }
        }
    }
    // Zero `coeffs[..eob_rows * tw]` (`tw` is a multiple of 8) without
    // calling libc `memset` + `vzeroupper`.
    let n = eob_rows * tw;
    debug_assert!(n % 8 == 0 && n <= coeffs.len());
    if let Some(s) = coeffs.get_mut(..n) {
        let z = _mm256_set1_epi32(std::hint::black_box(0));
        for chunk in s.as_chunks_mut::<8>().0 {
            _mm256_storeu_si256(chunk, z);
        }
    }
    if nz_rows == 0 {
        return true;
    }

    // Column pass and add.
    let groups = if b.row_kind == Tx1d::Identity { ncols } else { wv };
    let nrows = if b.col_kind == Tx1d::Identity { nz_rows } else { H };
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for g in 0..groups {
        let mut c = [zero(); H];
        for (i, v) in c[..nz_rows].iter_mut().enumerate() {
            *v = buf[i * wv + g];
        }
        tx1d::<H>(b.col_kind, &mut c, nz_rows, col_clamp);
        if !b.flip_ud && !b.flip_lr {
            let mut off = 8 * g;
            for &v in &c[..nrows] {
                if let Some(d) = dst.get_mut(off..).and_then(|s| s.first_chunk_mut::<8>()) {
                    add_px(d, rnd::<4>(v), max);
                }
                off += stride;
            }
        } else {
            let gx = if b.flip_lr { wv - 1 - g } else { g };
            for (i, &v) in c[..nrows].iter().enumerate() {
                let y = if b.flip_ud { H - 1 - i } else { i };
                let mut v = rnd::<4>(v);
                if b.flip_lr {
                    v = _mm256_permutevar8x32_epi32(v, rev);
                }
                let off = y * stride + 8 * gx;
                if let Some(d) = dst.get_mut(off..).and_then(|s| s.first_chunk_mut::<8>()) {
                    add_px(d, v, max);
                }
            }
        }
    }
    true
}
