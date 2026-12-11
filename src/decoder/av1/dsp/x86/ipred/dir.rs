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

//! AVX2 directional intra prediction (spec 7.11.2.4) with the edge
//! filter (7.11.2.12) and upsampling (7.11.2.11).
//!
//! The prepared edges live in `u16` buffers ([`EdgeBuf`]) for both pixel
//! types: spec index `k` at `OFF + k`. The 2-tap interpolation
//! `Round2(a * (32 - s) + b * s, 5)` is computed as
//! `a + pmulhrsw(b - a, s << 10)`, which is exact for 8 to 12-bit samples.
//!
//! * z1 (pAngle < 90): per row, contiguous loads from the above buffer,
//!   which is replicated beyond `maxBaseX` so that no clamping is needed.
//! * z3 (pAngle > 180): column `j` reads `left[base_j + i]`; within 16
//!   columns `base_j - base_{j0}` is at most 11 (dy <= 40), so each row is
//!   a 16-entry `pshufb` table lookup in a window of the left buffer, with
//!   per-block constant indices.
//! * z2 (90 < pAngle < 180): small blocks (w, h <= 8) compute the above
//!   and left based predictions of every lane with 16-entry table lookups
//!   and blend them; larger blocks use the `std::simd` predictor.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128};

use super::common::*;
use super::nondir::by_w;
use crate::decoder::av1::dsp::ipred::{
    edge_filter_strength, use_upsample, IntraEdges, IntraPredParams, DR_INTRA_DERIVATIVE, MAX_EDGE,
};
use crate::decoder::av1::pixel::Pixel;

/// Offset of spec index 0 in an edge buffer.
const OFF: usize = 16;
/// Length of an edge buffer for any block: `OFF`, up to 128 edge samples,
/// and the replicated tail read by z1 / the window reads of z3.
const EB: usize = 256;
/// Length of an edge buffer for blocks with `w + h <= 16`.
const EB_SMALL: usize = 64;

/// Prepared directional edge (`u16` samples, spec index `k` at
/// `OFF + k`).
type EdgeBuf<const L: usize> = [u16; L];

/// Directional prediction (pAngle not 90 / 180). Returns `false` if the
/// block is not handled here.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn predict<T: Pixel, const BD: u32>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
    angle: i32,
) -> bool {
    let (w, h) = (p.w, p.h);
    let n = w + h;
    let filter = p.enable_intra_edge_filter;
    let ft = p.smooth_filter_type;
    if angle < 90 {
        let Some(&dx) = DR_INTRA_DERIVATIVE.get(angle as usize) else {
            return false;
        };
        let delta = angle - 90;
        let up = filter && use_upsample(w, h, ft, delta);
        let strength = if !up && filter && p.have_above {
            edge_filter_strength(w, h, ft, delta)
        } else {
            0
        };
        let num_px = (w as i32).min(p.max_x - p.x + 1) + h as i32 + 1;
        return if n <= 16 {
            let mut buf = [0u16; EB_SMALL];
            prepare::<T, EB_SMALL, 1, BD>(&mut buf, &e.above, e.top_left, n, num_px, strength, up)
                .and_then(|()| match w {
                    4 => z1::<T, EB_SMALL, 4>(dst, stride, &buf, h, dx, up),
                    8 => z1::<T, EB_SMALL, 8>(dst, stride, &buf, h, dx, up),
                    _ => None,
                })
        } else {
            let mut buf = [0u16; EB];
            prepare::<T, EB, 5, BD>(&mut buf, &e.above, e.top_left, n, num_px, strength, false)
                .and_then(|()| by_w!(w, z1::<T, EB>(dst, stride, &buf, h, dx, false)))
        }
        .is_some();
    }
    if angle > 180 {
        let Some(&dy) = DR_INTRA_DERIVATIVE.get((270 - angle) as usize) else {
            return false;
        };
        let delta = angle - 180;
        let up = filter && use_upsample(w, h, ft, delta);
        let strength = if !up && filter && p.have_left {
            edge_filter_strength(w, h, ft, delta)
        } else {
            0
        };
        let num_px = (h as i32).min(p.max_y - p.y + 1) + w as i32 + 1;
        return if n <= 16 {
            let mut buf = [0u16; EB_SMALL];
            prepare::<T, EB_SMALL, 0, BD>(&mut buf, &e.left, e.top_left, n, num_px, strength, up)
                .and_then(|()| match w {
                    4 => z3::<T, EB_SMALL, 4>(dst, stride, &buf, h, dy, up),
                    8 => z3::<T, EB_SMALL, 8>(dst, stride, &buf, h, dy, up),
                    _ => None,
                })
        } else {
            let mut buf = [0u16; EB];
            prepare::<T, EB, 0, BD>(&mut buf, &e.left, e.top_left, n, num_px, strength, false)
                .and_then(|()| by_w!(w, z3::<T, EB>(dst, stride, &buf, h, dy, false)))
        }
        .is_some();
    }
    // z2.
    if w > 8 || h > 8 {
        return false;
    }
    let (Some(&dx), Some(&dy)) = (
        DR_INTRA_DERIVATIVE.get((180 - angle) as usize),
        DR_INTRA_DERIVATIVE.get((angle - 90) as usize),
    ) else {
        return false;
    };
    let ua = filter && use_upsample(w, h, ft, angle - 90);
    let ul = filter && use_upsample(w, h, ft, angle - 180);
    // The `std::simd` predictor has a faster register kernel for these.
    if !is_u8::<T>() && BD <= 10 && !ua && !ul {
        return false;
    }
    // The 16-entry tables hold spec indices -2..=13.
    if (w == 8 && ua) || (h == 8 && ul) {
        return false;
    }
    // w + h <= 16 < 24: no corner filter.
    let mut above = [0u16; EB_SMALL];
    let mut left = [0u16; EB_SMALL];
    if load_edge::<T, EB_SMALL>(&mut above, &e.above, e.top_left, w).is_none()
        || load_edge::<T, EB_SMALL>(&mut left, &e.left, e.top_left, h).is_none()
    {
        return false;
    }
    if filter {
        if p.have_above {
            let strength = edge_filter_strength(w, h, ft, angle - 90);
            let num_px = (w as i32).min(p.max_x - p.x + 1) + 1;
            if filter_edge::<EB_SMALL>(&mut above, num_px, strength).is_none() {
                return false;
            }
        }
        if p.have_left {
            let strength = edge_filter_strength(w, h, ft, angle - 180);
            let num_px = (h as i32).min(p.max_y - p.y + 1) + 1;
            if filter_edge::<EB_SMALL>(&mut left, num_px, strength).is_none() {
                return false;
            }
        }
        if ua && upsample::<EB_SMALL, BD>(&mut above, w).is_none() {
            return false;
        }
        if ul && upsample::<EB_SMALL, BD>(&mut left, h).is_none() {
            return false;
        }
    }
    match w {
        4 => z2_small::<T, 4>(dst, stride, &above, &left, h, dx, dy, ua, ul),
        8 => z2_small::<T, 8>(dst, stride, &above, &left, h, dx, dy, ua, ul),
        _ => None,
    }
    .is_some()
}

// ---------------------------------------------------------------------------
// Edge preparation.
// ---------------------------------------------------------------------------

/// Loads 16 `u16` samples of `buf` at `off`.
#[inline]
#[target_feature(enable = "avx2")]
fn ld<const L: usize>(buf: &EdgeBuf<L>, off: usize) -> Option<__m256i> {
    Some(_mm256_loadu_si256(chunk::<u16, 16>(buf, off)?))
}

/// Stores 16 `u16` samples into `buf` at `off`.
#[inline]
#[target_feature(enable = "avx2")]
fn st<const L: usize>(buf: &mut EdgeBuf<L>, off: usize, v: __m256i) -> Option<()> {
    _mm256_storeu_si256(buf.get_mut(off..)?.first_chunk_mut::<16>()?, v);
    Some(())
}

/// Copies the corner (spec -1) and the edge samples `0..n` (rounded up to a
/// multiple of 16) into `buf`.
#[inline]
#[target_feature(enable = "avx2")]
fn load_edge<T: Pixel, const L: usize>(
    buf: &mut EdgeBuf<L>,
    src: &[T; MAX_EDGE],
    corner: T,
    n: usize,
) -> Option<()> {
    *buf.get_mut(OFF - 1)? = corner.to_u16();
    let mut k = 0;
    while k < n {
        st(buf, OFF + k, load16(chunk::<T, 16>(src, k)?))?;
        k += 16;
    }
    Some(())
}

/// Prepares the edge of z1 / z3: corner and samples `0..n`, edge filter of
/// `num_px` samples with `strength`, upsampling, and (for z1, `R > 0`)
/// replication of spec index `maxBase` over the next `16 * R` entries.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn prepare<T: Pixel, const L: usize, const R: usize, const BD: u32>(
    buf: &mut EdgeBuf<L>,
    src: &[T; MAX_EDGE],
    corner: T,
    n: usize,
    num_px: i32,
    strength: u32,
    up: bool,
) -> Option<()> {
    load_edge::<T, L>(buf, src, corner, n)?;
    if strength != 0 {
        filter_edge::<L>(buf, num_px, strength)?;
    }
    if up {
        upsample::<L, BD>(buf, n)?;
    }
    if R > 0 {
        let max_base = (n - 1) << up as usize;
        let v = _mm256_set1_epi16(*buf.get(OFF + max_base)? as i16);
        for k in 0..R {
            st(buf, OFF + max_base + 1 + 16 * k, v)?;
        }
    }
    Some(())
}

/// Intra edge filter (spec 7.11.2.12) of `edge[1..sz]`, `edge[i]` being
/// the spec index `i - 1` (`buf[OFF - 1 + i]`).
#[inline]
#[target_feature(enable = "avx2")]
fn filter_edge<const L: usize>(buf: &mut EdgeBuf<L>, sz: i32, strength: u32) -> Option<()> {
    if strength == 0 || sz <= 1 {
        return Some(());
    }
    let sz = sz as usize;
    let e0 = OFF - 1;
    // Input copy, padded by replicating edge[0] / edge[sz - 1] twice on
    // each side (the Clip3 of the spec).
    let mut tmp = *buf;
    let first = *tmp.get(e0)?;
    let last = *tmp.get(e0 + sz - 1)?;
    *tmp.get_mut(e0 - 2)? = first;
    *tmp.get_mut(e0 - 1)? = first;
    *tmp.get_mut(e0 + sz)? = last;
    *tmp.get_mut(e0 + sz + 1)? = last;
    let lanes = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let c8 = _mm256_set1_epi16(8);
    let mut i = 1;
    while i < sz {
        let m2 = ld(&tmp, e0 + i - 2)?;
        let m1 = ld(&tmp, e0 + i - 1)?;
        let x0 = ld(&tmp, e0 + i)?;
        let p1 = ld(&tmp, e0 + i + 1)?;
        let p2 = ld(&tmp, e0 + i + 2)?;
        let s = _mm256_add_epi16(m1, p1);
        let f = match strength {
            1 => _mm256_add_epi16(_mm256_slli_epi16::<2>(s), _mm256_slli_epi16::<3>(x0)),
            2 => {
                let s5 = _mm256_add_epi16(_mm256_slli_epi16::<2>(s), s);
                let x6 = _mm256_slli_epi16::<1>(_mm256_add_epi16(_mm256_slli_epi16::<1>(x0), x0));
                _mm256_add_epi16(s5, x6)
            }
            _ => _mm256_add_epi16(
                _mm256_slli_epi16::<1>(_mm256_add_epi16(m2, p2)),
                _mm256_slli_epi16::<2>(_mm256_add_epi16(s, x0)),
            ),
        };
        let f = _mm256_srli_epi16::<4>(_mm256_add_epi16(f, c8));
        // Only edge[i..sz] is filtered (tmp holds the replicated samples
        // beyond it).
        let keep = _mm256_cmpgt_epi16(_mm256_set1_epi16((sz - i) as i16), lanes);
        let orig = ld(buf, e0 + i)?;
        st(buf, e0 + i, _mm256_blendv_epi8(orig, f, keep))?;
        i += 16;
    }
    Some(())
}

/// Intra edge upsample (spec 7.11.2.11) of `num_px <= 16` samples: on exit
/// spec indices `-2..=2 * num_px - 2` hold the upsampled edge.
#[inline]
#[target_feature(enable = "avx2")]
fn upsample<const L: usize, const BD: u32>(buf: &mut EdgeBuf<L>, num_px: usize) -> Option<()> {
    if !(1..=16).contains(&num_px) {
        return None;
    }
    let mut tmp = *buf;
    let corner = *tmp.get(OFF - 1)?;
    let last = *tmp.get(OFF + num_px - 1)?;
    *tmp.get_mut(OFF - 2)? = corner;
    *tmp.get_mut(OFF + num_px)? = last;
    // Lane i: d0..d3 = spec i - 2 ..= i + 1.
    let d0 = ld(&tmp, OFF - 2)?;
    let d1 = ld(&tmp, OFF - 1)?;
    let d2 = ld(&tmp, OFF)?;
    let d3 = ld(&tmp, OFF + 1)?;
    // Round2(9 * a - b, 4) with a = d1 + d2, b = d0 + d3 (up to 73710 for
    // 12-bit) as (a >> 1) + ((8 * (a & 1) + a - b + 8) >> 4), in i16.
    let a = _mm256_add_epi16(d1, d2);
    let b = _mm256_add_epi16(d0, d3);
    let odd8 = _mm256_slli_epi16::<3>(_mm256_and_si256(a, _mm256_set1_epi16(1)));
    let r = _mm256_add_epi16(
        _mm256_srli_epi16::<1>(a),
        _mm256_srai_epi16::<4>(_mm256_add_epi16(
            _mm256_add_epi16(odd8, _mm256_sub_epi16(a, b)),
            _mm256_set1_epi16(8),
        )),
    );
    let r = _mm256_min_epi16(
        _mm256_max_epi16(r, _mm256_setzero_si256()),
        _mm256_set1_epi16(((1 << BD) - 1) as i16),
    );
    // Spec 2i - 1 = r[i], 2i = d2[i], from spec -1.
    let lo = _mm256_unpacklo_epi16(r, d2);
    let hi = _mm256_unpackhi_epi16(r, d2);
    st(buf, OFF - 1, _mm256_permute2x128_si256::<0x20>(lo, hi))?;
    st(buf, OFF + 15, _mm256_permute2x128_si256::<0x31>(lo, hi))?;
    *buf.get_mut(OFF - 2)? = corner;
    Some(())
}

// ---------------------------------------------------------------------------
// Interpolation helpers.
// ---------------------------------------------------------------------------

/// `Round2(a * (32 - s) + b * s, 5)` with `s10 = s << 10`.
#[inline]
#[target_feature(enable = "avx2")]
fn interp(a: __m256i, b: __m256i, s10: __m256i) -> __m256i {
    _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), s10))
}

/// 16-entry `u16` table lookup: `lo` / `hi` hold entries 0..8 / 8..16 in
/// both 128-bit lanes.
#[derive(Clone, Copy)]
struct Table {
    lo: __m256i,
    hi: __m256i,
}

/// Lookup indices (0..16 per `u16` lane) prepared for [`Table`]s.
#[derive(Clone, Copy)]
struct Index {
    ctrl: __m256i,
    hi: __m256i,
}

#[inline]
#[target_feature(enable = "avx2")]
fn table<const L: usize>(buf: &EdgeBuf<L>, off: usize) -> Option<Table> {
    let lo = _mm_loadu_si128(chunk::<u16, 8>(buf, off)?);
    let hi = _mm_loadu_si128(chunk::<u16, 8>(buf, off + 8)?);
    Some(Table {
        lo: _mm256_broadcastsi128_si256(lo),
        hi: _mm256_broadcastsi128_si256(hi),
    })
}

#[inline]
#[target_feature(enable = "avx2")]
fn index(k: __m256i) -> Index {
    let k7 = _mm256_and_si256(k, _mm256_set1_epi16(7));
    let ctrl = _mm256_add_epi16(
        _mm256_mullo_epi16(k7, _mm256_set1_epi16(0x0202)),
        _mm256_set1_epi16(0x0100),
    );
    Index {
        ctrl,
        hi: _mm256_cmpgt_epi16(k, _mm256_set1_epi16(7)),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn lookup(t: Table, k: Index) -> __m256i {
    _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t.lo, k.ctrl),
        _mm256_shuffle_epi8(t.hi, k.ctrl),
        k.hi,
    )
}

/// Row (within the unit) and column of each lane of a unit of a
/// `W`-sample wide block (see `common`), as `i16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn lane_pos<const W: usize>() -> (__m256i, __m256i) {
    let lanes = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    match W {
        4 => (
            _mm256_srli_epi16::<2>(lanes),
            _mm256_and_si256(lanes, _mm256_set1_epi16(3)),
        ),
        8 => (
            _mm256_srli_epi16::<3>(lanes),
            _mm256_and_si256(lanes, _mm256_set1_epi16(7)),
        ),
        _ => (_mm256_setzero_si256(), lanes),
    }
}

// ---------------------------------------------------------------------------
// z1.
// ---------------------------------------------------------------------------

/// Interpolated `W <= 8` samples of one z1 row from `buf` at spec index
/// `base`, as `u16` lanes of an `__m128i`.
#[inline]
#[target_feature(enable = "avx2")]
fn z1_row8<const L: usize>(buf: &EdgeBuf<L>, base: usize, s: i32, up: bool) -> Option<__m128i> {
    let s10 = _mm_set1_epi16((s << 10) as i16);
    let (a, b) = if up {
        // Even / odd samples of 16 entries.
        let x0 = _mm_loadu_si128(chunk::<u16, 8>(buf, OFF + base)?);
        let x1 = _mm_loadu_si128(chunk::<u16, 8>(buf, OFF + base + 8)?);
        let eo = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        let x0 = _mm_shuffle_epi8(x0, eo);
        let x1 = _mm_shuffle_epi8(x1, eo);
        (_mm_unpacklo_epi64(x0, x1), _mm_unpackhi_epi64(x0, x1))
    } else {
        (
            _mm_loadu_si128(chunk::<u16, 8>(buf, OFF + base)?),
            _mm_loadu_si128(chunk::<u16, 8>(buf, OFF + base + 1)?),
        )
    };
    Some(_mm_add_epi16(a, _mm_mulhrs_epi16(_mm_sub_epi16(b, a), s10)))
}

/// z1 prediction from the prepared above buffer (replicated beyond
/// `maxBaseX`).
#[inline(never)]
#[target_feature(enable = "avx2")]
fn z1<T: Pixel, const L: usize, const W: usize>(
    dst: &mut [T],
    stride: usize,
    buf: &EdgeBuf<L>,
    h: usize,
    dx: i32,
    up: bool,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let u = up as i32;
    let max_base = (W + h - 1) << u;
    // Base (clamped to max_base, beyond which all samples are equal) and
    // shift of row i.
    let pos = |i: usize| {
        let idx = (i as i32 + 1) * dx;
        (
            ((idx >> (6 - u)) as usize).min(max_base),
            ((idx << u) >> 1) & 0x1f,
        )
    };
    let mut i = 0;
    while i < h {
        match W {
            4 => {
                let mut r = [_mm_setzero_si128(); 4];
                for (k, r) in r.iter_mut().enumerate() {
                    let (b, s) = pos(i + k);
                    *r = z1_row8(buf, b, s, up)?;
                }
                let v = _mm256_set_m128i(
                    _mm_unpacklo_epi64(r[2], r[3]),
                    _mm_unpacklo_epi64(r[0], r[1]),
                );
                store_unit(&mut rows, v)?;
            }
            8 => {
                let (b0, s0) = pos(i);
                let (b1, s1) = pos(i + 1);
                let v = _mm256_set_m128i(z1_row8(buf, b1, s1, up)?, z1_row8(buf, b0, s0, up)?);
                store_unit(&mut rows, v)?;
            }
            _ => {
                // Upsampling is only used for w + h <= 16.
                let (b, s) = pos(i);
                let s10 = _mm256_set1_epi16((s << 10) as i16);
                let row = rows.next()?;
                for c in 0..W / 16 {
                    let a = ld(buf, OFF + b + 16 * c)?;
                    let bb = ld(buf, OFF + b + 16 * c + 1)?;
                    store_col(row, c, interp(a, bb, s10))?;
                }
            }
        }
        i += unit_rows(W);
    }
    Some(())
}

// ---------------------------------------------------------------------------
// z3.
// ---------------------------------------------------------------------------

/// Lookup indices, interpolation shift and window start for unit column `c` of `z3`.
#[inline]
#[target_feature(enable = "avx2")]
fn z3_chunk(
    row: __m256i,
    col: __m256i,
    dy: i32,
    up: bool,
    c: usize,
) -> (Index, Index, __m256i, usize) {
    let u = up as i32;
    // Lane column j = 16c + col; idx = (j + 1) * dy.
    let j1 = _mm256_add_epi16(col, _mm256_set1_epi16(16 * c as i16 + 1));
    let idx = _mm256_mullo_epi16(j1, _mm256_set1_epi16(dy as i16));
    let base = if up { _mm256_srai_epi16::<5>(idx) } else { _mm256_srai_epi16::<6>(idx) };
    let s = if up { idx } else { _mm256_srli_epi16::<1>(idx) };
    let s10 = _mm256_slli_epi16::<10>(_mm256_and_si256(s, _mm256_set1_epi16(0x1f)));
    let b0 = (((16 * c as i32 + 1) * dy) >> (6 - u)) as usize;
    // Index of lane (r, j) in the window of the unit at row i:
    // (r << u) + base_j - b0.
    let k = _mm256_add_epi16(
        if up { _mm256_slli_epi16::<1>(row) } else { row },
        _mm256_sub_epi16(base, _mm256_set1_epi16(b0 as i16)),
    );
    (
        index(k),
        index(_mm256_add_epi16(k, _mm256_set1_epi16(1))),
        s10,
        b0,
    )
}

/// z3 prediction from the prepared left buffer.
#[inline(never)]
#[target_feature(enable = "avx2")]
fn z3<T: Pixel, const L: usize, const W: usize>(
    dst: &mut [T],
    stride: usize,
    buf: &EdgeBuf<L>,
    h: usize,
    dy: i32,
    up: bool,
) -> Option<()> {
    // dy <= 40 for pAngle > 180, so base_j - base_{j0} <= 10 within 16
    // columns (and within W <= 8 columns when upsampled).
    if dy > 40 {
        return None;
    }
    let (row, col) = lane_pos::<W>();
    if W >= 16 {
        for c in 0..W / 16 {
            let (k0, k1, s10, b0) = z3_chunk(row, col, dy, up, c);
            for (i, r) in rows::<T, W>(dst, stride, h)?.enumerate() {
                let t = table(buf, OFF + b0 + i)?;
                store_col(r, c, interp(lookup(t, k0), lookup(t, k1), s10))?;
            }
        }
    } else {
        let mut rows = rows::<T, W>(dst, stride, h)?;
        let u = up as usize;
        let (k0, k1, s10, b0) = z3_chunk(row, col, dy, up, 0);
        let mut i = 0;
        while i < h {
            let t = table(buf, OFF + b0 + (i << u))?;
            store_unit(&mut rows, interp(lookup(t, k0), lookup(t, k1), s10))?;
            i += unit_rows(W);
        }
    }
    Some(())
}

// ---------------------------------------------------------------------------
// z2 (small blocks).
// ---------------------------------------------------------------------------

/// z2 prediction of a `W x h` block with `W, h <= 8` from the prepared
/// edges (spec indices -2..=13 in 16-entry tables).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn z2_small<T: Pixel, const W: usize>(
    dst: &mut [T],
    stride: usize,
    above: &EdgeBuf<EB_SMALL>,
    left: &EdgeBuf<EB_SMALL>,
    h: usize,
    dx: i32,
    dy: i32,
    ua: bool,
    ul: bool,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let ta = table(above, OFF - 2)?;
    let tl = table(left, OFF - 2)?;
    let (row, col) = lane_pos::<W>();
    let mask31 = _mm256_set1_epi16(0x1f);
    let c2 = _mm256_set1_epi16(2);
    let c1 = _mm256_set1_epi16(1);
    let c14 = _mm256_set1_epi16(14);
    let zero = _mm256_setzero_si256();
    // Left side: iy = (i << 6) - (j + 1) * dy.
    let jdy = _mm256_mullo_epi16(_mm256_add_epi16(col, c1), _mm256_set1_epi16(dy as i16));
    let mut i = 0;
    while i < h {
        let ri = _mm256_add_epi16(row, _mm256_set1_epi16(i as i16));
        // Above side: ix = (j << 6) - (i + 1) * dx.
        let ix = _mm256_sub_epi16(
            _mm256_slli_epi16::<6>(col),
            _mm256_mullo_epi16(_mm256_add_epi16(ri, c1), _mm256_set1_epi16(dx as i16)),
        );
        let iy = _mm256_sub_epi16(_mm256_slli_epi16::<6>(ri), jdy);
        let (bx, sx) = if ua {
            (_mm256_srai_epi16::<5>(ix), ix)
        } else {
            (_mm256_srai_epi16::<6>(ix), _mm256_srai_epi16::<1>(ix))
        };
        let (by, sy) = if ul {
            (_mm256_srai_epi16::<5>(iy), iy)
        } else {
            (_mm256_srai_epi16::<6>(iy), _mm256_srai_epi16::<1>(iy))
        };
        let sx = _mm256_slli_epi16::<10>(_mm256_and_si256(sx, mask31));
        let sy = _mm256_slli_epi16::<10>(_mm256_and_si256(sy, mask31));
        // Table index of spec index b is b + 2 (clamped for the lanes that
        // do not use this side).
        let kx = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(bx, c2), zero), c14);
        let ky = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(by, c2), zero), c14);
        let pa = interp(
            lookup(ta, index(kx)),
            lookup(ta, index(_mm256_add_epi16(kx, c1))),
            sx,
        );
        let pl = interp(
            lookup(tl, index(ky)),
            lookup(tl, index(_mm256_add_epi16(ky, c1))),
            sy,
        );
        // The above edge is used where ix >= -64.
        let use_a = _mm256_cmpgt_epi16(ix, _mm256_set1_epi16(-65));
        store_unit(&mut rows, _mm256_blendv_epi8(pl, pa, use_a))?;
        i += unit_rows(W);
    }
    Some(())
}
