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

//! AVX2 directional prediction of small blocks (`w + h <= 16`, i.e. 4x4,
//! 4x8, 8x4 and 8x8) entirely in registers.
//!
//! Such a block reads at most 16 samples of each edge, which fit in one
//! register of `u16` lanes (32 samples once upsampled). The edge filter
//! and the upsampling use lane shifts instead of memory round trips
//! (which would stall on store forwarding), and every predicted sample is
//! a pair of table lookups (`pshufb`) in these registers followed by the
//! 2-tap interpolation.

use std::arch::x86_64::*;

use super::common::*;
use crate::decoder::av1::dsp::ipred::MAX_EDGE;
use crate::decoder::av1::pixel::Pixel;

/// `[0, 1, ..., 15]` as `i16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn lanes() -> __m256i {
    _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
}

/// Lane `k` of the result is lane `k - N` of `x` (`fill` for `k < N`),
/// `N` in 1..=2.
#[inline]
#[target_feature(enable = "avx2")]
fn up<const N: i32>(x: __m256i, fill: __m256i) -> __m256i {
    // t = [fill.lo, x.lo]; per 128-bit lane (x : t) >> (16 - 2N) bytes.
    let t = _mm256_permute2x128_si256::<0x02>(x, fill);
    match N {
        1 => _mm256_alignr_epi8::<14>(x, t),
        _ => _mm256_alignr_epi8::<12>(x, t),
    }
}

/// Lane `k` of the result is lane `k + N` of `x` (`fill` beyond lane 15),
/// `N` in 1..=2.
#[inline]
#[target_feature(enable = "avx2")]
fn down<const N: i32>(x: __m256i, fill: __m256i) -> __m256i {
    // t = [x.hi, fill.lo]; per 128-bit lane (t : x) >> 2N bytes.
    let t = _mm256_permute2x128_si256::<0x21>(x, fill);
    match N {
        1 => _mm256_alignr_epi8::<2>(t, x),
        _ => _mm256_alignr_epi8::<4>(t, x),
    }
}

/// Edge samples `0..16` of `src` as `u16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn edge16<T: Pixel>(src: &[T; MAX_EDGE]) -> __m256i {
    match src.first_chunk::<16>() {
        Some(s) => load16(s),
        None => _mm256_setzero_si256(),
    }
}

/// Intra edge filter (spec 7.11.2.12) in registers: `e` holds spec indices
/// 0..16 (`edge[i + 1]`), `c` the corner (`edge[0]`, splat) and `last`
/// the unfiltered `edge[sz - 1]` (splat). Filters `edge[1..sz]`
/// (`sz <= 17`, `strength` 1 or 2).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn filter16(e: __m256i, c: __m256i, last: __m256i, sz: i32, strength: u32) -> __m256i {
    if strength == 0 || sz <= 1 {
        return e;
    }
    let lanes = lanes();
    // Lane k is spec k = edge[k + 1]; edge indices are clamped to
    // 0..sz, i.e. spec indices to -1..=sz - 2.
    let lim = _mm256_set1_epi16((sz - 2) as i16);
    let m1 = up::<1>(e, c);
    let p1 = _mm256_blendv_epi8(
        down::<1>(e, last),
        last,
        _mm256_cmpgt_epi16(_mm256_add_epi16(lanes, _mm256_set1_epi16(1)), lim),
    );
    let s = _mm256_add_epi16(m1, p1);
    let f = if strength == 1 {
        _mm256_add_epi16(_mm256_slli_epi16::<2>(s), _mm256_slli_epi16::<3>(e))
    } else {
        let s5 = _mm256_add_epi16(_mm256_slli_epi16::<2>(s), s);
        let x6 = _mm256_slli_epi16::<1>(_mm256_add_epi16(_mm256_slli_epi16::<1>(e), e));
        _mm256_add_epi16(s5, x6)
    };
    let f = _mm256_srli_epi16::<4>(_mm256_add_epi16(f, _mm256_set1_epi16(8)));
    // Only spec 0..=sz - 2 is filtered.
    _mm256_blendv_epi8(
        e,
        f,
        _mm256_cmpgt_epi16(_mm256_add_epi16(lim, _mm256_set1_epi16(1)), lanes),
    )
}

/// Intra edge upsample (spec 7.11.2.11) in registers of `n <= 16` samples:
/// `e` holds spec indices 0..16, `c` the corner and `last` spec index
/// `n - 1` (splats). Returns the upsampled values for lanes `i` = spec
/// `2i - 1`; the even spec indices `2i` are the inputs `e`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn upsample16<const BD: u32>(
    e: __m256i,
    c: __m256i,
    last: __m256i,
    n: usize,
) -> __m256i {
    let lanes = lanes();
    // Lane i: d0..d3 = spec i - 2 ..= i + 1, clamped to -1..=n - 1.
    let d0 = up::<2>(e, c);
    let d1 = up::<1>(e, c);
    let d3 = _mm256_blendv_epi8(
        down::<1>(e, last),
        last,
        _mm256_cmpgt_epi16(lanes, _mm256_set1_epi16(n as i16 - 2)),
    );
    // Round2(9 * a - b, 4) with a = d1 + d2, b = d0 + d3 (up to 73710 for
    // 12-bit) as (a >> 1) + ((8 * (a & 1) + a - b + 8) >> 4), in i16.
    let a = _mm256_add_epi16(d1, e);
    let b = _mm256_add_epi16(d0, d3);
    let odd8 = _mm256_slli_epi16::<3>(_mm256_and_si256(a, _mm256_set1_epi16(1)));
    let r = _mm256_add_epi16(
        _mm256_srli_epi16::<1>(a),
        _mm256_srai_epi16::<4>(_mm256_add_epi16(
            _mm256_add_epi16(odd8, _mm256_sub_epi16(a, b)),
            _mm256_set1_epi16(8),
        )),
    );
    _mm256_min_epi16(
        _mm256_max_epi16(r, _mm256_setzero_si256()),
        _mm256_set1_epi16(((1 << BD) - 1) as i16),
    )
}

/// Spec indices `0..32` of an upsampled edge (`e` the inputs, `r` from
/// [`upsample16`]) in two registers.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn interleave_up(e: __m256i, r: __m256i) -> (__m256i, __m256i) {
    // Spec 2i = e[i], 2i + 1 = r[i + 1].
    let rs = down::<1>(r, r);
    let lo = _mm256_unpacklo_epi16(e, rs);
    let hi = _mm256_unpackhi_epi16(e, rs);
    (
        _mm256_permute2x128_si256::<0x20>(lo, hi),
        _mm256_permute2x128_si256::<0x31>(lo, hi),
    )
}

/// Spec indices `-2..14` of an upsampled edge (`c` the corner).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn interleave_up_m2(e: __m256i, r: __m256i, c: __m256i) -> __m256i {
    // Spec 2i - 1 = r[i], 2i = e[i]: lanes from spec -1, then prepend c.
    let lo = _mm256_unpacklo_epi16(r, e);
    let hi = _mm256_unpackhi_epi16(r, e);
    up::<1>(_mm256_permute2x128_si256::<0x20>(lo, hi), c)
}

/// A 16-entry `u16` lookup table held in registers.
#[derive(Clone, Copy)]
pub(super) struct Tab16 {
    lo: __m256i,
    hi: __m256i,
}

impl Tab16 {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn new(t: __m256i) -> Self {
        Self {
            lo: _mm256_permute2x128_si256::<0x00>(t, t),
            hi: _mm256_permute2x128_si256::<0x11>(t, t),
        }
    }
}

/// `pshufb` controls and blend masks for the `u16` lane indices `k`
/// (0..32).
#[derive(Clone, Copy)]
pub(super) struct Idx {
    ctrl: __m256i,
    m8: __m256i,
    m16: __m256i,
}

impl Idx {
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn new(k: __m256i) -> Self {
        // Bytes 2 * (k & 7) and 2 * (k & 7) + 1 of a 16-byte table half;
        // bits 3 and 4 of k select the half / the table.
        let k7 = _mm256_and_si256(k, _mm256_set1_epi16(7));
        let ctrl = _mm256_add_epi16(
            _mm256_mullo_epi16(k7, _mm256_set1_epi16(0x0202)),
            _mm256_set1_epi16(0x0100),
        );
        let m8 = _mm256_srai_epi16::<15>(_mm256_slli_epi16::<12>(k));
        let m16 = _mm256_srai_epi16::<15>(_mm256_slli_epi16::<11>(k));
        Self { ctrl, m8, m16 }
    }
}

/// Entry `k` (0..16) of `t`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn look16(t: Tab16, k: Idx) -> __m256i {
    _mm256_blendv_epi8(
        _mm256_shuffle_epi8(t.lo, k.ctrl),
        _mm256_shuffle_epi8(t.hi, k.ctrl),
        k.m8,
    )
}

/// Entry `k` (0..32) of the 32-entry table `t0`, `t1`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn look32(t0: Tab16, t1: Tab16, k: Idx) -> __m256i {
    _mm256_blendv_epi8(look16(t0, k), look16(t1, k), k.m16)
}

/// Spec indices `-2..14` of a non-upsampled edge (`e` from spec 0, `c`
/// the corner): lanes `[c, c, e[0], ..., e[13]]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn from_m2(e: __m256i, c: __m256i) -> __m256i {
    up::<2>(e, c)
}

/// `Round2(a * (32 - s) + b * s, 5)` with `s10 = s << 10`.
#[inline]
#[target_feature(enable = "avx2")]
fn interp(a: __m256i, b: __m256i, s10: __m256i) -> __m256i {
    _mm256_add_epi16(a, _mm256_mulhrs_epi16(_mm256_sub_epi16(b, a), s10))
}

/// Row (within the unit) and column of each lane of a unit of a
/// `W`-sample wide block (`W` 4 or 8), as `i16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn lane_pos<const W: usize>() -> (__m256i, __m256i) {
    let l = lanes();
    if W == 4 {
        (
            _mm256_srli_epi16::<2>(l),
            _mm256_and_si256(l, _mm256_set1_epi16(3)),
        )
    } else {
        (
            _mm256_srli_epi16::<3>(l),
            _mm256_and_si256(l, _mm256_set1_epi16(7)),
        )
    }
}

/// Splat of the `u16` sample `v`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn splat<T: Pixel>(v: T) -> __m256i {
    _mm256_set1_epi16(v.to_i32() as i16)
}

/// z1 prediction of a `W x h` block (`W + h <= 16`): `t0` (and `t1` if
/// `UP`) hold the prepared above edge from spec index 0.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn z1<T: Pixel, const W: usize, const UP: bool>(
    dst: &mut [T],
    stride: usize,
    t0: __m256i,
    t1: __m256i,
    h: usize,
    dx: i32,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let t0 = Tab16::new(t0);
    let t1 = if UP { Tab16::new(t1) } else { t0 };
    let (row, col) = lane_pos::<W>();
    let max_base = _mm256_set1_epi16((((W + h - 1) << UP as usize) as i16).min(31));
    let dxv = _mm256_set1_epi16(dx as i16);
    let one = _mm256_set1_epi16(1);
    let mut i = 0;
    while i < h {
        // idx = (i + 1) * dx (at most 8 * 90).
        let idx = _mm256_mullo_epi16(_mm256_add_epi16(row, _mm256_set1_epi16(i as i16 + 1)), dxv);
        let (p, s) = if UP {
            (
                _mm256_add_epi16(_mm256_srai_epi16::<5>(idx), _mm256_slli_epi16::<1>(col)),
                idx,
            )
        } else {
            (
                _mm256_add_epi16(_mm256_srai_epi16::<6>(idx), col),
                _mm256_srli_epi16::<1>(idx),
            )
        };
        let s10 = _mm256_slli_epi16::<10>(_mm256_and_si256(s, _mm256_set1_epi16(0x1f)));
        // Positions at or beyond maxBaseX read the sample at maxBaseX.
        let k0 = Idx::new(_mm256_min_epi16(p, max_base));
        let k1 = Idx::new(_mm256_min_epi16(_mm256_add_epi16(p, one), max_base));
        let v = if UP {
            interp(look32(t0, t1, k0), look32(t0, t1, k1), s10)
        } else {
            interp(look16(t0, k0), look16(t0, k1), s10)
        };
        store_unit(&mut rows, v)?;
        i += unit_rows(W);
    }
    Some(())
}

/// z3 prediction of a `W x h` block (`W + h <= 16`): `t0` (and `t1` if
/// `UP`) hold the prepared left edge from spec index 0.
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn z3<T: Pixel, const W: usize, const UP: bool>(
    dst: &mut [T],
    stride: usize,
    t0: __m256i,
    t1: __m256i,
    h: usize,
    dy: i32,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let t0 = Tab16::new(t0);
    let t1 = if UP { Tab16::new(t1) } else { t0 };
    let (row, col) = lane_pos::<W>();
    // Column j: idx = (j + 1) * dy (dy <= 40), base_j and shift_j.
    let idx = _mm256_mullo_epi16(
        _mm256_add_epi16(col, _mm256_set1_epi16(1)),
        _mm256_set1_epi16(dy as i16),
    );
    let (base, s) = if UP {
        (_mm256_srai_epi16::<5>(idx), idx)
    } else {
        (_mm256_srai_epi16::<6>(idx), _mm256_srli_epi16::<1>(idx))
    };
    let s10 = _mm256_slli_epi16::<10>(_mm256_and_si256(s, _mm256_set1_epi16(0x1f)));
    let mut i = 0;
    while i < h {
        // Lane (r, j) reads spec base_j + ((i + r) << UP) and the next one
        // (at most 24 + 1).
        let ri = _mm256_add_epi16(row, _mm256_set1_epi16(i as i16));
        let p = _mm256_add_epi16(base, if UP { _mm256_slli_epi16::<1>(ri) } else { ri });
        let k0 = Idx::new(p);
        let k1 = Idx::new(_mm256_add_epi16(p, _mm256_set1_epi16(1)));
        let v = if UP {
            interp(look32(t0, t1, k0), look32(t0, t1, k1), s10)
        } else {
            interp(look16(t0, k0), look16(t0, k1), s10)
        };
        store_unit(&mut rows, v)?;
        i += unit_rows(W);
    }
    Some(())
}

/// z2 prediction of a `W x h` block (`W, h <= 8`): `ta` / `tl` hold the
/// prepared above / left edges from spec index -2.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn z2<T: Pixel, const W: usize>(
    dst: &mut [T],
    stride: usize,
    ta: __m256i,
    tl: __m256i,
    h: usize,
    dx: i32,
    dy: i32,
    ua: bool,
    ul: bool,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let ta = Tab16::new(ta);
    let tl = Tab16::new(tl);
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
        // Above side: ix = (j << 6) - (i + 1) * dx (at most 8 * 1023).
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
            look16(ta, Idx::new(kx)),
            look16(ta, Idx::new(_mm256_add_epi16(kx, c1))),
            sx,
        );
        let pl = interp(
            look16(tl, Idx::new(ky)),
            look16(tl, Idx::new(_mm256_add_epi16(ky, c1))),
            sy,
        );
        // The above edge is used where ix >= -64.
        let use_a = _mm256_cmpgt_epi16(ix, _mm256_set1_epi16(-65));
        store_unit(&mut rows, _mm256_blendv_epi8(pl, pa, use_a))?;
        i += unit_rows(W);
    }
    Some(())
}
