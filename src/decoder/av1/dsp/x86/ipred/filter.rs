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

//! AVX2 recursive filter intra prediction (spec 7.11.2.3).
//!
//! Each 4x2 subblock is kept entirely in vector registers (`prev[b]` holds
//! the 8 outputs of block column `b` of the previous 2-row strip: row 0 in
//! lanes `0..4`, row 1 in lanes `4..8`):
//!
//! * 8-bit (`u8`): exact `pmaddubsw` on `(p0, 0)`, `(p1, p2)`, `(p3, p4)`,
//!   `(p5, p6)` byte pairs (`t[1]+t[2] <= 16`, `t[3]+t[4] <= 16`,
//!   `t[5]+t[6] <= 16`, `t[0] in [-12, 0]`, so no intermediate saturates
//!   `i16`, and `packuswb` clamps and narrows in one instruction). For
//!   `w >= 8 && h >= 4`, two 4x2 subblocks on an anti-diagonal (`(s0, b)`
//!   and `(s1, b - 1)`) run in parallel in one 256-bit `ymm` register.
//! * 10/12-bit (`u16`): 256-bit `vpmaddwd` (`8 x i32` = one 4x2 subblock)
//!   on `(0, p0)`, `(p1, p2)`, `(p3, p4)`, `(p5, p6)` pairs. For
//!   `w >= 8 && h >= 4`, the same anti-diagonal strip-pair schedule runs two
//!   independent 4x2 chains side by side so out-of-order execution overlaps
//!   their latencies.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu_si256, _mm_loadu_si128, _mm_loadu_si32, _mm_loadu_si64, _mm_storeu_si64,
};

use super::common::*;
use crate::decoder::av1::dsp::ipred::{INTRA_FILTER_TAPS, MAX_EDGE};
use crate::decoder::av1::pixel::Pixel;

/// `pmaddubsw` tap pairs for 8-bit: `[mode][q][k]` holds the signed `i8`
/// pair for output `k` (`q = 0..4` for `(t0, 0)`, `(t1, t2)`, `(t3, t4)`,
/// `(t5, t6)`).
static TAPS8: [[[i16; 8]; 4]; 5] = {
    let mut out = [[[0i16; 8]; 4]; 5];
    let mut m = 0;
    while m < 5 {
        let mut k = 0;
        while k < 8 {
            let t = INTRA_FILTER_TAPS[m][k];
            out[m][0][k] = (t[0] as u8 as u16) as i16;
            out[m][1][k] = ((t[1] as u8 as u16) | ((t[2] as u8 as u16) << 8)) as i16;
            out[m][2][k] = ((t[3] as u8 as u16) | ((t[4] as u8 as u16) << 8)) as i16;
            out[m][3][k] = ((t[5] as u8 as u16) | ((t[6] as u8 as u16) << 8)) as i16;
            k += 1;
        }
        m += 1;
    }
    out
};

/// `vpmaddwd` tap pairs for 10/12-bit: `[mode][q][k]` holds two `i16` taps
/// for output `k` (`q = 0..4` for `(0, t0)`, `(t1, t2)`, `(t3, t4)`,
/// `(t5, t6)`). Placing `t0` in the high 16 bits matches `p0` in the high
/// half of dword 3 of `tl` without a shift.
static TAPS16: [[[i32; 8]; 4]; 5] = {
    const fn pair(a: i8, b: i8) -> i32 {
        ((a as i16 as u16 as u32) | ((b as i16 as u16 as u32) << 16)) as i32
    }
    let mut out = [[[0i32; 8]; 4]; 5];
    let mut m = 0;
    while m < 5 {
        let mut k = 0;
        while k < 8 {
            let t = INTRA_FILTER_TAPS[m][k];
            out[m][0][k] = pair(0, t[0]);
            out[m][1][k] = pair(t[1], t[2]);
            out[m][2][k] = pair(t[3], t[4]);
            out[m][3][k] = pair(t[5], t[6]);
            k += 1;
        }
        m += 1;
    }
    out
};

/// Recursive filter intra entry. Returns `true` if handled.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub(super) fn predict<T: Pixel, const BD: u32>(
    dst: &mut [T],
    stride: usize,
    top_left: T,
    above: &[T; MAX_EDGE],
    left: &[T; MAX_EDGE],
    w: usize,
    h: usize,
    mode: usize,
) -> bool {
    if mode >= 5 || !(4..=32).contains(&h) || (h & 3) != 0 {
        return false;
    }
    let ok = if is_u8::<T>() {
        match w {
            4 => filter_u8::<T, 4, 1>(dst, stride, top_left, above, left, h, mode),
            8 => filter_u8::<T, 8, 2>(dst, stride, top_left, above, left, h, mode),
            16 => filter_u8::<T, 16, 4>(dst, stride, top_left, above, left, h, mode),
            32 => filter_u8::<T, 32, 8>(dst, stride, top_left, above, left, h, mode),
            _ => None,
        }
    } else {
        match w {
            4 => filter_u16::<T, BD, 4, 1>(dst, stride, top_left, above, left, h, mode),
            8 => filter_u16::<T, BD, 8, 2>(dst, stride, top_left, above, left, h, mode),
            16 => filter_u16::<T, BD, 16, 4>(dst, stride, top_left, above, left, h, mode),
            32 => filter_u16::<T, BD, 32, 8>(dst, stride, top_left, above, left, h, mode),
            _ => None,
        }
    };
    ok.is_some()
}

// ---------------------------------------------------------------------------
// 8-bit (u8): pmaddubsw + 2-subblock ymm wavefront.
// ---------------------------------------------------------------------------

#[inline]
#[target_feature(enable = "avx2")]
fn shuf8_pair(a: i8, b: i8) -> __m128i {
    _mm_setr_epi8(a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn step8_128(
    tl: __m128i,
    top: __m128i,
    left: __m128i,
    t: [__m128i; 4],
    sh: [__m128i; 4],
) -> __m128i {
    let p0 = _mm_shuffle_epi8(tl, sh[0]);
    let p12 = _mm_shuffle_epi8(top, sh[1]);
    let p34 = _mm_shuffle_epi8(top, sh[2]);
    let base = _mm_add_epi16(
        _mm_add_epi16(_mm_maddubs_epi16(p0, t[0]), _mm_maddubs_epi16(p12, t[1])),
        _mm_add_epi16(_mm_maddubs_epi16(p34, t[2]), _mm_set1_epi16(8)),
    );
    let p56 = _mm_shuffle_epi8(left, sh[3]);
    let acc = _mm_add_epi16(base, _mm_maddubs_epi16(p56, t[3]));
    let acc = _mm_srai_epi16::<4>(acc);
    _mm_packus_epi16(acc, acc)
}

#[inline]
#[target_feature(enable = "avx2")]
fn step8_256(
    tl: __m256i,
    top: __m256i,
    left: __m256i,
    t: [__m256i; 4],
    sh: [__m256i; 4],
) -> __m256i {
    let p0 = _mm256_shuffle_epi8(tl, sh[0]);
    let p12 = _mm256_shuffle_epi8(top, sh[1]);
    let p34 = _mm256_shuffle_epi8(top, sh[2]);
    let base = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_maddubs_epi16(p0, t[0]),
            _mm256_maddubs_epi16(p12, t[1]),
        ),
        _mm256_add_epi16(_mm256_maddubs_epi16(p34, t[2]), _mm256_set1_epi16(8)),
    );
    let p56 = _mm256_shuffle_epi8(left, sh[3]);
    let acc = _mm256_add_epi16(base, _mm256_maddubs_epi16(p56, t[3]));
    let acc = _mm256_srai_epi16::<4>(acc);
    _mm256_packus_epi16(acc, acc)
}

/// Stores the 8 `u8` outputs in the low 64 bits of `out` to `r0[4b..]`
/// and `r1[4b..]`.
#[inline]
#[target_feature(enable = "avx2")]
fn store8_4x2<T: Pixel, const W: usize>(
    r0: &mut [T; W],
    r1: &mut [T; W],
    b: usize,
    out: __m128i,
) -> Option<()> {
    let d0 = as_u8_mut(r0.get_mut(4 * b..)?.first_chunk_mut::<4>()?)?;
    let d1 = as_u8_mut(r1.get_mut(4 * b..)?.first_chunk_mut::<4>()?)?;
    *d0 = _mm_cvtsi128_si32(out).to_le_bytes();
    *d1 = _mm_extract_epi32::<1>(out).to_le_bytes();
    Some(())
}

/// Packs two `u8` left samples into byte 3 (`l0`) and byte 7 (`l1`).
#[inline]
#[target_feature(enable = "avx2")]
fn pack_left8(l0: u8, l1: u8) -> __m128i {
    _mm_set_epi32(0, 0, (l1 as i32) << 24, (l0 as i32) << 24)
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn filter_u8<T: Pixel, const W: usize, const WB: usize>(
    dst: &mut [T],
    stride: usize,
    top_left: T,
    above: &[T; MAX_EDGE],
    left: &[T; MAX_EDGE],
    h: usize,
    mode: usize,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let taps = TAPS8.get(mode)?;
    let t128 = [
        _mm_loadu_si128(&taps[0]),
        _mm_loadu_si128(&taps[1]),
        _mm_loadu_si128(&taps[2]),
        _mm_loadu_si128(&taps[3]),
    ];
    let sh128 = [
        shuf8_pair(7, 7),
        shuf8_pair(4, 5),
        shuf8_pair(6, 7),
        shuf8_pair(3, 7),
    ];
    let mut prev = [_mm_setzero_si128(); WB];
    for (b, pv) in prev.iter_mut().enumerate() {
        let a = as_u8(above.get(4 * b..)?.first_chunk::<4>()?)?;
        *pv = _mm_slli_si128::<4>(_mm_loadu_si32(a));
    }
    let mut tl0 = pack_left8(0, top_left.to_i32() as u8);
    let mut i = 0;
    if WB >= 2 {
        let t256 = [
            _mm256_broadcastsi128_si256(t128[0]),
            _mm256_broadcastsi128_si256(t128[1]),
            _mm256_broadcastsi128_si256(t128[2]),
            _mm256_broadcastsi128_si256(t128[3]),
        ];
        let sh256 = [
            _mm256_broadcastsi128_si256(sh128[0]),
            _mm256_broadcastsi128_si256(sh128[1]),
            _mm256_broadcastsi128_si256(sh128[2]),
            _mm256_broadcastsi128_si256(sh128[3]),
        ];
        while i + 4 <= h {
            let [r0, r1, r2, r3] = next4(&mut rows)?;
            let l0 = pack_left8(left.get(i)?.to_i32() as u8, left.get(i + 1)?.to_i32() as u8);
            let l1 = pack_left8(
                left.get(i + 2)?.to_i32() as u8,
                left.get(i + 3)?.to_i32() as u8,
            );
            let o0 = step8_128(tl0, prev[0], l0, t128, sh128);
            store8_4x2(r0, r1, 0, o0)?;
            let mut tl_v = _mm256_set_m128i(l0, prev[0]);
            let mut left_v = _mm256_set_m128i(l1, o0);
            let mut prev_o0 = o0;
            for b in 1..WB {
                let top_v = _mm256_set_m128i(prev_o0, prev[b]);
                let out_v = step8_256(tl_v, top_v, left_v, t256, sh256);
                let lo = _mm256_castsi256_si128(out_v);
                let hi = _mm256_extracti128_si256::<1>(out_v);
                store8_4x2(r0, r1, b, lo)?;
                store8_4x2(r2, r3, b - 1, hi)?;
                prev[b - 1] = hi;
                tl_v = top_v;
                left_v = out_v;
                prev_o0 = lo;
            }
            let o1 = step8_128(
                _mm256_extracti128_si256::<1>(tl_v),
                prev_o0,
                _mm256_extracti128_si256::<1>(left_v),
                t128,
                sh128,
            );
            store8_4x2(r2, r3, WB - 1, o1)?;
            prev[WB - 1] = o1;
            tl0 = l1;
            i += 4;
        }
    } else {
        while i < h {
            let [r0, r1] = next2(&mut rows)?;
            let l0 = pack_left8(left.get(i)?.to_i32() as u8, left.get(i + 1)?.to_i32() as u8);
            let mut tl = tl0;
            let mut lf = l0;
            for (b, pv) in prev.iter_mut().enumerate() {
                let p = *pv;
                let o = step8_128(tl, p, lf, t128, sh128);
                store8_4x2(r0, r1, b, o)?;
                tl = p;
                lf = o;
                *pv = o;
            }
            tl0 = l0;
            i += 2;
        }
    }
    Some(())
}

// ---------------------------------------------------------------------------
// 10/12-bit (u16): 256-bit vpmaddwd + dual-chain anti-diagonal wavefront.
// ---------------------------------------------------------------------------

/// Stores the 8 `u16` outputs of `out` to `r0[4b..]` and `r1[4b..]`.
#[inline]
#[target_feature(enable = "avx2")]
fn store16_4x2<T: Pixel, const W: usize>(
    r0: &mut [T; W],
    r1: &mut [T; W],
    b: usize,
    out: __m128i,
) -> Option<()> {
    let d0 = as_u16_mut(r0.get_mut(4 * b..)?.first_chunk_mut::<4>()?)?;
    let d1 = as_u16_mut(r1.get_mut(4 * b..)?.first_chunk_mut::<4>()?)?;
    _mm_storeu_si64(d0, out);
    _mm_storeu_si64(d1, _mm_unpackhi_epi64(out, out));
    Some(())
}

/// Packs two `u16` left samples into `i16` lane 3 (`l0`) and lane 7 (`l1`).
#[inline]
#[target_feature(enable = "avx2")]
fn pack_left16(l0: i16, l1: i16) -> __m128i {
    _mm_set_epi16(l1, 0, 0, 0, l0, 0, 0, 0)
}

#[inline]
#[target_feature(enable = "avx2")]
fn step16_256(
    tl: __m128i,
    top: __m128i,
    lf: __m128i,
    t: [__m256i; 4],
    sh56: __m128i,
    c8: __m256i,
    max: __m256i,
) -> __m128i {
    let p0 = _mm256_broadcastd_epi32(_mm_shuffle_epi32::<0xff>(tl));
    let p12 = _mm256_broadcastd_epi32(_mm_shuffle_epi32::<0xaa>(top));
    let p34 = _mm256_broadcastd_epi32(_mm_shuffle_epi32::<0xff>(top));
    let base = _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(p0, t[0]), _mm256_madd_epi16(p12, t[1])),
        _mm256_add_epi32(_mm256_madd_epi16(p34, t[2]), c8),
    );
    let p56 = _mm256_broadcastd_epi32(_mm_shuffle_epi8(lf, sh56));
    let acc = _mm256_add_epi32(base, _mm256_madd_epi16(p56, t[3]));
    let acc = _mm256_min_epi32(_mm256_srai_epi32::<4>(acc), max);
    // `_mm_packus_epi32` clamps negative lanes to 0.
    _mm_packus_epi32(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "avx2")]
fn filter_u16<T: Pixel, const BD: u32, const W: usize, const WB: usize>(
    dst: &mut [T],
    stride: usize,
    top_left: T,
    above: &[T; MAX_EDGE],
    left: &[T; MAX_EDGE],
    h: usize,
    mode: usize,
) -> Option<()> {
    let mut rows = rows::<T, W>(dst, stride, h)?;
    let taps = TAPS16.get(mode)?;
    let t = [
        _mm256_loadu_si256(&taps[0]),
        _mm256_loadu_si256(&taps[1]),
        _mm256_loadu_si256(&taps[2]),
        _mm256_loadu_si256(&taps[3]),
    ];
    let max = _mm256_set1_epi32((1 << BD) - 1);
    let c8 = _mm256_set1_epi32(8);
    // Packs `i16` lanes 3 and 7 of `left` into dword 0 (`(p5, p6)`).
    let sh56 = _mm_setr_epi8(6, 7, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let mut prev = [_mm_setzero_si128(); WB];
    for (b, pv) in prev.iter_mut().enumerate() {
        let a = as_u16(above.get(4 * b..)?.first_chunk::<4>()?)?;
        *pv = _mm_slli_si128::<8>(_mm_loadu_si64(a));
    }
    let mut tl0 = pack_left16(0, top_left.to_i32() as i16);
    let mut i = 0;
    if WB >= 2 {
        while i + 4 <= h {
            let [r0, r1, r2, r3] = next4(&mut rows)?;
            let l0 = pack_left16(
                left.get(i)?.to_i32() as i16,
                left.get(i + 1)?.to_i32() as i16,
            );
            let l1 = pack_left16(
                left.get(i + 2)?.to_i32() as i16,
                left.get(i + 3)?.to_i32() as i16,
            );
            let o0 = step16_256(tl0, prev[0], l0, t, sh56, c8, max);
            store16_4x2(r0, r1, 0, o0)?;
            let mut tl_a = prev[0];
            let mut lf_a = o0;
            let mut tl_b = l0;
            let mut top_b = o0;
            let mut lf_b = l1;
            for b in 1..WB {
                let top_a = prev[b];
                let oa = step16_256(tl_a, top_a, lf_a, t, sh56, c8, max);
                let ob = step16_256(tl_b, top_b, lf_b, t, sh56, c8, max);
                store16_4x2(r0, r1, b, oa)?;
                store16_4x2(r2, r3, b - 1, ob)?;
                prev[b - 1] = ob;
                tl_a = top_a;
                lf_a = oa;
                tl_b = top_b;
                top_b = oa;
                lf_b = ob;
            }
            let o1 = step16_256(tl_b, top_b, lf_b, t, sh56, c8, max);
            store16_4x2(r2, r3, WB - 1, o1)?;
            prev[WB - 1] = o1;
            tl0 = l1;
            i += 4;
        }
    } else {
        while i < h {
            let [r0, r1] = next2(&mut rows)?;
            let l0 = pack_left16(
                left.get(i)?.to_i32() as i16,
                left.get(i + 1)?.to_i32() as i16,
            );
            let mut tl = tl0;
            let mut lf = l0;
            for (b, pv) in prev.iter_mut().enumerate() {
                let p = *pv;
                let o = step16_256(tl, p, lf, t, sh56, c8, max);
                store16_4x2(r0, r1, b, o)?;
                tl = p;
                lf = o;
                *pv = o;
            }
            tl0 = l0;
            i += 2;
        }
    }
    Some(())
}
