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

//! AVX2 and AVX-512VBMI (256-bit `ymm` only) film grain application (spec
//! 7.18.3.5), called by `FilmGrain::luma_block` / `chroma_block` for full
//! width blocks before the `std::simd` kernels (which handle partial blocks
//! at the right frame edge).
//!
//! Every row of a block is generated from the grain template (horizontal
//! overlap of 1-2 samples in scalar `i32`, vertical overlap of the top 1-2
//! rows via `pmaddwd`) and applied 16 samples per `ymm` vector:
//!
//! * `round2(scale * noise, ScalingShift)` is one `pmulhrsw` of `scale <<
//!   (15 - ScalingShift)` (at most `255 << 7 = 32640`) and `noise`
//!   (`-2048..=2047`): `(a * 2^k * b + 2^14) >> 15 == (a * b + 2^(14 - k))
//!   >> (15 - k)` for `k = 15 - ScalingShift`.
//! * 8-bit scaling lookups: with AVX-512VBMI+VL on 256-bit `ymm` registers
//!   (no `zmm`, avoiding the 512-bit frequency license), the 256-byte LUT
//!   stays in 8 `ymm` registers across the block and 32 pixels are looked
//!   up in 4 `vpermi2b` + 3 `vpblendmb` (two rows at a time for subsampled
//!   chroma). On plain AVX2, 8-bit indices are read in 64-bit chunks,
//!   gathered into `xmm` via `vpinsrb` and widened with `vpmovzxbw`.
//! * 10/12-bit scaling lookups extract 4 `u64` lanes (4 `u16` indices per
//!   `u64`), gather 16 LUT bytes from the 4096-byte expanded table via
//!   `vpinsrb`-from-memory and widen with `vpmovzxbw`.
//! * Chroma `merged` values use `pmaddwd` + `packs_epi32` (all intermediate
//!   values fit in `i16`), and subsampled `averageLuma` uses `vpmaddubsw`
//!   for `u8` (16 pair sums in one instruction) and `vpmaddwd` for `u16`.

use std::any::Any;
use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128, _mm_storeu_si128,
};
use simd_tokens::x86::{Avx2, Avx512bw, Avx512f, Avx512vbmi, Avx512vl};
use simd_tokens::{simd_entry, Avx2Token, SimdToken};

use crate::decoder::av1::dsp::film_grain::{
    BlockNeighbourhood, BlockOffsets, ChromaNoiseParams, GrainTemplate, NoiseParams, BLOCK,
};
use crate::decoder::av1::pixel::Pixel;

/// Proof token for 256-bit AVX-512VBMI (`vpermi2b` on `ymm` registers).
#[derive(Copy, Clone, SimdToken)]
struct Avx512VbmiVlToken(Avx2, Avx512f, Avx512bw, Avx512vl, Avx512vbmi);

/// Applies the luma noise of a block (`w x h` samples at `(x0, y_rel)` of
/// `luma`, see `dsp::simd::film_grain::luma_block_bd`) with AVX2 /
/// AVX-512VBMI if possible. Returns `false`, with nothing written, if the
/// block must be handled by the caller (blocks narrower than 32 samples or
/// missing CPU features).
#[allow(clippy::too_many_arguments)]
pub(crate) fn luma_block<T: Pixel>(
    luma: &mut [T],
    stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    x0: usize,
    y_rel: usize,
    w: usize,
    h: usize,
    p: &NoiseParams,
    bd: u32,
) -> bool {
    if w != BLOCK
        || h == 0
        || h > BLOCK
        || stride < BLOCK
        || !offsets_ok(nb)
        || !(8..=12).contains(&bd)
        || bd > T::MAX_BITDEPTH
    {
        return false;
    }
    let end = y_rel
        .checked_add(h - 1)
        .and_then(|r| r.checked_mul(stride))
        .and_then(|v| v.checked_add(x0))
        .and_then(|v| v.checked_add(BLOCK));
    if end.is_none_or(|e| e > luma.len()) || !(8..=11).contains(&p.scaling_shift) {
        return false;
    }
    if bd == 8 {
        if let Some(token) = Avx512VbmiVlToken::try_new() {
            luma_vbmi_u8(luma, stride, grain, nb, x0, y_rel, h, p, token);
            return true;
        }
        if let Some(token) = Avx2Token::try_new() {
            luma_avx2_u8(luma, stride, grain, nb, x0, y_rel, h, p, token);
            return true;
        }
        return false;
    }
    let Some(token) = Avx2Token::try_new() else {
        return false;
    };
    luma_avx2_hbd(luma, stride, grain, nb, x0, y_rel, h, p, bd, token);
    true
}

/// Applies the chroma noise of a block (see
/// `dsp::simd::film_grain::chroma_block_bd` for the arguments) with AVX2 /
/// AVX-512VBMI if possible. Returns `false`, with nothing written, if the
/// block must be handled by the caller (partial blocks or missing CPU
/// features).
#[allow(clippy::too_many_arguments)]
pub(crate) fn chroma_block<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    luma: &[T],
    luma_stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    sy: bool,
    x0: usize,
    y_rel: usize,
    luma_y_rel: usize,
    frame_w: usize,
    w: usize,
    h: usize,
    p: &ChromaNoiseParams,
    bd: u32,
) -> bool {
    let sx = p.sx as usize;
    let n = BLOCK >> sx;
    let Some(lx0) = x0.checked_mul(1 << sx) else {
        return false;
    };
    if w != n
        || lx0.checked_add(BLOCK).is_none_or(|e| e > frame_w)
        || h == 0
        || h > BLOCK >> sy as usize
        || stride < n
        || luma_stride < BLOCK
        || !offsets_ok(nb)
        || !(8..=12).contains(&bd)
        || bd > T::MAX_BITDEPTH
        || !(8..=11).contains(&p.noise.scaling_shift)
    {
        return false;
    }
    let plane_end = y_rel
        .checked_add(h - 1)
        .and_then(|r| r.checked_mul(stride))
        .and_then(|v| v.checked_add(x0))
        .and_then(|v| v.checked_add(n));
    let luma_end = luma_y_rel
        .checked_add((h - 1) << sy as usize)
        .and_then(|r| r.checked_mul(luma_stride))
        .and_then(|v| v.checked_add(lx0))
        .and_then(|v| v.checked_add(BLOCK));
    if plane_end.is_none_or(|e| e > plane.len()) || luma_end.is_none_or(|e| e > luma.len()) {
        return false;
    }
    if bd == 8 {
        if let Some(token) = Avx512VbmiVlToken::try_new() {
            chroma_vbmi_u8(
                plane,
                stride,
                luma,
                luma_stride,
                grain,
                nb,
                sy,
                x0,
                y_rel,
                luma_y_rel,
                h,
                p,
                token,
            );
            return true;
        }
        if let Some(token) = Avx2Token::try_new() {
            chroma_avx2_u8(
                plane,
                stride,
                luma,
                luma_stride,
                grain,
                nb,
                sy,
                x0,
                y_rel,
                luma_y_rel,
                h,
                p,
                token,
            );
            return true;
        }
        return false;
    }
    let Some(token) = Avx2Token::try_new() else {
        return false;
    };
    chroma_avx2_hbd(
        plane,
        stride,
        luma,
        luma_stride,
        grain,
        nb,
        sy,
        x0,
        y_rel,
        luma_y_rel,
        h,
        p,
        bd,
        token,
    );
    true
}

/// All template offsets are in range (`BlockOffsets::new`: `x, y < 40`),
/// so that every template row read below is inside the template.
#[inline(always)]
fn offsets_ok(nb: &BlockNeighbourhood) -> bool {
    let ok = |o: Option<BlockOffsets>| o.is_none_or(|o| o.x < 40 && o.y < 40);
    ok(Some(nb.cur)) && ok(nb.left) && ok(nb.top) && ok(nb.top_left)
}

// ---------------------------------------------------------------------------
// Pixel row downcasts and loads/stores.
// ---------------------------------------------------------------------------

#[inline(always)]
fn as_u8<T: Pixel, const N: usize>(a: &[T; N]) -> Option<&[u8; N]> {
    (a as &dyn Any).downcast_ref()
}

#[inline(always)]
fn as_u16<T: Pixel, const N: usize>(a: &[T; N]) -> Option<&[u16; N]> {
    (a as &dyn Any).downcast_ref()
}

#[inline(always)]
fn as_u8_mut<T: Pixel, const N: usize>(a: &mut [T; N]) -> Option<&mut [u8; N]> {
    (a as &mut dyn Any).downcast_mut()
}

#[inline(always)]
fn as_u16_mut<T: Pixel, const N: usize>(a: &mut [T; N]) -> Option<&mut [u16; N]> {
    (a as &mut dyn Any).downcast_mut()
}

/// Loads 16 samples `s[16 * k..16 * k + 16]` as `i16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn load16<T: Pixel, const N: usize>(s: &[T; N], k: usize) -> __m256i {
    if let Some(s) = as_u8(s) {
        if let Some(c) = s.get(16 * k..).and_then(<[u8]>::first_chunk::<16>) {
            return _mm256_cvtepu8_epi16(_mm_loadu_si128(c));
        }
    } else if let Some(s) = as_u16(s) {
        if let Some(c) = s.get(16 * k..).and_then(<[u16]>::first_chunk::<16>) {
            return _mm256_loadu_si256(c);
        }
    }
    _mm256_setzero_si256()
}

/// Stores 16 pixel values `v` to `d[16 * k..16 * k + 16]`.
#[inline]
#[target_feature(enable = "avx2")]
fn store16<T: Pixel, const N: usize>(d: &mut [T; N], k: usize, v: __m256i) {
    if let Some(d) = as_u8_mut(d) {
        if let Some(c) = d.get_mut(16 * k..).and_then(<[u8]>::first_chunk_mut::<16>) {
            let p = _mm256_packus_epi16(v, v);
            _mm_storeu_si128(
                c,
                _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(p)),
            );
        }
    } else if let Some(d) = as_u16_mut(d) {
        if let Some(c) = d.get_mut(16 * k..).and_then(<[u16]>::first_chunk_mut::<16>) {
            _mm256_storeu_si256(c, v);
        }
    }
}

/// Packs two 16-lane `i16` vectors in `0..=255` into 32 `u8` lanes in
/// linear order and stores them to `d`.
#[inline]
#[target_feature(enable = "avx2")]
fn store32_u8(d: &mut [u8; 32], y0: __m256i, y1: __m256i) {
    let y = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(y0, y1));
    _mm256_storeu_si256(d, y);
}

// ---------------------------------------------------------------------------
// Grain template rows and overlap blends.
// ---------------------------------------------------------------------------

/// Grain sample bounds of bit depth `bd` (`[-c, c - 1]` with `c = 128 << (bd - 8)`).
#[derive(Clone, Copy)]
struct GrainRange {
    min_i32: i32,
    max_i32: i32,
    min: __m256i,
    max: __m256i,
}

#[inline]
#[target_feature(enable = "avx2")]
fn grain_range(bd: u32) -> GrainRange {
    let c = 128i32 << (bd.saturating_sub(8) & 7);
    GrainRange {
        min_i32: -c,
        max_i32: c - 1,
        min: _mm256_set1_epi16(-c as i16),
        max: _mm256_set1_epi16((c - 1) as i16),
    }
}

/// `clip(round2(a * wa + b * wb, 5))` lane-wise, `w` holding `(wa, wb)`
/// `i16` pairs (exact for all bit depths via `pmaddwd`).
#[inline]
#[target_feature(enable = "avx2")]
fn vblend(a: __m256i, b: __m256i, w: __m256i, r: GrainRange) -> __m256i {
    let c16 = _mm256_set1_epi32(16);
    let lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), w);
    let hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), w);
    let lo = _mm256_srai_epi32::<5>(_mm256_add_epi32(lo, c16));
    let hi = _mm256_srai_epi32::<5>(_mm256_add_epi32(hi, c16));
    _mm256_min_epi16(_mm256_max_epi16(_mm256_packs_epi32(lo, hi), r.min), r.max)
}

#[inline]
#[target_feature(enable = "avx2")]
fn weights(wa: i32, wb: i32) -> __m256i {
    _mm256_set1_epi32((wa & 0xffff) | (wb << 16))
}

/// Vertical overlap weights for row `i` (`oh` = 1 or 2).
#[inline]
#[target_feature(enable = "avx2")]
fn vweights(oh: usize, i: usize) -> __m256i {
    match (oh, i) {
        (1, _) => weights(23, 22),
        (_, 0) => weights(27, 17),
        _ => weights(17, 27),
    }
}

/// Inline expansion of a 32-wide noise stripe row (avoids out-of-line calls
/// across `#[target_feature]` boundaries that would spill LUT registers).
macro_rules! load_stripe32 {
    ($grain:expr, $cur:expr, $left:expr, $row:expr, $r:expr) => {{
        let cur: BlockOffsets = $cur;
        let row: usize = $row;
        let r: GrainRange = $r;
        let gr = $grain.get(cur.y + row);
        let mut v0 = match gr
            .and_then(|g| g.get(cur.x..))
            .and_then(<[i16]>::first_chunk::<16>)
        {
            Some(c) => _mm256_loadu_si256(c),
            None => _mm256_setzero_si256(),
        };
        let v1 = match gr
            .and_then(|g| g.get(cur.x + 16..))
            .and_then(<[i16]>::first_chunk::<16>)
        {
            Some(c) => _mm256_loadu_si256(c),
            None => _mm256_setzero_si256(),
        };
        if let Some(l) = $left {
            if let (Some(lg), Some(cg)) = ($grain.get(l.y + row), gr) {
                if let (Some(&[o0, o1]), Some(&[n0, n1])) = (
                    lg.get(l.x + 32..).and_then(<[i16]>::first_chunk::<2>),
                    cg.get(cur.x..).and_then(<[i16]>::first_chunk::<2>),
                ) {
                    let g0 =
                        ((o0 as i32 * 27 + n0 as i32 * 17 + 16) >> 5).clamp(r.min_i32, r.max_i32);
                    let g1 =
                        ((o1 as i32 * 17 + n1 as i32 * 27 + 16) >> 5).clamp(r.min_i32, r.max_i32);
                    let packed = (g0 as i16 as u16 as i32) | ((g1 as i16 as u16 as i32) << 16);
                    let lo = _mm_insert_epi32::<0>(_mm256_castsi256_si128(v0), packed);
                    v0 = _mm256_inserti128_si256::<0>(v0, lo);
                }
            }
        }
        [v0, v1]
    }};
}

/// Inline expansion of a 16-wide noise stripe row.
macro_rules! load_stripe16 {
    ($grain:expr, $cur:expr, $left:expr, $row:expr, $r:expr) => {{
        let cur: BlockOffsets = $cur;
        let row: usize = $row;
        let r: GrainRange = $r;
        let gr = $grain.get(cur.y + row);
        let mut v0 = match gr
            .and_then(|g| g.get(cur.x..))
            .and_then(<[i16]>::first_chunk::<16>)
        {
            Some(c) => _mm256_loadu_si256(c),
            None => _mm256_setzero_si256(),
        };
        if let Some(l) = $left {
            if let (Some(lg), Some(cg)) = ($grain.get(l.y + row), gr) {
                if let (Some(&o0), Some(&n0)) = (lg.get(l.x + 16), cg.get(cur.x)) {
                    let g0 =
                        ((o0 as i32 * 23 + n0 as i32 * 22 + 16) >> 5).clamp(r.min_i32, r.max_i32);
                    let lo = _mm_insert_epi16::<0>(_mm256_castsi256_si128(v0), g0 as i16 as i32);
                    v0 = _mm256_inserti128_si256::<0>(v0, lo);
                }
            }
        }
        v0
    }};
}

// ---------------------------------------------------------------------------
// Scaling LUT lookups and noise application.
// ---------------------------------------------------------------------------

/// `clip(orig + round2(scale * noise, ScalingShift))` for 16 lanes,
/// where `scale_mul = 1 << (15 - ScalingShift)`.
#[inline]
#[target_feature(enable = "avx2")]
fn apply16(
    orig: __m256i,
    scale: __m256i,
    noise: __m256i,
    scale_mul: __m256i,
    min: __m256i,
    max: __m256i,
) -> __m256i {
    let v = _mm256_mulhrs_epi16(_mm256_mullo_epi16(scale, scale_mul), noise);
    _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(orig, v), min), max)
}

#[inline]
#[target_feature(enable = "avx2")]
fn scale16_from_u64s_u8(w0: u64, w1: u64, lut: &[u8; 4096]) -> __m256i {
    let lk = |w: u64, sh: u32| lut[((w >> sh) & 0xff) as usize] as i8;
    let v = _mm_setr_epi8(
        lk(w0, 0),
        lk(w0, 8),
        lk(w0, 16),
        lk(w0, 24),
        lk(w0, 32),
        lk(w0, 40),
        lk(w0, 48),
        lk(w0, 56),
        lk(w1, 0),
        lk(w1, 8),
        lk(w1, 16),
        lk(w1, 24),
        lk(w1, 32),
        lk(w1, 40),
        lk(w1, 48),
        lk(w1, 56),
    );
    _mm256_cvtepu8_epi16(v)
}

/// Looks up 16 8-bit indices directly from `idx` (two `u64` loads,
/// gathered via `vpinsrb` without GPR shift/or spills) and widens to `i16`.
#[inline]
#[target_feature(enable = "avx2")]
fn scale16_from_u8(idx: &[u8; 16], lut: &[u8; 4096]) -> __m256i {
    let (a, b) = idx.split_at(8);
    let (Some(a), Some(b)) = (a.first_chunk::<8>(), b.first_chunk::<8>()) else {
        return _mm256_setzero_si256();
    };
    scale16_from_u64s_u8(u64::from_ne_bytes(*a), u64::from_ne_bytes(*b), lut)
}

#[inline]
#[target_feature(enable = "avx2")]
fn scale16_from_u64s_u16(w0: u64, w1: u64, w2: u64, w3: u64, lut: &[u8; 4096]) -> __m256i {
    let lk = |w: u64, sh: u32| lut[((w >> sh) as usize) & 4095] as i8;
    let v = _mm_setr_epi8(
        lk(w0, 0),
        lk(w0, 16),
        lk(w0, 32),
        lk(w0, 48),
        lk(w1, 0),
        lk(w1, 16),
        lk(w1, 32),
        lk(w1, 48),
        lk(w2, 0),
        lk(w2, 16),
        lk(w2, 32),
        lk(w2, 48),
        lk(w3, 0),
        lk(w3, 16),
        lk(w3, 32),
        lk(w3, 48),
    );
    _mm256_cvtepu8_epi16(v)
}

/// Looks up 16 `u16` indices directly from `idx` (four `u64` loads on
/// little-endian targets, gathered via `vpinsrb` without `ymm -> GPR`
/// extracts) and widens to `i16`.
#[inline]
#[target_feature(enable = "avx2")]
fn scale16_from_u16(idx: &[u16; 16], lut: &[u8; 4096]) -> __m256i {
    let w = |k: usize| {
        (idx[k] as u64)
            | ((idx[k + 1] as u64) << 16)
            | ((idx[k + 2] as u64) << 32)
            | ((idx[k + 3] as u64) << 48)
    };
    scale16_from_u64s_u16(w(0), w(4), w(8), w(12), lut)
}

/// Looks up 16 `i16` indices held in a `ymm` register via four `u64` lane
/// extracts and `vpinsrb`-from-memory (no GPR shift/or spills or
/// store-forwarding stalls) and widens the resulting bytes to `i16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn scale16_from_reg(idx: __m256i, lut: &[u8; 4096]) -> __m256i {
    let lo128 = _mm256_castsi256_si128(idx);
    let hi128 = _mm256_extracti128_si256::<1>(idx);
    let w0 = _mm_cvtsi128_si64(lo128) as u64;
    let w1 = _mm_extract_epi64::<1>(lo128) as u64;
    let w2 = _mm_cvtsi128_si64(hi128) as u64;
    let w3 = _mm_extract_epi64::<1>(hi128) as u64;
    scale16_from_u64s_u16(w0, w1, w2, w3, lut)
}

/// Looks up 16 8-bit indices held in `i16` lanes of `idx` (packing them to
/// two `u64`s first) and widens the resulting bytes to `i16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn scale16_from_reg_u8(idx: __m256i, lut: &[u8; 4096]) -> __m256i {
    let p = _mm256_packus_epi16(idx, idx);
    let w0 = _mm_cvtsi128_si64(_mm256_castsi256_si128(p)) as u64;
    let w1 = _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(p)) as u64;
    scale16_from_u64s_u8(w0, w1, lut)
}

/// 256-byte LUT loaded into 8 `ymm` registers for `vpermi2b` lookups.
#[derive(Clone, Copy)]
struct LutVbmi([__m256i; 8]);

impl LutVbmi {
    #[inline]
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn new(lut: &[u8; 4096]) -> Self {
        let mut t = [_mm256_setzero_si256(); 8];
        for (k, v) in t.iter_mut().enumerate() {
            if let Some(c) = lut.get(32 * k..).and_then(<[u8]>::first_chunk::<32>) {
                *v = _mm256_loadu_si256(c);
            }
        }
        Self(t)
    }

    /// Looks up 32 8-bit indices in 4 `vpermi2b` + 3 `vpblendmb`.
    #[inline]
    #[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn lookup32(&self, idx: __m256i) -> __m256i {
        let v0 = _mm256_permutex2var_epi8(self.0[0], idx, self.0[1]);
        let v1 = _mm256_permutex2var_epi8(self.0[2], idx, self.0[3]);
        let v2 = _mm256_permutex2var_epi8(self.0[4], idx, self.0[5]);
        let v3 = _mm256_permutex2var_epi8(self.0[6], idx, self.0[7]);
        let k7 = _mm256_movepi8_mask(idx);
        let k6 = _mm256_movepi8_mask(_mm256_add_epi8(idx, idx));
        let m01 = _mm256_mask_blend_epi8(k6, v0, v1);
        let m23 = _mm256_mask_blend_epi8(k6, v2, v3);
        _mm256_mask_blend_epi8(k7, m01, m23)
    }
}

// ---------------------------------------------------------------------------
// Chroma helpers (`averageLuma` and `merged`).
// ---------------------------------------------------------------------------

/// `averageLuma` of 16 chroma samples from 32 co-located luma samples
/// (`(l[2j] + l[2j + 1] + 1) >> 1`).
#[inline]
#[target_feature(enable = "avx2")]
fn avg_pairs<T: Pixel>(l: &[T; BLOCK]) -> __m256i {
    let one = _mm256_set1_epi16(1);
    if let Some(lu) = as_u8(l) {
        let s = _mm256_maddubs_epi16(_mm256_loadu_si256(lu), _mm256_set1_epi8(1));
        _mm256_srli_epi16::<1>(_mm256_add_epi16(s, one))
    } else {
        let l0 = load16(l, 0);
        let l1 = load16(l, 1);
        let s = _mm256_packs_epi32(_mm256_madd_epi16(l0, one), _mm256_madd_epi16(l1, one));
        let s = _mm256_permute4x64_epi64::<0b11_01_10_00>(s);
        _mm256_srli_epi16::<1>(_mm256_add_epi16(s, one))
    }
}

/// `merged` of 16 chroma samples (spec 7.18.3.5).
#[inline]
#[target_feature(enable = "avx2")]
fn compute_merged(
    orig: __m256i,
    avg: __m256i,
    csfl: bool,
    mults: __m256i,
    offset: __m256i,
    pixel_max: __m256i,
) -> __m256i {
    if csfl {
        return avg;
    }
    let lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(avg, orig), mults);
    let hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(avg, orig), mults);
    let c = _mm256_packs_epi32(_mm256_srai_epi32::<6>(lo), _mm256_srai_epi32::<6>(hi));
    _mm256_min_epi16(
        _mm256_max_epi16(_mm256_add_epi16(c, offset), _mm256_setzero_si256()),
        pixel_max,
    )
}

// ---------------------------------------------------------------------------
// Luma block kernels.
// ---------------------------------------------------------------------------

macro_rules! apply_luma_row_vbmi_u8 {
    ($row:expr, $nz:expr, $lut:expr, $scale_mul:expr, $min:expr, $max:expr) => {{
        let row = $row;
        let nz = $nz;
        if let Some(px) = as_u8_mut(row) {
            let b = _mm256_loadu_si256(&*px);
            let s = $lut.lookup32(b);
            let o0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(b));
            let o1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(b));
            let s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s));
            let s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s));
            let y0 = apply16(o0, s0, nz[0], $scale_mul, $min, $max);
            let y1 = apply16(o1, s1, nz[1], $scale_mul, $min, $max);
            store32_u8(px, y0, y1);
        } else {
            let o0 = load16(row, 0);
            let o1 = load16(row, 1);
            let b = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(o0, o1));
            let s = $lut.lookup32(b);
            let s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s));
            let s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s));
            store16(row, 0, apply16(o0, s0, nz[0], $scale_mul, $min, $max));
            store16(row, 1, apply16(o1, s1, nz[1], $scale_mul, $min, $max));
        }
    }};
}

#[simd_entry]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
fn luma_vbmi_u8<T: Pixel>(
    luma: &mut [T],
    stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    x0: usize,
    y_rel: usize,
    h: usize,
    p: &NoiseParams,
    _token: impl SimdToken,
) {
    if h == 0 || h > BLOCK || !offsets_ok(nb) || !(8..=11).contains(&p.scaling_shift) {
        return;
    }
    let r = grain_range(8);
    let lut = LutVbmi::new(p.lut);
    let scale_mul = _mm256_set1_epi16(1i16 << (15 - p.scaling_shift));
    let min = _mm256_set1_epi16(p.min as i16);
    let max = _mm256_set1_epi16(p.max as i16);
    let mut i = 0;
    if let Some(top) = nb.top {
        let top_rows = 2.min(h);
        while i < top_rows {
            let v = load_stripe32!(grain, nb.cur, nb.left, i, r);
            let old = load_stripe32!(grain, top, nb.top_left, i + BLOCK, r);
            let w = vweights(2, i);
            let nz = [vblend(old[0], v[0], w, r), vblend(old[1], v[1], w, r)];
            if let Some(row) = luma
                .get_mut((y_rel + i) * stride + x0..)
                .and_then(<[T]>::first_chunk_mut::<BLOCK>)
            {
                apply_luma_row_vbmi_u8!(row, nz, lut, scale_mul, min, max);
            }
            i += 1;
        }
    }
    while i < h {
        let nz = load_stripe32!(grain, nb.cur, nb.left, i, r);
        if let Some(row) = luma
            .get_mut((y_rel + i) * stride + x0..)
            .and_then(<[T]>::first_chunk_mut::<BLOCK>)
        {
            apply_luma_row_vbmi_u8!(row, nz, lut, scale_mul, min, max);
        }
        i += 1;
    }
}

macro_rules! apply_luma_row_avx2_u8 {
    ($row:expr, $nz:expr, $lut:expr, $scale_mul:expr, $min:expr, $max:expr) => {{
        let row = $row;
        let nz = $nz;
        if let Some(px) = as_u8_mut(row) {
            let (p0, p1) = px.split_at(16);
            if let (Some(p0), Some(p1)) = (p0.first_chunk::<16>(), p1.first_chunk::<16>()) {
                let s0 = scale16_from_u8(p0, $lut);
                let s1 = scale16_from_u8(p1, $lut);
                let o0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p0));
                let o1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(p1));
                let y0 = apply16(o0, s0, nz[0], $scale_mul, $min, $max);
                let y1 = apply16(o1, s1, nz[1], $scale_mul, $min, $max);
                store32_u8(px, y0, y1);
            }
        } else if let Some(px) = as_u16_mut(row) {
            let (d0, d1) = px.split_at_mut(16);
            if let (Some(d0), Some(d1)) = (d0.first_chunk_mut::<16>(), d1.first_chunk_mut::<16>()) {
                let s0 = scale16_from_u16(d0, $lut);
                let s1 = scale16_from_u16(d1, $lut);
                let o0 = _mm256_loadu_si256(&*d0);
                let o1 = _mm256_loadu_si256(&*d1);
                _mm256_storeu_si256(d0, apply16(o0, s0, nz[0], $scale_mul, $min, $max));
                _mm256_storeu_si256(d1, apply16(o1, s1, nz[1], $scale_mul, $min, $max));
            }
        }
    }};
}

#[simd_entry]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn luma_avx2_u8<T: Pixel>(
    luma: &mut [T],
    stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    x0: usize,
    y_rel: usize,
    h: usize,
    p: &NoiseParams,
    _token: impl SimdToken,
) {
    if h == 0 || h > BLOCK || !offsets_ok(nb) || !(8..=11).contains(&p.scaling_shift) {
        return;
    }
    let r = grain_range(8);
    let scale_mul = _mm256_set1_epi16(1i16 << (15 - p.scaling_shift));
    let min = _mm256_set1_epi16(p.min as i16);
    let max = _mm256_set1_epi16(p.max as i16);
    let mut i = 0;
    if let Some(top) = nb.top {
        let top_rows = 2.min(h);
        while i < top_rows {
            let v = load_stripe32!(grain, nb.cur, nb.left, i, r);
            let old = load_stripe32!(grain, top, nb.top_left, i + BLOCK, r);
            let w = vweights(2, i);
            let nz = [vblend(old[0], v[0], w, r), vblend(old[1], v[1], w, r)];
            if let Some(row) = luma
                .get_mut((y_rel + i) * stride + x0..)
                .and_then(<[T]>::first_chunk_mut::<BLOCK>)
            {
                apply_luma_row_avx2_u8!(row, nz, p.lut, scale_mul, min, max);
            }
            i += 1;
        }
    }
    while i < h {
        let nz = load_stripe32!(grain, nb.cur, nb.left, i, r);
        if let Some(row) = luma
            .get_mut((y_rel + i) * stride + x0..)
            .and_then(<[T]>::first_chunk_mut::<BLOCK>)
        {
            apply_luma_row_avx2_u8!(row, nz, p.lut, scale_mul, min, max);
        }
        i += 1;
    }
}

macro_rules! apply_luma_row_avx2_hbd {
    ($row:expr, $nz:expr, $lut:expr, $scale_mul:expr, $min:expr, $max:expr) => {{
        let row = $row;
        let nz = $nz;
        if let Some(px) = as_u16_mut(row) {
            let (d0, d1) = px.split_at_mut(16);
            if let (Some(d0), Some(d1)) = (d0.first_chunk_mut::<16>(), d1.first_chunk_mut::<16>()) {
                let s0 = scale16_from_u16(d0, $lut);
                let s1 = scale16_from_u16(d1, $lut);
                let o0 = _mm256_loadu_si256(&*d0);
                let o1 = _mm256_loadu_si256(&*d1);
                _mm256_storeu_si256(d0, apply16(o0, s0, nz[0], $scale_mul, $min, $max));
                _mm256_storeu_si256(d1, apply16(o1, s1, nz[1], $scale_mul, $min, $max));
            }
        }
    }};
}

#[simd_entry]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn luma_avx2_hbd<T: Pixel>(
    luma: &mut [T],
    stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    x0: usize,
    y_rel: usize,
    h: usize,
    p: &NoiseParams,
    bd: u32,
    _token: impl SimdToken,
) {
    if h == 0 || h > BLOCK || !offsets_ok(nb) || !(8..=11).contains(&p.scaling_shift) {
        return;
    }
    let r = grain_range(bd);
    let scale_mul = _mm256_set1_epi16(1i16 << (15 - p.scaling_shift));
    let min = _mm256_set1_epi16(p.min as i16);
    let max = _mm256_set1_epi16(p.max as i16);
    let mut i = 0;
    if let Some(top) = nb.top {
        let top_rows = 2.min(h);
        while i < top_rows {
            let v = load_stripe32!(grain, nb.cur, nb.left, i, r);
            let old = load_stripe32!(grain, top, nb.top_left, i + BLOCK, r);
            let w = vweights(2, i);
            let nz = [vblend(old[0], v[0], w, r), vblend(old[1], v[1], w, r)];
            if let Some(row) = luma
                .get_mut((y_rel + i) * stride + x0..)
                .and_then(<[T]>::first_chunk_mut::<BLOCK>)
            {
                apply_luma_row_avx2_hbd!(row, nz, p.lut, scale_mul, min, max);
            }
            i += 1;
        }
    }
    while i < h {
        let nz = load_stripe32!(grain, nb.cur, nb.left, i, r);
        if let Some(row) = luma
            .get_mut((y_rel + i) * stride + x0..)
            .and_then(<[T]>::first_chunk_mut::<BLOCK>)
        {
            apply_luma_row_avx2_hbd!(row, nz, p.lut, scale_mul, min, max);
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// Chroma block kernels.
// ---------------------------------------------------------------------------

/// Chroma parameters as vectors (shared across rows of a block).
#[derive(Clone, Copy)]
struct ChromaVecs {
    csfl: bool,
    mults: __m256i,
    offset: __m256i,
    pixel_max: __m256i,
    scale_mul: __m256i,
    min: __m256i,
    max: __m256i,
}

impl ChromaVecs {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(p: &ChromaNoiseParams) -> Self {
        Self {
            csfl: p.csfl,
            mults: weights(p.cp.luma_mult, p.cp.mult),
            offset: _mm256_set1_epi16(p.cp.offset as i16),
            pixel_max: _mm256_set1_epi16(p.pixel_max as i16),
            scale_mul: _mm256_set1_epi16(1i16 << (15 - p.noise.scaling_shift)),
            min: _mm256_set1_epi16(p.noise.min as i16),
            max: _mm256_set1_epi16(p.noise.max as i16),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn merged(&self, orig: __m256i, avg: __m256i) -> __m256i {
        compute_merged(
            orig,
            avg,
            self.csfl,
            self.mults,
            self.offset,
            self.pixel_max,
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn finish(&self, orig: __m256i, scale: __m256i, nz: __m256i) -> __m256i {
        apply16(orig, scale, nz, self.scale_mul, self.min, self.max)
    }
}

/// Applies 32 chroma samples (two 16-wide rows or one 32-wide row) with
/// AVX-512VBMI 8-bit LUT (one 32-byte lookup for both halves).
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
fn chroma_pair_vbmi(
    o0: __m256i,
    a0: __m256i,
    n0: __m256i,
    o1: __m256i,
    a1: __m256i,
    n1: __m256i,
    c: ChromaVecs,
    lut: &LutVbmi,
) -> (__m256i, __m256i) {
    let m0 = c.merged(o0, a0);
    let m1 = c.merged(o1, a1);
    let idx = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(m0, m1));
    let s = lut.lookup32(idx);
    let s0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s));
    let s1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s));
    (c.finish(o0, s0, n0), c.finish(o1, s1, n1))
}

macro_rules! apply_chroma32_vbmi {
    ($row:expr, $l:expr, $nz:expr, $c:expr, $lut:expr) => {{
        let row = $row;
        let l = $l;
        let nz = $nz;
        let o0 = load16(row, 0);
        let o1 = load16(row, 1);
        let a0 = load16(l, 0);
        let a1 = load16(l, 1);
        let (y0, y1) = chroma_pair_vbmi(o0, a0, nz[0], o1, a1, nz[1], $c, &$lut);
        if let Some(px) = as_u8_mut(row) {
            store32_u8(px, y0, y1);
        } else {
            store16(row, 0, y0);
            store16(row, 1, y1);
        }
    }};
}

#[simd_entry]
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
fn chroma_vbmi_u8<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    luma: &[T],
    luma_stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    sy: bool,
    x0: usize,
    y_rel: usize,
    luma_y_rel: usize,
    h: usize,
    p: &ChromaNoiseParams,
    _token: impl SimdToken,
) {
    let sy = sy as usize;
    let (bh, oh) = (BLOCK >> sy, if sy == 1 { 1 } else { 2 });
    if h == 0 || h > bh || !offsets_ok(nb) || !(8..=11).contains(&p.noise.scaling_shift) {
        return;
    }
    let r = grain_range(8);
    let lut = LutVbmi::new(p.noise.lut);
    let c = ChromaVecs::new(p);
    let lx0 = x0 << p.sx as usize;
    let mut i = 0;

    if p.sx {
        if let Some(top) = nb.top {
            let top_rows = oh.min(h);
            while i < top_rows {
                let v = load_stripe16!(grain, nb.cur, nb.left, i, r);
                let old = load_stripe16!(grain, top, nb.top_left, i + bh, r);
                let nz = vblend(old, v, vweights(oh, i), r);
                if let (Some(l), Some(row)) = (
                    luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                        .and_then(<[T]>::first_chunk::<BLOCK>),
                    plane
                        .get_mut((y_rel + i) * stride + x0..)
                        .and_then(<[T]>::first_chunk_mut::<16>),
                ) {
                    let o = load16(row, 0);
                    let m = c.merged(o, avg_pairs(l));
                    let idx = _mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi16(m, m));
                    let s = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(lut.lookup32(idx)));
                    store16(row, 0, c.finish(o, s, nz));
                }
                i += 1;
            }
        }
        // Pair interior rows so one 32-byte `lookup32` serves both rows.
        while i + 1 < h {
            let n0 = load_stripe16!(grain, nb.cur, nb.left, i, r);
            let n1 = load_stripe16!(grain, nb.cur, nb.left, i + 1, r);
            let ls0 = (luma_y_rel + (i << sy)) * luma_stride + lx0;
            let ls1 = (luma_y_rel + ((i + 1) << sy)) * luma_stride + lx0;
            let p0 = (y_rel + i) * stride + x0;
            let p1 = (y_rel + i + 1) * stride + x0;
            if let (Some(l0), Some(l1)) = (
                luma.get(ls0..).and_then(<[T]>::first_chunk::<BLOCK>),
                luma.get(ls1..).and_then(<[T]>::first_chunk::<BLOCK>),
            ) {
                let a0 = avg_pairs(l0);
                let a1 = avg_pairs(l1);
                if let (Some(r0), Some(r1)) = (
                    plane.get(p0..).and_then(<[T]>::first_chunk::<16>),
                    plane.get(p1..).and_then(<[T]>::first_chunk::<16>),
                ) {
                    let o0 = load16(r0, 0);
                    let o1 = load16(r1, 0);
                    let (y0, y1) = chroma_pair_vbmi(o0, a0, n0, o1, a1, n1, c, &lut);
                    if let Some(r0) = plane.get_mut(p0..).and_then(<[T]>::first_chunk_mut::<16>) {
                        store16(r0, 0, y0);
                    }
                    if let Some(r1) = plane.get_mut(p1..).and_then(<[T]>::first_chunk_mut::<16>) {
                        store16(r1, 0, y1);
                    }
                }
            }
            i += 2;
        }
        if i < h {
            let nz = load_stripe16!(grain, nb.cur, nb.left, i, r);
            if let (Some(l), Some(row)) = (
                luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                    .and_then(<[T]>::first_chunk::<BLOCK>),
                plane
                    .get_mut((y_rel + i) * stride + x0..)
                    .and_then(<[T]>::first_chunk_mut::<16>),
            ) {
                let o = load16(row, 0);
                let m = c.merged(o, avg_pairs(l));
                let idx = _mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi16(m, m));
                let s = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(lut.lookup32(idx)));
                store16(row, 0, c.finish(o, s, nz));
            }
        }
    } else {
        if let Some(top) = nb.top {
            let top_rows = oh.min(h);
            while i < top_rows {
                let v = load_stripe32!(grain, nb.cur, nb.left, i, r);
                let old = load_stripe32!(grain, top, nb.top_left, i + bh, r);
                let w = vweights(oh, i);
                let nz = [vblend(old[0], v[0], w, r), vblend(old[1], v[1], w, r)];
                if let (Some(l), Some(row)) = (
                    luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                        .and_then(<[T]>::first_chunk::<BLOCK>),
                    plane
                        .get_mut((y_rel + i) * stride + x0..)
                        .and_then(<[T]>::first_chunk_mut::<BLOCK>),
                ) {
                    apply_chroma32_vbmi!(row, l, nz, c, lut);
                }
                i += 1;
            }
        }
        while i < h {
            let nz = load_stripe32!(grain, nb.cur, nb.left, i, r);
            if let (Some(l), Some(row)) = (
                luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                    .and_then(<[T]>::first_chunk::<BLOCK>),
                plane
                    .get_mut((y_rel + i) * stride + x0..)
                    .and_then(<[T]>::first_chunk_mut::<BLOCK>),
            ) {
                apply_chroma32_vbmi!(row, l, nz, c, lut);
            }
            i += 1;
        }
    }
}

macro_rules! apply_chroma32_avx2_u8 {
    ($row:expr, $l:expr, $nz:expr, $c:expr, $lut:expr) => {{
        let row = $row;
        let l = $l;
        let nz = $nz;
        let o0 = load16(row, 0);
        let o1 = load16(row, 1);
        let (s0, s1) = if $c.csfl {
            if let Some(lu) = as_u8(l) {
                let (a, b) = lu.split_at(16);
                match (a.first_chunk::<16>(), b.first_chunk::<16>()) {
                    (Some(a), Some(b)) => (scale16_from_u8(a, $lut), scale16_from_u8(b, $lut)),
                    _ => (_mm256_setzero_si256(), _mm256_setzero_si256()),
                }
            } else {
                (
                    scale16_from_reg_u8(load16(l, 0), $lut),
                    scale16_from_reg_u8(load16(l, 1), $lut),
                )
            }
        } else {
            let m0 = $c.merged(o0, load16(l, 0));
            let m1 = $c.merged(o1, load16(l, 1));
            (scale16_from_reg_u8(m0, $lut), scale16_from_reg_u8(m1, $lut))
        };
        let y0 = $c.finish(o0, s0, nz[0]);
        let y1 = $c.finish(o1, s1, nz[1]);
        if let Some(px) = as_u8_mut(row) {
            store32_u8(px, y0, y1);
        } else {
            store16(row, 0, y0);
            store16(row, 1, y1);
        }
    }};
}

#[simd_entry]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn chroma_avx2_u8<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    luma: &[T],
    luma_stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    sy: bool,
    x0: usize,
    y_rel: usize,
    luma_y_rel: usize,
    h: usize,
    p: &ChromaNoiseParams,
    _token: impl SimdToken,
) {
    let sy = sy as usize;
    let (bh, oh) = (BLOCK >> sy, if sy == 1 { 1 } else { 2 });
    if h == 0 || h > bh || !offsets_ok(nb) || !(8..=11).contains(&p.noise.scaling_shift) {
        return;
    }
    let r = grain_range(8);
    let c = ChromaVecs::new(p);
    let lut = p.noise.lut;
    let lx0 = x0 << p.sx as usize;
    let mut i = 0;

    if p.sx {
        if let Some(top) = nb.top {
            let top_rows = oh.min(h);
            while i < top_rows {
                let v = load_stripe16!(grain, nb.cur, nb.left, i, r);
                let old = load_stripe16!(grain, top, nb.top_left, i + bh, r);
                let nz = vblend(old, v, vweights(oh, i), r);
                if let (Some(l), Some(row)) = (
                    luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                        .and_then(<[T]>::first_chunk::<BLOCK>),
                    plane
                        .get_mut((y_rel + i) * stride + x0..)
                        .and_then(<[T]>::first_chunk_mut::<16>),
                ) {
                    let o = load16(row, 0);
                    let m = c.merged(o, avg_pairs(l));
                    let s = scale16_from_reg_u8(m, lut);
                    store16(row, 0, c.finish(o, s, nz));
                }
                i += 1;
            }
        }
        while i < h {
            let nz = load_stripe16!(grain, nb.cur, nb.left, i, r);
            if let (Some(l), Some(row)) = (
                luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                    .and_then(<[T]>::first_chunk::<BLOCK>),
                plane
                    .get_mut((y_rel + i) * stride + x0..)
                    .and_then(<[T]>::first_chunk_mut::<16>),
            ) {
                let o = load16(row, 0);
                let m = c.merged(o, avg_pairs(l));
                let s = scale16_from_reg_u8(m, lut);
                store16(row, 0, c.finish(o, s, nz));
            }
            i += 1;
        }
    } else {
        if let Some(top) = nb.top {
            let top_rows = oh.min(h);
            while i < top_rows {
                let v = load_stripe32!(grain, nb.cur, nb.left, i, r);
                let old = load_stripe32!(grain, top, nb.top_left, i + bh, r);
                let w = vweights(oh, i);
                let nz = [vblend(old[0], v[0], w, r), vblend(old[1], v[1], w, r)];
                if let (Some(l), Some(row)) = (
                    luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                        .and_then(<[T]>::first_chunk::<BLOCK>),
                    plane
                        .get_mut((y_rel + i) * stride + x0..)
                        .and_then(<[T]>::first_chunk_mut::<BLOCK>),
                ) {
                    apply_chroma32_avx2_u8!(row, l, nz, c, lut);
                }
                i += 1;
            }
        }
        while i < h {
            let nz = load_stripe32!(grain, nb.cur, nb.left, i, r);
            if let (Some(l), Some(row)) = (
                luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                    .and_then(<[T]>::first_chunk::<BLOCK>),
                plane
                    .get_mut((y_rel + i) * stride + x0..)
                    .and_then(<[T]>::first_chunk_mut::<BLOCK>),
            ) {
                apply_chroma32_avx2_u8!(row, l, nz, c, lut);
            }
            i += 1;
        }
    }
}

macro_rules! apply_chroma32_avx2_hbd {
    ($row:expr, $l:expr, $nz:expr, $c:expr, $lut:expr) => {{
        let row = $row;
        let l = $l;
        let nz = $nz;
        let o0 = load16(row, 0);
        let o1 = load16(row, 1);
        let (s0, s1) = if $c.csfl {
            if let Some(lu) = as_u16(l) {
                let (a, b) = lu.split_at(16);
                match (a.first_chunk::<16>(), b.first_chunk::<16>()) {
                    (Some(a), Some(b)) => (scale16_from_u16(a, $lut), scale16_from_u16(b, $lut)),
                    _ => (_mm256_setzero_si256(), _mm256_setzero_si256()),
                }
            } else {
                (
                    scale16_from_reg(load16(l, 0), $lut),
                    scale16_from_reg(load16(l, 1), $lut),
                )
            }
        } else {
            let m0 = $c.merged(o0, load16(l, 0));
            let m1 = $c.merged(o1, load16(l, 1));
            (scale16_from_reg(m0, $lut), scale16_from_reg(m1, $lut))
        };
        store16(row, 0, $c.finish(o0, s0, nz[0]));
        store16(row, 1, $c.finish(o1, s1, nz[1]));
    }};
}

#[simd_entry]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn chroma_avx2_hbd<T: Pixel>(
    plane: &mut [T],
    stride: usize,
    luma: &[T],
    luma_stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    sy: bool,
    x0: usize,
    y_rel: usize,
    luma_y_rel: usize,
    h: usize,
    p: &ChromaNoiseParams,
    bd: u32,
    _token: impl SimdToken,
) {
    let sy = sy as usize;
    let (bh, oh) = (BLOCK >> sy, if sy == 1 { 1 } else { 2 });
    if h == 0 || h > bh || !offsets_ok(nb) || !(8..=11).contains(&p.noise.scaling_shift) {
        return;
    }
    let r = grain_range(bd);
    let c = ChromaVecs::new(p);
    let lut = p.noise.lut;
    let lx0 = x0 << p.sx as usize;
    let mut i = 0;

    if p.sx {
        if let Some(top) = nb.top {
            let top_rows = oh.min(h);
            while i < top_rows {
                let v = load_stripe16!(grain, nb.cur, nb.left, i, r);
                let old = load_stripe16!(grain, top, nb.top_left, i + bh, r);
                let nz = vblend(old, v, vweights(oh, i), r);
                if let (Some(l), Some(row)) = (
                    luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                        .and_then(<[T]>::first_chunk::<BLOCK>),
                    plane
                        .get_mut((y_rel + i) * stride + x0..)
                        .and_then(<[T]>::first_chunk_mut::<16>),
                ) {
                    let o = load16(row, 0);
                    let m = c.merged(o, avg_pairs(l));
                    let s = scale16_from_reg(m, lut);
                    store16(row, 0, c.finish(o, s, nz));
                }
                i += 1;
            }
        }
        while i < h {
            let nz = load_stripe16!(grain, nb.cur, nb.left, i, r);
            if let (Some(l), Some(row)) = (
                luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                    .and_then(<[T]>::first_chunk::<BLOCK>),
                plane
                    .get_mut((y_rel + i) * stride + x0..)
                    .and_then(<[T]>::first_chunk_mut::<16>),
            ) {
                let o = load16(row, 0);
                let m = c.merged(o, avg_pairs(l));
                let s = scale16_from_reg(m, lut);
                store16(row, 0, c.finish(o, s, nz));
            }
            i += 1;
        }
    } else {
        if let Some(top) = nb.top {
            let top_rows = oh.min(h);
            while i < top_rows {
                let v = load_stripe32!(grain, nb.cur, nb.left, i, r);
                let old = load_stripe32!(grain, top, nb.top_left, i + bh, r);
                let w = vweights(oh, i);
                let nz = [vblend(old[0], v[0], w, r), vblend(old[1], v[1], w, r)];
                if let (Some(l), Some(row)) = (
                    luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                        .and_then(<[T]>::first_chunk::<BLOCK>),
                    plane
                        .get_mut((y_rel + i) * stride + x0..)
                        .and_then(<[T]>::first_chunk_mut::<BLOCK>),
                ) {
                    apply_chroma32_avx2_hbd!(row, l, nz, c, lut);
                }
                i += 1;
            }
        }
        while i < h {
            let nz = load_stripe32!(grain, nb.cur, nb.left, i, r);
            if let (Some(l), Some(row)) = (
                luma.get((luma_y_rel + (i << sy)) * luma_stride + lx0..)
                    .and_then(<[T]>::first_chunk::<BLOCK>),
                plane
                    .get_mut((y_rel + i) * stride + x0..)
                    .and_then(<[T]>::first_chunk_mut::<BLOCK>),
            ) {
                apply_chroma32_avx2_hbd!(row, l, nz, c, lut);
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests;
