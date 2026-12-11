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

//! AVX2+FMA kernels for the self guided `A`/`B` row pass (`ab_from_vsum`,
//! spec 7.17.3).
//!
//! Computes `x = 256 - SGR_A2[z]` and `b2 = Round2(x * bsum * oneOverN, 12)`
//! from the vertical box sums `(sums, sqs)`:
//!
//! * `x = 256 - SGR_A2[z]` uses one `f32` Newton-Raphson reciprocal step with
//!   FMA (`vfnmadd213ps` + `vfmadd213ps`), bit-exact for all `z in 0..=255`.
//! * `b2` avoids `vpmulld` on 8/10-bit (and uses one `vpmulld` instead of two
//!   on 12-bit):
//!   - 8-bit: `x * 91 <= 23205` and `bsum * 5 <= 11475` (R=1), `x * 41 <= 10455`
//!     and `bsum <= 6375` (R=2) all fit signed `i16`, so `vpmaddwd` computes
//!     `b2` directly in `i32` lanes reusing the widened `bsum` from `dd * dd`.
//!   - 10-bit: `x * 91 <= 23205` and `bsum <= 9207` (R=1), `x * 41 <= 10455`
//!     and `bsum <= 25575` (R=2) all fit signed `i16`, so `vpmaddwd` forms
//!     `x * 91` / `x * 41` directly in `i32` lanes and multiplies by `bsum`
//!     (followed by `p + (p << 2)` for R=1).
//!   - 12-bit: `u16` pair pre-adds reduce `vpmovzxwd` loads, `vpmaddwd`
//!     computes `x * 91` / `x * 41`, and a single `vpmulld` multiplies by
//!     `bsum`.

use std::arch::x86_64::*;

use safe_unaligned_simd::x86_64::{
    _mm256_loadu_si256, _mm256_storeu_si256, _mm_loadu_si128, _mm_storeu_si128,
};
use simd_tokens::{simd_entry, Avx2Token, SimdToken};

use crate::decoder::av1::dsp::lr::{
    one_over_n, LR_MAX_W, SGRPROJ_MTABLE_BITS, SGRPROJ_RECIP_BITS, SGRPROJ_SGR_BITS, SGR_A2,
};
use crate::decoder::av1::dsp::simd::lr::avx2::{AbKernel, WideAbKernel};

/// `2^23 + 2^22`: adding to an `f32` in `[-2^22, 2^22]` rounds to integer in
/// the low mantissa bits.
const MAGIC: f32 = (3 << 22) as f32;
/// IEEE-754 reciprocal approximation bias (`r0 ~ 16 / d`).
const RECIP_BIAS: u32 = 0x80f0_0100;

/// AVX2+FMA `AbKernel` and `WideAbKernel` implementation.
#[derive(Clone, Copy)]
pub(super) struct Avx2Ab(pub(super) Avx2Token);

impl AbKernel for Avx2Ab {
    #[inline(always)]
    fn ab<const BD: u32, const R: usize>(
        self,
        sums: &[i16],
        sqs: &[i32],
        w: usize,
        s: u32,
        out_a: &mut [i16],
        out_b: &mut [i32],
    ) {
        ab_avx2_entry::<BD, R>(sums, sqs, w, s, out_a, out_b, self.0)
    }
}

impl WideAbKernel for Avx2Ab {
    #[inline(always)]
    fn ab_w<const R: usize>(
        self,
        sums: &[u16],
        sqs: &[i32],
        w: usize,
        s: u32,
        bd: u32,
        out_a: &mut [i16],
        out_b: &mut [i32],
    ) {
        ab_w_avx2_entry::<R>(sums, sqs, w, s, bd, out_a, out_b, self.0)
    }
}

#[inline(always)]
fn pmax_for(s: u32) -> i32 {
    ((255u32 << SGRPROJ_MTABLE_BITS) - (1 << (SGRPROJ_MTABLE_BITS - 1))).div_ceil(s) as i32
}

/// Loads 16 `i16` values from `w[o..o + 16]` (in bounds for `o <= 4`).
#[inline]
#[target_feature(enable = "avx2")]
fn ld16_w(w: &[i16; 20], o: usize) -> __m256i {
    match w.get(o..).and_then(|s| s.first_chunk::<16>()) {
        Some(c) => _mm256_loadu_si256(c),
        None => _mm256_setzero_si256(),
    }
}

/// Loads 8 `i32` values from `w[o..o + 8]` (in bounds for `o <= 12`).
#[inline]
#[target_feature(enable = "avx2")]
fn ld8_w(w: &[i32; 20], o: usize) -> __m256i {
    match w.get(o..).and_then(|s| s.first_chunk::<8>()) {
        Some(c) => _mm256_loadu_si256(c),
        None => _mm256_setzero_si256(),
    }
}

/// Loads 8 `u16` values into an `xmm` from `w[o..o + 8]` (in bounds for `o <= 4`).
#[inline]
#[target_feature(enable = "avx2")]
fn ldu16_8_xmm(w: &[u16; 12], o: usize) -> __m128i {
    match w.get(o..).and_then(|s| s.first_chunk::<8>()) {
        Some(c) => _mm_loadu_si128(c),
        None => _mm_setzero_si128(),
    }
}

/// Loads 8 `i32` values from `w[o..o + 8]` (in bounds for `o <= 4`).
#[inline]
#[target_feature(enable = "avx2")]
fn ld8_12(w: &[i32; 12], o: usize) -> __m256i {
    match w.get(o..).and_then(|s| s.first_chunk::<8>()) {
        Some(c) => _mm256_loadu_si256(c),
        None => _mm256_setzero_si256(),
    }
}

/// Horizontal box sums (`bsum`, `asum_lo`, `asum_hi`) for 16 columns.
#[inline]
#[target_feature(enable = "avx2")]
fn hsums_16<const R: usize>(sum_w: &[i16; 20], sq_w: &[i32; 20]) -> (__m256i, __m256i, __m256i) {
    if R == 1 {
        let bsum = _mm256_add_epi16(
            _mm256_add_epi16(ld16_w(sum_w, 0), ld16_w(sum_w, 1)),
            ld16_w(sum_w, 2),
        );
        let a_lo = _mm256_add_epi32(
            _mm256_add_epi32(ld8_w(sq_w, 0), ld8_w(sq_w, 1)),
            ld8_w(sq_w, 2),
        );
        let a_hi = _mm256_add_epi32(
            _mm256_add_epi32(ld8_w(sq_w, 8), ld8_w(sq_w, 9)),
            ld8_w(sq_w, 10),
        );
        (bsum, a_lo, a_hi)
    } else {
        let bsum = _mm256_add_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(ld16_w(sum_w, 0), ld16_w(sum_w, 1)),
                _mm256_add_epi16(ld16_w(sum_w, 2), ld16_w(sum_w, 3)),
            ),
            ld16_w(sum_w, 4),
        );
        let a_lo = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(ld8_w(sq_w, 0), ld8_w(sq_w, 1)),
                _mm256_add_epi32(ld8_w(sq_w, 2), ld8_w(sq_w, 3)),
            ),
            ld8_w(sq_w, 4),
        );
        let a_hi = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(ld8_w(sq_w, 8), ld8_w(sq_w, 9)),
                _mm256_add_epi32(ld8_w(sq_w, 10), ld8_w(sq_w, 11)),
            ),
            ld8_w(sq_w, 12),
        );
        (bsum, a_lo, a_hi)
    }
}

/// Computes clamped `(pc_lo, pc_hi)` (in `[0, pmax]`) and widened `(dd_lo, dd_hi)`
/// (which equals widened `bsum` when `BD == 8`) from `(bsum, asum_lo, asum_hi)`.
#[inline]
#[target_feature(enable = "avx2")]
fn clamped_p_16<const BD: u32, const R: usize>(
    bsum: __m256i,
    asum_lo: __m256i,
    asum_hi: __m256i,
    pmax: __m256i,
    zero: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let (an_lo, an_hi, dd) = if BD == 8 {
        let an = |a: __m256i| {
            if R == 1 {
                _mm256_add_epi32(_mm256_slli_epi32::<3>(a), a)
            } else {
                _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_slli_epi32::<4>(a), _mm256_slli_epi32::<3>(a)),
                    a,
                )
            }
        };
        (an(asum_lo), an(asum_hi), bsum)
    } else {
        let r8 = _mm256_set1_epi32(8);
        let m16 = _mm256_set1_epi32(-16);
        let an = |asum: __m256i| {
            let ar = _mm256_add_epi32(asum, r8);
            let a = _mm256_srai_epi32::<4>(ar);
            let a9 = _mm256_add_epi32(_mm256_slli_epi32::<3>(a), a);
            if R == 1 {
                a9
            } else {
                _mm256_add_epi32(_mm256_and_si256(ar, m16), a9)
            }
        };
        let dd = _mm256_srai_epi16::<2>(_mm256_add_epi16(bsum, _mm256_set1_epi16(2)));
        (an(asum_lo), an(asum_hi), dd)
    };
    let dd_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(dd));
    let dd_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(dd));
    let p_lo = _mm256_sub_epi32(an_lo, _mm256_madd_epi16(dd_lo, dd_lo));
    let p_hi = _mm256_sub_epi32(an_hi, _mm256_madd_epi16(dd_hi, dd_hi));
    let (pc_lo, pc_hi) = if BD == 8 {
        (_mm256_min_epi32(p_lo, pmax), _mm256_min_epi32(p_hi, pmax))
    } else {
        (
            _mm256_min_epi32(_mm256_max_epi32(p_lo, zero), pmax),
            _mm256_min_epi32(_mm256_max_epi32(p_hi, zero), pmax),
        )
    };
    (pc_lo, pc_hi, dd_lo, dd_hi)
}

/// Computes `b2` (low and high 8 `i32`s) directly in `i32` lanes via `vpmaddwd`
/// without `vpmulld`.
#[inline]
#[target_feature(enable = "avx2")]
fn compute_b2_16<const BD: u32, const R: usize>(
    x_lo: __m256i,
    x_hi: __m256i,
    bsum: __m256i,
    dd_lo: __m256i,
    dd_hi: __m256i,
) -> (__m256i, __m256i) {
    let (b_lo, b_hi) = if BD == 8 {
        (dd_lo, dd_hi)
    } else {
        (
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(bsum)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(bsum)),
        )
    };
    if R == 1 {
        const { assert!(one_over_n(1) == 91 * 5) };
        let c91 = _mm256_set1_epi32(91);
        let x91_lo = _mm256_madd_epi16(x_lo, c91);
        let x91_hi = _mm256_madd_epi16(x_hi, c91);
        let rnd = _mm256_set1_epi32(1 << (SGRPROJ_RECIP_BITS - 1));
        if BD == 8 {
            // bsum * 5 <= 9 * 255 * 5 = 11475 fits signed i16; x91 * b5 <= 2.66e8 fits i32.
            let b5_lo = _mm256_add_epi32(b_lo, _mm256_slli_epi32::<2>(b_lo));
            let b5_hi = _mm256_add_epi32(b_hi, _mm256_slli_epi32::<2>(b_hi));
            (
                _mm256_srli_epi32::<12>(_mm256_add_epi32(_mm256_madd_epi16(x91_lo, b5_lo), rnd)),
                _mm256_srli_epi32::<12>(_mm256_add_epi32(_mm256_madd_epi16(x91_hi, b5_hi), rnd)),
            )
        } else {
            let p_lo = _mm256_madd_epi16(x91_lo, b_lo);
            let p_hi = _mm256_madd_epi16(x91_hi, b_hi);
            (
                _mm256_srli_epi32::<12>(_mm256_add_epi32(
                    _mm256_add_epi32(p_lo, _mm256_slli_epi32::<2>(p_lo)),
                    rnd,
                )),
                _mm256_srli_epi32::<12>(_mm256_add_epi32(
                    _mm256_add_epi32(p_hi, _mm256_slli_epi32::<2>(p_hi)),
                    rnd,
                )),
            )
        }
    } else {
        const { assert!(one_over_n(2) == 41 * 4) };
        let c41 = _mm256_set1_epi32(41);
        let x41_lo = _mm256_madd_epi16(x_lo, c41);
        let x41_hi = _mm256_madd_epi16(x_hi, c41);
        let rnd = _mm256_set1_epi32(1 << (SGRPROJ_RECIP_BITS - 3));
        (
            _mm256_srli_epi32::<10>(_mm256_add_epi32(_mm256_madd_epi16(x41_lo, b_lo), rnd)),
            _mm256_srli_epi32::<10>(_mm256_add_epi32(_mm256_madd_epi16(x41_hi, b_hi), rnd)),
        )
    }
}

/// Scalar tail for the remaining columns `start..w + 2` when caller slices are
/// shorter than `(w + 2).next_multiple_of(16)`.
#[inline(never)]
fn ab_tail_scalar<const BD: u32, const R: usize>(
    sums: &[i16],
    sqs: &[i32],
    start: usize,
    w: usize,
    s: u32,
    out_a: &mut [i16],
    out_b: &mut [i32],
) {
    let n = ((2 * R + 1) * (2 * R + 1)) as u32;
    let d = 2 * R + 1;
    let oon = one_over_n(R) as u64;
    let end = (w + 2).min(out_a.len()).min(out_b.len());
    for j in start..end {
        let Some(sw) = sums.get(j..j + d) else {
            break;
        };
        let Some(qw) = sqs.get(j..j + d) else {
            break;
        };
        let bsum: u32 = sw.iter().map(|&v| v as u32).sum();
        let asum: u32 = qw.iter().map(|&v| v as u32).sum();
        let (a, dd) = if BD == 8 { (asum, bsum) } else { ((asum + 8) >> 4, (bsum + 2) >> 2) };
        let p = (a * n).saturating_sub(dd * dd);
        let z = (p as u64 * s as u64 + (1 << (SGRPROJ_MTABLE_BITS - 1))) >> SGRPROJ_MTABLE_BITS;
        let x = (1 << SGRPROJ_SGR_BITS) - SGR_A2[z.min(255) as usize];
        let b2 = ((x as u64 * bsum as u64 * oon + (1 << (SGRPROJ_RECIP_BITS - 1)))
            >> SGRPROJ_RECIP_BITS) as i32;
        out_a[j] = x as i16;
        out_b[j] = b2;
    }
}

/// One FMA Newton-Raphson step computing `x = 256 - SGR_A2[z]` for 8 `i32`
/// lanes from clamped `pc` in `[0, pmax]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn x_from_pc_nr(pc: __m256i, sv: __m256i) -> __m256i {
    let d = _mm256_srli_epi32::<20>(_mm256_add_epi32(
        _mm256_mullo_epi32(pc, sv),
        _mm256_set1_epi32(3 << 19),
    ));
    let df = _mm256_cvtepi32_ps(_mm256_add_epi32(
        d,
        _mm256_and_si256(d, _mm256_set1_epi32(256)),
    ));
    let r0 = _mm256_castsi256_ps(_mm256_sub_epi32(
        _mm256_set1_epi32(RECIP_BIAS as i32),
        _mm256_castps_si256(df),
    ));
    let q = _mm256_fmadd_ps(
        r0,
        _mm256_fnmadd_ps(df, r0, _mm256_set1_ps(32.0)),
        _mm256_set1_ps(MAGIC),
    );
    _mm256_sub_epi32(
        _mm256_castps_si256(q),
        _mm256_set1_epi32(MAGIC.to_bits() as i32),
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn ab_avx2_chunks<const BD: u32, const R: usize>(
    sums_s: &[i16],
    sqs_s: &[i32],
    s: u32,
    oa_s: &mut [i16],
    ob_s: &mut [i32],
) {
    let pmax = _mm256_set1_epi32(pmax_for(s));
    let sv = _mm256_set1_epi32(s as i32);
    let zero = _mm256_setzero_si256();
    let (oa_chunks, _) = oa_s.as_chunks_mut::<16>();
    let (ob_chunks, _) = ob_s.as_chunks_mut::<16>();
    for (k, (oa, ob)) in oa_chunks.iter_mut().zip(ob_chunks.iter_mut()).enumerate() {
        let j = k * 16;
        let (Some(sum_w), Some(sq_w)) = (
            sums_s.get(j..).and_then(|r| r.first_chunk::<20>()),
            sqs_s.get(j..).and_then(|r| r.first_chunk::<20>()),
        ) else {
            break;
        };
        let (bsum, asum_lo, asum_hi) = hsums_16::<R>(sum_w, sq_w);
        let (pc_lo, pc_hi, dd_lo, dd_hi) =
            clamped_p_16::<BD, R>(bsum, asum_lo, asum_hi, pmax, zero);
        let x_lo = x_from_pc_nr(pc_lo, sv);
        let x_hi = x_from_pc_nr(pc_hi, sv);
        let x16 = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(x_lo, x_hi));
        _mm256_storeu_si256(oa, x16);
        let (b_lo, b_hi) = compute_b2_16::<BD, R>(x_lo, x_hi, bsum, dd_lo, dd_hi);
        let (ob_lo, ob_hi) = ob.split_at_mut(8);
        if let (Some(lo), Some(hi)) = (ob_lo.first_chunk_mut::<8>(), ob_hi.first_chunk_mut::<8>()) {
            _mm256_storeu_si256(lo, b_lo);
            _mm256_storeu_si256(hi, b_hi);
        }
    }
}

/// AVX2+FMA `ab_from_vsum` for 8 and 10-bit.
#[simd_entry]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
fn ab_avx2_entry<const BD: u32, const R: usize>(
    sums: &[i16],
    sqs: &[i32],
    w: usize,
    s: u32,
    out_a: &mut [i16],
    out_b: &mut [i32],
    _token: impl SimdToken,
) {
    const { assert!((BD == 8 || BD == 10) && (R == 1 || R == 2)) };
    if w > LR_MAX_W || s == 0 {
        return;
    }
    let end_padded = (w + 2).next_multiple_of(16);
    if let (Some(sums_s), Some(sqs_s), Some(oa_s), Some(ob_s)) = (
        sums.get(..end_padded + 4),
        sqs.get(..end_padded + 4),
        out_a.get_mut(..end_padded),
        out_b.get_mut(..end_padded),
    ) {
        ab_avx2_chunks::<BD, R>(sums_s, sqs_s, s, oa_s, ob_s);
        return;
    }
    let avail = (w + 2)
        .min(out_a.len())
        .min(out_b.len())
        .min(sums.len().saturating_sub(4))
        .min(sqs.len().saturating_sub(4));
    let end_full = (avail / 16) * 16;
    if end_full > 0 {
        if let (Some(sums_s), Some(sqs_s), Some(oa_s), Some(ob_s)) = (
            sums.get(..end_full + 4),
            sqs.get(..end_full + 4),
            out_a.get_mut(..end_full),
            out_b.get_mut(..end_full),
        ) {
            ab_avx2_chunks::<BD, R>(sums_s, sqs_s, s, oa_s, ob_s);
        }
    }
    if end_full < w + 2 {
        ab_tail_scalar::<BD, R>(sums, sqs, end_full, w, s, out_a, out_b);
    }
}

/// Horizontal box sums and clamped `pc` for 8 columns of the 12-bit wide path.
#[inline]
#[target_feature(enable = "avx2")]
fn wide_bp_8<const R: usize>(
    sum_w: &[u16; 12],
    sq_w: &[i32; 12],
    pmax: __m256i,
    zero: __m256i,
) -> (__m256i, __m256i) {
    let (bsum, asum) = if R == 1 {
        // Each vertical 3-row sum <= 3 * 4095 = 12285, so 3-way sum <= 36855 fits u16.
        let s16 = _mm_add_epi16(
            _mm_add_epi16(ldu16_8_xmm(sum_w, 0), ldu16_8_xmm(sum_w, 1)),
            ldu16_8_xmm(sum_w, 2),
        );
        (
            _mm256_cvtepu16_epi32(s16),
            _mm256_add_epi32(
                _mm256_add_epi32(ld8_12(sq_w, 0), ld8_12(sq_w, 1)),
                ld8_12(sq_w, 2),
            ),
        )
    } else {
        // Each vertical 5-row sum <= 5 * 4095 = 20475, so pairs <= 40950 fit u16.
        let s01 = _mm_add_epi16(ldu16_8_xmm(sum_w, 0), ldu16_8_xmm(sum_w, 1));
        let s23 = _mm_add_epi16(ldu16_8_xmm(sum_w, 2), ldu16_8_xmm(sum_w, 3));
        (
            _mm256_add_epi32(
                _mm256_add_epi32(_mm256_cvtepu16_epi32(s01), _mm256_cvtepu16_epi32(s23)),
                _mm256_cvtepu16_epi32(ldu16_8_xmm(sum_w, 4)),
            ),
            _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_add_epi32(ld8_12(sq_w, 0), ld8_12(sq_w, 1)),
                    _mm256_add_epi32(ld8_12(sq_w, 2), ld8_12(sq_w, 3)),
                ),
                ld8_12(sq_w, 4),
            ),
        )
    };
    let a = _mm256_srli_epi32::<8>(_mm256_add_epi32(asum, _mm256_set1_epi32(128)));
    let d = _mm256_srli_epi32::<4>(_mm256_add_epi32(bsum, _mm256_set1_epi32(8)));
    let an = if R == 1 {
        _mm256_add_epi32(_mm256_slli_epi32::<3>(a), a)
    } else {
        _mm256_add_epi32(
            _mm256_add_epi32(_mm256_slli_epi32::<4>(a), _mm256_slli_epi32::<3>(a)),
            a,
        )
    };
    let p = _mm256_sub_epi32(an, _mm256_madd_epi16(d, d));
    (bsum, _mm256_min_epi32(_mm256_max_epi32(p, zero), pmax))
}

/// 12-bit `b2` using one `vpmaddwd` + one `vpmulld` (instead of two `vpmulld`s).
#[inline]
#[target_feature(enable = "avx2")]
fn wide_b2_8<const R: usize>(x32: __m256i, bsum: __m256i) -> __m256i {
    if R == 1 {
        const { assert!(one_over_n(1) == 91 * 5) };
        let x91 = _mm256_madd_epi16(x32, _mm256_set1_epi32(91));
        let p = _mm256_mullo_epi32(x91, bsum);
        _mm256_srli_epi32::<12>(_mm256_add_epi32(
            _mm256_add_epi32(p, _mm256_slli_epi32::<2>(p)),
            _mm256_set1_epi32(1 << (SGRPROJ_RECIP_BITS - 1)),
        ))
    } else {
        const { assert!(one_over_n(2) == 41 * 4) };
        let x41 = _mm256_madd_epi16(x32, _mm256_set1_epi32(41));
        let p = _mm256_mullo_epi32(x41, bsum);
        _mm256_srli_epi32::<10>(_mm256_add_epi32(
            p,
            _mm256_set1_epi32(1 << (SGRPROJ_RECIP_BITS - 3)),
        ))
    }
}

/// AVX2+FMA `ab_from_vsum_w` for 12-bit.
#[simd_entry]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn ab_w_avx2_entry<const R: usize>(
    sums: &[u16],
    sqs: &[i32],
    w: usize,
    s: u32,
    bd: u32,
    out_a: &mut [i16],
    out_b: &mut [i32],
    _token: impl SimdToken,
) {
    const { assert!(R == 1 || R == 2) };
    debug_assert_eq!(bd, 12);
    if w > LR_MAX_W || s == 0 || bd != 12 {
        return;
    }
    let end = (w + 2).next_multiple_of(8);
    let (Some(sums_s), Some(sqs_s), Some(oa_s), Some(ob_s)) = (
        sums.get(..end + 4),
        sqs.get(..end + 4),
        out_a.get_mut(..end),
        out_b.get_mut(..end),
    ) else {
        return;
    };
    let pmax = _mm256_set1_epi32(pmax_for(s));
    let sv = _mm256_set1_epi32(s as i32);
    let zero = _mm256_setzero_si256();
    let (oa_chunks, _) = oa_s.as_chunks_mut::<8>();
    let (ob_chunks, _) = ob_s.as_chunks_mut::<8>();
    for (k, (oa, ob)) in oa_chunks.iter_mut().zip(ob_chunks.iter_mut()).enumerate() {
        let j = k * 8;
        let (Some(sum_w), Some(sq_w)) = (
            sums_s.get(j..).and_then(|r| r.first_chunk::<12>()),
            sqs_s.get(j..).and_then(|r| r.first_chunk::<12>()),
        ) else {
            break;
        };
        let (bsum, pc) = wide_bp_8::<R>(sum_w, sq_w, pmax, zero);
        let x32 = x_from_pc_nr(pc, sv);
        let x16 = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(x32, x32));
        _mm_storeu_si128(oa, _mm256_castsi256_si128(x16));
        _mm256_storeu_si256(ob, wide_b2_8::<R>(x32, bsum));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::av1::dsp::lr::SGR_SCALE;
    use crate::decoder::av1::pixel::round2;

    fn scalar_ab(
        sums: &[i32],
        sqs: &[i32],
        w: usize,
        s: u32,
        bd: u32,
        r: usize,
    ) -> (Vec<i16>, Vec<i32>) {
        let d = 2 * r + 1;
        let n = (d * d) as u32;
        let oon = one_over_n(r) as i64;
        let cols = w + 2;
        let mut a = vec![0i16; cols];
        let mut b = vec![0i32; cols];
        for j in 0..cols {
            let bsum: i32 = sums[j..j + d].iter().sum();
            let asum: i32 = sqs[j..j + d].iter().sum();
            let (asum_r, bsum_r) = if bd == 8 {
                (asum, bsum)
            } else {
                (round2(asum, 2 * (bd - 8)), round2(bsum, bd - 8))
            };
            let p = (asum_r * n as i32 - bsum_r * bsum_r).max(0) as u32;
            let z = ((p * s + (1 << (SGRPROJ_MTABLE_BITS - 1))) >> SGRPROJ_MTABLE_BITS).min(255)
                as usize;
            let x = 256 - SGR_A2[z] as i32;
            a[j] = x as i16;
            b[j] = ((x as i64 * bsum as i64 * oon + (1 << (SGRPROJ_RECIP_BITS - 1)))
                >> SGRPROJ_RECIP_BITS) as i32;
        }
        (a, b)
    }

    #[simd_entry]
    #[target_feature(enable = "avx2,fma")]
    fn eval_x_nr_8(pcs: &[i32; 8], s: u32, _token: impl SimdToken) -> [i32; 8] {
        let pc = _mm256_loadu_si256(pcs);
        let sv = _mm256_set1_epi32(s as i32);
        let x = x_from_pc_nr(pc, sv);
        let mut out = [0i32; 8];
        _mm256_storeu_si256(&mut out, x);
        out
    }

    #[test]
    fn nr_reciprocal_exact_all_z() {
        let Some(token) = Avx2Token::try_new() else {
            return;
        };
        for &[s0, s1] in &SGR_SCALE {
            for s in [s0, s1] {
                if s == 0 {
                    continue;
                }
                let pmax = pmax_for(s);
                let mut z = 0u32;
                while z <= 255 {
                    let mut pcs = [0i32; 8];
                    let mut want = [0i32; 8];
                    for k in 0..8 {
                        let zk = (z as usize + k).min(255);
                        let p = if zk == 0 {
                            0
                        } else {
                            let num =
                                (zk << SGRPROJ_MTABLE_BITS) - (1 << (SGRPROJ_MTABLE_BITS - 1));
                            num.div_ceil(s as usize).min(pmax as usize) as i32
                        };
                        pcs[k] = p;
                        let chk = ((p as u32 * s + (1 << (SGRPROJ_MTABLE_BITS - 1)))
                            >> SGRPROJ_MTABLE_BITS)
                            .min(255) as usize;
                        want[k] = 256 - SGR_A2[chk] as i32;
                    }
                    let got = eval_x_nr_8(&pcs, s, token);
                    assert_eq!(got, want, "s={s} z={z} pcs={pcs:?}");
                    z += 8;
                }
            }
        }
    }

    #[test]
    fn ab_kernels_match_scalar_extremes() {
        let Some(token) = Avx2Token::try_new() else {
            return;
        };
        let ab = Avx2Ab(token);
        let len = LR_MAX_W + 32;
        for bd in [8u32, 10, 12] {
            let max_px = (1i32 << bd) - 1;
            for r in [1usize, 2] {
                let d = (2 * r + 1) as i32;
                let pat_cycle = (
                    (0..len)
                        .map(|k| match k % 4 {
                            0 => d * max_px,
                            1 => 0,
                            2 => d * (max_px / 2),
                            _ => d * ((k as i32 * 37) & max_px),
                        })
                        .collect::<Vec<_>>(),
                    (0..len)
                        .map(|k| match k % 4 {
                            0 => d * max_px * max_px,
                            1 => 0,
                            2 => d * (max_px / 2) * (max_px / 2),
                            _ => {
                                let v = (k as i32 * 37) & max_px;
                                d * v * v
                            }
                        })
                        .collect::<Vec<_>>(),
                );
                let pat_const = (vec![d * max_px; len], vec![d * max_px * max_px; len]);
                for (sums_v, sqs_v) in [&pat_cycle, &pat_const] {
                    for &[s0, s1] in &SGR_SCALE {
                        let s = if r == 2 { s0 } else { s1 };
                        if s == 0 {
                            continue;
                        }
                        for w in [1usize, 13, 16, 17, LR_MAX_W] {
                            let (want_a, want_b) = scalar_ab(sums_v, sqs_v, w, s, bd, r);
                            let slice_lens: &[usize] =
                                if bd == 12 { &[len] } else { &[len, w + 6] };
                            for &slen in slice_lens {
                                let mut out_a = vec![-1i16; slen];
                                let mut out_b = vec![-1i32; slen];
                                if bd == 12 {
                                    let sums_u16: Vec<u16> =
                                        sums_v[..slen].iter().map(|&v| v as u16).collect();
                                    match r {
                                        1 => ab.ab_w::<1>(
                                            &sums_u16,
                                            &sqs_v[..slen],
                                            w,
                                            s,
                                            bd,
                                            &mut out_a,
                                            &mut out_b,
                                        ),
                                        _ => ab.ab_w::<2>(
                                            &sums_u16,
                                            &sqs_v[..slen],
                                            w,
                                            s,
                                            bd,
                                            &mut out_a,
                                            &mut out_b,
                                        ),
                                    }
                                } else {
                                    let sums_i16: Vec<i16> =
                                        sums_v[..slen].iter().map(|&v| v as i16).collect();
                                    match (bd, r) {
                                        (8, 1) => ab.ab::<8, 1>(
                                            &sums_i16,
                                            &sqs_v[..slen],
                                            w,
                                            s,
                                            &mut out_a,
                                            &mut out_b,
                                        ),
                                        (8, _) => ab.ab::<8, 2>(
                                            &sums_i16,
                                            &sqs_v[..slen],
                                            w,
                                            s,
                                            &mut out_a,
                                            &mut out_b,
                                        ),
                                        (_, 1) => ab.ab::<10, 1>(
                                            &sums_i16,
                                            &sqs_v[..slen],
                                            w,
                                            s,
                                            &mut out_a,
                                            &mut out_b,
                                        ),
                                        _ => ab.ab::<10, 2>(
                                            &sums_i16,
                                            &sqs_v[..slen],
                                            w,
                                            s,
                                            &mut out_a,
                                            &mut out_b,
                                        ),
                                    }
                                }
                                assert_eq!(
                                    out_a[..w + 2],
                                    want_a[..w + 2],
                                    "a bd={bd} r={r} s={s} w={w} slen={slen}"
                                );
                                assert_eq!(
                                    out_b[..w + 2],
                                    want_b[..w + 2],
                                    "b bd={bd} r={r} s={s} w={w} slen={slen}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
