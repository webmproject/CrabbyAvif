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

//! AVX2+FMA kernels for loop restoration (Wiener and self guided filters).
//!
//! 8 and 10-bit Wiener run the `std::simd` kernels compiled for AVX2
//! (`simd::lr::avx2`); 12-bit Wiener uses a dedicated AVX2 column-strip kernel
//! ([`wiener12`]) that keeps intermediates in registers and cuts kernel time by
//! ~2x over AVX2 `std::simd`. Self guided filtering runs the AVX2 `std::simd`
//! box-sum/weighting/finish drivers paired with dedicated AVX2+FMA `A`/`B` row
//! kernels ([`sgr_ab`]) using FMA Newton-Raphson reciprocals and `vpmulld`-free
//! `b2` arithmetic on 8 and 10-bit.
//!
//! The AVX2 kernels are also used at [`Tier::Avx512`]: on Ice Lake-SP, 512-bit
//! versions of these kernels were faster in isolation but made whole decodes
//! about 4% slower because 512-bit instructions lower the clock speed of the
//! rest of the decoder.

mod sgr_ab;
mod wiener12;

use simd_tokens::{simd_entry, Avx2Token, SimdToken};

use super::Tier;
use crate::decoder::av1::dsp::lr::{LR_BORDER, LR_MAX_H, LR_MAX_W};
use crate::decoder::av1::dsp::{simd, Dsp};

/// Installs the 8-bit kernels of `tier` into `dsp`.
pub(super) fn init_u8(dsp: &mut Dsp<u8>, tier: Tier) {
    if tier.avx2().is_some() {
        dsp.wiener = wiener_u8_avx2;
        dsp.sgr = sgr_u8_avx2;
        dsp.sgr_units = sgr_units_u8_avx2;
    }
}

/// Installs the kernels of `tier` for bit depth `bd` (10 or 12) into `dsp`.
pub(super) fn init_u16(dsp: &mut Dsp<u16>, bd: u32, tier: Tier) {
    if tier.avx2().is_none() {
        return;
    }
    match bd {
        10 => {
            dsp.wiener = wiener_u16_10_avx2;
            dsp.sgr = sgr_u16_10_avx2;
            dsp.sgr_units = sgr_units_u16_10_avx2;
        }
        12 => {
            dsp.wiener = wiener_u16_12_avx2;
            dsp.sgr = sgr_u16_12_avx2;
            dsp.sgr_units = sgr_units_u16_12_avx2;
        }
        _ => {}
    }
}

/// Whether the arguments satisfy the buffer contract of
/// [`crate::decoder::av1::dsp::lr::wiener_filter`].
fn valid_rect<T>(dst: &[T], dst_stride: usize, src: &[&[T]], w: usize, h: usize) -> bool {
    (1..=LR_MAX_W).contains(&w)
        && (1..=LR_MAX_H).contains(&h)
        && dst_stride >= w
        && src.len() >= h + 2 * LR_BORDER
        && src[..h + 2 * LR_BORDER]
            .iter()
            .all(|r| r.len() >= w + 2 * LR_BORDER)
        && (h - 1)
            .checked_mul(dst_stride)
            .and_then(|o| o.checked_add(w))
            .is_some_and(|need| dst.len() >= need)
}

/// `N` samples of `row` starting at `c0`: a reference into `row` when they
/// are all in bounds, otherwise a copy in `tmp` padded with zeros.
#[inline(always)]
fn row_chunk<'a, T: Copy + Default, const N: usize>(
    row: &'a [T],
    c0: usize,
    tmp: &'a mut [T; N],
) -> &'a [T; N] {
    let rest: &[T] = match row.get(c0..) {
        Some(rest) => rest,
        None => &[],
    };
    match rest.first_chunk::<N>() {
        Some(chunk) => chunk,
        None => {
            tmp.fill(T::default());
            tmp[..rest.len()].copy_from_slice(rest);
            tmp
        }
    }
}

fn wiener_u8_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[&[u8]],
    w: usize,
    h: usize,
    coeffs: &[[i32; 3]; 2],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) => {
            simd::lr::avx2::wiener_filter::<u8, 8>(dst, dst_stride, src, w, h, coeffs, token)
        }
        None => simd::lr::wiener_filter_bd::<u8, 8>(dst, dst_stride, src, w, h, coeffs, bd),
    }
}

fn wiener_u16_10_avx2(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    coeffs: &[[i32; 3]; 2],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) => {
            simd::lr::avx2::wiener_filter::<u16, 10>(dst, dst_stride, src, w, h, coeffs, token)
        }
        None => simd::lr::wiener_filter_bd::<u16, 10>(dst, dst_stride, src, w, h, coeffs, bd),
    }
}

fn wiener_u16_12_avx2(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    coeffs: &[[i32; 3]; 2],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) if bd == 12 && valid_rect(dst, dst_stride, src, w, h) => {
            wiener_u16_12_avx2_entry(dst, dst_stride, src, w, h, coeffs, token)
        }
        _ => simd::lr::wiener_filter_bd::<u16, 12>(dst, dst_stride, src, w, h, coeffs, bd),
    }
}

#[simd_entry]
#[target_feature(enable = "avx2")]
fn wiener_u16_12_avx2_entry(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    coeffs: &[[i32; 3]; 2],
    _token: impl SimdToken,
) {
    wiener12::wiener_u16_12(dst, dst_stride, src, w, h, coeffs)
}

#[allow(clippy::too_many_arguments)]
fn sgr_u8_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[&[u8]],
    w: usize,
    h: usize,
    set: usize,
    xqd: [i32; 2],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) => simd::lr::avx2::sgr_filter_units_with::<u8, 8, _>(
            dst,
            dst_stride,
            src,
            w,
            h,
            set,
            &[(w, xqd)],
            sgr_ab::Avx2Ab(token),
            token,
        ),
        None => simd::lr::sgr_filter_bd::<u8, 8>(dst, dst_stride, src, w, h, set, xqd, bd),
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_units_u8_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[&[u8]],
    w: usize,
    h: usize,
    set: usize,
    units: &[(usize, [i32; 2])],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) => simd::lr::avx2::sgr_filter_units_with::<u8, 8, _>(
            dst,
            dst_stride,
            src,
            w,
            h,
            set,
            units,
            sgr_ab::Avx2Ab(token),
            token,
        ),
        None => simd::lr::sgr_filter_units::<u8>(dst, dst_stride, src, w, h, set, units, bd),
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_u16_10_avx2(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    set: usize,
    xqd: [i32; 2],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) => simd::lr::avx2::sgr_filter_units_with::<u16, 10, _>(
            dst,
            dst_stride,
            src,
            w,
            h,
            set,
            &[(w, xqd)],
            sgr_ab::Avx2Ab(token),
            token,
        ),
        None => simd::lr::sgr_filter_bd::<u16, 10>(dst, dst_stride, src, w, h, set, xqd, bd),
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_units_u16_10_avx2(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    set: usize,
    units: &[(usize, [i32; 2])],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) => simd::lr::avx2::sgr_filter_units_with::<u16, 10, _>(
            dst,
            dst_stride,
            src,
            w,
            h,
            set,
            units,
            sgr_ab::Avx2Ab(token),
            token,
        ),
        None => simd::lr::sgr_filter_units::<u16>(dst, dst_stride, src, w, h, set, units, bd),
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_u16_12_avx2(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    set: usize,
    xqd: [i32; 2],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) if bd == 12 => simd::lr::avx2::sgr_filter_units_w_with::<u16, _>(
            dst,
            dst_stride,
            src,
            w,
            h,
            set,
            &[(w, xqd)],
            bd,
            sgr_ab::Avx2Ab(token),
            token,
        ),
        _ => simd::lr::sgr_filter_bd::<u16, 12>(dst, dst_stride, src, w, h, set, xqd, bd),
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_units_u16_12_avx2(
    dst: &mut [u16],
    dst_stride: usize,
    src: &[&[u16]],
    w: usize,
    h: usize,
    set: usize,
    units: &[(usize, [i32; 2])],
    bd: u32,
) {
    match Avx2Token::try_new() {
        Some(token) if bd == 12 => simd::lr::avx2::sgr_filter_units_w_with::<u16, _>(
            dst,
            dst_stride,
            src,
            w,
            h,
            set,
            units,
            bd,
            sgr_ab::Avx2Ab(token),
            token,
        ),
        _ => simd::lr::sgr_filter_units::<u16>(dst, dst_stride, src, w, h, set, units, bd),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::av1::dsp::lr::{
        self as portable, LR_SRC_SLACK, SGRPROJ_PRJ_BITS, SGRPROJ_XQD_MAX, SGRPROJ_XQD_MIN,
        SGR_PARAMS, WIENER_TAPS_MAX, WIENER_TAPS_MIN,
    };
    use crate::decoder::av1::dsp::{x86, SgrFn, SgrUnitsFn, WienerFn};
    use crate::decoder::av1::pixel::Pixel;

    /// Small deterministic PRNG (xorshift64*).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
    }

    fn make_src<T: Pixel>(rng: &mut Rng, len: usize, bd: u32) -> Vec<T> {
        let max = (1i64 << bd) - 1;
        let mode = rng.range(0, 3);
        let base = rng.range(0, max);
        let amp = rng.range(0, 64);
        (0..len)
            .map(|_| {
                let v = match mode {
                    0 => rng.range(0, max),
                    1 => [0, max][rng.range(0, 1) as usize],
                    2 => (base + rng.range(-amp, amp)).clamp(0, max),
                    _ => [0, max, base][rng.range(0, 2) as usize],
                };
                T::from_i32(v as i32)
            })
            .collect()
    }

    fn sizes(rng: &mut Rng, n_random: usize) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (1..=72).map(|w| (w, rng.range(1, 6) as usize)).collect();
        for w in [
            LR_MAX_W - 33,
            LR_MAX_W - 31,
            LR_MAX_W - 17,
            LR_MAX_W - 1,
            LR_MAX_W,
        ] {
            v.push((w, rng.range(1, 3) as usize));
        }
        v.push((LR_MAX_W, LR_MAX_H));
        v.push((1, LR_MAX_H));
        for _ in 0..n_random {
            v.push((
                rng.range(1, LR_MAX_W as i64) as usize,
                rng.range(1, LR_MAX_H as i64) as usize,
            ));
        }
        v
    }

    fn compare<T: Pixel>(
        rng: &mut Rng,
        bd: u32,
        n_random: usize,
        what: &str,
        f: &dyn Fn(bool, &mut [T], usize, &[&[T]], usize, usize),
    ) {
        for (w, h) in sizes(rng, n_random) {
            let stride = w + 2 * LR_BORDER + rng.range(0, 5) as usize;
            let slack = [0, LR_SRC_SLACK][rng.range(0, 1) as usize];
            let len = stride * (h + 2 * LR_BORDER - 1) + w + 2 * LR_BORDER + slack;
            let src = make_src::<T>(rng, len, bd);
            let rows: Vec<&[T]> = (0..h + 2 * LR_BORDER)
                .map(|r| &src[r * stride..(r * stride + w + 2 * LR_BORDER + slack).min(len)])
                .collect();
            let dst_stride = w + rng.range(0, 3) as usize;
            let dst_len = dst_stride * (h - 1) + w;
            let fill = T::from_i32(rng.range(0, (1 << bd) - 1) as i32);
            let mut got = vec![fill; dst_len];
            let mut want = vec![fill; dst_len];
            assert!(
                valid_rect(&got, dst_stride, &rows, w, h),
                "{what} bd={bd} {w}x{h}"
            );
            f(true, &mut got, dst_stride, &rows, w, h);
            f(false, &mut want, dst_stride, &rows, w, h);
            assert!(got == want, "{what} bd={bd} {w}x{h}");
        }
    }

    fn tier_supported(tier: Tier) -> bool {
        match tier {
            Tier::Avx512 => tier.avx512().is_some(),
            _ => tier.avx2().is_some(),
        }
    }

    fn wiener_of<T: Pixel>(bd: u32, tier: Tier) -> Option<WienerFn<T>> {
        if !tier_supported(tier) {
            return None;
        }
        let base = Dsp::<T>::simd(bd);
        let mut dsp = base;
        x86::init(&mut dsp, bd, tier);
        assert!(!std::ptr::fn_addr_eq(dsp.wiener, base.wiener));
        Some(dsp.wiener)
    }

    fn sgr_of<T: Pixel>(bd: u32, tier: Tier) -> Option<(SgrFn<T>, SgrUnitsFn<T>)> {
        if !tier_supported(tier) {
            return None;
        }
        let base = Dsp::<T>::simd(bd);
        let mut dsp = base;
        x86::init(&mut dsp, bd, tier);
        assert!(!std::ptr::fn_addr_eq(dsp.sgr, base.sgr));
        assert!(!std::ptr::fn_addr_eq(dsp.sgr_units, base.sgr_units));
        Some((dsp.sgr, dsp.sgr_units))
    }

    fn random_taps(rng: &mut Rng, iter: usize) -> [[i32; 3]; 2] {
        let mut coeffs = [[0i32; 3]; 2];
        for c in coeffs.iter_mut() {
            for (k, t) in c.iter_mut().enumerate() {
                *t = match rng.range(0, 3) {
                    0 => WIENER_TAPS_MIN[k],
                    1 => WIENER_TAPS_MAX[k],
                    _ => rng.range(WIENER_TAPS_MIN[k] as i64, WIENER_TAPS_MAX[k] as i64) as i32,
                };
            }
            if rng.range(0, 3) == 0 {
                c[0] = 0;
            }
        }
        if iter < 4 {
            coeffs[0][0] = if iter & 1 != 0 { 0 } else { coeffs[0][0] };
            coeffs[1][0] = if iter & 2 != 0 { 0 } else { coeffs[1][0] };
        }
        coeffs
    }

    fn random_xqd(rng: &mut Rng, set: usize) -> [i32; 2] {
        let mut xqd = [0i32; 2];
        for (k, x) in xqd.iter_mut().enumerate() {
            *x = match rng.range(0, 3) {
                0 => SGRPROJ_XQD_MIN[k],
                1 => SGRPROJ_XQD_MAX[k],
                _ => rng.range(SGRPROJ_XQD_MIN[k] as i64, SGRPROJ_XQD_MAX[k] as i64) as i32,
            };
        }
        if SGR_PARAMS[set][0] == 0 {
            xqd[0] = 0;
        }
        if SGR_PARAMS[set][2] == 0 {
            xqd[1] = (1 << SGRPROJ_PRJ_BITS) - xqd[0];
        }
        xqd
    }

    fn run_wiener<T: Pixel>(bd: u32, tier: Tier, seed: u64) {
        let Some(kernel) = wiener_of::<T>(bd, tier) else {
            return;
        };
        let mut rng = Rng(seed);
        for iter in 0..16 {
            let coeffs = random_taps(&mut rng, iter);
            let what = format!("wiener {tier:?} {coeffs:?}");
            compare::<T>(&mut rng, bd, 8, &what, &|test, d, ds, s, w, h| {
                if test {
                    kernel(d, ds, s, w, h, &coeffs, bd)
                } else {
                    portable::wiener_filter(d, ds, s, w, h, &coeffs, bd)
                }
            });
        }
    }

    #[test]
    fn wiener_matches_portable() {
        for tier in [Tier::Avx2, Tier::Avx512] {
            run_wiener::<u8>(8, tier, 0x1111_5678_9abc_def1);
            run_wiener::<u16>(10, tier, 0x2222_5678_9abc_def1);
            run_wiener::<u16>(12, tier, 0x3333_5678_9abc_def1);
        }
    }

    fn run_wiener_extreme<T: Pixel>(bd: u32, tier: Tier) {
        let Some(kernel) = wiener_of::<T>(bd, tier) else {
            return;
        };
        let mut rng = Rng(0x9999_5678_9abc_def1);
        let (w, h) = (80, 8);
        let stride = w + 2 * LR_BORDER;
        let max = (1i32 << bd) - 1;
        for k in 0..64 {
            let pick = |i: usize| {
                if k >> i & 1 == 0 {
                    WIENER_TAPS_MIN[i % 3]
                } else {
                    WIENER_TAPS_MAX[i % 3]
                }
            };
            let base = [[pick(3), pick(4), pick(5)], [pick(0), pick(1), pick(2)]];
            // Also test c[0] == 0 on both filters so the 5-tap folded-rounding
            // paths run with extreme inner taps.
            for z in 0..4 {
                let mut coeffs = base;
                if z & 1 != 0 {
                    coeffs[0][0] = 0;
                }
                if z & 2 != 0 {
                    coeffs[1][0] = 0;
                }
                for mode in 0..3 {
                    let src: Vec<T> = (0..stride * (h + 2 * LR_BORDER))
                        .map(|_| {
                            let v = match mode {
                                0 => [0, max][rng.range(0, 1) as usize],
                                1 => [0, max, max / 2, 1, max - 1][rng.range(0, 4) as usize],
                                _ => rng.range(0, max as i64) as i32,
                            };
                            T::from_i32(v)
                        })
                        .collect();
                    let rows: Vec<&[T]> = src.chunks(stride).collect();
                    let mut got = vec![T::default(); w * h];
                    let mut want = vec![T::default(); w * h];
                    assert!(valid_rect(&got, w, &rows, w, h));
                    kernel(&mut got, w, &rows, w, h, &coeffs, bd);
                    portable::wiener_filter(&mut want, w, &rows, w, h, &coeffs, bd);
                    assert!(got == want, "{tier:?} bd={bd} {coeffs:?} mode={mode}");
                }
            }
        }
    }

    #[test]
    fn wiener_extreme_taps() {
        for tier in [Tier::Avx2, Tier::Avx512] {
            run_wiener_extreme::<u8>(8, tier);
            run_wiener_extreme::<u16>(10, tier);
            run_wiener_extreme::<u16>(12, tier);
        }
    }

    fn run_sgr<T: Pixel>(bd: u32, tier: Tier, seed: u64) {
        let Some((kernel, _)) = sgr_of::<T>(bd, tier) else {
            return;
        };
        let mut rng = Rng(seed);
        for set in 0..SGR_PARAMS.len() {
            for _ in 0..2 {
                let xqd = random_xqd(&mut rng, set);
                let what = format!("sgr {tier:?} set={set} xqd={xqd:?}");
                compare::<T>(&mut rng, bd, 4, &what, &|test, d, ds, s, w, h| {
                    if test {
                        kernel(d, ds, s, w, h, set, xqd, bd)
                    } else {
                        portable::sgr_filter(d, ds, s, w, h, set, xqd, bd)
                    }
                });
            }
        }
    }

    #[test]
    fn sgr_matches_portable() {
        for tier in [Tier::Avx2, Tier::Avx512] {
            run_sgr::<u8>(8, tier, 0x4444_5678_9abc_def1);
            run_sgr::<u16>(10, tier, 0x5555_5678_9abc_def1);
            run_sgr::<u16>(12, tier, 0x6666_5678_9abc_def1);
        }
    }

    fn run_sgr_extremes<T: Pixel>(bd: u32, tier: Tier) {
        let Some((kernel, _)) = sgr_of::<T>(bd, tier) else {
            return;
        };
        let (w, h) = (LR_MAX_W, 16);
        let stride = w + 2 * LR_BORDER;
        let rows = h + 2 * LR_BORDER;
        let max = (1 << bd) - 1;
        let patterns: [&dyn Fn(usize, usize) -> i32; 5] = [
            &|_, _| max,
            &|x, y| if (x + y) & 1 == 0 { 0 } else { max },
            &|x, _| if x & 1 == 0 { 0 } else { max },
            &|x, y| if (x / 3 + y / 2) & 1 == 0 { 0 } else { max },
            &|x, y| if (x / 2 + y / 3) & 1 == 0 { max / 2 } else { max },
        ];
        for pat in patterns {
            let src: Vec<T> = (0..stride * rows + LR_SRC_SLACK)
                .map(|k| T::from_i32(pat(k % stride, k / stride)))
                .collect();
            let src_rows: Vec<&[T]> = (0..rows)
                .map(|r| &src[r * stride..(r + 1) * stride + LR_SRC_SLACK])
                .collect();
            for set in 0..SGR_PARAMS.len() {
                for xqd in [[-96, 95], [31, -32], [0, 0], [-96, -32]] {
                    let mut got = vec![T::default(); w * h];
                    let mut want = vec![T::default(); w * h];
                    kernel(&mut got, w, &src_rows, w, h, set, xqd, bd);
                    portable::sgr_filter(&mut want, w, &src_rows, w, h, set, xqd, bd);
                    assert!(got == want, "{tier:?} bd={bd} set={set} xqd={xqd:?}");
                }
            }
        }
    }

    #[test]
    fn sgr_extremes() {
        for tier in [Tier::Avx2, Tier::Avx512] {
            run_sgr_extremes::<u8>(8, tier);
            run_sgr_extremes::<u16>(10, tier);
            run_sgr_extremes::<u16>(12, tier);
        }
    }

    fn run_sgr_units<T: Pixel>(bd: u32, tier: Tier, seed: u64) {
        let Some((_, kernel)) = sgr_of::<T>(bd, tier) else {
            return;
        };
        let mut rng = Rng(seed);
        for iter in 0..48 {
            let set = iter % SGR_PARAMS.len();
            let n = 1 + rng.range(0, 5) as usize;
            let unit = [16, 32, 64, 128][rng.range(0, 3) as usize];
            let mut units: Vec<(usize, [i32; 2])> =
                (0..n).map(|_| (unit, random_xqd(&mut rng, set))).collect();
            let last = rng.range(1, unit as i64 * 3 / 2) as usize;
            if let Some(u) = units.last_mut() {
                u.0 = last;
            }
            let w: usize = units.iter().map(|u| u.0).sum();
            if w > LR_MAX_W {
                continue;
            }
            let h = 1 + rng.range(0, 63) as usize;
            let stride = w + 2 * LR_BORDER;
            let src = make_src::<T>(&mut rng, stride * (h + 2 * LR_BORDER) + LR_SRC_SLACK, bd);
            let slack = [0, LR_SRC_SLACK][iter & 1];
            let rows: Vec<&[T]> = (0..h + 2 * LR_BORDER)
                .map(|r| &src[r * stride..(r + 1) * stride + slack])
                .collect();
            let mut got = vec![T::default(); w * h];
            let mut want = vec![T::default(); w * h];
            kernel(&mut got, w, &rows, w, h, set, &units, bd);
            let mut x = 0;
            for &(uw, xqd) in &units {
                let urows: Vec<&[T]> = rows.iter().map(|r| &r[x..]).collect();
                portable::sgr_filter(&mut want[x..], w, &urows, uw, h, set, xqd, bd);
                x += uw;
            }
            assert!(
                got == want,
                "{tier:?} bd={bd} set={set} units={units:?} h={h}"
            );
        }
    }

    #[test]
    fn sgr_units_match_per_unit() {
        for tier in [Tier::Avx2, Tier::Avx512] {
            run_sgr_units::<u8>(8, tier, 0x7777_5678_9abc_def1);
            run_sgr_units::<u16>(10, tier, 0x8888_5678_9abc_def1);
            run_sgr_units::<u16>(12, tier, 0x9999_5678_9abc_def1);
        }
    }

    /// Micro benchmark of the Wiener and self guided kernels on 64-row stripes
    /// of a 384-wide unit (std::simd vs AVX2).
    #[test]
    #[ignore]
    fn lr_x86_bench() {
        fn time(f: &mut dyn FnMut()) -> f64 {
            (0..7)
                .map(|_| {
                    let t = std::time::Instant::now();
                    for _ in 0..100 {
                        f();
                    }
                    t.elapsed().as_secs_f64() / 100.0
                })
                .fold(f64::MAX, f64::min)
        }
        fn run<T: Pixel>(bd: u32) {
            let (w, h) = (LR_MAX_W, 64);
            let stride = w + 2 * LR_BORDER;
            let mut rng = Rng(0x7777_1234);
            let src: Vec<T> = (0..stride * (h + 2 * LR_BORDER) + LR_SRC_SLACK)
                .map(|k| {
                    let (x, y) = ((k % stride) as i64, (k / stride) as i64);
                    let v = (x * 3 + y * 5) % (1 << bd) + rng.range(-8, 8);
                    T::from_i32(v.clamp(0, (1 << bd) - 1) as i32)
                })
                .collect();
            let rows: Vec<&[T]> = (0..h + 2 * LR_BORDER)
                .map(|r| &src[r * stride..(r + 1) * stride + LR_SRC_SLACK])
                .collect();
            let mut dst = vec![T::default(); w * h];
            for (name, coeffs) in [
                ("wiener7", [[3, -7, 15], [-4, -12, 30]]),
                ("wiener5", [[0, -7, 15], [0, -12, 30]]),
            ] {
                let mut line = format!("{bd}-bit {name}:");
                for tier in [Tier::Baseline, Tier::Avx2] {
                    let mut dsp = Dsp::<T>::simd(bd);
                    x86::init(&mut dsp, bd, tier);
                    let t = time(&mut || (dsp.wiener)(&mut dst, w, &rows, w, h, &coeffs, bd));
                    line += &format!(" {tier:?} {:.2} us", t * 1e6);
                }
                println!("{line}");
            }
            for (name, set) in [("sgr both", 0usize), ("sgr r1", 10), ("sgr r2", 14)] {
                let mut line = format!("{bd}-bit {name}:");
                for tier in [Tier::Baseline, Tier::Avx2] {
                    let mut dsp = Dsp::<T>::simd(bd);
                    x86::init(&mut dsp, bd, tier);
                    let t = time(&mut || (dsp.sgr)(&mut dst, w, &rows, w, h, set, [-32, 31], bd));
                    line += &format!(" {tier:?} {:.2} us", t * 1e6);
                }
                println!("{line}");
            }
            std::hint::black_box(&dst);
        }
        run::<u8>(8);
        run::<u16>(10);
        run::<u16>(12);
    }
}
