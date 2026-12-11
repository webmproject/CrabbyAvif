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

//! AVX2 and AVX-512 kernels for the intra prediction and chroma from luma.
//!
//! [`Dsp::predict_intra`] is replaced by one entry per pixel type and bit
//! depth. Blocks for which the `std::simd` predictor is as fast or faster
//! (DC, V, H, 4-wide 10-bit filter intra) go straight to it; the others
//! enter a `#[simd_entry]` AVX2 function that dispatches on the mode and
//! block size to the kernels of the submodules. The heavier kernels are
//! `#[inline(never)]` so that the common small blocks do not pay for a
//! large stack frame.
//!
//! * [`common`]: pixel type downcasts, loads and stores, row access and
//!   the 16-lane unit layout.
//! * [`nondir`]: smooth, smooth vertical / horizontal and paeth.
//! * [`dir`]: directional prediction with edge filter and upsampling.
//! * [`filter`]: recursive filter intra.
//! * [`small`]: directional prediction of blocks with `w + h <= 16` in
//!   registers.
//! * [`z2x`]: AVX-512 (256-bit registers) z2 prediction of larger blocks.
//!
//! The AVX-512 tier uses the AVX2 kernels, plus [`z2x`] for z2 blocks with
//! `w + h > 16` (`vpermw` / `vpermt2w` lookups on 256-bit registers; no
//! 512-bit instructions, which lower the clock of the whole decoder).

mod common;
mod dir;
mod filter;
mod nondir;
mod small;
mod z2x;

use simd_tokens::{simd_entry, Avx2Token, Avx512Token, SimdToken};

use super::Tier;
use crate::decoder::av1::dsp::ipred::{
    IntraEdges, IntraPredParams, ANGLE_STEP, D67_PRED, DC_PRED, MODE_TO_ANGLE, V_PRED,
};
use crate::decoder::av1::dsp::{simd, Dsp};
use crate::decoder::av1::pixel::Pixel;
use crate::decoder::av1::types::IntraMode;

/// Installs the 8-bit kernels of `tier` into `dsp`.
pub(super) fn init_u8(dsp: &mut Dsp<u8>, tier: Tier) {
    if tier.avx512().is_some() {
        dsp.predict_intra = predict_intra_avx512::<u8, 8>;
    } else if tier.avx2().is_some() {
        dsp.predict_intra = predict_intra_avx2::<u8, 8>;
    }
}

/// Installs the kernels of `tier` for bit depth `bd` (10 or 12) into
/// `dsp`.
pub(super) fn init_u16(dsp: &mut Dsp<u16>, bd: u32, tier: Tier) {
    if tier.avx512().is_some() {
        dsp.predict_intra = match bd {
            10 => predict_intra_avx512::<u16, 10>,
            12 => predict_intra_avx512::<u16, 12>,
            _ => return,
        };
    } else if tier.avx2().is_some() {
        dsp.predict_intra = match bd {
            10 => predict_intra_avx2::<u16, 10>,
            12 => predict_intra_avx2::<u16, 12>,
            _ => return,
        };
    }
}

const H_PRED: u8 = IntraMode::H_PRED as u8;
const D135_PRED: u8 = IntraMode::D135_PRED as u8;
const D113_PRED: u8 = IntraMode::D113_PRED as u8;
const D157_PRED: u8 = IntraMode::D157_PRED as u8;

/// True for the blocks predicted by the `std::simd` predictor: DC, V and H
/// (no faster AVX2 version), 4-wide 10-bit filter intra and, when `Z2`
/// is false (AVX2), large z2.
#[inline(always)]
fn use_simd<T: Pixel, const BD: u32, const Z2: bool>(p: &IntraPredParams) -> bool {
    if p.filter_intra_mode.is_some() {
        return !common::is_u8::<T>() && BD <= 10 && p.w == 4;
    }
    let skip_z2 = !Z2 && (p.w > 8 || p.h > 8);
    match p.mode {
        DC_PRED => true,
        V_PRED => p.angle_delta == 0 || (skip_z2 && p.angle_delta > 0),
        H_PRED => p.angle_delta == 0 || (skip_z2 && p.angle_delta < 0),
        D135_PRED | D113_PRED | D157_PRED => skip_z2,
        _ => false,
    }
}

/// `Dsp::predict_intra` entry of the AVX2 tier.
fn predict_intra_avx2<T: Pixel, const BD: u32>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
) {
    if !use_simd::<T, BD, false>(p) {
        if let Some(token) = Avx2Token::try_new() {
            if predict_avx2::<T, BD>(dst, stride, e, p, token) {
                return;
            }
        }
    }
    simd::ipred::predict_intra_bd::<T, BD>(dst, stride, e, p);
}

/// Predicts the smooth, paeth, filter intra and directional modes. Returns
/// `false` if the block is not handled here.
#[simd_entry]
#[target_feature(enable = "avx2")]
fn predict_avx2<T: Pixel, const BD: u32>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
    _token: impl SimdToken,
) -> bool {
    if let Some(fm) = p.filter_intra_mode {
        return filter::predict::<T, BD>(
            dst,
            stride,
            e.top_left,
            &e.above,
            &e.left,
            p.w,
            p.h,
            fm as usize,
        );
    }
    if p.mode > D67_PRED {
        return nondir::predict::<T>(dst, stride, e, p);
    }
    let Some(&angle) = MODE_TO_ANGLE.get(p.mode as usize) else {
        return false;
    };
    let angle = angle + p.angle_delta * ANGLE_STEP;
    if angle == 90 || angle == 180 {
        return false;
    }
    dir::predict::<T, BD>(dst, stride, e, p, angle)
}

/// `Dsp::predict_intra` entry of the AVX-512 tier.
fn predict_intra_avx512<T: Pixel, const BD: u32>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
) {
    if !use_simd::<T, BD, true>(p) {
        if let Some(token) = Avx512Token::try_new() {
            if predict_avx512::<T, BD>(dst, stride, e, p, token, token) {
                return;
            }
        }
    }
    simd::ipred::predict_intra_bd::<T, BD>(dst, stride, e, p);
}

/// [`predict_avx2`] with the AVX-512 z2 kernel for blocks with
/// `w + h > 16`. Compiled on `avx2` (only `z2x::z2` enables AVX-512BW/VL)
/// so LLVM cannot emit 512-bit `zmm` moves in the dispatcher.
#[simd_entry]
#[target_feature(enable = "avx2")]
fn predict_avx512<T: Pixel, const BD: u32>(
    dst: &mut [T],
    stride: usize,
    e: &IntraEdges<T>,
    p: &IntraPredParams,
    avx512: Avx512Token,
    _token: impl SimdToken,
) -> bool {
    if let Some(fm) = p.filter_intra_mode {
        return filter::predict::<T, BD>(
            dst,
            stride,
            e.top_left,
            &e.above,
            &e.left,
            p.w,
            p.h,
            fm as usize,
        );
    }
    if p.mode > D67_PRED {
        return nondir::predict::<T>(dst, stride, e, p);
    }
    let Some(&angle) = MODE_TO_ANGLE.get(p.mode as usize) else {
        return false;
    };
    let angle = angle + p.angle_delta * ANGLE_STEP;
    if angle == 90 || angle == 180 {
        return false;
    }
    if angle > 90 && angle < 180 && p.w + p.h > 16 {
        if !common::is_u8::<T>() && BD <= 10 && p.w <= 8 && p.h <= 16 {
            return false;
        }
        return z2x::predict::<T>(dst, stride, e, p, angle, avx512);
    }
    dir::predict::<T, BD>(dst, stride, e, p, angle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::av1::dsp::ipred;
    use crate::decoder::av1::dsp::x86;

    /// xorshift64* generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            ((self.next() as u64 * n as u64) >> 32) as u32
        }

        fn bool(&mut self) -> bool {
            self.next() & 1 != 0
        }
    }

    const SIZES: [usize; 5] = [4, 8, 16, 32, 64];

    /// Random edge samples with a random value pattern.
    fn random_edges<T: Pixel>(rng: &mut Rng, bd: u32) -> IntraEdges<T> {
        let max = (1u32 << bd) - 1;
        let pattern = rng.below(4);
        let base = rng.below(max + 1);
        let mut v = || match pattern {
            0 => rng.below(max + 1),
            1 => {
                if rng.bool() {
                    max
                } else {
                    0
                }
            }
            2 => (base + rng.below(9)).saturating_sub(4).min(max),
            _ => {
                if rng.below(8) == 0 {
                    rng.below(max + 1)
                } else {
                    base
                }
            }
        };
        let mut e = IntraEdges::<T>::default();
        e.top_left = T::from_i32(v() as i32);
        for i in 0..ipred::MAX_EDGE {
            e.above[i] = T::from_i32(v() as i32);
            e.left[i] = T::from_i32(v() as i32);
        }
        e
    }

    /// Random parameters for a `w x h` block in `mode` (13 = filter intra).
    fn random_params(rng: &mut Rng, mode: u8, w: usize, h: usize, bd: u32) -> IntraPredParams {
        let x = 4 * rng.below(64) as i32;
        let y = 4 * rng.below(64) as i32;
        IntraPredParams {
            mode: if mode == 13 { 0 } else { mode },
            angle_delta: if (1..=8).contains(&mode) { rng.below(7) as i32 - 3 } else { 0 },
            filter_intra_mode: if mode == 13 { Some(rng.below(5) as u8) } else { None },
            have_left: rng.below(4) != 0,
            have_above: rng.below(4) != 0,
            enable_intra_edge_filter: rng.below(4) != 0,
            smooth_filter_type: rng.bool(),
            x,
            y,
            max_x: x + rng.below(2 * w as u32) as i32,
            max_y: y + rng.below(2 * h as u32) as i32,
            w,
            h,
            bd,
        }
    }

    fn expect_avx2<T: Pixel, const BD: u32>(p: &IntraPredParams) -> bool {
        if p.mode > D67_PRED {
            return true;
        }
        let angle = MODE_TO_ANGLE[p.mode as usize] + p.angle_delta * ANGLE_STEP;
        if angle < 90 || angle > 180 {
            return true;
        }
        let ua = p.enable_intra_edge_filter
            && ipred::use_upsample(p.w, p.h, p.smooth_filter_type, angle - 90);
        let ul = p.enable_intra_edge_filter
            && ipred::use_upsample(p.w, p.h, p.smooth_filter_type, angle - 180);
        let u16_non_up = std::mem::size_of::<T>() > 1 && BD <= 10 && !ua && !ul && p.w + p.h > 8;
        !u16_non_up && !(p.w == 8 && ua) && !(p.h == 8 && ul)
    }

    /// Compares `dsp.predict_intra` with the portable predictor on random
    /// inputs for every mode and block size.
    fn check_predict<T: Pixel, const BD: u32>(
        dsp: &Dsp<T>,
        avx2_for_bd: bool,
        iters: usize,
        seed: u64,
    ) {
        let mut rng = Rng(seed);
        let token = Avx2Token::try_new();
        for mode in 0..=13u8 {
            for &w in &SIZES {
                for &h in &SIZES {
                    // Valid transform sizes (aspect ratio at most 4; filter
                    // intra up to 32x32).
                    if w > 4 * h || h > 4 * w || (mode == 13 && (w > 32 || h > 32)) {
                        continue;
                    }
                    for _ in 0..iters {
                        let e = random_edges::<T>(&mut rng, BD);
                        let p = random_params(&mut rng, mode, w, h, BD);
                        let stride = w + rng.below(17) as usize;
                        let len = (h - 1) * stride + w + rng.below(3) as usize;
                        let init: Vec<T> = (0..len)
                            .map(|_| T::from_i32(rng.below(1 << BD) as i32))
                            .collect();
                        let mut want = init.clone();
                        let mut got = init.clone();
                        ipred::predict_intra(&mut want, stride, &e, &p);
                        (dsp.predict_intra)(&mut got, stride, &e, &p);
                        if let Some(k) = (0..len).find(|&k| want[k] != got[k]) {
                            panic!(
                                "mismatch at row {} col {}: want {:?} got {:?}: {p:?} stride \
                                 {stride}",
                                k / stride,
                                k % stride,
                                want[k],
                                got[k]
                            );
                        }
                        if avx2_for_bd && !use_simd::<T, BD, false>(&p) && expect_avx2::<T, BD>(&p)
                        {
                            if let Some(token) = token {
                                let mut direct = init.clone();
                                assert!(
                                    predict_avx2::<T, BD>(&mut direct, stride, &e, &p, token),
                                    "predict_avx2 unexpectedly returned false for {p:?}"
                                );
                                assert!(want == direct, "predict_avx2 mismatch for {p:?}");
                            }
                        }
                        let (na, nl) = ipred::edge_needs(&p);
                        let mut e2 = e.clone();
                        let max = (1u32 << BD) - 1;
                        for v in e2.above[na..].iter_mut().chain(&mut e2.left[nl..]) {
                            *v = T::from_i32(rng.below(max + 1) as i32);
                        }
                        let mut got2 = init;
                        (dsp.predict_intra)(&mut got2, stride, &e2, &p);
                        assert!(want == got2, "edge_needs mismatch for {p:?}");
                    }
                }
            }
        }
    }

    /// The table of `tier`, or `None` if the CPU does not support it.
    fn dsp_at<T: Pixel>(tier: Tier, bd: u32) -> Option<Dsp<T>> {
        let ok = match tier {
            Tier::Avx512 => tier.avx512().is_some(),
            _ => tier.avx2().is_some(),
        };
        if !ok {
            return None;
        }
        let mut dsp = Dsp::<T>::simd(bd);
        x86::init(&mut dsp, bd, tier);
        Some(dsp)
    }

    fn check_tier(tier: Tier) {
        if let Some(dsp) = dsp_at::<u8>(tier, 8) {
            check_predict::<u8, 8>(&dsp, true, 100, 1);
        }
        if let Some(dsp) = dsp_at::<u16>(tier, 8) {
            check_predict::<u16, 8>(&dsp, false, 10, 8);
        }
        if let Some(dsp) = dsp_at::<u16>(tier, 10) {
            check_predict::<u16, 10>(&dsp, true, 100, 10);
        }
        if let Some(dsp) = dsp_at::<u16>(tier, 12) {
            check_predict::<u16, 12>(&dsp, true, 100, 12);
        }
    }

    #[test]
    fn predict_intra_avx2_matches_portable() {
        check_tier(Tier::Avx2);
    }

    fn check_z2_avx512<T: Pixel, const BD: u32>() {
        let Some(token) = Tier::Avx512.avx512() else {
            return;
        };
        let mut rng = Rng(BD as u64 + 100);
        for &w in &SIZES {
            for &h in &SIZES {
                if w > 4 * h || h > 4 * w || w + h <= 16 {
                    continue;
                }
                if !common::is_u8::<T>() && BD <= 10 && w <= 8 && h <= 16 {
                    continue;
                }
                for mode in 1..=8u8 {
                    for angle_delta in -3..=3i32 {
                        let angle = MODE_TO_ANGLE[mode as usize] + angle_delta * ANGLE_STEP;
                        if !(91..=179).contains(&angle) {
                            continue;
                        }
                        let e = random_edges::<T>(&mut rng, BD);
                        let mut p = random_params(&mut rng, mode, w, h, BD);
                        p.angle_delta = angle_delta;
                        let stride = w + rng.below(17) as usize;
                        let len = (h - 1) * stride + w + rng.below(3) as usize;
                        let init: Vec<T> = (0..len)
                            .map(|_| T::from_i32(rng.below(1 << BD) as i32))
                            .collect();
                        let mut want = init.clone();
                        let mut got = init;
                        ipred::predict_intra(&mut want, stride, &e, &p);
                        assert!(
                            predict_avx512::<T, BD>(&mut got, stride, &e, &p, token, token),
                            "predict_avx512 unexpectedly fell back: bd={BD} w={w} h={h} \
                             angle={angle}"
                        );
                        assert!(
                            want == got,
                            "predict_avx512 z2 mismatch: bd={BD} w={w} h={h} angle={angle} \
                             stride={stride}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn predict_intra_avx512_matches_portable() {
        check_tier(Tier::Avx512);
        check_z2_avx512::<u8, 8>();
        check_z2_avx512::<u16, 8>();
        check_z2_avx512::<u16, 10>();
        check_z2_avx512::<u16, 12>();
    }

    /// Microbenchmark: ns per call of the `std::simd`, AVX2 and AVX-512
    /// tables for each mode class and block size. Run with
    /// `-c opt --test_arg=--ignored --test_arg=--nocapture`.
    #[test]
    #[ignore]
    fn bench_predict_intra() {
        bench::<u8>(8);
        bench::<u16>(10);
        bench::<u16>(12);
    }

    /// The `std::simd`, AVX2 and AVX-512 tables supported by the CPU.
    fn bench_tables<T: Pixel>(bd: u32) -> Vec<(&'static str, Dsp<T>)> {
        [
            ("simd", None),
            ("avx2", Some(Tier::Avx2)),
            ("avx512", Some(Tier::Avx512)),
        ]
        .into_iter()
        .filter_map(|(n, t)| match t {
            None => Some((n, Dsp::<T>::simd(bd))),
            Some(t) => dsp_at::<T>(t, bd).map(|d| (n, d)),
        })
        .collect()
    }

    fn bench<T: Pixel>(bd: u32) {
        // (name, mode, angle delta, filter mode)
        let classes: [(&str, u8, i32, Option<u8>); 11] = [
            ("dc", 0, 0, None),
            ("v", 1, 0, None),
            ("h", 2, 0, None),
            ("smooth", 9, 0, None),
            ("smooth_v", 10, 0, None),
            ("smooth_h", 11, 0, None),
            ("paeth", 12, 0, None),
            ("filter", 0, 0, Some(1)),
            ("z1", 3, 0, None),
            ("z2", 4, 1, None),
            ("z3", 7, 0, None),
        ];
        let tables = bench_tables::<T>(bd);
        let mut rng = Rng(7);
        for (name, mode, delta, fm) in classes {
            for (w, h) in [
                (4, 4),
                (8, 8),
                (16, 16),
                (32, 32),
                (64, 64),
                (4, 16),
                (16, 4),
            ] {
                if fm.is_some() && (w > 32 || h > 32) {
                    continue;
                }
                let sets: Vec<(IntraEdges<T>, IntraPredParams)> = (0..16)
                    .map(|_| {
                        let e = random_edges::<T>(&mut rng, bd);
                        let mut p = random_params(&mut rng, mode, w, h, bd);
                        p.angle_delta = delta;
                        p.filter_intra_mode = fm;
                        p.have_left = true;
                        p.have_above = true;
                        (e, p)
                    })
                    .collect();
                let mut dst = vec![T::default(); 64 * 64];
                let mut line = format!("bd{bd} {name:9} {w:2}x{h:<2}");
                for (tn, dsp) in &tables {
                    let iters = 200_000 / (w * h / 16).max(1) + 1000;
                    let t = std::time::Instant::now();
                    for k in 0..iters {
                        let (e, p) = &sets[k & 15];
                        (dsp.predict_intra)(&mut dst, 64, e, p);
                        std::hint::black_box(&mut dst);
                    }
                    let ns = t.elapsed().as_nanos() as f64 / iters as f64;
                    line += &format!("  {tn} {ns:7.1}");
                }
                println!("{line}");
            }
        }
    }
}
