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

//! AVX2 kernels for the deblocking loop filter.
//!
//! The whole edge entries (`Dsp::lf_v_edge` / `Dsp::lf_h_edge`) filter
//! groups of 32 lines at once for 8-bit and 16 lines for 10 and 12-bit,
//! with per lane filter sizes and levels (see [`avx2`]). The segments
//! after the last whole group (and any group whose samples are not all in
//! the buffer) are filtered by the `std::simd` kernels.
//!
//! `Tier::Avx512` installs the AVX2 kernels too. The same kernels on
//! 512-bit vectors (64 / 32 lines per group), or on 256-bit vectors with
//! AVX-512VL/BW mask registers, were faster in isolation for horizontal
//! edges but slowed down the whole decoder (corpus: AVX2 7.27 s, AVX-512
//! ymm 7.58 s, AVX-512 zmm 7.59 s): on the target CPUs AVX-512
//! instructions lower the clock of all the code.

mod avx2;

use simd_tokens::Avx2Token;

use super::Tier;
use crate::decoder::av1::dsp::loopfilter::FilterLimits;
use crate::decoder::av1::dsp::simd::loopfilter as simd;
use crate::decoder::av1::dsp::Dsp;
use crate::decoder::av1::pixel::Pixel;

/// Filters segments `done..` of an edge with the `std::simd` kernel.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rest<T: Pixel, const BD: u32, const VERT: bool>(
    buf: &mut [T],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
    done: usize,
) {
    let (Some(sizes), Some(levels)) = (sizes.get(done..), levels.get(done..)) else {
        return;
    };
    if sizes.is_empty() {
        return;
    }
    if VERT {
        simd::filter_v_edge_bd::<T, BD>(buf, stride, x, y + 4 * done, sizes, levels, lut, BD);
    } else {
        simd::filter_h_edge_bd::<T, BD>(buf, stride, x + 4 * done, y, sizes, levels, lut, BD);
    }
}

#[allow(clippy::too_many_arguments)]
fn u8_avx2<const VERT: bool>(
    buf: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
    _bd: u32,
) {
    let done = match Avx2Token::try_new() {
        Some(t) => avx2::edge_u8::<VERT>(buf, stride, x, y, sizes, levels, lut, t),
        None => 0,
    };
    rest::<u8, 8, VERT>(buf, stride, x, y, sizes, levels, lut, done);
}

#[allow(clippy::too_many_arguments)]
fn u16_avx2<const BD: u32, const VERT: bool>(
    buf: &mut [u16],
    stride: usize,
    x: usize,
    y: usize,
    sizes: &[u8],
    levels: &[u8],
    lut: &[FilterLimits; 64],
    _bd: u32,
) {
    let done = match Avx2Token::try_new() {
        Some(t) => avx2::edge_u16::<VERT, BD>(buf, stride, x, y, sizes, levels, lut, t),
        None => 0,
    };
    rest::<u16, BD, VERT>(buf, stride, x, y, sizes, levels, lut, done);
}

/// Installs the 8-bit kernels of `tier` into `dsp`.
pub(super) fn init_u8(dsp: &mut Dsp<u8>, tier: Tier) {
    if tier.avx2().is_some() {
        dsp.lf_v_edge = u8_avx2::<true>;
        dsp.lf_h_edge = u8_avx2::<false>;
    }
}

/// Installs the kernels of `tier` for bit depth `bd` (10 or 12) into
/// `dsp`.
pub(super) fn init_u16(dsp: &mut Dsp<u16>, bd: u32, tier: Tier) {
    match bd {
        10 => init_u16_bd::<10>(dsp, tier),
        12 => init_u16_bd::<12>(dsp, tier),
        _ => {}
    }
}

fn init_u16_bd<const BD: u32>(dsp: &mut Dsp<u16>, tier: Tier) {
    if tier.avx2().is_some() {
        dsp.lf_v_edge = u16_avx2::<BD, true>;
        dsp.lf_h_edge = u16_avx2::<BD, false>;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::av1::dsp::loopfilter as portable;
    use crate::decoder::av1::dsp::x86;

    /// Small deterministic PRNG (xorshift64*).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u64) as i32
        }
    }

    /// A line profile across an edge that hits all filter paths: flat
    /// regions, small noise and steps of various heights.
    fn gen_line(rng: &mut Rng, bd: u32, out: &mut [i32]) {
        let maxv = (1 << bd) - 1;
        let sc = 1 << (bd - 8);
        let base = rng.range(0, maxv);
        let step = match rng.range(0, 3) {
            0 => 0,
            1 => rng.range(-2, 2) * sc,
            2 => rng.range(-20, 20) * sc,
            _ => rng.range(-maxv, maxv),
        };
        let noise = match rng.range(0, 4) {
            0 => 0,
            1 => sc,
            2 => 3 * sc,
            3 => 40 * sc,
            _ => maxv,
        };
        let half = out.len() / 2;
        for (k, v) in out.iter_mut().enumerate() {
            let s = if k >= half { step } else { 0 };
            *v = (base + s + rng.range(-noise, noise)).clamp(0, maxv);
        }
    }

    /// The tiers to test on this CPU (above the `std::simd` baseline).
    fn tiers() -> Vec<Tier> {
        [Tier::Avx2, Tier::Avx512]
            .into_iter()
            .filter(|&t| t <= Tier::detect())
            .collect()
    }

    /// Whole edges with random per segment sizes (of one plane class,
    /// with gaps), levels and lengths (with and without whole groups),
    /// in tight buffers, against the portable kernel.
    fn edge_run<T: Pixel>(bd: u32, seed: u64, iters: usize) {
        let tiers = tiers();
        if tiers.is_empty() {
            return;
        }
        let dsps: Vec<Dsp<T>> = tiers
            .iter()
            .map(|&t| {
                let mut d = Dsp::<T>::simd(bd);
                x86::init(&mut d, bd, t);
                d
            })
            .collect();
        let mut rng = Rng(seed);
        for iter in 0..iters {
            let chroma = rng.range(0, 3) == 0;
            let vertical = rng.range(0, 1) == 0;
            // Edge position: 8, or 4 (only sizes reaching 4 samples).
            let e = if rng.range(0, 4) == 0 { 4 } else { 8 };
            let nseg = match rng.range(0, 4) {
                0 => rng.range(1, 8),
                1 => rng.range(8, 40),
                2 => rng.range(40, 80),
                _ => 8 * rng.range(1, 6) + rng.range(0, 1) * rng.range(0, 7),
            } as usize;
            let classes: &[u8] = match (chroma, e) {
                (true, _) => &[0, 4, 6],
                (false, 4) => &[0, 4, 8],
                (false, _) => &[0, 4, 8, 16],
            };
            let pick = |rng: &mut Rng| classes[rng.range(0, classes.len() as i32 - 1) as usize];
            let mut sizes: Vec<u8> = (0..nseg).map(|_| pick(&mut rng)).collect();
            match rng.range(0, 4) {
                // Long uniform runs.
                0 => {
                    let s = classes[classes.len() - 1 - rng.range(0, 1) as usize];
                    sizes.iter_mut().for_each(|v| *v = s);
                }
                // A few changes.
                1 => {
                    let mut s = pick(&mut rng);
                    for v in sizes.iter_mut() {
                        if rng.range(0, 7) == 0 {
                            s = pick(&mut rng);
                        }
                        *v = s;
                    }
                }
                // Sparse edges with long zero gaps (exercises skip_zero).
                2 => {
                    for v in sizes.iter_mut() {
                        if rng.range(0, 7) != 0 {
                            *v = 0;
                        }
                    }
                }
                _ => {}
            }
            let sharp = rng.range(0, 7);
            let mut lut = [FilterLimits::default(); 64];
            for (l, v) in lut.iter_mut().enumerate().skip(1) {
                *v = portable::filter_limits(l as i32, sharp);
            }
            let lvl0 = rng.range(1, 63) as u8;
            let mixed = rng.range(0, 2) == 0;
            let levels: Vec<u8> = (0..nseg)
                .map(|_| if !mixed || rng.range(0, 1) == 0 { lvl0 } else { rng.range(1, 63) as u8 })
                .collect();
            let len = 4 * nseg;
            let along0 = rng.range(0, 5) as usize;
            // Tight buffers: up to 7 samples after the edge.
            let across = e + 7 + rng.range(0, 2) as usize;
            let (w, h) = if vertical {
                (across, along0 + len + rng.range(0, 2) as usize)
            } else {
                (along0 + len + rng.range(0, 3) as usize, across)
            };
            let mut data = vec![0i32; w * h];
            let mut line = vec![0i32; across];
            for a in 0..if vertical { h } else { w } {
                if a == 0 || rng.range(0, 2) == 0 {
                    gen_line(&mut rng, bd, &mut line);
                }
                for (k, &v) in line.iter().enumerate() {
                    if vertical {
                        data[a * w + k] = v;
                    } else {
                        data[k * w + a] = v;
                    }
                }
            }
            let orig: Vec<T> = data.iter().map(|&v| T::from_i32(v)).collect();
            let mut want = orig.clone();
            if vertical {
                portable::filter_v_edge(&mut want, w, e, along0, &sizes, &levels, &lut, bd);
            } else {
                portable::filter_h_edge(&mut want, w, along0, e, &sizes, &levels, &lut, bd);
            }
            for (tier, dsp) in tiers.iter().zip(&dsps) {
                let mut got = orig.clone();
                if vertical {
                    (dsp.lf_v_edge)(&mut got, w, e, along0, &sizes, &levels, &lut, bd);
                } else {
                    (dsp.lf_h_edge)(&mut got, w, along0, e, &sizes, &levels, &lut, bd);
                }
                assert!(
                    got == want,
                    "{tier:?} bd {bd} iter {iter} vertical {vertical} e {e} sizes {sizes:?} \
                     levels {levels:?}"
                );
            }
        }
    }

    #[test]
    fn edges_match_portable_8bit() {
        edge_run::<u8>(8, 0x5151_7272_9393_a4a4, 20_000);
    }

    #[test]
    fn edges_match_portable_10bit() {
        edge_run::<u16>(10, 0x7777_8888_9999_aaaa, 20_000);
    }

    #[test]
    fn edges_match_portable_12bit() {
        edge_run::<u16>(12, 0xd1b5_4a32_d192_ed03, 20_000);
    }

    /// The group kernels filter all whole groups in place (no fallback)
    /// when the samples they access are in the buffer.
    #[test]
    fn whole_groups_are_filtered_in_place() {
        let lut: [FilterLimits; 64] =
            std::array::from_fn(|l| portable::filter_limits(l.max(1) as i32, 0));
        let (w, h) = (300usize, 300usize);
        let mut b8 = vec![0u8; w * h];
        let mut b16 = vec![0u16; w * h];
        let levels = [20u8; 70];
        for size in [4u8, 6, 8, 16] {
            let sizes = [size; 70];
            if let Some(t) = Tier::detect().avx2() {
                for vert in [false, true] {
                    let (s, l) = (&sizes[..], &levels[..]);
                    let n8 = if vert {
                        avx2::edge_u8::<true>(&mut b8, w, 8, 8, s, l, &lut, t)
                    } else {
                        avx2::edge_u8::<false>(&mut b8, w, 8, 8, s, l, &lut, t)
                    };
                    let n16 = if vert {
                        avx2::edge_u16::<true, 10>(&mut b16, w, 8, 8, s, l, &lut, t)
                    } else {
                        avx2::edge_u16::<false, 12>(&mut b16, w, 8, 8, s, l, &lut, t)
                    };
                    assert_eq!((n8, n16), (64, 68), "size {size} vertical {vert}");
                }
            }
        }
    }

    /// Extreme content (all 0 / max, alternating, active flat steps,
    /// and narrow clamp) with every size, at the largest level and
    /// sharpness 0.
    fn extremes_run<T: Pixel>(bd: u32) {
        let maxv = (1 << bd) - 1;
        let sc = 1i32 << (bd - 8);
        let lut: [FilterLimits; 64] =
            std::array::from_fn(|l| portable::filter_limits(l.max(1) as i32, 0));
        for tier in tiers() {
            let mut dsp = Dsp::<T>::simd(bd);
            x86::init(&mut dsp, bd, tier);
            for size in [4u8, 6, 8, 16] {
                for pattern in 0..7 {
                    for vertical in [false, true] {
                        let (w, h) = if vertical { (24, 132) } else { (132, 24) };
                        let data: Vec<T> = (0..w * h)
                            .map(|i| {
                                let (r, c) = (i / w, i % w);
                                let k = if vertical { c } else { r };
                                T::from_i32(match pattern {
                                    0 => maxv * ((k >= 8) as i32),
                                    1 => maxv * ((k < 8) as i32),
                                    2 => maxv * ((k + r + c) as i32 & 1),
                                    3 => (maxv / 2) + (k >= 8) as i32,
                                    4 => (77 * sc) * ((k >= 8) as i32),
                                    5 => maxv - (77 * sc) * ((k < 8) as i32),
                                    _ => (63 * sc) * ((k == 9) as i32),
                                })
                            })
                            .collect();
                        let sizes = vec![size; 32];
                        let levels = vec![63u8; 32];
                        let mut want = data.clone();
                        let mut got = data.clone();
                        if vertical {
                            portable::filter_v_edge(&mut want, w, 8, 2, &sizes, &levels, &lut, bd);
                            (dsp.lf_v_edge)(&mut got, w, 8, 2, &sizes, &levels, &lut, bd);
                        } else {
                            portable::filter_h_edge(&mut want, w, 2, 8, &sizes, &levels, &lut, bd);
                            (dsp.lf_h_edge)(&mut got, w, 2, 8, &sizes, &levels, &lut, bd);
                        }
                        assert!(
                            got == want,
                            "{tier:?} bd {bd} size {size} pattern {pattern} vertical {vertical}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extremes_match_portable() {
        extremes_run::<u8>(8);
        extremes_run::<u16>(10);
        extremes_run::<u16>(12);
    }

    /// Wall time of the whole edge kernels of each tier (std::simd =
    /// `Baseline`) on a frame with a mix of segment sizes and content
    /// that takes all filter paths: `blaze test -c opt
    /// //third_party/crabbyavif:crabby_avif_native_av1_tests
    /// --test_filter=x86::loopfilter::tests::bench --test_arg=--ignored
    /// --test_arg=--nocapture --test_output=streamed`.
    #[test]
    #[ignore]
    fn bench() {
        fn time<T: Pixel>(bd: u32) {
            let (w, h) = (1920usize, 1088usize);
            let stride = w + 64;
            let mut rng = Rng(11);
            let mut src = vec![T::default(); stride * h];
            let maxv = (1i32 << bd) - 1;
            let sc = 1i32 << (bd - 8);
            let (bw, bh) = (w / 8, h / 8);
            let mut dc = vec![0i32; bw * bh];
            let mut noise = vec![0i32; bw * bh];
            for by in 0..bh {
                for bx in 0..bw {
                    let mut step = || match rng.range(0, 3) {
                        0 => 0,
                        1 => rng.range(-2, 2) * sc,
                        2 => rng.range(-20, 20) * sc,
                        _ => rng.range(-maxv / 4, maxv / 4),
                    };
                    let left = if bx > 0 { dc[by * bw + bx - 1] + step() } else { 128 * sc };
                    let up = if by > 0 { dc[(by - 1) * bw + bx] + step() } else { left };
                    dc[by * bw + bx] = ((left + up) / 2).clamp(0, maxv);
                    noise[by * bw + bx] = [0, sc, 3 * sc, 40 * sc][rng.range(0, 3) as usize];
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let b = (y / 8) * bw + x / 8;
                    let n = noise[b];
                    src[y * stride + x] = T::from_i32((dc[b] + rng.range(-n, n)).clamp(0, maxv));
                }
            }
            let lut: [FilterLimits; 64] =
                std::array::from_fn(|l| portable::filter_limits(l.max(1) as i32, 0));
            let mut make = |n: usize, chroma: bool| -> (Vec<u8>, Vec<u8>) {
                let sizes = (0..n)
                    .map(|_| match (chroma, rng.range(0, 9)) {
                        (_, 0) => 0,
                        (true, 1..=4) => 4,
                        (true, _) => 6,
                        (false, 1..=3) => 4,
                        (false, 4..=6) => 8,
                        (false, _) => 16,
                    })
                    .collect();
                (sizes, vec![32u8; n])
            };
            // Vertical edges as the decoder calls them: one superblock
            // row (32 segments) per call.
            let segs_v = 32;
            let segs_h = (w - 32) / 4;
            for chroma in [false, true] {
                let v_params: Vec<_> = (0..(h - 16) / 128 * (w / 8))
                    .map(|_| make(segs_v, chroma))
                    .collect();
                let h_params: Vec<_> = (0..h / 8).map(|_| make(segs_h, chroma)).collect();
                let mut line = format!("bd {bd} {}:", if chroma { "chroma" } else { "luma  " });
                for tier in [Tier::Baseline, Tier::Avx2, Tier::Avx512] {
                    let only = std::env::var("LF_BENCH_TIER").ok();
                    if tier > Tier::detect() || only.is_some_and(|t| t != format!("{tier:?}")) {
                        continue;
                    }
                    let mut dsp = Dsp::<T>::simd(bd);
                    x86::init(&mut dsp, bd, tier);
                    let (mut best_v, mut best_h) = (f64::MAX, f64::MAX);
                    for _ in 0..20 {
                        let mut buf = src.clone();
                        let t = std::time::Instant::now();
                        for (i, (s, l)) in v_params.iter().enumerate() {
                            let (sbr, col) = (i / (w / 8), i % (w / 8));
                            if col < 2 || col >= w / 8 - 2 {
                                continue;
                            }
                            let y = 8 + 128 * sbr;
                            (dsp.lf_v_edge)(&mut buf, stride, 8 * col, y, s, l, &lut, bd);
                        }
                        best_v = best_v.min(t.elapsed().as_secs_f64());
                        let t = std::time::Instant::now();
                        for (i, (s, l)) in h_params.iter().enumerate().skip(2).take(h / 8 - 4) {
                            (dsp.lf_h_edge)(&mut buf, stride, 16, 8 * i, s, l, &lut, bd);
                        }
                        best_h = best_h.min(t.elapsed().as_secs_f64());
                        std::hint::black_box(&buf);
                    }
                    line += &format!(
                        "  {tier:?} v {:.1} us h {:.1} us |",
                        best_v * 1e6,
                        best_h * 1e6
                    );
                }
                println!("{line}");
            }
        }
        let only = std::env::var("LF_BENCH_BD").ok();
        let run = |bd: &str| only.as_ref().is_none_or(|b| b == bd);
        if run("8") {
            time::<u8>(8);
        }
        if run("10") {
            time::<u16>(10);
        }
        if run("12") {
            time::<u16>(12);
        }
    }
}
