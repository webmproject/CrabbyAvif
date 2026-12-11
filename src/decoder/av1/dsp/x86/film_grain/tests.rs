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

//! Tests of the x86 film grain kernels (AVX2 and AVX-512VBMI+VL) against
//! the portable reference (`dsp::film_grain::noise_block` + `luma_row` /
//! `chroma_row`).

use super::*;
use crate::decoder::av1::dsp::film_grain::{
    self as portable, ChromaParams, FilmGrain, FilmGrainParams, GRAIN_H, GRAIN_W,
};
use crate::decoder::av1::dsp::simd::film_grain as simd;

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

fn gen_grain(rng: &mut Rng, bd: u32) -> Box<GrainTemplate> {
    let c = 128i32 << (bd - 8);
    let mut g = Box::new([[0i16; GRAIN_W]; GRAIN_H]);
    let spread = [c, c / 8, 1][rng.range(0, 2) as usize];
    for row in g.iter_mut() {
        for v in row.iter_mut() {
            *v = rng.range(-spread, spread - 1).clamp(-c, c - 1) as i16;
        }
    }
    g
}

fn gen_lut(rng: &mut Rng) -> Box<[u8; 4096]> {
    let mut l = Box::new([0u8; 4096]);
    let max = [255, 64, 16][rng.range(0, 2) as usize];
    for v in l.iter_mut() {
        *v = rng.range(0, max) as u8;
    }
    l
}

fn gen_nb(rng: &mut Rng, sx: bool, sy: bool) -> BlockNeighbourhood {
    let o = |rng: &mut Rng| BlockOffsets::new(rng.range(0, 255), sx, sy);
    let cur = o(rng);
    let (left, top) = (rng.range(0, 1) == 1, rng.range(0, 1) == 1);
    BlockNeighbourhood {
        cur,
        left: left.then(|| o(rng)),
        top: top.then(|| o(rng)),
        top_left: (left && top).then(|| o(rng)),
    }
}

fn gen_pixels<T: Pixel>(rng: &mut Rng, n: usize, bd: u32) -> Vec<T> {
    let maxv = (1 << bd) - 1;
    let base = rng.range(0, maxv);
    let noise = [0, 4, 64, maxv][rng.range(0, 3) as usize];
    (0..n)
        .map(|_| T::from_i32((base + rng.range(-noise, noise)).clamp(0, maxv)))
        .collect()
}

/// `(min, max)` of the noise application: full or restricted range.
fn gen_range(rng: &mut Rng, bd: u32, chroma: bool) -> (i32, i32) {
    if rng.range(0, 1) == 0 {
        (0, (1 << bd) - 1)
    } else {
        (16 << (bd - 8), (if chroma { 240 } else { 235 }) << (bd - 8))
    }
}

/// Portable reference for a full-width luma block.
#[allow(clippy::too_many_arguments)]
fn portable_luma<T: Pixel>(
    luma: &mut [T],
    stride: usize,
    grain: &GrainTemplate,
    nb: &BlockNeighbourhood,
    x0: usize,
    y_rel: usize,
    h: usize,
    p: &NoiseParams,
    bd: u32,
) {
    let c = 128i32 << (bd - 8);
    let mut noise = [[0i16; BLOCK]; BLOCK];
    portable::noise_block(grain, nb, false, false, BLOCK, h, -c, c - 1, &mut noise);
    for (i, nz) in noise.iter().enumerate().take(h) {
        let start = (y_rel + i) * stride + x0;
        portable::luma_row(&mut luma[start..start + BLOCK], nz, p);
    }
}

/// Portable reference for a full-width chroma block.
#[allow(clippy::too_many_arguments)]
fn portable_chroma<T: Pixel>(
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
) {
    let c = 128i32 << (bd - 8);
    let mut noise = [[0i16; BLOCK]; BLOCK];
    portable::noise_block(grain, nb, p.sx, sy, w, h, -c, c - 1, &mut noise);
    let sx = p.sx as usize;
    let sy = sy as usize;
    let lx0 = x0 << sx;
    for (i, nz) in noise.iter().enumerate().take(h) {
        let start = (y_rel + i) * stride + x0;
        let lstart = (luma_y_rel + (i << sy)) * luma_stride;
        portable::chroma_row(
            &mut plane[start..start + w],
            &nz[..w],
            &luma[lstart + lx0..lstart + frame_w],
            p,
        );
    }
}

fn check_luma<T: Pixel>(bd: u32, seed: u64) {
    let Some(avx2_tok) = Avx2Token::try_new() else {
        return;
    };
    let vbmi_tok = Avx512VbmiVlToken::try_new();
    let mut rng = Rng(seed);
    for i in 0..500 {
        let grain = gen_grain(&mut rng, bd);
        let lut = gen_lut(&mut rng);
        let nb = gen_nb(&mut rng, false, false);
        let (min, max) = gen_range(&mut rng, bd, false);
        let p = NoiseParams {
            lut: &lut,
            scaling_shift: rng.range(8, 11) as u32,
            min,
            max,
        };
        let stride = 64 + rng.range(0, 8) as usize;
        let (x0, y_rel) = (rng.range(0, 16) as usize, rng.range(0, 40) as usize);
        let h = if i < 32 {
            i + 1
        } else {
            [BLOCK, rng.range(1, 32) as usize][rng.range(0, 1) as usize]
        };
        let src = gen_pixels::<T>(&mut rng, (y_rel + h) * stride + x0 + BLOCK, bd);
        let mut want = src.clone();
        portable_luma(&mut want, stride, &grain, &nb, x0, y_rel, h, &p, bd);

        // Test AVX2 kernel directly (covers AVX2 path even on AVX-512VBMI hosts).
        let mut got = src.clone();
        if bd == 8 {
            luma_avx2_u8(&mut got, stride, &grain, &nb, x0, y_rel, h, &p, avx2_tok);
        } else {
            luma_avx2_hbd(
                &mut got, stride, &grain, &nb, x0, y_rel, h, &p, bd, avx2_tok,
            );
        }
        assert!(got == want, "luma avx2 bd {bd} nb {nb:?} h {h}");

        // Test AVX-512VBMI+VL kernel directly on 8-bit when supported.
        if bd == 8 {
            if let Some(tok) = vbmi_tok {
                let mut got = src.clone();
                luma_vbmi_u8(&mut got, stride, &grain, &nb, x0, y_rel, h, &p, tok);
                assert!(got == want, "luma vbmi bd {bd} nb {nb:?} h {h}");
            }
        }

        // Test dispatched entry point.
        let mut got = src.clone();
        assert!(luma_block(
            &mut got, stride, &grain, &nb, x0, y_rel, BLOCK, h, &p, bd
        ));
        assert!(got == want, "luma dispatch bd {bd} nb {nb:?} h {h}");
    }
}

#[test]
fn luma_matches_portable() {
    check_luma::<u8>(8, 1);
    check_luma::<u16>(8, 2);
    check_luma::<u16>(10, 3);
    check_luma::<u16>(12, 4);
}

#[test]
fn luma_all_256_byte_values() {
    let Some(avx2_tok) = Avx2Token::try_new() else {
        return;
    };
    let mut rng = Rng(99);
    let grain = gen_grain(&mut rng, 8);
    let mut lut = Box::new([0u8; 4096]);
    for i in 0..256 {
        // Distinct non-monotonic mapping so any wrong LUT lane fails immediately.
        lut[i] = ((i * 73 + 19) & 255) as u8;
    }
    let nb = gen_nb(&mut rng, false, false);
    let p = NoiseParams {
        lut: &lut,
        scaling_shift: 8,
        min: 0,
        max: 255,
    };
    let src: Vec<u8> = (0..256).map(|i| i as u8).collect();
    let mut want = src.clone();
    portable_luma(&mut want, 32, &grain, &nb, 0, 0, 8, &p, 8);

    let mut got = src.clone();
    luma_avx2_u8(&mut got, 32, &grain, &nb, 0, 0, 8, &p, avx2_tok);
    assert_eq!(got, want, "avx2 all 256 byte values");

    if let Some(tok) = Avx512VbmiVlToken::try_new() {
        let mut got = src.clone();
        luma_vbmi_u8(&mut got, 32, &grain, &nb, 0, 0, 8, &p, tok);
        assert_eq!(got, want, "vbmi all 256 byte values");
    }
}

fn check_chroma<T: Pixel>(bd: u32, seed: u64) {
    let Some(avx2_tok) = Avx2Token::try_new() else {
        return;
    };
    let vbmi_tok = Avx512VbmiVlToken::try_new();
    let mut rng = Rng(seed);
    for i in 0..1000 {
        let (sx, sy) = [(true, true), (true, false), (false, false)][i % 3];
        let grain = gen_grain(&mut rng, bd);
        let lut = gen_lut(&mut rng);
        let nb = gen_nb(&mut rng, sx, sy);
        let (min, max) = gen_range(&mut rng, bd, true);
        let p = ChromaNoiseParams {
            noise: NoiseParams {
                lut: &lut,
                scaling_shift: rng.range(8, 11) as u32,
                min,
                max,
            },
            csfl: rng.range(0, 3) == 0,
            cp: ChromaParams {
                mult: rng.range(-128, 127),
                luma_mult: rng.range(-128, 127),
                offset: rng.range(-256, 255) << (bd - 8),
            },
            pixel_max: (1 << bd) - 1,
            sx,
        };
        let n = BLOCK >> sx as usize;
        let bh = BLOCK >> sy as usize;
        let h = if i < 64 {
            (i % bh) + 1
        } else {
            [bh, rng.range(1, bh as i32) as usize][rng.range(0, 1) as usize]
        };
        let stride = 40 + rng.range(0, 8) as usize;
        let luma_stride = 72 + rng.range(0, 8) as usize;
        let x0 = rng.range(0, 4) as usize;
        let lx0 = x0 << sx as usize;
        let frame_w = lx0 + BLOCK + rng.range(0, 8) as usize;
        let (y_rel, luma_y_rel) = (rng.range(0, 8) as usize, rng.range(0, 8) as usize);
        let luma = gen_pixels::<T>(&mut rng, (luma_y_rel + 2 * h + 1) * luma_stride, bd);
        let src = gen_pixels::<T>(&mut rng, (y_rel + h) * stride + x0 + n, bd);

        let mut want = src.clone();
        portable_chroma(
            &mut want,
            stride,
            &luma,
            luma_stride,
            &grain,
            &nb,
            sy,
            x0,
            y_rel,
            luma_y_rel,
            frame_w,
            n,
            h,
            &p,
            bd,
        );

        // Test AVX2 kernel directly.
        let mut got = src.clone();
        if bd == 8 {
            chroma_avx2_u8(
                &mut got,
                stride,
                &luma,
                luma_stride,
                &grain,
                &nb,
                sy,
                x0,
                y_rel,
                luma_y_rel,
                h,
                &p,
                avx2_tok,
            );
        } else {
            chroma_avx2_hbd(
                &mut got,
                stride,
                &luma,
                luma_stride,
                &grain,
                &nb,
                sy,
                x0,
                y_rel,
                luma_y_rel,
                h,
                &p,
                bd,
                avx2_tok,
            );
        }
        assert!(
            got == want,
            "chroma avx2 bd {bd} ss {:?} csfl {} h {h} nb {nb:?}",
            (sx, sy),
            p.csfl
        );

        // Test AVX-512VBMI+VL kernel directly on 8-bit when supported.
        if bd == 8 {
            if let Some(tok) = vbmi_tok {
                let mut got = src.clone();
                chroma_vbmi_u8(
                    &mut got,
                    stride,
                    &luma,
                    luma_stride,
                    &grain,
                    &nb,
                    sy,
                    x0,
                    y_rel,
                    luma_y_rel,
                    h,
                    &p,
                    tok,
                );
                assert!(
                    got == want,
                    "chroma vbmi bd {bd} ss {:?} csfl {} h {h} nb {nb:?}",
                    (sx, sy),
                    p.csfl
                );
            }
        }

        // Test dispatched entry point.
        let mut got = src.clone();
        assert!(chroma_block(
            &mut got,
            stride,
            &luma,
            luma_stride,
            &grain,
            &nb,
            sy,
            x0,
            y_rel,
            luma_y_rel,
            frame_w,
            n,
            h,
            &p,
            bd
        ));
        assert!(
            got == want,
            "chroma dispatch bd {bd} ss {:?} csfl {} h {h} nb {nb:?}",
            (sx, sy),
            p.csfl
        );
    }
}

#[test]
fn chroma_matches_portable() {
    check_chroma::<u8>(8, 11);
    check_chroma::<u16>(8, 12);
    check_chroma::<u16>(10, 13);
    check_chroma::<u16>(12, 14);
}

#[test]
fn partial_blocks_are_left_to_the_caller() {
    let grain = Box::new([[42i16; GRAIN_W]; GRAIN_H]);
    let lut = [150u8; 4096];
    let nb = BlockNeighbourhood {
        cur: BlockOffsets::new(0, false, false),
        left: None,
        top: None,
        top_left: None,
    };
    let p = NoiseParams {
        lut: &lut,
        scaling_shift: 8,
        min: 0,
        max: 255,
    };
    let init_px = vec![77u8; 64 * 32];
    let mut px = init_px.clone();
    assert!(!luma_block(&mut px, 64, &grain, &nb, 0, 0, 31, 32, &p, 8));
    assert_eq!(px, init_px);
    // Too short buffer.
    assert!(!luma_block(
        &mut px[..64 * 31],
        64,
        &grain,
        &nb,
        0,
        0,
        32,
        32,
        &p,
        8
    ));
    assert_eq!(px, init_px);

    let cp = ChromaNoiseParams {
        noise: p,
        csfl: false,
        cp: ChromaParams {
            mult: 120,
            luma_mult: 64,
            offset: 256,
        },
        pixel_max: 255,
        sx: true,
    };
    let luma = vec![99u8; 64 * 32];
    let init_chroma = vec![55u8; 32 * 16];
    let mut chroma = init_chroma.clone();
    // Odd-width 4:2:0: `w == n` (16) and buffer lengths pass, only `lx0 + BLOCK > frame_w` fails.
    assert!(!chroma_block(
        &mut chroma,
        32,
        &luma,
        64,
        &grain,
        &nb,
        true,
        0,
        0,
        0,
        31,
        16,
        16,
        &cp,
        8,
    ));
    assert_eq!(chroma, init_chroma);
    // Partial chroma width (`w != n`).
    assert!(!chroma_block(
        &mut chroma,
        32,
        &luma,
        64,
        &grain,
        &nb,
        true,
        0,
        0,
        0,
        32,
        15,
        16,
        &cp,
        8,
    ));
    assert_eq!(chroma, init_chroma);
    // Too short chroma buffer.
    assert!(!chroma_block(
        &mut chroma[..32 * 15],
        32,
        &luma,
        64,
        &grain,
        &nb,
        true,
        0,
        0,
        0,
        32,
        16,
        16,
        &cp,
        8,
    ));
    assert_eq!(chroma, init_chroma);
    // Too short luma buffer.
    assert!(!chroma_block(
        &mut chroma,
        32,
        &luma[..64 * 30],
        64,
        &grain,
        &nb,
        true,
        0,
        0,
        0,
        32,
        16,
        16,
        &cp,
        8,
    ));
    assert_eq!(chroma, init_chroma);
    // `x0` shift overflow guard (`checked_mul`).
    assert!(!chroma_block(
        &mut chroma,
        32,
        &luma,
        64,
        &grain,
        &nb,
        true,
        usize::MAX,
        0,
        0,
        usize::MAX,
        16,
        16,
        &cp,
        8,
    ));
    assert_eq!(chroma, init_chroma);
}

#[test]
fn apply_band_smoke_with_odd_dims() {
    let mut params = FilmGrainParams {
        apply_grain: true,
        grain_seed: 12345,
        num_y_points: 2,
        num_cb_points: 2,
        num_cr_points: 2,
        grain_scaling_minus_8: 1,
        cb_mult: 192,
        cb_luma_mult: 64,
        cb_offset: 256,
        cr_mult: 192,
        cr_luma_mult: 64,
        cr_offset: 256,
        overlap_flag: true,
        ..Default::default()
    };
    params.point_y_value[..2].copy_from_slice(&[0, 255]);
    params.point_y_scaling[..2].copy_from_slice(&[10, 200]);
    params.point_cb_value[..2].copy_from_slice(&[0, 255]);
    params.point_cb_scaling[..2].copy_from_slice(&[20, 180]);
    params.point_cr_value[..2].copy_from_slice(&[0, 255]);
    params.point_cr_scaling[..2].copy_from_slice(&[30, 160]);
    let fg = FilmGrain::new(&params, 8, false, true, true, false);
    let (w, h) = (75usize, 69usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut y = vec![128u8; w * h];
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];
    fg.apply_band(&mut [&mut y, &mut u, &mut v], &[w, cw, cw], 0, h, w, h);
    // Verify grain actually modified samples.
    assert!(y.iter().any(|&p| p != 128));
    assert!(u.iter().any(|&p| p != 128));
    assert!(v.iter().any(|&p| p != 128));
}

/// Microbenchmark of luma + chroma film grain application on a 1920x1088
/// frame (`std::simd` vs AVX2 vs AVX-512VBMI+VL) and optionally real libaom
/// film-grain IVF vectors (`FG_IVF_DIR`).
#[test]
#[ignore]
fn bench_film_grain() {
    #[derive(Clone, Copy)]
    enum Mode {
        Simd,
        Avx2,
        Vbmi,
    }
    fn run<T: Pixel>(bd: u32, sx: bool, sy: bool, mode: Mode) -> f64 {
        let mut rng = Rng(7);
        let (w, h) = (1920usize, 1088usize);
        let (cw, ch) = (w >> sx as usize, h >> sy as usize);
        let (bw, bh) = (BLOCK >> sx as usize, BLOCK >> sy as usize);
        let grain = gen_grain(&mut rng, bd);
        let lut = gen_lut(&mut rng);
        let p = NoiseParams {
            lut: &lut,
            scaling_shift: 10,
            min: 0,
            max: (1 << bd) - 1,
        };
        let cp = ChromaNoiseParams {
            noise: NoiseParams {
                lut: &lut,
                scaling_shift: 10,
                min: 0,
                max: (1 << bd) - 1,
            },
            csfl: false,
            cp: ChromaParams {
                mult: 100,
                luma_mult: -60,
                offset: 10 << (bd - 8),
            },
            pixel_max: (1 << bd) - 1,
            sx,
        };
        let mut luma = gen_pixels::<T>(&mut rng, w * h, bd);
        let mut cb = gen_pixels::<T>(&mut rng, cw * ch, bd);
        let mut cr = gen_pixels::<T>(&mut rng, cw * ch, bd);
        let avx2_tok = Avx2Token::try_new();
        let vbmi_tok = Avx512VbmiVlToken::try_new();
        let nbs_c: Vec<BlockNeighbourhood> = (0..(h / BLOCK) * (w / BLOCK))
            .map(|_| gen_nb(&mut rng, sx, sy))
            .collect();
        let nbs_y: Vec<BlockNeighbourhood> = (0..(h / BLOCK) * (w / BLOCK))
            .map(|_| gen_nb(&mut rng, false, false))
            .collect();
        let iters = 20;
        let start = std::time::Instant::now();
        for _ in 0..iters {
            let mut idx = 0;
            for by in 0..h / BLOCK {
                for bx in 0..w / BLOCK {
                    let nbc = &nbs_c[idx];
                    let nby = &nbs_y[idx];
                    idx += 1;
                    let (cx0, cy) = (bx * bw, by * bh);
                    let (lx0, ly) = (bx * BLOCK, by * BLOCK);
                    for plane in [&mut cb, &mut cr] {
                        match mode {
                            Mode::Simd => match bd {
                                8 => simd::chroma_block_bd::<T, 8>(
                                    plane, cw, &luma, w, &grain, nbc, sy, cx0, cy, ly, w, bw, bh,
                                    &cp,
                                ),
                                10 => simd::chroma_block_bd::<T, 10>(
                                    plane, cw, &luma, w, &grain, nbc, sy, cx0, cy, ly, w, bw, bh,
                                    &cp,
                                ),
                                _ => simd::chroma_block_bd::<T, 12>(
                                    plane, cw, &luma, w, &grain, nbc, sy, cx0, cy, ly, w, bw, bh,
                                    &cp,
                                ),
                            },
                            Mode::Avx2 => {
                                let tok = avx2_tok.unwrap();
                                if bd == 8 {
                                    chroma_avx2_u8(
                                        plane, cw, &luma, w, &grain, nbc, sy, cx0, cy, ly, bh, &cp,
                                        tok,
                                    );
                                } else {
                                    chroma_avx2_hbd(
                                        plane, cw, &luma, w, &grain, nbc, sy, cx0, cy, ly, bh, &cp,
                                        bd, tok,
                                    );
                                }
                            }
                            Mode::Vbmi => {
                                let tok = vbmi_tok.unwrap();
                                chroma_vbmi_u8(
                                    plane, cw, &luma, w, &grain, nbc, sy, cx0, cy, ly, bh, &cp, tok,
                                );
                            }
                        }
                    }
                    match mode {
                        Mode::Simd => match bd {
                            8 => simd::luma_block_bd::<T, 8>(
                                &mut luma, w, &grain, nby, lx0, ly, BLOCK, BLOCK, &p,
                            ),
                            10 => simd::luma_block_bd::<T, 10>(
                                &mut luma, w, &grain, nby, lx0, ly, BLOCK, BLOCK, &p,
                            ),
                            _ => simd::luma_block_bd::<T, 12>(
                                &mut luma, w, &grain, nby, lx0, ly, BLOCK, BLOCK, &p,
                            ),
                        },
                        Mode::Avx2 => {
                            let tok = avx2_tok.unwrap();
                            if bd == 8 {
                                luma_avx2_u8(&mut luma, w, &grain, nby, lx0, ly, BLOCK, &p, tok);
                            } else {
                                luma_avx2_hbd(
                                    &mut luma, w, &grain, nby, lx0, ly, BLOCK, &p, bd, tok,
                                );
                            }
                        }
                        Mode::Vbmi => {
                            let tok = vbmi_tok.unwrap();
                            luma_vbmi_u8(&mut luma, w, &grain, nby, lx0, ly, BLOCK, &p, tok);
                        }
                    }
                }
            }
        }
        start.elapsed().as_secs_f64() * 1e3 / iters as f64
    }
    if Avx2Token::try_new().is_none() {
        return;
    }
    let has_vbmi = Avx512VbmiVlToken::try_new().is_some();
    for (label, sx, sy) in [("4:2:0", true, true), ("4:4:4", false, false)] {
        let s8 = run::<u8>(8, sx, sy, Mode::Simd);
        let a8 = run::<u8>(8, sx, sy, Mode::Avx2);
        let v8 = if has_vbmi { run::<u8>(8, sx, sy, Mode::Vbmi) } else { f64::NAN };
        println!(
            "1080p {label}  8-bit: std::simd {s8:.3} ms | avx2 {a8:.3} ms ({:.2}x) \
             | vbmi_ymm {v8:.3} ms ({:.2}x)",
            s8 / a8,
            s8 / v8
        );
        for bd in [10u32, 12] {
            let s = run::<u16>(bd, sx, sy, Mode::Simd);
            let a = run::<u16>(bd, sx, sy, Mode::Avx2);
            println!(
                "1080p {label} {bd:>2}-bit: std::simd {s:.3} ms | avx2 {a:.3} ms ({:.2}x)",
                s / a
            );
        }
    }
    if let Ok(dir) = std::env::var("FG_IVF_DIR") {
        use crate::decoder::av1::{decode, DecodeOptions};
        for name in [
            "av1-1-b8-23-film_grain-50.ivf",
            "av1-1-b10-23-film_grain-50.ivf",
        ] {
            let Ok(data) = std::fs::read(format!("{dir}/{name}")) else {
                continue;
            };
            if data.len() < 44 {
                continue;
            }
            let sz = u32::from_le_bytes([data[32], data[33], data[34], data[35]]) as usize;
            let Some(frame) = data.get(44..44 + sz) else {
                continue;
            };
            let iters = 200;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                let _ = decode(frame, &DecodeOptions::default()).unwrap();
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("ivf {name}: {ms:.3} ms/frame");
        }
    }
}
