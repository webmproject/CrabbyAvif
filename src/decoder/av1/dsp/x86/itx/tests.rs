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

use super::*;
use crate::decoder::av1::dsp::itx as portable;
use crate::decoder::av1::dsp::simd::itx::ITX_BUF_ZERO;
use crate::decoder::av1::dsp::x86;
use crate::decoder::av1::pixel::Pixel;
use crate::decoder::av1::types::TxSize;

/// Small deterministic PRNG (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[lo, hi]`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo + 1) as u64)) as i64
    }
}

fn dims(tx_size: TxSize) -> (usize, usize) {
    (
        1 << TX_WIDTH_LOG2[tx_size.idx()],
        1 << TX_HEIGHT_LOG2[tx_size.idx()],
    )
}

/// Transform types whose 1D components are defined for this size.
fn types_for(tx_size: TxSize) -> Vec<TxType> {
    let (w, h) = dims(tx_size);
    TxType::ALL
        .iter()
        .copied()
        .filter(|&t| {
            let (c, r) = tx1d_kinds(t);
            let ok = |k: Tx1d, n: usize| match k {
                Tx1d::Dct => true,
                Tx1d::Adst => n <= 16,
                Tx1d::Identity => n <= 32,
            };
            ok(c, h) && ok(r, w)
        })
        .collect()
}

/// Number of coefficient distributions of [`gen_coeffs`].
const DISTS: u32 = 8;

/// Coefficient blocks: 0 DC only, 1 sparse in a sub-block, 2 dense small,
/// 3 full Dequant range (non-conformant), 4 sparse at the range limits,
/// 5 first row / column only, 6 dense with larger values, 7 a few large
/// values in the top-left corner.
fn gen_coeffs(rng: &mut Rng, dist: u32, tw: usize, th: usize, bd: u32) -> (Vec<i32>, usize) {
    let max = (1i64 << (7 + bd)) - 1;
    let min = -(1i64 << (7 + bd));
    let mut c = vec![0i32; tw * th];
    let mut eob = tw * th;
    let extreme = |rng: &mut Rng| match rng.range(0, 3) {
        0 => min,
        1 => max,
        _ => rng.range(min, max),
    } as i32;
    match dist {
        0 => {
            c[0] = rng.range(min, max) as i32;
            eob = 1;
        }
        1 => {
            let (sub, tier_eob) = match rng.range(0, 3) {
                0 => (4usize, 4usize),
                1 => (8, 36),
                2 => (16, 136),
                _ => (32, tw * th),
            };
            let (mr, mc) = (th.min(sub), tw.min(sub));
            eob = tier_eob
                .max((mr - 1) * tw + mc)
                .max((mc - 1) * th + mr)
                .min(tw * th);
            let amp = 1i64 << (bd + rng.range(0, 6) as u32);
            for _ in 0..rng.range(1, 8) {
                let i = rng.range(0, mr as i64 - 1) as usize;
                let j = rng.range(0, mc as i64 - 1) as usize;
                c[i * tw + j] = rng.range(-amp, amp).clamp(min, max) as i32;
            }
        }
        2 | 6 => {
            let e = if dist == 2 { rng.range(-2, 3) } else { rng.range(3, 4) };
            let amp = 1i64 << (bd as i64 + e) as u32;
            for v in &mut c {
                *v = rng.range(-amp, amp).clamp(min, max) as i32;
            }
        }
        3 => {
            for v in &mut c {
                *v = extreme(rng);
            }
        }
        4 => {
            for _ in 0..rng.range(1, 6) {
                let i = rng.range(0, th as i64 - 1) as usize;
                let j = rng.range(0, tw as i64 - 1) as usize;
                c[i * tw + j] = extreme(rng);
            }
        }
        5 => {
            let row = rng.range(0, 1) == 0;
            for k in 0..if row { tw } else { th } {
                if rng.range(0, 1) == 0 {
                    c[if row { k } else { k * tw }] = rng.range(min / 8, max / 8) as i32;
                }
            }
        }
        _ => {
            for _ in 0..rng.range(1, 4) {
                let i = rng.range(0, th.min(4) as i64 - 1) as usize;
                let j = rng.range(0, tw.min(4) as i64 - 1) as usize;
                c[i * tw + j] = rng.range(min / 2, max / 2) as i32;
            }
        }
    }
    (c, eob)
}

/// Runs one random block through `f` and the portable kernel. Returns
/// whether the outputs must match: always if `exact` (`i32` kernels) or
/// for 12 bits, for conformant inputs otherwise (16-bit intermediates
/// only match the spec for those).
fn run_case<T: Pixel>(
    rng: &mut Rng,
    f: &dyn Fn(usize, usize, &mut [T], usize, &mut [i32; 1024], usize),
    tx_size: TxSize,
    tx_type: TxType,
    dist: u32,
    bd: u32,
    exact: bool,
) -> bool {
    let (w, h) = dims(tx_size);
    let (tw, th) = (w.min(32), h.min(32));
    let (coeffs, eob) = gen_coeffs(rng, dist, tw, th, bd);
    let stride = w + rng.range(0, 9) as usize;
    let pix_max = (1i64 << bd) - 1;
    let frame: Vec<T> = (0..(h - 1) * stride + w)
        .map(|_| T::from_i32(rng.range(0, pix_max) as i32))
        .collect();
    let mut want = frame.clone();
    portable::conformance::take_violated();
    let mut c_want = coeffs.clone();
    portable::inv_txfm_add(
        &mut want,
        stride,
        &mut c_want,
        tx_size,
        tx_type,
        false,
        eob,
        bd,
    );
    let conformant = !portable::conformance::take_violated();
    let mut got = frame;
    let mut c_got = [0i32; 1024];
    c_got[..coeffs.len()].copy_from_slice(&coeffs);
    f(
        tx_size as usize,
        tx_type as usize,
        &mut got,
        stride,
        &mut c_got,
        eob | (tx_type as usize) << 16,
    );
    let must_match = exact || bd > 10 || conformant;
    if must_match {
        assert!(
            got == want,
            "mismatch: {tx_size:?} {tx_type:?} dist {dist} bd={bd} eob={eob} \
             stride={stride} {coeffs:?}\n got {:?}\nwant {:?}",
            got.iter().map(|p| p.to_i32()).collect::<Vec<_>>(),
            want.iter().map(|p| p.to_i32()).collect::<Vec<_>>()
        );
    }
    assert!(c_got.iter().all(|&c| c == 0), "coeffs not cleared");
    must_match
}

fn tiers() -> Vec<Tier> {
    [Tier::Avx2, Tier::Avx512]
        .into_iter()
        .filter(|&t| t <= Tier::detect())
        .collect()
}

fn run_hbd(bd: u32, seed: u64) {
    for tier in tiers() {
        let mut dsp = Dsp::<u16>::simd(bd);
        x86::init(&mut dsp, bd, tier);
        let Some(tbl) = dsp.itx else {
            panic!("no itx table");
        };
        let f = |s: usize, t: usize, d: &mut [u16], st: usize, c: &mut [i32; 1024], e: usize| {
            tbl[s][t](d, st, c, e, &mut { ITX_BUF_ZERO })
        };
        let mut rng = Rng(seed);
        let (mut ok, mut n) = (0, 0);
        for &tx_size in TxSize::ALL {
            let (w, h) = dims(tx_size);
            let iters = if w * h >= 2048 { 3 } else { 10 };
            for tx_type in types_for(tx_size) {
                for dist in 0..DISTS {
                    for _ in 0..iters {
                        ok += run_case(
                            &mut rng,
                            &f,
                            tx_size,
                            tx_type,
                            dist,
                            bd,
                            bd == 12 && w >= 8 && h >= 8,
                        ) as usize;
                        n += 1;
                    }
                }
            }
        }
        assert!(ok * 10 >= n * 6, "{ok}/{n} compared");
    }
}

#[test]
fn hbd_matches_portable_12bit() {
    run_hbd(12, 0x5555_aaaa_3333_cccc);
}

/// The AVX2 high bit depth kernel handles (does not fall back on) every
/// 10-bit block and the 12-bit blocks with small coefficients.
#[test]
fn hbd_avx2_handles_blocks() {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    fn run<const BD: u32, const S: usize, const W: usize, const H: usize, const NV: usize>(
        token: Avx2Token,
    ) {
        let mut rng = Rng(S as u64 + 1);
        for tx_type in types_for(TxSize::ALL[S]) {
            for dist in [0, 1, 2, 5, 7] {
                let (tw, th) = (W.min(32), H.min(32));
                let (coeffs, eob) = gen_coeffs(&mut rng, dist, tw, th, BD);
                let eob_type = eob | (tx_type as usize) << 16;
                let Some(b) = block_info(eob_type, S) else {
                    panic!("no block info");
                };
                let mut c = [0i32; 1024];
                c[..coeffs.len()].copy_from_slice(&coeffs);
                let mut dst = vec![0u16; W * H];
                let row_fits = b.dc.is_some()
                    || b.row_kind == Tx1d::Identity
                    || coeffs.chunks(tw).all(|r| {
                        r.iter().map(|v| v.unsigned_abs() as u64).sum::<u64>()
                            <= hbd_avx2::I32_ROW_L1_MAX as u64
                    });
                let handled = hbd_avx2::transform::<BD, W, H, NV>(&mut dst, W, &mut c, &b, token);
                assert_eq!(handled, BD <= 10 || row_fits, "{tx_type:?} dist {dist}");
            }
        }
    }
    run::<10, 1, 8, 8, 8>(token);
    run::<10, 3, 32, 32, 128>(token);
    run::<10, 4, 64, 64, 256>(token);
    run::<10, 7, 8, 16, 16>(token);
    run::<10, 16, 32, 8, 32>(token);
    run::<12, 2, 16, 16, 32>(token);
    run::<12, 18, 64, 16, 128>(token);

    // Exact I32_ROW_L1_MAX vs I32_ROW_L1_MAX + 1 (including in a second
    // row group) and fallback leaves `dst` and `coeffs` untouched.
    let Some(b) = block_info(256 | (TxType::DCT_DCT as usize) << 16, 2) else {
        panic!("no block info");
    };
    for row in [0usize, 8] {
        let mut c_fit = [0i32; 1024];
        c_fit[row * 16] = 1 << 16;
        c_fit[row * 16 + 1] = hbd_avx2::I32_ROW_L1_MAX - (1 << 16);
        let mut dst_fit = vec![123u16; 16 * 16];
        assert!(hbd_avx2::transform::<12, 16, 16, 32>(
            &mut dst_fit,
            16,
            &mut c_fit,
            &b,
            token
        ));

        let mut c_over = [0i32; 1024];
        c_over[row * 16] = 1 << 16;
        c_over[row * 16 + 1] = hbd_avx2::I32_ROW_L1_MAX - (1 << 16) + 1;
        let c_orig = c_over;
        let mut dst_over = vec![123u16; 16 * 16];
        assert!(!hbd_avx2::transform::<12, 16, 16, 32>(
            &mut dst_over,
            16,
            &mut c_over,
            &b,
            token
        ));
        assert_eq!(dst_over, vec![123u16; 16 * 16]);
        assert_eq!(c_over, c_orig);
    }
}

/// The 16-bit lane kernels handle (do not fall back on) 12-bit blocks
/// with small coefficients (except for identity rows), match the
/// portable output, and leave `dst` and `coeffs` unchanged on fallback.
#[test]
fn s16_handles_small_blocks() {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    type Kernel<'a> = &'a dyn Fn(&mut [u16], &mut [i32; 1024], &BlockInfo) -> bool;
    fn run(s: usize, w: usize, h: usize, f: Kernel) {
        let mut rng = Rng(s as u64 + 7);
        let tx_size = TxSize::ALL[s];
        let (tw, th) = (w.min(32), h.min(32));
        for tx_type in types_for(tx_size) {
            let (_, row_kind) = tx1d_kinds(tx_type);
            let want_handled = row_kind != Tx1d::Identity;
            for _ in 0..8 {
                let (coeffs, eob) = gen_coeffs(&mut rng, 2, tw, th, 4);
                let Some(b) = block_info(eob | (tx_type as usize) << 16, s) else {
                    panic!("no block info");
                };
                let frame: Vec<u16> = (0..w * h).map(|_| rng.range(0, 4095) as u16).collect();
                let mut got = frame.clone();
                let mut c = [0i32; 1024];
                c[..coeffs.len()].copy_from_slice(&coeffs);
                let c_orig = c;
                assert_eq!(f(&mut got, &mut c, &b), want_handled, "{tx_type:?}");
                if want_handled {
                    let mut want = frame;
                    let mut cw = coeffs;
                    portable::inv_txfm_add(&mut want, w, &mut cw, tx_size, tx_type, false, eob, 12);
                    assert_eq!(got, want, "{tx_size:?} {tx_type:?}");
                    assert!(c.iter().all(|&v| v == 0), "coeffs not cleared");
                } else {
                    assert_eq!(got, frame, "{tx_size:?} {tx_type:?} dst modified");
                    assert_eq!(c, c_orig, "{tx_size:?} {tx_type:?} coeffs modified");
                }
            }
        }
    }
    run(1, 8, 8, &|d, c, b| {
        avx2_x128::transform::<8, 8, 8>(d, 8, c, b, token)
    });
    run(8, 16, 8, &|d, c, b| {
        avx2_x128::transform::<16, 8, 16>(d, 16, c, b, token)
    });
    run(2, 16, 16, &|d, c, b| {
        avx2_x256::transform::<16, 16, 16>(d, 16, c, b, token)
    });
    run(3, 32, 32, &|d, c, b| {
        avx2_x256::transform::<32, 32, 64>(d, 32, c, b, token)
    });
    run(4, 64, 64, &|d, c, b| {
        avx2_x256::transform::<64, 64, 128>(d, 64, c, b, token)
    });
    run(18, 64, 16, &|d, c, b| {
        avx2_x256::transform::<64, 16, 64>(d, 64, c, b, token)
    });
}

/// Row and column L1 boundaries at `S16_ROW_L1_MAX` (handled and exact)
/// and `S16_ROW_L1_MAX + 1` (falls back with `dst` and `coeffs`
/// unchanged).
#[test]
fn s16_l1_boundary() {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    type Kernel<'a> = &'a dyn Fn(&mut [u16], &mut [i32; 1024], &BlockInfo) -> bool;
    fn check(
        s: usize,
        w: usize,
        h: usize,
        coeffs: &[i32],
        eob: usize,
        want_handled: bool,
        f: Kernel,
        label: &str,
    ) {
        let tx_size = TxSize::ALL[s];
        let tx_type = TxType::DCT_DCT;
        let Some(b) = block_info(eob | (tx_type as usize) << 16, s) else {
            panic!("no block info");
        };
        let frame: Vec<u16> = (0..w * h).map(|i| ((i * 257) & 4095) as u16).collect();
        let mut got = frame.clone();
        let mut c = [0i32; 1024];
        c[..coeffs.len()].copy_from_slice(coeffs);
        let c_orig = c;
        assert_eq!(f(&mut got, &mut c, &b), want_handled, "{label}");
        if want_handled {
            let mut want = frame;
            let mut cw = coeffs.to_vec();
            portable::inv_txfm_add(&mut want, w, &mut cw, tx_size, tx_type, false, eob, 12);
            assert_eq!(got, want, "{label}");
            assert!(c.iter().all(|&v| v == 0), "{label}: coeffs not cleared");
        } else {
            assert_eq!(got, frame, "{label}: dst modified");
            assert_eq!(c, c_orig, "{label}: coeffs modified");
        }
    }

    let lim = S16_ROW_L1_MAX as i32;
    let a = lim / 2;
    let b = lim - a;

    // 8x8 (`avx2_x128`): row L1 == lim vs lim + 1.
    let x128 = |d: &mut [u16], c: &mut [i32; 1024], bi: &BlockInfo| {
        avx2_x128::transform::<8, 8, 8>(d, 8, c, bi, token)
    };
    let mut c8 = vec![0i32; 64];
    c8[0] = a;
    c8[1] = -b;
    check(1, 8, 8, &c8, 2, true, &x128, "x128 row == max");
    c8[1] = -(b + 1);
    check(1, 8, 8, &c8, 2, false, &x128, "x128 row == max + 1");

    // 8x8 (`avx2_x128`): column L1 == lim vs lim + 1 (`4 * 8159 + 4` vs `+ 5`).
    c8.fill(0);
    for r in 0..4 {
        c8[r * 8] = 23080;
    }
    c8[4 * 8] = 11;
    check(1, 8, 8, &c8, 8 * 4 + 1, true, &x128, "x128 col == max");
    c8[4 * 8] = 13;
    check(1, 8, 8, &c8, 8 * 4 + 1, false, &x128, "x128 col == max + 1");

    // 16x16 (`avx2_x256`): row L1 == lim vs lim + 1.
    let x256 = |d: &mut [u16], c: &mut [i32; 1024], bi: &BlockInfo| {
        avx2_x256::transform::<16, 16, 16>(d, 16, c, bi, token)
    };
    let mut c16 = vec![0i32; 256];
    c16[0] = a;
    c16[1] = -b;
    check(2, 16, 16, &c16, 2, true, &x256, "x256 row == max");
    c16[1] = -(b + 1);
    check(2, 16, 16, &c16, 2, false, &x256, "x256 row == max + 1");

    // 16x16 (`avx2_x256`): column L1 == lim vs lim + 1 (`8 * 4080` vs `7 * 4080 + 4081`).
    c16.fill(0);
    for r in 0..8 {
        c16[r * 16] = 23080;
    }
    check(2, 16, 16, &c16, 16 * 7 + 1, true, &x256, "x256 col == max");
    c16[0] = 23085;
    check(
        2,
        16,
        16,
        &c16,
        16 * 7 + 1,
        false,
        &x256,
        "x256 col == max + 1",
    );
}

/// 12-bit DC-only blocks at the `Dequant` limits, including `IDTX` with
/// `H == 32` whose residual reaches `±32768` (outside `i16`) and `H_DCT`
/// (`±32761`).
#[test]
fn s16_dc_only_extreme() {
    for tier in tiers() {
        let mut dsp = Dsp::<u16>::simd(12);
        x86::init(&mut dsp, 12, tier);
        let Some(tbl) = dsp.itx else {
            panic!("no itx table");
        };
        for tx_size in [TxSize::Tx8x32, TxSize::Tx16x32, TxSize::Tx32x32] {
            let (w, h) = dims(tx_size);
            for tx_type in [TxType::DCT_DCT, TxType::H_DCT, TxType::V_DCT, TxType::IDTX] {
                for c0 in [-(1i32 << 19), (1i32 << 19) - 1] {
                    let frame: Vec<u16> = (0..w * h).map(|i| ((i * 257) & 4095) as u16).collect();
                    let mut want = frame.clone();
                    let mut cw = vec![0i32; w.min(32) * h.min(32)];
                    cw[0] = c0;
                    portable::inv_txfm_add(&mut want, w, &mut cw, tx_size, tx_type, false, 1, 12);
                    let mut got = frame;
                    let mut cg = [0i32; 1024];
                    cg[0] = c0;
                    tbl[tx_size as usize][tx_type as usize](
                        &mut got,
                        w,
                        &mut cg,
                        1 | (tx_type as usize) << 16,
                        &mut { ITX_BUF_ZERO },
                    );
                    assert_eq!(got, want, "{tx_size:?} {tx_type:?} c0={c0}");
                    assert!(cg.iter().all(|&v| v == 0));
                }
            }
        }
    }
}

/// Square-path column-L1 overflow fallback: every row has L1 sum <=
/// `S16_ROW_L1_MAX` while the transposed column L1 exceeds it, so the
/// 16-bit kernel must return `false` leaving `dst` and `coeffs` intact.
#[test]
fn s16_square_col_l1_overflow_falls_back() {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    fn check<const S: usize, const L: usize>(
        f: &dyn Fn(&mut [u16], usize, &mut [i32; 1024], &BlockInfo) -> bool,
    ) {
        let Some(b) = block_info((L * L) | (TxType::DCT_DCT as usize) << 16, S) else {
            panic!("no block info");
        };
        let mut coeffs = [0i32; 1024];
        for y in 0..L {
            coeffs[y * L] = 15_000;
        }
        let orig_coeffs = coeffs;
        let stride = L + 5;
        let orig_dst: Vec<u16> = (0..(L - 1) * stride + L)
            .map(|i| ((i * 131) & 4095) as u16)
            .collect();
        let mut dst = orig_dst.clone();
        assert!(!f(&mut dst, stride, &mut coeffs, &b));
        assert_eq!(dst, orig_dst);
        assert_eq!(coeffs, orig_coeffs);
    }
    check::<1, 8>(&|d, st, c, b| avx2_x128::transform::<8, 8, 8>(d, st, c, b, token));
    check::<2, 16>(&|d, st, c, b| avx2_x256::transform::<16, 16, 16>(d, st, c, b, token));
}

/// Benchmark on real blocks dumped from a corpus (`ITX_SAMPLES=<dir>` of
/// files of records `bd: u8, tx_size: u8, tx_type: u8, eob: u16 LE,
/// tw * th coefficients: i32 LE`): ns per block of the `std::simd` and
/// x86 entries, per bit depth and size.
#[test]
#[ignore]
fn bench_itx_real() {
    use std::collections::BTreeMap;
    use std::time::Instant;
    let Ok(dir) = std::env::var("ITX_SAMPLES") else {
        return;
    };
    let mut groups: BTreeMap<(u8, usize), Vec<(usize, usize, Vec<i32>)>> = BTreeMap::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(d) = std::fs::read(e.path()) else {
            continue;
        };
        let mut p = 0;
        while p + 5 <= d.len() {
            let (bd, s, t) = (d[p], d[p + 1] as usize, d[p + 2] as usize);
            let eob = u16::from_le_bytes([d[p + 3], d[p + 4]]) as usize;
            p += 5;
            let (w, h) = dims(TxSize::ALL[s]);
            let n = w.min(32) * h.min(32);
            if p + 4 * n > d.len() {
                break;
            }
            let c = (0..n)
                .map(|k| {
                    i32::from_le_bytes([
                        d[p + 4 * k],
                        d[p + 4 * k + 1],
                        d[p + 4 * k + 2],
                        d[p + 4 * k + 3],
                    ])
                })
                .collect();
            p += 4 * n;
            groups.entry((bd, s)).or_default().push((t, eob, c));
        }
    }
    let ib = std::cell::RefCell::new(ITX_BUF_ZERO);
    let mut tot = [0f64; 3];
    for ((bd, s), blocks) in &groups {
        let (w, h) = dims(TxSize::ALL[*s]);
        let reps = (200_000 / blocks.len().max(1)).clamp(1, 1000);
        let mut res = vec![];
        for tier in [Tier::Baseline, Tier::Avx2, Tier::detect()] {
            let mut frame8 = vec![128u8; w * h];
            let mut frame16 = vec![512u16; w * h];
            let t0;
            if *bd == 8 {
                let mut dsp = Dsp::<u8>::simd(8);
                x86::init(&mut dsp, 8, tier);
                let Some(tbl) = dsp.itx16 else { return };
                let mut c16 = [0i16; 1024];
                t0 = Instant::now();
                for _ in 0..reps {
                    for (t, eob, c) in blocks {
                        for (d, &v) in c16.iter_mut().zip(c) {
                            *d = v as i16;
                        }
                        tbl[*s][*t](
                            &mut frame8,
                            w,
                            &mut c16,
                            eob | t << 16,
                            &mut ib.borrow_mut(),
                        );
                    }
                }
            } else {
                let mut dsp = Dsp::<u16>::simd(*bd as u32);
                x86::init(&mut dsp, *bd as u32, tier);
                let Some(tbl) = dsp.itx else { return };
                let mut c32 = [0i32; 1024];
                t0 = Instant::now();
                for _ in 0..reps {
                    for (t, eob, c) in blocks {
                        c32[..c.len()].copy_from_slice(c);
                        tbl[*s][*t](
                            &mut frame16,
                            w,
                            &mut c32,
                            eob | t << 16,
                            &mut ib.borrow_mut(),
                        );
                    }
                }
            }
            res.push(t0.elapsed().as_nanos() as f64 / (reps * blocks.len()) as f64);
        }
        for k in 0..3 {
            tot[k] += res[k] * blocks.len() as f64;
        }
        println!(
            "{bd}-bit {w}x{h} n={}: simd {:.0}ns avx2 {:.0}ns best {:.0}ns  \
             (weighted ms: {:.2} -> {:.2})",
            blocks.len(),
            res[0],
            res[1],
            res[2],
            res[0] * blocks.len() as f64 / 1e6,
            res[2] * blocks.len() as f64 / 1e6
        );
    }
    println!(
        "total weighted ms: simd {:.2} avx2 {:.2} best {:.2}",
        tot[0] / 1e6,
        tot[1] / 1e6,
        tot[2] / 1e6
    );
}

#[test]
fn lossless_wht4x4_avx2_matches_portable() {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    let mut rng = Rng(0x2026_1212_aaaa_bbbb);
    // 8-bit u8 including extreme i16 inputs (i16::MIN, i16::MAX).
    for iter in 0..512 {
        let stride = 4 + (iter % 5) * 8;
        let mut coeffs16 = [0i16; 1024];
        let mut coeffs32 = [0i32; 1024];
        for i in 0..16 {
            let v = match iter {
                0 => {
                    if i % 4 < 2 {
                        i16::MAX
                    } else {
                        i16::MIN
                    }
                }
                1 => {
                    if i == 0 {
                        4
                    } else {
                        0
                    }
                }
                _ => rng.range(i16::MIN as i64, i16::MAX as i64) as i16,
            };
            coeffs16[i] = v;
            coeffs32[i] = v as i32;
        }
        let mut want = vec![0u8; stride * 4];
        for px in &mut want {
            *px = rng.range(0, 255) as u8;
        }
        let mut got = want.clone();
        portable::inv_txfm_add(
            &mut want,
            stride,
            &mut coeffs32,
            TxSize::Tx4x4,
            TxType::DCT_DCT,
            true,
            16,
            8,
        );
        assert!(inv_wht4x4_add_u8_avx2(
            &mut got,
            stride,
            &mut coeffs16,
            token
        ));
        assert_eq!(got, want, "u8 iter {iter}");
        assert!(coeffs16[..16].iter().all(|&x| x == 0));
    }

    // 8/10/12-bit u16 including full cf_max range.
    for bd in [8u32, 10, 12] {
        let cf_max = (1i64 << (7 + bd)) - 1;
        let cf_min = -(1i64 << (7 + bd));
        let px_max = (1i64 << bd) - 1;
        for iter in 0..256 {
            let stride = 4 + (iter % 5) * 8;
            let mut c_want = [0i32; 1024];
            let mut c_got = [0i32; 1024];
            for i in 0..16 {
                let v = if iter == 0 {
                    if i % 2 == 0 {
                        cf_max as i32
                    } else {
                        cf_min as i32
                    }
                } else {
                    rng.range(cf_min, cf_max) as i32
                };
                c_want[i] = v;
                c_got[i] = v;
            }
            let mut want = vec![0u16; stride * 4];
            for px in &mut want {
                *px = rng.range(0, px_max) as u16;
            }
            let mut got = want.clone();
            portable::inv_txfm_add(
                &mut want,
                stride,
                &mut c_want,
                TxSize::Tx4x4,
                TxType::DCT_DCT,
                true,
                16,
                bd,
            );
            assert!(inv_wht4x4_add_u16_avx2(
                &mut got, stride, &mut c_got, bd, token
            ));
            assert_eq!(got, want, "u16 bd={bd} iter {iter}");
            assert!(c_got[..16].iter().all(|&x| x == 0));
        }
    }

    // Exact minimum length (`3 * stride + 4`) succeeds; short slices and `stride < 4` fail
    // without touching coefficients.
    let stride = 8usize;
    let mut coeffs16 = [7i16; 1024];
    let mut short_u8 = vec![0u8; 3 * stride + 3];
    assert!(!inv_wht4x4_add_u8_avx2(
        &mut short_u8,
        stride,
        &mut coeffs16,
        token
    ));
    assert!(coeffs16[..16].iter().all(|&x| x == 7));
    let mut bad_stride_u8 = vec![0u8; 16];
    assert!(!inv_wht4x4_add_u8_avx2(
        &mut bad_stride_u8,
        3,
        &mut coeffs16,
        token
    ));
    assert!(coeffs16[..16].iter().all(|&x| x == 7));
    let mut exact_u8 = vec![10u8; 3 * stride + 4];
    assert!(inv_wht4x4_add_u8_avx2(
        &mut exact_u8,
        stride,
        &mut coeffs16,
        token
    ));
    assert!(coeffs16[..16].iter().all(|&x| x == 0));

    let mut coeffs32 = [7i32; 1024];
    let mut short_u16 = vec![0u16; 3 * stride + 3];
    assert!(!inv_wht4x4_add_u16_avx2(
        &mut short_u16,
        stride,
        &mut coeffs32,
        10,
        token
    ));
    assert!(coeffs32[..16].iter().all(|&x| x == 7));
    let mut bad_stride_u16 = vec![0u16; 16];
    assert!(!inv_wht4x4_add_u16_avx2(
        &mut bad_stride_u16,
        3,
        &mut coeffs32,
        10,
        token
    ));
    assert!(coeffs32[..16].iter().all(|&x| x == 7));
    let mut exact_u16 = vec![10u16; 3 * stride + 4];
    assert!(inv_wht4x4_add_u16_avx2(
        &mut exact_u16,
        stride,
        &mut coeffs32,
        10,
        token
    ));
    assert!(coeffs32[..16].iter().all(|&x| x == 0));
}
