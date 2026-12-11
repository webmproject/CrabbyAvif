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

//! Tests of the x86 CDEF kernels against the portable kernels.

use simd_tokens::{simd_entry, SimdToken};

use super::*;
use crate::decoder::av1::dsp::cdef::{
    cdef_direction, CdefKernels, CdefPlane, PortableCdef, CDEF_HAVE_ALL,
};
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

/// Random image content: noise around a base with an occasional edge and
/// occasional extreme values.
fn gen_samples(rng: &mut Rng, n: usize, w: usize, bd: u32) -> Vec<u16> {
    let maxv = (1i32 << bd) - 1;
    let base = rng.range(0, maxv);
    let noise = [0, 1, 3, 10, 50, maxv][rng.range(0, 5) as usize] << (bd - 8).min(2);
    let edge = if rng.range(0, 1) == 0 { 0 } else { rng.range(-maxv, maxv) };
    let ex = rng.range(0, w as i32) as usize;
    let extreme = rng.range(0, 7) == 0;
    (0..n)
        .map(|i| {
            if extreme && rng.range(0, 3) == 0 {
                return if rng.range(0, 1) == 0 { 0 } else { maxv as u16 };
            }
            let e = if i % w >= ex { edge } else { 0 };
            (base + e + rng.range(-noise, noise)).clamp(0, maxv) as u16
        })
        .collect()
}

fn to_px<T: Px>(v: &[u16]) -> Vec<T> {
    v.iter().map(|&x| T::from_i32(x as i32)).collect()
}

#[simd_entry]
#[target_feature(enable = "avx2")]
fn dir_pair_avx2<T: Px>(
    src: &[T],
    stride: usize,
    bd: u32,
    _token: impl SimdToken,
) -> Option<[(usize, i32); 2]> {
    avx2::dir_pair(src, stride, bd)
}

fn check_direction<T: Px>(bd: u32, seed: u64) {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    let mut rng = Rng(seed);
    for _ in 0..3000 {
        let stride = 16 + rng.range(0, 8) as usize;
        let src = to_px::<T>(&gen_samples(&mut rng, 8 * stride, stride, bd));
        let got = dir_pair_avx2(&src, stride, bd, token);
        let want = [
            cdef_direction(&src, stride, bd),
            cdef_direction(&src[8..], stride, bd),
        ];
        assert_eq!(got, Some(want), "bd {bd}");
    }
}

#[test]
fn direction_matches_portable() {
    check_direction::<u8>(8, 1);
    check_direction::<u16>(8, 2);
    check_direction::<u16>(10, 3);
    check_direction::<u16>(12, 4);
}

#[test]
fn direction_extremes() {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    for bd in [8, 10, 12] {
        let maxv = (1u16 << bd) - 1;
        let patterns: [fn(usize, usize, u16) -> u16; 5] = [
            |_, _, m| m,
            |_, _, _| 0,
            |i, j, m| if (i + j) % 2 == 0 { m } else { 0 },
            |i, _, m| if i < 4 { m } else { 0 },
            |i, j, m| if j >= i { m } else { 0 },
        ];
        for p in patterns {
            let src: Vec<u16> = (0..8 * 16).map(|k| p(k / 16, k % 8, maxv)).collect();
            let got = dir_pair_avx2(&src, 16, bd, token);
            let want = [
                cdef_direction(&src, 16, bd),
                cdef_direction(&src[8..], 16, bd),
            ];
            assert_eq!(got, Some(want));
        }
    }
}

/// A unit plane: pre-CDEF source with border and slack, and destination.
struct PlaneBuf<T> {
    src: Vec<T>,
    src_stride: usize,
    dst: Vec<T>,
    dst_stride: usize,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
}

impl<T: Px> PlaneBuf<T> {
    fn new(rng: &mut Rng, w: usize, h: usize, pos: (usize, usize, usize, usize), bd: u32) -> Self {
        let src_stride = w + 2 * CDEF_BORDER + 16 + rng.range(0, 3) as usize;
        let dst_stride = w + rng.range(0, 5) as usize;
        Self::with_strides(rng, h, pos, bd, src_stride, dst_stride)
    }

    fn with_strides(
        rng: &mut Rng,
        h: usize,
        pos: (usize, usize, usize, usize),
        bd: u32,
        src_stride: usize,
        dst_stride: usize,
    ) -> Self {
        let n = (h + 2 * CDEF_BORDER + 1) * src_stride;
        Self {
            src: to_px(&gen_samples(rng, n, src_stride, bd)),
            src_stride,
            dst: to_px(&gen_samples(rng, h * dst_stride, dst_stride, bd)),
            dst_stride,
            x0: pos.0,
            y0: pos.1,
            pw: pos.2,
            ph: pos.3,
        }
    }

    fn view(&mut self) -> CdefPlane<'_, T> {
        CdefPlane {
            dst: &mut self.dst,
            dst_stride: self.dst_stride,
            dst_base: 0,
            src: &self.src,
            src_stride: self.src_stride,
            src_base: CDEF_BORDER * (self.src_stride + 1),
            x0: self.x0,
            y0: self.y0,
            plane_w: self.pw,
            plane_h: self.ph,
        }
    }
}

/// Random unit parameters: `(noskip, y_pri, y_sec, uv_pri, uv_sec,
/// damping)` (spec ranges, or out of range values when `extreme`).
fn gen_params(rng: &mut Rng, bd: u32, extreme: bool) -> ([u8; 8], [i32; 5]) {
    let mut noskip = [0u8; 8];
    let dense = rng.range(0, 2);
    for m in noskip.iter_mut() {
        *m = match dense {
            0 => rng.next() as u8,
            1 => !0,
            _ => (rng.next() & rng.next()) as u8,
        };
    }
    let cs = bd - 8;
    let pick = |rng: &mut Rng, v: &[i32]| v[rng.range(0, v.len() as i32 - 1) as usize];
    let mut p = [
        rng.range(0, 15) << cs,
        pick(rng, &[0, 1, 2, 4]) << cs,
        rng.range(0, 15) << cs,
        pick(rng, &[0, 1, 2, 4]) << cs,
        rng.range(3, 6) + cs as i32,
    ];
    if rng.range(0, 3) == 0 {
        // Exercise the single strength variants.
        p[rng.range(0, 3) as usize] = 0;
    }
    if extreme {
        p = [
            rng.range(0, 2000),
            rng.range(0, 2000),
            rng.range(0, 1100),
            rng.range(0, 1100),
            rng.range(0, 16),
        ];
    }
    (noskip, p)
}

/// Runs `f` on a random unit of `T` samples (`ss = (ss_x, ss_y)`) and on a
/// copy with the portable driver, and compares the results.
fn check_unit<T: Px>(
    rng: &mut Rng,
    bd: u32,
    ss: (usize, usize),
    extreme: bool,
    f: fn(&mut CdefUnit<'_, T>),
) {
    let (noskip, [y_pri, y_sec, uv_pri, uv_sec, damping]) = gen_params(rng, bd, extreme);
    // Unit position and plane size: at the frame borders or inside.
    let x0 = [0, 64, 128][rng.range(0, 2) as usize];
    let y0 = [0, 64, 128][rng.range(0, 2) as usize];
    let pw = x0 + [rng.range(1, 64), 64, 100][rng.range(0, 2) as usize] as usize;
    let ph = y0 + [rng.range(1, 64), 64, 100][rng.range(0, 2) as usize] as usize;
    let (cw, ch) = (64 >> ss.0, 64 >> ss.1);
    let cpos = (
        x0 >> ss.0,
        y0 >> ss.1,
        (pw + ss.0) >> ss.0,
        (ph + ss.1) >> ss.1,
    );
    let has_y = rng.range(0, 7) != 0;
    let mut planes = [
        PlaneBuf::<T>::new(rng, 64, 64, (x0, y0, pw, ph), bd),
        PlaneBuf::<T>::new(rng, cw, ch, cpos, bd),
        PlaneBuf::<T>::new(rng, cw, ch, cpos, bd),
    ];
    if rng.range(0, 3) != 0 {
        // Usually both chroma planes have the same strides (filtered
        // together).
        let (ss, ds) = (planes[1].src_stride, planes[1].dst_stride);
        planes[2] = PlaneBuf::<T>::with_strides(rng, ch, cpos, bd, ss, ds);
    }
    let mut want: Vec<Vec<T>> = Vec::new();
    for pass in 0..2 {
        let mut bufs: Vec<PlaneBuf<T>> = planes
            .iter()
            .map(|p| PlaneBuf {
                src: p.src.clone(),
                src_stride: p.src_stride,
                dst: p.dst.clone(),
                dst_stride: p.dst_stride,
                x0: p.x0,
                y0: p.y0,
                pw: p.pw,
                ph: p.ph,
            })
            .collect();
        {
            let [b0, b1, b2] = &mut bufs[..] else {
                panic!();
            };
            let mut u = CdefUnit {
                planes: [has_y.then(|| b0.view()), Some(b1.view()), Some(b2.view())],
                noskip,
                y_pri,
                y_sec,
                uv_pri,
                uv_sec,
                damping,
                ss_x: ss.0,
                ss_y: ss.1,
                bd,
            };
            if pass == 0 {
                cdef::cdef_unit::<T, PortableCdef>(&mut u);
            } else {
                f(&mut u);
            }
        }
        let out: Vec<Vec<T>> = bufs.into_iter().map(|b| b.dst).collect();
        if pass == 0 {
            want = out;
        } else {
            for (p, (g, w)) in out.iter().zip(&want).enumerate() {
                assert!(
                    g == w,
                    "plane {p} bd {bd} ss {ss:?} params {:?} noskip {noskip:?} pos {:?}",
                    (y_pri, y_sec, uv_pri, uv_sec, damping),
                    (x0, y0, pw, ph)
                );
            }
        }
    }
}

fn check_units<T: Px>(tier: Tier, bd: u32, seed: u64) {
    if Tier::detect() < tier {
        return;
    }
    let portable = Dsp::<T>::portable();
    let mut dsp = Dsp::<T>::portable();
    x86::init(&mut dsp, bd, tier);
    assert!(
        !std::ptr::fn_addr_eq(dsp.cdef_unit, portable.cdef_unit),
        "x86::init did not replace portable cdef_unit"
    );
    let mut rng = Rng(seed);
    for i in 0..400 {
        let ss = [(1, 1), (1, 0), (0, 0)][i % 3];
        check_unit::<T>(&mut rng, bd, ss, i % 16 == 15, dsp.cdef_unit);
    }
}

#[test]
fn unit_avx2_8bit() {
    check_units::<u8>(Tier::Avx2, 8, 11);
}

#[test]
fn unit_avx2_10bit() {
    check_units::<u16>(Tier::Avx2, 10, 12);
}

#[test]
fn unit_avx2_12bit() {
    check_units::<u16>(Tier::Avx2, 12, 13);
}

#[test]
fn unit_avx2_8bit_u16() {
    check_units::<u16>(Tier::Avx2, 8, 14);
}

#[test]
fn unit_avx512_8bit() {
    check_units::<u8>(Tier::Avx512, 8, 15);
}

#[test]
fn unit_avx512_10bit() {
    check_units::<u16>(Tier::Avx512, 10, 16);
}

#[test]
fn unit_avx512_12bit() {
    check_units::<u16>(Tier::Avx512, 12, 17);
}

#[test]
fn unit_avx512_8bit_u16() {
    check_units::<u16>(Tier::Avx512, 8, 18);
}

#[simd_entry]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn filter16_avx2<T: Px, const W: usize, const H: usize>(
    dst: [&mut [T]; 2],
    dst_stride: usize,
    src: [&[T]; 2],
    src_stride: usize,
    n: usize,
    p: [i32; 3],
    dir: usize,
    edges: u8,
    bd: u32,
    _token: impl SimdToken,
) -> bool {
    avx2::filter16::<T, W, H>(
        dst, dst_stride, src, src_stride, n, p[0], p[1], p[2], dir, edges, bd,
    )
}

#[simd_entry]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn filter8_avx2<const W: usize, const H: usize>(
    dst: [&mut [u8]; 2],
    dst_stride: usize,
    src: [&[u8]; 2],
    src_stride: usize,
    n: usize,
    p: [i32; 3],
    dir: usize,
    _token: impl SimdToken,
) -> bool {
    avx2::filter8::<W, H>(dst, dst_stride, src, src_stride, n, p[0], p[1], p[2], dir)
}

/// Compares the block kernels (both planes for `W == 4`) with the
/// portable filter for random blocks, parameters and edges.
fn check_blocks<T: Px, const W: usize, const H: usize>(bd: u32, seed: u64) {
    let Some(token) = Tier::detect().avx2() else {
        return;
    };
    let mut rng = Rng(seed);
    let cs = bd - 8;
    for i in 0..2000 {
        let ss = W + 4 + 16 + rng.range(0, 3) as usize;
        let ds = W + rng.range(0, 3) as usize;
        let n_src = (H + 5) * ss;
        let src: [Vec<T>; 2] =
            std::array::from_fn(|_| to_px(&gen_samples(&mut rng, n_src, ss, bd)));
        let dst0: [Vec<T>; 2] =
            std::array::from_fn(|_| to_px(&gen_samples(&mut rng, H * ds, ds, bd)));
        let mut pri = rng.range(0, 15) << cs;
        let mut sec = [0, 1, 2, 4, rng.range(0, 15)][rng.range(0, 4) as usize] << cs;
        if pri == 0 && sec == 0 {
            sec = 1 << cs;
        }
        if i % 7 == 0 {
            pri = 0;
            sec = sec.max(1);
        }
        let damping = rng.range(2, 6) + cs as i32;
        let dir = rng.range(0, 7) as usize;
        let edges = if i % 3 == 0 { CDEF_HAVE_ALL } else { rng.range(0, 15) as u8 };
        let n = if W == 4 { 1 + (i % 2) } else { 1 };
        let mut want = dst0.clone();
        for (d, s) in want.iter_mut().zip(&src).take(n) {
            <PortableCdef as CdefKernels<T>>::filter(
                d, ds, s, ss, W, H, pri, sec, damping, dir, edges, bd,
            );
        }
        let p = [pri, sec, damping];
        let mut got = dst0.clone();
        let [g0, g1] = &mut got;
        assert!(filter16_avx2::<T, W, H>(
            [g0, g1],
            ds,
            [&src[0], &src[1]],
            ss,
            n,
            p,
            dir,
            edges,
            bd,
            token
        ));
        assert!(
            got == want,
            "filter16 {W}x{H} bd {bd} n {n} p {p:?} dir {dir} edges {edges}"
        );
        if edges == CDEF_HAVE_ALL && bd == 8 && k8_ok(pri, sec, damping) {
            let to8 = |v: &Vec<T>| -> Vec<u8> { v.iter().map(|&x| x.to_i32() as u8).collect() };
            let (s0, s1) = (to8(&src[0]), to8(&src[1]));
            let mut got8 = [to8(&dst0[0]), to8(&dst0[1])];
            let [g0, g1] = &mut got8;
            assert!(filter8_avx2::<W, H>(
                [g0, g1],
                ds,
                [&s0, &s1],
                ss,
                n,
                p,
                dir,
                token
            ));
            assert!(
                got8 == [to8(&want[0]), to8(&want[1])],
                "filter8 {W}x{H} n {n} p {p:?} dir {dir}"
            );
        }
    }
}

#[test]
fn blocks_avx2() {
    check_blocks::<u8, 8, 8>(8, 21);
    check_blocks::<u8, 4, 4>(8, 21);
    check_blocks::<u8, 4, 8>(8, 21);
    check_blocks::<u8, 8, 4>(8, 21);
    for (bd, seed) in [(8, 21), (10, 22), (12, 23)] {
        check_blocks::<u16, 8, 8>(bd, seed);
        check_blocks::<u16, 4, 4>(bd, seed);
        check_blocks::<u16, 4, 8>(bd, seed);
        check_blocks::<u16, 8, 4>(bd, seed);
    }
}

/// Microbenchmark of `Dsp::cdef_unit`: `cargo`-style ignored test, run with
/// `blaze test -c opt ... --test_arg=--ignored --test_filter=bench_unit
/// --test_output=streamed`.
#[test]
#[ignore]
fn bench_unit() {
    fn run<T: Px>(name: &str, bd: u32, ss: (usize, usize), f: fn(&mut CdefUnit<'_, T>)) {
        let mut rng = Rng(5);
        let (cw, ch) = (64 >> ss.0, 64 >> ss.1);
        let inner = (64, 64, 1 << 20, 1 << 20);
        let cpos = (64 >> ss.0, 64 >> ss.1, 1 << 19, 1 << 19);
        let p0 = PlaneBuf::<T>::new(&mut rng, 64, 64, inner, bd);
        let p1 = PlaneBuf::<T>::new(&mut rng, cw, ch, cpos, bd);
        let p2 = PlaneBuf::<T>::with_strides(&mut rng, ch, cpos, bd, p1.src_stride, p1.dst_stride);
        let mut planes = [p0, p1, p2];
        let cs = bd - 8;
        let iters = 20000;
        let start = std::time::Instant::now();
        for i in 0..iters {
            let [b0, b1, b2] = &mut planes;
            let mut u = CdefUnit {
                planes: [Some(b0.view()), Some(b1.view()), Some(b2.view())],
                noskip: [!0; 8],
                y_pri: (4 + (i & 7) as i32) << cs,
                y_sec: 2 << cs,
                uv_pri: 3 << cs,
                uv_sec: 1 << cs,
                damping: 5 + cs as i32,
                ss_x: ss.0,
                ss_y: ss.1,
                bd,
            };
            f(&mut u);
        }
        let ns = start.elapsed().as_nanos() as f64 / iters as f64;
        println!("{name:>10} bd {bd:>2} ss {ss:?}: {ns:8.0} ns/unit");
    }
    fn tiers<T: Px>(bd: u32, ss: (usize, usize)) {
        run::<T>("portable", bd, ss, Dsp::<T>::portable().cdef_unit);
        run::<T>("std::simd", bd, ss, Dsp::<T>::simd(bd).cdef_unit);
        for (name, tier) in [("avx2", Tier::Avx2)] {
            if Tier::detect() >= tier {
                let mut dsp = Dsp::<T>::simd(bd);
                x86::init(&mut dsp, bd, tier);
                run::<T>(name, bd, ss, dsp.cdef_unit);
            }
        }
    }
    tiers::<u8>(8, (1, 1));
    tiers::<u8>(8, (0, 0));
    tiers::<u16>(10, (1, 1));
    tiers::<u16>(12, (1, 0));
}
