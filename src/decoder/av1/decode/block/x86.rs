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

//! x86-64 entry points of the entropy / coefficient decoding loops.
//!
//! The symbol decoder is a serial scalar dependency chain: every symbol
//! renormalizes with a `leading_zeros` and variable shifts. Compiling the
//! hot loops with `avx2,bmi1,bmi2,lzcnt` lets LLVM use `lzcnt` (no zero
//! check), `shlx` / `shrx` (no `cl` constraint, single uop) and `andn`, and
//! gives the inlined `std::simd` CDF code AVX2 encodings. The single-TU
//! helpers share the portable `#[inline(always)]` bodies, while the multi-TU
//! coding-block drivers use dedicated AVX2 bodies with register-threaded MSAC
//! state, so output is identical.

use simd_tokens::{simd_entry, Avx2Token, SimdToken};

use super::{BlockDecodedRow, BlockResult, SbDecoder, TxLoop, TxPlan};
use crate::decoder::av1::pixel::Pixel;
use crate::decoder::av1::types::BlockSize;

#[cfg(test)]
std::thread_local! {
    /// Test-only switch forcing the portable entropy entry points, so that the
    /// unit tests can compare both paths on CPUs with AVX2.
    static FORCE_PORTABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Token for the AVX2 entropy entry points, or `None` to use the portable
/// ones.
#[inline(always)]
pub(in crate::decoder::av1::decode) fn avx2() -> Option<Avx2Token> {
    #[cfg(test)]
    if FORCE_PORTABLE.with(std::cell::Cell::get) {
        return None;
    }
    Avx2Token::try_new()
}

impl<T: Pixel> SbDecoder<'_, '_, '_, T> {
    /// [`SbDecoder::coef_tokens`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn coef_tokens_avx2<const CLS: usize, const BWL: usize, const UPD: bool>(
        &mut self,
        scan: &[u16],
        tx_sz_ctx: usize,
        ptype: usize,
        height: usize,
        _token: impl SimdToken,
    ) -> (u32, usize) {
        self.coef_tokens_body::<CLS, BWL, UPD>(scan, tx_sz_ctx, ptype, height)
    }

    /// [`SbDecoder::coeffs_nz`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn coeffs_nz_avx2<const PARSE: bool>(
        &mut self,
        plane: usize,
        plan: TxPlan,
        ax0: usize,
        ly: usize,
        y4: usize,
        _token: impl SimdToken,
    ) -> u32 {
        self.coeffs_nz_body::<PARSE>(plane, plan, ax0, ly, y4)
    }

    /// [`SbDecoder::coeffs_ac`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn coeffs_ac_avx2<const PARSE: bool>(
        &mut self,
        plane: usize,
        plan: TxPlan,
        ax0: usize,
        ly: usize,
        y4: usize,
        eob: usize,
        tx_cls: usize,
        _token: impl SimdToken,
    ) -> u32 {
        self.coeffs_ac_body::<PARSE>(plane, plan, ax0, ly, y4, eob, tx_cls)
    }

    /// [`SbDecoder::coeffs_ac_no_qm`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn coeffs_ac_no_qm_avx2<const PARSE: bool, const CLS0: bool>(
        &mut self,
        n_ac: usize,
        ac_q: u32,
        dq_shift: u32,
        cf_max: u64,
        lbwl: usize,
        dc_dq: i32,
        eob_has_dc: usize,
        _token: impl SimdToken,
    ) -> u32 {
        self.coeffs_ac_no_qm_body::<PARSE, CLS0>(
            n_ac, ac_q, dq_shift, cf_max, lbwl, dc_dq, eob_has_dc,
        )
    }

    /// [`SbDecoder::residual_luma_multi`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn residual_luma_multi_avx2(
        &mut self,
        lc: TxLoop,
        y_base_x: usize,
        y_base_y: usize,
        y_plan: TxPlan,
        y_n4w: usize,
        y_n4h: usize,
        y_step_x: usize,
        y_step_y: usize,
        _token: impl SimdToken,
    ) -> BlockResult {
        self.residual_luma_multi_avx2_body(
            lc, y_base_x, y_base_y, y_plan, y_n4w, y_n4h, y_step_x, y_step_y,
        )
    }

    /// [`SbDecoder::residual_chroma_multi`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn residual_chroma_multi_avx2(
        &mut self,
        cc: TxLoop,
        uv_base_x: usize,
        uv_base_y: usize,
        uv_plan: TxPlan,
        uv_n4w: usize,
        uv_n4h: usize,
        by0: usize,
        saved: &[BlockDecodedRow; 16],
        _token: impl SimdToken,
    ) -> BlockResult {
        self.residual_chroma_multi_avx2_body(
            cc, uv_base_x, uv_base_y, uv_plan, uv_n4w, uv_n4h, by0, saved,
        )
    }

    /// [`SbDecoder::residual_fused_slow`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn residual_fused_slow_avx2(&mut self, _token: impl SimdToken) -> BlockResult {
        self.residual_fused_slow_body()
    }

    /// Multi-TU fused coding-block residual driver compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn residual_multi_fused_avx2(&mut self, _token: impl SimdToken) -> BlockResult {
        self.residual_multi_avx2_body::<false>()
    }

    /// Multi-TU Stage P coding-block residual driver compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn residual_multi_parse_avx2(&mut self, _token: impl SimdToken) -> BlockResult {
        self.residual_multi_avx2_body::<true>()
    }

    /// [`SbDecoder::decode_partition`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn decode_partition_avx2(
        &mut self,
        r: usize,
        c: usize,
        bsize: BlockSize,
        _token: impl SimdToken,
    ) -> BlockResult {
        self.decode_partition_body(r, c, bsize)
    }

    /// [`SbDecoder::decode_block`] compiled for AVX2 + BMI1/2 + LZCNT.
    #[simd_entry]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    pub(super) fn decode_block_avx2(
        &mut self,
        r: usize,
        c: usize,
        bsize: BlockSize,
        _token: impl SimdToken,
    ) -> BlockResult {
        self.decode_block_body(r, c, bsize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::av1::{decode, DecodeOptions, Frame, Result};

    // Temporal delimiter + sequence header (150x150, 8-bit 4:2:0) of the
    // OBU_150X150 stream in decode/mod.rs tests.
    const TD_SEQ: [u8; 18] = [
        18, 0, 10, 14, 0, 0, 0, 3, 188, 172, 169, 181, 242, 32, 33, 160, 208, 128,
    ];
    // Payload of its OBU_FRAME (frame header followed by the tile data).
    const FRAME: [u8; 19] = [
        16, 0, 131, 128, 0, 0, 128, 0, 0, 0, 235, 197, 166, 46, 12, 13, 209, 81, 64,
    ];

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    struct ForcePortableGuard(bool);

    impl ForcePortableGuard {
        fn new(portable: bool) -> Self {
            let prev = FORCE_PORTABLE.with(|cell| cell.replace(portable));
            Self(prev)
        }
    }

    impl Drop for ForcePortableGuard {
        fn drop(&mut self) {
            FORCE_PORTABLE.with(|cell| cell.set(self.0));
        }
    }

    fn decode_with(data: &[u8], portable: bool, threads: usize) -> Result<Frame> {
        let _guard = ForcePortableGuard::new(portable);
        decode(
            data,
            &DecodeOptions {
                max_frame_pixels: 512 * 512,
                threads,
                ..Default::default()
            },
        )
    }

    /// Decodes streams whose tile data (and, for some, header bits) are
    /// random, so that the symbol decoder reads random partitions, modes and
    /// coefficients of every size and magnitude, with the AVX2 and the
    /// portable entropy entry points, and checks that the frames match.
    #[test]
    fn avx2_entropy_matches_portable_on_random_tiles() {
        if Avx2Token::try_new().is_none() {
            return;
        }
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut decoded = 0;
        let mut high_bd = 0;
        for iter in 0..256 {
            // Frame header bytes kept from FRAME; the rest is random tile data.
            let keep = 10 + (iter % 3);
            let extra = 64 + (rng.next() % 6000) as usize;
            let mut data = TD_SEQ.to_vec();
            if iter % 8 == 1 {
                // Toggle sequence header high_bitdepth (byte 13, MSB) to
                // exercise the 10-bit (`u16`) entropy decoding instantiations.
                data[13] ^= 0x80;
            }
            let mut frame = FRAME[..keep].to_vec();
            if iter % 4 == 3 {
                // Flip a random bit of the sequence or frame header to reach
                // other bit depths, layouts, tools and quantizers.
                let bit = (rng.next() % ((TD_SEQ.len() - 4 + keep) as u64 * 8)) as usize;
                let byte = 4 + bit / 8;
                if byte < TD_SEQ.len() {
                    data[byte] ^= 1 << (bit % 8);
                } else {
                    frame[byte - TD_SEQ.len()] ^= 1 << (bit % 8);
                }
            }
            for _ in 0..extra {
                frame.push(rng.next() as u8);
            }
            data.push(50);
            let mut size = frame.len();
            while size >= 0x80 {
                data.push((size as u8 & 0x7f) | 0x80);
                size >>= 7;
            }
            data.push(size as u8);
            data.extend_from_slice(&frame);

            let threads = if iter % 4 == 0 { 2 } else { 1 };
            let avx2 = decode_with(&data, false, threads);
            let portable = decode_with(&data, true, threads);
            assert_eq!(avx2, portable, "iteration {iter}");
            if let Ok(f) = avx2 {
                decoded += 1;
                high_bd += usize::from(f.bit_depth > 8);
            }
        }
        // Most streams must decode (and some must hit >8-bit), so that the
        // comparison is meaningful.
        assert!(
            decoded >= 48 && high_bd > 0,
            "only {decoded} streams decoded ({high_bd} high bit depth)"
        );
    }

    #[test]
    fn avx2_lossless_intrabc_delta_q_matches_portable() {
        use crate::decoder::av1::decode::block::{Block, Scratch};
        use crate::decoder::av1::decode::buffers::PlaneWin;
        use crate::decoder::av1::decode::stage::DecoderStage;
        use crate::decoder::av1::decode::state::{FrameCtx, FrameState, TileState};
        use crate::decoder::av1::dsp::Dsp;
        use crate::decoder::av1::headers::{FrameHeader, SequenceHeader};
        use crate::decoder::av1::types::TxType;

        if Avx2Token::try_new().is_none() {
            return;
        }
        let seq = SequenceHeader::parse(&TD_SEQ[4..]).unwrap();
        let (mut base_fh, _) = FrameHeader::parse(&FRAME, &seq, 0, 0).unwrap();
        base_fh.delta_q_present = true;
        base_fh.lossless_array = [true; 8];
        base_fh.seg_qindex_nz = [false; 8];

        let mut rng = Rng(0x1234_5678_9abc_def0);
        let mut tile = vec![0u8; 4096];
        for b in &mut tile {
            *b = rng.next() as u8;
        }

        let run = |portable: bool, dc_q: u32, ac_q: u32, parse: bool| {
            let _guard = ForcePortableGuard::new(portable);
            let mut fh = base_fh.clone();
            fh.allow_intrabc = !parse;
            let f = FrameCtx::new(&seq, &fh);
            let dsp = if portable { Dsp::<u8>::portable() } else { Dsp::<u8>::new(f.bd) };
            let mut s = FrameState::<u8>::default();
            for p in 0..3 {
                let (sx, sy) = f.sub(p);
                let stride = (f.sb_px >> sx).next_multiple_of(64);
                let rows = (f.sb_px >> sy) + 16;
                s.planes[p] = PlaneWin::new(stride, rows).unwrap();
                for (i, px) in s.planes[p].data_mut().iter_mut().enumerate() {
                    *px = ((i * 37 + p * 13) & 0xFF) as u8;
                }
            }
            s.above
                .reset(0, f.mi_cols + 32, 3, fh.allow_screen_content_tools)
                .unwrap();
            for p in 0..3 {
                for (i, v) in s.above.coef_ctx[p].iter_mut().enumerate() {
                    *v = ((i & 63) as u8) | (((i % 3) as u8) << 6);
                }
                for (i, v) in s.left.coef_ctx[p].iter_mut().enumerate() {
                    *v = (((i * 3) & 63) as u8) | ((((i + 1) % 3) as u8) << 6);
                }
            }
            let mut t = TileState::with_cdf(&tile, &fh, &seq, (0, f.mi_rows), (0, f.mi_cols), None);
            let mut sc = Scratch::new();
            let b = Block {
                mi_row: 4,
                mi_col: 4,
                bsize: BlockSize::B16x16,
                bw4: 4,
                bh4: 4,
                has_chroma: true,
                lossless: true,
                is_inter: !parse,
                dc_q: [dc_q; 3],
                ac_q: [ac_q; 3],
                qm_level: [15; 3],
                ..Default::default()
            };
            let mut log = crate::decoder::av1::decode::stage::LogChunk::default();
            let stage = if parse { DecoderStage::Parse(&mut log) } else { DecoderStage::Fused };
            let mut dec = SbDecoder {
                f: &f,
                t: &mut t,
                s: &mut s,
                sc: &mut sc,
                dsp: &dsp,
                b,
                recon: !parse,
                sb_y: 0,
                read_deltas: false,
                plane_tx_type: TxType::DCT_DCT,
                stage,
                filter_type: [false; 2],
            };
            let res = dec.residual();
            let headers = log
                .tx_headers
                .iter()
                .map(|h| (h.eob, h.tx_type, h.count))
                .collect::<Vec<_>>();
            (
                res,
                s.planes.map(|p| p.data().to_vec()),
                s.above.coef_ctx,
                s.left.coef_ctx,
                t.msac.symbol_max_bits(),
                log.tx_entries,
                headers,
            )
        };

        for parse in [false, true] {
            for &(dc_q, ac_q) in &[(4, 4), (12, 12)] {
                let avx2 = run(false, dc_q, ac_q, parse);
                let portable = run(true, dc_q, ac_q, parse);
                assert_eq!(avx2.0, portable.0, "parse={parse} dc_q={dc_q} ac_q={ac_q}");
                assert_eq!(
                    avx2.1, portable.1,
                    "planes parse={parse} dc_q={dc_q} ac_q={ac_q}"
                );
                assert_eq!(
                    avx2.2, portable.2,
                    "above parse={parse} dc_q={dc_q} ac_q={ac_q}"
                );
                assert_eq!(
                    avx2.3, portable.3,
                    "left parse={parse} dc_q={dc_q} ac_q={ac_q}"
                );
                assert_eq!(
                    avx2.4, portable.4,
                    "msac parse={parse} dc_q={dc_q} ac_q={ac_q}"
                );
                assert_eq!(
                    avx2.5, portable.5,
                    "entries parse={parse} dc_q={dc_q} ac_q={ac_q}"
                );
                assert_eq!(
                    avx2.6, portable.6,
                    "headers parse={parse} dc_q={dc_q} ac_q={ac_q}"
                );
            }
        }
    }
}
