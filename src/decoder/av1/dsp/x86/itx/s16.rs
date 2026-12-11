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

//! 12-bit 2D inverse transform + add with 16-bit intermediates, as a
//! macro instantiated for each lane flavor (`L` lanes of `i16` in a
//! vector `V`).
//!
//! Rows are transformed `L` at a time (one row per lane; `L x L` tiles of
//! the coefficients transposed on load, all-zero tiles skipped), rounded,
//! transposed back into a block buffer (skipped for `L x L` square
//! blocks, which stay in registers), then the columns are transformed `L`
//! at a time and added to the frame. Only the rows / columns that can be
//! non-zero (from `eob` and the coefficients themselves) are transformed.
//!
//! Exactness: a row (column) group is transformed on 16 bits only if
//! every row (column) has an absolute input sum of at most
//! `S16_ROW_L1_MAX`: then no intermediate value exceeds 16 bits, so the
//! saturating `i16` sums equal the clamped ones and the 20-bit row /
//! 18-bit column clamps never apply, while the products are exact
//! (`pmaddwd` / `pmulhrsw`); see `simd::itx::large::S16_ROW_L1_MAX`.
//! Otherwise [`transform`] returns `false` before writing anything and
//! the caller uses another kernel. Identity row transforms, whose outputs
//! can exceed 16 bits, are not handled; identity column transforms are
//! computed on `i32`.
//!
//! The flavor module provides, besides the operations of the generated
//! kernels and `tx1d` (dispatch to them): `L`, `zero`, `splat`, `or`,
//! `is_zero`, `last_lane` (one more than the highest non-zero lane),
//! `transpose`, `load_i32` (`L` coefficients narrowed with saturation),
//! `zero_coeffs`, `widen_i16` (`L` values as two `i32` halves), `narrow`
//! (inverse of the widening, saturating), `col_identity32_rnd4`, `rnd16`,
//! `reverse`, `l1_add` / `l1_ok` / `l1_fits` and `add_px`.

macro_rules! s16_driver {
    ($feat:literal) => {
        /// Adds the `L` residuals `v` to `dst[off..off + L]` with
        /// clipping to `[0, 4095]`.
        #[inline]
        #[target_feature(enable = $feat)]
        fn add_at(dst: &mut [u16], off: usize, v: V) {
            if let Some(d) = dst.get_mut(off..).and_then(|s| s.first_chunk_mut::<L>()) {
                add_px(d, v, (1 << 12) - 1);
            }
        }

        /// Runs the column transform + add on column group `g` held in
        /// `c` (first `nz_rows` entries populated).
        #[inline]
        #[target_feature(enable = $feat)]
        fn col_add<const W: usize, const H: usize>(
            dst: &mut [u16],
            stride: usize,
            c: &mut [V],
            nz_rows: usize,
            g: usize,
            b: &BlockInfo,
        ) {
            let wv = W / L;
            let nrows = if b.col_kind == Tx1d::Identity {
                for v in &mut c[..nz_rows] {
                    let (lo, hi) = widen_i16(*v);
                    *v = narrow(
                        col_identity32_rnd4(lo, b.log2h),
                        col_identity32_rnd4(hi, b.log2h),
                    );
                }
                nz_rows
            } else {
                tx1d::<H>(b.col_kind, c, nz_rows);
                for v in c.iter_mut().take(H) {
                    *v = rnd16(*v, 4);
                }
                H
            };
            if !b.flip_ud && !b.flip_lr {
                let mut off = L * g;
                for &v in &c[..nrows] {
                    add_at(dst, off, v);
                    off += stride;
                }
            } else {
                let gx = if b.flip_lr { wv - 1 - g } else { g };
                let xoff = L * gx;
                for (i, &v) in c[..nrows].iter().enumerate() {
                    let y = if b.flip_ud { H - 1 - i } else { i };
                    let v = if b.flip_lr { reverse(v) } else { v };
                    add_at(dst, y * stride + xoff, v);
                }
            }
        }

        /// 12-bit inverse transform + add of a `W x H` block (`W, H >= L`),
        /// see [`BlockInfo`]. `NV == W * min(H, 32) / L`. Returns `false`
        /// (with `dst` and `coeffs` unchanged) for the blocks that must
        /// use another kernel.
        #[simd_entry]
        #[target_feature(enable = $feat)]
        pub(in super::super) fn transform<const W: usize, const H: usize, const NV: usize>(
            dst: &mut [u16],
            stride: usize,
            coeffs: &mut [i32; 1024],
            b: &BlockInfo,
            _token: impl SimdToken,
        ) -> bool {
            const {
                assert!(W >= L && H >= L && W <= 4 * L && NV * L == W * if H < 32 { H } else { 32 })
            };
            let tw = W.min(32);
            if let Some((w, h)) = b.dc {
                let dc = dc_only_value(coeffs[0], b, 12);
                coeffs[0] = 0;
                if dc == 0 {
                    return true;
                }
                // Within the 12-bit `Dequant` range, `IDTX` with `H == 32`
                // reaches `dc == ±32768` (on the `w == 1` branch below)
                // while `H_DCT` tops out at `±32761`; clamping defensively
                // handles out-of-range `coeffs[0]` and preserves
                // `(p + dc).clamp(0, 4095)` for all 12-bit pixels `p`.
                let v = splat(dc.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
                for row in dst.chunks_mut(stride.max(1)).take(h) {
                    if w == 1 {
                        if let Some(p) = row.first_mut() {
                            *p = (*p as i32 + dc).clamp(0, (1 << 12) - 1) as u16;
                        }
                        continue;
                    }
                    if let Some(r) = row.get_mut(..W) {
                        for d in r.as_chunks_mut::<L>().0 {
                            add_px(d, v, (1 << 12) - 1);
                        }
                    }
                }
                return true;
            }
            if b.row_kind == Tx1d::Identity {
                // The outputs can exceed 16 bits without being clamped.
                return false;
            }
            // Clamped so that the indexing below is provably in bounds.
            let (eob_rows, eob_cols) = (b.eob_rows.min(H.min(32)), b.eob_cols.min(tw));
            let row_shift = b.row_shift;

            // `L x L` square block (8x8 in `avx2_x128`, 16x16 in
            // `avx2_x256`): single row and column group, no `buf` needed.
            if W == L && H == L {
                let rows: [V; L] = std::array::from_fn(|l| {
                    if l < eob_rows {
                        load_i32(coeffs, l * L)
                    } else {
                        zero()
                    }
                });
                let tile = rows.iter().fold(zero(), |a, &v| or(a, v));
                if is_zero(tile) {
                    return true;
                }
                let mut t = transpose(&rows);
                let mut nzc = 0;
                let mut any = zero();
                for (k, &v) in t[..eob_cols].iter().enumerate() {
                    if !is_zero(v) {
                        nzc = k + 1;
                    }
                    any = or(any, v);
                }
                if nzc == 0 {
                    zero_coeffs(coeffs, eob_rows * L);
                    return true;
                }
                if !l1_fits(&t[..nzc]) {
                    return false;
                }
                let nz_rows = last_lane(any);
                tx1d::<W>(b.row_kind, &mut t, nzc);
                let o: [V; L] = std::array::from_fn(|k| rnd16(t[k], row_shift));
                let mut c = transpose(&o);
                if b.col_kind != Tx1d::Identity && !l1_fits(&c[..nz_rows]) {
                    return false;
                }
                col_add::<W, H>(dst, stride, &mut c, nz_rows, 0, b);
                zero_coeffs(coeffs, eob_rows * L);
                return true;
            }

            let wv = W / L;
            let mut buf = [zero(); NV];
            let ncols = eob_cols.div_ceil(L);
            let rect2 = b.rect2;
            let mut nz_rows = 0;
            let mut col_l1 = [zero(); 4];

            // Row pass into `buf` (row-major, `wv` vectors per row).
            for g in 0..eob_rows.div_ceil(L) {
                let i0 = L * g;
                let mut t = [zero(); W];
                let mut nzc = 0;
                let mut any = zero();
                for ct in 0..ncols {
                    let rows: [V; L] =
                        std::array::from_fn(|l| load_i32(coeffs, (i0 + l) * tw + L * ct));
                    let tile = rows.iter().fold(zero(), |a, &v| or(a, v));
                    if is_zero(tile) {
                        continue;
                    }
                    let tr = transpose(&rows);
                    let last = last_lane(tile);
                    any = tr[..last].iter().fold(any, |a, &v| or(a, v));
                    t[L * ct..L * ct + L].copy_from_slice(&tr);
                    nzc = L * ct + last;
                }
                if nzc == 0 {
                    continue;
                }
                if !l1_fits(&t[..nzc]) {
                    return false;
                }
                nz_rows = i0 + last_lane(any);
                if rect2 {
                    for v in &mut t[..nzc] {
                        *v = m1::<2896>(*v);
                    }
                }
                tx1d::<W>(b.row_kind, &mut t, nzc);
                for ct in 0..wv {
                    let o: [V; L] = std::array::from_fn(|k| rnd16(t[L * ct + k], row_shift));
                    let tr = transpose(&o);
                    for (l, &v) in tr.iter().enumerate() {
                        buf[(i0 + l) * wv + ct] = v;
                    }
                    if b.col_kind != Tx1d::Identity {
                        // 12 bits: the column range is 18 bits, so the
                        // columns must meet the same bound as the rows.
                        let l1 = tr.iter().fold(col_l1[ct], |a, &v| l1_add(a, v));
                        if !l1_ok(l1) {
                            return false;
                        }
                        col_l1[ct] = l1;
                    }
                }
            }
            zero_coeffs(coeffs, eob_rows * tw);
            if nz_rows == 0 {
                return true;
            }

            // Column pass and add.
            for g in 0..wv {
                let mut c = [zero(); H];
                for (i, v) in c[..nz_rows].iter_mut().enumerate() {
                    *v = buf[i * wv + g];
                }
                col_add::<W, H>(dst, stride, &mut c, nz_rows, g, b);
            }
            true
        }
    };
}

pub(super) use s16_driver;
