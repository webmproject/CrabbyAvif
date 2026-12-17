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

//! Pixel processing kernels (DSP).
//!
//! Every kernel here is a plain function over slices + strides, generic
//! over [`crate::decoder::av1::pixel::Pixel`]. Higher level code only calls kernels via
//! these entry points so that SIMD versions can later be dispatched from
//! here without touching the decoding logic.

pub mod cdef;
pub mod film_grain;
pub mod ipred;
pub mod itx;
pub mod loopfilter;
pub mod lr;
#[cfg(feature = "native_av1_simd")]
pub mod simd;
#[cfg(all(feature = "native_av1_simd_tokens", target_arch = "x86_64"))]
pub mod x86;

use crate::decoder::av1::pixel::Pixel;
use crate::decoder::av1::types::{TxSize, TxType};

/// Inverse transform + add, see [`itx::inv_txfm_add`].
pub type InvTxfmAddFn<T> = fn(&mut [T], usize, &mut [i32], TxSize, TxType, bool, usize, u32);
/// Per-`(tx_size, tx_type)` inverse transform + add entry for `eob >= 1`
/// and not lossless: `fn(dst, stride, coeffs, eob_type, itx_buf)`.
#[cfg(feature = "native_av1_simd")]
pub type ItxFn<T> = fn(&mut [T], usize, &mut [i32; 1024], usize, &mut simd::itx::ItxBuf);
/// 8-bit per-`(tx_size, tx_type)` inverse transform + add entry taking
/// `i16` coefficients and a reusable column buffer.
#[cfg(feature = "native_av1_simd")]
pub type Itx16Fn<T> = fn(&mut [T], usize, &mut [i16; 1024], usize, &mut simd::itx::ItxBuf);
/// Intra prediction, see [`ipred::predict_intra`].
pub type PredictIntraFn<T> = fn(&mut [T], usize, &ipred::IntraEdges<T>, &ipred::IntraPredParams);
/// Chroma from luma AC values, see [`ipred::cfl_ac`].
pub type CflAcFn<T> = fn(&mut [i16], &[T], usize, usize, usize, usize, usize, usize, usize);
/// Chroma from luma prediction, see [`ipred::cfl_pred`].
pub type CflPredFn<T> = fn(&mut [T], usize, &[i16], usize, usize, i32, u32);
/// Deblocking of one whole edge made of `sizes.len()` 4-sample
/// segments: `fn(buf, stride, x, y, sizes, levels, lut, bd)`.
///
/// Vertical edges (`lf_v_edge`): the edge lies between columns `x - 1`
/// and `x`, segment `i` covers rows `y + 4 * i .. y + 4 * i + 4`.
/// Horizontal edges (`lf_h_edge`): the edge lies between rows `y - 1`
/// and `y`, segment `i` covers columns `x + 4 * i .. x + 4 * i + 4`.
/// `sizes[i]` is the kernel filter size of the segment (0 = not
/// filtered, else 4, 6, 8 or 16 as returned by
/// [`loopfilter::kernel_filter_size`]; all non-zero sizes of one call
/// are from one plane class, {4, 8, 16} or {4, 6}), `levels[i]` its
/// filter level (1..=63, index into `lut`, which holds
/// [`loopfilter::filter_limits`] of every level). `sizes.len() ==
/// levels.len()`.
pub type LoopFilterEdgeFn<T> =
    fn(&mut [T], usize, usize, usize, &[u8], &[u8], &[loopfilter::FilterLimits; 64], u32);
/// CDEF of one unit (direction search and filter of its blocks), see
/// [`cdef::cdef_unit`].
pub type CdefUnitFn<T> = fn(&mut cdef::CdefUnit<'_, T>);
/// Wiener filter, see [`lr::wiener_filter`].
pub type WienerFn<T> = fn(&mut [T], usize, &[&[T]], usize, usize, &[[i32; 3]; 2], u32);
/// Self guided filter, see [`lr::sgr_filter`].
pub type SgrFn<T> = fn(&mut [T], usize, &[&[T]], usize, usize, usize, [i32; 2], u32);
/// Self guided filter of a run of adjacent units with the same parameter
/// set, see [`lr::sgr_filter_units`] and [`simd::lr::sgr_filter_units`].
/// Every unit width in `units` except the last must be a multiple of 16.
#[cfg(feature = "native_av1_simd")]
pub type SgrUnitsFn<T> =
    fn(&mut [T], usize, &[&[T]], usize, usize, usize, &[(usize, [i32; 2])], u32);

/// Table of the kernels used by the decoder for one pixel type.
///
/// The decoder only calls kernels through this table. [`Dsp::new`] initializes
/// it with `Self::simd(bd)`, while `Dsp::portable(bd)` provides the scalar
/// implementation.
pub struct Dsp<T: Pixel> {
    pub inv_txfm_add: InvTxfmAddFn<T>,
    pub predict_intra: PredictIntraFn<T>,
    pub cfl_ac: CflAcFn<T>,
    pub cfl_pred: CflPredFn<T>,
    pub lf_v_edge: LoopFilterEdgeFn<T>,
    pub lf_h_edge: LoopFilterEdgeFn<T>,
    pub cdef_unit: CdefUnitFn<T>,
    pub wiener: WienerFn<T>,
    pub sgr: SgrFn<T>,
    #[cfg(feature = "native_av1_simd")]
    pub sgr_units: SgrUnitsFn<T>,
    /// Per `[tx_size][tx_type]` inverse transform entries for `eob >= 1`
    /// and not lossless (see [`simd::itx::itx_table`]), if available;
    /// [`Dsp::inv_txfm_add`] is used otherwise.
    #[cfg(feature = "native_av1_simd")]
    pub itx: Option<&'static [[ItxFn<T>; 16]; 19]>,
    /// 8-bit per `[tx_size][tx_type]` inverse transform entries taking
    /// `i16` coefficients and a reusable column buffer (see
    /// [`simd::itx::itx16_table`]), populated for 8-bit `u8` streams.
    #[cfg(feature = "native_av1_simd")]
    pub itx16: Option<&'static [[Itx16Fn<T>; 16]; 19]>,
}

impl<T: Pixel> Copy for Dsp<T> {}

impl<T: Pixel> Clone for Dsp<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Pixel> Dsp<T> {
    /// The kernels of this build for bit depth `bd` (8, 10 or 12): the
    /// `std::simd` kernels when `native_av1_simd` is enabled, otherwise the
    /// portable scalar kernels. With `native_av1_simd_tokens` on x86-64, the
    /// AVX2 and AVX-512 kernels supported by the CPU replace them.
    pub fn new(bd: u32) -> Self {
        #[cfg(feature = "native_av1_simd")]
        {
            #[allow(unused_mut)]
            let mut dsp = Self::simd(bd);
            #[cfg(all(feature = "native_av1_simd_tokens", target_arch = "x86_64"))]
            x86::init(&mut dsp, bd, x86::Tier::detect());
            dsp
        }
        #[cfg(not(feature = "native_av1_simd"))]
        {
            let _ = bd;
            Self::portable()
        }
    }

    /// `std::simd` kernels, specialized for bit depth `bd`. The kernels
    /// still receive `bd` as an argument; it is always equal to the `BD`
    /// they were instantiated with.
    #[cfg(feature = "native_av1_simd")]
    pub fn simd(bd: u32) -> Self {
        match bd {
            8 => Self::simd_bd::<8>(),
            10 => Self::simd_bd::<10>(),
            _ => Self::simd_bd::<12>(),
        }
    }

    #[cfg(feature = "native_av1_simd")]
    fn simd_bd<const BD: u32>() -> Self {
        Self {
            inv_txfm_add: simd::itx::inv_txfm_add_bd::<T, BD>,
            predict_intra: simd::ipred::predict_intra_bd::<T, BD>,
            cfl_ac: simd::ipred::cfl_ac::<T, BD>,
            cfl_pred: simd::ipred::cfl_pred::<T, BD>,
            lf_v_edge: simd::loopfilter::filter_v_edge_bd::<T, BD>,
            lf_h_edge: simd::loopfilter::filter_h_edge_bd::<T, BD>,
            cdef_unit: cdef::cdef_unit::<T, simd::cdef::SimdCdef<BD>>,
            wiener: simd::lr::wiener_filter_bd::<T, BD>,
            sgr: simd::lr::sgr_filter_bd::<T, BD>,
            sgr_units: simd::lr::sgr_filter_units::<T>,
            itx: const {
                if BD == 8 && std::mem::size_of::<T>() == 1 {
                    None
                } else {
                    Some(simd::itx::itx_table::<T, BD>())
                }
            },
            itx16: const { simd::itx::itx16_table::<T, BD>() },
        }
    }

    /// Portable (scalar, auto-vectorized) kernels.
    pub fn portable() -> Self {
        Self {
            inv_txfm_add: itx::inv_txfm_add::<T>,
            predict_intra: ipred::predict_intra::<T>,
            cfl_ac: ipred::cfl_ac::<T>,
            cfl_pred: ipred::cfl_pred::<T>,
            lf_v_edge: loopfilter::filter_v_edge::<T>,
            lf_h_edge: loopfilter::filter_h_edge::<T>,
            cdef_unit: cdef::cdef_unit::<T, cdef::PortableCdef>,
            wiener: lr::wiener_filter::<T>,
            sgr: lr::sgr_filter::<T>,
            #[cfg(feature = "native_av1_simd")]
            sgr_units: lr::sgr_filter_units::<T>,
            #[cfg(feature = "native_av1_simd")]
            itx: None,
            #[cfg(feature = "native_av1_simd")]
            itx16: None,
        }
    }
}
