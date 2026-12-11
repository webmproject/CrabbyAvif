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

//! x86-64 AVX2 and AVX-512 kernels (`native_av1_simd_tokens` feature).
//!
//! The kernels are selected at run time from the CPU features detected by
//! `simd_tokens`, so the crate is built for the baseline target and no
//! `-Ctarget-feature` flag is needed. `#[simd_entry]` makes calling the
//! `#[target_feature]` kernels safe given a proof token, and
//! `safe_unaligned_simd` provides reference based loads and stores, so this
//! module needs no `unsafe` (the decoder is `#[forbid(unsafe_code)]`).
//!
//! [`init`] is called by [`Dsp::new`] after the `std::simd` kernels are
//! selected, and replaces the [`Dsp`] entries for which a faster kernel is
//! available up to the given [`Tier`]. Each submodule owns one kernel family
//! and installs its kernels from its own `init_u8` and `init_u16`.
//!
//! [`Dsp`] stores plain `fn` pointers, which cannot carry a token. The
//! installed entries are thin wrappers that get the token again with
//! `try_new()` (a cached atomic load) and fall back to the `std::simd` kernel
//! when it is `None`, which does not happen because the wrapper is only
//! installed after the same check succeeded.
//!
//! Every kernel must produce bit-identical output to the portable kernel it
//! replaces, and each submodule must contain tests comparing them on random
//! inputs for every supported block size and bit depth. The tests skip the
//! tiers that the CPU running them does not support.

pub mod cdef;
pub mod film_grain;
pub mod ipred;
pub mod itx;
pub mod loopfilter;
pub mod lr;

use std::any::Any;

use simd_tokens::{Avx2Token, Avx512Token};

use crate::decoder::av1::dsp::Dsp;
use crate::decoder::av1::pixel::Pixel;

/// Highest x86-64 SIMD level whose kernels are installed by [`init`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    /// Keep the `std::simd` kernels.
    Baseline,
    /// AVX2 kernels (x86-64-v3, [`Avx2Token`]).
    Avx2,
    /// AVX-512 kernels (F + BW + CD + DQ + VL, x86-64-v4, [`Avx512Token`]),
    /// and the AVX2 kernels of the kernel families without AVX-512 kernels.
    Avx512,
}

impl Tier {
    /// Highest tier supported by this CPU.
    pub fn detect() -> Self {
        if Avx512Token::try_new().is_some() {
            Self::Avx512
        } else if Avx2Token::try_new().is_some() {
            Self::Avx2
        } else {
            Self::Baseline
        }
    }

    /// The `Avx2Token` if this tier includes AVX2 and the CPU supports it.
    pub fn avx2(self) -> Option<Avx2Token> {
        if self >= Self::Avx2 {
            Avx2Token::try_new()
        } else {
            None
        }
    }

    /// The `Avx512Token` if this tier includes AVX-512 and the CPU supports
    /// it.
    pub fn avx512(self) -> Option<Avx512Token> {
        if self >= Self::Avx512 {
            Avx512Token::try_new()
        } else {
            None
        }
    }
}

/// Replaces the entries of `dsp` (kernels for bit depth `bd`) with the
/// kernels of the given tier that the CPU supports. `tier` is normally
/// [`Tier::detect`]; tests and benchmarks may pass a lower tier.
pub fn init<T: Pixel>(dsp: &mut Dsp<T>, bd: u32, tier: Tier) {
    let tier = tier.min(Tier::detect());
    if tier == Tier::Baseline {
        return;
    }
    let dsp: &mut dyn Any = dsp;
    if let Some(dsp) = dsp.downcast_mut::<Dsp<u8>>() {
        init_u8(dsp, tier);
    } else if let Some(dsp) = dsp.downcast_mut::<Dsp<u16>>() {
        init_u16(dsp, bd, tier);
    }
}

fn init_u8(dsp: &mut Dsp<u8>, tier: Tier) {
    cdef::init_u8(dsp, tier);
    ipred::init_u8(dsp, tier);
    itx::init_u8(dsp, tier);
    loopfilter::init_u8(dsp, tier);
    lr::init_u8(dsp, tier);
}

fn init_u16(dsp: &mut Dsp<u16>, bd: u32, tier: Tier) {
    cdef::init_u16(dsp, bd, tier);
    ipred::init_u16(dsp, bd, tier);
    itx::init_u16(dsp, bd, tier);
    loopfilter::init_u16(dsp, bd, tier);
    lr::init_u16(dsp, bd, tier);
}

#[cfg(test)]
mod tests {
    use std::arch::x86_64::_mm256_adds_epi16;

    use safe_unaligned_simd::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};
    use simd_tokens::{simd_entry, SimdToken};

    use super::*;

    /// Shape of a kernel: a safe `#[simd_entry]` + `#[target_feature]`
    /// function taking the token as its last argument, with
    /// `safe_unaligned_simd` loads and stores.
    #[simd_entry]
    #[target_feature(enable = "avx2")]
    fn adds_avx2(dst: &mut [i16; 16], src: &[i16; 16], _token: impl SimdToken) {
        let v = _mm256_adds_epi16(_mm256_loadu_si256(dst), _mm256_loadu_si256(src));
        _mm256_storeu_si256(dst, v);
    }

    #[test]
    fn simd_entry_kernels_are_safe_to_call_with_a_token() {
        let Some(token) = Tier::detect().avx2() else {
            return;
        };
        let mut dst = [i16::MAX; 16];
        dst[1] = 1;
        adds_avx2(&mut dst, &[1; 16], token);
        assert_eq!(dst[0], i16::MAX);
        assert_eq!(dst[1], 2);
    }

    #[test]
    fn tiers_are_ordered_and_capped_by_the_cpu() {
        let max = Tier::detect();
        assert!(Tier::Baseline < Tier::Avx2 && Tier::Avx2 < Tier::Avx512);
        assert!(Tier::Baseline.avx2().is_none());
        assert!(Tier::Avx2.avx512().is_none());
        assert_eq!(Tier::Avx512.avx2().is_some(), max >= Tier::Avx2);
        assert_eq!(Tier::Avx512.avx512().is_some(), max == Tier::Avx512);
    }

    use crate::decoder::av1::types::{TxSize, TxType};

    #[test]
    fn init_keeps_a_working_table_at_every_tier() {
        fn check<T: Pixel + PartialEq + std::fmt::Debug>(dsp: &Dsp<T>, ref_dsp: &Dsp<T>, bd: u32) {
            let mut dst = [T::from_i32(100); 16];
            let mut ref_dst = dst;
            (dsp.cfl_pred)(&mut dst, 4, &[10; 16], 4, 4, 6, bd);
            (ref_dsp.cfl_pred)(&mut ref_dst, 4, &[10; 16], 4, 4, 6, bd);
            assert_eq!(dst, ref_dst);

            let mut coeffs = [120i32; 16];
            let mut ref_coeffs = coeffs;
            (dsp.inv_txfm_add)(
                &mut dst,
                4,
                &mut coeffs,
                TxSize::Tx4x4,
                TxType::DCT_DCT,
                false,
                16,
                bd,
            );
            (ref_dsp.inv_txfm_add)(
                &mut ref_dst,
                4,
                &mut ref_coeffs,
                TxSize::Tx4x4,
                TxType::DCT_DCT,
                false,
                16,
                bd,
            );
            assert_eq!(dst, ref_dst);
        }

        for tier in [Tier::Baseline, Tier::Avx2, Tier::Avx512] {
            let mut dsp = Dsp::<u8>::simd(8);
            init(&mut dsp, 8, tier);
            check(&dsp, &Dsp::<u8>::portable(), 8);
            for bd in [10, 12] {
                let mut dsp = Dsp::<u16>::simd(bd);
                init(&mut dsp, bd, tier);
                check(&dsp, &Dsp::<u16>::portable(), bd);
            }
        }
    }
}
