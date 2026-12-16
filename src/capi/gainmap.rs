// Copyright 2024 Google LLC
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

use super::image::*;
use super::io::*;
use super::types::*;

use crate::gainmap::*;
use crate::image::YuvRange;
use crate::utils::*;
use crate::*;

pub type avifContentLightLevelInformationBox = ContentLightLevelInformation;
pub type avifSignedFraction = Fraction;
pub type avifUnsignedFraction = UFraction;

#[repr(C)]
#[derive(Debug)]
pub struct avifGainMap {
    pub image: *mut avifImage,
    pub gainMapMin: [avifSignedFraction; 3],
    pub gainMapMax: [avifSignedFraction; 3],
    pub gainMapGamma: [avifUnsignedFraction; 3],
    pub baseOffset: [avifSignedFraction; 3],
    pub alternateOffset: [avifSignedFraction; 3],
    pub baseHdrHeadroom: avifUnsignedFraction,
    pub alternateHdrHeadroom: avifUnsignedFraction,
    pub useBaseColorSpace: avifBool,
    pub altICC: avifRWData,
    pub altColorPrimaries: FfiColorPrimaries,
    pub altTransferCharacteristics: FfiTransferCharacteristics,
    pub altMatrixCoefficients: FfiMatrixCoefficients,
    pub altYUVRange: FfiYuvRange,
    pub altDepth: u32,
    pub altPlaneCount: u32,
    pub altCLLI: avifContentLightLevelInformationBox,
}

impl Default for avifGainMap {
    fn default() -> Self {
        avifGainMap {
            image: std::ptr::null_mut(),
            gainMapMin: [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
            gainMapMax: [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
            gainMapGamma: [UFraction(1, 1), UFraction(1, 1), UFraction(1, 1)],
            baseOffset: [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
            alternateOffset: [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
            baseHdrHeadroom: UFraction(0, 1),
            alternateHdrHeadroom: UFraction(0, 1),
            useBaseColorSpace: to_avifBool(true),
            altICC: avifRWData::default(),
            altColorPrimaries: Default::default(),
            altTransferCharacteristics: Default::default(),
            altMatrixCoefficients: Default::default(),
            altYUVRange: YuvRange::Full.into(),
            altDepth: 0,
            altPlaneCount: 0,
            altCLLI: Default::default(),
        }
    }
}

impl From<&GainMap> for avifGainMap {
    fn from(gainmap: &GainMap) -> Self {
        avifGainMap {
            gainMapMin: gainmap.metadata.min,
            gainMapMax: gainmap.metadata.max,
            gainMapGamma: gainmap.metadata.gamma,
            baseOffset: gainmap.metadata.base_offset,
            alternateOffset: gainmap.metadata.alternate_offset,
            baseHdrHeadroom: gainmap.metadata.base_hdr_headroom,
            alternateHdrHeadroom: gainmap.metadata.alternate_hdr_headroom,
            useBaseColorSpace: gainmap.metadata.use_base_color_space as avifBool,
            altColorPrimaries: gainmap.alt_color_primaries.into(),
            altTransferCharacteristics: gainmap.alt_transfer_characteristics.into(),
            altMatrixCoefficients: gainmap.alt_matrix_coefficients.into(),
            altYUVRange: gainmap.alt_yuv_range.into(),
            altDepth: u32::from(gainmap.alt_plane_depth),
            altPlaneCount: u32::from(gainmap.alt_plane_count),
            altCLLI: gainmap.alt_clli,
            ..Self::default()
        }
    }
}

impl avifGainMap {
    pub(crate) fn copy_metadata_from(&mut self, gainmap: &GainMap) -> avifResult {
        // SAFETY: `self.altICC` is a valid mutable `avifRWData` owned by `self`, and
        // `gainmap.alt_icc` is a valid Rust slice.
        unsafe {
            crabby_avifRWDataSet(
                &mut self.altICC,
                gainmap.alt_icc.as_ptr(),
                gainmap.alt_icc.len(),
            )
        }
    }

    pub(crate) fn free_metadata(&mut self) {
        // SAFETY: `self.altICC` is a valid `avifRWData` field whose non-null buffer was
        // allocated by `crabby_avifRWDataRealloc` / `crabby_avifRWDataSet`.
        unsafe {
            crabby_avifRWDataFree(&mut self.altICC);
        }
    }
}

impl TryFrom<&avifGainMap> for GainMap {
    type Error = AvifError;
    fn try_from(gainmap: &avifGainMap) -> AvifResult<Self> {
        if gainmap.image.is_null() {
            return AvifError::invalid_argument();
        }
        Ok(Self {
            image: deref_const!(gainmap.image).try_into()?,
            metadata: GainMapMetadata {
                min: gainmap.gainMapMin,
                max: gainmap.gainMapMax,
                gamma: gainmap.gainMapGamma,
                base_offset: gainmap.baseOffset,
                alternate_offset: gainmap.alternateOffset,
                base_hdr_headroom: gainmap.baseHdrHeadroom,
                alternate_hdr_headroom: gainmap.alternateHdrHeadroom,
                use_base_color_space: gainmap.useBaseColorSpace != 0,
            },
            alt_icc: (&gainmap.altICC).try_into()?,
            alt_color_primaries: gainmap.altColorPrimaries.into(),
            alt_transfer_characteristics: gainmap.altTransferCharacteristics.into(),
            alt_matrix_coefficients: gainmap.altMatrixCoefficients.into(),
            alt_yuv_range: gainmap.altYUVRange.try_into()?,
            alt_plane_depth: gainmap.altDepth as u8,
            alt_plane_count: gainmap.altPlaneCount as u8,
            alt_clli: gainmap.altCLLI,
        })
    }
}

#[no_mangle]
pub extern "C" fn crabby_avifGainMapCreate() -> *mut avifGainMap {
    Box::into_raw(Box::<avifGainMap>::default())
}

/// # Safety
/// If `gainmap` is non-null, it must be a valid pointer obtained from
/// [`crabby_avifGainMapCreate`] that has not yet been destroyed, its `altICC`
/// field must be either empty/default or managed by `crabby_avifRWData*`, and
/// if `(*gainmap).image` is non-null, it must be a valid pointer obtained from
/// [`crabby_avifImageCreate`] or [`crabby_avifImageCreateEmpty`] that has not
/// yet been destroyed.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifGainMapDestroy(gainmap: *mut avifGainMap) {
    check_pointer_or_return!(gainmap);
    // SAFETY: `gainmap` was verified to be non-null and, by caller precondition, was allocated via
    // `Box::into_raw` in `crabby_avifGainMapCreate` and has not yet been freed.
    let mut gainmap = unsafe { Box::from_raw(gainmap) };
    if !gainmap.image.is_null() {
        // SAFETY: `gainmap.image` is non-null and, by caller precondition, is a valid `avifImage`
        // allocated by `crabby_avifImageCreate` or `crabby_avifImageCreateEmpty`.
        unsafe {
            crabby_avifImageDestroy(gainmap.image);
        }
    }
    gainmap.free_metadata();
}
