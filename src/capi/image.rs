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

use super::gainmap::*;
use super::io::*;
use super::types::*;

use crate::gainmap::*;
use crate::image::*;
use crate::internal_utils::*;
use crate::utils::clap::*;
use crate::utils::pixels::*;
use crate::utils::*;
use crate::*;

use std::os::raw::c_int;
use std::os::raw::c_void;

pub type avifPixelAspectRatioBox = PixelAspectRatio;

/// cbindgen:rename-all=CamelCase
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct avifCleanApertureBox {
    // The u32 members below are actually i32 values, see
    // https://github.com/AOMediaCodec/libavif/pull/1749#discussion_r1391583768.
    pub width_n: u32,
    pub width_d: u32,
    pub height_n: u32,
    pub height_d: u32,
    pub horiz_off_n: u32,
    pub horiz_off_d: u32,
    pub vert_off_n: u32,
    pub vert_off_d: u32,
}

impl From<&Option<CleanAperture>> for avifCleanApertureBox {
    fn from(clap_op: &Option<CleanAperture>) -> Self {
        match clap_op {
            Some(clap) => Self {
                width_n: clap.width.0,
                width_d: clap.width.1,
                height_n: clap.height.0,
                height_d: clap.height.1,
                horiz_off_n: clap.horiz_off.0,
                horiz_off_d: clap.horiz_off.1,
                vert_off_n: clap.vert_off.0,
                vert_off_d: clap.vert_off.1,
            },
            None => Self::default(),
        }
    }
}

impl From<&avifCleanApertureBox> for CleanAperture {
    fn from(clap: &avifCleanApertureBox) -> Self {
        Self {
            width: UFraction(clap.width_n, clap.width_d),
            height: UFraction(clap.height_n, clap.height_d),
            horiz_off: UFraction(clap.horiz_off_n, clap.horiz_off_d),
            vert_off: UFraction(clap.vert_off_n, clap.vert_off_d),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct avifImageRotation {
    pub angle: u8,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct avifImageMirror {
    pub axis: u8,
}

#[derive(Debug)]
#[repr(C)]
pub struct avifImage {
    pub width: u32,
    pub height: u32,
    pub depth: u32,

    pub yuvFormat: FfiPixelFormat,
    pub yuvRange: FfiYuvRange,
    pub yuvChromaSamplePosition: FfiChromaSamplePosition,
    pub yuvPlanes: [*mut u8; AVIF_PLANE_COUNT_YUV],
    pub yuvRowBytes: [u32; AVIF_PLANE_COUNT_YUV],
    pub imageOwnsYUVPlanes: avifBool,

    pub alphaPlane: *mut u8,
    pub alphaRowBytes: u32,
    pub imageOwnsAlphaPlane: avifBool,
    pub alphaPremultiplied: avifBool,

    pub icc: avifRWData,
    pub colorPrimaries: FfiColorPrimaries,
    pub transferCharacteristics: FfiTransferCharacteristics,
    pub matrixCoefficients: FfiMatrixCoefficients,

    pub clli: avifContentLightLevelInformationBox,
    pub transformFlags: avifTransformFlags,
    pub pasp: avifPixelAspectRatioBox,
    pub clap: avifCleanApertureBox,
    pub irot: avifImageRotation,
    pub imir: avifImageMirror,

    pub exif: avifRWData,
    pub xmp: avifRWData,
    pub gainMap: *mut avifGainMap,
}

impl Default for avifImage {
    fn default() -> Self {
        avifImage {
            width: 0,
            height: 0,
            depth: 0,
            yuvFormat: Default::default(),
            yuvRange: YuvRange::Full.into(),
            yuvChromaSamplePosition: Default::default(),
            yuvPlanes: [std::ptr::null_mut(); 3],
            yuvRowBytes: [0; 3],
            imageOwnsYUVPlanes: AVIF_FALSE,
            alphaPlane: std::ptr::null_mut(),
            alphaRowBytes: 0,
            imageOwnsAlphaPlane: AVIF_FALSE,
            alphaPremultiplied: AVIF_FALSE,
            icc: Default::default(),
            colorPrimaries: Default::default(),
            transferCharacteristics: Default::default(),
            matrixCoefficients: Default::default(),
            clli: Default::default(),
            transformFlags: AVIF_TRANSFORM_NONE,
            pasp: Default::default(),
            clap: Default::default(),
            irot: Default::default(),
            imir: Default::default(),
            exif: Default::default(),
            xmp: Default::default(),
            gainMap: std::ptr::null_mut(),
        }
    }
}

impl From<&Image> for avifImage {
    fn from(image: &Image) -> Self {
        let mut dst_image = avifImage::default();
        dst_image.copy_properties_from(image);
        for i in 0usize..AVIF_PLANE_COUNT_YUV {
            if !image.has_plane(i.into()) {
                continue;
            }
            if let Some(plane) = &image.planes[i] {
                dst_image.yuvPlanes[i] =
                    if image.depth > 8 { plane.ptr16() as *mut u8 } else { plane.ptr() as *mut u8 };
                dst_image.yuvRowBytes[i] = image.row_bytes[i];
            }
        }
        if image.has_plane(Plane::A) {
            if let Some(plane) = &image.planes[3] {
                dst_image.alphaPlane =
                    if image.depth > 8 { plane.ptr16() as *mut u8 } else { plane.ptr() as *mut u8 };
                dst_image.alphaRowBytes = image.row_bytes[3];
            }
        }
        dst_image
    }
}

impl avifImage {
    pub(crate) fn copy_metadata_from(&mut self, image: &Image) -> avifResult {
        let copy_slice = |dst: &mut avifRWData, src: &[u8]| -> avifResult {
            // SAFETY: `dst` is a valid mutable `avifRWData` owned by `self`, and `src` is a valid
            // Rust slice.
            unsafe { crabby_avifRWDataSet(dst, src.as_ptr(), src.len()) }
        };
        let res = copy_slice(&mut self.icc, &image.icc);
        if res != avifResult::Ok {
            return res;
        }
        let res = copy_slice(&mut self.exif, &image.exif);
        if res != avifResult::Ok {
            return res;
        }
        copy_slice(&mut self.xmp, &image.xmp)
    }

    pub(crate) fn free_metadata(&mut self) {
        // SAFETY: `self.{icc,exif,xmp}` are valid `avifRWData` fields whose non-null buffers were
        // allocated by `crabby_avifRWDataRealloc` / `crabby_avifRWDataSet`.
        unsafe {
            crabby_avifRWDataFree(&mut self.icc);
            crabby_avifRWDataFree(&mut self.exif);
            crabby_avifRWDataFree(&mut self.xmp);
        }
    }
}

impl avifImage {
    pub(crate) fn copy_properties_from(&mut self, image: &Image) {
        self.width = image.width;
        self.height = image.height;
        self.depth = image.depth as u32;
        self.yuvFormat = image.yuv_format.into();
        self.yuvRange = image.yuv_range.into();
        self.yuvChromaSamplePosition = image.chroma_sample_position.into();
        self.alphaPremultiplied = image.alpha_premultiplied as avifBool;
        self.colorPrimaries = image.color_primaries.into();
        self.transferCharacteristics = image.transfer_characteristics.into();
        self.matrixCoefficients = image.matrix_coefficients.into();
        self.clli = image.clli.unwrap_or_default();
        self.transformFlags = {
            let mut flags = 0;
            if image.pasp.is_some() {
                flags |= AVIF_TRANSFORM_PASP;
            }
            if image.clap.is_some() {
                flags |= AVIF_TRANSFORM_CLAP;
            }
            if image.irot_angle.is_some() {
                flags |= AVIF_TRANSFORM_IROT;
            }
            if image.imir_axis.is_some() {
                flags |= AVIF_TRANSFORM_IMIR;
            }
            flags
        };
        self.pasp = image.pasp.unwrap_or_default();
        self.clap = (&image.clap).into();
        self.irot = avifImageRotation {
            angle: image.irot_angle.unwrap_or_default(),
        };
        self.imir = avifImageMirror {
            axis: image.imir_axis.unwrap_or_default(),
        };
    }

    fn build_rust_image_no_metadata(
        &self,
        yuv_format: PixelFormat,
        yuv_range: YuvRange,
    ) -> image::Image {
        image::Image {
            width: self.width,
            height: self.height,
            depth: u8::try_from(self.depth).unwrap_or(0),
            yuv_format,
            yuv_range,
            chroma_sample_position: self.yuvChromaSamplePosition.into(),
            alpha_present: !self.alphaPlane.is_null(),
            alpha_premultiplied: self.alphaPremultiplied != AVIF_FALSE,
            planes: [
                Pixels::from_raw_pointer(
                    self.yuvPlanes[0],
                    self.depth,
                    self.height,
                    self.yuvRowBytes[0],
                )
                .ok(),
                Pixels::from_raw_pointer(
                    self.yuvPlanes[1],
                    self.depth,
                    self.plane_height(1),
                    self.yuvRowBytes[1],
                )
                .ok(),
                Pixels::from_raw_pointer(
                    self.yuvPlanes[2],
                    self.depth,
                    self.plane_height(2),
                    self.yuvRowBytes[2],
                )
                .ok(),
                Pixels::from_raw_pointer(
                    self.alphaPlane,
                    self.depth,
                    self.height,
                    self.alphaRowBytes,
                )
                .ok(),
            ],
            row_bytes: [
                self.yuvRowBytes[0],
                self.yuvRowBytes[1],
                self.yuvRowBytes[2],
                self.alphaRowBytes,
            ],
            color_primaries: self.colorPrimaries.into(),
            transfer_characteristics: self.transferCharacteristics.into(),
            matrix_coefficients: self.matrixCoefficients.into(),
            clli: self.clli(),
            pasp: self.pasp(),
            clap: self.clap(),
            irot_angle: self.irot_angle(),
            imir_axis: self.imir_axis(),
            ..Default::default()
        }
    }

    pub(crate) fn as_rust_image_no_metadata(&self) -> image::Image {
        self.build_rust_image_no_metadata(
            PixelFormat::try_from(self.yuvFormat).unwrap_or_default(),
            YuvRange::try_from(self.yuvRange).unwrap_or_default(),
        )
    }

    pub(crate) fn try_as_rust_image_no_metadata(&self) -> AvifResult<image::Image> {
        Ok(self.build_rust_image_no_metadata(
            PixelFormat::try_from(self.yuvFormat)?,
            YuvRange::try_from(self.yuvRange)?,
        ))
    }
}

impl TryFrom<&avifImage> for image::Image {
    type Error = AvifError;
    fn try_from(image: &avifImage) -> AvifResult<Self> {
        Ok(Self {
            exif: (&image.exif).try_into()?,
            icc: (&image.icc).try_into()?,
            xmp: (&image.xmp).try_into()?,
            ..image.try_as_rust_image_no_metadata()?
        })
    }
}

impl avifImage {
    fn clli(&self) -> Option<ContentLightLevelInformation> {
        if self.clli != ContentLightLevelInformation::default() {
            Some(self.clli)
        } else {
            None
        }
    }

    fn pasp(&self) -> Option<PixelAspectRatio> {
        if (self.transformFlags & AVIF_TRANSFORM_PASP) != 0 {
            Some(self.pasp)
        } else {
            None
        }
    }

    fn clap(&self) -> Option<CleanAperture> {
        if (self.transformFlags & AVIF_TRANSFORM_CLAP) != 0 {
            Some((&self.clap).into())
        } else {
            None
        }
    }

    fn irot_angle(&self) -> Option<u8> {
        if (self.transformFlags & AVIF_TRANSFORM_IROT) != 0 {
            Some(self.irot.angle)
        } else {
            None
        }
    }

    fn imir_axis(&self) -> Option<u8> {
        if (self.transformFlags & AVIF_TRANSFORM_IMIR) != 0 {
            Some(self.imir.axis)
        } else {
            None
        }
    }

    // This function is not used in all configurations.
    #[allow(dead_code)]
    pub(crate) fn gainmap(&self) -> AvifResult<Option<GainMap>> {
        if self.gainMap.is_null() {
            return Ok(None);
        }
        let gainmap = deref_const!(self.gainMap);
        if gainmap.image.is_null() {
            return Ok(None);
        }
        Ok(Some(gainmap.try_into()?))
    }

    pub(crate) fn plane_width(&self, channel: c_int) -> u32 {
        match channel {
            0 => self.width,
            1 => match PixelFormat::try_from(self.yuvFormat) {
                Ok(PixelFormat::Yuv444) => self.width,
                Ok(
                    PixelFormat::AndroidP010 | PixelFormat::AndroidNv12 | PixelFormat::AndroidNv21,
                ) => self.width.div_ceil(2).saturating_mul(2),
                Ok(PixelFormat::Yuv420 | PixelFormat::Yuv422) => self.width.div_ceil(2),
                _ => 0,
            },
            2 => match PixelFormat::try_from(self.yuvFormat) {
                Ok(PixelFormat::Yuv444) => self.width,
                Ok(PixelFormat::Yuv420 | PixelFormat::Yuv422) => self.width.div_ceil(2),
                _ => 0,
            },
            3 if !self.alphaPlane.is_null() => self.width,
            _ => 0,
        }
    }

    pub(crate) fn plane_height(&self, channel: c_int) -> u32 {
        match channel {
            0 => self.height,
            1 => match PixelFormat::try_from(self.yuvFormat) {
                Ok(PixelFormat::Yuv444 | PixelFormat::Yuv422) => self.height,
                Ok(
                    PixelFormat::Yuv420
                    | PixelFormat::AndroidP010
                    | PixelFormat::AndroidNv12
                    | PixelFormat::AndroidNv21,
                ) => self.height.div_ceil(2),
                _ => 0,
            },
            2 => match PixelFormat::try_from(self.yuvFormat) {
                Ok(PixelFormat::Yuv444 | PixelFormat::Yuv422) => self.height,
                Ok(PixelFormat::Yuv420) => self.height.div_ceil(2),
                _ => 0,
            },
            3 if !self.alphaPlane.is_null() => self.height,
            _ => 0,
        }
    }

    pub(crate) fn free_planes(&mut self, planes: avifPlanesFlags) {
        if (planes & (avifPlanesFlag::AvifPlanesYuv as u32)) != 0 {
            for plane in 0usize..AVIF_PLANE_COUNT_YUV {
                if self.imageOwnsYUVPlanes != AVIF_FALSE && !self.yuvPlanes[plane].is_null() {
                    // SAFETY: When `imageOwnsYUVPlanes != AVIF_FALSE`, each non-null
                    // `yuvPlanes[plane]` was allocated via `crabby_avifAlloc` and is owned by
                    // `self`, and we immediately clear the pointer below to prevent double-free.
                    unsafe {
                        crabby_avifFree(self.yuvPlanes[plane] as *mut c_void);
                    }
                }
                self.yuvPlanes[plane] = std::ptr::null_mut();
                self.yuvRowBytes[plane] = 0;
            }
            self.imageOwnsYUVPlanes = AVIF_FALSE;
        }
        if (planes & (avifPlanesFlag::AvifPlanesA as u32)) != 0 {
            if self.imageOwnsAlphaPlane != AVIF_FALSE && !self.alphaPlane.is_null() {
                // SAFETY: When `imageOwnsAlphaPlane != AVIF_FALSE`, a non-null `alphaPlane` was
                // allocated via `crabby_avifAlloc` and is owned by `self`, and we immediately
                // clear the pointer below to prevent double-free.
                unsafe {
                    crabby_avifFree(self.alphaPlane as *mut c_void);
                }
            }
            self.alphaPlane = std::ptr::null_mut();
            self.alphaRowBytes = 0;
            self.imageOwnsAlphaPlane = AVIF_FALSE;
        }
    }

    pub(crate) fn copy_no_alloc(&mut self, src: &avifImage) {
        self.width = src.width;
        self.height = src.height;
        self.depth = src.depth;
        self.yuvFormat = src.yuvFormat;
        self.yuvRange = src.yuvRange;
        self.yuvChromaSamplePosition = src.yuvChromaSamplePosition;
        self.alphaPremultiplied = src.alphaPremultiplied;
        self.colorPrimaries = src.colorPrimaries;
        self.transferCharacteristics = src.transferCharacteristics;
        self.matrixCoefficients = src.matrixCoefficients;
        self.clli = src.clli;
        self.transformFlags = src.transformFlags;
        self.pasp = src.pasp;
        self.clap = src.clap;
        self.irot = src.irot;
        self.imir = src.imir;
    }
}

#[no_mangle]
pub extern "C" fn crabby_avifImageCreateEmpty() -> *mut avifImage {
    Box::into_raw(Box::<avifImage>::default())
}

#[no_mangle]
pub extern "C" fn crabby_avifImageCreate(
    width: u32,
    height: u32,
    depth: u32,
    yuvFormat: FfiPixelFormat,
) -> *mut avifImage {
    if depth > 16 || PixelFormat::try_from(yuvFormat).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(avifImage {
        width,
        height,
        depth,
        yuvFormat,
        ..avifImage::default()
    }))
}

macro_rules! usize_from_u32_or_fail {
    ($param: expr) => {
        match usize_from_u32($param) {
            Ok(value) => value,
            Err(_) => return avifResult::UnknownError,
        }
    };
}

fn avif_alloc_buffer(size: usize) -> AvifResult<*mut u8> {
    if size == 0 || isize_from_usize(size).is_err() {
        return AvifError::invalid_argument();
    }
    // SAFETY: `size` is in `1..=isize::MAX`; `crabby_avifAlloc` delegates to `calloc(1, size)`
    // and returns either a zero-initialized heap allocation or null on allocation failure.
    let ptr = unsafe { crabby_avifAlloc(size) } as *mut u8;
    if ptr.is_null() {
        return AvifError::out_of_memory();
    }
    Ok(ptr)
}

/// # Safety
/// - If `dstImage` is non-null, it must point to a valid, mutable
///   [`avifImage`] whose owned plane buffers (if `imageOwnsYUVPlanes` /
///   `imageOwnsAlphaPlane` are set) were allocated by `crabby_avifAlloc`,
///   whose `icc`, `exif`, and `xmp` fields are either empty/default or managed
///   by `crabby_avifRWData*`, and whose `gainMap` (if non-null) is owned by
///   `dstImage` and was allocated by [`crabby_avifGainMapCreate`].
/// - If `srcImage` is non-null, it must point to a valid [`avifImage`]
///   distinct from `dstImage` whose non-null plane, metadata, and `gainMap`
///   buffers are valid for reads matching its dimensions, row strides, and
///   metadata sizes.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageCopy(
    dstImage: *mut avifImage,
    srcImage: *const avifImage,
    planes: avifPlanesFlags,
) -> avifResult {
    check_pointer!(dstImage);
    check_pointer!(srcImage);
    if std::ptr::eq(dstImage, srcImage) {
        return avifResult::InvalidArgument;
    }
    let dst = deref_mut!(dstImage);
    let src = deref_const!(srcImage);
    if PixelFormat::try_from(src.yuvFormat).is_err() {
        return avifResult::InvalidArgument;
    }
    dst.free_planes(avifPlanesFlag::AvifPlanesAll as u32);
    dst.copy_no_alloc(src);
    for (dst_metadata, src_metadata) in [
        (&mut dst.icc, &src.icc),
        (&mut dst.exif, &src.exif),
        (&mut dst.xmp, &src.xmp),
    ] {
        // SAFETY: `dst_metadata` is a valid mutable `avifRWData` owned by `dst`, and by caller
        // precondition on `srcImage`, if `src_metadata.size > 0` then `src_metadata.data` is
        // non-null and valid for reads of `src_metadata.size` bytes (disjoint from `dst`).
        let res =
            unsafe { crabby_avifRWDataSet(dst_metadata, src_metadata.data, src_metadata.size) };
        if res != avifResult::Ok {
            return res;
        }
    }
    let pixel_size: usize = if src.depth > 8 { 2 } else { 1 };
    for channel in 0usize..4 {
        let should_copy = if channel < AVIF_PLANE_COUNT_YUV {
            (planes & (avifPlanesFlag::AvifPlanesYuv as u32)) != 0
        } else {
            (planes & (avifPlanesFlag::AvifPlanesA as u32)) != 0
        };
        if !should_copy {
            continue;
        }
        let (src_plane, src_row_bytes) = if channel < AVIF_PLANE_COUNT_YUV {
            (src.yuvPlanes[channel], src.yuvRowBytes[channel])
        } else {
            (src.alphaPlane, src.alphaRowBytes)
        };
        if src_plane.is_null() || src_row_bytes == 0 {
            continue;
        }
        let plane_height = usize_from_u32_or_fail!(src.plane_height(channel as c_int));
        let plane_width = usize_from_u32_or_fail!(src.plane_width(channel as c_int));
        if plane_width == 0 || plane_height == 0 {
            continue;
        }
        let Some(row_bytes_to_copy) = plane_width.checked_mul(pixel_size) else {
            return avifResult::InvalidArgument;
        };
        let src_stride = usize_from_u32_or_fail!(src_row_bytes);
        if src_stride < row_bytes_to_copy {
            return avifResult::InvalidArgument;
        }
        let Some(prev_rows_bytes) = (plane_height - 1).checked_mul(src_stride) else {
            return avifResult::InvalidArgument;
        };
        let Some(src_slice_len) = prev_rows_bytes.checked_add(row_bytes_to_copy) else {
            return avifResult::InvalidArgument;
        };
        if isize_from_usize(src_slice_len).is_err() {
            return avifResult::InvalidArgument;
        }
        let alloc_plane_height = round2_usize(plane_height);
        let alloc_plane_width = round2_usize(plane_width);
        let Some(dst_stride) = alloc_plane_width.checked_mul(pixel_size) else {
            return avifResult::OutOfMemory;
        };
        let Ok(dst_row_bytes) = u32_from_usize(dst_stride) else {
            return avifResult::OutOfMemory;
        };
        let Some(plane_size) = dst_stride.checked_mul(alloc_plane_height) else {
            return avifResult::OutOfMemory;
        };
        let dst_plane = match avif_alloc_buffer(plane_size) {
            Ok(ptr) => ptr,
            Err(_) => return avifResult::OutOfMemory,
        };
        // SAFETY: `src_plane` is non-null, `src_slice_len` is in `1..=isize::MAX`, and by caller
        // precondition `src_plane` points to an initialized plane buffer of at least `plane_height`
        // rows with byte stride `src_stride` and row width `row_bytes_to_copy`.
        let src_slice = unsafe { std::slice::from_raw_parts(src_plane, src_slice_len) };
        // SAFETY: `dst_plane` is a fresh non-null zero-initialized buffer of `plane_size`
        // (`1..=isize::MAX`) bytes from `avif_alloc_buffer` (`calloc`), disjoint from `src_slice`.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_plane, plane_size) };
        for (src_row, dst_row) in src_slice
            .chunks(src_stride)
            .zip(dst_slice.chunks_mut(dst_stride))
        {
            let (Some(src_row_prefix), Some(dst_row_prefix)) = (
                src_row.get(..row_bytes_to_copy),
                dst_row.get_mut(..row_bytes_to_copy),
            ) else {
                // SAFETY: `dst_plane` was just allocated by `avif_alloc_buffer` (`crabby_avifAlloc`)
                // and has not yet been stored in `dst`.
                unsafe {
                    crabby_avifFree(dst_plane as *mut c_void);
                }
                return avifResult::InvalidArgument;
            };
            dst_row_prefix.copy_from_slice(src_row_prefix);
        }
        if channel < AVIF_PLANE_COUNT_YUV {
            dst.yuvPlanes[channel] = dst_plane;
            dst.yuvRowBytes[channel] = dst_row_bytes;
            dst.imageOwnsYUVPlanes = AVIF_TRUE;
        } else {
            dst.alphaPlane = dst_plane;
            dst.alphaRowBytes = dst_row_bytes;
            dst.imageOwnsAlphaPlane = AVIF_TRUE;
        }
    }
    if src.gainMap.is_null() {
        if !dst.gainMap.is_null() {
            // SAFETY: `dst.gainMap` is non-null and owned by `dst` per caller precondition.
            unsafe { crabby_avifGainMapDestroy(dst.gainMap) };
            dst.gainMap = std::ptr::null_mut();
        }
        return avifResult::Ok;
    }
    if std::ptr::eq(dst.gainMap, src.gainMap) {
        // The gain map cannot be owned by both images.
        return avifResult::InvalidArgument;
    }
    if dst.gainMap.is_null() {
        dst.gainMap = crabby_avifGainMapCreate();
    }
    let dst_gainmap = deref_mut!(dst.gainMap);
    let src_gainmap = deref_const!(src.gainMap);
    dst_gainmap.gainMapMin = src_gainmap.gainMapMin;
    dst_gainmap.gainMapMax = src_gainmap.gainMapMax;
    dst_gainmap.gainMapGamma = src_gainmap.gainMapGamma;
    dst_gainmap.baseOffset = src_gainmap.baseOffset;
    dst_gainmap.alternateOffset = src_gainmap.alternateOffset;
    dst_gainmap.baseHdrHeadroom = src_gainmap.baseHdrHeadroom;
    dst_gainmap.alternateHdrHeadroom = src_gainmap.alternateHdrHeadroom;
    dst_gainmap.useBaseColorSpace = src_gainmap.useBaseColorSpace;
    // SAFETY: `dst_gainmap.altICC` is owned by `dst`, and `src_gainmap.altICC` is valid for reads
    // per caller precondition (disjoint since `dst.gainMap != src.gainMap`).
    let res = unsafe {
        crabby_avifRWDataSet(
            &mut dst_gainmap.altICC,
            src_gainmap.altICC.data,
            src_gainmap.altICC.size,
        )
    };
    if res != avifResult::Ok {
        return res;
    }
    dst_gainmap.altColorPrimaries = src_gainmap.altColorPrimaries;
    dst_gainmap.altTransferCharacteristics = src_gainmap.altTransferCharacteristics;
    dst_gainmap.altMatrixCoefficients = src_gainmap.altMatrixCoefficients;
    dst_gainmap.altYUVRange = src_gainmap.altYUVRange;
    dst_gainmap.altDepth = src_gainmap.altDepth;
    dst_gainmap.altPlaneCount = src_gainmap.altPlaneCount;
    dst_gainmap.altCLLI = src_gainmap.altCLLI;
    if src_gainmap.image.is_null() {
        if !dst_gainmap.image.is_null() {
            // SAFETY: `dst_gainmap.image` is non-null and owned by `dst.gainMap` per caller
            // precondition.
            unsafe { crabby_avifImageDestroy(dst_gainmap.image) };
            dst_gainmap.image = std::ptr::null_mut();
        }
        return avifResult::Ok;
    }
    if dst_gainmap.image.is_null() {
        dst_gainmap.image = crabby_avifImageCreateEmpty();
    }
    // SAFETY: `dst_gainmap.image` is owned by `dst.gainMap`, and `src_gainmap.image` is valid for
    // reads per caller precondition.
    unsafe { crabby_avifImageCopy(dst_gainmap.image, src_gainmap.image, planes) }
}

/// # Safety
/// Every non-null pointer in `planes` must have been allocated via `crabby_avifAlloc`, must be
/// pairwise distinct, and must not be aliased, used, or freed again by any other owner.
unsafe fn free_temp_planes(planes: &mut [*mut u8]) {
    for ptr in planes.iter_mut() {
        if !ptr.is_null() {
            // SAFETY: Caller guarantees each non-null pointer in `planes` was allocated via
            // `crabby_avifAlloc`, is pairwise distinct, and is uniquely owned here.
            unsafe {
                crabby_avifFree(*ptr as *mut c_void);
            }
            *ptr = std::ptr::null_mut();
        }
    }
}

pub(crate) fn avif_image_allocate_planes_helper(
    image: &mut avifImage,
    planes: avifPlanesFlags,
) -> AvifResult<()> {
    if image.width == 0 || image.height == 0 || image.depth == 0 || image.depth > 16 {
        return AvifError::invalid_argument();
    }
    let channel_size: u32 = if image.depth <= 8 { 1 } else { 2 };
    let alloc_width = round2_u32(image.width);
    let y_row_bytes_u32 = alloc_width
        .checked_mul(channel_size)
        .ok_or(AvifError::InvalidArgument)?;
    let y_row_bytes = usize_from_u32(y_row_bytes_u32).map_err(|_| AvifError::InvalidArgument)?;
    let alloc_height = round2_u32(image.height);
    let y_size = y_row_bytes
        .checked_mul(usize_from_u32(alloc_height).map_err(|_| AvifError::InvalidArgument)?)
        .ok_or(AvifError::InvalidArgument)?;
    let _ = isize_from_usize(y_size).map_err(|_| AvifError::InvalidArgument)?;
    let yuv_format = PixelFormat::try_from(image.yuvFormat)?;
    let alloc_yuv =
        (planes & (avifPlanesFlag::AvifPlanesYuv as u32)) != 0 && yuv_format != PixelFormat::None;
    let mut plane_end = 0usize;
    let mut uv_size = 0usize;
    let mut uv_row_bytes_u32 = 0u32;
    let mut new_yuv = [std::ptr::null_mut(); AVIF_PLANE_COUNT_YUV];

    if alloc_yuv {
        plane_end = match yuv_format {
            PixelFormat::Yuv400 => 0,
            PixelFormat::AndroidP010 | PixelFormat::AndroidNv12 | PixelFormat::AndroidNv21 => 1,
            PixelFormat::Yuv444 | PixelFormat::Yuv422 | PixelFormat::Yuv420 => 2,
            PixelFormat::None => return AvifError::invalid_argument(),
        };
        let active_planes = image
            .yuvPlanes
            .get(..=plane_end)
            .ok_or(AvifError::InvalidArgument)?;
        let any_null = active_planes.iter().any(|ptr| ptr.is_null());
        // Check all slots (including inactive ones) because `free_planes` frees every non-null
        // `yuvPlanes` entry when `imageOwnsYUVPlanes != AVIF_FALSE`.
        let any_non_null = image.yuvPlanes.iter().any(|ptr| !ptr.is_null());
        // Cannot mix borrowed and newly allocated YUV planes under a single ownership flag.
        if any_null && any_non_null && image.imageOwnsYUVPlanes == AVIF_FALSE {
            return AvifError::invalid_argument();
        }
        if any_null {
            if !yuv_format.is_monochrome() {
                let csx0 = yuv_format.chroma_shift_x().0 as u64;
                let csx1 = yuv_format.chroma_shift_x().1 as u64;
                let width = (((image.width as u64) + csx0) >> csx0) << csx1;
                let alloc_width =
                    round2_u32(u32_from_u64(width).map_err(|_| AvifError::InvalidArgument)?);
                let csy = yuv_format.chroma_shift_y() as u64;
                let height = ((image.height as u64) + csy) >> csy;
                let alloc_height =
                    round2_u32(u32_from_u64(height).map_err(|_| AvifError::InvalidArgument)?);
                uv_row_bytes_u32 = alloc_width
                    .checked_mul(channel_size)
                    .ok_or(AvifError::InvalidArgument)?;
                let uv_row_bytes =
                    usize_from_u32(uv_row_bytes_u32).map_err(|_| AvifError::InvalidArgument)?;
                uv_size = uv_row_bytes
                    .checked_mul(
                        usize_from_u32(alloc_height).map_err(|_| AvifError::InvalidArgument)?,
                    )
                    .ok_or(AvifError::InvalidArgument)?;
            }
            for (plane, (existing, slot)) in image
                .yuvPlanes
                .iter()
                .zip(new_yuv.iter_mut())
                .enumerate()
                .take(plane_end + 1)
            {
                if existing.is_null() {
                    let size = if plane == 0 { y_size } else { uv_size };
                    match avif_alloc_buffer(size) {
                        Ok(ptr) => *slot = ptr,
                        Err(err) => {
                            // SAFETY: `new_yuv` only contains pairwise distinct pointers freshly
                            // allocated via `avif_alloc_buffer` (`crabby_avifAlloc`) in this call.
                            unsafe {
                                free_temp_planes(&mut new_yuv);
                            }
                            return Err(err);
                        }
                    }
                }
            }
        }
    }

    let mut new_alpha = std::ptr::null_mut();
    if (planes & (avifPlanesFlag::AvifPlanesA as u32)) != 0 && image.alphaPlane.is_null() {
        match avif_alloc_buffer(y_size) {
            Ok(ptr) => new_alpha = ptr,
            Err(err) => {
                // SAFETY: `new_yuv` only contains pairwise distinct pointers freshly allocated
                // via `avif_alloc_buffer` (`crabby_avifAlloc`) in this call.
                unsafe {
                    free_temp_planes(&mut new_yuv);
                }
                return Err(err);
            }
        }
    }

    if alloc_yuv {
        for (plane, ((dst_plane, dst_row_bytes), src_plane)) in image
            .yuvPlanes
            .iter_mut()
            .zip(image.yuvRowBytes.iter_mut())
            .zip(new_yuv)
            .enumerate()
            .take(plane_end + 1)
        {
            if !src_plane.is_null() {
                *dst_plane = src_plane;
                *dst_row_bytes = if plane == 0 { y_row_bytes_u32 } else { uv_row_bytes_u32 };
                image.imageOwnsYUVPlanes = AVIF_TRUE;
            }
        }
    }
    if !new_alpha.is_null() {
        image.alphaPlane = new_alpha;
        image.alphaRowBytes = y_row_bytes_u32;
        image.imageOwnsAlphaPlane = AVIF_TRUE;
    }
    Ok(())
}

/// # Safety
/// If `image` is non-null, it must point to a valid, mutable [`avifImage`] for the duration of
/// this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageAllocatePlanes(
    image: *mut avifImage,
    planes: avifPlanesFlags,
) -> avifResult {
    check_pointer!(image);
    avif_image_allocate_planes_helper(deref_mut!(image), planes).into()
}

/// # Safety
/// If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose owned plane
/// pointers (when `imageOwnsYUVPlanes` / `imageOwnsAlphaPlane` are set) are either null or were
/// allocated via `crabby_avifAlloc` and have not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageFreePlanes(
    image: *mut avifImage,
    planes: avifPlanesFlags,
) {
    check_pointer_or_return!(image);
    deref_mut!(image).free_planes(planes);
}

/// # Safety
/// If `image` is non-null, it must be a valid pointer obtained from [`crabby_avifImageCreate`] or
/// [`crabby_avifImageCreateEmpty`] that has not yet been destroyed, with valid owned planes (from
/// `crabby_avifAlloc`), metadata (`crabby_avifRWData*`), and optional `gainMap` (from
/// [`crabby_avifGainMapCreate`]).
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageDestroy(image: *mut avifImage) {
    check_pointer_or_return!(image);
    // SAFETY: `image` was verified to be non-null and, by caller precondition, was allocated via
    // `Box::into_raw` in `crabby_avifImageCreate` or `crabby_avifImageCreateEmpty` and has not yet
    // been freed.
    let mut image = unsafe { Box::from_raw(image) };
    let image_ref = &mut *image;
    if !image_ref.gainMap.is_null() {
        // SAFETY: `image_ref.gainMap` is non-null and, by caller precondition, is a valid
        // `avifGainMap` allocated by `crabby_avifGainMapCreate` and owned by `image`.
        unsafe {
            crabby_avifGainMapDestroy(image_ref.gainMap);
        }
    }
    image_ref.free_planes(avifPlanesFlag::AvifPlanesAll as u32);
    for metadata in [&mut image_ref.icc, &mut image_ref.exif, &mut image_ref.xmp] {
        // SAFETY: `metadata` is a valid pointer to `image`'s owned `avifRWData` field whose buffer
        // (if non-null) was allocated via `crabby_avifRWData*`.
        unsafe {
            crabby_avifRWDataFree(metadata);
        }
    }
}

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageUsesU16(image: *const avifImage) -> avifBool {
    if image.is_null() {
        return AVIF_FALSE;
    }
    to_avifBool(deref_const!(image).depth > 8)
}

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageIsOpaque(image: *const avifImage) -> avifBool {
    if image.is_null() {
        return AVIF_FALSE;
    }
    let image = deref_const!(image);
    if image.alphaPlane.is_null() {
        return AVIF_TRUE;
    }
    // Other depths are not supported by Image::is_opaque().
    if !matches!(image.depth, 8 | 10 | 12 | 16) {
        return AVIF_FALSE;
    }
    // The image is opaque if all its alpha samples have the maximum value.
    let Ok(rust_image) = image.try_as_rust_image_no_metadata() else {
        return AVIF_FALSE;
    };
    to_avifBool(rust_image.is_opaque().unwrap_or(false))
}

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImagePlane(image: *const avifImage, channel: c_int) -> *mut u8 {
    if image.is_null() {
        return std::ptr::null_mut();
    }
    let image = deref_const!(image);
    match channel {
        0..=2 => image.yuvPlanes[channel as usize],
        3 => image.alphaPlane,
        _ => std::ptr::null_mut(),
    }
}

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImagePlaneRowBytes(
    image: *const avifImage,
    channel: c_int,
) -> u32 {
    if image.is_null() {
        return 0;
    }
    let image = deref_const!(image);
    match channel {
        0..=2 => image.yuvRowBytes[channel as usize],
        3 => image.alphaRowBytes,
        _ => 0,
    }
}

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImagePlaneWidth(
    image: *const avifImage,
    channel: c_int,
) -> u32 {
    if image.is_null() {
        return 0;
    }
    deref_const!(image).plane_width(channel)
}

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImagePlaneHeight(
    image: *const avifImage,
    channel: c_int,
) -> u32 {
    if image.is_null() {
        return 0;
    }
    deref_const!(image).plane_height(channel)
}

// Returns the byte offset of the sample at (x, y) in a plane, or None on overflow.
fn view_rect_offset(x: u32, y: u32, row_bytes: u32, pixel_size: u32) -> Option<isize> {
    let offset = y
        .checked_mul(row_bytes)?
        .checked_add(x.checked_mul(pixel_size)?)?;
    isize_from_u32(offset).ok()
}

/// # Safety
/// - If `dstImage` is non-null, it must point to a valid, mutable [`avifImage`] distinct from
///   `srcImage`, whose owned plane buffers (if `imageOwnsYUVPlanes` / `imageOwnsAlphaPlane` are
///   set) were allocated via `crabby_avifAlloc`.
/// - If `srcImage` is non-null, it must point to a valid [`avifImage`] whose non-null plane
///   buffers are valid allocations covering `srcImage`'s dimensions and row strides.
/// - If `rect` is non-null, it must point to a valid [`avifCropRect`] for the duration of this
///   call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageSetViewRect(
    dstImage: *mut avifImage,
    srcImage: *const avifImage,
    rect: *const avifCropRect,
) -> avifResult {
    check_pointer!(dstImage);
    check_pointer!(srcImage);
    check_pointer!(rect);
    if std::ptr::eq(dstImage, srcImage) {
        return avifResult::InvalidArgument;
    }
    let dst = deref_mut!(dstImage);
    let src = deref_const!(srcImage);
    let rect = deref_const!(rect);
    // Reject empty rects. Otherwise a rect starting on the right or bottom edge (e.g. x == width)
    // would lead to plane pointers past the end of the source planes.
    if rect.width == 0
        || rect.height == 0
        || rect.width > src.width
        || rect.height > src.height
        || rect.x > (src.width - rect.width)
        || rect.y > (src.height - rect.height)
    {
        return avifResult::InvalidArgument;
    }
    let Ok(yuv_format) = PixelFormat::try_from(src.yuvFormat) else {
        return avifResult::InvalidArgument;
    };
    let (x, y) = if !yuv_format.is_monochrome()
        && ((rect.x & yuv_format.chroma_shift_x().0) != 0
            || (rect.y & yuv_format.chroma_shift_y()) != 0)
    {
        if cfg!(feature = "android_mediacodec") {
            // On Android, when an odd row/column is requested for a subsampled plane, return the
            // nearest even row/column rounded down.
            if (rect.x % 2) == 1 && (rect.y % 2) == 1 {
                (rect.x - 1, rect.y - 1)
            } else if (rect.x % 2) == 1 {
                (rect.x - 1, rect.y)
            } else {
                // rect.y must be odd in this case because of the surrounding if condition.
                (rect.x, rect.y - 1)
            }
        } else {
            return avifResult::InvalidArgument;
        }
    } else {
        (rect.x, rect.y)
    };
    dst.free_planes(avifPlanesFlag::AvifPlanesAll as u32);
    dst.copy_no_alloc(src);
    dst.width = rect.width;
    dst.height = rect.height;
    let pixel_size: u32 = if src.depth <= 8 { 1 } else { 2 };
    for channel in 0usize..4 {
        let (src_plane, src_row_bytes) = if channel < AVIF_PLANE_COUNT_YUV {
            (src.yuvPlanes[channel], src.yuvRowBytes[channel])
        } else {
            (src.alphaPlane, src.alphaRowBytes)
        };
        if src_plane.is_null() {
            continue;
        }
        let chroma_shift = yuv_format.chroma_shift_x();
        let plane_x = if channel == 0 || channel == AVIF_PLANE_COUNT_YUV {
            x
        } else {
            (x >> chroma_shift.0) << chroma_shift.1
        };
        let plane_y = if channel == 0 || channel == AVIF_PLANE_COUNT_YUV {
            y
        } else {
            y >> yuv_format.chroma_shift_y()
        };
        let Some(offset) = view_rect_offset(plane_x, plane_y, src_row_bytes, pixel_size) else {
            return avifResult::InvalidArgument;
        };
        let dst_plane = if offset == 0 {
            src_plane
        } else {
            // SAFETY: `src_plane` is non-null, `(x, y)` was validated to lie within `src.width`
            // and `src.height`, `offset` is non-negative and fits in `isize`, and by caller
            // precondition `src_plane` points to a valid plane allocation covering `src`'s
            // dimensions and row stride, so advancing by `offset` bytes stays within (or
            // one-past-end of) the allocated object.
            unsafe { src_plane.offset(offset) }
        };
        if channel < AVIF_PLANE_COUNT_YUV {
            dst.yuvPlanes[channel] = dst_plane;
            dst.yuvRowBytes[channel] = src_row_bytes;
        } else {
            dst.alphaPlane = dst_plane;
            dst.alphaRowBytes = src_row_bytes;
        }
    }
    avifResult::Ok
}

/// Sets Exif metadata and extracts Exif orientation into `transformFlags`, `irot`, and `imir`
/// when the Exif payload is valid (leaving them unchanged if Exif is empty or invalid).
///
/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose `exif` field is
///   either empty/default or managed by `crabby_avifRWData*`.
/// - When `exifSize > 0`, `exif` (if non-null) must point to at least `exifSize` initialized bytes
///   valid for reads for the duration of this call (`exifSize <= isize::MAX`, and may alias
///   `image.exif.data`).
/// - When `exifSize == 0`, `exif` is not dereferenced (may be null) and any existing `exif` buffer
///   is freed. Passing null for `image`, or null for `exif` when `exifSize > 0`, returns
///   `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageSetMetadataExif(
    image: *mut avifImage,
    exif: *const u8,
    exifSize: usize,
) -> avifResult {
    check_pointer!(image);
    let image = deref_mut!(image);
    // SAFETY: `&mut image.exif` is a valid mutable `avifRWData`, and caller preconditions for
    // `exif` and `exifSize` match `crabby_avifRWDataSet`.
    let res = unsafe { crabby_avifRWDataSet(&mut image.exif, exif, exifSize) };
    if res != avifResult::Ok {
        return res;
    }
    if image.exif.size > 0 && check_slice_from_raw_parts_safety(image.exif.data, image.exif.size) {
        // SAFETY: `crabby_avifRWDataSet` just succeeded with `image.exif.size > 0` and
        // `check_slice_from_raw_parts_safety` verified `image.exif.data` is non-null and
        // `image.exif.size <= isize::MAX`, pointing to initialized bytes owned by `image.exif`.
        let exif_slice = unsafe { std::slice::from_raw_parts(image.exif.data, image.exif.size) };
        if let Ok((irot_angle, imir_axis)) = crate::parser::exif::parse_orientation(exif_slice) {
            let other_flags = image.transformFlags & !(AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR);
            image.transformFlags = other_flags
                | if irot_angle.is_some() { AVIF_TRANSFORM_IROT } else { 0 }
                | if imir_axis.is_some() { AVIF_TRANSFORM_IMIR } else { 0 };
            image.irot.angle = irot_angle.unwrap_or(0);
            image.imir.axis = imir_axis.unwrap_or(0);
        }
    }
    avifResult::Ok
}

/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose `xmp` field is
///   either empty/default or managed by `crabby_avifRWData*`.
/// - When `xmpSize > 0`, `xmp` (if non-null) must point to at least `xmpSize` initialized bytes
///   valid for reads for the duration of this call (`xmpSize <= isize::MAX`, and may alias
///   `image.xmp.data`).
/// - When `xmpSize == 0`, `xmp` is not dereferenced (may be null) and any existing `xmp` buffer is
///   freed. Passing null for `image`, or null for `xmp` when `xmpSize > 0`, returns
///   `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageSetMetadataXMP(
    image: *mut avifImage,
    xmp: *const u8,
    xmpSize: usize,
) -> avifResult {
    check_pointer!(image);
    let image = deref_mut!(image);
    // SAFETY: `&mut image.xmp` is a valid mutable `avifRWData`, and caller preconditions for
    // `xmp` and `xmpSize` match `crabby_avifRWDataSet`.
    unsafe { crabby_avifRWDataSet(&mut image.xmp, xmp, xmpSize) }
}

/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose `icc` field is
///   either empty/default or managed by `crabby_avifRWData*`.
/// - When `iccSize > 0`, `icc` (if non-null) must point to at least `iccSize` initialized bytes
///   valid for reads for the duration of this call (`iccSize <= isize::MAX`, and may alias
///   `image.icc.data`).
/// - When `iccSize == 0`, `icc` is not dereferenced (may be null) and any existing `icc` buffer is
///   freed. Passing null for `image`, or null for `icc` when `iccSize > 0`, returns
///   `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifImageSetProfileICC(
    image: *mut avifImage,
    icc: *const u8,
    iccSize: usize,
) -> avifResult {
    check_pointer!(image);
    let image = deref_mut!(image);
    // SAFETY: `&mut image.icc` is a valid mutable `avifRWData`, and caller preconditions for
    // `icc` and `iccSize` match `crabby_avifRWDataSet`.
    unsafe { crabby_avifRWDataSet(&mut image.icc, icc, iccSize) }
}
