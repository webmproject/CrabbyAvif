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

use crate::decoder::ProgressiveState;
use crate::internal_utils::*;
use crate::reformat::coeffs::*;
use crate::utils::clap::*;
use crate::utils::pixels::*;
use crate::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plane {
    Y = 0,
    U = 1,
    V = 2,
    A = 3,
}

impl From<usize> for Plane {
    fn from(plane: usize) -> Self {
        match plane {
            1 => Plane::U,
            2 => Plane::V,
            3 => Plane::A,
            _ => Plane::Y,
        }
    }
}

impl Plane {
    pub(crate) fn as_usize(&self) -> usize {
        match self {
            Plane::Y => 0,
            Plane::U => 1,
            Plane::V => 2,
            Plane::A => 3,
        }
    }
}

/// cbindgen:ignore
pub const MAX_PLANE_COUNT: usize = 4;
pub const YUV_PLANES: [Plane; 3] = [Plane::Y, Plane::U, Plane::V];
pub const A_PLANE: [Plane; 1] = [Plane::A];
pub const ALL_PLANES: [Plane; MAX_PLANE_COUNT] = [Plane::Y, Plane::U, Plane::V, Plane::A];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
// VideoFullRangeFlag as specified in ISO/IEC 23091-2/ITU-T H.273.
pub enum YuvRange {
    Limited = 0,
    #[default]
    Full = 1,
}

#[derive(Default)]
pub struct Image {
    // Image dimensions in pixels.
    pub width: u32,
    pub height: u32,
    // Bit depth of the image per channel (8, 10, 12, 16, or 32).
    pub depth: u8,

    // Format of the luma and chroma planes.
    pub yuv_format: PixelFormat,
    pub yuv_range: YuvRange,
    pub chroma_sample_position: ChromaSamplePosition,

    // Presence and format of the alpha plane.
    pub alpha_present: bool,
    pub alpha_premultiplied: bool,

    // Number of bytes per row for each plane.
    pub row_bytes: [u32; MAX_PLANE_COUNT],

    // Luma, chroma, and alpha planes.
    pub planes: [Option<Pixels>; MAX_PLANE_COUNT],

    // CICP triplet.
    pub color_primaries: ColorPrimaries,
    pub transfer_characteristics: TransferCharacteristics,
    pub matrix_coefficients: MatrixCoefficients,

    // Render-related metadata.
    pub clli: Option<ContentLightLevelInformation>,
    pub pasp: Option<PixelAspectRatio>,
    pub clap: Option<CleanAperture>,
    pub irot_angle: Option<u8>,
    pub imir_axis: Option<u8>,

    // Sequences of metadata bytes.
    pub exif: Vec<u8>,
    pub icc: Vec<u8>,
    pub xmp: Vec<u8>,

    // These fields are only filled by the decoder and are ignored by the encoder.
    pub image_sequence_track_present: bool,
    pub progressive_state: ProgressiveState,
}

pub struct PlaneData {
    pub width: u32,
    pub height: u32,
    pub row_bytes: u32,
    pub pixel_size: u32,
}

impl Image {
    // Creates an instance with all the properties of self but with pixels and
    // Exif, XMP, ICC metadata left unallocated.
    pub(crate) fn shallow_clone(&self) -> Self {
        Self {
            // Fields requiring dynamic allocation.
            row_bytes: [0; MAX_PLANE_COUNT],
            planes: [const { None }; MAX_PLANE_COUNT],
            exif: Vec::new(),
            icc: Vec::new(),
            xmp: Vec::new(),

            // All other field values can be copied.
            ..*self
        }
    }

    pub fn try_deep_clone(&self) -> AvifResult<Self> {
        let mut image = self.shallow_clone();
        for plane in ALL_PLANES.iter().filter(|p| self.has_plane(**p)) {
            // Allocate and copy row by row to avoid carrying large row padding
            // over if any.
            image.allocate_plane(*plane)?;
            for y in 0..self.height(*plane) as u32 {
                if self.depth <= 8 {
                    image
                        .row_mut(*plane, y)?
                        .copy_from_slice(self.row(*plane, y)?);
                } else {
                    image
                        .row16_mut(*plane, y)?
                        .copy_from_slice(self.row16(*plane, y)?);
                }
            }
        }
        image.exif = self.exif.try_clone()?;
        image.icc = self.icc.try_clone()?;
        image.xmp = self.xmp.try_clone()?;
        Ok(image)
    }

    pub(crate) fn is_supported_depth(depth: u8) -> bool {
        match depth {
            8 | 10 | 12 | 16 => true,
            #[cfg(feature = "satofloat")]
            32 => true,
            _ => false,
        }
    }

    // Checks integer sample depths representable in u8/u16 Pixels planes (intentionally
    // excluding 32-bit satofloat, which is_supported_depth() accepts for pixi parsing).
    pub(crate) fn depth_valid(&self) -> bool {
        matches!(self.depth, 8 | 10 | 12 | 16)
    }

    pub fn max_channel(&self) -> u16 {
        match self.depth {
            8 | 10 | 12 | 16 => ((1u32 << self.depth) - 1) as u16,
            _ => 0,
        }
    }

    pub(crate) fn max_channel_f(&self) -> f32 {
        self.max_channel() as f32
    }

    pub fn has_plane(&self, plane: Plane) -> bool {
        let plane_index = plane.as_usize();
        if self.planes[plane_index].is_none() || self.row_bytes[plane_index] == 0 {
            return false;
        }
        self.planes[plane_index].unwrap_ref().has_data()
    }

    pub fn has_alpha(&self) -> bool {
        self.has_plane(Plane::A)
    }

    pub(crate) fn has_same_properties(&self, other: &Image) -> bool {
        self.width == other.width && self.height == other.height && self.depth == other.depth
    }

    // TODO: b/392112497 - remove this annotation once encoder feature is enabled by default.
    #[allow(dead_code)]
    pub(crate) fn has_same_cicp(&self, other: &Image) -> bool {
        self.depth == other.depth
            && self.yuv_format == other.yuv_format
            && self.yuv_range == other.yuv_range
            && self.chroma_sample_position == other.chroma_sample_position
            && self.color_primaries == other.color_primaries
            && self.transfer_characteristics == other.transfer_characteristics
            && self.matrix_coefficients == other.matrix_coefficients
    }

    pub fn has_same_properties_and_cicp(&self, other: &Image) -> bool {
        self.has_same_properties(other) && self.has_same_cicp(other)
    }

    pub(crate) fn plane_width(yuv_format: PixelFormat, plane: Plane, luma_width: u32) -> usize {
        let width = luma_width as usize;
        match plane {
            Plane::Y | Plane::A => width,
            Plane::U => match yuv_format {
                PixelFormat::Yuv444 => width,
                PixelFormat::AndroidP010 | PixelFormat::AndroidNv12 | PixelFormat::AndroidNv21 => {
                    width.div_ceil(2) * 2
                }
                PixelFormat::Yuv420 | PixelFormat::Yuv422 => width.div_ceil(2),
                PixelFormat::None | PixelFormat::Yuv400 => 0,
            },
            Plane::V => match yuv_format {
                PixelFormat::Yuv444 => width,
                PixelFormat::Yuv420 | PixelFormat::Yuv422 => width.div_ceil(2),
                PixelFormat::None
                | PixelFormat::Yuv400
                | PixelFormat::AndroidP010
                | PixelFormat::AndroidNv12
                | PixelFormat::AndroidNv21 => 0,
            },
        }
    }

    pub(crate) fn plane_height(yuv_format: PixelFormat, plane: Plane, luma_height: u32) -> usize {
        let height = luma_height as usize;
        match plane {
            Plane::Y | Plane::A => height,
            Plane::U => match yuv_format {
                PixelFormat::Yuv444 | PixelFormat::Yuv422 => height,
                PixelFormat::Yuv420
                | PixelFormat::AndroidP010
                | PixelFormat::AndroidNv12
                | PixelFormat::AndroidNv21 => height.div_ceil(2),
                PixelFormat::None | PixelFormat::Yuv400 => 0,
            },
            Plane::V => match yuv_format {
                PixelFormat::Yuv444 | PixelFormat::Yuv422 => height,
                PixelFormat::Yuv420 => height.div_ceil(2),
                PixelFormat::None
                | PixelFormat::Yuv400
                | PixelFormat::AndroidP010
                | PixelFormat::AndroidNv12
                | PixelFormat::AndroidNv21 => 0,
            },
        }
    }

    pub fn width(&self, plane: Plane) -> usize {
        Self::plane_width(self.yuv_format, plane, self.width)
    }

    pub fn height(&self, plane: Plane) -> usize {
        Self::plane_height(self.yuv_format, plane, self.height)
    }

    pub fn plane_data(&self, plane: Plane) -> Option<PlaneData> {
        if !self.has_plane(plane) {
            return None;
        }
        Some(PlaneData {
            width: self.width(plane) as u32,
            height: self.height(plane) as u32,
            row_bytes: self.row_bytes[plane.as_usize()],
            pixel_size: if self.depth == 8 { 1 } else { 2 },
        })
    }

    pub fn row(&self, plane: Plane, row: u32) -> AvifResult<&[u8]> {
        let plane_data = self.plane_data(plane).ok_or(AvifError::NoContent)?;
        let start = checked_mul!(row, plane_data.row_bytes)?;
        self.planes[plane.as_usize()]
            .unwrap_ref()
            .slice(start, plane_data.width)
    }

    pub fn row_mut(&mut self, plane: Plane, row: u32) -> AvifResult<&mut [u8]> {
        let plane_data = self.plane_data(plane).ok_or(AvifError::NoContent)?;
        let start = checked_mul!(row, plane_data.row_bytes)?;
        self.planes[plane.as_usize()]
            .unwrap_mut()
            .slice_mut(start, plane_data.width)
    }

    pub fn row16(&self, plane: Plane, row: u32) -> AvifResult<&[u16]> {
        let plane_data = self.plane_data(plane).ok_or(AvifError::NoContent)?;
        let start = checked_mul!(row, plane_data.row_bytes / 2)?;
        self.planes[plane.as_usize()]
            .unwrap_ref()
            .slice16(start, plane_data.width)
    }

    pub fn row16_mut(&mut self, plane: Plane, row: u32) -> AvifResult<&mut [u16]> {
        let plane_data = self.plane_data(plane).ok_or(AvifError::NoContent)?;
        let start = checked_mul!(row, plane_data.row_bytes / 2)?;
        self.planes[plane.as_usize()]
            .unwrap_mut()
            .slice16_mut(start, plane_data.width)
    }

    // Replaces the given planes by owned copies of their region described by `rect` (with x and y
    // rounded down to the chroma subsampling of the image). The image dimensions are not modified.
    // self is left untouched if any of the planes cannot be cropped.
    pub(crate) fn crop_planes_in_place(
        &mut self,
        planes: &[Plane],
        rect: &CropRect,
    ) -> AvifResult<()> {
        let aligned = rect.align_to_pixel_format(self.yuv_format);
        if !aligned.is_within(self.width, self.height) {
            return AvifError::invalid_argument();
        }
        // Holds the cropped planes until all of them are successfully cropped.
        let mut dst = self.shallow_clone();
        dst.width = aligned.width;
        dst.height = aligned.height;
        for &plane in planes {
            if !self.has_plane(plane) {
                continue;
            }
            let (plane_x, plane_y) = if matches!(plane, Plane::Y | Plane::A) {
                (usize_from_u32(aligned.x)?, aligned.y)
            } else {
                (
                    usize_from_u32(self.yuv_format.apply_chroma_shift_x(aligned.x))?,
                    self.yuv_format.apply_chroma_shift_y(aligned.y),
                )
            };
            dst.allocate_plane(plane)?;
            if !dst.has_plane(plane) {
                continue;
            }
            let plane_x_end = checked_add!(plane_x, dst.width(plane))?;
            for y in 0..u32_from_usize(dst.height(plane))? {
                let src_y = checked_add!(plane_y, y)?;
                if self.depth == 8 {
                    let src_row = self
                        .row(plane, src_y)?
                        .get(plane_x..plane_x_end)
                        .ok_or(AvifError::InvalidArgument)?;
                    dst.row_mut(plane, y)?.copy_from_slice(src_row);
                } else {
                    let src_row = self
                        .row16(plane, src_y)?
                        .get(plane_x..plane_x_end)
                        .ok_or(AvifError::InvalidArgument)?;
                    dst.row16_mut(plane, y)?.copy_from_slice(src_row);
                }
            }
        }
        for &plane in planes {
            if self.has_plane(plane) {
                let plane_index = plane.as_usize();
                self.planes[plane_index] = dst.planes[plane_index].take();
                self.row_bytes[plane_index] = dst.row_bytes[plane_index];
            }
        }
        Ok(())
    }

    pub(crate) fn crop_in_place(&mut self, rect: &CropRect) -> AvifResult<()> {
        if rect.covers(self.width, self.height) {
            self.clap = None;
            return Ok(());
        }
        let aligned = rect.align_to_pixel_format(self.yuv_format);
        self.crop_planes_in_place(&ALL_PLANES, &aligned)?;
        self.width = aligned.width;
        self.height = aligned.height;
        self.clap = None;
        Ok(())
    }

    pub(crate) fn scale_planes_in_place(
        &mut self,
        width: u32,
        height: u32,
        category: Category,
    ) -> AvifResult<()> {
        if self.width == width && self.height == height {
            return Ok(());
        }
        if category == Category::Color {
            self.scale(width, height)?;
        } else {
            self.scale_category(width, height, category)?;
        }
        if category != Category::Alpha {
            self.clap = None;
        }
        Ok(())
    }

    // Returns a view of only the alpha plane of self described by `rect` (in luma coordinates,
    // with no chroma subsampling alignment requirement). Exif, XMP, ICC, and clap data are not
    // copied.
    //
    // The returned image must not outlive self and the pixel buffers of self must not be
    // reallocated or freed while the view is alive.
    pub(crate) fn view_plane_a(&self, rect: &CropRect) -> AvifResult<Image> {
        if !rect.is_within(self.width, self.height) || !self.has_plane(Plane::A) {
            return AvifError::invalid_argument();
        }
        let mut image = self.shallow_clone();
        image.width = rect.width;
        image.height = rect.height;
        image.clap = None;
        let a = Plane::A.as_usize();
        let x = usize_from_u32(rect.x)?;
        let x_end = checked_add!(x, usize_from_u32(rect.width)?)?;
        let last_y = checked_sub!(checked_add!(rect.y, rect.height)?, 1)?;
        let (ptr, stride) = if image.depth == 8 {
            let _ = self
                .row(Plane::A, last_y)?
                .get(x..x_end)
                .ok_or(AvifError::NoContent)?;
            let ptr = self
                .row(Plane::A, rect.y)?
                .get(x..x_end)
                .ok_or(AvifError::NoContent)?
                .as_ptr() as *mut u8;
            (ptr, usize_from_u32(self.row_bytes[a])?)
        } else {
            if !self.row_bytes[a].is_multiple_of(2) {
                return AvifError::no_content();
            }
            let _ = self
                .row16(Plane::A, last_y)?
                .get(x..x_end)
                .ok_or(AvifError::NoContent)?;
            let ptr = self
                .row16(Plane::A, rect.y)?
                .get(x..x_end)
                .ok_or(AvifError::NoContent)?
                .as_ptr() as *mut u8;
            (ptr, usize_from_u32(self.row_bytes[a] / 2)?)
        };
        let size = checked_add!(
            checked_mul!(usize_from_u32(rect.height - 1)?, stride)?,
            usize_from_u32(rect.width)?
        )?;
        image.planes[a] = Some(Pixels::from_raw_pointer_and_size(
            ptr,
            image.depth as _,
            size,
        )?);
        image.row_bytes[a] = self.row_bytes[a];
        Ok(image)
    }

    // Returns a view of the region of self described by `rect`. The returned image has the same
    // properties as self and points to the pixel values of self (no pixel data is copied). Exif,
    // XMP and ICC data are not copied. `rect` must be a valid rectangle within the bounds of self,
    // with x and y aligned to the chroma subsampling of the image.
    //
    // The returned image must not outlive self and the pixel buffers of self must not be
    // reallocated or freed while the view is alive.
    //
    // This function may not be used in all configurations.
    #[allow(dead_code)]
    pub(crate) fn view(&self, rect: &CropRect) -> AvifResult<Image> {
        if !rect.is_valid(self.width, self.height, self.yuv_format) {
            return AvifError::invalid_argument();
        }
        let mut image = self.shallow_clone();
        image.width = rect.width;
        image.height = rect.height;
        for plane in ALL_PLANES {
            if !self.has_plane(plane) {
                continue;
            }
            let (x, y) = if plane == Plane::Y || plane == Plane::A {
                (usize_from_u32(rect.x)?, rect.y)
            } else {
                (
                    usize_from_u32(image.yuv_format.apply_chroma_shift_x(rect.x))?,
                    image.yuv_format.apply_chroma_shift_y(rect.y),
                )
            };
            let ptr = if image.depth == 8 {
                let row = self.row(plane, y)?;
                row.get(x..).ok_or(AvifError::InvalidArgument)?.as_ptr() as *mut u8
            } else {
                let row = self.row16(plane, y)?;
                row.get(x..).ok_or(AvifError::InvalidArgument)?.as_ptr() as *mut u8
            };
            image.planes[plane.as_usize()] = Some(Pixels::from_raw_pointer(
                ptr,
                image.depth as _,
                u32_from_usize(image.height(plane))?,
                self.row_bytes[plane.as_usize()],
            )?);
            image.row_bytes[plane.as_usize()] = self.row_bytes[plane.as_usize()];
        }
        Ok(image)
    }

    // Returns a view with the same image properties as self and pointing to
    // the pixel values of self. Copies all Exif, XMP and ICC data if any.
    #[cfg(feature = "cli")]
    pub fn cropped_image(&self) -> AvifResult<Image> {
        match self.clap {
            Some(clap) => {
                let rect = CropRect::create_from(&clap, self.width, self.height, self.yuv_format)?;
                let mut image = self.view(&rect)?;
                image.exif = self.exif.try_clone()?;
                image.xmp = self.xmp.try_clone()?;
                image.icc = self.icc.try_clone()?;
                Ok(image)
            }
            None => Err(AvifError::InvalidArgument),
        }
    }

    #[cfg(feature = "libyuv")]
    pub(crate) fn plane_ptrs(&self) -> [*const u8; 4] {
        ALL_PLANES.map(|x| {
            if self.has_plane(x) {
                self.planes[x.as_usize()].unwrap_ref().ptr()
            } else {
                std::ptr::null()
            }
        })
    }

    #[cfg(any(feature = "libyuv", feature = "sharpyuv"))]
    pub(crate) fn plane_ptrs_mut(&mut self) -> [*mut u8; 4] {
        ALL_PLANES.map(|x| {
            if self.has_plane(x) {
                self.planes[x.as_usize()].unwrap_mut().ptr_mut_generic()
            } else {
                std::ptr::null_mut()
            }
        })
    }

    #[cfg(feature = "libyuv")]
    pub(crate) fn plane16_ptrs(&self) -> [*const u16; 4] {
        ALL_PLANES.map(|x| {
            if self.has_plane(x) {
                self.planes[x.as_usize()].unwrap_ref().ptr16()
            } else {
                std::ptr::null()
            }
        })
    }

    #[cfg(any(feature = "libyuv", feature = "jpegxl"))]
    pub(crate) fn plane_row_bytes(&self) -> AvifResult<[i32; 4]> {
        let mut row_bytes = [0i32; 4];
        for plane in ALL_PLANES {
            if self.has_plane(plane) {
                row_bytes[plane.as_usize()] = i32_from_u32(self.row_bytes[plane.as_usize()])?;
            }
        }
        Ok(row_bytes)
    }

    pub(crate) fn free_planes(&mut self, planes: &[Plane]) {
        for plane in planes {
            let plane = plane.as_usize();
            self.planes[plane] = None;
            self.row_bytes[plane] = 0;
        }
    }

    #[cfg(any(feature = "dav1d", feature = "native_av1"))]
    pub(crate) fn clear_chroma_planes(&mut self) {
        self.free_planes(&[Plane::U, Plane::V])
    }

    fn allocate_plane(&mut self, plane: Plane) -> AvifResult<()> {
        // Rust has no idiomatic way to allocate memory without initializing it.
        const DEFAULT_VALUE: u16 = 0; // The default value does not matter.
        self.allocate_plane_with_default_value(plane, DEFAULT_VALUE)
    }

    fn allocate_plane_with_default_value(
        &mut self,
        plane: Plane,
        default_value: u16,
    ) -> AvifResult<()> {
        let plane_index = plane.as_usize();
        let width = round2_usize(self.width(plane));
        let plane_size = checked_mul!(width, round2_usize(self.height(plane)))?;
        if plane_size == 0 {
            self.planes[plane_index] = None;
            self.row_bytes[plane_index] = 0;
        } else {
            self.planes[plane_index] = Some(if self.depth == 8 {
                Pixels::Buffer(Vec::new())
            } else {
                Pixels::Buffer16(Vec::new())
            });
            let pixels = self.planes[plane_index].unwrap_mut();
            pixels.resize(plane_size, default_value)?;
            let pixel_size: usize = if self.depth == 8 { 1 } else { 2 };
            self.row_bytes[plane_index] = u32_from_usize(checked_mul!(width, pixel_size)?)?;
        }
        Ok(())
    }

    pub(crate) fn allocate_planes_with_default_values(
        &mut self,
        category: Category,
        default_values: [u16; 4],
    ) -> AvifResult<()> {
        if !self.depth_valid() {
            return AvifError::unsupported_depth();
        }
        for plane in category.planes() {
            self.allocate_plane_with_default_value(*plane, default_values[plane.as_usize()])?;
        }
        Ok(())
    }

    pub fn allocate_planes(&mut self, category: Category) -> AvifResult<()> {
        self.allocate_planes_with_default_values(category, [0, 0, 0, self.max_channel()])
    }

    #[cfg(feature = "encoder")]
    pub(crate) fn copy_and_pad(&mut self, image: &Image) -> AvifResult<()> {
        if image.width > self.width || image.height > self.height {
            return AvifError::invalid_argument();
        }
        self.allocate_planes(Category::Color)?;
        if image.has_alpha() {
            self.allocate_planes(Category::Alpha)?;
        }
        for plane in ALL_PLANES {
            let src_plane = match image.plane_data(plane) {
                Some(pd) => pd,
                None => continue,
            };
            if self.depth == 8 {
                for y in 0..src_plane.height {
                    let src_row = image.row(plane, y)?;
                    let dst_row = self.row_mut(plane, y)?;
                    let src_len = src_row.len();
                    let dst_slice = dst_row
                        .get_mut(0..src_len)
                        .ok_or(AvifError::UnknownError("".into()))?;
                    dst_slice.copy_from_slice(src_row);
                    let last_pixel = *src_row.last().ok_or(AvifError::UnknownError("".into()))?;
                    let dst_slice = dst_row
                        .get_mut(src_len..)
                        .ok_or(AvifError::UnknownError("".into()))?;
                    dst_slice.fill(last_pixel);
                }
            } else {
                for y in 0..src_plane.height {
                    let src_row = image.row16(plane, y)?;
                    let dst_row = self.row16_mut(plane, y)?;
                    let src_len = src_row.len();
                    let dst_slice = dst_row
                        .get_mut(0..src_len)
                        .ok_or(AvifError::UnknownError("".into()))?;
                    dst_slice.copy_from_slice(src_row);
                    let last_pixel = *src_row.last().ok_or(AvifError::UnknownError("".into()))?;
                    let dst_slice = dst_row
                        .get_mut(src_len..)
                        .ok_or(AvifError::UnknownError("".into()))?;
                    dst_slice.fill(last_pixel);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn convert_rgba16_to_yuva(&self, rgba: [u16; 4]) -> [u16; 4] {
        if !self.depth_valid() {
            return [0; 4];
        }
        let r = rgba[0] as f32 / 65535.0;
        let g = rgba[1] as f32 / 65535.0;
        let b = rgba[2] as f32 / 65535.0;
        let coeffs = calculate_yuv_coefficients(self.color_primaries, self.matrix_coefficients);
        let y = coeffs[0] * r + coeffs[1] * g + coeffs[2] * b;
        let u = (b - y) / (2.0 * (1.0 - coeffs[2]));
        let v = (r - y) / (2.0 * (1.0 - coeffs[0]));
        let uv_bias = (1u32 << (self.depth - 1)) as f32;
        let max_channel = self.max_channel_f();
        [
            (y * max_channel).clamp(0.0, max_channel) as u16,
            (u * max_channel + uv_bias).clamp(0.0, max_channel) as u16,
            (v * max_channel + uv_bias).clamp(0.0, max_channel) as u16,
            ((rgba[3] as f32) / 65535.0 * max_channel).round() as u16,
        ]
    }

    // This function is not used in all configurations.
    #[allow(dead_code)]
    pub fn is_opaque(&self) -> AvifResult<bool> {
        if let Some(plane_data) = self.plane_data(Plane::A) {
            let opaque_value = self.max_channel();
            if self.depth == 8 {
                for y in 0..plane_data.height {
                    let row = self.row(Plane::A, y)?;
                    if !row.iter().all(|pixel| *pixel == opaque_value as u8) {
                        return Ok(false);
                    }
                }
            } else {
                for y in 0..plane_data.height {
                    let row = self.row16(Plane::A, y)?;
                    if !row.iter().all(|pixel| *pixel == opaque_value) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    pub fn fill_plane_with_value(&mut self, plane: Plane, value: u16) -> AvifResult<()> {
        if let Some(plane_data) = self.plane_data(plane) {
            let width = plane_data.width as usize;
            if self.depth == 8 {
                for y in 0..plane_data.height {
                    let row = self
                        .row_mut(plane, y)?
                        .get_mut(..width)
                        .ok_or(AvifError::NoContent)?;
                    row.fill(value as u8);
                }
            } else {
                for y in 0..plane_data.height {
                    let row = self
                        .row16_mut(plane, y)?
                        .get_mut(..width)
                        .ok_or(AvifError::NoContent)?;
                    row.fill(value);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "png")]
    pub(crate) fn remove_trailing_null_from_xmp(&mut self) {
        let len = self.xmp.len();
        if len >= 2
            && self.xmp.get(len - 1) == Some(&0)
            && self.xmp.get(len - 2).is_some_and(|&b| b != 0)
        {
            self.xmp.pop();
        }
    }
}

#[cfg(feature = "satofloat")]
pub type FloatPlanes = [Option<Vec<f32>>; MAX_PLANE_COUNT];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::clap::CleanAperture;
    use test_case::test_case;

    #[test_case(8 ; "8bit")]
    #[test_case(10 ; "10bit")]
    fn view_plane_a_offsets_and_bottom_right_crop(depth: u8) -> AvifResult<()> {
        let clap = CleanAperture::create_from(
            &CropRect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            5,
            4,
            PixelFormat::Yuv420,
        )?;
        let mut img = Image {
            width: 5,
            height: 4,
            depth,
            yuv_format: PixelFormat::Yuv420,
            clap: Some(clap),
            ..Image::default()
        };
        // Use an exact-fit buffer (no extra padding beyond width * height) so a bottom-right
        // crop with x > 0 and y + height == img.height verifies the view slice does not
        // overrun the allocation on the final row.
        let a = Plane::A.as_usize();
        if depth == 8 {
            let buf: Vec<u8> = (0..20u8).map(|i| 10 + i).collect();
            img.planes[a] = Some(Pixels::Buffer(buf));
            img.row_bytes[a] = 5;
        } else {
            let buf: Vec<u16> = (0..20u16).map(|i| 100 + i * 3).collect();
            img.planes[a] = Some(Pixels::Buffer16(buf));
            img.row_bytes[a] = 10;
        }

        // Odd x/y offset (not chroma-aligned) extending to the bottom-right corner (x=1..5, y=1..4).
        let rect = CropRect {
            x: 1,
            y: 1,
            width: 4,
            height: 3,
        };
        let view = img.view_plane_a(&rect)?;
        assert_eq!(view.width, 4);
        assert_eq!(view.height, 3);
        assert!(view.clap.is_none());
        assert!(!view.has_plane(Plane::Y));
        assert!(view.has_plane(Plane::A));
        for vy in 0..3u32 {
            if depth == 8 {
                let row = view.row(Plane::A, vy)?;
                let expected: Vec<u8> = (0..4u8)
                    .map(|vx| 10 + ((vy + 1) as u8) * 5 + (vx + 1))
                    .collect();
                assert_eq!(row, expected.as_slice());
            } else {
                let row = view.row16(Plane::A, vy)?;
                let expected: Vec<u16> = (0..4u16)
                    .map(|vx| 100 + ((vy as u16 + 1) * 5 + (vx + 1)) * 3)
                    .collect();
                assert_eq!(row, expected.as_slice());
            }
        }
        Ok(())
    }

    #[test]
    fn view_plane_a_rejects_invalid_inputs() -> AvifResult<()> {
        let mut img = Image {
            width: 4,
            height: 4,
            depth: 8,
            yuv_format: PixelFormat::Yuv420,
            ..Image::default()
        };
        img.allocate_planes(Category::Color)?;
        let valid_rect = CropRect {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        };
        // Missing alpha plane.
        assert_eq!(
            img.view_plane_a(&valid_rect).err(),
            Some(AvifError::InvalidArgument)
        );

        img.allocate_planes(Category::Alpha)?;
        // Out-of-bounds crop rectangles.
        for bad_rect in [
            CropRect {
                x: 0,
                y: 0,
                width: 0,
                height: 2,
            },
            CropRect {
                x: 3,
                y: 0,
                width: 2,
                height: 2,
            },
            CropRect {
                x: 0,
                y: 3,
                width: 2,
                height: 2,
            },
        ] {
            assert_eq!(
                img.view_plane_a(&bad_rect).err(),
                Some(AvifError::InvalidArgument)
            );
        }
        Ok(())
    }

    #[test]
    fn max_channel_and_allocate_planes_depth32() {
        let mut img = Image {
            width: 4,
            height: 4,
            yuv_format: PixelFormat::Yuv444,
            ..Image::default()
        };
        for depth in [0, 9, 32, 255] {
            img.depth = depth;
            assert_eq!(img.max_channel(), 0);
            assert_eq!(
                img.allocate_planes(Category::Color),
                Err(AvifError::UnsupportedDepth)
            );
            assert_eq!(img.convert_rgba16_to_yuva([0, 0, 0, 65535]), [0; 4]);
        }
    }
}
