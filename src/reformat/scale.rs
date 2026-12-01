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

use crate::image::*;
use crate::internal_utils::*;
use crate::utils::pixels::Pixels;
use crate::*;

use libyuv_sys::bindings::*;

const LIBYUV_LIMIT: u32 = 16384;

fn use_rust_scaler(src_width: u32, src_height: u32, dst_width: u32, dst_height: u32) -> bool {
    src_width > LIBYUV_LIMIT
        || src_height > LIBYUV_LIMIT
        || dst_width > LIBYUV_LIMIT
        || dst_height > LIBYUV_LIMIT
}

fn fixed_div(num: u32, div: u32) -> u64 {
    if div == 0 {
        return 0;
    }
    ((num as u64) << 16) / div as u64
}

fn scale_slope(
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> (u64, u64, u64, u64) {
    let dx = fixed_div(src_width, dst_width);
    let dy = fixed_div(src_height, dst_height);
    let x = dx >> 1;
    let y = dy >> 1;
    (x, y, dx, dy)
}

fn scale_cols(dst: &mut [u8], src: &[u8], mut x: u64, dx: u64) -> AvifResult<()> {
    for dst_pixel in dst {
        *dst_pixel = *src.get((x >> 16) as usize).ok_or(AvifError::NoContent)?;
        x += dx;
    }
    Ok(())
}

fn scale_cols16(
    dst: &mut [u16],
    src: &[u16],
    mut x: u64,
    dx: u64,
    right_shift: u8,
) -> AvifResult<()> {
    for dst_pixel in dst {
        *dst_pixel = *src.get((x >> 16) as usize).ok_or(AvifError::NoContent)? >> right_shift;
        x += dx;
    }
    Ok(())
}

fn scale_uv_cols(dst: &mut [u8], src: &[u8], mut x: u64, dx: u64) -> AvifResult<()> {
    for dst_pair in dst.chunks_exact_mut(2) {
        let src_idx = ((x >> 16) as usize) * 2;
        if let ([d0, d1], Some([s0, s1])) = (dst_pair, src.get(src_idx..src_idx + 2)) {
            *d0 = *s0;
            *d1 = *s1;
        } else {
            return AvifError::no_content();
        }
        x += dx;
    }
    Ok(())
}

fn scale_p010_chroma_col(
    dst: &mut [u16],
    src: &[u16],
    mut x: u64,
    dx: u64,
    offset: usize,
) -> AvifResult<()> {
    for dst_pixel in dst {
        let src_idx = ((x >> 16) as usize) * 2 + offset;
        *dst_pixel = *src.get(src_idx).ok_or(AvifError::NoContent)? >> 6;
        x += dx;
    }
    Ok(())
}

impl Image {
    fn scale_plane_impl(&mut self, src: &Image, plane: Plane, right_shift: u8) -> AvifResult<()> {
        let dst_width = self.width(plane);
        let dst_height = self.height(plane);
        if dst_width == 0 || dst_height == 0 {
            return Ok(());
        }
        let (x, mut y, dx, dy) = scale_slope(
            src.width(plane) as u32,
            src.height(plane) as u32,
            dst_width as u32,
            dst_height as u32,
        );
        if src.depth > 8 {
            for i in 0..dst_height as u32 {
                let src_row = src.row16(plane, (y >> 16) as u32)?;
                let dst_row = self.row16_mut(plane, i)?;
                scale_cols16(dst_row, src_row, x, dx, right_shift)?;
                y += dy;
            }
        } else {
            for i in 0..dst_height as u32 {
                let src_row = src.row(plane, (y >> 16) as u32)?;
                let dst_row = self.row_mut(plane, i)?;
                scale_cols(dst_row, src_row, x, dx)?;
                y += dy;
            }
        }
        Ok(())
    }

    fn scale_p010_chroma_impl(&mut self, src: &Image) -> AvifResult<()> {
        let dst_width = self.width(Plane::U);
        let dst_height = self.height(Plane::U);
        if dst_width == 0 || dst_height == 0 {
            return Ok(());
        }
        let (x, mut y, dx, dy) = scale_slope(
            src.width(Plane::U) as u32 / 2,
            src.height(Plane::U) as u32,
            dst_width as u32,
            dst_height as u32,
        );
        for i in 0..dst_height as u32 {
            let src_row = src.row16(Plane::U, (y >> 16) as u32)?;
            scale_p010_chroma_col(self.row16_mut(Plane::U, i)?, src_row, x, dx, 0)?;
            scale_p010_chroma_col(self.row16_mut(Plane::V, i)?, src_row, x, dx, 1)?;
            y += dy;
        }
        Ok(())
    }

    fn scale_impl(&mut self, src: &Image, category: Category, src_is_p010: bool) -> AvifResult<()> {
        if src.width < self.width || src.height < self.height {
            // This function only supports scaling down.
            return Err(AvifError::NotImplemented);
        }
        if src_is_p010 {
            if category == Category::Alpha {
                if src.has_plane(Plane::A) && self.has_plane(Plane::A) {
                    self.scale_plane_impl(src, Plane::A, 6)?;
                }
            } else {
                if src.has_plane(Plane::Y) && self.has_plane(Plane::Y) {
                    self.scale_plane_impl(src, Plane::Y, 6)?;
                }
                if src.has_plane(Plane::U) && self.has_plane(Plane::U) && self.has_plane(Plane::V) {
                    self.scale_p010_chroma_impl(src)?;
                }
            }
            return Ok(());
        }
        if category != Category::Alpha
            && (self.yuv_format == PixelFormat::AndroidNv12
                || self.yuv_format == PixelFormat::AndroidNv21)
        {
            if self.width < 2 || self.height < 2 {
                return Err(AvifError::NotImplemented);
            }
            self.scale_plane_impl(src, Plane::Y, 0)?;
            let plane = Plane::U;
            // scale_slope and scale_uv_cols expect the width of one chroma plane whereas
            // self.width(plane) will return the width of the interleaved chrome planes in case of
            // Nv12/Nv21. So divide width by 2 when calling these functions.
            let dst_width = self.width(plane) / 2;
            let dst_height = self.height(plane);
            let (x, mut y, dx, dy) = scale_slope(
                src.width(plane) as u32 / 2,
                src.height(plane) as u32,
                dst_width as u32,
                dst_height as u32,
            );
            for i in 0..dst_height as u32 {
                let src_row = src.row(plane, (y >> 16) as u32)?;
                let dst_row = self.row_mut(plane, i)?;
                scale_uv_cols(dst_row, src_row, x, dx)?;
                y += dy;
            }
            return Ok(());
        }
        for plane in category.planes() {
            if !src.has_plane(*plane) || !self.has_plane(*plane) {
                continue;
            }
            self.scale_plane_impl(src, *plane, 0)?;
        }
        Ok(())
    }
    // Converts 16-bit P010 alpha samples (stored in the upper 10 bits) into 10-bit samples.
    // Allocates an owned buffer if Plane::A borrows external memory (e.g. MediaCodec or view()).
    fn downshift_p010_alpha(&mut self) -> AvifResult<()> {
        match self.planes[Plane::A.as_usize()] {
            Some(Pixels::Buffer16(_)) => {
                for y in 0..self.height {
                    for pixel in self.row16_mut(Plane::A, y)? {
                        *pixel >>= 6;
                    }
                }
                return Ok(());
            }
            Some(Pixels::Pointer16(_)) => {}
            _ => return AvifError::no_content(),
        }
        let mut dst = image::Image {
            width: self.width,
            height: self.height,
            depth: 10,
            yuv_format: PixelFormat::Yuv420,
            ..image::Image::default()
        };
        dst.allocate_planes(Category::Alpha)?;
        for y in 0..self.height {
            let src_row = self.row16(Plane::A, y)?;
            let dst_row = dst.row16_mut(Plane::A, y)?;
            if dst_row.len() != src_row.len() {
                return AvifError::no_content();
            }
            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = s >> 6;
            }
        }
        let a = Plane::A.as_usize();
        self.planes[a] = dst.planes[a].take();
        self.row_bytes[a] = dst.row_bytes[a];
        Ok(())
    }

    fn validate_scale_plane(&self, plane: Plane) -> AvifResult<PlaneData> {
        let pd = self.plane_data(plane).ok_or(AvifError::NoContent)?;
        if pd.width == 0 || pd.height == 0 {
            return AvifError::no_content();
        }
        let min_row_bytes = checked_mul!(pd.width, pd.pixel_size)?;
        if pd.row_bytes < min_row_bytes {
            return AvifError::no_content();
        }
        if self.depth > 8 {
            if pd.row_bytes % 2 != 0 {
                return AvifError::no_content();
            }
            let _ = self.row16(plane, pd.height - 1)?;
        } else {
            let _ = self.row(plane, pd.height - 1)?;
        }
        Ok(pd)
    }

    pub(crate) fn convert_p010_to_i010(&mut self) -> AvifResult<()> {
        if self.yuv_format != PixelFormat::AndroidP010 {
            return Ok(());
        }
        if !self.has_plane(Plane::Y) && !self.has_plane(Plane::A) {
            return AvifError::no_content();
        }
        if self.has_plane(Plane::Y) {
            // P010 images cannot be scaled using ScalePlane_12 since the U and V planes are
            // interleaved. Convert them into I010 (10-bit Yuv420) with owned buffers.
            let src_y_pd = self.validate_scale_plane(Plane::Y)?;
            let src_uv_pd = self.validate_scale_plane(Plane::U)?;
            let mut i010 = image::Image {
                width: self.width,
                height: self.height,
                depth: 10,
                yuv_format: PixelFormat::Yuv420,
                ..image::Image::default()
            };
            i010.allocate_planes(Category::Color)?;
            let dst_y_pd = i010.validate_scale_plane(Plane::Y)?;
            let dst_u_pd = i010.validate_scale_plane(Plane::U)?;
            let dst_v_pd = i010.validate_scale_plane(Plane::V)?;
            let src_y = self.planes[Plane::Y.as_usize()]
                .as_ref()
                .ok_or(AvifError::NoContent)?
                .ptr16();
            let src_uv = self.planes[Plane::U.as_usize()]
                .as_ref()
                .ok_or(AvifError::NoContent)?
                .ptr16();
            let dst_y = i010.planes[Plane::Y.as_usize()]
                .as_mut()
                .ok_or(AvifError::NoContent)?
                .ptr16_mut();
            let dst_u = i010.planes[Plane::U.as_usize()]
                .as_mut()
                .ok_or(AvifError::NoContent)?
                .ptr16_mut();
            let dst_v = i010.planes[Plane::V.as_usize()]
                .as_mut()
                .ok_or(AvifError::NoContent)?
                .ptr16_mut();
            if src_y.is_null()
                || src_uv.is_null()
                || dst_y.is_null()
                || dst_u.is_null()
                || dst_v.is_null()
            {
                return AvifError::no_content();
            }
            let src_stride_y = i32_from_u32(src_y_pd.row_bytes / 2)?;
            let src_stride_uv = i32_from_u32(src_uv_pd.row_bytes / 2)?;
            let dst_stride_y = i32_from_u32(dst_y_pd.row_bytes / 2)?;
            let dst_stride_u = i32_from_u32(dst_u_pd.row_bytes / 2)?;
            let dst_stride_v = i32_from_u32(dst_v_pd.row_bytes / 2)?;
            let src_width = i32_from_u32(self.width)?;
            let src_height = i32_from_u32(self.height)?;
            // SAFETY: `validate_scale_plane` and the null checks above verified that `src_y` and
            // `src_uv` point to valid, 2-byte aligned `u16` planes covering `src_width x
            // src_height` P010 samples, and `dst_y`, `dst_u`, `dst_v` point to freshly allocated,
            // disjoint, 2-byte aligned `u16` buffers in `i010` with valid strides and capacity.
            let ret = unsafe {
                P010ToI010(
                    src_y,
                    src_stride_y,
                    src_uv,
                    src_stride_uv,
                    dst_y,
                    dst_stride_y,
                    dst_u,
                    dst_stride_u,
                    dst_v,
                    dst_stride_v,
                    src_width,
                    src_height,
                )
            };
            if ret != 0 {
                return AvifError::reformat_failed();
            }
            for plane in YUV_PLANES {
                let idx = plane.as_usize();
                self.planes[idx] = i010.planes[idx].take();
                self.row_bytes[idx] = i010.row_bytes[idx];
            }
        }
        if self.has_plane(Plane::A) {
            let _ = self.validate_scale_plane(Plane::A)?;
            self.downshift_p010_alpha()?;
        }
        self.depth = 10;
        self.yuv_format = PixelFormat::Yuv420;
        Ok(())
    }

    /// Scales all present color and alpha planes of the image to `width x height`.
    pub fn scale(&mut self, width: u32, height: u32) -> AvifResult<()> {
        if self.width == width && self.height == height {
            return Ok(());
        }
        if width == 0 || height == 0 {
            return AvifError::invalid_argument();
        }
        let orig_width = self.width;
        let orig_height = self.height;
        let orig_is_p010 = self.yuv_format == PixelFormat::AndroidP010;
        let has_color =
            self.has_plane(Plane::Y) || self.has_plane(Plane::U) || self.has_plane(Plane::V);
        if has_color {
            self.scale_category_impl(width, height, Category::Color, orig_is_p010, true)?;
        }
        if self.has_plane(Plane::A) {
            self.width = orig_width;
            self.height = orig_height;
            // If `Category::Color` already ran `convert_p010_to_i010()`, `Plane::A` was already
            // downshifted and `self.yuv_format` became `Yuv420`. If `Category::Color` used the
            // direct Rust scaler (> LIBYUV_LIMIT), `Plane::A` still holds P010 samples.
            let alpha_is_p010 = self.yuv_format == PixelFormat::AndroidP010
                || (orig_is_p010 && use_rust_scaler(orig_width, orig_height, width, height));
            if let Err(err) =
                self.scale_category_impl(width, height, Category::Alpha, alpha_is_p010, false)
            {
                if has_color {
                    self.width = width;
                    self.height = height;
                }
                return Err(err);
            }
        }
        if !has_color && !self.has_plane(Plane::A) {
            if self.width > crate::reformat::SCALE_LIMIT
                || self.height > crate::reformat::SCALE_LIMIT
                || width > crate::reformat::SCALE_LIMIT
                || height > crate::reformat::SCALE_LIMIT
            {
                return AvifError::not_implemented();
            }
            self.width = width;
            self.height = height;
        }
        Ok(())
    }

    pub(crate) fn scale_category(
        &mut self,
        width: u32,
        height: u32,
        category: Category,
    ) -> AvifResult<()> {
        let is_p010 = self.yuv_format == PixelFormat::AndroidP010;
        self.scale_category_impl(width, height, category, is_p010, false)
    }

    fn scale_category_impl(
        &mut self,
        width: u32,
        height: u32,
        category: Category,
        mut src_is_p010: bool,
        defer_p010_alpha: bool,
    ) -> AvifResult<()> {
        if self.width == width && self.height == height {
            return Ok(());
        }
        if width == 0 || height == 0 {
            return AvifError::invalid_argument();
        }
        const LIMIT: u32 = crate::reformat::SCALE_LIMIT;
        if self.width > LIMIT || self.height > LIMIT || width > LIMIT || height > LIMIT {
            return AvifError::not_implemented();
        }
        let rust_scaler = use_rust_scaler(self.width, self.height, width, height);
        if rust_scaler && (width > self.width || height > self.height) {
            return AvifError::not_implemented();
        }
        // The destination planes are only reallocated when the Y plane is present. Reject images
        // that have chroma planes without a Y plane instead of silently dropping the chroma planes.
        if category != Category::Alpha
            && !self.has_plane(Plane::Y)
            && (self.has_plane(Plane::U) || self.has_plane(Plane::V))
        {
            return AvifError::invalid_argument();
        }
        if src_is_p010 {
            if !rust_scaler
                || (category == Category::Alpha
                    && self.has_plane(Plane::Y)
                    && self.yuv_format == PixelFormat::AndroidP010)
            {
                self.convert_p010_to_i010()?;
                src_is_p010 = false;
            } else {
                if self.depth <= 8 || (!self.has_plane(Plane::Y) && !self.has_plane(Plane::A)) {
                    return AvifError::no_content();
                }
                if category != Category::Alpha && self.has_plane(Plane::Y) {
                    let _ = self.validate_scale_plane(Plane::Y)?;
                    let _ = self.validate_scale_plane(Plane::U)?;
                }
                if !defer_p010_alpha && category != Category::Alpha && self.has_plane(Plane::A) {
                    let _ = self.validate_scale_plane(Plane::A)?;
                    self.downshift_p010_alpha()?;
                }
                if category == Category::Alpha && self.has_plane(Plane::A) {
                    let _ = self.validate_scale_plane(Plane::A)?;
                }
            }
        }
        let planes = category.planes();
        // Move the planes for this category into `src`; they will be reallocated in `self` below.
        let mut src = self.shallow_clone();
        for plane in planes {
            let plane_index = plane.as_usize();
            if let Some(self_plane) = self.planes[plane_index].take() {
                src.planes[plane_index] = Some(self_plane);
                src.row_bytes[plane_index] = std::mem::take(&mut self.row_bytes[plane_index]);
            }
        }

        let scale_factor = self.width / width;
        self.width = width;
        self.height = height;
        if src_is_p010 {
            self.depth = 10;
            self.yuv_format = PixelFormat::Yuv420;
        } else {
            self.depth = src.depth;
            self.yuv_format = src.yuv_format;
        }
        if src.has_plane(Plane::Y) || src.has_plane(Plane::A) {
            if src.width > LIMIT || src.height > LIMIT || self.width > LIMIT || self.height > LIMIT
            {
                return AvifError::not_implemented();
            }
            if src.has_plane(Plane::Y) && category != Category::Alpha {
                self.allocate_planes(Category::Color)?;
            }
            if src.has_plane(Plane::A) && category == Category::Alpha {
                self.allocate_planes(Category::Alpha)?;
            }
        }
        if rust_scaler {
            return self.scale_impl(&src, category, src_is_p010);
        }
        if category != Category::Alpha
            && (self.yuv_format == PixelFormat::AndroidNv12
                || self.yuv_format == PixelFormat::AndroidNv21)
        {
            let src_y_pd = src.validate_scale_plane(Plane::Y)?;
            let src_uv_pd = src.validate_scale_plane(Plane::U)?;
            let dst_y_pd = self.validate_scale_plane(Plane::Y)?;
            let dst_uv_pd = self.validate_scale_plane(Plane::U)?;
            let src_y = src.planes[Plane::Y.as_usize()]
                .as_ref()
                .ok_or(AvifError::NoContent)?
                .ptr();
            let src_uv = src.planes[Plane::U.as_usize()]
                .as_ref()
                .ok_or(AvifError::NoContent)?
                .ptr();
            let dst_y = self.planes[Plane::Y.as_usize()]
                .as_mut()
                .ok_or(AvifError::NoContent)?
                .ptr_mut();
            let dst_uv = self.planes[Plane::U.as_usize()]
                .as_mut()
                .ok_or(AvifError::NoContent)?
                .ptr_mut();
            if src_y.is_null() || src_uv.is_null() || dst_y.is_null() || dst_uv.is_null() {
                return AvifError::no_content();
            }
            let src_stride_y = i32_from_u32(src_y_pd.row_bytes)?;
            let src_stride_uv = i32_from_u32(src_uv_pd.row_bytes)?;
            let src_width = i32_from_u32(src_y_pd.width)?;
            let src_height = i32_from_u32(src_y_pd.height)?;
            let dst_stride_y = i32_from_u32(dst_y_pd.row_bytes)?;
            let dst_stride_uv = i32_from_u32(dst_uv_pd.row_bytes)?;
            let dst_width = i32_from_u32(dst_y_pd.width)?;
            let dst_height = i32_from_u32(dst_y_pd.height)?;
            // SAFETY: `validate_plane` and the null checks above verified that `src_y` and
            // `src_uv` are valid 8-bit luma and interleaved UV buffers for `src_width x
            // src_height`, and `self.allocate_planes` allocated fresh, disjoint `Pixels::Buffer`
            // planes `dst_y` and `dst_uv` large enough for `dst_width x dst_height`.
            let ret = unsafe {
                NV12Scale(
                    src_y,
                    src_stride_y,
                    src_uv,
                    src_stride_uv,
                    src_width,
                    src_height,
                    dst_y,
                    dst_stride_y,
                    dst_uv,
                    dst_stride_uv,
                    dst_width,
                    dst_height,
                    FilterMode_kFilterBox,
                )
            };
            if ret != 0 {
                return AvifError::reformat_failed();
            } else {
                return Ok(());
            }
        }

        for plane in planes {
            if !src.has_plane(*plane) || !self.has_plane(*plane) {
                continue;
            }
            let src_pd = src.validate_scale_plane(*plane)?;
            let dst_pd = self.validate_scale_plane(*plane)?;
            let src_width = i32_from_u32(src_pd.width)?;
            let src_height = i32_from_u32(src_pd.height)?;
            let dst_width = i32_from_u32(dst_pd.width)?;
            let dst_height = i32_from_u32(dst_pd.height)?;
            // libyuv versions >= 1880 report a return value here. Older versions do not. Ignore
            // the return value for now.
            if src.depth > 8 {
                let source_ptr = src.planes[plane.as_usize()]
                    .as_ref()
                    .ok_or(AvifError::NoContent)?
                    .ptr16();
                let dst_ptr = self.planes[plane.as_usize()]
                    .as_mut()
                    .ok_or(AvifError::NoContent)?
                    .ptr16_mut();
                if source_ptr.is_null() || dst_ptr.is_null() {
                    return AvifError::no_content();
                }
                let src_stride = i32_from_u32(src_pd.row_bytes / 2)?;
                let dst_stride = i32_from_u32(dst_pd.row_bytes / 2)?;
                // SAFETY: `validate_plane` and the null check above verified that `source_ptr`
                // points to a valid, 2-byte aligned `u16` plane of `src_width x src_height` with
                // `src_stride` `u16` elements per row, and `self.allocate_planes` allocated a
                // fresh, disjoint, 2-byte aligned `Pixels::Buffer16` at `dst_ptr` covering
                // `dst_width x dst_height` with `dst_stride` `u16` elements per row.
                #[allow(clippy::let_unit_value)]
                let _ret = unsafe {
                    ScalePlane_12(
                        source_ptr,
                        src_stride,
                        src_width,
                        src_height,
                        dst_ptr,
                        dst_stride,
                        dst_width,
                        dst_height,
                        FilterMode_kFilterBox,
                    )
                };
            } else {
                let source_ptr = src.planes[plane.as_usize()]
                    .as_ref()
                    .ok_or(AvifError::NoContent)?
                    .ptr();
                let dst_ptr = self.planes[plane.as_usize()]
                    .as_mut()
                    .ok_or(AvifError::NoContent)?
                    .ptr_mut();
                if source_ptr.is_null() || dst_ptr.is_null() {
                    return AvifError::no_content();
                }
                let src_stride = i32_from_u32(src_pd.row_bytes)?;
                let dst_stride = i32_from_u32(dst_pd.row_bytes)?;
                let filter = if cfg!(feature = "android_mediacodec") {
                    // On Android:
                    // * For chroma planes: always use bilinear filter for chroma planes.
                    //   libyuv uses only bilinear filtering for NV12Scale. So in order to
                    //   be consistent between Nv12 and Yuv420, we need to use bilinear
                    //   filter here so that the output looks the same irrespective of the
                    //   decoder's color format.
                    // * For luma planes: use bilinear filter when the scale factor is
                    //   large. This avoids some grid like artifacts when scaling down by a
                    //   large factor ( >= 25 ). See b/447547190.
                    if *plane == Plane::U || *plane == Plane::V || scale_factor >= 25 {
                        FilterMode_kFilterBilinear
                    } else {
                        FilterMode_kFilterBox
                    }
                } else {
                    FilterMode_kFilterBox
                };
                // SAFETY: `validate_plane` and the null check above verified that `source_ptr`
                // points to a valid `u8` plane of `src_width x src_height` with `src_stride` bytes
                // per row, and `self.allocate_planes` allocated a fresh, disjoint `Pixels::Buffer`
                // at `dst_ptr` covering `dst_width x dst_height` with `dst_stride` bytes per row.
                #[allow(clippy::let_unit_value)]
                let _ret = unsafe {
                    ScalePlane(
                        source_ptr, src_stride, src_width, src_height, dst_ptr, dst_stride,
                        dst_width, dst_height, filter,
                    )
                };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::pixels::Pixels;
    use test_case::test_case;
    use test_case::test_matrix;

    #[test_matrix([PixelFormat::Yuv444, PixelFormat::Yuv422, PixelFormat::Yuv420, PixelFormat::Yuv400], [false, true], [false, true])]
    fn scale(yuv_format: PixelFormat, use_alpha: bool, is_pointer_input: bool) {
        let mut yuv = image::Image {
            width: 2,
            height: 2,
            depth: 8,
            yuv_format,
            ..Default::default()
        };

        let planes: &[Plane] = match (yuv_format, use_alpha) {
            (PixelFormat::Yuv400, false) => &[Plane::Y],
            (PixelFormat::Yuv400, true) => &[Plane::Y, Plane::A],
            (_, false) => &YUV_PLANES,
            (_, true) => &ALL_PLANES,
        };
        let mut values = [
            10, 20, //
            30, 40,
        ];
        for plane in planes {
            yuv.planes[plane.as_usize()] = if is_pointer_input {
                Pixels::from_raw_pointer(values.as_mut_ptr(), 8, 2, 2).ok()
            } else {
                Some(Pixels::Buffer(values.to_vec()))
            };
            yuv.row_bytes[plane.as_usize()] = 2;
        }
        assert!(yuv.scale(4, 4).is_ok());
        for plane in planes {
            let expected_samples: &[u8] = match (yuv_format, plane) {
                (PixelFormat::Yuv422, Plane::U | Plane::V) => &[
                    10, 10, //
                    10, 10, //
                    30, 30, //
                    30, 30,
                ],
                (PixelFormat::Yuv420, Plane::U | Plane::V) => &[
                    10, 10, //
                    10, 10,
                ],
                (_, _) => &[
                    10, 13, 18, 20, //
                    15, 18, 23, 25, //
                    25, 28, 33, 35, //
                    30, 33, 38, 40,
                ],
            };
            match &yuv.planes[plane.as_usize()] {
                Some(Pixels::Buffer(samples)) => {
                    assert_eq!(*samples, expected_samples)
                }
                _ => panic!(),
            }
        }
    }

    #[test_case(PixelFormat::AndroidNv12, 8 ; "nv12")]
    #[test_case(PixelFormat::AndroidP010, 16 ; "p010")]
    fn scale_semi_planar_odd_dimension(yuv_format: PixelFormat, depth: u8) -> AvifResult<()> {
        let mut image = image::Image {
            width: 99,
            height: 49,
            depth,
            yuv_format,
            ..Default::default()
        };
        assert_eq!(image.width(Plane::U), 100);
        image.allocate_planes(Category::Color)?;
        assert!(image.scale_category(49, 24, Category::Color).is_ok());
        assert_eq!(image.width, 49);
        assert_eq!(image.height, 24);
        Ok(())
    }

    #[test]
    fn scale_android_p010_alpha_only() -> AvifResult<()> {
        let mut image = image::Image {
            width: 4,
            height: 4,
            depth: 16,
            yuv_format: PixelFormat::AndroidP010,
            ..Default::default()
        };
        image.allocate_planes(Category::Alpha)?;
        for y in 0..image.height {
            for pixel in image.row16_mut(Plane::A, y)? {
                *pixel = 512 << 6;
            }
        }
        image.scale_category(2, 2, Category::Alpha)?;
        assert_eq!(image.width, 2);
        assert_eq!(image.height, 2);
        assert_eq!(image.depth, 10);
        assert_eq!(image.yuv_format, PixelFormat::Yuv420);
        for y in 0..image.height {
            assert!(image.row16(Plane::A, y)?.iter().all(|&pixel| pixel == 512));
        }
        Ok(())
    }

    #[test_case(8 ; "8bit")]
    #[test_case(10 ; "10bit")]
    fn scale_without_y_plane(depth: u8) -> AvifResult<()> {
        let mut image = image::Image {
            width: 4,
            height: 4,
            depth,
            yuv_format: PixelFormat::Yuv444,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        image.planes[Plane::Y.as_usize()] = None;
        image.row_bytes[Plane::Y.as_usize()] = 0;
        assert!(image.scale(2, 2).is_err());
        assert_eq!(image.width, 4);
        assert_eq!(image.height, 4);
        Ok(())
    }
    #[test]
    fn scale_target_dimension_limits() -> AvifResult<()> {
        let mut image = image::Image {
            width: 2,
            height: 2,
            depth: 10,
            yuv_format: PixelFormat::Yuv400,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        for &(bad_w, bad_h) in &[(16385u32, 2u32), (2, 16385), (65537, 2), (0x3fff_ffe1, 3)] {
            assert_eq!(image.scale(bad_w, bad_h), Err(AvifError::NotImplemented));
            assert_eq!(image.width, 2);
            assert_eq!(image.height, 2);
            assert!(image.has_plane(Plane::Y));
        }
        Ok(())
    }

    #[test]
    fn scale_android_p010_alpha_then_color() -> AvifResult<()> {
        let mut image = image::Image {
            width: 4,
            height: 4,
            depth: 16,
            yuv_format: PixelFormat::AndroidP010,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        image.allocate_planes(Category::Alpha)?;
        for y in 0..4 {
            image.row16_mut(Plane::Y, y)?.fill(600u16 << 6);
            image.row16_mut(Plane::A, y)?.fill(800u16 << 6);
        }
        for y in 0..2 {
            image.row16_mut(Plane::U, y)?.fill(512u16 << 6);
        }
        image.scale_category(2, 2, Category::Alpha)?;
        image.width = 4;
        image.height = 4;
        image.scale_category(2, 2, Category::Color)?;
        assert_eq!(image.depth, 10);
        assert_eq!(image.yuv_format, PixelFormat::Yuv420);
        for y in 0..2 {
            assert!(image.row16(Plane::Y, y)?.iter().all(|&v| v == 600));
            assert!(image.row16(Plane::A, y)?.iter().all(|&v| v == 800));
        }
        assert!(image.row16(Plane::U, 0)?.iter().all(|&v| v == 512));
        assert!(image.row16(Plane::V, 0)?.iter().all(|&v| v == 512));
        Ok(())
    }

    #[test]
    fn scale_android_p010_pointer_alpha_not_mutated() -> AvifResult<()> {
        let mut backing_y = [700u16 << 6; 16];
        let mut backing_uv = [512u16 << 6; 8];
        let mut backing_a = [900u16 << 6; 16];
        let mut image = image::Image {
            width: 4,
            height: 4,
            depth: 16,
            yuv_format: PixelFormat::AndroidP010,
            ..Default::default()
        };
        image.planes[Plane::Y.as_usize()] = Some(Pixels::from_raw_pointer(
            backing_y.as_mut_ptr() as *mut u8,
            16,
            4,
            8,
        )?);
        image.row_bytes[Plane::Y.as_usize()] = 8;
        image.planes[Plane::U.as_usize()] = Some(Pixels::from_raw_pointer(
            backing_uv.as_mut_ptr() as *mut u8,
            16,
            2,
            8,
        )?);
        image.row_bytes[Plane::U.as_usize()] = 8;
        image.planes[Plane::A.as_usize()] = Some(Pixels::from_raw_pointer(
            backing_a.as_mut_ptr() as *mut u8,
            16,
            4,
            8,
        )?);
        image.row_bytes[Plane::A.as_usize()] = 8;

        image.scale(2, 2)?;
        // Borrowed external buffers must remain completely untouched.
        assert!(backing_y.iter().all(|&v| v == 700u16 << 6));
        assert!(backing_uv.iter().all(|&v| v == 512u16 << 6));
        assert!(backing_a.iter().all(|&v| v == 900u16 << 6));
        assert_eq!(image.width, 2);
        assert_eq!(image.height, 2);
        assert_eq!(image.depth, 10);
        assert_eq!(image.yuv_format, PixelFormat::Yuv420);
        for y in 0..2 {
            assert!(image.row16(Plane::Y, y)?.iter().all(|&v| v == 700));
            assert!(image.row16(Plane::A, y)?.iter().all(|&v| v == 900));
        }
        assert!(image.row16(Plane::U, 0)?.iter().all(|&v| v == 512));
        assert!(image.row16(Plane::V, 0)?.iter().all(|&v| v == 512));
        Ok(())
    }

    #[test]
    fn scale_limit_u64_slope_no_overflow() -> AvifResult<()> {
        let mut image = image::Image {
            width: 65536,
            height: 4,
            depth: 8,
            yuv_format: PixelFormat::Yuv400,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        for y in 0..4 {
            let row = image.row_mut(Plane::Y, y)?;
            row.fill(123);
            row[32768] = 222;
        }
        image.scale(1, 2)?;
        assert_eq!(image.width, 1);
        assert_eq!(image.height, 2);
        for y in 0..2 {
            assert_eq!(image.row(Plane::Y, y)?[0], 222);
        }

        let mut image2 = image::Image {
            width: 65536,
            height: 4,
            depth: 8,
            yuv_format: PixelFormat::Yuv400,
            ..Default::default()
        };
        image2.allocate_planes(Category::Color)?;
        for y in 0..4 {
            let row = image2.row_mut(Plane::Y, y)?;
            row.fill(123);
            row[16384] = 111;
            row[49152] = 233;
        }
        image2.scale(2, 2)?;
        assert_eq!(image2.width, 2);
        assert_eq!(image2.height, 2);
        for y in 0..2 {
            assert_eq!(image2.row(Plane::Y, y)?[0], 111);
            assert_eq!(image2.row(Plane::Y, y)?[1], 233);
        }
        Ok(())
    }

    #[test]
    fn scale_large_android_p010_alpha_then_color() -> AvifResult<()> {
        let mut image = image::Image {
            width: 32768,
            height: 4,
            depth: 16,
            yuv_format: PixelFormat::AndroidP010,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        image.allocate_planes(Category::Alpha)?;
        for y in 0..4 {
            image.row16_mut(Plane::Y, y)?.fill(600u16 << 6);
            image.row16_mut(Plane::A, y)?.fill(800u16 << 6);
        }
        for y in 0..2 {
            image.row16_mut(Plane::U, y)?.fill(512u16 << 6);
        }
        image.scale_category(6, 2, Category::Alpha)?;
        image.width = 32768;
        image.height = 4;
        image.scale_category(6, 2, Category::Color)?;
        assert_eq!(image.depth, 10);
        assert_eq!(image.yuv_format, PixelFormat::Yuv420);
        for y in 0..2 {
            assert!(image.row16(Plane::Y, y)?.iter().all(|&v| v == 600));
            assert!(image.row16(Plane::A, y)?.iter().all(|&v| v == 800));
        }
        assert!(image.row16(Plane::U, 0)?.iter().all(|&v| v == 512));
        assert!(image.row16(Plane::V, 0)?.iter().all(|&v| v == 512));
        Ok(())
    }

    #[test]
    fn scale_large_android_p010_color_and_alpha() -> AvifResult<()> {
        let mut image = image::Image {
            width: 32768,
            height: 4,
            depth: 16,
            yuv_format: PixelFormat::AndroidP010,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        image.allocate_planes(Category::Alpha)?;
        for y in 0..4 {
            image.row16_mut(Plane::Y, y)?.fill(600u16 << 6);
            image.row16_mut(Plane::A, y)?.fill(800u16 << 6);
        }
        for y in 0..2 {
            image.row16_mut(Plane::U, y)?.fill(512u16 << 6);
        }
        image.scale_category(6, 2, Category::Color)?;
        image.width = 32768;
        image.height = 4;
        image.scale_category(6, 2, Category::Alpha)?;
        assert_eq!(image.depth, 10);
        assert_eq!(image.yuv_format, PixelFormat::Yuv420);
        for y in 0..2 {
            assert!(image.row16(Plane::Y, y)?.iter().all(|&v| v == 600));
            assert!(image.row16(Plane::A, y)?.iter().all(|&v| v == 800));
        }
        assert!(image.row16(Plane::U, 0)?.iter().all(|&v| v == 512));
        assert!(image.row16(Plane::V, 0)?.iter().all(|&v| v == 512));
        Ok(())
    }

    #[test]
    fn scale_large_android_p010_owned_scale() -> AvifResult<()> {
        let mut image = image::Image {
            width: 32768,
            height: 4,
            depth: 16,
            yuv_format: PixelFormat::AndroidP010,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        image.allocate_planes(Category::Alpha)?;
        for y in 0..4 {
            image.row16_mut(Plane::Y, y)?.fill(600u16 << 6);
            image.row16_mut(Plane::A, y)?.fill(800u16 << 6);
        }
        for y in 0..2 {
            image.row16_mut(Plane::U, y)?.fill(512u16 << 6);
        }
        image.scale(6, 2)?;
        assert_eq!(image.width, 6);
        assert_eq!(image.height, 2);
        assert_eq!(image.depth, 10);
        assert_eq!(image.yuv_format, PixelFormat::Yuv420);
        for y in 0..2 {
            assert!(image.row16(Plane::Y, y)?.iter().all(|&v| v == 600));
            assert!(image.row16(Plane::A, y)?.iter().all(|&v| v == 800));
        }
        assert!(image.row16(Plane::U, 0)?.iter().all(|&v| v == 512));
        assert!(image.row16(Plane::V, 0)?.iter().all(|&v| v == 512));
        Ok(())
    }
}
