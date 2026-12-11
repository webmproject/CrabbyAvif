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

fn scale_cols<T: Copy>(dst: &mut [T], src: &[T], mut x: u64, dx: u64) -> AvifResult<()> {
    for dst_pixel in dst {
        *dst_pixel = *src
            .get(usize_from_u64(x >> 16)?)
            .ok_or(AvifError::NoContent)?;
        x = x.checked_add(dx).ok_or(AvifError::NoContent)?;
    }
    Ok(())
}

fn scale_uv_cols(dst: &mut [u8], src: &[u8], mut x: u64, dx: u64) -> AvifResult<()> {
    let (dst_chunks, remainder) = dst.as_chunks_mut::<2>();
    if !remainder.is_empty() {
        return AvifError::no_content();
    }
    for [d0, d1] in dst_chunks {
        let src_idx = usize_from_u64(x >> 16)?
            .checked_mul(2)
            .ok_or(AvifError::NoContent)?;
        let Some([s0, s1]) = src_idx.checked_add(2).and_then(|end| src.get(src_idx..end)) else {
            return AvifError::no_content();
        };
        *d0 = *s0;
        *d1 = *s1;
        x = x.checked_add(dx).ok_or(AvifError::NoContent)?;
    }
    Ok(())
}

impl Image {
    fn scale_plane_impl(&mut self, src: &Image, plane: Plane) -> AvifResult<()> {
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
                let src_row = src.row16(plane, u32_from_u64(y >> 16)?)?;
                let dst_row = self.row16_mut(plane, i)?;
                scale_cols(dst_row, src_row, x, dx)?;
                y = y.checked_add(dy).ok_or(AvifError::NoContent)?;
            }
        } else {
            for i in 0..dst_height as u32 {
                let src_row = src.row(plane, u32_from_u64(y >> 16)?)?;
                let dst_row = self.row_mut(plane, i)?;
                scale_cols(dst_row, src_row, x, dx)?;
                y = y.checked_add(dy).ok_or(AvifError::NoContent)?;
            }
        }
        Ok(())
    }

    fn scale_impl(&mut self, src: &Image, category: Category) -> AvifResult<()> {
        if src.width < self.width || src.height < self.height {
            // This function only supports scaling down.
            return Err(AvifError::NotImplemented);
        }
        if category != Category::Alpha
            && (self.yuv_format == PixelFormat::AndroidNv12
                || self.yuv_format == PixelFormat::AndroidNv21)
        {
            if self.width < 2 || self.height < 2 {
                return Err(AvifError::NotImplemented);
            }
            self.scale_plane_impl(src, Plane::Y)?;
            let plane = Plane::U;
            // scale_slope expects the width of one chroma plane whereas self.width(plane)
            // returns the width of the interleaved chroma planes in case of Nv12/Nv21. So divide
            // width by 2 when calling it.
            let dst_width = self.width(plane) / 2;
            let dst_height = self.height(plane);
            let (x, mut y, dx, dy) = scale_slope(
                src.width(plane) as u32 / 2,
                src.height(plane) as u32,
                dst_width as u32,
                dst_height as u32,
            );
            for i in 0..dst_height as u32 {
                let src_row = src.row(plane, u32_from_u64(y >> 16)?)?;
                let dst_row = self.row_mut(plane, i)?;
                scale_uv_cols(dst_row, src_row, x, dx)?;
                y = y.checked_add(dy).ok_or(AvifError::NoContent)?;
            }
            return Ok(());
        }
        for plane in category.planes() {
            if !src.has_plane(*plane) || !self.has_plane(*plane) {
                continue;
            }
            self.scale_plane_impl(src, *plane)?;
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
        let has_color =
            self.has_plane(Plane::Y) || self.has_plane(Plane::U) || self.has_plane(Plane::V);
        if has_color {
            self.scale_category(width, height, Category::Color)?;
        }
        if self.has_plane(Plane::A) {
            self.width = orig_width;
            self.height = orig_height;
            if let Err(err) = self.scale_category(width, height, Category::Alpha) {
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
        if self.width == width && self.height == height {
            return Ok(());
        }
        if width == 0 || height == 0 {
            return AvifError::invalid_argument();
        }
        const LIBYUV_LIMIT: u32 = 16384;
        const LIMIT: u32 = crate::reformat::SCALE_LIMIT;
        if self.width > LIMIT || self.height > LIMIT || width > LIMIT || height > LIMIT {
            return AvifError::not_implemented();
        }
        if (self.width > LIBYUV_LIMIT
            || self.height > LIBYUV_LIMIT
            || width > LIBYUV_LIMIT
            || height > LIBYUV_LIMIT)
            && (width > self.width || height > self.height)
        {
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
        if self.yuv_format == PixelFormat::AndroidP010 {
            self.convert_p010_to_i010()?;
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
        self.depth = src.depth;
        self.yuv_format = src.yuv_format;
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
        if src.width > LIBYUV_LIMIT
            || src.height > LIBYUV_LIMIT
            || self.width > LIBYUV_LIMIT
            || self.height > LIBYUV_LIMIT
        {
            return self.scale_impl(&src, category);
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

    #[test_case(false ; "owned")]
    #[test_case(true ; "pointer")]
    fn scale_opaque_nv12(is_pointer_input: bool) -> AvifResult<()> {
        let mut backing_y = Vec::new();
        let mut backing_uv = Vec::new();
        let mut image = image::Image {
            width: 99,
            height: 49,
            depth: 8,
            yuv_format: PixelFormat::AndroidNv12,
            ..Default::default()
        };
        if is_pointer_input {
            backing_y.resize(99 * 49, 0u8);
            for y in 0..49 {
                let val = if y < 24 { 100 } else { 200 };
                backing_y[y * 99..(y + 1) * 99].fill(val);
            }
            backing_uv.resize(100 * 25, 0u8);
            for y in 0..25 {
                let (u, v) = if y < 12 { (120, 140) } else { (160, 180) };
                for pair in backing_uv[y * 100..(y + 1) * 100].as_chunks_mut::<2>().0 {
                    pair[0] = u;
                    pair[1] = v;
                }
            }
            image.planes[Plane::Y.as_usize()] =
                Some(Pixels::from_raw_pointer(backing_y.as_mut_ptr(), 8, 49, 99)?);
            image.row_bytes[Plane::Y.as_usize()] = 99;
            image.planes[Plane::U.as_usize()] = Some(Pixels::from_raw_pointer(
                backing_uv.as_mut_ptr(),
                8,
                25,
                100,
            )?);
            image.row_bytes[Plane::U.as_usize()] = 100;
        } else {
            image.allocate_planes(Category::Color)?;
            for y in 0..49 {
                let val = if y < 24 { 100 } else { 200 };
                image.row_mut(Plane::Y, y)?.fill(val);
            }
            for y in 0..25 {
                let (u, v) = if y < 12 { (120, 140) } else { (160, 180) };
                for pair in image.row_mut(Plane::U, y)?.as_chunks_mut::<2>().0 {
                    pair[0] = u;
                    pair[1] = v;
                }
            }
        }
        assert!(!image.has_alpha());

        image.scale(49, 24)?;

        assert_eq!(image.width, 49);
        assert_eq!(image.height, 24);
        assert_eq!(image.depth, 8);
        assert_eq!(image.yuv_format, PixelFormat::AndroidNv12);
        assert!(image.has_plane(Plane::Y));
        assert!(image.has_plane(Plane::U));
        assert!(!image.has_plane(Plane::V));
        assert!(!image.has_alpha());
        assert!(image.planes[Plane::A.as_usize()].is_none());
        assert_eq!(image.row_bytes[Plane::A.as_usize()], 0);
        for y in 0..24 {
            let row = image.row(Plane::Y, y)?;
            if y < 10 {
                assert!(row.iter().all(|&v| v == 100));
            } else if y >= 14 {
                assert!(row.iter().all(|&v| v == 200));
            } else {
                assert!(row.iter().all(|&v| (100..=200).contains(&v)));
            }
        }
        for y in 0..12 {
            let row = image.row(Plane::U, y)?;
            for pair in row.as_chunks::<2>().0 {
                if y < 5 {
                    assert_eq!(*pair, [120, 140]);
                } else if y >= 7 {
                    assert_eq!(*pair, [160, 180]);
                } else {
                    assert!((120..=160).contains(&pair[0]));
                    assert!((140..=180).contains(&pair[1]));
                }
            }
        }
        if is_pointer_input {
            for y in 0..49 {
                let expected = if y < 24 { 100 } else { 200 };
                assert!(backing_y[y * 99..(y + 1) * 99]
                    .iter()
                    .all(|&v| v == expected));
            }
            for y in 0..25 {
                let expected = if y < 12 { [120, 140] } else { [160, 180] };
                assert!(backing_uv[y * 100..(y + 1) * 100]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|&p| p == expected));
            }
        }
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

        let mut image3 = image::Image {
            width: 4,
            height: 65535,
            depth: 8,
            yuv_format: PixelFormat::Yuv400,
            ..Default::default()
        };
        image3.allocate_planes(Category::Color)?;
        for y in 0..65535 {
            image3.row_mut(Plane::Y, y)?.fill(100);
        }
        image3.row_mut(Plane::Y, 32767)?.fill(211);
        image3.scale(2, 1)?;
        assert_eq!(image3.width, 2);
        assert_eq!(image3.height, 1);
        assert_eq!(image3.row(Plane::Y, 0)?, &[211, 211]);
        Ok(())
    }

    #[test]
    fn scale_cols_bounds_checked() {
        let mut dst8 = [0u8; 2];
        assert_eq!(
            scale_cols(&mut dst8, &[10u8], 0, 1 << 16),
            Err(AvifError::NoContent)
        );
        let mut dst16 = [0u16; 2];
        assert_eq!(
            scale_cols(&mut dst16, &[10u16], 0, 1 << 16),
            Err(AvifError::NoContent)
        );
        let mut dst_uv = [0u8; 4];
        assert_eq!(
            scale_uv_cols(&mut dst_uv, &[10u8, 20u8], 0, 1 << 16),
            Err(AvifError::NoContent)
        );
        let mut odd_dst_uv = [0u8; 3];
        assert_eq!(
            scale_uv_cols(&mut odd_dst_uv, &[10u8, 20u8, 30u8, 40u8], 0, 0),
            Err(AvifError::NoContent)
        );
    }

    #[test]
    fn scale_large_android_nv12() -> AvifResult<()> {
        let mut image = image::Image {
            width: 16386,
            height: 4,
            depth: 8,
            yuv_format: PixelFormat::AndroidNv12,
            ..Default::default()
        };
        image.allocate_planes(Category::Color)?;
        for y in 0..4 {
            let row = image.row_mut(Plane::Y, y)?;
            row.fill(10);
            row[2731] = 11;
            row[8193] = 22;
            row[13655] = 33;
        }
        for y in 0..2 {
            let row = image.row_mut(Plane::U, y)?;
            row.fill(50);
            row[4096] = 61;
            row[4097] = 62;
            row[12288] = 71;
            row[12289] = 72;
        }
        image.scale(3, 2)?;
        assert_eq!(image.width, 3);
        assert_eq!(image.height, 2);
        for y in 0..2 {
            assert_eq!(image.row(Plane::Y, y)?, &[11, 22, 33]);
        }
        assert_eq!(image.row(Plane::U, 0)?, &[61, 62, 71, 72]);
        Ok(())
    }
}
