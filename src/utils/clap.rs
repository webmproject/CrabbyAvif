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

use crate::utils::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CleanAperture {
    pub width: UFraction,
    pub height: UFraction,
    pub horiz_off: UFraction,
    pub vert_off: UFraction,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl CleanAperture {
    pub fn create_from(
        rect: &CropRect,
        image_width: u32,
        image_height: u32,
        pixel_format: PixelFormat,
    ) -> AvifResult<Self> {
        if !rect.is_valid(image_width, image_height, pixel_format) {
            return AvifError::invalid_argument();
        }
        let mut cropped_center_x = IFraction::simplified(i32_from_u32(rect.width)?, 2);
        let mut cropped_center_y = IFraction::simplified(i32_from_u32(rect.height)?, 2);
        cropped_center_x.0 = i32_from_i64(checked_add!(
            cropped_center_x.0 as i64,
            checked_mul!(rect.x as i64, cropped_center_x.1 as i64)?
        )?)?;
        cropped_center_y.0 = i32_from_i64(checked_add!(
            cropped_center_y.0 as i64,
            checked_mul!(rect.y as i64, cropped_center_y.1 as i64)?
        )?)?;
        let uncropped_center_x = IFraction::simplified(i32_from_u32(image_width)?, 2);
        let mut horiz_off = cropped_center_x;
        horiz_off.sub(&uncropped_center_x)?;
        let uncropped_center_y = IFraction::simplified(i32_from_u32(image_height)?, 2);
        let mut vert_off = cropped_center_y;
        vert_off.sub(&uncropped_center_y)?;
        Ok(Self {
            width: UFraction(rect.width, 1),
            height: UFraction(rect.height, 1),
            horiz_off: UFraction(horiz_off.0 as u32, horiz_off.1 as u32),
            vert_off: UFraction(vert_off.0 as u32, vert_off.1 as u32),
        })
    }
}

impl CropRect {
    pub(crate) fn is_valid(
        &self,
        image_width: u32,
        image_height: u32,
        pixel_format: PixelFormat,
    ) -> bool {
        self.is_within(image_width, image_height)
            && self.align_to_pixel_format(pixel_format) == *self
    }

    // Returns true if self is not empty and fits within an image of the given dimensions.
    pub(crate) fn is_within(&self, image_width: u32, image_height: u32) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        let Some(right) = self.x.checked_add(self.width) else {
            return false;
        };
        let Some(bottom) = self.y.checked_add(self.height) else {
            return false;
        };
        right <= image_width && bottom <= image_height
    }

    // Returns true if self is not empty and covers the whole image_width x image_height image.
    pub(crate) fn covers(&self, image_width: u32, image_height: u32) -> bool {
        self.x == 0
            && self.y == 0
            && self.width > 0
            && self.height > 0
            && self.width == image_width
            && self.height == image_height
    }

    pub(crate) fn align_to_pixel_format(&self, pixel_format: PixelFormat) -> Self {
        let x = if pixel_format.chroma_shift_x().0 == 1 { self.x & !1 } else { self.x };
        let y = if pixel_format.chroma_shift_y() == 1 { self.y & !1 } else { self.y };
        Self { x, y, ..*self }
    }

    pub fn create_from(
        clap: &CleanAperture,
        image_width: u32,
        image_height: u32,
        pixel_format: PixelFormat,
    ) -> AvifResult<Self> {
        let width: IFraction = clap.width.try_into()?;
        let height: IFraction = clap.height.try_into()?;
        let horiz_off: IFraction = clap.horiz_off.try_into()?;
        let vert_off: IFraction = clap.vert_off.try_into()?;
        if width.1 <= 0
            || height.1 <= 0
            || horiz_off.1 <= 0
            || vert_off.1 <= 0
            || width.0 < 0
            || height.0 < 0
            || !width.is_integer()
            || !height.is_integer()
        {
            return AvifError::unknown_error("invalid clap");
        }
        let clap_width = width.get_i32();
        let clap_height = height.get_i32();
        let mut crop_x = IFraction::simplified(i32_from_u32(image_width)?, 2);
        crop_x.add(&horiz_off)?;
        crop_x.sub(&IFraction::simplified(clap_width, 2))?;
        let mut crop_y = IFraction::simplified(i32_from_u32(image_height)?, 2);
        crop_y.add(&vert_off)?;
        crop_y.sub(&IFraction::simplified(clap_height, 2))?;
        if !crop_x.is_integer() || !crop_y.is_integer() || crop_x.0 < 0 || crop_y.0 < 0 {
            return AvifError::unknown_error("");
        }
        let rect = CropRect {
            x: crop_x.get_u32()?,
            y: crop_y.get_u32()?,
            width: u32_from_i32(clap_width)?,
            height: u32_from_i32(clap_height)?,
        };
        if rect.is_valid(image_width, image_height, pixel_format) {
            Ok(rect)
        } else {
            AvifError::unknown_error("")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestParam {
        image_width: u32,
        image_height: u32,
        pixel_format: PixelFormat,
        clap: CleanAperture,
        rect: Option<CropRect>,
    }

    macro_rules! valid {
        ($a: expr, $b: expr, $c: ident, $d: expr, $e: expr, $f: expr, $g: expr, $h: expr, $i: expr,
         $j: expr, $k: expr, $l: expr, $m: expr, $n: expr, $o: expr) => {
            TestParam {
                image_width: $a,
                image_height: $b,
                pixel_format: PixelFormat::$c,
                clap: CleanAperture {
                    width: UFraction($d, $e),
                    height: UFraction($f, $g),
                    horiz_off: UFraction($h, $i),
                    vert_off: UFraction($j, $k),
                },
                rect: Some(CropRect {
                    x: $l,
                    y: $m,
                    width: $n,
                    height: $o,
                }),
            }
        };
    }

    macro_rules! invalid {
        ($a: expr, $b: expr, $c: ident, $d: expr, $e: expr, $f: expr, $g: expr, $h: expr, $i: expr,
         $j: expr, $k: expr) => {
            TestParam {
                image_width: $a,
                image_height: $b,
                pixel_format: PixelFormat::$c,
                clap: CleanAperture {
                    width: UFraction($d, $e),
                    height: UFraction($f, $g),
                    horiz_off: UFraction($h, $i),
                    vert_off: UFraction($j, $k),
                },
                rect: None,
            }
        };
    }

    #[rustfmt::skip]
    const TEST_PARAMS: [TestParam; 20] = [
        valid!(120, 160, Yuv420, 96, 1, 132, 1, 0, 1, 0, 1, 12, 14, 96, 132),
        valid!(120, 160, Yuv420, 60, 1, 80, 1, -30i32 as u32, 1, -40i32 as u32, 1, 0, 0, 60, 80),
        valid!(100, 100, Yuv420, 99, 1, 99, 1, -1i32 as u32, 2, -1i32 as u32, 2, 0, 0, 99, 99),
        invalid!(120, 160, Yuv420, 96, 0, 132, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, -1i32 as u32, 132, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 132, 0, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 132, -1i32 as u32, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 132, 1, 0, 0, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 132, 1, 0, -1i32 as u32, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 132, 1, 0, 1, 0, 0),
        invalid!(120, 160, Yuv420, 96, 1, 132, 1, 0, 1, 0, -1i32 as u32),
        invalid!(120, 160, Yuv420, -96i32 as u32, 1, 132, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 0, 1, 132, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, -132i32 as u32, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 0, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 5, 132, 1, 0, 1, 0, 1),
        invalid!(120, 160, Yuv420, 96, 1, 132, 5, 0, 1, 0, 1),
        invalid!(722, 1024, Yuv420, 385, 1, 330, 1, 103, 1, -308i32 as u32, 1),
        invalid!(1024, 722, Yuv420, 330, 1, 385, 1, -308i32 as u32, 1, 103, 1),
        invalid!(99, 99, Yuv420, 99, 1, 99, 1, -1i32 as u32, 2, -1i32 as u32, 2),
    ];

    #[allow(clippy::zero_prefixed_literal)]
    #[test_case::test_matrix(0usize..20)]
    fn clap_to_rect(index: usize) {
        let param = &TEST_PARAMS[index];
        let rect = CropRect::create_from(
            &param.clap,
            param.image_width,
            param.image_height,
            param.pixel_format,
        );
        if let Some(expected_rect) = param.rect {
            assert!(rect.is_ok());
            assert_eq!(rect.unwrap(), expected_rect);
        } else {
            assert!(rect.is_err());
        }
    }

    #[allow(clippy::zero_prefixed_literal)]
    #[test_case::test_matrix(0usize..20)]
    fn rect_to_clap(index: usize) {
        let param = &TEST_PARAMS[index];
        if param.rect.is_none() {
            return;
        }
        let clap = CleanAperture::create_from(
            param.rect.unwrap_ref(),
            param.image_width,
            param.image_height,
            param.pixel_format,
        );
        assert!(clap.is_ok());
        assert_eq!(clap.unwrap(), param.clap);
    }

    #[test]
    fn crop_rect_is_within() {
        let r = CropRect {
            x: 3,
            y: 5,
            width: 7,
            height: 9,
        };
        assert!(r.is_within(10, 14));
        assert!(!r.is_within(9, 14));
        assert!(!r.is_within(10, 13));
        assert!(!(CropRect {
            x: 0,
            y: 0,
            width: 0,
            height: 5
        })
        .is_within(10, 10));
        assert!(!(CropRect {
            x: u32::MAX,
            y: 0,
            width: 2,
            height: 2
        })
        .is_within(u32::MAX, 10));
    }

    #[test]
    fn crop_rect_is_valid() {
        let even = CropRect {
            x: 2,
            y: 4,
            width: 4,
            height: 4,
        };
        let odd_x = CropRect { x: 1, ..even };
        let odd_y = CropRect { y: 1, ..even };
        for format in [
            PixelFormat::Yuv420,
            PixelFormat::AndroidNv12,
            PixelFormat::AndroidNv21,
            PixelFormat::AndroidP010,
        ] {
            assert!(even.is_valid(10, 10, format));
            assert!(!odd_x.is_valid(10, 10, format));
            assert!(!odd_y.is_valid(10, 10, format));
        }
        assert!(even.is_valid(10, 10, PixelFormat::Yuv422));
        assert!(!odd_x.is_valid(10, 10, PixelFormat::Yuv422));
        assert!(odd_y.is_valid(10, 10, PixelFormat::Yuv422));
        for format in [PixelFormat::Yuv444, PixelFormat::Yuv400] {
            assert!(even.is_valid(10, 10, format));
            assert!(odd_x.is_valid(10, 10, format));
            assert!(odd_y.is_valid(10, 10, format));
        }
        assert!(!even.is_valid(5, 8, PixelFormat::Yuv444));
        assert!(!even.is_valid(6, 7, PixelFormat::Yuv444));

        // Chimera_8bit_cropped_480x256.avif clap box yields odd y = 7.
        let clap = CleanAperture {
            width: UFraction(480, 1),
            height: UFraction(256, 1),
            horiz_off: UFraction(0, 1),
            vert_off: UFraction(0, 1),
        };
        for format in [
            PixelFormat::Yuv420,
            PixelFormat::AndroidNv12,
            PixelFormat::AndroidNv21,
            PixelFormat::AndroidP010,
        ] {
            assert!(CropRect::create_from(&clap, 480, 270, format).is_err());
        }
    }

    #[test]
    fn crop_rect_align_to_pixel_format() {
        let r = CropRect {
            x: 3,
            y: 5,
            width: 7,
            height: 9,
        };
        assert_eq!(
            r.align_to_pixel_format(PixelFormat::Yuv420),
            CropRect {
                x: 2,
                y: 4,
                width: 7,
                height: 9
            }
        );
        assert_eq!(
            r.align_to_pixel_format(PixelFormat::Yuv422),
            CropRect {
                x: 2,
                y: 5,
                width: 7,
                height: 9
            }
        );
        assert_eq!(r.align_to_pixel_format(PixelFormat::Yuv444), r);
        assert_eq!(r.align_to_pixel_format(PixelFormat::Yuv400), r);
        assert_eq!(
            r.align_to_pixel_format(PixelFormat::AndroidNv12),
            CropRect {
                x: 2,
                y: 4,
                width: 7,
                height: 9
            }
        );
        assert_eq!(
            r.align_to_pixel_format(PixelFormat::AndroidNv21),
            CropRect {
                x: 2,
                y: 4,
                width: 7,
                height: 9
            }
        );
        assert_eq!(
            r.align_to_pixel_format(PixelFormat::AndroidP010),
            CropRect {
                x: 2,
                y: 4,
                width: 7,
                height: 9
            }
        );
    }

    #[test]
    fn clap_i32_min_offset() {
        let clap = CleanAperture {
            width: UFraction(2, 1),
            height: UFraction(2, 1),
            horiz_off: UFraction(i32::MIN as u32, 1),
            vert_off: UFraction(0, 1),
        };
        assert!(CropRect::create_from(&clap, 2, 2, PixelFormat::Yuv444).is_err());

        let clap_sub = CleanAperture {
            width: UFraction((i32::MAX - 1) as u32, 1),
            height: UFraction(2, 1),
            horiz_off: UFraction((-1_073_741_826_i32) as u32, 1),
            vert_off: UFraction(0, 1),
        };
        assert!(CropRect::create_from(&clap_sub, 2, 2, PixelFormat::Yuv444).is_err());
    }
}
