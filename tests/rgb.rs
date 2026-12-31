// Copyright 2025 Google LLC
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

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

use crabby_avif::image::*;
use crabby_avif::reformat::rgb;
use crabby_avif::reformat::rgb::ChromaDownsampling;
use crabby_avif::utils::pixels::Pixels;
use crabby_avif::*;

#[cfg(feature = "sharpyuv")]
use test_case::test_case;
use test_case::test_matrix;

mod utils;
use utils::*;

#[derive(Default)]
struct RgbToYuvParam {
    rgb_depth: u8,
    yuv_depth: u8,
    rgb_format: rgb::Format,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    matrix_coefficients: MatrixCoefficients,
    chroma_downsampling: ChromaDownsampling,
    add_noise: bool,
    rgb_step: u32,
    max_average_abs_diff: f64,
    min_psnr: f64,
}

fn fill_rgb_image_channel(
    rgb: &mut rgb::Image,
    channel_offset: usize,
    value: u16,
) -> AvifResult<()> {
    let channel_count = rgb.channel_count() as usize;
    let pixel_width = channel_count * rgb.width as usize;
    assert!(channel_offset < channel_count);
    for y in 0..rgb.height {
        if rgb.depth == 8 {
            let row = &mut rgb.row_mut(y)?[..pixel_width];
            for pixels in row.chunks_exact_mut(channel_count) {
                pixels[channel_offset] = value as u8;
            }
        } else {
            let row = &mut rgb.row16_mut(y)?[..pixel_width];
            for pixels in row.chunks_exact_mut(channel_count) {
                pixels[channel_offset] = value;
            }
        }
    }
    Ok(())
}

fn add_noise(rgb: &mut rgb::Image, channel_offset: usize, noise: &[u16]) -> AvifResult<()> {
    let channel_count = rgb.channel_count() as usize;
    let pixel_width = channel_count * rgb.width as usize;
    assert!(channel_offset < channel_count);
    let mut noise_values = std::iter::repeat(noise).flat_map(|x| x.iter());
    for y in 0..rgb.height {
        if rgb.depth == 8 {
            let row = &mut rgb.row_mut(y)?[..pixel_width];
            for pixels in row.chunks_exact_mut(channel_count) {
                pixels[channel_offset] += *noise_values.next().unwrap() as u8;
            }
        } else {
            let row = &mut rgb.row16_mut(y)?[..pixel_width];
            for pixels in row.chunks_exact_mut(channel_count) {
                pixels[channel_offset] += noise_values.next().unwrap();
            }
        }
    }
    Ok(())
}

fn compute_diff_sum(
    rgb1: &rgb::Image,
    rgb2: &rgb::Image,
    abs_diff_sum: &mut i64,
    sq_diff_sum: &mut i64,
    max_abs_diff: &mut i64,
) -> AvifResult<()> {
    assert_eq!(rgb1.depth, rgb2.depth);
    assert!(rgb1.format == rgb2.format);
    let pixel_width = (rgb1.width * rgb1.channel_count()) as usize;
    for y in 0..rgb1.height {
        if rgb1.depth == 8 {
            let row1 = &rgb1.row(y)?[..pixel_width];
            let row2 = &rgb2.row(y)?[..pixel_width];
            for x in 0..pixel_width {
                let diff = row2[x] as i64 - row1[x] as i64;
                *abs_diff_sum += diff.abs();
                *sq_diff_sum += diff * diff;
                *max_abs_diff = std::cmp::max(*max_abs_diff, diff.abs());
            }
        } else {
            let row1 = &rgb1.row16(y)?[..pixel_width];
            let row2 = &rgb2.row16(y)?[..pixel_width];
            for x in 0..pixel_width {
                let diff = row2[x] as i64 - row1[x] as i64;
                *abs_diff_sum += diff.abs();
                *sq_diff_sum += diff * diff;
                *max_abs_diff = std::cmp::max(*max_abs_diff, diff.abs());
            }
        }
    }
    Ok(())
}

fn psnr(sq_diff_sum: f64, num_diffs: f64, max_abs_diff: f64) -> f64 {
    if sq_diff_sum == 0.0 {
        return 99.0;
    }
    let distortion = sq_diff_sum / (num_diffs * max_abs_diff * max_abs_diff);
    if distortion > 0.0 {
        (-10.0 * distortion.log10()).min(98.9)
    } else {
        98.9
    }
}

// Random permutation of 16 values.
const RED_NOISE: [u16; 16] = [7, 14, 11, 5, 4, 6, 8, 15, 2, 9, 13, 3, 12, 1, 10, 0];
// Random permutation of 16 values that is somewhat close to RED_NOISE.
const GREEN_NOISE: [u16; 16] = [3, 2, 12, 15, 14, 10, 7, 13, 5, 1, 9, 0, 8, 4, 11, 6];
// Random permutation of 16 values that is somewhat close to GREEN_NOISE.
const BLUE_NOISE: [u16; 16] = [0, 8, 14, 9, 13, 12, 2, 7, 3, 1, 11, 10, 6, 15, 5, 4];

fn rgb_to_yuv_whole_range(p: &RgbToYuvParam) -> AvifResult<()> {
    let width = 4;
    let height = 4;
    let mut image = image::Image {
        width,
        height,
        depth: p.yuv_depth,
        yuv_format: p.yuv_format,
        yuv_range: p.yuv_range,
        matrix_coefficients: p.matrix_coefficients,
        ..Default::default()
    };
    image.allocate_planes(Category::Color)?;
    if p.rgb_format.has_alpha() {
        image.allocate_planes(Category::Alpha)?;
    }
    let mut src_rgb = rgb::Image {
        width,
        height,
        depth: p.rgb_depth,
        format: p.rgb_format,
        chroma_downsampling: p.chroma_downsampling,
        ..Default::default()
    };
    src_rgb.allocate()?;
    let mut dst_rgb = rgb::Image {
        width,
        height,
        depth: p.rgb_depth,
        format: p.rgb_format,
        ..Default::default()
    };
    dst_rgb.allocate()?;
    let rgb_max_channel = src_rgb.max_channel();
    if p.rgb_format.has_alpha() {
        fill_rgb_image_channel(&mut src_rgb, p.rgb_format.alpha_offset(), rgb_max_channel)?;
    }
    let mut abs_diff_sum = 0i64;
    let mut sq_diff_sum = 0i64;
    let mut max_abs_diff = 0i64;
    let mut num_diffs = 0i64;
    let max_value = (rgb_max_channel - if p.add_noise { 15 } else { 0 }) as u32;
    let rgb_step = p.rgb_step;
    for r in (0..max_value + rgb_step).step_by(rgb_step as usize) {
        let value = std::cmp::min(r, max_value) as u16;
        fill_rgb_image_channel(&mut src_rgb, p.rgb_format.r_offset(), value)?;
        if p.add_noise {
            add_noise(&mut src_rgb, p.rgb_format.r_offset(), &RED_NOISE)?;
        }
        if p.yuv_format == PixelFormat::Yuv400 {
            fill_rgb_image_channel(&mut src_rgb, p.rgb_format.g_offset(), value)?;
            fill_rgb_image_channel(&mut src_rgb, p.rgb_format.b_offset(), value)?;
            if p.add_noise {
                add_noise(&mut src_rgb, p.rgb_format.g_offset(), &GREEN_NOISE)?;
                add_noise(&mut src_rgb, p.rgb_format.b_offset(), &BLUE_NOISE)?;
            }
            src_rgb.convert_to_yuv(&mut image)?;
            dst_rgb.convert_from_yuv(&image)?;
            compute_diff_sum(
                &src_rgb,
                &dst_rgb,
                &mut abs_diff_sum,
                &mut sq_diff_sum,
                &mut max_abs_diff,
            )?;
            num_diffs += (src_rgb.width * src_rgb.height * 3) as i64;
        } else {
            for g in (0..max_value + rgb_step).step_by(rgb_step as usize) {
                let value = std::cmp::min(g, max_value) as u16;
                fill_rgb_image_channel(&mut src_rgb, p.rgb_format.g_offset(), value)?;
                if p.add_noise {
                    add_noise(&mut src_rgb, p.rgb_format.g_offset(), &GREEN_NOISE)?;
                }
                for b in (0..max_value + rgb_step).step_by(rgb_step as usize) {
                    let value = std::cmp::min(b, max_value) as u16;
                    fill_rgb_image_channel(&mut src_rgb, p.rgb_format.b_offset(), value)?;
                    if p.add_noise {
                        add_noise(&mut src_rgb, p.rgb_format.b_offset(), &BLUE_NOISE)?;
                    }
                    src_rgb.convert_to_yuv(&mut image)?;
                    dst_rgb.convert_from_yuv(&image)?;
                    compute_diff_sum(
                        &src_rgb,
                        &dst_rgb,
                        &mut abs_diff_sum,
                        &mut sq_diff_sum,
                        &mut max_abs_diff,
                    )?;
                    num_diffs += (src_rgb.width * src_rgb.height * 3) as i64;
                }
            }
        }
    }
    let average_abs_diff = abs_diff_sum as f64 / num_diffs as f64;
    let psnr = psnr(sq_diff_sum as f64, num_diffs as f64, rgb_max_channel as f64);
    assert!(average_abs_diff <= p.max_average_abs_diff);
    assert!(psnr >= p.min_psnr);
    Ok(())
}

#[test_matrix(
    [8, 10, 12, 16],
    [8, 10, 12, 16],
    [
        rgb::Format::Rgb, rgb::Format::Rgba, rgb::Format::Argb,
        rgb::Format::Bgr, rgb::Format::Bgra, rgb::Format::Abgr,
    ],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444, PixelFormat::Yuv400],
    [YuvRange::Full, YuvRange::Limited],
    [
        ChromaDownsampling::Automatic,
        ChromaDownsampling::Fastest,
        ChromaDownsampling::BestQuality,
        ChromaDownsampling::Average,
    ],
    [MatrixCoefficients::Bt601]
)]
fn exhaustive_settings(
    rgb_depth: u8,
    yuv_depth: u8,
    rgb_format: rgb::Format,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    chroma_downsampling: ChromaDownsampling,
    matrix_coefficients: MatrixCoefficients,
) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth,
        yuv_depth,
        rgb_format,
        yuv_format,
        yuv_range,
        matrix_coefficients,
        chroma_downsampling,
        add_noise: true,
        // Only try the minimum and maximum values.
        rgb_step: (1 << rgb_depth) - 1,
        // Barely check the results, just for coverage.
        max_average_abs_diff: ((1 << rgb_depth) - 1) as f64,
        min_psnr: 5.0,
    })
}

#[test_matrix(
    [8, 10, 12, 16],
    [8, 10, 12, 16],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444, PixelFormat::Yuv400],
    [YuvRange::Full, YuvRange::Limited],
    [ChromaDownsampling::Fastest, ChromaDownsampling::Automatic],
    [
        MatrixCoefficients::Bt709,
        MatrixCoefficients::Unspecified,
        MatrixCoefficients::Fcc,
        MatrixCoefficients::Bt470bg,
        MatrixCoefficients::Bt601,
        MatrixCoefficients::Smpte240,
        MatrixCoefficients::Bt2020Ncl,
        MatrixCoefficients::ChromaDerivedNcl,
        MatrixCoefficients::Ycgco,
        MatrixCoefficients::YcgcoRe,
        MatrixCoefficients::YcgcoRo,
    ]
)]
fn all_matrix_coefficients(
    rgb_depth: u8,
    yuv_depth: u8,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    chroma_downsampling: ChromaDownsampling,
    matrix_coefficients: MatrixCoefficients,
) -> AvifResult<()> {
    if (matches!(
        matrix_coefficients,
        MatrixCoefficients::Ycgco | MatrixCoefficients::YcgcoRe | MatrixCoefficients::YcgcoRo
    ) && yuv_range == YuvRange::Limited)
        || (matrix_coefficients == MatrixCoefficients::YcgcoRe && yuv_depth - 2 != rgb_depth)
        || (matrix_coefficients == MatrixCoefficients::YcgcoRo && yuv_depth - 1 != rgb_depth)
    {
        // These combinations are not supported.
        return Ok(());
    }
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth,
        yuv_depth,
        rgb_format: rgb::Format::Rgba,
        yuv_format,
        yuv_range,
        matrix_coefficients,
        chroma_downsampling,
        add_noise: true,
        // Only try the minimum and maximum values.
        rgb_step: (1 << rgb_depth) - 1,
        // Barely check the results, just for coverage.
        max_average_abs_diff: ((1 << rgb_depth) - 1) as f64,
        min_psnr: 5.0,
    })
}

#[test]
fn default_8bit_png_to_avif() -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 8,
        yuv_depth: 8,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv420,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::Automatic,
        add_noise: true,
        rgb_step: 3,
        max_average_abs_diff: 2.88,
        min_psnr: 36.0,
    })
}

// Identity is not supported on Android since it always returns decoded pixels in Yuv420 format.
#[cfg(not(feature = "android_mediacodec"))]
#[test_matrix(
    [(8, 31), (10, 101), (12, 401), (16, 6421)],
    [8, 10, 12, 16]
)]
fn identity(rgb_depth_and_step: (u8, u32), yuv_depth: u8) -> AvifResult<()> {
    let rgb_depth = rgb_depth_and_step.0;
    if yuv_depth < rgb_depth {
        return Ok(());
    }
    let rgb_step = rgb_depth_and_step.1;
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth,
        yuv_depth,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv444,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Identity,
        chroma_downsampling: ChromaDownsampling::Automatic,
        add_noise: true,
        rgb_step,
        max_average_abs_diff: 0.0,
        min_psnr: 99.0,
    })
}

// The Identity matrix coefficients cannot be used with chroma subsampling.
#[test_matrix(
    [PixelFormat::Yuv444, PixelFormat::Yuv422, PixelFormat::Yuv420, PixelFormat::Yuv400],
    [rgb::Format::Rgba, rgb::Format::Gray]
)]
fn identity_rgb_to_yuv(yuv_format: PixelFormat, rgb_format: rgb::Format) -> AvifResult<()> {
    let mut rgb = rgb::Image {
        width: 4,
        height: 4,
        depth: 8,
        format: rgb_format,
        ..Default::default()
    };
    rgb.allocate()?;
    let mut image = image::Image {
        width: 4,
        height: 4,
        depth: 8,
        yuv_format,
        matrix_coefficients: MatrixCoefficients::Identity,
        ..Default::default()
    };
    let result = rgb.convert_to_yuv(&mut image);
    if matches!(yuv_format, PixelFormat::Yuv444 | PixelFormat::Yuv400) {
        assert_eq!(result, Ok(()));
    } else {
        assert_eq!(result, Err(AvifError::ReformatFailed));
    }
    Ok(())
}

// Invalid RGB images are rejected with ReformatFailed and valid Rgb565 or float RGB images are not
// supported.
#[test]
fn rgb_to_yuv_errors() -> AvifResult<()> {
    for (format, depth, is_float, expected_error) in [
        (rgb::Format::Rgb565, 10, false, AvifError::ReformatFailed),
        (rgb::Format::Rgb565, 8, true, AvifError::ReformatFailed),
        (rgb::Format::Rgb565, 8, false, AvifError::NotImplemented),
        (rgb::Format::Rgba, 8, true, AvifError::ReformatFailed),
        (rgb::Format::Rgba, 12, true, AvifError::ReformatFailed),
        (rgb::Format::Rgba, 16, true, AvifError::NotImplemented),
    ] {
        let mut rgb = rgb::Image {
            width: 4,
            height: 4,
            depth,
            format,
            is_float,
            ..Default::default()
        };
        rgb.allocate()?;
        let mut image = image::Image {
            width: 4,
            height: 4,
            depth: 8,
            yuv_format: PixelFormat::Yuv444,
            ..Default::default()
        };
        assert_eq!(rgb.convert_to_yuv(&mut image), Err(expected_error));
    }
    Ok(())
}

#[test_matrix([8, 10, 12, 16])]
fn monochrome_lossless(depth: u8) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: depth,
        yuv_depth: depth,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv400,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::Automatic,
        add_noise: false,
        rgb_step: if depth == 16 {
            // For depth == 16, running through all the values is too slow, so use a higher step.
            401
        } else {
            1
        },
        max_average_abs_diff: 0.0,
        min_psnr: 99.0,
    })
}

#[test]
fn ycgco() -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 8,
        yuv_depth: 10,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv444,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::YcgcoRe,
        chroma_downsampling: ChromaDownsampling::Automatic,
        add_noise: true,
        rgb_step: 101,
        max_average_abs_diff: 0.0,
        min_psnr: 99.0,
    })
}

#[test_matrix([PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444])]
fn any_subsampling_8bit(yuv_format: PixelFormat) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 8,
        yuv_depth: 8,
        rgb_format: rgb::Format::Rgba,
        yuv_format,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::Automatic,
        add_noise: false,
        rgb_step: 17,
        max_average_abs_diff: 0.84,
        min_psnr: 45.0,
    })
}

#[test_matrix(
    [rgb::Format::Rgba, rgb::Format::Bgr],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444],
    [(8, 61, 2.96, 36.0), (10, 211, 2.83, 47.0), (12, 809, 2.82, 52.0), (16, 16001, 2.82, 80.0)],
    [true, false]
)]
fn all_same_bitdepths(
    rgb_format: rgb::Format,
    yuv_format: PixelFormat,
    params: (u8, u32, f64, f64),
    add_noise: bool,
) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: params.0,
        yuv_depth: params.0,
        rgb_format,
        yuv_format,
        yuv_range: YuvRange::Limited,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::Automatic,
        add_noise,
        rgb_step: params.1,
        max_average_abs_diff: params.2,
        min_psnr: params.3,
    })
}

#[cfg(feature = "sharpyuv")]
#[test_matrix([8, 10, 12])]
fn sharpyuv_8bit(yuv_depth: u8) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 8,
        yuv_depth,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv420,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::SharpYuv,
        add_noise: true,
        rgb_step: 17,
        max_average_abs_diff: 2.97,
        min_psnr: 34.0,
    })
}

#[cfg(feature = "sharpyuv")]
#[test_case(YuvRange::Full, MatrixCoefficients::Bt601)]
#[test_case(YuvRange::Limited, MatrixCoefficients::Bt601)]
#[test_case(YuvRange::Full, MatrixCoefficients::Bt709)]
fn sharpyuv_8bit_range_mc(
    yuv_range: YuvRange,
    matrix_coefficients: MatrixCoefficients,
) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 8,
        yuv_depth: 8,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv420,
        yuv_range,
        matrix_coefficients,
        chroma_downsampling: ChromaDownsampling::SharpYuv,
        add_noise: true,
        rgb_step: 17,
        max_average_abs_diff: 2.94,
        min_psnr: 34.0,
    })
}

#[cfg(feature = "sharpyuv")]
#[test]
fn sharpyuv_10bit() -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 10,
        yuv_depth: 10,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv420,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::SharpYuv,
        add_noise: true,
        rgb_step: 211,
        max_average_abs_diff: 2.94,
        min_psnr: 34.0,
    })
}

#[cfg(feature = "sharpyuv")]
#[test_matrix([8, 10, 12])]
fn sharpyuv_12bit(yuv_depth: u8) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 12,
        yuv_depth,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv420,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::SharpYuv,
        add_noise: true,
        rgb_step: 840,
        max_average_abs_diff: 6.57,
        min_psnr: 34.0,
    })
}

#[cfg(feature = "sharpyuv")]
#[test_matrix([8, 10, 12])]
fn sharpyuv_16bit(yuv_depth: u8) -> AvifResult<()> {
    rgb_to_yuv_whole_range(&RgbToYuvParam {
        rgb_depth: 12,
        yuv_depth,
        rgb_format: rgb::Format::Rgba,
        yuv_format: PixelFormat::Yuv420,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        chroma_downsampling: ChromaDownsampling::SharpYuv,
        add_noise: true,
        rgb_step: 4567,
        max_average_abs_diff: 111.7,
        min_psnr: 49.0,
    })
}

// libsharpyuv only supports RGB/RGBA/BGRA to YUV 4:2:0. Requesting it for other formats returns an
// error.
#[cfg(feature = "sharpyuv")]
#[test_matrix(
    [8, 10, 12],
    [rgb::Format::Rgb, rgb::Format::Rgba, rgb::Format::Gray],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444, PixelFormat::Yuv400]
)]
fn sharpyuv_unsupported(
    depth: u8,
    rgb_format: rgb::Format,
    yuv_format: PixelFormat,
) -> AvifResult<()> {
    if rgb_format != rgb::Format::Gray && yuv_format == PixelFormat::Yuv420 {
        return Ok(());
    }
    let mut rgb = rgb::Image {
        width: 4,
        height: 4,
        depth,
        format: rgb_format,
        chroma_downsampling: ChromaDownsampling::SharpYuv,
        ..Default::default()
    };
    rgb.allocate()?;
    let mut image = image::Image {
        width: 4,
        height: 4,
        depth,
        yuv_format,
        matrix_coefficients: MatrixCoefficients::Bt601,
        ..Default::default()
    };
    assert_eq!(
        rgb.convert_to_yuv(&mut image),
        Err(AvifError::ReformatFailed)
    );
    Ok(())
}

#[test_matrix(
    [(8, 128), (10, 512), (12, 2048), (16, 32768)],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444, PixelFormat::Yuv400],
    [rgb::Format::Gray, rgb::Format::GrayA, rgb::Format::AGray]
)]
fn gray_round_trip(
    depth_and_half: (u8, u16),
    yuv_format: PixelFormat,
    rgb_format: rgb::Format,
) -> AvifResult<()> {
    let depth = depth_and_half.0;
    let half = depth_and_half.1;
    let width = 2;
    let height = 2;

    let mut rgb = rgb::Image {
        width,
        height,
        depth,
        format: rgb_format,
        ..Default::default()
    };
    rgb.allocate()?;
    if depth == 8 {
        let rgb_row = rgb.row_mut(0)?;
        rgb_row.copy_from_slice(if rgb_format == rgb::Format::GrayA {
            &[4, 40, 3, 30]
        } else if rgb_format == rgb::Format::AGray {
            &[40, 4, 30, 3]
        } else {
            &[4, 3]
        });
        let rgb_row = rgb.row_mut(1)?;
        rgb_row.copy_from_slice(if rgb_format == rgb::Format::GrayA {
            &[2, 20, 1, 10]
        } else if rgb_format == rgb::Format::AGray {
            &[20, 2, 10, 1]
        } else {
            &[2, 1]
        });
    } else {
        let rgb_row = rgb.row16_mut(0)?;
        rgb_row.copy_from_slice(if rgb_format == rgb::Format::GrayA {
            &[4, 40, 3, 30]
        } else if rgb_format == rgb::Format::AGray {
            &[40, 4, 30, 3]
        } else {
            &[4, 3]
        });
        let rgb_row = rgb.row16_mut(1)?;
        rgb_row.copy_from_slice(if rgb_format == rgb::Format::GrayA {
            &[2, 20, 1, 10]
        } else if rgb_format == rgb::Format::AGray {
            &[20, 2, 10, 1]
        } else {
            &[2, 1]
        });
    }

    // Convert to YUV.
    let mut image = image::Image {
        width,
        height,
        depth,
        yuv_format,
        ..Default::default()
    };
    image.allocate_planes(Category::Color)?;
    if rgb_format.has_alpha() {
        image.allocate_planes(Category::Alpha)?;
    }
    rgb.convert_to_yuv(&mut image)?;

    if depth == 8 {
        assert_eq!(image.row(Plane::Y, 0)?, &[4, 3]);
        assert_eq!(image.row(Plane::Y, 1)?, &[2, 1]);
        if yuv_format != PixelFormat::Yuv400 {
            assert!(image.row(Plane::U, 0)?.iter().all(|x| *x == half as u8));
            assert!(image.row(Plane::V, 0)?.iter().all(|x| *x == half as u8));
        }
        if rgb_format.has_alpha() {
            assert_eq!(image.row(Plane::A, 0)?, &[40, 30]);
            assert_eq!(image.row(Plane::A, 1)?, &[20, 10]);
        }
    } else {
        assert_eq!(image.row16(Plane::Y, 0)?, &[4, 3]);
        assert_eq!(image.row16(Plane::Y, 1)?, &[2, 1]);
        if yuv_format != PixelFormat::Yuv400 {
            assert!(image.row16(Plane::U, 0)?.iter().all(|x| *x == half));
            assert!(image.row16(Plane::V, 0)?.iter().all(|x| *x == half));
        }
        if rgb_format.has_alpha() {
            assert_eq!(image.row16(Plane::A, 0)?, &[40, 30]);
            assert_eq!(image.row16(Plane::A, 1)?, &[20, 10]);
        }
    }

    // Convert back to RGB.
    let mut dst_rgb = rgb::Image {
        width,
        height,
        depth,
        format: rgb_format,
        ..Default::default()
    };
    dst_rgb.allocate()?;
    dst_rgb.convert_from_yuv(&image)?;

    if depth == 8 {
        let src_rgb_row = rgb.row(0)?;
        let dst_rgb_row = dst_rgb.row(0)?;
        assert_eq!(src_rgb_row[0], dst_rgb_row[0]);
        assert_eq!(src_rgb_row[1], dst_rgb_row[1]);
        let src_rgb_row = rgb.row(1)?;
        let dst_rgb_row = dst_rgb.row(1)?;
        assert_eq!(src_rgb_row[0], dst_rgb_row[0]);
        assert_eq!(src_rgb_row[1], dst_rgb_row[1]);
    } else {
        let src_rgb_row = rgb.row16(0)?;
        let dst_rgb_row = dst_rgb.row16(0)?;
        assert_eq!(src_rgb_row[0], dst_rgb_row[0]);
        assert_eq!(src_rgb_row[1], dst_rgb_row[1]);
        let src_rgb_row = rgb.row16(1)?;
        let dst_rgb_row = dst_rgb.row16(1)?;
        assert_eq!(src_rgb_row[0], dst_rgb_row[0]);
        assert_eq!(src_rgb_row[1], dst_rgb_row[1]);
    }
    Ok(())
}

// Converting an image without alpha into a gray format with alpha should result in an opaque alpha
// channel and in the same gray values as the conversion into a gray format without alpha.
#[test_matrix(
    [8, 10, 12, 16],
    [8, 10, 12],
    [PixelFormat::Yuv444, PixelFormat::Yuv420, PixelFormat::Yuv400],
    [rgb::Format::GrayA, rgb::Format::AGray]
)]
fn gray_alpha_from_opaque_image(
    rgb_depth: u8,
    yuv_depth: u8,
    yuv_format: PixelFormat,
    rgb_format: rgb::Format,
) -> AvifResult<()> {
    let width = 5;
    let height = 3;
    let mut image =
        generate_gradient_image(width, height, yuv_depth, yuv_format, YuvRange::Full, false)?;
    image.matrix_coefficients = MatrixCoefficients::Bt601;

    let mut gray = rgb::Image::create_from_yuv(&image);
    gray.depth = rgb_depth;
    gray.format = rgb::Format::Gray;
    gray.allocate()?;
    gray.convert_from_yuv(&image)?;

    let mut gray_alpha = rgb::Image::create_from_yuv(&image);
    gray_alpha.depth = rgb_depth;
    gray_alpha.format = rgb_format;
    gray_alpha.allocate()?;
    gray_alpha.convert_from_yuv(&image)?;

    let gray_offset = rgb_format.r_offset();
    let alpha_offset = rgb_format.alpha_offset();
    let max_channel = gray_alpha.max_channel();
    for y in 0..height {
        if rgb_depth == 8 {
            let gray_row = gray.row(y)?;
            let gray_alpha_row = gray_alpha.row(y)?;
            assert_eq!(gray_alpha_row.len(), gray_row.len() * 2);
            for (pixel, gray_value) in gray_alpha_row.as_chunks::<2>().0.iter().zip(gray_row) {
                assert_eq!(pixel[gray_offset], *gray_value);
                assert_eq!(pixel[alpha_offset], max_channel as u8);
            }
        } else {
            let gray_row = gray.row16(y)?;
            let gray_alpha_row = gray_alpha.row16(y)?;
            assert_eq!(gray_alpha_row.len(), gray_row.len() * 2);
            for (pixel, gray_value) in gray_alpha_row.as_chunks::<2>().0.iter().zip(gray_row) {
                assert_eq!(pixel[gray_offset], *gray_value);
                assert_eq!(pixel[alpha_offset], max_channel);
            }
        }
    }
    Ok(())
}

#[test]
fn b_496622631() -> AvifResult<()> {
    let mut image =
        generate_gradient_image(12, 12, 16, PixelFormat::AndroidP010, YuvRange::Full, false)?;
    image.color_primaries = ColorPrimaries::Smpte432;
    image.transfer_characteristics = TransferCharacteristics::Pq;
    image.matrix_coefficients = MatrixCoefficients::ChromaDerivedNcl;

    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.depth = 10;
    rgb.format = rgb::Format::Rgba1010102;
    rgb.allocate()?;

    // Color conversion on Android was failing on certain unimplemented CICP values. When
    // unimplemented values are encoutered on Android MediaCodec, the library should still be able
    // to perform the color conversion and not fail. See b/496622631 for a sample failure. This is
    // so that we are able to render such images on Android. On all other platforms we still treat
    // it as a failure.
    assert_eq!(
        rgb.convert_from_yuv(&image).is_ok(),
        cfg!(feature = "android_mediacodec")
    );
    Ok(())
}

#[test]
fn pixel_slices() -> AvifResult<()> {
    let mut rgb = rgb::Image::default();
    assert!(rgb.pixel_slice().is_err());
    assert!(rgb.pixel_mut_slice().is_err());

    rgb.width = 4;
    rgb.height = 4;
    rgb.depth = 8;
    rgb.format = rgb::Format::Rgba;
    rgb.allocate()?;
    assert_eq!(rgb.pixel_slice()?.len(), 4 * 4 * 4);
    assert_eq!(rgb.pixel_mut_slice()?.len(), 4 * 4 * 4);
    rgb.pixel_mut_slice()?[0] = 42;
    assert_eq!(rgb.pixel_slice()?[0], 42);
    assert_eq!(rgb.row(0)?[0], 42);

    Ok(())
}

// Converts YUV pixels to RGB using one thread and multiple threads and checks whether the results
// of both are identical.
#[test_matrix(
    [8, 16],
    [8, 10],
    [1, 2, 127, 200],
    [1, 2, 127, 200],
    [rgb::Format::Rgb, rgb::Format::Rgba, rgb::Format::Rgb565],
    [PixelFormat::Yuv444, PixelFormat::Yuv422, PixelFormat::Yuv420, PixelFormat::Yuv400],
    [2, 7],
    [
        rgb::ChromaUpsampling::Automatic,
        rgb::ChromaUpsampling::Fastest,
        rgb::ChromaUpsampling::Nearest,
        rgb::ChromaUpsampling::Bilinear
    ],
    [false, true]
)]
#[allow(clippy::too_many_arguments)]
fn yuv_to_rgb_threading(
    rgb_depth: u8,
    yuv_depth: u8,
    width: u32,
    height: u32,
    rgb_format: rgb::Format,
    yuv_format: PixelFormat,
    max_threads: i32,
    chroma_upsampling: rgb::ChromaUpsampling,
    has_alpha: bool,
) -> AvifResult<()> {
    if rgb_depth > 8 && rgb_format == rgb::Format::Rgb565 {
        return Ok(());
    }
    let mut image = generate_gradient_image(
        width,
        height,
        yuv_depth,
        yuv_format,
        YuvRange::Full,
        has_alpha,
    )?;
    image.matrix_coefficients = MatrixCoefficients::Bt601;

    // Convert to RGB with 1 thread.
    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.depth = rgb_depth;
    rgb.format = rgb_format;
    rgb.chroma_upsampling = chroma_upsampling;
    rgb.allocate()?;
    rgb.convert_from_yuv(&image)?;

    // Convert to RGB with multiple threads.
    let mut rgb_threaded = rgb::Image::create_from_yuv(&image);
    rgb_threaded.depth = rgb_depth;
    rgb_threaded.format = rgb_format;
    rgb_threaded.chroma_upsampling = chroma_upsampling;
    rgb_threaded.max_threads = max_threads;
    rgb_threaded.allocate()?;
    rgb_threaded.convert_from_yuv(&image)?;

    for y in 0..height {
        if rgb_depth == 8 {
            assert_eq!(rgb.row(y)?, rgb_threaded.row(y)?);
        } else {
            assert_eq!(rgb.row16(y)?, rgb_threaded.row16(y)?);
        }
    }
    Ok(())
}

#[test]
fn yuv_to_rgb_negative_max_threads() -> AvifResult<()> {
    let image = generate_gradient_image(16, 16, 8, PixelFormat::Yuv420, YuvRange::Full, false)?;
    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.allocate()?;
    rgb.max_threads = -1;
    assert!(matches!(
        rgb.convert_from_yuv(&image),
        Err(AvifError::ReformatFailed)
    ));
    // Zero is allowed so that clients can zero-initialize the struct.
    rgb.max_threads = 0;
    assert!(rgb.convert_from_yuv(&image).is_ok());
    // Values larger than the internal maximum are clamped.
    rgb.max_threads = 1000;
    assert!(rgb.convert_from_yuv(&image).is_ok());
    Ok(())
}

#[test]
fn convert_from_yuv_invalid_buffer() -> AvifResult<()> {
    let mut image = image::Image {
        width: 10,
        height: 10,
        depth: 8,
        yuv_format: PixelFormat::Yuv420,
        ..Default::default()
    };
    image.allocate_planes(Category::Color)?;

    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.allocate()?;
    // Valid conversion succeeds.
    assert!(rgb.convert_from_yuv(&image).is_ok());

    // Row bytes smaller than required.
    let pixel_size = rgb.format.pixel_size(u32::from(rgb.depth));
    rgb.row_bytes = rgb.width * pixel_size - 1;
    assert!(matches!(
        rgb.convert_from_yuv(&image),
        Err(AvifError::ReformatFailed)
    ));

    // Dimension mismatch.
    rgb.row_bytes = rgb.width * pixel_size;
    rgb.width = 5;
    assert!(matches!(
        rgb.convert_from_yuv(&image),
        Err(AvifError::ReformatFailed)
    ));

    // Missing pixels.
    rgb.width = 10;
    rgb.pixels = None;
    assert!(matches!(
        rgb.convert_from_yuv(&image),
        Err(AvifError::ReformatFailed)
    ));

    Ok(())
}

#[test_matrix(
    [8, 16],
    [15, 16],
    [16, 17],
    [rgb::Format::Rgb, rgb::Format::Rgba],
    [2, 5]
)]
fn yuv_to_rgb_threading_padded_rgb(
    rgb_depth: u8,
    width: u32,
    height: u32,
    rgb_format: rgb::Format,
    max_threads: i32,
) -> AvifResult<()> {
    let mut image =
        generate_gradient_image(width, height, 8, PixelFormat::Yuv420, YuvRange::Full, true)?;
    image.matrix_coefficients = MatrixCoefficients::Bt601;

    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.depth = rgb_depth;
    rgb.format = rgb_format;
    rgb.chroma_upsampling = rgb::ChromaUpsampling::Nearest;
    rgb.allocate()?;
    rgb.convert_from_yuv(&image)?;

    let mut rgb_threaded = rgb::Image::create_from_yuv(&image);
    rgb_threaded.depth = rgb_depth;
    rgb_threaded.format = rgb_format;
    rgb_threaded.chroma_upsampling = rgb::ChromaUpsampling::Nearest;
    rgb_threaded.max_threads = max_threads;
    let pixel_size = rgb_format.pixel_size(u32::from(rgb_depth));
    let row_width_bytes = width * pixel_size;
    let pad_bytes = 12u32;
    let row_bytes = row_width_bytes + pad_bytes;
    rgb_threaded.row_bytes = row_bytes;
    // Allocate a tight last row (no trailing row_bytes padding after the final row's pixels).
    let tight_bytes = ((height - 1) * row_bytes + row_width_bytes) as usize;
    if rgb_depth == 8 {
        rgb_threaded.pixels = Some(Pixels::Buffer(vec![0xA5u8; tight_bytes]));
    } else {
        rgb_threaded.pixels = Some(Pixels::Buffer16(vec![0xA55Au16; tight_bytes / 2]));
    }
    rgb_threaded.convert_from_yuv(&image)?;

    for y in 0..height {
        if rgb_depth == 8 {
            assert_eq!(rgb.row(y)?, rgb_threaded.row(y)?);
        } else {
            assert_eq!(rgb.row16(y)?, rgb_threaded.row16(y)?);
        }
    }
    match rgb_threaded.pixels.as_ref().unwrap() {
        Pixels::Buffer(buf) => {
            for y in 0..(height - 1) as usize {
                let pad_start = y * row_bytes as usize + row_width_bytes as usize;
                let pad_end = (y + 1) * row_bytes as usize;
                assert!(buf[pad_start..pad_end].iter().all(|&b| b == 0xA5));
            }
        }
        Pixels::Buffer16(buf) => {
            let row_u16 = (row_bytes / 2) as usize;
            let width_u16 = (row_width_bytes / 2) as usize;
            for y in 0..(height - 1) as usize {
                let pad_start = y * row_u16 + width_u16;
                let pad_end = (y + 1) * row_u16;
                assert!(buf[pad_start..pad_end].iter().all(|&w| w == 0xA55A));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn repack_yuv_planes_padded_tight(image: &mut image::Image, pad_samples: usize) -> AvifResult<()> {
    for plane in ALL_PLANES {
        if !image.has_plane(plane) {
            continue;
        }
        let pw = image.width(plane);
        let ph = image.height(plane);
        let stride = pw + pad_samples;
        let tight_len = (ph - 1) * stride + pw;
        if image.depth == 8 {
            let mut buf = vec![0xCCu8; tight_len];
            for y in 0..ph {
                let src = image.row(plane, y as u32)?;
                buf[y * stride..y * stride + pw].copy_from_slice(src);
            }
            image.planes[plane as usize] = Some(Pixels::Buffer(buf));
            image.row_bytes[plane as usize] = stride as u32;
        } else {
            let mut buf = vec![0xCCCCu16; tight_len];
            for y in 0..ph {
                let src = image.row16(plane, y as u32)?;
                buf[y * stride..y * stride + pw].copy_from_slice(src);
            }
            image.planes[plane as usize] = Some(Pixels::Buffer16(buf));
            image.row_bytes[plane as usize] = (stride * 2) as u32;
        }
    }
    Ok(())
}

#[test_matrix([8, 10], [15, 16], [16, 17])]
fn yuv_to_rgb_threading_padded_yuv(yuv_depth: u8, width: u32, height: u32) -> AvifResult<()> {
    let mut image = generate_gradient_image(
        width,
        height,
        yuv_depth,
        PixelFormat::Yuv420,
        YuvRange::Full,
        true,
    )?;
    image.matrix_coefficients = MatrixCoefficients::Bt601;
    repack_yuv_planes_padded_tight(&mut image, 5)?;

    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.chroma_upsampling = rgb::ChromaUpsampling::Nearest;
    rgb.allocate()?;
    rgb.convert_from_yuv(&image)?;

    let mut rgb_threaded = rgb::Image::create_from_yuv(&image);
    rgb_threaded.chroma_upsampling = rgb::ChromaUpsampling::Nearest;
    rgb_threaded.max_threads = 4;
    rgb_threaded.allocate()?;
    rgb_threaded.convert_from_yuv(&image)?;

    for y in 0..height {
        if yuv_depth == 8 {
            assert_eq!(rgb.row(y)?, rgb_threaded.row(y)?);
        } else {
            assert_eq!(rgb.row16(y)?, rgb_threaded.row16(y)?);
        }
    }
    Ok(())
}

#[test_matrix([8, 10])]
fn yuv_to_rgb_threading_invalid_yuv_planes(yuv_depth: u8) -> AvifResult<()> {
    let mut base =
        generate_gradient_image(16, 16, yuv_depth, PixelFormat::Yuv420, YuvRange::Full, true)?;
    base.matrix_coefficients = MatrixCoefficients::Bt601;
    repack_yuv_planes_padded_tight(&mut base, 4)?;

    let mut rgb = rgb::Image::create_from_yuv(&base);
    rgb.chroma_upsampling = rgb::ChromaUpsampling::Nearest;
    rgb.max_threads = 4;
    rgb.allocate()?;

    // Truncating any Y, U, V, or A plane by 1 sample (while keeping earlier rows valid) must fail.
    for plane in ALL_PLANES {
        let mut truncated = base.try_deep_clone()?;
        repack_yuv_planes_padded_tight(&mut truncated, 4)?;
        match truncated.planes[plane as usize].as_mut().unwrap() {
            Pixels::Buffer(buf) => {
                buf.pop();
            }
            Pixels::Buffer16(buf) => {
                buf.pop();
            }
            _ => unreachable!(),
        }
        assert!(rgb.convert_from_yuv(&truncated).is_err());
    }

    if yuv_depth > 8 {
        let mut odd_stride = base.try_deep_clone()?;
        odd_stride.row_bytes[Plane::Y as usize] += 1;
        assert!(matches!(
            rgb.convert_from_yuv(&odd_stride),
            Err(AvifError::ReformatFailed)
        ));
    }
    Ok(())
}

// Converting an image with premultiplied alpha into a format without alpha should keep the color
// samples as is, which is the same as compositing the image onto a black background.
#[test_matrix(
    [8, 16],
    [8, 10],
    [PixelFormat::Yuv444, PixelFormat::Yuv420],
    [rgb::Format::Rgb, rgb::Format::Bgr, rgb::Format::Gray],
    [false, true]
)]
fn premultiplied_alpha_to_format_without_alpha(
    rgb_depth: u8,
    yuv_depth: u8,
    yuv_format: PixelFormat,
    rgb_format: rgb::Format,
    premultiply_alpha: bool,
) -> AvifResult<()> {
    let width = 7;
    let height = 5;
    let mut image =
        generate_gradient_image(width, height, yuv_depth, yuv_format, YuvRange::Full, true)?;
    image.matrix_coefficients = MatrixCoefficients::Bt601;
    image.alpha_premultiplied = true;
    assert!(!image.is_opaque()?);
    let mut opaque_image =
        generate_gradient_image(width, height, yuv_depth, yuv_format, YuvRange::Full, false)?;
    opaque_image.matrix_coefficients = MatrixCoefficients::Bt601;

    let mut rgb = rgb::Image::create_from_yuv(&image);
    rgb.depth = rgb_depth;
    rgb.format = rgb_format;
    rgb.premultiply_alpha = premultiply_alpha;
    rgb.allocate()?;
    rgb.convert_from_yuv(&image)?;

    let mut expected_rgb = rgb::Image::create_from_yuv(&opaque_image);
    expected_rgb.depth = rgb_depth;
    expected_rgb.format = rgb_format;
    expected_rgb.allocate()?;
    expected_rgb.convert_from_yuv(&opaque_image)?;

    for y in 0..height {
        if rgb_depth == 8 {
            assert_eq!(rgb.row(y)?, expected_rgb.row(y)?);
        } else {
            assert_eq!(rgb.row16(y)?, expected_rgb.row16(y)?);
        }
    }
    Ok(())
}

#[test]
fn depth32_image_rejected() -> AvifResult<()> {
    let mut rgb = rgb::Image {
        width: 4,
        height: 4,
        depth: 8,
        format: rgb::Format::Rgba,
        ..Default::default()
    };
    rgb.allocate()?;
    let mut image = image::Image {
        width: 4,
        height: 4,
        depth: 32,
        yuv_format: PixelFormat::Yuv444,
        planes: [Some(Pixels::Buffer16(vec![0; 16])), None, None, None],
        row_bytes: [8, 0, 0, 0],
        ..Default::default()
    };
    assert_eq!(
        rgb.convert_to_yuv(&mut image),
        Err(AvifError::ReformatFailed)
    );
    assert_eq!(rgb.convert_from_yuv(&image), Err(AvifError::ReformatFailed));
    Ok(())
}

#[test_matrix([8, 10, 12], [8, 10, 12])]
fn yuv400_limited_range_clamping(yuv_depth: u8, rgb_depth: u8) -> AvifResult<()> {
    let mut image = image::Image {
        width: 2,
        height: 1,
        depth: yuv_depth,
        yuv_format: PixelFormat::Yuv400,
        yuv_range: YuvRange::Limited,
        matrix_coefficients: MatrixCoefficients::Bt601,
        ..Default::default()
    };
    image.allocate_planes(Category::Color)?;
    let yuv_max = image.max_channel();
    if yuv_depth == 8 {
        image.row_mut(Plane::Y, 0)?.copy_from_slice(&[0, 255]);
    } else {
        image.row16_mut(Plane::Y, 0)?.copy_from_slice(&[0, yuv_max]);
    }

    let mut rgb = rgb::Image {
        width: 2,
        height: 1,
        depth: rgb_depth,
        format: rgb::Format::Rgb,
        ..Default::default()
    };
    rgb.allocate()?;
    rgb.convert_from_yuv(&image)?;

    if rgb_depth == 8 {
        assert_eq!(rgb.row(0)?, &[0, 0, 0, 255, 255, 255]);
    } else {
        let rgb_max = rgb.max_channel();
        assert_eq!(rgb.row16(0)?, &[0, 0, 0, rgb_max, rgb_max, rgb_max]);
    }
    Ok(())
}

#[cfg(not(feature = "android_mediacodec"))]
#[test_matrix(
    [8, 10, 12],
    [rgb::Format::Gray, rgb::Format::GrayA, rgb::Format::AGray]
)]
fn identity_gray_round_trip(depth: u8, format: rgb::Format) -> AvifResult<()> {
    let mut src = rgb::Image {
        width: 3,
        height: 1,
        depth,
        format,
        ..Default::default()
    };
    src.allocate()?;
    let max = src.max_channel();
    let mid = max / 2;
    let fill_gray = |row_vals: &mut [u16], idx: usize, g: u16| match format {
        rgb::Format::Gray => row_vals[idx] = g,
        rgb::Format::GrayA => {
            row_vals[idx * 2] = g;
            row_vals[idx * 2 + 1] = max;
        }
        rgb::Format::AGray => {
            row_vals[idx * 2] = max;
            row_vals[idx * 2 + 1] = g;
        }
        _ => unreachable!(),
    };
    if depth == 8 {
        let mut tmp = vec![0u16; 3 * format.channel_count() as usize];
        fill_gray(&mut tmp, 0, 0);
        fill_gray(&mut tmp, 1, mid);
        fill_gray(&mut tmp, 2, max);
        for (dst, val) in src.row_mut(0)?.iter_mut().zip(tmp.iter()) {
            *dst = *val as u8;
        }
    } else {
        let row = src.row16_mut(0)?;
        fill_gray(row, 0, 0);
        fill_gray(row, 1, mid);
        fill_gray(row, 2, max);
    }

    let mut yuv = image::Image {
        width: 3,
        height: 1,
        depth,
        yuv_format: PixelFormat::Yuv444,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Identity,
        ..Default::default()
    };
    src.convert_to_yuv(&mut yuv)?;

    let mut dst = rgb::Image {
        width: 3,
        height: 1,
        depth,
        format: rgb::Format::Rgb,
        ..Default::default()
    };
    dst.allocate()?;
    dst.convert_from_yuv(&yuv)?;

    if depth == 8 {
        assert_eq!(
            dst.row(0)?,
            &[0, 0, 0, mid as u8, mid as u8, mid as u8, 255, 255, 255]
        );
    } else {
        assert_eq!(dst.row16(0)?, &[0, 0, 0, mid, mid, mid, max, max, max]);
    }
    Ok(())
}

fn check_rgb_to_yuv_alpha_premultiply(
    depth: u8,
    yuv_format: PixelFormat,
    rgb_format: rgb::Format,
    image_premul: bool,
    chroma_downsampling: ChromaDownsampling,
) -> AvifResult<()> {
    let width = 4;
    let height = 4;
    let max = ((1u32 << depth) - 1) as u16;
    let alpha_half = max.div_ceil(2);
    let raw_color = max / 2; // In premultiplied form with ~0.5 alpha, unpremultiplied == ~max.
    let expected_color = if image_premul { raw_color / 2 } else { max };

    let fill_image = |rgb: &mut rgb::Image, val: u16| -> AvifResult<()> {
        let count = rgb.channel_count() as usize;
        for j in 0..height {
            if depth == 8 {
                let row = rgb.row_mut(j)?;
                for i in 0..width as usize {
                    let base = i * count;
                    match rgb_format {
                        rgb::Format::Rgba => {
                            row[base] = val as u8;
                            row[base + 1] = (val / 2) as u8;
                            row[base + 2] = (val / 4) as u8;
                            row[base + 3] = alpha_half as u8;
                        }
                        rgb::Format::GrayA => {
                            row[base] = val as u8;
                            row[base + 1] = alpha_half as u8;
                        }
                        rgb::Format::AGray => {
                            row[base] = alpha_half as u8;
                            row[base + 1] = val as u8;
                        }
                        _ => unreachable!(),
                    }
                }
            } else {
                let row = rgb.row16_mut(j)?;
                for i in 0..width as usize {
                    let base = i * count;
                    match rgb_format {
                        rgb::Format::Rgba => {
                            row[base] = val;
                            row[base + 1] = val / 2;
                            row[base + 2] = val / 4;
                            row[base + 3] = alpha_half;
                        }
                        rgb::Format::GrayA => {
                            row[base] = val;
                            row[base + 1] = alpha_half;
                        }
                        rgb::Format::AGray => {
                            row[base] = alpha_half;
                            row[base + 1] = val;
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        Ok(())
    };

    let mut src = rgb::Image {
        width,
        height,
        depth,
        format: rgb_format,
        chroma_downsampling,
        premultiply_alpha: !image_premul,
        ..Default::default()
    };
    src.allocate()?;
    fill_image(&mut src, raw_color)?;

    let mut reference = rgb::Image {
        width,
        height,
        depth,
        format: rgb_format,
        chroma_downsampling,
        premultiply_alpha: image_premul,
        ..Default::default()
    };
    reference.allocate()?;
    fill_image(&mut reference, expected_color)?;

    let mut yuv = image::Image {
        width,
        height,
        depth,
        yuv_format,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        alpha_premultiplied: image_premul,
        ..Default::default()
    };
    src.convert_to_yuv(&mut yuv)?;

    let mut expected_yuv = image::Image {
        width,
        height,
        depth,
        yuv_format,
        yuv_range: YuvRange::Full,
        matrix_coefficients: MatrixCoefficients::Bt601,
        alpha_premultiplied: image_premul,
        ..Default::default()
    };
    reference.convert_to_yuv(&mut expected_yuv)?;

    for plane in [Plane::Y, Plane::U, Plane::V] {
        if !yuv.has_plane(plane) {
            continue;
        }
        let plane_height = yuv.height(plane) as u32;
        let plane_width = yuv.width(plane);
        for j in 0..plane_height {
            if depth == 8 {
                let got_row = yuv.row(plane, j)?;
                let exp_row = expected_yuv.row(plane, j)?;
                for i in 0..plane_width {
                    let diff = got_row[i].abs_diff(exp_row[i]);
                    assert!(
                        diff <= 2,
                        "depth={depth} {yuv_format:?} {rgb_format:?} image_premul={image_premul} {plane:?} ({i},{j}): got {}, expected {}",
                        got_row[i],
                        exp_row[i]
                    );
                }
            } else {
                let got_row = yuv.row16(plane, j)?;
                let exp_row = expected_yuv.row16(plane, j)?;
                for i in 0..plane_width {
                    let diff = got_row[i].abs_diff(exp_row[i]);
                    assert!(
                        diff <= 4,
                        "depth={depth} {yuv_format:?} {rgb_format:?} image_premul={image_premul} {plane:?} ({i},{j}): got {}, expected {}",
                        got_row[i],
                        exp_row[i]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test_matrix(
    [8, 10],
    [PixelFormat::Yuv444, PixelFormat::Yuv422, PixelFormat::Yuv420, PixelFormat::Yuv400],
    [rgb::Format::Rgba, rgb::Format::GrayA, rgb::Format::AGray],
    [false, true]
)]
fn rgb_to_yuv_alpha_premultiply(
    depth: u8,
    yuv_format: PixelFormat,
    rgb_format: rgb::Format,
    image_premul: bool,
) -> AvifResult<()> {
    check_rgb_to_yuv_alpha_premultiply(
        depth,
        yuv_format,
        rgb_format,
        image_premul,
        ChromaDownsampling::Automatic,
    )
}

#[cfg(feature = "sharpyuv")]
#[test_matrix([8, 10], [false, true])]
fn rgb_to_yuv_sharpyuv_alpha_premultiply(depth: u8, image_premul: bool) -> AvifResult<()> {
    check_rgb_to_yuv_alpha_premultiply(
        depth,
        PixelFormat::Yuv420,
        rgb::Format::Rgba,
        image_premul,
        ChromaDownsampling::SharpYuv,
    )
}

#[test]
fn convert_to_yuv_unsupported_matrix() -> AvifResult<()> {
    let make_rgb = |depth: u8| -> AvifResult<rgb::Image> {
        let mut rgb = rgb::Image {
            width: 2,
            height: 2,
            depth,
            format: rgb::Format::Rgba,
            ..Default::default()
        };
        rgb.allocate()?;
        Ok(rgb)
    };

    let make_yuv = |depth: u8, yuv_range: YuvRange, mc: MatrixCoefficients| image::Image {
        width: 2,
        height: 2,
        depth,
        yuv_format: PixelFormat::Yuv444,
        yuv_range,
        matrix_coefficients: mc,
        ..Default::default()
    };

    let rgb8 = make_rgb(8)?;
    for mc in [
        MatrixCoefficients::Reserved,
        MatrixCoefficients::Bt2020Cl,
        MatrixCoefficients::Smpte2085,
        MatrixCoefficients::ChromaDerivedCl,
        MatrixCoefficients::Ictcp,
    ] {
        for range in [YuvRange::Full, YuvRange::Limited] {
            let mut yuv = make_yuv(8, range, mc);
            assert_eq!(
                rgb8.convert_to_yuv(&mut yuv),
                Err(AvifError::NotImplemented)
            );
        }
    }

    let mut yuv_ycgco_limited = make_yuv(8, YuvRange::Limited, MatrixCoefficients::Ycgco);
    assert_eq!(
        rgb8.convert_to_yuv(&mut yuv_ycgco_limited),
        Err(AvifError::NotImplemented)
    );

    let mut yuv_re_limited = make_yuv(10, YuvRange::Limited, MatrixCoefficients::YcgcoRe);
    assert_eq!(
        rgb8.convert_to_yuv(&mut yuv_re_limited),
        Err(AvifError::NotImplemented)
    );

    for bad_yuv_depth in [8, 12] {
        let mut yuv_re_bad_depth =
            make_yuv(bad_yuv_depth, YuvRange::Full, MatrixCoefficients::YcgcoRe);
        assert_eq!(
            rgb8.convert_to_yuv(&mut yuv_re_bad_depth),
            Err(AvifError::NotImplemented)
        );
    }

    let mut yuv_ro_limited = make_yuv(10, YuvRange::Limited, MatrixCoefficients::YcgcoRo);
    assert_eq!(
        rgb8.convert_to_yuv(&mut yuv_ro_limited),
        Err(AvifError::NotImplemented)
    );

    let mut yuv_ro_bad_depth = make_yuv(10, YuvRange::Full, MatrixCoefficients::YcgcoRo);
    assert_eq!(
        rgb8.convert_to_yuv(&mut yuv_ro_bad_depth),
        Err(AvifError::NotImplemented)
    );

    Ok(())
}
