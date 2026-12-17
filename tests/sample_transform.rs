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

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]
#![cfg(feature = "png")]
#![cfg(feature = "encoder")]

mod utils;
use crabby_avif::encoder::Recipe;
use crabby_avif::image::*;
use crabby_avif::utils::reader::png::PngReader;
use crabby_avif::utils::reader::Config;
use crabby_avif::utils::reader::Reader;
use crabby_avif::*;
use test_case::test_matrix;
use utils::*;

#[test_matrix(
    [Recipe::BitDepthExtension8b8b, Recipe::BitDepthExtension12b4b, Recipe::BitDepthExtension12b8bOverlap4b]
)]
fn lossless_sample_transform_roundtrip(recipe: Recipe) -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    if recipe == Recipe::BitDepthExtension12b8bOverlap4b && !HAS_DECODER {
        // This recipe decodes the primary image item at encoding.
        return Ok(());
    }
    let input_file = get_test_file("weld_16bit.png");
    let (image, _, _) = PngReader::create(&input_file)?.read_frame(&Config {
        yuv_format: Some(PixelFormat::Yuv444),
        matrix_coefficients: Some(MatrixCoefficients::Identity),
        allow_sample_transform: true,
        ..Default::default()
    })?;
    assert_eq!(image.depth, 16);

    let settings = encoder::Settings {
        speed: Some(10),
        mutable: encoder::MutableSettings {
            quality: 100.0,
            ..Default::default()
        },
        recipe,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&image)?;
    let edata = encoder.finish()?;
    assert!(!edata.is_empty());

    if !HAS_DECODER {
        return Ok(());
    }

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(edata.clone());
    decoder.settings.allow_sample_transform = true;
    assert!(decoder.parse().is_ok());
    assert!(decoder.next_image().is_ok());
    let decoded_image = decoder.image().unwrap();
    assert!(are_images_equal(&image, decoded_image)?);
    Ok(())
}

#[test_matrix(
    [8, 10, 12, 16],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444, PixelFormat::Yuv400],
    [YuvRange::Limited, YuvRange::Full],
    [false, true]
)]
fn recipe_auto(
    depth: u8,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    alpha: bool,
) -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    let input_image = generate_gradient_image(64, 64, depth, yuv_format, yuv_range, alpha)?;
    let settings = encoder::Settings {
        speed: Some(10),
        recipe: Recipe::Auto,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&input_image)?;
    let edata = encoder.finish()?;

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(edata);
    decoder.settings.allow_sample_transform = true;
    assert_eq!(decoder.parse(), Ok(()));

    if !HAS_DECODER {
        return Ok(());
    }
    assert_eq!(decoder.next_image(), Ok(()));
    assert!(psnr(decoder.image().unwrap(), &input_image)? >= 30.0);
    Ok(())
}

#[test_matrix(
    [Recipe::BitDepthExtension8b8b, Recipe::BitDepthExtension12b4b, Recipe::BitDepthExtension12b8bOverlap4b],
    [YuvRange::Limited, YuvRange::Full],
    [false, true]
)]
fn lossless_sample_transform_yuv_range(
    recipe: Recipe,
    yuv_range: YuvRange,
    alpha: bool,
) -> AvifResult<()> {
    if !HAS_ENCODER || !HAS_DECODER {
        return Ok(());
    }
    let image = generate_gradient_image(64, 64, 16, PixelFormat::Yuv444, yuv_range, alpha)?;
    let settings = encoder::Settings {
        speed: Some(10),
        mutable: encoder::MutableSettings {
            quality: 100.0,
            quality_alpha: 100.0,
            ..Default::default()
        },
        recipe,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&image)?;
    let edata = encoder.finish()?;

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(edata);
    decoder.settings.allow_sample_transform = true;
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.next_image(), Ok(()));
    // The samples computed by sample transforms are only clamped to the range allowed by the bit
    // depth, regardless of the YUV range. The encoding is lossless so the images must be equal.
    assert!(are_images_equal(&image, decoder.image().unwrap())?);
    Ok(())
}

#[test_matrix(
    [
        Recipe::BitDepthExtension8b8b,
        Recipe::BitDepthExtension12b4b,
        Recipe::BitDepthExtension12b8bOverlap4b,
    ],
    [false, true]
)]
fn sample_transform_exif_xmp(recipe: Recipe, allow_sample_transform: bool) -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    if recipe == Recipe::BitDepthExtension12b8bOverlap4b && !HAS_DECODER {
        return Ok(());
    }
    let mut input_image =
        generate_gradient_image(16, 16, 16, PixelFormat::Yuv444, YuvRange::Full, false)?;
    // Minimal valid little-endian TIFF header with an empty 0th IFD at offset 8.
    input_image.exif = b"II*\0\x08\0\0\0\0\0\0\0\0\0".to_vec();
    input_image.xmp = b"<x:xmpmeta>test</x:xmpmeta>".to_vec();

    let settings = encoder::Settings {
        speed: Some(10),
        recipe,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&input_image)?;
    let encoded = encoder.finish()?;

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(encoded);
    decoder.settings.allow_sample_transform = allow_sample_transform;
    assert_eq!(decoder.parse(), Ok(()));
    let decoded = decoder.image().unwrap();
    assert_eq!(decoded.exif, input_image.exif);
    assert_eq!(decoded.xmp, input_image.xmp);
    Ok(())
}

#[test]
fn sample_transform_reserved_token_ignored() -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    let input_image =
        generate_gradient_image(4, 4, 16, PixelFormat::Yuv444, YuvRange::Full, false)?;
    let settings = encoder::Settings {
        speed: Some(10),
        recipe: Recipe::BitDepthExtension8b8b,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&input_image)?;
    let encoded = encoder.finish()?;

    // BitDepthExtension8b8b 'sato' payload: version=0, reserved=0, bit_depth=2 (32-bit),
    // 5 tokens: Constant(256), ImageItem(1), Product(130), ImageItem(2), Or(133).
    let sato_payload = [0x02, 5, 0, 0, 0, 1, 0, 1, 130, 2, 133];
    let offset = encoded
        .windows(sato_payload.len())
        .position(|w| w == sato_payload)
        .expect("sato payload not found");

    for reserved_token in [33u8, 68, 138, 255] {
        let mut patched = encoded.clone();
        patched[offset + sato_payload.len() - 1] = reserved_token;
        let mut decoder = decoder::Decoder::default();
        decoder.set_io_vec(patched);
        decoder.settings.allow_sample_transform = true;
        assert_eq!(decoder.parse(), Ok(()), "token={reserved_token}");
        // The 'sato' item is ignored and decoding falls back to the 8-bit primary item in 'altr'.
        assert_eq!(decoder.image().unwrap().depth, 8, "token={reserved_token}");
    }
    Ok(())
}
