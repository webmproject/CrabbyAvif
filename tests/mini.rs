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
#![cfg(feature = "encoder")]

use crabby_avif::decoder::{CompressionFormat, ImageContentType};
use crabby_avif::gainmap::{GainMap, GainMapMetadata};
use crabby_avif::image::*;
use crabby_avif::utils::{Fraction, UFraction};
use crabby_avif::*;

mod utils;
use utils::*;

use test_case::test_matrix;

#[test_matrix(
    [8, 10, 12],
    [PixelFormat::Yuv420, PixelFormat::Yuv422, PixelFormat::Yuv444, PixelFormat::Yuv400],
    [YuvRange::Limited, YuvRange::Full],
    [false, true],
    // No gain map, a gain map smaller than the main image, or a gain map with the same dimensions
    // as the main image (gainmap_dimension_same_as_main_item_flag).
    [None, Some((6, 17)), Some((100, 200))]
)]
fn encode_decode_av1(
    depth: u8,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    alpha: bool,
    gainmap_dimensions: Option<(u32, u32)>,
) -> AvifResult<()> {
    encode_decode(
        CodecChoice::Aom,
        depth,
        yuv_format,
        yuv_range,
        alpha,
        gainmap_dimensions,
        "avif",
        CompressionFormat::Avif,
    )
}

#[cfg(feature = "avm")]
#[test_matrix(
    [8, 10],
    [PixelFormat::Yuv420],
    [YuvRange::Full],
    [false, true],
    [None]
)]
fn encode_decode_av2(
    depth: u8,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    alpha: bool,
    gainmap_dimensions: Option<(u32, u32)>,
) -> AvifResult<()> {
    encode_decode(
        CodecChoice::Avm,
        depth,
        yuv_format,
        yuv_range,
        alpha,
        gainmap_dimensions,
        "av2f",
        CompressionFormat::Avif2,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_decode(
    codec: CodecChoice,
    depth: u8,
    yuv_format: PixelFormat,
    yuv_range: YuvRange,
    alpha: bool,
    gainmap_dimensions: Option<(u32, u32)>,
    expected_minor_version: &str,
    expected_format: CompressionFormat,
) -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    let mut input_image = generate_gradient_image(100, 200, depth, yuv_format, yuv_range, alpha)?;
    let input_gainmap = if let Some((gainmap_width, gainmap_height)) = gainmap_dimensions {
        input_image.transfer_characteristics = TransferCharacteristics::Srgb;
        input_image.clli = Some(ContentLightLevelInformation {
            max_cll: 2,
            max_pall: 1,
        });
        Some(GainMap {
            image: generate_gradient_image(
                gainmap_width,
                gainmap_height,
                8,
                PixelFormat::Yuv420,
                YuvRange::Full,
                false,
            )?,
            alt_plane_count: 3,
            alt_matrix_coefficients: MatrixCoefficients::Smpte2085,
            alt_clli: ContentLightLevelInformation {
                max_cll: 10,
                max_pall: 5,
            },
            alt_plane_depth: 10,
            alt_color_primaries: ColorPrimaries::Bt2020,
            alt_transfer_characteristics: TransferCharacteristics::Pq,
            metadata: GainMapMetadata {
                use_base_color_space: true,
                base_hdr_headroom: UFraction(0, 1),
                alternate_hdr_headroom: UFraction(6, 2),
                base_offset: [Fraction(0, 1000), Fraction(10, 1000), Fraction(20, 1000)],
                alternate_offset: [Fraction(0, 1000), Fraction(20, 1000), Fraction(40, 1000)],
                gamma: [UFraction(1, 1), UFraction(1, 2), UFraction(1, 3)],
                min: [Fraction(-1, 1), Fraction(-1, 2), Fraction(-1, 3)],
                max: [Fraction(11, 1), Fraction(12, 2), Fraction(13, 3)],
            },
            ..Default::default()
        })
    } else {
        None
    };

    let settings = encoder::Settings {
        codec_choice: codec,
        speed: Some(10),
        header_format: HeaderFormat::Mini,
        mutable: encoder::MutableSettings {
            quality: 90.0,
            quality_gainmap: 90.0,
            quality_alpha: 90.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    if let Some(input_gainmap) = &input_gainmap {
        encoder.add_image_gainmap(&input_image, input_gainmap)?;
    } else {
        encoder.add_image(&input_image)?;
    };
    let edata = encoder.finish()?;
    assert!(!edata.is_empty());
    // Make sure a MinimizedImageBox was written and not just a regular MetaBox.
    assert_eq!(str::from_utf8(&edata.as_slice()[4..8]).unwrap(), "ftyp");
    assert_eq!(str::from_utf8(&edata.as_slice()[8..12]).unwrap(), "mif3");
    assert_eq!(
        str::from_utf8(&edata.as_slice()[12..16]).unwrap(),
        expected_minor_version
    );

    let mut decoder = decoder::Decoder::default();
    decoder.settings.image_content_to_decode = ImageContentType::All;
    decoder.set_io_vec(edata);
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.compression_format(), expected_format);
    assert_eq!(decoder.image_count(), 1);

    let image = decoder.image().expect("image was none");
    assert_eq!(image.alpha_present, alpha);
    assert!(!image.image_sequence_track_present);
    assert_eq!(image.width, input_image.width);
    assert_eq!(image.height, input_image.height);
    assert_eq!(image.depth, depth);
    assert_eq!(image.yuv_format, yuv_format);
    assert_eq!(image.yuv_range, yuv_range);
    assert_eq!(image.pasp, input_image.pasp);
    assert_eq!(image.clli, input_image.clli);

    if let Some(input_gainmap) = &input_gainmap {
        assert!(decoder.gainmap_present());
        let gainmap = decoder.gainmap();
        assert_eq!(gainmap.image.width, input_gainmap.image.width);
        assert_eq!(gainmap.image.height, input_gainmap.image.height);
        assert_eq!(gainmap.image.depth, input_gainmap.image.depth);
        assert_eq!(gainmap.image.yuv_format, input_gainmap.image.yuv_format);
        assert_eq!(gainmap.image.yuv_range, input_gainmap.image.yuv_range);
    };

    if !HAS_DECODER {
        return Ok(());
    }
    assert!(decoder.next_image().is_ok());
    let image = decoder.image().expect("image was none");
    assert!(psnr(image, &input_image)? >= 50.0);
    if let Some(input_gainmap) = &input_gainmap {
        assert!(psnr(&decoder.gainmap().image, &input_gainmap.image)? >= 48.1);
    };
    Ok(())
}

#[cfg(feature = "avm")]
#[test_matrix([ChromaSamplePosition::Vertical, ChromaSamplePosition::Colocated])]
fn encode_decode_av2_chroma_sample_position(csp: ChromaSamplePosition) -> AvifResult<()> {
    // 4:2:0 AV2 mini images with Vertical or Colocated chroma sample position must signal
    // AV2E_SET_CHROMA_SAMPLE_POSITION so av2C matches the mini header.
    if !HAS_ENCODER || !HAS_DECODER {
        return Ok(());
    }
    let mut input_image =
        generate_gradient_image(16, 16, 8, PixelFormat::Yuv420, YuvRange::Full, false)?;
    input_image.chroma_sample_position = csp;
    let settings = encoder::Settings {
        codec_choice: CodecChoice::Avm,
        speed: Some(9),
        header_format: HeaderFormat::Mini,
        mutable: encoder::MutableSettings {
            quality: 90.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&input_image)?;
    let edata = encoder.finish()?;
    assert_eq!(str::from_utf8(&edata.as_slice()[8..12]).unwrap(), "mif3");
    assert_eq!(str::from_utf8(&edata.as_slice()[12..16]).unwrap(), "av2f");

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(edata);
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.image().unwrap().chroma_sample_position, csp);
    assert_eq!(decoder.next_image(), Ok(()));
    assert_eq!(decoder.image().unwrap().chroma_sample_position, csp);
    Ok(())
}

#[test]
fn encode_decode_exif() -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    let mut input_image =
        generate_gradient_image(16, 16, 8, PixelFormat::Yuv420, YuvRange::Full, false)?;
    // The TIFF header must be at offset 0 for the Exif metadata to be stored in a
    // MinimizedImageBox.
    input_image.exif = vec![
        b'I', b'I', 42, 0, // Little endian TIFF header
        8, 0, 0, 0, // Offset to the 0th IFD
        0, 0, // Number of directory entries
        0, 0, 0, 0, // Offset to the next IFD
    ];

    let settings = encoder::Settings {
        speed: Some(10),
        header_format: HeaderFormat::Mini,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&input_image)?;
    let edata = encoder.finish()?;
    // Make sure a MinimizedImageBox was written and not just a regular MetaBox.
    assert_eq!(str::from_utf8(&edata.as_slice()[8..12]).unwrap(), "mif3");

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(edata);
    assert_eq!(decoder.parse(), Ok(()));
    let image = decoder.image().expect("image was none");
    assert_eq!(image.exif, input_image.exif);
    Ok(())
}

fn encode_decode_mini_gainmap_oriented(
    irot_angle: Option<u8>,
    imir_axis: Option<u8>,
    expected_irot_angle: Option<u8>,
    expected_imir_axis: Option<u8>,
) -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    let mut input_image =
        generate_gradient_image(8, 10, 10, PixelFormat::Yuv420, YuvRange::Full, false)?;
    input_image.irot_angle = irot_angle;
    input_image.imir_axis = imir_axis;
    let input_gainmap = GainMap {
        image: generate_gradient_image(4, 5, 8, PixelFormat::Yuv420, YuvRange::Full, false)?,
        alt_plane_count: 3,
        alt_matrix_coefficients: MatrixCoefficients::Bt601,
        alt_plane_depth: 10,
        alt_color_primaries: ColorPrimaries::Bt2020,
        alt_transfer_characteristics: TransferCharacteristics::Pq,
        metadata: GainMapMetadata {
            use_base_color_space: true,
            base_hdr_headroom: UFraction(0, 1),
            alternate_hdr_headroom: UFraction(6, 2),
            base_offset: [Fraction(0, 1000), Fraction(10, 1000), Fraction(20, 1000)],
            alternate_offset: [Fraction(0, 1000), Fraction(20, 1000), Fraction(40, 1000)],
            gamma: [UFraction(1, 1), UFraction(1, 2), UFraction(1, 3)],
            min: [Fraction(-1, 1), Fraction(-1, 2), Fraction(-1, 3)],
            max: [Fraction(11, 1), Fraction(12, 2), Fraction(13, 3)],
        },
        ..Default::default()
    };

    let settings = encoder::Settings {
        speed: Some(10),
        header_format: HeaderFormat::Mini,
        mutable: encoder::MutableSettings {
            quality: 90.0,
            quality_gainmap: 90.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image_gainmap(&input_image, &input_gainmap)?;
    let edata = encoder.finish()?;
    assert_eq!(str::from_utf8(&edata.as_slice()[8..12]).unwrap(), "mif3");

    let mut decoder = decoder::Decoder::default();
    decoder.settings.image_content_to_decode = ImageContentType::All;
    decoder.set_io_vec(edata);
    assert_eq!(decoder.parse(), Ok(()));
    assert!(decoder.gainmap_present());
    let image = decoder.image().expect("image was none");
    assert_eq!(image.width, 8);
    assert_eq!(image.height, 10);
    assert_eq!(image.irot_angle, expected_irot_angle);
    assert_eq!(image.imir_axis, expected_imir_axis);
    if HAS_DECODER {
        assert_eq!(decoder.next_image(), Ok(()));
    }
    Ok(())
}

#[test]
fn encode_decode_gainmap_orientations_3_4() -> AvifResult<()> {
    // Exif orientation 3 (180-degree rotation).
    encode_decode_mini_gainmap_oriented(Some(2), None, Some(2), None)?;
    // Exif orientation 4 (vertical flip).
    encode_decode_mini_gainmap_oriented(None, Some(0), None, Some(0))?;
    Ok(())
}

#[test]
fn encode_decode_gainmap_orientations_5_to_8() -> AvifResult<()> {
    // Exif orientation 5 (90 CCW + flip top-to-bottom).
    encode_decode_mini_gainmap_oriented(Some(1), Some(0), Some(1), Some(0))?;
    // Exif orientation 6 (270 CCW).
    encode_decode_mini_gainmap_oriented(Some(3), None, Some(3), None)?;
    // Exif orientation 7 (90 CCW + flip left-to-right).
    encode_decode_mini_gainmap_oriented(Some(1), Some(1), Some(1), Some(1))?;
    // Exif orientation 8 (90 CCW).
    encode_decode_mini_gainmap_oriented(Some(1), None, Some(1), None)?;
    Ok(())
}

#[test_matrix(
    [
        (ColorPrimaries::Bt2020, TransferCharacteristics::Pq, MatrixCoefficients::Unspecified),
        (ColorPrimaries::Bt2020, TransferCharacteristics::Pq, MatrixCoefficients::Bt2020Ncl),
        (ColorPrimaries::Bt709, TransferCharacteristics::Srgb, MatrixCoefficients::Bt601),
    ]
)]
fn encode_decode_monochrome_explicit_cicp(
    (color_primaries, transfer_characteristics, matrix_coefficients): (
        ColorPrimaries,
        TransferCharacteristics,
        MatrixCoefficients,
    ),
) -> AvifResult<()> {
    if !HAS_ENCODER {
        return Ok(());
    }
    let mut input_image =
        generate_gradient_image(16, 16, 8, PixelFormat::Yuv400, YuvRange::Full, false)?;
    input_image.color_primaries = color_primaries;
    input_image.transfer_characteristics = transfer_characteristics;
    input_image.matrix_coefficients = matrix_coefficients;

    let settings = encoder::Settings {
        speed: Some(10),
        header_format: HeaderFormat::Mini,
        ..Default::default()
    };
    let mut encoder = encoder::Encoder::create_with_settings(&settings)?;
    encoder.add_image(&input_image)?;
    let edata = encoder.finish()?;
    assert_eq!(str::from_utf8(&edata.as_slice()[8..12]).unwrap(), "mif3");

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(edata);
    assert_eq!(decoder.parse(), Ok(()));
    let image = decoder.image().expect("image was none");
    assert_eq!(image.yuv_format, PixelFormat::Yuv400);
    assert_eq!(image.color_primaries, color_primaries);
    assert_eq!(image.transfer_characteristics, transfer_characteristics);
    assert_eq!(image.matrix_coefficients, matrix_coefficients);
    Ok(())
}
