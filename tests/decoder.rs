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

use crabby_avif::decoder::CompressionFormat;
use crabby_avif::decoder::ImageContentType;
use crabby_avif::image::*;
use crabby_avif::reformat::rgb;
use crabby_avif::utils::clap::CropRect;
use crabby_avif::*;

mod utils;
use utils::*;

use std::cell::RefCell;
use std::rc::Rc;
use test_case::test_case;
use test_case::test_matrix;

// The decoding tests run with both dav1d and the native AV1 decoder (only
// available with the native_av1 feature). Falls back to the default decoder if
// dav1d is not available (for example on Android, which uses MediaCodec).
const DAV1D: CodecChoice =
    if cfg!(feature = "dav1d") { CodecChoice::Dav1d } else { CodecChoice::Auto };
#[cfg(feature = "native_av1")]
const NATIVE: CodecChoice = CodecChoice::Native;
// Placeholder that is never used for decoding: the tests return early for
// NATIVE when the native AV1 decoder is not available. It must differ from
// DAV1D so that the DAV1D test cases are not skipped as well.
#[cfg(not(feature = "native_av1"))]
const NATIVE: CodecChoice = CodecChoice::Aom;

fn decoder_with_codec(codec: CodecChoice) -> decoder::Decoder {
    let mut decoder = decoder::Decoder::default();
    decoder.settings.codec_choice = codec;
    decoder
}

fn get_decoder_with_codec(filename: &str, codec: CodecChoice) -> decoder::Decoder {
    let mut decoder = get_decoder(filename);
    decoder.settings.codec_choice = codec;
    decoder
}

// Returns true if the given codec is not available, in which case parameterized tests return early.
// Without this, DAV1D would fall back to another decoder and duplicate the test case of that
// decoder.
fn codec_unavailable(codec: CodecChoice) -> bool {
    (!cfg!(feature = "dav1d") && codec == DAV1D)
        || (!cfg!(feature = "native_av1") && codec == NATIVE)
}

macro_rules! pixel_eq {
    ($a:expr, $b:expr) => {
        assert!((i32::from($a) - i32::from($b)).abs() <= 3);
    };
}

// From avifalphanoispetest.cc
#[test_matrix([DAV1D, NATIVE])]
fn alpha_no_ispe(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    // See https://github.com/AOMediaCodec/libavif/pull/745.
    let mut decoder = get_decoder_with_codec("alpha_noispe.avif", codec);
    // By default, non-strict files are refused.
    assert!(matches!(
        decoder.settings.strictness,
        decoder::Strictness::All
    ));
    let res = decoder.parse();
    assert!(matches!(res, Err(AvifError::BmffParseFailed(_))));
    // Allow this kind of file specifically.
    decoder.settings.strictness =
        decoder::Strictness::SpecificExclude(vec![decoder::StrictnessFlag::AlphaIspeRequired]);
    let res = decoder.parse();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(!image.image_sequence_track_present);
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    let alpha_plane = image.plane_data(Plane::A);
    assert!(alpha_plane.is_some());
    assert!(alpha_plane.unwrap().row_bytes > 0);
}

#[test_matrix([DAV1D, NATIVE])]
fn alpha_premultiplied(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("alpha_premultiplied.avif", codec);
    let res = decoder.parse();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(image.alpha_premultiplied);
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(image.alpha_premultiplied);
    let alpha_plane = image.plane_data(Plane::A);
    assert!(alpha_plane.is_some());
    assert!(alpha_plane.unwrap().row_bytes > 0);
}

// From avifanimationtest.cc
// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test_case("colors-animated-8bpc.avif")]
#[test_case("colors-animated-8bpc-audio.avif")]
fn animated_image(filename: &str) {
    let mut decoder = get_decoder_with_codec(filename, DAV1D);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(!image.alpha_present);
    assert!(image.image_sequence_track_present);
    assert_eq!(decoder.image_count(), 5);
    assert_eq!(decoder.repetition_count(), RepetitionCount::Finite(0));
    for i in 0..5 {
        assert_eq!(decoder.nearest_keyframe(i), 0);
    }
    if !HAS_DECODER {
        return;
    }
    for _ in 0..5 {
        assert!(decoder.next_image().is_ok());
    }
}

// From avifanimationtest.cc
#[test_matrix(["colors-animated-8bpc.avif", "colors-animated-8bpc-audio.avif"], [DAV1D, NATIVE])]
fn animated_image_with_source_set_to_primary_item(filename: &str, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.source = decoder::Source::PrimaryItem;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(!image.alpha_present);
    // This will be reported as true irrespective of the preferred source.
    assert!(image.image_sequence_track_present);
    // imageCount is expected to be 1 because we are using primary item as the
    // preferred source.
    assert_eq!(decoder.image_count(), 1);
    assert_eq!(decoder.repetition_count(), RepetitionCount::Finite(0));
    if !HAS_DECODER {
        return;
    }
    // Get the first (and only) image.
    assert!(decoder.next_image().is_ok());
    // Subsequent calls should not return anything since there is only one
    // image in the preferred source.
    assert!(decoder.next_image().is_err());
}

// From avifanimationtest.cc
// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test]
fn animated_image_with_alpha_and_metadata() {
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc-alpha-exif-xmp.avif", DAV1D);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(image.image_sequence_track_present);
    assert_eq!(decoder.image_count(), 5);
    assert_eq!(decoder.repetition_count(), RepetitionCount::Infinite);
    assert_eq!(image.exif.len(), 1126);
    assert_eq!(image.xmp.len(), 3898);
    if !HAS_DECODER {
        return;
    }
    for _ in 0..5 {
        assert!(decoder.next_image().is_ok());
    }
}

// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test]
fn animated_image_with_depth_and_metadata() {
    // Depth map data is not supported and should be ignored.
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc-depth-exif-xmp.avif", DAV1D);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(!image.alpha_present);
    assert!(image.image_sequence_track_present);
    assert_eq!(decoder.image_count(), 5);
    assert_eq!(decoder.repetition_count(), RepetitionCount::Infinite);
    assert_eq!(image.exif.len(), 1126);
    assert_eq!(image.xmp.len(), 3898);
    if !HAS_DECODER {
        return;
    }
    for _ in 0..5 {
        assert!(decoder.next_image().is_ok());
    }
}

#[test_matrix([DAV1D, NATIVE])]
fn animated_image_with_depth_and_metadata_source_set_to_primary_item(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    // Depth map data is not supported and should be ignored.
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc-depth-exif-xmp.avif", codec);
    decoder.settings.source = decoder::Source::PrimaryItem;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(!image.alpha_present);
    // This will be reported as true irrespective of the preferred source.
    assert!(image.image_sequence_track_present);
    // imageCount is expected to be 1 because we are using primary item as the
    // preferred source.
    assert_eq!(decoder.image_count(), 1);
    assert_eq!(decoder.repetition_count(), RepetitionCount::Finite(0));
    if !HAS_DECODER {
        return;
    }
    // Get the first (and only) image.
    assert!(decoder.next_image().is_ok());
    // Subsequent calls should not return anything since there is only one
    // image in the preferred source.
    assert!(decoder.next_image().is_err());
}

// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test]
fn animated_image_seeking() {
    let mut decoder = get_decoder_with_codec("anim.avif", DAV1D);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(!image.alpha_present);
    assert!(image.image_sequence_track_present);
    assert_eq!(decoder.image_count(), 150);
    assert_eq!(decoder.repetition_count(), RepetitionCount::Infinite);
    if !HAS_DECODER {
        return;
    }
    assert!(decoder.nth_image(150).is_err());

    assert!(decoder.next_image().is_ok());
    assert!(decoder.next_image().is_ok());

    assert!(decoder.nth_image(0).is_ok());
    let res = decoder.nth_image(1);
    assert!(res.is_ok());
}

// From avifkeyframetest.cc
#[test]
fn keyframes() {
    let mut decoder = get_decoder("colors-animated-12bpc-keyframes-0-2-3.avif");
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(image.image_sequence_track_present);
    assert_eq!(decoder.image_count(), 5);

    // First frame is always a keyframe.
    assert!(decoder.is_keyframe(0));
    assert_eq!(decoder.nearest_keyframe(0), 0);

    assert!(!decoder.is_keyframe(1));
    assert_eq!(decoder.nearest_keyframe(1), 0);

    assert!(decoder.is_keyframe(2));
    assert_eq!(decoder.nearest_keyframe(2), 2);

    assert!(decoder.is_keyframe(3));
    assert_eq!(decoder.nearest_keyframe(3), 3);

    assert!(!decoder.is_keyframe(4));
    assert_eq!(decoder.nearest_keyframe(4), 3);

    // Not an existing frame.
    assert!(!decoder.is_keyframe(15));
    assert_eq!(decoder.nearest_keyframe(15), 3);
}

#[test]
fn animated_image_with_unsupported_hdlr() {
    // The handler in meta box is valid. So this should parse successfully when source is set to
    // primary item.
    let mut decoder = get_decoder("colors-animated-8bpc-unsupported-hdlr-moov.avif");
    decoder.settings.source = decoder::Source::PrimaryItem;
    let res = decoder.parse();
    assert!(res.is_ok());

    // The handler in moov box is invalid. So this should fail to parse when source is set to
    // tracks.
    let mut decoder = get_decoder("colors-animated-8bpc-unsupported-hdlr-moov.avif");
    decoder.settings.source = decoder::Source::Tracks;
    let res = decoder.parse();
    assert!(res.is_err());

    // The handler in meta box is invalid. So this should fail to parse irrespective of which
    // source is requested.
    for source in [decoder::Source::PrimaryItem, decoder::Source::Tracks] {
        let mut decoder = get_decoder("colors-animated-8bpc-unsupported-hdlr-meta.avif");
        decoder.settings.source = source;
        let res = decoder.parse();
        assert!(res.is_err());
    }
}

// From avifdecodetest.cc
#[test_matrix([DAV1D, NATIVE])]
fn color_grid_alpha_no_grid(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    // Test case from https://github.com/AOMediaCodec/libavif/issues/1203.
    let mut decoder = get_decoder_with_codec("color_grid_alpha_nogrid.avif", codec);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(!image.image_sequence_track_present);
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    let alpha_plane = image.plane_data(Plane::A);
    assert!(alpha_plane.is_some());
    assert!(alpha_plane.unwrap().row_bytes > 0);
}

#[test_matrix(
    [
        "paris_icc_exif_xmp.avif",
        "sofa_grid1x5_420.avif",
        "color_grid_alpha_nogrid.avif",
        "seine_sdr_gainmap_srgb.avif"
    ],
    [DAV1D, NATIVE]
)]
fn image_content_to_decode_none(filename: &str, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.image_content_to_decode = ImageContentType::None;
    assert!(decoder.parse().is_ok());
    assert!(decoder.next_image().is_err());
}

#[test_matrix(
    [
        "draw_points_idat.avif",
        "draw_points_idat_metasize0.avif",
        "draw_points_idat_progressive.avif",
        "draw_points_idat_progressive_metasize0.avif"
    ],
    [DAV1D, NATIVE]
)]
fn idat(filename: &str, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    assert!(decoder.parse().is_ok());
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert_eq!(res, Ok(()));
}

// From avifprogressivetest.cc
// The native AV1 decoder does not support progressive (layered) images, so this test only runs with
// dav1d.
#[test_case("progressive_dimension_change.avif", 2, 256, 256; "progressive_dimension_change")]
#[test_case("progressive_layered_grid.avif", 2, 512, 256; "progressive_layered_grid")]
#[test_case("progressive_quality_change.avif", 2, 256, 256; "progressive_quality_change")]
#[test_case("progressive_same_layers.avif", 4, 256, 256; "progressive_same_layers")]
#[test_case("tiger_3layer_1res.avif", 3, 1216, 832; "tiger_3layer_1res")]
#[test_case("tiger_3layer_3res.avif", 3, 1216, 832; "tiger_3layer_3res")]
fn progressive(filename: &str, layer_count: u32, width: u32, height: u32) {
    let mut filename_with_prefix = String::from("progressive/");
    filename_with_prefix.push_str(filename);
    let mut decoder = get_decoder_with_codec(&filename_with_prefix, DAV1D);

    decoder.settings.allow_progressive = false;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(matches!(
        image.progressive_state,
        decoder::ProgressiveState::Available
    ));

    decoder.settings.allow_progressive = true;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert!(matches!(
        image.progressive_state,
        decoder::ProgressiveState::Active
    ));
    assert_eq!(image.width, width);
    assert_eq!(image.height, height);
    assert_eq!(decoder.image_count(), layer_count);
    // Progressive decoding is not supported on Android.
    if !HAS_NON_ANDROID_DECODER {
        return;
    }
    for _i in 0..decoder.image_count() {
        let res = decoder.next_image();
        assert!(res.is_ok());
        let image = decoder.image().expect("image was none");
        assert_eq!(image.width, width);
        assert_eq!(image.height, height);
    }
}

#[test]
fn decoder_parse_exif_non_zero_tiff_offset() {
    let mut decoder = get_decoder("paris_exif_non_zero_tiff_offset.avif");

    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");

    assert_eq!(image.exif.len(), 1129);
    assert_eq!(image.exif[0], 0);
    assert_eq!(image.exif[1], 0);
    assert_eq!(image.exif[2], 0);
    assert_eq!(image.exif[3], 73);
    assert_eq!(image.exif[4], 73);
    assert_eq!(image.exif[5], 42);
    assert_eq!(image.exif[6], 0);
}

// From avifmetadatatest.cc
#[test]
fn decoder_parse_icc_exif_xmp() {
    // Test case from https://github.com/AOMediaCodec/libavif/issues/1086.
    let mut decoder = get_decoder("paris_icc_exif_xmp.avif");

    decoder.settings.ignore_xmp = true;
    decoder.settings.ignore_exif = true;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");

    assert_eq!(image.icc.len(), 596);
    assert_eq!(image.icc[0], 0);
    assert_eq!(image.icc[1], 0);
    assert_eq!(image.icc[2], 2);
    assert_eq!(image.icc[3], 84);

    assert!(image.exif.is_empty());
    assert!(image.xmp.is_empty());

    decoder.settings.ignore_xmp = false;
    decoder.settings.ignore_exif = false;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");

    assert_eq!(image.exif.len(), 1126);
    assert_eq!(image.exif[0], 73);
    assert_eq!(image.exif[1], 73);
    assert_eq!(image.exif[2], 42);
    assert_eq!(image.exif[3], 0);

    assert_eq!(image.xmp.len(), 3898);
    assert_eq!(image.xmp[0], 60);
    assert_eq!(image.xmp[1], 63);
    assert_eq!(image.xmp[2], 120);
    assert_eq!(image.xmp[3], 112);
}

#[test_matrix([DAV1D, NATIVE])]
fn decode_gainmap(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let filename = "tmap_primary_item.avif";
    let mut decoder = get_decoder_with_codec(filename, codec);
    let res = decoder.parse();
    assert!(res.is_ok());
    // Gain map found but not decoded.
    assert!(decoder.gainmap_present());
    assert!(
        decoder.gainmap().metadata.base_hdr_headroom.0 != 0
            || decoder.gainmap().metadata.alternate_hdr_headroom.0 != 0
    );
    assert_eq!(decoder.gainmap().image.width, 0);

    // Decode again with image_content_to_decode = ImageContentType::All.
    decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.image_content_to_decode = ImageContentType::All;
    let res = decoder.parse();
    assert!(res.is_ok());
    // Gain map found and decoded.
    assert!(decoder.gainmap_present());
    assert!(
        decoder.gainmap().metadata.base_hdr_headroom.0 != 0
            || decoder.gainmap().metadata.alternate_hdr_headroom.0 != 0
    );
    assert_ne!(decoder.gainmap().image.width, 0);
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn color_grid_gainmap_different_grid(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("color_grid_gainmap_different_grid.avif", codec);
    decoder.settings.image_content_to_decode = ImageContentType::All;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    // Color+alpha: 4x3 grid of 128x200 tiles.
    assert_eq!(image.width, 128 * 4);
    assert_eq!(image.height, 200 * 3);
    assert_eq!(image.depth, 10);
    // Gain map: 2x2 grid of 64x80 tiles.
    assert!(decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.width, 64 * 2);
    assert_eq!(decoder.gainmap().image.height, 80 * 2);
    assert_eq!(decoder.gainmap().image.depth, 8);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.0, 6);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.1, 2);
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    assert!(decoder.gainmap().image.row_bytes[0] > 0);
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn color_grid_alpha_grid_gainmap_nogrid(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("color_grid_alpha_grid_gainmap_nogrid.avif", codec);
    decoder.settings.image_content_to_decode = ImageContentType::All;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    // Color+alpha: 4x3 grid of 128x200 tiles.
    assert_eq!(image.width, 128 * 4);
    assert_eq!(image.height, 200 * 3);
    assert_eq!(image.depth, 10);
    // Gain map: single image of size 64x80.
    assert!(decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.width, 64);
    assert_eq!(decoder.gainmap().image.height, 80);
    assert_eq!(decoder.gainmap().image.depth, 8);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.0, 6);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.1, 2);
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    assert!(decoder.gainmap().image.row_bytes[0] > 0);
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn color_nogrid_alpha_nogrid_gainmap_grid(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("color_nogrid_alpha_nogrid_gainmap_grid.avif", codec);
    decoder.settings.image_content_to_decode = ImageContentType::All;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    // Color+alpha: single image of size 128x200.
    assert_eq!(image.width, 128);
    assert_eq!(image.height, 200);
    assert_eq!(image.depth, 10);
    // Gain map: 2x2 grid of 64x80 tiles.
    assert!(decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.width, 64 * 2);
    assert_eq!(decoder.gainmap().image.height, 80 * 2);
    assert_eq!(decoder.gainmap().image.depth, 8);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.0, 6);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.1, 2);
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    assert!(decoder.gainmap().image.row_bytes[0] > 0);
}

// From aviftransformtest.cc
#[test_matrix([DAV1D, NATIVE])]
fn lenient_missing_alpha_transformative_properties(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder_ref = get_decoder_with_codec("abc_color_irot_alpha_irot.avif", codec);
    assert!(decoder_ref.parse().is_ok());
    let mut decoder = get_decoder_with_codec("abc_color_irot_alpha_NOirot.avif", codec);
    assert!(decoder.parse().is_ok());
    if HAS_DECODER {
        assert!(decoder_ref.next_image().is_ok());
        assert!(decoder.next_image().is_ok());
    }
    assert!(are_images_equal(decoder_ref.image().unwrap(), decoder.image().unwrap()).unwrap());
}

// From avifgainmaptest.cc
#[test]
fn gainmap_oriented() {
    let mut decoder = get_decoder("gainmap_oriented.avif");
    decoder.settings.image_content_to_decode = ImageContentType::All;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert_eq!(image.irot_angle, Some(1));
    assert_eq!(image.imir_axis, Some(0));
    assert!(decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.irot_angle, None);
    assert_eq!(decoder.gainmap().image.imir_axis, None);
}

#[test_matrix(
    [
        ("gainmap_oriented.avif", 34),
        ("color_grid_gainmap_different_grid.avif", 600)
    ],
    [ImageContentType::Color, ImageContentType::ColorAndAlpha, ImageContentType::GainMap, ImageContentType::ColorAndGainMap, ImageContentType::All],
    [DAV1D, NATIVE]
)]
fn decoded_row_count(
    filename_and_row_count: (&str, u32),
    image_content_to_decode: ImageContentType,
    codec: CodecChoice,
) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let filename = filename_and_row_count.0;
    let expected_row_count = filename_and_row_count.1;
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.image_content_to_decode = image_content_to_decode;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert!(decoder.gainmap_present());
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    assert_eq!(decoder.decoded_row_count(), expected_row_count);
}

// From avifgainmaptest.cc
// Tests files with gain maps that should be ignored by the decoder for various
// reasons.
#[test_matrix(
    [
        // File with unsupported version field.
        "unsupported_gainmap_version.avif",
        // File with unsupported minimum version field.
        "unsupported_gainmap_minimum_version.avif",
        // Missing 'tmap' brand in ftyp box.
        "seine_sdr_gainmap_notmapbrand.avif",
        // Gain map not present before the base image in 'altr' box.
        "seine_hdr_gainmap_wrongaltr.avif"
    ],
    [DAV1D, NATIVE]
)]
fn decode_unsupported_version(filename: &str, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    // Parse with various settings.
    let mut decoder = get_decoder_with_codec(filename, codec);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    // Gain map marked as not present.
    assert!(!decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.width, 0);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.0, 0);
    assert_eq!(decoder.gainmap().metadata.alternate_hdr_headroom.0, 0);

    // Decode again with image_content_to_decode = ImageContentType::All.
    decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.image_content_to_decode = ImageContentType::All;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    // Gain map marked as not present.
    assert!(!decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.width, 0);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.0, 0);
    assert_eq!(decoder.gainmap().metadata.alternate_hdr_headroom.0, 0);
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn decode_unsupported_writer_version_with_extra_bytes(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(
        "unsupported_gainmap_writer_version_with_extra_bytes.avif",
        codec,
    );
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    // Decodes successfully: there are extra bytes at the end of the gain map
    // metadata but that's expected as the writer_version field is higher
    // that supported.
    assert!(decoder.gainmap_present());
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.0, 6);
    assert_eq!(decoder.gainmap().metadata.base_hdr_headroom.1, 2);
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn decode_supported_writer_version_with_extra_bytes(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(
        "supported_gainmap_writer_version_with_extra_bytes.avif",
        codec,
    );
    let res = decoder.parse();
    // Fails to decode: there are extra bytes at the end of the gain map metadata
    // that shouldn't be there.
    assert!(matches!(res, Err(AvifError::InvalidToneMappedImage(_))));
}

// Callers bound memory allocations based on the base image dimensions, so gain
// maps that are larger than the base image in either dimension are ignored.
#[test_case("gainmap_larger_than_base_wider.avif", 16, 16)]
#[test_case("gainmap_larger_than_base_taller.avif", 16, 16)]
#[test_case("gainmap_larger_than_base_wider_and_taller.avif", 16, 16)]
#[test_case("gainmap_larger_than_base_grid.avif", 128, 64)]
fn decode_gainmap_larger_than_base(filename: &str, width: u32, height: u32) {
    for codec in [DAV1D, NATIVE] {
        if codec_unavailable(codec) {
            continue;
        }
        for image_content_to_decode in [
            ImageContentType::All,
            ImageContentType::ColorAndAlpha,
            ImageContentType::GainMap,
        ] {
            let decode_color = image_content_to_decode != ImageContentType::GainMap;
            let mut decoder = get_decoder_with_codec(filename, codec);
            decoder.settings.image_content_to_decode = image_content_to_decode;
            assert!(decoder.parse().is_ok());
            assert!(!decoder.gainmap_present());
            assert_eq!(decoder.gainmap().image.width, 0);
            assert_eq!(decoder.gainmap().image.height, 0);
            assert_eq!(decoder.gainmap().alt_plane_depth, 0);
            assert_eq!(decoder.gainmap().metadata.alternate_hdr_headroom.0, 0);
            let image = decoder.image().expect("image was none");
            assert_eq!(image.width, width);
            assert_eq!(image.height, height);
            if !HAS_DECODER {
                continue;
            }
            if decode_color {
                assert!(decoder.next_image().is_ok());
                assert!(!decoder.gainmap_present());
                assert_eq!(decoder.gainmap().image.width, 0);
                assert_eq!(decoder.gainmap().image.row_bytes[0], 0);
            } else {
                // There is nothing to decode since the gain map is ignored.
                assert!(matches!(decoder.next_image(), Err(AvifError::NoContent)));
            }
        }
    }
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn decode_ignore_gain_map_but_read_metadata(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("seine_sdr_gainmap_srgb.avif", codec);

    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    decoder.image().expect("image was none");
    // Gain map not decoded.
    assert!(decoder.gainmap_present());
    // ... but not decoded because enableDecodingGainMap is false by default.
    assert_eq!(decoder.gainmap().image.width, 0);
    assert_eq!(decoder.gainmap().image.row_bytes[0], 0);
    // Check that the gain map metadata WAS populated.
    assert_eq!(decoder.gainmap().metadata.alternate_hdr_headroom.0, 13);
    assert_eq!(decoder.gainmap().metadata.alternate_hdr_headroom.1, 10);
}

// From avifgainmaptest.cc
#[test_matrix([DAV1D, NATIVE])]
fn decode_ignore_color_and_alpha(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("seine_sdr_gainmap_srgb.avif", codec);
    decoder.settings.image_content_to_decode = ImageContentType::GainMap;

    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);

    let image = decoder.image().expect("image was none");
    // Main image metadata is available.
    assert_eq!(image.width, 400);
    // The gain map metadata is available.
    assert!(decoder.gainmap_present());
    assert_eq!(decoder.gainmap().image.width, 400);
    assert_eq!(decoder.gainmap().metadata.alternate_hdr_headroom.0, 13);

    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    let image = decoder.image().expect("image was none");
    assert!(res.is_ok());
    // Main image pixels are not available.
    assert_eq!(image.row_bytes[0], 0);
    // Gain map pixels are available.
    assert!(decoder.gainmap().image.row_bytes[0] > 0);
}

// From avifgainmaptest.cc
#[test_matrix(
    [
        "paris_icc_exif_xmp.avif",
        "sofa_grid1x5_420.avif",
        "color_grid_alpha_nogrid.avif",
        "seine_sdr_gainmap_srgb.avif"
    ],
    [DAV1D, NATIVE]
)]
fn decode_ignore_all(filename: &str, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    // Ignore both the main image and the gain map.
    decoder.settings.image_content_to_decode = ImageContentType::None;
    // But do read the gain map metadata

    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    // Main image metadata is available.
    assert!(image.width > 0);
    // But trying to access the next image should give an error because both
    // ignoreColorAndAlpha and enableDecodingGainMap are set.
    let res = decoder.next_image();
    assert!(res.is_err());
}

// From avifcllitest.cc
#[test_case("clli_0_0.avif", 0, 0; "clli_0_0")]
#[test_case("clli_0_1.avif", 0, 1; "clli_0_1")]
#[test_case("clli_0_65535.avif", 0, 65535; "clli_0_65535")]
#[test_case("clli_1_0.avif", 1, 0; "clli_1_0")]
#[test_case("clli_1_1.avif", 1, 1; "clli_1_1")]
#[test_case("clli_1_65535.avif", 1, 65535; "clli_1_65535")]
#[test_case("clli_65535_0.avif", 65535, 0; "clli_65535_0")]
#[test_case("clli_65535_1.avif", 65535, 1; "clli_65535_1")]
#[test_case("clli_65535_65535.avif", 65535, 65535; "clli_65535_65535")]
fn clli(filename: &str, max_cll: u16, max_pall: u16) {
    let mut filename_with_prefix = String::from("clli/");
    filename_with_prefix.push_str(filename);
    let mut decoder = get_decoder(&filename_with_prefix);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    if max_cll == 0 && max_pall == 0 {
        assert!(image.clli.is_none());
    } else {
        assert!(image.clli.is_some());
        let clli = image.clli.as_ref().unwrap();
        assert_eq!(clli.max_cll, max_cll);
        assert_eq!(clli.max_pall, max_pall);
    }
}

// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test]
fn raw_io() {
    let data =
        std::fs::read(get_test_file("colors-animated-8bpc.avif")).expect("Unable to read file");
    let mut decoder = decoder_with_codec(DAV1D);
    // SAFETY: `data` is a live, initialized `Vec<u8>` that is neither mutated nor dropped before
    // `decoder` is dropped at the end of this test.
    let res = unsafe { decoder.set_io_raw(data.as_ptr(), data.len()) };
    res.expect("Failed to set IO");
    assert!(decoder.parse().is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    assert_eq!(decoder.image_count(), 5);
    if HAS_DECODER {
        for _ in 0..5 {
            assert!(decoder.next_image().is_ok());
        }
    }

    // SAFETY: Null pointers and sizes exceeding `isize::MAX` are rejected before dereferencing.
    let res = unsafe { decoder.set_io_raw(std::ptr::null(), 0) };
    assert!(matches!(res, Err(AvifError::InvalidArgument)));
    let res = unsafe { decoder.set_io_raw(data.as_ptr(), (isize::MAX as usize) + 1) };
    assert!(matches!(res, Err(AvifError::InvalidArgument)));

    // SAFETY: `data.as_ptr()` is non-null and `size == 0` reads zero bytes.
    let res = unsafe { decoder.set_io_raw(data.as_ptr(), 0) };
    assert!(res.is_ok());
    assert!(decoder.parse().is_err());
}

struct CustomIO {
    data: Vec<u8>,
    available_size_rc: Rc<RefCell<usize>>,
}

impl decoder::IO for CustomIO {
    fn read(&mut self, offset: u64, max_read_size: usize) -> AvifResult<&[u8]> {
        let available_size = self.available_size_rc.borrow();
        let start = usize::try_from(offset).unwrap();
        let end = start + max_read_size;
        if start > self.data.len() || end > self.data.len() {
            return Err(AvifError::IoError);
        }
        let mut ssize = max_read_size;
        if ssize > self.data.len() - start {
            ssize = self.data.len() - start;
        }
        let end = start + ssize;
        if *available_size < end {
            return Err(AvifError::WaitingOnIo);
        }
        Ok(&self.data[start..end])
    }

    fn size_hint(&self) -> u64 {
        self.data.len() as u64
    }

    fn persistent(&self) -> bool {
        false
    }
}

// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test]
fn custom_io() {
    let data =
        std::fs::read(get_test_file("colors-animated-8bpc.avif")).expect("Unable to read file");
    let mut decoder = decoder_with_codec(DAV1D);
    let available_size_rc = Rc::new(RefCell::new(data.len()));
    let io = Box::new(CustomIO {
        available_size_rc: available_size_rc.clone(),
        data,
    });
    decoder.set_io(io);
    assert!(decoder.parse().is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    assert_eq!(decoder.image_count(), 5);
    if !HAS_DECODER {
        return;
    }
    for _ in 0..5 {
        assert!(decoder.next_image().is_ok());
    }
}

fn expected_min_decoded_row_count(
    height: u32,
    cell_height: u32,
    cell_columns: u32,
    available_size: usize,
    size: usize,
    grid_cell_offsets: &[usize],
) -> u32 {
    if available_size >= size {
        return height;
    }
    let mut cell_index: Option<usize> = None;
    for (index, offset) in grid_cell_offsets.iter().enumerate().rev() {
        if available_size >= *offset {
            cell_index = Some(index);
            break;
        }
    }
    if cell_index.is_none() {
        return 0;
    }
    let cell_index = cell_index.unwrap() as u32;
    let cell_row = cell_index / cell_columns;
    let cell_column = cell_index % cell_columns;
    let cell_rows_decoded = if cell_column == cell_columns - 1 { cell_row + 1 } else { cell_row };
    cell_rows_decoded * cell_height
}

#[test]
fn expected_min_decoded_row_count_computation() {
    let grid_cell_offsets: Vec<usize> = vec![3258, 10643, 17846, 22151, 25409, 30000];
    let cell_height = 154;
    assert_eq!(
        0,
        expected_min_decoded_row_count(770, cell_height, 1, 1000, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        cell_height,
        expected_min_decoded_row_count(770, cell_height, 1, 4000, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        2 * cell_height,
        expected_min_decoded_row_count(770, cell_height, 1, 12000, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        3 * cell_height,
        expected_min_decoded_row_count(770, cell_height, 1, 17846, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        cell_height,
        expected_min_decoded_row_count(462, cell_height, 2, 17846, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        2 * cell_height,
        expected_min_decoded_row_count(462, cell_height, 2, 23000, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        cell_height,
        expected_min_decoded_row_count(308, cell_height, 3, 23000, 30000, &grid_cell_offsets)
    );
    assert_eq!(
        2 * cell_height,
        expected_min_decoded_row_count(308, cell_height, 3, 30000, 30000, &grid_cell_offsets)
    );
}

#[test_matrix([DAV1D, NATIVE])]
fn incremental_decode(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    // Grid item offsets for sofa_grid1x5_420.avif:
    // Each line is "$extent_offset + $extent_length".
    let grid_cell_offsets: Vec<usize> = vec![
        578 + 2680,
        3258 + 7385,
        10643 + 7203,
        17846 + 4305,
        22151 + 3258,
    ];

    let data = std::fs::read(get_test_file("sofa_grid1x5_420.avif")).expect("Unable to read file");
    let len = data.len();
    let available_size_rc = Rc::new(RefCell::new(0usize));
    let mut decoder = decoder_with_codec(codec);
    decoder.settings.allow_incremental = true;
    let io = Box::new(CustomIO {
        available_size_rc: available_size_rc.clone(),
        data,
    });
    decoder.set_io(io);
    let step: usize = std::cmp::max(1, len / 10000) as usize;

    // Parsing is not incremental.
    let mut parse_result = decoder.parse();
    while parse_result.is_err()
        && matches!(parse_result.as_ref().err().unwrap(), AvifError::WaitingOnIo)
    {
        {
            let mut available_size = available_size_rc.borrow_mut();
            if *available_size >= len {
                panic!("parse returned waiting on io after full file.");
            }
            *available_size = std::cmp::min(*available_size + step, len);
        }
        parse_result = decoder.parse();
    }
    assert!(parse_result.is_ok());
    // Incremental decoding is not supported on Android.
    if !HAS_NON_ANDROID_DECODER {
        return;
    }

    // Decoding is incremental.
    let mut previous_decoded_row_count = 0;
    let mut decode_result = decoder.next_image();
    while decode_result.is_err()
        && matches!(
            decode_result.as_ref().err().unwrap(),
            AvifError::WaitingOnIo
        )
    {
        {
            let mut available_size = available_size_rc.borrow_mut();
            if *available_size >= len {
                panic!("next_image returned waiting on io after full file.");
            }
            let decoded_row_count = decoder.decoded_row_count();
            assert!(decoded_row_count >= previous_decoded_row_count);
            let expected_min_decoded_row_count = expected_min_decoded_row_count(
                decoder.image().unwrap().height,
                154,
                1,
                *available_size,
                len,
                &grid_cell_offsets,
            );
            assert!(decoded_row_count >= expected_min_decoded_row_count);
            previous_decoded_row_count = decoded_row_count;
            *available_size = std::cmp::min(*available_size + step, len);
        }
        decode_result = decoder.next_image();
    }
    assert!(decode_result.is_ok());
    assert_eq!(decoder.decoded_row_count(), decoder.image().unwrap().height);

    // TODO: check if incremental and non incremental produces same output.
}

// The decoded rows must be available as soon as possible when decoding a grid with alpha
// incrementally, even if the alpha cells are stored before the color cells.
#[test_matrix([DAV1D, NATIVE])]
fn incremental_decode_grid_with_alpha(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let filename = "grid_1x2_alpha_before_color.avif";
    let mut reference_decoder = get_decoder_with_codec(filename, codec);
    reference_decoder.parse()?;
    reference_decoder.next_image()?;

    let data = std::fs::read(get_test_file(filename)).expect("Unable to read file");
    let len = data.len();
    let available_size_rc = Rc::new(RefCell::new(0usize));
    let mut decoder = decoder_with_codec(codec);
    decoder.settings.allow_incremental = true;
    decoder.set_io(Box::new(CustomIO {
        available_size_rc: available_size_rc.clone(),
        data,
    }));
    let mut max_decoded_row_count = 0;
    loop {
        match decoder.parse() {
            Ok(()) => break,
            Err(AvifError::WaitingOnIo) => {}
            Err(err) => return Err(err),
        }
        let mut available_size = available_size_rc.borrow_mut();
        assert!(*available_size < len);
        *available_size += 1;
    }
    loop {
        match decoder.next_image() {
            Ok(()) => break,
            Err(AvifError::WaitingOnIo) => {}
            Err(err) => return Err(err),
        }
        let decoded_row_count = decoder.decoded_row_count();
        if decoded_row_count == 0 {
            // Alpha cells must not be decoded before at least one color cell is decoded.
            assert!(decoder.image().unwrap().plane_data(Plane::A).is_none());
        }
        max_decoded_row_count = std::cmp::max(max_decoded_row_count, decoded_row_count);
        let mut available_size = available_size_rc.borrow_mut();
        assert!(*available_size < len);
        *available_size += 1;
    }
    // The first row of cells was available before the whole file.
    assert_eq!(max_decoded_row_count, 64);
    assert_eq!(decoder.decoded_row_count(), 128);
    assert!(are_images_equal(
        decoder.image().unwrap(),
        reference_decoder.image().unwrap()
    )?);
    Ok(())
}

// Overlay ('iovl') images can draw tiles at arbitrary canvas offsets, so decoded_row_count()
// must remain 0 until all overlay tiles are decoded.
#[test_matrix([DAV1D, NATIVE], [false, true])]
fn incremental_decode_overlay(codec: CodecChoice, allow_incremental: bool) -> AvifResult<()> {
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let filename = "overlay_exact_bounds.avif";
    let mut reference_decoder = get_decoder_with_codec(filename, codec);
    reference_decoder.settings.strictness = decoder::Strictness::None;
    reference_decoder.parse()?;
    reference_decoder.next_image()?;

    let data = std::fs::read(get_test_file(filename)).expect("Unable to read file");
    let len = data.len();
    let available_size_rc = Rc::new(RefCell::new(0usize));
    let mut decoder = decoder_with_codec(codec);
    decoder.settings.strictness = decoder::Strictness::None;
    decoder.settings.allow_incremental = allow_incremental;
    decoder.set_io(Box::new(CustomIO {
        available_size_rc: available_size_rc.clone(),
        data,
    }));
    loop {
        match decoder.parse() {
            Ok(()) => break,
            Err(AvifError::WaitingOnIo) => {}
            Err(err) => return Err(err),
        }
        let mut available_size = available_size_rc.borrow_mut();
        assert!(*available_size < len);
        *available_size += 1;
    }
    let mut partial_tile_decoded = false;
    loop {
        match decoder.next_image() {
            Ok(()) => break,
            Err(AvifError::WaitingOnIo) => {
                if decoder.image().unwrap().has_plane(Plane::Y) {
                    partial_tile_decoded = true;
                }
                assert_eq!(decoder.decoded_row_count(), 0);
            }
            Err(err) => return Err(err),
        }
        let mut available_size = available_size_rc.borrow_mut();
        assert!(*available_size < len);
        *available_size += 1;
    }
    assert!(partial_tile_decoded);
    assert_eq!(decoder.decoded_row_count(), 140);
    assert!(are_images_equal(
        decoder.image().unwrap(),
        reference_decoder.image().unwrap()
    )?);
    Ok(())
}

// Same as CustomIO but all the bytes are available except the withheld ones.
struct WithheldBytesIO {
    data: Vec<u8>,
    withheld_bytes_rc: Rc<RefCell<std::ops::Range<usize>>>,
}

impl decoder::IO for WithheldBytesIO {
    fn read(&mut self, offset: u64, max_read_size: usize) -> AvifResult<&[u8]> {
        let start = usize::try_from(offset).unwrap();
        if start > self.data.len() {
            return Err(AvifError::IoError);
        }
        let end = std::cmp::min(start + max_read_size, self.data.len());
        let withheld_bytes = self.withheld_bytes_rc.borrow();
        if start < withheld_bytes.end && withheld_bytes.start < end {
            return Err(AvifError::WaitingOnIo);
        }
        Ok(&self.data[start..end])
    }

    fn size_hint(&self) -> u64 {
        self.data.len() as u64
    }

    fn persistent(&self) -> bool {
        false
    }
}

// Some encoders store the color cells before the alpha cells. Decoding such a grid must succeed
// once the alpha cells are available, even if all the color cells were decoded before.
#[test_matrix([DAV1D, NATIVE], [false, true])]
fn decode_grid_with_alpha_after_color(
    codec: CodecChoice,
    allow_incremental: bool,
) -> AvifResult<()> {
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let filename = "color_grid_alpha_grid_gainmap_nogrid.avif";
    let mut reference_decoder = get_decoder_with_codec(filename, codec);
    reference_decoder.parse()?;
    reference_decoder.next_image()?;

    let withheld_bytes_rc = Rc::new(RefCell::new(0..0));
    let mut decoder = decoder_with_codec(codec);
    decoder.settings.allow_incremental = allow_incremental;
    decoder.set_io(Box::new(WithheldBytesIO {
        data: std::fs::read(get_test_file(filename)).expect("Unable to read file"),
        withheld_bytes_rc: withheld_bytes_rc.clone(),
    }));
    decoder.parse()?;
    // All the alpha cells of this file share the same extent: 224 bytes at offset 1896. They are
    // stored before the color cells. Emulate a file in which they are stored after the color cells
    // and are not available yet.
    *withheld_bytes_rc.borrow_mut() = 1896..1896 + 224;
    assert_eq!(decoder.next_image(), Err(AvifError::WaitingOnIo));
    // All the color cells were decoded. Nothing changed since.
    assert_eq!(decoder.next_image(), Err(AvifError::WaitingOnIo));
    // The alpha cells are now available.
    *withheld_bytes_rc.borrow_mut() = 0..0;
    assert_eq!(decoder.next_image(), Ok(()));
    assert!(are_images_equal(
        decoder.image().unwrap(),
        reference_decoder.image().unwrap()
    )?);
    Ok(())
}

// The native AV1 decoder does not support progressive (layered) images, so this test only runs with
// dav1d.
#[test]
fn progressive_partial_data() -> AvifResult<()> {
    let data = std::fs::read(get_test_file(
        "progressive/progressive_dimension_change.avif",
    ))
    .expect("Unable to read file");
    let len = data.len();
    let available_size_rc = Rc::new(RefCell::new(0usize));
    let mut decoder = decoder_with_codec(DAV1D);
    decoder.settings.allow_progressive = true;
    let io = Box::new(CustomIO {
        available_size_rc: available_size_rc.clone(),
        data,
    });
    decoder.set_io(io);

    // Parse.
    let mut parse_result = decoder.parse();
    while parse_result.is_err()
        && matches!(parse_result.as_ref().err().unwrap(), AvifError::WaitingOnIo)
    {
        {
            let mut available_size = available_size_rc.borrow_mut();
            if *available_size >= len {
                panic!("parse returned waiting on io after full file.");
            }
            *available_size = std::cmp::min(*available_size + 1, len);
        }
        parse_result = decoder.parse();
    }
    assert!(parse_result.is_ok());
    // Progressive decoding is not supported on Android.
    if !HAS_NON_ANDROID_DECODER {
        return Ok(());
    }

    assert_eq!(decoder.image_count(), 2);
    let extent0 = decoder.nth_image_max_extent(0)?;
    assert_eq!(extent0.offset, 306);
    assert_eq!(extent0.size, 2250);
    let extent1 = decoder.nth_image_max_extent(1)?;
    assert_eq!(extent1.offset, 306);
    assert_eq!(extent1.size, 3813);

    // Getting the first frame now should fail.
    assert_eq!(decoder.nth_image(0), Err(AvifError::WaitingOnIo));
    // Set the available size to 1 byte less than the first frame's extent.
    *available_size_rc.borrow_mut() = extent0.offset as usize + extent0.size - 1;
    assert_eq!(decoder.nth_image(0), Err(AvifError::WaitingOnIo));
    // Set the available size to exactly the first frame's extent.
    *available_size_rc.borrow_mut() = extent0.offset as usize + extent0.size;
    assert!(decoder.nth_image(0).is_ok());
    let image = decoder.image().expect("unable to get image");
    assert_eq!(image.width, 256);
    assert_eq!(image.height, 256);
    assert!(image.has_plane(Plane::Y));
    assert!(image.has_plane(Plane::U));
    assert!(image.has_plane(Plane::V));
    // Set the available size to an offset between the first and second frame's extents.
    *available_size_rc.borrow_mut() = extent0.offset as usize + extent0.size + 100;
    assert!(decoder.nth_image(0).is_ok());
    assert_eq!(decoder.nth_image(1), Err(AvifError::WaitingOnIo));
    // Set the available size to 1 byte less than the second frame's extent.
    *available_size_rc.borrow_mut() = extent1.offset as usize + extent1.size - 1;
    assert!(decoder.nth_image(0).is_ok());
    assert_eq!(decoder.nth_image(1), Err(AvifError::WaitingOnIo));
    // Set the available size to 1 byte less than the second frame's extent.
    *available_size_rc.borrow_mut() = extent1.offset as usize + extent1.size;
    assert!(decoder.nth_image(1).is_ok());
    let image = decoder.image().expect("unable to get image");
    assert_eq!(image.width, 256);
    assert_eq!(image.height, 256);
    assert!(image.has_plane(Plane::Y));
    assert!(image.has_plane(Plane::U));
    assert!(image.has_plane(Plane::V));
    // At this point, we should be able to fetch both the frames in any order.
    assert!(decoder.nth_image(0).is_ok());
    assert!(decoder.nth_image(1).is_ok());
    assert!(decoder.nth_image(1).is_ok());
    assert!(decoder.nth_image(0).is_ok());

    Ok(())
}

// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[allow(clippy::zero_prefixed_literal)]
#[test_matrix([1u32, 2u32, 4u32, 8u32])]
fn nth_image(max_threads: u32) {
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc.avif", DAV1D);
    decoder.settings.max_threads = max_threads;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    assert_eq!(decoder.image_count(), 5);
    if !HAS_DECODER {
        return;
    }
    let mut ref_decoder = get_decoder_with_codec("colors-animated-8bpc.avif", DAV1D);
    ref_decoder.settings.max_threads = 1;
    assert!(ref_decoder.parse().is_ok());

    assert!(decoder.nth_image(3).is_ok());
    assert!(ref_decoder.nth_image(3).is_ok());
    assert!(
        utils::are_images_equal(decoder.image().unwrap(), ref_decoder.image().unwrap()).unwrap()
    );

    assert!(decoder.next_image().is_ok());
    assert!(ref_decoder.next_image().is_ok());
    assert!(
        utils::are_images_equal(decoder.image().unwrap(), ref_decoder.image().unwrap()).unwrap()
    );

    assert!(decoder.next_image().is_err());

    for index in [1, 4, 1, 2] {
        assert!(decoder.nth_image(index).is_ok());
        assert!(ref_decoder.nth_image(index).is_ok());
        assert!(
            utils::are_images_equal(decoder.image().unwrap(), ref_decoder.image().unwrap())
                .unwrap()
        );
    }
    assert!(decoder.nth_image(50).is_err());
}

// Verifies random forward, backward, reverse, and repeated nth_image() seeks match sequential
// reference frames bit-for-bit across single-keyframe, multi-keyframe, and alpha sequences.
#[test_matrix(
    [
        "anim.avif",
        "colors-animated-8bpc-alpha-exif-xmp.avif",
        "colors-animated-12bpc-keyframes-0-2-3.avif",
    ],
    [1u32, 4u32, 8u32]
)]
fn nth_image_random_seek_parity(filename: &str, max_threads: u32) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(DAV1D) {
        return Ok(());
    }
    let mut seq = get_decoder_with_codec(filename, DAV1D);
    seq.parse()?;
    let count = seq.image_count() as usize;
    let mut reference_frames = Vec::with_capacity(count);
    for _ in 0..count {
        seq.next_image()?;
        reference_frames.push(seq.image().unwrap().try_deep_clone()?);
    }

    let mut rand_dec = get_decoder_with_codec(filename, DAV1D);
    rand_dec.settings.max_threads = max_threads;
    rand_dec.parse()?;

    let probe_indices: Vec<usize> = if count >= 150 {
        vec![
            140, 20, 145, 5, 139, 138, 137, 136, 145, 145, 146, 55, 95, 21, 56, 96, 149, 0, 140,
            20, 145, 5, 139,
        ]
    } else {
        vec![4, 1, 1, 2, 3, 0, 4, 2, 1, 3, 0, 4]
    };
    for &idx in &probe_indices {
        rand_dec.nth_image(idx as u32)?;
        assert!(utils::are_images_equal(
            rand_dec.image().unwrap(),
            &reference_frames[idx]
        )?);
    }
    Ok(())
}

// With more than one thread, dav1d decodes the color and alpha tracks of an image sequence at the
// same time. Verifies that every frame is identical to the single-threaded decode, which decodes
// the two tracks one after the other.
#[test_matrix([2u32, 3u32, 8u32])]
fn animated_alpha_matches_single_thread(max_threads: u32) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(DAV1D) {
        return Ok(());
    }
    let filename = "colors-animated-8bpc-alpha-exif-xmp.avif";
    let mut ref_decoder = get_decoder_with_codec(filename, DAV1D);
    ref_decoder.settings.max_threads = 1;
    ref_decoder.parse()?;
    let mut decoder = get_decoder_with_codec(filename, DAV1D);
    decoder.settings.max_threads = max_threads;
    decoder.parse()?;
    assert!(decoder.image().unwrap().alpha_present);
    assert!(decoder.image_count() > 1);
    for _ in 0..decoder.image_count() {
        ref_decoder.next_image()?;
        decoder.next_image()?;
        let image = decoder.image().unwrap();
        assert!(image.has_plane(Plane::A));
        assert!(utils::are_images_equal(
            image,
            ref_decoder.image().unwrap()
        )?);
    }
    assert!(decoder.next_image().is_err());
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn color_and_alpha_dimensions_do_not_match(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("invalid_color10x10_alpha5x5.avif", codec);
    // Parsing should succeed.
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert_eq!(image.width, 10);
    assert_eq!(image.height, 10);
    if !HAS_DECODER {
        return;
    }
    // Decoding should fail.
    let res = decoder.next_image();
    assert!(res.is_err());
}

#[test_matrix([DAV1D, NATIVE])]
fn rgb_conversion_alpha_premultiply(codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    let mut decoder = get_decoder_with_codec("alpha.avif", codec);
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    if !HAS_DECODER {
        return Ok(());
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    let mut rgb = rgb::Image::create_from_yuv(image);
    rgb.premultiply_alpha = true;
    rgb.allocate()?;
    assert!(rgb.convert_from_yuv(image).is_ok());
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn white_1x1(codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    let mut decoder = get_decoder_with_codec("white_1x1.avif", codec);
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    // Android MediaCodec does not support decoding 1x1 images.
    if !HAS_NON_ANDROID_DECODER {
        return Ok(());
    }
    assert_eq!(decoder.next_image(), Ok(()));

    let image = decoder.image().expect("image was none");
    let mut rgb = rgb::Image::create_from_yuv(image);
    rgb.allocate()?;
    assert!(rgb.convert_from_yuv(image).is_ok());
    assert_eq!(rgb.width * rgb.height, 1);
    let format = rgb.format;
    for i in [format.r_offset(), format.g_offset(), format.b_offset()] {
        pixel_eq!(rgb.row(0)?[i], 255); // Compressed with loss, not pure white.
    }
    if rgb.has_alpha() {
        pixel_eq!(rgb.row(0)?[rgb.format.alpha_offset()], 255);
    }
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn white_2x2(codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    let mut decoder = get_decoder_with_codec("white_2x2.avif", codec);
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    if !HAS_DECODER {
        return Ok(());
    }
    assert_eq!(decoder.next_image(), Ok(()));

    let image = decoder.image().expect("image was none");
    let mut rgb = rgb::Image::create_from_yuv(image);
    rgb.allocate()?;
    assert!(rgb.convert_from_yuv(image).is_ok());
    assert_eq!(rgb.width * rgb.height, 4);
    let format = rgb.format;
    for i in [format.r_offset(), format.g_offset(), format.b_offset()] {
        pixel_eq!(rgb.row(0)?[i], 255); // Compressed with loss, not pure white.
    }
    if rgb.has_alpha() {
        pixel_eq!(rgb.row(0)?[rgb.format.alpha_offset()], 255);
    }
    Ok(())
}

#[test]
fn white_2x2_mdat_size0() -> AvifResult<()> {
    // Edit the file to simulate an 'mdat' box with size 0 (meaning it ends at EOF).
    let mut file_bytes = std::fs::read(get_test_file("white_2x2.avif")).unwrap();
    let mdat = *b"mdat";
    let mdat_size_pos = file_bytes.windows(4).position(|w| w == mdat).unwrap() - 4;
    file_bytes[mdat_size_pos + 3] = b'\0';

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(file_bytes);
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn white_2x2_meta_size0(codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    // Edit the file to simulate a 'meta' box with size 0 (invalid).
    let mut file_bytes = std::fs::read(get_test_file("white_2x2.avif")).unwrap();
    let meta = *b"meta";
    let meta_size_pos = file_bytes.windows(4).position(|w| w == meta).unwrap() - 4;
    file_bytes[meta_size_pos + 3] = b'\0';

    let mut decoder = decoder_with_codec(codec);
    decoder.set_io_vec(file_bytes);

    // This should fail because the meta box contains the mdat box.
    // However, the section 8.11.3.1 of ISO/IEC 14496-12 does not explicitly require the coded image
    // item extents to be read from the MediaDataBox if the construction_method is 0.
    // Maybe another section or specification enforces that.
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    if !HAS_DECODER {
        return Ok(());
    }
    assert_eq!(decoder.next_image(), Ok(()));
    Ok(())
}

#[test]
fn white_2x2_ftyp_size0() -> AvifResult<()> {
    // Edit the file to simulate a 'ftyp' box with size 0 (invalid).
    let mut file_bytes = std::fs::read(get_test_file("white_2x2.avif")).unwrap();
    file_bytes[3] = b'\0';

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(file_bytes);
    assert!(matches!(
        decoder.parse(),
        Err(AvifError::BmffParseFailed(_))
    ));
    Ok(())
}

#[test_case(0 ; "before ftyp")]
#[test_case(32 ; "after ftyp")]
fn white_2x2_unknown_top_level_box_size0(offset: usize) -> AvifResult<()> {
    // Edit the file to insert an unknown top level box with size 0 (invalid).
    let mut file_bytes = std::fs::read(get_test_file("white_2x2.avif")).unwrap();
    // Insert a top level box before or after ftyp (box type and size all 0s). The ftyp box is 32
    // bytes long.
    for _ in 0..8 {
        file_bytes.insert(offset, 0);
    }

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(file_bytes);
    // No box can follow a box with size 0, so the mandatory boxes are missing.
    let result = decoder.parse();
    assert!(
        matches!(result, Err(AvifError::BmffParseFailed(_))),
        "{result:?}"
    );
    Ok(())
}

fn assert_no_alpha_plane(image: &Image) {
    if image.has_plane(Plane::A) {
        // Reading a dangling alpha plane is caught by AddressSanitizer.
        let mut sum = 0u64;
        for y in 0..image.height {
            sum += image
                .row(Plane::A, y)
                .unwrap()
                .iter()
                .map(|&x| x as u64)
                .sum::<u64>();
        }
        std::hint::black_box(sum);
    }
    // The alpha plane of the failed frame is not available.
    assert!(!image.has_plane(Plane::A));
}

// The second alpha frame of this image sequence has a different size than the first one (see
// tests/data/README.md). Decoding that frame must fail, and must not leave the alpha plane of the
// decoder image pointing into a codec buffer that was released.
#[test]
fn alpha_frame_size_change_in_sequence() {
    if !HAS_DECODER || !cfg!(feature = "dav1d") {
        return;
    }
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc-alpha-1x1-frame.avif", DAV1D);
    assert_eq!(decoder.parse(), Ok(()));
    assert!(decoder.image().unwrap().alpha_present);
    assert_eq!(decoder.next_image(), Ok(()));
    assert!(decoder.image().unwrap().has_plane(Plane::A));
    // The 1x1 alpha frame does not match the 150x150 color frame.
    assert!(decoder.next_image().is_err());
    // Decode the same frame again so that the decoder reuses the released alpha buffers.
    assert!(decoder.next_image().is_err());
    assert_no_alpha_plane(decoder.image().unwrap());
}

fn check_alpha_no_output_frame(
    filename: &str,
    expected_format: CompressionFormat,
    codec: CodecChoice,
    has_decoder: bool,
) {
    let mut decoder = get_decoder_with_codec(filename, codec);
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.compression_format(), expected_format);
    assert_eq!(decoder.image_count(), 2);
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(image.image_sequence_track_present);
    if !has_decoder {
        return;
    }

    assert_eq!(decoder.next_image(), Ok(()));
    let image = decoder.image().expect("image was none");
    assert!(image.has_plane(Plane::A));
    assert!(!image.row(Plane::A, 0).unwrap().is_empty());

    // The second alpha sample produces no output frame. Decoding must fail rather than reusing
    // the previous alpha frame or leaving the alpha plane pointing to released codec memory.
    assert!(decoder.next_image().is_err());
    // Decode the same frame again so that the decoder may reuse released alpha buffers.
    assert!(decoder.next_image().is_err());
    assert_no_alpha_plane(decoder.image().expect("image was none"));
}

// The second alpha sample of this AV1 image sequence produces no output frame (show_frame = 0).
#[test_matrix([DAV1D, NATIVE])]
fn alpha_no_output_frame_av1(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    check_alpha_no_output_frame(
        "alpha_no_output_frame_av1.avif",
        CompressionFormat::Avif,
        codec,
        HAS_DECODER,
    );
}

// The second alpha sample of this AV2 image sequence produces no output frame
// (immediate_output_picture = 0).
#[cfg(feature = "avm")]
#[test]
fn alpha_no_output_frame_av2() {
    check_alpha_no_output_frame(
        "alpha_no_output_frame_av2.avif",
        CompressionFormat::Avif2,
        CodecChoice::Avm,
        true,
    );
}

#[test]
fn grpl_group_with_grouping_type_specific_data() {
    // The 'pymd' EntityToGroupBox of this file carries the grouping type specific fields defined
    // in Section 6.9.2 of ISO/IEC 23008-12 after the entity_id array. Section 8.15.3.2 of
    // ISO/IEC 14496-12 allows that, so the file has to parse.
    let mut decoder = get_decoder("pyramid_pymd.avif");
    assert_eq!(decoder.parse(), Ok(()));
}

// The 'iref' box of color_grid_alpha_nogrid.avif holds three children: a 16 byte 'dimg' box
// followed by two 'auxl' boxes. color_grid_alpha_no_grid() above is the control that the
// unmodified file parses.
#[test_case(15; "one_byte_too_small")]
#[test_case(17; "one_byte_too_large")]
fn iref_child_box_size_mismatch(declared_size: u8) {
    let mut file_bytes = std::fs::read(get_test_file("color_grid_alpha_nogrid.avif")).unwrap();
    let iref = *b"iref";
    let iref_pos = file_bytes.windows(4).position(|w| w == iref).unwrap();
    // 4 bytes of box type, then 4 bytes of version and flags, then the first child box header.
    let child_size_pos = iref_pos + 8;
    assert_eq!(
        file_bytes[child_size_pos..child_size_pos + 8],
        *b"\0\0\0\x10dimg"
    );
    file_bytes[child_size_pos + 3] = declared_size;

    let mut decoder = decoder::Decoder::default();
    decoder.set_io_vec(file_bytes);
    // Without the box size bound, the first child is parsed as if its size field still said 16.
    assert!(matches!(
        decoder.parse(),
        Err(AvifError::BmffParseFailed(_))
    ));
}

// The alpha track of these files names the color track 1 next to track 3 in its 'tref' box: in a
// second 'auxl' box after the one naming track 1, and ahead of track 1 in a single 'auxl' box.
// Section 8.3.3.2 of ISO/IEC 14496-12 represents the tracks referenced as an array of track_IDs.
#[test_matrix(
    [
        "colors-animated-8bpc-alpha-auxl-two-boxes.avif",
        "colors-animated-8bpc-alpha-auxl-two-track-ids.avif"
    ],
    [DAV1D, NATIVE]
)]
fn alpha_track_auxl_reference(filename: &str, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    assert_eq!(decoder.parse(), Ok(()));
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    assert!(image.image_sequence_track_present);
    if !HAS_DECODER {
        return;
    }
    assert!(decoder.next_image().is_ok());
    let image = decoder.image().expect("image was none");
    let alpha_plane = image.plane_data(Plane::A);
    assert!(alpha_plane.is_some());
    assert!(alpha_plane.unwrap().row_bytes > 0);
}

// The 'prem' box of the color track of this file names two tracks. A track is premultiplied by at
// most one alpha track.
#[test]
fn color_track_prem_two_targets() {
    let mut decoder = get_decoder("colors-animated-8bpc-alpha-prem-two-targets.avif");
    assert!(matches!(
        decoder.parse(),
        Err(AvifError::BmffParseFailed(_))
    ));
}

// The 'auxl' item reference of circle_auxl_two_targets.avif lists two targets: the primary
// color item 1 and the Exif item 3. Section 8.11.12.1 of ISO/IEC 14496-12 represents the items
// linked to as an array of to_item_IDs. Keeping only the last one dropped item 1, and with it
// the alpha channel.
#[test_matrix([DAV1D, NATIVE])]
fn auxl_with_two_targets(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("circle_auxl_two_targets.avif", codec);
    assert_eq!(decoder.parse(), Ok(()));
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
    if !HAS_DECODER {
        return;
    }
    assert!(decoder.next_image().is_ok());
    let image = decoder.image().expect("image was none");
    let alpha_plane = image.plane_data(Plane::A);
    assert!(alpha_plane.is_some());
    assert!(alpha_plane.unwrap().row_bytes > 0);
}

#[test]
fn dimg_repetition() {
    let mut decoder = get_decoder("sofa_grid1x5_420_dimg_repeat.avif");
    assert_eq!(
        decoder.parse(),
        Err(AvifError::BmffParseFailed(
            "multiple dimg references for item ID 1".into()
        ))
    );
}

#[test]
fn overlay_duplicate_dimg_boxes() {
    let mut file_bytes = std::fs::read(get_test_file("overlay_exact_bounds.avif")).unwrap();
    let iref_pos = file_bytes.windows(4).position(|w| w == b"iref").unwrap() - 4;
    let meta_pos = file_bytes.windows(4).position(|w| w == b"meta").unwrap() - 4;
    let dimg_pos = iref_pos + 12;
    let old_dimg = [
        0x00, 0x00, 0x00, 0x12, b'd', b'i', b'm', b'g', 0x00, 0x04, 0x00, 0x03, 0x00, 0x01, 0x00,
        0x02, 0x00, 0x03,
    ];
    assert_eq!(file_bytes[dimg_pos..dimg_pos + old_dimg.len()], old_dimg);

    let split_dimg = [
        0x00, 0x00, 0x00, 0x10, b'd', b'i', b'm', b'g', 0x00, 0x04, 0x00, 0x02, 0x00, 0x01, 0x00,
        0x02, //
        0x00, 0x00, 0x00, 0x0e, b'd', b'i', b'm', b'g', 0x00, 0x04, 0x00, 0x01, 0x00, 0x03,
    ];
    let delta = (split_dimg.len() - old_dimg.len()) as u32;
    for pos in [meta_pos, iref_pos] {
        let size = u32::from_be_bytes(file_bytes[pos..pos + 4].try_into().unwrap()) + delta;
        file_bytes[pos..pos + 4].copy_from_slice(&size.to_be_bytes());
    }
    file_bytes.splice(dimg_pos..dimg_pos + old_dimg.len(), split_dimg);

    // Shift file offsets in iloc for items 1..=3 (construction_method=0) by delta so the file
    // remains structurally valid except for the duplicate dimg boxes.
    let iloc_pos = file_bytes.windows(4).position(|w| w == b"iloc").unwrap() - 4;
    for item_index in 0..3 {
        let offset_pos = iloc_pos + 16 + item_index * 16 + 8;
        let offset =
            u32::from_be_bytes(file_bytes[offset_pos..offset_pos + 4].try_into().unwrap()) + delta;
        file_bytes[offset_pos..offset_pos + 4].copy_from_slice(&offset.to_be_bytes());
    }

    let mut decoder = decoder::Decoder::default();
    decoder.settings.strictness = decoder::Strictness::None;
    decoder.set_io_vec(file_bytes);
    assert!(matches!(
        decoder.parse(),
        Err(AvifError::BmffParseFailed(_))
    ));
}

#[test]
fn dimg_shared() {
    // Item 10 is a cell of both the color grid and the alpha grid. Sharing a cell
    // between two derived items is allowed, so this file now reaches the codec
    // configuration check and is refused there: the av1C of a color tile cannot
    // match the av1C of the alpha tiles it stands among.
    let mut decoder = get_decoder("color_grid_alpha_grid_tile_shared_in_dimg.avif");
    assert_eq!(
        decoder.parse(),
        Err(AvifError::BmffParseFailed(
            "codec config of derived items do not match".into()
        ))
    );
}

#[test_matrix([DAV1D, NATIVE])]
fn dimg_shared_between_grids(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    if !HAS_DECODER {
        return;
    }
    // The color grid and the alpha grid are built from the same four cells, so each
    // of the items 2 to 5 is an input of two derived items. The ordered 'dimg' list
    // can express that, and the tiles stay consistent because both grids use the
    // same ones.
    let mut decoder = get_decoder_with_codec("color_grid_alpha_grid_shared_tiles.avif", codec);
    assert!(decoder.parse().is_ok());
    assert!(decoder.next_image().is_ok());
    let image = decoder.image().expect("image was none");
    assert!(image.alpha_present);
}

#[test_matrix([DAV1D, NATIVE])]
fn dimg_ordering(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    if !HAS_DECODER {
        return;
    }
    let mut decoder1 = get_decoder_with_codec("sofa_grid1x5_420.avif", codec);
    let res = decoder1.parse();
    assert!(res.is_ok());
    let res = decoder1.next_image();
    assert!(res.is_ok());
    let mut decoder2 = get_decoder_with_codec("sofa_grid1x5_420_random_dimg_order.avif", codec);
    let res = decoder2.parse();
    assert!(res.is_ok());
    let res = decoder2.next_image();
    assert!(res.is_ok());
    let image1 = decoder1.image().expect("image1 was none");
    let image2 = decoder2.image().expect("image2 was none");
    // Ensure that the pixels in image1 and image2 are not the same.
    let row1 = image1.row(Plane::Y, 0).expect("row1 was none");
    let row2 = image2.row(Plane::Y, 0).expect("row2 was none");
    assert_ne!(row1, row2);
}

#[test]
fn grid_image_icc_associated_with_individual_cells() {
    let mut decoder = get_decoder("grid_icc_individual_cells.avif");
    assert!(decoder.parse().is_ok());
    let image = decoder.image().expect("image was none");
    assert!(!image.icc.is_empty());
}

#[test]
fn grid_image_nclx_associated_with_individual_cells() {
    let mut decoder = get_decoder("grid_nclx_individual_cells.avif");
    assert!(decoder.parse().is_ok());
    let image = decoder.image().expect("image was none");
    assert_eq!(image.color_primaries, ColorPrimaries::Bt470bg);
    assert_eq!(
        image.transfer_characteristics,
        TransferCharacteristics::Bt470bg
    );
    assert_eq!(image.matrix_coefficients, MatrixCoefficients::Bt470bg);
}

#[test]
fn heic_peek() {
    let file_data = std::fs::read(get_test_file("heic/blue.heic")).expect("could not read file");
    assert_eq!(
        decoder::Decoder::peek_compatible_file_type(&file_data),
        cfg!(feature = "heic")
    );
}

#[test_case("heic/blue.heic", 320, 240)]
#[test_case("heic/blue_alpha.heic", 320, 240)]
#[test_case("heic/blue_gh_issue_692.heic", 320, 240)]
#[test_case("heic/blue_grid_alpha.heic", 320, 240)]
#[test_case("heic/b_506659035_hvcc_nal_zero_length.heic", 16, 16)]
#[test_case("heic/nokiatech/autumn_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/bothie_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/cheers_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/crowd_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/grid_960x640.heic", 960, 640)]
#[test_case("heic/nokiatech/lights_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/old_bridge_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/overlay_1000x680.heic", 1000, 680)]
#[test_case("heic/nokiatech/random_collection_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/season_collection_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/ski_jump_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/spring_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/stereo_1200x800.heic", 1200, 800)]
#[test_case("heic/nokiatech/summer_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/surfer_1440x960.heic", 1440, 960)]
#[test_case("heic/nokiatech/winter_1440x960.heic", 1440, 960)]
fn heic(filename: &str, expected_width: u32, expected_height: u32) {
    let mut decoder = get_decoder(filename);
    decoder.settings.strictness = decoder::Strictness::None;
    decoder.settings.ignore_exif = true;
    decoder.settings.ignore_xmp = true;
    let res = decoder.parse();
    if cfg!(feature = "heic") {
        assert!(res.is_ok());
        let image = decoder.image().expect("image was none");
        assert_eq!(image.width, expected_width);
        assert_eq!(image.height, expected_height);
        assert_eq!(decoder.compression_format(), CompressionFormat::Heic);
        // Native decoding is not supported for HEIC.
        assert!(!decoder.native_decodable());
        if cfg!(feature = "android_mediacodec") && image.yuv_format == PixelFormat::Yuv420 {
            // Ensure that decoding succeeds if Android MediaCodec can decode it.
            assert!(decoder.next_image().is_ok());
        }
    } else {
        assert!(res.is_err());
    }
}

#[test_case("heic/nokiatech/bird_burst.heic", 640, 360, 90, [3, 10, 50, 85])]
#[test_case("heic/nokiatech/candle_animation.heic", 256, 144, 120, [1, 20, 50, 109])]
#[test_case("heic/nokiatech/rally_burst.heic", 640, 360, 60, [4, 12, 45, 54])]
#[test_case("heic/nokiatech/sea1_animation.heic", 256, 144, 120, [2, 22, 51, 119])]
#[test_case("heic/nokiatech/starfield_animation.heic", 256, 144, 120, [6, 18, 49, 112])]
fn heic_sequence(
    filename: &str,
    expected_width: u32,
    expected_height: u32,
    expected_frame_count: u32,
    random_valid_frame_indices: [u32; 4],
) {
    let mut decoder = get_decoder(filename);
    decoder.settings.strictness = decoder::Strictness::None;
    decoder.settings.ignore_exif = true;
    decoder.settings.ignore_xmp = true;
    let res = decoder.parse();
    if cfg!(feature = "heic") {
        assert!(res.is_ok());
        let image = decoder.image().expect("image was none");
        assert_eq!(image.width, expected_width);
        assert_eq!(image.height, expected_height);
        assert_eq!(decoder.image_count(), expected_frame_count);
        assert_eq!(decoder.compression_format(), CompressionFormat::Heic);
        // Native decoding is not supported for HEIC.
        assert!(!decoder.native_decodable());
        if cfg!(feature = "android_mediacodec") {
            // Decode all frames in order.
            for _ in 0..expected_frame_count {
                assert!(decoder.next_image().is_ok());
            }
            // Decode random frames using nth_image.
            for frame_index in random_valid_frame_indices {
                assert!(decoder.nth_image(frame_index).is_ok());
            }
        }
    } else {
        assert!(res.is_err());
    }
}

#[test]
fn heic_monochrome_gainmap() {
    let mut decoder = get_decoder("heic/yuv420_image_with_yuv400_gainmap.heic");
    decoder.settings.strictness = decoder::Strictness::None;
    decoder.settings.ignore_exif = true;
    decoder.settings.ignore_xmp = true;
    decoder.settings.image_content_to_decode = ImageContentType::GainMap;
    let res = decoder.parse();
    if cfg!(feature = "heic") {
        assert!(res.is_ok());
        assert_eq!(decoder.compression_format(), CompressionFormat::Heic);
        // Native decoding is not supported for HEIC.
        assert!(!decoder.native_decodable());
        if cfg!(feature = "android_mediacodec") {
            // Android Emulator's MediaCodec does not support monochrome HEIC images.
            assert!(decoder.next_image().is_err());
        }
    } else {
        assert!(res.is_err());
    }
}

#[test]
fn clap_irot_imir_non_essential() {
    // MIAF requires transformative properties to be marked as essential. This is enforced by
    // default.
    let mut decoder = get_decoder("clap_irot_imir_non_essential.avif");
    let res = decoder.parse();
    assert!(res.is_err());

    // Excluding EssentialTransformativeProperties accepts the file and applies the properties.
    let mut decoder = get_decoder("clap_irot_imir_non_essential.avif");
    decoder.settings.strictness = decoder::Strictness::SpecificExclude(vec![
        decoder::StrictnessFlag::EssentialTransformativeProperties,
    ]);
    assert_eq!(decoder.parse(), Ok(()));
    let image = decoder.image().expect("image was none");
    assert!(image.clap.is_some());
    assert!(image.irot_angle.is_some());
    assert!(image.imir_axis.is_some());
}

struct ExpectedOverlayImageInfo<'a> {
    filename: &'a str,
    width: u32,
    height: u32,
    expected_pixels: &'a [(usize, u32, [u8; 4])], // (x, y, [rgba]).
}

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];
const YELLOW: [u8; 4] = [255, 255, 0, 255];

const EXPECTED_OVERLAY_IMAGE_INFOS: [ExpectedOverlayImageInfo; 4] = [
    ExpectedOverlayImageInfo {
        // Three 80x60 sub-images with the following offsets:
        // horizontal_offsets: [0, 40, 80]
        // vertical_offsets: [0, 40, 80]
        filename: "overlay_exact_bounds.avif",
        width: 160,
        height: 140,
        expected_pixels: &[
            // Top left should be red.
            (0, 0, RED),
            (10, 10, RED),
            (20, 20, RED),
            // Green should be overlaid on top of the red block starting at (40, 40).
            (40, 40, GREEN),
            (50, 50, GREEN),
            (60, 60, GREEN),
            // Blue should be overlaid on top of the green block starting at (80, 80).
            (80, 80, BLUE),
            (90, 90, BLUE),
            (100, 100, BLUE),
            // Top right should be background color.
            (159, 0, BLACK),
            // Bottom left should be background color.
            (0, 139, BLACK),
        ],
    },
    ExpectedOverlayImageInfo {
        // Three 80x60 sub-images with the following offsets:
        // horizontal_offsets: [20, 60, 100]
        // vertical_offsets: [20, 60, 100]
        filename: "overlay_with_border.avif",
        width: 200,
        height: 180,
        expected_pixels: &[
            // Top left should be background color.
            (0, 0, BLACK),
            // Red should be overlaid starting at (20, 20).
            (20, 20, RED),
            (30, 30, RED),
            (40, 40, RED),
            // Green should be overlaid on top of the red block starting at (60, 60).
            (60, 60, GREEN),
            (70, 70, GREEN),
            (80, 80, GREEN),
            // Blue should be overlaid on top of the green block starting at (100, 100).
            (100, 100, BLUE),
            (110, 110, BLUE),
            (120, 120, BLUE),
            // Top right should be background color.
            (199, 0, BLACK),
            // Bottom left should be background color.
            (0, 179, BLACK),
            // Bottom right should be background color.
            (199, 179, BLACK),
        ],
    },
    ExpectedOverlayImageInfo {
        // Two 80x60 sub-images with the following offsets:
        // horizontal_offsets: [-40, 120]
        // vertical_offsets: [-40, 100]
        filename: "overlay_outside_bounds.avif",
        width: 160,
        height: 140,
        expected_pixels: &[
            // Red overlay is 40x20 in the top left.
            (0, 0, RED),
            (15, 15, RED),
            (39, 19, RED),
            (40, 20, BLACK),
            // Blue overlay is 40x40 in the bottom right.
            (119, 99, BLACK),
            (120, 100, BLUE),
            (140, 120, BLUE),
            (159, 139, BLUE),
            // Center of the image should be background color.
            (80, 70, BLACK),
            // Top right should be background color.
            (159, 0, BLACK),
            // Bottom left should be background color.
            (0, 139, BLACK),
        ],
    },
    ExpectedOverlayImageInfo {
        // Three 80x60 sub-images with the following offsets:
        // horizontal_offsets: [0, 40, 80]
        // vertical_offsets: [0, 40, 80]
        // canvas background color: yellow.
        filename: "overlay_yellow_bg.avif",
        width: 160,
        height: 140,
        expected_pixels: &[
            // Top left should be red.
            (0, 0, RED),
            (10, 10, RED),
            (20, 20, RED),
            // Green should be overlaid on top of the red block starting at (40, 40).
            (40, 40, GREEN),
            (50, 50, GREEN),
            (60, 60, GREEN),
            // Blue should be overlaid on top of the green block starting at (80, 80).
            (80, 80, BLUE),
            (90, 90, BLUE),
            (100, 100, BLUE),
            // Top right should be background color.
            (159, 0, YELLOW),
            // Bottom left should be background color.
            (0, 139, YELLOW),
        ],
    },
];

#[allow(clippy::zero_prefixed_literal)]
#[test_matrix(0usize..4,
    [DAV1D, NATIVE]
)]
fn overlay(index: usize, codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let info = &EXPECTED_OVERLAY_IMAGE_INFOS[index];
    let mut decoder = get_decoder_with_codec(info.filename, codec);
    decoder.settings.strictness = decoder::Strictness::None;
    let res = decoder.parse();
    assert!(res.is_ok());
    assert_eq!(decoder.compression_format(), CompressionFormat::Avif);
    let image = decoder.image().expect("image was none");
    assert_eq!(image.width, info.width);
    assert_eq!(image.height, info.height);
    if !HAS_NON_ANDROID_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    assert_eq!(image.width, info.width);
    assert_eq!(image.height, info.height);
    let mut rgb = rgb::Image::create_from_yuv(image);
    rgb.format = rgb::Format::Rgba;
    assert!(rgb.allocate().is_ok());
    assert!(rgb.convert_from_yuv(image).is_ok());
    for expected_pixel in info.expected_pixels {
        let column = expected_pixel.0;
        let row = expected_pixel.1;
        let pixels = rgb.row(row).expect("row was none");
        let r = pixels[column * 4];
        let g = pixels[(column * 4) + 1];
        let b = pixels[(column * 4) + 2];
        let a = pixels[(column * 4) + 3];
        pixel_eq!(r, expected_pixel.2[0]);
        pixel_eq!(g, expected_pixel.2[1]);
        pixel_eq!(b, expected_pixel.2[2]);
        pixel_eq!(a, expected_pixel.2[3]);
    }
}

#[test_case("mismatch_colr_0_0.avif", YuvRange::Limited ; "mismatch case 0")]
#[test_case("mismatch_colr_0_1.avif", YuvRange::Limited ; "mismatch case 1")]
#[test_case("mismatch_colr_0_2.avif", YuvRange::Limited ; "mismatch case 2")]
#[test_case("mismatch_colr_1_0.avif", YuvRange::Full ; "mismatch case 3")]
#[test_case("mismatch_colr_1_1.avif", YuvRange::Full ; "mismatch case 4")]
#[test_case("mismatch_colr_1_2.avif", YuvRange::Full ; "mismatch case 5")]
#[test_case("missing_colr_0_0.avif", YuvRange::Limited ; "missing colr case 0")]
#[test_case("missing_colr_0_1.avif", YuvRange::Limited ; "missing colr case 1")]
#[test_case("missing_colr_0_2.avif", YuvRange::Limited ; "missing colr case 2")]
#[test_case("missing_colr_1_0.avif", YuvRange::Full ; "missing colr case 3")]
#[test_case("missing_colr_1_1.avif", YuvRange::Full ; "missing colr case 4")]
#[test_case("missing_colr_1_2.avif", YuvRange::Full ; "missing colr case 5")]
fn yuv_range(filename: &str, expected_yuv_range: YuvRange) {
    let mut decoder = get_decoder(filename);
    let res = decoder.parse();
    assert!(res.is_ok());
    let image = decoder.image().expect("image was none");
    assert_eq!(image.yuv_range, expected_yuv_range);
    if HAS_DECODER {
        assert_eq!(decoder.next_image(), Ok(()));
        assert_eq!(decoder.image().unwrap().yuv_range, expected_yuv_range);
        if decoder.image_count() > 1 {
            assert_eq!(decoder.next_image(), Ok(()));
            assert_eq!(decoder.image().unwrap().yuv_range, expected_yuv_range);
            assert_eq!(decoder.nth_image(0), Ok(()));
            assert_eq!(decoder.image().unwrap().yuv_range, expected_yuv_range);
        }
    }
}

#[test_matrix(
    [
        ("weld_sato_8plus8bit.avif", false),
        ("weld_sato_8plus8bit_alpha.avif", true),
        ("weld_sato_12plus4bit.avif", false)
    ],
    [DAV1D, NATIVE]
)]
fn sato_16bit(filename_and_has_alpha: (&str, bool), codec: CodecChoice) {
    let (filename, has_alpha) = filename_and_has_alpha;
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.allow_sample_transform = true;
    assert!(decoder.parse().is_ok());
    assert_eq!(has_alpha, decoder.image().unwrap().alpha_present);
    // Some of the input AV1 streams in this tests are too large for Android MediaCodec.
    if !HAS_NON_ANDROID_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert_eq!(res, Ok(()));
    assert_eq!(16, decoder.image().unwrap().depth);
    // TODO: compare with reference weld_16bit.png
}

#[test_matrix([DAV1D, NATIVE])]
fn sato_disabled(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("weld_sato_8plus8bit.avif", codec);
    decoder.settings.allow_sample_transform = false;
    assert!(decoder.parse().is_ok());
    if !HAS_DECODER {
        return;
    }
    let res = decoder.next_image();
    assert_eq!(res, Ok(()));
    assert_eq!(decoder.image().unwrap().depth, 8);
}

#[test_matrix([DAV1D, NATIVE])]
fn sato_16bit_decoder_reset(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("weld_sato_12plus4bit.avif", codec);
    decoder.settings.allow_sample_transform = true;
    assert_eq!(decoder.parse(), Ok(()));
    if !HAS_NON_ANDROID_DECODER {
        return;
    }
    assert_eq!(decoder.next_image(), Ok(()));
    assert_eq!(16, decoder.image().unwrap().depth);

    // Call parse again to reset the decoder.
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.next_image(), Ok(()));
    assert_eq!(16, decoder.image().unwrap().depth);
}

#[test_matrix([DAV1D, NATIVE])]
fn sato_other_bit_depths(codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    // Some of the input AV1 streams in this test are too large for Android MediaCodec.
    if !HAS_NON_ANDROID_DECODER {
        return Ok(());
    }
    let data =
        std::fs::read(get_test_file("weld_sato_12plus4bit.avif")).expect("Unable to read file");
    let mut reference_decoder = decoder_with_codec(codec);
    reference_decoder.settings.allow_sample_transform = true;
    reference_decoder.set_io_vec(data.clone());
    assert_eq!(reference_decoder.parse(), Ok(()));
    assert_eq!(reference_decoder.next_image(), Ok(()));
    let reference = reference_decoder.image().unwrap();
    assert_eq!(reference.depth, 16);

    // Replace the 'pixi' property of the 'sato' item (3 channels of 16 bits) by another bit depth.
    let pixi_16bit = b"pixi\0\0\0\0\x03\x10\x10\x10";
    let pixi_offset = data
        .windows(pixi_16bit.len())
        .position(|window| window == pixi_16bit)
        .unwrap();
    let create_decoder_with_depth = |depth: u8| {
        let mut patched_data = data.clone();
        patched_data[pixi_offset + 9..pixi_offset + 12].fill(depth);
        let mut decoder = decoder_with_codec(codec);
        decoder.settings.allow_sample_transform = true;
        decoder.set_io_vec(patched_data);
        decoder
    };

    for depth in [8, 10, 12, 16] {
        let mut decoder = create_decoder_with_depth(depth);
        assert_eq!(decoder.parse(), Ok(()));
        assert_eq!(decoder.next_image(), Ok(()));
        let image = decoder.image().unwrap();
        assert_eq!(image.depth, depth);
        // The samples are clamped to the range allowed by the bit depth.
        let max_value = (1u32 << depth) - 1;
        for plane in YUV_PLANES {
            let width = reference.width(plane);
            for y in 0..reference.height(plane) as u32 {
                let expected_row: Vec<u32> = reference.row16(plane, y)?[..width]
                    .iter()
                    .map(|&sample| std::cmp::min(sample as u32, max_value))
                    .collect();
                let row: Vec<u32> = if depth == 8 {
                    image.row(plane, y)?[..width]
                        .iter()
                        .map(|&sample| sample as u32)
                        .collect()
                } else {
                    image.row16(plane, y)?[..width]
                        .iter()
                        .map(|&sample| sample as u32)
                        .collect()
                };
                assert_eq!(row, expected_row);
            }
        }
    }

    // 32-bit samples are only supported for floating point sample transforms.
    let mut decoder = create_decoder_with_depth(32);
    if cfg!(feature = "satofloat") {
        assert_eq!(decoder.parse(), Ok(()));
        assert_eq!(decoder.next_image(), Err(AvifError::UnsupportedDepth));
    } else {
        assert_eq!(decoder.parse(), Err(AvifError::UnsupportedDepth));
    }
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn b_497926602(codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    // The file has two cells with the mdat payloads (offset, size) at (424, 36) and (460, 35).
    let data =
        std::fs::read(get_test_file("grid_cell0_444_cell1_420.avif")).expect("Unable to read file");
    let len = data.len();
    // Make only the first cell available.
    let available_size_rc = Rc::new(RefCell::new(460));
    let mut decoder = decoder_with_codec(codec);
    decoder.settings.allow_incremental = true;
    let io = Box::new(CustomIO {
        available_size_rc: available_size_rc.clone(),
        data,
    });
    decoder.set_io(io);
    assert!(decoder.parse().is_ok());
    // Incremental decoding is not supported on Android.
    if !HAS_NON_ANDROID_DECODER {
        return Ok(());
    }
    // Decode the first cell.
    assert!(matches!(decoder.next_image(), Err(AvifError::WaitingOnIo)));
    // Make the second cell available.
    *available_size_rc.borrow_mut() = len;
    // Now, trying to decode should fail with an error other than WaitingOnIo since the cells have
    // different YUV formats.
    let res = decoder.next_image();
    assert!(res.is_err());
    assert!(!matches!(res, Err(AvifError::WaitingOnIo)));
    Ok(())
}

#[test_matrix(
    [
        ("white_iden_chain_with_imir.avif", false, true),
        ("white_iden_chain_with_imir_primary.avif", false, true),
        ("white_iden_irot.avif", true, false)
    ],
    [DAV1D, NATIVE]
)]
fn identity_derivation(params: (&str, bool, bool), codec: CodecChoice) -> AvifResult<()> {
    let (filename, has_irot, has_imir) = params;
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    assert!(decoder.parse().is_ok());
    let image = decoder.image().expect("image was none");
    assert_eq!(image.irot_angle.is_some(), has_irot);
    assert_eq!(image.imir_axis.is_some(), has_imir);
    assert!(image.clap.is_none());
    if !HAS_DECODER {
        return Ok(());
    }
    assert!(decoder.next_image().is_ok());
    Ok(())
}

#[test_case("white_iden_cycle.avif")]
#[test_case("white_iden_self.avif")]
fn identity_derivation_invalid(filename: &str) -> AvifResult<()> {
    let mut decoder = get_decoder(filename);
    assert!(decoder.parse().is_err());
    Ok(())
}

#[test_matrix(
    [
        (
            "white_2x2_multiple_iloc_entries_for_same_item.avif",
            decoder::StrictnessFlag::MultipleIlocEntriesForSameItemDisallowed
        ),
        ("white_2x2_invalid_exif.avif", decoder::StrictnessFlag::ExifValid),
        ("heic/blue_hevc_brand_without_moov.heic", decoder::StrictnessFlag::HevcBrandRequiresMoov),
        (
            "clap_irot_imir_non_essential.avif",
            decoder::StrictnessFlag::EssentialTransformativeProperties
        )
    ],
    [DAV1D, NATIVE]
)]
fn strictness(filename_and_strictness_flag: (&str, decoder::StrictnessFlag), codec: CodecChoice) {
    let (filename, strictness_flag) = filename_and_strictness_flag;
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    if filename.contains("heic") && !cfg!(feature = "heic") {
        return;
    }
    let mut decoder = get_decoder_with_codec(filename, codec);
    // By default, non-strict files are refused.
    assert!(matches!(
        decoder.settings.strictness,
        decoder::Strictness::All
    ));
    assert!(decoder.parse().is_err());
    // Allow this kind of file specifically.
    decoder.settings.strictness = decoder::Strictness::SpecificExclude(vec![strictness_flag]);
    assert!(decoder.parse().is_ok());
    if !HAS_DECODER || decoder.compression_format() == CompressionFormat::Heic {
        return;
    }
    assert!(decoder.next_image().is_ok());
}

#[test]
fn thumbnail_not_present() {
    let mut decoder = get_decoder("sofa_grid1x5_420.avif");
    decoder.settings.source = decoder::Source::Thumbnail;
    assert!(matches!(
        decoder.parse(),
        Err(AvifError::NoContent) | Err(AvifError::MissingImageItem)
    ));
}

#[test_matrix([DAV1D, NATIVE])]
fn nth_image_properties(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc-alpha-exif-xmp.avif", codec);
    assert!(decoder.parse().is_ok());
    assert_eq!(decoder.image_count(), 5);
    for i in 0..5 {
        let props = decoder.nth_image_properties(i).expect("props failed");
        let image = decoder.image().unwrap();
        assert_eq!(props.width, image.width);
        assert_eq!(props.height, image.height);
        assert_eq!(props.depth, image.depth);
        assert_eq!(props.yuv_format, image.yuv_format);
        assert!(props.icc.is_empty());
        assert!(props.exif.is_empty());
        assert!(props.xmp.is_empty());
        assert!(props.planes.iter().all(|p| p.is_none()));
    }
    assert!(matches!(
        decoder.nth_image_properties(5),
        Err(AvifError::NoImagesRemaining)
    ));
}

#[test_matrix([DAV1D, NATIVE])]
fn thumbnail_max_extent_grid_per_tile_alpha(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    let mut primary_decoder = get_decoder_with_codec("thumbnails_grid_per_tile_alpha.avif", codec);
    assert_eq!(primary_decoder.parse(), Ok(()));

    let mut decoder = get_decoder_with_codec("thumbnails_grid_per_tile_alpha.avif", codec);
    decoder.settings.source = decoder::Source::Thumbnail;
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.image_count(), 2);

    // Thumbnail 0 is a 2x1 color grid (cells at 1208..+448) with per-tile auxiliary alpha items
    // (cells at 824..+224). Both ranges must be covered.
    let extent0 = decoder.nth_image_max_extent(0).unwrap();
    assert_eq!(extent0.offset, 824);
    assert_eq!(extent0.size, (1208 + 448) - 824);

    // Thumbnail 1 is a standalone coded item at 1048..+160 without alpha.
    let extent1 = decoder.nth_image_max_extent(1).unwrap();
    assert_eq!(extent1.offset, 1048);
    assert_eq!(extent1.size, 160);

    assert!(matches!(
        decoder.nth_image_max_extent(2),
        Err(AvifError::NoImagesRemaining)
    ));

    if !HAS_DECODER {
        return;
    }
    assert_eq!(primary_decoder.next_image(), Ok(()));

    assert_eq!(decoder.next_image(), Ok(()));
    let image0 = decoder.image().unwrap();
    assert_eq!(image0.width, 256);
    assert_eq!(image0.height, 200);
    assert!(image0.alpha_present);
    assert!(image0.plane_data(Plane::A).is_some());

    assert_eq!(decoder.next_image(), Ok(()));
    let image1 = decoder.image().unwrap();
    assert_eq!(image1.width, 64);
    assert_eq!(image1.height, 80);
    assert!(!image1.alpha_present);
}

// The native AV1 decoder does not support progressive (layered) images, so this test only runs with
// dav1d.
#[test]
fn thumbnail_max_extent_progressive_and_lsel() {
    // Primary item (item 1) and both thumbnails share a 2-layer progressive AV1 payload at offset
    // 462 (layer 0 = 58 bytes, layer 1 = 302 bytes, total = 360 bytes):
    //  - thumbnail 0 (item 2): progressive item with a1lx and no lsel. With multiple thumbnails
    //    and allow_progressive = true, progressive exposure is disabled so both next_image() and
    //    nth_image_max_extent(0) must cover the full 360-byte 2-layer payload.
    //  - thumbnail 1 (item 3): layered item with a1lx + lsel(0). nth_image_max_extent(1) must
    //    report only layer 0's 58-byte extent.
    let mut decoder = get_decoder_with_codec("thumbnails_progressive_lsel.avif", DAV1D);
    decoder.settings.source = decoder::Source::Thumbnail;
    decoder.settings.allow_progressive = true;
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.image_count(), 2);

    let extent0 = decoder.nth_image_max_extent(0).unwrap();
    assert_eq!(extent0.offset, 462);
    assert_eq!(extent0.size, 58 + 302);

    let extent1 = decoder.nth_image_max_extent(1).unwrap();
    assert_eq!(extent1.offset, 462);
    assert_eq!(extent1.size, 58);

    assert!(matches!(
        decoder.nth_image_max_extent(2),
        Err(AvifError::NoImagesRemaining)
    ));

    if !HAS_DECODER {
        return;
    }
    // Reference decode of the full 2-layer primary item (non-progressive mode).
    let mut ref_decoder = get_decoder_with_codec("thumbnails_progressive_lsel.avif", DAV1D);
    assert_eq!(ref_decoder.parse(), Ok(()));
    assert_eq!(ref_decoder.next_image(), Ok(()));
    let ref_image = ref_decoder.image().unwrap();

    // Thumbnail 0 must decode the full 2-layer image, not just layer 0.
    assert_eq!(decoder.next_image(), Ok(()));
    assert!(utils::are_images_equal(decoder.image().unwrap(), ref_image).unwrap());

    // Thumbnail 1 has lsel=0 so it decodes only layer 0 (which differs from the 2-layer image).
    assert_eq!(decoder.next_image(), Ok(()));
    assert!(!utils::are_images_equal(decoder.image().unwrap(), ref_image).unwrap());
}

#[test_matrix(["paris_10bpc.avif", "colors-animated-8bpc.avif"], [DAV1D, NATIVE])]
fn decode_with_default_options(filename: &str, codec: CodecChoice) -> AvifResult<()> {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return Ok(());
    }
    // The native AV1 decoder does not support inter frames (image sequences).
    if codec == NATIVE && filename == "colors-animated-8bpc.avif" {
        return Ok(());
    }
    if !HAS_DECODER {
        return Ok(());
    }
    let mut ref_decoder = get_decoder_with_codec(filename, codec);
    ref_decoder.parse()?;
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.parse()?;
    let options = decoder::DecodeOptions::default();
    let image_count = ref_decoder.image_count();
    for _ in 0..image_count {
        ref_decoder.next_image()?;
        decoder.next_image_with_options(&options)?;
        assert!(utils::are_images_equal(
            decoder.image().unwrap(),
            ref_decoder.image().unwrap()
        )?);
    }
    for index in (0..image_count).rev() {
        ref_decoder.nth_image(index)?;
        decoder.nth_image_with_options(index, &options)?;
        assert!(utils::are_images_equal(
            decoder.image().unwrap(),
            ref_decoder.image().unwrap()
        )?);
    }
    Ok(())
}

// IO that records the byte ranges that are read, to check whether a decode reads any data.
struct TrackingIO {
    data: Vec<u8>,
    reads: Rc<RefCell<Vec<(usize, usize)>>>,
}

impl decoder::IO for TrackingIO {
    fn read(&mut self, offset: u64, max_read_size: usize) -> AvifResult<&[u8]> {
        let start = usize::try_from(offset).map_err(|_| AvifError::IoError)?;
        if start > self.data.len() {
            return Err(AvifError::IoError);
        }
        let ssize = std::cmp::min(max_read_size, self.data.len() - start);
        let end = start + ssize;
        self.reads.borrow_mut().push((start, end));
        Ok(&self.data[start..end])
    }

    fn size_hint(&self) -> u64 {
        self.data.len() as u64
    }

    fn persistent(&self) -> bool {
        true
    }
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_grid_selective_io_and_corrupted_unused_cells(
    codec: CodecChoice,
) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    // Cell extents in sofa_grid1x5_420.avif (1x5 grid, each cell 1024x154, total 1024x770):
    // Cell 0: [578, 3258), rows 0..154
    // Cell 1: [3258, 10643), rows 154..308
    // Cell 2: [10643, 17846), rows 308..462
    // Cell 3: [17846, 22151), rows 462..616
    // Cell 4: [22151, 25409), rows 616..770
    let cell_ranges: [(usize, usize); 5] = [
        (578, 3258),
        (3258, 10643),
        (10643, 17846),
        (17846, 22151),
        (22151, 25409),
    ];
    let original_data =
        std::fs::read(get_test_file("sofa_grid1x5_420.avif")).expect("Unable to read file");

    let mut ref_decoder = decoder_with_codec(codec);
    ref_decoder.set_io_vec(original_data.clone());
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;

    // Case 1: Crop strictly inside Cell 2 (rows 320..420).
    let crop_cell2 = CropRect {
        x: 10,
        y: 320,
        width: 100,
        height: 100,
    };
    let opts_cell2 = decoder::DecodeOptions {
        crop_rect: Some(crop_cell2),
        ..Default::default()
    };
    let reads = Rc::new(RefCell::new(Vec::new()));
    let mut tracking_decoder = decoder_with_codec(codec);
    tracking_decoder.set_io(Box::new(TrackingIO {
        data: original_data.clone(),
        reads: reads.clone(),
    }));
    tracking_decoder.parse()?;
    reads.borrow_mut().clear();
    tracking_decoder.nth_image_with_options(0, &opts_cell2)?;
    let recorded_reads = reads.borrow().clone();
    assert!(!recorded_reads.is_empty());
    for (start, end) in &recorded_reads {
        assert!(
            *start >= cell_ranges[2].0 && *end <= cell_ranges[2].1,
            "Unexpected read [{start}, {end}) outside cell 2 {:?}",
            cell_ranges[2]
        );
    }
    let expected_cell2 = crop_reference_image(&ref_full, &crop_cell2)?;
    assert!(utils::are_images_equal(
        tracking_decoder.image().unwrap(),
        &expected_cell2
    )?);

    // Corrupt cells 0, 1, 3, and 4 with 0xFF and verify full decode fails while region decode
    // succeeds via both next_image_with_options and nth_image_with_options.
    let mut corrupted_non_cell2 = original_data.clone();
    for (idx, &(start, end)) in cell_ranges.iter().enumerate() {
        if idx != 2 {
            corrupted_non_cell2[start..end].fill(0xFF);
        }
    }
    let mut full_corrupt_decoder = decoder_with_codec(codec);
    full_corrupt_decoder.set_io_vec(corrupted_non_cell2.clone());
    full_corrupt_decoder.parse()?;
    assert!(full_corrupt_decoder.nth_image(0).is_err());

    let mut region_corrupt_decoder = decoder_with_codec(codec);
    region_corrupt_decoder.set_io_vec(corrupted_non_cell2);
    region_corrupt_decoder.parse()?;
    region_corrupt_decoder.next_image_with_options(&opts_cell2)?;
    assert!(utils::are_images_equal(
        region_corrupt_decoder.image().unwrap(),
        &expected_cell2
    )?);

    // Case 2: Cross-cell crop spanning Cells 1, 2, and 3 (rows 301..500, aligned to 300..499)
    // with odd x, y, width, and height.
    let crop_multi = CropRect {
        x: 11,
        y: 301,
        width: 99,
        height: 199,
    };
    let opts_multi = decoder::DecodeOptions {
        crop_rect: Some(crop_multi),
        ..Default::default()
    };
    let reads_multi = Rc::new(RefCell::new(Vec::new()));
    let mut tracking_multi = decoder_with_codec(codec);
    tracking_multi.set_io(Box::new(TrackingIO {
        data: original_data.clone(),
        reads: reads_multi.clone(),
    }));
    tracking_multi.parse()?;
    reads_multi.borrow_mut().clear();
    tracking_multi.nth_image_with_options(0, &opts_multi)?;
    for (start, end) in reads_multi.borrow().iter() {
        assert!(
            *start >= cell_ranges[1].0 && *end <= cell_ranges[3].1,
            "Unexpected read [{start}, {end}) outside cells 1..=3"
        );
    }
    let expected_multi = crop_reference_image(&ref_full, &crop_multi)?;
    assert!(utils::are_images_equal(
        tracking_multi.image().unwrap(),
        &expected_multi
    )?);

    let mut corrupted_outer = original_data;
    corrupted_outer[cell_ranges[0].0..cell_ranges[0].1].fill(0xFF);
    corrupted_outer[cell_ranges[4].0..cell_ranges[4].1].fill(0xFF);
    let mut outer_corrupt_decoder = decoder_with_codec(codec);
    outer_corrupt_decoder.set_io_vec(corrupted_outer);
    outer_corrupt_decoder.parse()?;
    outer_corrupt_decoder.nth_image_with_options(0, &opts_multi)?;
    assert!(utils::are_images_equal(
        outer_corrupt_decoder.image().unwrap(),
        &expected_multi
    )?);
    Ok(())
}

// The output dimensions of the ImageGrid of sofa_grid1x5_420.avif (at [570, 578)) are patched to
// differ from the 'ispe' dimensions of the grid item. A region decode behaves like a full decode
// followed by a crop, and does not leave the decoder in a bad state if it fails.
#[test_case(1024, 700, DAV1D ; "grid_shorter_than_ispe_dav1d")]
#[test_case(1024, 700, NATIVE ; "grid_shorter_than_ispe_native")]
#[test_case(1000, 770, DAV1D ; "grid_narrower_than_ispe_dav1d")]
#[test_case(1000, 770, NATIVE ; "grid_narrower_than_ispe_native")]
fn region_decode_grid_dimensions_mismatch(
    grid_width: u16,
    grid_height: u16,
    codec: CodecChoice,
) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let mut data =
        std::fs::read(get_test_file("sofa_grid1x5_420.avif")).expect("Unable to read file");
    assert_eq!(data[570..578], [0, 0, 4, 0, 4, 0, 3, 2]);
    data[574..576].copy_from_slice(&grid_width.to_be_bytes());
    data[576..578].copy_from_slice(&grid_height.to_be_bytes());

    let mut ref_decoder = decoder_with_codec(codec);
    ref_decoder.set_io_vec(data.clone());
    ref_decoder.parse()?;
    let ref_full = match ref_decoder.nth_image(0) {
        Ok(()) => Some(ref_decoder.image().unwrap().try_deep_clone()?),
        Err(_) => None,
    };

    let crops = [
        // Within the grid.
        CropRect {
            x: 10,
            y: 320,
            width: 100,
            height: 100,
        },
        // Within the 'ispe' dimensions but not within the grid.
        CropRect {
            x: 990,
            y: 720,
            width: 30,
            height: 40,
        },
    ];
    for crop in crops {
        let mut decoder = decoder_with_codec(codec);
        decoder.set_io_vec(data.clone());
        decoder.parse()?;
        let result = decoder.nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(crop),
                ..Default::default()
            },
        );
        match &ref_full {
            Some(ref_full)
                if crop.x + crop.width <= ref_full.width
                    && crop.y + crop.height <= ref_full.height =>
            {
                assert!(result.is_ok(), "Unexpected failure for crop {crop:?}");
                assert!(utils::are_images_equal(
                    decoder.image().unwrap(),
                    &crop_reference_image(ref_full, &crop)?
                )?);
            }
            _ => assert!(result.is_err(), "Unexpected success for crop {crop:?}"),
        }
        // A full decode still behaves as with a fresh decoder.
        match &ref_full {
            Some(ref_full) => {
                decoder.nth_image(0)?;
                assert!(utils::are_images_equal(decoder.image().unwrap(), ref_full)?);
            }
            None => assert!(decoder.nth_image(0).is_err()),
        }
    }
    Ok(())
}

#[test_matrix(
    [
        "sofa_grid1x5_420.avif",
        "color_grid_alpha_grid_shared_tiles.avif",
        "color_grid_alpha_nogrid.avif",
        "color_grid_alpha_grid_gainmap_nogrid.avif"
    ],
    [DAV1D, NATIVE]
)]
fn region_decode_existing_grid_files(filename: &str, codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let mut ref_decoder = get_decoder_with_codec(filename, codec);
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;
    let w = ref_full.width;
    let h = ref_full.height;

    let crops = [
        // Top-left quarter.
        CropRect {
            x: 0,
            y: 0,
            width: w / 2,
            height: h / 2,
        },
        // Centered, with odd x, y, width and height.
        CropRect {
            x: (w / 4) | 1,
            y: (h / 4) | 1,
            width: (w / 2) | 1,
            height: (h / 2) | 1,
        },
        // Bottom-right third.
        CropRect {
            x: w - (w / 3),
            y: h - (h / 3),
            width: w / 3,
            height: h / 3,
        },
        // Bottom-right corner, only in the last cell (the first decoded cell is not cell 0).
        CropRect {
            x: w - 3,
            y: h - 3,
            width: 3,
            height: 3,
        },
    ];

    for crop in crops {
        let mut decoder = get_decoder_with_codec(filename, codec);
        decoder.parse()?;
        decoder.nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(crop),
                ..Default::default()
            },
        )?;
        let expected = crop_reference_image(&ref_full, &crop)?;
        assert!(
            utils::are_images_equal(decoder.image().unwrap(), &expected)?,
            "Mismatch for {filename} with crop {crop:?}"
        );
    }

    // Default options (crop_rect: None) decode the full image again after a region decode.
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.parse()?;
    decoder.nth_image_with_options(
        0,
        &decoder::DecodeOptions {
            crop_rect: Some(crops[1]),
            ..Default::default()
        },
    )?;
    decoder.nth_image_with_options(0, &decoder::DecodeOptions::default())?;
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &ref_full
    )?);
    Ok(())
}

// 3x3 grids where the right-most column and the bottom-most row are trimmed (86 instead of 88
// pixels), see tests/data/README.md.
#[test_matrix(["400", "420", "422", "444"], [8, 10, 12], ["", "_alpha"], [DAV1D, NATIVE])]
fn region_decode_grid_matrix(
    yuv_format: &str,
    depth: u8,
    alpha: &str,
    codec: CodecChoice,
) -> AvifResult<()> {
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let filename = format!("region/region_grid_{yuv_format}_{depth}bpc{alpha}.avif");
    let mut ref_decoder = get_decoder_with_codec(&filename, codec);
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;
    assert_eq!((ref_full.width, ref_full.height), (262, 262));
    assert_eq!(ref_full.depth, depth);
    assert_eq!(ref_full.has_plane(Plane::A), !alpha.is_empty());

    let crops = [
        // Single interior cell (row 1, col 1).
        CropRect {
            x: 100,
            y: 102,
            width: 50,
            height: 48,
        },
        // Cross-cell 2x2 boundary with odd x, y, width, height.
        CropRect {
            x: 75,
            y: 77,
            width: 91,
            height: 93,
        },
        // Right/bottom edge partial cell up to canvas boundary (262, 262).
        CropRect {
            x: 191,
            y: 193,
            width: 71,
            height: 69,
        },
    ];

    let mut decoder = get_decoder_with_codec(&filename, codec);
    decoder.parse()?;
    for crop in crops {
        decoder.nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(crop),
                ..Default::default()
            },
        )?;
        let expected = crop_reference_image(&ref_full, &crop)?;
        assert!(
            utils::are_images_equal(decoder.image().unwrap(), &expected)?,
            "Mismatch for {filename} with crop {crop:?}"
        );
    }
    Ok(())
}

#[cfg(feature = "encoder")]
#[test_case(false, DAV1D ; "single_tile_dav1d")]
#[test_case(false, NATIVE ; "single_tile_native")]
#[test_case(true, DAV1D ; "grid_3x3_dav1d")]
#[test_case(true, NATIVE ; "grid_3x3_native")]
fn region_decode_with_clean_aperture(is_grid: bool, codec: CodecChoice) -> AvifResult<()> {
    if !HAS_ENCODER || !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let settings = encoder::Settings {
        speed: Some(10),
        mutable: encoder::MutableSettings {
            quality: 100.0,
            quality_alpha: 100.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut enc = encoder::Encoder::create_with_settings(&settings)?;
    let (canvas_w, canvas_h, clap_rect) = if is_grid {
        let mut cells = Vec::new();
        for _ in 0..9 {
            cells.push(generate_gradient_image(
                80,
                80,
                8,
                PixelFormat::Yuv420,
                YuvRange::Full,
                true,
            )?);
        }
        // Canvas 240x240, clap at (20, 30) size 160x150.
        let rect = CropRect {
            x: 20,
            y: 30,
            width: 160,
            height: 150,
        };
        let clap = crabby_avif::utils::clap::CleanAperture::create_from(
            &rect,
            240,
            240,
            PixelFormat::Yuv420,
        )?;
        for cell in &mut cells {
            cell.clap = Some(clap);
        }
        let refs: Vec<&Image> = cells.iter().collect();
        enc.add_image_grid(3, 3, &refs)?;
        (240u32, 240u32, rect)
    } else {
        let mut img =
            generate_gradient_image(120, 160, 8, PixelFormat::Yuv420, YuvRange::Full, true)?;
        let rect = CropRect {
            x: 12,
            y: 14,
            width: 96,
            height: 132,
        };
        img.clap = Some(crabby_avif::utils::clap::CleanAperture::create_from(
            &rect,
            120,
            160,
            PixelFormat::Yuv420,
        )?);
        enc.add_image(&img)?;
        (120u32, 160u32, rect)
    };
    let edata = enc.finish()?;

    let mut ref_decoder = decoder_with_codec(codec);
    ref_decoder.set_io_vec(edata.clone());
    ref_decoder.parse()?;
    let orig_clap = ref_decoder.image().unwrap().clap;
    assert!(orig_clap.is_some());
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;

    let mut decoder = decoder_with_codec(codec);
    decoder.set_io_vec(edata);
    decoder.parse()?;

    // User crop with odd (x, y) inside clap_rect: (5, 7, 61, 59).
    // Composed with clap_rect (even x, y): (clap.x + 5, clap.y + 7), aligned down to
    // (clap.x + 4, clap.y + 6).
    let user_crop = CropRect {
        x: 5,
        y: 7,
        width: 61,
        height: 59,
    };
    decoder.nth_image_with_options(
        0,
        &decoder::DecodeOptions {
            crop_rect: Some(user_crop),
            ..Default::default()
        },
    )?;
    let decoded = decoder.image().unwrap();
    assert_eq!(decoded.width, 61);
    assert_eq!(decoded.height, 59);
    // clap must be cleared on the cropped output image.
    assert!(decoded.clap.is_none());

    let expected_unaligned = CropRect {
        x: clap_rect.x + user_crop.x,
        y: clap_rect.y + user_crop.y,
        width: user_crop.width,
        height: user_crop.height,
    };
    let expected = crop_reference_image(&ref_full, &expected_unaligned)?;
    assert!(utils::are_images_equal(decoded, &expected)?);

    // nth_image_properties(0) must still report original uncropped dimensions and clap.
    let props = decoder.nth_image_properties(0)?;
    assert_eq!(props.width, canvas_w);
    assert_eq!(props.height, canvas_h);
    assert_eq!(props.clap, orig_clap);

    // A crop_rect that fits in canvas_w x canvas_h but exceeds clap_rect must be rejected!
    let out_of_clap = CropRect {
        x: clap_rect.width - 4,
        y: 0,
        width: 8,
        height: 10,
    };
    assert!(decoder
        .nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(out_of_clap),
                ..Default::default()
            }
        )
        .is_err());

    // Subsequent uncropped decode restores original uncropped dimensions and clap.
    decoder.nth_image(0)?;
    let uncropped = decoder.image().unwrap();
    assert_eq!(uncropped.width, canvas_w);
    assert_eq!(uncropped.height, canvas_h);
    assert_eq!(uncropped.clap, orig_clap);
    assert!(utils::are_images_equal(uncropped, &ref_full)?);
    Ok(())
}

#[cfg(feature = "encoder")]
#[test_matrix([DAV1D, NATIVE])]
fn region_decode_with_invalid_clean_aperture(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_ENCODER || !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let settings = encoder::Settings {
        speed: Some(10),
        mutable: encoder::MutableSettings {
            quality: 100.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut enc = encoder::Encoder::create_with_settings(&settings)?;
    let mut img = generate_gradient_image(120, 160, 8, PixelFormat::Yuv420, YuvRange::Full, true)?;
    img.clap = Some(crabby_avif::utils::clap::CleanAperture::create_from(
        &CropRect {
            x: 12,
            y: 14,
            width: 96,
            height: 132,
        },
        120,
        160,
        PixelFormat::Yuv420,
    )?);
    enc.add_image(&img)?;
    let mut edata = enc.finish()?;
    // The encoder rejects invalid clean apertures, so make it invalid afterwards by giving it a
    // non-integer width of 97/2.
    let clap_offset = edata
        .windows(4)
        .position(|window| window == b"clap")
        .unwrap();
    edata[clap_offset + 4..clap_offset + 8].copy_from_slice(&97u32.to_be_bytes());
    edata[clap_offset + 8..clap_offset + 12].copy_from_slice(&2u32.to_be_bytes());

    let mut ref_decoder = decoder_with_codec(codec);
    ref_decoder.set_io_vec(edata.clone());
    ref_decoder.parse()?;
    assert!(ref_decoder.image().unwrap().clap.is_some());
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;

    // The region is outside the bounds of any valid clean aperture of that size.
    let user_crop = CropRect {
        x: 6,
        y: 8,
        width: 110,
        height: 140,
    };
    let options = decoder::DecodeOptions {
        crop_rect: Some(user_crop),
        ..Default::default()
    };

    // StrictnessFlag::ClapValid is set by default.
    let mut decoder = decoder_with_codec(codec);
    decoder.set_io_vec(edata.clone());
    decoder.parse()?;
    assert!(matches!(
        decoder.nth_image_with_options(0, &options),
        Err(AvifError::BmffParseFailed(_))
    ));

    // Without StrictnessFlag::ClapValid, the invalid clean aperture is ignored and the region
    // is relative to the whole image.
    let mut decoder = decoder_with_codec(codec);
    decoder.settings.strictness =
        decoder::Strictness::SpecificExclude(vec![decoder::StrictnessFlag::ClapValid]);
    decoder.set_io_vec(edata);
    decoder.parse()?;
    decoder.nth_image_with_options(0, &options)?;
    let decoded = decoder.image().unwrap();
    assert_eq!(decoded.width, user_crop.width);
    assert_eq!(decoded.height, user_crop.height);
    assert!(decoded.clap.is_none());
    assert!(utils::are_images_equal(
        decoded,
        &crop_reference_image(&ref_full, &user_crop)?
    )?);
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_cache_and_state_transitions(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let data = std::fs::read(get_test_file("sofa_grid1x5_420.avif")).expect("Unable to read file");
    let mut ref_decoder = decoder_with_codec(codec);
    ref_decoder.set_io_vec(data.clone());
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;

    let reads = Rc::new(RefCell::new(Vec::new()));
    let mut decoder = decoder_with_codec(codec);
    decoder.set_io(Box::new(TrackingIO {
        data,
        reads: reads.clone(),
    }));
    decoder.parse()?;

    let crop1 = CropRect {
        x: 20,
        y: 160,
        width: 80,
        height: 60,
    };
    let crop2 = CropRect {
        x: 100,
        y: 480,
        width: 120,
        height: 90,
    };
    let opts1 = decoder::DecodeOptions {
        crop_rect: Some(crop1),
        ..Default::default()
    };
    let opts2 = decoder::DecodeOptions {
        crop_rect: Some(crop2),
        ..Default::default()
    };

    reads.borrow_mut().clear();
    decoder.nth_image_with_options(0, &opts1)?;
    assert!(!reads.borrow().is_empty());
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &crop_reference_image(&ref_full, &crop1)?
    )?);

    // Repeating the exact same frame and crop_rect is a cache hit (zero IO reads).
    reads.borrow_mut().clear();
    decoder.nth_image_with_options(0, &opts1)?;
    assert!(reads.borrow().is_empty());

    // Changing crop_rect on the same frame re-decodes and produces crop2.
    decoder.nth_image_with_options(0, &opts2)?;
    assert!(!reads.borrow().is_empty());
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &crop_reference_image(&ref_full, &crop2)?
    )?);

    // A failed next_image() past the last image does not invalidate the decoded frame.
    assert!(decoder.next_image().is_err());
    reads.borrow_mut().clear();
    decoder.nth_image_with_options(0, &opts2)?;
    assert!(reads.borrow().is_empty());
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &crop_reference_image(&ref_full, &crop2)?
    )?);

    // Switching back to uncropped nth_image(0) restores the full frame.
    decoder.nth_image(0)?;
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &ref_full
    )?);
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_single_tile_and_overlay(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    // Single-tile still images and iovl overlays.
    for (filename, is_overlay) in [
        ("paris_10bpc.avif", false),
        ("alpha.avif", false),
        ("overlay_exact_bounds.avif", true),
        ("overlay_with_border.avif", true),
    ] {
        if is_overlay && !HAS_NON_ANDROID_DECODER {
            continue;
        }
        let mut ref_decoder = get_decoder_with_codec(filename, codec);
        if is_overlay {
            ref_decoder.settings.strictness = decoder::Strictness::None;
        }
        ref_decoder.parse()?;
        ref_decoder.nth_image(0)?;
        let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;
        let crop = CropRect {
            x: (ref_full.width / 5) | 1,
            y: (ref_full.height / 5) | 1,
            width: ref_full.width / 2,
            height: ref_full.height / 2,
        };
        let mut decoder = get_decoder_with_codec(filename, codec);
        if is_overlay {
            decoder.settings.strictness = decoder::Strictness::None;
        }
        decoder.parse()?;
        decoder.next_image_with_options(&decoder::DecodeOptions {
            crop_rect: Some(crop),
            ..Default::default()
        })?;
        assert!(
            utils::are_images_equal(
                decoder.image().unwrap(),
                &crop_reference_image(&ref_full, &crop)?
            )?,
            "Mismatch on {filename}"
        );
    }
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_sato_16bit(codec: CodecChoice) -> AvifResult<()> {
    // 16-bit Sample Transform ('sato').
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    for filename in ["weld_sato_8plus8bit.avif", "weld_sato_8plus8bit_alpha.avif"] {
        let mut ref_decoder = get_decoder_with_codec(filename, codec);
        ref_decoder.settings.allow_sample_transform = true;
        ref_decoder.parse()?;
        ref_decoder.nth_image(0)?;
        let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;
        let crop = CropRect {
            x: 7,
            y: 9,
            width: ref_full.width / 2,
            height: ref_full.height / 2,
        };
        let mut decoder = get_decoder_with_codec(filename, codec);
        decoder.settings.allow_sample_transform = true;
        decoder.parse()?;
        decoder.nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(crop),
                ..Default::default()
            },
        )?;
        assert_eq!(decoder.image().unwrap().depth, 16);
        assert!(utils::are_images_equal(
            decoder.image().unwrap(),
            &crop_reference_image(&ref_full, &crop)?
        )?);
    }
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_thumbnails(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    // Multi-thumbnail source (thumbnail 0 is 2x1 grid + per-tile alpha, thumbnail 1 is single
    // item).
    let mut ref_thumb = get_decoder_with_codec("thumbnails_grid_per_tile_alpha.avif", codec);
    ref_thumb.settings.source = decoder::Source::Thumbnail;
    ref_thumb.parse()?;
    ref_thumb.nth_image(0)?;
    let ref_thumb0 = ref_thumb.image().unwrap().try_deep_clone()?;
    ref_thumb.nth_image(1)?;
    let ref_thumb1 = ref_thumb.image().unwrap().try_deep_clone()?;

    let mut thumb_decoder = get_decoder_with_codec("thumbnails_grid_per_tile_alpha.avif", codec);
    thumb_decoder.settings.source = decoder::Source::Thumbnail;
    thumb_decoder.parse()?;
    let crop_t0 = CropRect {
        x: 130,
        y: 20,
        width: 100,
        height: 120,
    };
    thumb_decoder.nth_image_with_options(
        0,
        &decoder::DecodeOptions {
            crop_rect: Some(crop_t0),
            ..Default::default()
        },
    )?;
    assert!(utils::are_images_equal(
        thumb_decoder.image().unwrap(),
        &crop_reference_image(&ref_thumb0, &crop_t0)?
    )?);

    let crop_t1 = CropRect {
        x: 8,
        y: 10,
        width: 40,
        height: 50,
    };
    thumb_decoder.nth_image_with_options(
        1,
        &decoder::DecodeOptions {
            crop_rect: Some(crop_t1),
            ..Default::default()
        },
    )?;
    assert!(utils::are_images_equal(
        thumb_decoder.image().unwrap(),
        &crop_reference_image(&ref_thumb1, &crop_t1)?
    )?);
    Ok(())
}

// The native AV1 decoder does not support inter frames (image sequences), so this test only runs
// with dav1d.
#[test]
fn region_decode_sequence() -> AvifResult<()> {
    if !HAS_DECODER || !cfg!(feature = "dav1d") {
        return Ok(());
    }
    // Animated sequence ('avis') via both next_image_with_options and nth_image_with_options.
    let mut ref_anim = get_decoder_with_codec("colors-animated-8bpc.avif", DAV1D);
    ref_anim.parse()?;
    let mut ref_frames = Vec::new();
    for _ in 0..5 {
        ref_anim.next_image()?;
        ref_frames.push(ref_anim.image().unwrap().try_deep_clone()?);
    }
    let anim_crop = CropRect {
        x: 5,
        y: 7,
        width: ref_frames[0].width / 2,
        height: ref_frames[0].height / 2,
    };
    let anim_opts = decoder::DecodeOptions {
        crop_rect: Some(anim_crop),
        ..Default::default()
    };

    let mut anim_next = get_decoder_with_codec("colors-animated-8bpc.avif", DAV1D);
    anim_next.parse()?;
    for ref_frame in &ref_frames {
        anim_next.next_image_with_options(&anim_opts)?;
        assert!(utils::are_images_equal(
            anim_next.image().unwrap(),
            &crop_reference_image(ref_frame, &anim_crop)?
        )?);
    }

    let mut anim_nth = get_decoder_with_codec("colors-animated-8bpc.avif", DAV1D);
    anim_nth.parse()?;
    for &idx in &[3usize, 1, 4, 0] {
        anim_nth.nth_image_with_options(idx as u32, &anim_opts)?;
        assert!(utils::are_images_equal(
            anim_nth.image().unwrap(),
            &crop_reference_image(&ref_frames[idx], &anim_crop)?
        )?);
    }
    Ok(())
}

#[cfg(all(feature = "encoder", feature = "satofloat"))]
#[test_matrix([DAV1D, NATIVE])]
fn region_decode_sato_float32(codec: CodecChoice) -> AvifResult<()> {
    // MediaCodec decodes the 12-bit inputs of the Float32b recipe to 8 bits.
    if !HAS_ENCODER || !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let image_metadata = Image {
        width: 8,
        height: 8,
        depth: 8,
        yuv_format: PixelFormat::Yuv444,
        yuv_range: YuvRange::Full,
        ..Default::default()
    };
    let mut float_data = Vec::new();
    for i in 0..64 {
        float_data.push((i as f32) * 0.25 + 1.0);
    }
    let settings = encoder::Settings {
        speed: Some(10),
        mutable: encoder::MutableSettings {
            quality: 100.0,
            ..Default::default()
        },
        recipe: encoder::Recipe::Float32b,
        ..Default::default()
    };
    let mut enc = encoder::Encoder::create_with_settings(&settings)?;
    enc.add_image_float(
        &image_metadata,
        [
            Some(float_data.as_slice()),
            Some(float_data.as_slice()),
            Some(float_data.as_slice()),
            None,
        ],
    )?;
    let encoded = enc.finish()?;

    let crop = CropRect {
        x: 2,
        y: 3,
        width: 4,
        height: 3,
    };
    let mut decoder = decoder_with_codec(codec);
    decoder.set_io_vec(encoded);
    decoder.settings.allow_sample_transform = true;
    decoder.parse()?;
    decoder.nth_image_with_options(
        0,
        &decoder::DecodeOptions {
            crop_rect: Some(crop),
            ..Default::default()
        },
    )?;
    assert_eq!(decoder.image().unwrap().width, 4);
    assert_eq!(decoder.image().unwrap().height, 3);
    let planes = decoder.image_float()?;
    let y_plane = planes[Plane::Y as usize].as_ref().unwrap();
    assert_eq!(y_plane.len(), 12);
    for row in 0..3usize {
        for col in 0..4usize {
            let expected = float_data[(row + 3) * 8 + (col + 2)];
            assert_eq!(y_plane[row * 4 + col], expected);
        }
    }
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_gainmap(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    // 1. Gainmap-only region decode succeeds.
    let mut ref_gm_decoder = get_decoder_with_codec("seine_sdr_gainmap_srgb.avif", codec);
    ref_gm_decoder.settings.image_content_to_decode = ImageContentType::GainMap;
    ref_gm_decoder.parse()?;
    ref_gm_decoder.nth_image(0)?;
    let ref_gm = ref_gm_decoder.gainmap().image.try_deep_clone()?;

    let gm_crop = CropRect {
        x: 15,
        y: 25,
        width: 100,
        height: 80,
    };
    let gm_opts = decoder::DecodeOptions {
        crop_rect: Some(gm_crop),
        ..Default::default()
    };
    let mut gm_decoder = get_decoder_with_codec("seine_sdr_gainmap_srgb.avif", codec);
    gm_decoder.settings.image_content_to_decode = ImageContentType::GainMap;
    gm_decoder.parse()?;
    gm_decoder.nth_image_with_options(0, &gm_opts)?;
    assert_eq!(gm_decoder.image().unwrap().row_bytes[0], 0);
    assert!(utils::are_images_equal(
        &gm_decoder.gainmap().image,
        &crop_reference_image(&ref_gm, &gm_crop)?
    )?);

    // 2. Decoding both Color and GainMap with crop_rect when gainmap is present fails.
    for content in [ImageContentType::ColorAndGainMap, ImageContentType::All] {
        let mut both_decoder = get_decoder_with_codec("seine_sdr_gainmap_srgb.avif", codec);
        both_decoder.settings.image_content_to_decode = content;
        both_decoder.parse()?;
        assert!(both_decoder.nth_image_with_options(0, &gm_opts).is_err());
    }

    // 3. ImageContentType::All on an image WITHOUT a gainmap succeeds with crop_rect.
    let mut ref_no_gm_decoder = get_decoder_with_codec("paris_10bpc.avif", codec);
    ref_no_gm_decoder.parse()?;
    ref_no_gm_decoder.nth_image(0)?;
    let ref_no_gm = ref_no_gm_decoder.image().unwrap().try_deep_clone()?;
    let no_gm_crop = CropRect {
        x: 4,
        y: 4,
        width: 32,
        height: 32,
    };
    let mut no_gm_decoder = get_decoder_with_codec("paris_10bpc.avif", codec);
    no_gm_decoder.settings.image_content_to_decode = ImageContentType::All;
    no_gm_decoder.parse()?;
    no_gm_decoder.nth_image_with_options(
        0,
        &decoder::DecodeOptions {
            crop_rect: Some(no_gm_crop),
            ..Default::default()
        },
    )?;
    assert!(utils::are_images_equal(
        no_gm_decoder.image().unwrap(),
        &crop_reference_image(&ref_no_gm, &no_gm_crop)?
    )?);
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn region_decode_error_cases(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    // allow_incremental + crop_rect fails.
    let opts = decoder::DecodeOptions {
        crop_rect: Some(CropRect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        }),
        ..Default::default()
    };
    let mut inc_decoder = get_decoder_with_codec("sofa_grid1x5_420.avif", codec);
    inc_decoder.settings.allow_incremental = true;
    inc_decoder.parse()?;
    assert!(inc_decoder.next_image_with_options(&opts).is_err());

    // Invalid crop rectangles fail.
    let mut bad_crop_decoder = get_decoder_with_codec("sofa_grid1x5_420.avif", codec);
    bad_crop_decoder.parse()?;
    let w = bad_crop_decoder.image().unwrap().width;
    let h = bad_crop_decoder.image().unwrap().height;
    let invalid_crops = [
        CropRect {
            x: 0,
            y: 0,
            width: 0,
            height: 10,
        },
        CropRect {
            x: 0,
            y: 0,
            width: 10,
            height: 0,
        },
        CropRect {
            x: w,
            y: 0,
            width: 1,
            height: 1,
        },
        CropRect {
            x: 0,
            y: h,
            width: 1,
            height: 1,
        },
        CropRect {
            x: w - 5,
            y: 0,
            width: 6,
            height: 10,
        },
        CropRect {
            x: u32::MAX,
            y: 0,
            width: 2,
            height: 2,
        },
    ];
    for bad in invalid_crops {
        assert!(
            bad_crop_decoder
                .nth_image_with_options(
                    0,
                    &decoder::DecodeOptions {
                        crop_rect: Some(bad),
                        ..Default::default()
                    }
                )
                .is_err(),
            "Expected an error for {bad:?}"
        );
    }
    Ok(())
}

// Region decodes interleaved with full decodes on the same decoder. A full decode leaves planes
// pointing into codec-owned memory, which a region decode must neither read (for example by
// cropping a stale alpha plane) nor expose once the codecs are re-created (Android MediaCodec
// instances are re-created to decode the same still image again).
#[test_matrix(
    [
        "alpha.avif",
        "color_grid_alpha_nogrid.avif",
        "sofa_grid1x5_420.avif"
    ],
    [DAV1D, NATIVE]
)]
fn region_decode_interleaved_with_full_decodes(
    filename: &str,
    codec: CodecChoice,
) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let mut ref_decoder = get_decoder_with_codec(filename, codec);
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;
    let crop = CropRect {
        x: (ref_full.width / 4) | 1,
        y: (ref_full.height / 4) | 1,
        width: ref_full.width / 2,
        height: ref_full.height / 2,
    };
    let expected = crop_reference_image(&ref_full, &crop)?;
    let options = decoder::DecodeOptions {
        crop_rect: Some(crop),
        ..Default::default()
    };

    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.parse()?;
    for _ in 0..2 {
        decoder.nth_image(0)?;
        assert!(utils::are_images_equal(
            decoder.image().unwrap(),
            &ref_full
        )?);
        decoder.nth_image_with_options(0, &options)?;
        assert!(utils::are_images_equal(
            decoder.image().unwrap(),
            &expected
        )?);
    }
    Ok(())
}

#[test_case("white_1x1.avif", decoder::Source::Auto, false, true ; "single item")]
#[test_case("alpha.avif", decoder::Source::Auto, false, true ; "alpha")]
#[test_case("sofa_grid1x5_420.avif", decoder::Source::Auto, false, true ; "grid")]
#[test_case("overlay_yellow_bg.avif", decoder::Source::Auto, false, true ; "overlay")]
#[test_case("seine_sdr_gainmap_srgb.avif", decoder::Source::Auto, false, true ; "gainmap")]
#[test_case("weld_sato_8plus8bit.avif", decoder::Source::Auto, false, true ; "sample transform")]
#[test_case("colors-animated-8bpc.avif", decoder::Source::Auto, false, false ; "image sequence")]
#[test_case("colors-animated-8bpc.avif", decoder::Source::PrimaryItem, false, true ; "image sequence with primary item source")]
#[test_case("progressive/progressive_quality_change.avif", decoder::Source::Auto, false, false ; "progressive")]
#[test_case("progressive/progressive_quality_change.avif", decoder::Source::Auto, true, false ; "progressive allowed")]
#[test_case("progressive/progressive_layered_grid.avif", decoder::Source::Auto, true, false ; "progressive grid")]
#[test_case("progressive/tiger_3layer_1res.avif", decoder::Source::Auto, false, false ; "three layers")]
fn native_decodable(
    filename: &str,
    source: decoder::Source,
    allow_progressive: bool,
    expected_native_decodable: bool,
) {
    let expected_native_decodable = expected_native_decodable && cfg!(feature = "native_av1");
    let mut decoder = get_decoder(filename);
    decoder.settings.strictness = decoder::Strictness::None;
    decoder.settings.source = source;
    decoder.settings.allow_progressive = allow_progressive;
    decoder.settings.allow_sample_transform = true;
    decoder.settings.image_content_to_decode = ImageContentType::All;
    assert!(!decoder.native_decodable());
    assert!(decoder.parse().is_ok());
    assert_eq!(decoder.native_decodable(), expected_native_decodable);
    if expected_native_decodable {
        decoder.settings.codec_choice = NATIVE;
        assert!(decoder.next_image().is_ok());
    }
    // The value is the same after parsing again.
    assert!(decoder.parse().is_ok());
    assert_eq!(decoder.native_decodable(), expected_native_decodable);
}

#[test_case("thumbnails_grid_per_tile_alpha.avif", true ; "grid and single item")]
#[test_case("thumbnails_progressive_lsel.avif", false ; "layered")]
fn native_decodable_thumbnails(filename: &str, expected_native_decodable: bool) {
    let mut decoder = get_decoder(filename);
    decoder.settings.source = decoder::Source::Thumbnail;
    assert!(decoder.parse().is_ok());
    assert_eq!(decoder.image_count(), 2);
    // All the thumbnails are taken into account.
    assert_eq!(
        decoder.native_decodable(),
        expected_native_decodable && cfg!(feature = "native_av1")
    );
}

// The gain map is a 2x2 grid of 64x80 cells while the base and alpha images are single items, so
// each gain map cell is decoded with its own codec instance through decode_tile().
#[test_matrix([DAV1D, NATIVE])]
fn region_decode_gainmap_grid_per_tile(codec: CodecChoice) -> AvifResult<()> {
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let filename = "color_nogrid_alpha_nogrid_gainmap_grid.avif";
    let mut ref_decoder = get_decoder_with_codec(filename, codec);
    ref_decoder.settings.image_content_to_decode = ImageContentType::GainMap;
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_gainmap = ref_decoder.gainmap().image.try_deep_clone()?;
    assert_eq!((ref_gainmap.width, ref_gainmap.height), (128, 160));

    let crops = [
        // Single cell.
        CropRect {
            x: 0,
            y: 0,
            width: 64,
            height: 80,
        },
        // All cells, with odd x, y, width and height.
        CropRect {
            x: 33,
            y: 41,
            width: 61,
            height: 79,
        },
        // Bottom-right cell only (the first decoded cell is not cell 0).
        CropRect {
            x: 64,
            y: 80,
            width: 64,
            height: 80,
        },
        // Bottom row (two cells, the first decoded cell is not cell 0).
        CropRect {
            x: 10,
            y: 90,
            width: 100,
            height: 50,
        },
        // Right column (two non-consecutive cells).
        CropRect {
            x: 70,
            y: 10,
            width: 40,
            height: 120,
        },
    ];
    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.settings.image_content_to_decode = ImageContentType::GainMap;
    decoder.parse()?;
    for crop in crops {
        decoder.nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(crop),
                ..Default::default()
            },
        )?;
        assert!(
            utils::are_images_equal(
                &decoder.gainmap().image,
                &crop_reference_image(&ref_gainmap, &crop)?
            )?,
            "Mismatch for crop {crop:?}"
        );
        // Interleave full decodes.
        decoder.nth_image(0)?;
        assert!(utils::are_images_equal(
            &decoder.gainmap().image,
            &ref_gainmap
        )?);
    }
    Ok(())
}

fn decoded_image(decoder: &decoder::Decoder, gainmap: bool) -> &Image {
    if gainmap {
        &decoder.gainmap().image
    } else {
        decoder.image().unwrap()
    }
}

// The color image and the gain map are grids with different layouts. Region decodes of either one
// only decode the intersecting cells, with both AV1 decoders and with several threads.
#[test_matrix([false, true], [DAV1D, NATIVE], [1, 4])]
fn region_decode_grid_codecs_and_threads(
    gainmap: bool,
    codec: CodecChoice,
    max_threads: u32,
) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let filename = "color_grid_gainmap_different_grid.avif";
    let new_decoder = || {
        let mut decoder = get_decoder_with_codec(filename, codec);
        decoder.settings.image_content_to_decode =
            if gainmap { ImageContentType::GainMap } else { ImageContentType::Color };
        decoder.settings.max_threads = max_threads;
        decoder
    };
    let mut ref_decoder = new_decoder();
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = decoded_image(&ref_decoder, gainmap).try_deep_clone()?;
    let w = ref_full.width;
    let h = ref_full.height;

    let crops = [
        // Top-left quarter.
        CropRect {
            x: 0,
            y: 0,
            width: w / 2,
            height: h / 2,
        },
        // Centered, with odd x, y, width and height.
        CropRect {
            x: (w / 4) | 1,
            y: (h / 4) | 1,
            width: (w / 2) | 1,
            height: (h / 2) | 1,
        },
        // Bottom-right corner, only in the last cell (the first decoded cell is not cell 0).
        CropRect {
            x: w - 3,
            y: h - 3,
            width: 3,
            height: 3,
        },
    ];
    let mut decoder = new_decoder();
    decoder.parse()?;
    for crop in crops {
        decoder.nth_image_with_options(
            0,
            &decoder::DecodeOptions {
                crop_rect: Some(crop),
                ..Default::default()
            },
        )?;
        assert!(
            utils::are_images_equal(
                decoded_image(&decoder, gainmap),
                &crop_reference_image(&ref_full, &crop)?
            )?,
            "Mismatch for crop {crop:?}"
        );
    }
    Ok(())
}

// A next_image() past the last image after a region decode fails without modifying the decoded
// image, which must stay self-consistent (it is exposed through the C API even on failure).
#[test_matrix(["paris_10bpc.avif", "sofa_grid1x5_420.avif"], [DAV1D, NATIVE])]
fn region_decode_then_no_images_remaining(filename: &str, codec: CodecChoice) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(codec) {
        return Ok(());
    }
    let mut ref_decoder = get_decoder_with_codec(filename, codec);
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_full = ref_decoder.image().unwrap().try_deep_clone()?;
    let crop = CropRect {
        x: ref_full.width / 4,
        y: ref_full.height / 4,
        width: ref_full.width / 2,
        height: ref_full.height / 2,
    };
    let expected = crop_reference_image(&ref_full, &crop)?;
    let options = decoder::DecodeOptions {
        crop_rect: Some(crop),
        ..Default::default()
    };

    let mut decoder = get_decoder_with_codec(filename, codec);
    decoder.parse()?;
    decoder.nth_image_with_options(0, &options)?;
    assert!(decoder.next_image().is_err());
    let image = decoder.image().unwrap();
    assert_eq!((image.width, image.height), (crop.width, crop.height));
    assert!(image.clap.is_none());
    assert!(utils::are_images_equal(image, &expected)?);
    assert!(decoder.next_image_with_options(&options).is_err());
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &expected
    )?);

    // Subsequent decodes are not affected.
    decoder.nth_image(0)?;
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &ref_full
    )?);
    decoder.nth_image_with_options(0, &options)?;
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &expected
    )?);
    Ok(())
}

// Region decoding requires the whole file to be available, so it is not supported with
// allow_progressive. Progressive images can still be region decoded without allow_progressive, in
// which case they are decoded as a single image.
// The native AV1 decoder does not support layered images, so this test only runs with dav1d.
#[test_case("progressive_layered_grid.avif")]
#[test_case("tiger_3layer_3res.avif")]
fn region_decode_progressive(filename: &str) -> AvifResult<()> {
    // Progressive decoding is not supported on Android.
    if !HAS_NON_ANDROID_DECODER || !cfg!(feature = "dav1d") {
        return Ok(());
    }
    let path = format!("progressive/{filename}");
    let mut ref_decoder = get_decoder_with_codec(&path, DAV1D);
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;
    let ref_image = ref_decoder.image().unwrap().try_deep_clone()?;
    let (w, h) = (ref_image.width, ref_image.height);
    let crop = CropRect {
        x: (w / 3) | 1,
        y: (h / 3) | 1,
        width: w / 3,
        height: h / 3,
    };
    let options = decoder::DecodeOptions {
        crop_rect: Some(crop),
        ..Default::default()
    };

    let mut decoder = get_decoder_with_codec(&path, DAV1D);
    decoder.parse()?;
    decoder.nth_image_with_options(0, &options)?;
    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        &crop_reference_image(&ref_image, &crop)?
    )?);

    let mut decoder = get_decoder_with_codec(&path, DAV1D);
    decoder.settings.allow_progressive = true;
    decoder.parse()?;
    assert!(decoder.image_count() > 1);
    assert!(decoder.next_image_with_options(&options).is_err());
    assert!(decoder.nth_image_with_options(0, &options).is_err());
    // Full decodes are not affected.
    decoder.nth_image(0)?;
    Ok(())
}

#[test_matrix([DAV1D, NATIVE])]
fn sequence_no_content_when_decoding_gainmap_only(codec: CodecChoice) {
    if !cfg!(feature = "native_av1") && codec == NATIVE {
        return;
    }
    if !HAS_DECODER {
        return;
    }
    let mut decoder = get_decoder_with_codec("colors-animated-8bpc.avif", codec);
    decoder.settings.image_content_to_decode = ImageContentType::GainMap;
    assert_eq!(decoder.parse(), Ok(()));
    assert_eq!(decoder.next_image(), Err(AvifError::NoContent));
}

#[test_matrix(
    [
        "color_grid_alpha_grid_gainmap_nogrid.avif",
        "color_grid_alpha_grid_shared_tiles.avif",
        "sofa_grid1x5_420.avif",
        "color_grid_gainmap_different_grid.avif",
        "grid_1x2_alpha_before_color.avif",
    ],
    [0, 1, 2, 4, 16, u32::MAX]
)]
fn dav1d_grid_threads_parity(filename: &str, max_threads: u32) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(DAV1D) {
        return Ok(());
    }
    let mut ref_decoder = get_decoder_with_codec(filename, DAV1D);
    ref_decoder.settings.image_content_to_decode = ImageContentType::All;
    ref_decoder.settings.max_threads = 1;
    ref_decoder.parse()?;
    ref_decoder.nth_image(0)?;

    let mut decoder = get_decoder_with_codec(filename, DAV1D);
    decoder.settings.image_content_to_decode = ImageContentType::All;
    decoder.settings.max_threads = max_threads;
    decoder.parse()?;
    decoder.nth_image(0)?;

    assert!(utils::are_images_equal(
        decoder.image().unwrap(),
        ref_decoder.image().unwrap(),
    )?);
    if ref_decoder.gainmap_present() {
        assert!(utils::are_images_equal(
            &decoder.gainmap().image,
            &ref_decoder.gainmap().image,
        )?);
    }
    Ok(())
}

#[test_matrix([1, 4], [(578, 3258), (22151, 25409)])]
fn dav1d_grid_corrupt_cell_returns_error(
    max_threads: u32,
    corrupt_range: (usize, usize),
) -> AvifResult<()> {
    if !HAS_DECODER || codec_unavailable(DAV1D) {
        return Ok(());
    }
    let mut data = std::fs::read(get_test_file("sofa_grid1x5_420.avif")).unwrap();
    // Corrupt bytes inside the selected cell payload in mdat (cell 0 or cell 4).
    let (start, end) = corrupt_range;
    for byte in &mut data[start + 32..end - 16] {
        *byte ^= 0xA5;
    }
    let mut decoder = decoder_with_codec(DAV1D);
    decoder.settings.max_threads = max_threads;
    decoder.set_io_vec(data);
    decoder.parse()?;
    assert!(decoder.nth_image(0).is_err());
    Ok(())
}

#[test_matrix([1, 4])]
fn dav1d_grid_progressive_threads(max_threads: u32) -> AvifResult<()> {
    if !HAS_NON_ANDROID_DECODER || codec_unavailable(DAV1D) {
        return Ok(());
    }
    let mut decoder = get_decoder_with_codec("progressive/progressive_layered_grid.avif", DAV1D);
    decoder.settings.allow_progressive = true;
    decoder.settings.max_threads = max_threads;
    decoder.parse()?;
    assert!(decoder.image_count() > 1);
    for _ in 0..decoder.image_count() {
        decoder.next_image()?;
    }
    Ok(())
}
