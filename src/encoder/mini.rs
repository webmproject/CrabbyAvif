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

use crate::encoder::*;
use crate::internal_utils::u32_from_usize;

// Implementation for ISO/IEC 23008-12 3rd edition AMD 2 Low-overhead image file format.
// See drafts at https://www.mpeg.org/standards/MPEG-H/12/.

// Returns true if the image can be encoded with a MinimizedImageBox instead of a full regular MetaBox.
pub fn is_mini_compatible(enc: &Encoder) -> bool {
    // The MinimizedImageBox ("mif3" brand) only supports non-layered, still images.
    if enc.settings.extra_layer_count != 0 || enc.is_sequence() {
        return false;
    }

    let codec_choice = enc.settings.codec_choice.actual();
    match codec_choice {
        // Supported codecs and formats:
        CodecChoice::Aom => {}
        #[cfg(feature = "avm")]
        CodecChoice::Avm => {}

        // TODO: b/456440247 - Implement with JPEG XL.
        _ => return false,
    }

    // TODO: b/434944440 - Return false if there is any sample transform recipe.

    // Check for maximum field values and maximum chunk sizes.

    // width_minus1 and height_minus1
    if enc.image_metadata.width > (1 << 15) || enc.image_metadata.height > (1 << 15) {
        return false;
    }
    // icc_data_size_minus1, exif_data_size_minus1 and xmp_data_size_minus1
    if enc.image_metadata.icc.len() > (1 << 20)
        || enc.image_metadata.exif.len() > (1 << 20)
        || enc.image_metadata.xmp.len() > (1 << 20)
    {
        return false;
    }
    // gainmap_width_minus1 and gainmap_height_minus1
    if enc.gainmap_image_metadata.width > (1 << 15) || enc.gainmap_image_metadata.height > (1 << 15)
    {
        return false;
    }
    // tmap_icc_data_size_minus1
    if enc.alt_image_metadata.icc.len() > (1 << 20) {
        return false;
    }
    // gainmap_metadata_size
    let tmap = &enc.items.iter().find(|item| item.item_type == "tmap");
    if let Some(tmap) = tmap {
        // Minus one because of the prepended version field which is not part of the MinimizedImageBox syntax.
        let Some(metadata_payload_size) = tmap.metadata_payload.len().checked_sub(1) else {
            return false;
        };
        if metadata_payload_size >= (1 << 20) {
            return false;
        }
    }

    // 4:4:4, 4:2:2, 4:2:0 and 4:0:0 are supported by a MinimizedImageBox.
    // chroma_subsampling
    if enc.image_metadata.yuv_format != PixelFormat::Yuv444
        && enc.image_metadata.yuv_format != PixelFormat::Yuv422
        && enc.image_metadata.yuv_format != PixelFormat::Yuv420
        && enc.image_metadata.yuv_format != PixelFormat::Yuv400
    {
        return false;
    }
    // gainmap_chroma_subsampling
    if tmap.is_some()
        && !matches!(
            enc.gainmap_image_metadata.yuv_format,
            PixelFormat::Yuv444 | PixelFormat::Yuv422 | PixelFormat::Yuv420 | PixelFormat::Yuv400
        )
    {
        return false;
    }

    // colour_primaries, transfer_characteristics and matrix_coefficients
    if enc.image_metadata.color_primaries as u16 > 255
        || enc.image_metadata.transfer_characteristics as u16 > 255
        || enc.image_metadata.matrix_coefficients as u16 > 255
    {
        return false;
    }
    // gainmap_colour_primaries, gainmap_transfer_characteristics and gainmap_matrix_coefficients
    if tmap.is_some()
        && (enc.gainmap_image_metadata.color_primaries as u16 > 255
            || enc.gainmap_image_metadata.transfer_characteristics as u16 > 255
            || enc.gainmap_image_metadata.matrix_coefficients as u16 > 255)
    {
        return false;
    }
    // tmap_colour_primaries, tmap_transfer_characteristics and tmap_matrix_coefficients
    if tmap.is_some()
        && (enc.alt_image_metadata.color_primaries as u16 > 255
            || enc.alt_image_metadata.transfer_characteristics as u16 > 255
            || enc.alt_image_metadata.matrix_coefficients as u16 > 255)
    {
        return false;
    }

    let is_matching_codec_config =
        |codec_configuration: &Option<CodecConfiguration>| match codec_choice {
            CodecChoice::Aom => matches!(codec_configuration, Some(CodecConfiguration::Av1(_))),
            #[cfg(feature = "avm")]
            CodecChoice::Avm => matches!(codec_configuration, Some(CodecConfiguration::Av2(_))),
            _ => false,
        };

    let mut color_item = None;
    for item in &enc.items {
        // Grids are not supported by a MinimizedImageBox.
        if item.grid.is_some() {
            return false;
        }

        if item.id == enc.primary_item_id {
            assert!(color_item.is_none());
            color_item = Some(item);
            // main_item_data_size_minus1
            if item.samples.len() != 1
                || item
                    .samples
                    .first()
                    .is_none_or(|s| s.sample_data().map_or(true, |d| d.len() > (1 << 28)))
            {
                return false;
            }
            if !is_matching_codec_config(&item.codec_configuration) {
                return false;
            }
            continue; // The primary item can be stored in the MinimizedImageBox.
        }
        if item.category == Category::Alpha && item.iref_to_id == Some(enc.primary_item_id) {
            // alpha_item_data_size
            if item.samples.len() != 1
                || item
                    .samples
                    .first()
                    .is_none_or(|s| s.sample_data().map_or(true, |d| d.len() >= (1 << 28)))
            {
                return false;
            }
            if !is_matching_codec_config(&item.codec_configuration) {
                return false;
            }
            continue; // The alpha auxiliary item can be stored in the MinimizedImageBox.
        }
        if item.category == Category::Gainmap {
            // gainmap_item_data_size
            if item.samples.len() != 1
                || item
                    .samples
                    .first()
                    .is_none_or(|s| s.sample_data().map_or(true, |d| d.len() >= (1 << 28)))
            {
                return false;
            }
            if !is_matching_codec_config(&item.codec_configuration) {
                return false;
            }
            continue; // The gainmap input image item can be stored in the MinimizedImageBox.
        }
        if item.item_type == "tmap" {
            assert_eq!(item.category, Category::Color); // Cannot be differentiated from the primary item by its itemCategory.
            continue; // The tone mapping derived image item can be represented in the MinimizedImageBox.
        }
        if item.item_type == "mime" && item.infe_name == "XMP" {
            assert_eq!(item.metadata_payload.len(), enc.image_metadata.xmp.len());
            continue; // XMP metadata can be stored in the MinimizedImageBox.
        }
        if item.item_type == "Exif" && item.infe_name == "Exif" {
            assert_eq!(
                item.metadata_payload.len(),
                enc.image_metadata.exif.len() + 4
            );
            // Unknown endianness. It does not matter when comparing to 0.
            let Some(exif_tiff_header_offset) = item.metadata_payload.get(..4) else {
                return false;
            };
            if exif_tiff_header_offset.iter().any(|byte| *byte != 0) {
                return false;
            }
            continue; // Exif metadata can be stored in the MinimizedImageBox if exif_tiff_header_offset is 0.
        }

        // Items besides the color item, the alpha item, the gainmap item and Exif/XMP/ICC/HDR
        // metadata are not directly supported by the MinimizedImageBox.
        return false;
    }
    // A primary item is necessary.
    color_item.is_some()
}

impl Encoder {
    pub(crate) fn write_ftyp_and_mini(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_box("ftyp")?;
        stream.write_string(&String::from("mif3"))?; // unsigned int(32) major_brand;
        stream.write_string(&String::from(match self.settings.codec_choice.actual() {
            CodecChoice::Aom => "avif",
            #[cfg(feature = "avm")]
            CodecChoice::Avm => "av2f",
            _ => return AvifError::not_implemented(),
        }))?; // unsigned int(32) minor_version;
        stream.finish_box()?;
        self.write_mini(stream)
    }

    fn write_mini(&self, stream: &mut OStream) -> AvifResult<()> {
        let has_alpha = self.alpha_present;
        let color_item = self
            .items
            .iter()
            .find(|item| item.id == self.primary_item_id)
            .ok_or(AvifError::UnknownError("primary item not found".into()))?;
        let alpha_item = if has_alpha {
            self.items.iter().find(|item| {
                item.category == Category::Alpha && item.iref_to_id == Some(self.primary_item_id)
            })
        } else {
            None
        };
        let gainmap_item = self
            .items
            .iter()
            .find(|item| item.category == Category::Gainmap);

        let color_data = color_item
            .samples
            .first()
            .ok_or(AvifError::UnknownError("color item has no sample".into()))?
            .sample_data()?;
        let alpha_data = match alpha_item {
            Some(item) => Some(
                item.samples
                    .first()
                    .ok_or(AvifError::UnknownError("alpha item has no sample".into()))?
                    .sample_data()?,
            ),
            None => None,
        };
        let gainmap_data = match gainmap_item {
            Some(item) => Some(
                item.samples
                    .first()
                    .ok_or(AvifError::UnknownError("gainmap item has no sample".into()))?
                    .sample_data()?,
            ),
            None => None,
        };

        let image = &self.image_metadata;
        let gainmap_image = &self.gainmap_image_metadata;

        let alpha_is_premultiplied = image.alpha_premultiplied;
        let has_gainmap = gainmap_item.is_some();
        let has_hdr = has_gainmap; // CrabbyAvif only supports gainmap-based HDR encoding for now.
        let has_icc = !image.icc.is_empty();
        let chroma_subsampling = pixel_format_to_chroma_subsampling(image.yuv_format);

        let default_color_primaries =
            if has_icc { ColorPrimaries::Unspecified } else { ColorPrimaries::Bt709 };
        let default_transfer_characteristics = if has_icc {
            TransferCharacteristics::Unspecified
        } else {
            TransferCharacteristics::Srgb
        };
        let default_matrix_coefficients = if chroma_subsampling == 0 {
            MatrixCoefficients::Unspecified
        } else {
            MatrixCoefficients::Bt601
        };

        let has_explicit_cicp = image.color_primaries != default_color_primaries
            || image.transfer_characteristics != default_transfer_characteristics
            || image.matrix_coefficients != default_matrix_coefficients;

        let float_flag = false;
        let full_range = image.yuv_range == YuvRange::Full;

        // In AV1, the chroma_sample_position syntax element is not present for the YUV 4:2:2 format.
        // Assume that AV1 uses the same 4:2:2 chroma sample location as HEVC and VVC (colocated).
        if image.yuv_format != PixelFormat::Yuv420
            && image.chroma_sample_position != ChromaSamplePosition::Unknown
        {
            // YUV chroma sample position [image.chroma_sample_position] is only supported with 4:2:0 YUV format in AV1.
            return AvifError::invalid_argument();
        }
        // For the YUV 4:2:0 format, assume centered sample position unless specified otherwise.
        let chroma_is_horizontally_centered = image.yuv_format == PixelFormat::Yuv420
            && image.chroma_sample_position != ChromaSamplePosition::Vertical
            && image.chroma_sample_position != ChromaSamplePosition::Colocated;
        let chroma_is_vertically_centered = image.yuv_format == PixelFormat::Yuv420
            && image.chroma_sample_position != ChromaSamplePosition::Colocated;

        let orientation_minus1 = image_irot_imir_to_exif_orientation(image)? - 1;

        let codec_choice = self.settings.codec_choice.actual();
        let (infe_type, codec_config_type, has_explicit_codec_types) =
            match (codec_choice, &color_item.codec_configuration) {
                (CodecChoice::Aom, Some(CodecConfiguration::Av1(_))) => ("av01", "av1C", false),
                #[cfg(feature = "avm")]
                (CodecChoice::Avm, Some(CodecConfiguration::Av2(_))) => ("av02", "av2C", false),
                _ => return AvifError::not_implemented(),
            };

        let serialize_codec_config = |item: &Item| -> AvifResult<Vec<u8>> {
            match (codec_choice, &item.codec_configuration) {
                (CodecChoice::Aom, Some(CodecConfiguration::Av1(config))) => {
                    let mut codec_config_stream = OStream::default();
                    codec_config_stream.try_reserve(4)?;
                    Item::write_av1_codec_config(config, &mut codec_config_stream)?;
                    assert_eq!(codec_config_stream.offset(), 4); // 'av1C' is always 4 byte long.
                    Ok(codec_config_stream.data)
                }
                #[cfg(feature = "avm")]
                (CodecChoice::Avm, Some(CodecConfiguration::Av2(config))) => {
                    let mut codec_config_stream = OStream::default();
                    Item::write_av2_codec_config(config, &mut codec_config_stream)?;
                    Ok(codec_config_stream.data)
                }
                _ => AvifError::not_implemented(),
            }
        };

        let codec_config = serialize_codec_config(color_item)?;
        let alpha_codec_config = match alpha_item {
            Some(item)
                if has_alpha
                    && !alpha_data.unwrap_or(&[]).is_empty()
                    && item.codec_configuration != color_item.codec_configuration =>
            {
                serialize_codec_config(item)?
            }
            _ => Vec::new(),
        };
        let gainmap_codec_config = match gainmap_item {
            Some(item)
                if has_hdr
                    && !gainmap_data.unwrap_or(&[]).is_empty()
                    && item.codec_configuration != color_item.codec_configuration =>
            {
                serialize_codec_config(item)?
            }
            _ => Vec::new(),
        };

        // _minus1 is encoded for these fields.
        assert_ne!(image.width, 0);
        assert_ne!(image.height, 0);
        assert_ne!(color_data.len(), 0);

        let mut large_dimensions_flag = image.width > (1 << 7) || image.height > (1 << 7);
        let codec_config_size = u32_from_usize(codec_config.len())?;
        // 0 if same codec config as main.
        let alpha_codec_config_size = u32_from_usize(alpha_codec_config.len())?;
        let gainmap_codec_config_size = u32_from_usize(gainmap_codec_config.len())?;
        let mut gainmap_metadata_size = 0;
        let large_codec_config_flag = codec_config_size >= (1 << 3)
            || alpha_codec_config_size >= (1 << 3)
            || gainmap_codec_config_size >= (1 << 3);
        let mut large_item_data_flag = color_data.len() > (1 << 15)
            || (alpha_data.is_some() && alpha_data.unwrap().len() >= (1 << 15));
        let mut large_metadata_flag = (has_icc && image.icc.len() > (1 << 10))
            || (!image.exif.is_empty() && image.exif.len() > (1 << 10))
            || (!image.xmp.is_empty() && image.xmp.len() > (1 << 10));

        if has_gainmap {
            // Minus one because of the prepended version field which is not part of the MinimizedImageBox syntax.
            gainmap_metadata_size = self
                .items
                .iter()
                .find(|item| item.item_type == "tmap")
                .ok_or(AvifError::UnknownError("tmap item not found".into()))?
                .metadata_payload
                .len()
                .checked_sub(1)
                .ok_or(AvifError::UnknownError(
                    "tmap metadata payload is empty".into(),
                ))?;

            // _minus1 is encoded for these fields.
            if gainmap_image.width == 0 || gainmap_image.height == 0 {
                return AvifError::invalid_argument();
            }

            large_dimensions_flag = large_dimensions_flag
                || gainmap_image.width > (1 << 7)
                || gainmap_image.height > (1 << 7);
            large_item_data_flag = large_item_data_flag
                || (gainmap_data.is_some() && gainmap_data.unwrap().len() >= (1 << 15));
            large_metadata_flag = large_metadata_flag
                || (!self.alt_image_metadata.icc.is_empty()
                    && self.alt_image_metadata.icc.len() > (1 << 10))
                || gainmap_metadata_size >= (1 << 10);
            // gainmap_image.icc is ignored.
        }

        stream.start_box("mini")?;
        stream.write_bits(0, 2)?; // bit(2) version = 0;

        // flags
        stream.write_bool(has_explicit_codec_types)?; // bit(1) explicit_codec_types_flag;
        stream.write_bool(float_flag)?; // bit(1) float_flag;
        stream.write_bool(full_range)?; // bit(1) full_range_flag;
        stream.write_bool(has_alpha)?; // bit(1) alpha_flag;
        stream.write_bool(has_explicit_cicp)?; // bit(1) explicit_cicp_flag;
        stream.write_bool(has_hdr)?; // bit(1) hdr_flag;
        stream.write_bool(has_icc)?; // bit(1) icc_flag;
        stream.write_bool(!image.exif.is_empty())?; // bit(1) exif_flag;
        stream.write_bool(!image.xmp.is_empty())?; // bit(1) xmp_flag;

        stream.write_bits(chroma_subsampling, 2)?; // bit(2) chroma_subsampling;
        stream.write_bits(orientation_minus1.into(), 3)?; // bit(3) orientation_minus1;

        // Spatial extents
        stream.write_bool(large_dimensions_flag)?; // bit(1) large_dimensions_flag;
        stream.write_bits(image.width - 1, if large_dimensions_flag { 15 } else { 7 })?; // unsigned int(large_dimensions_flag ? 15 : 7) width_minus1;
        stream.write_bits(image.height - 1, if large_dimensions_flag { 15 } else { 7 })?; // unsigned int(large_dimensions_flag ? 15 : 7) height_minus1;

        // Pixel information
        if chroma_subsampling == 1 || chroma_subsampling == 2 {
            stream.write_bool(chroma_is_horizontally_centered)?; // bit(1) chroma_is_horizontally_centered;
        }
        if chroma_subsampling == 1 {
            stream.write_bool(chroma_is_vertically_centered)?; // bit(1) chroma_is_vertically_centered;
        }

        if float_flag {
            // bit(2) bit_depth_log2_minus4;
            return AvifError::not_implemented();
        } else {
            stream.write_bool(image.depth > 8)?; // bit(1) high_bit_depth_flag;
            if image.depth > 8 {
                stream.write_bits((image.depth - 9).into(), 3)?; // bit(3) bit_depth_minus9;
            }
        }

        if has_alpha {
            stream.write_bool(alpha_is_premultiplied)?; // bit(1) alpha_is_premultiplied;
        }

        // Colour properties
        if has_explicit_cicp {
            stream.write_bits(image.color_primaries as u32, 8)?; // bit(8) colour_primaries;
            stream.write_bits(image.transfer_characteristics as u32, 8)?; // bit(8) transfer_characteristics;
            if chroma_subsampling != 0 {
                stream.write_bits(image.matrix_coefficients as u32, 8)?; // bit(8) matrix_coefficients;
            } else if image.matrix_coefficients != MatrixCoefficients::Unspecified {
                return AvifError::invalid_argument();
            }
        }

        if has_explicit_codec_types {
            stream.write_str(infe_type)?; // bit(32) infe_type;
            stream.write_str(codec_config_type)?; // bit(32) codec_config_type;
        }

        // High Dynamic Range properties
        let mut tmap_icc_size = 0;
        if has_hdr {
            stream.write_bool(has_gainmap)?; // bit(1) gainmap_flag;
            if has_gainmap {
                let tmap = &self.alt_image_metadata;
                let gainmap = &self.gainmap_image_metadata;
                let gainmap_dimension_same_as_main_item_flag =
                    gainmap.width == image.width && gainmap.height == image.height;
                stream.write_bool(gainmap_dimension_same_as_main_item_flag)?; // bit(1) gainmap_dimension_same_as_main_item_flag;
                if !gainmap_dimension_same_as_main_item_flag {
                    stream.write_bits(
                        gainmap.width - 1,
                        if large_dimensions_flag { 15 } else { 7 },
                    )?; // unsigned int(large_dimensions_flag ? 15 : 7) gainmap_width_minus1;
                    stream.write_bits(
                        gainmap.height - 1,
                        if large_dimensions_flag { 15 } else { 7 },
                    )?; // unsigned int(large_dimensions_flag ? 15 : 7) gainmap_height_minus1;
                }
                stream.write_bits(gainmap.matrix_coefficients as u32, 8)?; // bit(8) gainmap_matrix_coefficients;
                stream.write_bool(gainmap.yuv_range == YuvRange::Full)?; // bit(1) gainmap_full_range_flag;
                let gainmap_chroma_subsampling =
                    pixel_format_to_chroma_subsampling(gainmap.yuv_format);
                stream.write_bits(gainmap_chroma_subsampling, 2)?; // bit(1) gainmap_chroma_subsampling;
                if gainmap_chroma_subsampling == 1 || gainmap_chroma_subsampling == 2 {
                    stream.write_bool(
                        gainmap.yuv_format == PixelFormat::Yuv420
                            && gainmap.chroma_sample_position != ChromaSamplePosition::Vertical
                            && gainmap.chroma_sample_position != ChromaSamplePosition::Colocated,
                    )?; // bit(1) gainmap_chroma_is_horizontally_centered;
                }
                if gainmap_chroma_subsampling == 1 {
                    stream.write_bool(
                        gainmap.yuv_format == PixelFormat::Yuv420
                            && gainmap.chroma_sample_position != ChromaSamplePosition::Colocated,
                    )?; // bit(1) gainmap_chroma_is_vertically_centered;
                }

                let gainmap_float_flag = false;
                stream.write_bool(gainmap_float_flag)?; // bit(1) gainmap_float_flag;
                if gainmap_float_flag {
                    // bit(2) gainmap_bit_depth_log2_minus4;
                    return AvifError::not_implemented();
                } else {
                    stream.write_bool(gainmap.depth > 8)?; // bit(1) gainmap_high_bit_depth_flag;
                    if gainmap.depth > 8 {
                        stream.write_bits((gainmap.depth - 9).into(), 3)?; // bit(3) gainmap_bit_depth_minus9;
                    }
                }

                tmap_icc_size = self.alt_image_metadata.icc.len();
                stream.write_bool(tmap_icc_size != 0)?; // bit(1) tmap_icc_flag;
                let tmap_has_explicit_cicp = tmap.color_primaries != ColorPrimaries::Bt709
                    || tmap.transfer_characteristics != TransferCharacteristics::Srgb
                    || tmap.matrix_coefficients != MatrixCoefficients::Bt601
                    || tmap.yuv_range != YuvRange::Full;
                stream.write_bool(tmap_has_explicit_cicp)?; // bit(1) tmap_explicit_cicp_flag;
                if tmap_has_explicit_cicp {
                    stream.write_bits(tmap.color_primaries as u32, 8)?; // bit(8) tmap_colour_primaries;
                    stream.write_bits(tmap.transfer_characteristics as u32, 8)?; // bit(8) tmap_transfer_characteristics;
                    stream.write_bits(tmap.matrix_coefficients as u32, 8)?; // bit(8) tmap_matrix_coefficients;
                    stream.write_bool(tmap.yuv_range == YuvRange::Full)?; // bit(8) tmap_full_range_flag;
                }
                // gainmap.icc is ignored.
            }

            write_mini_hdr_properties(image, stream)?;
            if has_gainmap {
                write_mini_hdr_properties(&self.alt_image_metadata, stream)?;
            }
        }

        // Chunk sizes
        if has_icc || !image.exif.is_empty() || !image.xmp.is_empty() || (has_hdr && has_gainmap) {
            stream.write_bool(large_metadata_flag)?; // bit(1) large_metadata_flag;
        }
        stream.write_bool(large_codec_config_flag)?; // bit(1) large_codec_config_flag;
        stream.write_bool(large_item_data_flag)?; // bit(1) large_item_data_flag;

        if has_icc {
            stream.write_bits(
                u32_from_usize(
                    image
                        .icc
                        .len()
                        .checked_sub(1)
                        .ok_or(AvifError::InvalidArgument)?,
                )?,
                if large_metadata_flag { 20 } else { 10 },
            )?; // unsigned int(large_metadata_flag ? 20 : 10) icc_data_size_minus1;
        }
        if has_hdr && has_gainmap && tmap_icc_size != 0 {
            stream.write_bits(
                u32_from_usize(
                    tmap_icc_size
                        .checked_sub(1)
                        .ok_or(AvifError::InvalidArgument)?,
                )?,
                if large_metadata_flag { 20 } else { 10 },
            )?; // unsigned int(large_metadata_flag ? 20 : 10) tmap_icc_data_size_minus1;
        }

        if has_hdr && has_gainmap {
            stream.write_bits(
                u32_from_usize(gainmap_metadata_size)?,
                if large_metadata_flag { 20 } else { 10 },
            )?; // unsigned int(large_metadata_flag ? 20 : 10) gainmap_metadata_size;
        }
        if has_hdr && has_gainmap {
            stream.write_bits(
                u32_from_usize(
                    gainmap_data
                        .ok_or(AvifError::UnknownError("gainmap data missing".into()))?
                        .len(),
                )?,
                if large_item_data_flag { 28 } else { 15 },
            )?; // unsigned int(large_item_data_flag ? 28 : 15) gainmap_item_data_size;
        }
        if has_hdr && has_gainmap && !gainmap_data.unwrap_or(&[]).is_empty() {
            stream.write_bits(
                gainmap_codec_config_size,
                if large_codec_config_flag { 12 } else { 3 },
            )?; // unsigned int(large_codec_config_flag ? 12 : 3) gainmap_item_codec_config_size;
        }

        stream.write_bits(
            codec_config_size,
            if large_codec_config_flag { 12 } else { 3 },
        )?; // unsigned int(large_codec_config_flag ? 12 : 3) main_item_codec_config_size;
        stream.write_bits(
            u32_from_usize(
                color_data
                    .len()
                    .checked_sub(1)
                    .ok_or(AvifError::InvalidArgument)?,
            )?,
            if large_item_data_flag { 28 } else { 15 },
        )?; // unsigned int(large_item_data_flag ? 28 : 15) main_item_data_size_minus1;

        if has_alpha {
            stream.write_bits(
                u32_from_usize(alpha_data.unwrap_or(&[]).len())?,
                if large_item_data_flag { 28 } else { 15 },
            )?; // unsigned int(large_item_data_flag ? 28 : 15) alpha_item_data_size;
        }
        if has_alpha && !alpha_data.unwrap_or(&[]).is_empty() {
            stream.write_bits(
                alpha_codec_config_size,
                if large_codec_config_flag { 12 } else { 3 },
            )?; // unsigned int(large_codec_config_flag ? 12 : 3) alpha_item_codec_config_size;
        }

        if !image.exif.is_empty() || !image.xmp.is_empty() {
            stream.write_bool(false)?; // unsigned int(1) exif_xmp_compressed_flag
        }
        if !image.exif.is_empty() {
            stream.write_bits(
                u32_from_usize(
                    image
                        .exif
                        .len()
                        .checked_sub(1)
                        .ok_or(AvifError::InvalidArgument)?,
                )?,
                if large_metadata_flag { 20 } else { 10 },
            )?; // unsigned int(large_metadata_flag ? 20 : 10) exif_data_size_minus_one;
        }
        if !image.xmp.is_empty() {
            stream.write_bits(
                u32_from_usize(
                    image
                        .xmp
                        .len()
                        .checked_sub(1)
                        .ok_or(AvifError::InvalidArgument)?,
                )?,
                if large_metadata_flag { 20 } else { 10 },
            )?; // unsigned int(large_metadata_flag ? 20 : 10) xmp_data_size_minus_one;
        }

        // trailing_bits(); // bit padding till byte alignment
        stream.pad()?;
        let header_bytes = stream.offset();

        // Chunks
        if codec_config_size > 0 {
            // unsigned int(8) main_item_codec_config[main_item_codec_config_size];
            stream.write_slice(&codec_config)?;
        }
        if has_alpha && !alpha_data.unwrap_or(&[]).is_empty() && alpha_codec_config_size != 0 {
            // unsigned int(8) alpha_item_codec_config[alpha_item_codec_config_size];
            stream.write_slice(&alpha_codec_config)?;
        }
        if has_hdr && has_gainmap && gainmap_codec_config_size != 0 {
            // unsigned int(8) gainmap_item_codec_config[gainmap_item_codec_config_size];
            stream.write_slice(&gainmap_codec_config)?;
        }

        if has_icc {
            stream.write_slice(&image.icc)?; // unsigned int(8) icc_data[icc_data_size_minus1 + 1];
        }
        if has_hdr && has_gainmap && tmap_icc_size != 0 {
            if self.alt_image_metadata.icc.len() != tmap_icc_size {
                return AvifError::unknown_error("tmap icc size mismatch");
            }
            stream.write_slice(&self.alt_image_metadata.icc)?; // unsigned int(8) tmap_icc_data[tmap_icc_data_size_minus1 + 1];
        }
        if has_hdr && has_gainmap && gainmap_metadata_size != 0 {
            // Minus one because of the prepended version field which is not part of the MinimizedImageBox syntax.
            let gainmap_metadata = self
                .items
                .iter()
                .find(|item| item.item_type == "tmap")
                .ok_or(AvifError::UnknownError("tmap item not found".into()))?
                .metadata_payload
                .get(1..)
                .ok_or(AvifError::UnknownError(
                    "tmap metadata payload missing".into(),
                ))?;
            if gainmap_metadata.len() != gainmap_metadata_size {
                return AvifError::unknown_error("gainmap metadata size mismatch");
            }
            stream.write_slice(gainmap_metadata)?; // unsigned int(8) gainmap_metadata[gainmap_metadata_size];
        }

        if has_alpha && !alpha_data.unwrap_or(&[]).is_empty() {
            stream.write_slice(
                alpha_data.ok_or(AvifError::UnknownError("alpha data missing".into()))?,
            )?; // unsigned int(8) alpha_item_data[alpha_item_data_size];
        }
        if has_hdr && has_gainmap && !gainmap_data.unwrap_or(&[]).is_empty() {
            stream.write_slice(
                gainmap_data.ok_or(AvifError::UnknownError("gainmap data missing".into()))?,
            )?;
            // unsigned int(8) gainmap_item_data[gainmap_item_data_size];
        }

        stream.write_slice(color_data)?; // unsigned int(8) main_item_data[main_item_data_size_minus1 + 1];

        if !image.exif.is_empty() {
            stream.write_slice(&image.exif)?; // unsigned int(8) exif_data[exif_data_size_minus1 + 1];
        }
        if !image.xmp.is_empty() {
            stream.write_slice(&image.xmp)?; // unsigned int(8) xmp_data[xmp_data_size_minus1 + 1];
        }

        let expected_chunk_bytes = codec_config_size as usize
            + alpha_codec_config_size as usize
            + gainmap_codec_config_size as usize
            + image.icc.len()
            + tmap_icc_size
            + gainmap_metadata_size
            + alpha_data.map_or(0, |d| d.len())
            + gainmap_data.map_or(0, |d| d.len())
            + color_data.len()
            + image.exif.len()
            + image.xmp.len();
        if stream.offset() != header_bytes + expected_chunk_bytes {
            return AvifError::unknown_error("offset mismatch");
        }
        stream.finish_box()?;

        Ok(())
    }
}

fn pixel_format_to_chroma_subsampling(yuv_format: PixelFormat) -> u32 {
    match yuv_format {
        PixelFormat::Yuv400 => 0,
        PixelFormat::Yuv420 => 1,
        PixelFormat::Yuv422 => 2,
        PixelFormat::Yuv444 => 3,
        _ => panic!(), // is_mini_compatible() should have returned false.
    }
}

fn image_irot_imir_to_exif_orientation(image: &Image) -> AvifResult<u8> {
    Ok(match (image.irot_angle, image.imir_axis) {
        (None | Some(0), None) => 1, // The 0th row is at the visual top of the image, and the 0th column is the visual left-hand side.
        (None | Some(0), Some(0)) => 4, // The 0th row is at the visual bottom of the image, and the 0th column is the visual left-hand side.
        (None | Some(0), Some(1)) => 2, // The 0th row is at the visual top of the image, and the 0th column is the visual right-hand side.
        (Some(1), None) => 8, // The 0th row is the visual left-hand side of the image, and the 0th column is the visual bottom.
        (Some(1), Some(0)) => 5, // The 0th row is the visual left-hand side of the image, and the 0th column is the visual top.
        (Some(1), Some(1)) => 7, // The 0th row is the visual right-hand side of the image, and the 0th column is the visual bottom.
        (Some(2), None) => 3, // The 0th row is at the visual bottom of the image, and the 0th column is the visual right-hand side.
        (Some(2), Some(0)) => 2, // The 0th row is at the visual top of the image, and the 0th column is the visual right-hand side.
        (Some(2), Some(1)) => 4, // The 0th row is at the visual bottom of the image, and the 0th column is the visual left-hand side.
        (Some(3), None) => 6, // The 0th row is the visual right-hand side of the image, and the 0th column is the visual top.
        (Some(3), Some(0)) => 7, // The 0th row is the visual right-hand side of the image, and the 0th column is the visual bottom.
        (Some(3), Some(1)) => 5, // The 0th row is the visual left-hand side of the image, and the 0th column is the visual top.
        _ => return AvifError::invalid_argument(),
    })
}

fn write_mini_hdr_properties(image_metadata: &Image, stream: &mut OStream) -> AvifResult<()> {
    let has_clli = image_metadata.clli.is_some();
    let has_mdcv = false;
    let has_cclv = false;
    let has_amve = false;
    let has_reve = false;
    let has_ndwt = false;
    stream.write_bool(has_clli)?; // bit(1) clli_flag;
    stream.write_bool(has_mdcv)?; // bit(1) mdcv_flag;
    stream.write_bool(has_cclv)?; // bit(1) cclv_flag;
    stream.write_bool(has_amve)?; // bit(1) amve_flag;
    stream.write_bool(has_reve)?; // bit(1) reve_flag;
    stream.write_bool(has_ndwt)?; // bit(1) ndwt_flag;

    if let Some(clli) = &image_metadata.clli {
        // ContentLightLevel clli;
        write_content_light_level_information(clli, stream)?;
    }
    if has_mdcv {
        // MasteringDisplayColourVolume mdcv;
    }
    if has_cclv {
        // ContentColourVolume cclv;
    }
    if has_amve {
        // AmbientViewingEnvironment amve;
    }
    if has_reve {
        // ReferenceViewingEnvironment reve;
    }
    if has_ndwt {
        // NominalDiffuseWhite ndwt;
    }
    Ok(())
}

fn write_content_light_level_information(
    clli: &ContentLightLevelInformation,
    stream: &mut OStream,
) -> AvifResult<()> {
    stream.write_bits(clli.max_cll.into(), 16)?; // unsigned int(16) max_content_light_level;
    stream.write_bits(clli.max_pall.into(), 16)?; // unsigned int(16) max_pic_average_light_level;

    Ok(())
}

#[cfg(all(test, feature = "avm"))]
mod tests {
    use super::*;
    use crate::decoder::Strictness;
    use crate::internal_utils::io::DecoderMemoryIO;
    use crate::parser::mp4box;
    use crate::parser::mp4box::ItemProperty;

    fn make_av2_codec_config(
        pixel_format: PixelFormat,
        padding_bytes: usize,
    ) -> AvifResult<Av2CodecConfiguration> {
        let mut obu = OStream::default();
        // obu_header_extension_flag (1) = 0, obu_type (5), obu_tlayer_id (2) = 0.
        obu.write_bits(0, 1)?;
        obu.write_bits(crate::codecs::avm::AV2_OBU_SEQUENCE_HEADER.into(), 5)?;
        obu.write_bits(0, 2)?;
        // seq_header_id (uvlc) = 0 ("1").
        obu.write_bits(1, 1)?;
        // seq_profile_idc (5) = 0, single_picture_header_flag (1) = 1, seq_level_idx (5) = 0.
        obu.write_bits(0, 5)?;
        obu.write_bits(1, 1)?;
        obu.write_bits(0, 5)?;
        // chroma_format_idc (uvlc): 0 -> Yuv420, 1 -> Yuv400, 2 -> Yuv444, 3 -> Yuv422.
        match pixel_format {
            PixelFormat::Yuv420 => obu.write_bits(1, 1)?,
            PixelFormat::Yuv400 => obu.write_bits(0b010, 3)?,
            PixelFormat::Yuv444 => obu.write_bits(0b011, 3)?,
            PixelFormat::Yuv422 => obu.write_bits(0b00100, 5)?,
            _ => unreachable!(),
        }
        // bit_depth_idc (uvlc) = 1 (8-bit -> "010").
        obu.write_bits(0b010, 3)?;
        obu.pad()?;
        for i in 0..padding_bytes {
            obu.write_u8(i as u8)?;
        }

        // Prefix with num_bytes_in_obu (1-byte leb128).
        assert!(obu.data.len() < 128);
        let mut config_obus = OStream::default();
        config_obus.write_u8(obu.data.len() as u8)?;
        config_obus.write_slice(&obu.data)?;
        Av2CodecConfiguration::from_av2_config_obus(1, &config_obus.data)
    }

    fn make_av2_test_encoder(
        color_config: Av2CodecConfiguration,
        alpha_config: CodecConfiguration,
        gainmap_config: CodecConfiguration,
        alpha_present: bool,
    ) -> AvifResult<Encoder> {
        Ok(Encoder {
            settings: Settings {
                codec_choice: CodecChoice::Avm,
                header_format: HeaderFormat::Mini,
                ..Default::default()
            },
            primary_item_id: 1,
            alpha_present,
            image_metadata: Image {
                width: 16,
                height: 16,
                depth: 8,
                yuv_format: PixelFormat::Yuv420,
                ..Default::default()
            },
            gainmap_image_metadata: Image {
                width: 8,
                height: 8,
                depth: 8,
                yuv_format: PixelFormat::Yuv400,
                ..Default::default()
            },
            items: try_vec_exact![
                Item {
                    id: 1,
                    item_type: "av02".into(),
                    category: Category::Color,
                    samples: try_vec_exact![Sample::create(
                        try_vec_exact![0x11, 0x22]?,
                        0..2,
                        true
                    )]?,
                    codec_configuration: Some(CodecConfiguration::Av2(color_config)),
                    ..Default::default()
                },
                Item {
                    id: 2,
                    item_type: "av02".into(),
                    category: Category::Alpha,
                    iref_to_id: Some(1),
                    samples: try_vec_exact![Sample::create(try_vec_exact![0x33]?, 0..1, true)]?,
                    codec_configuration: Some(alpha_config),
                    ..Default::default()
                },
                Item {
                    id: 3,
                    item_type: "av02".into(),
                    category: Category::Gainmap,
                    samples: try_vec_exact![Sample::create(try_vec_exact![0x44]?, 0..1, true)]?,
                    codec_configuration: Some(gainmap_config),
                    ..Default::default()
                },
                Item {
                    id: 4,
                    item_type: "tmap".into(),
                    category: Category::Color,
                    metadata_payload: try_vec_exact![0, 1, 2, 3]?,
                    ..Default::default()
                },
            ]?,
            ..Default::default()
        })
    }

    #[test]
    fn write_mini_differing_codec_config_sizes() -> AvifResult<()> {
        // Serialized av2C sizes: color = 6 (< 8), alpha = 9 (>= 8), gainmap = 12 (>= 8).
        // This requires large_codec_config_flag = true even though color's size is < 8,
        // and each item has a distinct serialized codec config size.
        let color_config = make_av2_codec_config(PixelFormat::Yuv420, 0)?;
        let alpha_config = make_av2_codec_config(PixelFormat::Yuv400, 2)?;
        let gainmap_config = make_av2_codec_config(PixelFormat::Yuv400, 5)?;
        assert_eq!(color_config.config_obus.len(), 4);
        assert_eq!(alpha_config.config_obus.len(), 7);
        assert_eq!(gainmap_config.config_obus.len(), 10);

        let encoder = make_av2_test_encoder(
            color_config.try_clone()?,
            CodecConfiguration::Av2(alpha_config.try_clone()?),
            CodecConfiguration::Av2(gainmap_config.try_clone()?),
            /*alpha_present=*/ true,
        )?;
        assert!(is_mini_compatible(&encoder));
        let mut stream = OStream::default();
        encoder.write_ftyp_and_mini(&mut stream)?;

        let mut io: crate::decoder::GenericIO = Box::new(DecoderMemoryIO { data: stream.data });
        let boxes = mp4box::parse(&mut io, &Strictness::All)?;
        assert!(matches!(
            &boxes.meta.iprp.properties[0],
            ItemProperty::CodecConfiguration(CodecConfiguration::Av2(c)) if *c == color_config
        ));
        assert!(matches!(
            &boxes.meta.iprp.properties[5],
            ItemProperty::CodecConfiguration(CodecConfiguration::Av2(c)) if *c == alpha_config
        ));
        assert!(matches!(
            &boxes.meta.iprp.properties[16],
            ItemProperty::CodecConfiguration(CodecConfiguration::Av2(c)) if *c == gainmap_config
        ));
        Ok(())
    }

    #[test]
    fn write_mini_ignores_alpha_item_when_alpha_not_present() -> AvifResult<()> {
        let color_config = make_av2_codec_config(PixelFormat::Yuv420, 0)?;
        let alpha_config = make_av2_codec_config(PixelFormat::Yuv400, 2)?;
        let gainmap_config = make_av2_codec_config(PixelFormat::Yuv400, 5)?;

        let encoder = make_av2_test_encoder(
            color_config.try_clone()?,
            CodecConfiguration::Av2(alpha_config),
            CodecConfiguration::Av2(gainmap_config.try_clone()?),
            /*alpha_present=*/ false,
        )?;
        let mut stream = OStream::default();
        encoder.write_ftyp_and_mini(&mut stream)?;

        let mut io: crate::decoder::GenericIO = Box::new(DecoderMemoryIO { data: stream.data });
        let boxes = mp4box::parse(&mut io, &Strictness::All)?;
        assert!(matches!(
            &boxes.meta.iprp.properties[0],
            ItemProperty::CodecConfiguration(CodecConfiguration::Av2(c)) if *c == color_config
        ));
        assert!(matches!(
            boxes.meta.iprp.properties[5],
            ItemProperty::Unused
        ));
        assert!(matches!(
            &boxes.meta.iprp.properties[16],
            ItemProperty::CodecConfiguration(CodecConfiguration::Av2(c)) if *c == gainmap_config
        ));
        Ok(())
    }

    #[test]
    fn write_mini_rejects_mismatched_codec_configs() -> AvifResult<()> {
        let color_config = make_av2_codec_config(PixelFormat::Yuv420, 0)?;
        let gainmap_config = make_av2_codec_config(PixelFormat::Yuv400, 5)?;

        // Av2 primary with Av1 alpha.
        let encoder = make_av2_test_encoder(
            color_config,
            CodecConfiguration::Av1(Av1CodecConfiguration::default()),
            CodecConfiguration::Av2(gainmap_config.try_clone()?),
            /*alpha_present=*/ true,
        )?;
        assert!(!is_mini_compatible(&encoder));
        let mut stream = OStream::default();
        assert!(matches!(
            encoder.write_ftyp_and_mini(&mut stream),
            Err(AvifError::NotImplemented)
        ));

        // Av1 primary with Av2 gainmap.
        let mut av1_encoder = Encoder {
            settings: Settings {
                codec_choice: CodecChoice::Aom,
                header_format: HeaderFormat::Mini,
                ..Default::default()
            },
            primary_item_id: 1,
            image_metadata: Image {
                width: 16,
                height: 16,
                depth: 8,
                yuv_format: PixelFormat::Yuv420,
                ..Default::default()
            },
            gainmap_image_metadata: Image {
                width: 8,
                height: 8,
                depth: 8,
                yuv_format: PixelFormat::Yuv400,
                ..Default::default()
            },
            items: try_vec_exact![
                Item {
                    id: 1,
                    item_type: "av01".into(),
                    category: Category::Color,
                    samples: try_vec_exact![Sample::create(
                        try_vec_exact![0x11, 0x22]?,
                        0..2,
                        true
                    )]?,
                    codec_configuration: Some(CodecConfiguration::Av1(
                        Av1CodecConfiguration::default()
                    )),
                    ..Default::default()
                },
                Item {
                    id: 3,
                    item_type: "av02".into(),
                    category: Category::Gainmap,
                    samples: try_vec_exact![Sample::create(try_vec_exact![0x44]?, 0..1, true)]?,
                    codec_configuration: Some(CodecConfiguration::Av2(gainmap_config)),
                    ..Default::default()
                },
                Item {
                    id: 4,
                    item_type: "tmap".into(),
                    category: Category::Color,
                    metadata_payload: try_vec_exact![0, 1, 2, 3]?,
                    ..Default::default()
                },
            ]?,
            ..Default::default()
        };
        assert!(!is_mini_compatible(&av1_encoder));
        let mut stream = OStream::default();
        assert!(matches!(
            av1_encoder.write_ftyp_and_mini(&mut stream),
            Err(AvifError::NotImplemented)
        ));
        av1_encoder.items.remove(1);
        av1_encoder.items.remove(1);
        assert!(is_mini_compatible(&av1_encoder));
        Ok(())
    }
}
