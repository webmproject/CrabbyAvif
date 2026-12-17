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

#[cfg(feature = "avm")]
use crate::codecs::avm::*;
#[cfg(feature = "avm")]
use std::ops::Range;

use crate::image::YuvRange;
use crate::internal_utils::stream::*;
use crate::internal_utils::*;
use crate::parser::mp4box::*;
use crate::*;

#[derive(Debug)]
struct ObuHeader {
    obu_type: u8,
    size: u32,
}

#[derive(Debug, Default)]
pub struct Av1SequenceHeader {
    reduced_still_picture_header: bool,
    max_width: u32,
    max_height: u32,
    bit_depth: u8,
    yuv_format: PixelFormat,
    pub color_primaries: ColorPrimaries,
    pub transfer_characteristics: TransferCharacteristics,
    pub matrix_coefficients: MatrixCoefficients,
    pub yuv_range: YuvRange,
    pub config: Av1CodecConfiguration,
    operating_points_count: u32,
    first_operating_point_idc: u16,
}

impl Av1SequenceHeader {
    // Returns true if the bitstream contains more than one spatial or temporal layer. See the
    // semantics of operating_points_cnt_minus_1 and operating_point_idc in section 6.4.1 of the
    // AV1 specification.
    pub(crate) fn has_multiple_layers(&self) -> bool {
        self.operating_points_count > 1 || self.first_operating_point_idc != 0
    }

    fn parse_profile(&mut self, stream: &mut IStream) -> AvifResult<()> {
        self.config.seq_profile = stream.read_bits(3)? as u8;
        if self.config.seq_profile > 2 {
            return AvifError::bmff_parse_failed("invalid seq_profile");
        }
        let still_picture = stream.read_bool()?;
        self.reduced_still_picture_header = stream.read_bool()?;
        if self.reduced_still_picture_header && !still_picture {
            return AvifError::bmff_parse_failed("invalid reduced_still_picture_header");
        }
        if self.reduced_still_picture_header {
            self.operating_points_count = 1;
            self.config.seq_level_idx0 = stream.read_bits(5)? as u8;
        } else {
            let mut buffer_delay_length = 0;
            let mut decoder_model_info_present_flag = false;
            let timing_info_present_flag = stream.read_bool()?;
            if timing_info_present_flag {
                // num_units_in_display_tick
                stream.skip_bits(32)?;
                // time_scale
                stream.skip_bits(32)?;
                let equal_picture_interval = stream.read_bool()?;
                if equal_picture_interval {
                    // num_ticks_per_picture_minus_1
                    stream.skip_uvlc()?;
                }
                decoder_model_info_present_flag = stream.read_bool()?;
                if decoder_model_info_present_flag {
                    let buffer_delay_length_minus_1 = stream.read_bits(5)?;
                    buffer_delay_length = buffer_delay_length_minus_1 + 1;
                    // num_units_in_decoding_tick
                    stream.skip_bits(32)?;
                    // buffer_removal_time_length_minus_1
                    stream.skip_bits(5)?;
                    // frame_presentation_time_length_minus_1
                    stream.skip_bits(5)?;
                }
            }
            let initial_display_delay_present_flag = stream.read_bool()?;
            let operating_points_cnt_minus_1 = stream.read_bits(5)?;
            let operating_points_cnt = operating_points_cnt_minus_1 + 1;
            self.operating_points_count = operating_points_cnt;
            for i in 0..operating_points_cnt {
                let operating_point_idc = stream.read_bits(12)? as u16;
                if i == 0 {
                    self.first_operating_point_idc = operating_point_idc;
                }
                let seq_level_idx = stream.read_bits(5)?;
                if i == 0 {
                    self.config.seq_level_idx0 = seq_level_idx as u8;
                }
                if seq_level_idx > 7 {
                    let seq_tier = stream.read_bits(1)?;
                    if i == 0 {
                        self.config.seq_tier0 = seq_tier as u8;
                    }
                }
                if decoder_model_info_present_flag {
                    let decoder_model_present_for_this_op = stream.read_bool()?;
                    if decoder_model_present_for_this_op {
                        // decoder_buffer_delay
                        stream.skip_bits(buffer_delay_length as usize)?;
                        // encoder_buffer_delay
                        stream.skip_bits(buffer_delay_length as usize)?;
                        // low_delay_mode_flag
                        stream.skip_bits(1)?;
                    }
                }
                if initial_display_delay_present_flag {
                    let initial_display_delay_present_for_this_op = stream.read_bool()?;
                    if initial_display_delay_present_for_this_op {
                        // initial_display_delay_minus_1
                        stream.skip_bits(4)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn parse_frame_max_dimensions(&mut self, stream: &mut IStream) -> AvifResult<()> {
        let frame_width_bits_minus_1 = stream.read_bits(4)?;
        let frame_height_bits_minus_1 = stream.read_bits(4)?;
        let max_frame_width_minus_1 = stream.read_bits(frame_width_bits_minus_1 as usize + 1)?;
        let max_frame_height_minus_1 = stream.read_bits(frame_height_bits_minus_1 as usize + 1)?;
        self.max_width = checked_add!(max_frame_width_minus_1, 1)?;
        self.max_height = checked_add!(max_frame_height_minus_1, 1)?;
        let frame_id_numbers_present_flag =
            if self.reduced_still_picture_header { false } else { stream.read_bool()? };
        if frame_id_numbers_present_flag {
            // delta_frame_id_length_minus_2
            stream.skip_bits(4)?;
            // additional_frame_id_length_minus_1
            stream.skip_bits(3)?;
        }
        Ok(())
    }

    fn parse_enabled_features(&mut self, stream: &mut IStream) -> AvifResult<()> {
        // use_128x128_superblock
        stream.skip_bits(1)?;
        // enable_filter_intra
        stream.skip_bits(1)?;
        // enable_intra_edge_filter
        stream.skip_bits(1)?;
        if self.reduced_still_picture_header {
            return Ok(());
        }
        // enable_interintra_compound
        stream.skip_bits(1)?;
        // enable_masked_compound
        stream.skip_bits(1)?;
        // enable_warped_motion
        stream.skip_bits(1)?;
        // enable_dual_filter
        stream.skip_bits(1)?;
        let enable_order_hint = stream.read_bool()?;
        if enable_order_hint {
            // enable_jnt_comp
            stream.skip_bits(1)?;
            // enable_ref_frame_mvs
            stream.skip_bits(1)?;
        }
        let seq_choose_screen_content_tools = stream.read_bool()?;
        let seq_force_screen_content_tools = if seq_choose_screen_content_tools {
            2 // SELECT_SCREEN_CONTENT_TOOLS
        } else {
            stream.read_bits(1)?
        };
        if seq_force_screen_content_tools > 0 {
            let seq_choose_integer_mv = stream.read_bool()?;
            if !seq_choose_integer_mv {
                // seq_force_integer_mv
                stream.skip_bits(1)?;
            }
        }
        if enable_order_hint {
            // order_hint_bits_minus_1
            stream.skip_bits(3)?;
        }
        Ok(())
    }

    fn parse_color_config(&mut self, stream: &mut IStream) -> AvifResult<()> {
        self.config.high_bitdepth = stream.read_bool()?;
        if self.config.seq_profile == 2 && self.config.high_bitdepth {
            self.config.twelve_bit = stream.read_bool()?;
            self.bit_depth = if self.config.twelve_bit { 12 } else { 10 };
        } else {
            self.bit_depth = if self.config.high_bitdepth { 10 } else { 8 };
        }
        if self.config.seq_profile != 1 {
            self.config.monochrome = stream.read_bool()?;
        }
        let color_description_present_flag = stream.read_bool()?;
        if color_description_present_flag {
            self.color_primaries = (stream.read_bits(8)? as u16).into();
            self.transfer_characteristics = (stream.read_bits(8)? as u16).into();
            self.matrix_coefficients = (stream.read_bits(8)? as u16).into();
        } else {
            self.color_primaries = ColorPrimaries::Unspecified;
            self.transfer_characteristics = TransferCharacteristics::Unspecified;
            self.matrix_coefficients = MatrixCoefficients::Unspecified;
        }
        if self.config.monochrome {
            let color_range = stream.read_bool()?;
            self.yuv_range = if color_range { YuvRange::Full } else { YuvRange::Limited };
            self.config.chroma_subsampling_x = 1;
            self.config.chroma_subsampling_y = 1;
            self.yuv_format = PixelFormat::Yuv400;
            return Ok(());
        } else if self.color_primaries == ColorPrimaries::Bt709
            && self.transfer_characteristics == TransferCharacteristics::Srgb
            && self.matrix_coefficients == MatrixCoefficients::Identity
        {
            self.yuv_range = YuvRange::Full;
            self.yuv_format = PixelFormat::Yuv444;
        } else {
            let color_range = stream.read_bool()?;
            self.yuv_range = if color_range { YuvRange::Full } else { YuvRange::Limited };
            match self.config.seq_profile {
                0 => {
                    self.config.chroma_subsampling_x = 1;
                    self.config.chroma_subsampling_y = 1;
                    self.yuv_format = PixelFormat::Yuv420;
                }
                1 => {
                    self.yuv_format = PixelFormat::Yuv444;
                }
                2 => {
                    if self.bit_depth == 12 {
                        self.config.chroma_subsampling_x = stream.read_bits(1)? as u8;
                        if self.config.chroma_subsampling_x == 1 {
                            self.config.chroma_subsampling_y = stream.read_bits(1)? as u8;
                        }
                    } else {
                        self.config.chroma_subsampling_x = 1;
                    }
                    self.yuv_format = if self.config.chroma_subsampling_x == 1 {
                        if self.config.chroma_subsampling_y == 1 {
                            PixelFormat::Yuv420
                        } else {
                            PixelFormat::Yuv422
                        }
                    } else {
                        PixelFormat::Yuv444
                    };
                }
                _ => {} // Not reached.
            }
            if self.config.chroma_subsampling_x == 1 && self.config.chroma_subsampling_y == 1 {
                // chroma_sample_position.
                stream.skip_bits(2)?;
            }
        }
        // separate_uv_delta_q
        stream.skip_bits(1)?;
        Ok(())
    }

    fn parse_obu_header(stream: &mut IStream) -> AvifResult<ObuHeader> {
        // Section 5.3.2 of AV1 specification.
        // https://aomediacodec.github.io/av1-spec/#obu-header-syntax
        let obu_forbidden_bit = stream.read_bits(1)?;
        if obu_forbidden_bit != 0 {
            return AvifError::bmff_parse_failed("invalid obu_forbidden_bit");
        }
        let obu_type = stream.read_bits(4)? as u8;
        let obu_extension_flag = stream.read_bool()?;
        let obu_has_size_field = stream.read_bool()?;
        // obu_reserved_1bit
        stream.skip_bits(1)?; // "The value is ignored by a decoder."

        if obu_extension_flag {
            // temporal_id
            stream.skip_bits(3)?;
            // spatial_id
            stream.skip_bits(2)?;
            // extension_header_reserved_3bits
            stream.skip_bits(3)?;
        }

        let size = if obu_has_size_field {
            stream.read_uleb128()?
        } else {
            u32_from_usize(stream.bytes_left()?)? // sz - 1 - obu_extension_flag
        };

        Ok(ObuHeader { obu_type, size })
    }

    pub(crate) fn parse_from_obus(data: &[u8]) -> AvifResult<Self> {
        let mut stream = IStream::create(data);

        while stream.has_bytes_left()? {
            let obu = Self::parse_obu_header(&mut stream)?;
            if obu.obu_type != /*OBU_SEQUENCE_HEADER=*/1 {
                // Not a sequence header. Skip this obu.
                stream.skip(usize_from_u32(obu.size)?)?;
                continue;
            }
            let mut stream = stream.sub_stream(&BoxSize::FixedSize(usize_from_u32(obu.size)?))?;
            let mut sequence_header = Av1SequenceHeader::default();
            sequence_header.parse_profile(&mut stream)?;
            sequence_header.parse_frame_max_dimensions(&mut stream)?;
            sequence_header.parse_enabled_features(&mut stream)?;
            // enable_superres
            stream.skip_bits(1)?;
            // enable_cdef
            stream.skip_bits(1)?;
            // enable_restoration
            stream.skip_bits(1)?;
            sequence_header.parse_color_config(&mut stream)?;
            // film_grain_params_present
            stream.skip_bits(1)?;
            return Ok(sequence_header);
        }
        AvifError::bmff_parse_failed("could not parse sequence header")
    }
}

#[cfg(feature = "avm")]
// Returns (obu_type, obu_mlayer_id, obu_xlayer_id) on success.
fn parse_av2_obu_header(stream: &mut IStream) -> AvifResult<(u8, u8, u8)> {
    // https://av2.aomedia.org/v1.0.0/index.html#obu_header_syntax
    let obu_header_extension_flag = stream.read_bits(1)? as usize;
    let obu_type = stream.read_bits(5)? as u8;
    let _obu_tlayer_id = stream.read_bits(2)?;
    let (obu_mlayer_id, obu_xlayer_id) = if obu_header_extension_flag == 1 {
        let mlayer_id = stream.read_bits(3)? as u8;
        let xlayer_id = stream.read_bits(5)? as u8;
        (mlayer_id, xlayer_id)
    } else {
        (0, 0)
    };
    Ok((obu_type, obu_mlayer_id, obu_xlayer_id))
}

#[cfg(feature = "avm")]
fn check_av2_profile_conformance(
    seq_profile_idc: u8,
    pixel_format: PixelFormat,
    depth: u8,
) -> AvifResult<()> {
    // AV2 Spec Table A.1 + Main_444C_12_IP2 (seq_profile_idc == 5).
    let valid_depth = match seq_profile_idc {
        0 | 1 | 2 | 3 | 4 | 31 => matches!(depth, 8 | 10),
        5 => matches!(depth, 8 | 10 | 12),
        _ => false,
    };
    let valid_format = match seq_profile_idc {
        0..=2 => matches!(pixel_format, PixelFormat::Yuv400 | PixelFormat::Yuv420),
        3 => matches!(
            pixel_format,
            PixelFormat::Yuv400 | PixelFormat::Yuv420 | PixelFormat::Yuv422
        ),
        4 => matches!(
            pixel_format,
            PixelFormat::Yuv400 | PixelFormat::Yuv420 | PixelFormat::Yuv444
        ),
        5 | 31 => matches!(
            pixel_format,
            PixelFormat::Yuv400 | PixelFormat::Yuv420 | PixelFormat::Yuv422 | PixelFormat::Yuv444
        ),
        _ => false,
    };
    if !valid_depth || !valid_format {
        return AvifError::bmff_parse_failed(format!(
            "Invalid AV2 profile {seq_profile_idc} for {depth}-bit {pixel_format:?}"
        ));
    }
    Ok(())
}

#[cfg(feature = "avm")]
// Returns the profile, pixel format and depth on success.
fn parse_av2_sequence_header_obu(stream: &mut IStream) -> AvifResult<(u8, PixelFormat, u8)> {
    // https://av2.aomedia.org/v1.0.0/index.html#general_sequence_header_obu_syntax
    let seq_header_id = stream.read_uvlc()?;
    if seq_header_id >= 16 {
        return AvifError::bmff_parse_failed("AV2 seq_header_id must be less than 16");
    }
    let seq_profile_idc = stream.read_bits(5)? as u8;
    let single_picture_header_flag = stream.read_bool()?;
    let seq_level_idx = stream.read_bits(5)?;
    let _seq_tier = if seq_level_idx > 3 && !single_picture_header_flag {
        stream.read_bits(1)?
    } else {
        0
    };
    let chroma_format_idc = stream.read_uvlc()?;
    let pixel_format = match chroma_format_idc {
            // https://av2.aomedia.org/v1.0.0/index.html#table-chroma-format
            0 => PixelFormat::Yuv420,
            1 => PixelFormat::Yuv400,
            2 => PixelFormat::Yuv444,
            3 => PixelFormat::Yuv422,
            _ => return AvifError::bmff_parse_failed("It is a requirement of bitstream conformance that chroma_format_idc is less than or equal to 3."),
        };
    let bit_depth_idc = stream.read_uvlc()?;
    let depth = match bit_depth_idc {
        // https://av2.aomedia.org/v1.0.0/index.html#table-bit-depth
        0 => 10,
        1 => 8,
        // https://github.com/AOMediaCodec/avm/pull/5112
        2 => 12,
        _ => {
            return AvifError::bmff_parse_failed(
                "It is a requirement of bitstream conformance that bit_depth_idc is less than or equal to 2.",
            )
        }
    };
    check_av2_profile_conformance(seq_profile_idc, pixel_format, depth)?;

    // TODO(b/437292541): Parse all other fields of sequence_header_obu()?
    Ok((seq_profile_idc, pixel_format, depth))
}

#[cfg(feature = "avm")]
struct Av2ContentInterpretation {
    chroma_sample_position: ChromaSamplePosition,
    color_primaries: ColorPrimaries,
    transfer_characteristics: TransferCharacteristics,
    matrix_coefficients: MatrixCoefficients,
    yuv_range: YuvRange,
}

#[cfg(feature = "avm")]
impl Default for Av2ContentInterpretation {
    // Values used when there is no base-layer Content Interpretation OBU.
    fn default() -> Self {
        Self {
            chroma_sample_position: ChromaSamplePosition::Unknown,
            color_primaries: ColorPrimaries::Unspecified,
            transfer_characteristics: TransferCharacteristics::Unspecified,
            matrix_coefficients: MatrixCoefficients::Unspecified,
            yuv_range: YuvRange::Limited,
        }
    }
}

#[cfg(feature = "avm")]
fn parse_av2_content_interpretation_obu(
    stream: &mut IStream,
) -> AvifResult<Av2ContentInterpretation> {
    // https://av2.aomedia.org/v1.0.0/index.html#content_interpretation_obu_syntax
    let ci_scan_type_idc = stream.read_bits(2)?;
    let ci_color_description_present_flag = stream.read_bool()?;
    let ci_chroma_sample_position_present_flag = stream.read_bool()?;
    let _ci_aspect_ratio_info_present_flag = stream.read_bool()?;
    let _ci_timing_info_present_flag = stream.read_bool()?;
    let _ci_reserved_2bit = stream.read_bits(2)?;

    let (color_primaries, transfer_characteristics, matrix_coefficients, yuv_range) =
        if ci_color_description_present_flag {
            let (color_primaries, transfer_characteristics, matrix_coefficients) =
                match stream.read_rg(2)? {
                    0 => (
                        (stream.read_bits(8)? as u16).into(),
                        (stream.read_bits(8)? as u16).into(),
                        (stream.read_bits(8)? as u16).into(),
                    ),
                    // BT.709 SDR
                    1 => (
                        ColorPrimaries::Bt709,
                        TransferCharacteristics::Bt709,
                        MatrixCoefficients::Bt709,
                    ),
                    // BT.2100 PQ
                    2 => (
                        ColorPrimaries::Bt2100,
                        TransferCharacteristics::Pq,
                        MatrixCoefficients::Bt2020Ncl,
                    ),
                    // BT.2100 HLG
                    3 => (
                        ColorPrimaries::Bt2100,
                        TransferCharacteristics::Hlg,
                        MatrixCoefficients::Bt2020Ncl,
                    ),
                    // sRGB
                    4 => (
                        ColorPrimaries::Bt709,
                        TransferCharacteristics::Srgb,
                        MatrixCoefficients::Identity,
                    ),
                    // sYCC
                    5 => (
                        ColorPrimaries::Bt709,
                        TransferCharacteristics::Srgb,
                        MatrixCoefficients::Bt470bg,
                    ),
                    // Values 6..=127 are reserved and treated as Unspecified.
                    6..=127 => (
                        ColorPrimaries::Unspecified,
                        TransferCharacteristics::Unspecified,
                        MatrixCoefficients::Unspecified,
                    ),
                    // Unreachable: read_rg(2) returns at most (31 << 2) + 3 == 127.
                    _ => {
                        return AvifError::bmff_parse_failed(
                            "AV2 ci_color_description_idc must be in the range 0..=127",
                        )
                    }
                };
            let yuv_range = if stream.read_bool()? { YuvRange::Full } else { YuvRange::Limited };
            (
                color_primaries,
                transfer_characteristics,
                matrix_coefficients,
                yuv_range,
            )
        } else {
            (
                ColorPrimaries::Unspecified,
                TransferCharacteristics::Unspecified,
                MatrixCoefficients::Unspecified,
                YuvRange::Limited,
            )
        };

    // CSP_UNSPECIFIED (6) is only assigned when ci_chroma_sample_position_present_flag is 0. Coded
    // positions must be at most 5, see
    // https://av2.aomedia.org/v1.0.0/index.html#content_interpretation_obu_semantics
    let chroma_sample_position = if ci_chroma_sample_position_present_flag {
        let ci_chroma_sample_position_top = stream.read_uvlc()?;
        if ci_chroma_sample_position_top > 5 {
            return AvifError::bmff_parse_failed(
                "If ci_chroma_sample_position_top is present in the bitstream, it is a requirement \
                 of bitstream conformance that the value is less than or equal to 5.",
            );
        }
        // ci_chroma_sample_position_bottom is only coded when ci_scan_type_idc is not 1
        // (progressive). Otherwise it is equal to ci_chroma_sample_position_top.
        // TODO(b/437292541): What to do with ci_chroma_sample_position_bottom?
        if ci_scan_type_idc != 1 && stream.read_uvlc()? > 5 {
            return AvifError::bmff_parse_failed(
                "If ci_chroma_sample_position_bottom is present in the bitstream, it is a \
                 requirement of bitstream conformance that the value is less than or equal to 5.",
            );
        }
        match ci_chroma_sample_position_top {
            // Horizontal offset 0, vertical offset 0.5
            AV2_CSP_LEFT => ChromaSamplePosition::Vertical,
            // Horizontal offset 0.5, vertical offset 0.5
            AV2_CSP_CENTER => ChromaSamplePosition::Unknown,
            // Horizontal offset 0, vertical offset 0
            AV2_CSP_TOPLEFT => ChromaSamplePosition::Colocated,
            // TODO(b/437292541): Implement other values in CrabbyAvif?
            _ => ChromaSamplePosition::Unknown,
        }
    } else {
        ChromaSamplePosition::Unknown
    };

    // TODO(b/437292541): Parse all other fields of content_interpretation_obu()?
    Ok(Av2ContentInterpretation {
        chroma_sample_position,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        yuv_range,
    })
}

#[cfg(feature = "avm")]
fn parse_av2_num_bytes_in_obu(stream: &mut IStream) -> AvifResult<usize> {
    // https://av2.aomedia.org/v1.0.0/index.html#length_delimited_bitstream_syntax
    let num_bytes_in_obu = stream.read_leb128()? as usize; // At most (1 << 32) - 1.
    if num_bytes_in_obu > stream.bytes_left()? {
        return AvifError::bmff_parse_failed(format!(
            "AV2 num_bytes_in_obu {} exceeds the {} bytes left",
            num_bytes_in_obu,
            stream.bytes_left()?
        ));
    }
    Ok(num_bytes_in_obu)
}

#[cfg(feature = "avm")]
fn get_one_av2_obu(obus: &[u8], offset: usize) -> AvifResult<(usize, u8)> {
    let mut stream = IStream::create(
        obus.get(offset..)
            .ok_or_else(|| AvifError::BmffParseFailed("invalid OBU offset".into()))?,
    );
    let num_bytes_in_obu = parse_av2_num_bytes_in_obu(&mut stream)?;
    let num_bytes_in_obu_length = stream.offset;
    let (obu_type, _, _) =
        parse_av2_obu_header(&mut stream.sub_stream(&BoxSize::FixedSize(num_bytes_in_obu))?)?;
    Ok((num_bytes_in_obu_length + num_bytes_in_obu, obu_type))
}

#[cfg(feature = "avm")]
fn is_config_av2_obu(obu_type: u8) -> bool {
    matches!(
        obu_type,
        AV2_OBU_SEQUENCE_HEADER
            | AV2_OBU_CONTENT_INTERPRETATION
            | AV2_OBU_LAYER_CONFIGURATION_RECORD
    )
}

#[cfg(feature = "avm")]
fn is_sample_av2_obu(obu_type: u8) -> bool {
    matches!(
        obu_type,
        // Coded-frame OBUs explicitly forbidden in AV2CodecConfigurationBox config_obus.
        AV2_OBU_CLOSED_LOOP_KEY
            | AV2_OBU_OPEN_LOOP_KEY
            | AV2_OBU_LEADING_TILE_GROUP
            | AV2_OBU_REGULAR_TILE_GROUP
            | AV2_OBU_SWITCH
            | AV2_OBU_LEADING_SEF
            | AV2_OBU_REGULAR_SEF
            | AV2_OBU_LEADING_TIP
            | AV2_OBU_REGULAR_TIP
            | AV2_OBU_RAS_FRAME
            | AV2_OBU_BRIDGE_FRAME
    )
}

#[cfg(feature = "avm")]
pub(crate) struct RangeAndCount {
    pub range: Range<usize>,
    pub count: usize,
}
#[cfg(feature = "avm")]
struct Av2ObusRangesAndCounts {
    pub config_obus: RangeAndCount,
    pub sample_obus: RangeAndCount,
}

#[cfg(feature = "avm")]
fn get_config_and_sample_av2_obus_ranges_and_counts(
    obus: &[u8],
) -> AvifResult<Av2ObusRangesAndCounts> {
    let mut offset = 0;

    // Skip any Temporal Delimiter OBU.
    // A temporal delimiter cannot be part of the AV2CodecConfigurationBox config_obus
    // and cannot be part of any sample data.
    // TODO(b/437292541): Are all TD OBUs mandatorily here? Is there at least one? At most one?
    while offset < obus.len() {
        let (obu_length, obu_type) = get_one_av2_obu(obus, offset)?;
        if obu_type != AV2_OBU_TEMPORAL_DELIMITER {
            break;
        }
        offset += obu_length;
    }

    // Iterate over the OBUs that will go into the AV2CodecConfigurationBox config_obus.
    let config_obus_start = offset;
    let mut config_obus_count = 0;
    while offset < obus.len() {
        let (obu_length, obu_type) = get_one_av2_obu(obus, offset)?;
        if is_sample_av2_obu(obu_type) {
            break;
        }
        // TODO(b/437292541): What is expected here besides AV2_OBU_SEQUENCE_HEADER,
        //                    AV2_OBU_CONTENT_INTERPRETATION, AV2_OBU_LAYER_CONFIGURATION_RECORD?
        if obu_type == AV2_OBU_TEMPORAL_DELIMITER || obu_type == AV2_OBU_PADDING {
            return AvifError::unknown_error(format!("Unexpected obu_type {}", obu_type));
        }
        offset += obu_length;
        config_obus_count += 1;
    }
    let config_obus_range = config_obus_start..offset;

    // Everything else. See https://aomediacodec.github.io/av2-isobmff/main#sample-obus
    let sample_obus_start = offset;
    let mut sample_obus_count = 0;
    while offset < obus.len() {
        let (obu_length, obu_type) = get_one_av2_obu(obus, offset)?;
        if obu_type == AV2_OBU_TEMPORAL_DELIMITER || is_config_av2_obu(obu_type) {
            return AvifError::unknown_error(format!("Unexpected obu_type {}", obu_type));
        }
        if obu_type == AV2_OBU_PADDING {
            break;
        }
        offset += obu_length;
        sample_obus_count += 1;
    }
    let sample_obus_range = sample_obus_start..offset;

    // Maybe some trailing Padding OBUs.
    while offset < obus.len() {
        let (obu_length, obu_type) = get_one_av2_obu(obus, offset)?;
        if obu_type != AV2_OBU_PADDING {
            return AvifError::unknown_error(format!("Unexpected obu_type {}", obu_type));
        }
        offset += obu_length;
    }
    Ok(Av2ObusRangesAndCounts {
        config_obus: RangeAndCount {
            range: config_obus_range,
            count: config_obus_count,
        },
        sample_obus: RangeAndCount {
            range: sample_obus_range,
            count: sample_obus_count,
        },
    })
}

#[cfg(feature = "avm")]
impl Av2CodecConfiguration {
    pub(crate) fn get_config_obus_range_and_count(obus: &[u8]) -> AvifResult<RangeAndCount> {
        Ok(get_config_and_sample_av2_obus_ranges_and_counts(obus)?.config_obus)
    }

    pub(crate) fn get_sample_obus_range(obus: &[u8]) -> AvifResult<Range<usize>> {
        Ok(get_config_and_sample_av2_obus_ranges_and_counts(obus)?
            .sample_obus
            .range)
    }

    pub(crate) fn from_av2_config_obus(config_obus_count: usize, data: &[u8]) -> AvifResult<Self> {
        if !(1..=256).contains(&config_obus_count) {
            return AvifError::unknown_error("config_obus_count is not in [1:256]");
        }
        let mut stream = IStream::create(data);

        let (seq_profile, pixel_format, depth, first_obu_bytes) = {
            let num_bytes_in_obu = parse_av2_num_bytes_in_obu(&mut stream)?;
            let obu_start = stream.offset;
            let mut sub = stream.sub_stream(&BoxSize::FixedSize(num_bytes_in_obu))?;
            let (first_obu_type, _, _) = parse_av2_obu_header(&mut sub)?;
            if first_obu_type != AV2_OBU_SEQUENCE_HEADER {
                // https://aomediacodec.github.io/av2-isobmff/main#configobus
                return AvifError::bmff_parse_failed(
                    "configOBUs shall contain a Sequence Header OBU as its first OBU",
                );
            }
            let obu_end = checked_add!(obu_start, num_bytes_in_obu)?;
            let first_obu_bytes = data
                .get(obu_start..obu_end)
                .ok_or_else(|| AvifError::BmffParseFailed("invalid OBU payload".into()))?;
            let (seq_profile, pixel_format, depth) = parse_av2_sequence_header_obu(&mut sub)?;
            (seq_profile, pixel_format, depth, first_obu_bytes)
        };

        let mut base_layer_ci = Av2ContentInterpretation::default();
        for _ in 1..config_obus_count {
            let num_bytes_in_obu = parse_av2_num_bytes_in_obu(&mut stream)?;
            let obu_start = stream.offset;
            let mut sub = stream.sub_stream(&BoxSize::FixedSize(num_bytes_in_obu))?;
            // https://av2.aomedia.org/v1.0.0/index.html#general_obu_syntax
            let (obu_type, obu_mlayer_id, obu_xlayer_id) = parse_av2_obu_header(&mut sub)?;
            match obu_type {
                AV2_OBU_SEQUENCE_HEADER => {
                    // AV2 section 7.5 allows repeated byte-identical Sequence Header OBUs within a
                    // coded video sequence.
                    let obu_end = checked_add!(obu_start, num_bytes_in_obu)?;
                    let obu_bytes = data
                        .get(obu_start..obu_end)
                        .ok_or_else(|| AvifError::BmffParseFailed("invalid OBU payload".into()))?;
                    if obu_bytes != first_obu_bytes {
                        return AvifError::bmff_parse_failed(
                            "Conflicting repeated AV2 Sequence Header OBU",
                        );
                    }
                }
                AV2_OBU_CONTENT_INTERPRETATION => {
                    let ci = parse_av2_content_interpretation_obu(&mut sub)?;
                    if obu_mlayer_id == 0 && obu_xlayer_id == 0 {
                        base_layer_ci = ci;
                    }
                }
                AV2_OBU_LAYER_CONFIGURATION_RECORD => {
                    // Allowed as mentioned at
                    // https://aomediacodec.github.io/av2-isobmff/main#sample-obus
                }
                t if t == AV2_OBU_TEMPORAL_DELIMITER || is_sample_av2_obu(t) => {
                    return AvifError::bmff_parse_failed(
                        "configOBUs shall NOT contain any of the following:
a Temporal Delimiter OBU;
any OBU carrying coded frame data, including Closed Loop Key OBUs, Open Loop Key OBUs,
Switch OBUs, Bridge Frame OBUs, regular or leading tile-group OBUs, and switch-eligible,
RAS, or TIP frame OBUs;",
                    );
                }
                _ => {
                    // TODO(b/437292541): How to check what is expected here?
                }
            }
        }
        if stream.has_bytes_left()? {
            return AvifError::bmff_parse_failed("Trailing bytes in av2C config_obus");
        }

        let Av2ContentInterpretation {
            chroma_sample_position,
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            yuv_range,
        } = base_layer_ci;
        Ok(Av2CodecConfiguration {
            config_obus_count,
            config_obus: data.try_to_vec()?,
            seq_profile,
            pixel_format,
            depth,
            chroma_sample_position,
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            yuv_range,
        })
    }
}

#[cfg(all(test, feature = "avm", feature = "encoder"))]
mod tests {
    use super::*;

    #[test]
    fn av2_config_obus_validation_and_ci_parsing() -> Result<(), AvifError> {
        use crate::internal_utils::stream::{IStream, OStream};

        fn write_uvlc(s: &mut OStream, v: u32) -> AvifResult<()> {
            let mut bits = 0u8;
            let mut val = v + 1;
            while val > 1 {
                val >>= 1;
                bits += 1;
            }
            for _ in 0..bits {
                s.write_bits(0, 1)?;
            }
            s.write_bits(1, 1)?;
            if bits > 0 {
                s.write_bits((v + 1) - (1u32 << bits), bits)?;
            }
            Ok(())
        }

        fn write_rg2(s: &mut OStream, v: u32) -> AvifResult<()> {
            for _ in 0..(v >> 2) {
                s.write_bits(1, 1)?;
            }
            s.write_bits(0, 1)?;
            s.write_bits(v & 3, 2)?;
            Ok(())
        }

        fn frame_obu(data: &[u8]) -> AvifResult<Vec<u8>> {
            let mut framed = OStream::default();
            framed.write_u8(data.len() as u8)?;
            framed.write_slice(data)?;
            Ok(framed.data)
        }

        fn make_sh_obu(
            seq_header_id: u32,
            seq_profile_idc: u32,
            chroma_idc: u32,
            bd_idc: u32,
        ) -> AvifResult<Vec<u8>> {
            let mut obu = OStream::default();
            obu.write_bits(0, 1)?;
            obu.write_bits(AV2_OBU_SEQUENCE_HEADER.into(), 5)?;
            obu.write_bits(0, 2)?;
            write_uvlc(&mut obu, seq_header_id)?;
            obu.write_bits(seq_profile_idc, 5)?;
            obu.write_bits(1, 1)?; // single_picture_header_flag
            obu.write_bits(0, 5)?; // seq_level_idx
            write_uvlc(&mut obu, chroma_idc)?;
            write_uvlc(&mut obu, bd_idc)?;
            obu.pad()?;
            frame_obu(&obu.data)
        }

        fn make_ci_color_obu(
            color_desc_idc: u32,
            explicit_cicp: Option<(u32, u32, u32)>,
            full_range: bool,
        ) -> AvifResult<Vec<u8>> {
            let mut obu = OStream::default();
            obu.write_bits(0, 1)?;
            obu.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
            obu.write_bits(0, 2)?;
            obu.write_bits(1, 2)?; // ci_scan_type_idc = 1 (progressive)
            obu.write_bits(1, 1)?; // ci_color_description_present_flag
            obu.write_bits(0, 1)?; // ci_chroma_sample_position_present_flag
            obu.write_bits(0, 4)?; // aspect, timing, reserved_2bit
            write_rg2(&mut obu, color_desc_idc)?;
            if let Some((cp, tc, mc)) = explicit_cicp {
                obu.write_bits(cp, 8)?;
                obu.write_bits(tc, 8)?;
                obu.write_bits(mc, 8)?;
            }
            obu.write_bits(if full_range { 1 } else { 0 }, 1)?;
            obu.pad()?;
            frame_obu(&obu.data)
        }

        let valid_sh = make_sh_obu(0, 1, 0, 1)?; // Main_420_10_IP1, 4:2:0, 8-bit.

        // Identical repeated Sequence Header OBU must be accepted.
        let mut repeated_sh = valid_sh.clone();
        repeated_sh.extend_from_slice(&valid_sh);
        let parsed_rep = Av2CodecConfiguration::from_av2_config_obus(2, &repeated_sh)?;
        assert_eq!(parsed_rep.seq_profile, 1);
        assert_eq!(parsed_rep.pixel_format, PixelFormat::Yuv420);
        assert_eq!(parsed_rep.depth, 8);

        // Conflicting repeated Sequence Header OBU must be rejected.
        let mut conflicting_sh = valid_sh.clone();
        conflicting_sh.extend_from_slice(&make_sh_obu(0, 1, 0, 0)?); // 10-bit instead of 8-bit.
        assert!(Av2CodecConfiguration::from_av2_config_obus(2, &conflicting_sh).is_err());

        // Repeated Sequence Header OBU with identical payload but different OBU header
        // (obu_tlayer_id = 1) must be rejected.
        let mut diff_header_sh = valid_sh.clone();
        let mut sh_tlayer1 = valid_sh.clone();
        sh_tlayer1[1] |= 0x01; // Set obu_tlayer_id = 1 in first OBU header byte.
        diff_header_sh.extend_from_slice(&sh_tlayer1);
        assert!(Av2CodecConfiguration::from_av2_config_obus(2, &diff_header_sh).is_err());

        // Non-zero reserved1 in av2C must be rejected.
        let mut bad_reserved = vec![0x01, 0x00];
        bad_reserved.extend_from_slice(&valid_sh);
        assert!(Av2CodecConfiguration::parse(&mut IStream::create(&bad_reserved)).is_err());

        // Trailing bytes after config_obus_count must be rejected.
        let mut trailing = valid_sh.clone();
        trailing.push(0xAA);
        assert!(Av2CodecConfiguration::from_av2_config_obus(1, &trailing).is_err());

        // Coded-frame OBUs (LEADING_SEF=11, REGULAR_SEF=12, RAS_FRAME=21) must be rejected in
        // config_obus and split into sample_obus by get_config/sample_obus_range*.
        for frame_type in [AV2_OBU_LEADING_SEF, AV2_OBU_REGULAR_SEF, AV2_OBU_RAS_FRAME] {
            let mut with_frame = valid_sh.clone();
            with_frame.push(1); // num_bytes_in_obu = 1
            with_frame.push((frame_type & 0x1f) << 2);
            assert!(Av2CodecConfiguration::from_av2_config_obus(2, &with_frame).is_err());
            let cfg = Av2CodecConfiguration::get_config_obus_range_and_count(&with_frame)?;
            assert_eq!(cfg.count, 1);
            assert_eq!(cfg.range, 0..valid_sh.len());
            assert_eq!(
                Av2CodecConfiguration::get_sample_obus_range(&with_frame)?,
                valid_sh.len()..with_frame.len()
            );
        }

        // seq_header_id >= 16 and Table A.1 profile mismatches must be rejected.
        assert!(
            Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(16, 1, 0, 1)?).is_err()
        );
        assert!(Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 6, 0, 1)?).is_err());
        assert!(Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 1, 2, 1)?).is_err());
        assert!(Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 4, 3, 1)?).is_err());
        assert!(Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 4, 2, 2)?).is_err());

        // Configurable profile (31) accepts 8-bit and 10-bit (all chroma formats), rejects 12-bit.
        let cfg31_8 = Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 31, 3, 1)?)?;
        assert_eq!(cfg31_8.depth, 8);
        assert_eq!(cfg31_8.pixel_format, PixelFormat::Yuv422);
        let cfg31_10 = Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 31, 2, 0)?)?;
        assert_eq!(cfg31_10.depth, 10);
        assert_eq!(cfg31_10.pixel_format, PixelFormat::Yuv444);
        assert!(
            Av2CodecConfiguration::from_av2_config_obus(1, &make_sh_obu(0, 31, 0, 2)?).is_err()
        );

        // Explicit CICP (idc == 0), presets 1 and 3..=5, and reserved values 6..=127.
        let mut with_explicit = valid_sh.clone();
        with_explicit.extend_from_slice(&make_ci_color_obu(0, Some((12, 13, 6)), true)?);
        let parsed_explicit = Av2CodecConfiguration::from_av2_config_obus(2, &with_explicit)?;
        assert_eq!(parsed_explicit.color_primaries, ColorPrimaries::from(12u16));
        assert_eq!(
            parsed_explicit.transfer_characteristics,
            TransferCharacteristics::Srgb
        );
        assert_eq!(
            parsed_explicit.matrix_coefficients,
            MatrixCoefficients::from(6u16)
        );
        assert_eq!(parsed_explicit.yuv_range, YuvRange::Full);

        let preset_cases = [
            (
                1,
                false,
                ColorPrimaries::Bt709,
                TransferCharacteristics::Bt709,
                MatrixCoefficients::Bt709,
                YuvRange::Limited,
            ),
            (
                3,
                false,
                ColorPrimaries::Bt2100,
                TransferCharacteristics::Hlg,
                MatrixCoefficients::Bt2020Ncl,
                YuvRange::Limited,
            ),
            (
                4,
                true,
                ColorPrimaries::Bt709,
                TransferCharacteristics::Srgb,
                MatrixCoefficients::Identity,
                YuvRange::Full,
            ),
            (
                5,
                true,
                ColorPrimaries::Bt709,
                TransferCharacteristics::Srgb,
                MatrixCoefficients::Bt470bg,
                YuvRange::Full,
            ),
            (
                6,
                true,
                ColorPrimaries::Unspecified,
                TransferCharacteristics::Unspecified,
                MatrixCoefficients::Unspecified,
                YuvRange::Full,
            ),
            (
                127,
                false,
                ColorPrimaries::Unspecified,
                TransferCharacteristics::Unspecified,
                MatrixCoefficients::Unspecified,
                YuvRange::Limited,
            ),
        ];
        for (idc, full_range, cp, tc, mc, expected_range) in preset_cases {
            let mut with_ci = valid_sh.clone();
            with_ci.extend_from_slice(&make_ci_color_obu(idc, None, full_range)?);
            let parsed = Av2CodecConfiguration::from_av2_config_obus(2, &with_ci)?;
            assert_eq!(parsed.color_primaries, cp);
            assert_eq!(parsed.transfer_characteristics, tc);
            assert_eq!(parsed.matrix_coefficients, mc);
            assert_eq!(parsed.yuv_range, expected_range);
        }

        // A ci_color_description_idc with 32 leading ones in rg(2) must be rejected.
        let mut bad_rg = OStream::default();
        bad_rg.write_bits(0, 1)?;
        bad_rg.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
        bad_rg.write_bits(0, 2)?;
        bad_rg.write_bits(1, 2)?; // ci_scan_type_idc = 1 (progressive)
        bad_rg.write_bits(1, 1)?; // ci_color_description_present_flag
        bad_rg.write_bits(0, 1)?; // ci_chroma_sample_position_present_flag
        bad_rg.write_bits(0, 4)?; // aspect, timing, reserved_2bit
        for _ in 0..32 {
            bad_rg.write_bits(1, 1)?;
        }
        bad_rg.pad()?;
        let mut with_bad_rg = valid_sh.clone();
        with_bad_rg.extend_from_slice(&frame_obu(&bad_rg.data)?);
        assert!(Av2CodecConfiguration::from_av2_config_obus(2, &with_bad_rg).is_err());

        // CI OBUs with non-zero mlayer_id or xlayer_id must not overwrite base-layer (0, 0) CI
        // values.
        let mut ci0 = OStream::default();
        ci0.write_bits(0, 1)?; // ext = 0 -> mlayer_id = 0, xlayer_id = 0
        ci0.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
        ci0.write_bits(0, 2)?;
        ci0.write_bits(1, 2)?; // ci_scan_type_idc = 1 (progressive)
        ci0.write_bits(1, 1)?; // ci_color_description_present_flag
        ci0.write_bits(1, 1)?; // ci_chroma_sample_position_present_flag
        ci0.write_bits(0, 4)?; // aspect, timing, reserved_2bit
        ci0.write_bits(0b010, 3)?; // ci_color_description_idc = 2 (BT.2100 PQ) in rg(2)
        ci0.write_bits(1, 1)?; // ci_full_range_flag = 1
        ci0.write_bits(1, 1)?; // ci_chroma_sample_position_top = 0 (AVM_CSP_LEFT -> Vertical)
        ci0.pad()?;

        let make_non_base_ci = |mlayer_id: u32, xlayer_id: u32| -> AvifResult<Vec<u8>> {
            let mut ci = OStream::default();
            ci.write_bits(1, 1)?; // ext = 1
            ci.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
            ci.write_bits(0, 2)?;
            ci.write_bits(mlayer_id, 3)?;
            ci.write_bits(xlayer_id, 5)?;
            ci.write_bits(1, 2)?; // ci_scan_type_idc = 1
            ci.write_bits(1, 1)?; // color_desc = 1
            ci.write_bits(1, 1)?; // csp present
            ci.write_bits(0, 4)?; // aspect, timing, reserved
            ci.write_bits(0b001, 3)?; // preset 1 (BT.709)
            ci.write_bits(0, 1)?; // limited range
            ci.write_bits(0b011, 3)?; // ci_chroma_sample_position_top = 2 (AVM_CSP_TOPLEFT)
            ci.pad()?;
            frame_obu(&ci.data)
        };

        let mut combined = valid_sh.clone();
        combined.extend_from_slice(&frame_obu(&ci0.data)?);
        combined.extend_from_slice(&make_non_base_ci(1, 0)?);
        combined.extend_from_slice(&make_non_base_ci(0, 1)?);
        let parsed = Av2CodecConfiguration::from_av2_config_obus(4, &combined)?;
        assert_eq!(parsed.color_primaries, ColorPrimaries::Bt2100);
        assert_eq!(parsed.transfer_characteristics, TransferCharacteristics::Pq);
        assert_eq!(parsed.matrix_coefficients, MatrixCoefficients::Bt2020Ncl);
        assert_eq!(parsed.yuv_range, YuvRange::Full);
        assert_eq!(
            parsed.chroma_sample_position,
            ChromaSamplePosition::Vertical
        );

        // Out-of-range CSP (> 5) in progressive CI OBU must be rejected.
        let mut bad_csp = OStream::default();
        bad_csp.write_bits(0, 1)?;
        bad_csp.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
        bad_csp.write_bits(0, 2)?;
        bad_csp.write_bits(1, 2)?; // progressive
        bad_csp.write_bits(0, 1)?; // no color_desc
        bad_csp.write_bits(1, 1)?; // csp present
        bad_csp.write_bits(0, 4)?;
        write_uvlc(&mut bad_csp, 6)?;
        bad_csp.pad()?;
        let mut with_bad_csp = valid_sh.clone();
        with_bad_csp.extend_from_slice(&frame_obu(&bad_csp.data)?);
        assert!(Av2CodecConfiguration::from_av2_config_obus(2, &with_bad_csp).is_err());

        // Interlaced CI OBU (ci_scan_type_idc != 1) with bottom CSP > 5 must be rejected (<= 5 ok).
        let make_interlaced_csp_obu = |top: u32, bottom: u32| -> AvifResult<Vec<u8>> {
            let mut obu = OStream::default();
            obu.write_bits(0, 1)?;
            obu.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
            obu.write_bits(0, 2)?;
            obu.write_bits(0, 2)?; // ci_scan_type_idc = 0 (non-progressive)
            obu.write_bits(0, 1)?; // no color_desc
            obu.write_bits(1, 1)?; // csp present
            obu.write_bits(0, 4)?;
            write_uvlc(&mut obu, top)?;
            write_uvlc(&mut obu, bottom)?;
            obu.pad()?;
            frame_obu(&obu.data)
        };
        let mut with_ok_interlaced = valid_sh.clone();
        with_ok_interlaced.extend_from_slice(&make_interlaced_csp_obu(0, 5)?);
        assert!(Av2CodecConfiguration::from_av2_config_obus(2, &with_ok_interlaced).is_ok());
        let mut with_bad_interlaced = valid_sh;
        with_bad_interlaced.extend_from_slice(&make_interlaced_csp_obu(0, 6)?);
        assert!(Av2CodecConfiguration::from_av2_config_obus(2, &with_bad_interlaced).is_err());
        Ok(())
    }
}
