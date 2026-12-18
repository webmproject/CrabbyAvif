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
use crate::internal_utils::stream::*;
use crate::utils::clap::CleanAperture;
use crate::utils::pixels::ChannelIdc;
use crate::*;
use std::hash::BuildHasher;

const MAX_IPMA_PROPERTY_INDEX: usize = (1 << 7) - 1;
const IPCO_LINEAR_SCAN_LIMIT: usize = 12;
const IPCO_HASH_TABLE_SIZE: usize = 256;
const IPCO_HASH_TABLE_MASK: usize = IPCO_HASH_TABLE_SIZE - 1;

// Deduplicates `ipco` item properties in a single pass directly inside the output `OStream`.
// Unique properties stay in place; duplicate properties rewind `stream` via `truncate()`.
// Uses a stack-resident span array + lazy 256-slot open-addressed index table (load factor <= 0.5
// given the 7-bit `ipma` cap of 127 unique properties) so no temporary `OStream`s or heap hash
// maps are allocated.
pub(crate) struct IpcoWriter<'a> {
    stream: &'a mut OStream,
    ranges: [(usize, usize); MAX_IPMA_PROPERTY_INDEX],
    count: usize,
    // 1-based index into `ranges` (0 = empty). Populated lazily once `count` exceeds
    // `IPCO_LINEAR_SCAN_LIMIT`.
    table: [u8; IPCO_HASH_TABLE_SIZE],
    table_populated: bool,
    // Cached 1-based property index for `&Encoder::image_metadata.icc` so multi-cell grids do not
    // serialize and compare the shared ICC profile once per item.
    shared_icc_index: Option<u8>,
}

impl<'a> IpcoWriter<'a> {
    pub(crate) fn new(stream: &'a mut OStream) -> Self {
        Self {
            stream,
            ranges: [(0, 0); MAX_IPMA_PROPERTY_INDEX],
            count: 0,
            table: [0; IPCO_HASH_TABLE_SIZE],
            table_populated: false,
            shared_icc_index: None,
        }
    }

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> usize {
        NonRandomHasherState.hash_one(bytes) as usize
    }

    fn populate_table(&mut self) -> AvifResult<()> {
        for i in 0..self.count {
            let &(start, end) = self.ranges.get(i).ok_or(AvifError::InvalidArgument)?;
            let slice = self
                .stream
                .data
                .get(start..end)
                .ok_or(AvifError::InvalidArgument)?;
            let mut slot = Self::hash_bytes(slice) & IPCO_HASH_TABLE_MASK;
            let mut inserted = false;
            for _ in 0..IPCO_HASH_TABLE_SIZE {
                let cell = self.table.get_mut(slot).ok_or(AvifError::InvalidArgument)?;
                if *cell == 0 {
                    *cell = (i + 1) as u8;
                    inserted = true;
                    break;
                }
                slot = (slot + 1) & IPCO_HASH_TABLE_MASK;
            }
            if !inserted {
                return AvifError::invalid_argument();
            }
        }
        self.table_populated = true;
        Ok(())
    }

    pub(crate) fn write_property<F>(&mut self, write_fn: F) -> AvifResult<u8>
    where
        F: FnOnce(&mut OStream) -> AvifResult<()>,
    {
        let start = self.stream.offset();
        write_fn(self.stream)?;
        let end = self.stream.offset();
        let prop_len = checked_sub!(end, start)?;

        if !self.table_populated {
            let prop = self
                .stream
                .data
                .get(start..end)
                .ok_or(AvifError::InvalidArgument)?;
            for i in 0..self.count {
                let &(s, e) = self.ranges.get(i).ok_or(AvifError::InvalidArgument)?;
                if checked_sub!(e, s)? == prop_len && self.stream.data.get(s..e) == Some(prop) {
                    self.stream.truncate(start);
                    return Ok((i + 1) as u8);
                }
            }
            if self.count >= MAX_IPMA_PROPERTY_INDEX {
                self.stream.truncate(start);
                return AvifError::invalid_argument();
            }
            let range_slot = self
                .ranges
                .get_mut(self.count)
                .ok_or(AvifError::InvalidArgument)?;
            *range_slot = (start, end);
            self.count += 1;
            if self.count > IPCO_LINEAR_SCAN_LIMIT {
                self.populate_table()?;
            }
            return Ok(self.count as u8);
        }

        let prop = self
            .stream
            .data
            .get(start..end)
            .ok_or(AvifError::InvalidArgument)?;
        let mut slot = Self::hash_bytes(prop) & IPCO_HASH_TABLE_MASK;
        for _ in 0..IPCO_HASH_TABLE_SIZE {
            let entry = *self.table.get(slot).ok_or(AvifError::InvalidArgument)? as usize;
            if entry == 0 {
                if self.count >= MAX_IPMA_PROPERTY_INDEX {
                    self.stream.truncate(start);
                    return AvifError::invalid_argument();
                }
                let range_slot = self
                    .ranges
                    .get_mut(self.count)
                    .ok_or(AvifError::InvalidArgument)?;
                *range_slot = (start, end);
                self.count += 1;
                let cell = self.table.get_mut(slot).ok_or(AvifError::InvalidArgument)?;
                *cell = self.count as u8;
                return Ok(self.count as u8);
            }
            let &(s, e) = self
                .ranges
                .get(checked_sub!(entry, 1)?)
                .ok_or(AvifError::InvalidArgument)?;
            if checked_sub!(e, s)? == prop_len && self.stream.data.get(s..e) == Some(prop) {
                self.stream.truncate(start);
                return Ok(entry as u8);
            }
            slot = (slot + 1) & IPCO_HASH_TABLE_MASK;
        }
        self.stream.truncate(start);
        AvifError::invalid_argument()
    }

    pub(crate) fn write_shared_icc<F>(
        &mut self,
        uses_shared_icc: bool,
        write_fn: F,
    ) -> AvifResult<u8>
    where
        F: FnOnce(&mut OStream) -> AvifResult<()>,
    {
        if uses_shared_icc {
            if let Some(index) = self.shared_icc_index {
                return Ok(index);
            }
            let index = self.write_property(write_fn)?;
            self.shared_icc_index = Some(index);
            return Ok(index);
        }
        self.write_property(write_fn)
    }
}

#[derive(Default)]
pub(crate) struct Item {
    pub id: u16,
    pub item_type: String,
    pub category: Category,
    // True if Sample Transforms derived image item input used as the least
    // significant bits of the bit depth extension, or as the least significant
    // bits of the mantissa for Recipe::Float32b.
    pub is_sato_least_significant_input: bool,
    pub codec: Option<Codec>,
    pub samples: Vec<Sample>,
    pub codec_configuration: Option<CodecConfiguration>,
    pub cell_index: usize,
    pub hidden_image: bool,
    pub infe_name: String,
    pub infe_content_type: String,
    pub mdat_offset_locations: Vec<usize>,
    pub iref_to_id: Option<u16>, // If some, then make an iref from this id to iref_to_id.
    pub iref_type: Option<String>,
    pub grid: Option<Grid>,
    pub associations: Vec<(
        u8,   // 1-based deduplicated ipco property_index (1..=127)
        bool, // essential
    )>,
    pub extra_layer_count: u32,
    pub dimg_from_id: Option<u16>, // If some, then make an iref from dimg_from_id to this id.
    pub metadata_payload: Vec<u8>,
}

impl fmt::Debug for Item {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> Result<(), fmt::Error> {
        write!(
            f,
            "Item: {{ id: {}, item_type: {}, has_codec: {} }}",
            self.id,
            self.item_type,
            self.codec.is_some()
        )
    }
}

impl Item {
    pub(crate) fn has_ipma(&self) -> bool {
        self.grid.is_some() || self.codec.is_some() || self.is_tmap() || self.is_sato()
    }

    pub(crate) fn is_metadata(&self) -> bool {
        match self.item_type.as_str() {
            "av01" => false,
            #[cfg(feature = "avm")]
            "av02" => false,
            "hvc1" => false, // Should not happen.
            #[cfg(feature = "jpegxl")]
            "hxlI" => false,
            _ => true,
        }
    }

    pub(crate) fn is_tmap(&self) -> bool {
        self.item_type == "tmap"
    }

    pub(crate) fn is_sato(&self) -> bool {
        self.item_type == "sato"
    }

    pub(crate) fn write_ispe(
        &mut self,
        stream: &mut OStream,
        image_metadata: &Image,
    ) -> AvifResult<()> {
        stream.start_full_box("ispe", (0, 0))?;
        let width = match &self.grid {
            Some(grid) => grid.width,
            None => image_metadata.width,
        };
        // unsigned int(32) image_width;
        stream.write_u32(width)?;
        let height = match &self.grid {
            Some(grid) => grid.height,
            None => image_metadata.height,
        };
        // unsigned int(32) image_height;
        stream.write_u32(height)?;
        stream.finish_box()
    }

    pub(crate) fn write_pixi(
        &mut self,
        stream: &mut OStream,
        image_metadata: &Image,
        force_write_extended_pixi: bool,
        codec_supports_native_alpha_channel: bool,
    ) -> AvifResult<()> {
        stream.start_full_box("pixi", (0, if force_write_extended_pixi { 1 } else { 0 }))?;
        let num_color_channels = if self.category == Category::Alpha {
            1
        } else {
            image_metadata.yuv_format.plane_count() as u8
        };
        let has_native_alpha_channel = self.category == Category::Color
            && image_metadata.alpha_present
            && codec_supports_native_alpha_channel;
        let num_channels = num_color_channels + if has_native_alpha_channel { 1 } else { 0 };
        // unsigned int (8) num_channels;
        stream.write_u8(num_channels)?;
        for _ in 0..num_channels {
            // unsigned int (8) bits_per_channel;
            stream.write_u8(image_metadata.depth)?;
        }
        if force_write_extended_pixi {
            // See ISO/IEC 23008-12 DAM 2.
            for i in 0..num_color_channels {
                let channel_idc = match self.category {
                    Category::Color | Category::Gainmap => {
                        ChannelIdc::FirstColorChannel as u32 + i as u32
                    }
                    Category::Alpha => ChannelIdc::Alpha as u32,
                };
                stream.write_bits(channel_idc, 3)?; // unsigned int(3) channel_idc;
                stream.write_bits(0, 1)?; // unsigned int(1) reserved;

                stream.write_bits(
                    if cfg!(feature = "satofloat") && image_metadata.depth == 32 {
                        1 // IEEE 754 float (only for Recipe::Float32b)
                    } else {
                        0 // unsigned int
                    },
                    2,
                )?; // unsigned int(2) component_format;

                let subsampling_type = match (self.category, i) {
                    (Category::Color | Category::Gainmap | Category::Alpha, 0) => 0, // 4:4:4
                    (Category::Color | Category::Gainmap, 1 | 2) => {
                        match image_metadata.yuv_format {
                            PixelFormat::Yuv444 => 0,
                            PixelFormat::Yuv422 => 1,
                            PixelFormat::Yuv420 => 2,
                            _ => unreachable!(),
                        }
                    }
                    _ => unreachable!(),
                };
                let subsampling_location = match (self.category, i) {
                    (Category::Color | Category::Gainmap | Category::Alpha, 0) => Some(0),
                    (Category::Color | Category::Gainmap, 1 | 2) => {
                        match (image_metadata.chroma_sample_position, subsampling_type) {
                            (ChromaSamplePosition::Unknown, 0) => Some(2), // 4:4:4 so (0, 0) is fine
                            (ChromaSamplePosition::Unknown, _) => None,
                            (ChromaSamplePosition::Vertical, _) => Some(0), // (0, 0.5)
                            (ChromaSamplePosition::Colocated, _) => Some(2), // (0, 0)
                            (ChromaSamplePosition::Reserved, _) => {
                                return AvifError::invalid_argument();
                            }
                        }
                    }
                    _ => unreachable!(),
                };
                if let Some(subsampling_location) = subsampling_location {
                    stream.write_bits(1, 1)?; // unsigned int(1) subsampling_flag;
                    stream.write_bits(0, 1)?; // unsigned int(1) channel_label_flag;
                    stream.write_bits(subsampling_type, 4)?; // unsigned int(4) subsampling_type;
                    stream.write_bits(subsampling_location, 4)?; // unsigned int(4) subsampling_location;
                } else {
                    // subsampling_location is unknown, better not signal it.
                    stream.write_bits(0, 1)?; // unsigned int(1) subsampling_flag;
                    stream.write_bits(0, 1)?; // unsigned int(1) channel_label_flag;
                }
            }

            if self.category == Category::Color
                && image_metadata.alpha_present
                && codec_supports_native_alpha_channel
            {
                // Assume the alpha channel to be last (RGBA, YUVA).
                stream.write_bits(ChannelIdc::Alpha as u32, 3)?; // unsigned int(3) channel_idc;
                stream.write_bits(0, 1)?; // unsigned int(1) reserved;
                stream.write_bits(0, 2)?; // unsigned int(2) component_format;
                stream.write_bits(0, 1)?; // unsigned int(1) subsampling_flag;
                stream.write_bits(0, 1)?; // unsigned int(1) channel_label_flag;
            }
        }
        stream.finish_box()
    }

    pub(crate) fn write_alpx(
        &mut self,
        stream: &mut OStream,
        image_metadata: &Image,
    ) -> AvifResult<()> {
        let version = 0;
        // Section 12.11.5.3.3 of ISO/IEC 14496-12: premultiplication_mode 0x01 means
        // premultiplied in non-linear RGB signal space, whereas 0x02 means linear RGB display
        // light space (after applying an EOTF). CrabbyAvif only supports premultiplication
        // directly in non-linear RGB signal space (see b/473502178).
        let flags = if image_metadata.alpha_premultiplied { 0x01 } else { 0x00 };
        stream.start_full_box("alpx", (version, flags))?;
        stream.write_u16(image_metadata.max_channel())?; // unsigned int (16) opaque_value;
        stream.write_u16(0)?; // unsigned int (16) transparent_value;
        stream.finish_box()
    }

    pub(crate) fn write_codec_config_box(&self, stream: &mut OStream) -> AvifResult<()> {
        match &self.codec_configuration {
            Some(CodecConfiguration::Av1(config)) => {
                stream.start_box("av1C")?;
                Self::write_av1_codec_config(config, stream)?;
                stream.finish_box()?;
            }
            #[cfg(feature = "avm")]
            Some(CodecConfiguration::Av2(config)) => {
                stream.start_box("av2C")?;
                Self::write_av2_codec_config(config, stream)?;
                stream.finish_box()?;
            }
            Some(CodecConfiguration::Hevc(_)) => unreachable!(),
            #[cfg(feature = "jpegxl")]
            Some(CodecConfiguration::JpegXl(config)) => {
                stream.start_box("hxlC")?;
                stream.write_bits(0, 3)?; // unsigned int(3) version;
                stream.write_bits(0, 2)?; // unsigned int(2) reserved = 0;
                stream.write_bool(config.have_animation)?; // unsigned int(1) have_animation;
                stream.write_bool(config.modular_16bit_buffers)?; // unsigned int(1) modular_16bit_buffers;
                stream.write_bool(config.xyb_encoded)?; // unsigned int(1) xyb_encoded;
                stream.write_u8(config.level)?; // unsigned int(8) level;
                stream.finish_box()?;
            }
            None => unreachable!(),
        }
        Ok(())
    }

    pub(crate) fn write_av1_codec_config(
        config: &Av1CodecConfiguration,
        stream: &mut OStream,
    ) -> AvifResult<()> {
        // unsigned int (1) marker = 1;
        stream.write_bits(1, 1)?;
        // unsigned int (7) version = 1;
        stream.write_bits(1, 7)?;
        // unsigned int(3) seq_profile;
        stream.write_bits(config.seq_profile.into(), 3)?;
        // unsigned int(5) seq_level_idx_0;
        stream.write_bits(config.seq_level_idx0.into(), 5)?;
        // unsigned int(1) seq_tier_0;
        stream.write_bits(config.seq_tier0.into(), 1)?;
        // unsigned int(1) high_bitdepth;
        stream.write_bool(config.high_bitdepth)?;
        // unsigned int(1) twelve_bit;
        stream.write_bool(config.twelve_bit)?;
        // unsigned int(1) monochrome;
        stream.write_bool(config.monochrome)?;
        // unsigned int(1) chroma_subsampling_x;
        stream.write_bits(config.chroma_subsampling_x.into(), 1)?;
        // unsigned int(1) chroma_subsampling_y;
        stream.write_bits(config.chroma_subsampling_y.into(), 1)?;
        // unsigned int(2) chroma_sample_position;
        stream.write_bits(config.chroma_sample_position as u32, 2)?;
        // unsigned int (3) reserved = 0;
        // unsigned int (1) initial_presentation_delay_present;
        // unsigned int (4) reserved = 0;
        stream.write_u8(0)?;
        Ok(())
    }

    #[cfg(feature = "avm")]
    pub(crate) fn write_av2_codec_config(
        config: &Av2CodecConfiguration,
        stream: &mut OStream,
    ) -> AvifResult<()> {
        if !(1..=256).contains(&config.config_obus_count) {
            return AvifError::unknown_error("Bad config_obus_count");
        }

        // https://aomediacodec.github.io/av2-isobmff/pr/40/index.html#av2c
        // unsigned int(8) reserved1 = 0;
        stream.write_u8(0)?;
        // unsigned int(8) config_obus_count_minus1;
        stream.write_u8((config.config_obus_count - 1) as u8)?;
        // for (i = 0; i < config_obus_count_minus1 + 1; ++i) {
        //   unsigned int(8) config_obu[];
        // }
        stream.write_slice(&config.config_obus)?;
        Ok(())
    }

    #[allow(non_snake_case)]
    pub(crate) fn write_auxC(&mut self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("auxC", (0, 0))?;
        stream
            .write_string_with_nul(&String::from("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"))?;
        stream.finish_box()
    }

    fn write_a1lx(&mut self, stream: &mut OStream) -> AvifResult<()> {
        let mut layer_sizes = Vec::new();
        for sample in self
            .samples
            .get(..usize_from_u32(self.extra_layer_count)?)
            .ok_or(AvifError::InvalidArgument)?
        {
            layer_sizes.try_push(sample.sample_data()?.len())?;
        }
        let has_large_size = layer_sizes.iter().any(|x| *x > 0xffff);
        stream.start_box("a1lx")?;
        // unsigned int(7) reserved = 0;
        stream.write_bits(0, 7)?;
        // unsigned int(1) large_size;
        stream.write_bool(has_large_size)?;
        // FieldLength = (large_size + 1) * 16;
        // unsigned int(FieldLength) layer_size[3];
        for i in 0..3 {
            let layer_size = *layer_sizes.get(i).unwrap_or(&0);
            if has_large_size {
                stream.write_u32(u32_from_usize(layer_size)?)?;
            } else {
                stream.write_u16(u16_from_usize(layer_size)?)?;
            }
        }
        stream.finish_box()
    }

    fn write_nclx(&self, stream: &mut OStream, image_metadata: &Image) -> AvifResult<()> {
        stream.start_box("colr")?;
        // unsigned int(32) colour_type;
        stream.write_str("nclx")?;
        // unsigned int(16) colour_primaries;
        stream.write_u16(image_metadata.color_primaries as u16)?;
        // unsigned int(16) transfer_characteristics;
        stream.write_u16(image_metadata.transfer_characteristics as u16)?;
        // unsigned int(16) matrix_coefficients;
        stream.write_u16(image_metadata.matrix_coefficients as u16)?;
        // unsigned int(1) full_range_flag;
        stream.write_bits(
            if image_metadata.yuv_range == YuvRange::Full { 1 } else { 0 },
            1,
        )?;
        // unsigned int(7) reserved = 0;
        stream.write_bits(0, 7)?;
        stream.finish_box()
    }

    fn write_pasp(&self, stream: &mut OStream, pasp: &PixelAspectRatio) -> AvifResult<()> {
        stream.start_box("pasp")?;
        // unsigned int(32) hSpacing;
        stream.write_u32(pasp.h_spacing)?;
        // unsigned int(32) vSpacing;
        stream.write_u32(pasp.v_spacing)?;
        stream.finish_box()
    }

    fn write_clli(
        &self,
        stream: &mut OStream,
        clli: &ContentLightLevelInformation,
    ) -> AvifResult<()> {
        stream.start_box("clli")?;
        // unsigned int(16) max_content_light_level
        stream.write_u16(clli.max_cll)?;
        // unsigned int(16) max_pic_average_light_level
        stream.write_u16(clli.max_pall)?;
        stream.finish_box()
    }

    fn write_clap(&self, stream: &mut OStream, clap: &CleanAperture) -> AvifResult<()> {
        stream.start_box("clap")?;
        // unsigned int(32) cleanApertureWidthN;
        // unsigned int(32) cleanApertureWidthD;
        stream.write_ufraction(clap.width)?;
        // unsigned int(32) cleanApertureHeightN;
        // unsigned int(32) cleanApertureHeightD;
        stream.write_ufraction(clap.height)?;
        // unsigned int(32) horizOffN;
        // unsigned int(32) horizOffD;
        stream.write_ufraction(clap.horiz_off)?;
        // unsigned int(32) vertOffN;
        // unsigned int(32) vertOffD;
        stream.write_ufraction(clap.vert_off)?;
        stream.finish_box()
    }

    fn write_irot(&self, stream: &mut OStream, angle: u8) -> AvifResult<()> {
        stream.start_box("irot")?;
        // unsigned int(6) reserved = 0;
        stream.write_bits(0, 6)?;
        // unsigned int(2) angle;
        stream.write_bits((angle & 0x03).into(), 2)?;
        stream.finish_box()
    }

    fn write_imir(&self, stream: &mut OStream, axis: u8) -> AvifResult<()> {
        stream.start_box("imir")?;
        // unsigned int(7) reserved = 0;
        stream.write_bits(0, 7)?;
        // unsigned int(1) axis;
        stream.write_bits((axis & 0x01).into(), 1)?;
        stream.finish_box()
    }

    fn write_icc(&self, stream: &mut OStream, image_metadata: &Image) -> AvifResult<()> {
        if image_metadata.icc.is_empty() {
            return Ok(());
        }
        stream.start_box("colr")?;
        // unsigned int(32) colour_type;
        stream.write_str("prof")?;
        stream.write_slice(&image_metadata.icc)?;
        stream.finish_box()
    }

    fn write_transformative_properties(
        &mut self,
        ipco: &mut IpcoWriter<'_>,
        metadata: &Image,
    ) -> AvifResult<()> {
        if let Some(clap) = metadata.clap {
            let index = ipco.write_property(|s| self.write_clap(s, &clap))?;
            self.associations.try_push((index, true))?;
        }
        if let Some(angle) = metadata.irot_angle {
            let index = ipco.write_property(|s| self.write_irot(s, angle))?;
            self.associations.try_push((index, true))?;
        }
        if let Some(axis) = metadata.imir_axis {
            let index = ipco.write_property(|s| self.write_imir(s, axis))?;
            self.associations.try_push((index, true))?;
        }
        Ok(())
    }

    pub(crate) fn write_properties(
        &mut self,
        image_metadata: &Image,
        item_metadata: &Image,
        uses_shared_icc: bool,
        ipco: &mut IpcoWriter<'_>,
        force_write_extended_pixi: bool,
        codec_supports_native_alpha_channel: bool,
    ) -> AvifResult<()> {
        if !self.has_ipma() {
            return Ok(());
        }

        let index = ipco.write_property(|s| self.write_ispe(s, item_metadata))?;
        self.associations.try_push((index, false))?;

        // TODO: check for is_tmap and alt_plane_depth.
        let index = ipco.write_property(|s| {
            self.write_pixi(
                s,
                item_metadata,
                force_write_extended_pixi,
                codec_supports_native_alpha_channel,
            )
        })?;
        self.associations.try_push((index, false))?;

        let force_write_alpx = force_write_extended_pixi; // Assumed.
        if codec_supports_native_alpha_channel
            && item_metadata.alpha_present
            && (item_metadata.alpha_premultiplied || force_write_alpx)
        {
            let index = ipco.write_property(|s| self.write_alpx(s, item_metadata))?;
            self.associations.try_push((index, false))?;
        }

        if self.codec.is_some() {
            let index = ipco.write_property(|s| self.write_codec_config_box(s))?;
            self.associations.try_push((index, true))?;
        }

        match self.category {
            Category::Color => {
                // Color properties.
                // Note the 'tmap' item when a gain map is present also has category set to
                // Category::Color.
                // Note a derived 'grid' or 'sato' item can have any category.
                if !item_metadata.icc.is_empty() {
                    let index = ipco
                        .write_shared_icc(uses_shared_icc, |s| self.write_icc(s, item_metadata))?;
                    self.associations.try_push((index, false))?;
                }
                let index = ipco.write_property(|s| self.write_nclx(s, item_metadata))?;
                self.associations.try_push((index, false))?;
                if let Some(pasp) = item_metadata.pasp {
                    let index = ipco.write_property(|s| self.write_pasp(s, &pasp))?;
                    self.associations.try_push((index, false))?;
                }
                // HDR properties.
                if let Some(clli) = item_metadata.clli {
                    let index = ipco.write_property(|s| self.write_clli(s, &clli))?;
                    self.associations.try_push((index, false))?;
                }
            }
            Category::Alpha => {
                let index = ipco.write_property(|s| self.write_auxC(s))?;
                self.associations.try_push((index, false))?;
            }
            Category::Gainmap => {
                let index = ipco.write_property(|s| self.write_nclx(s, item_metadata))?;
                self.associations.try_push((index, false))?;
                if let Some(pasp) = image_metadata.pasp {
                    let index = ipco.write_property(|s| self.write_pasp(s, &pasp))?;
                    self.associations.try_push((index, false))?;
                }
                if item_metadata.pasp.is_some() {
                    return AvifError::unknown_error(
                        "pixel aspect ratio property must be associated with the base image",
                    );
                }
            }
        }
        if self.extra_layer_count > 0 {
            let index = ipco.write_property(|s| self.write_a1lx(s))?;
            self.associations.try_push((index, false))?;
            // We don't write 'lsel' property since many decoders do not support it and will reject
            // the image, see https://github.com/AOMediaCodec/libavif/pull/2429
        }
        // ISO/IEC 23008-12 (HEIF), Section 6.5.1:
        //   Readers shall allow and ignore descriptive properties following the first
        //   transformative or unrecognized property, whichever is earlier, in the sequence
        //   associating properties with an item.
        //   Writers should arrange the descriptive properties specified in 6.5 prior to
        //   any other properties in the sequence associating properties with an item.
        match self.category {
            Category::Color | Category::Alpha => {
                self.write_transformative_properties(ipco, item_metadata)?;
            }
            Category::Gainmap => {
                if item_metadata.clap.is_some()
                    || item_metadata.irot_angle.is_some()
                    || item_metadata.imir_axis.is_some()
                {
                    return AvifError::unknown_error(
                        "transformative properties must be associated with the base image",
                    );
                }
                self.write_transformative_properties(ipco, image_metadata)?;
            }
        }
        Ok(())
    }

    pub(crate) fn write_tkhd(
        &self,
        stream: &mut OStream,
        image_metadata: &Image,
        duration: u64,
        creation_time: u64,
        modification_time: u64,
    ) -> AvifResult<()> {
        stream.start_full_box("tkhd", (1, 1))?;
        // unsigned int(64) creation_time;
        stream.write_u64(creation_time)?;
        // unsigned int(64) modification_time;
        stream.write_u64(modification_time)?;
        // unsigned int(32) track_ID;
        stream.write_u32(self.id as u32)?;
        // const unsigned int(32) reserved = 0;
        stream.write_u32(0)?;
        // unsigned int(64) duration;
        stream.write_u64(duration)?;
        // const unsigned int(32)[2] reserved = 0;
        stream.write_u32(0)?;
        stream.write_u32(0)?;
        // template int(16) layer = 0;
        stream.write_u16(0)?;
        // template int(16) alternate_group = 0;
        stream.write_u16(0)?;
        // template int(16) volume = {if track_is_audio 0x0100 else 0};
        stream.write_u16(0)?;
        // const unsigned int(16) reserved = 0;
        stream.write_u16(0)?;
        // template int(32)[9] matrix
        stream.write_slice(&mp4box::UNITY_MATRIX)?;
        // unsigned int(32) width;
        stream.write_u32(image_metadata.width << 16)?;
        // unsigned int(32) height;
        stream.write_u32(image_metadata.height << 16)?;
        stream.finish_box()
    }

    pub(crate) fn write_tref(&self, stream: &mut OStream) -> AvifResult<()> {
        if let Some(iref_to_id) = self.iref_to_id {
            stream.start_box("tref")?;
            {
                stream.start_box(self.iref_type.as_ref().unwrap().as_str())?;
                stream.write_u32(iref_to_id as u32)?;
                stream.finish_box()?;
            }
            stream.finish_box()?;
        }
        Ok(())
    }

    pub(crate) fn write_edts(
        &self,
        stream: &mut OStream,
        loop_count: u64,
        duration: u64,
    ) -> AvifResult<()> {
        stream.start_box("edts")?;
        {
            let elst_flags = if loop_count == 1 { 0 } else { 1 };
            stream.start_full_box("elst", (1, elst_flags))?;
            // unsigned int(32) entry_count;
            stream.write_u32(1)?;
            // unsigned int(64) segment_duration;
            stream.write_u64(duration)?;
            // int(64) media_time;
            stream.write_u64(0)?;
            // int(16) media_rate_integer;
            stream.write_u16(1)?;
            // int(16) media_rate_fraction = 0;
            stream.write_u16(0)?;
            stream.finish_box()?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_vmhd(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("vmhd", (0, 1))?;
        // template unsigned int(16) graphicsmode = 0; (copy over the existing image)
        stream.write_u16(0)?;
        // template unsigned int(16)[3] opcolor = {0, 0, 0};
        stream.write_u16(0)?;
        stream.write_u16(0)?;
        stream.write_u16(0)?;
        stream.finish_box()
    }

    pub(crate) fn write_dinf(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_box("dinf")?;
        {
            stream.start_full_box("dref", (0, 0))?;
            // unsigned int(32) entry_count
            stream.write_u32(1)?;
            {
                // flags:1 means data is in this file
                stream.start_full_box("url ", (0, 1))?;
                stream.finish_box()?;
            }
            stream.finish_box()?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_ccst(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("ccst", (0, 0))?;
        // unsigned int(1) all_ref_pics_intra;
        stream.write_bits(0, 1)?;
        // unsigned int(1) intra_pred_used;
        stream.write_bits(1, 1)?;
        // unsigned int(4) max_ref_per_pic;
        stream.write_bits(15, 4)?;
        // unsigned int(26) reserved;
        stream.write_bits(0, 2)?;
        stream.write_u8(0)?;
        stream.write_u8(0)?;
        stream.write_u8(0)?;
        stream.finish_box()
    }

    pub(crate) fn write_auxi(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("auxi", (0, 0))?;
        //  string aux_track_type;
        stream.write_str_with_nul(AUXI_ALPHA_URN)?;
        stream.finish_box()
    }

    pub(crate) fn write_stsd(
        &mut self,
        stream: &mut OStream,
        image_metadata: &Image,
        force_write_extended_pixi: bool,
        codec_supports_native_alpha_channel: bool,
    ) -> AvifResult<()> {
        stream.start_full_box("stsd", (0, 0))?;
        // unsigned int(32) entry_count;
        stream.write_u32(1)?;
        {
            stream.start_box(match self.codec_configuration {
                Some(CodecConfiguration::Av1(_)) => "av01",
                #[cfg(feature = "avm")]
                Some(CodecConfiguration::Av2(_)) => "av02",
                Some(CodecConfiguration::Hevc(_)) => unreachable!(),
                #[cfg(feature = "jpegxl")]
                Some(CodecConfiguration::JpegXl(_)) => "hxlS",
                None => unreachable!(),
            })?;
            // const unsigned int(8)[6] reserved = 0;
            for _ in 0..6 {
                stream.write_u8(0)?;
            }
            // unsigned int(16) data_reference_index;
            stream.write_u16(1)?;
            // unsigned int(16) pre_defined = 0;
            stream.write_u16(0)?;
            // const unsigned int(16) reserved = 0;
            stream.write_u16(0)?;
            // unsigned int(32)[3] pre_defined = 0;
            stream.write_u32(0)?;
            stream.write_u32(0)?;
            stream.write_u32(0)?;
            // unsigned int(16) width;
            stream.write_u16(u16_from_u32(image_metadata.width)?)?;
            // unsigned int(16) height;
            stream.write_u16(u16_from_u32(image_metadata.height)?)?;
            // template unsigned int(32) horizresolution
            stream.write_u32(0x00480000)?;
            // template unsigned int(32) vertresolution
            stream.write_u32(0x00480000)?;
            // const unsigned int(32) reserved = 0;
            stream.write_u32(0)?;
            // template unsigned int(16) frame_count = 1;
            stream.write_u16(1)?;
            // bit(8) compressorname[32];
            // Section 12.1.3.3 of ISO/IEC 14496-12: byte 0 is the number of displayable UTF-8
            // bytes (at most 31), followed by those bytes and padding to 32 bytes total.
            let compressor_name: &[u8] = match self.codec_configuration {
                Some(CodecConfiguration::Av1(_)) => b"AOM Coding with CrabbyAvif",
                #[cfg(feature = "avm")]
                Some(CodecConfiguration::Av2(_)) => b"AVM Coding with CrabbyAvif",
                Some(CodecConfiguration::Hevc(_)) => unreachable!(),
                #[cfg(feature = "jpegxl")]
                Some(CodecConfiguration::JpegXl(_)) => b"JPEG XL Coding with CrabbyAvif",
                None => unreachable!(),
            };
            let mut compressor_name_field = [0u8; 32];
            let Some(dst) = compressor_name_field.get_mut(1..=compressor_name.len()) else {
                return AvifError::unknown_error("compressorname exceeds 31 bytes");
            };
            dst.copy_from_slice(compressor_name);
            compressor_name_field[0] = compressor_name.len() as u8;
            stream.write_slice(&compressor_name_field)?;
            // template unsigned int(16) depth = 0x0018;
            stream.write_u16(0x0018)?;
            // int(16) pre_defined = -1
            stream.write_u16(0xffff)?;

            self.write_codec_config_box(stream)?;
            if self.category == Category::Color {
                self.write_icc(stream, image_metadata)?;
                self.write_nclx(stream, image_metadata)?;
                // TODO: Determine if HDR and transformative properties have to be written here or
                // not.
            }
            if force_write_extended_pixi {
                self.write_pixi(
                    stream,
                    image_metadata,
                    force_write_extended_pixi,
                    codec_supports_native_alpha_channel,
                )?;
            }
            let force_write_alpx = force_write_extended_pixi; // Assumed.
            if self.category == Category::Color
                && codec_supports_native_alpha_channel
                && image_metadata.alpha_present
                && (image_metadata.alpha_premultiplied || force_write_alpx)
            {
                self.write_alpx(stream, image_metadata)?;
            }
            self.write_ccst(stream)?;
            if self.category == Category::Alpha {
                self.write_auxi(stream)?;
            }

            stream.finish_box()?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_stts(
        &self,
        stream: &mut OStream,
        duration_in_timescales: &Vec<u64>,
    ) -> AvifResult<()> {
        let mut stts: Vec<(u64, u32)> = Vec::new();
        let mut current_value = None;
        let mut current_count = 0;
        for duration in duration_in_timescales {
            if let Some(current) = current_value {
                if *duration == current {
                    current_count += 1;
                } else {
                    stts.try_push((current, current_count))?;
                    current_value = Some(*duration);
                    current_count = 1;
                }
            } else {
                current_value = Some(*duration);
                current_count = 1;
            }
        }
        if let Some(current) = current_value {
            stts.try_push((current, current_count))?;
        }

        stream.start_full_box("stts", (0, 0))?;
        // unsigned int(32) entry_count;
        stream.write_u32(u32_from_usize(stts.len())?)?;
        for (sample_delta, sample_count) in stts {
            // unsigned int(32) sample_count;
            stream.write_u32(sample_count)?;
            // unsigned int(32) sample_delta;
            stream.write_u32(u32_from_u64(sample_delta)?)?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_stsc(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("stsc", (0, 0))?;
        // unsigned int(32) entry_count;
        stream.write_u32(1)?;
        // unsigned int(32) first_chunk;
        stream.write_u32(1)?;
        // unsigned int(32) samples_per_chunk;
        stream.write_u32(u32_from_usize(self.samples.len())?)?;
        // unsigned int(32) sample_description_index;
        stream.write_u32(1)?;
        stream.finish_box()
    }

    pub(crate) fn write_stsz(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("stsz", (0, 0))?;
        // unsigned int(32) sample_size;
        stream.write_u32(0)?;
        // unsigned int(32) sample_count;
        stream.write_u32(u32_from_usize(self.samples.len())?)?;
        for sample in &self.samples {
            // unsigned int(32) entry_size;
            stream.write_u32(u32_from_usize(sample.sample_data()?.len())?)?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_stco(&mut self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("stco", (0, 0))?;
        // unsigned int(32) entry_count;
        stream.write_u32(1)?;
        // unsigned int(32) chunk_offset;
        self.mdat_offset_locations.try_push(stream.offset())?;
        stream.write_u32(0)?;
        stream.finish_box()
    }

    pub(crate) fn write_stss(&mut self, stream: &mut OStream) -> AvifResult<()> {
        let sync_samples_count = self.samples.iter().filter(|x| x.sync).count();
        if sync_samples_count == self.samples.len() {
            // ISO/IEC 14496-12, Section 8.6.2.1:
            //   If the SyncSampleBox is not present, every sample is a sync sample.
            return Ok(());
        }
        stream.start_full_box("stss", (0, 0))?;
        // unsigned int(32) entry_count;
        stream.write_u32(u32_from_usize(sync_samples_count)?)?;
        for (index, sample) in self.samples.iter().enumerate() {
            if !sample.sync {
                continue;
            }
            // unsigned int(32) sample_number;
            stream.write_u32(u32_from_usize(index + 1)?)?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_stbl(
        &mut self,
        stream: &mut OStream,
        image_metadata: &Image,
        duration_in_timescales: &Vec<u64>,
        force_write_extended_pixi: bool,
        codec_supports_native_alpha_channel: bool,
    ) -> AvifResult<()> {
        stream.start_box("stbl")?;
        self.write_stsd(
            stream,
            image_metadata,
            force_write_extended_pixi,
            codec_supports_native_alpha_channel,
        )?;
        self.write_stts(stream, duration_in_timescales)?;
        self.write_stsc(stream)?;
        self.write_stsz(stream)?;
        self.write_stco(stream)?;
        self.write_stss(stream)?;
        stream.finish_box()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::mp4box::Av1CodecConfiguration;

    #[test]
    fn write_stsd_compressorname_is_length_prefixed() -> AvifResult<()> {
        let cases = [
            (
                CodecConfiguration::Av1(Av1CodecConfiguration::default()),
                b"AOM Coding with CrabbyAvif".as_slice(),
            ),
            #[cfg(feature = "avm")]
            (
                CodecConfiguration::Av2(crate::parser::mp4box::Av2CodecConfiguration {
                    config_obus_count: 1,
                    ..Default::default()
                }),
                b"AVM Coding with CrabbyAvif".as_slice(),
            ),
            #[cfg(feature = "jpegxl")]
            (
                CodecConfiguration::JpegXl(
                    crate::parser::mp4box::JpegXlCodecConfiguration::default(),
                ),
                b"JPEG XL Coding with CrabbyAvif".as_slice(),
            ),
        ];
        let image_metadata = Image {
            width: 16,
            height: 16,
            depth: 8,
            yuv_format: PixelFormat::Yuv420,
            ..Default::default()
        };
        for (codec_config, expected_name) in cases {
            let mut item = Item {
                id: 1,
                category: Category::Color,
                codec_configuration: Some(codec_config),
                ..Default::default()
            };
            let mut stream = OStream::default();
            item.write_stsd(&mut stream, &image_metadata, false, false)?;
            // stsd header (12) + entry_count (4) + sample entry header (8) + SampleEntry (8) +
            // VisualSampleEntry fields before compressorname (2 + 2 + 12 + 2 + 2 + 4 + 4 + 4 + 2).
            const COMPRESSORNAME_OFFSET: usize = 12 + 4 + 8 + 8 + 34;
            let field = &stream.data[COMPRESSORNAME_OFFSET..COMPRESSORNAME_OFFSET + 32];
            assert_eq!(field[0] as usize, expected_name.len());
            assert_eq!(&field[1..1 + expected_name.len()], expected_name);
            assert!(field[1 + expected_name.len()..].iter().all(|&b| b == 0));
        }
        Ok(())
    }
}
