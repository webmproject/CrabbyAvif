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

use crate::gainmap::GainMapMetadata;
use crate::internal_utils::stream::OStream;
use crate::internal_utils::*;
use crate::*;
use std::collections::hash_map::Entry;

pub(crate) const UNITY_MATRIX: [u8; 9 * 4] = [
    0x00, 0x01, 0x00, 0x00, //
    0x00, 0x00, 0x00, 0x00, //
    0x00, 0x00, 0x00, 0x00, //
    0x00, 0x00, 0x00, 0x00, //
    0x00, 0x01, 0x00, 0x00, //
    0x00, 0x00, 0x00, 0x00, //
    0x00, 0x00, 0x00, 0x00, //
    0x00, 0x00, 0x00, 0x00, //
    0x40, 0x00, 0x00, 0x00, //
];

pub(crate) fn write_hdlr(stream: &mut OStream, handler_type: &str) -> AvifResult<()> {
    stream.start_full_box("hdlr", (0, 0))?;
    // unsigned int(32) pre_defined = 0;
    stream.write_u32(0)?;
    // unsigned int(32) handler_type;
    stream.write_str(handler_type)?;
    // const unsigned int(32)[3] reserved = 0;
    stream.write_u32(0)?;
    stream.write_u32(0)?;
    stream.write_u32(0)?;
    // string name;
    stream.write_string_with_nul(&String::from(""))?;
    stream.finish_box()
}

pub(crate) fn write_pitm(stream: &mut OStream, item_id: u16) -> AvifResult<()> {
    stream.start_full_box("pitm", (0, 0))?;
    //  unsigned int(16) item_ID;
    stream.write_u16(item_id)?;
    stream.finish_box()
}

pub(crate) fn write_grid(stream: &mut OStream, grid: &Grid) -> AvifResult<()> {
    // ISO/IEC 23008-12 6.6.2.3.2
    // aligned(8) class ImageGrid {
    //     unsigned int(8) version = 0;
    //     unsigned int(8) flags;
    //     FieldLength = ((flags & 1) + 1) * 16;
    //     unsigned int(8) rows_minus_one;
    //     unsigned int(8) columns_minus_one;
    //     unsigned int(FieldLength) output_width;
    //     unsigned int(FieldLength) output_height;
    // }
    let flags = if grid.width > 65535 || grid.height > 65535 { 1 } else { 0 };
    // unsigned int(8) version = 0;
    stream.write_u8(0)?;
    // unsigned int(8) flags;
    stream.write_u8(flags)?;
    // unsigned int(8) rows_minus_one;
    stream.write_u8(u8_from_u32(checked_sub!(grid.rows, 1)?)?)?;
    // unsigned int(8) columns_minus_one;
    stream.write_u8(u8_from_u32(checked_sub!(grid.columns, 1)?)?)?;
    // unsigned int(FieldLength) output_width;
    // unsigned int(FieldLength) output_height;
    if flags == 1 {
        stream.write_u32(grid.width)?;
        stream.write_u32(grid.height)?;
    } else {
        stream.write_u16(grid.width as u16)?;
        stream.write_u16(grid.height as u16)?;
    }
    Ok(())
}

pub(crate) fn write_tmap(metadata: &GainMapMetadata) -> AvifResult<Vec<u8>> {
    let mut stream = OStream::default();
    // ToneMapImage syntax as per section 6.6.2.4.2 of ISO/IEC 23008-12:2024
    // amendment "Support for tone map derived image items and other improvements".
    // unsigned int(8) version = 0;
    stream.write_u8(0)?;
    // GainMapMetadata syntax as per clause C.2.2 of ISO 21496-1
    // unsigned int(16) minimum_version;
    stream.write_u16(0)?;
    // unsigned int(16) writer_version;
    stream.write_u16(0)?;
    // unsigned int(1) is_multichannel;
    stream.write_bool(metadata.channel_count() == 3)?;
    // unsigned int(1) use_base_colour_space;
    stream.write_bool(metadata.use_base_color_space)?;
    // unsigned int(6) reserved;
    stream.write_bits(0, 6)?;
    // unsigned int(32) base_hdr_headroom_numerator;
    // unsigned int(32) base_hdr_headroom_denominator;
    stream.write_ufraction(metadata.base_hdr_headroom)?;
    // unsigned int(32) alternate_hdr_headroom_numerator;
    // unsigned int(32) alternate_hdr_headroom_denominator;
    stream.write_ufraction(metadata.alternate_hdr_headroom)?;
    for i in 0..metadata.channel_count() as usize {
        // int(32) gain_map_min_numerator;
        // unsigned int(32) gain_map_min_denominator
        stream.write_fraction(metadata.min[i])?;
        // int(32) gain_map_max_numerator;
        // unsigned int(32) gain_map_max_denominator;
        stream.write_fraction(metadata.max[i])?;
        // unsigned int(32) gamma_numerator;
        // unsigned int(32) gamma_denominator;
        stream.write_ufraction(metadata.gamma[i])?;
        // int(32) base_offset_numerator;
        // unsigned int(32) base_offset_denominator;
        stream.write_fraction(metadata.base_offset[i])?;
        // int(32) alternate_offset_numerator;
        // unsigned int(32) alternate_offset_denominator;
        stream.write_fraction(metadata.alternate_offset[i])?;
    }
    Ok(stream.data)
}

// Writes |data| to |stream| unless an identical whole chunk was already written to mdat,
// returning its offset. Empty slices return |mdat_start_offset| (matching libavif). Reserves
// space before writing so OOM cannot leave partial bytes.
fn write_chunk_dedupe<'a>(
    stream: &mut OStream,
    mdat_start_offset: usize,
    written_chunks: &mut crate::HashMap<&'a [u8], usize>,
    data: &'a [u8],
) -> AvifResult<usize> {
    if data.is_empty() {
        return Ok(mdat_start_offset);
    }
    written_chunks
        .try_reserve(1)
        .map_err(AvifError::map_out_of_memory)?;
    match written_chunks.entry(data) {
        Entry::Occupied(entry) => Ok(*entry.get()),
        Entry::Vacant(entry) => {
            let offset = stream.offset();
            stream.write_slice(data)?;
            entry.insert(offset);
            Ok(offset)
        }
    }
}

impl Encoder {
    pub(crate) fn write_avif_ftyp(&self, stream: &mut OStream) -> AvifResult<()> {
        let mut compatible_brands = Vec::new();
        compatible_brands.try_extend_from_slice(&["avif", "mif1", "miaf"])?;
        // TODO: check if avio brand is necessary.
        if self.is_sequence() {
            compatible_brands.try_extend_from_slice(&["avis", "msf1", "iso8"])?;
        }
        if self.items.iter().any(|x| x.is_tmap()) {
            compatible_brands.try_push("tmap")?;
        }
        match self.image_metadata.depth {
            8 | 10 => match self.image_metadata.yuv_format {
                PixelFormat::Yuv420 => compatible_brands.try_push("MA1B")?,
                PixelFormat::Yuv444 => compatible_brands.try_push("MA1A")?,
                _ => {}
            },
            _ => {}
        }

        stream.start_box("ftyp")?;
        // unsigned int(32) major_brand;
        stream.write_str(if self.is_sequence() { "avis" } else { "avif" })?;
        // unsigned int(32) minor_version;
        stream.write_u32(0)?;
        // unsigned int(32) compatible_brands[];
        for compatible_brand in &compatible_brands {
            stream.write_str(compatible_brand)?;
        }
        stream.finish_box()
    }

    #[cfg(feature = "avm")]
    pub(crate) fn write_avif2_ftyp(&self, stream: &mut OStream) -> AvifResult<()> {
        // TODO: b/437292541 - Adapt once AVIF2 is finalized.
        let mut compatible_brands = Vec::new();
        compatible_brands.try_extend_from_slice(&["av2f", "mif1", "miaf"])?;
        if self.is_sequence() {
            compatible_brands.try_extend_from_slice(&["av2s", "msf1", "iso8"])?;
        }
        if self.items.iter().any(|x| x.is_tmap()) {
            compatible_brands.try_push("tmap")?;
        }
        match self.image_metadata.depth {
            8 | 10 => match self.image_metadata.yuv_format {
                PixelFormat::Yuv420 => compatible_brands.try_push("MA1B")?,
                PixelFormat::Yuv444 => compatible_brands.try_push("MA1A")?,
                _ => {}
            },
            _ => {}
        }

        stream.start_box("ftyp")?;
        // unsigned int(32) major_brand;
        stream.write_str(if self.is_sequence() { "av2s" } else { "av2f" })?;
        // unsigned int(32) minor_version;
        stream.write_u32(0)?;
        // unsigned int(32) compatible_brands[];
        for compatible_brand in &compatible_brands {
            stream.write_str(compatible_brand)?;
        }
        stream.finish_box()
    }

    #[cfg(feature = "jpegxl")]
    pub(crate) fn write_jpegxl_ftyp(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_box("ftyp")?;
        // No need to repeat the major_brand in the compatible_brands starting
        // with ISO/IEC 14496-12:2025/DAmd 1.
        let (major_brand, compatible_brands): (&str, &[&str]) = if self.is_sequence() {
            (
                "hxlS",
                &[
                    "msf1", // HEIF
                    "iso8", // ISOBMFF
                    // Also contains an image item.
                    "hxlI", // HEIF-JXL
                    "mif1", // HEIF
                    "miaf", // MIAF
                ],
            )
        } else {
            ("hxlI", &["mif1", "miaf"])
        };
        // unsigned int(32) major_brand;
        stream.write_str(major_brand)?;
        // unsigned int(32) minor_version;
        stream.write_u32(0)?;
        // unsigned int(32) compatible_brands[];
        for compatible_brand in compatible_brands {
            stream.write_str(compatible_brand)?;
        }
        if self.items.iter().any(|x| x.is_tmap()) {
            stream.write_str("tmap")?;
        }
        stream.finish_box()
    }

    pub(crate) fn write_ftyp(&self, stream: &mut OStream) -> AvifResult<()> {
        match self.settings.codec_choice.actual() {
            CodecChoice::Aom => self.write_avif_ftyp(stream),
            #[cfg(feature = "avm")]
            CodecChoice::Avm => self.write_avif2_ftyp(stream),
            #[cfg(feature = "jpegxl")]
            CodecChoice::Libjxl => self.write_jpegxl_ftyp(stream),
            _ => unreachable!(),
        }
    }

    pub(crate) fn write_iloc(stream: &mut OStream, items: &mut Vec<&mut Item>) -> AvifResult<()> {
        stream.start_full_box("iloc", (0, 0))?;
        // unsigned int(4) offset_size;
        // unsigned int(4) length_size;
        stream.write_u8(0x44)?;
        // unsigned int(4) base_offset_size;
        // unsigned int(4) reserved;
        stream.write_u8(0)?;
        // unsigned int(16) item_count;
        stream.write_u16(u16_from_usize(items.len())?)?;

        for item in items {
            // unsigned int(16) item_ID;
            stream.write_u16(item.id)?;
            // unsigned int(16) data_reference_index;
            stream.write_u16(0)?;

            if item.extra_layer_count > 0 {
                let layer_count = item.extra_layer_count as u16 + 1;
                // unsigned int(16) extent_count;
                stream.write_u16(layer_count)?;
                for i in 0..layer_count as usize {
                    item.mdat_offset_locations.try_push(stream.offset())?;
                    // unsigned int(offset_size*8) extent_offset;
                    stream.write_u32(0)?;
                    // unsigned int(length_size*8) extent_length;
                    let sample = item.samples.get(i).ok_or(AvifError::InvalidArgument)?;
                    stream.write_u32(u32_from_usize(sample.sample_data()?.len())?)?;
                }
            } else {
                // unsigned int(16) extent_count;
                stream.write_u16(1)?;
                item.mdat_offset_locations.try_push(stream.offset())?;
                // unsigned int(offset_size*8) extent_offset;
                stream.write_u32(0)?;
                let extent_length = if let Some(sample) = item.samples.first() {
                    u32_from_usize(sample.sample_data()?.len())?
                } else {
                    u32_from_usize(item.metadata_payload.len())?
                };
                // unsigned int(length_size*8) extent_length;
                stream.write_u32(extent_length)?;
            }
        }

        stream.finish_box()
    }

    pub(crate) fn write_iinf(stream: &mut OStream, items: &Vec<&mut Item>) -> AvifResult<()> {
        stream.start_full_box("iinf", (0, 0))?;

        // unsigned int(16) entry_count;
        stream.write_u16(u16_from_usize(items.len())?)?;

        for item in items {
            let flags = if item.hidden_image { 1 } else { 0 };
            stream.start_full_box("infe", (2, flags))?;
            // unsigned int(16) item_ID;
            stream.write_u16(item.id)?;
            // unsigned int(16) item_protection_index;
            stream.write_u16(0)?;
            // unsigned int(32) item_type;
            stream.write_string(&item.item_type)?;
            // utf8string item_name;
            stream.write_string_with_nul(&item.infe_name)?;
            match item.item_type.as_str() {
                "mime" => {
                    // utf8string content_type;
                    stream.write_string_with_nul(&item.infe_content_type)?
                    // utf8string content_encoding; //optional
                }
                "uri " => {
                    // utf8string item_uri_type;
                    return AvifError::not_implemented();
                }
                _ => {}
            }
            stream.finish_box()?;
        }

        stream.finish_box()
    }

    pub(crate) fn write_iref(&self, stream: &mut OStream) -> AvifResult<()> {
        let mut dimg_by_from_id: crate::HashMap<u16, Vec<u16>> = crate::HashMap::default();
        for dimg_item in &self.items {
            if let Some(from_id) = dimg_item.dimg_from_id {
                if let Some(to_ids) = dimg_by_from_id.get_mut(&from_id) {
                    to_ids.try_push(dimg_item.id)?;
                } else {
                    let mut to_ids = Vec::new();
                    to_ids.try_push(dimg_item.id)?;
                    dimg_by_from_id
                        .try_reserve(1)
                        .map_err(AvifError::map_out_of_memory)?;
                    dimg_by_from_id.insert(from_id, to_ids);
                }
            }
        }
        let mut box_started = false;
        for item in &self.items {
            if let Some(dimg_item_ids) = dimg_by_from_id.get(&item.id) {
                if !box_started {
                    stream.start_full_box("iref", (0, 0))?;
                    box_started = true;
                }
                stream.start_box("dimg")?;
                // unsigned int(16) from_item_ID;
                stream.write_u16(item.id)?;
                // unsigned int(16) reference_count;
                stream.write_u16(u16_from_usize(dimg_item_ids.len())?)?;
                for &dimg_item_id in dimg_item_ids {
                    // unsigned int(16) to_item_ID;
                    stream.write_u16(dimg_item_id)?;
                }
                stream.finish_box()?;
            }
            if let Some(iref_to_id) = item.iref_to_id {
                if !box_started {
                    stream.start_full_box("iref", (0, 0))?;
                    box_started = true;
                }
                let iref_type = item.iref_type.as_ref().unwrap().as_str();
                stream.start_box(iref_type)?;
                // unsigned int(16) from_item_ID;
                stream.write_u16(item.id)?;
                if iref_type == "cdsc" && self.alternative_item_ids.contains(&iref_to_id) {
                    // Associate the same metadata with each item in the same 'altr' group.
                    // unsigned int(16) reference_count;
                    stream.write_u16(u16_from_usize(self.alternative_item_ids.len())?)?;
                    for &to_id in &self.alternative_item_ids {
                        // unsigned int(16) to_item_ID;
                        stream.write_u16(to_id)?;
                    }
                } else {
                    // unsigned int(16) reference_count;
                    stream.write_u16(1)?;
                    // unsigned int(16) to_item_ID;
                    stream.write_u16(iref_to_id)?;
                }
                stream.finish_box()?;
            }
        }
        if box_started {
            stream.finish_box()?;
        }
        Ok(())
    }

    pub(crate) fn write_grpl(&mut self, stream: &mut OStream) -> AvifResult<()> {
        if self.alternative_item_ids.is_empty() {
            return Ok(());
        }
        stream.start_box("grpl")?;

        stream.start_full_box("altr", (0, 0))?;
        // Section 8.18.3.3 of ISO 14496-12 (ISOBMFF) says:
        //   group_id is a non-negative integer assigned to the particular grouping that shall not
        //   be equal to any group_id value of any other EntityToGroupBox, any item_ID value of the
        //   hierarchy level (file, movie. or track) that contains the GroupsListBox, or any
        //   track_ID value (when theGroupsListBox is contained in the file level).
        let group_id = (self.items.iter().map(|item| item.id).max().unwrap_or(0) as u32) + 1;
        stream.write_u32(group_id)?;
        stream.write_u32(u32_from_usize(self.alternative_item_ids.len())?)?;
        for item_id in self.alternative_item_ids.iter() {
            stream.write_u32((*item_id).into())?;
        }
        stream.finish_box()?;
        // end of altr

        stream.finish_box()
    }

    pub(crate) fn write_iprp(&mut self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_box("iprp")?;
        // ipco
        stream.start_box("ipco")?;
        #[allow(unused_mut)] // Warning when "satofloat" is disabled.
        let mut must_write_extended_pixi = self.settings.must_write_extended_pixi();
        let codec_supports_native_alpha_channel =
            self.settings.codec_supports_native_alpha_channel();
        {
            let mut ipco = IpcoWriter::new(stream);
            for item in &mut self.items {
                let mut tmp_metadata;
                let (item_metadata, uses_shared_icc) = if item.is_tmap() {
                    (&self.alt_image_metadata, false)
                } else if item.category == Category::Gainmap {
                    (&self.gainmap_image_metadata, false)
                } else {
                    match self.final_recipe.unwrap() {
                        Recipe::Auto => unreachable!(),
                        Recipe::None => (&self.image_metadata, true),
                        Recipe::BitDepthExtension8b8b => {
                            if item.is_sato() {
                                // Sample Transform derived image item.
                                assert_eq!(self.image_metadata.depth, 16);
                                (&self.image_metadata, true)
                            } else {
                                // Primary item (most significant bits) or hidden image item (least
                                // significant bits).
                                tmp_metadata = self.image_metadata.shallow_clone();
                                tmp_metadata.depth = 8;
                                (&tmp_metadata, false)
                            }
                        }
                        Recipe::BitDepthExtension12b4b
                        | Recipe::BitDepthExtension12b8bOverlap4b => {
                            if item.is_sato() {
                                // Sample Transform derived image item.
                                assert_eq!(self.image_metadata.depth, 16);
                                (&self.image_metadata, true)
                            } else if item.is_sato_least_significant_input {
                                // Hidden image item (least significant bits).
                                tmp_metadata = self.image_metadata.shallow_clone();
                                tmp_metadata.depth = 8;
                                (&tmp_metadata, false)
                            } else {
                                // Primary item (most significant bits).
                                tmp_metadata = self.image_metadata.shallow_clone();
                                tmp_metadata.depth = 12;
                                (&tmp_metadata, false)
                            }
                        }
                        #[cfg(feature = "satofloat")]
                        Recipe::Float32b => {
                            if item.is_sato() {
                                // Sample Transform derived image item.
                                tmp_metadata = self.image_metadata.try_deep_clone()?; // Keep ICC.
                                tmp_metadata.depth = 32;
                                must_write_extended_pixi = true; // To signal floating point format.
                                (&tmp_metadata, false)
                            } else if item.hidden_image {
                                // Any of the two hidden image items (containing 1 lsb of exponent plus
                                // 11 bits of mantissa, or 12 bits of mantissa).
                                tmp_metadata = self.image_metadata.shallow_clone();
                                tmp_metadata.depth = 12;
                                (&tmp_metadata, false)
                            } else {
                                // Primary image item (containing the sign bit and 7 msb of exponent).
                                // This should be signaled as signed 8-bit integer samples through the
                                // extended 'pixi' property. However displaying 7 bits of exponent makes
                                // little sense as a primary image item anyway, so keep them unsigned
                                // and use a regular 'pixi' for maximum compatibility.
                                assert_eq!(self.image_metadata.depth, 8);
                                (&self.image_metadata, true)
                            }
                        }
                    }
                };
                item.write_properties(
                    &self.image_metadata,
                    item_metadata,
                    uses_shared_icc,
                    &mut ipco,
                    must_write_extended_pixi,
                    codec_supports_native_alpha_channel,
                )?;
            }
        }
        stream.finish_box()?;
        // end of ipco

        // ipma
        stream.start_full_box("ipma", (0, 0))?;
        let entry_count = u32_from_usize(
            self.items
                .iter()
                .filter(|&item| !item.associations.is_empty())
                .count(),
        )?;
        // unsigned int(32) entry_count;
        stream.write_u32(entry_count)?;
        for item in &self.items {
            if item.associations.is_empty() {
                continue;
            }
            // unsigned int(16) item_ID;
            stream.write_u16(item.id)?;
            // unsigned int(8) association_count;
            stream.write_u8(u8_from_usize(item.associations.len())?)?;
            for &(property_index, essential) in &item.associations {
                // bit(1) essential;
                stream.write_bool(essential)?;
                if property_index == 0 || property_index >= (1 << 7) {
                    return AvifError::invalid_argument();
                }
                // unsigned int(7) property_index;
                stream.write_bits(property_index as u32, 7)?;
            }
        }
        stream.finish_box()?;
        // end of ipma

        stream.finish_box()
    }

    pub(crate) fn write_mvhd(
        &mut self,
        stream: &mut OStream,
        duration: u64,
        creation_time: u64,
        modification_time: u64,
    ) -> AvifResult<()> {
        stream.start_full_box("mvhd", (1, 0))?;
        // unsigned int(64) creation_time;
        stream.write_u64(creation_time)?;
        // unsigned int(64) modification_time;
        stream.write_u64(modification_time)?;
        // unsigned int(32) timescale;
        stream.write_u32(u32_from_u64(self.settings.timescale)?)?;
        // unsigned int(64) duration;
        stream.write_u64(duration)?;
        // template int(32) rate = 0x00010000; // typically 1.0
        stream.write_u32(0x00010000)?;
        // template int(16) volume = 0x0100; // typically, full volume
        stream.write_u16(0x0100)?;
        // const bit(16) reserved = 0;
        stream.write_u16(0)?;
        // const unsigned int(32)[2] reserved = 0;
        stream.write_u32(0)?;
        stream.write_u32(0)?;
        // template int(32)[9] matrix
        stream.write_slice(&UNITY_MATRIX)?;
        // bit(32)[6] pre_defined = 0;
        for _ in 0..6 {
            stream.write_u32(0)?;
        }
        // unsigned int(32) next_track_ID;
        // Section 8.2.2.3 of ISO/IEC 14496-12: non-zero and strictly larger than the largest
        // track_ID in use.
        let max_track_id = self
            .items
            .iter()
            .filter(|item| !item.samples.is_empty())
            .map(|item| u32::from(item.id))
            .max()
            .unwrap_or(0);
        stream.write_u32(checked_add!(max_track_id, 1)?)?;
        stream.finish_box()
    }

    pub(crate) fn write_track_meta(&mut self, stream: &mut OStream) -> AvifResult<()> {
        let mut metadata_items: Vec<_> = self
            .items
            .iter_mut()
            .filter(|x| x.is_metadata())
            .try_collect()?;
        if metadata_items.is_empty() {
            return Ok(());
        }
        stream.start_full_box("meta", (0, 0))?;
        write_hdlr(stream, "pict")?;
        Self::write_iloc(stream, &mut metadata_items)?;
        Self::write_iinf(stream, &metadata_items)?;
        stream.finish_box()
    }

    pub(crate) fn write_tracks(
        &mut self,
        stream: &mut OStream,
        duration: u64,
        total_duration: u64,
        creation_time: u64,
        modification_time: u64,
    ) -> AvifResult<()> {
        for index in 0..self.items.len() {
            let item = self.items.get(index).ok_or(AvifError::InvalidArgument)?;
            if item.samples.is_empty() {
                continue;
            }
            stream.start_box("trak")?;
            item.write_tkhd(
                stream,
                &self.image_metadata,
                total_duration,
                creation_time,
                modification_time,
            )?;
            item.write_tref(stream)?;
            item.write_edts(
                stream,
                self.settings.repetition_count.loop_count(),
                duration,
            )?;
            if item.category == Category::Color {
                self.write_track_meta(stream)?;
            }
            let item = self.items.get(index).ok_or(AvifError::InvalidArgument)?;
            // mdia
            {
                stream.start_box("mdia")?;
                // mdhd
                {
                    stream.start_full_box("mdhd", (1, 0))?;
                    // unsigned int(64) creation_time;
                    stream.write_u64(creation_time)?;
                    // unsigned int(64) modification_time;
                    stream.write_u64(modification_time)?;
                    // unsigned int(32) timescale;
                    stream.write_u32(u32_from_u64(self.settings.timescale)?)?;
                    // unsigned int(64) duration;
                    stream.write_u64(duration)?;
                    // bit(1) pad = 0; unsigned int(5)[3] language; ("und")
                    stream.write_u16(21956)?;
                    // unsigned int(16) pre_defined = 0;
                    stream.write_u16(0)?;
                    stream.finish_box()?;
                }
                write_hdlr(
                    stream,
                    if item.category == Category::Alpha { "auxv" } else { "pict" },
                )?;
                // minf
                {
                    stream.start_box("minf")?;
                    item.write_vmhd(stream)?;
                    item.write_dinf(stream)?;
                    let force_write_extended_pixi = self.settings.must_write_extended_pixi();
                    let codec_supports_native_alpha_channel =
                        self.settings.codec_supports_native_alpha_channel();
                    let item_mut = self
                        .items
                        .get_mut(index)
                        .ok_or(AvifError::InvalidArgument)?;
                    item_mut.write_stbl(
                        stream,
                        &self.image_metadata,
                        &self.duration_in_timescales,
                        force_write_extended_pixi,
                        codec_supports_native_alpha_channel,
                    )?;
                    stream.finish_box()?;
                }
                stream.finish_box()?;
            }
            stream.finish_box()?;
        }
        Ok(())
    }

    pub(crate) fn write_mdat(&self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_box("mdat")?;
        let mut layered_item_ids = [Vec::new(), Vec::new()];
        // Use multiple passes to pack the items in the following order:
        //   * Pass 0: metadata (Exif/XMP/gain map metadata)
        //   * Pass 1: alpha, gain map image (AV1)
        //   * Pass 2: all other item data (AV1 color)
        //
        // See here for the discussion on alpha coming before color:
        // https://github.com/AOMediaCodec/libavif/issues/287
        //
        // Exif and XMP are packed first as they're required to be fully available by
        // Decoder::parse() before it returns AVIF_RESULT_OK, unless ignore_xmp and ignore_exif are
        // enabled.
        let mdat_start_offset = stream.offset();
        let mut written_chunks: crate::HashMap<&[u8], usize> = crate::HashMap::default();
        for pass in 0..=2 {
            for item in &self.items {
                let is_metadata = matches!(item.item_type.as_str(), "mime" | "Exif" | "tmap");
                if (pass == 0) != is_metadata {
                    continue;
                }
                if pass == 1 && !matches!(item.category, Category::Alpha | Category::Gainmap) {
                    continue;
                }
                if pass == 2 && item.category != Category::Color {
                    continue;
                }
                if self.settings.extra_layer_count > 0 && !item.samples.is_empty() {
                    if item.category == Category::Color {
                        layered_item_ids[1].try_push(item.id)?;
                    } else if item.category == Category::Alpha {
                        layered_item_ids[0].try_push(item.id)?;
                    }
                    continue;
                }

                let chunk_offset = match item.samples.as_slice() {
                    [sample] => write_chunk_dedupe(
                        stream,
                        mdat_start_offset,
                        &mut written_chunks,
                        sample.sample_data()?,
                    )?,
                    samples @ [_, _, ..] => {
                        // If there is more than 1 sample, then we do not de-duplicate the
                        // chunks, and later chunks will not reuse bytes inside them.
                        let offset = stream.offset();
                        for sample in samples {
                            stream.write_slice(sample.sample_data()?)?;
                        }
                        offset
                    }
                    [] if !item.metadata_payload.is_empty() => write_chunk_dedupe(
                        stream,
                        mdat_start_offset,
                        &mut written_chunks,
                        &item.metadata_payload,
                    )?,
                    [] => {
                        // Empty item, ignore it.
                        continue;
                    }
                };
                for mdat_offset_location in &item.mdat_offset_locations {
                    stream.write_u32_at_offset(
                        u32_from_usize(chunk_offset)?,
                        *mdat_offset_location,
                    )?;
                }
            }
        }
        // TODO: simplify this code.
        for layered_item_id in &layered_item_ids {
            if layered_item_id.is_empty() {
                continue;
            }
            let mut layer_index = 0;
            loop {
                let mut has_more_samples = false;
                for item_id in layered_item_id {
                    let item = self.item(*item_id)?;

                    if item.samples.len() <= layer_index {
                        // Already written all samples for this item.
                        continue;
                    } else if item.samples.len() > layer_index + 1 {
                        has_more_samples = true;
                    }

                    let chunk_offset = stream.offset();
                    let sample = item
                        .samples
                        .get(layer_index)
                        .ok_or(AvifError::InvalidArgument)?;
                    stream.write_slice(sample.sample_data()?)?;
                    let mdat_offset_location = *item
                        .mdat_offset_locations
                        .get(layer_index)
                        .ok_or(AvifError::InvalidArgument)?;
                    stream
                        .write_u32_at_offset(u32_from_usize(chunk_offset)?, mdat_offset_location)?;
                }
                layer_index += 1;
                if !has_more_samples {
                    break;
                }
            }
        }
        stream.finish_box()
    }

    pub(crate) fn write_meta(&mut self, stream: &mut OStream) -> AvifResult<()> {
        stream.start_full_box("meta", (0, 0))?;
        write_hdlr(stream, "pict")?;
        write_pitm(stream, self.primary_item_id)?;
        let mut items_ref: Vec<_> = self.items.iter_mut().try_collect()?;
        Self::write_iloc(stream, &mut items_ref)?;
        Self::write_iinf(stream, &items_ref)?;
        self.write_iref(stream)?;
        self.write_iprp(stream)?;
        self.write_grpl(stream)?;
        stream.finish_box()
    }

    fn convert_unix_epoch_to_iso_bmff_epoch(value: u64) -> AvifResult<u64> {
        // Unix epoch is seconds since midnight, Jan. 1, 1970 UTC.
        // ISO BMFF epoch is seconds since midnight, Jan. 1 1904 UTC.
        // There were 17 leap years in between 1904 (inclusive) and 1970 (exclusive). So the
        // conversion formula would be:
        const EPOCH_OFFSET: u64 = ((1970 - 1904) * 365 + 17) * 24 * 60 * 60; // 2082844800
        checked_add!(value, EPOCH_OFFSET)
    }

    pub(crate) fn write_moov(
        &mut self,
        stream: &mut OStream,
        creation_time: Option<u64>,
        modification_time: Option<u64>,
    ) -> AvifResult<()> {
        if !self.is_sequence() {
            return Ok(());
        }
        let frames_duration_in_timescales = self
            .duration_in_timescales
            .iter()
            .try_fold(0u64, |acc, &x| acc.checked_add(x))
            .ok_or(AvifError::UnknownError("".into()))?;
        let now = if creation_time.is_none() || modification_time.is_none() {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| AvifError::UnknownError("system clock before Unix epoch".into()))?
                .as_secs()
        } else {
            0
        };
        let creation_time =
            Self::convert_unix_epoch_to_iso_bmff_epoch(creation_time.unwrap_or(now))?;
        let modification_time =
            Self::convert_unix_epoch_to_iso_bmff_epoch(modification_time.unwrap_or(now))?;
        let total_duration_in_timescales = if self.settings.repetition_count.is_infinite() {
            u64::MAX
        } else {
            let loop_count = self.settings.repetition_count.loop_count();
            if frames_duration_in_timescales == 0 {
                return AvifError::invalid_argument();
            }
            checked_mul!(frames_duration_in_timescales, loop_count)?
        };
        stream.start_box("moov")?;
        self.write_mvhd(
            stream,
            total_duration_in_timescales,
            creation_time,
            modification_time,
        )?;
        self.write_tracks(
            stream,
            frames_duration_in_timescales,
            total_duration_in_timescales,
            creation_time,
            modification_time,
        )?;
        stream.finish_box()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(1, 2)]
    #[test_case(2, 1)]
    #[test_case(255, 255)]
    #[test_case(256, 1)]
    #[test_case(1, 256)]
    #[test_case(256, 256)]
    fn write_grid_rows_columns(rows: u32, columns: u32) -> AvifResult<()> {
        let grid = Grid {
            rows,
            columns,
            width: columns * 64,
            height: rows * 64,
        };
        let mut stream = OStream::default();
        write_grid(&mut stream, &grid)?;
        // version, flags, rows_minus_one, columns_minus_one, output_width, output_height
        let mut expected = vec![0, 0, (rows - 1) as u8, (columns - 1) as u8];
        expected.extend_from_slice(&(grid.width as u16).to_be_bytes());
        expected.extend_from_slice(&(grid.height as u16).to_be_bytes());
        assert_eq!(stream.data, expected);
        Ok(())
    }

    #[test_case(0, 1)]
    #[test_case(1, 0)]
    #[test_case(257, 1)]
    #[test_case(1, 257)]
    fn write_grid_invalid_rows_columns(rows: u32, columns: u32) {
        let grid = Grid {
            rows,
            columns,
            width: 64,
            height: 64,
        };
        let mut stream = OStream::default();
        assert!(write_grid(&mut stream, &grid).is_err());
    }

    #[test]
    fn write_chunk_dedupe_whole_chunks() -> AvifResult<()> {
        let mut stream = OStream::default();
        stream.write_u32(0)?; // Prefix before mdat.
        let mdat_start = stream.offset();
        let mut written_chunks: crate::HashMap<&[u8], usize> = crate::HashMap::default();

        let chunk_a = [1, 2, 3, 4, 5, 6];
        let chunk_sub = [3, 4, 5];
        let chunk_b = [10, 11, 12];

        assert_eq!(
            write_chunk_dedupe(&mut stream, mdat_start, &mut written_chunks, &chunk_a),
            Ok(4)
        );
        assert_eq!(stream.offset(), 10);

        // Identical chunk reuses existing offset without extending stream.
        assert_eq!(
            write_chunk_dedupe(&mut stream, mdat_start, &mut written_chunks, &chunk_a),
            Ok(4)
        );
        assert_eq!(stream.offset(), 10);

        // Substring of a prior chunk is written as a distinct whole chunk.
        assert_eq!(
            write_chunk_dedupe(&mut stream, mdat_start, &mut written_chunks, &chunk_sub),
            Ok(10)
        );
        assert_eq!(stream.offset(), 13);

        // Repeated substring chunk now deduplicates to its own chunk offset.
        assert_eq!(
            write_chunk_dedupe(&mut stream, mdat_start, &mut written_chunks, &chunk_sub),
            Ok(10)
        );
        assert_eq!(stream.offset(), 13);

        // Non-duplicate chunk extends stream.
        assert_eq!(
            write_chunk_dedupe(&mut stream, mdat_start, &mut written_chunks, &chunk_b),
            Ok(13)
        );
        assert_eq!(stream.offset(), 16);

        // Empty slice returns mdat_start without extending stream.
        assert_eq!(
            write_chunk_dedupe(&mut stream, mdat_start, &mut written_chunks, &[]),
            Ok(mdat_start)
        );
        assert_eq!(stream.offset(), 16);
        Ok(())
    }

    #[test]
    fn write_mdat_deduplicates_chunks() -> AvifResult<()> {
        let mut encoder = Encoder::default();
        let mut stream = OStream::default();

        let mut push_item = |mut item: Item,
                             expected: Vec<u8>,
                             expectations: &mut Vec<(usize, Vec<u8>)>|
         -> AvifResult<usize> {
            let loc = stream.offset();
            stream.write_u32(0)?;
            item.mdat_offset_locations.push(loc);
            encoder.items.push(item);
            expectations.push((loc, expected));
            Ok(expectations.len() - 1)
        };

        let mut expectations = Vec::new();
        // Exif and tmap are written once in Pass 0 and skipped in Pass 1 and Pass 2 even when
        // tagged with Category::Color.
        let exif_payload = b"ExifPayloadData".to_vec();
        let exif_idx = push_item(
            Item {
                id: 1,
                item_type: "Exif".into(),
                metadata_payload: exif_payload.clone(),
                ..Default::default()
            },
            exif_payload.clone(),
            &mut expectations,
        )?;

        let tmap_payload = b"TmapPayloadData".to_vec();
        let tmap_idx = push_item(
            Item {
                id: 2,
                item_type: "tmap".into(),
                category: Category::Color,
                metadata_payload: tmap_payload.clone(),
                ..Default::default()
            },
            tmap_payload.clone(),
            &mut expectations,
        )?;

        // Identical grid payloads across Alpha (Pass 1) and Color (Pass 2) deduplicate.
        let grid_payload = vec![0, 0, 11, 15, 0x1f, 0xe0, 0x18, 0x00];
        let grid_alpha_idx = push_item(
            Item {
                id: 3,
                item_type: "grid".into(),
                category: Category::Alpha,
                metadata_payload: grid_payload.clone(),
                ..Default::default()
            },
            grid_payload.clone(),
            &mut expectations,
        )?;
        let grid_color_idx = push_item(
            Item {
                id: 4,
                item_type: "grid".into(),
                category: Category::Color,
                metadata_payload: grid_payload.clone(),
                ..Default::default()
            },
            grid_payload.clone(),
            &mut expectations,
        )?;

        // Multi-sample items write contiguously and must not populate the dedupe map for later
        // single-sample chunks even when sample 0 matches |alpha_payload|.
        let alpha_payload = vec![0xAA; 256];
        let multi_tail = vec![0xBB; 64];
        let mut multi_expected = alpha_payload.clone();
        multi_expected.extend_from_slice(&multi_tail);
        let multi_idx = push_item(
            Item {
                id: 5,
                item_type: "av01".into(),
                category: Category::Alpha,
                samples: vec![
                    Sample::create(alpha_payload.clone(), 0..alpha_payload.len(), true),
                    Sample::create(multi_tail.clone(), 0..multi_tail.len(), false),
                ],
                ..Default::default()
            },
            multi_expected.clone(),
            &mut expectations,
        )?;

        // Empty single-sample item returns mdat_start_offset without writing payload bytes.
        let empty_sample_idx = push_item(
            Item {
                id: 7,
                item_type: "av01".into(),
                category: Category::Alpha,
                samples: vec![Sample::create(Vec::new(), 0..0, true)],
                ..Default::default()
            },
            Vec::new(),
            &mut expectations,
        )?;

        // Two identical alpha samples deduplicate in Pass 1 (not reusing |multi_idx|).
        let alpha1_idx = push_item(
            Item {
                id: 8,
                item_type: "av01".into(),
                category: Category::Alpha,
                samples: vec![Sample::create(
                    alpha_payload.clone(),
                    0..alpha_payload.len(),
                    true,
                )],
                ..Default::default()
            },
            alpha_payload.clone(),
            &mut expectations,
        )?;
        let alpha2_idx = push_item(
            Item {
                id: 9,
                item_type: "av01".into(),
                category: Category::Alpha,
                samples: vec![Sample::create(
                    alpha_payload.clone(),
                    0..alpha_payload.len(),
                    true,
                )],
                ..Default::default()
            },
            alpha_payload.clone(),
            &mut expectations,
        )?;

        // 192 color cells: 190 unique 4 KiB payloads + 2 duplicates of cell 0.
        let mut cell0_payload = vec![0x12u8; 4096];
        cell0_payload[0..4].copy_from_slice(&0u32.to_be_bytes());
        let mut unique_color_bytes = 0usize;
        let mut cell_indices = Vec::with_capacity(192);
        for idx in 0u32..192 {
            let payload = if idx == 0 || idx == 95 || idx == 191 {
                if idx == 0 {
                    unique_color_bytes += cell0_payload.len();
                }
                cell0_payload.clone()
            } else {
                let mut data = vec![0x12u8; 4096];
                data[0..4].copy_from_slice(&idx.to_be_bytes());
                data[4092..4096].copy_from_slice(&idx.to_le_bytes());
                unique_color_bytes += data.len();
                data
            };
            let cell_idx = push_item(
                Item {
                    id: (10 + idx) as u16,
                    item_type: "av01".into(),
                    category: Category::Color,
                    samples: vec![Sample::create(payload.clone(), 0..payload.len(), true)],
                    ..Default::default()
                },
                payload,
                &mut expectations,
            )?;
            cell_indices.push(cell_idx);
        }

        // Empty [] item keeps its initial mdat_offset_location value (0).
        let empty_item_loc = stream.offset();
        stream.write_u32(0)?;
        encoder.items.push(Item {
            id: 6,
            item_type: "av01".into(),
            category: Category::Alpha,
            mdat_offset_locations: vec![empty_item_loc],
            ..Default::default()
        });

        let mdat_box_start = stream.offset();
        encoder.write_mdat(&mut stream)?;

        // Verify total mdat size equals header (8 bytes) + unique payloads only.
        let expected_unique_bytes = exif_payload.len()
            + tmap_payload.len()
            + grid_payload.len()
            + multi_expected.len()
            + alpha_payload.len()
            + unique_color_bytes;
        assert_eq!(stream.offset() - mdat_box_start, 8 + expected_unique_bytes);
        assert_eq!(
            u32::from_be_bytes(
                stream.data[empty_item_loc..empty_item_loc + 4]
                    .try_into()
                    .unwrap()
            ),
            0
        );

        // Verify every patched offset points to exact payload bytes.
        let mut offsets = Vec::with_capacity(expectations.len());
        for (loc, expected) in &expectations {
            let offset =
                u32::from_be_bytes(stream.data[*loc..*loc + 4].try_into().unwrap()) as usize;
            assert_eq!(
                &stream.data[offset..offset + expected.len()],
                expected.as_slice()
            );
            offsets.push(offset);
        }

        assert_eq!(offsets[empty_sample_idx], mdat_box_start + 8);
        assert!(offsets[exif_idx] < offsets[tmap_idx]);
        assert!(offsets[tmap_idx] < offsets[grid_alpha_idx]);
        assert_eq!(offsets[grid_alpha_idx], offsets[grid_color_idx]);
        assert_ne!(offsets[multi_idx], offsets[alpha1_idx]);
        assert_eq!(offsets[alpha1_idx], offsets[alpha2_idx]);
        assert_eq!(offsets[cell_indices[0]], offsets[cell_indices[95]]);
        assert_eq!(offsets[cell_indices[0]], offsets[cell_indices[191]]);
        assert_ne!(offsets[cell_indices[0]], offsets[cell_indices[1]]);
        Ok(())
    }

    // Dummy encoder so item.codec.is_some() makes write_properties() emit av1C; trait methods
    // are not called by write_iprp().
    struct DummyEncoder;

    impl crate::codecs::Encoder for DummyEncoder {
        fn encode_image(
            &mut self,
            _image: &Image,
            _category: Category,
            _config: &EncoderConfig,
            _output_samples: &mut Vec<Sample>,
        ) -> AvifResult<()> {
            Ok(())
        }

        fn finish(&mut self, _output_samples: &mut Vec<Sample>) -> AvifResult<()> {
            Ok(())
        }

        fn get_codec_config(
            &self,
            _image: &Image,
            _is_single_image: bool,
            _is_lossless: bool,
            _output_samples: &[Sample],
        ) -> AvifResult<CodecConfiguration> {
            Ok(CodecConfiguration::Av1(Av1CodecConfiguration::default()))
        }
    }

    #[test]
    fn write_mvhd_next_track_id_exceeds_max_track_id() -> AvifResult<()> {
        let cases: &[(&[(u16, bool)], u32)] = &[
            (&[], 1),
            (&[(1, true)], 2),
            (&[(1, true), (2, true)], 3),
            (&[(1, true), (2, false)], 2),
            (&[(1, false), (5, true)], 6),
        ];
        for (items, expected_next_track_id) in cases {
            let mut encoder = Encoder::default();
            for &(id, has_samples) in *items {
                encoder.items.push(Item {
                    id,
                    samples: if has_samples { vec![Sample::default()] } else { Vec::new() },
                    ..Default::default()
                });
            }
            let mut stream = OStream::default();
            encoder.write_mvhd(&mut stream, 10, 0, 0)?;
            assert_eq!(stream.data.len(), 120);
            let next_track_id = u32::from_be_bytes(stream.data[116..120].try_into().unwrap());
            assert_eq!(next_track_id, *expected_next_track_id, "items={items:?}");
        }
        Ok(())
    }

    #[test]
    fn write_iref_empty() -> AvifResult<()> {
        let mut encoder = Encoder::default();
        encoder.items.push(Item {
            id: 1,
            item_type: "av01".into(),
            ..Default::default()
        });
        let mut stream = OStream::default();
        encoder.write_iref(&mut stream)?;
        assert!(stream.data.is_empty());
        Ok(())
    }

    #[test]
    fn write_iref_grid_and_references() -> AvifResult<()> {
        let mut encoder = Encoder::default();
        // Item 1 acts as both a dimg parent of grid cells 2..=193 and an early child of item 196,
        // matching real tmap/sato encodes where child items precede their parent item.
        encoder.items.push(Item {
            id: 1,
            item_type: "grid".into(),
            dimg_from_id: Some(196),
            ..Default::default()
        });
        for id in 2u16..=193 {
            encoder.items.push(Item {
                id,
                item_type: "av01".into(),
                dimg_from_id: Some(1),
                ..Default::default()
            });
        }
        encoder.items.push(Item {
            id: 194,
            item_type: "av01".into(),
            iref_type: Some("auxl".into()),
            iref_to_id: Some(1),
            ..Default::default()
        });
        encoder.items.push(Item {
            id: 195,
            item_type: "Exif".into(),
            iref_type: Some("cdsc".into()),
            iref_to_id: Some(1),
            ..Default::default()
        });
        encoder.items.push(Item {
            id: 196,
            item_type: "tmap".into(),
            ..Default::default()
        });
        encoder.items.push(Item {
            id: 197,
            item_type: "av01".into(),
            dimg_from_id: Some(196),
            ..Default::default()
        });
        encoder.items.push(Item {
            id: 198,
            item_type: "av01".into(),
            dimg_from_id: Some(196),
            ..Default::default()
        });
        encoder.alternative_item_ids = vec![196, 1];

        let mut stream = OStream::default();
        encoder.write_iref(&mut stream)?;

        let mut reader = IStream::create(&stream.data);
        let box_size = reader.read_u32()? as usize;
        assert_eq!(box_size, stream.data.len());
        assert_eq!(reader.read_fourcc()?, b"iref");
        assert_eq!(reader.read_version_and_flags()?, (0, 0));

        let mut parsed = Vec::new();
        while reader.has_bytes_left()? {
            let entry_size = reader.read_u32()? as usize;
            let entry_type = reader.read_fourcc()?;
            let from_id = reader.read_u16()?;
            let ref_count = reader.read_u16()? as usize;
            assert_eq!(entry_size, 8 + 4 + ref_count * 2);
            let mut to_ids = Vec::with_capacity(ref_count);
            for _ in 0..ref_count {
                to_ids.push(reader.read_u16()?);
            }
            parsed.push((entry_type, from_id, to_ids));
        }

        assert_eq!(
            parsed,
            vec![
                (FourCC(*b"dimg"), 1, (2u16..=193).collect()),
                (FourCC(*b"auxl"), 194, vec![1]),
                (FourCC(*b"cdsc"), 195, vec![196, 1]),
                (FourCC(*b"dimg"), 196, vec![1, 197, 198]),
            ]
        );
        Ok(())
    }

    #[test]
    fn write_pixi_rejects_reserved_chroma_sample_position() {
        let mut item = Item {
            id: 1,
            category: Category::Color,
            ..Default::default()
        };
        let image_metadata = Image {
            width: 16,
            height: 16,
            depth: 8,
            yuv_format: PixelFormat::Yuv420,
            chroma_sample_position: ChromaSamplePosition::Reserved,
            ..Default::default()
        };
        let mut stream = OStream::default();
        assert_eq!(
            item.write_pixi(&mut stream, &image_metadata, true, false),
            Err(AvifError::InvalidArgument)
        );
    }

    #[test]
    fn write_iprp_deduplicates_properties() -> AvifResult<()> {
        let mut encoder = Encoder {
            final_recipe: Some(Recipe::None),
            image_metadata: Image {
                width: 512,
                height: 512,
                depth: 8,
                yuv_format: PixelFormat::Yuv420,
                icc: vec![1, 2, 3, 4],
                ..Default::default()
            },
            ..Default::default()
        };
        encoder.items.push(Item {
            id: 1,
            item_type: "grid".into(),
            category: Category::Color,
            grid: Some(Grid {
                rows: 12,
                columns: 16,
                width: 8160,
                height: 6144,
            }),
            ..Default::default()
        });
        for id in 2u16..=193 {
            encoder.items.push(Item {
                id,
                item_type: "av01".into(),
                category: Category::Color,
                codec: Some(Box::new(DummyEncoder)),
                codec_configuration: Some(
                    CodecConfiguration::Av1(Av1CodecConfiguration::default()),
                ),
                ..Default::default()
            });
        }

        let mut stream = OStream::default();
        encoder.write_iprp(&mut stream)?;

        let mut reader = IStream::create(&stream.data);
        let iprp_size = reader.read_u32()? as usize;
        assert_eq!(iprp_size, stream.data.len());
        assert_eq!(reader.read_fourcc()?, b"iprp");

        // Parse ipco and verify deduplicated property types, distinguishing payloads, and order.
        let ipco_size = reader.read_u32()? as usize;
        assert_eq!(reader.read_fourcc()?, b"ipco");
        let mut ipco_reader = reader.sub_stream(&BoxSize::FixedSize(ipco_size - 8))?;
        let mut ipco_entries = Vec::new();
        while ipco_reader.has_bytes_left()? {
            let prop_size = ipco_reader.read_u32()? as usize;
            let prop_type = ipco_reader.read_fourcc()?;
            let mut prop_reader = ipco_reader.sub_stream(&BoxSize::FixedSize(prop_size - 8))?;
            let summary = match &prop_type.0 {
                b"ispe" => {
                    assert_eq!(prop_reader.read_version_and_flags()?, (0, 0));
                    let w = prop_reader.read_u32()?;
                    let h = prop_reader.read_u32()?;
                    format!("ispe:{w}x{h}")
                }
                b"colr" => {
                    let colour_type = prop_reader.read_fourcc()?;
                    prop_reader.skip(prop_reader.bytes_left()?)?;
                    format!("colr:{colour_type}")
                }
                _ => {
                    prop_reader.skip(prop_reader.bytes_left()?)?;
                    prop_type.to_string()
                }
            };
            ipco_entries.push(summary);
        }
        assert_eq!(
            ipco_entries,
            vec![
                "ispe:8160x6144",
                "pixi",
                "colr:prof",
                "colr:nclx",
                "ispe:512x512",
                "av1C",
            ]
        );

        // Parse ipma and verify all 193 items point to the deduplicated 1-based indices.
        let ipma_size = reader.read_u32()? as usize;
        assert_eq!(reader.read_fourcc()?, b"ipma");
        let mut ipma_reader = reader.sub_stream(&BoxSize::FixedSize(ipma_size - 8))?;
        assert_eq!(ipma_reader.read_version_and_flags()?, (0, 0));
        assert_eq!(ipma_reader.read_u32()?, 193);

        for expected_id in 1u16..=193 {
            assert_eq!(ipma_reader.read_u16()?, expected_id);
            let assoc_count = ipma_reader.read_u8()? as usize;
            let mut assocs = Vec::with_capacity(assoc_count);
            for _ in 0..assoc_count {
                let byte = ipma_reader.read_u8()?;
                assocs.push((byte & 0x7f, (byte & 0x80) != 0));
            }
            if expected_id == 1 {
                assert_eq!(assocs, vec![(1, false), (2, false), (3, false), (4, false)]);
            } else {
                assert_eq!(
                    assocs,
                    vec![(5, false), (2, false), (6, true), (3, false), (4, false)]
                );
            }
        }
        assert!(!ipma_reader.has_bytes_left()?);
        assert!(!reader.has_bytes_left()?);
        Ok(())
    }

    #[test]
    fn write_iprp_deduplicates_many_distinct_properties() -> AvifResult<()> {
        let mut encoder = Encoder {
            final_recipe: Some(Recipe::None),
            image_metadata: Image {
                width: 512,
                height: 512,
                depth: 8,
                yuv_format: PixelFormat::Yuv420,
                icc: vec![0x5a; 4096],
                ..Default::default()
            },
            ..Default::default()
        };
        encoder.items.push(Item {
            id: 1,
            item_type: "grid".into(),
            category: Category::Color,
            grid: Some(Grid {
                rows: 12,
                columns: 16,
                width: 8160,
                height: 6144,
            }),
            ..Default::default()
        });
        // 192 cells cycling across 100 distinct av1C configs exercises the hash-table transition
        // past the linear-scan threshold (12) plus shared-ICC caching.
        for c in 0u16..192 {
            let k = c % 100;
            let av1c = Av1CodecConfiguration {
                seq_profile: ((k >> 5) & 7) as u8,
                seq_level_idx0: (k & 31) as u8,
                seq_tier0: ((k >> 8) & 1) as u8,
                chroma_subsampling_x: 1,
                chroma_subsampling_y: 1,
                ..Default::default()
            };
            encoder.items.push(Item {
                id: c + 2,
                item_type: "av01".into(),
                category: Category::Color,
                codec: Some(Box::new(DummyEncoder)),
                codec_configuration: Some(CodecConfiguration::Av1(av1c)),
                ..Default::default()
            });
        }

        let mut stream = OStream::default();
        encoder.write_iprp(&mut stream)?;

        let mut reader = IStream::create(&stream.data);
        let iprp_size = reader.read_u32()? as usize;
        assert_eq!(iprp_size, stream.data.len());
        assert_eq!(reader.read_fourcc()?, b"iprp");

        // ipco should contain 5 shared entries (grid ispe, pixi, colr:prof, colr:nclx, cell ispe)
        // plus 100 distinct av1C entries = 105 unique entries total.
        let ipco_size = reader.read_u32()? as usize;
        assert_eq!(reader.read_fourcc()?, b"ipco");
        let mut ipco_reader = reader.sub_stream(&BoxSize::FixedSize(ipco_size - 8))?;
        let mut ipco_count = 0usize;
        while ipco_reader.has_bytes_left()? {
            let prop_size = ipco_reader.read_u32()? as usize;
            let _prop_type = ipco_reader.read_fourcc()?;
            ipco_reader.skip(prop_size - 8)?;
            ipco_count += 1;
        }
        assert_eq!(ipco_count, 105);

        let ipma_size = reader.read_u32()? as usize;
        assert_eq!(reader.read_fourcc()?, b"ipma");
        let mut ipma_reader = reader.sub_stream(&BoxSize::FixedSize(ipma_size - 8))?;
        assert_eq!(ipma_reader.read_version_and_flags()?, (0, 0));
        assert_eq!(ipma_reader.read_u32()?, 193);

        for expected_id in 1u16..=193 {
            assert_eq!(ipma_reader.read_u16()?, expected_id);
            let assoc_count = ipma_reader.read_u8()? as usize;
            let mut assocs = Vec::with_capacity(assoc_count);
            for _ in 0..assoc_count {
                let byte = ipma_reader.read_u8()?;
                assocs.push((byte & 0x7f, (byte & 0x80) != 0));
            }
            if expected_id == 1 {
                assert_eq!(assocs, vec![(1, false), (2, false), (3, false), (4, false)]);
            } else {
                let av1c_index = (6 + ((expected_id - 2) % 100)) as u8;
                assert_eq!(
                    assocs,
                    vec![
                        (5, false),
                        (2, false),
                        (av1c_index, true),
                        (3, false),
                        (4, false),
                    ]
                );
            }
        }
        assert!(!ipma_reader.has_bytes_left()?);
        assert!(!reader.has_bytes_left()?);
        Ok(())
    }

    #[test_case(125 => Ok(()))]
    #[test_case(126 => Err(AvifError::InvalidArgument))]
    fn write_iprp_property_index_limit(grid_count: u16) -> AvifResult<()> {
        let mut encoder = Encoder {
            final_recipe: Some(Recipe::None),
            image_metadata: Image {
                width: 64,
                height: 64,
                depth: 8,
                yuv_format: PixelFormat::Yuv420,
                ..Default::default()
            },
            ..Default::default()
        };
        // Each grid item emits a unique ispe (width = id), plus shared pixi and nclx properties,
        // yielding `grid_count + 2` unique ipco entries (127 max for 7-bit ipma; 128 rejected).
        for id in 1u16..=grid_count {
            encoder.items.push(Item {
                id,
                item_type: "grid".into(),
                category: Category::Color,
                grid: Some(Grid {
                    rows: 1,
                    columns: 1,
                    width: id as u32,
                    height: 64,
                }),
                ..Default::default()
            });
        }
        let mut stream = OStream::default();
        encoder.write_iprp(&mut stream)
    }

    #[test]
    fn write_moov_timestamps_convert_epoch_once() -> AvifResult<()> {
        const EPOCH_OFFSET: u64 = 2_082_844_800;
        let read_mvhd_times = |creation: Option<u64>, modification: Option<u64>| {
            let mut encoder = Encoder {
                duration_in_timescales: vec![1, 1],
                ..Default::default()
            };
            let mut stream = OStream::default();
            encoder.write_moov(&mut stream, creation, modification)?;
            // moov header (8) + mvhd full-box header (12).
            let c = u64::from_be_bytes(stream.data[20..28].try_into().unwrap());
            let m = u64::from_be_bytes(stream.data[28..36].try_into().unwrap());
            Ok::<_, AvifError>((c, m))
        };

        assert_eq!(
            read_mvhd_times(Some(100), Some(200))?,
            (100 + EPOCH_OFFSET, 200 + EPOCH_OFFSET)
        );

        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + EPOCH_OFFSET;
        let (c, m) = read_mvhd_times(None, None)?;
        let (c_only, m_default) = read_mvhd_times(Some(100), None)?;
        let after = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + EPOCH_OFFSET;
        assert_eq!(c, m);
        assert!(
            (before..=after).contains(&c),
            "c={c} not in {before}..={after}"
        );
        assert_eq!(c_only, 100 + EPOCH_OFFSET);
        assert!(
            (before..=after).contains(&m_default),
            "m_default={m_default} not in {before}..={after}"
        );

        assert!(read_mvhd_times(Some(u64::MAX), Some(0)).is_err());
        assert!(read_mvhd_times(Some(0), Some(u64::MAX)).is_err());
        Ok(())
    }
}
