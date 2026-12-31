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

use crate::decoder::*;
use crate::internal_utils::stream::*;
use crate::internal_utils::*;
use crate::parser::mp4box::*;
use crate::utils::clap::*;
use crate::utils::pixels::ChannelIdc;
use crate::*;

use std::collections::BTreeMap;
use std::num::NonZero;
use std::sync::Arc;

#[derive(Debug, Default)]
pub struct Item {
    pub id: u32,
    pub item_type: FourCC,
    pub size: usize,
    pub width: u32,
    pub height: u32,
    pub content_type: String,
    pub properties: Vec<ItemProperty>,
    pub extents: Vec<Extent>,
    pub thumbnail_for_id: Vec<u32>,
    // ISO/IEC 14496-12 section 8.11.12.1 represents the items linked to as an array of
    // to_item_IDs, so one item can be the auxiliary of several items.
    pub aux_for_id: Vec<u32>,
    pub desc_for_id: Vec<u32>,
    // Several items can be premultiplied by this one, see aux_for_id.
    pub prem_by_id: Vec<u32>,
    pub has_unsupported_essential_property: bool,
    pub progressive: bool,
    pub idat: Option<Arc<Vec<u8>>>,
    // Item ids of source items of a derived image item, in the same order as
    // they appear in the `dimg` box. E.g. item ids for the cells of a grid
    // item, or for the layers of an overlay item.
    pub source_item_ids: Vec<u32>,
    pub data_buffer: Option<Vec<u8>>,
    pub is_made_up: bool, // Placeholder grid alpha item if true.
}

impl Item {
    pub(crate) fn has_native_alpha(&self) -> bool {
        self.pixi().is_some_and(|pixi| {
            pixi.planes
                .iter()
                .any(|plane| plane.channel_idc == Some(ChannelIdc::Alpha))
        })
    }

    pub(crate) fn validate_size_hint(&self, io: &GenericIO) -> AvifResult<()> {
        let size_hint = io.size_hint();
        if size_hint == 0 {
            return Ok(());
        }
        if u64_from_usize(self.size)? > size_hint {
            return AvifError::truncated_data();
        }
        for extent in &self.extents {
            if extent.offset > size_hint {
                return AvifError::bmff_parse_failed("extent offset exceeded size_hint");
            }
            if u64_from_usize(extent.size)? > size_hint - extent.offset {
                return AvifError::truncated_data();
            }
        }
        Ok(())
    }

    pub(crate) fn stream<'a>(&'a mut self, io: &'a mut GenericIO) -> AvifResult<IStream<'a>> {
        if let Some(idat) = self.idat.as_ref() {
            if idat.is_empty() {
                return AvifError::no_content();
            }
            match self.extents.as_slice() {
                [] => return AvifError::unknown_error("no extent"),
                [extent] => {
                    let offset = usize_from_u64(extent.offset)?;
                    let range = offset..checked_add!(offset, self.size)?;
                    return Ok(IStream::create(
                        idat.get(range).ok_or(AvifError::NoContent)?,
                    ));
                }
                _ => {
                    return AvifError::unknown_error("idat with multiple extents is not supported");
                }
            }
        }

        let io_data = match self.extents.as_slice() {
            [] => return AvifError::unknown_error("no extent"),
            [extent] => {
                self.validate_size_hint(io)?;
                io.read_exact(extent.offset, self.size)?
            }
            _ => {
                if self.data_buffer.is_none() {
                    self.validate_size_hint(io)?;
                    // Decoder::prepare_sample() will merge the extents the same way but only for
                    // image items. It may be necessary here for Exif/XMP metadata for example.
                    let mut data_buffer = Vec::new();
                    assert_eq!(self.size, self.extents.iter().map(|e| e.size).sum());
                    for extent in &self.extents {
                        let bytes = io.read_exact(extent.offset, extent.size)?;
                        if data_buffer.len().checked_add(bytes.len()) == Some(self.size) {
                            data_buffer.try_reserve_vec_exact(bytes.len())?;
                        }
                        data_buffer.try_extend_from_slice(bytes)?;
                    }
                    self.data_buffer = Some(data_buffer);
                }
                self.data_buffer.as_deref().unwrap_or_default()
            }
        };
        Ok(IStream::create(io_data))
    }

    fn validate_derived_image_dimensions(
        width: u32,
        height: u32,
        size_limit: Option<NonZero<u32>>,
        dimension_limit: Option<NonZero<u32>>,
    ) -> AvifResult<()> {
        if width == 0 || height == 0 || !check_limits(width, height, size_limit, dimension_limit) {
            return AvifError::invalid_image_grid("invalid derived image dimensions");
        }
        Ok(())
    }

    pub(crate) fn read_and_parse(
        &mut self,
        io: &mut GenericIO,
        tile_info: &mut TileInfo,
        size_limit: Option<NonZero<u32>>,
        dimension_limit: Option<NonZero<u32>>,
    ) -> AvifResult<()> {
        if self.is_grid_item() {
            let grid = &mut tile_info.grid;
            let mut stream = self.stream(io)?;
            // unsigned int(8) version = 0;
            let version = stream.read_u8()?;
            if version != 0 {
                return AvifError::not_implemented();
            }
            // unsigned int(8) flags;
            let flags = stream.read_u8()?;
            // unsigned int(8) rows_minus_one;
            grid.rows = stream.read_u8()? as u32 + 1;
            // unsigned int(8) columns_minus_one;
            grid.columns = stream.read_u8()? as u32 + 1;
            if (flags & 1) == 1 {
                // unsigned int(32) output_width;
                grid.width = stream.read_u32()?;
                // unsigned int(32) output_height;
                grid.height = stream.read_u32()?;
            } else {
                // unsigned int(16) output_width;
                grid.width = stream.read_u16()? as u32;
                // unsigned int(16) output_height;
                grid.height = stream.read_u16()? as u32;
            }
            Self::validate_derived_image_dimensions(
                grid.width,
                grid.height,
                size_limit,
                dimension_limit,
            )?;
            if stream.has_bytes_left()? {
                return AvifError::invalid_image_grid("found unknown extra bytes in the grid box");
            }
        } else if self.is_overlay_item() {
            let (ispe_width, ispe_height) = (self.width, self.height);
            let overlay = &mut tile_info.overlay;
            let reference_count = self.source_item_ids.len();
            let mut stream = self.stream(io)?;
            // unsigned int(8) version = 0;
            let version = stream.read_u8()?;
            if version != 0 {
                return AvifError::not_implemented();
            }
            // unsigned int(8) flags;
            let flags = stream.read_u8()?;
            for value in &mut overlay.canvas_fill_value {
                // unsigned int(16) canvas_fill_value;
                *value = stream.read_u16()?;
            }
            if (flags & 1) == 1 {
                // unsigned int(32) output_width;
                overlay.width = stream.read_u32()?;
                // unsigned int(32) output_height;
                overlay.height = stream.read_u32()?;
            } else {
                // unsigned int(16) output_width;
                overlay.width = stream.read_u16()? as u32;
                // unsigned int(16) output_height;
                overlay.height = stream.read_u16()? as u32;
            }
            Self::validate_derived_image_dimensions(
                overlay.width,
                overlay.height,
                size_limit,
                dimension_limit,
            )?;
            if (ispe_width != 0 || ispe_height != 0)
                && (ispe_width != overlay.width || ispe_height != overlay.height)
            {
                return AvifError::bmff_parse_failed(
                    "derived image dimensions do not match ispe property",
                );
            }
            for _ in 0..reference_count {
                if (flags & 1) == 1 {
                    // unsigned int(32) horizontal_offset;
                    overlay.horizontal_offsets.try_push(stream.read_i32()?)?;
                    // unsigned int(32) vertical_offset;
                    overlay.vertical_offsets.try_push(stream.read_i32()?)?;
                } else {
                    // unsigned int(16) horizontal_offset;
                    overlay
                        .horizontal_offsets
                        .try_push(stream.read_i16()? as i32)?;
                    // unsigned int(16) vertical_offset;
                    overlay
                        .vertical_offsets
                        .try_push(stream.read_i16()? as i32)?;
                }
            }
            if stream.has_bytes_left()? {
                return AvifError::invalid_image_grid("found unknown extra bytes in the iovl box");
            }
        } else if self.is_tone_mapped_item() {
            let mut stream = self.stream(io)?;
            tile_info.gainmap_metadata = mp4box::parse_tmap(&mut stream)?;
        } else if self.is_sample_transform_item() {
            let num_inputs = self.source_item_ids.len();
            tile_info.sample_transform = mp4box::parse_sato(&mut self.stream(io)?, num_inputs)?;
        }
        Ok(())
    }

    pub(crate) fn operating_point(&self) -> u8 {
        match find_property!(self.properties, OperatingPointSelector) {
            Some(operating_point_selector) => *operating_point_selector,
            _ => 0, // default operating point.
        }
    }

    pub(crate) fn harvest_ispe(
        &mut self,
        alpha_ispe_required: bool,
        size_limit: Option<NonZero<u32>>,
        dimension_limit: Option<NonZero<u32>>,
    ) -> AvifResult<()> {
        if self.should_skip() {
            return Ok(());
        }

        match find_property!(self.properties, ImageSpatialExtents) {
            Some(image_spatial_extents) => {
                self.width = image_spatial_extents.width;
                self.height = image_spatial_extents.height;
                if self.width == 0 || self.height == 0 {
                    return AvifError::bmff_parse_failed("item id has invalid size.");
                }
                if !check_limits(
                    image_spatial_extents.width,
                    image_spatial_extents.height,
                    size_limit,
                    dimension_limit,
                ) {
                    return AvifError::bmff_parse_failed("item dimensions too large");
                }
            }
            None => {
                // No ispe was found.
                if self.is_auxiliary_alpha() {
                    if alpha_ispe_required {
                        return AvifError::bmff_parse_failed(
                            "alpha auxiliary image item is missing mandatory ispe",
                        );
                    }
                } else {
                    return AvifError::bmff_parse_failed("item is missing mandatory ispe property");
                }
            }
        }
        Ok(())
    }

    pub(crate) fn validate_properties(&self, items: &Items, pixi_required: bool) -> AvifResult<()> {
        let codec_config = self.codec_config().ok_or(AvifError::BmffParseFailed(
            "missing codec config property".into(),
        ))?;
        if self.is_derived_image_item() {
            for derived_item_id in &self.source_item_ids {
                let source_item = items
                    .get(derived_item_id)
                    .ok_or(AvifError::BmffParseFailed(
                        "missing derived source item".into(),
                    ))?;
                let source_codec_config =
                    source_item
                        .codec_config()
                        .ok_or(AvifError::BmffParseFailed(
                            "missing codec config property".into(),
                        ))?;
                // ISO/IEC 23000-22:2019 (MIAF), Section 7.3.11.4.1:
                // All input image of a grid image item shall use the same coding format, chroma
                // sampling format, and the same decoder configuration (see 7.3.6.2).
                // TODO: this is only a requirement for grids, the check for overlays is kept
                // for now to avoid behavior changes but it should be possible to remove it.
                if (self.is_grid_item() || self.is_overlay_item())
                    && codec_config != source_codec_config
                {
                    return AvifError::bmff_parse_failed(
                        "codec config of derived items do not match",
                    );
                }
                if self.is_sample_transform_item()
                    && (codec_config.pixel_format() != source_codec_config.pixel_format()
                        || source_item.width != self.width
                        || source_item.height != self.height)
                {
                    return AvifError::bmff_parse_failed(
                            "pixel format or dimensions of input images for sato derived item do not match"
                        );
                }
            }
        }
        match self.pixi() {
            Some(pixi) => {
                for plane in pixi.planes.iter() {
                    if let Some(codec_config_depth) = codec_config.depth() {
                        // Check that the depth in pixi matches the codec config.
                        // For derived image items, the codec config comes from the first source
                        // item. Sample transform items can have a depth
                        // different from their source items.
                        if plane.depth != codec_config_depth && !self.is_sample_transform_item() {
                            return AvifError::bmff_parse_failed(
                                "pixi depth does not match codec config depth",
                            );
                        }
                    }
                    if let Some(codec_config_pixel_format) = codec_config.pixel_format() {
                        // Extended pixi. Check that the subsampling of the chroma planes matches
                        // the codec config.
                        if matches!(
                            plane.channel_idc,
                            Some(ChannelIdc::SecondColorChannel | ChannelIdc::ThirdColorChannel)
                        ) {
                            if let Some(subsampling_type) = plane.subsampling_type {
                                if subsampling_type != codec_config_pixel_format {
                                    return AvifError::bmff_parse_failed(format!(
                                        "pixi {:?} does not match codec config {:?}",
                                        subsampling_type, codec_config_pixel_format
                                    ));
                                }
                            }
                            // Do not check subsampling_location.
                            // It does not matter enough to fail the decoding just because of that.
                        }
                    }
                }
            }
            None => {
                if pixi_required {
                    return AvifError::bmff_parse_failed("missing pixi property");
                }
            }
        }
        Ok(())
    }

    pub(crate) fn codec_config(&self) -> Option<&CodecConfiguration> {
        find_property!(self.properties, CodecConfiguration)
    }

    pub(crate) fn pixi(&self) -> Option<&PixelInformation> {
        find_property!(self.properties, PixelInformation)
    }

    #[cfg(feature = "jpegxl")]
    pub(crate) fn alpx(&self) -> Option<&AlphaInformation> {
        find_property!(self.properties, AlphaInformation)
    }

    #[cfg(feature = "jpegxl")]
    pub(crate) fn colr_nclx(&self) -> Option<&Nclx> {
        for property in &self.properties {
            if let ItemProperty::ColorInformation(ColorInformation::Nclx(nclx)) = property {
                return Some(nclx);
            }
        }
        None
    }

    pub(crate) fn a1lx(&self) -> Option<&[usize; 3]> {
        find_property!(self.properties, AV1LayeredImageIndexing)
    }

    pub(crate) fn lsel(&self) -> Option<&u16> {
        find_property!(self.properties, LayerSelector)
    }

    pub(crate) fn clli(&self) -> Option<&ContentLightLevelInformation> {
        find_property!(self.properties, ContentLightLevelInformation)
    }

    pub(crate) fn is_auxiliary_alpha(&self) -> bool {
        matches!(find_property!(&self.properties, AuxiliaryType),
                 Some(aux_type) if is_auxiliary_type_alpha(aux_type))
            && !self.is_sample_transform_item()
            && self.thumbnail_for_id.is_empty()
    }

    pub(crate) fn is_image_codec_item(&self) -> bool {
        match &self.item_type.0 {
            b"av01" => true,
            #[cfg(feature = "avm")]
            b"av02" => true,
            #[cfg(feature = "heic")]
            b"hvc1" => true,
            #[cfg(feature = "jpegxl")]
            b"hxlI" => true,
            _ => false,
        }
    }

    pub(crate) fn is_grid_item(&self) -> bool {
        self.item_type == b"grid"
    }

    pub(crate) fn is_overlay_item(&self) -> bool {
        self.item_type == b"iovl"
    }

    pub(crate) fn is_tone_mapped_item(&self) -> bool {
        self.item_type == b"tmap"
    }

    pub(crate) fn is_sample_transform_item(&self) -> bool {
        self.item_type == b"sato"
    }

    pub(crate) fn is_identity_item(&self) -> bool {
        self.item_type == b"iden"
    }

    pub(crate) fn is_derived_image_item(&self) -> bool {
        self.is_grid_item()
            || self.is_overlay_item()
            || self.is_identity_item()
            || self.is_tone_mapped_item()
            || self.is_sample_transform_item()
    }

    pub(crate) fn is_image_item(&self) -> bool {
        self.is_image_codec_item() || self.is_derived_image_item()
    }

    pub(crate) fn should_skip(&self) -> bool {
        // The item has no payload in idat or mdat. It cannot be a coded image item, a
        // non-identity derived image item, or Exif/XMP metadata.
        (!self.is_identity_item() && self.size == 0)
            // An essential property isn't supported by libavif. Ignore the whole item.
            || self.has_unsupported_essential_property
            // Probably Exif/XMP or some other data.
            || !self.is_image_item()
    }

    fn is_metadata(&self, item_type: &[u8; 4], color_id: Option<u32>) -> bool {
        self.size != 0
            && !self.has_unsupported_essential_property
            && (color_id.is_none() || self.desc_for_id.contains(&color_id.unwrap()))
            && self.item_type == item_type
    }

    pub(crate) fn is_exif(&self, color_id: Option<u32>) -> bool {
        self.is_metadata(b"Exif", color_id)
    }

    pub(crate) fn is_xmp(&self, color_id: Option<u32>) -> bool {
        self.is_metadata(b"mime", color_id) && self.content_type == "application/rdf+xml"
    }

    pub(crate) fn max_extent(&self, sample: &DecodeSample) -> AvifResult<Extent> {
        if let Some(idat) = self.idat.as_ref() {
            if idat.is_empty() {
                return AvifError::no_content();
            }
            return Ok(Extent::default());
        }
        if sample.size == 0 {
            return AvifError::truncated_data();
        }
        let mut remaining_offset = sample.offset;
        let mut min_offset = u64::MAX;
        let mut max_offset = 0;
        if self.extents.is_empty() {
            return AvifError::truncated_data();
        } else if self.extents.len() == 1 {
            min_offset = sample.offset;
            max_offset = checked_add!(sample.offset, u64_from_usize(sample.size)?)?;
        } else {
            let mut remaining_size = sample.size;
            for extent in &self.extents {
                let mut start_offset = extent.offset;
                let mut size = extent.size;
                let sizeu64 = u64_from_usize(size)?;
                if remaining_offset != 0 {
                    if remaining_offset >= sizeu64 {
                        remaining_offset -= sizeu64;
                        continue;
                    } else {
                        checked_incr!(start_offset, remaining_offset);
                        checked_decr!(size, usize_from_u64(remaining_offset)?);
                        remaining_offset = 0;
                    }
                }
                // TODO(yguyon): Add comment to explain why it is fine to clip the extent size.
                let used_extent_size = std::cmp::min(size, remaining_size);
                let end_offset = checked_add!(start_offset, u64_from_usize(used_extent_size)?)?;
                min_offset = std::cmp::min(min_offset, start_offset);
                max_offset = std::cmp::max(max_offset, end_offset);
                remaining_size -= used_extent_size;
                if remaining_size == 0 {
                    break;
                }
            }
            if remaining_size != 0 {
                return AvifError::truncated_data();
            }
        }
        Ok(Extent {
            offset: min_offset,
            size: usize_from_u64(checked_sub!(max_offset, min_offset)?)?,
        })
    }
}

pub(crate) fn replace_transformative_properties(
    src_properties: &[ItemProperty],
    dst_properties: &mut Vec<ItemProperty>,
) -> AvifResult<()> {
    // Clear existing transformative properties (if any).
    dst_properties.retain(|p| {
        !matches!(
            p,
            ItemProperty::ImageRotation(_)
                | ItemProperty::ImageMirror(_)
                | ItemProperty::CleanAperture(_)
        )
    });
    // Copy new ones (if any).
    if let Some(irot) = find_property!(src_properties, ImageRotation) {
        dst_properties.try_push(ItemProperty::ImageRotation(*irot))?;
    }
    if let Some(imir) = find_property!(src_properties, ImageMirror) {
        dst_properties.try_push(ItemProperty::ImageMirror(*imir))?;
    }
    if let Some(clap) = find_property!(src_properties, CleanAperture) {
        dst_properties.try_push(ItemProperty::CleanAperture(*clap))?;
    }
    Ok(())
}

pub(crate) fn has_transformative_properties(properties: &[ItemProperty]) -> bool {
    properties.iter().any(|p| {
        matches!(
            p,
            ItemProperty::ImageRotation(_)
                | ItemProperty::ImageMirror(_)
                | ItemProperty::CleanAperture(_)
        )
    })
}

// Accumulation of several sets of transformative properties applied one after the other to an
// image (for example along a chain of 'iden' derived image items). It is represented as a crop
// of the original image, followed by a counter-clockwise rotation of 90 * rotation degrees,
// followed by a mirroring about a horizontal axis (imir axis 0) if mirror is true.
pub(crate) struct Transformation {
    width: u32,
    height: u32,
    crop: CropRect,
    rotation: u8,
    mirror: bool,
}

impl Transformation {
    pub(crate) fn create(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            crop: CropRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            rotation: 0,
            mirror: false,
        }
    }

    fn displayed_size(&self) -> (u32, u32) {
        if self.rotation % 2 == 1 {
            (self.crop.height, self.crop.width)
        } else {
            (self.crop.width, self.crop.height)
        }
    }

    // Applies the given transformative properties on top of the current transformation, in the
    // order mandated by ISO/IEC 23008-12 Section 6.5.1: clap, then irot, then imir.
    pub(crate) fn apply(&mut self, properties: &[ItemProperty]) -> AvifResult<()> {
        if let Some(clap) = find_property!(properties, CleanAperture) {
            let (mut w, mut h) = self.displayed_size();
            // The chroma subsampling constraints do not apply to intermediate crops, so use
            // Yuv444. Fractional crop rectangles cannot be composed.
            let rect = CropRect::create_from(clap, w, h, PixelFormat::Yuv444)
                .or(AvifError::not_implemented())?;
            // Map the crop rectangle from the displayed image back to self.crop, by undoing the
            // mirroring and then the rotation. CropRect::create_from() guarantees that the
            // rectangle lies within the w x h image, so none of these operations overflow.
            let (mut x0, mut y0, mut x1, mut y1) =
                (rect.x, rect.y, rect.x + rect.width, rect.y + rect.height);
            if self.mirror {
                (y0, y1) = (h - y1, h - y0);
            }
            for _ in 0..self.rotation {
                // A counter-clockwise rotation maps (x, y) in a h x w image to (y, h - x) in a
                // w x h image. Undo it.
                (x0, y0, x1, y1) = (h - y1, x0, h - y0, x1);
                (w, h) = (h, w);
            }
            self.crop = CropRect {
                x: self.crop.x + x0,
                y: self.crop.y + y0,
                width: x1 - x0,
                height: y1 - y0,
            };
        }
        if let Some(angle) = find_property!(properties, ImageRotation) {
            let angle = *angle % 4;
            // Mirroring then rotating counter-clockwise is the same as rotating clockwise then
            // mirroring.
            self.rotation = if self.mirror {
                (self.rotation + 4 - angle) % 4
            } else {
                (self.rotation + angle) % 4
            };
        }
        if let Some(axis) = find_property!(properties, ImageMirror) {
            // Mirroring about a vertical axis (axis 1) is the same as rotating by 180 degrees then
            // mirroring about a horizontal axis (axis 0).
            if *axis == 1 {
                self.rotation = (self.rotation + 2) % 4;
            }
            self.mirror = !self.mirror;
        }
        Ok(())
    }

    // Returns the transformative properties equivalent to this transformation.
    pub(crate) fn properties(&self) -> AvifResult<Vec<ItemProperty>> {
        let mut properties = Vec::new();
        if self.crop.x != 0
            || self.crop.y != 0
            || self.crop.width != self.width
            || self.crop.height != self.height
        {
            let clap = CleanAperture::create_from(
                &self.crop,
                self.width,
                self.height,
                PixelFormat::Yuv444,
            )?;
            properties.try_push(ItemProperty::CleanAperture(clap))?;
        }
        if self.rotation != 0 {
            properties.try_push(ItemProperty::ImageRotation(self.rotation))?;
        }
        if self.mirror {
            properties.try_push(ItemProperty::ImageMirror(0))?;
        }
        Ok(properties)
    }
}

// Returns the depth information from either the codec configuration property or
// the PixelInformationProperty, or an error if the information cannot be found.
// Item::validate_properties() checks for cross-property consistency.
pub(crate) fn depth_from_properties(
    properties: &[ItemProperty],
    item_name: &str,
) -> AvifResult<u8> {
    if let Some(codec_config) = find_property!(properties, CodecConfiguration) {
        if let Some(depth) = codec_config.depth() {
            return Ok(depth);
        }
    }
    if let Some(pixi) = find_property!(properties, PixelInformation) {
        if let Some(plane) = pixi.planes.first() {
            // Item::validate_properties() makes sure all planes have the same depth.
            return Ok(plane.depth);
        }
    }
    AvifError::bmff_parse_failed(format!("{item_name} item must have a specified depth"))
}

// Returns the subsampling information from either the codec configuration property or the extended
// PixelInformationProperty (px_flags&1==1), or an error if the information cannot be found.
// Item::validate_properties() checks for cross-property consistency.
pub(crate) fn pixel_format_from_properties(
    properties: &[ItemProperty],
    item_name: &str,
) -> AvifResult<PixelFormat> {
    if let Some(codec_config) = find_property!(properties, CodecConfiguration) {
        if let Some(pixel_format) = codec_config.pixel_format() {
            return Ok(pixel_format);
        }
    }
    if let Some(pixi) = find_property!(properties, PixelInformation) {
        // Returns the channel information if there is only one channel of that type
        // in the extended PixelInformationProperty (px_flags&1==1).
        fn get_unique_plane(
            pixi: &PixelInformation,
            channel: ChannelIdc,
        ) -> Option<&PlanePixelInformation> {
            if pixi
                .planes
                .iter()
                .filter(|plane| plane.channel_idc == Some(channel))
                .count()
                == 1
            {
                pixi.planes
                    .iter()
                    .find(|plane| plane.channel_idc == Some(channel))
            } else {
                None
            }
        }
        return match (
            get_unique_plane(pixi, ChannelIdc::FirstColorChannel),
            get_unique_plane(pixi, ChannelIdc::SecondColorChannel),
            get_unique_plane(pixi, ChannelIdc::ThirdColorChannel),
            get_unique_plane(pixi, ChannelIdc::FourthColorChannel),
        ) {
            (Some(_y), None, None, None) => Ok(PixelFormat::Yuv400),
            (Some(_y), Some(u), Some(v), None) => {
                if u.subsampling_type == v.subsampling_type {
                    if let Some(subsampling_type) = u.subsampling_type {
                        Ok(subsampling_type)
                    } else {
                        AvifError::bmff_parse_failed(format!(
                            "{item_name} item must have subsampling defined"
                        ))
                    }
                } else {
                    AvifError::bmff_parse_failed(format!(
                        "{item_name} item must have the same subsampling for both chroma channels"
                    ))
                }
            }
            _ => AvifError::bmff_parse_failed(format!(
                "{item_name} item must have exactly one or exactly three unique color channels"
            )),
        };
    }
    AvifError::bmff_parse_failed(format!("{item_name} item must have a specified format"))
}

pub type Items = BTreeMap<u32, Item>;

fn get_or_insert_item(id: u32, items: &mut Items) -> &mut Item {
    items.entry(id).or_insert_with(|| Item {
        id,
        ..Item::default()
    })
}

pub(crate) fn construct_items(
    meta: &MetaBox,
    multiple_iloc_entries_for_same_item_disallowed: bool,
    essential_transformative_properties: bool,
) -> AvifResult<Items> {
    let mut items: Items = BTreeMap::new();
    for iinf in &meta.iinf {
        items.insert(
            iinf.item_id,
            Item {
                id: iinf.item_id,
                item_type: iinf.item_type,
                content_type: iinf.content_type.try_clone()?,
                ..Item::default()
            },
        );
    }
    let mut shared_idat: Option<Arc<Vec<u8>>> = None;
    for iloc in &meta.iloc.items {
        let item = get_or_insert_item(iloc.item_id, &mut items);

        if !item.extents.is_empty() && multiple_iloc_entries_for_same_item_disallowed {
            return AvifError::bmff_parse_failed("item already has extents");
        }

        if iloc.construction_method == 1 {
            if item.extents.is_empty() {
                if shared_idat.is_none() {
                    shared_idat = Some(Arc::new(meta.idat.try_clone()?));
                }
                // Cloning Arc only increments an atomic refcount across idat items.
                // Keep Some(empty) when meta.idat is absent so reads return NoContent instead of
                // falling back to file offsets.
                #[allow(clippy::disallowed_methods)]
                let idat_ref = shared_idat.as_ref().map(Arc::clone);
                item.idat = idat_ref;
            } else if item.idat.is_none() {
                // This is not the first iloc entry for this item. Make sure that the earlier
                // entry's extent is also from idat.
                return AvifError::bmff_parse_failed(
                    "multiple iloc entries with different construction_method is not supported",
                );
            }
        } else if !item.extents.is_empty() && item.idat.is_some() {
            // This is not the first iloc entry for this item. Make sure that the earlier entry's
            // extent is also not from idat.
            return AvifError::bmff_parse_failed(
                "multiple iloc entries with different construction_method is not supported",
            );
        }

        if item.extents.is_empty() {
            item.extents.try_reserve_vec_exact(iloc.extents.len())?;
        } else {
            item.extents.try_reserve_vec(iloc.extents.len())?;
        }
        for extent in &iloc.extents {
            item.extents.try_push(Extent {
                offset: checked_add!(iloc.base_offset, extent.offset)?,
                size: extent.size,
            })?;
            checked_incr!(item.size, extent.size);
        }
    }
    let mut ipma_seen: HashSet<u32> = HashSet::with_hasher(NonRandomHasherState);
    for association in &meta.iprp.associations {
        if !ipma_seen.insert(association.item_id) {
            return AvifError::bmff_parse_failed("item has duplicate ipma entry");
        }
        if association.associations.is_empty() {
            continue;
        }

        let item = get_or_insert_item(association.item_id, &mut items);
        item.properties
            .try_reserve_vec_exact(association.associations.len())?;
        for (property_index_ref, essential_ref) in &association.associations {
            let property_index: usize = *property_index_ref as usize;
            let essential = *essential_ref;
            if property_index == 0 {
                if essential {
                    return AvifError::bmff_parse_failed(format!(
                        "item id {} contains an illegal essential property index 0",
                        { item.id }
                    ));
                }
                continue;
            }
            // property_index is 1-based.
            let Some(property) = meta.iprp.properties.get(property_index - 1) else {
                return AvifError::bmff_parse_failed("invalid property_index in ipma");
            };

            match (property, essential) {
                (ItemProperty::Unknown(_), true) => item.has_unsupported_essential_property = true,
                (ItemProperty::AV1LayeredImageIndexing(_), true) => {
                    return AvifError::bmff_parse_failed("invalid essential property");
                }
                (
                    ItemProperty::OperatingPointSelector(_) | ItemProperty::LayerSelector(_),
                    false,
                ) => {
                    return AvifError::bmff_parse_failed(
                        "required essential property not marked as essential",
                    );
                }
                // MIAF 2019/Amd. 2:2021: Section 7.3.9:
                //   All transformative properties associated with coded and derived images
                //   shall be marked as essential.
                // This is a MIAF (not HEIF) requirement that some files in the wild do not
                // follow. When StrictnessFlag::EssentialTransformativeProperties is disabled, the
                // property is applied anyway.
                (
                    ItemProperty::CleanAperture(_)
                    | ItemProperty::ImageRotation(_)
                    | ItemProperty::ImageMirror(_),
                    false,
                ) if essential_transformative_properties => {
                    return AvifError::bmff_parse_failed(
                        "required essential property not marked as essential",
                    );
                }
                (property, _) => item.properties.try_push(property.try_clone()?)?,
            }
        }
    }

    for reference in &meta.iref {
        match &reference.reference_type.0 {
            b"thmb" => get_or_insert_item(reference.from_item_id, &mut items)
                .thumbnail_for_id
                .try_push(reference.to_item_id)?,
            b"auxl" => get_or_insert_item(reference.from_item_id, &mut items)
                .aux_for_id
                .try_push(reference.to_item_id)?,
            b"cdsc" => get_or_insert_item(reference.from_item_id, &mut items)
                .desc_for_id
                .try_push(reference.to_item_id)?,
            b"prem" => get_or_insert_item(reference.from_item_id, &mut items)
                .prem_by_id
                .try_push(reference.to_item_id)?,
            b"dimg" => {
                // derived images refer in the opposite direction.
                get_or_insert_item(reference.to_item_id, &mut items);
                let item = get_or_insert_item(reference.from_item_id, &mut items);
                // Section 8.11.12.1 of ISO/IEC 14496-12:
                //   The items linked to are then represented by an array of to_item_IDs;
                //   within a given array, a given value shall occur at most once.
                // Overlay items are an exception: the same input image may be placed on the
                // canvas multiple times (at different offsets), and each instance needs its own
                // dimg entry (see e.g. C021.heic in the HEIF conformance suite).
                if !item.is_overlay_item() && item.source_item_ids.contains(&reference.to_item_id) {
                    return AvifError::bmff_parse_failed(format!(
                        "multiple dimg references for item ID {}",
                        reference.from_item_id
                    ));
                }
                item.source_item_ids.try_push(reference.to_item_id)?;
            }
            _ => {
                // unknown reference type, ignore.
            }
        }
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::UFraction;

    fn clap(width: u32, height: u32, horiz_off: i32, vert_off: i32) -> ItemProperty {
        ItemProperty::CleanAperture(CleanAperture {
            width: UFraction(width, 1),
            height: UFraction(height, 1),
            horiz_off: UFraction(horiz_off as u32, 1),
            vert_off: UFraction(vert_off as u32, 1),
        })
    }

    fn crop(x: u32, y: u32, width: u32, height: u32) -> CropRect {
        CropRect {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn transformation_nested_clap_irot() {
        let mut transformation = Transformation::create(1280, 720);
        transformation
            .apply(&[clap(300, 300, 0, 0), ItemProperty::ImageRotation(1)])
            .unwrap();
        transformation
            .apply(&[clap(150, 150, 0, 0), ItemProperty::ImageRotation(1)])
            .unwrap();
        assert_eq!(transformation.crop, crop(565, 285, 150, 150));
        assert_eq!(transformation.rotation, 2);
        assert!(!transformation.mirror);
        let properties = transformation.properties().unwrap();
        assert_eq!(properties.len(), 2);
        let clap = find_property!(&properties, CleanAperture).unwrap();
        assert_eq!(clap.width, UFraction(150, 1));
        assert_eq!(clap.height, UFraction(150, 1));
        assert_eq!(find_property!(&properties, ImageRotation), Some(&2));
    }

    #[test]
    fn transformation_clap_after_irot() {
        let mut transformation = Transformation::create(100, 50);
        transformation
            .apply(&[ItemProperty::ImageRotation(1)])
            .unwrap();
        // Top-left 10x20 corner of the rotated 50x100 image, which is the top-right corner of
        // the original image.
        transformation.apply(&[clap(10, 20, -20, -40)]).unwrap();
        assert_eq!(transformation.crop, crop(80, 0, 20, 10));
        assert_eq!(transformation.rotation, 1);
    }

    #[test]
    fn transformation_clap_after_imir() {
        let mut transformation = Transformation::create(100, 50);
        transformation
            .apply(&[ItemProperty::ImageMirror(1)])
            .unwrap();
        // Top-left 10x20 corner of the horizontally mirrored (left-to-right, imir axis 1) image,
        // which is the top-right corner of the original image.
        transformation.apply(&[clap(10, 20, -45, -15)]).unwrap();
        assert_eq!(transformation.crop, crop(90, 0, 10, 20));
        assert_eq!(transformation.rotation, 2);
        assert!(transformation.mirror);
    }

    #[test]
    fn transformation_clap_after_imir_axes() {
        // ImageMirror(0) mirrors top-to-bottom (across a horizontal axis):
        // top-left 10x20 corner comes from bottom-left (0, 30, 10, 20) of the original image.
        let mut t0 = Transformation::create(100, 50);
        t0.apply(&[ItemProperty::ImageMirror(0)]).unwrap();
        t0.apply(&[clap(10, 20, -45, -15)]).unwrap();
        assert_eq!(t0.crop, crop(0, 30, 10, 20));
        assert_eq!(t0.rotation, 0);
        assert!(t0.mirror);

        // ImageMirror(1) mirrors left-to-right (across a vertical axis):
        // top-left 10x20 corner comes from top-right (90, 0, 10, 20) of the original image.
        let mut t1 = Transformation::create(100, 50);
        t1.apply(&[ItemProperty::ImageMirror(1)]).unwrap();
        t1.apply(&[clap(10, 20, -45, -15)]).unwrap();
        assert_eq!(t1.crop, crop(90, 0, 10, 20));
        assert_eq!(t1.rotation, 2);
        assert!(t1.mirror);
    }

    #[test]
    fn transformation_imir_then_irot() {
        let mut transformation = Transformation::create(100, 50);
        transformation
            .apply(&[ItemProperty::ImageMirror(0)])
            .unwrap();
        transformation
            .apply(&[ItemProperty::ImageRotation(1)])
            .unwrap();
        assert_eq!(transformation.rotation, 3);
        assert!(transformation.mirror);
        let properties = transformation.properties().unwrap();
        assert_eq!(find_property!(&properties, ImageRotation), Some(&3));
        assert_eq!(find_property!(&properties, ImageMirror), Some(&0));
        assert!(find_property!(&properties, CleanAperture).is_none());
    }

    #[test]
    fn construct_items_shares_idat_and_validates_construction_methods() -> AvifResult<()> {
        let mut meta = MetaBox {
            idat: vec![1, 2, 3, 4],
            ..Default::default()
        };
        meta.iloc.items = vec![
            ItemLocationEntry {
                item_id: 1,
                construction_method: 1,
                extents: vec![Extent { offset: 0, size: 2 }],
                ..Default::default()
            },
            ItemLocationEntry {
                item_id: 2,
                construction_method: 1,
                extents: vec![Extent { offset: 2, size: 2 }],
                ..Default::default()
            },
        ];
        let items = construct_items(&meta, true, true)?;
        let idat1 = items[&1].idat.as_ref().unwrap();
        let idat2 = items[&2].idat.as_ref().unwrap();
        assert!(Arc::ptr_eq(idat1, idat2));

        // Multiple cm=1 entries for the same item succeed when allowed.
        meta.iloc.items[1].item_id = 1;
        let items = construct_items(&meta, false, true)?;
        assert_eq!(items[&1].extents.len(), 2);
        assert!(items[&1].idat.is_some());

        // Mixed cm=1 then cm=0 and cm=0 then cm=1 both fail.
        for (first_cm, second_cm) in [(1, 0), (0, 1)] {
            meta.iloc.items[0].construction_method = first_cm;
            meta.iloc.items[1].construction_method = second_cm;
            assert!(matches!(
                construct_items(&meta, false, true),
                Err(AvifError::BmffParseFailed(_))
            ));
        }

        // Missing idat with cm=1 stays marked as idat-stored (empty) and fails reads with
        // NoContent instead of falling back to file offsets.
        meta.idat.clear();
        meta.iloc.items = vec![ItemLocationEntry {
            item_id: 1,
            construction_method: 1,
            extents: vec![Extent { offset: 0, size: 2 }],
            ..Default::default()
        }];
        let mut items = construct_items(&meta, false, true)?;
        let item = items.get_mut(&1).unwrap();
        assert!(item.idat.as_ref().is_some_and(|idat| idat.is_empty()));
        let mut io: GenericIO = Box::new(crate::internal_utils::io::DecoderMemoryIO {
            data: vec![1, 2, 3, 4],
        });
        assert!(matches!(item.stream(&mut io), Err(AvifError::NoContent)));
        let sample = DecodeSample {
            item_id: 1,
            offset: 0,
            size: 2,
            ..Default::default()
        };
        assert!(matches!(
            item.max_extent(&sample),
            Err(AvifError::NoContent)
        ));

        // A second cm=1 entry matches, while mixing cm=1 and cm=0 is rejected even without idat.
        meta.iloc.items.push(ItemLocationEntry {
            item_id: 1,
            construction_method: 1,
            extents: vec![Extent { offset: 2, size: 2 }],
            ..Default::default()
        });
        assert!(construct_items(&meta, false, true).is_ok());
        meta.iloc.items[1].construction_method = 0;
        assert!(matches!(
            construct_items(&meta, false, true),
            Err(AvifError::BmffParseFailed(_))
        ));
        Ok(())
    }

    #[test]
    fn construct_items_rejects_duplicate_ipma() {
        let mut meta = MetaBox::default();
        meta.iprp.properties = vec![ItemProperty::ImageRotation(1)];
        meta.iprp.associations = vec![
            ItemPropertyAssociation {
                item_id: 1,
                associations: vec![(1, false)],
            },
            ItemPropertyAssociation {
                item_id: 1,
                associations: vec![(1, false)],
            },
        ];
        assert!(matches!(
            construct_items(&meta, true, true),
            Err(AvifError::BmffParseFailed(_))
        ));

        // Duplicate item_IDs are also rejected when one or both association lists are empty.
        for (first, second) in [
            (vec![], vec![(1, true)]),
            (vec![(1, true)], vec![]),
            (vec![], vec![]),
        ] {
            meta.iprp.associations = vec![
                ItemPropertyAssociation {
                    item_id: 1,
                    associations: first,
                },
                ItemPropertyAssociation {
                    item_id: 1,
                    associations: second,
                },
            ];
            assert!(matches!(
                construct_items(&meta, true, true),
                Err(AvifError::BmffParseFailed(_))
            ));
        }
    }

    #[test]
    fn construct_items_skips_unknown_iref_placeholders() -> AvifResult<()> {
        let meta = MetaBox {
            iref: vec![
                ItemReference {
                    from_item_id: 10,
                    to_item_id: 1,
                    reference_type: b"unkn".into(),
                    index: 0,
                },
                ItemReference {
                    from_item_id: 2,
                    to_item_id: 1,
                    reference_type: b"thmb".into(),
                    index: 0,
                },
                ItemReference {
                    from_item_id: 3,
                    to_item_id: 4,
                    reference_type: b"dimg".into(),
                    index: 0,
                },
            ],
            ..Default::default()
        };
        let items = construct_items(&meta, true, true)?;
        assert!(!items.contains_key(&10));
        assert_eq!(items[&2].thumbnail_for_id, vec![1]);
        assert_eq!(items[&3].source_item_ids, vec![4]);
        assert!(items.contains_key(&4));
        Ok(())
    }

    #[test]
    fn validate_size_hint_checks() {
        struct HintIO(u64);
        impl IO for HintIO {
            fn read(&mut self, _offset: u64, _max_read_size: usize) -> AvifResult<&[u8]> {
                Ok(&[])
            }
            fn size_hint(&self) -> u64 {
                self.0
            }
            fn persistent(&self) -> bool {
                false
            }
        }

        let item = Item {
            id: 1,
            size: 2 * 1024 * 1024 * 1024,
            extents: vec![Extent {
                offset: 0,
                size: 2 * 1024 * 1024 * 1024,
            }],
            ..Item::default()
        };
        let zero_hint: GenericIO = Box::new(HintIO(0));
        assert_eq!(item.validate_size_hint(&zero_hint), Ok(()));

        let small_hint: GenericIO = Box::new(HintIO(334));
        assert_eq!(
            item.validate_size_hint(&small_hint),
            Err(AvifError::TruncatedData)
        );

        let bad_offset_item = Item {
            id: 2,
            size: 100,
            extents: vec![Extent {
                offset: 500,
                size: 100,
            }],
            ..Item::default()
        };
        assert!(matches!(
            bad_offset_item.validate_size_hint(&small_hint),
            Err(AvifError::BmffParseFailed(_))
        ));

        let truncated_extent_item = Item {
            id: 3,
            size: 100,
            extents: vec![Extent {
                offset: 300,
                size: 100,
            }],
            ..Item::default()
        };
        assert_eq!(
            truncated_extent_item.validate_size_hint(&small_hint),
            Err(AvifError::TruncatedData)
        );
    }
}
