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

use crate::decoder::track::*;
use crate::decoder::CompressionFormat;
use crate::decoder::Extent;
use crate::decoder::GenericIO;
use crate::decoder::Strictness;
use crate::gainmap::GainMapMetadata;
use crate::image::YuvRange;
use crate::image::MAX_PLANE_COUNT;
use crate::internal_utils::sampletransform::*;
use crate::internal_utils::stream::*;
use crate::internal_utils::*;
#[cfg(feature = "heic")]
use crate::parser::hevc;
use crate::utils::clap::CleanAperture;
use crate::utils::pixels::ChannelIdc;
use crate::*;

use std::sync::Arc;

#[derive(Debug, PartialEq)]
pub enum BoxSize {
    FixedSize(usize), // In bytes, header exclusive.
    UntilEndOfStream, // The box goes on until the end of the input stream.
}

#[derive(Debug)]
struct BoxHeader {
    size: BoxSize,
    box_type: FourCC,
}

impl BoxHeader {
    fn size(&self) -> usize {
        match self.size {
            BoxSize::FixedSize(size) => size, // not reached.
            BoxSize::UntilEndOfStream => 0,
        }
    }
}

#[derive(Debug, Default)]
pub struct FileTypeBox {
    pub major_brand: FourCC,
    pub minor_version: FourCC,
    pub compatible_brands: Vec<FourCC>,
}

impl FileTypeBox {
    fn has_brand(&self, brand: &[u8; 4]) -> bool {
        // As of 2024, section 4.3.1 of ISO/IEC 14496-12 does not explictly say that the file is
        // compliant with the specification defining the major brand, but "the major_brand should be
        // repeated in the compatible_brands". Later versions of the specification may explicitly
        // consider the major brand as one of the compatible brands, even if not repeated.
        if self.major_brand == brand {
            return true;
        }
        self.compatible_brands.iter().any(|x| x == brand)
    }

    fn has_brand_any(&self, brands: &[&[u8; 4]]) -> bool {
        brands.iter().any(|brand| self.has_brand(brand))
    }

    pub(crate) fn is_supported(&self) -> bool {
        if self.needs_mini() {
            return true;
        }

        // "avio" also exists but does not identify the file as AVIF on its own. See
        // https://aomediacodec.github.io/av1-avif/v1.1.0.html#image-and-image-collection-brand
        self.has_brand_any(&[
            b"avif",
            b"avis",
            #[cfg(feature = "avm")]
            b"av2f",
            #[cfg(feature = "avm")]
            b"av2s",
            #[cfg(feature = "heic")]
            b"heic",
            #[cfg(feature = "heic")]
            b"heix",
            #[cfg(feature = "heic")]
            b"mif1",
            #[cfg(feature = "heic")]
            b"msf1",
            #[cfg(feature = "jpegxl")]
            b"hxlI",
            #[cfg(feature = "jpegxl")]
            b"hxlS",
        ])
    }

    pub(crate) fn needs_meta(&self) -> bool {
        self.has_brand_any(&[
            b"avif",
            #[cfg(feature = "avm")]
            b"av2f",
            #[cfg(feature = "heic")]
            b"heic",
            #[cfg(feature = "heic")]
            b"heix",
            #[cfg(feature = "heic")]
            b"mif1",
            #[cfg(feature = "jpegxl")]
            b"hxlI",
        ])
    }

    pub(crate) fn needs_moov(&self) -> bool {
        self.has_brand_any(&[
            b"avis",
            #[cfg(feature = "avm")]
            b"av2s",
            #[cfg(feature = "heic")]
            b"hevc",
            #[cfg(feature = "heic")]
            b"msf1",
            #[cfg(feature = "jpegxl")]
            b"hxlS",
        ])
    }

    pub(crate) fn needs_mini(&self) -> bool {
        match (&self.major_brand.0, &self.minor_version.0) {
            (b"mif3", b"avif") => true,
            #[cfg(feature = "avm")]
            (b"mif3", b"av2f") => true,
            _ => false,
        }
    }

    pub(crate) fn has_tmap(&self) -> bool {
        self.has_brand(b"tmap")
    }
}

#[derive(Debug, Default)]
pub struct ItemLocationEntry {
    pub item_id: u32,
    pub construction_method: u8,
    pub base_offset: u64,
    pub extent_count: u16,
    pub extents: Vec<Extent>,
}

#[derive(Debug, Default)]
pub struct ItemLocationBox {
    offset_size: u8,
    length_size: u8,
    base_offset_size: u8,
    index_size: u8,
    pub items: Vec<ItemLocationEntry>,
}

#[derive(Debug)]
pub struct ImageSpatialExtents {
    pub width: u32,
    pub height: u32,
}

impl ChannelIdc {
    fn from(value: u32) -> ChannelIdc {
        match value {
            0 => ChannelIdc::Unused,
            1 => ChannelIdc::Unspecified,
            2 => ChannelIdc::FirstColorChannel,
            3 => ChannelIdc::SecondColorChannel,
            4 => ChannelIdc::ThirdColorChannel,
            5 => ChannelIdc::Alpha,
            6 => ChannelIdc::Depth,
            7 => ChannelIdc::FourthColorChannel,
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PlanePixelInformation {
    pub depth: u8,
    pub channel_idc: Option<ChannelIdc>,
    pub subsampling_type: Option<PixelFormat>,
    pub subsampling_location: Option<ChromaSamplePosition>,
}

#[derive(Debug, Default)]
pub struct PixelInformation {
    pub planes: Arc<Vec<PlanePixelInformation>>,
}

impl TryClone for PixelInformation {
    fn try_clone(&self) -> AvifResult<Self> {
        // Cloning Arc only increments an atomic refcount and avoids per-tile Vec clones.
        #[allow(clippy::disallowed_methods)]
        let planes = Arc::clone(&self.planes);
        Ok(PixelInformation { planes })
    }
}

#[derive(Debug, Default)]
pub struct AlphaInformation {
    pub is_premultiplied: bool,
    pub opaque_value: Option<u16>,
}

impl AlphaInformation {
    pub(crate) fn validate_for_depth(&self, depth: u8) -> AvifResult<()> {
        if let Some(opaque_value) = self.opaque_value {
            let expected = 1u32
                .checked_shl(u32::from(depth))
                .and_then(|v| v.checked_sub(1))
                .and_then(|v| u16::try_from(v).ok());
            if Some(opaque_value) != expected {
                return AvifError::not_implemented();
            }
        }
        Ok(())
    }
}

#[cfg(feature = "jpegxl")]
impl PixelInformation {
    pub fn num_channels_with_idc(&self, channel_idc: ChannelIdc) -> usize {
        self.planes
            .iter()
            .filter(|plane| plane.channel_idc == Some(channel_idc))
            .count()
    }
    pub fn num_color_channels(&self) -> AvifResult<u32> {
        if self.planes.iter().any(|plane| plane.channel_idc.is_some()) {
            if self.planes.iter().any(|plane| plane.channel_idc.is_none()) {
                return AvifError::not_implemented();
            }
            match (
                self.num_channels_with_idc(ChannelIdc::FirstColorChannel),
                self.num_channels_with_idc(ChannelIdc::SecondColorChannel),
                self.num_channels_with_idc(ChannelIdc::ThirdColorChannel),
                self.num_channels_with_idc(ChannelIdc::FourthColorChannel),
            ) {
                (1, 0, 0, 0) => Ok(1),
                (1, 1, 1, 0) => Ok(3),
                _ => AvifError::not_implemented(),
            }
        } else {
            u32_from_usize(self.planes.len())
        }
    }
    pub fn bit_depth(&self) -> AvifResult<u8> {
        let depth = self
            .planes
            .first()
            .ok_or_else(|| {
                AvifError::bmff_parse_failed::<(), _>("Empty pixi property").unwrap_err()
            })?
            .depth;
        if self.planes.iter().any(|plane| plane.depth != depth) {
            return AvifError::bmff_parse_failed(format!(
                "Not all pixi planes have the same depth {depth}"
            ));
        }
        Ok(depth)
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Av1CodecConfiguration {
    pub seq_profile: u8,
    pub seq_level_idx0: u8,
    pub seq_tier0: u8,
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub monochrome: bool,
    pub chroma_subsampling_x: u8,
    pub chroma_subsampling_y: u8,
    pub chroma_sample_position: ChromaSamplePosition,
    pub raw_data: Option<Arc<Vec<u8>>>,
}

#[cfg(feature = "avm")]
#[derive(Debug, Default, PartialEq)]
pub struct Av2CodecConfiguration {
    // The AV2CodecConfigurationBox only contains a configOBUs array, see
    // https://aomediacodec.github.io/av2-isobmff/pr/40/index.html#av2c
    pub config_obus_count: usize, // Number of OBUs.
    pub config_obus: Vec<u8>,     // Byte array containing the OBUs.
    // The values below were extracted from config_obus.

    // https://av2.aomedia.org/v1.0.0/index.html#table-profile-values
    pub seq_profile: u8,

    pub pixel_format: PixelFormat,
    pub depth: u8,
    pub chroma_sample_position: ChromaSamplePosition,
    // Color information from the Content Interpretation OBU (mlayer_id == 0, xlayer_id == 0).
    pub color_primaries: ColorPrimaries,
    pub transfer_characteristics: TransferCharacteristics,
    pub matrix_coefficients: MatrixCoefficients,
    pub yuv_range: YuvRange,
}

#[derive(Debug, Default, PartialEq)]
pub struct HevcCodecConfiguration {
    pub bitdepth: u8,
    pub pixel_format: PixelFormat,
    pub nal_length_size: u8,
    pub vps: Vec<u8>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
    // Color information from the VUI parameters of the SPS.
    pub color_primaries: ColorPrimaries,
    pub transfer_characteristics: TransferCharacteristics,
    pub matrix_coefficients: MatrixCoefficients,
    pub yuv_range: YuvRange,
}

#[cfg(feature = "jpegxl")]
#[derive(Debug, Default, PartialEq)]
pub struct JpegXlCodecConfiguration {
    pub have_animation: bool,
    pub modular_16bit_buffers: bool,
    pub xyb_encoded: bool,
    pub level: u8,
}

impl Av1CodecConfiguration {
    pub(crate) fn depth(&self) -> u8 {
        match self.twelve_bit {
            true => 12,
            false => match self.high_bitdepth {
                true => 10,
                false => 8,
            },
        }
    }
    pub(crate) fn pixel_format(&self) -> PixelFormat {
        if self.monochrome {
            PixelFormat::Yuv400
        } else if self.chroma_subsampling_x == 1 && self.chroma_subsampling_y == 1 {
            PixelFormat::Yuv420
        } else if self.chroma_subsampling_x == 1 {
            PixelFormat::Yuv422
        } else {
            PixelFormat::Yuv444
        }
    }
}

impl TryClone for Av1CodecConfiguration {
    fn try_clone(&self) -> AvifResult<Self> {
        // Cloning Arc only increments an atomic refcount and does not copy raw_data bytes.
        #[allow(clippy::disallowed_methods)]
        let raw_data = self.raw_data.as_ref().map(Arc::clone);
        Ok(Av1CodecConfiguration { raw_data, ..*self })
    }
}

#[cfg(feature = "avm")]
impl TryClone for Av2CodecConfiguration {
    fn try_clone(&self) -> AvifResult<Self> {
        Ok(Av2CodecConfiguration {
            config_obus: self.config_obus.try_clone()?,
            ..*self
        })
    }
}

impl TryClone for HevcCodecConfiguration {
    fn try_clone(&self) -> AvifResult<Self> {
        Ok(HevcCodecConfiguration {
            vps: self.vps.try_clone()?,
            sps: self.sps.try_clone()?,
            pps: self.pps.try_clone()?,
            ..*self
        })
    }
}

impl CodecConfiguration {
    pub(crate) fn depth(&self) -> Option<u8> {
        match self {
            Self::Av1(config) => Some(config.depth()),
            #[cfg(feature = "avm")]
            Self::Av2(config) => Some(config.depth),
            Self::Hevc(config) => Some(config.bitdepth),
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(_) => None,
        }
    }

    pub(crate) fn pixel_format(&self) -> Option<PixelFormat> {
        match self {
            Self::Av1(config) => Some(config.pixel_format()),
            #[cfg(feature = "avm")]
            Self::Av2(config) => Some(config.pixel_format),
            Self::Hevc(config) => Some(config.pixel_format),
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(_) => None,
        }
    }

    pub(crate) fn chroma_sample_position(&self) -> ChromaSamplePosition {
        match self {
            Self::Av1(config) => config.chroma_sample_position,
            #[cfg(feature = "avm")]
            Self::Av2(config) => config.chroma_sample_position,
            Self::Hevc(_) => {
                // It is okay to always return ChromaSamplePosition::default() here since that is
                // the only format that android_mediacodec returns.
                // TODO: b/370549923 - Identify the correct chroma sample position from the codec
                // configuration data.
                ChromaSamplePosition::default()
            }
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(_) => {
                // TODO: b/456440247 - Return None instead. The information should be fetched from pixi.
                ChromaSamplePosition::default()
            }
        }
    }

    #[cfg(feature = "android_mediacodec")]
    pub(crate) fn raw_data(&self) -> AvifResult<Vec<u8>> {
        match self {
            Self::Av1(config) => match &config.raw_data {
                Some(raw_data) => raw_data.as_ref().try_clone(),
                None => Ok(Vec::new()),
            },
            #[cfg(feature = "avm")]
            Self::Av2(config) => unreachable!(),
            Self::Hevc(config) => {
                // For HEVC, the codec specific data consists of the following 3 NAL units in
                // order: VPS, SPS and PPS. Each unit should be preceded by a start code of
                // "\x00\x00\x00\x01".
                // https://developer.android.com/reference/android/media/MediaCodec#CSD
                let mut data: Vec<u8> = Vec::new();
                for nal_unit in [&config.vps, &config.sps, &config.pps] {
                    // Start code.
                    data.try_extend_from_slice(&[0, 0, 0, 1])?;
                    // Data.
                    data.try_extend_from_slice(nal_unit)?;
                }
                Ok(data)
            }
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(_) => unreachable!(),
        }
    }

    pub fn profile(&self) -> u8 {
        match self {
            Self::Av1(config) => config.seq_profile,
            #[cfg(feature = "avm")]
            Self::Av2(config) => config.seq_profile,
            Self::Hevc(_) => {
                // TODO: b/370549923 - Identify the correct profile from the codec configuration
                // data.
                0
            }
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(_) => unreachable!(),
        }
    }

    #[cfg(feature = "android_mediacodec")]
    pub(crate) fn nal_length_size(&self) -> u8 {
        match self {
            Self::Hevc(config) => config.nal_length_size,
            _ => 0, // Unused. This function is only used for HEVC.
        }
    }

    pub(crate) fn compression_format(&self) -> CompressionFormat {
        match self {
            Self::Av1(_) => CompressionFormat::Avif,
            #[cfg(feature = "avm")]
            Self::Av2(_) => CompressionFormat::Avif2,
            Self::Hevc(_) => CompressionFormat::Heic,
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(_) => CompressionFormat::JpegXl,
        }
    }
}

#[derive(Debug)]
pub enum ColorInformation {
    Icc(Arc<Vec<u8>>),
    Nclx(Nclx),
    Unknown,
}

impl TryClone for ColorInformation {
    fn try_clone(&self) -> AvifResult<Self> {
        Ok(match self {
            Self::Icc(value) => {
                // Cloning Arc only increments an atomic refcount and shares the ICC profile bytes.
                #[allow(clippy::disallowed_methods)]
                let icc = Arc::clone(value);
                Self::Icc(icc)
            }
            Self::Nclx(value) => Self::Nclx(*value),
            Self::Unknown => Self::Unknown,
        })
    }
}

#[derive(Debug, PartialEq)]
pub enum CodecConfiguration {
    Av1(Av1CodecConfiguration),
    #[cfg(feature = "avm")]
    Av2(Av2CodecConfiguration),
    Hevc(HevcCodecConfiguration),
    #[cfg(feature = "jpegxl")]
    JpegXl(JpegXlCodecConfiguration),
}

impl TryClone for CodecConfiguration {
    fn try_clone(&self) -> AvifResult<Self> {
        Ok(match self {
            Self::Av1(value) => Self::Av1(value.try_clone()?),
            #[cfg(feature = "avm")]
            Self::Av2(value) => Self::Av2(value.try_clone()?),
            Self::Hevc(value) => Self::Hevc(value.try_clone()?),
            #[cfg(feature = "jpegxl")]
            Self::JpegXl(value) => Self::JpegXl(JpegXlCodecConfiguration { ..*value }),
        })
    }
}

#[derive(Debug)]
pub enum ItemProperty {
    ImageSpatialExtents(ImageSpatialExtents),
    PixelInformation(PixelInformation),
    AlphaInformation(AlphaInformation),
    CodecConfiguration(CodecConfiguration),
    ColorInformation(ColorInformation),
    PixelAspectRatio(PixelAspectRatio),
    AuxiliaryType(Arc<String>),
    CleanAperture(CleanAperture),
    ImageRotation(u8),
    ImageMirror(u8),
    OperatingPointSelector(u8),
    LayerSelector(u16),
    AV1LayeredImageIndexing([usize; 3]),
    ContentLightLevelInformation(ContentLightLevelInformation),
    Unknown(FourCC),
    Unused, // Such as a FreeBox 'free'.
}

impl TryClone for ItemProperty {
    fn try_clone(&self) -> AvifResult<Self> {
        Ok(match self {
            Self::ImageSpatialExtents(value) => {
                Self::ImageSpatialExtents(ImageSpatialExtents { ..*value })
            }
            Self::PixelInformation(value) => Self::PixelInformation(value.try_clone()?),
            Self::AlphaInformation(value) => Self::AlphaInformation(AlphaInformation { ..*value }),
            Self::CodecConfiguration(value) => Self::CodecConfiguration(value.try_clone()?),
            Self::ColorInformation(value) => Self::ColorInformation(value.try_clone()?),
            Self::PixelAspectRatio(value) => Self::PixelAspectRatio(PixelAspectRatio { ..*value }),
            Self::AuxiliaryType(value) => {
                // Cloning Arc only increments an atomic refcount and avoids string copies.
                #[allow(clippy::disallowed_methods)]
                let aux_type = Arc::clone(value);
                Self::AuxiliaryType(aux_type)
            }
            Self::CleanAperture(value) => Self::CleanAperture(CleanAperture { ..*value }),
            Self::ImageRotation(value) => Self::ImageRotation(*value),
            Self::ImageMirror(value) => Self::ImageMirror(*value),
            Self::OperatingPointSelector(value) => Self::OperatingPointSelector(*value),
            Self::LayerSelector(value) => Self::LayerSelector(*value),
            Self::AV1LayeredImageIndexing(value) => Self::AV1LayeredImageIndexing(*value),
            Self::ContentLightLevelInformation(value) => {
                Self::ContentLightLevelInformation(ContentLightLevelInformation { ..*value })
            }
            Self::Unknown(value) => Self::Unknown(*value),
            Self::Unused => Self::Unused,
        })
    }
}

// Section 8.11.14 of ISO/IEC 14496-12.
#[derive(Debug, Default)]
pub struct ItemPropertyAssociation {
    pub item_id: u32,
    pub associations: Vec<(
        u16,  // 1-based property_index
        bool, // essential
    )>,
}

#[derive(Debug, Default)]
pub struct ItemInfo {
    pub item_id: u32,
    pub item_protection_index: u16,
    pub item_type: FourCC,
    pub content_type: String,
}

#[derive(Debug, Default)]
pub struct ItemPropertyBox {
    pub properties: Vec<ItemProperty>,
    pub associations: Vec<ItemPropertyAssociation>,
}

#[derive(Debug)]
pub struct ItemReference {
    // Read this reference as "{from_item_id} is a {reference_type} for {to_item_id}"
    // (except for dimg where it is in the opposite direction).
    pub from_item_id: u32,
    pub to_item_id: u32,
    pub reference_type: FourCC,
    pub index: u32, // 0-based index of the reference within the iref type.
}

#[derive(Debug)]
pub struct EntityGroup {
    pub grouping_type: FourCC,
    pub entity_ids: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct MetaBox {
    pub iinf: Vec<ItemInfo>,
    pub iloc: ItemLocationBox,
    pub primary_item_id: u32, // pitm
    pub iprp: ItemPropertyBox,
    pub iref: Vec<ItemReference>,
    pub idat: Vec<u8>,
    pub grpl: Vec<EntityGroup>,
}

#[derive(Debug)]
pub struct AvifBoxes {
    pub ftyp: FileTypeBox,
    pub meta: MetaBox,
    pub tracks: Vec<Track>,
}

fn parse_header(stream: &mut IStream, top_level: bool) -> AvifResult<BoxHeader> {
    // Section 4.2.2 of ISO/IEC 14496-12.
    let start_offset = stream.offset;
    // unsigned int(32) size;
    let mut size = stream.read_u32()? as u64;
    // unsigned int(32) type = boxtype;
    let box_type = stream.read_fourcc()?;
    if size == 1 {
        // unsigned int(64) largesize;
        size = stream.read_u64()?;
    }
    if box_type == b"uuid" {
        // unsigned int(8) usertype[16] = extended_type;
        stream.skip(16)?;
    }
    if size == 0 {
        // Section 4.2.2 of ISO/IEC 14496-12.
        //   if size is 0, then this box shall be in a top-level box (i.e. not contained in another
        //   box), and be the last box in its 'file', and its payload extends to the end of that
        //   enclosing 'file'. This is normally only used for a MediaDataBox.
        if !top_level {
            return AvifError::bmff_parse_failed("non-top-level box with size 0");
        }
        return Ok(BoxHeader {
            box_type,
            size: BoxSize::UntilEndOfStream,
        });
    }
    checked_decr!(size, u64_from_usize(stream.offset - start_offset)?);
    let size = usize_from_u64(size)?;
    if !top_level && size > stream.bytes_left()? {
        return AvifError::bmff_parse_failed("possibly truncated box");
    }
    Ok(BoxHeader {
        box_type,
        size: BoxSize::FixedSize(size),
    })
}

// Reads a truncated ftyp box. Populates as many brands as it can read.
fn parse_truncated_ftyp(stream: &mut IStream) -> AvifResult<FileTypeBox> {
    // Section 4.3.2 of ISO/IEC 14496-12.
    // unsigned int(32) major_brand;
    let major_brand = match stream.read_fourcc() {
        Ok(major_brand) => major_brand,
        Err(_) => return Ok(FileTypeBox::default()),
    };
    let minor_version = match stream.read_fourcc() {
        Ok(minor_version) => minor_version,
        Err(_) => {
            return Ok(FileTypeBox {
                major_brand,
                ..Default::default()
            })
        }
    };
    let mut compatible_brands: Vec<FourCC> = Vec::new();
    // unsigned int(32) compatible_brands[];  // to end of the box
    while stream.has_bytes_left().unwrap_or_default() {
        match stream.read_fourcc() {
            Ok(brand) => compatible_brands.try_push(brand)?,
            Err(_) => break,
        }
    }
    Ok(FileTypeBox {
        major_brand,
        minor_version,
        compatible_brands,
    })
}

fn parse_ftyp(stream: &mut IStream) -> AvifResult<FileTypeBox> {
    // Section 4.3.2 of ISO/IEC 14496-12.
    // unsigned int(32) major_brand;
    let major_brand = stream.read_fourcc()?;
    // unsigned int(4) minor_version;
    let minor_version = stream.read_fourcc()?;
    if stream.bytes_left()? % 4 != 0 {
        return AvifError::bmff_parse_failed(format!(
            "Box[ftyp] contains a compatible brands section that isn't divisible by 4 {}",
            stream.bytes_left()?
        ));
    }
    let mut compatible_brands: Vec<FourCC> = create_vec_exact(stream.bytes_left()? / 4)?;
    // unsigned int(32) compatible_brands[];  // to end of the box
    while stream.has_bytes_left()? {
        compatible_brands.try_push(stream.read_fourcc()?)?;
    }
    Ok(FileTypeBox {
        major_brand,
        minor_version,
        compatible_brands,
    })
}

fn parse_hdlr(stream: &mut IStream) -> AvifResult<FourCC> {
    // Section 8.4.3.2 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int(32) pre_defined = 0;
    let predefined = stream.read_u32()?;
    if predefined != 0 {
        return AvifError::bmff_parse_failed(
            "Box[hdlr] contains a pre_defined value that is nonzero",
        );
    }
    // unsigned int(32) handler_type;
    let handler_type = stream.read_fourcc()?;
    // const unsigned int(32)[3] reserved = 0;
    if stream.read_u32()? != 0 || stream.read_u32()? != 0 || stream.read_u32()? != 0 {
        return AvifError::bmff_parse_failed("Box[hdlr] contains invalid reserved bits");
    }
    // string name;
    // Verify that a valid string is here, but don't bother to store it:
    //   name gives a human-readable name for the track type (for debugging and inspection
    //   purposes).
    stream.skip_c_string()?;
    Ok(handler_type)
}

fn parse_iloc(stream: &mut IStream) -> AvifResult<ItemLocationBox> {
    // Section 8.11.3.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    if version > 2 {
        return AvifError::bmff_parse_failed(format!(
            "Box[iloc] has an unsupported version: {version}"
        ));
    }
    let mut iloc = ItemLocationBox {
        // unsigned int(4) offset_size;
        offset_size: stream.read_bits(4)? as u8,
        // unsigned int(4) length_size;
        length_size: stream.read_bits(4)? as u8,
        // unsigned int(4) base_offset_size;
        base_offset_size: stream.read_bits(4)? as u8,
        index_size: if version == 1 || version == 2 {
            // unsigned int(4) index_size;
            stream.read_bits(4)? as u8
        } else {
            // unsigned int(4) reserved;
            stream.skip_bits(4)?;
            0
        },
        items: Vec::new(),
    };

    // Section 8.11.3.3 of ISO/IEC 14496-12.
    for size in [
        iloc.offset_size,
        iloc.length_size,
        iloc.base_offset_size,
        iloc.index_size,
    ] {
        if ![0u8, 4, 8].contains(&size) {
            return AvifError::bmff_parse_failed(format!("Box[iloc] has invalid size: {size}"));
        }
    }

    let item_count: u32 = if version < 2 {
        // unsigned int(16) item_count;
        stream.read_u16()? as u32
    } else {
        // unsigned int(32) item_count;
        stream.read_u32()?
    };
    let min_item_bytes = (if version < 2 { 2 } else { 4 })
        + (if version == 1 || version == 2 { 2 } else { 0 })
        + 2
        + usize::from(iloc.base_offset_size)
        + 2;
    let item_count_usize = usize_from_u32(item_count)?;
    if item_count_usize > stream.bytes_left()? / min_item_bytes {
        return AvifError::bmff_parse_failed("invalid iloc item count");
    }
    iloc.items.try_reserve_vec_exact(item_count_usize)?;
    let min_extent_bytes = usize::from(iloc.index_size)
        + usize::from(iloc.offset_size)
        + usize::from(iloc.length_size);
    for _i in 0..item_count {
        let mut entry = ItemLocationEntry {
            item_id: if version < 2 {
                // unsigned int(16) item_ID;
                stream.read_u16()? as u32
            } else {
                // unsigned int(32) item_ID;
                stream.read_u32()?
            },
            ..ItemLocationEntry::default()
        };
        if entry.item_id == 0 {
            return AvifError::bmff_parse_failed(format!(
                "Box[iloc] has invalid item id: {}",
                entry.item_id
            ));
        }
        if version == 1 || version == 2 {
            // unsigned int(12) reserved = 0;
            if stream.read_bits(12)? != 0 {
                return AvifError::bmff_parse_failed("Box[iloc] has invalid reserved bits");
            }
            // unsigned int(4) construction_method;
            entry.construction_method = stream.read_bits(4)? as u8;
            // 0: file offset, 1: idat offset, 2: item offset.
            if entry.construction_method != 0 && entry.construction_method != 1 {
                return AvifError::bmff_parse_failed(format!(
                    "Box[iloc] has unknown construction_method: {}",
                    entry.construction_method
                ));
            }
        }
        // unsigned int(16) data_reference_index;
        stream.skip(2)?;
        // unsigned int(base_offset_size*8) base_offset;
        entry.base_offset = stream.read_uxx(iloc.base_offset_size)?;
        // unsigned int(16) extent_count;
        entry.extent_count = stream.read_u16()?;
        let extent_count_usize = usize::from(entry.extent_count);
        // When offset_size, length_size, and index_size are all 0 (min_extent_bytes == 0),
        // extents consume no bytes and all parse to identical zero-length extents, so at most one
        // extent can be meaningful.
        let max_extents = stream
            .bytes_left()?
            .checked_div(min_extent_bytes)
            .unwrap_or(1);
        if extent_count_usize > max_extents {
            return AvifError::bmff_parse_failed("invalid iloc extent count");
        }
        entry.extents.try_reserve_vec_exact(extent_count_usize)?;
        for _j in 0..entry.extent_count {
            // unsigned int(index_size*8) item_reference_index;
            stream.skip(iloc.index_size as usize)?; // Only used for construction_method 2.
            let extent = Extent {
                // unsigned int(offset_size*8) extent_offset;
                offset: stream.read_uxx(iloc.offset_size)?,
                // unsigned int(length_size*8) extent_length;
                size: usize_from_u64(stream.read_uxx(iloc.length_size)?)?,
            };
            entry.extents.try_push(extent)?;
        }
        iloc.items.try_push(entry)?;
    }
    Ok(iloc)
}

// Returns the primary item ID.
fn parse_pitm(stream: &mut IStream) -> AvifResult<u32> {
    // Section 8.11.4.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    if version == 0 {
        // unsigned int(16) item_ID;
        Ok(stream.read_u16()? as u32)
    } else {
        // unsigned int(32) item_ID;
        Ok(stream.read_u32()?)
    }
}

fn parse_ispe(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.3.2 of ISO/IEC 23008-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    let ispe = ImageSpatialExtents {
        // unsigned int(32) image_width;
        width: stream.read_u32()?,
        // unsigned int(32) image_height;
        height: stream.read_u32()?,
    };
    Ok(ItemProperty::ImageSpatialExtents(ispe))
}

fn parse_pixi(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.6.2 of ISO/IEC 23008-12.
    let (_version, px_flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int (8) num_channels;
    let num_channels = stream.read_u8()? as usize;
    if num_channels == 0 || num_channels > MAX_PLANE_COUNT {
        return AvifError::bmff_parse_failed(format!(
            "Invalid plane count {num_channels} in pixi box"
        ));
    }
    let mut planes = create_vec_exact(num_channels)?;
    for _ in 0..num_channels {
        let depth = stream.read_u8()?; // unsigned int (8) bits_per_channel;
        if depth == 0 {
            return AvifError::bmff_parse_failed("Invalid zero bits_per_channel in pixi box");
        }
        planes.try_push(PlanePixelInformation {
            depth,
            ..Default::default()
        })?;
        if planes.last().unwrap().depth != planes.first().unwrap().depth {
            return AvifError::unsupported_depth();
        }
    }
    if px_flags & 1 != 0 {
        // See ISO/IEC 14496-12 Section 12.1.11 and ISO/IEC 23008-12 Section 6.5.6.
        let mut seen_channel_idc: u8 = 0;
        for i in 0..num_channels {
            let plane = planes
                .get_mut(i)
                .ok_or_else(|| AvifError::BmffParseFailed("Invalid plane index in pixi".into()))?;
            let channel_idc_raw = stream.read_bits(3)?; // unsigned int(3) channel_idc;

            // 0 (unused) and 1 (unspecified) may repeat. 2 (first color channel), 3 (second color
            // channel), 4 (third color channel), 5 (alpha), 6 (depth), and 7 (fourth color
            // channel) shall each appear at most once.
            if (2..=7).contains(&channel_idc_raw) {
                let bit = 1u8 << channel_idc_raw;
                if seen_channel_idc & bit != 0 {
                    return AvifError::bmff_parse_failed(format!(
                        "Duplicate channel_idc {channel_idc_raw} in pixi box"
                    ));
                }
                seen_channel_idc |= bit;
            }
            plane.channel_idc = Some(ChannelIdc::from(channel_idc_raw));
            stream.skip_bits(1)?; // unsigned int(1) reserved = 0;
            let component_format = stream.read_bits(2)?; // unsigned int(2) component_format;
            let expected_component_format = if cfg!(feature = "satofloat") && plane.depth == 32 {
                1 // IEEE 754 float (only for 32-bit samples)
            } else {
                0 // unsigned int
            };
            if component_format != expected_component_format {
                // Only unsigned integer samples (0) are supported, except 32-bit samples when the
                // "satofloat" feature is enabled, which only support IEEE 754 floating point (1).
                // Complex (2) and signed integer (3) samples are not supported.
                return AvifError::not_implemented();
            }

            let subsampling_flag = stream.read_bool()?; // unsigned int(1) subsampling_flag;
            let channel_label_flag = stream.read_bool()?; // unsigned int(1) channel_label_flag;
            if subsampling_flag {
                // unsigned int(4) subsampling_type;
                let subsampling_type = match stream.read_bits(4)? {
                    0 => PixelFormat::Yuv444,
                    1 => PixelFormat::Yuv422,
                    2 => PixelFormat::Yuv420,
                    _ => return AvifError::not_implemented(),
                };
                plane.subsampling_type = Some(subsampling_type);
                // unsigned int(4) subsampling_location;
                let subsampling_location = stream.read_bits(4)?;
                let horizontal_position = match (subsampling_type, subsampling_location) {
                    (PixelFormat::Yuv444, 0..=5) => 0.0,
                    (PixelFormat::Yuv422 | PixelFormat::Yuv420, 0 | 2 | 4) => 0.0,
                    (PixelFormat::Yuv422 | PixelFormat::Yuv420, 1 | 3 | 5) => 0.5,
                    _ => return AvifError::not_implemented(),
                };
                let vertical_position = match (subsampling_type, subsampling_location) {
                    (PixelFormat::Yuv444 | PixelFormat::Yuv422, 0..=5) => 0.0,
                    (PixelFormat::Yuv420, 0 | 1) => 0.5,
                    (PixelFormat::Yuv420, 2 | 3) => 0.0,
                    (PixelFormat::Yuv420, 4 | 5) => 1.0,
                    _ => return AvifError::not_implemented(),
                };
                plane.subsampling_location = Some(match (horizontal_position, vertical_position) {
                    (0.0, 0.0) => ChromaSamplePosition::Colocated,
                    (0.0, 0.5) => ChromaSamplePosition::Vertical,
                    _ => ChromaSamplePosition::Unknown,
                });
            }
            if channel_label_flag {
                stream.skip_c_string()?; // utf8string channel_label;
            }
        }
    }
    if !Image::is_supported_depth(planes.last().unwrap().depth) {
        return AvifError::unsupported_depth();
    }
    Ok(ItemProperty::PixelInformation(PixelInformation {
        planes: Arc::new(planes),
    }))
}

fn parse_alpx(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.46 of ISO/IEC 23008-12 and AlphaInformationBox in ISO/IEC 14496-12.
    let (_, flags) = stream.read_and_enforce_version_and_flags(0)?;
    let is_premultiplied = match flags & 0x3 {
        0 => false,
        1 => true,
        // TODO: b/473502178 - Support color samples premultiplied by alpha in linear RGB space
        2 => return AvifError::not_implemented(),
        _ => return AvifError::bmff_parse_failed("Reserved premultiplication_mode in alpx box"),
    };
    if flags & 0x4 != 0 {
        return AvifError::not_implemented();
    }
    let opaque_value = stream.read_u16()?; // unsigned int (16) opaque_value;
    let transparent_value = stream.read_u16()?; // unsigned int (16) transparent_value;

    // Accepted standard max values for supported bit depths (8, 10, 12, 16); per-item depth
    // compatibility is checked once pixel bit depth is known.
    if !matches!(opaque_value, 255 | 1023 | 4095 | 65535) || transparent_value != 0 {
        return AvifError::not_implemented();
    }
    Ok(ItemProperty::AlphaInformation(AlphaInformation {
        is_premultiplied,
        opaque_value: Some(opaque_value),
    }))
}

#[allow(non_snake_case)]
fn parse_av1C(stream: &mut IStream) -> AvifResult<ItemProperty> {
    Ok(ItemProperty::CodecConfiguration(CodecConfiguration::Av1(
        Av1CodecConfiguration::parse(stream)?,
    )))
}

impl Av1CodecConfiguration {
    #[allow(non_snake_case)]
    pub(crate) fn parse(stream: &mut IStream) -> AvifResult<Av1CodecConfiguration> {
        let raw_data = stream.get_immutable_vec(stream.bytes_left()?)?;
        // See https://aomediacodec.github.io/av1-isobmff/v1.2.0.html#av1codecconfigurationbox-syntax.
        // unsigned int (1) marker = 1;
        let marker = stream.read_bits(1)?;
        if marker != 1 {
            return AvifError::bmff_parse_failed(format!("Invalid marker ({marker}) in av1C"));
        }
        // unsigned int (7) version = 1;
        let version = stream.read_bits(7)?;
        if version != 1 {
            return AvifError::bmff_parse_failed(format!("Invalid version ({version}) in av1C"));
        }
        let av1C = Av1CodecConfiguration {
            // unsigned int(3) seq_profile;
            // unsigned int(5) seq_level_idx_0;
            seq_profile: stream.read_bits(3)? as u8,
            seq_level_idx0: stream.read_bits(5)? as u8,
            // unsigned int(1) seq_tier_0;
            // unsigned int(1) high_bitdepth;
            // unsigned int(1) twelve_bit;
            // unsigned int(1) monochrome;
            // unsigned int(1) chroma_subsampling_x;
            // unsigned int(1) chroma_subsampling_y;
            // unsigned int(2) chroma_sample_position;
            seq_tier0: stream.read_bits(1)? as u8,
            high_bitdepth: stream.read_bool()?,
            twelve_bit: stream.read_bool()?,
            monochrome: stream.read_bool()?,
            chroma_subsampling_x: stream.read_bits(1)? as u8,
            chroma_subsampling_y: stream.read_bits(1)? as u8,
            chroma_sample_position: stream.read_bits(2)?.into(),
            raw_data: Some(Arc::new(raw_data)),
        };

        // unsigned int(3) reserved = 0;
        if stream.read_bits(3)? != 0 {
            return AvifError::bmff_parse_failed("Invalid reserved bits in av1C");
        }
        // unsigned int(1) initial_presentation_delay_present;
        if stream.read_bits(1)? == 1 {
            // unsigned int(4) initial_presentation_delay_minus_one;
            stream.read_bits(4)?;
        } else {
            // unsigned int(4) reserved = 0;
            if stream.read_bits(4)? != 0 {
                return AvifError::bmff_parse_failed("Invalid reserved bits in av1C");
            }
        }

        // https://aomediacodec.github.io/av1-avif/v1.1.0.html#av1-configuration-item-property:
        //   - Sequence Header OBUs should not be present in the AV1CodecConfigurationBox.
        // This is ignored.
        //   - If a Sequence Header OBU is present in the AV1CodecConfigurationBox, it shall match the
        //     Sequence Header OBU in the AV1 Image Item Data.
        // This is not enforced.
        //   - The values of the fields in the AV1CodecConfigurationBox shall match those of the
        //     Sequence Header OBU in the AV1 Image Item Data.
        // This is not enforced (?).
        //   - Metadata OBUs, if present, shall match the values given in other item properties, such as
        //     the PixelInformationProperty or ColourInformationBox.
        // This is not enforced.

        // unsigned int(8) configOBUs[];

        Ok(av1C)
    }
}

#[cfg(feature = "avm")]
#[allow(non_snake_case)]
fn parse_av2C(stream: &mut IStream) -> AvifResult<ItemProperty> {
    Ok(ItemProperty::CodecConfiguration(CodecConfiguration::Av2(
        Av2CodecConfiguration::parse(stream)?,
    )))
}

#[cfg(feature = "avm")]
impl Av2CodecConfiguration {
    pub(crate) fn parse(stream: &mut IStream) -> AvifResult<Av2CodecConfiguration> {
        // https://aomediacodec.github.io/av2-isobmff/pr/40/index.html#av2c
        // unsigned int (8) reserved1 = 0;
        let reserved1 = stream.read_u8()?;
        if reserved1 != 0 {
            return AvifError::bmff_parse_failed(format!(
                "Invalid reserved1 byte ({reserved1}) in av2C"
            ));
        }
        // unsigned int(8) config_obus_count_minus1;
        let config_obus_count = stream.read_u8()? as usize + 1;
        // unsigned int(8) config_obu[];
        Av2CodecConfiguration::from_av2_config_obus(
            config_obus_count,
            stream.get_slice(stream.bytes_left()?)?,
        )
    }
}

#[allow(non_snake_case)]
#[cfg(feature = "heic")]
fn parse_hvcC(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // unsigned int(8) configurationVersion;
    let configuration_version = stream.read_u8()?;
    if configuration_version != 0 && configuration_version != 1 {
        return AvifError::bmff_parse_failed(format!(
            "Unknown configurationVersion({configuration_version}) in hvcC. Expected 0 or 1."
        ));
    }
    // unsigned int(2) general_profile_space;
    // unsigned int(1) general_tier_flag;
    // unsigned int(5) general_profile_idc;
    // unsigned int(32) general_profile_compatibility_flags;
    // unsigned int(48) general_constraint_indicator_flags;
    // unsigned int(8) general_level_idc;
    // bit(4) reserved = '1111'b;
    // unsigned int(12) min_spatial_segmentation_idc;
    // bit(6) reserved = '111111'b;
    // unsigned int(2) parallelismType;
    // bit(6) reserved = '111111'b;
    stream.skip_bits(2 + 1 + 5 + 32 + 48 + 8 + 4 + 12 + 6 + 2 + 6)?;
    // unsigned int(2) chroma_format_idc;
    let pixel_format = match stream.read_bits(2)? {
        // Defined in ISO/IEC 23008-2 Section 6.2.
        0 => PixelFormat::Yuv400,
        1 => PixelFormat::Yuv420,
        2 => PixelFormat::Yuv422,
        // The only other possible value is 3 since we are reading only 2 bits.
        _ => PixelFormat::Yuv444,
    };
    // bit(5) reserved = '11111'b;
    stream.skip_bits(5)?;
    // unsigned int(3) bit_depth_luma_minus8;
    let bitdepth = stream.read_bits(3)? as u8 + 8;
    // bit(5) reserved = '11111'b;
    // unsigned int(3) bit_depth_chroma_minus8;
    // unsigned int(16) avgFrameRate;
    // unsigned int(2) constantFrameRate;
    // unsigned int(3) numTemporalLayers;
    // unsigned int(1) temporalIdNested;
    stream.skip_bits(5 + 3 + 16 + 2 + 3 + 1)?;
    // unsigned int(2) lengthSizeMinusOne;
    let nal_length_size = 1 + stream.read_bits(2)? as u8;

    // unsigned int(8) numOfArrays;
    let num_of_arrays = stream.read_u8()?;
    let mut vps: Vec<u8> = Vec::new();
    let mut sps: Vec<u8> = Vec::new();
    let mut pps: Vec<u8> = Vec::new();
    for _i in 0..num_of_arrays {
        // unsigned int(1) array_completeness;
        // bit(1) reserved = 0;
        // unsigned int(6) NAL_unit_type;
        stream.skip(1)?;
        // unsigned int(16) numNalus;
        let num_nalus = stream.read_u16()?;
        for _j in 0..num_nalus {
            // unsigned int(16) nalUnitLength;
            let nal_unit_length = stream.read_u16()?;
            if nal_unit_length == 0 {
                continue;
            }
            let nal_unit = stream.get_slice(nal_unit_length as usize)?;
            let nal_unit_type = (nal_unit
                .first()
                .ok_or_else(|| AvifError::BmffParseFailed("Empty NAL unit in hvcC".into()))?
                >> 1)
                & 0x3f;
            match nal_unit_type {
                32 => vps = nal_unit.try_to_vec()?,
                33 => sps = nal_unit.try_to_vec()?,
                34 => pps = nal_unit.try_to_vec()?,
                _ => {}
            }
        }
    }
    let mut config = HevcCodecConfiguration {
        bitdepth,
        pixel_format,
        nal_length_size,
        vps,
        pps,
        sps,
        ..Default::default()
    };
    // The color information is optional. If the SPS cannot be parsed, the default values are used.
    let _ = hevc::parse_sps_color_info(&mut config);
    Ok(ItemProperty::CodecConfiguration(CodecConfiguration::Hevc(
        config,
    )))
}

#[allow(non_snake_case)]
#[cfg(feature = "jpegxl")]
fn parse_hxlC(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // unsigned int(3) version;
    let version = stream.read_bits(3)? as u8;
    if version != 0 {
        return AvifError::bmff_parse_failed(format!(
            "Unknown version({version}) in hxlC. Expected 0."
        ));
    }
    // unsigned int(2) reserved = 0;
    stream.skip_bits(2)?;
    // unsigned int(1) have_animation;
    let have_animation = stream.read_bool()?;
    // unsigned int(1) modular_16bit_buffers;
    let modular_16bit_buffers = stream.read_bool()?;
    // unsigned int(1) xyb_encoded;
    let xyb_encoded = stream.read_bool()?;
    // unsigned int(8) level;
    let level = stream.read_bits(3)? as u8;
    Ok(ItemProperty::CodecConfiguration(
        CodecConfiguration::JpegXl(JpegXlCodecConfiguration {
            have_animation,
            modular_16bit_buffers,
            xyb_encoded,
            level,
        }),
    ))
}

fn parse_colr(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 12.1.5.2 of ISO/IEC 14496-12.

    // unsigned int(32) colour_type;
    let color_type = stream.read_fourcc()?;
    if color_type == b"rICC" || color_type == b"prof" {
        if stream.bytes_left()? == 0 {
            // Section 12.1.5.3 of ISO/IEC 14496-12:
            //   ICC_profile: an ICC profile as defined in ISO 15076-1 or ICC.1 is supplied.
            // Section 7.2.1 of ICC.1:2010:
            //   The profile header is 128 bytes in length and contains 18 fields.
            // So an empty ICC profile is invalid.
            return AvifError::bmff_parse_failed(format!(
                "colr box contains 0 bytes of {color_type}"
            ));
        }
        // ICC_profile; // restricted ("rICC") or unrestricted ("prof") ICC profile
        return Ok(ItemProperty::ColorInformation(ColorInformation::Icc(
            Arc::new(stream.get_slice(stream.bytes_left()?)?.try_to_vec()?),
        )));
    }
    if color_type == b"nclx" {
        let mut nclx = Nclx {
            // unsigned int(16) colour_primaries;
            color_primaries: stream.read_u16()?.into(),
            // unsigned int(16) transfer_characteristics;
            transfer_characteristics: stream.read_u16()?.into(),
            // unsigned int(16) matrix_coefficients;
            matrix_coefficients: stream.read_u16()?.into(),
            ..Nclx::default()
        };
        // unsigned int(1) full_range_flag;
        nclx.yuv_range = if stream.read_bool()? { YuvRange::Full } else { YuvRange::Limited };
        // unsigned int(7) reserved = 0;
        if stream.read_bits(7)? != 0 {
            return AvifError::bmff_parse_failed("colr box contains invalid reserved bits");
        }
        return Ok(ItemProperty::ColorInformation(ColorInformation::Nclx(nclx)));
    }
    Ok(ItemProperty::ColorInformation(ColorInformation::Unknown))
}

fn parse_pasp(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 12.1.4.2 of ISO/IEC 14496-12.
    let pasp = PixelAspectRatio {
        // unsigned int(32) hSpacing;
        h_spacing: stream.read_u32()?,
        // unsigned int(32) vSpacing;
        v_spacing: stream.read_u32()?,
    };
    Ok(ItemProperty::PixelAspectRatio(pasp))
}

#[allow(non_snake_case)]
fn parse_auxC(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.8.2 of ISO/IEC 23008-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // string aux_type;
    let auxiliary_type = stream.read_c_string()?;
    // template unsigned int(8) aux_subtype[];
    // until the end of the box, the semantics depend on the aux_type value
    Ok(ItemProperty::AuxiliaryType(Arc::new(auxiliary_type)))
}

fn parse_clap(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 12.1.4.2 of ISO/IEC 14496-12.
    let clap = CleanAperture {
        // unsigned int(32) cleanApertureWidthN;
        // unsigned int(32) cleanApertureWidthD;
        width: stream.read_ufraction()?,
        // unsigned int(32) cleanApertureHeightN;
        // unsigned int(32) cleanApertureHeightD;
        height: stream.read_ufraction()?,
        // unsigned int(32) horizOffN;
        // unsigned int(32) horizOffD;
        horiz_off: stream.read_ufraction()?,
        // unsigned int(32) vertOffN;
        // unsigned int(32) vertOffD;
        vert_off: stream.read_ufraction()?,
    };
    Ok(ItemProperty::CleanAperture(clap))
}

fn parse_irot(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.10.2 of ISO/IEC 23008-12.
    // unsigned int (6) reserved = 0;
    if stream.read_bits(6)? != 0 {
        return AvifError::bmff_parse_failed("invalid reserved bits in irot");
    }
    // unsigned int (2) angle;
    let angle = stream.read_bits(2)? as u8;
    Ok(ItemProperty::ImageRotation(angle))
}

fn parse_imir(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.12.1 of ISO/IEC 23008-12.
    // unsigned int(7) reserved = 0;
    if stream.read_bits(7)? != 0 {
        return AvifError::bmff_parse_failed("invalid reserved bits in imir");
    }
    // unsigned int(1) axis;
    let axis = stream.read_bits(1)? as u8;
    Ok(ItemProperty::ImageMirror(axis))
}

fn parse_a1op(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // https://aomediacodec.github.io/av1-avif/v1.1.0.html#operating-point-selector-property-syntax

    // unsigned int(8) op_index;
    let op_index = stream.read_u8()?;
    if op_index > 31 {
        // 31 is AV1's maximum operating point value (operating_points_cnt_minus_1).
        return AvifError::bmff_parse_failed(format!("Invalid op_index ({op_index}) in a1op"));
    }
    Ok(ItemProperty::OperatingPointSelector(op_index))
}

fn parse_lsel(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // Section 6.5.11.1 of ISO/IEC 23008-12.

    // unsigned int(16) layer_id;
    let layer_id = stream.read_u16()?;

    // https://aomediacodec.github.io/av1-avif/v1.1.0.html#layer-selector-property:
    //   The layer_id indicates the value of the spatial_id to render. The value shall be between 0
    //   and 3, or the special value 0xFFFF.
    if layer_id != 0xFFFF && layer_id >= 4 {
        return AvifError::bmff_parse_failed(format!("Invalid layer_id ({layer_id}) in lsel"));
    }
    Ok(ItemProperty::LayerSelector(layer_id))
}

fn parse_a1lx(stream: &mut IStream) -> AvifResult<ItemProperty> {
    // https://aomediacodec.github.io/av1-avif/v1.1.0.html#layered-image-indexing-property-syntax
    // unsigned int(7) reserved = 0;
    if stream.read_bits(7)? != 0 {
        return AvifError::bmff_parse_failed("Invalid reserved bits in a1lx");
    }
    // unsigned int(1) large_size;
    let large_size = stream.read_bool()?;
    let mut layer_sizes: [usize; 3] = [0; 3];
    for layer_size in &mut layer_sizes {
        if large_size {
            *layer_size = usize_from_u32(stream.read_u32()?)?;
        } else {
            *layer_size = usize_from_u16(stream.read_u16()?)?;
        }
    }
    Ok(ItemProperty::AV1LayeredImageIndexing(layer_sizes))
}

fn parse_clli(stream: &mut IStream) -> AvifResult<ItemProperty> {
    Ok(ItemProperty::ContentLightLevelInformation(
        ContentLightLevelInformation::parse(stream)?,
    ))
}

impl ContentLightLevelInformation {
    pub(crate) fn parse(stream: &mut IStream) -> AvifResult<ContentLightLevelInformation> {
        // Section 12.1.6.2 of ISO/IEC 14496-12.
        Ok(ContentLightLevelInformation {
            // unsigned int(16) max_content_light_level
            max_cll: stream.read_bits(16)? as u16,
            // unsigned int(16) max_pic_average_light_level
            max_pall: stream.read_bits(16)? as u16,
        })
    }
}

fn parse_ipco(stream: &mut IStream, is_track: bool) -> AvifResult<Vec<ItemProperty>> {
    // Section 8.11.14.2 of ISO/IEC 14496-12.
    let mut properties: Vec<ItemProperty> = Vec::new();
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        match &header.box_type.0 {
            b"ispe" => properties.try_push(parse_ispe(&mut sub_stream)?)?,
            b"pixi" => properties.try_push(parse_pixi(&mut sub_stream)?)?,
            b"alpx" => properties.try_push(parse_alpx(&mut sub_stream)?)?,
            b"av1C" => properties.try_push(parse_av1C(&mut sub_stream)?)?,
            #[cfg(feature = "avm")]
            b"av2C" => properties.try_push(parse_av2C(&mut sub_stream)?)?,
            b"colr" => properties.try_push(parse_colr(&mut sub_stream)?)?,
            b"pasp" => properties.try_push(parse_pasp(&mut sub_stream)?)?,
            b"auxC" if !is_track => properties.try_push(parse_auxC(&mut sub_stream)?)?,
            b"auxi" if is_track => properties.try_push(parse_auxC(&mut sub_stream)?)?,
            b"clap" => properties.try_push(parse_clap(&mut sub_stream)?)?,
            b"irot" => properties.try_push(parse_irot(&mut sub_stream)?)?,
            b"imir" => properties.try_push(parse_imir(&mut sub_stream)?)?,
            b"a1op" => properties.try_push(parse_a1op(&mut sub_stream)?)?,
            b"lsel" => properties.try_push(parse_lsel(&mut sub_stream)?)?,
            b"a1lx" => properties.try_push(parse_a1lx(&mut sub_stream)?)?,
            b"clli" => properties.try_push(parse_clli(&mut sub_stream)?)?,
            #[cfg(feature = "heic")]
            b"hvcC" => properties.try_push(parse_hvcC(&mut sub_stream)?)?,
            #[cfg(feature = "jpegxl")]
            b"hxlC" => properties.try_push(parse_hxlC(&mut sub_stream)?)?,
            _ => properties.try_push(ItemProperty::Unknown(header.box_type))?,
        }
    }
    Ok(properties)
}

fn parse_ipma(
    stream: &mut IStream,
    ipma: &mut Vec<ItemPropertyAssociation>,
) -> AvifResult<(u8, u32)> {
    // Section 8.11.14.2 of ISO/IEC 14496-12.
    let (version, flags) = stream.read_version_and_flags()?;
    // unsigned int(32) entry_count;
    let entry_count = usize_from_u32(stream.read_u32()?)?;
    // Each entry has at least item_ID (2 or 4 bytes) and association_count (1 byte).
    // For version < 1, item_ID is u16, non-zero, and strictly increasing, so at most u16::MAX
    // entries can be valid.
    let min_entry_bytes = if version < 1 { 3 } else { 5 };
    if entry_count > stream.bytes_left()? / min_entry_bytes
        || (version < 1 && entry_count > usize::from(u16::MAX))
    {
        return AvifError::bmff_parse_failed("invalid ipma entry count");
    }
    ipma.try_reserve_vec(entry_count)?;
    let mut previous_item_id: Option<u32> = None;
    for _ in 0..entry_count {
        let mut entry = ItemPropertyAssociation::default();
        if version < 1 {
            // unsigned int(16) item_ID;
            entry.item_id = stream.read_u16()? as u32;
        } else {
            // unsigned int(32) item_ID;
            entry.item_id = stream.read_u32()?;
        }
        if entry.item_id == 0 {
            return AvifError::bmff_parse_failed(format!(
                "invalid item id ({}) in ipma",
                entry.item_id
            ));
        }
        if let Some(previous_item_id) = previous_item_id {
            // ISO/IEC 23008-12, First edition, 2017-12, Section 9.3.1:
            //   Each ItemPropertyAssociation box shall be ordered by increasing item_ID, and there
            //   shall be at most one association box for each item_ID, in any
            //   ItemPropertyAssociation box.
            if entry.item_id <= previous_item_id {
                return AvifError::bmff_parse_failed(
                    "ipma item ids are not ordered by increasing id",
                );
            }
        }
        // unsigned int(8) association_count;
        let association_count = stream.read_u8()?;
        entry
            .associations
            .try_reserve_vec_exact(association_count as usize)?;
        for _ in 0..association_count {
            // bit(1) essential;
            let essential = stream.read_bool()?;
            if flags & 0x1 == 1 {
                // unsigned int(15) property_index;
                entry
                    .associations
                    .try_push((stream.read_bits(15)? as u16, essential))?;
            } else {
                //unsigned int(7) property_index;
                entry
                    .associations
                    .try_push((stream.read_bits(7)? as u16, essential))?;
            }
        }
        previous_item_id = Some(entry.item_id);
        ipma.try_push(entry)?;
    }
    Ok((version, flags))
}

fn parse_iprp(stream: &mut IStream) -> AvifResult<ItemPropertyBox> {
    // Section 8.11.14.2 of ISO/IEC 14496-12.
    let header = parse_header(stream, /*top_level=*/ false)?;
    if header.box_type != b"ipco" {
        return AvifError::bmff_parse_failed("First box in iprp is not ipco");
    }
    let mut iprp = ItemPropertyBox::default();
    // Parse ipco box.
    {
        let mut sub_stream = stream.sub_stream(&header.size)?;
        iprp.properties = parse_ipco(&mut sub_stream, /*is_track=*/ false)?;
    }
    // Parse ipma boxes.
    // Section 8.11.14.1 of ISO/IEC 14496-12 allows at most one ipma box per (version, flags) pair.
    // Only version in {0, 1} and flags in {0, 1} are defined, so at most 4 unique pairs are
    // supported.
    let mut seen_version_and_flags: [Option<(u8, u32)>; 4] = [None; 4];
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        if header.box_type != b"ipma" {
            return AvifError::bmff_parse_failed("Found non ipma box in iprp");
        }
        let mut sub_stream = stream.sub_stream(&header.size)?;
        let version_and_flags = parse_ipma(&mut sub_stream, &mut iprp.associations)?;
        if seen_version_and_flags.contains(&Some(version_and_flags)) {
            return AvifError::bmff_parse_failed(
                "Multiple ipma boxes with the same version and flags",
            );
        }
        let Some(slot) = seen_version_and_flags
            .iter_mut()
            .find(|slot| slot.is_none())
        else {
            return AvifError::bmff_parse_failed(
                "Exceeded maximum count of unique ipma version and flags pairs",
            );
        };
        *slot = Some(version_and_flags);
    }
    Ok(iprp)
}

fn parse_infe(stream: &mut IStream) -> AvifResult<ItemInfo> {
    // Section 8.11.6.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    if version != 2 && version != 3 {
        return AvifError::bmff_parse_failed("infe box version 2 or 3 expected.");
    }

    // TODO: check flags. ISO/IEC 23008-12:2017, Section 9.2 says:
    // The flags field of ItemInfoEntry with version greater than or equal to 2 is specified
    // as follows:
    //   (flags & 1) equal to 1 indicates that the item is not intended to be a part of the
    //   presentation. For example, when (flags & 1) is equal to 1 for an image item, the
    //   image item should not be displayed. (flags & 1) equal to 0 indicates that the item
    //   is intended to be a part of the presentation.
    //
    // See also Section 6.4.2.
    let mut entry = ItemInfo::default();
    if version == 2 {
        // unsigned int(16) item_ID;
        entry.item_id = stream.read_u16()? as u32;
    } else {
        // unsigned int(32) item_ID;
        entry.item_id = stream.read_u32()?;
    }
    if entry.item_id == 0 {
        return AvifError::bmff_parse_failed(format!(
            "Invalid item id ({}) found in infe",
            entry.item_id
        ));
    }
    // unsigned int(16) item_protection_index;
    entry.item_protection_index = stream.read_u16()?;
    // unsigned int(32) item_type;
    entry.item_type = stream.read_fourcc()?;

    // utf8string item_name;
    stream.skip_c_string()?;

    if entry.item_type == b"mime" {
        // utf8string content_type;
        entry.content_type = stream.read_c_string()?;
        // utf8string content_encoding; //optional
    }
    // if (item_type == 'uri ') {
    //  utf8string item_uri_type;
    // }
    Ok(entry)
}

fn parse_iinf(stream: &mut IStream) -> AvifResult<Vec<ItemInfo>> {
    // Section 8.11.6.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    let entry_count: u32 = if version == 0 {
        // unsigned int(16) entry_count;
        stream.read_u16()? as u32
    } else {
        // unsigned int(32) entry_count;
        stream.read_u32()?
    };
    let entry_count_usize = usize_from_u32(entry_count)?;
    if entry_count_usize > stream.bytes_left()? / 21 {
        return AvifError::bmff_parse_failed("invalid iinf entry count");
    }
    let mut iinf: Vec<ItemInfo> = create_vec_exact(entry_count_usize)?;
    for _i in 0..entry_count {
        let header = parse_header(stream, /*top_level=*/ false)?;
        if header.box_type != b"infe" {
            return AvifError::bmff_parse_failed("Found non infe box in iinf");
        }
        let mut sub_stream = stream.sub_stream(&header.size)?;
        iinf.try_push(parse_infe(&mut sub_stream)?)?;
    }
    Ok(iinf)
}

fn parse_iref(stream: &mut IStream) -> AvifResult<Vec<ItemReference>> {
    // Section 8.11.12.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    let mut iref: Vec<ItemReference> = Vec::new();
    // versions > 1 are not supported. ignore them.
    if version > 1 {
        return Ok(iref);
    }
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        let from_item_id: u32 = if version == 0 {
            // unsigned int(16) from_item_ID;
            sub_stream.read_u16()? as u32
        } else {
            // unsigned int(32) from_item_ID;
            sub_stream.read_u32()?
        };
        if from_item_id == 0 {
            return AvifError::bmff_parse_failed("invalid from_item_id (0) in iref");
        }
        // unsigned int(16) reference_count;
        let reference_count = sub_stream.read_u16()?;
        let to_item_bytes = if version == 0 { 2 } else { 4 };
        let ref_count_usize = usize::from(reference_count);
        if ref_count_usize > sub_stream.bytes_left()? / to_item_bytes {
            return AvifError::bmff_parse_failed("invalid iref reference count");
        }
        iref.try_reserve_vec(ref_count_usize)?;
        for index in 0..reference_count {
            let to_item_id: u32 = if version == 0 {
                // unsigned int(16) to_item_ID;
                sub_stream.read_u16()? as u32
            } else {
                // unsigned int(32) to_item_ID;
                sub_stream.read_u32()?
            };
            if to_item_id == 0 {
                return AvifError::bmff_parse_failed("invalid to_item_id (0) in iref");
            }
            iref.try_push(ItemReference {
                from_item_id,
                to_item_id,
                reference_type: header.box_type,
                index: index as u32,
            })?;
        }
    }
    Ok(iref)
}

fn parse_idat(stream: &mut IStream) -> AvifResult<Vec<u8>> {
    // Section 8.11.11.2 of ISO/IEC 14496-12.
    if !stream.has_bytes_left()? {
        return AvifError::bmff_parse_failed("Invalid idat size (0)");
    }
    let mut idat: Vec<u8> = create_vec_exact(stream.bytes_left()?)?;
    idat.try_extend_from_slice(stream.get_slice(stream.bytes_left()?)?)?;
    Ok(idat)
}

fn parse_grpl(stream: &mut IStream) -> AvifResult<Vec<EntityGroup>> {
    let mut grpl: Vec<EntityGroup> = Vec::new();
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        // Section 8.15.3.2 of ISO/IEC 14496-12 lets the grouping type define further fields
        // after the entity_id array, for example 'pymd' in ISO/IEC 23008-12, so the box can
        // carry bytes past the ones parsed here.
        let mut sub_stream = stream.sub_stream(&header.size)?;
        let (_version, _flags) = sub_stream.read_version_and_flags()?;
        // unsigned int(32) group_id;
        sub_stream.skip_u32()?;
        let num_entities_in_group = sub_stream.read_u32()?;
        let entity_count = usize_from_u32(num_entities_in_group)?;
        if entity_count > sub_stream.bytes_left()? / 4 {
            return AvifError::bmff_parse_failed("invalid grpl entity count");
        }
        let mut entity_ids: Vec<u32> = create_vec_exact(entity_count)?;
        for _ in 0..num_entities_in_group {
            let entity_id = sub_stream.read_u32()?;
            entity_ids.try_push(entity_id)?;
        }
        grpl.try_push(EntityGroup {
            grouping_type: header.box_type,
            entity_ids,
        })?;
    }
    Ok(grpl)
}

fn parse_meta(stream: &mut IStream) -> AvifResult<MetaBox> {
    // Section 8.11.1.2 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    let mut meta = MetaBox::default();

    // Parse the first hdlr box.
    {
        let header = parse_header(stream, /*top_level=*/ false)?;
        if header.box_type != b"hdlr" {
            return AvifError::bmff_parse_failed("first box in meta is not hdlr");
        }
        let handler_type = parse_hdlr(&mut stream.sub_stream(&header.size)?)?;
        if handler_type != b"pict" {
            // Section 6.2 of ISO/IEC 23008-12:
            //   The handler type for the MetaBox shall be 'pict'.
            // https://aomediacodec.github.io/av1-avif/v1.1.0.html#image-sequences does not apply
            // because this function is only called for the MetaBox but it would work too:
            //   The track handler for an AV1 Image Sequence shall be pict.
            return AvifError::bmff_parse_failed("Box[hdlr] handler_type is not 'pict'");
        }
    }

    let mut boxes_seen: u8 = 1 << 0; // hdlr already seen above.
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let seen_bit = match &header.box_type.0 {
            b"hdlr" => Some(1 << 0),
            b"iloc" => Some(1 << 1),
            b"pitm" => Some(1 << 2),
            b"iprp" => Some(1 << 3),
            b"iinf" => Some(1 << 4),
            b"iref" => Some(1 << 5),
            b"idat" => Some(1 << 6),
            b"grpl" => Some(1 << 7),
            _ => None,
        };
        if let Some(bit) = seen_bit {
            if boxes_seen & bit != 0 {
                return AvifError::bmff_parse_failed(format!(
                    "duplicate {} box in meta.",
                    header.box_type
                ));
            }
            boxes_seen |= bit;
        }
        let mut sub_stream = stream.sub_stream(&header.size)?;
        match &header.box_type.0 {
            b"iloc" => meta.iloc = parse_iloc(&mut sub_stream)?,
            b"pitm" => meta.primary_item_id = parse_pitm(&mut sub_stream)?,
            b"iprp" => meta.iprp = parse_iprp(&mut sub_stream)?,
            b"iinf" => meta.iinf = parse_iinf(&mut sub_stream)?,
            b"iref" => meta.iref = parse_iref(&mut sub_stream)?,
            b"idat" => meta.idat = parse_idat(&mut sub_stream)?,
            b"grpl" => meta.grpl = parse_grpl(&mut sub_stream)?,
            _ => {}
        }
    }
    Ok(meta)
}

fn parse_tkhd(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    // Section 8.3.2.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    if version == 1 {
        // unsigned int(64) creation_time;
        stream.skip_u64()?;
        // unsigned int(64) modification_time;
        stream.skip_u64()?;
        // unsigned int(32) track_ID;
        track.id = stream.read_u32()?;
        // const unsigned int(32) reserved = 0;
        if stream.read_u32()? != 0 {
            return AvifError::bmff_parse_failed("Invalid reserved bits in tkhd");
        }
        // unsigned int(64) duration;
        track.track_duration = stream.read_u64()?;
    } else if version == 0 {
        // unsigned int(32) creation_time;
        stream.skip_u32()?;
        // unsigned int(32) modification_time;
        stream.skip_u32()?;
        // unsigned int(32) track_ID;
        track.id = stream.read_u32()?;
        // const unsigned int(32) reserved = 0;
        if stream.read_u32()? != 0 {
            return AvifError::bmff_parse_failed("Invalid reserved bits in tkhd");
        }
        // unsigned int(32) duration;
        let duration = stream.read_u32()?;
        // Section 8.3.2.2 of ISO/IEC 14496-12: all-1s indicates unknown/indefinite duration.
        track.track_duration = if duration == u32::MAX { u64::MAX } else { duration as u64 };
    } else {
        return AvifError::bmff_parse_failed(format!("unsupported version ({version}) in trak"));
    }

    // const unsigned int(32)[2] reserved = 0;
    if stream.read_u32()? != 0 || stream.read_u32()? != 0 {
        return AvifError::bmff_parse_failed("Invalid reserved bits in tkhd");
    }
    // The following fields should be 0 but are ignored instead.
    // template int(16) layer = 0;
    stream.skip(2)?;
    // template int(16) alternate_group = 0;
    stream.skip(2)?;
    // template int(16) volume = {if track_is_audio 0x0100 else 0};
    stream.skip(2)?;
    // const unsigned int(16) reserved = 0;
    if stream.read_u16()? != 0 {
        return AvifError::bmff_parse_failed("Invalid reserved bits in tkhd");
    }
    // template int(32)[9] matrix= { 0x00010000,0,0,0,0x00010000,0,0,0,0x40000000 }; // unity matrix
    stream.skip(4 * 9)?;

    // unsigned int(32) width;
    track.width = stream.read_u32()? >> 16;
    // unsigned int(32) height;
    track.height = stream.read_u32()? >> 16;

    Ok(())
}

fn parse_mdhd(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    // Section 8.4.2.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    if version == 1 {
        // unsigned int(64) creation_time;
        stream.skip_u64()?;
        // unsigned int(64) modification_time;
        stream.skip_u64()?;
        // unsigned int(32) timescale;
        track.media_timescale = stream.read_u32()?;
        // unsigned int(64) duration;
        track.media_duration = stream.read_u64()?;
    } else if version == 0 {
        // unsigned int(32) creation_time;
        stream.skip_u32()?;
        // unsigned int(32) modification_time;
        stream.skip_u32()?;
        // unsigned int(32) timescale;
        track.media_timescale = stream.read_u32()?;
        // unsigned int(32) duration;
        track.media_duration = stream.read_u32()? as u64;
    } else {
        return AvifError::bmff_parse_failed(format!("unsupported version ({version}) in mdhd"));
    }

    // bit(1) pad = 0;
    if stream.read_bits(1)? != 0 {
        return AvifError::bmff_parse_failed("Invalid reserved bits in mdhd");
    }
    // unsigned int(5)[3] language; // ISO-639-2/T language code
    stream.skip_bits(5 * 3)?;
    // unsigned int(16) pre_defined = 0; ("Readers should expect any value")
    stream.skip_bits(16)?;
    Ok(())
}

fn parse_stco(
    stream: &mut IStream,
    sample_table: &mut SampleTable,
    large_offset: bool,
) -> AvifResult<()> {
    // Section 8.7.5.2 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int(32) entry_count;
    let entry_count = usize_from_u32(stream.read_u32()?)?;
    let entry_bytes = if large_offset { 8 } else { 4 };
    if entry_count > stream.bytes_left()? / entry_bytes {
        return AvifError::bmff_parse_failed("invalid stco entry count");
    }
    sample_table.chunk_offsets = create_vec_exact(entry_count)?;
    for _ in 0..entry_count {
        let chunk_offset: u64 = if large_offset {
            // unsigned int(64) chunk_offset;
            stream.read_u64()?
        } else {
            // unsigned int(32) chunk_offset;
            stream.read_u32()? as u64
        };
        sample_table.chunk_offsets.try_push(chunk_offset)?;
    }
    Ok(())
}

fn parse_stsc(stream: &mut IStream, sample_table: &mut SampleTable) -> AvifResult<()> {
    // Section 8.7.4.2 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int(32) entry_count;
    let entry_count = usize_from_u32(stream.read_u32()?)?;
    if entry_count > stream.bytes_left()? / 12 {
        return AvifError::bmff_parse_failed("invalid stsc entry count");
    }
    sample_table.sample_to_chunk = create_vec_exact(entry_count)?;
    for i in 0..entry_count {
        let stsc = SampleToChunk {
            // unsigned int(32) first_chunk;
            first_chunk: stream.read_u32()?,
            // unsigned int(32) samples_per_chunk;
            samples_per_chunk: stream.read_u32()?,
            // unsigned int(32) sample_description_index;
            sample_description_index: stream.read_u32()?,
        };
        if i == 0 {
            if stsc.first_chunk != 1 {
                return AvifError::bmff_parse_failed("stsc does not begin with chunk 1.");
            }
        } else if stsc.first_chunk <= sample_table.sample_to_chunk.last().unwrap().first_chunk {
            return AvifError::bmff_parse_failed("stsc chunks are not strictly increasing.");
        }
        if stsc.sample_description_index == 0 {
            return AvifError::bmff_parse_failed(format!(
                "sample_description_index is {} in stsc chunk.",
                stsc.sample_description_index
            ));
        }
        sample_table.sample_to_chunk.try_push(stsc)?;
    }
    Ok(())
}

fn parse_stsz(stream: &mut IStream, sample_table: &mut SampleTable) -> AvifResult<()> {
    // Section 8.7.3.2.1 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int(32) sample_size;
    let sample_size = stream.read_u32()?;
    // unsigned int(32) sample_count;
    let sample_count = usize_from_u32(stream.read_u32()?)?;

    if sample_size > 0 {
        sample_table.sample_size = SampleSize::FixedSize(sample_size);
        return Ok(());
    }
    if sample_count > stream.bytes_left()? / 4 {
        return AvifError::bmff_parse_failed("invalid stsz sample count");
    }
    let mut sample_sizes: Vec<u32> = create_vec_exact(sample_count)?;
    for _ in 0..sample_count {
        // unsigned int(32) entry_size;
        sample_sizes.try_push(stream.read_u32()?)?;
    }
    sample_table.sample_size = SampleSize::Sizes(sample_sizes);
    Ok(())
}

fn parse_stss(stream: &mut IStream, sample_table: &mut SampleTable) -> AvifResult<()> {
    // Section 8.6.2.2 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int(32) entry_count;
    let entry_count = usize_from_u32(stream.read_u32()?)?;
    if entry_count > stream.bytes_left()? / 4 {
        return AvifError::bmff_parse_failed("invalid stss entry count");
    }
    sample_table.sync_samples = create_vec_exact(entry_count)?;
    for _ in 0..entry_count {
        // unsigned int(32) sample_number;
        sample_table.sync_samples.try_push(stream.read_u32()?)?;
    }
    Ok(())
}

fn parse_stts(stream: &mut IStream, sample_table: &mut SampleTable) -> AvifResult<()> {
    // Section 8.6.1.2.2 of ISO/IEC 14496-12.
    let (_version, _flags) = stream.read_and_enforce_version_and_flags(0)?;
    // unsigned int(32) entry_count;
    let entry_count = usize_from_u32(stream.read_u32()?)?;
    if entry_count > stream.bytes_left()? / 8 {
        return AvifError::bmff_parse_failed("invalid stts entry count");
    }
    let mut running_sample_count: Option<u32> = Some(0);
    for i in 0..entry_count {
        let stts = TimeToSample {
            // unsigned int(32) sample_count;
            sample_count: stream.read_u32()?,
            // unsigned int(32) sample_delta;
            sample_delta: stream.read_u32()?,
        };
        if stts.sample_count == 0 && i + 1 < entry_count {
            continue;
        }
        if let Some(prev) = sample_table.time_to_sample.last_mut() {
            if prev.sample_delta == stts.sample_delta {
                if let (Some(total), Some(combined_count)) = (
                    running_sample_count.and_then(|t| t.checked_add(stts.sample_count)),
                    prev.sample_count.checked_add(stts.sample_count),
                ) {
                    prev.sample_count = combined_count;
                    running_sample_count = Some(total);
                    continue;
                }
            }
        }
        running_sample_count = running_sample_count.and_then(|t| t.checked_add(stts.sample_count));
        sample_table.time_to_sample.try_push(stts)?;
    }
    Ok(())
}

fn parse_sample_entry(stream: &mut IStream, format: FourCC) -> AvifResult<SampleDescription> {
    // Section 8.5.2.2 of ISO/IEC 14496-12.
    let mut sample_entry = SampleDescription {
        format,
        ..SampleDescription::default()
    };
    // const unsigned int(8) reserved[6] = 0;
    if stream.read_u8()? != 0
        || stream.read_u8()? != 0
        || stream.read_u8()? != 0
        || stream.read_u8()? != 0
        || stream.read_u8()? != 0
        || stream.read_u8()? != 0
    {
        return AvifError::bmff_parse_failed("Invalid reserved bits in SampleEntry of stsd");
    }
    // unsigned int(16) data_reference_index;
    stream.skip(2)?;

    if sample_entry.is_supported_format() {
        // https://aomediacodec.github.io/av1-isobmff/v1.2.0.html#av1sampleentry-syntax:
        //   class AV1SampleEntry extends VisualSampleEntry('av01'){
        //     AV1CodecConfigurationBox config;
        //   }
        // https://aomediacodec.github.io/av1-isobmff/v1.2.0.html#av1codecconfigurationbox-syntax:
        //   class AV1CodecConfigurationBox extends Box('av1C'){
        //     AV1CodecConfigurationRecord av1Config;
        //   }

        // Section 12.1.3.2 of ISO/IEC 14496-12:
        //   class VisualSampleEntry(codingname) extends SampleEntry(codingname)

        // unsigned int(16) pre_defined = 0; ("Readers should expect any value")
        stream.skip(2)?;
        // const unsigned int(16) reserved = 0;
        if stream.read_u16()? != 0 {
            return AvifError::bmff_parse_failed(
                "Invalid reserved bits in VisualSampleEntry of stsd",
            );
        }
        // unsigned int(32) pre_defined[3] = 0;
        stream.skip(4 * 3)?;
        // unsigned int(16) width;
        stream.skip(2)?;
        // unsigned int(16) height;
        stream.skip(2)?;
        // template unsigned int(32) horizresolution = 0x00480000; // 72 dpi
        stream.skip_u32()?;
        // template unsigned int(32) vertresolution = 0x00480000; // 72 dpi
        stream.skip_u32()?;
        // const unsigned int(32) reserved = 0;
        if stream.read_u32()? != 0 {
            return AvifError::bmff_parse_failed(
                "Invalid reserved bits in VisualSampleEntry of stsd",
            );
        }
        // template unsigned int(16) frame_count;
        stream.skip(2)?;
        // bit(8) compressorname[32];
        stream.skip(32)?;
        // template unsigned int(16) depth = 0x0018;
        // Section 12.1.3.3 of ISO/IEC 14496-12 defines 0x0018 (colour), 0x0028 (greyscale), and
        // 0x0020 (with alpha); per Section 4.2.4, readers should keep parsing template fields
        // regardless of their value.
        stream.skip(2)?;
        // unsigned int(16) pre_defined = 0; ("Readers should expect any value")
        stream.skip(2)?;

        // other boxes from derived specifications
        // CleanApertureBox clap; // optional
        // PixelAspectRatioBox pasp; // optional

        // Now read any of 'av1C', 'clap', 'pasp' etc.
        sample_entry.properties = parse_ipco(
            &mut stream.sub_stream(&BoxSize::UntilEndOfStream)?,
            /*is_track=*/ true,
        )?;

        if !sample_entry
            .properties
            .iter()
            .any(|p| matches!(p, ItemProperty::CodecConfiguration(_)))
        {
            return AvifError::bmff_parse_failed(
                "AV1SampleEntry must contain an AV1CodecConfigurationRecord",
            );
        }
    }
    Ok(sample_entry)
}

fn parse_stsd(stream: &mut IStream, sample_table: &mut SampleTable) -> AvifResult<()> {
    // Section 8.5.2.2 of ISO/IEC 14496-12.
    let (version, _flags) = stream.read_version_and_flags()?;
    if version != 0 && version != 1 {
        // Section 8.5.2.3 of ISO/IEC 14496-12:
        //   version is set to zero. A version number of 1 shall be treated as a version of 0.
        return AvifError::bmff_parse_failed("stsd box version 0 or 1 expected.");
    }
    // unsigned int(32) entry_count;
    let entry_count = usize_from_u32(stream.read_u32()?)?;
    if entry_count > stream.bytes_left()? / 16 {
        return AvifError::bmff_parse_failed("invalid stsd entry count");
    }
    sample_table.sample_descriptions = create_vec_exact(entry_count)?;
    for _ in 0..entry_count {
        // aligned(8) abstract class SampleEntry (unsigned int(32) format) extends Box(format)
        let header = parse_header(stream, /*top_level=*/ false)?;
        let sample_entry =
            parse_sample_entry(&mut stream.sub_stream(&header.size)?, header.box_type)?;
        sample_table.sample_descriptions.try_push(sample_entry)?;
    }
    Ok(())
}

fn parse_stbl(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    // Section 8.5.1.2 of ISO/IEC 14496-12.
    if track.sample_table.is_some() {
        return AvifError::bmff_parse_failed("duplicate stbl for track.");
    }
    const STCO_BIT: u8 = 1 << 0;
    const CO64_BIT: u8 = 1 << 1;
    let mut sample_table = SampleTable::default();
    let mut boxes_seen: u8 = 0;
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let seen_bit = match &header.box_type.0 {
            b"stco" => Some(STCO_BIT),
            b"co64" => Some(CO64_BIT),
            b"stsc" => Some(1 << 2),
            b"stsz" => Some(1 << 3),
            b"stss" => Some(1 << 4),
            b"stts" => Some(1 << 5),
            b"stsd" => Some(1 << 6),
            _ => None,
        };
        if let Some(bit) = seen_bit {
            if boxes_seen & bit != 0 {
                return AvifError::bmff_parse_failed(format!(
                    "duplicate box in stbl: {}",
                    header.box_type
                ));
            }
            boxes_seen |= bit;
        }
        let mut sub_stream = stream.sub_stream(&header.size)?;
        match &header.box_type.0 {
            b"stco" => {
                if boxes_seen & CO64_BIT != 0 {
                    return AvifError::bmff_parse_failed(
                        "exactly one of co64 or stco is allowed in stbl",
                    );
                }
                parse_stco(&mut sub_stream, &mut sample_table, false)?;
            }
            b"co64" => {
                if boxes_seen & STCO_BIT != 0 {
                    return AvifError::bmff_parse_failed(
                        "exactly one of co64 or stco is allowed in stbl",
                    );
                }
                parse_stco(&mut sub_stream, &mut sample_table, true)?;
            }
            b"stsc" => parse_stsc(&mut sub_stream, &mut sample_table)?,
            b"stsz" => parse_stsz(&mut sub_stream, &mut sample_table)?,
            b"stss" => parse_stss(&mut sub_stream, &mut sample_table)?,
            b"stts" => parse_stts(&mut sub_stream, &mut sample_table)?,
            b"stsd" => parse_stsd(&mut sub_stream, &mut sample_table)?,
            _ => {}
        }
    }
    track.sample_table = Some(sample_table);
    Ok(())
}

fn parse_minf(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    // Section 8.4.4.2 of ISO/IEC 14496-12.
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        if header.box_type == b"stbl" {
            parse_stbl(&mut sub_stream, track)?;
        }
    }
    Ok(())
}

fn parse_mdia(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    // Section 8.4.1.2 of ISO/IEC 14496-12.
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        match &header.box_type.0 {
            b"mdhd" => parse_mdhd(&mut sub_stream, track)?,
            b"minf" => parse_minf(&mut sub_stream, track)?,
            b"hdlr" => track.handler_type = parse_hdlr(&mut sub_stream)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_tref(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    // Section 8.3.3.2 of ISO/IEC 14496-12.

    // TrackReferenceTypeBox [];
    while stream.has_bytes_left()? {
        // aligned(8) class TrackReferenceTypeBox (reference_type) extends Box(reference_type)
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        match &header.box_type.0 {
            b"auxl" => {
                // unsigned int(32) track_IDs[];
                // The number of track_IDs follows from the box size. A box holds at least one,
                // and trailing bytes that do not make up a whole track_ID are skipped. Section
                // 8.3.3.1 of ISO/IEC 14496-12 says each reference type shall occur at most once,
                // but that is not enforced for backward compatibility, so the track_IDs of all
                // 'auxl' boxes are kept.
                loop {
                    track.aux_for_id.try_push(sub_stream.read_u32()?)?;
                    if sub_stream.bytes_left()? < 4 {
                        break;
                    }
                }
            }
            b"prem" => {
                // unsigned int(32) track_IDs[];
                // ISO/IEC 14496-12 does not limit the number of track_IDs, but the decoder pairs a
                // color track with at most one alpha track, so a second target, in this box or in
                // another 'prem' box, would be ambiguous and is rejected.
                if track.prem_by_id.is_some() || sub_stream.bytes_left()? >= 8 {
                    return AvifError::bmff_parse_failed(
                        "more than one prem target was found for track",
                    );
                }
                track.prem_by_id = Some(sub_stream.read_u32()?);
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_elst(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    if track.elst_seen {
        return AvifError::bmff_parse_failed("more than one elst box was found for track");
    }
    track.elst_seen = true;

    // Section 8.6.6.2 of ISO/IEC 14496-12.
    let (version, flags) = stream.read_version_and_flags()?;

    // Section 8.6.6.3 of ISO/IEC 14496-12:
    //   flags - the following values are defined. The values of flags greater than 1 are reserved
    //     RepeatEdits 1
    if (flags & 1) == 0 {
        // The only EditList feature that we support is repetition count for animated images. So in
        // this case, we know that the repetition count is zero and we do not care about the rest
        // of this box.
        track.is_repeating = false;
        return Ok(());
    }
    track.is_repeating = true;

    // unsigned int(32) entry_count;
    let entry_count = stream.read_u32()?;
    if entry_count != 1 {
        return AvifError::bmff_parse_failed(format!("elst has entry_count ({entry_count}) != 1"));
    }

    if version == 1 {
        // unsigned int(64) segment_duration;
        track.segment_duration = stream.read_u64()?;
        // int(64) media_time;
        stream.skip(8)?;
    } else if version == 0 {
        // unsigned int(32) segment_duration;
        track.segment_duration = stream.read_u32()? as u64;
        // int(32) media_time;
        stream.skip(4)?;
    } else {
        return AvifError::bmff_parse_failed("unsupported version in elst");
    }
    // int(16) media_rate_integer;
    stream.skip(2)?;
    // int(16) media_rate_fraction;
    stream.skip(2)?;

    if track.segment_duration == 0 {
        return AvifError::bmff_parse_failed("invalid value for segment_duration (0)");
    }
    Ok(())
}

fn parse_edts(stream: &mut IStream, track: &mut Track) -> AvifResult<()> {
    if track.elst_seen {
        // This function always exits with track.elst_seen set to true. So it is sufficient to
        // check track.elst_seen to verify the uniqueness of the edts box.
        return AvifError::bmff_parse_failed("multiple edts boxes found for track.");
    }

    // Section 8.6.5.2 of ISO/IEC 14496-12.
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        if header.box_type == b"elst" {
            parse_elst(&mut sub_stream, track)?;
        }
    }

    if !track.elst_seen {
        return AvifError::bmff_parse_failed("elst box was not found in edts");
    }
    Ok(())
}

fn parse_trak(stream: &mut IStream) -> AvifResult<Track> {
    let mut track = Track::default();
    let mut tkhd_seen = false;
    // Section 8.3.1.2 of ISO/IEC 14496-12.
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        match &header.box_type.0 {
            b"tkhd" => {
                if tkhd_seen {
                    return AvifError::bmff_parse_failed("trak box contains multiple tkhd boxes");
                }
                parse_tkhd(&mut sub_stream, &mut track)?;
                tkhd_seen = true;
            }
            b"mdia" => parse_mdia(&mut sub_stream, &mut track)?,
            b"tref" => parse_tref(&mut sub_stream, &mut track)?,
            b"edts" => parse_edts(&mut sub_stream, &mut track)?,
            b"meta" => track.meta = Some(parse_meta(&mut sub_stream)?),
            _ => {}
        }
    }
    if !tkhd_seen {
        return AvifError::bmff_parse_failed("trak box did not contain a tkhd box");
    }
    Ok(track)
}

fn parse_moov(stream: &mut IStream) -> AvifResult<Vec<Track>> {
    let mut tracks: Vec<Track> = Vec::new();
    // Section 8.2.1.2 of ISO/IEC 14496-12.
    while stream.has_bytes_left()? {
        let header = parse_header(stream, /*top_level=*/ false)?;
        let mut sub_stream = stream.sub_stream(&header.size)?;
        if header.box_type == b"trak" {
            let track = parse_trak(&mut sub_stream)?;
            if track.is_video_handler() && (track.width == 0 || track.height == 0) {
                return AvifError::bmff_parse_failed("invalid track dimensions");
            }
            tracks.try_push(track)?;
        }
    }
    if tracks.is_empty() {
        return AvifError::bmff_parse_failed("moov box does not contain any tracks");
    }
    Ok(tracks)
}

pub(crate) fn parse(io: &mut GenericIO, strictness: &Strictness) -> AvifResult<AvifBoxes> {
    let mut ftyp: Option<FileTypeBox> = None;
    let mut meta: Option<MetaBox> = None;
    let mut seen_mini = false;
    let mut tracks: Option<Vec<Track>> = None;
    let mut seen_size_zero_box = false;
    let mut parse_offset: u64 = 0;
    loop {
        // Read just enough to get the longest possible valid box header (4+4+8+16 bytes).
        let header_data = io.read(parse_offset, 32)?;
        if header_data.is_empty() {
            // No error and size is 0. We have reached the end of the stream.
            break;
        }
        let mut header_stream = IStream::create(header_data);
        let header = parse_header(&mut header_stream, /*top_level=*/ true)?;
        parse_offset = parse_offset
            .checked_add(header_stream.offset as u64)
            .ok_or(AvifError::BmffParseFailed("invalid parse offset".into()))?;

        if ftyp.is_none()
            && matches!(
                &header.box_type.0,
                b"meta" | b"moov" | b"mini" | b"free" | b"skip" | b"mdat"
            )
        {
            // Section 7.3.4 of ISO/IEC 14496-12: ftyp must precede any variable-length box.
            return AvifError::bmff_parse_failed(format!(
                "expected ftyp box. found {}.",
                header.box_type,
            ));
        }

        // Read the rest of the box if necessary.
        match &header.box_type.0 {
            b"ftyp" | b"meta" | b"moov" | b"mini" => {
                let is_duplicate = match &header.box_type.0 {
                    b"ftyp" => ftyp.is_some(),
                    b"meta" | b"mini" => meta.is_some() || seen_mini,
                    b"moov" => tracks.is_some(),
                    _ => false,
                };
                if is_duplicate {
                    return AvifError::bmff_parse_failed(format!(
                        "duplicate or conflicting top-level {} box",
                        header.box_type,
                    ));
                }
                let box_data = match header.size {
                    BoxSize::UntilEndOfStream => io.read(parse_offset, usize::MAX)?,
                    BoxSize::FixedSize(size) => io.read_exact(parse_offset, size)?,
                };
                let mut box_stream = IStream::create(box_data);
                match &header.box_type.0 {
                    b"ftyp" => {
                        ftyp = Some(parse_ftyp(&mut box_stream)?);
                        if !ftyp.unwrap_ref().is_supported() {
                            return AvifError::invalid_ftyp();
                        }
                    }
                    b"meta" => meta = Some(parse_meta(&mut box_stream)?),
                    b"moov" => tracks = Some(parse_moov(&mut box_stream)?),
                    b"mini" => {
                        seen_mini = true;
                        // The MinimizedImageBox is mapped to a virtually
                        // reconstructed MetaBox.
                        let offset = parse_offset as usize;
                        meta = Some(parser::mini::parse_mini(
                            ftyp.unwrap_ref().major_brand,
                            ftyp.unwrap_ref().minor_version,
                            &mut box_stream,
                            offset,
                        )?);
                        if meta
                            .unwrap_ref()
                            .iinf
                            .iter()
                            .any(|i| i.item_type == b"tmap")
                        {
                            // Decoder::parse() requires the 'tmap' brand to
                            // be registered for the tone mapping derived
                            // image item to be parsed.
                            ftyp.unwrap_mut()
                                .compatible_brands
                                .try_push(FourCC(*b"tmap"))?;
                        }
                    }
                    _ => {} // Not reached.
                }
                let ftyp = ftyp.unwrap_ref();
                if (!ftyp.needs_mini() || seen_mini)
                    && (!ftyp.needs_meta() || meta.is_some())
                    && (!ftyp.needs_moov() || tracks.is_some())
                {
                    // Enough information has been parsed to consider parse a success.
                    break;
                }
            }
            _ => {}
        }
        if header.size == BoxSize::UntilEndOfStream {
            // There is no other box after this one because it goes till the end of the stream.
            seen_size_zero_box = true;
            break;
        }
        parse_offset = parse_offset
            .checked_add(header.size() as u64)
            .ok_or(AvifError::BmffParseFailed("invalid parse offset".into()))?;
    }
    if ftyp.is_none() {
        return if seen_size_zero_box {
            // A non-ftyp box with size 0 extends until the end of the file, so no ftyp box can
            // follow it.
            AvifError::bmff_parse_failed("missing ftyp box before end of stream")
        } else {
            AvifError::invalid_ftyp()
        };
    }
    let ftyp = ftyp.unwrap();
    if ftyp.needs_mini() && (ftyp.needs_meta() || ftyp.needs_moov()) {
        return AvifError::invalid_ftyp();
    }
    if (ftyp.needs_meta() && meta.is_none())
        || (ftyp.needs_moov()
            && tracks.is_none()
            && (strictness.hevc_brand_requires_moov() || !ftyp.needs_meta() || meta.is_none()))
        || (ftyp.needs_mini() && !seen_mini)
    {
        return if seen_size_zero_box {
            // A box with size 0 extends until the end of the file, so no required metadata box
            // (meta, moov, or mini) can follow it. Return BmffParseFailed rather than
            // TruncatedData so incremental decoders do not wait for more bytes.
            AvifError::bmff_parse_failed("missing metadata box before end of stream")
        } else {
            AvifError::truncated_data()
        };
    }
    Ok(AvifBoxes {
        ftyp,
        meta: meta.unwrap_or_default(),
        tracks: tracks.unwrap_or_default(),
    })
}

pub(crate) fn peek_compatible_file_type(data: &[u8]) -> AvifResult<bool> {
    let mut stream = IStream::create(data);
    let header = parse_header(&mut stream, /*top_level=*/ true)?;
    if header.box_type != b"ftyp" {
        // Section 6.3.4 of ISO/IEC 14496-12:
        //   The FileTypeBox shall occur before any variable-length box.
        //   Only a fixed-size box such as a file signature, if required, may precede it.
        return Ok(false);
    }
    let header_size = match header.size {
        BoxSize::FixedSize(size) => size,
        // The 'ftyp' box goes on till the end of the file. Either there is no brand requiring
        // anything in the file but a FileTypebox (so not AVIF), or it is invalid.
        BoxSize::UntilEndOfStream => return Ok(false),
    };
    let ftyp = if header_size > stream.bytes_left()? {
        let mut header_stream = stream.sub_stream(&BoxSize::FixedSize(stream.bytes_left()?))?;
        parse_truncated_ftyp(&mut header_stream)?
    } else {
        let mut header_stream = stream.sub_stream(&header.size)?;
        parse_ftyp(&mut header_stream)?
    };
    Ok(ftyp.is_supported())
}

pub(crate) fn parse_tmap(stream: &mut IStream) -> AvifResult<GainMapMetadata> {
    // Experimental, not yet specified.

    // unsigned int(8) version = 0;
    let version = stream.read_u8()?;
    if version != 0 {
        return AvifError::not_implemented();
    }
    // unsigned int(16) minimum_version;
    let minimum_version = stream.read_u16()?;
    let supported_version = 0;
    if minimum_version > supported_version {
        return AvifError::not_implemented();
    }
    // unsigned int(16) writer_version;
    let writer_version = stream.read_u16()?;

    let mut metadata = GainMapMetadata::default();
    // unsigned int(1) is_multichannel;
    let is_multichannel = stream.read_bool()?;
    let channel_count = if is_multichannel { 3 } else { 1 };
    // unsigned int(1) use_base_colour_space;
    metadata.use_base_color_space = stream.read_bool()?;
    // unsigned int(6) reserved;
    stream.skip_bits(6)?;

    // unsigned int(32) base_hdr_headroom_numerator;
    // unsigned int(32) base_hdr_headroom_denominator;
    metadata.base_hdr_headroom = stream.read_ufraction()?;
    // unsigned int(32) alternate_hdr_headroom_numerator;
    // unsigned int(32) alternate_hdr_headroom_denominator;
    metadata.alternate_hdr_headroom = stream.read_ufraction()?;
    for i in 0..channel_count {
        // int(32) gain_map_min_numerator;
        // unsigned int(32) gain_map_min_denominator
        metadata.min[i] = stream.read_fraction()?;
        // int(32) gain_map_max_numerator;
        // unsigned int(32) gain_map_max_denominator;
        metadata.max[i] = stream.read_fraction()?;
        // unsigned int(32) gamma_numerator;
        // unsigned int(32) gamma_denominator;
        metadata.gamma[i] = stream.read_ufraction()?;
        // int(32) base_offset_numerator;
        // unsigned int(32) base_offset_denominator;
        metadata.base_offset[i] = stream.read_fraction()?;
        // int(32) alternate_offset_numerator;
        // unsigned int(32) alternate_offset_denominator;
        metadata.alternate_offset[i] = stream.read_fraction()?;
    }

    // Fill the remaining values by copying those from the first channel.
    for i in channel_count..3 {
        metadata.min[i] = metadata.min[0];
        metadata.max[i] = metadata.max[0];
        metadata.gamma[i] = metadata.gamma[0];
        metadata.base_offset[i] = metadata.base_offset[0];
        metadata.alternate_offset[i] = metadata.alternate_offset[0];
    }
    if writer_version <= supported_version && stream.has_bytes_left()? {
        return AvifError::invalid_tone_mapped_image("invalid trailing bytes in tmap box");
    }
    if metadata.is_valid().is_err() {
        return AvifError::invalid_tone_mapped_image("invalid gain map metadata in tmap box");
    }
    Ok(metadata)
}

pub(crate) fn parse_sato(stream: &mut IStream, num_inputs: usize) -> AvifResult<SampleTransform> {
    // Section 6.6.2.6.2 of ISO/IEC 23008-12.
    // unsigned int(2) version = 0;
    let version = stream.read_bits(2)?;
    if version != 0 {
        return AvifError::not_implemented();
    }
    // unsigned int(4) reserved;
    let _reserved = stream.read_bits(4)?;
    // unsigned int(2) bit_depth; // Enum signaling signed 8, 16, 32 or 64-bit.
    let bit_depth = 1 << (stream.read_bits(2)? + 3);
    let bytes = bit_depth / 8;

    // unsigned int(8) token_count;
    let token_count = stream.read_u8()?;
    let mut tokens = create_vec_exact(usize_from_u8(token_count)?)?;
    for _i in 0..token_count {
        let token = stream.read_u8()?;
        let sato_token = match token {
            0 => {
                let constant = match bytes {
                    1 => stream.read_i8()? as i64,
                    2 => stream.read_i16()? as i64,
                    4 => stream.read_i32()? as i64,
                    8 => stream.read_i64()?,
                    _ => unreachable!(),
                };
                SampleTransformToken::Constant(constant)
            }
            1..=32 => {
                let source_item_idx = usize_from_u8(token - 1)?;
                if source_item_idx >= num_inputs {
                    return AvifError::invalid_image_grid("invalid item reference in sato");
                }
                SampleTransformToken::ImageItem(source_item_idx)
            }
            64 => SampleTransformToken::UnaryOp(SampleTransformUnaryOp::Negation),
            65 => SampleTransformToken::UnaryOp(SampleTransformUnaryOp::Absolute),
            66 => SampleTransformToken::UnaryOp(SampleTransformUnaryOp::Not),
            67 => SampleTransformToken::UnaryOp(SampleTransformUnaryOp::Bsr),
            128 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Sum),
            129 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Difference),
            130 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Product),
            131 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Quotient),
            132 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::And),
            133 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Or),
            134 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Xor),
            135 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Pow),
            136 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Min),
            137 => SampleTransformToken::BinaryOp(SampleTransformBinaryOp::Max),
            // Section 6.6.2.6.3: ignore a 'sato' item containing a reserved token value.
            _ => return AvifError::not_implemented(),
        };
        tokens.try_push(sato_token)?;
    }

    if stream.has_bytes_left()? {
        return AvifError::invalid_image_grid("found unknown extra bytes in the sato box");
    }

    SampleTransform::create_from(bit_depth, num_inputs, tokens)
}

#[cfg(test)]
mod tests {
    use crate::internal_utils::create_vec_exact;
    use crate::internal_utils::stream::IStream;
    use crate::internal_utils::VecExtension;
    use crate::parser::mp4box;
    use crate::AvifError;
    use crate::AvifResult;

    #[test]
    fn peek_compatible_file_type() -> AvifResult<()> {
        let buf = [
            0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70, //
            0x61, 0x76, 0x69, 0x66, 0x00, 0x00, 0x00, 0x00, //
            0x61, 0x76, 0x69, 0x66, 0x6d, 0x69, 0x66, 0x31, //
            0x6d, 0x69, 0x61, 0x66, 0x4d, 0x41, 0x31, 0x41, //
            0x00, 0x00, 0x00, 0xf2, 0x6d, 0x65, 0x74, 0x61, //
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x28, //
        ];
        // Peeking should succeed starting from byte length 12. Since that is the end offset of the
        // first valid AVIF brand.
        let min_required_bytes = 12;
        for i in 0..buf.len() {
            let res = mp4box::peek_compatible_file_type(&buf[..i]);
            if i < min_required_bytes {
                // Not enough bytes. The return should either be an error or false.
                assert!(res.is_err() || !res.unwrap());
            } else {
                assert!(res?);
            }
        }
        Ok(())
    }

    #[test]
    fn parse_sato_reserved_tokens() {
        for reserved_token in [33u8, 63, 68, 127, 138, 255] {
            // version=0, reserved=0, bit_depth=2 (32-bit), token_count=1.
            let payload = [0x02, 1, reserved_token];
            assert!(
                matches!(
                    mp4box::parse_sato(&mut IStream::create(&payload), 1),
                    Err(AvifError::NotImplemented)
                ),
                "token={reserved_token}"
            );
        }
        // Out-of-range input item references (1..=32) remain invalid.
        let bad_input = [0x02, 1, 2];
        assert!(matches!(
            mp4box::parse_sato(&mut IStream::create(&bad_input), 1),
            Err(AvifError::InvalidImageGrid(_))
        ));
    }

    // Returns the payload of a tone mapping derived image item with valid single-channel gain map
    // metadata.
    fn valid_tmap_payload() -> Vec<u8> {
        let mut payload = vec![
            0, // unsigned int(8) version = 0;
            0, 0, // unsigned int(16) minimum_version;
            0, 0, // unsigned int(16) writer_version;
            0, // is_multichannel, use_base_colour_space, reserved
        ];
        for (numerator, denominator) in [
            (0u32, 1u32), // base_hdr_headroom
            (1, 1),       // alternate_hdr_headroom
            (0, 1),       // gain_map_min
            (1, 1),       // gain_map_max
            (1, 1),       // gamma
            (1, 64),      // base_offset
            (1, 64),      // alternate_offset
        ] {
            payload.extend_from_slice(&numerator.to_be_bytes());
            payload.extend_from_slice(&denominator.to_be_bytes());
        }
        payload
    }

    #[test]
    fn parse_tmap_invalid_metadata() -> AvifResult<()> {
        let payload = valid_tmap_payload();
        mp4box::parse_tmap(&mut IStream::create(&payload))?;

        // Byte offsets of some fields in valid_tmap_payload().
        const GAIN_MAP_MAX_NUMERATOR: usize = 6 + 3 * 8;
        const GAMMA_NUMERATOR: usize = 6 + 4 * 8;
        const GAMMA_DENOMINATOR: usize = GAMMA_NUMERATOR + 4;
        for (offset, value) in [
            (GAIN_MAP_MAX_NUMERATOR, -1i32 as u32), // max is less than min
            (GAMMA_NUMERATOR, 0),                   // gamma is 0
            (GAMMA_DENOMINATOR, 0),                 // denominator is 0
        ] {
            let mut payload = valid_tmap_payload();
            payload[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
            let result = mp4box::parse_tmap(&mut IStream::create(&payload));
            assert!(
                matches!(result, Err(AvifError::InvalidToneMappedImage(_))),
                "{result:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn parse_ipma_inflated_entry_count() -> AvifResult<()> {
        for (version, entry_count, trailing_bytes) in [
            (0u8, 1u32, 2usize),
            (0, 2, 5),
            (0, u32::from(u16::MAX) + 1, (usize::from(u16::MAX) + 1) * 3),
            (1, 1, 4),
            (1, 2, 9),
            (1, u32::MAX, 8),
        ] {
            let mut payload = create_vec_exact(8 + trailing_bytes)?;
            payload.try_extend_from_slice(&[version, 0, 0, 0])?;
            payload.try_extend_from_slice(&entry_count.to_be_bytes())?;
            for _ in 0..trailing_bytes {
                payload.try_push(0)?;
            }
            let mut ipma = Vec::new();
            let result = mp4box::parse_ipma(&mut IStream::create(&payload), &mut ipma);
            assert!(
                matches!(result, Err(AvifError::BmffParseFailed(_))),
                "version={version} entry_count={entry_count}: {result:?}"
            );
            assert_eq!(ipma.capacity(), 0);
        }
        Ok(())
    }

    #[test]
    fn parse_iprp_rejects_duplicate_ipma_version_and_flags() -> AvifResult<()> {
        let empty_entries = [0u8; 4]; // entry_count = 0
        let mut valid = make_box(b"ipco", &[]);
        for (version, flags) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            valid.extend_from_slice(&make_full_box(b"ipma", version, flags, &empty_entries));
        }
        assert!(mp4box::parse_iprp(&mut IStream::create(&valid)).is_ok());

        for (version, flags) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut dup = make_box(b"ipco", &[]);
            dup.extend_from_slice(&make_full_box(b"ipma", version, flags, &empty_entries));
            dup.extend_from_slice(&make_full_box(b"ipma", version, flags, &empty_entries));
            assert!(
                matches!(
                    mp4box::parse_iprp(&mut IStream::create(&dup)),
                    Err(AvifError::BmffParseFailed(_))
                ),
                "version={version} flags={flags}"
            );
        }

        let mut too_many = valid;
        too_many.extend_from_slice(&make_full_box(b"ipma", 0, 2, &empty_entries));
        assert!(matches!(
            mp4box::parse_iprp(&mut IStream::create(&too_many)),
            Err(AvifError::BmffParseFailed(_))
        ));
        Ok(())
    }

    fn make_box(box_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let size = u32::try_from(8 + payload.len()).unwrap();
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(box_type);
        out.extend_from_slice(payload);
        out
    }

    fn make_full_box(box_type: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
        let mut full_payload = Vec::with_capacity(4 + payload.len());
        let vf = ((version as u32) << 24) | (flags & 0x00ff_ffff);
        full_payload.extend_from_slice(&vf.to_be_bytes());
        full_payload.extend_from_slice(payload);
        make_box(box_type, &full_payload)
    }

    fn valid_pict_hdlr_box() -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
        payload.extend_from_slice(b"pict"); // handler_type
        payload.extend_from_slice(&[0u8; 12]); // reserved
        payload.push(0); // name (empty C-string)
        make_full_box(b"hdlr", 0, 0, &payload)
    }

    #[test]
    fn parse_meta_duplicate_boxes() -> AvifResult<()> {
        let child_boxes: [(&str, Vec<u8>); 8] = [
            ("hdlr", valid_pict_hdlr_box()),
            ("iloc", make_full_box(b"iloc", 0, 0, &[0, 0, 0, 0])),
            ("pitm", make_full_box(b"pitm", 0, 0, &[0, 1])),
            ("iprp", make_box(b"iprp", &make_box(b"ipco", &[]))),
            ("iinf", make_full_box(b"iinf", 0, 0, &[0, 0])),
            ("iref", make_full_box(b"iref", 0, 0, &[])),
            ("idat", make_box(b"idat", &[0])),
            ("grpl", make_box(b"grpl", &[])),
        ];

        // A meta box containing one of each tracked box (except hdlr once) and repeated unknown
        // boxes must succeed.
        let mut valid_meta = vec![0, 0, 0, 0]; // version + flags for meta
        valid_meta.extend_from_slice(&child_boxes[0].1);
        valid_meta.extend_from_slice(&make_box(b"free", &[]));
        valid_meta.extend_from_slice(&make_box(b"free", &[]));
        for (_, box_bytes) in &child_boxes[1..] {
            valid_meta.extend_from_slice(box_bytes);
        }
        mp4box::parse_meta(&mut IStream::create(&valid_meta))?;

        // Duplicating any of the 8 tracked boxes must fail.
        for (name, dup_box) in &child_boxes {
            let mut dup_meta = vec![0, 0, 0, 0];
            dup_meta.extend_from_slice(&child_boxes[0].1);
            if *name != "hdlr" {
                dup_meta.extend_from_slice(dup_box);
            }
            dup_meta.extend_from_slice(dup_box);
            let res = mp4box::parse_meta(&mut IStream::create(&dup_meta));
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "expected duplicate {name} to fail, got {res:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn parse_rejects_duplicate_and_misordered_top_level_boxes() {
        use crate::decoder::{GenericIO, Strictness};
        use crate::internal_utils::io::DecoderMemoryIO;

        let parse_bytes = |boxes: &[&[u8]]| {
            let mut data = Vec::new();
            for b in boxes {
                data.extend_from_slice(b);
            }
            let mut io: GenericIO = Box::new(DecoderMemoryIO { data });
            mp4box::parse(&mut io, &Strictness::All)
        };

        let ftyp = make_box(b"ftyp", b"avis\0\0\0\0avifavis");
        let meta = make_full_box(b"meta", 0, 0, &valid_pict_hdlr_box());
        let mut tkhd_payload = [0u8; 80];
        tkhd_payload[11] = 1; // track_ID = 1
        let tkhd = make_full_box(b"tkhd", 0, 1, &tkhd_payload);
        let moov = make_box(b"moov", &make_box(b"trak", &tkhd));
        let mini = make_box(b"mini", &[]);
        let free = make_box(b"free", &[]);
        let skip = make_box(b"skip", &[]);
        let mdat = make_box(b"mdat", &[]);

        let ok = parse_bytes(&[&ftyp, &free, &meta, &moov]);
        assert!(ok.is_ok(), "expected valid file, got {ok:?}");

        for (label, boxes) in [
            ("dup ftyp", vec![&ftyp[..], &ftyp, &meta, &moov]),
            ("dup meta", vec![&ftyp[..], &meta, &meta, &moov]),
            ("dup moov", vec![&ftyp[..], &moov, &moov, &meta]),
            ("meta then mini", vec![&ftyp[..], &meta, &mini, &moov]),
            ("free before ftyp", vec![&free[..], &ftyp, &meta, &moov]),
            ("skip before ftyp", vec![&skip[..], &ftyp, &meta, &moov]),
            ("mdat before ftyp", vec![&mdat[..], &ftyp, &meta, &moov]),
        ] {
            let res = parse_bytes(&boxes);
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "{label}: expected BmffParseFailed, got {res:?}"
            );
        }
    }

    #[test]
    fn parse_stbl_duplicate_boxes() -> AvifResult<()> {
        use crate::decoder::track::Track;

        let stco = make_full_box(b"stco", 0, 0, &[0, 0, 0, 0]);
        let co64 = make_full_box(b"co64", 0, 0, &[0, 0, 0, 0]);
        let stsc = make_full_box(b"stsc", 0, 0, &[0, 0, 0, 0]);
        let stsz = make_full_box(b"stsz", 0, 0, &[0; 8]);
        let stss = make_full_box(b"stss", 0, 0, &[0, 0, 0, 0]);
        let stts = make_full_box(b"stts", 0, 0, &[0, 0, 0, 0]);
        let stsd = make_full_box(b"stsd", 0, 0, &[0, 0, 0, 0]);

        // All non-conflicting stbl boxes + repeated unknown boxes must succeed.
        let mut valid_stbl = Vec::new();
        valid_stbl.extend_from_slice(&make_box(b"free", &[]));
        valid_stbl.extend_from_slice(&make_box(b"free", &[]));
        for b in [&stco, &stsc, &stsz, &stss, &stts, &stsd] {
            valid_stbl.extend_from_slice(b);
        }
        let mut track = Track::default();
        mp4box::parse_stbl(&mut IStream::create(&valid_stbl), &mut track)?;
        assert!(track.sample_table.is_some());

        // Duplicating any of the 7 tracked boxes must fail.
        for (name, b) in [
            ("stco", &stco),
            ("co64", &co64),
            ("stsc", &stsc),
            ("stsz", &stsz),
            ("stss", &stss),
            ("stts", &stts),
            ("stsd", &stsd),
        ] {
            let mut dup = Vec::new();
            dup.extend_from_slice(b);
            dup.extend_from_slice(b);
            let res = mp4box::parse_stbl(&mut IStream::create(&dup), &mut Track::default());
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "expected duplicate {name} to fail, got {res:?}"
            );
        }

        // stco and co64 are mutually exclusive in both orders.
        for (order, first, second) in [
            ("stco then co64", &stco, &co64),
            ("co64 then stco", &co64, &stco),
        ] {
            let mut mixed = Vec::new();
            mixed.extend_from_slice(first);
            mixed.extend_from_slice(second);
            let res = mp4box::parse_stbl(&mut IStream::create(&mixed), &mut Track::default());
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "expected {order} to fail, got {res:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn skip_c_string_rejects_unterminated_strings_in_boxes() {
        // hdlr missing NUL terminator (both empty and non-empty name).
        for trailing in [&[][..], b"pict_name"] {
            let mut hdlr = Vec::new();
            hdlr.extend_from_slice(&[0u8; 4]); // version + flags
            hdlr.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
            hdlr.extend_from_slice(b"pict"); // handler_type
            hdlr.extend_from_slice(&[0u8; 12]); // reserved
            hdlr.extend_from_slice(trailing);
            assert!(matches!(
                mp4box::parse_hdlr(&mut IStream::create(&hdlr)),
                Err(AvifError::BmffParseFailed(_))
            ));
        }

        // infe v2 missing NUL terminator on item_name.
        for trailing in [&[][..], b"item"] {
            let mut infe = Vec::new();
            infe.extend_from_slice(&[2, 0, 0, 0]); // version=2, flags=0
            infe.extend_from_slice(&1u16.to_be_bytes()); // item_id=1
            infe.extend_from_slice(&0u16.to_be_bytes()); // item_protection_index
            infe.extend_from_slice(b"av01"); // item_type
            infe.extend_from_slice(trailing);
            assert!(matches!(
                mp4box::parse_infe(&mut IStream::create(&infe)),
                Err(AvifError::BmffParseFailed(_))
            ));
        }

        // pixi with flags=1, channel_label_flag=1, and valid vs unterminated channel_label.
        let pixi_prefix = [
            0, 0, 0, 1, // version=0, flags=1
            1, // num_channels=1
            8, // bits_per_channel=8
            // channel_idc(3b)=0, reserved(1b)=0, format(2b)=0, subsampling(1b)=0, label(1b)=1
            0x01,
        ];
        let mut valid_pixi = pixi_prefix.to_vec();
        valid_pixi.extend_from_slice(b"Y\0");
        assert!(mp4box::parse_pixi(&mut IStream::create(&valid_pixi)).is_ok());

        for trailing in [&[][..], b"Y"] {
            let mut bad_pixi = pixi_prefix.to_vec();
            bad_pixi.extend_from_slice(trailing);
            assert!(matches!(
                mp4box::parse_pixi(&mut IStream::create(&bad_pixi)),
                Err(AvifError::BmffParseFailed(_))
            ));
        }
    }

    #[test]
    fn parse_pixi_subsampling_location_and_alpha_count() -> AvifResult<()> {
        for subsampling_type in 0u8..=2 {
            for subsampling_location in 0u8..=6 {
                let payload = [
                    0,
                    0,
                    0,
                    1, // version=0, px_flags=1
                    1, // num_channels=1
                    8, // bits_per_channel=8
                    // channel_idc=2, reserved=0, component_format=0, subsampling_flag=1, label=0
                    (2 << 5) | 0b10,
                    (subsampling_type << 4) | subsampling_location,
                ];
                let res = mp4box::parse_pixi(&mut IStream::create(&payload));
                let expected = match (subsampling_type, subsampling_location) {
                    (0, 0..=5) | (1, 0 | 2 | 4) | (2, 2) => {
                        Some(crate::ChromaSamplePosition::Colocated)
                    }
                    (2, 0) => Some(crate::ChromaSamplePosition::Vertical),
                    (1, 1 | 3 | 5) | (2, 1 | 3 | 4 | 5) => {
                        Some(crate::ChromaSamplePosition::Unknown)
                    }
                    _ => None,
                };
                match expected {
                    Some(expected_pos) => {
                        let mp4box::ItemProperty::PixelInformation(pixi) = res? else {
                            panic!("expected PixelInformation");
                        };
                        assert_eq!(pixi.planes[0].subsampling_location, Some(expected_pos));
                    }
                    None => assert!(
                        matches!(res, Err(AvifError::NotImplemented)),
                        "type={subsampling_type} loc={subsampling_location}: {res:?}"
                    ),
                }
            }
        }

        // bits_per_channel shall not be 0.
        for zero_depth in [&[0, 0, 0, 0, 1, 0][..], &[0, 0, 0, 0, 2, 8, 0][..]] {
            assert!(matches!(
                mp4box::parse_pixi(&mut IStream::create(zero_depth)),
                Err(AvifError::BmffParseFailed(_))
            ));
        }

        // channel_idc values 0 and 1 may repeat; values 2..=7 shall appear at most once.
        let one_alpha = [0, 0, 0, 1, 2, 8, 8, 2 << 5, 5 << 5];
        assert!(mp4box::parse_pixi(&mut IStream::create(&one_alpha)).is_ok());
        for channel_idc in 0u8..=7 {
            let dup = [0, 0, 0, 1, 2, 8, 8, channel_idc << 5, channel_idc << 5];
            let res = mp4box::parse_pixi(&mut IStream::create(&dup));
            if channel_idc <= 1 {
                assert!(res.is_ok(), "channel_idc={channel_idc}: {res:?}");
            } else {
                assert!(
                    matches!(res, Err(AvifError::BmffParseFailed(_))),
                    "channel_idc={channel_idc}: {res:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn parse_pixi_component_format() {
        for depth in [8u8, 16] {
            for component_format in 0u8..=3 {
                let payload = [
                    0,
                    0,
                    0,
                    1,     // version=0, px_flags=1
                    1,     // num_channels=1
                    depth, // bits_per_channel
                    (2 << 5) | (component_format << 2),
                ];
                let res = mp4box::parse_pixi(&mut IStream::create(&payload));
                if component_format == 0 {
                    assert!(
                        res.is_ok(),
                        "depth={depth}, component_format={component_format}: {res:?}"
                    );
                } else {
                    assert!(
                        matches!(res, Err(AvifError::NotImplemented)),
                        "depth={depth}, component_format={component_format}: {res:?}"
                    );
                }
            }
        }
        #[cfg(feature = "satofloat")]
        for component_format in 0u8..=3 {
            let payload = [0, 0, 0, 1, 1, 32, (2 << 5) | (component_format << 2)];
            let res = mp4box::parse_pixi(&mut IStream::create(&payload));
            if component_format == 1 {
                assert!(res.is_ok(), "component_format={component_format}: {res:?}");
            } else {
                assert!(
                    matches!(res, Err(AvifError::NotImplemented)),
                    "component_format={component_format}: {res:?}"
                );
            }
        }
    }

    #[test]
    fn parse_iloc_inflated_counts() -> AvifResult<()> {
        // Inflated item_count across versions 0, 1, 2 with minimal trailing bytes.
        for (version, item_count) in [
            (0u8, u32::from(u16::MAX)),
            (1, u32::from(u16::MAX)),
            (2, u32::MAX),
        ] {
            let mut payload = Vec::new();
            payload.extend_from_slice(&[version, 0, 0, 0]);
            // offset_size=4, length_size=4, base_offset_size=0, index_size=0
            payload.extend_from_slice(&[0x44, 0x00]);
            if version < 2 {
                payload.extend_from_slice(&(item_count as u16).to_be_bytes());
            } else {
                payload.extend_from_slice(&item_count.to_be_bytes());
            }
            payload.extend_from_slice(&[0, 0, 0, 1]);
            let res = mp4box::parse_iloc(&mut IStream::create(&payload));
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "version={version} item_count={item_count}: {res:?}"
            );
        }

        // Inflated extent_count with min_extent_bytes > 0 (offset_size=4, length_size=4).
        let mut payload = Vec::new();
        payload.extend_from_slice(&[0u8, 0, 0, 0]); // version=0, flags=0
        payload.extend_from_slice(&[0x44, 0x00]); // offset_size=4, length_size=4
        payload.extend_from_slice(&1u16.to_be_bytes()); // item_count=1
        payload.extend_from_slice(&1u16.to_be_bytes()); // item_ID=1
        payload.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index=0
        payload.extend_from_slice(&u16::MAX.to_be_bytes()); // extent_count=65535
        payload.extend_from_slice(&[0u8; 4]); // truncated extent
        assert!(matches!(
            mp4box::parse_iloc(&mut IStream::create(&payload)),
            Err(AvifError::BmffParseFailed(_))
        ));

        // min_extent_bytes == 0 (all sizes 0) allows at most 1 extent and must not divide by zero.
        let mut zero_sizes = Vec::new();
        zero_sizes.extend_from_slice(&[0u8, 0, 0, 0]);
        zero_sizes.extend_from_slice(&[0x00, 0x00]);
        zero_sizes.extend_from_slice(&1u16.to_be_bytes());
        zero_sizes.extend_from_slice(&1u16.to_be_bytes());
        zero_sizes.extend_from_slice(&0u16.to_be_bytes());
        zero_sizes.extend_from_slice(&1u16.to_be_bytes());
        let iloc = mp4box::parse_iloc(&mut IStream::create(&zero_sizes))?;
        assert_eq!(iloc.items.len(), 1);
        assert_eq!(iloc.items[0].extents.len(), 1);
        Ok(())
    }

    #[test]
    fn parse_iloc_zero_extent_size_rejected() -> AvifResult<()> {
        // Regression test for b/597754792: when offset_size == 0, length_size == 0, and
        // index_size == 0 (min_extent_bytes == 0), extent_count > 1 must be rejected rather than
        // looping and pushing unbounded zero-byte extents without reading stream bytes.
        for extent_count in [0u16, 1] {
            let mut valid = Vec::new();
            valid.extend_from_slice(&[0u8, 0, 0, 0]); // version=0, flags=0
            valid.extend_from_slice(&[0x00, 0x00]); // all sizes 0
            valid.extend_from_slice(&1u16.to_be_bytes()); // item_count=1
            valid.extend_from_slice(&1u16.to_be_bytes()); // item_ID=1
            valid.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index=0
            valid.extend_from_slice(&extent_count.to_be_bytes());
            let iloc = mp4box::parse_iloc(&mut IStream::create(&valid))?;
            assert_eq!(iloc.items.len(), 1);
            assert_eq!(iloc.items[0].extents.len(), usize::from(extent_count));
        }

        for (version, sizes_byte1, base_offset_size, extent_count) in [
            (0u8, 0x00u8, 0usize, 2u16),
            (0, 0x00, 0, 3),
            (0, 0x00, 0, u16::MAX),
            // v0 ignores the lower nibble (index_size stays 0) and excludes base_offset_size from
            // min_extent_bytes.
            (0, 0x04, 0, 2),
            (0, 0x40, 4, 2),
            (1, 0x00, 0, 2),
            (1, 0x00, 0, u16::MAX),
            (2, 0x00, 0, 2),
            (2, 0x00, 0, u16::MAX),
        ] {
            let mut payload = Vec::new();
            payload.extend_from_slice(&[version, 0, 0, 0]);
            // offset_size=0, length_size=0, and sizes_byte1 encodes base_offset_size/index_size.
            payload.extend_from_slice(&[0x00, sizes_byte1]);
            if version < 2 {
                payload.extend_from_slice(&1u16.to_be_bytes()); // item_count=1
                payload.extend_from_slice(&1u16.to_be_bytes()); // item_ID=1
            } else {
                payload.extend_from_slice(&1u32.to_be_bytes()); // item_count=1
                payload.extend_from_slice(&1u32.to_be_bytes()); // item_ID=1
            }
            if version == 1 || version == 2 {
                payload.extend_from_slice(&0u16.to_be_bytes()); // reserved=0, construction_method=0
            }
            payload.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index=0
            payload.extend(std::iter::repeat_n(0u8, base_offset_size));
            payload.extend_from_slice(&extent_count.to_be_bytes());
            assert!(
                matches!(
                    mp4box::parse_iloc(&mut IStream::create(&payload)),
                    Err(AvifError::BmffParseFailed(_))
                ),
                "version={version} sizes_byte1={sizes_byte1:#x} extent_count={extent_count} should fail"
            );
        }

        // Multi-item amplification bomb (1,000 items x 65,535 zero-byte extents) must fail cleanly.
        let mut bomb = Vec::new();
        bomb.extend_from_slice(&[0u8, 0, 0, 0]);
        bomb.extend_from_slice(&[0x00, 0x00]);
        bomb.extend_from_slice(&1000u16.to_be_bytes());
        for item_id in 1..=1000u16 {
            bomb.extend_from_slice(&item_id.to_be_bytes());
            bomb.extend_from_slice(&0u16.to_be_bytes());
            bomb.extend_from_slice(&u16::MAX.to_be_bytes());
        }
        assert!(matches!(
            mp4box::parse_iloc(&mut IStream::create(&bomb)),
            Err(AvifError::BmffParseFailed(_))
        ));
        Ok(())
    }

    #[test]
    fn parse_iref_inflated_counts_and_multiple_subboxes() -> AvifResult<()> {
        for version in [0u8, 1u8] {
            let mut sub_payload = Vec::new();
            if version == 0 {
                sub_payload.extend_from_slice(&1u16.to_be_bytes()); // from_item_id
            } else {
                sub_payload.extend_from_slice(&1u32.to_be_bytes()); // from_item_id
            }
            sub_payload.extend_from_slice(&u16::MAX.to_be_bytes()); // reference_count
            sub_payload.extend_from_slice(&[0, 2, 0]); // pass first v0 ID or truncate v1 ID

            let mut iref_payload = vec![version, 0, 0, 0];
            iref_payload.extend_from_slice(&make_box(b"dimg", &sub_payload));
            assert!(matches!(
                mp4box::parse_iref(&mut IStream::create(&iref_payload)),
                Err(AvifError::BmffParseFailed(_))
            ));
        }

        // Multiple iref sub-boxes succeed and preserve ordering/indices.
        let mut iref_payload = vec![0u8, 0, 0, 0];
        for (box_type, from_id, to_ids) in [
            (b"dimg", 1u16, &[2u16, 3u16][..]),
            (b"thmb", 4u16, &[1u16][..]),
            (b"auxl", 5u16, &[1u16][..]),
        ] {
            let mut sub = Vec::new();
            sub.extend_from_slice(&from_id.to_be_bytes());
            sub.extend_from_slice(&(to_ids.len() as u16).to_be_bytes());
            for to_id in to_ids {
                sub.extend_from_slice(&to_id.to_be_bytes());
            }
            iref_payload.extend_from_slice(&make_box(box_type, &sub));
        }
        let refs = mp4box::parse_iref(&mut IStream::create(&iref_payload))?;
        assert_eq!(refs.len(), 4);
        assert_eq!(refs[0].from_item_id, 1);
        assert_eq!(refs[0].to_item_id, 2);
        assert_eq!(refs[1].to_item_id, 3);
        assert_eq!(refs[1].index, 1);
        assert_eq!(refs[2].reference_type, b"thmb");
        assert_eq!(refs[3].reference_type, b"auxl");
        Ok(())
    }

    #[test]
    fn item_property_try_clone_shares_arc_buffers() -> AvifResult<()> {
        use mp4box::*;
        use std::sync::Arc;

        let pixi = ItemProperty::PixelInformation(PixelInformation {
            planes: Arc::new(try_vec_exact![PlanePixelInformation {
                depth: 8,
                ..Default::default()
            }]?),
        });
        let av1c =
            ItemProperty::CodecConfiguration(CodecConfiguration::Av1(Av1CodecConfiguration {
                raw_data: Some(Arc::new(try_vec_exact![0x81, 0x00, 0x00, 0x00]?)),
                ..Default::default()
            }));
        let icc = ItemProperty::ColorInformation(ColorInformation::Icc(Arc::new(try_vec_exact![
            1, 2, 3, 4
        ]?)));
        let auxc = ItemProperty::AuxiliaryType(Arc::new(
            "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha".into(),
        ));

        let pixi_clone = pixi.try_clone()?;
        let av1c_clone = av1c.try_clone()?;
        let icc_clone = icc.try_clone()?;
        let auxc_clone = auxc.try_clone()?;

        match (&pixi, &pixi_clone) {
            (ItemProperty::PixelInformation(a), ItemProperty::PixelInformation(b)) => {
                assert!(Arc::ptr_eq(&a.planes, &b.planes));
            }
            _ => unreachable!(),
        }
        match (&av1c, &av1c_clone) {
            (
                ItemProperty::CodecConfiguration(CodecConfiguration::Av1(a)),
                ItemProperty::CodecConfiguration(CodecConfiguration::Av1(b)),
            ) => {
                assert!(Arc::ptr_eq(
                    a.raw_data.as_ref().unwrap(),
                    b.raw_data.as_ref().unwrap()
                ));
            }
            _ => unreachable!(),
        }
        match (&icc, &icc_clone) {
            (
                ItemProperty::ColorInformation(ColorInformation::Icc(a)),
                ItemProperty::ColorInformation(ColorInformation::Icc(b)),
            ) => {
                assert!(Arc::ptr_eq(a, b));
            }
            _ => unreachable!(),
        }
        match (&auxc, &auxc_clone) {
            (ItemProperty::AuxiliaryType(a), ItemProperty::AuxiliaryType(b)) => {
                assert!(Arc::ptr_eq(a, b));
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    #[test]
    fn parse_tkhd_v0_and_v1_duration() -> AvifResult<()> {
        use crate::decoder::track::Track;

        let make_tkhd_v0 = |duration: u32| {
            let mut payload = Vec::new();
            payload.extend_from_slice(&[0u8, 0, 0, 1]); // version=0, flags=1
            payload.extend_from_slice(&0u32.to_be_bytes()); // creation_time
            payload.extend_from_slice(&0u32.to_be_bytes()); // modification_time
            payload.extend_from_slice(&1u32.to_be_bytes()); // track_ID
            payload.extend_from_slice(&0u32.to_be_bytes()); // reserved
            payload.extend_from_slice(&duration.to_be_bytes()); // duration
            payload.extend_from_slice(&[0u8; 52]); // reserved/layer/group/volume/matrix
            payload.extend_from_slice(&(150u32 << 16).to_be_bytes()); // width
            payload.extend_from_slice(&(150u32 << 16).to_be_bytes()); // height
            payload
        };
        let make_tkhd_v1 = |duration: u64| {
            let mut payload = Vec::new();
            payload.extend_from_slice(&[1u8, 0, 0, 1]); // version=1, flags=1
            payload.extend_from_slice(&0u64.to_be_bytes()); // creation_time
            payload.extend_from_slice(&0u64.to_be_bytes()); // modification_time
            payload.extend_from_slice(&1u32.to_be_bytes()); // track_ID
            payload.extend_from_slice(&0u32.to_be_bytes()); // reserved
            payload.extend_from_slice(&duration.to_be_bytes()); // duration
            payload.extend_from_slice(&[0u8; 52]); // reserved/layer/group/volume/matrix
            payload.extend_from_slice(&(150u32 << 16).to_be_bytes()); // width
            payload.extend_from_slice(&(150u32 << 16).to_be_bytes()); // height
            payload
        };

        for (duration, expected) in [
            (0u32, 0u64),
            (42, 42),
            (u32::MAX - 1, u64::from(u32::MAX - 1)),
            (u32::MAX, u64::MAX),
        ] {
            let payload = make_tkhd_v0(duration);
            let mut track = Track::default();
            mp4box::parse_tkhd(&mut IStream::create(&payload), &mut track)?;
            assert_eq!(track.track_duration, expected, "v0 duration={duration:#x}");
        }

        for duration in [0u64, 42, u64::from(u32::MAX), u64::MAX] {
            let payload = make_tkhd_v1(duration);
            let mut track = Track::default();
            mp4box::parse_tkhd(&mut IStream::create(&payload), &mut track)?;
            assert_eq!(track.track_duration, duration, "v1 duration={duration:#x}");
        }
        Ok(())
    }

    #[test]
    fn parse_sample_entry_accepts_visual_depths() -> AvifResult<()> {
        for depth in [0x0018u16, 0x0020, 0x0028, 0x0000] {
            let mut payload = vec![0u8; 74];
            payload[7] = 1; // data_reference_index
            payload.extend_from_slice(&depth.to_be_bytes());
            payload.extend_from_slice(&0xffffu16.to_be_bytes()); // pre_defined = -1
            payload.extend_from_slice(&make_box(b"av1C", &[0x81, 0x00, 0x0c, 0x00]));
            let entry = mp4box::parse_sample_entry(&mut IStream::create(&payload), b"av01".into())?;
            assert_eq!(entry.properties.len(), 1, "depth={depth:#06x}");
        }
        Ok(())
    }

    #[test]
    fn mp4box_inflated_entry_counts() -> AvifResult<()> {
        use mp4box::*;

        // iinf
        for (version, entry_count, trailing_bytes) in [
            (0u8, u32::from(u16::MAX), 20usize),
            (1, 10_000_000, 0),
            (1, u32::MAX, 21),
        ] {
            let mut payload = vec![version, 0, 0, 0];
            if version == 0 {
                payload.extend_from_slice(&(entry_count as u16).to_be_bytes());
            } else {
                payload.extend_from_slice(&entry_count.to_be_bytes());
            }
            payload.resize(payload.len() + trailing_bytes, 0);
            let res = mp4box::parse_iinf(&mut IStream::create(&payload));
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "iinf version={version} entry_count={entry_count}: {res:?}"
            );
        }

        // grpl
        for trailing_bytes in [0usize, 4] {
            let mut sub_payload = vec![0u8; 4]; // version/flags
            sub_payload.extend_from_slice(&0u32.to_be_bytes()); // group_id
            sub_payload.extend_from_slice(&u32::MAX.to_be_bytes()); // num_entities_in_group
            sub_payload.resize(sub_payload.len() + trailing_bytes, 0);
            let mut payload = Vec::new();
            payload.extend_from_slice(&(sub_payload.len() as u32 + 8).to_be_bytes());
            payload.extend_from_slice(b"grpl");
            payload.extend_from_slice(&sub_payload);
            let res = mp4box::parse_grpl(&mut IStream::create(&payload));
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "grpl trailing_bytes={trailing_bytes}: {res:?}"
            );
        }

        // stco / co64
        for (large_offset, entry_count, trailing_bytes) in [
            (false, 1u32, 3usize),
            (false, 375_000_000, 0),
            (true, u32::MAX, 8),
        ] {
            let mut payload = vec![0u8; 4];
            payload.extend_from_slice(&entry_count.to_be_bytes());
            payload.resize(payload.len() + trailing_bytes, 0);
            let mut sample_table = SampleTable::default();
            let res = mp4box::parse_stco(
                &mut IStream::create(&payload),
                &mut sample_table,
                large_offset,
            );
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "stco large_offset={large_offset} entry_count={entry_count}: {res:?}"
            );
        }

        // stsc
        for (entry_count, trailing_bytes) in [(1u32, 11usize), (125_000_000, 0), (u32::MAX, 12)] {
            let mut payload = vec![0u8; 4];
            payload.extend_from_slice(&entry_count.to_be_bytes());
            payload.resize(payload.len() + trailing_bytes, 0);
            let mut sample_table = SampleTable::default();
            let res = mp4box::parse_stsc(&mut IStream::create(&payload), &mut sample_table);
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "stsc entry_count={entry_count}: {res:?}"
            );
        }

        // stsz
        for (sample_count, trailing_bytes) in [(1u32, 3usize), (375_000_000, 0), (u32::MAX, 4)] {
            let mut payload = vec![0u8; 4];
            payload.extend_from_slice(&0u32.to_be_bytes());
            payload.extend_from_slice(&sample_count.to_be_bytes());
            payload.resize(payload.len() + trailing_bytes, 0);
            let mut sample_table = SampleTable::default();
            let res = mp4box::parse_stsz(&mut IStream::create(&payload), &mut sample_table);
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "stsz sample_count={sample_count}: {res:?}"
            );
        }

        // stss
        for (entry_count, trailing_bytes) in [(1u32, 3usize), (375_000_000, 0), (u32::MAX, 4)] {
            let mut payload = vec![0u8; 4];
            payload.extend_from_slice(&entry_count.to_be_bytes());
            payload.resize(payload.len() + trailing_bytes, 0);
            let mut sample_table = SampleTable::default();
            let res = mp4box::parse_stss(&mut IStream::create(&payload), &mut sample_table);
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "stss entry_count={entry_count}: {res:?}"
            );
        }

        // stts
        for (entry_count, trailing_bytes) in [(1u32, 7usize), (187_500_000, 0), (u32::MAX, 8)] {
            let mut payload = vec![0u8; 4];
            payload.extend_from_slice(&entry_count.to_be_bytes());
            payload.resize(payload.len() + trailing_bytes, 0);
            let mut sample_table = SampleTable::default();
            let res = mp4box::parse_stts(&mut IStream::create(&payload), &mut sample_table);
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "stts entry_count={entry_count}: {res:?}"
            );
        }

        // stsd
        for (version, entry_count, trailing_bytes) in
            [(0u8, 1u32, 15usize), (0, 10_000_000, 0), (1, u32::MAX, 16)]
        {
            let mut payload = vec![version, 0, 0, 0];
            payload.extend_from_slice(&entry_count.to_be_bytes());
            payload.resize(payload.len() + trailing_bytes, 0);
            let mut sample_table = SampleTable::default();
            let res = mp4box::parse_stsd(&mut IStream::create(&payload), &mut sample_table);
            assert!(
                matches!(res, Err(AvifError::BmffParseFailed(_))),
                "stsd version={version} entry_count={entry_count}: {res:?}"
            );
        }

        Ok(())
    }

    #[test]
    fn parse_alpx_values() -> AvifResult<()> {
        for (flags, opaque_value, transparent_value, expected_ok) in [
            (0u32, 255u16, 0u16, true),
            (1, 255, 0, true),
            (0, 1023, 0, true),
            (1, 4095, 0, true),
            (0, 65535, 0, true),
            (0, 254, 0, false),
            (0, 0, 0, false),
            (1, 1000, 0, false),
            (0, 255, 1, false),
            (1, 255, 255, false),
            (0, 100, 1, false),
        ] {
            let mut payload = flags.to_be_bytes().to_vec();
            payload.extend_from_slice(&opaque_value.to_be_bytes());
            payload.extend_from_slice(&transparent_value.to_be_bytes());
            let res = mp4box::parse_alpx(&mut IStream::create(&payload));
            if expected_ok {
                assert!(
                    res.is_ok(),
                    "flags={flags} opaque={opaque_value} transparent={transparent_value}: {res:?}"
                );
            } else {
                assert!(
                    matches!(res, Err(AvifError::NotImplemented)),
                    "flags={flags} opaque={opaque_value} transparent={transparent_value}: {res:?}"
                );
            }
        }
        for (opaque_value, valid_depth) in [(255, 8), (1023, 10), (4095, 12), (65535, 16)] {
            let alpx = mp4box::AlphaInformation {
                is_premultiplied: true,
                opaque_value: Some(opaque_value),
            };
            assert_eq!(alpx.validate_for_depth(valid_depth), Ok(()));
            for other_depth in [8, 10, 12, 16] {
                if other_depth != valid_depth {
                    assert_eq!(
                        alpx.validate_for_depth(other_depth),
                        Err(AvifError::NotImplemented)
                    );
                }
            }
        }
        let alpx_mini = mp4box::AlphaInformation {
            is_premultiplied: true,
            opaque_value: None,
        };
        for depth in [8, 10, 12, 16] {
            assert_eq!(alpx_mini.validate_for_depth(depth), Ok(()));
        }
        // 'alpx' is parsed in both item properties and sample entries.
        let alpx_box = [
            0, 0, 0, 16, b'a', b'l', b'p', b'x', 0, 0, 0, 1, 0, 255, 0, 0,
        ];
        for is_track in [false, true] {
            let props = mp4box::parse_ipco(&mut IStream::create(&alpx_box), is_track)?;
            assert!(matches!(
                props.as_slice(),
                [mp4box::ItemProperty::AlphaInformation(
                    mp4box::AlphaInformation {
                        is_premultiplied: true,
                        opaque_value: Some(255),
                    }
                )]
            ));
        }
        Ok(())
    }

    #[test]
    fn parse_stts_skips_zero_counts_and_coalesces_deltas() -> AvifResult<()> {
        use mp4box::SampleTable;
        let make_stts_payload = |entries: &[(u32, u32)]| {
            let mut payload = vec![0u8; 4];
            payload.extend_from_slice(&(entries.len() as u32).to_be_bytes());
            for &(count, delta) in entries {
                payload.extend_from_slice(&count.to_be_bytes());
                payload.extend_from_slice(&delta.to_be_bytes());
            }
            payload
        };

        // Many non-trailing zero-count entries followed by one valid run collapse to 1 entry.
        let mut entries = vec![(0u32, 99u32); 10_000];
        entries.push((5, 10));
        let mut table = SampleTable::default();
        mp4box::parse_stts(
            &mut IStream::create(&make_stts_payload(&entries)),
            &mut table,
        )?;
        assert_eq!(table.time_to_sample.len(), 1);
        assert_eq!(table.time_to_sample[0].sample_count, 5);
        assert_eq!(table.time_to_sample[0].sample_delta, 10);

        // Consecutive equal-delta runs coalesce into a single entry.
        let equal_runs = vec![(1u32, 42u32); 10_000];
        let mut table = SampleTable::default();
        mp4box::parse_stts(
            &mut IStream::create(&make_stts_payload(&equal_runs)),
            &mut table,
        )?;
        assert_eq!(table.time_to_sample.len(), 1);
        assert_eq!(table.time_to_sample[0].sample_count, 10_000);
        assert_eq!(table.time_to_sample[0].sample_delta, 42);

        // Non-trailing zero-count runs are skipped, equal deltas coalesce across them, and a
        // trailing zero-count run with a distinct delta is preserved for past-end queries.
        let mixed = [(0, 99), (3, 10), (0, 77), (2, 10), (0, 55), (0, 88)];
        let mut table = SampleTable::default();
        mp4box::parse_stts(&mut IStream::create(&make_stts_payload(&mixed)), &mut table)?;
        assert_eq!(table.time_to_sample.len(), 2);
        assert_eq!(
            (
                table.time_to_sample[0].sample_count,
                table.time_to_sample[0].sample_delta
            ),
            (5, 10)
        );
        assert_eq!(
            (
                table.time_to_sample[1].sample_count,
                table.time_to_sample[1].sample_delta
            ),
            (0, 88)
        );

        // Trailing zero-count with the same delta as the preceding run is subsumed cleanly.
        let trailing_same = [(3, 10), (0, 10)];
        let mut table = SampleTable::default();
        mp4box::parse_stts(
            &mut IStream::create(&make_stts_payload(&trailing_same)),
            &mut table,
        )?;
        assert_eq!(table.time_to_sample.len(), 1);
        assert_eq!(table.time_to_sample[0].sample_count, 3);
        assert_eq!(table.time_to_sample[0].sample_delta, 10);

        // All-zero entries keep only the trailing entry.
        let all_zero = [(0, 10), (0, 20)];
        let mut table = SampleTable::default();
        mp4box::parse_stts(
            &mut IStream::create(&make_stts_payload(&all_zero)),
            &mut table,
        )?;
        assert_eq!(table.time_to_sample.len(), 1);
        assert_eq!(table.time_to_sample[0].sample_count, 0);
        assert_eq!(table.time_to_sample[0].sample_delta, 20);

        // Equal-delta runs must not coalesce if total sample count would overflow u32.
        let overflow_coalesce = [(u32::MAX, 10), (1, 10)];
        let mut table = SampleTable::default();
        mp4box::parse_stts(
            &mut IStream::create(&make_stts_payload(&overflow_coalesce)),
            &mut table,
        )?;
        assert_eq!(table.time_to_sample.len(), 2);
        assert_eq!(table.image_timing_values(0)?, (0, 10));
        assert!(matches!(
            table.image_timing_values(u32::MAX),
            Err(AvifError::BmffParseFailed(_))
        ));

        Ok(())
    }
}
