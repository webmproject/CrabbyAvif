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

macro_rules! find_property {
    ($properties:expr, $property_name:ident) => {
        $properties.iter().find_map(|p| match p {
            ItemProperty::$property_name(value) => Some(value),
            _ => None,
        })
    };
}

// TODO: b/578110464 - The native AV1 decoder does not conform to all clippy style lints yet.
// Fallible allocation lints (`disallowed_methods`, `disallowed_macros`) are explicitly
// re-enabled inside `av1` (`src/decoder/av1/mod.rs`).
#[allow(clippy::all)]
/// cbindgen:ignore
#[cfg(feature = "native_av1")]
#[forbid(unsafe_code)]
pub mod av1;
#[forbid(unsafe_code)]
pub mod item;
#[forbid(unsafe_code)]
pub mod tile;
#[forbid(unsafe_code)]
pub mod track;

use crate::decoder::item::*;
use crate::decoder::tile::*;
use crate::decoder::track::*;

#[cfg(feature = "dav1d")]
use crate::codecs::dav1d::Dav1d;

#[cfg(feature = "android_mediacodec")]
use crate::codecs::android_mediacodec::MediaCodec;

#[cfg(feature = "avm")]
use crate::codecs::avm::Avm;

#[cfg(feature = "jpegxl")]
use crate::codecs::libjxl::Libjxl;

#[cfg(feature = "native_av1")]
use crate::codecs::native::Native;

#[cfg(feature = "satofloat")]
use crate::internal_utils::sampletransform::*;

use crate::codecs::DecoderConfig;
use crate::gainmap::*;
use crate::image::*;
use crate::internal_utils::io::*;
use crate::internal_utils::*;
use crate::parser::exif;
use crate::parser::mp4box;
use crate::parser::mp4box::*;
use crate::parser::obu::Av1SequenceHeader;
use crate::utils::clap::CropRect;
use crate::utils::pixels::ChannelIdc;
use crate::utils::pixels::Pixels;
use crate::*;

use std::cmp::max;
use std::cmp::min;
use std::num::NonZero;

pub trait IO {
    fn read(&mut self, offset: u64, max_read_size: usize) -> AvifResult<&[u8]>;
    fn size_hint(&self) -> u64;
    fn persistent(&self) -> bool;
}

impl dyn IO {
    pub(crate) fn read_exact(&mut self, offset: u64, read_size: usize) -> AvifResult<&[u8]> {
        let result = self.read(offset, read_size)?;
        if result.len() < read_size {
            AvifError::truncated_data()
        } else {
            assert!(result.len() == read_size);
            Ok(result)
        }
    }
}

pub type GenericIO = Box<dyn IO>;
pub(crate) type Codec = Box<dyn crate::codecs::Decoder>;

impl CodecChoice {
    pub(crate) fn get_decoder_codec(&self, compression_format: CompressionFormat) -> Option<Codec> {
        match compression_format {
            CompressionFormat::Avif => {
                if matches!(self, CodecChoice::Aom) {
                    return None; // Not used as a decoder.
                }
                #[cfg(feature = "android_mediacodec")]
                if matches!(self, CodecChoice::Auto | CodecChoice::MediaCodec) {
                    return Some(Box::<MediaCodec>::default());
                }
                #[cfg(feature = "dav1d")]
                if matches!(self, CodecChoice::Auto | CodecChoice::Dav1d) {
                    return Some(Box::<Dav1d>::default());
                }
                #[cfg(feature = "native_av1")]
                if matches!(self, CodecChoice::Auto | CodecChoice::Native) {
                    return Some(Box::<Native>::default());
                }
                None
            }
            #[cfg(feature = "avm")]
            CompressionFormat::Avif2 => match self {
                CodecChoice::Auto | CodecChoice::Avm => Some(Box::<Avm>::default()),
                _ => None,
            },
            CompressionFormat::Heic => match self {
                #[cfg(feature = "android_mediacodec")]
                CodecChoice::Auto | CodecChoice::MediaCodec => Some(Box::<MediaCodec>::default()),
                _ => None,
            },
            #[cfg(feature = "jpegxl")]
            CompressionFormat::JpegXl => match self {
                CodecChoice::Auto | CodecChoice::Libjxl => Some(Box::<Libjxl>::default()),
                _ => None,
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Source {
    #[default]
    Auto = 0,
    PrimaryItem = 1,
    Tracks = 2,
    Thumbnail = 3,
}

pub const DEFAULT_IMAGE_SIZE_LIMIT: u32 = 16384 * 16384;
pub const DEFAULT_IMAGE_DIMENSION_LIMIT: u32 = 32768;
pub const DEFAULT_IMAGE_COUNT_LIMIT: u32 = 12 * 3600 * 60;

/// Dimensions of a decoded image in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

/// Options for [`Decoder::next_image_with_options()`] and [`Decoder::nth_image_with_options()`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeOptions {
    /// If set, only this region of the image is decoded (for regular grid images, only the
    /// intersecting cells are read and decoded). The region is relative to the clean aperture
    /// ('clap' property) if the image has a valid one, or to the whole image otherwise, and must
    /// fit in it. It is expressed before rotation and mirroring ('irot' and 'imir'
    /// properties, which are kept on the decoded image). Its x and y are rounded down to even
    /// values along the chroma-subsampled axes of the decoded image. The decoded image has the
    /// dimensions of the region (unless `scaled_size` is also set) and no clean aperture. With
    /// ImageContentType::GainMap, the region applies to the gain map image.
    ///
    /// Decoding fails if:
    /// - the region does not fit in the clean aperture or image
    /// - the clean aperture is invalid and StrictnessFlag::ClapValid is set
    /// - allow_progressive or allow_incremental is set (region decoding requires the whole file
    ///   to be available)
    /// - only the gain map is decoded and the image has no gain map
    /// - both the color image and the gain map of an image with a gain map are decoded
    ///
    /// When decoding fails, [`Decoder::image()`] may be partially decoded or have no pixels.
    pub crop_rect: Option<CropRect>,
    /// If set, the decoded image (or decoded `crop_rect` region when both are set, or clean
    /// aperture region when the image has a valid `'clap'` property and `crop_rect` is `None`) is
    /// downscaled to `scaled_size.width x scaled_size.height` before rotation and mirroring
    /// (`'irot'` and `'imir'` properties, which are kept on the decoded image). For regular grid
    /// images, downscaling is performed at the grid cell level so the full unscaled grid canvas is
    /// not allocated. The decoded image has dimensions `scaled_size` and no clean aperture. With
    /// ImageContentType::GainMap, scaling applies to the gain map image.
    ///
    /// Decoding fails if:
    /// - `width == 0` or `height == 0`
    /// - `width` or `height` exceeds the source region width or height (upscaling is not
    ///   supported)
    /// - the library was built without the `libyuv` feature and `width` or `height` differs from
    ///   the source region
    /// - the source region width or height exceeds 65536 and `width` or `height` differs from the
    ///   source region
    /// - the clean aperture is invalid and StrictnessFlag::ClapValid is set
    /// - allow_progressive or allow_incremental is set
    /// - only the gain map is decoded and the image has no gain map
    /// - both the color image and the gain map of an image with a gain map are decoded
    /// - the image uses a 32-bit float sample transform
    ///
    /// When decoding fails, [`Decoder::image()`] may be partially decoded or have no pixels.
    pub scaled_size: Option<ImageSize>,
}

#[derive(Debug, PartialEq)]
pub enum ImageContentType {
    None,
    Color,
    ColorAndAlpha,
    GainMap,
    ColorAndGainMap,
    All,
}

impl ImageContentType {
    pub(crate) fn decoding_items(&self) -> impl Iterator<Item = DecodingItem> {
        let categories: &[Category] = match self {
            Self::None => &[],
            Self::Color => &[Category::Color],
            Self::ColorAndAlpha => &[Category::Color, Category::Alpha],
            Self::GainMap => &[Category::Gainmap],
            Self::ColorAndGainMap => &[Category::Color, Category::Gainmap],
            Self::All => &Category::ALL,
        };
        DecodingItem::all_for_categories(categories)
    }

    pub(crate) fn color(&self) -> bool {
        matches!(
            self,
            Self::Color | Self::ColorAndAlpha | Self::ColorAndGainMap | Self::All
        )
    }

    pub(crate) fn gainmap(&self) -> bool {
        matches!(self, Self::GainMap | Self::ColorAndGainMap | Self::All)
    }
}

#[derive(Debug)]
pub struct Settings {
    pub source: Source,
    pub ignore_exif: bool,
    pub ignore_xmp: bool,
    pub strictness: Strictness,
    pub allow_progressive: bool,
    pub allow_incremental: bool,
    pub image_content_to_decode: ImageContentType,
    pub codec_choice: CodecChoice,
    pub image_size_limit: Option<NonZero<u32>>,
    pub image_dimension_limit: Option<NonZero<u32>>,
    pub image_count_limit: Option<NonZero<u32>>,
    pub max_threads: u32,
    pub android_mediacodec_output_color_format: AndroidMediaCodecOutputColorFormat,
    pub allow_sample_transform: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            source: Default::default(),
            ignore_exif: false,
            ignore_xmp: false,
            strictness: Default::default(),
            allow_progressive: false,
            allow_incremental: false,
            image_content_to_decode: ImageContentType::ColorAndAlpha,
            codec_choice: Default::default(),
            image_size_limit: NonZero::new(DEFAULT_IMAGE_SIZE_LIMIT),
            image_dimension_limit: NonZero::new(DEFAULT_IMAGE_DIMENSION_LIMIT),
            image_count_limit: NonZero::new(DEFAULT_IMAGE_COUNT_LIMIT),
            max_threads: 1,
            android_mediacodec_output_color_format: AndroidMediaCodecOutputColorFormat::default(),
            allow_sample_transform: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Extent {
    pub offset: u64,
    pub size: usize,
}

impl Extent {
    fn merge(&mut self, extent: &Extent) -> AvifResult<()> {
        if self.size == 0 {
            *self = *extent;
            return Ok(());
        }
        if extent.size == 0 {
            return Ok(());
        }
        let max_extent_1 = checked_add!(self.offset, u64_from_usize(self.size)?)?;
        let max_extent_2 = checked_add!(extent.offset, u64_from_usize(extent.size)?)?;
        self.offset = min(self.offset, extent.offset);
        // The extents may not be contiguous. It does not matter for nth_image_max_extent().
        self.size = usize_from_u64(checked_sub!(max(max_extent_1, max_extent_2), self.offset)?)?;
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum StrictnessFlag {
    PixiRequired,
    ClapValid,
    AlphaIspeRequired,
    MultipleIlocEntriesForSameItemDisallowed,
    ExifValid, // Fail if the exif payload is invalid.
    HevcBrandRequiresMoov,
    EssentialTransformativeProperties,
}

#[derive(Debug, Default)]
pub enum Strictness {
    None,
    #[default]
    All,
    SpecificInclude(Vec<StrictnessFlag>),
    SpecificExclude(Vec<StrictnessFlag>),
}

impl Strictness {
    fn contains(&self, flag: StrictnessFlag) -> bool {
        match self {
            Strictness::All => true,
            Strictness::SpecificInclude(flags) => flags.contains(&flag),
            Strictness::SpecificExclude(flags) => !flags.contains(&flag),
            _ => false,
        }
    }

    pub(crate) fn pixi_required(&self) -> bool {
        self.contains(StrictnessFlag::PixiRequired)
    }

    pub(crate) fn clap_valid(&self) -> bool {
        self.contains(StrictnessFlag::ClapValid)
    }

    pub(crate) fn alpha_ispe_required(&self) -> bool {
        self.contains(StrictnessFlag::AlphaIspeRequired)
    }

    pub(crate) fn exif_valid(&self) -> bool {
        self.contains(StrictnessFlag::ExifValid)
    }

    fn multiple_iloc_entries_for_same_item_disallowed(&self) -> bool {
        self.contains(StrictnessFlag::MultipleIlocEntriesForSameItemDisallowed)
    }

    fn essential_transformative_properties(&self) -> bool {
        self.contains(StrictnessFlag::EssentialTransformativeProperties)
    }

    pub(crate) fn hevc_brand_requires_moov(&self) -> bool {
        self.contains(StrictnessFlag::HevcBrandRequiresMoov)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub enum ProgressiveState {
    #[default]
    Unavailable = 0,
    Available = 1,
    Active = 2,
}

#[derive(Default, PartialEq)]
enum ParseState {
    #[default]
    None,
    AwaitingSequenceHeader,
    Complete,
}

/// cbindgen:field-names=[colorOBUSize,alphaOBUSize]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IOStats {
    pub color_obu_size: usize,
    pub alpha_obu_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DecodingItem {
    pub category: Category,
    // 0 for the main image, 1 to MAX_EXTRA_INPUTS for extra input images.
    pub item_idx: usize,
}

impl DecodingItem {
    const COUNT: usize = 3 + Self::MAX_EXTRA_INPUTS * 2;
    // Max supported number of inputs for derived image items, primary item inclusive.
    const MAX_EXTRA_INPUTS: usize = 3;
    const ALL: [DecodingItem; Self::COUNT] = [
        Self::COLOR,
        Self::color(1),
        Self::color(2),
        Self::color(3),
        Self::ALPHA,
        Self::alpha(1),
        Self::alpha(2),
        Self::alpha(3),
        Self::GAINMAP,
    ];
    const ALL_USIZE: [usize; Self::COUNT] = [0, 1, 2, 3, 4, 5, 6, 7, 8];

    const COLOR: DecodingItem = Self::color(0);
    const ALPHA: DecodingItem = Self::alpha(0);
    const GAINMAP: DecodingItem = DecodingItem {
        category: Category::Gainmap,
        item_idx: 0,
    };

    const fn color(item_idx: usize) -> DecodingItem {
        DecodingItem {
            category: Category::Color,
            item_idx,
        }
    }

    const fn alpha(item_idx: usize) -> DecodingItem {
        DecodingItem {
            category: Category::Alpha,
            item_idx,
        }
    }

    fn all_for_categories(categories: &'static [Category]) -> impl Iterator<Item = DecodingItem> {
        Self::ALL
            .into_iter()
            .filter(|x| categories.contains(&x.category))
    }

    fn usize(self) -> usize {
        match self.category {
            Category::Color => self.item_idx,
            Category::Alpha => 1 + Self::MAX_EXTRA_INPUTS + self.item_idx,
            Category::Gainmap => (1 + Self::MAX_EXTRA_INPUTS) * 2,
        }
    }
}

// The samples of one decoding item that decode_until() has read and is about to decode.
struct PendingSequenceDecode {
    decoding_item: DecodingItem,
    payloads: Vec<Vec<u8>>,
    spatial_id: u8,
}

#[derive(Default)]
pub struct Decoder {
    pub settings: Settings,
    image_count: u32,
    image_index: i32,
    image_timing: ImageTiming,
    timescale: u64,
    duration_in_timescales: u64,
    duration: f64,
    repetition_count: RepetitionCount,
    gainmap: GainMap,
    gainmap_present: bool,
    image: Image,
    extra_inputs: [Image; DecodingItem::MAX_EXTRA_INPUTS],
    source: Source,
    tile_info: [TileInfo; DecodingItem::COUNT],
    tiles: [Vec<Tile>; DecodingItem::COUNT],
    items: Items,
    tracks: Vec<Track>,
    // To replicate the C-API, we need to keep this optional. Otherwise this
    // could be part of the initialization.
    io: Option<GenericIO>,
    codecs: Vec<Codec>,
    color_track_id: Option<u32>,
    parse_state: ParseState,
    // True if parse() has succeeded at least once for the current IO. Reset when the IO changes,
    // but preserved across reset() so callers can recover from a failed re-parse.
    #[cfg(feature = "capi")]
    parsed_current_io: bool,
    io_stats: IOStats,
    compression_format: CompressionFormat,
    thumbnail_item_ids: Vec<u32>,
    thumbnail_images: Vec<Image>,
    thumbnail_samples: Vec<Vec<DecodeSample>>,
    active_thumbnail_index: Option<usize>,
    // Color format used by the previous decode, kept separately from `settings` (which the caller
    // may change between decode calls) so that a change can be detected and the decoder reset.
    previous_android_mediacodec_output_color_format: Option<AndroidMediaCodecOutputColorFormat>,
    parsed_image: Image,
    native_decodable: bool,
    parsed_gainmap_image: Image,
    // Options used to decode the frame at image_index, or None if the decoded images do not hold
    // that frame (for example because the last decode attempt failed after modifying them).
    decoded_frame_options: Option<DecodeOptions>,
    // True if the decoder state (image dimensions, clap and planes, and decoded tile counts) may
    // have been modified by decoding with non-default options (crop_rect or scaled_size),
    // successful or not. Such decodes cannot be resumed, so this state is reset before the next
    // decode.
    decode_with_options_dirty: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CompressionFormat {
    #[default]
    Avif = 0,
    Heic = 1,
    #[cfg(feature = "avm")]
    Avif2 = 2, // Future AV2-ISOBMFF with HEIF (experimental)
    #[cfg(feature = "jpegxl")]
    JpegXl = 3,
}

pub(crate) struct GridImageHelper<'a> {
    grid: &'a Grid,
    image: &'a mut Image,
    pub category: Category,
    // Index of the next cell to copy. This is the index of the cell in the grid if cell_indices
    // is None, or the position of the cell in cell_indices otherwise.
    pub cell_index: usize,
    expected_cell_count: usize,
    codec_config: &'a CodecConfiguration,
    first_cell_image: Option<Image>,
    tile_width: u32,
    tile_height: u32,
    // If set, only these cells of the grid are copied, in this order, into an image with the
    // dimensions of crop_rect (or scaled_size if also set).
    // For Category::Alpha, image must already have the pixel format of the color image.
    cell_indices: Option<&'a [usize]>,
    crop_rect: Option<CropRect>,
    scaled_size: Option<ImageSize>,
    raw_cell_props: Option<(u8, PixelFormat)>,
}

impl Image {
    fn copy_properties_from(&mut self, image: &Image, codec_config: &CodecConfiguration) {
        self.yuv_format = image.yuv_format;
        self.depth = image.depth;
        if cfg!(feature = "heic") && codec_config.compression_format() == CompressionFormat::Heic {
            // For AVIF, the information in the `colr` box takes precedence over what is reported
            // by the decoder. For HEIC, we always honor what is reported by the decoder.
            self.yuv_range = image.yuv_range;
            self.color_primaries = image.color_primaries;
            self.transfer_characteristics = image.transfer_characteristics;
            self.matrix_coefficients = image.matrix_coefficients;
        }
    }

    fn resolve_grid_crop_and_scale(
        &mut self,
        grid: &Grid,
        category: Category,
        crop_rect: Option<CropRect>,
        scaled_size: Option<ImageSize>,
    ) -> AvifResult<()> {
        let aligned = match crop_rect {
            Some(rect) => {
                let aligned = rect.align_to_pixel_format(self.yuv_format);
                if !aligned.is_within(grid.width, grid.height) {
                    return AvifError::invalid_argument();
                }
                aligned
            }
            None => CropRect {
                x: 0,
                y: 0,
                width: grid.width,
                height: grid.height,
            },
        };
        if let Some(sz) = scaled_size {
            if sz.width == 0
                || sz.height == 0
                || sz.width > aligned.width
                || sz.height > aligned.height
            {
                return AvifError::invalid_argument();
            }
            if category != Category::Alpha {
                if (sz.width, sz.height) != (aligned.width, aligned.height)
                    && self.yuv_format == PixelFormat::AndroidP010
                {
                    self.depth = 10;
                    self.yuv_format = PixelFormat::Yuv420;
                }
                self.clap = None;
            }
            self.width = sz.width;
            self.height = sz.height;
        } else if crop_rect.is_some() {
            self.width = aligned.width;
            self.height = aligned.height;
            if category != Category::Alpha {
                self.clap = None;
            }
        } else if category != Category::Alpha {
            self.width = grid.width;
            self.height = grid.height;
        }
        Ok(())
    }
}

// These functions are not used in all configurations.
#[allow(dead_code)]
impl GridImageHelper<'_> {
    pub(crate) fn is_grid_complete(&self) -> AvifResult<bool> {
        Ok(self.cell_index == self.expected_cell_count)
    }

    pub(crate) fn copy_from_cell_image(&mut self, cell_image: &mut Image) -> AvifResult<()> {
        if self.is_grid_complete()? {
            return Ok(());
        }
        if self.category == Category::Alpha && cell_image.yuv_range == YuvRange::Limited {
            cell_image.alpha_to_full_range()?;
        }
        cell_image.scale_category(self.tile_width, self.tile_height, self.category)?;
        if self.cell_index == 0 {
            validate_grid_image_dimensions(cell_image, self.grid)?;
            self.raw_cell_props = Some((cell_image.depth, cell_image.yuv_format));
            if self.category != Category::Alpha {
                self.image
                    .copy_properties_from(cell_image, self.codec_config);
            }
            self.image.resolve_grid_crop_and_scale(
                self.grid,
                self.category,
                self.crop_rect,
                self.scaled_size,
            )?;
            self.image.allocate_planes(self.category)?;
            if self.category == Category::Color && cell_image.has_plane(Plane::A) {
                self.image.allocate_planes(Category::Alpha)?;
                self.image.alpha_present = true;
            }
        } else if self.first_cell_image.is_some()
            && !cell_image.has_same_properties_and_cicp(self.first_cell_image.unwrap_ref())
        {
            return AvifError::invalid_image_grid("grid image contains mismatched tiles");
        }
        let actual_tile_index = match self.cell_indices {
            Some(indices) => *indices
                .get(self.cell_index)
                .ok_or(AvifError::InvalidArgument)?,
            None => self.cell_index,
        };
        if let Some(sz) = self.scaled_size {
            self.image.copy_scaled_from_tile(
                cell_image,
                self.grid,
                u32_from_usize(actual_tile_index)?,
                self.category,
                self.crop_rect.as_ref(),
                sz,
            )?;
        } else {
            self.image.copy_from_tile(
                cell_image,
                self.grid,
                u32_from_usize(actual_tile_index)?,
                self.category,
                self.crop_rect.as_ref(),
            )?;
        }
        if self.cell_index == 0 {
            self.first_cell_image = Some(cell_image.shallow_clone());
        }
        self.cell_index += 1;
        Ok(())
    }
}

impl Decoder {
    pub fn image_count(&self) -> u32 {
        self.image_count
    }
    pub fn image_index(&self) -> i32 {
        self.image_index
    }
    pub fn image_timing(&self) -> ImageTiming {
        self.image_timing
    }
    pub fn timescale(&self) -> u64 {
        self.timescale
    }
    pub fn duration_in_timescales(&self) -> u64 {
        self.duration_in_timescales
    }
    pub fn duration(&self) -> f64 {
        self.duration
    }
    pub fn repetition_count(&self) -> RepetitionCount {
        self.repetition_count
    }
    pub fn gainmap(&self) -> &GainMap {
        &self.gainmap
    }
    pub fn gainmap_present(&self) -> bool {
        self.gainmap_present
    }
    pub fn io_stats(&self) -> IOStats {
        self.io_stats
    }
    pub fn compression_format(&self) -> CompressionFormat {
        self.compression_format
    }
    /// Returns true if the source selected by the last successful call to [`Decoder::parse()`]
    /// can be decoded with the native AV1 decoder (`CodecChoice::Native`). Always false if the
    /// `native_av1` feature is disabled.
    ///
    /// This is determined cheaply from the container and the AV1 sequence headers (from the
    /// `av1C` property or from the first bytes of the payload when available), without parsing
    /// the rest of the AV1 bitstream. Successfully decoding the image with the native AV1 decoder
    /// is not guaranteed even if this is true (for example if the AV1 bitstream is invalid).
    pub fn native_decodable(&self) -> bool {
        self.parsing_complete() && self.native_decodable
    }

    fn parsing_complete(&self) -> bool {
        self.parse_state == ParseState::Complete
    }

    #[cfg(feature = "capi")]
    pub(crate) fn parsed_current_io(&self) -> bool {
        self.parsed_current_io
    }

    pub fn set_io_file(&mut self, filename: &String) -> AvifResult<()> {
        self.set_io(Box::new(DecoderFileIO::create(filename)?));
        Ok(())
    }

    pub fn set_io_vec(&mut self, data: Vec<u8>) {
        self.set_io(Box::new(DecoderMemoryIO { data }));
    }

    /// # Safety
    ///
    /// When `data` is non-null and `size <= isize::MAX as usize`:
    /// - If `size > 0`, `data` must point to `size` initialized bytes within a single allocated
    ///   object.
    /// - The memory referenced by `data` must remain valid and not be mutated or freed until
    ///   `self` is dropped or its IO source is replaced (via `set_io*`).
    // Unsafe is required to wrap a caller-owned raw byte pointer for the C API
    // (`avifDecoderSetIOMemory`).
    #[allow(unsafe_code)]
    pub unsafe fn set_io_raw(&mut self, data: *const u8, size: usize) -> AvifResult<()> {
        if data.is_null() || size > isize::MAX as usize {
            return AvifError::invalid_argument();
        }
        // SAFETY: `data` is non-null and `size <= isize::MAX as usize` (checked above), and the
        // caller upholds that `data` is valid for reads of `size` initialized, immutable bytes for
        // as long as this IO remains attached to `self`.
        let raw_io = unsafe { DecoderRawIO::create(data, size) };
        self.set_io(Box::new(raw_io));
        Ok(())
    }

    pub fn set_io(&mut self, io: GenericIO) {
        self.set_io_impl(Some(io));
    }

    pub fn clear_io(&mut self) {
        self.set_io_impl(None);
    }

    fn set_io_impl(&mut self, io: Option<GenericIO>) {
        self.io = io;
        self.parse_state = ParseState::None;
        #[cfg(feature = "capi")]
        {
            self.parsed_current_io = false;
        }
    }

    fn find_alpha_item(&mut self, color_item_index: u32) -> AvifResult<Option<u32>> {
        let color_item = self.items.get(&color_item_index).unwrap();
        if let Some(item) = self.items.iter().find(|x| {
            !x.1.should_skip()
                && x.1.aux_for_id.contains(&color_item.id)
                && x.1.is_auxiliary_alpha()
        }) {
            return Ok(Some(*item.0));
        }
        if !color_item.is_grid_item() || color_item.source_item_ids.is_empty() {
            return Ok(None);
        }
        // If color item is a grid, check if there is an alpha channel which is represented as an
        // auxl item to each color tile item.
        let mut alpha_item_indices: Vec<u32> = create_vec_exact(color_item.source_item_ids.len())?;
        for color_grid_item_id in &color_item.source_item_ids {
            match self
                .items
                .iter()
                .find(|x| x.1.aux_for_id.contains(color_grid_item_id) && x.1.is_auxiliary_alpha())
            {
                Some(item) => alpha_item_indices.try_push(*item.0)?,
                None => {
                    if alpha_item_indices.is_empty() {
                        return Ok(None);
                    } else {
                        return AvifError::bmff_parse_failed(
                            "Some tiles but not all have an alpha auxiliary image item",
                        );
                    }
                }
            }
        }

        // Make up an alpha item for convenience. For the item_id, choose the first id that is not
        // found in the actual image. In the very unlikely case that all the item ids are used,
        // treat this as an image without alpha channel.
        let alpha_item_id = match (1..u32::MAX).find(|&id| !self.items.contains_key(&id)) {
            Some(id) => id,
            None => return Ok(None),
        };
        let first_item_id = alpha_item_indices
            .first()
            .ok_or(AvifError::BmffParseFailed("missing alpha item".into()))?;
        let first_item = self.items.get(first_item_id).unwrap();
        let properties = match first_item.codec_config() {
            Some(config) => try_vec_exact![ItemProperty::CodecConfiguration(config.try_clone()?)]?,
            None => return Ok(None),
        };
        let alpha_item = Item {
            id: alpha_item_id,
            item_type: b"grid".into(),
            width: color_item.width,
            height: color_item.height,
            source_item_ids: alpha_item_indices,
            properties,
            is_made_up: true,
            ..Item::default()
        };
        self.tile_info[DecodingItem::ALPHA.usize()].grid =
            self.tile_info[DecodingItem::COLOR.usize()].grid;
        self.items.insert(alpha_item_id, alpha_item);
        Ok(Some(alpha_item_id))
    }

    fn harvest_and_validate_gainmap_properties(
        &mut self,
        gainmap_id: u32,
        tonemap_id: u32,
        tonemap_properties: Option<&[ItemProperty]>,
        #[allow(unused_variables)] color_item_id: u32, // This parameter is unused in some configurations.
    ) -> AvifResult<()> {
        let gainmap_item = self
            .items
            .get(&gainmap_id)
            .ok_or(AvifError::InvalidToneMappedImage("".into()))?;
        // ISO/IEC 23008-12:2024/AMD 1:2024(E) (HEIF), Section 6.6.2.4.1:
        // The gain map input image shall be associated with a 'colr' item property of type 'nclx'
        // which indicates any transformations that the encoder has done to improve compression.
        // In this item property, colour_primaries and transfer_characteristics shall be set to 2.
        if let Some(nclx) = find_nclx(&gainmap_item.properties)? {
            self.gainmap.image.color_primaries = nclx.color_primaries;
            self.gainmap.image.transfer_characteristics = nclx.transfer_characteristics;
            self.gainmap.image.matrix_coefficients = nclx.matrix_coefficients;
            self.gainmap.image.yuv_range = nclx.yuv_range;
        }

        // Find and adopt all colr boxes "at most one for a given value of colour type"
        // (HEIF 6.5.5.1, from Amendment 3). Accept one of each type, and bail out if more than one
        // of a given type is provided.
        let tonemap_item = self
            .items
            .get(&tonemap_id)
            .ok_or(AvifError::InvalidToneMappedImage("".into()))?;
        let tonemap_properties = tonemap_properties.unwrap_or(&tonemap_item.properties);
        if let Some(nclx) = find_nclx(tonemap_properties)? {
            self.gainmap.alt_color_primaries = nclx.color_primaries;
            self.gainmap.alt_transfer_characteristics = nclx.transfer_characteristics;
            self.gainmap.alt_matrix_coefficients = nclx.matrix_coefficients;
            self.gainmap.alt_yuv_range = nclx.yuv_range;
        }
        if let Some(icc) = find_icc(tonemap_properties)? {
            self.gainmap.alt_icc = icc.try_clone()?;
        }

        if let Some(clli) = tonemap_item.clli() {
            self.gainmap.alt_clli = *clli;
        }
        if let Some(pixi) = tonemap_item.pixi() {
            self.gainmap.alt_plane_count = pixi.planes.len() as u8;
            self.gainmap.alt_plane_depth = pixi
                .planes
                .first()
                .ok_or(AvifError::InvalidToneMappedImage("".into()))?
                .depth;
        }
        // HEIC files created by Apple do not conform to these validation rules so skip them when
        // HEIC is enabled.
        #[cfg(not(feature = "heic"))]
        {
            if let Some(ispe) = find_property!(tonemap_properties, ImageSpatialExtents) {
                let color_item = self
                    .items
                    .get(&color_item_id)
                    .ok_or(AvifError::InvalidToneMappedImage("".into()))?;
                // In MinimizedImageBox and spec-compliant meta boxes, tmap reflects the
                // post-rotation base dimensions, while meta boxes from libavif/crabbyavif may
                // store the pre-rotation base dimensions.
                let swaps_dims = find_property!(&color_item.properties, ImageRotation)
                    .is_some_and(|angle| *angle % 2 == 1);
                let matches_expected = (ispe.width == color_item.width
                    && ispe.height == color_item.height)
                    || (swaps_dims
                        && ispe.width == color_item.height
                        && ispe.height == color_item.width);
                if !matches_expected {
                    return AvifError::invalid_tone_mapped_image(
                        "Box[tmap] ispe property width/height does not match base image",
                    );
                }
            } else {
                return AvifError::invalid_tone_mapped_image(
                    "Box[tmap] missing mandatory ispe property",
                );
            }
            // HEIC files created by Apple have some of these properties set in the Tonemap item.
            // So these checks are skipped when HEIC is enabled.
            if find_property!(tonemap_properties, PixelAspectRatio).is_some()
                || find_property!(tonemap_properties, CleanAperture).is_some()
                || find_property!(tonemap_properties, ImageRotation).is_some()
                || find_property!(tonemap_properties, ImageMirror).is_some()
            {
                return AvifError::invalid_tone_mapped_image("");
            }
        }
        Ok(())
    }

    fn search_exif_or_xmp_metadata(
        items: &mut Items,
        color_item_index: Option<u32>,
        settings: &Settings,
        io: &mut GenericIO,
        image: &mut Image,
    ) -> AvifResult<()> {
        if !settings.ignore_exif {
            if let Some(exif) = items.iter_mut().rfind(|x| x.1.is_exif(color_item_index)) {
                let mut stream = exif.1.stream(io)?;
                match exif::parse(&mut stream) {
                    Ok(()) => {
                        image
                            .exif
                            .try_extend_from_slice(stream.get_slice(stream.bytes_left()?)?)?;
                    }
                    Err(AvifError::InvalidExifPayload) => {
                        if settings.strictness.exif_valid() {
                            return Err(AvifError::InvalidExifPayload);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        if !settings.ignore_xmp {
            if let Some(xmp) = items.iter_mut().rfind(|x| x.1.is_xmp(color_item_index)) {
                let mut stream = xmp.1.stream(io)?;
                image
                    .xmp
                    .try_extend_from_slice(stream.get_slice(stream.bytes_left()?)?)?;
            }
        }
        Ok(())
    }

    fn generate_tiles(
        &mut self,
        item_id: u32,
        decoding_item: DecodingItem,
    ) -> AvifResult<Vec<Tile>> {
        let item = self
            .items
            .get(&item_id)
            .ok_or(AvifError::MissingImageItem)?;
        let mut tiles: Vec<Tile> = Vec::new();
        if item.is_sample_transform_item() {
            return Ok(tiles);
        }
        // When exposing multiple thumbnails, `image_count` indexes the thumbnails rather than
        // progressive layers (`progressive_state` is `Unavailable`), and each thumbnail is decoded
        // in a single step from `samples[0]`. Keep the full item payload in a single sample
        // instead of splitting `a1lx` layers into separate progressive samples.
        let allow_progressive = self.settings.allow_progressive
            && !(self.source == Source::Thumbnail && self.thumbnail_item_ids.len() > 1);
        if item.source_item_ids.is_empty() {
            if item.size == 0 {
                return AvifError::missing_image_item();
            }
            let mut tile = Tile::create_from_item(
                self.items.get_mut(&item_id).unwrap(),
                allow_progressive,
                self.settings.image_count_limit,
                self.io.unwrap_ref().size_hint(),
            )?;
            tile.input.decoding_item = decoding_item;
            tiles.try_push(tile)?;
        } else {
            if !self.tile_info[decoding_item.usize()].is_derived_image() {
                return AvifError::invalid_image_grid(
                    "dimg items were found but image is not a derived image.",
                );
            }
            let source_item_ids = std::mem::take(
                &mut self
                    .items
                    .get_mut(&item_id)
                    .ok_or(AvifError::MissingImageItem)?
                    .source_item_ids,
            );
            let fill_res: AvifResult<bool> = (|| {
                tiles.try_reserve_vec_exact(source_item_ids.len())?;
                let mut progressive = true;
                for &derived_item_id in &source_item_ids {
                    if derived_item_id == item_id {
                        return AvifError::invalid_image_grid("self-referential derived item");
                    }
                    let derived_item = self
                        .items
                        .get_mut(&derived_item_id)
                        .ok_or(AvifError::InvalidImageGrid("missing derived item".into()))?;
                    let mut tile = Tile::create_from_item(
                        derived_item,
                        allow_progressive,
                        self.settings.image_count_limit,
                        self.io.unwrap_ref().size_hint(),
                    )?;
                    tile.input.decoding_item = decoding_item;
                    tiles.try_push(tile)?;
                    progressive = progressive && derived_item.progressive;
                }
                Ok(progressive)
            })();
            if let Some(parent_item) = self.items.get_mut(&item_id) {
                parent_item.source_item_ids = source_item_ids;
            }
            let progressive = fill_res?;

            if decoding_item == DecodingItem::COLOR && progressive {
                // Propagate the progressive status to the top-level item.
                self.items.get_mut(&item_id).unwrap().progressive = true;
            }
        }
        self.tile_info[decoding_item.usize()].tile_count = u32_from_usize(tiles.len())?;
        Ok(tiles)
    }

    fn harvest_cicp_from_sequence_header(&mut self) -> AvifResult<()> {
        let decoding_item = DecodingItem::COLOR;
        let tile_index = 0;
        let Some(tile) = self.tiles[decoding_item.usize()].get(tile_index) else {
            return Ok(());
        };

        match &tile.codec_config {
            // For HEVC, the CICP values were parsed from the VUI of the SPS in the codec
            // configuration.
            CodecConfiguration::Hevc(config) => {
                self.image.color_primaries = config.color_primaries;
                self.image.transfer_characteristics = config.transfer_characteristics;
                self.image.matrix_coefficients = config.matrix_coefficients;
                self.image.yuv_range = config.yuv_range;
                return Ok(());
            }
            // For AV2, the CICP values were parsed from the Content Interpretation OBU in av2C.
            #[cfg(feature = "avm")]
            CodecConfiguration::Av2(config) => {
                self.image.color_primaries = config.color_primaries;
                self.image.transfer_characteristics = config.transfer_characteristics;
                self.image.matrix_coefficients = config.matrix_coefficients;
                self.image.yuv_range = config.yuv_range;
                return Ok(());
            }
            // For AV1, the CICP values are parsed from the sequence header OBU in the first sample.
            CodecConfiguration::Av1(_) => {}
            #[cfg(feature = "jpegxl")]
            CodecConfiguration::JpegXl(_) => return Ok(()),
        }

        if let Some(sequence_header) =
            self.find_sequence_header_in_sample(decoding_item, tile_index)?
        {
            self.image.color_primaries = sequence_header.color_primaries;
            self.image.transfer_characteristics = sequence_header.transfer_characteristics;
            self.image.matrix_coefficients = sequence_header.matrix_coefficients;
            self.image.yuv_range = sequence_header.yuv_range;
        }
        Ok(())
    }

    // Looks for an AV1 sequence header at the beginning of the first sample of the given tile,
    // reading increasingly more bytes. Returns None if no sequence header was found.
    fn find_sequence_header_in_sample(
        &mut self,
        decoding_item: DecodingItem,
        tile_index: usize,
    ) -> AvifResult<Option<Av1SequenceHeader>> {
        for search_size in (64..4096).step_by(64) {
            self.prepare_sample(
                /*image_index=*/ 0,
                decoding_item,
                tile_index,
                Some(search_size),
            )?;
            let io = &mut self.io.unwrap_mut();
            let sample = self.tiles[decoding_item.usize()]
                .get(tile_index)
                .and_then(|tile| tile.input.samples.first())
                .ok_or(AvifError::BmffParseFailed("missing sample".into()))?;
            let item_data_buffer = if sample.item_id == 0 {
                &None
            } else {
                &self.items.get(&sample.item_id).unwrap().data_buffer
            };
            if let Ok(sequence_header) = Av1SequenceHeader::parse_from_obus(sample.partial_data(
                io,
                item_data_buffer,
                min(search_size, sample.size),
            )?) {
                return Ok(Some(sequence_header));
            }
            if search_size >= sample.size {
                break; // The whole sample was searched.
            }
        }
        Ok(None)
    }

    // Returns true if the AV1 sequence header of the given tile signals multiple layers. The
    // sequence header is taken from the configOBUs of the av1C property if any, or from the
    // beginning of the first sample of the tile otherwise. Returns false if no sequence header
    // could be found or read.
    fn tile_has_multiple_layers(&mut self, decoding_item: DecodingItem, tile_index: usize) -> bool {
        let Some(tile) = self.tiles[decoding_item.usize()].get(tile_index) else {
            return false;
        };
        let CodecConfiguration::Av1(av1_config) = &tile.codec_config else {
            return false;
        };
        // See https://aomediacodec.github.io/av1-isobmff/v1.2.0.html#av1codecconfigurationbox-syntax.
        // configOBUs start after the first 4 bytes of the av1C box payload.
        if let Some(config_obus) = av1_config
            .raw_data
            .as_deref()
            .and_then(|data| data.get(4..))
            .filter(|x| !x.is_empty())
        {
            if let Ok(sequence_header) = Av1SequenceHeader::parse_from_obus(config_obus) {
                return sequence_header.has_multiple_layers();
            }
        }
        matches!(
            self.find_sequence_header_in_sample(decoding_item, tile_index),
            Ok(Some(sequence_header)) if sequence_header.has_multiple_layers()
        )
    }

    // Returns true if the still image prepared by prepare_still_image_item() can be decoded with
    // the native AV1 decoder. See native_decodable().
    fn is_still_image_native_decodable(&mut self) -> bool {
        if !cfg!(feature = "native_av1") {
            return false;
        }
        for decoding_item in DecodingItem::ALL {
            let tiles = &self.tiles[decoding_item.usize()];
            if tiles.is_empty() {
                continue;
            }
            for tile in tiles {
                // Each tile must be a single AV1 payload, without any layer or operating point
                // selection.
                let [sample] = tile.input.samples.as_slice() else {
                    return false;
                };
                if !matches!(tile.codec_config, CodecConfiguration::Av1(_))
                    || tile.operating_point != 0
                    || tile.input.all_layers
                {
                    return false;
                }
                // Layered (including progressive) image items are signaled with the a1lx property.
                // Layer selection with the lsel property is detected through all_layers above.
                match self.items.get(&sample.item_id) {
                    Some(item) if item.a1lx().is_none() => {}
                    _ => return false,
                }
            }
            // The tiles of a grid share the same codec configuration so only check the sequence
            // header of the first one, to keep this cheap.
            if self.tile_has_multiple_layers(decoding_item, 0) {
                return false;
            }
        }
        true
    }

    // Populates the source item ids for a derived image item.
    // These are the ids that are in the item's `dimg` box.
    fn populate_source_item_ids(&mut self, item_id: u32) -> AvifResult<()> {
        if !self.items.get(&item_id).unwrap().is_derived_image_item() {
            return Ok(());
        }

        // The input items are recorded on the derived item in 'dimg' order while the
        // 'iref' box is parsed.
        let source_item_ids = match self.items.get(&item_id) {
            Some(item) => &item.source_item_ids,
            None => return AvifError::unknown_error(""),
        };
        if source_item_ids.is_empty() {
            return Ok(());
        }
        let mut first_codec_config: Option<CodecConfiguration> = None;
        let mut first_icc: Option<std::sync::Arc<Vec<u8>>> = None;
        let mut first_nclx: Option<Nclx> = None;
        for dimg_item_id in source_item_ids {
            let dimg_item = self
                .items
                .get(dimg_item_id)
                .ok_or(AvifError::InvalidImageGrid("".into()))?;
            if dimg_item.should_skip() {
                return AvifError::not_implemented();
            }
            if dimg_item.is_image_codec_item() {
                if first_codec_config.is_none() {
                    first_codec_config = Some(
                        dimg_item
                            .codec_config()
                            .ok_or(AvifError::BmffParseFailed(
                                "missing codec config property".into(),
                            ))?
                            .try_clone()?,
                    );
                }
                if first_icc.is_none() {
                    first_icc = match find_icc_shared(&dimg_item.properties)? {
                        Some(icc) => {
                            // Cloning Arc only increments an atomic refcount to share the ICC
                            // profile across derived items.
                            #[allow(clippy::disallowed_methods)]
                            Some(std::sync::Arc::clone(icc))
                        }
                        None => None,
                    };
                }
                if first_nclx.is_none() {
                    first_nclx = find_nclx(&dimg_item.properties)?.copied();
                }
            }
        }
        let item = self.items.get_mut(&item_id).unwrap();
        if let Some(first_codec_config) = first_codec_config {
            if item.codec_config().is_none() {
                // Adopt the configuration property of the first tile.
                // validate_properties() later makes sure they are all equal.
                item.properties
                    .try_push(ItemProperty::CodecConfiguration(first_codec_config))?;
            }
        }
        if item.is_grid_item() || item.is_overlay_item() {
            // For grid and overlay items, adopt the icc color profile and the nclx of the first
            // tile if it is not explicitly specified for the overall grid.
            if let Some(first_icc) = first_icc {
                if find_icc(&item.properties)?.is_none() {
                    item.properties.try_push(ItemProperty::ColorInformation(
                        ColorInformation::Icc(first_icc),
                    ))?;
                }
            }
            if let Some(first_nclx) = first_nclx {
                if find_nclx(&item.properties)?.is_none() {
                    item.properties.try_push(ItemProperty::ColorInformation(
                        ColorInformation::Nclx(first_nclx),
                    ))?;
                }
            }
        }
        Ok(())
    }

    fn validate_source_items(&self, item_id: u32, tile_info: &TileInfo) -> AvifResult<()> {
        let item = self.items.get(&item_id).unwrap();
        let source_items: Vec<_> = item
            .source_item_ids
            .iter()
            .map(|id| self.items.get(id).unwrap())
            .try_collect()?;
        if item.is_grid_item() {
            let tile_count = tile_info.grid_tile_count()? as usize;
            if source_items.len() != tile_count {
                return AvifError::invalid_image_grid("expected number of tiles not found");
            }
            // MIAF allows grids of iden items, but we don't support them.
            // See ISO/IEC 23000-22:2024, section 7.3.11.1.
            if source_items
                .iter()
                .any(|item| !item.is_image_codec_item() && !item.is_identity_item())
            {
                return AvifError::invalid_image_grid("invalid grid items");
            }
            if source_items.iter().any(|item| item.is_identity_item()) {
                return AvifError::not_implemented();
            }
        } else if item.is_overlay_item() {
            if source_items.is_empty() {
                return AvifError::bmff_parse_failed("no dimg items found for iovl");
            }
            // MIAF allows overlays of grid or iden items, but we don't support them.
            // See ISO/IEC 23000-22:2024, section 7.3.11.1.
            if source_items.iter().any(|item| {
                !item.is_image_codec_item() && !item.is_grid_item() && !item.is_identity_item()
            }) {
                return AvifError::invalid_image_grid("invalid overlay items");
            }
            if source_items
                .iter()
                .any(|item| item.is_grid_item() || item.is_identity_item())
            {
                return AvifError::not_implemented();
            }
        } else if item.is_identity_item() {
            if source_items.len() != 1 {
                return AvifError::bmff_parse_failed(format!(
                    "invalid dimg items found for iden (expected 1 found {})",
                    source_items.len()
                ));
            }
        } else if item.is_tone_mapped_item() {
            if source_items.len() != 2 {
                return AvifError::invalid_tone_mapped_image("expected tmap to have 2 dimg items");
            }
            if !source_items
                .iter()
                .all(|item| item.is_image_codec_item() || item.is_grid_item())
            {
                return AvifError::invalid_image_grid("invalid tmap items");
            }
        } else if item.is_sample_transform_item() {
            if source_items.len() > 32 {
                return AvifError::invalid_image_grid(
                    "expected sato to between 0 and 32 dimg items",
                );
            }
            if source_items.len() > DecodingItem::MAX_EXTRA_INPUTS {
                return AvifError::not_implemented();
            }
            if !source_items
                .iter()
                .all(|item| item.is_image_codec_item() || item.is_grid_item())
            {
                return AvifError::invalid_image_grid("invalid sato items");
            }
        }
        Ok(())
    }

    // Finds the best item corresponding to the given item_id using the altr group if present
    // (finds the first supported alternative in the altr group). Parses the item and returns its
    // id, which may be different from the passed item_id if an altr group was used.
    fn find_and_parse_item(
        &mut self,
        item_id: u32,
        decoding_item: DecodingItem,
        ftyp: &FileTypeBox,
        meta: &MetaBox,
    ) -> AvifResult<u32> {
        let altr_group = meta
            .grpl
            .iter()
            .find(|g| g.grouping_type == b"altr" && g.entity_ids.contains(&item_id));
        let single_item_id = [item_id];
        let item_ids: &[u32] = match altr_group {
            Some(altr_group) => &altr_group.entity_ids,
            None => &single_item_id,
        };
        let requested_item_id = item_id;
        for item_id in item_ids {
            if let Some(item) = self.items.get(item_id) {
                if item.should_skip()
                    || !item.is_image_item()
                    || (item.is_tone_mapped_item() && !ftyp.has_tmap())
                    || (item.is_sample_transform_item() && !self.settings.allow_sample_transform)
                    // Thumbnails are not used as alternatives from an altr group, but an item
                    // that is explicitly requested (e.g. a primary item that also happens to be
                    // a thumbnail of another item) is decoded as is.
                    || (self.source != Source::Thumbnail
                        && *item_id != requested_item_id
                        && !item.thumbnail_for_id.is_empty())
                {
                    continue;
                }
                match self.read_and_parse_item(*item_id, decoding_item) {
                    Ok(()) => return Ok(*item_id),
                    Err(AvifError::NotImplemented) => continue,
                    Err(err) => return Err(err),
                }
            }
        }
        AvifError::no_content()
    }

    // Resolves a chain of 'iden' (identity transformation) derived image items to the underlying
    // non-identity image item, iteratively composing transformative properties from the innermost
    // item outward. Returns the resolved item ID and, if any 'iden' items were traversed, a copy
    // of the resolved item's properties with its transformative properties replaced by the
    // composed ones.
    //
    // ISO/IEC 23008-12 (HEIF) Section 6.3 ("Derivation of an output image of an image item"):
    //   - For a coded image item, the reconstructed image is the output of the decoding process;
    //     for a derived image item, the operation of the derived image item is applied to its
    //     input images to form the reconstructed image.
    //   - "The output image of an image item is derived from the reconstructed image of the image
    //     item as follows: if the image item has no transformative item properties, the output
    //     image is identical to the reconstructed image; otherwise..." its sequence of
    //     transformative item properties is applied to the reconstructed image.
    //
    // ISO/IEC 23008-12 (HEIF) Section 6.6.1 ("Derived images and derived image items - General"):
    //   "The image items used as input to a derived image item are output images of other image
    //   items, which may be coded image items or derived image items. The output image of a
    //   derived image item is obtained, also as defined in 6.3, by applying transformative item
    //   properties to the reconstructed image."
    //
    // ISO/IEC 23008-12 (HEIF) Section 6.6.2.1 ("Identity derivation"):
    //   "A derived image item of the item_type value 'iden' (identity transformation) may be used
    //   when it is desired to use transformative properties to derive an image item. The derived
    //   image item shall have no item body (i.e. no extents), and reference_count for the 'dimg'
    //   item reference of a 'iden' derived image item shall be equal to 1."
    //
    // Note on MIAF: ISO/IEC 23000-22 Section 7.3.11.2 states:
    //   "Any derived image item of the item_type value 'iden' shall not be derived from an image
    //   item of item_type value 'iden'."
    // However, even in MIAF both a coded/derived base item and a single 'iden' item derived from
    // it may each carry transformative properties that compose iteratively, and general HEIF
    // ('mif1'/'heic') as well as non-strict AVIF files in the wild allow chaining multiple 'iden'
    // items.
    fn resolve_identity_item(
        &self,
        mut item_id: u32,
    ) -> AvifResult<(u32, Option<Vec<ItemProperty>>)> {
        // Collect the chain of identity items, from the outermost one.
        let mut identity_item_ids: Vec<u32> = Vec::new();
        loop {
            let item = self.items.get(&item_id).unwrap();
            if !item.is_identity_item() {
                break;
            }
            if identity_item_ids.contains(&item_id) {
                return AvifError::bmff_parse_failed("cycle in iden items");
            }
            identity_item_ids.try_push(item_id)?;
            item_id = *item
                .source_item_ids
                .first()
                .ok_or(AvifError::BmffParseFailed("missing dimg for iden".into()))?;
            if !self.items.contains_key(&item_id) {
                return AvifError::bmff_parse_failed("missing dimg item for iden");
            }
        }
        if identity_item_ids.is_empty() {
            return Ok((item_id, None));
        }
        // The transformative properties of each item in the chain apply to the output of the
        // item it derives from, starting from the coded item. Compute the equivalent
        // transformative properties for the resolved item without mutating `self.items`, since
        // multiple items (for example thumbnails or chained `iden` items) may reference the same
        // underlying item.
        let item = self.items.get(&item_id).unwrap();
        let mut levels: Vec<&[ItemProperty]> = Vec::new();
        if has_transformative_properties(&item.properties) {
            levels.try_push(&item.properties)?;
        }
        for identity_item_id in identity_item_ids.iter().rev() {
            let properties = &self.items.get(identity_item_id).unwrap().properties;
            if has_transformative_properties(properties) {
                levels.try_push(properties)?;
            }
        }
        let transformative_properties = match levels.as_slice() {
            [] => Vec::new(),
            // Copy the properties as is, to support fractional clean apertures.
            [level] => {
                let mut transformative_properties = Vec::new();
                replace_transformative_properties(level, &mut transformative_properties)?;
                transformative_properties
            }
            _ => {
                let mut transformation = Transformation::create(item.width, item.height);
                for properties in levels {
                    transformation.apply(properties)?;
                }
                transformation.properties()?
            }
        };
        let mut properties = create_vec_exact(checked_add!(
            item.properties.len(),
            transformative_properties.len()
        )?)?;
        for property in &item.properties {
            if !matches!(
                property,
                ItemProperty::ImageRotation(_)
                    | ItemProperty::ImageMirror(_)
                    | ItemProperty::CleanAperture(_)
            ) {
                properties.try_push(property.try_clone()?)?;
            }
        }
        replace_transformative_properties(&transformative_properties, &mut properties)?;
        Ok((item_id, Some(properties)))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_samples_and_populate_image_properties(
        tiles: &[Vec<Tile>; DecodingItem::COUNT],
        color_properties: &[ItemProperty],
        alpha_properties: Option<&Vec<ItemProperty>>,
        gainmap_properties: Option<&Vec<ItemProperty>>,
        is_sample_transform: bool,
        update_io_stats: bool,
        io_stats: &mut IOStats,
        image: &mut Image,
        compression_format: &mut CompressionFormat,
    ) -> AvifResult<bool> {
        // Check validity of samples.
        for tiles in tiles {
            for tile in tiles {
                for sample in &tile.input.samples {
                    if sample.size == 0 {
                        return AvifError::bmff_parse_failed("sample has invalid size.");
                    }
                    // The item_idx checks is to try to mimic libavif's behavior
                    // which only takes into account the size of the item whose id
                    // is in the pitm box.
                    if update_io_stats && tile.input.decoding_item.item_idx <= 1 {
                        match tile.input.decoding_item.category {
                            Category::Color => {
                                checked_incr!(io_stats.color_obu_size, sample.size)
                            }
                            Category::Alpha => {
                                checked_incr!(io_stats.alpha_obu_size, sample.size)
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // Find and adopt all colr boxes "at most one for a given value of colour type"
        // (HEIF 6.5.5.1, from Amendment 3) Accept one of each type, and bail out if more than one
        // of a given type is provided.
        let mut cicp_set = false;

        if let Some(nclx) = find_nclx(color_properties)? {
            image.color_primaries = nclx.color_primaries;
            image.transfer_characteristics = nclx.transfer_characteristics;
            image.matrix_coefficients = nclx.matrix_coefficients;
            image.yuv_range = nclx.yuv_range;
            cicp_set = true;
        }
        if let Some(icc) = find_icc(color_properties)? {
            image.icc = icc.try_clone()?;
        }

        image.clli = find_property!(color_properties, ContentLightLevelInformation).copied();
        image.pasp = find_property!(color_properties, PixelAspectRatio).copied();
        image.clap = find_property!(color_properties, CleanAperture).copied();
        image.irot_angle = find_property!(color_properties, ImageRotation).copied();
        image.imir_axis = find_property!(color_properties, ImageMirror).copied();

        if let Some(alpha_properties) = alpha_properties {
            // The 'clap', 'irot' and 'imir' transformative properties should be applied to the
            // alpha auxiliary image item before considering it a plane of the color image item.
            // Alternatively, inequality with the transformative properties attached to the
            // color image item should be treated as AVIF_RESULT_NOT_IMPLEMENTED.
            // The latter is easier and is the behavior of libavif and CrabbyAvif.

            let alpha_clap = find_property!(alpha_properties, CleanAperture);
            let alpha_irot = find_property!(alpha_properties, ImageRotation);
            let alpha_imir = find_property!(alpha_properties, ImageMirror);
            if alpha_clap.is_none() && alpha_irot.is_none() && alpha_imir.is_none() {
                // However, libavif up to version 1.3.0 generated images lacking transformative
                // property associations with alpha auxiliary image items, so be lenient on
                // their absence for backward compatibility with previously generated images.
            } else if image.clap != alpha_clap.copied()
                || image.irot_angle != alpha_irot.copied()
                || image.imir_axis != alpha_imir.copied()
            {
                return AvifError::not_implemented();
            }
            if let Some(alpx) = find_property!(alpha_properties, AlphaInformation) {
                let alpha_depth = find_property!(alpha_properties, PixelInformation)
                    .and_then(|pixi| pixi.planes.first())
                    .map(|plane| Ok(plane.depth))
                    .unwrap_or_else(|| depth_from_properties(alpha_properties, "alpha"))?;
                alpx.validate_for_depth(alpha_depth)?;
            }
        }

        if let Some(pixi) = find_property!(color_properties, PixelInformation) {
            if let Some(alpha_plane) = pixi
                .planes
                .iter()
                .find(|plane| plane.channel_idc == Some(ChannelIdc::Alpha))
            {
                if image.alpha_present {
                    // TODO: b/456440247 - Handle multiple alpha planes.
                    return AvifError::not_implemented();
                }
                image.alpha_present = true;
                image.alpha_premultiplied =
                    if let Some(alpx) = find_property!(color_properties, AlphaInformation) {
                        alpx.validate_for_depth(alpha_plane.depth)?;
                        alpx.is_premultiplied
                    } else {
                        false
                    };
            } else if let (Some(alpx), Some(plane)) = (
                find_property!(color_properties, AlphaInformation),
                pixi.planes.first(),
            ) {
                alpx.validate_for_depth(plane.depth)?;
            }
        } else if let Some(alpx) = find_property!(color_properties, AlphaInformation) {
            alpx.validate_for_depth(depth_from_properties(color_properties, "color")?)?;
        }

        if let Some(gainmap_properties) = gainmap_properties {
            // Ensure that the bitstream contains the same 'pasp', 'clap', 'irot and 'imir'
            // properties for both the base and gain map image items.
            if image.pasp != find_property!(gainmap_properties, PixelAspectRatio).copied()
                || image.clap != find_property!(gainmap_properties, CleanAperture).copied()
                || image.irot_angle != find_property!(gainmap_properties, ImageRotation).copied()
                || image.imir_axis != find_property!(gainmap_properties, ImageMirror).copied()
            {
                return AvifError::decode_gain_map_failed();
            }
        }

        let codec_config = find_property!(color_properties, CodecConfiguration)
            .ok_or(AvifError::BmffParseFailed("".into()))?;
        image.depth = depth_from_properties(color_properties, "color")?;
        // A sample transform item can have a depth different from its input images (which is where
        // the codec config comes from). The depth from the pixi property should be used instead.
        if is_sample_transform {
            if let Some(pixi) = find_property!(color_properties, PixelInformation) {
                image.depth = pixi
                    .planes
                    .first()
                    .ok_or(AvifError::BmffParseFailed("".into()))?
                    .depth;
            }
        }

        image.yuv_format = pixel_format_from_properties(color_properties, "color")?;
        image.chroma_sample_position = codec_config.chroma_sample_position();
        *compression_format = codec_config.compression_format();

        Ok(cicp_set)
    }

    fn prepare_still_image_item(
        &mut self,
        color_item_id: u32,
        allow_gainmap: bool,
        update_io_stats: bool,
    ) -> AvifResult<bool> {
        self.tile_info = Default::default();
        self.tiles = Default::default();
        self.extra_inputs = Default::default();
        self.gainmap = Default::default();
        self.gainmap_present = false;
        let image_sequence_track_present = self.image.image_sequence_track_present;
        self.image = Image {
            image_sequence_track_present,
            ..Image::default()
        };

        let (color_item_id, mut resolved_color_properties) =
            self.resolve_identity_item(color_item_id)?;
        self.read_and_parse_item(color_item_id, DecodingItem::COLOR)?;

        let mut item_ids: [u32; DecodingItem::COUNT] = [0; DecodingItem::COUNT];
        item_ids[DecodingItem::COLOR.usize()] = color_item_id;

        let primary_item = self.items.get(&color_item_id).unwrap();
        if primary_item.is_tone_mapped_item() {
            if !allow_gainmap {
                return AvifError::not_implemented();
            }
            // validate_source_items() guarantees that tmap has two source item ids.
            let base_item_id = *primary_item
                .source_item_ids
                .first()
                .ok_or(AvifError::InvalidToneMappedImage("".into()))?;
            let gainmap_id = *primary_item
                .source_item_ids
                .get(1)
                .ok_or(AvifError::InvalidToneMappedImage("".into()))?;

            // Set the color item it to the base image and reparse it.
            item_ids[DecodingItem::COLOR.usize()] = base_item_id;
            self.read_and_parse_item(base_item_id, DecodingItem::COLOR)?;

            // Parse the gainmap, making sure it's valid.
            self.read_and_parse_item(gainmap_id, DecodingItem::GAINMAP)?;

            self.harvest_and_validate_gainmap_properties(
                gainmap_id,
                /* tonemap_id= */ color_item_id,
                resolved_color_properties.as_deref(),
                item_ids[DecodingItem::COLOR.usize()],
            )?;
            resolved_color_properties = None;

            // Callers (e.g. Android's SkCrabbyAvifCodec) typically check and bound their memory
            // allocations based on the base image dimensions only. So ignore gain maps that are
            // larger than the base image in either dimension, and treat the image as if it did
            // not have a gain map. Grid items are decoded to the grid output dimensions, which
            // may differ from the ispe dimensions, so account for both.
            let base_item = self
                .items
                .get(&base_item_id)
                .ok_or(AvifError::InvalidToneMappedImage("".into()))?;
            let gainmap_item = self
                .items
                .get(&gainmap_id)
                .ok_or(AvifError::InvalidToneMappedImage("".into()))?;
            let mut base_dimensions = (base_item.width, base_item.height);
            let base_tile_info = &self.tile_info[DecodingItem::COLOR.usize()];
            if base_tile_info.is_grid() {
                base_dimensions.0 = min(base_dimensions.0, base_tile_info.grid.width);
                base_dimensions.1 = min(base_dimensions.1, base_tile_info.grid.height);
            }
            let mut gainmap_dimensions = (gainmap_item.width, gainmap_item.height);
            let gainmap_tile_info = &self.tile_info[DecodingItem::GAINMAP.usize()];
            if gainmap_tile_info.is_grid() {
                gainmap_dimensions.0 = max(gainmap_dimensions.0, gainmap_tile_info.grid.width);
                gainmap_dimensions.1 = max(gainmap_dimensions.1, gainmap_tile_info.grid.height);
            }
            if gainmap_dimensions.0 > base_dimensions.0 || gainmap_dimensions.1 > base_dimensions.1
            {
                self.gainmap = Default::default();
                self.tile_info[DecodingItem::COLOR.usize()].gainmap_metadata = Default::default();
                self.tile_info[DecodingItem::GAINMAP.usize()] = Default::default();
            } else {
                self.gainmap.metadata =
                    self.tile_info[DecodingItem::COLOR.usize()].gainmap_metadata;
                self.gainmap_present = true;

                if self.settings.image_content_to_decode.gainmap() {
                    item_ids[DecodingItem::GAINMAP.usize()] = gainmap_id;
                }
            }
        }

        let mut alpha_present = false;
        let mut alpha_premultiplied = false;
        let mut is_sample_transform = false;

        let primary_item = self.items.get(&color_item_id).unwrap();
        if primary_item.is_sample_transform_item() {
            let source_item_ids = primary_item.source_item_ids.try_clone()?;
            for (idx, item_id) in source_item_ids.iter().enumerate() {
                let decoding_item = DecodingItem::color(idx + 1);
                item_ids[decoding_item.usize()] = *item_id;
                self.read_and_parse_item(*item_id, decoding_item)?;
                // Optional alpha auxiliary item
                if let Some(alpha_item_id) = self.find_alpha_item(*item_id)? {
                    let alpha_decoding_item = DecodingItem::alpha(idx + 1);
                    if !self.items.get(&alpha_item_id).unwrap().is_made_up {
                        self.read_and_parse_item(alpha_item_id, alpha_decoding_item)?;
                    }
                    item_ids[alpha_decoding_item.usize()] = alpha_item_id;
                    let is_premultiplied = self
                        .items
                        .get(item_id)
                        .unwrap()
                        .prem_by_id
                        .contains(&alpha_item_id);
                    if idx > 0 && !alpha_present {
                        return AvifError::invalid_image_grid("input images for sato derived image item must either all have alpha or all not have alpha");
                    }
                    if alpha_present && alpha_premultiplied != is_premultiplied {
                        return AvifError::invalid_image_grid(
                            "alpha for sato input images must all have the same premultiplication",
                        );
                    }
                    alpha_present = true;
                    alpha_premultiplied = is_premultiplied;
                } else if alpha_present {
                    return AvifError::invalid_image_grid("input images for sato derived image item must either all have alpha or all not have alpha");
                }
                let item = self.items.get(item_id).unwrap();
                self.extra_inputs[idx].width = item.width;
                self.extra_inputs[idx].height = item.height;
                let codec_config = item
                    .codec_config()
                    .ok_or(AvifError::BmffParseFailed("".into()))?;
                self.extra_inputs[idx].depth =
                    depth_from_properties(&item.properties, "sato input")?;
                self.extra_inputs[idx].yuv_format =
                    pixel_format_from_properties(&item.properties, "sato input")?;
                self.extra_inputs[idx].chroma_sample_position =
                    codec_config.chroma_sample_position();
            }
            is_sample_transform = true;
        }

        // Find exif/xmp from meta if any.
        Self::search_exif_or_xmp_metadata(
            &mut self.items,
            Some(item_ids[DecodingItem::COLOR.usize()]),
            &self.settings,
            self.io.unwrap_mut(),
            &mut self.image,
        )?;

        // Optional alpha auxiliary item
        if let Some(alpha_item_id) = self.find_alpha_item(item_ids[DecodingItem::COLOR.usize()])? {
            if !self.items.get(&alpha_item_id).unwrap().is_made_up {
                self.read_and_parse_item(alpha_item_id, DecodingItem::ALPHA)?;
            }
            item_ids[DecodingItem::ALPHA.usize()] = alpha_item_id;
            alpha_present = true;
            alpha_premultiplied = self
                .items
                .get(&item_ids[DecodingItem::COLOR.usize()])
                .unwrap()
                .prem_by_id
                .contains(&alpha_item_id)
        }

        self.image_index = -1;
        self.image_count = 1;
        self.timescale = 1;
        self.duration = 1.0;
        self.duration_in_timescales = 1;
        self.image_timing.timescale = 1;
        self.image_timing.duration = 1.0;
        self.image_timing.duration_in_timescales = 1;

        for decoding_item in DecodingItem::ALL {
            let item_id = item_ids[decoding_item.usize()];
            if item_id == 0 {
                continue;
            }

            let item = self.items.get(&item_id).unwrap();
            if decoding_item == DecodingItem::ALPHA && item.width == 0 && item.height == 0 {
                // NON-STANDARD: Alpha subimage does not have an ispe property; adopt
                // width/height from color item.
                assert!(!self.settings.strictness.alpha_ispe_required());
                let color_item = self
                    .items
                    .get(&item_ids[DecodingItem::COLOR.usize()])
                    .unwrap();
                let width = color_item.width;
                let height = color_item.height;
                let alpha_item = self.items.get_mut(&item_id).unwrap();
                // Note: We cannot directly use color_item.width here because borrow
                // checker won't allow that.
                alpha_item.width = width;
                alpha_item.height = height;
            }

            self.tiles[decoding_item.usize()] = self.generate_tiles(item_id, decoding_item)?;
            let item = self.items.get(&item_id).unwrap();
            // Made up alpha item does not contain the pixi property. So do not try to
            // validate it.
            // Sample transforms can modify the bit depth of an item so it must be
            // explicitly signalled.
            let pixi_required = self.settings.strictness.pixi_required() && !item.is_made_up
                || item.is_sample_transform_item();
            item.validate_properties(&self.items, pixi_required)?;
        }

        let color_item = self
            .items
            .get(&item_ids[DecodingItem::COLOR.usize()])
            .unwrap();
        self.image.width = color_item.width;
        self.image.height = color_item.height;
        self.image.alpha_present = alpha_present;
        self.image.alpha_premultiplied = alpha_premultiplied;

        if color_item.progressive {
            self.image.progressive_state = ProgressiveState::Available;
            let sample_count = self.tiles[DecodingItem::COLOR.usize()]
                .first()
                .ok_or(AvifError::BmffParseFailed("missing color tile".into()))?
                .input
                .samples
                .len();
            if sample_count > 1 {
                self.image.progressive_state = ProgressiveState::Active;
                self.image_count = sample_count as u32;
            }
        }

        if item_ids[DecodingItem::GAINMAP.usize()] != 0 {
            let gainmap_item = self
                .items
                .get(&item_ids[DecodingItem::GAINMAP.usize()])
                .unwrap();
            self.gainmap.image.width = gainmap_item.width;
            self.gainmap.image.height = gainmap_item.height;
            let codec_config = gainmap_item
                .codec_config()
                .ok_or(AvifError::BmffParseFailed("".into()))?;
            self.gainmap.image.depth = depth_from_properties(&gainmap_item.properties, "gain map")?;
            self.gainmap.image.yuv_format =
                pixel_format_from_properties(&gainmap_item.properties, "gain map")?;
            self.gainmap.image.chroma_sample_position = codec_config.chroma_sample_position();
        }

        let color_properties = match &resolved_color_properties {
            Some(properties) => properties,
            None => {
                &self
                    .items
                    .get(&item_ids[DecodingItem::COLOR.usize()])
                    .unwrap()
                    .properties
            }
        };
        let alpha_properties = if item_ids[DecodingItem::ALPHA.usize()] != 0 {
            Some(
                &self
                    .items
                    .get(&item_ids[DecodingItem::ALPHA.usize()])
                    .unwrap()
                    .properties,
            )
        } else {
            None
        };
        let gainmap_properties = if item_ids[DecodingItem::GAINMAP.usize()] != 0 {
            Some(
                &self
                    .items
                    .get(&item_ids[DecodingItem::GAINMAP.usize()])
                    .unwrap()
                    .properties,
            )
        } else {
            None
        };

        Self::validate_samples_and_populate_image_properties(
            &self.tiles,
            color_properties,
            alpha_properties,
            gainmap_properties,
            is_sample_transform,
            update_io_stats,
            &mut self.io_stats,
            &mut self.image,
            &mut self.compression_format,
        )
    }

    fn reset(&mut self) {
        let decoder = Decoder::default();
        // Reset all fields to default except the following: settings, io, source.
        /* Do not reset 'settings' */
        self.image_count = decoder.image_count;
        self.image_index = decoder.image_index;
        self.image_timing = decoder.image_timing;
        self.timescale = decoder.timescale;
        self.duration_in_timescales = decoder.duration_in_timescales;
        self.duration = decoder.duration;
        self.repetition_count = decoder.repetition_count;
        self.gainmap = decoder.gainmap;
        self.gainmap_present = decoder.gainmap_present;
        self.image = decoder.image;
        self.extra_inputs = decoder.extra_inputs;
        /* Do not reset 'source' */
        self.tile_info = decoder.tile_info;
        self.tiles = decoder.tiles;
        self.items = decoder.items;
        self.tracks = decoder.tracks;
        /* Do not reset 'io' */
        self.codecs = decoder.codecs;
        self.color_track_id = decoder.color_track_id;
        self.parse_state = decoder.parse_state;
        /* Do not reset 'parsed_current_io' */
        self.io_stats = decoder.io_stats;
        self.compression_format = decoder.compression_format;
        self.thumbnail_item_ids = decoder.thumbnail_item_ids;
        self.thumbnail_images = decoder.thumbnail_images;
        self.thumbnail_samples = decoder.thumbnail_samples;
        self.active_thumbnail_index = decoder.active_thumbnail_index;
        self.previous_android_mediacodec_output_color_format =
            decoder.previous_android_mediacodec_output_color_format;
        self.parsed_image = decoder.parsed_image;
        self.native_decodable = decoder.native_decodable;
        self.parsed_gainmap_image = decoder.parsed_gainmap_image;
        self.decoded_frame_options = decoder.decoded_frame_options;
        self.decode_with_options_dirty = decoder.decode_with_options_dirty;
    }

    pub fn parse(&mut self) -> AvifResult<()> {
        if self.settings.codec_choice == CodecChoice::Libgav1 {
            return Err(AvifError::NotImplemented);
        }
        if self.parsing_complete() {
            // Parse was called again. Reset the data and start over.
            self.parse_state = ParseState::None;
        }
        if self.io.is_none() {
            self.reset();
            return AvifError::io_not_set();
        }

        if self.parse_state == ParseState::None {
            self.reset();
            let avif_boxes = mp4box::parse(self.io.unwrap_mut(), &self.settings.strictness)?;
            self.tracks = avif_boxes.tracks;
            if !self.tracks.is_empty() {
                self.image.image_sequence_track_present = true;
                for track in &self.tracks {
                    if track.is_video_handler()
                        && !track.check_limits(
                            self.settings.image_size_limit,
                            self.settings.image_dimension_limit,
                        )
                    {
                        return AvifError::bmff_parse_failed("track dimension too large");
                    }
                }
            }
            self.items = construct_items(
                &avif_boxes.meta,
                self.settings
                    .strictness
                    .multiple_iloc_entries_for_same_item_disallowed(),
                self.settings
                    .strictness
                    .essential_transformative_properties(),
            )?;
            if avif_boxes.ftyp.has_tmap() && !self.items.values().any(|x| x.item_type == b"tmap") {
                return AvifError::bmff_parse_failed("tmap was required but not found");
            }
            for item in self.items.values_mut() {
                item.harvest_ispe(
                    self.settings.strictness.alpha_ispe_required(),
                    self.settings.image_size_limit,
                    self.settings.image_dimension_limit,
                )?;
            }

            self.source = match self.settings.source {
                // Decide the source based on the major brand.
                Source::Auto => match &avif_boxes.ftyp.major_brand.0 {
                    b"avis" => Source::Tracks,
                    b"avif" => Source::PrimaryItem,
                    _ => {
                        if self.tracks.is_empty() {
                            Source::PrimaryItem
                        } else {
                            Source::Tracks
                        }
                    }
                },
                Source::Tracks => Source::Tracks,
                Source::PrimaryItem => Source::PrimaryItem,
                Source::Thumbnail => Source::Thumbnail,
            };

            let cicp_set = match self.source {
                Source::Tracks => {
                    let color_track = self
                        .tracks
                        .iter()
                        .find(|x| x.is_color())
                        .ok_or(AvifError::NoContent)?;
                    if let Some(meta) = &color_track.meta {
                        let mut color_track_items = construct_items(
                            meta,
                            self.settings
                                .strictness
                                .multiple_iloc_entries_for_same_item_disallowed(),
                            self.settings
                                .strictness
                                .essential_transformative_properties(),
                        )?;
                        Self::search_exif_or_xmp_metadata(
                            &mut color_track_items,
                            None,
                            &self.settings,
                            self.io.unwrap_mut(),
                            &mut self.image,
                        )?;
                    }
                    self.color_track_id = Some(color_track.id);
                    let color_properties = color_track
                        .get_properties()
                        .ok_or(AvifError::BmffParseFailed("".into()))?;

                    self.tiles[DecodingItem::COLOR.usize()].try_push(Tile::create_from_track(
                        color_track,
                        self.settings.image_count_limit,
                        self.io.unwrap_ref().size_hint(),
                        DecodingItem::COLOR,
                    )?)?;
                    self.tile_info[DecodingItem::COLOR.usize()].tile_count = 1;

                    let alpha_properties = if let Some(alpha_track) = self
                        .tracks
                        .iter()
                        .find(|x| x.is_aux(color_track.id) && x.is_auxiliary_alpha())
                    {
                        self.tiles[DecodingItem::ALPHA.usize()].try_push(
                            Tile::create_from_track(
                                alpha_track,
                                self.settings.image_count_limit,
                                self.io.unwrap_ref().size_hint(),
                                DecodingItem::ALPHA,
                            )?,
                        )?;
                        self.tile_info[DecodingItem::ALPHA.usize()].tile_count = 1;
                        self.image.alpha_present = true;
                        self.image.alpha_premultiplied =
                            color_track.prem_by_id == Some(alpha_track.id);
                        Some(
                            alpha_track
                                .get_properties()
                                .ok_or(AvifError::BmffParseFailed("".into()))?,
                        )
                    } else {
                        None
                    };

                    self.image_index = -1;
                    self.image_count = self.tiles[DecodingItem::COLOR.usize()]
                        .first()
                        .ok_or(AvifError::BmffParseFailed("".into()))?
                        .input
                        .samples
                        .len() as u32;
                    // For image sequences, ensure that all the DecodingItems have the same number
                    // of samples. This check ensures that the image_count field set in the above
                    // line is correct.
                    if self.image.image_sequence_track_present
                        && !self.tiles.iter().all(|tiles| {
                            tiles.first().is_none_or(|tile| {
                                tile.input.samples.len() as u32 == self.image_count
                            })
                        })
                    {
                        return AvifError::bmff_parse_failed(
                            "not all items have the same number of samples",
                        );
                    }

                    self.timescale = color_track.media_timescale as u64;
                    self.duration_in_timescales = color_track.media_duration;
                    if self.timescale != 0 {
                        self.duration =
                            (self.duration_in_timescales as f64) / (self.timescale as f64);
                    } else {
                        self.duration = 0.0;
                    }
                    self.repetition_count = color_track.repetition_count()?;
                    self.image_timing = Default::default();

                    self.image.width = color_track.width;
                    self.image.height = color_track.height;

                    Self::validate_samples_and_populate_image_properties(
                        &self.tiles,
                        color_properties,
                        alpha_properties,
                        None,
                        false,
                        true,
                        &mut self.io_stats,
                        &mut self.image,
                        &mut self.compression_format,
                    )?
                }
                Source::PrimaryItem => {
                    // Mandatory color item (primary item).
                    let primary_item_id = self.find_and_parse_item(
                        avif_boxes.meta.primary_item_id,
                        DecodingItem::COLOR,
                        &avif_boxes.ftyp,
                        &avif_boxes.meta,
                    )?;
                    let cicp_set = self.prepare_still_image_item(
                        primary_item_id,
                        /* allow_gainmap= */ true,
                        /* update_io_stats= */ true,
                    )?;
                    self.native_decodable = self.is_still_image_native_decodable();
                    cicp_set
                }
                Source::Thumbnail => {
                    if avif_boxes.meta.primary_item_id == 0 {
                        return AvifError::no_content();
                    }
                    let mut candidate_ids: Vec<u32> = Vec::new();
                    for item in self.items.values() {
                        if item
                            .thumbnail_for_id
                            .contains(&avif_boxes.meta.primary_item_id)
                        {
                            candidate_ids.try_push(item.id)?;
                        }
                    }
                    for candidate_id in candidate_ids {
                        let parsed_id = match self.find_and_parse_item(
                            candidate_id,
                            DecodingItem::COLOR,
                            &avif_boxes.ftyp,
                            &avif_boxes.meta,
                        ) {
                            Ok(id) => id,
                            Err(AvifError::NoContent) => continue,
                            Err(err) => return Err(err),
                        };
                        if !self.thumbnail_item_ids.contains(&parsed_id) {
                            self.thumbnail_item_ids.try_push(parsed_id)?;
                        }
                    }
                    if self.thumbnail_item_ids.is_empty() {
                        return AvifError::no_content();
                    }
                    let thumbnail_count = u32_from_usize(self.thumbnail_item_ids.len())?;
                    if let Some(limit) = self.settings.image_count_limit {
                        if thumbnail_count > limit.get() {
                            return AvifError::bmff_parse_failed("exceeded image_count_limit");
                        }
                    }
                    // Prepare the thumbnails in reverse order so that the decoder state is left
                    // set up for the first thumbnail. The images and samples are reversed back
                    // into index order afterwards.
                    let mut thumbnail_images_rev: Vec<Image> =
                        create_vec_exact(self.thumbnail_item_ids.len())?;
                    let mut thumbnail_samples_rev: Vec<Vec<DecodeSample>> =
                        if self.thumbnail_item_ids.len() > 1 {
                            create_vec_exact(self.thumbnail_item_ids.len())?
                        } else {
                            Vec::new()
                        };
                    let mut first_cicp_set = false;
                    // All the thumbnails must be decodable with the native decoder.
                    let mut native_decodable = true;
                    for idx in (0..self.thumbnail_item_ids.len()).rev() {
                        let item_id = *self
                            .thumbnail_item_ids
                            .get(idx)
                            .ok_or(AvifError::NoContent)?;
                        let item_cicp_set = self.prepare_still_image_item(
                            item_id,
                            /* allow_gainmap= */ false,
                            /* update_io_stats= */ idx == 0,
                        )?;
                        native_decodable =
                            native_decodable && self.is_still_image_native_decodable();
                        if self.thumbnail_item_ids.len() > 1 {
                            self.image_count = thumbnail_count;
                            self.image.progressive_state = ProgressiveState::Unavailable;
                            let mut sample_count: usize = 0;
                            for tiles in &self.tiles {
                                sample_count = checked_add!(sample_count, tiles.len())?;
                            }
                            let mut samples: Vec<DecodeSample> = create_vec_exact(sample_count)?;
                            for tiles in &self.tiles {
                                for tile in tiles {
                                    let sample = tile.input.samples.first().ok_or_else(|| {
                                        AvifError::BmffParseFailed("missing sample".into())
                                    })?;
                                    samples.try_push(*sample)?;
                                }
                            }
                            thumbnail_samples_rev.try_push(samples)?;
                        }
                        if idx > 0 && !item_cicp_set {
                            let _ = self.harvest_cicp_from_sequence_header();
                        }
                        if idx == 0 {
                            first_cicp_set = item_cicp_set;
                        }
                        thumbnail_images_rev.try_push(self.image.shallow_clone())?;
                    }
                    thumbnail_images_rev.reverse();
                    self.thumbnail_images = thumbnail_images_rev;
                    if self.thumbnail_item_ids.len() > 1 {
                        thumbnail_samples_rev.reverse();
                        self.thumbnail_samples = thumbnail_samples_rev;
                    }
                    self.active_thumbnail_index = Some(0);
                    self.native_decodable = native_decodable;
                    first_cicp_set
                }
                Source::Auto => unreachable!(),
            };

            if cicp_set {
                self.parsed_image = self.image.shallow_clone();
                self.parsed_gainmap_image = self.gainmap.image.shallow_clone();
                self.parse_state = ParseState::Complete;
                #[cfg(feature = "capi")]
                {
                    self.parsed_current_io = true;
                }
                return Ok(());
            }
            self.parse_state = ParseState::AwaitingSequenceHeader;
        }

        // If cicp was not set, try to harvest it from the sequence header.
        self.harvest_cicp_from_sequence_header()?;
        if self.source == Source::Thumbnail {
            if let Some(first_thumb) = self.thumbnail_images.first_mut() {
                *first_thumb = self.image.shallow_clone();
            }
        }
        self.parsed_image = self.image.shallow_clone();
        self.parsed_gainmap_image = self.gainmap.image.shallow_clone();
        self.parse_state = ParseState::Complete;
        #[cfg(feature = "capi")]
        {
            self.parsed_current_io = true;
        }

        Ok(())
    }

    fn read_and_parse_item(
        &mut self,
        mut item_id: u32,
        decoding_item: DecodingItem,
    ) -> AvifResult<()> {
        if item_id == 0 {
            return Ok(());
        }
        let mut parsed_item_ids = Vec::new();
        loop {
            self.populate_source_item_ids(item_id)?;
            self.items.get_mut(&item_id).unwrap().read_and_parse(
                self.io.unwrap_mut(),
                &mut self.tile_info[decoding_item.usize()],
                self.settings.image_size_limit,
                self.settings.image_dimension_limit,
            )?;
            self.validate_source_items(item_id, &self.tile_info[decoding_item.usize()])?;
            let item = self.items.get(&item_id).unwrap();
            if !item.is_identity_item() {
                break;
            }
            parsed_item_ids.try_push(item_id)?;
            item_id = *item.source_item_ids.first().ok_or_else(|| {
                AvifError::InvalidImageGrid("missing identity source item".into())
            })?;
            if parsed_item_ids.contains(&item_id) {
                return AvifError::invalid_image_grid("found a cycle in identity derived items");
            }
        }
        Ok(())
    }

    fn can_use_single_codec(&self) -> AvifResult<bool> {
        let mut total_tile_count: usize = 0;
        for tiles in &self.tiles {
            total_tile_count = checked_add!(total_tile_count, tiles.len())?;
        }
        if total_tile_count == 1 {
            return Ok(true);
        }
        if self.image_count != 1 && self.source != Source::Thumbnail {
            return Ok(false);
        }
        let mut image_buffers = 0;
        let mut stolen_image_buffers = 0;
        for decoding_item in DecodingItem::ALL_USIZE {
            if self.tile_info[decoding_item].tile_count > 0 {
                image_buffers += 1;
            }
            if self.tile_info[decoding_item].tile_count == 1 {
                stolen_image_buffers += 1;
            }
        }
        if stolen_image_buffers > 0 && image_buffers > 1 {
            // Stealing will cause problems. So we need separate codec instances.
            return Ok(false);
        }
        let Some(first_tile) = self.tiles[0].first() else {
            return Ok(false);
        };
        let operating_point = first_tile.operating_point;
        let all_layers = first_tile.input.all_layers;
        let compression_format = first_tile.codec_config.compression_format();
        for tiles in &self.tiles {
            for tile in tiles {
                if tile.operating_point != operating_point
                    || tile.input.all_layers != all_layers
                    || tile.codec_config.compression_format() != compression_format
                {
                    return Ok(false);
                }
                #[cfg(feature = "avm")]
                if (matches!(first_tile.codec_config, CodecConfiguration::Av2(_))
                    || matches!(tile.codec_config, CodecConfiguration::Av2(_)))
                    && tile.codec_config != first_tile.codec_config
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn create_codec(&mut self, decoding_item: DecodingItem, tile_index: usize) -> AvifResult<()> {
        let tile = self.tiles[decoding_item.usize()]
            .get(tile_index)
            .ok_or(AvifError::InvalidArgument)?;
        let mut codec: Codec = match self
            .settings
            .codec_choice
            .get_decoder_codec(tile.codec_config.compression_format())
        {
            None => return AvifError::no_codec_available(),
            Some(codec) => codec,
        };
        let config = DecoderConfig {
            operating_point: tile.operating_point,
            all_layers: tile.input.all_layers,
            width: tile.width,
            height: tile.height,
            depth: if decoding_item.category == Category::Gainmap {
                self.gainmap.image.depth
            } else {
                self.image.depth
            },
            max_threads: self.settings.max_threads,
            image_size_limit: self.settings.image_size_limit,
            max_input_size: tile.max_sample_size(),
            codec_config: tile.codec_config.try_clone()?,
            category: decoding_item.category,
            android_mediacodec_output_color_format: self
                .settings
                .android_mediacodec_output_color_format,
        };
        codec.initialize(&config)?;
        self.codecs.try_push(codec)?;
        Ok(())
    }

    fn create_codecs(&mut self) -> AvifResult<()> {
        if !self.codecs.is_empty() {
            return Ok(());
        }
        if matches!(self.source, Source::Tracks) || cfg!(feature = "android_mediacodec") {
            // In this case, there are two possibilities in the following order:
            //  1) If source is Tracks, then we will use at most two codec instances (one each for
            //     Color and Alpha). Gainmap will always be empty.
            //  2) If android_mediacodec is true, then we will use at most three codec instances
            //     (one for each category).
            self.codecs = create_vec_exact(3)?;
            for decoding_item in self.settings.image_content_to_decode.decoding_items() {
                if self.tiles[decoding_item.usize()].is_empty() {
                    continue;
                }
                self.create_codec(decoding_item, 0)?;
                for tile in &mut self.tiles[decoding_item.usize()] {
                    tile.codec_index = self.codecs.len() - 1;
                }
            }
        } else if self.can_use_single_codec()? {
            self.codecs = create_vec_exact(1)?;
            self.create_codec(DecodingItem::COLOR, 0)?;
            for tiles in &mut self.tiles {
                for tile in tiles {
                    tile.codec_index = 0;
                }
            }
        } else {
            self.codecs = create_vec_exact(self.tiles.iter().map(|tiles| tiles.len()).sum())?;
            for decoding_item in self.settings.image_content_to_decode.decoding_items() {
                for tile_index in 0..self.tiles[decoding_item.usize()].len() {
                    self.create_codec(decoding_item, tile_index)?;
                    let codec_index = checked_sub!(self.codecs.len(), 1)?;
                    self.tiles[decoding_item.usize()]
                        .get_mut(tile_index)
                        .ok_or(AvifError::InvalidArgument)?
                        .codec_index = codec_index;
                }
            }
        }
        self.previous_android_mediacodec_output_color_format =
            Some(self.settings.android_mediacodec_output_color_format);
        Ok(())
    }

    fn prepare_sample(
        &mut self,
        image_index: usize,
        decoding_item: DecodingItem,
        tile_index: usize,
        max_num_bytes: Option<usize>, // Bytes read past that size will be ignored.
    ) -> AvifResult<()> {
        let tile = self.tiles[decoding_item.usize()]
            .get(tile_index)
            .ok_or(AvifError::InvalidArgument)?;
        let sample = tile
            .input
            .samples
            .get(image_index)
            .ok_or(AvifError::NoImagesRemaining)?;
        if sample.item_id == 0 {
            // Data comes from a track. Nothing to prepare.
            return Ok(());
        }
        // Data comes from an item.
        let item = self
            .items
            .get_mut(&sample.item_id)
            .ok_or(AvifError::BmffParseFailed("".into()))?;
        if item.extents.len() == 1 {
            if item.data_buffer.is_none() {
                if let Some(idat) = item.idat.as_ref() {
                    if idat.is_empty() {
                        return AvifError::no_content();
                    }
                    item.data_buffer = Some(idat.as_ref().try_clone()?);
                }
            }
            return Ok(());
        }
        if let Some(data) = &item.data_buffer {
            if data.len() == item.size {
                return Ok(()); // All extents have already been merged.
            }
            if max_num_bytes.is_some_and(|max_num_bytes| data.len() >= max_num_bytes) {
                return Ok(()); // Some sufficient extents have already been merged.
            }
        }
        // Item has multiple extents, merge them into a contiguous buffer.
        match item.idat.as_ref() {
            Some(idat) if idat.is_empty() => return AvifError::no_content(),
            Some(_) => {}
            None => {
                let io = self.io.as_ref().ok_or(AvifError::IoNotSet)?;
                item.validate_size_hint(io)?;
            }
        }
        let data = item.data_buffer.get_or_insert_with(Vec::new);
        let mut bytes_to_skip = data.len(); // These extents were already merged.
        for extent in &item.extents {
            if bytes_to_skip != 0 {
                checked_decr!(bytes_to_skip, extent.size);
                continue;
            }
            if let Some(idat) = item.idat.as_ref() {
                let offset = usize_from_u64(extent.offset)?;
                let end_offset = checked_add!(offset, extent.size)?;
                let range = offset..end_offset;
                data.try_extend_from_slice(idat.get(range).ok_or(AvifError::NoContent)?)?;
            } else {
                let io = self.io.as_mut().ok_or(AvifError::IoNotSet)?;
                let bytes = io.read_exact(extent.offset, extent.size)?;
                if data.len().checked_add(bytes.len()) == Some(item.size) {
                    data.try_reserve_vec_exact(bytes.len())?;
                }
                data.try_extend_from_slice(bytes)?;
            }
            if max_num_bytes.is_some_and(|max_num_bytes| data.len() >= max_num_bytes) {
                return Ok(()); // There are enough merged extents to satisfy max_num_bytes.
            }
        }
        assert_eq!(bytes_to_skip, 0);
        assert_eq!(data.len(), item.size);
        Ok(())
    }

    // Decodes with non-default options (crop_rect or scaled_size) may decode only a subset of the
    // tiles and modify the image dimensions, depth/format (P010 -> I010), clap and planes. They
    // cannot be resumed, so if the previous decode used non-default options (successful or not),
    // this restores the parsed image properties and resets the decoding progress so that the next
    // decode starts from scratch. The planes are dropped along with the modified dimensions so
    // that the image stays self-consistent even if the next decode fails.
    fn reset_decode_with_options_state(&mut self) {
        if !self.decode_with_options_dirty {
            return;
        }
        self.image.width = self.parsed_image.width;
        self.image.height = self.parsed_image.height;
        self.image.depth = self.parsed_image.depth;
        self.image.yuv_format = self.parsed_image.yuv_format;
        self.image.clap = self.parsed_image.clap;
        self.gainmap.image.width = self.parsed_gainmap_image.width;
        self.gainmap.image.height = self.parsed_gainmap_image.height;
        self.gainmap.image.depth = self.parsed_gainmap_image.depth;
        self.gainmap.image.yuv_format = self.parsed_gainmap_image.yuv_format;
        self.gainmap.image.clap = self.parsed_gainmap_image.clap;
        self.image.free_planes(&ALL_PLANES);
        self.gainmap.image.free_planes(&ALL_PLANES);
        for extra_input in &mut self.extra_inputs {
            extra_input.free_planes(&ALL_PLANES);
        }
        if cfg!(feature = "android_mediacodec") && !self.image.image_sequence_track_present {
            // The Android MediaCodec instances may have been signaled the end of the stream by the
            // previous decode of this still image, even if it failed. Re-create them (the planes
            // that may point to memory owned by these instances were dropped above).
            self.codecs.clear();
        }
        for decoding_item in DecodingItem::ALL_USIZE {
            self.tile_info[decoding_item].decoded_tile_count = 0;
        }
        self.decode_with_options_dirty = false;
    }

    // Must be called right before a decode with non-default options (crop_rect or scaled_size)
    // starts modifying the decoder state. Such decodes always start from scratch: they never
    // resume a partially decoded frame and they never carry over planes from a previous decode
    // (which may be stale, for example an alpha plane that is not decoded again, or point to
    // memory owned by codecs that were destroyed since).
    fn begin_decode_with_options(&mut self) {
        for decoding_item in DecodingItem::ALL_USIZE {
            self.tile_info[decoding_item].decoded_tile_count = 0;
        }
        self.image.free_planes(&ALL_PLANES);
        self.gainmap.image.free_planes(&ALL_PLANES);
        self.decode_with_options_dirty = true;
    }

    fn validate_and_resolve_options(
        &self,
        target_index: usize,
        options: &DecodeOptions,
    ) -> AvifResult<(Option<CropRect>, Option<ImageSize>)> {
        if options.crop_rect.is_none() && options.scaled_size.is_none() {
            return Ok((None, None));
        }
        // Decodes with options cannot be resumed, so they require the whole file to be available.
        if self.settings.allow_progressive || self.settings.allow_incremental {
            return AvifError::not_implemented();
        }
        if self.gainmap_present
            && self.settings.image_content_to_decode.color()
            && self.settings.image_content_to_decode.gainmap()
        {
            return AvifError::not_implemented();
        }
        let (full_width, full_height, clap, yuv_format) =
            if self.settings.image_content_to_decode == ImageContentType::GainMap {
                if !self.gainmap_present {
                    return AvifError::no_content();
                }
                (
                    self.parsed_gainmap_image.width,
                    self.parsed_gainmap_image.height,
                    self.parsed_gainmap_image.clap,
                    self.parsed_gainmap_image.yuv_format,
                )
            } else if let Some(thumb) = (self.source == Source::Thumbnail)
                .then(|| self.thumbnail_images.get(target_index))
                .flatten()
            {
                (thumb.width, thumb.height, thumb.clap, thumb.yuv_format)
            } else {
                (
                    self.parsed_image.width,
                    self.parsed_image.height,
                    self.parsed_image.clap,
                    self.parsed_image.yuv_format,
                )
            };

        let mut base_rect = CropRect {
            x: 0,
            y: 0,
            width: full_width,
            height: full_height,
        };
        if let Some(clap) = clap {
            match CropRect::create_from(&clap, full_width, full_height, yuv_format) {
                Ok(rect) => base_rect = rect,
                Err(_) if self.settings.strictness.clap_valid() => {
                    return AvifError::bmff_parse_failed("invalid clap property");
                }
                Err(_) => {}
            }
        }

        let region_rect = if let Some(user_crop) = options.crop_rect {
            if !user_crop.is_within(base_rect.width, base_rect.height) {
                return AvifError::invalid_argument();
            }
            CropRect {
                x: checked_add!(base_rect.x, user_crop.x)?,
                y: checked_add!(base_rect.y, user_crop.y)?,
                width: user_crop.width,
                height: user_crop.height,
            }
        } else {
            base_rect
        };

        if let Some(sz) = options.scaled_size {
            if sz.width == 0
                || sz.height == 0
                || sz.width > region_rect.width
                || sz.height > region_rect.height
            {
                return AvifError::invalid_argument();
            }
            let switching_multi_thumbnail = self.source == Source::Thumbnail
                && self.thumbnail_item_ids.len() > 1
                && self.active_thumbnail_index != Some(target_index);
            if !switching_multi_thumbnail
                && self.settings.image_content_to_decode != ImageContentType::GainMap
                && self.tile_info[DecodingItem::COLOR.usize()].is_sample_transform()
                && self.parsed_image.depth == 32
            {
                return AvifError::not_implemented();
            }
            #[cfg(not(feature = "libyuv"))]
            if sz.width != region_rect.width || sz.height != region_rect.height {
                return AvifError::not_implemented();
            }
            if (sz.width != region_rect.width || sz.height != region_rect.height)
                && (region_rect.width > crate::reformat::SCALE_LIMIT
                    || region_rect.height > crate::reformat::SCALE_LIMIT)
            {
                return AvifError::not_implemented();
            }
        }

        let composed_crop =
            if options.crop_rect.is_some() || !region_rect.covers(full_width, full_height) {
                Some(region_rect)
            } else {
                None
            };
        Ok((composed_crop, options.scaled_size))
    }

    fn align_crop_rect_for_codecs(&self, composed: CropRect) -> (CropRect, PixelFormat) {
        let (target_item, parsed_fmt) =
            if self.settings.image_content_to_decode == ImageContentType::GainMap {
                (DecodingItem::GAINMAP, self.gainmap.image.yuv_format)
            } else {
                (DecodingItem::COLOR, self.image.yuv_format)
            };
        let uses_mediacodec = self.tiles[target_item.usize()]
            .first()
            .and_then(|tile| self.codecs.get(tile.codec_index))
            .is_some_and(|codec| codec.codec() == CodecChoice::MediaCodec);
        let output_format = if uses_mediacodec { PixelFormat::Yuv420 } else { parsed_fmt };
        (composed.align_to_pixel_format(output_format), output_format)
    }

    // Returns the indices of the cells of the grid of decoding_item that intersect rect, in raster
    // order, if only these cells need to be read and decoded to get the region. This requires a
    // regular grid matching the dimensions of the image, with identical cells of at least 64x64
    // pixels, even along the chroma-subsampled axes of output_format, and rect within the grid.
    // Returns None otherwise (the whole item is then decoded and cropped).
    fn grid_tiles_for_crop(
        &self,
        decoding_item: DecodingItem,
        rect: &CropRect,
        output_format: PixelFormat,
    ) -> AvifResult<Option<Vec<usize>>> {
        if decoding_item.item_idx != 0 {
            return Ok(None);
        }
        let tile_info = &self.tile_info[decoding_item.usize()];
        if !tile_info.is_grid() || tile_info.is_overlay() || tile_info.is_sample_transform() {
            return Ok(None);
        }
        if output_format == PixelFormat::None {
            return Ok(None);
        }
        let tiles = &self.tiles[decoding_item.usize()];
        let Some(first_tile) = tiles.first() else {
            return Ok(None);
        };
        let grid = &tile_info.grid;
        if usize_from_u32(checked_mul!(grid.rows, grid.columns)?)? != tiles.len() {
            return Ok(None);
        }
        // The alpha grid must match the color image.
        let image = if decoding_item.category == Category::Gainmap {
            &self.parsed_gainmap_image
        } else {
            &self.parsed_image
        };
        if grid.width != image.width || grid.height != image.height {
            return Ok(None);
        }
        if decoding_item == DecodingItem::ALPHA {
            // The color item is decoded to its own dimensions, which may differ from the image.
            let color = &self.tile_info[DecodingItem::COLOR.usize()];
            if (color.is_grid()
                && (grid.width != color.grid.width || grid.height != color.grid.height))
                || (color.is_overlay()
                    && (grid.width != color.overlay.width || grid.height != color.overlay.height))
            {
                return Ok(None);
            }
        }
        let tile_w = first_tile.width;
        let tile_h = first_tile.height;
        let need_even_w = output_format.chroma_shift_x().0 > 0;
        let need_even_h = output_format.chroma_shift_y() > 0;
        if tile_w < 64
            || tile_h < 64
            || (need_even_w && tile_w % 2 != 0)
            || (need_even_h && tile_h % 2 != 0)
        {
            return Ok(None);
        }
        if checked_mul!(tile_w, grid.columns)? < grid.width
            || checked_mul!(tile_h, grid.rows)? < grid.height
            || checked_mul!(tile_w, grid.columns - 1)? >= grid.width
            || checked_mul!(tile_h, grid.rows - 1)? >= grid.height
        {
            return Ok(None);
        }
        if !tiles
            .iter()
            .all(|t| t.width == tile_w && t.height == tile_h && t.input.samples.len() == 1)
        {
            return Ok(None);
        }
        if !rect.is_within(grid.width, grid.height) {
            return Ok(None);
        }
        let col_start = rect.x / tile_w;
        let col_end = checked_sub!(checked_add!(rect.x, rect.width)?, 1)? / tile_w;
        let row_start = rect.y / tile_h;
        let row_end = checked_sub!(checked_add!(rect.y, rect.height)?, 1)? / tile_h;
        if col_end >= grid.columns || row_end >= grid.rows {
            return Ok(None);
        }
        let row_count = usize_from_u32(checked_add!(checked_sub!(row_end, row_start)?, 1)?)?;
        let col_count = usize_from_u32(checked_add!(checked_sub!(col_end, col_start)?, 1)?)?;
        let mut needed_tiles = create_vec_exact(checked_mul!(row_count, col_count)?)?;
        for row in row_start..=row_end {
            for col in col_start..=col_end {
                let idx = usize_from_u32(checked_add!(checked_mul!(row, grid.columns)?, col)?)?;
                needed_tiles.try_push(idx)?;
            }
        }
        Ok(Some(needed_tiles))
    }

    fn prepare_samples(
        &mut self,
        image_index: usize,
        grid_subsets: &[Option<Vec<usize>>; DecodingItem::COUNT],
    ) -> AvifResult<()> {
        for decoding_item in self.settings.image_content_to_decode.decoding_items() {
            // Either the given subset of the tiles or all the tiles.
            let (subset, all_tiles) = match &grid_subsets[decoding_item.usize()] {
                Some(indices) => {
                    if self.settings.allow_progressive
                        || self.settings.allow_incremental
                        || !self.tile_info[decoding_item.usize()].is_grid()
                    {
                        return AvifError::invalid_argument();
                    }
                    (indices.as_slice(), 0..0)
                }
                None => ([].as_slice(), 0..self.tiles[decoding_item.usize()].len()),
            };
            for tile_index in subset.iter().copied().chain(all_tiles) {
                match (
                    self.settings.allow_progressive,
                    self.prepare_sample(image_index, decoding_item, tile_index, None),
                ) {
                    (_, Ok(_)) | (true, Err(AvifError::WaitingOnIo)) => continue,
                    (_, Err(err)) => return Err(err),
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tile(
        &mut self,
        image_index: usize,
        decoding_item: DecodingItem,
        tile_index: usize,
        first_tile_index: usize,
        is_last_tile: bool,
        crop_rect: Option<CropRect>,
        scaled_size: Option<ImageSize>,
        dst_image_override: Option<&mut Image>,
    ) -> AvifResult<()> {
        // Only grid cells can be decoded as a subset of the tiles or into a cropped/scaled region.
        if tile_index < first_tile_index
            || ((first_tile_index != 0 || crop_rect.is_some() || scaled_size.is_some())
                && !self.tile_info[decoding_item.usize()].is_grid())
        {
            return AvifError::invalid_argument();
        }
        let signal_eos =
            if !cfg!(feature = "android_mediacodec") || self.image.image_sequence_track_present {
                // signal_eos is used only by Android MediaCodec. Never signal EOS for sequences as
                // nth_image can be used to get any frame.
                false
            } else {
                // For non sequence images, signal EOS only if this is the last tile to
                // decode in the category.
                is_last_tile
            };
        let has_alpha_item = !self.tiles[DecodingItem::ALPHA.usize()].is_empty();
        // Split the tiles array into two mutable arrays so that we can validate the
        // properties of tiles with index > first_tile_index with that of the first decoded tile.
        if tile_index > self.tiles[decoding_item.usize()].len() {
            return AvifError::invalid_argument();
        }
        let (tiles_slice1, tiles_slice2) =
            self.tiles[decoding_item.usize()].split_at_mut(tile_index);
        let tile = tiles_slice2.first_mut().ok_or(AvifError::InvalidArgument)?;
        let sample = tile
            .input
            .samples
            .get(image_index)
            .ok_or(AvifError::NoImagesRemaining)?;
        let io = &mut self.io.unwrap_mut();
        let category = decoding_item.category;

        let codec = self
            .codecs
            .get_mut(tile.codec_index)
            .ok_or(AvifError::InvalidArgument)?;
        let item = if sample.item_id == 0 { None } else { self.items.get(&sample.item_id) };
        let no_buffer = None;
        let data_buffer = item.map_or(&no_buffer, |i| &i.data_buffer);
        let data = match (
            self.settings.allow_progressive,
            sample.data(io, data_buffer),
        ) {
            (_, Ok(data)) => data,
            (true, Err(AvifError::TruncatedData) | Err(AvifError::NoContent)) => {
                return AvifError::waiting_on_io()
            }
            (_, Err(err)) => return Err(err),
        };
        if category == Category::Color && decoding_item.item_idx == 0 && !has_alpha_item {
            tile.image.alpha_present = self.image.alpha_present;
        }
        let dst_image = match dst_image_override {
            Some(img) => img,
            None => match category {
                Category::Color | Category::Alpha if (decoding_item.item_idx == 0) => {
                    &mut self.image
                }
                Category::Color | Category::Alpha => {
                    &mut self.extra_inputs[decoding_item.item_idx - 1]
                }
                Category::Gainmap => &mut self.gainmap.image,
            },
        };

        let tile_info = &self.tile_info[decoding_item.usize()];
        if !tile_info.is_grid() && !tile_info.is_overlay() {
            // In the non-grid, non-overlay path below, dst_image points to memory owned by the
            // codec, which may be released by get_next_image(). Clear these planes so that they
            // are not left dangling if decoding this tile fails.
            let planes = if category == Category::Color && !has_alpha_item {
                &ALL_PLANES
            } else {
                category.planes()
            };
            dst_image.free_planes(planes);
        }
        let next_image_result = codec.get_next_image(
            data,
            sample.spatial_id,
            &mut tile.image,
            category,
            item,
            signal_eos,
        );
        if next_image_result.is_err() {
            if cfg!(feature = "android_mediacodec")
                && cfg!(feature = "heic")
                && tile.codec_config.compression_format() == CompressionFormat::Heic
                && category == Category::Alpha
            {
                // When decoding HEIC on Android, if the alpha channel decoding fails, simply
                // ignore it and return the rest of the image.
                checked_incr!(self.tile_info[decoding_item.usize()].decoded_tile_count, 1);
                return Ok(());
            } else {
                return next_image_result;
            }
        }

        if category == Category::Alpha && tile.image.yuv_range == YuvRange::Limited {
            tile.image.alpha_to_full_range()?;
        }
        tile.image
            .scale_category(tile.width, tile.height, category)?;

        if self.tile_info[decoding_item.usize()].is_grid() {
            if self.tile_info[decoding_item.usize()].is_overlay() {
                return AvifError::not_implemented();
            }

            if tile_index == first_tile_index {
                let grid = &self.tile_info[decoding_item.usize()].grid;
                validate_grid_image_dimensions(&tile.image, grid)?;
                match category {
                    Category::Color | Category::Gainmap => {
                        dst_image.copy_properties_from(&tile.image, &tile.codec_config);
                        dst_image.resolve_grid_crop_and_scale(
                            grid,
                            category,
                            crop_rect,
                            scaled_size,
                        )?;
                        dst_image.allocate_planes(category)?;
                        if category == Category::Color
                            && ((dst_image.alpha_present && !has_alpha_item)
                                || tile.image.has_plane(Plane::A))
                        {
                            dst_image.allocate_planes(Category::Alpha)?;
                            dst_image.alpha_present = true;
                        }
                    }
                    Category::Alpha => {
                        dst_image.resolve_grid_crop_and_scale(
                            grid,
                            category,
                            crop_rect,
                            scaled_size,
                        )?;
                        // Alpha is always just one plane and the depth has been validated
                        // to be the same as the color planes' depth.
                        dst_image.allocate_planes(category)?;
                    }
                }
            }
            if tile_index > first_tile_index {
                let first_tile = tiles_slice1
                    .get(first_tile_index)
                    .ok_or(AvifError::InvalidArgument)?;
                if !tile.image.has_same_properties_and_cicp(&first_tile.image) {
                    return AvifError::invalid_image_grid("grid image contains mismatched tiles");
                }
            }

            if let Some(sz) = scaled_size {
                dst_image.copy_scaled_from_tile(
                    &tile.image,
                    &self.tile_info[decoding_item.usize()].grid,
                    tile_index as u32,
                    category,
                    crop_rect.as_ref(),
                    sz,
                )?;
            } else {
                dst_image.copy_from_tile(
                    &tile.image,
                    &self.tile_info[decoding_item.usize()].grid,
                    tile_index as u32,
                    category,
                    crop_rect.as_ref(),
                )?;
            }
        } else if self.tile_info[decoding_item.usize()].is_overlay() {
            if tile_index == 0 {
                let overlay = &self.tile_info[decoding_item.usize()].overlay;
                let canvas_fill_values =
                    dst_image.convert_rgba16_to_yuva(overlay.canvas_fill_value);
                match category {
                    Category::Color | Category::Gainmap => {
                        dst_image.width = overlay.width;
                        dst_image.height = overlay.height;
                        dst_image.copy_properties_from(&tile.image, &tile.codec_config);
                        dst_image
                            .allocate_planes_with_default_values(category, canvas_fill_values)?;
                        if category == Category::Color
                            && ((dst_image.alpha_present && !has_alpha_item)
                                || tile.image.has_plane(Plane::A))
                        {
                            dst_image.allocate_planes_with_default_values(
                                Category::Alpha,
                                canvas_fill_values,
                            )?;
                            dst_image.alpha_present = true;
                        }
                    }
                    Category::Alpha => {
                        // Alpha is always just one plane and the depth has been validated
                        // to be the same as the color planes' depth.
                        dst_image
                            .allocate_planes_with_default_values(category, canvas_fill_values)?;
                    }
                }
            }
            if let Some(first_tile) = tiles_slice1.first() {
                let first_tile_image = &first_tile.image;
                if tile.image.width != first_tile_image.width
                    || tile.image.height != first_tile_image.height
                    || tile.image.depth != first_tile_image.depth
                    || tile.image.yuv_format != first_tile_image.yuv_format
                    || tile.image.yuv_range != first_tile_image.yuv_range
                    || tile.image.color_primaries != first_tile_image.color_primaries
                    || tile.image.transfer_characteristics
                        != first_tile_image.transfer_characteristics
                    || tile.image.matrix_coefficients != first_tile_image.matrix_coefficients
                {
                    return AvifError::invalid_image_grid(
                        "overlay image contains mismatched tiles",
                    );
                }
            }
            dst_image.copy_and_overlay_from_tile(
                &tile.image,
                &self.tile_info[decoding_item.usize()],
                tile_index as u32,
                category,
            )?;
        } else {
            // Non-grid, non-overlay path.
            // The only tile is the whole image. The memory is owned by the
            // underlying codec or its CrabbyAvif wrapper. It will stay valid
            // until the next frame or until the Decoder instance destruction.
            // dst_image can just point to that memory.
            //
            // If dst_image is Decoder::image or Decoder::gainmap::image:
            //   The user can only access that memory through read-only
            //   Decoder::image() and Decoder::gainmap(), and the lifetimes of
            //   the returned references cannot exceed Decoder::next_image() nor
            //   the Decoder instance's own lifetime (and thus its codecs').
            //
            // If there are Sample Transforms:
            //   dst_image is Decoder::extra_inputs with its own codec instance.
            //   All the tiles are combined in apply_sample_transform() into
            //   Decoder::image which owns its buffer.

            match category {
                Category::Color | Category::Gainmap => {
                    dst_image.width = tile.image.width;
                    dst_image.height = tile.image.height;
                    dst_image.copy_properties_from(&tile.image, &tile.codec_config);
                }
                Category::Alpha => {
                    if !dst_image.has_same_properties(&tile.image) {
                        return AvifError::decode_alpha_failed();
                    }
                }
            }

            let planes = if category == Category::Color && tile.image.has_plane(Plane::A) {
                &ALL_PLANES
            } else {
                category.planes()
            };
            for plane in planes {
                let plane = plane.as_usize();
                if let Some(src_plane) = tile.image.planes[plane].take() {
                    dst_image.planes[plane] = match src_plane {
                        Pixels::Buffer(b) if b.is_empty() => None,
                        Pixels::Buffer16(b) if b.is_empty() => None,
                        other => Some(other),
                    };
                    dst_image.row_bytes[plane] = tile.image.row_bytes[plane];
                } else {
                    dst_image.planes[plane] = None;
                    dst_image.row_bytes[plane] = 0;
                }
            }
        }
        checked_incr!(self.tile_info[decoding_item.usize()].decoded_tile_count, 1);
        Ok(())
    }

    // Returns true if decode_tile_region() may be used for decoding_item, which must then be a
    // single-tile image (not a grid, an overlay or a sample transform) whose codec can decode a
    // region of it. For alpha, the alpha tile must also have the given uncropped dimensions of the
    // color image, since the alpha plane is cropped like the color planes.
    fn can_decode_tile_region(
        &self,
        decoding_item: DecodingItem,
        uncropped_color_dims: Option<(u32, u32)>,
    ) -> bool {
        let tile_info = &self.tile_info[decoding_item.usize()];
        if decoding_item.item_idx != 0
            || tile_info.is_grid()
            || tile_info.is_overlay()
            || tile_info.is_sample_transform()
            || tile_info.decoded_tile_count != 0
            || self.settings.allow_progressive
            || self.settings.allow_incremental
        {
            return false;
        }
        let [tile] = self.tiles[decoding_item.usize()].as_slice() else {
            return false;
        };
        if uncropped_color_dims.is_some_and(|dims| dims != (tile.width, tile.height)) {
            return false;
        }
        // Only the native AV1 decoder can decode a region of an image.
        match self.codecs.get(tile.codec_index).map(|codec| codec.codec()) {
            #[cfg(feature = "native_av1")]
            Some(CodecChoice::Native) => true,
            _ => false,
        }
    }

    // Decodes only the region rect of the single tile of decoding_item (see
    // can_decode_tile_region()) into the image of decoding_item (Decoder::image for color and
    // alpha, Decoder::gainmap::image for the gain map). The result is identical to decoding the
    // whole tile with decode_tile() and cropping it to rect afterwards. For color and gain map,
    // rect must be aligned to the pixel format of the image. For alpha, rect must have the
    // dimensions of the already decoded and cropped color image.
    // Returns false without decoding anything if the codec cannot decode that region, in which
    // case the whole tile has to be decoded and cropped instead.
    fn decode_tile_region(
        &mut self,
        image_index: usize,
        decoding_item: DecodingItem,
        rect: &CropRect,
    ) -> AvifResult<bool> {
        let category = decoding_item.category;
        let tile = self.tiles[decoding_item.usize()]
            .first()
            .ok_or(AvifError::InvalidArgument)?;
        let sample = tile
            .input
            .samples
            .get(image_index)
            .ok_or(AvifError::NoImagesRemaining)?;
        let item = if sample.item_id == 0 { None } else { self.items.get(&sample.item_id) };
        let no_buffer = None;
        let data_buffer = item.map_or(&no_buffer, |i| &i.data_buffer);
        let io = self.io.as_mut().ok_or(AvifError::IoNotSet)?;
        let data = sample.data(io, data_buffer)?;

        let mut aligned_rect = *rect;
        if category == Category::Color || category == Category::Gainmap {
            let yuv_format = if category == Category::Color {
                self.image.yuv_format
            } else {
                self.gainmap.image.yuv_format
            };
            aligned_rect = rect.align_to_pixel_format(yuv_format);
        }

        if category == Category::Gainmap {
            self.gainmap.image.free_planes(category.planes());
        } else {
            self.image.free_planes(category.planes());
        }

        let codec = self
            .codecs
            .get_mut(tile.codec_index)
            .ok_or(AvifError::UnknownError("missing codec".into()))?;
        // Decode into a new image rather than into tile.image, which holds the properties of the
        // whole image (checked by the codecs when decoding alpha planes).
        let mut region_image = Image::default();
        match codec.get_next_image_region(
            data,
            sample.spatial_id,
            &aligned_rect,
            (tile.width, tile.height),
            &mut region_image,
            category,
        ) {
            Ok(()) => {}
            Err(AvifError::NotImplemented) => return Ok(false),
            Err(err) => return Err(err),
        }
        let codec_config = &tile.codec_config;

        if category == Category::Alpha && region_image.yuv_range == YuvRange::Limited {
            region_image.alpha_to_full_range()?;
        }
        let dst_image = match category {
            Category::Color | Category::Alpha => &mut self.image,
            Category::Gainmap => &mut self.gainmap.image,
        };
        match category {
            Category::Color | Category::Gainmap => {
                dst_image.width = region_image.width;
                dst_image.height = region_image.height;
                dst_image.copy_properties_from(&region_image, codec_config);
                // Same as Image::crop_in_place().
                dst_image.clap = None;
            }
            Category::Alpha => {
                if !dst_image.has_same_properties(&region_image) {
                    return AvifError::decode_alpha_failed();
                }
            }
        }
        let planes = if category == Category::Color && region_image.has_plane(Plane::A) {
            &ALL_PLANES
        } else {
            category.planes()
        };
        for plane in planes {
            let plane = plane.as_usize();
            dst_image.planes[plane] = match region_image.planes[plane].take() {
                Some(Pixels::Buffer(b)) if b.is_empty() => None,
                Some(Pixels::Buffer16(b)) if b.is_empty() => None,
                other => other,
            };
            dst_image.row_bytes[plane] = if dst_image.planes[plane].is_some() {
                region_image.row_bytes[plane]
            } else {
                0
            };
        }
        checked_incr!(self.tile_info[decoding_item.usize()].decoded_tile_count, 1);
        Ok(true)
    }

    // If grid_subset is set, only the given cells are read and decoded, into an image with the
    // dimensions of the given region (or scaled_size if also set). This is not compatible with
    // incremental decoding, and the item is considered fully decoded afterwards.
    fn decode_grid(
        &mut self,
        image_index: usize,
        decoding_item: DecodingItem,
        grid_subset: Option<(&[usize], CropRect)>,
        scaled_size: Option<ImageSize>,
        dst_image_override: Option<&mut Image>,
    ) -> AvifResult<Option<(u8, PixelFormat)>> {
        let tile_count = self.tiles[decoding_item.usize()].len();
        if tile_count == 0 {
            return Ok(None);
        }
        let mut payloads = Vec::new();
        let mut pending_read = false;
        let first_tile_index = if let Some((indices, _)) = grid_subset {
            if self.settings.allow_incremental || !self.tile_info[decoding_item.usize()].is_grid() {
                return AvifError::invalid_argument();
            }
            let first_tile_index = *indices.first().ok_or(AvifError::InvalidArgument)?;
            for &tile_index in indices {
                let tile = self.tiles[decoding_item.usize()]
                    .get(tile_index)
                    .ok_or(AvifError::InvalidArgument)?;
                let sample = tile
                    .input
                    .samples
                    .get(image_index)
                    .ok_or(AvifError::NoImagesRemaining)?;
                let item_data_buffer = if sample.item_id == 0 {
                    &None
                } else {
                    &self
                        .items
                        .get(&sample.item_id)
                        .ok_or_else(|| AvifError::BmffParseFailed("missing item".into()))?
                        .data_buffer
                };
                let io = self.io.as_mut().ok_or(AvifError::IoNotSet)?;
                let data = sample.data(io, item_data_buffer)?;
                payloads.try_push(data.try_to_vec()?)?;
            }
            first_tile_index
        } else {
            let previous_decoded_tile_count =
                self.tile_info[decoding_item.usize()].decoded_tile_count as usize;
            if previous_decoded_tile_count >= tile_count {
                // All the cells were decoded during a previous call that returned WaitingOnIo
                // because of another decoding item.
                return Ok(None);
            }
            for tile_index in previous_decoded_tile_count..tile_count {
                let tile = self.tiles[decoding_item.usize()]
                    .get(tile_index)
                    .ok_or(AvifError::InvalidArgument)?;
                let sample = tile
                    .input
                    .samples
                    .get(image_index)
                    .ok_or(AvifError::NoImagesRemaining)?;
                let item_data_buffer = if sample.item_id == 0 {
                    &None
                } else {
                    &self.items.get(&sample.item_id).unwrap().data_buffer
                };
                let io = &mut self.io.unwrap_mut();
                let data = match sample.data(io, item_data_buffer) {
                    Ok(data) => data,
                    Err(AvifError::WaitingOnIo) => {
                        if self.settings.allow_incremental {
                            if payloads.is_empty() {
                                // No cells have been read. Nothing to decode.
                                return AvifError::waiting_on_io();
                            } else {
                                // One or more cells have been read. Decode them.
                                pending_read = true;
                                break;
                            }
                        } else {
                            return AvifError::waiting_on_io();
                        }
                    }
                    Err(err) => return Err(err),
                };
                payloads.try_push(data.try_to_vec()?)?;
            }
            previous_decoded_tile_count
        };
        let grid = &self.tile_info[decoding_item.usize()].grid;
        // If we are not doing incremental decode, all the cells must have been read.
        if grid_subset.is_none()
            && !self.settings.allow_incremental
            && checked_mul!(grid.rows, grid.columns)? != payloads.len() as u32
        {
            return AvifError::invalid_argument();
        }
        let first_tile = self.tiles[decoding_item.usize()]
            .get(first_tile_index)
            .ok_or(AvifError::InvalidArgument)?;
        let first_tile_sample = first_tile
            .input
            .samples
            .get(image_index)
            .ok_or(AvifError::NoImagesRemaining)?;
        let category = decoding_item.category;
        let dst_image = match dst_image_override {
            Some(img) => img,
            None => {
                if category == Category::Gainmap {
                    &mut self.gainmap.image
                } else {
                    &mut self.image
                }
            }
        };
        let (cell_index, expected_cell_count, cell_indices, crop_rect) =
            if let Some((indices, rect)) = grid_subset {
                (0, payloads.len(), Some(indices), Some(rect))
            } else {
                (
                    first_tile_index,
                    first_tile_index + payloads.len(),
                    None,
                    None,
                )
            };
        let mut grid_image_helper = GridImageHelper {
            grid,
            image: dst_image,
            category,
            cell_index,
            expected_cell_count,
            codec_config: &first_tile.codec_config,
            first_cell_image: None,
            tile_width: first_tile.width,
            tile_height: first_tile.height,
            cell_indices,
            crop_rect,
            scaled_size,
            raw_cell_props: None,
        };
        let codec = self
            .codecs
            .get_mut(first_tile.codec_index)
            .ok_or(AvifError::InvalidArgument)?;
        let next_image_result = codec.get_next_image_grid(
            &payloads,
            first_tile_sample.spatial_id,
            &mut grid_image_helper,
        );
        if next_image_result.is_err() {
            if cfg!(feature = "android_mediacodec")
                && cfg!(feature = "heic")
                && first_tile.codec_config.compression_format() == CompressionFormat::Heic
                && category == Category::Alpha
            {
                // When decoding HEIC on Android, if the alpha channel decoding fails, simply
                // ignore it and return the rest of the image.
            } else {
                next_image_result?;
            }
        } else if !grid_image_helper.is_grid_complete()? {
            return AvifError::unknown_error("codec did not decode all cells");
        }
        let raw_cell_props = grid_image_helper.raw_cell_props;
        if grid_subset.is_some() {
            self.tile_info[decoding_item.usize()].decoded_tile_count =
                self.tile_info[decoding_item.usize()].tile_count;
        } else {
            checked_incr!(
                self.tile_info[decoding_item.usize()].decoded_tile_count,
                u32_from_usize(payloads.len())?
            );
        }
        if pending_read {
            AvifError::waiting_on_io()
        } else {
            Ok(raw_cell_props)
        }
    }

    fn can_use_decode_grid(&self, decoding_item: DecodingItem) -> bool {
        let Some((first_tile, rest_tiles)) = self.tiles[decoding_item.usize()].split_first() else {
            return false;
        };
        let Some(codec) = self.codecs.get(first_tile.codec_index) else {
            return false;
        };
        let codec = codec.codec();
        // Has to be a grid.
        self.tile_info[decoding_item.usize()].is_grid()
            // Multi-sample progressive grids need cross-layer reference state preserved across
            // layers, so keep them on `decode_tile`.
            && first_tile.input.samples.len() == 1
            // Has to be one of the supported codecs.
            && match codec {
                CodecChoice::MediaCodec | CodecChoice::Dav1d => true,
                #[cfg(feature = "native_av1")]
                CodecChoice::Native => true,
                _ => false,
            }
            // All the tiles must use the same codec instance.
            && rest_tiles
                .iter()
                .all(|x| x.codec_index == first_tile.codec_index)
    }

    fn can_use_decode_until(&self) -> bool {
        self.image.image_sequence_track_present
            && self.source == Source::Tracks
            && cfg!(feature = "dav1d")
    }

    // Whether decode_until() can decode the color and alpha tracks of an image sequence at the
    // same time rather than one after the other. Each track keeps its own codec instance with
    // max_threads threads, so up to twice max_threads threads decode at the same time (intentional
    // so the color track stays fully threaded once the 1-plane alpha track finishes). With a
    // single thread, the tracks are decoded one after the other so that only one thread decodes.
    fn can_decode_alpha_concurrently(&self) -> bool {
        // Match dav1d's conversion: an out-of-range thread count falls back to 1 thread.
        if i32::try_from(self.settings.max_threads).unwrap_or(1) < 2
            || !self.can_use_decode_until()
            || !matches!(
                self.settings.image_content_to_decode,
                ImageContentType::ColorAndAlpha | ImageContentType::All
            )
        {
            return false;
        }
        let (Some(color_tile), Some(alpha_tile)) = (
            self.tiles[DecodingItem::COLOR.usize()].first(),
            self.tiles[DecodingItem::ALPHA.usize()].first(),
        ) else {
            return false;
        };
        if color_tile.codec_index == alpha_tile.codec_index {
            return false;
        }
        let (Some(color_codec), Some(alpha_codec)) = (
            self.codecs.get(color_tile.codec_index),
            self.codecs.get(alpha_tile.codec_index),
        ) else {
            return false;
        };
        color_codec.codec() == CodecChoice::Dav1d && alpha_codec.codec() == CodecChoice::Dav1d
    }

    // Decodes the color and alpha tracks in `pending` concurrently when the alpha codec
    // implements `Send`. Returns `Ok(false)` without decoding anything if concurrent execution
    // does not apply, so the caller falls back to decoding sequentially.
    fn decode_color_and_alpha_concurrently(
        &mut self,
        pending: &[PendingSequenceDecode],
    ) -> AvifResult<bool> {
        let [color, alpha] = pending else {
            return Ok(false);
        };
        if color.decoding_item != DecodingItem::COLOR
            || alpha.decoding_item != DecodingItem::ALPHA
            || !self.can_decode_alpha_concurrently()
        {
            return Ok(false);
        }
        let Ok([color_tiles, alpha_tiles]) = self
            .tiles
            .get_disjoint_mut([DecodingItem::COLOR.usize(), DecodingItem::ALPHA.usize()])
        else {
            return Ok(false);
        };
        let (Some(color_tile), Some(alpha_tile)) =
            (color_tiles.first_mut(), alpha_tiles.first_mut())
        else {
            return Ok(false);
        };
        let Ok([color_codec, alpha_codec]) = self
            .codecs
            .get_disjoint_mut([color_tile.codec_index, alpha_tile.codec_index])
        else {
            return Ok(false);
        };
        let Some(alpha_codec) = alpha_codec.as_send_mut() else {
            return Ok(false);
        };
        // Clear both tracks' planes before decoding so neither remains dangling on failure and
        // `alpha_tile.image` holds no stale `PointerSlice` across threads.
        self.image.free_planes(&ALL_PLANES);
        alpha_tile.image.free_planes(&ALL_PLANES);
        // SAFETY: `alpha_tile.image` has no plane pointers (`free_planes(&ALL_PLANES)` above) and
        // is exclusively borrowed; `alpha_codec` is a `SendDecoder` running on its own `Codec`
        // instance whose output slices remain valid for subsequent reads after `join()`.
        #[allow(unsafe_code)]
        let mut send_alpha_image =
            unsafe { crate::codecs::SendImageMut::new(&mut alpha_tile.image) };
        let parallel_res = std::thread::scope(|scope| {
            let Ok(alpha_handle) = std::thread::Builder::new().spawn_scoped(scope, move || {
                alpha_codec.get_last_image(
                    &alpha.payloads,
                    alpha.spatial_id,
                    send_alpha_image.as_mut(),
                    Category::Alpha,
                )
            }) else {
                return None;
            };
            let color_res = color_codec.get_last_image(
                &color.payloads,
                color.spatial_id,
                &mut color_tile.image,
                Category::Color,
            );
            let alpha_res = alpha_handle
                .join()
                .unwrap_or_else(|_| AvifError::unknown_error("decoding thread panicked"));
            Some((color_res, alpha_res))
        });
        let Some((color_res, alpha_res)) = parallel_res else {
            return Ok(false);
        };
        if color_res.is_err() || alpha_res.is_err() {
            color_tile.image.free_planes(&ALL_PLANES);
            alpha_tile.image.free_planes(&ALL_PLANES);
        }
        color_res?;
        alpha_res?;
        Ok(true)
    }

    fn decode_tiles(
        &mut self,
        image_index: usize,
        effective_crop: Option<CropRect>,
        scaled_size: Option<ImageSize>,
        grid_subsets: &[Option<Vec<usize>>; DecodingItem::COUNT],
    ) -> AvifResult<(bool, bool)> {
        let mut decoded_something = false;
        let mut waiting_on_io = false;
        let mut color_scaled_in_grid = false;
        let mut gainmap_scaled_in_grid = false;
        // Dimensions and raw (depth, yuv_format) of the color image before cropping/scaling. The
        // alpha image is decoded to these properties before being cropped/scaled if it cannot be
        // cropped/scaled while being decoded.
        // parsed_image describes the active thumbnail, if any.
        let mut uncropped_color_dims = (self.parsed_image.width, self.parsed_image.height);
        let mut unscaled_color_props: Option<(u8, PixelFormat)> = None;
        let mut actual_crop = effective_crop;
        for decoding_item in self.settings.image_content_to_decode.decoding_items() {
            let tile_count = self.tiles[decoding_item.usize()].len();
            if tile_count == 0 {
                continue;
            }
            if decoding_item.category == Category::Alpha {
                // Wait for at least one tile of the corresponding color item to be decoded so
                // image dimensions and bit depth are populated before decoding alpha.
                let color_item = DecodingItem::color(decoding_item.item_idx).usize();
                if !self.tiles[color_item].is_empty()
                    && self.tile_info[color_item].decoded_tile_count == 0
                {
                    continue;
                }
            }
            if let (Some(indices), Some(rect)) =
                (grid_subsets[decoding_item.usize()].as_deref(), actual_crop)
            {
                let raw_props = if self.can_use_decode_grid(decoding_item) {
                    self.decode_grid(
                        image_index,
                        decoding_item,
                        Some((indices, rect)),
                        scaled_size,
                        None,
                    )?
                } else {
                    let first_tile_index = *indices.first().ok_or(AvifError::InvalidArgument)?;
                    for (pos, &tile_index) in indices.iter().enumerate() {
                        let is_last = pos + 1 == indices.len();
                        self.decode_tile(
                            image_index,
                            decoding_item,
                            tile_index,
                            first_tile_index,
                            is_last,
                            Some(rect),
                            scaled_size,
                            None,
                        )?;
                    }
                    self.tile_info[decoding_item.usize()].decoded_tile_count =
                        self.tile_info[decoding_item.usize()].tile_count;
                    let first_img = &self.tiles[decoding_item.usize()]
                        .get(first_tile_index)
                        .ok_or(AvifError::InvalidArgument)?
                        .image;
                    Some((first_img.depth, first_img.yuv_format))
                };
                if decoding_item == DecodingItem::COLOR {
                    // Same dimensions as a full decode of the grid.
                    let grid = &self.tile_info[decoding_item.usize()].grid;
                    uncropped_color_dims = (grid.width, grid.height);
                    unscaled_color_props = raw_props;
                    actual_crop = Some(rect.align_to_pixel_format(self.image.yuv_format));
                    color_scaled_in_grid = scaled_size.is_some();
                } else if decoding_item == DecodingItem::GAINMAP {
                    gainmap_scaled_in_grid = scaled_size.is_some();
                }
                decoded_something = true;
            } else if let Some(rect) = actual_crop.filter(|_| decoding_item.item_idx == 0) {
                if decoding_item == DecodingItem::ALPHA {
                    if !color_scaled_in_grid
                        && self.can_decode_tile_region(decoding_item, Some(uncropped_color_dims))
                        && self.decode_tile_region(image_index, decoding_item, &rect)?
                    {
                        decoded_something = true;
                        continue;
                    }
                    let mut temp_alpha_image = self.image.shallow_clone();
                    temp_alpha_image.width = uncropped_color_dims.0;
                    temp_alpha_image.height = uncropped_color_dims.1;
                    if let Some((raw_depth, raw_fmt)) = unscaled_color_props {
                        temp_alpha_image.depth = raw_depth;
                        temp_alpha_image.yuv_format = raw_fmt;
                    }
                    if self.can_use_decode_grid(decoding_item) {
                        self.decode_grid(
                            image_index,
                            decoding_item,
                            None,
                            None,
                            Some(&mut temp_alpha_image),
                        )?;
                    } else {
                        let previous_decoded_tile_count =
                            self.tile_info[decoding_item.usize()].decoded_tile_count as usize;
                        for tile_index in previous_decoded_tile_count..tile_count {
                            let is_last = tile_index + 1 == tile_count;
                            self.decode_tile(
                                image_index,
                                decoding_item,
                                tile_index,
                                /* first_tile_index= */ 0,
                                is_last,
                                /* crop_rect= */ None,
                                /* scaled_size= */ None,
                                Some(&mut temp_alpha_image),
                            )?;
                        }
                    }
                    if temp_alpha_image.has_plane(Plane::A) {
                        if !rect.covers(temp_alpha_image.width, temp_alpha_image.height) {
                            temp_alpha_image.crop_planes_in_place(&A_PLANE, &rect)?;
                            let aligned_alpha =
                                rect.align_to_pixel_format(temp_alpha_image.yuv_format);
                            temp_alpha_image.width = aligned_alpha.width;
                            temp_alpha_image.height = aligned_alpha.height;
                        }
                        if color_scaled_in_grid {
                            temp_alpha_image.scale_category(
                                self.image.width,
                                self.image.height,
                                Category::Alpha,
                            )?;
                        }
                        self.image.planes[Plane::A.as_usize()] =
                            temp_alpha_image.planes[Plane::A.as_usize()].take();
                        self.image.row_bytes[Plane::A.as_usize()] =
                            temp_alpha_image.row_bytes[Plane::A.as_usize()];
                    }
                    decoded_something = true;
                } else if self.can_decode_tile_region(decoding_item, None)
                    && self.decode_tile_region(image_index, decoding_item, &rect)?
                {
                    if decoding_item == DecodingItem::COLOR {
                        let tile = self.tiles[decoding_item.usize()]
                            .first()
                            .ok_or(AvifError::UnknownError("missing tile".into()))?;
                        uncropped_color_dims = (tile.width, tile.height);
                        actual_crop = Some(rect.align_to_pixel_format(self.image.yuv_format));
                    }
                    decoded_something = true;
                } else {
                    if self.can_use_decode_grid(decoding_item) {
                        self.decode_grid(image_index, decoding_item, None, None, None)?;
                    } else {
                        let previous_decoded_tile_count =
                            self.tile_info[decoding_item.usize()].decoded_tile_count as usize;
                        for tile_index in previous_decoded_tile_count..tile_count {
                            let is_last = tile_index + 1 == tile_count;
                            self.decode_tile(
                                image_index,
                                decoding_item,
                                tile_index,
                                /* first_tile_index= */ 0,
                                is_last,
                                /* crop_rect= */ None,
                                /* scaled_size= */ None,
                                None,
                            )?;
                        }
                    }
                    if decoding_item == DecodingItem::COLOR {
                        uncropped_color_dims = (self.image.width, self.image.height);
                        self.image.crop_in_place(&rect)?;
                        actual_crop = Some(rect.align_to_pixel_format(self.image.yuv_format));
                    } else if decoding_item == DecodingItem::GAINMAP {
                        self.gainmap.image.crop_in_place(&rect)?;
                    }
                    decoded_something = true;
                }
            } else if self.can_use_decode_grid(decoding_item) {
                match self.decode_grid(image_index, decoding_item, None, None, None) {
                    Ok(_) => decoded_something = true,
                    Err(AvifError::WaitingOnIo) => waiting_on_io = true,
                    Err(err) => return Err(err),
                }
            } else {
                let previous_decoded_tile_count =
                    self.tile_info[decoding_item.usize()].decoded_tile_count as usize;
                for tile_index in previous_decoded_tile_count..tile_count {
                    let is_last = tile_index + 1 == tile_count;
                    match self.decode_tile(
                        image_index,
                        decoding_item,
                        tile_index,
                        /* first_tile_index= */ 0,
                        is_last,
                        /* crop_rect= */ None,
                        /* scaled_size= */ None,
                        None,
                    ) {
                        Ok(()) => decoded_something = true,
                        Err(AvifError::WaitingOnIo) => {
                            waiting_on_io = true;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        if waiting_on_io {
            // Decode as many tiles as possible of each item before returning, as the decoded rows
            // need all the items to be decoded to be accessible to the user.
            return AvifError::waiting_on_io();
        }
        if decoded_something {
            Ok((color_scaled_in_grid, gainmap_scaled_in_grid))
        } else {
            AvifError::no_content()
        }
    }

    pub fn next_image(&mut self) -> AvifResult<()> {
        self.next_image_with_options(&DecodeOptions::default())
    }

    /// Same as [`Decoder::next_image()`] with the given options. See [`DecodeOptions`].
    pub fn next_image_with_options(&mut self, options: &DecodeOptions) -> AvifResult<()> {
        if self.io.is_none() {
            self.reset();
            return AvifError::io_not_set();
        }
        if !self.parsing_complete() {
            return AvifError::no_content();
        }

        let next_image_index = checked_add!(self.image_index, 1)?;
        if self
            .previous_android_mediacodec_output_color_format
            .is_some_and(|x| x != self.settings.android_mediacodec_output_color_format)
        {
            return self.nth_image_with_options(u32_from_i32(next_image_index)?, options);
        }
        let has_options = options.crop_rect.is_some() || options.scaled_size.is_some();
        let (composed_crop, scaled_size) = if has_options {
            if next_image_index < 0 || next_image_index as u32 >= self.image_count {
                return AvifError::no_images_remaining();
            }
            self.validate_and_resolve_options(next_image_index as usize, options)?
        } else {
            (None, None)
        };

        if self.can_use_decode_until()
            // If decode_until can be used, always prefer that since we cannot conflate calls
            // between get_last_image and get_next_image.
            && self.decode_until(next_image_index, composed_crop, scaled_size)?
        {
            self.decoded_frame_options = Some(*options);
            return Ok(());
        }

        let sample_index = if self.source == Source::Thumbnail && self.thumbnail_item_ids.len() > 1
        {
            let thumbnail_idx =
                usize::try_from(next_image_index).map_err(|_| AvifError::NoImagesRemaining)?;
            let &thumbnail_item_id = self
                .thumbnail_item_ids
                .get(thumbnail_idx)
                .ok_or(AvifError::NoImagesRemaining)?;
            if self.active_thumbnail_index != Some(thumbnail_idx) {
                let prev_image_index = self.image_index;
                let cicp_set = self.prepare_still_image_item(
                    thumbnail_item_id,
                    /* allow_gainmap= */ false,
                    /* update_io_stats= */ false,
                )?;
                self.image_index = prev_image_index;
                self.image_count = u32_from_usize(self.thumbnail_item_ids.len())?;
                self.image.progressive_state = ProgressiveState::Unavailable;
                if !cicp_set {
                    self.harvest_cicp_from_sequence_header()?;
                }
                self.codecs.clear();
                self.active_thumbnail_index = Some(thumbnail_idx);
                self.parsed_image = self.image.shallow_clone();
                self.parsed_gainmap_image = self.gainmap.image.shallow_clone();
                // prepare_still_image_item() reset the whole decoder state.
                self.decode_with_options_dirty = false;
                self.decoded_frame_options = None;
            }
            0
        } else {
            next_image_index as usize
        };

        self.create_codecs()?;

        let is_sample_transform = self.tile_info[DecodingItem::COLOR.usize()].is_sample_transform();
        if is_sample_transform && scaled_size.is_some() && self.parsed_image.depth == 32 {
            return AvifError::not_implemented();
        }
        let region_for_grids = if is_sample_transform {
            None
        } else if let Some(composed) = composed_crop {
            Some(composed)
        } else if scaled_size.is_some() {
            let (full_w, full_h) =
                if self.settings.image_content_to_decode == ImageContentType::GainMap {
                    (
                        self.parsed_gainmap_image.width,
                        self.parsed_gainmap_image.height,
                    )
                } else {
                    (self.parsed_image.width, self.parsed_image.height)
                };
            Some(CropRect {
                x: 0,
                y: 0,
                width: full_w,
                height: full_h,
            })
        } else {
            None
        };
        let (effective_crop, grid_subsets) = match region_for_grids {
            Some(region) => {
                let (aligned, output_format) = self.align_crop_rect_for_codecs(region);
                // The color crop rectangle is aligned again to the actual pixel format of the
                // decoded color image, which may differ from output_format (so x and y may be
                // rounded down to even values). The alpha cells must cover that final rectangle.
                // This is not an issue for the color cells because their dimensions are even along
                // the chroma-subsampled axes.
                let alpha_cells_rect = CropRect {
                    x: aligned.x & !1,
                    y: aligned.y & !1,
                    width: checked_add!(aligned.width, aligned.x & 1)?,
                    height: checked_add!(aligned.height, aligned.y & 1)?,
                };
                let mut subsets: [Option<Vec<usize>>; DecodingItem::COUNT] = Default::default();
                for decoding_item in self.settings.image_content_to_decode.decoding_items() {
                    let (cells_rect, item_format) = if decoding_item == DecodingItem::ALPHA {
                        // When downscaling per cell, interior cell seams are rounded to the color
                        // image's chroma subsampling, which requires alpha grid cells to also have
                        // even dimensions along the color image's chroma-subsampled axes so color
                        // and alpha cell seams map identically.
                        (
                            &alpha_cells_rect,
                            if scaled_size.is_some() { output_format } else { PixelFormat::Yuv400 },
                        )
                    } else {
                        (&aligned, output_format)
                    };
                    subsets[decoding_item.usize()] =
                        self.grid_tiles_for_crop(decoding_item, cells_rect, item_format)?;
                }
                if scaled_size.is_some() && subsets[DecodingItem::COLOR.usize()].is_none() {
                    subsets[DecodingItem::ALPHA.usize()] = None;
                }
                if composed_crop.is_some() || subsets.iter().any(|s| s.is_some()) {
                    (Some(aligned), subsets)
                } else {
                    (None, subsets)
                }
            }
            None => (None, Default::default()),
        };

        match (
            self.settings.allow_progressive,
            self.prepare_samples(sample_index, &grid_subsets),
        ) {
            (_, Ok(_)) | (true, Err(AvifError::WaitingOnIo)) => {}
            (_, Err(err)) => return Err(err),
        }
        // Apart from a thumbnail switch, the previously decoded image has been left untouched so
        // far, for example if there are no images remaining. Prepare the decoder state for decoding
        // the new image. This drops the planes if this or the previous decode used options, so a
        // failure from now on may leave the image without pixels.
        if self.is_current_frame_fully_decoded() {
            for decoding_item in DecodingItem::ALL_USIZE {
                self.tile_info[decoding_item].decoded_tile_count = 0;
            }
        }
        self.reset_decode_with_options_state();
        self.create_codecs()?;
        if has_options {
            self.begin_decode_with_options();
        }
        self.decoded_frame_options = None;
        let (color_scaled_in_grid, gainmap_scaled_in_grid) =
            self.decode_tiles(sample_index, effective_crop, scaled_size, &grid_subsets)?;

        if is_sample_transform {
            // The tokens were created in parse_sato() which was only called
            // if a sato item was processed in find_and_parse_item(), meaning
            // allow_sample_transform is true.
            assert!(self.settings.allow_sample_transform);

            match self.image.depth {
                #[cfg(feature = "satofloat")]
                32 => {
                    if scaled_size.is_some() {
                        return AvifError::not_implemented();
                    }
                    // 32 bits are supported only for Recipe::Float32b, so expect it.
                    let expected_recipe = SampleTransform::from_float32b_recipe()?;
                    if self.tile_info[DecodingItem::COLOR.usize()].sample_transform
                        != expected_recipe
                    {
                        // 32 bits are not supported for other recipes.
                        return AvifError::unsupported_depth();
                    }
                    // Decoder::image() cannot return 32-bit float samples.
                    // Wait for Decoder::image_float() to be called before applying the
                    // sample transform.
                    if let Some(composed) = composed_crop {
                        for extra_input in &mut self.extra_inputs {
                            // Unused extra inputs have no planes and no dimensions.
                            if extra_input.has_plane(Plane::Y) {
                                extra_input.crop_in_place(&composed)?;
                            }
                        }
                    }
                }
                8 | 10 | 12 | 16 => {
                    self.tile_info[DecodingItem::COLOR.usize()]
                        .sample_transform
                        .allocate_planes_and_apply(
                            &self.extra_inputs.each_ref(),
                            &mut self.image,
                        )?;
                }
                _ => return AvifError::unsupported_depth(),
            }
            if let Some(composed) = composed_crop {
                // For 32-bit float samples, this only crops the alpha plane (if any).
                self.image.crop_in_place(&composed)?;
            }
        }

        if let Some(sz) = scaled_size {
            if self.settings.image_content_to_decode == ImageContentType::GainMap {
                if !gainmap_scaled_in_grid {
                    self.gainmap.image.scale_planes_in_place(
                        sz.width,
                        sz.height,
                        Category::Gainmap,
                    )?;
                }
                self.gainmap.image.clap = None;
            } else if self.settings.image_content_to_decode.color() {
                if !color_scaled_in_grid {
                    self.image
                        .scale_planes_in_place(sz.width, sz.height, Category::Color)?;
                }
                self.image.clap = None;
            }
        }

        self.decoded_frame_options = Some(*options);
        self.image_index = next_image_index;
        self.image_timing = self.nth_image_timing(self.image_index as u32)?;
        Ok(())
    }

    fn is_current_frame_fully_decoded(&self) -> bool {
        if !self.parsing_complete() {
            return false;
        }
        for decoding_item in self.settings.image_content_to_decode.decoding_items() {
            if !self.tile_info[decoding_item.usize()].is_fully_decoded() {
                return false;
            }
        }
        true
    }

    pub fn nth_image(&mut self, index: u32) -> AvifResult<()> {
        self.nth_image_with_options(index, &DecodeOptions::default())
    }

    /// Same as [`Decoder::nth_image()`] with the given options. See [`DecodeOptions`].
    pub fn nth_image_with_options(
        &mut self,
        index: u32,
        options: &DecodeOptions,
    ) -> AvifResult<()> {
        if self.io.is_none() {
            self.reset();
            return AvifError::io_not_set();
        }
        if !self.parsing_complete() {
            return AvifError::no_content();
        }
        if index >= self.image_count {
            return AvifError::no_images_remaining();
        }
        if self
            .previous_android_mediacodec_output_color_format
            .is_some_and(|x| x != self.settings.android_mediacodec_output_color_format)
        {
            self.reset();
            self.parse()?;
        }
        let requested_index = i32_from_u32(index)?;
        if requested_index == checked_add!(self.image_index, 1)? {
            return self.next_image_with_options(options);
        }
        if requested_index == self.image_index
            && self.is_current_frame_fully_decoded()
            && self.decoded_frame_options == Some(*options)
        {
            // Current frame which is already fully decoded with the same options has been
            // requested. Do nothing.
            return Ok(());
        }
        let (composed_crop, scaled_size) =
            self.validate_and_resolve_options(index as usize, options)?;
        let nearest_keyframe = i32_from_u32(self.nearest_keyframe(index))?;
        if nearest_keyframe > checked_add!(self.image_index, 1)?
            || requested_index <= self.image_index
        {
            if requested_index <= self.image_index
                && cfg!(feature = "android_mediacodec")
                && !self.image.image_sequence_track_present
            {
                // The Android MediaCodec instances were signaled the end of the stream after the
                // last decoded frame of this still image, so they cannot decode it again (for
                // example with different options). Re-create them. The decoded planes may point
                // to memory owned by these instances, so drop them as well.
                self.image.free_planes(&ALL_PLANES);
                self.gainmap.image.free_planes(&ALL_PLANES);
                for extra_input in &mut self.extra_inputs {
                    extra_input.free_planes(&ALL_PLANES);
                }
                self.codecs.clear();
            }
            // Start decoding from the nearest keyframe.
            self.image_index = nearest_keyframe - 1;
        }
        if self.can_use_decode_until()
            && self.decode_until(requested_index, composed_crop, scaled_size)?
        {
            self.decoded_frame_options = Some(*options);
            return Ok(());
        }
        let default_options = DecodeOptions::default();
        loop {
            let step_options = if checked_add!(self.image_index, 1)? == requested_index {
                options
            } else {
                &default_options
            };
            self.next_image_with_options(step_options)?;
            if requested_index == self.image_index {
                break;
            }
        }
        Ok(())
    }

    // Returns `Ok(true)` if decoded, or `Ok(false)` if `decode_until` is not applicable/supported
    // for the active codecs and the caller should fall back to `next_image` / `decode_tiles`.
    fn decode_until(
        &mut self,
        requested_index: i32,
        composed_crop: Option<CropRect>,
        scaled_size: Option<ImageSize>,
    ) -> AvifResult<bool> {
        if self.io.is_none() {
            return AvifError::io_not_set();
        }
        if requested_index < 0 || requested_index >= i32_from_u32(self.image_count)? {
            return AvifError::no_images_remaining();
        }
        self.create_codecs()?;
        for decoding_item in self.settings.image_content_to_decode.decoding_items() {
            let Some(first_tile) = self.tiles[decoding_item.usize()].first() else {
                continue;
            };
            let codec = self
                .codecs
                .get(first_tile.codec_index)
                .ok_or(AvifError::InvalidArgument)?;
            if codec.codec() != CodecChoice::Dav1d {
                return Ok(false);
            }
        }
        self.reset_decode_with_options_state();
        for decoding_item in DecodingItem::ALL_USIZE {
            self.tile_info[decoding_item].decoded_tile_count = 0;
        }
        if composed_crop.is_some() || scaled_size.is_some() {
            self.begin_decode_with_options();
        }
        self.decoded_frame_options = None;
        let mut decoded_something = false;
        // Collect payloads for all decoding items before decoding any of them so color and alpha
        // tracks can be decoded concurrently when supported.
        let mut pending: Vec<PendingSequenceDecode> = Vec::new();
        for decoding_item in self.settings.image_content_to_decode.decoding_items() {
            if self.tiles[decoding_item.usize()].is_empty() {
                continue;
            }
            let mut payloads = Vec::new();
            let mut spatial_id: Option<u8> = None;
            for image_index in (self.image_index + 1)..=requested_index {
                let tile_index = 0;
                let tile = self.tiles[decoding_item.usize()]
                    .get(tile_index)
                    .ok_or(AvifError::InvalidArgument)?;
                let sample_index =
                    usize::try_from(image_index).map_err(|_| AvifError::NoImagesRemaining)?;
                let sample = tile
                    .input
                    .samples
                    .get(sample_index)
                    .ok_or(AvifError::NoImagesRemaining)?;
                if spatial_id.is_none() {
                    spatial_id = Some(sample.spatial_id);
                }
                let item_data_buffer = if sample.item_id == 0 {
                    &None
                } else {
                    &self.items.get(&sample.item_id).unwrap().data_buffer
                };
                let io = &mut self.io.unwrap_mut();
                let data = sample.data(io, item_data_buffer)?;
                payloads.try_push(data.try_to_vec()?)?;
            }
            // spatial_id is set if and only if there is at least one payload.
            let Some(spatial_id) = spatial_id else {
                continue;
            };
            pending.try_push(PendingSequenceDecode {
                decoding_item,
                payloads,
                spatial_id,
            })?;
        }
        let decoded_concurrently = self.decode_color_and_alpha_concurrently(&pending)?;
        let has_alpha_item = !self.tiles[DecodingItem::ALPHA.usize()].is_empty();
        for PendingSequenceDecode {
            decoding_item,
            payloads,
            spatial_id,
        } in pending
        {
            let category = decoding_item.category;
            let first_tile = self.tiles[decoding_item.usize()]
                .first_mut()
                .ok_or(AvifError::InvalidArgument)?;
            if !decoded_concurrently {
                // The codec may release the memory that self.image points to. Clear these planes
                // so that they are not left dangling if decoding fails.
                let planes = if category == Category::Color && !has_alpha_item {
                    &ALL_PLANES
                } else {
                    category.planes()
                };
                self.image.free_planes(planes);
                let codec = self
                    .codecs
                    .get_mut(first_tile.codec_index)
                    .ok_or(AvifError::InvalidArgument)?;
                codec.get_last_image(&payloads, spatial_id, &mut first_tile.image, category)?;
            }
            if category == Category::Alpha && first_tile.image.yuv_range == YuvRange::Limited {
                first_tile.image.alpha_to_full_range()?;
            }
            first_tile
                .image
                .scale_category(first_tile.width, first_tile.height, category)?;
            match category {
                Category::Color | Category::Gainmap => {
                    self.image.width = first_tile.image.width;
                    self.image.height = first_tile.image.height;
                    self.image
                        .copy_properties_from(&first_tile.image, &first_tile.codec_config);
                }
                Category::Alpha => {
                    if !self.image.has_same_properties(&first_tile.image) {
                        return AvifError::decode_alpha_failed();
                    }
                }
            }
            let planes = if category == Category::Color && first_tile.image.has_plane(Plane::A) {
                &ALL_PLANES
            } else {
                category.planes()
            };
            for plane in planes {
                let plane = plane.as_usize();
                self.image.planes[plane] = first_tile.image.planes[plane].take();
                self.image.row_bytes[plane] = if self.image.planes[plane].is_some() {
                    first_tile.image.row_bytes[plane]
                } else {
                    0
                };
            }
            checked_incr!(self.tile_info[decoding_item.usize()].decoded_tile_count, 1);
            decoded_something = true;
        }
        if !decoded_something {
            return AvifError::no_content();
        }
        if let Some(composed) = composed_crop {
            self.image.crop_in_place(&composed)?;
        }
        if let Some(sz) = scaled_size {
            self.image
                .scale_planes_in_place(sz.width, sz.height, Category::Color)?;
            self.image.clap = None;
        }
        self.image_index = requested_index;
        self.image_timing = self.nth_image_timing(self.image_index as u32)?;
        Ok(true)
    }

    pub fn image(&self) -> Option<&Image> {
        if self.parsing_complete() {
            Some(&self.image)
        } else {
            None
        }
    }

    #[cfg(feature = "satofloat")]
    pub fn image_float(&self) -> AvifResult<FloatPlanes> {
        if !self.parsing_complete() {
            return AvifError::no_content();
        }
        if !self.settings.allow_sample_transform {
            return AvifError::invalid_argument();
        }
        if self.tile_info[DecodingItem::COLOR.usize()].sample_transform
            != SampleTransform::from_float32b_recipe()?
        {
            return AvifError::invalid_argument();
        }
        let mut float_planes: FloatPlanes = [const { None }; MAX_PLANE_COUNT];
        for plane in ALL_PLANES {
            if !self.extra_inputs[0].has_plane(plane) {
                continue;
            }
            let width = self.extra_inputs[0].width(plane);
            let height = self.extra_inputs[0].height(plane);
            let mut float_plane = create_vec_exact(checked_mul!(width, height)?)?;

            for y in 0..height as u32 {
                let sign_exponent_msb_row = self.extra_inputs[0].row(plane, y)?;
                let exponent_lsb_mantissa_msb_row = self.extra_inputs[1].row16(plane, y)?;
                let mantissa_lsb_row = self.extra_inputs[2].row16(plane, y)?;
                for x in 0..width {
                    let b1 = *sign_exponent_msb_row
                        .get(x)
                        .ok_or(AvifError::InvalidArgument)? as u32;
                    let b2 = *exponent_lsb_mantissa_msb_row
                        .get(x)
                        .ok_or(AvifError::InvalidArgument)? as u32;
                    let b3 = *mantissa_lsb_row.get(x).ok_or(AvifError::InvalidArgument)? as u32;
                    let bits = (b1 << 24) | (b2 << 12) | b3;
                    float_plane.try_push(f32::from_bits(bits))?;
                }
            }
            float_planes[plane.as_usize()] = Some(float_plane);
        }
        Ok(float_planes)
    }

    pub fn nth_image_timing(&self, n: u32) -> AvifResult<ImageTiming> {
        if !self.parsing_complete() {
            return AvifError::no_content();
        }
        if let Some(limit) = self.settings.image_count_limit {
            if n > limit.get() {
                return AvifError::no_images_remaining();
            }
        }
        if self.color_track_id.is_none() {
            return Ok(self.image_timing);
        }
        let color_track_id = self.color_track_id.unwrap();
        let color_track = self
            .tracks
            .iter()
            .find(|x| x.id == color_track_id)
            .ok_or(AvifError::NoContent)?;
        if color_track.sample_table.is_none() {
            return Ok(self.image_timing);
        }
        color_track.image_timing(n)
    }

    /// Returns the properties of the nth image. Only properties that do not require an allocation
    /// (i.e. excluding pixel planes and `icc`, `exif`, and `xmp` metadata buffers) are populated.
    pub fn nth_image_properties(&self, n: u32) -> AvifResult<Image> {
        if !self.parsing_complete() {
            return AvifError::no_content();
        }
        if let Some(limit) = self.settings.image_count_limit {
            if n >= limit.get() {
                return AvifError::no_images_remaining();
            }
        }
        if n >= self.image_count {
            return AvifError::no_images_remaining();
        }
        if self.source == Source::Thumbnail {
            Ok(self
                .thumbnail_images
                .get(usize_from_u32(n)?)
                .ok_or(AvifError::NoImagesRemaining)?
                .shallow_clone())
        } else {
            let mut props = self.image.shallow_clone();
            props.width = self.parsed_image.width;
            props.height = self.parsed_image.height;
            // Scaling an AndroidP010 image converts self.image to 10-bit Yuv420. Restore the
            // parsed depth and yuv_format when known at parse time (they may be 0 / None before
            // the first decode if harvested lazily from the bitstream sequence header).
            if self.parsed_image.depth != 0 {
                props.depth = self.parsed_image.depth;
            }
            if self.parsed_image.yuv_format != PixelFormat::None {
                props.yuv_format = self.parsed_image.yuv_format;
            }
            props.clap = self.parsed_image.clap;
            Ok(props)
        }
    }

    // When next_image() or nth_image() returns AvifResult::WaitingOnIo, this function can be called
    // next to retrieve the number of top rows that can be immediately accessed from the luma plane
    // of decoder->image, and alpha if any. The corresponding rows from the chroma planes,
    // if any, can also be accessed (half rounded up if subsampled, same number of rows otherwise).
    // If a gain map is present, and image_content_to_decode contains ImageContentType::GainMap,
    // the gain map's planes can also be accessed in the same way.
    // The number of available gain map rows is at least:
    //   decoder.decoded_row_count() * decoder.gainmap.image.height / decoder.image.height
    // When gain map scaling is needed, callers might choose to use a few less rows depending on how
    // many rows are needed by the scaling algorithm, to avoid the last row(s) changing when more
    // data becomes available. allow_incremental must be set to true before calling next_image() or
    // nth_image(). Returns decoder.image.height when the last call to next_image() or nth_image()
    // returned AvifResult::Ok. Returns 0 in all other cases.
    pub fn decoded_row_count(&self) -> u32 {
        let mut min_row_count = self.image.height;
        for decoding_item in self.settings.image_content_to_decode.decoding_items() {
            let decoding_item_usize = decoding_item.usize();
            let Some(first_tile) = self.tiles[decoding_item_usize].first() else {
                continue;
            };
            let first_tile_height = first_tile.height;
            let row_count = if decoding_item.category == Category::Gainmap
                && self.gainmap_present()
                && self.settings.image_content_to_decode.gainmap()
                && self.gainmap.image.height != 0
                && self.gainmap.image.height != self.image.height
            {
                if self.tile_info[decoding_item_usize].is_fully_decoded() {
                    self.image.height
                } else {
                    let gainmap_row_count = self.tile_info[decoding_item_usize]
                        .decoded_row_count(self.gainmap.image.height, first_tile_height);
                    // row_count fits for sure in 32 bits because heights do.
                    let row_count = (gainmap_row_count as u64 * self.image.height as u64
                        / self.gainmap.image.height as u64)
                        as u32;

                    // Make sure it satisfies the C API guarantee.
                    assert!(
                        gainmap_row_count
                            >= (row_count as f32 / self.image.height as f32
                                * self.gainmap.image.height as f32)
                                .round() as u32
                    );
                    row_count
                }
            } else {
                self.tile_info[decoding_item_usize]
                    .decoded_row_count(self.image.height, first_tile_height)
            };
            min_row_count = std::cmp::min(min_row_count, row_count);
        }
        min_row_count
    }

    pub fn is_keyframe(&self, index: u32) -> bool {
        if !self.parsing_complete() {
            return false;
        }
        if self.source == Source::Thumbnail && self.thumbnail_item_ids.len() > 1 {
            return index < self.image_count;
        }
        let index = index as usize;
        // All the tiles for the requested index must be a keyframe.
        for decoding_item in DecodingItem::ALL_USIZE {
            for tile in &self.tiles[decoding_item] {
                if !tile.input.samples.get(index).is_some_and(|s| s.sync) {
                    return false;
                }
            }
        }
        true
    }

    pub fn nearest_keyframe(&self, mut index: u32) -> u32 {
        if !self.parsing_complete() {
            return 0;
        }
        while index != 0 {
            if self.is_keyframe(index) {
                return index;
            }
            index -= 1;
        }
        assert!(self.is_keyframe(0));
        0
    }

    fn sample_max_extent(&self, sample: &DecodeSample) -> AvifResult<Extent> {
        if sample.item_id != 0 {
            let item = self
                .items
                .get(&sample.item_id)
                .ok_or_else(|| AvifError::BmffParseFailed("missing item".into()))?;
            item.max_extent(sample)
        } else {
            Ok(Extent {
                offset: sample.offset,
                size: sample.size,
            })
        }
    }

    pub fn nth_image_max_extent(&self, index: u32) -> AvifResult<Extent> {
        if !self.parsing_complete() {
            return AvifError::no_content();
        }
        let mut extent = Extent::default();
        if self.source == Source::Thumbnail && self.thumbnail_item_ids.len() > 1 {
            let samples = self
                .thumbnail_samples
                .get(usize_from_u32(index)?)
                .ok_or(AvifError::NoImagesRemaining)?;
            for sample in samples {
                extent.merge(&self.sample_max_extent(sample)?)?;
            }
            return Ok(extent);
        }
        let start_index = usize_from_u32(self.nearest_keyframe(index))?;
        let end_index = usize_from_u32(index)?;
        for current_index in start_index..=end_index {
            for decoding_item in DecodingItem::ALL_USIZE {
                for tile in &self.tiles[decoding_item] {
                    let sample = tile
                        .input
                        .samples
                        .get(current_index)
                        .ok_or(AvifError::NoImagesRemaining)?;
                    extent.merge(&self.sample_max_extent(sample)?)?;
                }
            }
        }
        Ok(extent)
    }

    pub fn peek_compatible_file_type(data: &[u8]) -> bool {
        mp4box::peek_compatible_file_type(data).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(10, 20, 50, 100, 10, 140 ; "case 1")]
    #[test_case(100, 20, 50, 100, 50, 100 ; "case 2")]
    fn merge_extents(
        offset1: u64,
        size1: usize,
        offset2: u64,
        size2: usize,
        expected_offset: u64,
        expected_size: usize,
    ) {
        let mut e1 = Extent {
            offset: offset1,
            size: size1,
        };
        let e2 = Extent {
            offset: offset2,
            size: size2,
        };
        assert!(e1.merge(&e2).is_ok());
        assert_eq!(e1.offset, expected_offset);
        assert_eq!(e1.size, expected_size);
    }

    #[test]
    fn decoding_item_usize() {
        assert_eq!(
            DecodingItem::ALL.map(|c| c.usize()),
            DecodingItem::ALL_USIZE
        );
    }

    #[test]
    fn resolve_identity_item_chained_does_not_mutate_items() {
        // Coded item 1 (irot=1) <- iden item 2 (imir=0) <- iden item 3 (irot=1).
        // Resolving item 2 and then item 3 must not mutate item 1's properties in place (which
        // would apply item 2's transform twice when resolving item 3).
        let mut decoder = Decoder::default();
        decoder.items.insert(
            1,
            Item {
                id: 1,
                item_type: b"av01".into(),
                width: 100,
                height: 50,
                properties: vec![ItemProperty::ImageRotation(1)],
                ..Item::default()
            },
        );
        decoder.items.insert(
            2,
            Item {
                id: 2,
                item_type: b"iden".into(),
                width: 50,
                height: 100,
                source_item_ids: vec![1],
                properties: vec![ItemProperty::ImageMirror(0)],
                ..Item::default()
            },
        );
        decoder.items.insert(
            3,
            Item {
                id: 3,
                item_type: b"iden".into(),
                width: 100,
                height: 50,
                source_item_ids: vec![2],
                properties: vec![ItemProperty::ImageRotation(1)],
                ..Item::default()
            },
        );

        let (resolved_1, props_1) = decoder.resolve_identity_item(1).unwrap();
        assert_eq!(resolved_1, 1);
        assert!(props_1.is_none());

        let (resolved_2, props_2) = decoder.resolve_identity_item(2).unwrap();
        assert_eq!(resolved_2, 1);
        let props_2 = props_2.unwrap();
        assert_eq!(find_property!(&props_2, ImageRotation), Some(&1));
        assert_eq!(find_property!(&props_2, ImageMirror), Some(&0));
        assert!(find_property!(&props_2, CleanAperture).is_none());

        let (resolved_3, props_3) = decoder.resolve_identity_item(3).unwrap();
        assert_eq!(resolved_3, 1);
        let props_3 = props_3.unwrap();
        assert!(find_property!(&props_3, ImageRotation).is_none());
        assert_eq!(find_property!(&props_3, ImageMirror), Some(&0));
        assert!(find_property!(&props_3, CleanAperture).is_none());

        // Coded item 1's original properties remain untouched.
        let item_1_props = &decoder.items.get(&1).unwrap().properties;
        assert_eq!(item_1_props.len(), 1);
        assert_eq!(find_property!(item_1_props, ImageRotation), Some(&1));
    }

    #[test]
    fn generate_tiles_restores_source_item_ids_on_error() {
        let mut decoder = Decoder::default();
        decoder.set_io_vec(Vec::new());
        decoder.tile_info[DecodingItem::COLOR.usize()].grid = Grid {
            rows: 1,
            columns: 2,
            width: 64,
            height: 32,
        };

        // Self-referential derived item fails and restores source_item_ids.
        decoder.items.insert(
            1,
            Item {
                id: 1,
                item_type: b"grid".into(),
                source_item_ids: vec![1],
                ..Item::default()
            },
        );
        let res = decoder.generate_tiles(1, DecodingItem::COLOR);
        assert!(matches!(res, Err(AvifError::InvalidImageGrid(_))));
        assert_eq!(decoder.items.get(&1).unwrap().source_item_ids, vec![1]);

        // Mid-loop missing derived item also restores source_item_ids.
        decoder.items.insert(
            2,
            Item {
                id: 2,
                item_type: b"av01".into(),
                size: 16,
                properties: vec![ItemProperty::CodecConfiguration(CodecConfiguration::Av1(
                    Av1CodecConfiguration::default(),
                ))],
                ..Item::default()
            },
        );
        decoder.items.get_mut(&1).unwrap().source_item_ids = vec![2, 99];
        let res = decoder.generate_tiles(1, DecodingItem::COLOR);
        assert!(matches!(res, Err(AvifError::InvalidImageGrid(_))));
        assert_eq!(decoder.items.get(&1).unwrap().source_item_ids, vec![2, 99]);
    }

    #[test]
    fn populate_source_item_ids_shares_icc_arc() -> AvifResult<()> {
        let icc = std::sync::Arc::new(vec![1u8, 2, 3, 4]);
        let mut decoder = Decoder::default();
        decoder.items.insert(
            1,
            Item {
                id: 1,
                item_type: b"grid".into(),
                source_item_ids: vec![2],
                ..Item::default()
            },
        );
        decoder.items.insert(
            2,
            Item {
                id: 2,
                item_type: b"av01".into(),
                size: 16,
                properties: vec![
                    ItemProperty::CodecConfiguration(CodecConfiguration::Av1(
                        Av1CodecConfiguration::default(),
                    )),
                    ItemProperty::ColorInformation(ColorInformation::Icc(
                        #[allow(clippy::disallowed_methods)]
                        std::sync::Arc::clone(&icc),
                    )),
                ],
                ..Item::default()
            },
        );
        decoder.populate_source_item_ids(1)?;
        let adopted_icc = find_icc_shared(&decoder.items.get(&1).unwrap().properties)?.unwrap();
        assert!(std::sync::Arc::ptr_eq(&icc, adopted_icc));
        Ok(())
    }

    struct DummyCodec(CodecChoice);

    impl crate::codecs::Decoder for DummyCodec {
        fn codec(&self) -> CodecChoice {
            self.0
        }
        fn initialize(&mut self, _config: &DecoderConfig) -> AvifResult<()> {
            Ok(())
        }
        fn get_next_image(
            &mut self,
            _av1_payload: &[u8],
            _spatial_id: u8,
            _image: &mut Image,
            _category: Category,
            _item: Option<&Item>,
            _signal_eos: bool,
        ) -> AvifResult<()> {
            AvifError::not_implemented()
        }
        fn get_next_image_grid(
            &mut self,
            _payloads: &[Vec<u8>],
            _spatial_id: u8,
            _grid_image_helper: &mut GridImageHelper,
        ) -> AvifResult<()> {
            AvifError::not_implemented()
        }
        fn get_last_image(
            &mut self,
            _payloads: &[Vec<u8>],
            _spatial_id: u8,
            _image: &mut Image,
            _category: Category,
        ) -> AvifResult<()> {
            AvifError::not_implemented()
        }
    }

    fn make_test_sequence_tile() -> Tile {
        Tile {
            width: 0,
            height: 0,
            operating_point: 0,
            image: Image::default(),
            input: DecodeInput::default(),
            codec_index: 0,
            codec_config: CodecConfiguration::Av1(Av1CodecConfiguration::default()),
        }
    }

    #[test]
    fn can_use_single_codec_checks_compression_format() {
        let mut decoder = Decoder {
            image_count: 1,
            ..Default::default()
        };
        for decoding_item in [DecodingItem::COLOR, DecodingItem::ALPHA] {
            decoder.tiles[decoding_item.usize()] =
                vec![make_test_sequence_tile(), make_test_sequence_tile()];
            decoder.tile_info[decoding_item.usize()].tile_count = 2;
        }
        // Tiles with the same compression format can share a single codec instance.
        assert_eq!(decoder.can_use_single_codec(), Ok(true));

        // Tiles with different compression formats cannot share a single codec instance.
        for tile in &mut decoder.tiles[DecodingItem::ALPHA.usize()] {
            tile.codec_config = CodecConfiguration::Hevc(HevcCodecConfiguration::default());
        }
        assert_eq!(decoder.can_use_single_codec(), Ok(false));
    }

    #[test]
    fn can_decode_alpha_concurrently_checks_settings() {
        let mut tiles: [Vec<Tile>; DecodingItem::COUNT] = Default::default();
        tiles[DecodingItem::COLOR.usize()].push(make_test_sequence_tile());
        let mut alpha_tile = make_test_sequence_tile();
        alpha_tile.codec_index = 1;
        tiles[DecodingItem::ALPHA.usize()].push(alpha_tile);
        let mut decoder = Decoder {
            source: Source::Tracks,
            image: Image {
                image_sequence_track_present: true,
                ..Default::default()
            },
            settings: Settings {
                max_threads: 2,
                image_content_to_decode: ImageContentType::ColorAndAlpha,
                ..Default::default()
            },
            tiles,
            ..Default::default()
        };

        // Fail closed before codecs are created.
        assert!(!decoder.can_decode_alpha_concurrently());

        decoder.codecs = vec![
            Box::new(DummyCodec(CodecChoice::Dav1d)),
            Box::new(DummyCodec(CodecChoice::Dav1d)),
        ];

        let expected_sequence = cfg!(feature = "dav1d");
        assert_eq!(decoder.can_decode_alpha_concurrently(), expected_sequence);

        decoder.settings.max_threads = 0;
        assert!(!decoder.can_decode_alpha_concurrently());
        decoder.settings.max_threads = 1;
        assert!(!decoder.can_decode_alpha_concurrently());
        decoder.settings.max_threads = u32::MAX;
        assert!(!decoder.can_decode_alpha_concurrently());

        decoder.settings.max_threads = 2;
        decoder.settings.image_content_to_decode = ImageContentType::ColorAndAlpha;
        assert_eq!(decoder.can_decode_alpha_concurrently(), expected_sequence);

        decoder.settings.image_content_to_decode = ImageContentType::All;
        assert_eq!(decoder.can_decode_alpha_concurrently(), expected_sequence);

        decoder.settings.image_content_to_decode = ImageContentType::Color;
        assert!(!decoder.can_decode_alpha_concurrently());

        decoder.settings.image_content_to_decode = ImageContentType::ColorAndAlpha;
        decoder.image.image_sequence_track_present = false;
        assert!(!decoder.can_decode_alpha_concurrently());
        decoder.image.image_sequence_track_present = true;

        decoder.source = Source::PrimaryItem;
        assert!(!decoder.can_decode_alpha_concurrently());
        decoder.source = Source::Tracks;

        decoder.codecs[0] = Box::new(DummyCodec(CodecChoice::MediaCodec));
        assert!(!decoder.can_decode_alpha_concurrently());
        decoder.codecs[0] = Box::new(DummyCodec(CodecChoice::Dav1d));
        decoder.codecs[1] = Box::new(DummyCodec(CodecChoice::MediaCodec));
        assert!(!decoder.can_decode_alpha_concurrently());
        decoder.codecs[1] = Box::new(DummyCodec(CodecChoice::Dav1d));

        decoder.tiles[DecodingItem::ALPHA.usize()].clear();
        assert!(!decoder.can_decode_alpha_concurrently());
        let mut alpha_tile = make_test_sequence_tile();
        alpha_tile.codec_index = 1;
        decoder.tiles[DecodingItem::ALPHA.usize()].push(alpha_tile);
        decoder.tiles[DecodingItem::COLOR.usize()].clear();
        assert!(!decoder.can_decode_alpha_concurrently());
    }

    #[cfg(feature = "dav1d")]
    #[test]
    fn can_decode_alpha_concurrently_checks_populated_codecs() -> AvifResult<()> {
        let make_decoder = |image_content_to_decode| {
            let mut tiles: [Vec<Tile>; DecodingItem::COUNT] = Default::default();
            tiles[DecodingItem::COLOR.usize()].push(make_test_sequence_tile());
            tiles[DecodingItem::ALPHA.usize()].push(make_test_sequence_tile());
            Decoder {
                source: Source::Tracks,
                image: Image {
                    image_sequence_track_present: true,
                    ..Default::default()
                },
                settings: Settings {
                    max_threads: 2,
                    codec_choice: CodecChoice::Dav1d,
                    image_content_to_decode,
                    ..Default::default()
                },
                tiles,
                ..Default::default()
            }
        };

        // Expanding image_content_to_decode after create_codecs() leaves alpha at codec_index 0.
        let mut decoder = make_decoder(ImageContentType::Color);
        decoder.create_codecs()?;
        decoder.settings.image_content_to_decode = ImageContentType::ColorAndAlpha;
        assert!(!decoder.can_decode_alpha_concurrently());

        // Distinct Dav1d codecs allow concurrent decoding, while invalid indices do not.
        let mut decoder = make_decoder(ImageContentType::ColorAndAlpha);
        decoder.create_codecs()?;
        assert!(decoder.can_decode_alpha_concurrently());
        decoder.tiles[DecodingItem::ALPHA.usize()][0].codec_index = decoder.codecs.len();
        assert!(!decoder.can_decode_alpha_concurrently());
        Ok(())
    }

    #[cfg(feature = "dav1d")]
    #[test]
    fn decode_color_and_alpha_concurrently_fallback_and_errors() -> AvifResult<()> {
        struct TestSendCodec(Option<fn() -> AvifError>);

        impl crate::codecs::Decoder for TestSendCodec {
            fn codec(&self) -> CodecChoice {
                CodecChoice::Dav1d
            }
            fn initialize(&mut self, _config: &DecoderConfig) -> AvifResult<()> {
                Ok(())
            }
            fn get_next_image(
                &mut self,
                _av1_payload: &[u8],
                _spatial_id: u8,
                _image: &mut Image,
                _category: Category,
                _item: Option<&Item>,
                _signal_eos: bool,
            ) -> AvifResult<()> {
                AvifError::not_implemented()
            }
            fn get_next_image_grid(
                &mut self,
                _payloads: &[Vec<u8>],
                _spatial_id: u8,
                _grid_image_helper: &mut GridImageHelper,
            ) -> AvifResult<()> {
                AvifError::not_implemented()
            }
            fn get_last_image(
                &mut self,
                _payloads: &[Vec<u8>],
                _spatial_id: u8,
                image: &mut Image,
                category: Category,
            ) -> AvifResult<()> {
                if let Some(err_fn) = self.0 {
                    return Err(err_fn());
                }
                image.width = 1;
                image.height = 1;
                image.depth = 8;
                image.yuv_format = PixelFormat::Yuv420;
                image.allocate_planes(category)
            }
            fn as_send_mut(&mut self) -> Option<&mut dyn crate::codecs::SendDecoder> {
                Some(self)
            }
        }

        // SAFETY: `TestSendCodec` owns only an `Option<AvifError>` and `get_last_image()` writes
        // exclusively owned `Pixels::Buffer` allocations into `image` before returning.
        #[allow(unsafe_code)]
        unsafe impl crate::codecs::SendDecoder for TestSendCodec {}

        let make_decoder = |color_codec: Codec, alpha_codec: Codec| {
            let mut tiles: [Vec<Tile>; DecodingItem::COUNT] = Default::default();
            tiles[DecodingItem::COLOR.usize()].push(make_test_sequence_tile());
            let mut alpha_tile = make_test_sequence_tile();
            alpha_tile.codec_index = 1;
            tiles[DecodingItem::ALPHA.usize()].push(alpha_tile);
            Decoder {
                source: Source::Tracks,
                image: Image {
                    image_sequence_track_present: true,
                    ..Default::default()
                },
                settings: Settings {
                    max_threads: 2,
                    image_content_to_decode: ImageContentType::ColorAndAlpha,
                    ..Default::default()
                },
                tiles,
                codecs: vec![color_codec, alpha_codec],
                ..Default::default()
            }
        };

        let pending = vec![
            PendingSequenceDecode {
                decoding_item: DecodingItem::COLOR,
                payloads: Vec::new(),
                spatial_id: 0,
            },
            PendingSequenceDecode {
                decoding_item: DecodingItem::ALPHA,
                payloads: Vec::new(),
                spatial_id: 0,
            },
        ];

        // Non-Send alpha codec falls back to sequential decoding.
        let mut decoder = make_decoder(
            Box::new(DummyCodec(CodecChoice::Dav1d)),
            Box::new(DummyCodec(CodecChoice::Dav1d)),
        );
        assert!(!decoder.decode_color_and_alpha_concurrently(&pending)?);

        // Alpha failure clears the color tile's decoded planes.
        let mut decoder = make_decoder(
            Box::new(TestSendCodec(None)),
            Box::new(TestSendCodec(Some(|| AvifError::DecodeAlphaFailed))),
        );
        assert_eq!(
            decoder.decode_color_and_alpha_concurrently(&pending),
            Err(AvifError::DecodeAlphaFailed)
        );
        assert!(!decoder.tiles[DecodingItem::COLOR.usize()][0]
            .image
            .has_plane(Plane::Y));
        assert!(!decoder.tiles[DecodingItem::ALPHA.usize()][0]
            .image
            .has_plane(Plane::A));

        // Color failure clears the alpha tile's decoded planes.
        let mut decoder = make_decoder(
            Box::new(TestSendCodec(Some(|| AvifError::UnknownError("".into())))),
            Box::new(TestSendCodec(None)),
        );
        assert!(matches!(
            decoder.decode_color_and_alpha_concurrently(&pending),
            Err(AvifError::UnknownError(_))
        ));
        assert!(!decoder.tiles[DecodingItem::COLOR.usize()][0]
            .image
            .has_plane(Plane::Y));
        assert!(!decoder.tiles[DecodingItem::ALPHA.usize()][0]
            .image
            .has_plane(Plane::A));
        Ok(())
    }

    #[test]
    fn prepare_sample_missing_idat_returns_no_content() {
        for extents in [
            vec![Extent { offset: 0, size: 4 }],
            vec![Extent { offset: 0, size: 2 }, Extent { offset: 2, size: 2 }],
        ] {
            let mut decoder = Decoder::default();
            decoder.set_io_vec(vec![1, 2, 3, 4]);
            decoder.items.insert(
                1,
                Item {
                    id: 1,
                    size: 4,
                    extents,
                    idat: Some(std::sync::Arc::new(Vec::new())),
                    ..Item::default()
                },
            );
            let mut tile = make_test_sequence_tile();
            tile.input.samples.push(DecodeSample {
                item_id: 1,
                offset: 0,
                size: 4,
                ..Default::default()
            });
            decoder.tiles[DecodingItem::COLOR.usize()].push(tile);
            assert_eq!(
                decoder.prepare_sample(0, DecodingItem::COLOR, 0, None),
                Err(AvifError::NoContent)
            );
        }
    }

    #[cfg(feature = "avm")]
    #[test]
    fn av2_heterogeneous_grid_disables_single_codec() {
        let mut decoder = Decoder {
            image_count: 1,
            ..Default::default()
        };
        let color_cfg = CodecConfiguration::Av2(Av2CodecConfiguration {
            config_obus_count: 1,
            config_obus: vec![1, 2, 3],
            seq_profile: 1,
            pixel_format: PixelFormat::Yuv420,
            depth: 8,
            ..Default::default()
        });
        let alpha_cfg = CodecConfiguration::Av2(Av2CodecConfiguration {
            config_obus_count: 1,
            config_obus: vec![4, 5, 6],
            seq_profile: 1,
            pixel_format: PixelFormat::Yuv400,
            depth: 8,
            ..Default::default()
        });
        let make_tile = |cfg: &CodecConfiguration| Tile {
            width: 64,
            height: 64,
            operating_point: 0,
            image: Image::default(),
            input: DecodeInput::default(),
            codec_index: 0,
            codec_config: cfg.try_clone().unwrap(),
        };
        // Homogeneous AV2 tiles can share a single codec instance.
        decoder.tiles[DecodingItem::COLOR.usize()] =
            vec![make_tile(&color_cfg), make_tile(&color_cfg)];
        decoder.tile_info[DecodingItem::COLOR.usize()].tile_count = 2;
        decoder.tiles[DecodingItem::ALPHA.usize()] =
            vec![make_tile(&color_cfg), make_tile(&color_cfg)];
        decoder.tile_info[DecodingItem::ALPHA.usize()].tile_count = 2;
        assert_eq!(decoder.can_use_single_codec(), Ok(true));

        // Distinct AV2 codec configurations cannot share a single codec instance.
        decoder.tiles[DecodingItem::ALPHA.usize()] =
            vec![make_tile(&alpha_cfg), make_tile(&alpha_cfg)];
        assert_eq!(decoder.can_use_single_codec(), Ok(false));

        // AV2 tiles cannot share a single codec instance with tiles of another format.
        let av1_cfg = CodecConfiguration::Av1(Av1CodecConfiguration::default());
        decoder.tiles[DecodingItem::ALPHA.usize()] = vec![make_tile(&av1_cfg), make_tile(&av1_cfg)];
        assert_eq!(decoder.can_use_single_codec(), Ok(false));
    }

    #[cfg(all(feature = "avm", feature = "encoder"))]
    #[test]
    fn av2_cicp_from_colr_box_or_ci_obu() -> AvifResult<()> {
        use crate::codecs::avm::{AV2_OBU_CONTENT_INTERPRETATION, AV2_OBU_SEQUENCE_HEADER};
        use crate::internal_utils::stream::OStream;

        // (colour_primaries, transfer_characteristics, matrix_coefficients, full_range_flag)
        // of an optional nclx colr box.
        type Nclx = (u16, u16, u16, bool);
        let build_av2_file = |config_obus_count: u8, config_obus: &[u8], nclx: Option<Nclx>| {
            let mut s = OStream::default();
            s.start_box("ftyp")?;
            s.write_str("av2f")?;
            s.write_u32(0)?;
            s.write_str("av2f")?;
            s.write_str("mif1")?;
            s.write_str("miaf")?;
            s.finish_box()?;

            s.start_full_box("meta", (0, 0))?;

            s.start_full_box("hdlr", (0, 0))?;
            s.write_u32(0)?;
            s.write_str("pict")?;
            s.write_slice(&[0u8; 12])?;
            s.write_u8(0)?;
            s.finish_box()?;

            s.start_full_box("pitm", (0, 0))?;
            s.write_u16(1)?;
            s.finish_box()?;

            s.start_full_box("iloc", (0, 0))?;
            s.write_bits(4, 4)?; // offset_size
            s.write_bits(4, 4)?; // length_size
            s.write_bits(0, 4)?; // base_offset_size
            s.write_bits(0, 4)?; // reserved
            s.write_u16(1)?; // item_count
            s.write_u16(1)?; // item_id
            s.write_u16(0)?; // data_reference_index
            s.write_u16(1)?; // extent_count
            let extent_offset_pos = s.offset();
            s.write_u32(0)?; // placeholder for mdat payload offset
            s.write_u32(1)?; // extent_length
            s.finish_box()?;

            s.start_full_box("iinf", (0, 0))?;
            s.write_u16(1)?;
            s.start_full_box("infe", (2, 0))?;
            s.write_u16(1)?; // item_id
            s.write_u16(0)?; // item_protection_index
            s.write_str("av02")?;
            s.write_u8(0)?;
            s.finish_box()?;
            s.finish_box()?;

            s.start_box("iprp")?;
            s.start_box("ipco")?;
            s.start_full_box("ispe", (0, 0))?;
            s.write_u32(4)?;
            s.write_u32(4)?;
            s.finish_box()?;
            s.start_full_box("pixi", (0, 0))?;
            s.write_u8(3)?;
            s.write_slice(&[8, 8, 8])?;
            s.finish_box()?;
            s.start_box("av2C")?;
            s.write_u8(0)?; // reserved1
            s.write_u8(config_obus_count - 1)?;
            s.write_slice(config_obus)?;
            s.finish_box()?;
            if let Some((cp, tc, mc, full_range)) = nclx {
                s.start_box("colr")?;
                s.write_str("nclx")?;
                s.write_u16(cp)?;
                s.write_u16(tc)?;
                s.write_u16(mc)?;
                s.write_u8(if full_range { 0x80 } else { 0 })?; // full_range_flag, reserved
                s.finish_box()?;
            }
            s.finish_box()?; // ipco

            s.start_full_box("ipma", (0, 0))?;
            s.write_u32(1)?; // entry_count
            s.write_u16(1)?; // item_id
            s.write_u8(if nclx.is_some() { 4 } else { 3 })?; // association_count
            s.write_u8(1)?; // ispe (non-essential)
            s.write_u8(2)?; // pixi (non-essential)
            s.write_u8(0x80 | 3)?; // av2C (essential)
            if nclx.is_some() {
                s.write_u8(4)?; // colr (non-essential)
            }
            s.finish_box()?;
            s.finish_box()?; // iprp
            s.finish_box()?; // meta

            s.start_box("mdat")?;
            let mdat_payload_offset = s.offset() as u32;
            s.write_u8(0)?;
            s.finish_box()?;
            s.write_u32_at_offset(mdat_payload_offset, extent_offset_pos)?;
            Ok::<Vec<u8>, AvifError>(s.data)
        };

        // Sequence header OBU: profile 1 (Main_420_10_IP1), 4:2:0, 8-bit.
        let mut sh = OStream::default();
        sh.write_bits(0, 1)?;
        sh.write_bits(AV2_OBU_SEQUENCE_HEADER.into(), 5)?;
        sh.write_bits(0, 2)?;
        sh.write_bits(1, 1)?; // seq_header_id = 0 (uvlc)
        sh.write_bits(1, 5)?; // seq_profile_idc = 1
        sh.write_bits(1, 1)?; // single_picture_header_flag
        sh.write_bits(0, 5)?; // seq_level_idx = 0
        sh.write_bits(1, 1)?; // chroma_format_idc = 0 (4:2:0)
        sh.write_bits(0b010, 3)?; // bit_depth_idc = 1 (8-bit)
        sh.pad()?;
        let mut sh_only = vec![sh.data.len() as u8];
        sh_only.extend_from_slice(&sh.data);

        // (a) Base-layer CI OBU present without colr box: CICP and full range propagate.
        let mut ci = OStream::default();
        ci.write_bits(0, 1)?; // ext = 0 -> mlayer_id = 0, xlayer_id = 0
        ci.write_bits(AV2_OBU_CONTENT_INTERPRETATION.into(), 5)?;
        ci.write_bits(0, 2)?;
        ci.write_bits(1, 2)?; // progressive
        ci.write_bits(1, 1)?; // color_description_present_flag
        ci.write_bits(0, 1)?; // chroma_sample_position_present_flag
        ci.write_bits(0, 4)?;
        ci.write_bits(0b010, 3)?; // preset 2 (BT.2100 PQ) in rg(2)
        ci.write_bits(1, 1)?; // ci_full_range_flag = 1
        ci.pad()?;
        let mut sh_and_ci = sh_only.clone();
        sh_and_ci.push(ci.data.len() as u8);
        sh_and_ci.extend_from_slice(&ci.data);

        let mut decoder_with_ci = Decoder::default();
        decoder_with_ci.set_io_vec(build_av2_file(2, &sh_and_ci, None)?);
        decoder_with_ci.parse()?;
        let img = decoder_with_ci.image().unwrap();
        assert_eq!(img.color_primaries, ColorPrimaries::Bt2100);
        assert_eq!(img.transfer_characteristics, TransferCharacteristics::Pq);
        assert_eq!(img.matrix_coefficients, MatrixCoefficients::Bt2020Ncl);
        assert_eq!(img.yuv_range, YuvRange::Full);

        // (b) No CI OBU and no colr box: defaults to Unspecified CICP and YuvRange::Limited.
        let mut decoder_no_ci = Decoder::default();
        decoder_no_ci.set_io_vec(build_av2_file(1, &sh_only, None)?);
        decoder_no_ci.parse()?;
        let img = decoder_no_ci.image().unwrap();
        assert_eq!(img.color_primaries, ColorPrimaries::Unspecified);
        assert_eq!(
            img.transfer_characteristics,
            TransferCharacteristics::Unspecified
        );
        assert_eq!(img.matrix_coefficients, MatrixCoefficients::Unspecified);
        assert_eq!(img.yuv_range, YuvRange::Limited);

        // (c) A colr nclx box takes precedence over a conflicting base-layer CI OBU.
        let mut decoder_with_colr = Decoder::default();
        decoder_with_colr.set_io_vec(build_av2_file(2, &sh_and_ci, Some((1, 13, 1, false)))?);
        decoder_with_colr.parse()?;
        let img = decoder_with_colr.image().unwrap();
        assert_eq!(img.color_primaries, ColorPrimaries::Bt709);
        assert_eq!(img.transfer_characteristics, TransferCharacteristics::Srgb);
        assert_eq!(img.matrix_coefficients, MatrixCoefficients::Bt709);
        assert_eq!(img.yuv_range, YuvRange::Limited);
        Ok(())
    }

    #[test]
    fn validate_samples_and_populate_image_properties_alpx_depth_mismatch() -> AvifResult<()> {
        let pixi_8bit = ItemProperty::PixelInformation(PixelInformation {
            planes: vec![PlanePixelInformation {
                depth: 8,
                channel_idc: Some(ChannelIdc::Alpha),
                subsampling_type: None,
                subsampling_location: None,
            }]
            .into(),
        });
        let pixi_8bit_no_idc = ItemProperty::PixelInformation(PixelInformation {
            planes: vec![PlanePixelInformation {
                depth: 8,
                channel_idc: None,
                subsampling_type: None,
                subsampling_location: None,
            }]
            .into(),
        });
        let alpx_10bit = ItemProperty::AlphaInformation(AlphaInformation {
            is_premultiplied: false,
            opaque_value: Some(1023),
        });
        let ispe = ItemProperty::ImageSpatialExtents(ImageSpatialExtents {
            width: 4,
            height: 4,
        });
        let tiles: [Vec<Tile>; DecodingItem::COUNT] = Default::default();
        let mut io_stats = IOStats::default();
        let mut image = Image::default();
        let mut compression_format = CompressionFormat::Avif;

        // Color item with alpha plane in pixi and mismatched alpx.
        assert_eq!(
            Decoder::validate_samples_and_populate_image_properties(
                &tiles,
                &[
                    ispe.try_clone()?,
                    pixi_8bit.try_clone()?,
                    alpx_10bit.try_clone()?
                ],
                None,
                None,
                false,
                false,
                &mut io_stats,
                &mut image,
                &mut compression_format,
            ),
            Err(AvifError::NotImplemented)
        );
        // Color item without ChannelIdc::Alpha in pixi and mismatched alpx.
        assert_eq!(
            Decoder::validate_samples_and_populate_image_properties(
                &tiles,
                &[
                    ispe.try_clone()?,
                    pixi_8bit_no_idc.try_clone()?,
                    alpx_10bit.try_clone()?,
                ],
                None,
                None,
                false,
                false,
                &mut io_stats,
                &mut image,
                &mut compression_format,
            ),
            Err(AvifError::NotImplemented)
        );
        // Alpha item with mismatched alpx.
        assert_eq!(
            Decoder::validate_samples_and_populate_image_properties(
                &tiles,
                &[ispe.try_clone()?],
                Some(&vec![ispe, pixi_8bit_no_idc, alpx_10bit]),
                None,
                false,
                false,
                &mut io_stats,
                &mut image,
                &mut compression_format,
            ),
            Err(AvifError::NotImplemented)
        );
        Ok(())
    }

    #[test]
    fn read_and_parse_item_identity_to_grid() -> AvifResult<()> {
        let mut decoder = Decoder::default();
        decoder.set_io_vec(Vec::new());
        for tile_id in [1u32, 2u32] {
            decoder.items.insert(
                tile_id,
                Item {
                    id: tile_id,
                    item_type: b"av01".into(),
                    size: 16,
                    properties: vec![ItemProperty::CodecConfiguration(CodecConfiguration::Av1(
                        Av1CodecConfiguration::default(),
                    ))],
                    ..Item::default()
                },
            );
        }
        // Grid item 3: 1 row x 2 columns, 64x32 output dimensions.
        decoder.items.insert(
            3,
            Item {
                id: 3,
                item_type: b"grid".into(),
                size: 8,
                extents: vec![Extent { offset: 0, size: 8 }],
                idat: Some(std::sync::Arc::new(vec![0, 0, 0, 1, 0, 64, 0, 32])),
                source_item_ids: vec![1, 2],
                ..Item::default()
            },
        );
        // Identity item 4 pointing to grid item 3.
        decoder.items.insert(
            4,
            Item {
                id: 4,
                item_type: b"iden".into(),
                source_item_ids: vec![3],
                ..Item::default()
            },
        );

        decoder.read_and_parse_item(4, DecodingItem::COLOR)?;
        assert_eq!(
            decoder.tile_info[DecodingItem::COLOR.usize()].grid,
            Grid {
                rows: 1,
                columns: 2,
                width: 64,
                height: 32,
            }
        );
        Ok(())
    }

    #[test]
    fn validate_source_items_grid_and_iovl_of_iden_not_implemented() {
        let mut decoder = Decoder::default();
        for (id, item_type) in [(1, b"av01"), (2, b"iden"), (3, b"Exif")] {
            decoder.items.insert(
                id,
                Item {
                    id,
                    item_type: item_type.into(),
                    ..Item::default()
                },
            );
        }
        let grid_info = TileInfo {
            grid: Grid {
                rows: 1,
                columns: 2,
                width: 64,
                height: 64,
            },
            ..TileInfo::default()
        };
        for item_type in [b"grid", b"iovl"] {
            decoder.items.insert(
                10,
                Item {
                    id: 10,
                    item_type: item_type.into(),
                    source_item_ids: vec![1, 2],
                    ..Item::default()
                },
            );
            assert_eq!(
                decoder.validate_source_items(10, &grid_info),
                Err(AvifError::NotImplemented)
            );

            decoder.items.get_mut(&10).unwrap().source_item_ids = vec![2, 3];
            assert!(matches!(
                decoder.validate_source_items(10, &grid_info),
                Err(AvifError::InvalidImageGrid(_))
            ));
        }
    }

    struct MockCodec {
        outputs: Vec<(u32, u32, u8, PixelFormat)>,
    }

    impl MockCodec {
        fn fill_image(
            &self,
            payload: &[u8],
            image: &mut Image,
            category: Category,
        ) -> AvifResult<()> {
            let (width, height, depth, yuv_format) = self.outputs[usize::from(payload[0])];
            image.width = width;
            image.height = height;
            image.depth = depth;
            image.yuv_format = yuv_format;
            image.allocate_planes(category)
        }
    }

    impl codecs::Decoder for MockCodec {
        fn codec(&self) -> CodecChoice {
            CodecChoice::Auto
        }

        fn initialize(&mut self, _config: &codecs::DecoderConfig) -> AvifResult<()> {
            Ok(())
        }

        fn get_next_image(
            &mut self,
            av1_payload: &[u8],
            _spatial_id: u8,
            image: &mut Image,
            category: Category,
            _item: Option<&Item>,
            _signal_eos: bool,
        ) -> AvifResult<()> {
            self.fill_image(av1_payload, image, category)
        }

        fn get_next_image_region(
            &mut self,
            av1_payload: &[u8],
            _spatial_id: u8,
            _crop_rect: &CropRect,
            _full_size: (u32, u32),
            image: &mut Image,
            category: Category,
        ) -> AvifResult<()> {
            self.fill_image(av1_payload, image, category)
        }

        fn get_next_image_grid(
            &mut self,
            _payloads: &[Vec<u8>],
            _spatial_id: u8,
            _grid_image_helper: &mut GridImageHelper,
        ) -> AvifResult<()> {
            AvifError::not_implemented()
        }

        fn get_last_image(
            &mut self,
            _payloads: &[Vec<u8>],
            _spatial_id: u8,
            _image: &mut Image,
            _category: Category,
        ) -> AvifResult<()> {
            AvifError::not_implemented()
        }
    }

    fn mock_tile(width: u32, height: u32, sample_offset: u64, codec_index: usize) -> Tile {
        Tile {
            width,
            height,
            operating_point: 0,
            image: Image::default(),
            input: DecodeInput {
                samples: vec![DecodeSample {
                    item_id: 0,
                    offset: sample_offset,
                    size: 1,
                    spatial_id: 0xff,
                    sync: true,
                }],
                ..DecodeInput::default()
            },
            codec_index,
            codec_config: CodecConfiguration::Av1(Av1CodecConfiguration::default()),
        }
    }

    #[test]
    fn decode_tile_error_does_not_increment_decoded_tile_count() -> AvifResult<()> {
        // Multi-tile overlay where tile 1 fails the mismatched-tile check.
        let mut decoder = Decoder::default();
        decoder.set_io_vec(vec![0, 1, 2]);
        decoder.image.width = 12;
        decoder.image.height = 4;
        decoder.image.depth = 8;
        decoder.image.yuv_format = PixelFormat::Yuv444;
        decoder.codecs.push(Box::new(MockCodec {
            outputs: vec![
                (4, 4, 8, PixelFormat::Yuv444),
                (4, 4, 10, PixelFormat::Yuv444),
                (4, 4, 8, PixelFormat::Yuv444),
            ],
        }));
        decoder.tiles[DecodingItem::COLOR.usize()] = vec![
            mock_tile(4, 4, 0, 0),
            mock_tile(4, 4, 1, 0),
            mock_tile(4, 4, 2, 0),
        ];
        decoder.tile_info[DecodingItem::COLOR.usize()] = TileInfo {
            tile_count: 3,
            overlay: Overlay {
                width: 12,
                height: 4,
                horizontal_offsets: vec![0, 4, 8],
                vertical_offsets: vec![0, 0, 0],
                ..Overlay::default()
            },
            ..TileInfo::default()
        };
        let no_subsets: [Option<Vec<usize>>; DecodingItem::COUNT] = Default::default();
        assert!(matches!(
            decoder.decode_tiles(0, None, None, &no_subsets),
            Err(AvifError::InvalidImageGrid(_))
        ));
        assert_eq!(
            decoder.tile_info[DecodingItem::COLOR.usize()].decoded_tile_count,
            1
        );
        // Retrying must re-attempt tile 1 instead of skipping it and succeeding.
        assert!(matches!(
            decoder.decode_tiles(0, None, None, &no_subsets),
            Err(AvifError::InvalidImageGrid(_))
        ));
        assert_eq!(
            decoder.tile_info[DecodingItem::COLOR.usize()].decoded_tile_count,
            1
        );

        // Multi-tile grid where tile 1 fails the mismatched-tile check.
        let mut grid_decoder = Decoder::default();
        grid_decoder.set_io_vec(vec![0, 1]);
        grid_decoder.image.width = 128;
        grid_decoder.image.height = 64;
        grid_decoder.image.depth = 8;
        grid_decoder.image.yuv_format = PixelFormat::Yuv444;
        grid_decoder.codecs.push(Box::new(MockCodec {
            outputs: vec![
                (64, 64, 8, PixelFormat::Yuv444),
                (64, 64, 10, PixelFormat::Yuv444),
            ],
        }));
        grid_decoder.tiles[DecodingItem::COLOR.usize()] =
            vec![mock_tile(64, 64, 0, 0), mock_tile(64, 64, 1, 0)];
        grid_decoder.tile_info[DecodingItem::COLOR.usize()] = TileInfo {
            tile_count: 2,
            grid: Grid {
                rows: 1,
                columns: 2,
                width: 128,
                height: 64,
            },
            ..TileInfo::default()
        };
        assert!(matches!(
            grid_decoder.decode_tiles(0, None, None, &no_subsets),
            Err(AvifError::InvalidImageGrid(_))
        ));
        assert_eq!(
            grid_decoder.tile_info[DecodingItem::COLOR.usize()].decoded_tile_count,
            1
        );

        // Single-tile alpha with mismatched dimensions must not increment decoded_tile_count.
        let mut alpha_decoder = Decoder::default();
        alpha_decoder.set_io_vec(vec![0, 1]);
        alpha_decoder.image.width = 4;
        alpha_decoder.image.height = 4;
        alpha_decoder.image.depth = 8;
        alpha_decoder.image.yuv_format = PixelFormat::Yuv444;
        alpha_decoder.codecs.push(Box::new(MockCodec {
            outputs: vec![
                (2, 2, 8, PixelFormat::Yuv400),
                (4, 4, 8, PixelFormat::Yuv400),
            ],
        }));
        alpha_decoder.tiles[DecodingItem::COLOR.usize()] = vec![mock_tile(4, 4, 0, 0)];
        alpha_decoder.tile_info[DecodingItem::COLOR.usize()] = TileInfo {
            tile_count: 1,
            decoded_tile_count: 1,
            ..TileInfo::default()
        };
        alpha_decoder.tiles[DecodingItem::ALPHA.usize()] = vec![mock_tile(2, 2, 0, 0)];
        alpha_decoder.tile_info[DecodingItem::ALPHA.usize()] = TileInfo {
            tile_count: 1,
            ..TileInfo::default()
        };
        assert_eq!(
            alpha_decoder.decode_tile(0, DecodingItem::ALPHA, 0, 0, true, None, None, None),
            Err(AvifError::DecodeAlphaFailed)
        );
        assert_eq!(
            alpha_decoder.tile_info[DecodingItem::ALPHA.usize()].decoded_tile_count,
            0
        );
        assert_eq!(alpha_decoder.decoded_row_count(), 0);

        // Matching alpha tile succeeds and increments decoded_tile_count.
        alpha_decoder.tiles[DecodingItem::ALPHA.usize()] = vec![mock_tile(4, 4, 1, 0)];
        alpha_decoder.decode_tile(0, DecodingItem::ALPHA, 0, 0, true, None, None, None)?;
        assert_eq!(
            alpha_decoder.tile_info[DecodingItem::ALPHA.usize()].decoded_tile_count,
            1
        );
        assert_eq!(alpha_decoder.decoded_row_count(), 4);
        Ok(())
    }

    #[test]
    fn decode_tile_region_error_does_not_increment_decoded_tile_count() -> AvifResult<()> {
        let mut decoder = Decoder::default();
        decoder.set_io_vec(vec![0, 1]);
        decoder.image.width = 4;
        decoder.image.height = 4;
        decoder.image.depth = 8;
        decoder.image.yuv_format = PixelFormat::Yuv444;
        decoder.codecs.push(Box::new(MockCodec {
            outputs: vec![
                (2, 2, 8, PixelFormat::Yuv400),
                (4, 4, 8, PixelFormat::Yuv400),
            ],
        }));
        decoder.tiles[DecodingItem::COLOR.usize()] = vec![mock_tile(4, 4, 0, 0)];
        decoder.tile_info[DecodingItem::COLOR.usize()] = TileInfo {
            tile_count: 1,
            decoded_tile_count: 1,
            ..TileInfo::default()
        };
        decoder.tiles[DecodingItem::ALPHA.usize()] = vec![mock_tile(4, 4, 0, 0)];
        decoder.tile_info[DecodingItem::ALPHA.usize()] = TileInfo {
            tile_count: 1,
            ..TileInfo::default()
        };
        let rect = CropRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        assert_eq!(
            decoder.decode_tile_region(0, DecodingItem::ALPHA, &rect),
            Err(AvifError::DecodeAlphaFailed)
        );
        assert_eq!(
            decoder.tile_info[DecodingItem::ALPHA.usize()].decoded_tile_count,
            0
        );
        assert_eq!(decoder.decoded_row_count(), 0);

        // Matching alpha region succeeds and increments decoded_tile_count.
        decoder.tiles[DecodingItem::ALPHA.usize()] = vec![mock_tile(4, 4, 1, 0)];
        assert!(decoder.decode_tile_region(0, DecodingItem::ALPHA, &rect)?);
        assert_eq!(
            decoder.tile_info[DecodingItem::ALPHA.usize()].decoded_tile_count,
            1
        );
        assert_eq!(decoder.decoded_row_count(), 4);
        Ok(())
    }
}
