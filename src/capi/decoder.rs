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

use super::gainmap::*;
use super::image::*;
use super::io::*;
use super::types::*;

use std::ffi::CStr;
use std::num::NonZero;
use std::os::raw::c_char;

use crate::decoder::track::*;
use crate::decoder::*;
use crate::internal_utils::*;
use crate::*;

#[repr(C)]
pub struct avifDecoder {
    pub codecChoice: FfiCodecChoice,
    pub maxThreads: i32,
    pub requestedSource: FfiDecoderSource,
    pub allowProgressive: avifBool,
    pub allowIncremental: avifBool,
    pub ignoreExif: avifBool,
    pub ignoreXMP: avifBool,
    pub imageSizeLimit: u32,
    pub imageDimensionLimit: u32,
    pub imageCountLimit: u32,
    pub strictFlags: avifStrictFlags,

    // Output params.
    pub image: *mut avifImage,
    pub imageIndex: i32,
    pub imageCount: i32,
    pub progressiveState: FfiProgressiveState,
    pub imageTiming: ImageTiming,
    pub timescale: u64,
    pub duration: f64,
    pub durationInTimescales: u64,
    pub repetitionCount: i32,
    pub alphaPresent: avifBool,
    pub ioStats: IOStats,
    pub diag: avifDiagnostics,
    pub data: *mut avifDecoderData,
    pub imageContentToDecode: avifImageContentTypeFlags,
    pub imageSequenceTrackPresent: avifBool,

    // These fields are not part of libavif. Any new fields that are to be header file compatible
    // with libavif must be added before this line.
    pub androidMediaCodecOutputColorFormat: FfiAndroidMediaCodecOutputColorFormat,
    pub compressionFormat: FfiCompressionFormat,
    pub allowSampleTransform: avifBool,
    /// Output param. Set by avifDecoderParse(). AVIF_TRUE if the parsed source can be decoded with
    /// the native AV1 decoder (AVIF_CODEC_CHOICE_NATIVE), AVIF_FALSE otherwise (or if the native
    /// AV1 decoder is not available).
    pub nativeDecodable: avifBool,

    // Rust specific fields that are not accessed from the C/C++ layer.
    rust_decoder: Box<Decoder>,
    image_object: avifImage,
    gainmap_object: avifGainMap,
    gainmap_image_object: avifImage,
}

impl Default for avifDecoder {
    fn default() -> Self {
        Self {
            codecChoice: avifCodecChoice::Auto.into(),
            maxThreads: 1,
            requestedSource: Source::Auto.into(),
            allowIncremental: AVIF_FALSE,
            allowProgressive: AVIF_FALSE,
            ignoreExif: AVIF_FALSE,
            ignoreXMP: AVIF_FALSE,
            imageSizeLimit: DEFAULT_IMAGE_SIZE_LIMIT,
            imageDimensionLimit: DEFAULT_IMAGE_DIMENSION_LIMIT,
            imageCountLimit: DEFAULT_IMAGE_COUNT_LIMIT,
            strictFlags: AVIF_STRICT_ENABLED,
            image: std::ptr::null_mut(),
            imageIndex: -1,
            imageCount: 0,
            progressiveState: ProgressiveState::Unavailable.into(),
            imageTiming: ImageTiming::default(),
            timescale: 0,
            duration: 0.0,
            durationInTimescales: 0,
            repetitionCount: 0,
            alphaPresent: AVIF_FALSE,
            ioStats: Default::default(),
            diag: avifDiagnostics::default(),
            data: std::ptr::null_mut(),
            imageContentToDecode: AVIF_IMAGE_CONTENT_COLOR_AND_ALPHA,
            imageSequenceTrackPresent: AVIF_FALSE,
            androidMediaCodecOutputColorFormat: Default::default(),
            allowSampleTransform: AVIF_TRUE,
            nativeDecodable: AVIF_FALSE,
            compressionFormat: Default::default(),
            rust_decoder: Box::<Decoder>::default(),
            image_object: avifImage::default(),
            gainmap_image_object: avifImage::default(),
            gainmap_object: avifGainMap::default(),
        }
    }
}

#[no_mangle]
pub extern "C" fn crabby_avifDecoderCreate() -> *mut avifDecoder {
    Box::into_raw(Box::<avifDecoder>::default())
}

/// # Safety
/// - If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifDecoder` valid for exclusive access during this call.
/// - If `io` is non-null, it must point to a valid, initialized `avifIO` whose callbacks uphold the
///   C `avifIO` contract and that remains valid until `decoder` is destroyed or its IO is replaced.
/// - Passing null for `decoder` is safe and is a no-op. Passing null for `io` detaches and
///   destroys any previously configured IO on `decoder`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderSetIO(decoder: *mut avifDecoder, io: *mut avifIO) {
    check_pointer_or_return!(decoder);
    let rust_decoder = &mut deref_mut!(decoder).rust_decoder;
    if io.is_null() {
        rust_decoder.clear_io();
    } else {
        rust_decoder.set_io(Box::new(avifIOWrapper::create(io)));
    }
}

/// # Safety
/// - If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifDecoder` valid for exclusive access during this call.
/// - If `filename` is non-null, it must point to a valid, nul-terminated C string valid for reads
///   during this call.
/// - Passing null for `decoder` or `filename` safely returns `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderSetIOFile(
    decoder: *mut avifDecoder,
    filename: *const c_char,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(filename);
    // SAFETY: `filename` is non-null (checked above), and the caller guarantees it points to a
    // valid, nul-terminated C string valid for reads during this call.
    let Ok(filename) = (unsafe { CStr::from_ptr(filename) }).to_str() else {
        return avifResult::IoError;
    };
    let filename = String::from(filename);
    deref_mut!(decoder)
        .rust_decoder
        .set_io_file(&filename)
        .into()
}

/// # Safety
/// - If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifDecoder` valid for exclusive access during this call.
/// - If `data` is non-null and `size <= isize::MAX as usize`, `data` must point to at least `size`
///   initialized bytes that remain valid and unmodified until `decoder` is destroyed or its IO is
///   replaced.
/// - Passing null for `decoder` or `data` (or `size > isize::MAX as usize`) safely returns
///   `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderSetIOMemory(
    decoder: *mut avifDecoder,
    data: *const u8,
    size: usize,
) -> avifResult {
    check_pointer!(decoder);
    if !check_slice_from_raw_parts_safety(data, size) {
        return avifResult::InvalidArgument;
    }
    let decoder = deref_mut!(decoder);
    // SAFETY: `data` is non-null, `size <= isize::MAX`, and the caller guarantees `data` points to
    // `size` initialized bytes that outlive the IO configured on `decoder`.
    unsafe { decoder.rust_decoder.set_io_raw(data, size) }.into()
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderSetSource(
    decoder: *mut avifDecoder,
    source: FfiDecoderSource,
) -> avifResult {
    check_pointer!(decoder);
    let Ok(validated_source) = Source::try_from(source) else {
        return avifResult::InvalidArgument;
    };
    let decoder_ref = deref_mut!(decoder);
    decoder_ref.requestedSource = validated_source.into();
    if !decoder_ref.rust_decoder.parsed_current_io() {
        return avifResult::Ok;
    }
    // Reset an already parsed decoder so that the new source is used.
    avif_decoder_parse(decoder_ref)
}

impl TryFrom<&avifDecoder> for Settings {
    type Error = AvifError;
    fn try_from(decoder: &avifDecoder) -> AvifResult<Self> {
        let strictness = if decoder.strictFlags == AVIF_STRICT_DISABLED {
            Strictness::None
        } else if decoder.strictFlags == AVIF_STRICT_ENABLED {
            Strictness::All
        } else {
            let mut flags: Vec<StrictnessFlag> = Vec::new();
            if (decoder.strictFlags & AVIF_STRICT_PIXI_REQUIRED) != 0 {
                flags.try_push(StrictnessFlag::PixiRequired)?;
            }
            if (decoder.strictFlags & AVIF_STRICT_CLAP_VALID) != 0 {
                flags.try_push(StrictnessFlag::ClapValid)?;
            }
            if (decoder.strictFlags & AVIF_STRICT_ALPHA_ISPE_REQUIRED) != 0 {
                flags.try_push(StrictnessFlag::AlphaIspeRequired)?;
            }
            if (decoder.strictFlags & AVIF_STRICT_EXIF_VALID) != 0 {
                flags.try_push(StrictnessFlag::ExifValid)?;
            }
            if (decoder.strictFlags & AVIF_STRICT_MULTIPLE_ILOC_ENTRIES_FOR_SAME_ITEM_DISALLOWED)
                != 0
            {
                flags.try_push(StrictnessFlag::MultipleIlocEntriesForSameItemDisallowed)?;
            }
            if (decoder.strictFlags & AVIF_STRICT_HEVC_BRAND_REQUIRES_MOOV) != 0 {
                flags.try_push(StrictnessFlag::HevcBrandRequiresMoov)?;
            }
            if (decoder.strictFlags & AVIF_STRICT_ESSENTIAL_TRANSFORMATIVE_PROPERTIES) != 0 {
                flags.try_push(StrictnessFlag::EssentialTransformativeProperties)?;
            }
            Strictness::SpecificInclude(flags)
        };
        let image_content_to_decode_flags: ImageContentType = match decoder.imageContentToDecode {
            AVIF_IMAGE_CONTENT_ALL => ImageContentType::All,
            AVIF_IMAGE_CONTENT_COLOR_AND_ALPHA => ImageContentType::ColorAndAlpha,
            AVIF_IMAGE_CONTENT_COLOR_AND_GAIN_MAP => ImageContentType::ColorAndGainMap,
            AVIF_IMAGE_CONTENT_COLOR => ImageContentType::Color,
            AVIF_IMAGE_CONTENT_GAIN_MAP => ImageContentType::GainMap,
            // Alpha only is not currently supported and is mapped to ImageContentType::None.
            _ => ImageContentType::None,
        };
        Ok(Self {
            source: decoder.requestedSource.try_into()?,
            strictness,
            allow_progressive: decoder.allowProgressive != AVIF_FALSE,
            allow_incremental: decoder.allowIncremental != AVIF_FALSE,
            ignore_exif: decoder.ignoreExif != AVIF_FALSE,
            ignore_xmp: decoder.ignoreXMP != AVIF_FALSE,
            image_content_to_decode: image_content_to_decode_flags,
            codec_choice: match avifCodecChoice::try_from(decoder.codecChoice)? {
                avifCodecChoice::Auto => CodecChoice::Auto,
                avifCodecChoice::Dav1d => CodecChoice::Dav1d,
                #[cfg(feature = "avm")]
                avifCodecChoice::Avm => CodecChoice::Avm,
                #[cfg(feature = "native_av1")]
                avifCodecChoice::Native => CodecChoice::Native,
                #[cfg(feature = "android_mediacodec")]
                avifCodecChoice::AndroidMediaCodec => CodecChoice::MediaCodec,
                // Silently treat all other choices the same as Auto.
                _ => CodecChoice::Auto,
            },
            image_size_limit: NonZero::new(decoder.imageSizeLimit),
            image_dimension_limit: NonZero::new(decoder.imageDimensionLimit),
            image_count_limit: NonZero::new(decoder.imageCountLimit),
            max_threads: u32::try_from(decoder.maxThreads).unwrap_or(0),
            android_mediacodec_output_color_format: decoder
                .androidMediaCodecOutputColorFormat
                .into(),
            allow_sample_transform: decoder.allowSampleTransform != AVIF_FALSE,
        })
    }
}

impl Drop for avifDecoder {
    fn drop(&mut self) {
        self.image_object.free_metadata();
        self.gainmap_image_object.free_metadata();
        self.gainmap_object.free_metadata();
    }
}

impl avifDecoder {
    fn sync_from_rust_decoder(&mut self) -> avifResult {
        self.image_object.free_metadata();
        self.gainmap_image_object.free_metadata();
        self.gainmap_object.free_metadata();
        let src = &self.rust_decoder;
        let mut sync_res = avifResult::Ok;
        // Copy image.
        if let Some(image) = src.image() {
            self.image_object = image.into();
            sync_res = self.image_object.copy_metadata_from(image);

            // Copy decoder properties.
            self.alphaPresent = to_avifBool(image.alpha_present);
            self.imageSequenceTrackPresent = to_avifBool(image.image_sequence_track_present);
            self.progressiveState = image.progressive_state.into();
        } else {
            self.image_object = avifImage::default();
            self.alphaPresent = AVIF_FALSE;
            self.imageSequenceTrackPresent = AVIF_FALSE;
            self.progressiveState = ProgressiveState::Unavailable.into();
        }

        self.imageTiming = src.image_timing();
        self.imageCount = src.image_count() as i32;
        self.imageIndex = src.image_index();
        self.repetitionCount = match src.repetition_count() {
            RepetitionCount::Unknown => AVIF_REPETITION_COUNT_UNKNOWN,
            RepetitionCount::Infinite => AVIF_REPETITION_COUNT_INFINITE,
            RepetitionCount::Finite(x) => x as i32,
        };
        self.timescale = src.timescale();
        self.durationInTimescales = src.duration_in_timescales();
        self.duration = src.duration();
        self.ioStats = src.io_stats();
        self.compressionFormat = src.compression_format().into();
        self.nativeDecodable = to_avifBool(src.native_decodable());

        if src.image().is_some() && src.gainmap_present() {
            self.gainmap_image_object = (&src.gainmap().image).into();
            if sync_res == avifResult::Ok {
                sync_res = self
                    .gainmap_image_object
                    .copy_metadata_from(&src.gainmap().image);
            }
            self.gainmap_object = src.gainmap().into();
            if sync_res == avifResult::Ok {
                sync_res = self.gainmap_object.copy_metadata_from(src.gainmap());
            }
            if src.settings.image_content_to_decode.gainmap() {
                self.gainmap_object.image = (&mut self.gainmap_image_object) as *mut avifImage;
            }
            self.image_object.gainMap = (&mut self.gainmap_object) as *mut avifGainMap;
        } else {
            self.gainmap_image_object = avifImage::default();
            self.gainmap_object = avifGainMap::default();
            self.image_object.gainMap = std::ptr::null_mut();
        }
        self.image = if src.image().is_some() {
            (&mut self.image_object) as *mut avifImage
        } else {
            std::ptr::null_mut()
        };
        sync_res
    }
}

fn avif_decoder_parse(decoder: &mut avifDecoder) -> avifResult {
    let res: AvifResult<Settings> = (&*decoder).try_into();
    decoder.diag.set_from_result(&res);
    let Ok(settings) = res else {
        return res.into();
    };
    decoder.rust_decoder.settings = settings;
    let res = decoder.rust_decoder.parse();
    decoder.diag.set_from_result(&res);
    let sync_res = decoder.sync_from_rust_decoder();
    if res.is_ok() {
        sync_res
    } else {
        res.into()
    }
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call (and any configured memory/custom IO
/// on `decoder` must still satisfy its lifetime/callback invariants). Passing null safely returns
/// `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderParse(decoder: *mut avifDecoder) -> avifResult {
    check_pointer!(decoder);
    avif_decoder_parse(deref_mut!(decoder))
}

/// Options for crabby_avifDecoderNextImageWithOptions() and
/// crabby_avifDecoderNthImageWithOptions(). Zero-initialized options are the default options.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct avifDecodeOptions {
    /// If AVIF_TRUE, only the cropRect region of the image is decoded (for regular grid images,
    /// only the intersecting cells are read and decoded). cropRect is relative to the clean
    /// aperture of the image if it has a valid one, or to the whole image otherwise, and must fit
    /// in it. It is expressed before rotation and mirroring (AVIF_TRANSFORM_IROT and
    /// AVIF_TRANSFORM_IMIR are kept on the decoded image). Its x and y are rounded down to even
    /// values along the chroma-subsampled axes of the decoded image. The decoded image has the
    /// dimensions of cropRect and AVIF_TRANSFORM_CLAP is not set. With
    /// AVIF_IMAGE_CONTENT_GAIN_MAP, cropRect applies to the gain map image.
    ///
    /// Decoding fails if:
    /// - cropRect does not fit in the clean aperture or image
    /// - the clean aperture is invalid and strictFlags contains AVIF_STRICT_CLAP_VALID
    /// - allowProgressive or allowIncremental is set (region decoding requires the whole file to
    ///   be available)
    /// - imageContentToDecode is AVIF_IMAGE_CONTENT_GAIN_MAP and the image has no gain map
    /// - both the color image and the gain map of an image with a gain map are decoded
    ///
    /// When decoding fails, decoder->image may be partially decoded or have no pixels.
    pub enableCropRect: avifBool,
    pub cropRect: avifCropRect,

    /// If AVIF_TRUE, the decoded image (or decoded cropRect region when enableCropRect is also
    /// AVIF_TRUE, or clean aperture region when the image has a valid 'clap' property and
    /// enableCropRect is AVIF_FALSE) is downscaled to scaledWidth x scaledHeight before rotation
    /// and mirroring (AVIF_TRANSFORM_IROT and AVIF_TRANSFORM_IMIR are kept on the decoded image).
    /// For regular grid images, downscaling is performed at the grid cell level so the full
    /// unscaled grid canvas is not allocated. The decoded image has dimensions scaledWidth x
    /// scaledHeight and AVIF_TRANSFORM_CLAP is not set. With AVIF_IMAGE_CONTENT_GAIN_MAP, scaling
    /// applies to the gain map image.
    ///
    /// Decoding fails if:
    /// - scaledWidth == 0 or scaledHeight == 0
    /// - scaledWidth or scaledHeight exceeds the source region width or height (upscaling is not
    ///   supported)
    /// - the clean aperture is invalid and strictFlags contains AVIF_STRICT_CLAP_VALID
    /// - allowProgressive or allowIncremental is set
    /// - imageContentToDecode is AVIF_IMAGE_CONTENT_GAIN_MAP and the image has no gain map
    /// - both the color image and the gain map of an image with a gain map are decoded
    /// - the image uses a 32-bit float sample transform
    ///
    /// When decoding fails, decoder->image may be partially decoded or have no pixels.
    pub enableScaling: avifBool,
    pub scaledWidth: u32,
    pub scaledHeight: u32,
}

impl From<&avifDecodeOptions> for DecodeOptions {
    fn from(options: &avifDecodeOptions) -> Self {
        Self {
            crop_rect: (options.enableCropRect != AVIF_FALSE).then_some(options.cropRect),
            scaled_size: (options.enableScaling != AVIF_FALSE).then_some(ImageSize {
                width: options.scaledWidth,
                height: options.scaledHeight,
            }),
        }
    }
}

/// Applies the settings of `decoder` to its Rust decoder, calls `decode` on the latter and syncs the
/// result back to `decoder`.
fn avif_decoder_decode(
    decoder: &mut avifDecoder,
    decode: impl FnOnce(&mut Decoder) -> AvifResult<()>,
) -> avifResult {
    let res: AvifResult<Settings> = (&*decoder).try_into();
    decoder.diag.set_from_result(&res);
    let Ok(settings) = res else {
        return res.into();
    };
    decoder.rust_decoder.settings = settings;

    let res = decode(&mut decoder.rust_decoder);
    decoder.diag.set_from_result(&res);
    let sync_res = decoder.sync_from_rust_decoder();
    if res.is_ok() {
        sync_res
    } else {
        res.into()
    }
}

/// Same as crabby_avifDecoderNextImage() with the given options. NULL options are the default
/// options.
///
/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`. If `options` is non-null, it must be properly aligned and point
/// to a valid, initialized `avifDecodeOptions` valid for shared reads during this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNextImageWithOptions(
    decoder: *mut avifDecoder,
    options: *const avifDecodeOptions,
) -> avifResult {
    check_pointer!(decoder);
    let rust_options = if options.is_null() {
        DecodeOptions::default()
    } else {
        DecodeOptions::from(deref_const!(options))
    };
    avif_decoder_decode(deref_mut!(decoder), |rust_decoder| {
        rust_decoder.next_image_with_options(&rust_options)
    })
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNextImage(decoder: *mut avifDecoder) -> avifResult {
    // SAFETY: The pre-conditions of this function are the same as for
    // crabby_avifDecoderNextImageWithOptions() with null options.
    unsafe { crabby_avifDecoderNextImageWithOptions(decoder, std::ptr::null()) }
}

/// Same as crabby_avifDecoderNthImage() with the given options. NULL options are the default
/// options.
///
/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`. If `options` is non-null, it must be properly aligned and point
/// to a valid, initialized `avifDecodeOptions` valid for shared reads during this call.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNthImageWithOptions(
    decoder: *mut avifDecoder,
    frameIndex: u32,
    options: *const avifDecodeOptions,
) -> avifResult {
    check_pointer!(decoder);
    let rust_options = if options.is_null() {
        DecodeOptions::default()
    } else {
        DecodeOptions::from(deref_const!(options))
    };
    avif_decoder_decode(deref_mut!(decoder), |rust_decoder| {
        rust_decoder.nth_image_with_options(frameIndex, &rust_options)
    })
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNthImage(
    decoder: *mut avifDecoder,
    frameIndex: u32,
) -> avifResult {
    // SAFETY: The pre-conditions of this function are the same as for
    // crabby_avifDecoderNthImageWithOptions() with null options.
    unsafe { crabby_avifDecoderNthImageWithOptions(decoder, frameIndex, std::ptr::null()) }
}

/// # Safety
/// - If both `decoder` and `outTiming` are non-null:
///   - `decoder` must be properly aligned and point to a valid, initialized `avifDecoder` valid for
///     shared reads during this call.
///   - `outTiming` must be properly aligned and point to a valid, initialized `ImageTiming` valid
///     for exclusive writes during this call, without aliasing `decoder`.
/// - Passing null for either `decoder` or `outTiming` safely returns
///   `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNthImageTiming(
    decoder: *const avifDecoder,
    frameIndex: u32,
    outTiming: *mut ImageTiming,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(outTiming);
    let image_timing = deref_const!(decoder)
        .rust_decoder
        .nth_image_timing(frameIndex);
    if let Ok(timing) = image_timing {
        *deref_mut!(outTiming) = timing;
    }
    image_timing.into()
}

/// # Safety
/// - If both `decoder` and `outProperties` are non-null:
///   - `decoder` must be properly aligned and point to a valid, initialized `avifDecoder` valid for
///     shared reads during this call.
///   - `outProperties` must be properly aligned and point to a valid, initialized `avifImage`
///     (whose owned planes, if any, were allocated by `crabby_avifAlloc`) valid for exclusive
///     access during this call, without aliasing `decoder`.
/// - Passing null for either `decoder` or `outProperties` safely returns
///   `avifResult::InvalidArgument`.
///
/// Only properties that do not require an allocation are populated. On success, any planes
/// previously allocated in `outProperties` are freed.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNthImageProperties(
    decoder: *const avifDecoder,
    frameIndex: u32,
    outProperties: *mut avifImage,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(outProperties);
    let image = deref_const!(decoder)
        .rust_decoder
        .nth_image_properties(frameIndex);
    if let Ok(image) = &image {
        // SAFETY: `outProperties` is non-null (checked above), and the caller guarantees it points
        // to a valid `avifImage` whose owned plane pointers are valid to free with
        // `crabby_avifImageFreePlanes`.
        unsafe {
            crabby_avifImageFreePlanes(outProperties, avifPlanesFlag::AvifPlanesAll as u32);
        }
        deref_mut!(outProperties).copy_properties_from(image);
    }
    image.into()
}

/// # Safety
/// If `decoder` is non-null, it must be a pointer previously returned by `crabby_avifDecoderCreate`
/// that has not yet been destroyed, and neither `decoder` nor any borrowed pointers into it (such
/// as `decoder->image`) may be accessed after this call. Passing null is safe and is a no-op.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderDestroy(decoder: *mut avifDecoder) {
    check_pointer_or_return!(decoder);
    // SAFETY: `decoder` is non-null and, by caller precondition, was allocated via `Box::into_raw`
    // in `crabby_avifDecoderCreate` and has not yet been freed.
    let _ = unsafe { Box::from_raw(decoder) };
}

fn avif_decoder_read(decoder: &mut avifDecoder, image: &mut avifImage) -> avifResult {
    let res: AvifResult<Settings> = (&*decoder).try_into();
    decoder.diag.set_from_result(&res);
    let Ok(settings) = res else {
        return res.into();
    };
    decoder.rust_decoder.settings = settings;

    let res = decoder.rust_decoder.parse();
    decoder.diag.set_from_result(&res);
    if res.is_err() {
        return res.into();
    }
    let res = decoder.rust_decoder.next_image();
    decoder.diag.set_from_result(&res);
    if res.is_err() {
        return res.into();
    }
    let sync_res = decoder.sync_from_rust_decoder();
    if sync_res != avifResult::Ok {
        return sync_res;
    }
    if !decoder.image_object.gainMap.is_null() {
        return avifResult::NotImplemented;
    }
    // SAFETY: `image` is a valid mutable `avifImage` distinct from `&decoder.image_object`, and
    // `decoder.image_object` holds valid planes and metadata populated by `sync_from_rust_decoder`.
    unsafe {
        crabby_avifImageCopy(
            image,
            &decoder.image_object,
            avifPlanesFlag::AvifPlanesAll as u32,
        )
    }
}

/// # Safety
/// - If both `decoder` and `image` are non-null, they must be properly aligned, non-aliasing
///   pointers to valid, initialized `avifDecoder` and `avifImage` objects valid for exclusive
///   access during this call.
/// - Passing null for either `decoder` or `image` safely returns `avifResult::InvalidArgument`.
///
/// This function does not support decoding gainmaps.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderRead(
    decoder: *mut avifDecoder,
    image: *mut avifImage,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(image);
    avif_decoder_read(deref_mut!(decoder), deref_mut!(image))
}

/// # Safety
/// - If `decoder` and `image` are non-null, they must be properly aligned, non-aliasing pointers to
///   valid, initialized `avifDecoder` and `avifImage` objects valid for exclusive access during
///   this call.
/// - If `data` is non-null and `size <= isize::MAX as usize`, `data` must point to at least `size`
///   initialized bytes that remain valid and unmodified until `decoder` is destroyed or its IO is
///   replaced.
/// - Passing null for `decoder`, `image`, or `data` (or `size > isize::MAX as usize`) safely
///   returns `avifResult::InvalidArgument`.
///
/// This function does not support decoding gainmaps.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderReadMemory(
    decoder: *mut avifDecoder,
    image: *mut avifImage,
    data: *const u8,
    size: usize,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(image);
    // SAFETY: `decoder` is non-null and valid, and the caller upholds `data` / `size` validity
    // preconditions for `crabby_avifDecoderSetIOMemory`.
    let res = unsafe { crabby_avifDecoderSetIOMemory(decoder, data, size) };
    if res != avifResult::Ok {
        return res;
    }
    avif_decoder_read(deref_mut!(decoder), deref_mut!(image))
}

/// # Safety
/// - If `decoder` and `image` are non-null, they must be properly aligned, non-aliasing pointers to
///   valid, initialized `avifDecoder` and `avifImage` objects valid for exclusive access during
///   this call.
/// - If `filename` is non-null, it must point to a valid, nul-terminated C string valid for reads
///   during this call.
/// - Passing null for `decoder`, `image`, or `filename` safely returns
///   `avifResult::InvalidArgument`.
///
/// This function does not support decoding gainmaps.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderReadFile(
    decoder: *mut avifDecoder,
    image: *mut avifImage,
    filename: *const c_char,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(image);
    // SAFETY: `decoder` is non-null and valid, and the caller upholds that a non-null `filename`
    // points to a valid nul-terminated C string for `crabby_avifDecoderSetIOFile`.
    let res = unsafe { crabby_avifDecoderSetIOFile(decoder, filename) };
    if res != avifResult::Ok {
        return res;
    }
    avif_decoder_read(deref_mut!(decoder), deref_mut!(image))
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for shared reads during this call. Passing null safely returns `AVIF_FALSE`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderIsKeyframe(
    decoder: *const avifDecoder,
    frameIndex: u32,
) -> avifBool {
    if decoder.is_null() {
        return AVIF_FALSE;
    }
    to_avifBool(deref_const!(decoder).rust_decoder.is_keyframe(frameIndex))
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for shared reads during this call. Passing null safely returns `0`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNearestKeyframe(
    decoder: *const avifDecoder,
    frameIndex: u32,
) -> u32 {
    if decoder.is_null() {
        return 0;
    }
    deref_const!(decoder)
        .rust_decoder
        .nearest_keyframe(frameIndex)
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for shared reads during this call. Passing null safely returns `0`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderDecodedRowCount(decoder: *const avifDecoder) -> u32 {
    if decoder.is_null() {
        return 0;
    }
    deref_const!(decoder).rust_decoder.decoded_row_count()
}

#[allow(non_camel_case_types)]
pub type avifExtent = Extent;

/// # Safety
/// - If both `decoder` and `outExtent` are non-null:
///   - `decoder` must be properly aligned and point to a valid, initialized `avifDecoder` valid for
///     shared reads during this call.
///   - `outExtent` must be properly aligned and point to a valid, initialized `avifExtent` valid
///     for exclusive writes during this call, without aliasing `decoder`.
/// - Passing null for either `decoder` or `outExtent` safely returns
///   `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderNthImageMaxExtent(
    decoder: *const avifDecoder,
    frameIndex: u32,
    outExtent: *mut avifExtent,
) -> avifResult {
    check_pointer!(decoder);
    check_pointer!(outExtent);
    match deref_const!(decoder)
        .rust_decoder
        .nth_image_max_extent(frameIndex)
    {
        Ok(extent) => {
            *deref_mut!(outExtent) = extent;
            avifResult::Ok
        }
        Err(err) => (&err).into(),
    }
}

/// # Safety
/// - If `input` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifROData` valid for shared reads during this call.
/// - When `input.size > 0` and `input.data` is non-null (`input.size <= isize::MAX as usize`),
///   `input.data` must point to at least `input.size` initialized bytes valid for shared reads
///   during this call.
/// - Passing null for `input` (or an `avifROData` with `size == 0`, null `data`, or
///   `size > isize::MAX as usize`) safely returns `AVIF_FALSE`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifPeekCompatibleFileType(input: *const avifROData) -> avifBool {
    if input.is_null() {
        return AVIF_FALSE;
    }
    let input = deref_const!(input);
    if input.size == 0 || !check_slice_from_raw_parts_safety(input.data, input.size) {
        return AVIF_FALSE;
    }
    // SAFETY: `input.size > 0`, `input.data` is non-null, `input.size <= isize::MAX`, and the
    // caller guarantees `input.data` points to `input.size` initialized bytes valid for reads.
    let data = unsafe { std::slice::from_raw_parts(input.data, input.size) };
    to_avifBool(Decoder::peek_compatible_file_type(data))
}

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDecoderReset(decoder: *mut avifDecoder) -> avifResult {
    check_pointer!(decoder);
    avif_decoder_parse(deref_mut!(decoder))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn android_mediacodec_codec_choice() {
        let mut decoder = avifDecoder::default();
        decoder.codecChoice = avifCodecChoice::AndroidMediaCodec.into();
        let settings: AvifResult<Settings> = (&decoder).try_into();
        // The choice is treated the same as Auto when built without the android_mediacodec
        // feature.
        let expected = if cfg!(feature = "android_mediacodec") {
            CodecChoice::MediaCodec
        } else {
            CodecChoice::Auto
        };
        assert!(matches!(settings, Ok(settings) if settings.codec_choice == expected));
    }

    #[test]
    fn non_one_truthy_avif_bool() {
        let mut decoder = avifDecoder::default();
        decoder.allowProgressive = 2;
        decoder.allowIncremental = -1;
        decoder.ignoreExif = 2;
        decoder.ignoreXMP = 42;
        decoder.allowSampleTransform = 2;
        let settings: decoder::Settings = (&decoder).try_into().unwrap();
        assert!(settings.allow_progressive);
        assert!(settings.allow_incremental);
        assert!(settings.ignore_exif);
        assert!(settings.ignore_xmp);
        assert!(settings.allow_sample_transform);
    }
}
