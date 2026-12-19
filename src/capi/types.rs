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

use super::image::*;

use std::ffi::CStr;
use std::ffi::CString;
use std::os::raw::c_char;
use std::os::raw::c_int;
use std::os::raw::c_uint;
use std::os::raw::c_void;

use crate::decoder::CompressionFormat;
use crate::decoder::ProgressiveState;
use crate::decoder::Source;
use crate::image::YuvRange;
use crate::reformat::rgb;
use crate::utils::clap::*;
use crate::*;

/// Defines a `#[repr(transparent)]` FFI wrapper around `$raw_ty` with exhaustive `From<$enum_ty>`
/// and validated `TryFrom<$wrapper> for $enum_ty`.
///
/// Accepting raw integer wrappers instead of Rust enums across FFI avoids validity UB when C
/// callers pass out-of-range integer values.
macro_rules! ffi_enum {
    (
        $wrapper:ident,
        $enum_ty:ty,
        $raw_ty:ty,
        { $($val:expr => $variant:path),+ $(,)? }
    ) => {
        /// cbindgen:ignore
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $wrapper(pub $raw_ty);

        impl Default for $wrapper {
            fn default() -> Self {
                Self::from(<$enum_ty>::default())
            }
        }

        impl From<$enum_ty> for $wrapper {
            fn from(value: $enum_ty) -> Self {
                Self(match value {
                    $($variant => $val,)+
                })
            }
        }

        impl TryFrom<$wrapper> for $enum_ty {
            type Error = AvifError;

            fn try_from(value: $wrapper) -> AvifResult<Self> {
                match value.0 {
                    $($val => Ok($variant),)+
                    _ => AvifError::invalid_argument(),
                }
            }
        }

        const _: () = {
            assert!(std::mem::size_of::<$wrapper>() == std::mem::size_of::<$enum_ty>());
            assert!(std::mem::align_of::<$wrapper>() == std::mem::align_of::<$enum_ty>());
            $(assert!(($variant as $raw_ty) == $val);)+
        };
    };
}

/// Defines a `#[repr(transparent)]` FFI wrapper around `$raw_ty` for enums that already map
/// unknown integer values to a default variant via `From<$raw_ty>`.
macro_rules! ffi_enum_with_from {
    ($wrapper:ident, $enum_ty:ty, $raw_ty:ty) => {
        /// cbindgen:ignore
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $wrapper(pub $raw_ty);

        impl Default for $wrapper {
            fn default() -> Self {
                Self::from(<$enum_ty>::default())
            }
        }

        impl From<$enum_ty> for $wrapper {
            fn from(value: $enum_ty) -> Self {
                Self(value as $raw_ty)
            }
        }

        impl From<$wrapper> for $enum_ty {
            fn from(value: $wrapper) -> Self {
                Self::from(value.0)
            }
        }

        const _: () = {
            assert!(std::mem::size_of::<$wrapper>() == std::mem::size_of::<$enum_ty>());
            assert!(std::mem::align_of::<$wrapper>() == std::mem::align_of::<$enum_ty>());
        };
    };
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum avifResult {
    #[default]
    Ok = 0,
    UnknownError = 1,
    InvalidFtyp = 2,
    NoContent = 3,
    NoYuvFormatSelected = 4,
    ReformatFailed = 5,
    UnsupportedDepth = 6,
    EncodeColorFailed = 7,
    EncodeAlphaFailed = 8,
    BmffParseFailed = 9,
    MissingImageItem = 10,
    DecodeColorFailed = 11,
    DecodeAlphaFailed = 12,
    ColorAlphaSizeMismatch = 13,
    IspeSizeMismatch = 14,
    NoCodecAvailable = 15,
    NoImagesRemaining = 16,
    InvalidExifPayload = 17,
    InvalidImageGrid = 18,
    InvalidCodecSpecificOption = 19,
    TruncatedData = 20,
    IoNotSet = 21,
    IoError = 22,
    WaitingOnIo = 23,
    InvalidArgument = 24,
    NotImplemented = 25,
    OutOfMemory = 26,
    CannotChangeSetting = 27,
    IncompatibleImage = 28,
    InternalError = 29,
    EncodeGainMapFailed = 30,
    DecodeGainMapFailed = 31,
    InvalidToneMappedImage = 32,
}

ffi_enum!(FfiAvifResult, avifResult, c_uint, {
    0 => avifResult::Ok,
    1 => avifResult::UnknownError,
    2 => avifResult::InvalidFtyp,
    3 => avifResult::NoContent,
    4 => avifResult::NoYuvFormatSelected,
    5 => avifResult::ReformatFailed,
    6 => avifResult::UnsupportedDepth,
    7 => avifResult::EncodeColorFailed,
    8 => avifResult::EncodeAlphaFailed,
    9 => avifResult::BmffParseFailed,
    10 => avifResult::MissingImageItem,
    11 => avifResult::DecodeColorFailed,
    12 => avifResult::DecodeAlphaFailed,
    13 => avifResult::ColorAlphaSizeMismatch,
    14 => avifResult::IspeSizeMismatch,
    15 => avifResult::NoCodecAvailable,
    16 => avifResult::NoImagesRemaining,
    17 => avifResult::InvalidExifPayload,
    18 => avifResult::InvalidImageGrid,
    19 => avifResult::InvalidCodecSpecificOption,
    20 => avifResult::TruncatedData,
    21 => avifResult::IoNotSet,
    22 => avifResult::IoError,
    23 => avifResult::WaitingOnIo,
    24 => avifResult::InvalidArgument,
    25 => avifResult::NotImplemented,
    26 => avifResult::OutOfMemory,
    27 => avifResult::CannotChangeSetting,
    28 => avifResult::IncompatibleImage,
    29 => avifResult::InternalError,
    30 => avifResult::EncodeGainMapFailed,
    31 => avifResult::DecodeGainMapFailed,
    32 => avifResult::InvalidToneMappedImage,
});

ffi_enum!(FfiPixelFormat, PixelFormat, c_uint, {
    0 => PixelFormat::None,
    1 => PixelFormat::Yuv444,
    2 => PixelFormat::Yuv422,
    3 => PixelFormat::Yuv420,
    4 => PixelFormat::Yuv400,
    5 => PixelFormat::AndroidP010,
    6 => PixelFormat::AndroidNv12,
    7 => PixelFormat::AndroidNv21,
});

ffi_enum!(FfiDecoderSource, Source, c_uint, {
    0 => Source::Auto,
    1 => Source::PrimaryItem,
    2 => Source::Tracks,
    3 => Source::Thumbnail,
});

ffi_enum!(FfiRGBFormat, rgb::Format, c_uint, {
    0 => rgb::Format::Rgb,
    1 => rgb::Format::Rgba,
    2 => rgb::Format::Argb,
    3 => rgb::Format::Bgr,
    4 => rgb::Format::Bgra,
    5 => rgb::Format::Abgr,
    6 => rgb::Format::Rgb565,
    7 => rgb::Format::Rgba1010102,
    8 => rgb::Format::Gray,
    9 => rgb::Format::GrayA,
    10 => rgb::Format::AGray,
});

ffi_enum!(FfiChromaUpsampling, rgb::ChromaUpsampling, c_uint, {
    0 => rgb::ChromaUpsampling::Automatic,
    1 => rgb::ChromaUpsampling::Fastest,
    2 => rgb::ChromaUpsampling::BestQuality,
    3 => rgb::ChromaUpsampling::Nearest,
    4 => rgb::ChromaUpsampling::Bilinear,
});

ffi_enum!(FfiChromaDownsampling, rgb::ChromaDownsampling, c_uint, {
    0 => rgb::ChromaDownsampling::Automatic,
    1 => rgb::ChromaDownsampling::Fastest,
    2 => rgb::ChromaDownsampling::BestQuality,
    3 => rgb::ChromaDownsampling::Average,
    4 => rgb::ChromaDownsampling::SharpYuv,
});

ffi_enum!(FfiYuvRange, YuvRange, c_uint, {
    0 => YuvRange::Limited,
    1 => YuvRange::Full,
});

ffi_enum!(FfiProgressiveState, ProgressiveState, c_uint, {
    0 => ProgressiveState::Unavailable,
    1 => ProgressiveState::Available,
    2 => ProgressiveState::Active,
});

ffi_enum_with_from!(FfiChromaSamplePosition, ChromaSamplePosition, c_uint);
ffi_enum_with_from!(FfiColorPrimaries, ColorPrimaries, u16);
ffi_enum_with_from!(FfiTransferCharacteristics, TransferCharacteristics, u16);
ffi_enum_with_from!(FfiMatrixCoefficients, MatrixCoefficients, u16);
ffi_enum_with_from!(
    FfiAndroidMediaCodecOutputColorFormat,
    AndroidMediaCodecOutputColorFormat,
    i32
);

/// cbindgen:ignore
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FfiCompressionFormat(pub c_uint);

impl Default for FfiCompressionFormat {
    fn default() -> Self {
        Self::from(CompressionFormat::default())
    }
}

impl From<CompressionFormat> for FfiCompressionFormat {
    fn from(value: CompressionFormat) -> Self {
        Self(value as c_uint)
    }
}

const _: () = {
    assert!(
        std::mem::size_of::<FfiCompressionFormat>() == std::mem::size_of::<CompressionFormat>()
    );
    assert!(
        std::mem::align_of::<FfiCompressionFormat>() == std::mem::align_of::<CompressionFormat>()
    );
};

impl From<&AvifError> for avifResult {
    fn from(err: &AvifError) -> Self {
        match err {
            AvifError::Ok => avifResult::Ok,
            AvifError::UnknownError(_) => avifResult::UnknownError,
            AvifError::InvalidFtyp => avifResult::InvalidFtyp,
            AvifError::NoContent => avifResult::NoContent,
            AvifError::NoYuvFormatSelected => avifResult::NoYuvFormatSelected,
            AvifError::ReformatFailed => avifResult::ReformatFailed,
            AvifError::UnsupportedDepth => avifResult::UnsupportedDepth,
            AvifError::EncodeColorFailed => avifResult::EncodeColorFailed,
            AvifError::EncodeAlphaFailed => avifResult::EncodeAlphaFailed,
            AvifError::BmffParseFailed(_) => avifResult::BmffParseFailed,
            AvifError::MissingImageItem => avifResult::MissingImageItem,
            AvifError::DecodeColorFailed => avifResult::DecodeColorFailed,
            AvifError::DecodeAlphaFailed => avifResult::DecodeAlphaFailed,
            AvifError::ColorAlphaSizeMismatch => avifResult::ColorAlphaSizeMismatch,
            AvifError::IspeSizeMismatch => avifResult::IspeSizeMismatch,
            AvifError::NoCodecAvailable => avifResult::NoCodecAvailable,
            AvifError::NoImagesRemaining => avifResult::NoImagesRemaining,
            AvifError::InvalidExifPayload => avifResult::InvalidExifPayload,
            AvifError::InvalidImageGrid(_) => avifResult::InvalidImageGrid,
            AvifError::InvalidCodecSpecificOption => avifResult::InvalidCodecSpecificOption,
            AvifError::TruncatedData => avifResult::TruncatedData,
            AvifError::IoNotSet => avifResult::IoNotSet,
            AvifError::IoError => avifResult::IoError,
            AvifError::WaitingOnIo => avifResult::WaitingOnIo,
            AvifError::InvalidArgument => avifResult::InvalidArgument,
            AvifError::NotImplemented => avifResult::NotImplemented,
            AvifError::OutOfMemory => avifResult::OutOfMemory,
            AvifError::CannotChangeSetting => avifResult::CannotChangeSetting,
            AvifError::IncompatibleImage => avifResult::IncompatibleImage,
            AvifError::InternalError => avifResult::InternalError,
            AvifError::EncodeGainMapFailed => avifResult::EncodeGainMapFailed,
            AvifError::DecodeGainMapFailed => avifResult::DecodeGainMapFailed,
            AvifError::InvalidToneMappedImage(_) => avifResult::InvalidToneMappedImage,
        }
    }
}

impl<T> From<AvifResult<T>> for avifResult {
    fn from(res: AvifResult<T>) -> Self {
        match res {
            Ok(_) => avifResult::Ok,
            Err(err) => {
                let res: avifResult = (&err).into();
                res
            }
        }
    }
}

impl From<avifResult> for AvifError {
    fn from(res: avifResult) -> Self {
        match res {
            avifResult::Ok => AvifError::Ok,
            avifResult::UnknownError => AvifError::UnknownError("".into()),
            avifResult::InvalidFtyp => AvifError::InvalidFtyp,
            avifResult::NoContent => AvifError::NoContent,
            avifResult::NoYuvFormatSelected => AvifError::NoYuvFormatSelected,
            avifResult::ReformatFailed => AvifError::ReformatFailed,
            avifResult::UnsupportedDepth => AvifError::UnsupportedDepth,
            avifResult::EncodeColorFailed => AvifError::EncodeColorFailed,
            avifResult::EncodeAlphaFailed => AvifError::EncodeAlphaFailed,
            avifResult::BmffParseFailed => AvifError::BmffParseFailed("".into()),
            avifResult::MissingImageItem => AvifError::MissingImageItem,
            avifResult::DecodeColorFailed => AvifError::DecodeColorFailed,
            avifResult::DecodeAlphaFailed => AvifError::DecodeAlphaFailed,
            avifResult::ColorAlphaSizeMismatch => AvifError::ColorAlphaSizeMismatch,
            avifResult::IspeSizeMismatch => AvifError::IspeSizeMismatch,
            avifResult::NoCodecAvailable => AvifError::NoCodecAvailable,
            avifResult::NoImagesRemaining => AvifError::NoImagesRemaining,
            avifResult::InvalidExifPayload => AvifError::InvalidExifPayload,
            avifResult::InvalidImageGrid => AvifError::InvalidImageGrid("".into()),
            avifResult::InvalidCodecSpecificOption => AvifError::InvalidCodecSpecificOption,
            avifResult::TruncatedData => AvifError::TruncatedData,
            avifResult::IoNotSet => AvifError::IoNotSet,
            avifResult::IoError => AvifError::IoError,
            avifResult::WaitingOnIo => AvifError::WaitingOnIo,
            avifResult::InvalidArgument => AvifError::InvalidArgument,
            avifResult::NotImplemented => AvifError::NotImplemented,
            avifResult::OutOfMemory => AvifError::OutOfMemory,
            avifResult::CannotChangeSetting => AvifError::CannotChangeSetting,
            avifResult::IncompatibleImage => AvifError::IncompatibleImage,
            avifResult::InternalError => AvifError::InternalError,
            avifResult::EncodeGainMapFailed => AvifError::EncodeGainMapFailed,
            avifResult::DecodeGainMapFailed => AvifError::DecodeGainMapFailed,
            avifResult::InvalidToneMappedImage => AvifError::InvalidToneMappedImage("".into()),
        }
    }
}

pub type avifBool = c_int;
pub const AVIF_TRUE: c_int = 1;
pub const AVIF_FALSE: c_int = 0;

pub const AVIF_STRICT_DISABLED: u32 = 0;
pub const AVIF_STRICT_PIXI_REQUIRED: u32 = 1 << 0;
pub const AVIF_STRICT_CLAP_VALID: u32 = 1 << 1;
pub const AVIF_STRICT_ALPHA_ISPE_REQUIRED: u32 = 1 << 2;
pub const AVIF_STRICT_EXIF_VALID: u32 = 1 << 3;
pub const AVIF_STRICT_MULTIPLE_ILOC_ENTRIES_FOR_SAME_ITEM_DISALLOWED: u32 = 1 << 4;
pub const AVIF_STRICT_HEVC_BRAND_REQUIRES_MOOV: u32 = 1 << 5;
pub const AVIF_STRICT_ESSENTIAL_TRANSFORMATIVE_PROPERTIES: u32 = 1 << 6;
pub const AVIF_STRICT_ENABLED: u32 = AVIF_STRICT_PIXI_REQUIRED
    | AVIF_STRICT_CLAP_VALID
    | AVIF_STRICT_ALPHA_ISPE_REQUIRED
    | AVIF_STRICT_EXIF_VALID
    | AVIF_STRICT_MULTIPLE_ILOC_ENTRIES_FOR_SAME_ITEM_DISALLOWED
    | AVIF_STRICT_HEVC_BRAND_REQUIRES_MOOV
    | AVIF_STRICT_ESSENTIAL_TRANSFORMATIVE_PROPERTIES;
pub type avifStrictFlags = u32;

pub const AVIF_IMAGE_CONTENT_NONE: u32 = 0;
pub const AVIF_IMAGE_CONTENT_COLOR: u32 = 1 << 0;
/// Alpha only is not currently supported.
pub const AVIF_IMAGE_CONTENT_ALPHA: u32 = 1 << 1;
pub const AVIF_IMAGE_CONTENT_COLOR_AND_ALPHA: u32 =
    AVIF_IMAGE_CONTENT_COLOR | AVIF_IMAGE_CONTENT_ALPHA;
pub const AVIF_IMAGE_CONTENT_GAIN_MAP: u32 = 1 << 2;
pub const AVIF_IMAGE_CONTENT_COLOR_AND_GAIN_MAP: u32 =
    AVIF_IMAGE_CONTENT_COLOR | AVIF_IMAGE_CONTENT_GAIN_MAP;
pub const AVIF_IMAGE_CONTENT_ALL: u32 =
    AVIF_IMAGE_CONTENT_COLOR_AND_ALPHA | AVIF_IMAGE_CONTENT_GAIN_MAP;
pub type avifImageContentTypeFlags = u32;

#[repr(C)]
pub struct avifDecoderData {}

pub const AVIF_DIAGNOSTICS_ERROR_BUFFER_SIZE: usize = 256;
#[repr(C)]
pub struct avifDiagnostics {
    error: [c_char; AVIF_DIAGNOSTICS_ERROR_BUFFER_SIZE],
}

impl Default for avifDiagnostics {
    fn default() -> Self {
        Self {
            error: [0; AVIF_DIAGNOSTICS_ERROR_BUFFER_SIZE],
        }
    }
}

impl avifDiagnostics {
    pub(crate) fn set_from_result<T>(&mut self, res: &AvifResult<T>) {
        match res {
            Ok(_) => self.set_error_empty(),
            Err(AvifError::BmffParseFailed(s))
            | Err(AvifError::UnknownError(s))
            | Err(AvifError::InvalidImageGrid(s))
            | Err(AvifError::InvalidToneMappedImage(s)) => self.set_error_string(s),
            _ => self.set_error_empty(),
        }
    }

    fn set_error_string(&mut self, error: &str) {
        self.error.fill(0);
        let bytes = error.as_bytes();
        if bytes.contains(&0) {
            return;
        }
        let max_len = AVIF_DIAGNOSTICS_ERROR_BUFFER_SIZE - 1;
        for (dst, &src) in self.error.iter_mut().take(max_len).zip(bytes.iter()) {
            *dst = src as c_char;
        }
    }

    pub(crate) fn set_error_empty(&mut self) {
        self.error.fill(0);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub enum avifCodecChoice {
    #[default]
    Auto = 0,
    Aom = 1,
    Dav1d = 2,
    Libgav1 = 3,
    Rav1e = 4,
    Svt = 5,
    Avm = 6,
    // Pure Rust AV1 keyframe-only decoder. Only available when built with the native_av1
    // feature. WARNING: experimental.
    Native = 7,
    // AVIF (AV1-HEIF) and HEIC (HEVC-HEIF) decoder on Android. Only available when built with
    // the android_mediacodec feature.
    AndroidMediaCodec = 8,
}

impl avifCodecChoice {
    fn from_name(name: &str) -> Self {
        let available_codecs: &[(avifCodecChoice, &str)] = &[
            #[cfg(feature = "aom")]
            (Self::Aom, "aom"),
            #[cfg(feature = "dav1d")]
            (Self::Dav1d, "dav1d"),
            #[cfg(feature = "native_av1")]
            (Self::Native, "native"),
            #[cfg(feature = "android_mediacodec")]
            (Self::AndroidMediaCodec, "android_mediacodec"),
        ];
        for available_codec in available_codecs {
            if name == available_codec.1 {
                return available_codec.0;
            }
        }
        avifCodecChoice::Auto
    }
}

ffi_enum!(FfiCodecChoice, avifCodecChoice, c_uint, {
    0 => avifCodecChoice::Auto,
    1 => avifCodecChoice::Aom,
    2 => avifCodecChoice::Dav1d,
    3 => avifCodecChoice::Libgav1,
    4 => avifCodecChoice::Rav1e,
    5 => avifCodecChoice::Svt,
    6 => avifCodecChoice::Avm,
    7 => avifCodecChoice::Native,
    8 => avifCodecChoice::AndroidMediaCodec,
});

/// # Safety
/// If `name` is non-null, it must point to a valid, nul-terminated C string that remains valid for
/// reads for the duration of this call. Passing null is safe and returns `avifCodecChoice::Auto`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifCodecChoiceFromName(name: *const c_char) -> avifCodecChoice {
    if name.is_null() {
        return avifCodecChoice::Auto;
    }
    // SAFETY: `name` is non-null (checked above), and the caller guarantees it points to a valid,
    // nul-terminated C string valid for reads during this call.
    let Ok(name) = (unsafe { CStr::from_ptr(name) }).to_str() else {
        return avifCodecChoice::Auto;
    };
    avifCodecChoice::from_name(name)
}

macro_rules! cstr_ptr {
    ($bytes:literal) => {{
        const CSTR: &CStr = match CStr::from_bytes_with_nul($bytes) {
            Ok(s) => s,
            Err(_) => loop {},
        };
        CSTR.as_ptr()
    }};
}

#[no_mangle]
pub extern "C" fn crabby_avifCodecName(
    _choice: FfiCodecChoice,
    requiredFlags: avifCodecFlags,
) -> *const c_char {
    // This function will just return "dav1d" or "aom" based on whether encoder or decoder is being
    // queried. It simply exists for compatibility with libavif.
    if (requiredFlags & avifCodecFlag::CanEncode as u32) != 0 {
        cstr_ptr!(b"aom\0")
    } else {
        cstr_ptr!(b"dav1d\0")
    }
}

#[no_mangle]
pub extern "C" fn crabby_avifPixelFormatToString(format: FfiPixelFormat) -> *const c_char {
    match PixelFormat::try_from(format) {
        Ok(PixelFormat::Yuv444) => cstr_ptr!(b"YUV444\0"),
        Ok(PixelFormat::Yuv422) => cstr_ptr!(b"YUV422\0"),
        Ok(PixelFormat::Yuv420) => cstr_ptr!(b"YUV420\0"),
        Ok(PixelFormat::Yuv400) => cstr_ptr!(b"YUV400\0"),
        Ok(PixelFormat::AndroidP010) => cstr_ptr!(b"P010\0"),
        Ok(PixelFormat::AndroidNv12) => cstr_ptr!(b"NV12\0"),
        Ok(PixelFormat::AndroidNv21) => cstr_ptr!(b"NV21\0"),
        _ => cstr_ptr!(b"Unknown\0"),
    }
}

pub(crate) fn to_avifBool(val: bool) -> avifBool {
    if val {
        AVIF_TRUE
    } else {
        AVIF_FALSE
    }
}

#[no_mangle]
pub extern "C" fn crabby_avifResultToString(res: FfiAvifResult) -> *const c_char {
    let Ok(res) = avifResult::try_from(res) else {
        return cstr_ptr!(b"Unknown Error\0");
    };
    match res {
        avifResult::Ok => cstr_ptr!(b"OK\0"),
        avifResult::UnknownError => cstr_ptr!(b"Unknown Error\0"),
        avifResult::InvalidFtyp => cstr_ptr!(b"Invalid ftyp\0"),
        avifResult::NoContent => cstr_ptr!(b"No content\0"),
        avifResult::NoYuvFormatSelected => cstr_ptr!(b"No YUV format selected\0"),
        avifResult::ReformatFailed => cstr_ptr!(b"Reformat failed\0"),
        avifResult::UnsupportedDepth => cstr_ptr!(b"Unsupported depth\0"),
        avifResult::EncodeColorFailed => cstr_ptr!(b"Encoding of color planes failed\0"),
        avifResult::EncodeAlphaFailed => cstr_ptr!(b"Encoding of alpha plane failed\0"),
        avifResult::BmffParseFailed => cstr_ptr!(b"BMFF parsing failed\0"),
        avifResult::MissingImageItem => cstr_ptr!(b"Missing or empty image item\0"),
        avifResult::DecodeColorFailed => cstr_ptr!(b"Decoding of color planes failed\0"),
        avifResult::DecodeAlphaFailed => cstr_ptr!(b"Decoding of alpha plane failed\0"),
        avifResult::ColorAlphaSizeMismatch => cstr_ptr!(b"Color and alpha planes size mismatch\0"),
        avifResult::IspeSizeMismatch => cstr_ptr!(b"Plane sizes don't match ispe values\0"),
        avifResult::NoCodecAvailable => cstr_ptr!(b"No codec available\0"),
        avifResult::NoImagesRemaining => cstr_ptr!(b"No images remaining\0"),
        avifResult::InvalidExifPayload => cstr_ptr!(b"Invalid Exif payload\0"),
        avifResult::InvalidImageGrid => cstr_ptr!(b"Invalid image grid\0"),
        avifResult::InvalidCodecSpecificOption => cstr_ptr!(b"Invalid codec-specific option\0"),
        avifResult::TruncatedData => cstr_ptr!(b"Truncated data\0"),
        avifResult::IoNotSet => cstr_ptr!(b"IO not set\0"),
        avifResult::IoError => cstr_ptr!(b"IO Error\0"),
        avifResult::WaitingOnIo => cstr_ptr!(b"Waiting on IO\0"),
        avifResult::InvalidArgument => cstr_ptr!(b"Invalid argument\0"),
        avifResult::NotImplemented => cstr_ptr!(b"Not implemented\0"),
        avifResult::OutOfMemory => cstr_ptr!(b"Out of memory\0"),
        avifResult::CannotChangeSetting => {
            cstr_ptr!(b"Cannot change some setting during encoding\0")
        }
        avifResult::IncompatibleImage => {
            cstr_ptr!(b"The image is incompatible with already encoded images\0")
        }
        avifResult::InternalError => cstr_ptr!(b"Internal error\0"),
        avifResult::EncodeGainMapFailed => cstr_ptr!(b"Encoding of gain map planes failed\0"),
        avifResult::DecodeGainMapFailed => cstr_ptr!(b"Decoding of gain map planes failed\0"),
        avifResult::InvalidToneMappedImage => cstr_ptr!(b"Invalid tone mapped image item\0"),
    }
}

pub type avifCropRect = CropRect;

/// # Safety
/// - If both `cropRect` and `clap` are non-null:
///   - `clap` must be properly aligned and point to an initialized `avifCleanApertureBox` valid
///     for shared reads during this call.
///   - `cropRect` must be properly aligned and point to an initialized `avifCropRect` valid for
///     exclusive writes during this call, without aliasing `clap`.
/// - Passing null for either `cropRect` or `clap` is safe and returns `AVIF_FALSE`. `_diag` is
///   unused and may be null.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifCropRectConvertCleanApertureBox(
    cropRect: *mut avifCropRect,
    clap: *const avifCleanApertureBox,
    imageW: u32,
    imageH: u32,
    yuvFormat: FfiPixelFormat,
    _diag: *mut avifDiagnostics,
) -> avifBool {
    if cropRect.is_null() || clap.is_null() {
        return AVIF_FALSE;
    }
    let Ok(yuv_format) = PixelFormat::try_from(yuvFormat) else {
        return AVIF_FALSE;
    };
    let rust_clap: CleanAperture = deref_const!(clap).into();
    let Ok(rect) = CropRect::create_from(&rust_clap, imageW, imageH, yuv_format) else {
        return AVIF_FALSE;
    };
    *deref_mut!(cropRect) = rect;
    AVIF_TRUE
}

/// # Safety
/// - If both `clap` and `cropRect` are non-null:
///   - `cropRect` must be properly aligned and point to an initialized `avifCropRect` valid for
///     shared reads during this call.
///   - `clap` must be properly aligned and point to an initialized `avifCleanApertureBox` valid
///     for exclusive writes during this call, without aliasing `cropRect`.
/// - Passing null for either `clap` or `cropRect` is safe and returns `AVIF_FALSE`. `_diag` is
///   unused and may be null.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifCleanApertureBoxConvertCropRect(
    clap: *mut avifCleanApertureBox,
    cropRect: *const avifCropRect,
    imageW: u32,
    imageH: u32,
    yuvFormat: FfiPixelFormat,
    _diag: *mut avifDiagnostics,
) -> avifBool {
    if cropRect.is_null() || clap.is_null() {
        return AVIF_FALSE;
    }
    let Ok(yuv_format) = PixelFormat::try_from(yuvFormat) else {
        return AVIF_FALSE;
    };
    let Ok(x) = CleanAperture::create_from(deref_const!(cropRect), imageW, imageH, yuv_format)
    else {
        return AVIF_FALSE;
    };
    *deref_mut!(clap) = (&Some(x)).into();
    AVIF_TRUE
}

// Constants and definitions from libavif that are not used in rust.

pub const AVIF_PLANE_COUNT_YUV: usize = 3;
pub const AVIF_REPETITION_COUNT_INFINITE: i32 = -1;
pub const AVIF_REPETITION_COUNT_UNKNOWN: i32 = -2;

/// cbindgen:rename-all=ScreamingSnakeCase
#[repr(C)]
pub enum avifHeaderFormat {
    AvifHeaderDefault = 0x0,
    AvifHeaderMini = 0x1,
    AvifHeaderExtendedPixi = 0x2,
}
pub type avifHeaderFormatFlags = c_int;

/// cbindgen:rename-all=ScreamingSnakeCase
#[repr(C)]
pub enum avifPlanesFlag {
    AvifPlanesYuv = 1 << 0,
    AvifPlanesA = 1 << 1,
    AvifPlanesAll = 0xFF,
}
pub type avifPlanesFlags = u32;

/// cbindgen:rename-all=ScreamingSnakeCase
#[repr(C)]
pub enum avifChannelIndex {
    AvifChanY = 0,
    AvifChanU = 1,
    AvifChanV = 2,
    AvifChanA = 3,
}

#[repr(C)]
pub struct avifPixelFormatInfo {
    monochrome: avifBool,
    chromaShiftX: c_int,
    chromaShiftY: c_int,
}

/// # Safety
/// If `info` is non-null, it must be properly aligned and point to memory valid for
/// exclusive writes of `avifPixelFormatInfo` during this call (it need not be initialized).
/// Passing null is safe and is a no-op.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifGetPixelFormatInfo(
    format: FfiPixelFormat,
    info: *mut avifPixelFormatInfo,
) {
    check_pointer_or_return!(info);
    let (monochrome, chromaShiftX, chromaShiftY) = match PixelFormat::try_from(format) {
        Ok(PixelFormat::Yuv422) => (AVIF_FALSE, 1, 0),
        Ok(PixelFormat::Yuv420) => (AVIF_FALSE, 1, 1),
        Ok(PixelFormat::Yuv400) => (AVIF_TRUE, 1, 1),
        _ => (AVIF_FALSE, 0, 0),
    };
    // SAFETY: `info` is non-null (checked above) and, by caller precondition, properly aligned
    // and valid for exclusive writes of `avifPixelFormatInfo` during this call.
    unsafe {
        info.write(avifPixelFormatInfo {
            monochrome,
            chromaShiftX,
            chromaShiftY,
        });
    }
}

/// # Safety
/// If `diag` is non-null, it must be properly aligned and point to an initialized
/// `avifDiagnostics` valid for exclusive writes during this call. Passing null is safe and is a
/// no-op.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifDiagnosticsClearError(diag: *mut avifDiagnostics) {
    check_pointer_or_return!(diag);
    deref_mut!(diag).set_error_empty();
}

#[repr(C)]
pub enum avifCodecFlag {
    CanDecode = (1 << 0),
    CanEncode = (1 << 1),
}
pub type avifCodecFlags = u32;

pub const AVIF_TRANSFORM_NONE: u32 = 0;
pub const AVIF_TRANSFORM_PASP: u32 = 1 << 0;
pub const AVIF_TRANSFORM_CLAP: u32 = 1 << 1;
pub const AVIF_TRANSFORM_IROT: u32 = 1 << 2;
pub const AVIF_TRANSFORM_IMIR: u32 = 1 << 3;
pub type avifTransformFlags = u32;

pub const AVIF_COLOR_PRIMARIES_BT709: u16 = 1;
pub const AVIF_COLOR_PRIMARIES_IEC61966_2_4: u16 = 1;
pub const AVIF_COLOR_PRIMARIES_BT2100: u16 = 9;
pub const AVIF_COLOR_PRIMARIES_DCI_P3: u16 = 12;
pub const AVIF_TRANSFER_CHARACTERISTICS_SMPTE2084: u16 = 16;

/// # Safety
/// Allocates `size` zero-initialized bytes via the system allocator and returns a raw pointer that
/// must eventually be freed with `crabby_avifFree`. Returns null if `size == 0` or if allocation
/// fails. Safe for any `size` value; retained as `unsafe` because it performs raw FFI allocation
/// and existing C-API Rust callers invoke it inside `unsafe` blocks under `-Dwarnings`.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifAlloc(size: usize) -> *mut c_void {
    if size == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: `libc::calloc(1, size)` is safe to invoke for any non-zero `size` and returns either
    // a suitably aligned zeroed allocation of `size` bytes or null on allocation failure.
    unsafe { libc::calloc(1, size) }
}

/// # Safety
/// If `p` is non-null, it must be a pointer previously returned by `crabby_avifAlloc` (or standard
/// C `malloc`/`calloc`/`realloc`) that has not yet been freed, and must not be used after this
/// call. Passing null is safe and is a no-op.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifFree(p: *mut c_void) {
    if !p.is_null() {
        // SAFETY: `p` is non-null and, by caller precondition, was allocated by the C allocator
        // (`crabby_avifAlloc`) and has not yet been freed.
        unsafe { libc::free(p) }
    }
}

pub const AVIF_ADD_IMAGE_FLAG_NONE: u32 = 0;
pub const AVIF_ADD_IMAGE_FLAG_FORCE_KEYFRAME: u32 = 1 << 0;
pub const AVIF_ADD_IMAGE_FLAG_SINGLE: u32 = 1 << 1;
pub type avifAddImageFlags = u32;

pub const AVIF_QUALITY_WORST: u32 = 0;
pub const AVIF_QUALITY_BEST: u32 = 100;
pub const AVIF_QUALITY_LOSSLESS: u32 = 100;
pub const AVIF_QUALITY_DEFAULT: i32 = -1;

pub const AVIF_QUANTIZER_WORST_QUALITY: u32 = 63;
pub const AVIF_QUANTIZER_BEST_QUALITY: u32 = 0;
pub const AVIF_QUANTIZER_LOSSLESS: u32 = 0;

pub const AVIF_SPEED_SLOWEST: u32 = 0;
pub const AVIF_SPEED_FASTEST: u32 = 10;
pub const AVIF_SPEED_DEFAULT: u32 = 6;

#[no_mangle]
pub extern "C" fn crabby_avifVersion() -> *const c_char {
    cstr_ptr!(b"0.1.0\0")
}

/// # Safety
/// If `outBuffer` is non-null, it must point to a writable `c_char` allocation of at least 256
/// bytes (which may be uninitialized prior to this call) that does not overlap internal allocations
/// and remains valid for writes during this call. Passing null is safe and is a no-op.
#[no_mangle]
pub unsafe extern "C" fn crabby_avifCodecVersions(outBuffer: *mut c_char) {
    if outBuffer.is_null() {
        return;
    }
    let versions = match CString::new(codec_versions()) {
        Ok(s) => s,
        Err(_) => return,
    };
    let bytes = versions.as_bytes_with_nul();
    if bytes.len() > 256 {
        return;
    }
    // SAFETY: `outBuffer` is non-null, `bytes.len() <= 256`, `bytes` is a freshly allocated local
    // `CString` so it cannot overlap `outBuffer`, and `copy_nonoverlapping` safely writes into
    // `outBuffer` even when the caller's C buffer is uninitialized (where constructing `&mut [u8]`
    // via `from_raw_parts_mut` would be UB).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), outBuffer, bytes.len());
    }
}

#[no_mangle]
pub extern "C" fn crabby_avifLibYUVVersion() -> c_uint {
    #[cfg(feature = "libyuv")]
    return libyuv_sys::bindings::LIBYUV_VERSION as _;
    #[cfg(not(feature = "libyuv"))]
    return 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_cargo_pkg_version() {
        let ptr = crabby_avifVersion();
        assert!(!ptr.is_null());
        // SAFETY: crabby_avifVersion() returns a non-null static NUL-terminated C string.
        let version = unsafe { CStr::from_ptr(ptr) }.to_str();
        assert!(matches!(version, Ok(v) if !v.is_empty()));
        if let Some(pkg_version) = option_env!("CARGO_PKG_VERSION") {
            assert_eq!(version, Ok(pkg_version));
        }
    }

    #[test]
    fn ffi_enum_wrappers_match_layout_and_reject_invalid() {
        use std::mem::{align_of, size_of};

        assert_eq!(size_of::<FfiAvifResult>(), size_of::<avifResult>());
        assert_eq!(align_of::<FfiAvifResult>(), align_of::<avifResult>());
        assert_eq!(size_of::<FfiCodecChoice>(), size_of::<avifCodecChoice>());
        assert_eq!(align_of::<FfiCodecChoice>(), align_of::<avifCodecChoice>());
        assert_eq!(size_of::<FfiPixelFormat>(), size_of::<PixelFormat>());
        assert_eq!(align_of::<FfiPixelFormat>(), align_of::<PixelFormat>());
        assert_eq!(size_of::<FfiDecoderSource>(), size_of::<Source>());
        assert_eq!(align_of::<FfiDecoderSource>(), align_of::<Source>());
        assert_eq!(size_of::<FfiRGBFormat>(), size_of::<rgb::Format>());
        assert_eq!(align_of::<FfiRGBFormat>(), align_of::<rgb::Format>());
        assert_eq!(size_of::<FfiYuvRange>(), size_of::<YuvRange>());
        assert_eq!(align_of::<FfiYuvRange>(), align_of::<YuvRange>());
        assert_eq!(size_of::<FfiColorPrimaries>(), size_of::<ColorPrimaries>());
        assert_eq!(
            align_of::<FfiColorPrimaries>(),
            align_of::<ColorPrimaries>()
        );
        assert_eq!(
            size_of::<FfiAndroidMediaCodecOutputColorFormat>(),
            size_of::<AndroidMediaCodecOutputColorFormat>()
        );
        assert_eq!(
            align_of::<FfiAndroidMediaCodecOutputColorFormat>(),
            align_of::<AndroidMediaCodecOutputColorFormat>()
        );

        assert!(avifResult::try_from(FfiAvifResult(0)) == Ok(avifResult::Ok));
        assert!(avifResult::try_from(FfiAvifResult(32)) == Ok(avifResult::InvalidToneMappedImage));
        assert!(avifResult::try_from(FfiAvifResult(33)).is_err());
        assert!(avifResult::try_from(FfiAvifResult(999_999)).is_err());
        assert!(avifResult::try_from(FfiAvifResult(u32::MAX)).is_err());

        assert!(PixelFormat::try_from(FfiPixelFormat(0)) == Ok(PixelFormat::None));
        assert!(PixelFormat::try_from(FfiPixelFormat(7)) == Ok(PixelFormat::AndroidNv21));
        assert!(PixelFormat::try_from(FfiPixelFormat(8)).is_err());
        assert!(PixelFormat::try_from(FfiPixelFormat(99_999)).is_err());

        assert!(rgb::Format::try_from(FfiRGBFormat(0)) == Ok(rgb::Format::Rgb));
        assert!(rgb::Format::try_from(FfiRGBFormat(10)) == Ok(rgb::Format::AGray));
        assert!(rgb::Format::try_from(FfiRGBFormat(11)).is_err());
        assert!(rgb::Format::try_from(FfiRGBFormat(123_456)).is_err());

        assert!(Source::try_from(FfiDecoderSource(0)) == Ok(Source::Auto));
        assert!(Source::try_from(FfiDecoderSource(3)) == Ok(Source::Thumbnail));
        assert!(Source::try_from(FfiDecoderSource(4)).is_err());

        assert!(avifCodecChoice::try_from(FfiCodecChoice(0)).is_ok());
        assert!(avifCodecChoice::try_from(FfiCodecChoice(8)).is_ok());
        assert!(avifCodecChoice::try_from(FfiCodecChoice(9)).is_err());

        assert!(YuvRange::try_from(FfiYuvRange(0)) == Ok(YuvRange::Limited));
        assert!(YuvRange::try_from(FfiYuvRange(1)) == Ok(YuvRange::Full));
        assert!(YuvRange::try_from(FfiYuvRange(2)).is_err());

        assert!(matches!(
            rgb::ChromaUpsampling::try_from(FfiChromaUpsampling(0)),
            Ok(rgb::ChromaUpsampling::Automatic)
        ));
        assert!(matches!(
            rgb::ChromaUpsampling::try_from(FfiChromaUpsampling(4)),
            Ok(rgb::ChromaUpsampling::Bilinear)
        ));
        assert!(rgb::ChromaUpsampling::try_from(FfiChromaUpsampling(5)).is_err());

        assert!(
            rgb::ChromaDownsampling::try_from(FfiChromaDownsampling(0))
                == Ok(rgb::ChromaDownsampling::Automatic)
        );
        assert!(
            rgb::ChromaDownsampling::try_from(FfiChromaDownsampling(4))
                == Ok(rgb::ChromaDownsampling::SharpYuv)
        );
        assert!(rgb::ChromaDownsampling::try_from(FfiChromaDownsampling(5)).is_err());

        assert!(matches!(
            ProgressiveState::try_from(FfiProgressiveState(0)),
            Ok(ProgressiveState::Unavailable)
        ));
        assert!(matches!(
            ProgressiveState::try_from(FfiProgressiveState(2)),
            Ok(ProgressiveState::Active)
        ));
        assert!(ProgressiveState::try_from(FfiProgressiveState(3)).is_err());

        assert_eq!(
            ChromaSamplePosition::from(FfiChromaSamplePosition(999)),
            ChromaSamplePosition::default()
        );
        assert_eq!(
            ColorPrimaries::from(FfiColorPrimaries(999)),
            ColorPrimaries::default()
        );
        assert_eq!(
            TransferCharacteristics::from(FfiTransferCharacteristics(999)),
            TransferCharacteristics::default()
        );
        assert_eq!(
            MatrixCoefficients::from(FfiMatrixCoefficients(999)),
            MatrixCoefficients::default()
        );
        assert_eq!(
            AndroidMediaCodecOutputColorFormat::from(FfiAndroidMediaCodecOutputColorFormat(999)),
            AndroidMediaCodecOutputColorFormat::default()
        );
        assert_eq!(
            FfiCompressionFormat::from(CompressionFormat::Avif),
            FfiCompressionFormat(CompressionFormat::Avif as c_uint)
        );

        // SAFETY: crabby_avifResultToString returns a static NUL-terminated C string.
        let unknown_res =
            unsafe { CStr::from_ptr(crabby_avifResultToString(FfiAvifResult(999_999))) };
        assert_eq!(unknown_res.to_str(), Ok("Unknown Error"));

        // SAFETY: crabby_avifPixelFormatToString returns a static NUL-terminated C string.
        let unknown_fmt =
            unsafe { CStr::from_ptr(crabby_avifPixelFormatToString(FfiPixelFormat(99_999))) };
        assert_eq!(unknown_fmt.to_str(), Ok("Unknown"));
    }
}
