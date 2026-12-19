#ifndef CRABBYAVIF_AVIF_H
#define CRABBYAVIF_AVIF_H

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ostream>
#include <new>

template <typename T>
using Box = T*;
namespace crabbyavif {
struct avifImage;
struct avifIO;

// Used to initialize avifROData/avifRWData on the stack.
#define AVIF_DATA_EMPTY { NULL, 0 }
}


namespace crabbyavif {

constexpr static const size_t CRABBY_AVIF_MAX_AV1_LAYER_COUNT = 4;

constexpr static const uint32_t CRABBY_AVIF_DEFAULT_IMAGE_SIZE_LIMIT = (16384 * 16384);

constexpr static const uint32_t CRABBY_AVIF_DEFAULT_IMAGE_DIMENSION_LIMIT = 32768;

constexpr static const uint32_t CRABBY_AVIF_DEFAULT_IMAGE_COUNT_LIMIT = ((12 * 3600) * 60);

constexpr static const int CRABBY_AVIF_TRUE = 1;

constexpr static const int CRABBY_AVIF_FALSE = 0;

constexpr static const uint32_t AVIF_STRICT_DISABLED = 0;

constexpr static const uint32_t AVIF_STRICT_PIXI_REQUIRED = (1 << 0);

constexpr static const uint32_t AVIF_STRICT_CLAP_VALID = (1 << 1);

constexpr static const uint32_t AVIF_STRICT_ALPHA_ISPE_REQUIRED = (1 << 2);

constexpr static const uint32_t AVIF_STRICT_EXIF_VALID = (1 << 3);

constexpr static const uint32_t AVIF_STRICT_MULTIPLE_ILOC_ENTRIES_FOR_SAME_ITEM_DISALLOWED = (1 << 4);

constexpr static const uint32_t AVIF_STRICT_HEVC_BRAND_REQUIRES_MOOV = (1 << 5);

constexpr static const uint32_t AVIF_STRICT_ESSENTIAL_TRANSFORMATIVE_PROPERTIES = (1 << 6);

constexpr static const uint32_t AVIF_STRICT_ENABLED = ((((((AVIF_STRICT_PIXI_REQUIRED | AVIF_STRICT_CLAP_VALID) | AVIF_STRICT_ALPHA_ISPE_REQUIRED) | AVIF_STRICT_EXIF_VALID) | AVIF_STRICT_MULTIPLE_ILOC_ENTRIES_FOR_SAME_ITEM_DISALLOWED) | AVIF_STRICT_HEVC_BRAND_REQUIRES_MOOV) | AVIF_STRICT_ESSENTIAL_TRANSFORMATIVE_PROPERTIES);

constexpr static const uint32_t AVIF_IMAGE_CONTENT_NONE = 0;

constexpr static const uint32_t AVIF_IMAGE_CONTENT_COLOR = (1 << 0);

/// Alpha only is not currently supported.
constexpr static const uint32_t AVIF_IMAGE_CONTENT_ALPHA = (1 << 1);

constexpr static const uint32_t AVIF_IMAGE_CONTENT_COLOR_AND_ALPHA = (AVIF_IMAGE_CONTENT_COLOR | AVIF_IMAGE_CONTENT_ALPHA);

constexpr static const uint32_t AVIF_IMAGE_CONTENT_GAIN_MAP = (1 << 2);

constexpr static const uint32_t AVIF_IMAGE_CONTENT_COLOR_AND_GAIN_MAP = (AVIF_IMAGE_CONTENT_COLOR | AVIF_IMAGE_CONTENT_GAIN_MAP);

constexpr static const uint32_t AVIF_IMAGE_CONTENT_ALL = (AVIF_IMAGE_CONTENT_COLOR_AND_ALPHA | AVIF_IMAGE_CONTENT_GAIN_MAP);

constexpr static const size_t CRABBY_AVIF_DIAGNOSTICS_ERROR_BUFFER_SIZE = 256;

constexpr static const size_t CRABBY_AVIF_PLANE_COUNT_YUV = 3;

constexpr static const int32_t CRABBY_AVIF_REPETITION_COUNT_INFINITE = -1;

constexpr static const int32_t CRABBY_AVIF_REPETITION_COUNT_UNKNOWN = -2;

constexpr static const uint32_t AVIF_TRANSFORM_NONE = 0;

constexpr static const uint32_t AVIF_TRANSFORM_PASP = (1 << 0);

constexpr static const uint32_t AVIF_TRANSFORM_CLAP = (1 << 1);

constexpr static const uint32_t AVIF_TRANSFORM_IROT = (1 << 2);

constexpr static const uint32_t AVIF_TRANSFORM_IMIR = (1 << 3);

constexpr static const uint16_t AVIF_COLOR_PRIMARIES_BT709 = 1;

constexpr static const uint16_t AVIF_COLOR_PRIMARIES_IEC61966_2_4 = 1;

constexpr static const uint16_t AVIF_COLOR_PRIMARIES_BT2100 = 9;

constexpr static const uint16_t AVIF_COLOR_PRIMARIES_DCI_P3 = 12;

constexpr static const uint16_t AVIF_TRANSFER_CHARACTERISTICS_SMPTE2084 = 16;

constexpr static const uint32_t AVIF_ADD_IMAGE_FLAG_NONE = 0;

constexpr static const uint32_t AVIF_ADD_IMAGE_FLAG_FORCE_KEYFRAME = (1 << 0);

constexpr static const uint32_t AVIF_ADD_IMAGE_FLAG_SINGLE = (1 << 1);

constexpr static const uint32_t AVIF_QUALITY_WORST = 0;

constexpr static const uint32_t AVIF_QUALITY_BEST = 100;

constexpr static const uint32_t AVIF_QUALITY_LOSSLESS = 100;

constexpr static const int32_t AVIF_QUALITY_DEFAULT = -1;

constexpr static const uint32_t AVIF_QUANTIZER_WORST_QUALITY = 63;

constexpr static const uint32_t AVIF_QUANTIZER_BEST_QUALITY = 0;

constexpr static const uint32_t AVIF_QUANTIZER_LOSSLESS = 0;

constexpr static const uint32_t AVIF_SPEED_SLOWEST = 0;

constexpr static const uint32_t AVIF_SPEED_FASTEST = 10;

constexpr static const uint32_t AVIF_SPEED_DEFAULT = 6;

enum AndroidMediaCodecOutputColorFormat : int32_t {
    ANDROID_MEDIA_CODEC_OUTPUT_COLOR_FORMAT_YUV420_FLEXIBLE = 2135033992,
    ANDROID_MEDIA_CODEC_OUTPUT_COLOR_FORMAT_P010 = 54,
};

enum avifChromaDownsampling {
    AVIF_CHROMA_DOWNSAMPLING_AUTOMATIC,
    AVIF_CHROMA_DOWNSAMPLING_FASTEST,
    AVIF_CHROMA_DOWNSAMPLING_BEST_QUALITY,
    AVIF_CHROMA_DOWNSAMPLING_AVERAGE,
    AVIF_CHROMA_DOWNSAMPLING_SHARP_YUV,
};

enum avifChromaSamplePosition {
    AVIF_CHROMA_SAMPLE_POSITION_UNKNOWN = 0,
    AVIF_CHROMA_SAMPLE_POSITION_VERTICAL = 1,
    AVIF_CHROMA_SAMPLE_POSITION_COLOCATED = 2,
    AVIF_CHROMA_SAMPLE_POSITION_RESERVED = 3,
};

enum avifChromaUpsampling {
    AVIF_CHROMA_UPSAMPLING_AUTOMATIC,
    AVIF_CHROMA_UPSAMPLING_FASTEST,
    AVIF_CHROMA_UPSAMPLING_BEST_QUALITY,
    AVIF_CHROMA_UPSAMPLING_NEAREST,
    AVIF_CHROMA_UPSAMPLING_BILINEAR,
};

enum avifColorPrimaries : uint16_t {
    AVIF_COLOR_PRIMARIES_UNKNOWN = 0,
    AVIF_COLOR_PRIMARIES_SRGB = 1,
    AVIF_COLOR_PRIMARIES_UNSPECIFIED = 2,
    AVIF_COLOR_PRIMARIES_BT470M = 4,
    AVIF_COLOR_PRIMARIES_BT470BG = 5,
    AVIF_COLOR_PRIMARIES_BT601 = 6,
    AVIF_COLOR_PRIMARIES_SMPTE240 = 7,
    AVIF_COLOR_PRIMARIES_GENERIC_FILM = 8,
    AVIF_COLOR_PRIMARIES_BT2020 = 9,
    AVIF_COLOR_PRIMARIES_XYZ = 10,
    AVIF_COLOR_PRIMARIES_SMPTE431 = 11,
    AVIF_COLOR_PRIMARIES_SMPTE432 = 12,
    AVIF_COLOR_PRIMARIES_EBU3213 = 22,
};

enum CompressionFormat {
    COMPRESSION_FORMAT_AVIF = 0,
    COMPRESSION_FORMAT_HEIC = 1,
    COMPRESSION_FORMAT_AVIF2 = 2,
    COMPRESSION_FORMAT_JPEG_XL = 3,
};

enum avifRGBFormat {
    AVIF_RGB_FORMAT_RGB,
    AVIF_RGB_FORMAT_RGBA,
    AVIF_RGB_FORMAT_ARGB,
    AVIF_RGB_FORMAT_BGR,
    AVIF_RGB_FORMAT_BGRA,
    AVIF_RGB_FORMAT_ABGR,
    AVIF_RGB_FORMAT_RGB565,
    AVIF_RGB_FORMAT_RGBA1010102,
    AVIF_RGB_FORMAT_GRAY,
    AVIF_RGB_FORMAT_GRAY_A,
    AVIF_RGB_FORMAT_A_GRAY,
};

enum avifMatrixCoefficients : uint16_t {
    AVIF_MATRIX_COEFFICIENTS_IDENTITY = 0,
    AVIF_MATRIX_COEFFICIENTS_BT709 = 1,
    AVIF_MATRIX_COEFFICIENTS_UNSPECIFIED = 2,
    AVIF_MATRIX_COEFFICIENTS_RESERVED = 3,
    AVIF_MATRIX_COEFFICIENTS_FCC = 4,
    AVIF_MATRIX_COEFFICIENTS_BT470BG = 5,
    AVIF_MATRIX_COEFFICIENTS_BT601 = 6,
    AVIF_MATRIX_COEFFICIENTS_SMPTE240 = 7,
    AVIF_MATRIX_COEFFICIENTS_YCGCO = 8,
    AVIF_MATRIX_COEFFICIENTS_BT2020_NCL = 9,
    AVIF_MATRIX_COEFFICIENTS_BT2020_CL = 10,
    AVIF_MATRIX_COEFFICIENTS_SMPTE2085 = 11,
    AVIF_MATRIX_COEFFICIENTS_CHROMA_DERIVED_NCL = 12,
    AVIF_MATRIX_COEFFICIENTS_CHROMA_DERIVED_CL = 13,
    AVIF_MATRIX_COEFFICIENTS_ICTCP = 14,
    AVIF_MATRIX_COEFFICIENTS_YCGCO_RE = 16,
    AVIF_MATRIX_COEFFICIENTS_YCGCO_RO = 17,
};

enum avifPixelFormat {
    AVIF_PIXEL_FORMAT_NONE = 0,
    AVIF_PIXEL_FORMAT_YUV444 = 1,
    AVIF_PIXEL_FORMAT_YUV422 = 2,
    AVIF_PIXEL_FORMAT_YUV420 = 3,
    AVIF_PIXEL_FORMAT_YUV400 = 4,
    AVIF_PIXEL_FORMAT_ANDROID_P010 = 5,
    AVIF_PIXEL_FORMAT_ANDROID_NV12 = 6,
    AVIF_PIXEL_FORMAT_ANDROID_NV21 = 7,
    AVIF_PIXEL_FORMAT_COUNT,
};

enum avifProgressiveState {
    AVIF_PROGRESSIVE_STATE_UNAVAILABLE = 0,
    AVIF_PROGRESSIVE_STATE_AVAILABLE = 1,
    AVIF_PROGRESSIVE_STATE_ACTIVE = 2,
};

enum avifDecoderSource {
    AVIF_DECODER_SOURCE_AUTO = 0,
    AVIF_DECODER_SOURCE_PRIMARY_ITEM = 1,
    AVIF_DECODER_SOURCE_TRACKS = 2,
    AVIF_DECODER_SOURCE_THUMBNAIL = 3,
};

enum avifTransferCharacteristics : uint16_t {
    AVIF_TRANSFER_CHARACTERISTICS_UNKNOWN = 0,
    AVIF_TRANSFER_CHARACTERISTICS_BT709 = 1,
    AVIF_TRANSFER_CHARACTERISTICS_UNSPECIFIED = 2,
    AVIF_TRANSFER_CHARACTERISTICS_RESERVED = 3,
    AVIF_TRANSFER_CHARACTERISTICS_BT470M = 4,
    AVIF_TRANSFER_CHARACTERISTICS_BT470BG = 5,
    AVIF_TRANSFER_CHARACTERISTICS_BT601 = 6,
    AVIF_TRANSFER_CHARACTERISTICS_SMPTE240 = 7,
    AVIF_TRANSFER_CHARACTERISTICS_LINEAR = 8,
    AVIF_TRANSFER_CHARACTERISTICS_LOG100 = 9,
    AVIF_TRANSFER_CHARACTERISTICS_LOG100_SQRT10 = 10,
    AVIF_TRANSFER_CHARACTERISTICS_IEC61966 = 11,
    AVIF_TRANSFER_CHARACTERISTICS_BT1361 = 12,
    AVIF_TRANSFER_CHARACTERISTICS_SRGB = 13,
    AVIF_TRANSFER_CHARACTERISTICS_BT2020_10BIT = 14,
    AVIF_TRANSFER_CHARACTERISTICS_BT2020_12BIT = 15,
    AVIF_TRANSFER_CHARACTERISTICS_PQ = 16,
    AVIF_TRANSFER_CHARACTERISTICS_SMPTE428 = 17,
    AVIF_TRANSFER_CHARACTERISTICS_HLG = 18,
};

enum avifRange {
    AVIF_RANGE_LIMITED = 0,
    AVIF_RANGE_FULL = 1,
};

enum avifChannelIndex {
    AVIF_CHAN_Y = 0,
    AVIF_CHAN_U = 1,
    AVIF_CHAN_V = 2,
    AVIF_CHAN_A = 3,
};

enum avifCodecChoice {
    AVIF_CODEC_CHOICE_AUTO = 0,
    AVIF_CODEC_CHOICE_AOM = 1,
    AVIF_CODEC_CHOICE_DAV1D = 2,
    AVIF_CODEC_CHOICE_LIBGAV1 = 3,
    AVIF_CODEC_CHOICE_RAV1E = 4,
    AVIF_CODEC_CHOICE_SVT = 5,
    AVIF_CODEC_CHOICE_AVM = 6,
    AVIF_CODEC_CHOICE_NATIVE = 7,
    AVIF_CODEC_CHOICE_ANDROID_MEDIA_CODEC = 8,
};

enum avifCodecFlag {
    AVIF_CODEC_FLAG_CAN_DECODE = (1 << 0),
    AVIF_CODEC_FLAG_CAN_ENCODE = (1 << 1),
};

enum avifHeaderFormat {
    AVIF_HEADER_DEFAULT = 0,
    AVIF_HEADER_MINI = 1,
    AVIF_HEADER_EXTENDED_PIXI = 2,
};

enum avifPlanesFlag {
    AVIF_PLANES_YUV = (1 << 0),
    AVIF_PLANES_A = (1 << 1),
    AVIF_PLANES_ALL = 255,
};

enum avifResult {
    AVIF_RESULT_OK = 0,
    AVIF_RESULT_UNKNOWN_ERROR = 1,
    AVIF_RESULT_INVALID_FTYP = 2,
    AVIF_RESULT_NO_CONTENT = 3,
    AVIF_RESULT_NO_YUV_FORMAT_SELECTED = 4,
    AVIF_RESULT_REFORMAT_FAILED = 5,
    AVIF_RESULT_UNSUPPORTED_DEPTH = 6,
    AVIF_RESULT_ENCODE_COLOR_FAILED = 7,
    AVIF_RESULT_ENCODE_ALPHA_FAILED = 8,
    AVIF_RESULT_BMFF_PARSE_FAILED = 9,
    AVIF_RESULT_MISSING_IMAGE_ITEM = 10,
    AVIF_RESULT_DECODE_COLOR_FAILED = 11,
    AVIF_RESULT_DECODE_ALPHA_FAILED = 12,
    AVIF_RESULT_COLOR_ALPHA_SIZE_MISMATCH = 13,
    AVIF_RESULT_ISPE_SIZE_MISMATCH = 14,
    AVIF_RESULT_NO_CODEC_AVAILABLE = 15,
    AVIF_RESULT_NO_IMAGES_REMAINING = 16,
    AVIF_RESULT_INVALID_EXIF_PAYLOAD = 17,
    AVIF_RESULT_INVALID_IMAGE_GRID = 18,
    AVIF_RESULT_INVALID_CODEC_SPECIFIC_OPTION = 19,
    AVIF_RESULT_TRUNCATED_DATA = 20,
    AVIF_RESULT_IO_NOT_SET = 21,
    AVIF_RESULT_IO_ERROR = 22,
    AVIF_RESULT_WAITING_ON_IO = 23,
    AVIF_RESULT_INVALID_ARGUMENT = 24,
    AVIF_RESULT_NOT_IMPLEMENTED = 25,
    AVIF_RESULT_OUT_OF_MEMORY = 26,
    AVIF_RESULT_CANNOT_CHANGE_SETTING = 27,
    AVIF_RESULT_INCOMPATIBLE_IMAGE = 28,
    AVIF_RESULT_INTERNAL_ERROR = 29,
    AVIF_RESULT_ENCODE_GAIN_MAP_FAILED = 30,
    AVIF_RESULT_DECODE_GAIN_MAP_FAILED = 31,
    AVIF_RESULT_INVALID_TONE_MAPPED_IMAGE = 32,
};

struct CodecSpecificOptions;

struct Decoder;

struct Encoder;

using avifBool = int;

using avifStrictFlags = uint32_t;

/// Read-write byte buffer used across the C API.
///
/// Safety invariant for Rust conversions (`TryFrom<&avifRWData>`): whenever `size > 0`, `data`
/// must be non-null and point to at least `size` initialized readable bytes (`size <= isize::MAX`).
struct avifRWData {
    uint8_t *data;
    size_t size;
};

struct ContentLightLevelInformation {
    uint16_t maxCLL;
    uint16_t maxPALL;
};

using avifContentLightLevelInformationBox = ContentLightLevelInformation;

using avifTransformFlags = uint32_t;

struct PixelAspectRatio {
    uint32_t hSpacing;
    uint32_t vSpacing;
};

using avifPixelAspectRatioBox = PixelAspectRatio;

struct avifCleanApertureBox {
    uint32_t widthN;
    uint32_t widthD;
    uint32_t heightN;
    uint32_t heightD;
    uint32_t horizOffN;
    uint32_t horizOffD;
    uint32_t vertOffN;
    uint32_t vertOffD;
};

struct avifImageRotation {
    uint8_t angle;
};

struct avifImageMirror {
    uint8_t axis;
};

struct Fraction {
    int32_t n;
    uint32_t d;
};

using avifSignedFraction = Fraction;

struct UFraction {
    uint32_t n;
    uint32_t d;
};

using avifUnsignedFraction = UFraction;

struct avifGainMap {
    avifImage *image;
    avifSignedFraction gainMapMin[3];
    avifSignedFraction gainMapMax[3];
    avifUnsignedFraction gainMapGamma[3];
    avifSignedFraction baseOffset[3];
    avifSignedFraction alternateOffset[3];
    avifUnsignedFraction baseHdrHeadroom;
    avifUnsignedFraction alternateHdrHeadroom;
    avifBool useBaseColorSpace;
    avifRWData altICC;
    avifColorPrimaries altColorPrimaries;
    avifTransferCharacteristics altTransferCharacteristics;
    avifMatrixCoefficients altMatrixCoefficients;
    avifRange altYUVRange;
    uint32_t altDepth;
    uint32_t altPlaneCount;
    avifContentLightLevelInformationBox altCLLI;
};

struct avifImage {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    avifPixelFormat yuvFormat;
    avifRange yuvRange;
    avifChromaSamplePosition yuvChromaSamplePosition;
    uint8_t *yuvPlanes[CRABBY_AVIF_PLANE_COUNT_YUV];
    uint32_t yuvRowBytes[CRABBY_AVIF_PLANE_COUNT_YUV];
    avifBool imageOwnsYUVPlanes;
    uint8_t *alphaPlane;
    uint32_t alphaRowBytes;
    avifBool imageOwnsAlphaPlane;
    avifBool alphaPremultiplied;
    avifRWData icc;
    avifColorPrimaries colorPrimaries;
    avifTransferCharacteristics transferCharacteristics;
    avifMatrixCoefficients matrixCoefficients;
    avifContentLightLevelInformationBox clli;
    avifTransformFlags transformFlags;
    avifPixelAspectRatioBox pasp;
    avifCleanApertureBox clap;
    avifImageRotation irot;
    avifImageMirror imir;
    avifRWData exif;
    avifRWData xmp;
    avifGainMap *gainMap;
};

struct avifImageTiming {
    uint64_t timescale;
    double pts;
    uint64_t ptsInTimescales;
    double duration;
    uint64_t durationInTimescales;
};

struct avifIOStats {
    size_t colorOBUSize;
    size_t alphaOBUSize;
};

struct avifDiagnostics {
    char error[CRABBY_AVIF_DIAGNOSTICS_ERROR_BUFFER_SIZE];
};

struct avifDecoderData {

};

using avifImageContentTypeFlags = uint32_t;

struct avifDecoder {
    avifCodecChoice codecChoice;
    int32_t maxThreads;
    avifDecoderSource requestedSource;
    avifBool allowProgressive;
    avifBool allowIncremental;
    avifBool ignoreExif;
    avifBool ignoreXMP;
    uint32_t imageSizeLimit;
    uint32_t imageDimensionLimit;
    uint32_t imageCountLimit;
    avifStrictFlags strictFlags;
    avifImage *image;
    int32_t imageIndex;
    int32_t imageCount;
    avifProgressiveState progressiveState;
    avifImageTiming imageTiming;
    uint64_t timescale;
    double duration;
    uint64_t durationInTimescales;
    int32_t repetitionCount;
    avifBool alphaPresent;
    avifIOStats ioStats;
    avifDiagnostics diag;
    avifDecoderData *data;
    avifImageContentTypeFlags imageContentToDecode;
    avifBool imageSequenceTrackPresent;
    AndroidMediaCodecOutputColorFormat androidMediaCodecOutputColorFormat;
    CompressionFormat compressionFormat;
    avifBool allowSampleTransform;
    /// Output param. Set by avifDecoderParse(). AVIF_TRUE if the parsed source can be decoded with
    /// the native AV1 decoder (AVIF_CODEC_CHOICE_NATIVE), AVIF_FALSE otherwise (or if the native
    /// AV1 decoder is not available).
    avifBool nativeDecodable;
    Box<Decoder> rust_decoder;
    avifImage image_object;
    avifGainMap gainmap_object;
    avifImage gainmap_image_object;
};

using avifIODestroyFunc = void(*)(avifIO *io);

struct avifROData {
    const uint8_t *data;
    size_t size;
};

using avifIOReadFunc = avifResult(*)(avifIO *io,
                                     uint32_t readFlags,
                                     uint64_t offset,
                                     size_t size,
                                     avifROData *out);

using avifIOWriteFunc = avifResult(*)(avifIO *io,
                                      uint32_t writeFlags,
                                      uint64_t offset,
                                      const uint8_t *data,
                                      size_t size);

struct avifIO {
    avifIODestroyFunc destroy;
    avifIOReadFunc read;
    avifIOWriteFunc write;
    uint64_t sizeHint;
    avifBool persistent;
    void *data;
};

struct CropRect {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
};

using avifCropRect = CropRect;

/// Options for crabby_avifDecoderNextImageWithOptions() and
/// crabby_avifDecoderNthImageWithOptions(). Zero-initialized options are the default options.
struct avifDecodeOptions {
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
    avifBool enableCropRect;
    avifCropRect cropRect;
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
    avifBool enableScaling;
    uint32_t scaledWidth;
    uint32_t scaledHeight;
};

struct Extent {
    uint64_t offset;
    size_t size;
};

using avifExtent = Extent;

struct IFraction {
    int32_t n;
    int32_t d;
};

struct avifScalingMode {
    IFraction horizontal;
    IFraction vertical;
};

using avifHeaderFormatFlags = int;

struct avifEncoder {
    avifCodecChoice codecChoice;
    int32_t maxThreads;
    int32_t speed;
    int32_t keyframeInterval;
    uint64_t timescale;
    int32_t repetitionCount;
    uint32_t extraLayerCount;
    int32_t quality;
    int32_t qualityAlpha;
    int32_t minQuantizer;
    int32_t maxQuantizer;
    int32_t minQuantizerAlpha;
    int32_t maxQuantizerAlpha;
    int32_t tileRowsLog2;
    int32_t tileColsLog2;
    avifBool autoTiling;
    avifScalingMode scalingMode;
    avifIOStats ioStats;
    avifDiagnostics diag;
    int32_t qualityGainMap;
    /// Used when encoding an image sequence. Specified in seconds since midnight, Jan. 1, 1970 UTC
    /// (the Unix epoch) If set to 0 (the default), now() is used.
    uint64_t creationTime;
    /// Used when encoding an image sequence. Specified in seconds since midnight, Jan. 1, 1970 UTC
    /// (the Unix epoch) If set to 0 (the default), now() is used.
    uint64_t modificationTime;
    avifHeaderFormatFlags headerFormat;
    Box<Encoder> rust_encoder;
    bool rust_encoder_initialized;
    Box<CodecSpecificOptions> codec_specific_options;
};

using avifAddImageFlags = uint32_t;

using avifPlanesFlags = uint32_t;

struct avifRGBImage {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    avifRGBFormat format;
    avifChromaUpsampling chromaUpsampling;
    avifChromaDownsampling chromaDownsampling;
    bool ignoreAlpha;
    bool alphaPremultiplied;
    bool isFloat;
    int32_t maxThreads;
    uint8_t *pixels;
    uint32_t rowBytes;
};

using avifCodecFlags = uint32_t;

struct avifPixelFormatInfo {
    avifBool monochrome;
    int chromaShiftX;
    int chromaShiftY;
};











extern "C" {

avifDecoder *crabby_avifDecoderCreate();

/// # Safety
/// - If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifDecoder` valid for exclusive access during this call.
/// - If `io` is non-null, it must point to a valid, initialized `avifIO` whose callbacks uphold the
///   C `avifIO` contract and that remains valid until `decoder` is destroyed or its IO is replaced.
/// - Passing null for `decoder` is safe and is a no-op. Passing null for `io` detaches and
///   destroys any previously configured IO on `decoder`.
void crabby_avifDecoderSetIO(avifDecoder *decoder, avifIO *io);

/// # Safety
/// - If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifDecoder` valid for exclusive access during this call.
/// - If `filename` is non-null, it must point to a valid, nul-terminated C string valid for reads
///   during this call.
/// - Passing null for `decoder` or `filename` safely returns `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderSetIOFile(avifDecoder *decoder, const char *filename);

/// # Safety
/// - If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifDecoder` valid for exclusive access during this call.
/// - If `data` is non-null and `size <= isize::MAX as usize`, `data` must point to at least `size`
///   initialized bytes that remain valid and unmodified until `decoder` is destroyed or its IO is
///   replaced.
/// - Passing null for `decoder` or `data` (or `size > isize::MAX as usize`) safely returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderSetIOMemory(avifDecoder *decoder, const uint8_t *data, size_t size);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderSetSource(avifDecoder *decoder, avifDecoderSource source);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call (and any configured memory/custom IO
/// on `decoder` must still satisfy its lifetime/callback invariants). Passing null safely returns
/// `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderParse(avifDecoder *decoder);

/// Same as crabby_avifDecoderNextImage() with the given options. NULL options are the default
/// options.
///
/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`. If `options` is non-null, it must be properly aligned and point
/// to a valid, initialized `avifDecodeOptions` valid for shared reads during this call.
avifResult crabby_avifDecoderNextImageWithOptions(avifDecoder *decoder,
                                                  const avifDecodeOptions *options);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderNextImage(avifDecoder *decoder);

/// Same as crabby_avifDecoderNthImage() with the given options. NULL options are the default
/// options.
///
/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`. If `options` is non-null, it must be properly aligned and point
/// to a valid, initialized `avifDecodeOptions` valid for shared reads during this call.
avifResult crabby_avifDecoderNthImageWithOptions(avifDecoder *decoder,
                                                 uint32_t frameIndex,
                                                 const avifDecodeOptions *options);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderNthImage(avifDecoder *decoder, uint32_t frameIndex);

/// # Safety
/// - If both `decoder` and `outTiming` are non-null:
///   - `decoder` must be properly aligned and point to a valid, initialized `avifDecoder` valid for
///     shared reads during this call.
///   - `outTiming` must be properly aligned and point to a valid, initialized `ImageTiming` valid
///     for exclusive writes during this call, without aliasing `decoder`.
/// - Passing null for either `decoder` or `outTiming` safely returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderNthImageTiming(const avifDecoder *decoder,
                                            uint32_t frameIndex,
                                            avifImageTiming *outTiming);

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
avifResult crabby_avifDecoderNthImageProperties(const avifDecoder *decoder,
                                                uint32_t frameIndex,
                                                avifImage *outProperties);

/// # Safety
/// If `decoder` is non-null, it must be a pointer previously returned by `crabby_avifDecoderCreate`
/// that has not yet been destroyed, and neither `decoder` nor any borrowed pointers into it (such
/// as `decoder->image`) may be accessed after this call. Passing null is safe and is a no-op.
void crabby_avifDecoderDestroy(avifDecoder *decoder);

/// # Safety
/// - If both `decoder` and `image` are non-null, they must be properly aligned, non-aliasing
///   pointers to valid, initialized `avifDecoder` and `avifImage` objects valid for exclusive
///   access during this call.
/// - Passing null for either `decoder` or `image` safely returns `avifResult::InvalidArgument`.
///
/// This function does not support decoding gainmaps.
avifResult crabby_avifDecoderRead(avifDecoder *decoder, avifImage *image);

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
avifResult crabby_avifDecoderReadMemory(avifDecoder *decoder,
                                        avifImage *image,
                                        const uint8_t *data,
                                        size_t size);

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
avifResult crabby_avifDecoderReadFile(avifDecoder *decoder, avifImage *image, const char *filename);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for shared reads during this call. Passing null safely returns `AVIF_FALSE`.
avifBool crabby_avifDecoderIsKeyframe(const avifDecoder *decoder, uint32_t frameIndex);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for shared reads during this call. Passing null safely returns `0`.
uint32_t crabby_avifDecoderNearestKeyframe(const avifDecoder *decoder, uint32_t frameIndex);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for shared reads during this call. Passing null safely returns `0`.
uint32_t crabby_avifDecoderDecodedRowCount(const avifDecoder *decoder);

/// # Safety
/// - If both `decoder` and `outExtent` are non-null:
///   - `decoder` must be properly aligned and point to a valid, initialized `avifDecoder` valid for
///     shared reads during this call.
///   - `outExtent` must be properly aligned and point to a valid, initialized `avifExtent` valid
///     for exclusive writes during this call, without aliasing `decoder`.
/// - Passing null for either `decoder` or `outExtent` safely returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderNthImageMaxExtent(const avifDecoder *decoder,
                                               uint32_t frameIndex,
                                               avifExtent *outExtent);

/// # Safety
/// - If `input` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifROData` valid for shared reads during this call.
/// - When `input.size > 0` and `input.data` is non-null (`input.size <= isize::MAX as usize`),
///   `input.data` must point to at least `input.size` initialized bytes valid for shared reads
///   during this call.
/// - Passing null for `input` (or an `avifROData` with `size == 0`, null `data`, or
///   `size > isize::MAX as usize`) safely returns `AVIF_FALSE`.
avifBool crabby_avifPeekCompatibleFileType(const avifROData *input);

/// # Safety
/// If `decoder` is non-null, it must be properly aligned and point to a valid, initialized
/// `avifDecoder` valid for exclusive access during this call. Passing null safely returns
/// `avifResult::InvalidArgument`.
avifResult crabby_avifDecoderReset(avifDecoder *decoder);

avifEncoder *crabby_avifEncoderCreate();

/// # Safety
/// If `encoder` is non-null, it must be a valid pointer obtained from
/// [`crabby_avifEncoderCreate`] that has not yet been destroyed.
void crabby_avifEncoderDestroy(avifEncoder *encoder);

/// # Safety
/// - If `encoder` is non-null, it must point to a valid, mutable [`avifEncoder`] for the duration
///   of this call, not aliased by any other reference.
/// - If `image` is non-null, it must point to a valid [`avifImage`] (including valid plane,
///   metadata, and optional `gainMap` buffers matching its fields) for the duration of this call.
/// - If `output` is non-null, it must point to a valid, mutable [`avifRWData`] (either zeroed /
///   default-initialized or previously managed by `crabby_avifRWData*`) not aliasing `encoder` or
///   `image`.
avifResult crabby_avifEncoderWrite(avifEncoder *encoder,
                                   const avifImage *image,
                                   avifRWData *output);

/// # Safety
/// - If `encoder` is non-null, it must point to a valid, mutable [`avifEncoder`] for the duration
///   of this call, not aliased by `image`.
/// - If `image` is non-null, it must point to a valid [`avifImage`] (including valid plane,
///   metadata, and optional `gainMap` buffers matching its fields) for the duration of this call.
avifResult crabby_avifEncoderAddImage(avifEncoder *encoder,
                                      const avifImage *image,
                                      uint64_t durationInTimescales,
                                      avifAddImageFlags addImageFlags);

/// # Safety
/// - If `encoder` is non-null, it must point to a valid, mutable [`avifEncoder`] for the duration
///   of this call.
/// - If `cellImages` is non-null and `gridCols * gridRows > 0`, `cellImages` must be properly
///   aligned and point to a contiguous array of `gridCols * gridRows` pointers, where every
///   non-null element points to a valid [`avifImage`] (including valid plane, metadata, and
///   optional `gainMap` buffers) for the duration of this call.
avifResult crabby_avifEncoderAddImageGrid(avifEncoder *encoder,
                                          uint32_t gridCols,
                                          uint32_t gridRows,
                                          const avifImage *const *cellImages,
                                          avifAddImageFlags addImageFlags);

/// Splits `image` into a grid of cells of `cellWidth` x `cellHeight` luma samples and adds it to
/// `encoder`. The result is the same as splitting `image` and passing the cells to
/// [`crabby_avifEncoderAddImageGrid`].
///
/// Each cell dimension is clamped to the corresponding image dimension. The number of columns is
/// `ceil(image->width / cellWidth)` and the number of rows is `ceil(image->height / cellHeight)`.
/// The right-most column and the bottom-most row hold the remaining samples. If there is a single
/// cell, `image` is encoded as a non-grid image.
///
/// - `cellWidth` and `cellHeight` must both be non-zero.
/// - If there is more than one cell, the cell dimensions must satisfy the MIAF grid constraints:
///   at least 64, `cellWidth` and `image->width` even for 4:2:0 and 4:2:2, `cellHeight` and
///   `image->height` even for 4:2:0, at most 256 columns and 256 rows. Otherwise
///   `AVIF_RESULT_INVALID_IMAGE_GRID` is returned.
/// - `image` is only borrowed for the duration of this call. No pixel data is copied, except for
///   the padding of the right-most and bottom-most cells.
/// - The ICC, Exif, XMP and transformative properties of `image` apply to the whole grid.
/// - If `image->gainMap` and `image->gainMap->image` are not null, the gain map image is split
///   into the same number of columns and rows, with cell dimensions proportional to the gain map
///   dimensions.
/// - `addImageFlags` has the same meaning as in [`crabby_avifEncoderAddImageGrid`].
///
/// # Safety
/// - If `encoder` is non-null, it must point to a valid, mutable [`avifEncoder`] for the duration
///   of this call, not aliased by `image`.
/// - If `image` is non-null, it must point to a valid [`avifImage`] (including valid plane,
///   metadata, and optional `gainMap` buffers matching its fields) for the duration of this call.
avifResult crabby_avifEncoderAddImageSplitGrid(avifEncoder *encoder,
                                               const avifImage *image,
                                               uint32_t cellWidth,
                                               uint32_t cellHeight,
                                               avifAddImageFlags addImageFlags);

/// # Safety
/// - If `encoder` is non-null, it must point to a valid, mutable [`avifEncoder`] for the duration
///   of this call.
/// - If `output` is non-null, it must point to a valid, mutable [`avifRWData`] (either zeroed /
///   default-initialized or previously managed by `crabby_avifRWData*`) not aliasing `encoder`.
avifResult crabby_avifEncoderFinish(avifEncoder *encoder, avifRWData *output);

/// # Safety
/// - If `encoder` is non-null, it must point to a valid, mutable [`avifEncoder`] for the duration
///   of this call.
/// - If `key` is non-null, it must point to a valid NUL-terminated C string valid for reads for
///   the duration of this call.
/// - If `value` is non-null, it must point to a valid NUL-terminated C string valid for reads for
///   the duration of this call.
avifResult crabby_avifEncoderSetCodecSpecificOption(avifEncoder *encoder,
                                                    const char *key,
                                                    const char *value);

avifGainMap *crabby_avifGainMapCreate();

/// # Safety
/// If `gainmap` is non-null, it must be a valid pointer obtained from
/// [`crabby_avifGainMapCreate`] that has not yet been destroyed, its `altICC`
/// field must be either empty/default or managed by `crabby_avifRWData*`, and
/// if `(*gainmap).image` is non-null, it must be a valid pointer obtained from
/// [`crabby_avifImageCreate`] or [`crabby_avifImageCreateEmpty`] that has not
/// yet been destroyed.
void crabby_avifGainMapDestroy(avifGainMap *gainmap);

avifImage *crabby_avifImageCreateEmpty();

avifImage *crabby_avifImageCreate(uint32_t width,
                                  uint32_t height,
                                  uint32_t depth,
                                  avifPixelFormat yuvFormat);

/// # Safety
/// - If `dstImage` is non-null, it must point to a valid, mutable
///   [`avifImage`] whose owned plane buffers (if `imageOwnsYUVPlanes` /
///   `imageOwnsAlphaPlane` are set) were allocated by `crabby_avifAlloc`,
///   whose `icc`, `exif`, and `xmp` fields are either empty/default or managed
///   by `crabby_avifRWData*`, and whose `gainMap` (if non-null) is owned by
///   `dstImage` and was allocated by [`crabby_avifGainMapCreate`].
/// - If `srcImage` is non-null, it must point to a valid [`avifImage`]
///   distinct from `dstImage` whose non-null plane, metadata, and `gainMap`
///   buffers are valid for reads matching its dimensions, row strides, and
///   metadata sizes.
avifResult crabby_avifImageCopy(avifImage *dstImage,
                                const avifImage *srcImage,
                                avifPlanesFlags planes);

/// # Safety
/// If `image` is non-null, it must point to a valid, mutable [`avifImage`] for the duration of
/// this call.
avifResult crabby_avifImageAllocatePlanes(avifImage *image, avifPlanesFlags planes);

/// # Safety
/// If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose owned plane
/// pointers (when `imageOwnsYUVPlanes` / `imageOwnsAlphaPlane` are set) are either null or were
/// allocated via `crabby_avifAlloc` and have not yet been freed.
void crabby_avifImageFreePlanes(avifImage *image, avifPlanesFlags planes);

/// # Safety
/// If `image` is non-null, it must be a valid pointer obtained from [`crabby_avifImageCreate`] or
/// [`crabby_avifImageCreateEmpty`] that has not yet been destroyed, with valid owned planes (from
/// `crabby_avifAlloc`), metadata (`crabby_avifRWData*`), and optional `gainMap` (from
/// [`crabby_avifGainMapCreate`]).
void crabby_avifImageDestroy(avifImage *image);

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
avifBool crabby_avifImageUsesU16(const avifImage *image);

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
avifBool crabby_avifImageIsOpaque(const avifImage *image);

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
uint8_t *crabby_avifImagePlane(const avifImage *image, int channel);

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
uint32_t crabby_avifImagePlaneRowBytes(const avifImage *image, int channel);

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
uint32_t crabby_avifImagePlaneWidth(const avifImage *image, int channel);

/// # Safety
/// If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
uint32_t crabby_avifImagePlaneHeight(const avifImage *image, int channel);

/// # Safety
/// - If `dstImage` is non-null, it must point to a valid, mutable [`avifImage`] distinct from
///   `srcImage`, whose owned plane buffers (if `imageOwnsYUVPlanes` / `imageOwnsAlphaPlane` are
///   set) were allocated via `crabby_avifAlloc`.
/// - If `srcImage` is non-null, it must point to a valid [`avifImage`] whose non-null plane
///   buffers are valid allocations covering `srcImage`'s dimensions and row strides.
/// - If `rect` is non-null, it must point to a valid [`avifCropRect`] for the duration of this
///   call.
avifResult crabby_avifImageSetViewRect(avifImage *dstImage,
                                       const avifImage *srcImage,
                                       const avifCropRect *rect);

/// Sets Exif metadata and extracts Exif orientation into `transformFlags`, `irot`, and `imir`
/// when the Exif payload is valid (leaving them unchanged if Exif is empty or invalid).
///
/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose `exif` field is
///   either empty/default or managed by `crabby_avifRWData*`.
/// - When `exifSize > 0`, `exif` (if non-null) must point to at least `exifSize` initialized bytes
///   valid for reads for the duration of this call (`exifSize <= isize::MAX`, and may alias
///   `image.exif.data`).
/// - When `exifSize == 0`, `exif` is not dereferenced (may be null) and any existing `exif` buffer
///   is freed. Passing null for `image`, or null for `exif` when `exifSize > 0`, returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifImageSetMetadataExif(avifImage *image, const uint8_t *exif, size_t exifSize);

/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose `xmp` field is
///   either empty/default or managed by `crabby_avifRWData*`.
/// - When `xmpSize > 0`, `xmp` (if non-null) must point to at least `xmpSize` initialized bytes
///   valid for reads for the duration of this call (`xmpSize <= isize::MAX`, and may alias
///   `image.xmp.data`).
/// - When `xmpSize == 0`, `xmp` is not dereferenced (may be null) and any existing `xmp` buffer is
///   freed. Passing null for `image`, or null for `xmp` when `xmpSize > 0`, returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifImageSetMetadataXMP(avifImage *image, const uint8_t *xmp, size_t xmpSize);

/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose `icc` field is
///   either empty/default or managed by `crabby_avifRWData*`.
/// - When `iccSize > 0`, `icc` (if non-null) must point to at least `iccSize` initialized bytes
///   valid for reads for the duration of this call (`iccSize <= isize::MAX`, and may alias
///   `image.icc.data`).
/// - When `iccSize == 0`, `icc` is not dereferenced (may be null) and any existing `icc` buffer is
///   freed. Passing null for `image`, or null for `icc` when `iccSize > 0`, returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifImageSetProfileICC(avifImage *image, const uint8_t *icc, size_t iccSize);

/// # Safety
/// - If `raw` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifRWData` valid for exclusive reads and writes during this call.
/// - Within `*raw`, `raw.data` must either be null (with `raw.size == 0`) or a pointer previously
///   allocated by `crabby_avifRWDataRealloc` / `crabby_avifRWDataSet` with length `raw.size` that
///   has not yet been freed.
/// - Passing null for `raw` is safe and returns `avifResult::InvalidArgument`.
avifResult crabby_avifRWDataRealloc(avifRWData *raw, size_t newSize);

/// # Safety
/// - If `raw` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifRWData` whose non-null `raw.data` was allocated by `crabby_avifRWDataRealloc` /
///   `crabby_avifRWDataSet` with length `raw.size`.
/// - When `size > 0`, `data` (if non-null) must point to at least `size` initialized bytes valid
///   for reads during this call (`size <= isize::MAX`, and may alias `raw.data`).
/// - When `size == 0`, `data` is not dereferenced (may be null) and any existing buffer in `raw`
///   is freed. Passing null for `raw`, or null for `data` when `size > 0`, returns
///   `avifResult::InvalidArgument`.
avifResult crabby_avifRWDataSet(avifRWData *raw, const uint8_t *data, size_t size);

/// # Safety
/// - If `raw` is non-null, it must be properly aligned and point to a valid, initialized
///   `avifRWData` whose non-null `raw.data` was allocated by `crabby_avifRWDataRealloc` /
///   `crabby_avifRWDataSet` with length `raw.size` and has not yet been freed.
/// - Passing null for `raw` (or an `avifRWData` with null `data`) is safe and is a no-op.
void crabby_avifRWDataFree(avifRWData *raw);

/// # Safety
/// If `io` is non-null, it must be a pointer previously returned by
/// `crabby_avifIOCreateMemoryReader` or `crabby_avifIOCreateFileReader` that has not yet been
/// destroyed, and must not be accessed after this call. Passing null is safe and is a no-op.
void cioDestroy(avifIO *io);

/// # Safety
/// - If `io` is non-null, it must point to a valid, initialized `avifIO` whose non-null `data`
///   field points to a valid `avifCIOWrapper` for exclusive access during this call.
/// - If `out` is non-null, it must point to a valid, initialized `avifROData` writable during this
///   call and non-aliasing with `io` and `io.data`.
/// - Passing null for `io` or `out` (or an `avifIO` with null `data`) safely returns
///   `avifResult::IoError`.
avifResult cioRead(avifIO *io, uint32_t _readFlags, uint64_t offset, size_t size, avifROData *out);

avifResult cioWrite(avifIO *_io,
                    uint32_t _writeFlags,
                    uint64_t _offset,
                    const uint8_t *_data,
                    size_t _size);

/// # Safety
/// - If `data` is non-null and `size <= isize::MAX as usize`, `data` must point to at least `size`
///   initialized bytes that remain valid and unmodified for shared reads until the returned
///   `avifIO` is destroyed (with `crabby_avifIODestroy` or by the decoder that owns it).
/// - Passing null for `data` or `size > isize::MAX as usize` safely returns null.
avifIO *crabby_avifIOCreateMemoryReader(const uint8_t *data, size_t size);

/// # Safety
/// If `filename` is non-null, it must point to a valid, nul-terminated C string valid for reads
/// during this call. Passing null (or invalid UTF-8 / a file that cannot be opened) safely returns
/// null.
avifIO *crabby_avifIOCreateFileReader(const char *filename);

/// # Safety
/// If `io` is non-null, it must point to a valid, initialized `avifIO` that has not yet been
/// destroyed and whose `destroy` callback (if any) upholds the C `avifIO` contract. `io` must not
/// be accessed after this call if it has a `destroy` callback. Passing null (or an `avifIO` with a
/// null `destroy` callback) is safe and is a no-op.
void crabby_avifIODestroy(avifIO *io);

/// # Safety
/// - If `rgb` is non-null, it must point to a valid, mutable [`avifRGBImage`] for the duration of
///   this call, not aliased by `image`.
/// - If `image` is non-null, it must point to a valid [`avifImage`] for the duration of this call.
void crabby_avifRGBImageSetDefaults(avifRGBImage *rgb, const avifImage *image);

/// # Safety
/// - If `image` is non-null, it must point to a valid [`avifImage`] whose non-null plane pointers
///   are valid for reads of `height * rowBytes` bytes for each active plane.
/// - If `rgb` is non-null, it must point to a valid [`avifRGBImage`] whose `pixels` buffer is
///   valid for writes of `height * rowBytes` bytes (and disjoint from `image`'s planes).
avifResult crabby_avifImageYUVToRGB(const avifImage *image, avifRGBImage *rgb);

/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose owned plane
///   buffers (when `imageOwnsYUVPlanes` / `imageOwnsAlphaPlane` are set) were allocated by
///   `crabby_avifAlloc`.
/// - If `rgb` is non-null, it must point to a valid [`avifRGBImage`] whose `pixels` buffer is
///   valid for reads of `height * rowBytes` bytes (and disjoint from `image`).
avifResult crabby_avifImageRGBToYUV(avifImage *image, const avifRGBImage *rgb);

/// # Safety
/// - If `image` is non-null, it must point to a valid, mutable [`avifImage`] whose active plane
///   buffers are valid for reads and writes of `plane_height * rowBytes` bytes for the duration of
///   this call.
/// - `_diag` is unused and may be null.
avifResult crabby_avifImageScale(avifImage *image,
                                 uint32_t dstWidth,
                                 uint32_t dstHeight,
                                 avifDiagnostics *_diag);

uint32_t crabby_avifRGBFormatChannelCount(avifRGBFormat format);

/// # Safety
/// If `rgb` is non-null, it must point to a valid [`avifRGBImage`] for the duration of this call.
uint32_t crabby_avifRGBImagePixelSize(avifRGBImage *rgb);

avifBool crabby_avifRGBFormatHasAlpha(avifRGBFormat format);

/// # Safety
/// If `rgb` is non-null, it must point to a valid, mutable [`avifRGBImage`] whose `pixels` field
/// is either null or a pointer previously allocated by `crabby_avifAlloc` /
/// [`crabby_avifRGBImageAllocatePixels`].
avifResult crabby_avifRGBImageAllocatePixels(avifRGBImage *rgb);

/// # Safety
/// If `rgb` is non-null, it must point to a valid, mutable [`avifRGBImage`] whose `pixels` field
/// is either null or a pointer previously allocated by `crabby_avifAlloc` /
/// [`crabby_avifRGBImageAllocatePixels`] that has not yet been freed.
void crabby_avifRGBImageFreePixels(avifRGBImage *rgb);

/// # Safety
/// If `name` is non-null, it must point to a valid, nul-terminated C string that remains valid for
/// reads for the duration of this call. Passing null is safe and returns `avifCodecChoice::Auto`.
avifCodecChoice crabby_avifCodecChoiceFromName(const char *name);

const char *crabby_avifCodecName(avifCodecChoice _choice, avifCodecFlags requiredFlags);

const char *crabby_avifPixelFormatToString(avifPixelFormat format);

const char *crabby_avifResultToString(avifResult res);

/// # Safety
/// - If both `cropRect` and `clap` are non-null:
///   - `clap` must be properly aligned and point to an initialized `avifCleanApertureBox` valid
///     for shared reads during this call.
///   - `cropRect` must be properly aligned and point to an initialized `avifCropRect` valid for
///     exclusive writes during this call, without aliasing `clap`.
/// - Passing null for either `cropRect` or `clap` is safe and returns `AVIF_FALSE`. `_diag` is
///   unused and may be null.
avifBool crabby_avifCropRectConvertCleanApertureBox(avifCropRect *cropRect,
                                                    const avifCleanApertureBox *clap,
                                                    uint32_t imageW,
                                                    uint32_t imageH,
                                                    avifPixelFormat yuvFormat,
                                                    avifDiagnostics *_diag);

/// # Safety
/// - If both `clap` and `cropRect` are non-null:
///   - `cropRect` must be properly aligned and point to an initialized `avifCropRect` valid for
///     shared reads during this call.
///   - `clap` must be properly aligned and point to an initialized `avifCleanApertureBox` valid
///     for exclusive writes during this call, without aliasing `cropRect`.
/// - Passing null for either `clap` or `cropRect` is safe and returns `AVIF_FALSE`. `_diag` is
///   unused and may be null.
avifBool crabby_avifCleanApertureBoxConvertCropRect(avifCleanApertureBox *clap,
                                                    const avifCropRect *cropRect,
                                                    uint32_t imageW,
                                                    uint32_t imageH,
                                                    avifPixelFormat yuvFormat,
                                                    avifDiagnostics *_diag);

/// # Safety
/// If `info` is non-null, it must be properly aligned and point to memory valid for
/// exclusive writes of `avifPixelFormatInfo` during this call (it need not be initialized).
/// Passing null is safe and is a no-op.
void crabby_avifGetPixelFormatInfo(avifPixelFormat format, avifPixelFormatInfo *info);

/// # Safety
/// If `diag` is non-null, it must be properly aligned and point to an initialized
/// `avifDiagnostics` valid for exclusive writes during this call. Passing null is safe and is a
/// no-op.
void crabby_avifDiagnosticsClearError(avifDiagnostics *diag);

/// # Safety
/// Allocates `size` zero-initialized bytes via the system allocator and returns a raw pointer that
/// must eventually be freed with `crabby_avifFree`. Returns null if `size == 0` or if allocation
/// fails. Safe for any `size` value; retained as `unsafe` because it performs raw FFI allocation
/// and existing C-API Rust callers invoke it inside `unsafe` blocks under `-Dwarnings`.
void *crabby_avifAlloc(size_t size);

/// # Safety
/// If `p` is non-null, it must be a pointer previously returned by `crabby_avifAlloc` (or standard
/// C `malloc`/`calloc`/`realloc`) that has not yet been freed, and must not be used after this
/// call. Passing null is safe and is a no-op.
void crabby_avifFree(void *p);

const char *crabby_avifVersion();

/// # Safety
/// If `outBuffer` is non-null, it must point to a writable `c_char` allocation of at least 256
/// bytes (which may be uninitialized prior to this call) that does not overlap internal allocations
/// and remains valid for writes during this call. Passing null is safe and is a no-op.
void crabby_avifCodecVersions(char *outBuffer);

unsigned int crabby_avifLibYUVVersion();

} // extern "C"

} // namespace crabbyavif

#endif // CRABBYAVIF_AVIF_H

#ifndef CRABBYAVIF_AVIF_CXX_H
#define CRABBYAVIF_AVIF_CXX_H

#include <memory>

namespace crabbyavif {

struct UniquePtrDeleter {
    void operator()(avifEncoder * encoder) const { crabby_avifEncoderDestroy(encoder); }
    void operator()(avifDecoder * decoder) const { crabby_avifDecoderDestroy(decoder); }
    void operator()(avifImage * image) const { crabby_avifImageDestroy(image); }
    void operator()(avifGainMap * gainMap) const { crabby_avifGainMapDestroy(gainMap); }
};

using EncoderPtr = std::unique_ptr<avifEncoder, UniquePtrDeleter>;
using DecoderPtr = std::unique_ptr<avifDecoder, UniquePtrDeleter>;
using ImagePtr = std::unique_ptr<avifImage, UniquePtrDeleter>;
using GainMapPtr = std::unique_ptr<avifGainMap, UniquePtrDeleter>;

} // namespace crabbyavif

#endif // CRABBYAVIF_AVIF_CXX_H
