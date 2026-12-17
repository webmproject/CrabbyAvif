/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <tuple>
#include <vector>

#include "avif/avif.h"
#include "gtest/gtest.h"
#include "testutil.h"

namespace avif {
namespace {

#if defined(ADDRESS_SANITIZER) || defined(MEMORY_SANITIZER) || \
    defined(THREAD_SANITIZER) || defined(HWADDRESS_SANITIZER)
#define CRABBYAVIF_SANITIZER_BUILD
#endif

// Used to pass the data folder path to the GoogleTest suites.
const char* data_path = nullptr;

TEST(ImageTest, Create) {
  ImagePtr image(avifImageCreateEmpty());
  EXPECT_NE(image, nullptr);
  image.reset(avifImageCreate(0, 0, 0, AVIF_PIXEL_FORMAT_NONE));
  EXPECT_NE(image, nullptr);
  image.reset(avifImageCreate(1, 1, /*depth=*/1, AVIF_PIXEL_FORMAT_NONE));
  EXPECT_NE(image, nullptr);
  image.reset(avifImageCreate(64, 64, /*depth=*/8, AVIF_PIXEL_FORMAT_NONE));
  EXPECT_NE(image, nullptr);
  image.reset(avifImageCreate(std::numeric_limits<uint32_t>::max(),
                              std::numeric_limits<uint32_t>::max(),
                              /*depth=*/16, AVIF_PIXEL_FORMAT_NONE));
  EXPECT_NE(image, nullptr);
  image.reset(avifImageCreate(64, 64, /*depth=*/17, AVIF_PIXEL_FORMAT_NONE));
  EXPECT_EQ(image, nullptr);
  image.reset(avifImageCreate(64, 64, /*depth=*/264, AVIF_PIXEL_FORMAT_NONE));
  EXPECT_EQ(image, nullptr);
}

TEST(ImageTest, GetPixelFormatInfoNoneZeroesInfo) {
  avifPixelFormatInfo info;
  info.monochrome = 99;
  info.chromaShiftX = 99;
  info.chromaShiftY = 99;
  avifGetPixelFormatInfo(AVIF_PIXEL_FORMAT_NONE, &info);
  EXPECT_EQ(info.monochrome, AVIF_FALSE);
  EXPECT_EQ(info.chromaShiftX, 0);
  EXPECT_EQ(info.chromaShiftY, 0);
}

void TestAllocation(uint32_t width, uint32_t height, uint32_t depth,
                    avifPixelFormat yuv_format, avifPlanesFlags planes,
                    bool expect_success) {
  ImagePtr image(avifImageCreateEmpty());
  ASSERT_NE(image, nullptr);
  image->width = width;
  image->height = height;
  image->depth = depth;
  image->yuvFormat = yuv_format;
  auto res = avifImageAllocatePlanes(image.get(), planes);
  if (expect_success) {
    ASSERT_EQ(res, AVIF_RESULT_OK);
    if (yuv_format != AVIF_PIXEL_FORMAT_NONE && (planes & AVIF_PLANES_YUV)) {
      EXPECT_NE(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
      if (yuv_format != AVIF_PIXEL_FORMAT_YUV400) {
        EXPECT_NE(image->yuvPlanes[AVIF_CHAN_U], nullptr);
        EXPECT_NE(image->yuvPlanes[AVIF_CHAN_V], nullptr);
      } else {
        EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], nullptr);
        EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_V], nullptr);
      }
    } else {
      EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
      EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], nullptr);
      EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_V], nullptr);
    }
    if (planes & AVIF_PLANES_A) {
      EXPECT_NE(image->alphaPlane, nullptr);
    } else {
      EXPECT_EQ(image->alphaPlane, nullptr);
    }
  } else {
    ASSERT_NE(res, AVIF_RESULT_OK);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], nullptr);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_V], nullptr);
    EXPECT_EQ(image->alphaPlane, nullptr);
  }
}

class ImageAllocationTest
    : public testing::TestWithParam<
          std::tuple<avifPixelFormat, avifPlanesFlag, /*depth=*/int>> {};

TEST_P(ImageAllocationTest, VariousCases) {
  const auto& param = GetParam();
  const auto yuv_format = std::get<0>(param);
  const auto planes = std::get<1>(param);
  const auto depth = std::get<2>(param);
  // Minimum valid image dimensions.
  TestAllocation(1, 1, depth, yuv_format, planes, true);
#if !defined(CRABBYAVIF_SANITIZER_BUILD)
  // Default decoder image dimension limit. This allocation is too large for
  // sanitizers.
  TestAllocation(CRABBY_AVIF_DEFAULT_IMAGE_DIMENSION_LIMIT,
                 CRABBY_AVIF_DEFAULT_IMAGE_DIMENSION_LIMIT, depth, yuv_format,
                 planes, true);
#endif
  // Invalid (too large).
  TestAllocation(std::numeric_limits<uint32_t>::max(),
                 std::numeric_limits<uint32_t>::max(), depth, yuv_format,
                 planes, false);
  if (depth > 8) {
    TestAllocation(std::numeric_limits<uint32_t>::max(), 1, depth, yuv_format,
                   planes, false);
  }
}

INSTANTIATE_TEST_SUITE_P(
    All, ImageAllocationTest,
    testing::Combine(
        testing::Values(AVIF_PIXEL_FORMAT_NONE, AVIF_PIXEL_FORMAT_YUV444,
                        AVIF_PIXEL_FORMAT_YUV422, AVIF_PIXEL_FORMAT_YUV420,
                        AVIF_PIXEL_FORMAT_YUV400),
        testing::Values(AVIF_PLANES_YUV, AVIF_PLANES_A, AVIF_PLANES_ALL),
        testing::Values(8, 10, 12)));

void TestEncoding(uint32_t width, uint32_t height, uint32_t depth,
                  avifResult expected_result) {
  ImagePtr image(avifImageCreateEmpty());
  ASSERT_NE(image, nullptr);
  image->width = width;
  image->height = height;
  image->depth = depth;
  image->yuvFormat = AVIF_PIXEL_FORMAT_YUV444;

  // This is a fairly high number of bytes that can safely be allocated in this
  // test. The goal is to have something to give to libavif but libavif should
  // return an error before attempting to read all of it, so it does not matter
  // if there are fewer bytes than the provided image dimensions.
  static constexpr uint64_t kMaxAlloc = 1073741824;
  uint32_t row_bytes;
  size_t num_allocated_bytes;
  if (static_cast<uint64_t>(image->width) * image->height >
      kMaxAlloc / (avifImageUsesU16(image.get()) ? 2 : 1)) {
    row_bytes = 1024;  // Does not matter much.
    num_allocated_bytes = kMaxAlloc;
  } else {
    row_bytes = image->width * (avifImageUsesU16(image.get()) ? 2 : 1);
    num_allocated_bytes = row_bytes * image->height;
  }

  // Initialize pixels as 16b values to make sure values are valid for 10
  // and 12-bit depths. The array will be cast to uint8_t for 8-bit depth.
  std::vector<uint16_t> pixels(
      std::max(1lu, num_allocated_bytes / sizeof(uint16_t)), 400);
  uint8_t* bytes = reinterpret_cast<uint8_t*>(pixels.data());
  // Avoid avifImageAllocatePlanes() to exercise the checks at encoding.
  image->imageOwnsYUVPlanes = AVIF_FALSE;
  image->imageOwnsAlphaPlane = AVIF_FALSE;
  image->yuvRowBytes[AVIF_CHAN_Y] = row_bytes;
  image->yuvPlanes[AVIF_CHAN_Y] = bytes;
  image->yuvRowBytes[AVIF_CHAN_U] = row_bytes;
  image->yuvPlanes[AVIF_CHAN_U] = bytes;
  image->yuvRowBytes[AVIF_CHAN_V] = row_bytes;
  image->yuvPlanes[AVIF_CHAN_V] = bytes;
  image->alphaRowBytes = row_bytes;
  image->alphaPlane = bytes;

  // Try to encode.
  EncoderPtr encoder(avifEncoderCreate());
  ASSERT_NE(encoder, nullptr);
  encoder->speed = 10;
  AvifRwData encoded_avif;
  ASSERT_EQ(avifEncoderWrite(encoder.get(), image.get(), &encoded_avif),
            expected_result);
}

TEST(EncodingTest, VariousCases) {
  TestEncoding(1, 1, 8, AVIF_RESULT_OK);
  TestEncoding(101, 102, 8, AVIF_RESULT_OK);
#if !defined(CRABBYAVIF_SANITIZER_BUILD)
  // This allocation is too large for sanitizers.
  TestEncoding(CRABBY_AVIF_DEFAULT_IMAGE_DIMENSION_LIMIT / 2,
               CRABBY_AVIF_DEFAULT_IMAGE_DIMENSION_LIMIT / 2, 8,
               AVIF_RESULT_OK);
#endif
}

TEST(ImageTest, MetadataFunctions) {
  // Fill data with some values.
  constexpr int kSize = 10;
  std::vector<uint8_t> data;
  data.reserve(kSize);
  for (int i = 0; i < kSize; ++i) {
    data.push_back(i * 2);
  }

  ImagePtr image(avifImageCreateEmpty());
  ASSERT_NE(image, nullptr);

  auto test_metadata = [&](const avifRWData& metadata, auto set_metadata) {
    EXPECT_EQ(set_metadata(nullptr, nullptr, 0), AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(set_metadata(nullptr, data.data(), kSize),
              AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(set_metadata(image.get(), nullptr, kSize),
              AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(set_metadata(image.get(), nullptr, 0), AVIF_RESULT_OK);
    EXPECT_EQ(metadata.data, nullptr);
    EXPECT_EQ(metadata.size, 0);
    EXPECT_EQ(set_metadata(image.get(), data.data(), 0), AVIF_RESULT_OK);
    EXPECT_EQ(metadata.data, nullptr);
    EXPECT_EQ(metadata.size, 0);
    EXPECT_EQ(set_metadata(image.get(), data.data(), kSize), AVIF_RESULT_OK);
    EXPECT_NE(metadata.data, nullptr);
    EXPECT_NE(metadata.data, data.data());
    ASSERT_EQ(metadata.size, kSize);
    EXPECT_EQ(memcmp(metadata.data, data.data(), kSize), 0);

    // Invalid (nullptr, non-zero) must leave existing metadata intact.
    EXPECT_EQ(set_metadata(image.get(), nullptr, kSize),
              AVIF_RESULT_INVALID_ARGUMENT);
    ASSERT_EQ(metadata.size, kSize);
    EXPECT_EQ(memcmp(metadata.data, data.data(), kSize), 0);

    // Clearing previously set metadata with (nullptr, 0).
    EXPECT_EQ(set_metadata(image.get(), nullptr, 0), AVIF_RESULT_OK);
    EXPECT_EQ(metadata.data, nullptr);
    EXPECT_EQ(metadata.size, 0);

    // Re-attach, then clear with (non-null, 0).
    EXPECT_EQ(set_metadata(image.get(), data.data(), kSize), AVIF_RESULT_OK);
    ASSERT_EQ(metadata.size, kSize);
    EXPECT_EQ(set_metadata(image.get(), data.data(), 0), AVIF_RESULT_OK);
    EXPECT_EQ(metadata.data, nullptr);
    EXPECT_EQ(metadata.size, 0);
  };

  test_metadata(image->exif,
                [](avifImage* img, const uint8_t* ptr, size_t size) {
                  return avifImageSetMetadataExif(img, ptr, size);
                });
  test_metadata(image->icc,
                [](avifImage* img, const uint8_t* ptr, size_t size) {
                  return avifImageSetProfileICC(img, ptr, size);
                });
  test_metadata(image->xmp,
                [](avifImage* img, const uint8_t* ptr, size_t size) {
                  return avifImageSetMetadataXMP(img, ptr, size);
                });
}

TEST(ImageTest, SetMetadataExifOrientation) {
  auto make_exif_le = [](uint16_t tag, uint8_t orientation) {
    return std::vector<uint8_t>{
        'I',
        'I',
        42,
        0,  // Little-endian TIFF header
        8,
        0,
        0,
        0,  // Offset to 0th IFD
        1,
        0,  // Number of directory entries
        static_cast<uint8_t>(tag & 0xff),
        static_cast<uint8_t>(tag >> 8),
        3,
        0,  // Type: SHORT
        1,
        0,
        0,
        0,  // Count: 1
        orientation,
        0,
        0,
        0,  // Value
        0,
        0,
        0,
        0,  // Offset to next IFD
    };
  };
  auto make_exif_be = [](uint8_t orientation) {
    return std::vector<uint8_t>{
        'M',  'M',         0, 42,  // Big-endian TIFF header
        0,    0,           0, 8,   // Offset to 0th IFD
        0,    1,                   // Number of directory entries
        0x01, 0x12,                // Tag: Orientation
        0,    3,                   // Type: SHORT
        0,    0,           0, 1,   // Count: 1
        0,    orientation, 0, 0,   // Value
        0,    0,           0, 0,   // Offset to next IFD
    };
  };

  struct Case {
    uint8_t orientation;
    avifTransformFlags expected_flags;
    uint8_t expected_irot;
    uint8_t expected_imir;
  };
  const Case kCases[] = {
      {1, AVIF_TRANSFORM_NONE, 0, 0},
      {2, AVIF_TRANSFORM_IMIR, 0, 1},
      {3, AVIF_TRANSFORM_IROT, 2, 0},
      {4, AVIF_TRANSFORM_IMIR, 0, 0},
      {5, AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR, 1, 0},
      {6, AVIF_TRANSFORM_IROT, 3, 0},
      {7, AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR, 3, 0},
      {8, AVIF_TRANSFORM_IROT, 1, 0},
  };

  ImagePtr image(avifImageCreateEmpty());
  ASSERT_NE(image, nullptr);
  // Non-orientation transform flags must be preserved.
  const avifTransformFlags kOtherFlags =
      AVIF_TRANSFORM_PASP | AVIF_TRANSFORM_CLAP;

  for (const Case& c : kCases) {
    for (bool big_endian : {false, true}) {
      image->transformFlags =
          kOtherFlags | AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR;
      image->irot.angle = 3;
      image->imir.axis = 1;
      const std::vector<uint8_t> exif =
          big_endian ? make_exif_be(c.orientation)
                     : make_exif_le(0x0112, c.orientation);
      ASSERT_EQ(avifImageSetMetadataExif(image.get(), exif.data(), exif.size()),
                AVIF_RESULT_OK);
      EXPECT_EQ(image->transformFlags, kOtherFlags | c.expected_flags)
          << "orientation=" << static_cast<int>(c.orientation)
          << " big_endian=" << big_endian;
      EXPECT_EQ(image->irot.angle, c.expected_irot);
      EXPECT_EQ(image->imir.axis, c.expected_imir);
    }
  }

  // Valid Exif without an orientation tag resets IROT/IMIR while preserving
  // other transform flags.
  const std::vector<uint8_t> exif_no_orientation = make_exif_le(0x0100, 1);
  image->transformFlags =
      kOtherFlags | AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR;
  image->irot.angle = 2;
  image->imir.axis = 1;
  ASSERT_EQ(avifImageSetMetadataExif(image.get(), exif_no_orientation.data(),
                                     exif_no_orientation.size()),
            AVIF_RESULT_OK);
  EXPECT_EQ(image->transformFlags, kOtherFlags);
  EXPECT_EQ(image->irot.angle, 0u);
  EXPECT_EQ(image->imir.axis, 0u);

  // Set orientation 5, then verify invalid and empty Exif leave irot/imir
  // untouched (matching libavif).
  const std::vector<uint8_t> exif_orient_5 = make_exif_le(0x0112, 5);
  ASSERT_EQ(avifImageSetMetadataExif(image.get(), exif_orient_5.data(),
                                     exif_orient_5.size()),
            AVIF_RESULT_OK);
  EXPECT_EQ(image->transformFlags,
            kOtherFlags | AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR);
  EXPECT_EQ(image->irot.angle, 1u);
  EXPECT_EQ(image->imir.axis, 0u);

  const uint8_t kInvalidExif[] = {1, 2, 3, 4};
  ASSERT_EQ(
      avifImageSetMetadataExif(image.get(), kInvalidExif, sizeof(kInvalidExif)),
      AVIF_RESULT_OK);
  EXPECT_EQ(image->exif.size, sizeof(kInvalidExif));
  EXPECT_EQ(image->transformFlags,
            kOtherFlags | AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR);
  EXPECT_EQ(image->irot.angle, 1u);
  EXPECT_EQ(image->imir.axis, 0u);

  ASSERT_EQ(avifImageSetMetadataExif(image.get(), nullptr, 0), AVIF_RESULT_OK);
  EXPECT_EQ(image->exif.data, nullptr);
  EXPECT_EQ(image->exif.size, 0u);
  EXPECT_EQ(image->transformFlags,
            kOtherFlags | AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR);
  EXPECT_EQ(image->irot.angle, 1u);
  EXPECT_EQ(image->imir.axis, 0u);

  // Valid Exif with a non-zero TIFF header offset ("Exif\0\0" prefix).
  std::vector<uint8_t> exif_with_prefix = {'E', 'x', 'i', 'f', 0, 0};
  const std::vector<uint8_t> exif_orient_6 = make_exif_le(0x0112, 6);
  exif_with_prefix.insert(exif_with_prefix.end(), exif_orient_6.begin(),
                          exif_orient_6.end());
  ASSERT_EQ(avifImageSetMetadataExif(image.get(), exif_with_prefix.data(),
                                     exif_with_prefix.size()),
            AVIF_RESULT_OK);
  EXPECT_EQ(image->transformFlags, kOtherFlags | AVIF_TRANSFORM_IROT);
  EXPECT_EQ(image->irot.angle, 3u);
  EXPECT_EQ(image->imir.axis, 0u);

  // Reserved or out-of-range 16-bit orientation values (0, 9, and 0x0102)
  // must reset IROT/IMIR while preserving other transform flags.
  for (uint16_t invalid_orient : {uint16_t{0}, uint16_t{9}, uint16_t{0x0102}}) {
    image->transformFlags =
        kOtherFlags | AVIF_TRANSFORM_IROT | AVIF_TRANSFORM_IMIR;
    image->irot.angle = 2;
    image->imir.axis = 1;
    std::vector<uint8_t> exif = make_exif_le(0x0112, 0);
    exif[18] = static_cast<uint8_t>(invalid_orient & 0xff);
    exif[19] = static_cast<uint8_t>(invalid_orient >> 8);
    ASSERT_EQ(avifImageSetMetadataExif(image.get(), exif.data(), exif.size()),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->transformFlags, kOtherFlags);
    EXPECT_EQ(image->irot.angle, 0u);
    EXPECT_EQ(image->imir.axis, 0u);
  }
}

TEST(RWDataTest, Set) {
  AvifRwData rw_data;
  const uint8_t data[] = {1, 2, 3, 4, 5};
  ASSERT_EQ(avifRWDataSet(&rw_data, data, sizeof(data)), AVIF_RESULT_OK);
  ASSERT_EQ(rw_data.size, sizeof(data));
  EXPECT_NE(rw_data.data, data);
  EXPECT_EQ(memcmp(rw_data.data, data, sizeof(data)), 0);

  // Overwrite with smaller, larger and same sized data.
  for (const std::vector<uint8_t>& new_data :
       {std::vector<uint8_t>{6, 7}, std::vector<uint8_t>(100, 8),
        std::vector<uint8_t>(100, 9)}) {
    ASSERT_EQ(avifRWDataSet(&rw_data, new_data.data(), new_data.size()),
              AVIF_RESULT_OK);
    ASSERT_EQ(rw_data.size, new_data.size());
    EXPECT_EQ(memcmp(rw_data.data, new_data.data(), new_data.size()), 0);
  }

  avifRWDataFree(&rw_data);
  EXPECT_EQ(rw_data.data, nullptr);
  EXPECT_EQ(rw_data.size, 0u);
}

TEST(RWDataTest, SetFromOwnBuffer) {
  AvifRwData rw_data;
  std::vector<uint8_t> data(16);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i);
  ASSERT_EQ(avifRWDataSet(&rw_data, data.data(), data.size()), AVIF_RESULT_OK);

  // The source points into the buffer that is being replaced.
  ASSERT_EQ(avifRWDataSet(&rw_data, rw_data.data + 4, 8), AVIF_RESULT_OK);
  ASSERT_EQ(rw_data.size, 8u);
  EXPECT_EQ(memcmp(rw_data.data, data.data() + 4, 8), 0);

  // Same size as the existing buffer.
  ASSERT_EQ(avifRWDataSet(&rw_data, rw_data.data, rw_data.size),
            AVIF_RESULT_OK);
  ASSERT_EQ(rw_data.size, 8u);
  EXPECT_EQ(memcmp(rw_data.data, data.data() + 4, 8), 0);
}

TEST(RWDataTest, SetEmpty) {
  AvifRwData rw_data;
  const uint8_t data[] = {1, 2, 3};
  ASSERT_EQ(avifRWDataSet(&rw_data, data, sizeof(data)), AVIF_RESULT_OK);
  ASSERT_EQ(avifRWDataSet(&rw_data, nullptr, 0), AVIF_RESULT_OK);
  EXPECT_EQ(rw_data.data, nullptr);
  EXPECT_EQ(rw_data.size, 0u);
  // The AvifRwData destructor frees rw_data again, which must be a no-op.
}

TEST(RWDataTest, Realloc) {
  AvifRwData rw_data;
  const uint8_t data[] = {1, 2, 3};
  ASSERT_EQ(avifRWDataSet(&rw_data, data, sizeof(data)), AVIF_RESULT_OK);
  ASSERT_EQ(avifRWDataRealloc(&rw_data, 6), AVIF_RESULT_OK);
  ASSERT_EQ(rw_data.size, 6u);
  const uint8_t expected_grown[] = {1, 2, 3, 0, 0, 0};
  EXPECT_EQ(memcmp(rw_data.data, expected_grown, sizeof(expected_grown)), 0);
  ASSERT_EQ(avifRWDataRealloc(&rw_data, 2), AVIF_RESULT_OK);
  ASSERT_EQ(rw_data.size, 2u);
  EXPECT_EQ(memcmp(rw_data.data, data, 2), 0);
  ASSERT_EQ(avifRWDataRealloc(&rw_data, 0), AVIF_RESULT_OK);
  EXPECT_EQ(rw_data.data, nullptr);
  EXPECT_EQ(rw_data.size, 0u);
}

TEST(ImageTest, CopyViewRectAtRightEdge) {
  for (uint32_t depth : {8, 10}) {
    SCOPED_TRACE(depth);
    ImagePtr src(avifImageCreate(4, 4, depth, AVIF_PIXEL_FORMAT_YUV444));
    ASSERT_NE(src, nullptr);
    ASSERT_EQ(avifImageAllocatePlanes(src.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    const size_t pixel_size = avifImageUsesU16(src.get()) ? 2 : 1;
    for (int plane = AVIF_CHAN_Y; plane <= AVIF_CHAN_A; ++plane) {
      uint8_t* row = avifImagePlane(src.get(), plane);
      ASSERT_NE(row, nullptr);
      const uint32_t row_bytes = avifImagePlaneRowBytes(src.get(), plane);
      for (uint32_t y = 0; y < 4; ++y, row += row_bytes) {
        for (uint32_t i = 0; i < 4 * pixel_size; ++i) {
          row[i] = static_cast<uint8_t>(plane * 64 + y * 16 + i);
        }
      }
    }
    // A view whose rows end at the last column of the source planes. Copying
    // it must only touch pointers within the source planes.
    ImagePtr view(avifImageCreateEmpty());
    ASSERT_NE(view, nullptr);
    const avifCropRect rect = {/*x=*/2, /*y=*/0, /*width=*/2, /*height=*/4};
    ASSERT_EQ(avifImageSetViewRect(view.get(), src.get(), &rect),
              AVIF_RESULT_OK);
    ImagePtr dst(avifImageCreateEmpty());
    ASSERT_NE(dst, nullptr);
    ASSERT_EQ(avifImageCopy(dst.get(), view.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    EXPECT_EQ(dst->width, 2u);
    EXPECT_EQ(dst->height, 4u);
    for (int plane = AVIF_CHAN_Y; plane <= AVIF_CHAN_A; ++plane) {
      const uint8_t* row = avifImagePlane(dst.get(), plane);
      ASSERT_NE(row, nullptr);
      const uint32_t row_bytes = avifImagePlaneRowBytes(dst.get(), plane);
      for (uint32_t y = 0; y < 4; ++y, row += row_bytes) {
        for (uint32_t i = 0; i < 2 * pixel_size; ++i) {
          EXPECT_EQ(row[i], static_cast<uint8_t>(plane * 64 + y * 16 +
                                                 2 * pixel_size + i));
        }
      }
    }
  }
}

TEST(ImageTest, CopyToItself) {
  ImagePtr image = testutil::CreateImage(/*width=*/4, /*height=*/4, /*depth=*/8,
                                         AVIF_PIXEL_FORMAT_YUV420,
                                         AVIF_PLANES_ALL, AVIF_RANGE_FULL);
  ASSERT_NE(image, nullptr);
  testutil::FillImageGradient(image.get(), /*offset=*/0);
  ImagePtr expected(avifImageCreateEmpty());
  ASSERT_NE(expected, nullptr);
  ASSERT_EQ(avifImageCopy(expected.get(), image.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);

  // An image cannot be copied to itself or be a view of itself.
  EXPECT_EQ(avifImageCopy(image.get(), image.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_INVALID_ARGUMENT);
  const avifCropRect rect = {/*x=*/0, /*y=*/0, /*width=*/2, /*height=*/2};
  EXPECT_EQ(avifImageSetViewRect(image.get(), image.get(), &rect),
            AVIF_RESULT_INVALID_ARGUMENT);
  // The image must be left untouched.
  EXPECT_TRUE(
      testutil::AreImagesEqual(*image, *expected, /*ignore_alpha=*/false));
}

TEST(ImageTest, IsOpaque) {
  for (uint32_t depth : {8, 10, 12, 16}) {
    SCOPED_TRACE(depth);
    // Odd dimensions to make sure the padding of the planes is not checked.
    ImagePtr image = testutil::CreateImage(
        /*width=*/3, /*height=*/3, depth, AVIF_PIXEL_FORMAT_YUV444,
        AVIF_PLANES_YUV, AVIF_RANGE_FULL);
    ASSERT_NE(image, nullptr);
    EXPECT_TRUE(avifImageIsOpaque(image.get()));

    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_A),
              AVIF_RESULT_OK);
    const uint32_t opaque_value = (1u << depth) - 1u;
    auto set_alpha = [&](uint32_t x, uint32_t y, uint32_t value) {
      uint8_t* row = image->alphaPlane + y * image->alphaRowBytes;
      if (avifImageUsesU16(image.get())) {
        reinterpret_cast<uint16_t*>(row)[x] = static_cast<uint16_t>(value);
      } else {
        row[x] = static_cast<uint8_t>(value);
      }
    };
    for (uint32_t y = 0; y < image->height; ++y) {
      for (uint32_t x = 0; x < image->width; ++x) {
        set_alpha(x, y, opaque_value);
      }
    }
    // An alpha plane with only opaque samples is opaque.
    EXPECT_TRUE(avifImageIsOpaque(image.get()));

    set_alpha(/*x=*/2, /*y=*/2, opaque_value - 1);
    EXPECT_FALSE(avifImageIsOpaque(image.get()));

    // A view excluding the non-opaque sample is opaque.
    ImagePtr view(avifImageCreateEmpty());
    ASSERT_NE(view, nullptr);
    const avifCropRect rect = {/*x=*/0, /*y=*/0, /*width=*/2, /*height=*/3};
    ASSERT_EQ(avifImageSetViewRect(view.get(), image.get(), &rect),
              AVIF_RESULT_OK);
    EXPECT_TRUE(avifImageIsOpaque(view.get()));
  }
}

TEST(ImageTest, SetViewRectEmptyRect) {
  ImagePtr src(avifImageCreate(2, 2, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV444));
  ASSERT_NE(src, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(src.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);
  ImagePtr view(avifImageCreateEmpty());
  ASSERT_NE(view, nullptr);

  // Empty rects must be rejected. An empty rect on the bottom-right edge used
  // to produce plane pointers past the end of the source planes.
  const avifCropRect kEmptyRects[] = {
      {.x = 2, .y = 2, .width = 0, .height = 0},
      {.x = 0, .y = 0, .width = 0, .height = 0},
      {.x = 0, .y = 2, .width = 2, .height = 0},
      {.x = 2, .y = 0, .width = 0, .height = 2},
  };
  for (const avifCropRect& rect : kEmptyRects) {
    EXPECT_EQ(avifImageSetViewRect(view.get(), src.get(), &rect),
              AVIF_RESULT_INVALID_ARGUMENT)
        << rect.x << "," << rect.y << " " << rect.width << "x" << rect.height;
  }

  // The smallest valid rect on the bottom-right edge points to the last sample.
  const avifCropRect rect{.x = 1, .y = 1, .width = 1, .height = 1};
  ASSERT_EQ(avifImageSetViewRect(view.get(), src.get(), &rect), AVIF_RESULT_OK);
  EXPECT_EQ(view->width, 1u);
  EXPECT_EQ(view->height, 1u);
  for (int c = 0; c < 4; ++c) {
    EXPECT_EQ(avifImagePlane(view.get(), c),
              avifImagePlane(src.get(), c) +
                  avifImagePlaneRowBytes(src.get(), c) + 1);
  }
}

TEST(ImageTest, SetViewRectPreservesMetadataAndGainMap) {
  ImagePtr src(avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV444));
  ASSERT_NE(src, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(src.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);
  const uint8_t kSrcIcc[] = {0x99, 0x88};
  ASSERT_EQ(avifImageSetProfileICC(src.get(), kSrcIcc, sizeof(kSrcIcc)),
            AVIF_RESULT_OK);

  ImagePtr dst(avifImageCreate(2, 2, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV444));
  ASSERT_NE(dst, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(dst.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);
  const uint8_t kDstIcc[] = {1, 2, 3, 4};
  const uint8_t kDstExif[] = {5, 6, 7, 8, 9};
  const uint8_t kDstXmp[] = {10, 11, 12};
  const uint8_t kDstAltIcc[] = {13, 14};
  ASSERT_EQ(avifImageSetProfileICC(dst.get(), kDstIcc, sizeof(kDstIcc)),
            AVIF_RESULT_OK);
  ASSERT_EQ(avifImageSetMetadataExif(dst.get(), kDstExif, sizeof(kDstExif)),
            AVIF_RESULT_OK);
  ASSERT_EQ(avifImageSetMetadataXMP(dst.get(), kDstXmp, sizeof(kDstXmp)),
            AVIF_RESULT_OK);
  dst->gainMap = avifGainMapCreate();
  ASSERT_NE(dst->gainMap, nullptr);
  dst->gainMap->baseHdrHeadroom = {3, 1};
  ASSERT_EQ(
      avifRWDataSet(&dst->gainMap->altICC, kDstAltIcc, sizeof(kDstAltIcc)),
      AVIF_RESULT_OK);
  dst->gainMap->image =
      avifImageCreate(2, 2, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV400);
  ASSERT_NE(dst->gainMap->image, nullptr);
  const avifGainMap* expected_gain_map = dst->gainMap;

  const avifCropRect rect = {/*x=*/1, /*y=*/1, /*width=*/2, /*height=*/2};
  ASSERT_EQ(avifImageSetViewRect(dst.get(), src.get(), &rect), AVIF_RESULT_OK);
  EXPECT_EQ(dst->width, 2u);
  EXPECT_EQ(dst->height, 2u);
  EXPECT_EQ(dst->imageOwnsYUVPlanes, AVIF_FALSE);
  EXPECT_EQ(dst->imageOwnsAlphaPlane, AVIF_FALSE);

  ASSERT_EQ(dst->icc.size, sizeof(kDstIcc));
  EXPECT_EQ(memcmp(dst->icc.data, kDstIcc, sizeof(kDstIcc)), 0);
  ASSERT_EQ(dst->exif.size, sizeof(kDstExif));
  EXPECT_EQ(memcmp(dst->exif.data, kDstExif, sizeof(kDstExif)), 0);
  ASSERT_EQ(dst->xmp.size, sizeof(kDstXmp));
  EXPECT_EQ(memcmp(dst->xmp.data, kDstXmp, sizeof(kDstXmp)), 0);

  EXPECT_EQ(dst->gainMap, expected_gain_map);
  ASSERT_NE(dst->gainMap, nullptr);
  EXPECT_EQ(dst->gainMap->baseHdrHeadroom.n, 3u);
  EXPECT_EQ(dst->gainMap->baseHdrHeadroom.d, 1u);
  ASSERT_EQ(dst->gainMap->altICC.size, sizeof(kDstAltIcc));
  EXPECT_EQ(memcmp(dst->gainMap->altICC.data, kDstAltIcc, sizeof(kDstAltIcc)),
            0);
  EXPECT_NE(dst->gainMap->image, nullptr);
}

TEST(ImageTest, AllocatePlanesPreservesBorrowedSubViewOwnership) {
  ImagePtr src(avifImageCreate(16, 16, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV420));
  ASSERT_NE(src, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(src.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);

  ImagePtr view(avifImageCreateEmpty());
  ASSERT_NE(view, nullptr);
  const avifCropRect rect = {/*x=*/4, /*y=*/4, /*width=*/8, /*height=*/8};
  ASSERT_EQ(avifImageSetViewRect(view.get(), src.get(), &rect), AVIF_RESULT_OK);
  ASSERT_EQ(view->imageOwnsYUVPlanes, AVIF_FALSE);
  ASSERT_EQ(view->imageOwnsAlphaPlane, AVIF_FALSE);

  uint8_t* const expected_y = view->yuvPlanes[AVIF_CHAN_Y];
  uint8_t* const expected_u = view->yuvPlanes[AVIF_CHAN_U];
  uint8_t* const expected_v = view->yuvPlanes[AVIF_CHAN_V];
  uint8_t* const expected_a = view->alphaPlane;

  ASSERT_EQ(avifImageAllocatePlanes(view.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);
  EXPECT_EQ(view->imageOwnsYUVPlanes, AVIF_FALSE);
  EXPECT_EQ(view->imageOwnsAlphaPlane, AVIF_FALSE);
  EXPECT_EQ(view->yuvPlanes[AVIF_CHAN_Y], expected_y);
  EXPECT_EQ(view->yuvPlanes[AVIF_CHAN_U], expected_u);
  EXPECT_EQ(view->yuvPlanes[AVIF_CHAN_V], expected_v);
  EXPECT_EQ(view->alphaPlane, expected_a);

  // Also verify allocating a missing alpha plane on a YUV-only view works
  // without claiming ownership of the borrowed YUV planes.
  ImagePtr src_yuv_only(
      avifImageCreate(16, 16, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV420));
  ASSERT_NE(src_yuv_only, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(src_yuv_only.get(), AVIF_PLANES_YUV),
            AVIF_RESULT_OK);
  ImagePtr view_yuv_only(avifImageCreateEmpty());
  ASSERT_NE(view_yuv_only, nullptr);
  ASSERT_EQ(
      avifImageSetViewRect(view_yuv_only.get(), src_yuv_only.get(), &rect),
      AVIF_RESULT_OK);
  ASSERT_EQ(avifImageAllocatePlanes(view_yuv_only.get(), AVIF_PLANES_ALL),
            AVIF_RESULT_OK);
  EXPECT_EQ(view_yuv_only->imageOwnsYUVPlanes, AVIF_FALSE);
  EXPECT_EQ(view_yuv_only->imageOwnsAlphaPlane, AVIF_TRUE);
  EXPECT_NE(view_yuv_only->alphaPlane, nullptr);
}

TEST(ImageTest, AllocatePlanesPreservesCallerOwnedPlanes) {
  uint8_t y_buf[16] = {};
  uint8_t u_buf[4] = {};
  uint8_t v_buf[4] = {};
  uint8_t a_buf[16] = {};

  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_Y] = y_buf;
    image->yuvRowBytes[AVIF_CHAN_Y] = 4;
    image->yuvPlanes[AVIF_CHAN_U] = u_buf;
    image->yuvRowBytes[AVIF_CHAN_U] = 2;
    image->yuvPlanes[AVIF_CHAN_V] = v_buf;
    image->yuvRowBytes[AVIF_CHAN_V] = 2;
    image->imageOwnsYUVPlanes = AVIF_FALSE;
    image->alphaPlane = a_buf;
    image->alphaRowBytes = 4;
    image->imageOwnsAlphaPlane = AVIF_FALSE;

    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->imageOwnsAlphaPlane, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], y_buf);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], u_buf);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_V], v_buf);
    EXPECT_EQ(image->alphaPlane, a_buf);
  }

  // Monochrome (YUV400) only uses Y.
  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV400));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_Y] = y_buf;
    image->yuvRowBytes[AVIF_CHAN_Y] = 4;
    image->imageOwnsYUVPlanes = AVIF_FALSE;

    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], y_buf);
  }

  // Two-plane Android NV12 only uses Y and UV (planes 0 and 1).
  {
    uint8_t uv_buf[8] = {};
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_ANDROID_NV12));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_Y] = y_buf;
    image->yuvRowBytes[AVIF_CHAN_Y] = 4;
    image->yuvPlanes[AVIF_CHAN_U] = uv_buf;
    image->yuvRowBytes[AVIF_CHAN_U] = 4;
    image->imageOwnsYUVPlanes = AVIF_FALSE;

    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], y_buf);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], uv_buf);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_V], nullptr);
  }

  // Borrowed alpha plane with null YUV planes allocates YUV without claiming
  // ownership of alpha.
  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    image->alphaPlane = a_buf;
    image->alphaRowBytes = 4;
    image->imageOwnsAlphaPlane = AVIF_FALSE;

    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_TRUE);
    EXPECT_EQ(image->imageOwnsAlphaPlane, AVIF_FALSE);
    EXPECT_NE(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
    EXPECT_NE(image->yuvPlanes[AVIF_CHAN_U], nullptr);
    EXPECT_NE(image->yuvPlanes[AVIF_CHAN_V], nullptr);
    EXPECT_EQ(image->alphaPlane, a_buf);
  }

  // Partially allocated owned YUV planes can allocate remaining missing planes.
  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_Y] = static_cast<uint8_t*>(avifAlloc(16));
    ASSERT_NE(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
    image->yuvRowBytes[AVIF_CHAN_Y] = 4;
    image->imageOwnsYUVPlanes = AVIF_TRUE;
    uint8_t* const orig_y = image->yuvPlanes[AVIF_CHAN_Y];

    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_TRUE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], orig_y);
    EXPECT_NE(image->yuvPlanes[AVIF_CHAN_U], nullptr);
    EXPECT_NE(image->yuvPlanes[AVIF_CHAN_V], nullptr);
  }
}

TEST(ImageTest, AllocatePlanesRejectsPartialBorrowedYuvPlanes) {
  uint8_t y_buf[16] = {};
  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_Y] = y_buf;
    image->yuvRowBytes[AVIF_CHAN_Y] = 4;
    image->imageOwnsYUVPlanes = AVIF_FALSE;

    EXPECT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->imageOwnsAlphaPlane, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], nullptr);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_V], nullptr);
    EXPECT_EQ(image->alphaPlane, nullptr);
  }

  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_ANDROID_NV12));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_Y] = y_buf;
    image->yuvRowBytes[AVIF_CHAN_Y] = 4;
    image->imageOwnsYUVPlanes = AVIF_FALSE;

    EXPECT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], nullptr);
  }

  // Borrowed pointer in an inactive YUV slot must also be rejected when
  // active planes are null so free_planes cannot free it later.
  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_YUV400));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_U] = y_buf;
    image->imageOwnsYUVPlanes = AVIF_FALSE;

    EXPECT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
  }

  {
    ImagePtr image(
        avifImageCreate(4, 4, /*depth=*/8, AVIF_PIXEL_FORMAT_ANDROID_NV12));
    ASSERT_NE(image, nullptr);
    image->yuvPlanes[AVIF_CHAN_V] = y_buf;
    image->imageOwnsYUVPlanes = AVIF_FALSE;

    EXPECT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(image->imageOwnsYUVPlanes, AVIF_FALSE);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_Y], nullptr);
    EXPECT_EQ(image->yuvPlanes[AVIF_CHAN_U], nullptr);
  }
}

TEST(ImageTest, NullCases) {
  ImagePtr src(avifImageCreateEmpty());
  ImagePtr dst(avifImageCreateEmpty());
  // Both dst and src are nullptr.
  EXPECT_NE(avifImageCopy(nullptr, nullptr, AVIF_PLANES_ALL), AVIF_RESULT_OK);
  // src is nullptr.
  EXPECT_NE(avifImageCopy(dst.get(), nullptr, AVIF_PLANES_ALL), AVIF_RESULT_OK);
  // dst is nullptr.
  EXPECT_NE(avifImageCopy(nullptr, src.get(), AVIF_PLANES_ALL), AVIF_RESULT_OK);

  EXPECT_NE(avifImageAllocatePlanes(nullptr, AVIF_PLANES_ALL), AVIF_RESULT_OK);

  // This should not crash.
  avifImageFreePlanes(nullptr, AVIF_PLANES_ALL);

  // This should not crash.
  avifImageDestroy(nullptr);

  EXPECT_FALSE(avifImageUsesU16(nullptr));
  EXPECT_FALSE(avifImageIsOpaque(nullptr));
  EXPECT_EQ(avifImagePlane(nullptr, 0), nullptr);
  EXPECT_EQ(avifImagePlaneRowBytes(nullptr, 0), 0);
  EXPECT_EQ(avifImagePlaneWidth(nullptr, 0), 0);
  EXPECT_EQ(avifImagePlaneHeight(nullptr, 0), 0);

  // Various nullptr combinations for avifImageSetViewRect.
  EXPECT_NE(avifImageSetViewRect(nullptr, nullptr, nullptr), AVIF_RESULT_OK);

  EXPECT_NE(avifRWDataRealloc(nullptr, 10), AVIF_RESULT_OK);

  avifRWData rw_data;
  uint8_t raw_data[10] = {0};
  EXPECT_NE(avifRWDataSet(nullptr, nullptr, 10), AVIF_RESULT_OK);
  EXPECT_NE(avifRWDataSet(&rw_data, nullptr, 10), AVIF_RESULT_OK);
  EXPECT_NE(avifRWDataSet(nullptr, raw_data, 10), AVIF_RESULT_OK);
  EXPECT_NE(avifRWDataSet(nullptr, nullptr, 0), AVIF_RESULT_OK);

  // This should not crash.
  avifRWDataFree(nullptr);

  EXPECT_EQ(avifIOCreateMemoryReader(nullptr, 10), nullptr);
  EXPECT_EQ(avifIOCreateFileReader(nullptr), nullptr);

  // This should not crash.
  avifIODestroy(nullptr);
}

TEST(ImageTest, InvalidEnumValues) {
  EXPECT_STREQ(avifResultToString(static_cast<avifResult>(999999)),
               "Unknown Error");
  EXPECT_STREQ(avifResultToString(static_cast<avifResult>(-1)),
               "Unknown Error");

  EXPECT_STREQ(avifPixelFormatToString(static_cast<avifPixelFormat>(99999)),
               "Unknown");
  EXPECT_STREQ(avifPixelFormatToString(static_cast<avifPixelFormat>(-1)),
               "Unknown");

  avifPixelFormatInfo info;
  info.monochrome = 99;
  info.chromaShiftX = 99;
  info.chromaShiftY = 99;
  avifGetPixelFormatInfo(static_cast<avifPixelFormat>(99999), &info);
  EXPECT_EQ(info.monochrome, AVIF_FALSE);
  EXPECT_EQ(info.chromaShiftX, 0);
  EXPECT_EQ(info.chromaShiftY, 0);

  EXPECT_EQ(avifImageCreate(1, 1, 8, static_cast<avifPixelFormat>(99999)),
            nullptr);

  EXPECT_EQ(avifRGBFormatChannelCount(static_cast<avifRGBFormat>(123456)), 0u);
  EXPECT_EQ(avifRGBFormatHasAlpha(static_cast<avifRGBFormat>(123456)),
            AVIF_FALSE);

  EXPECT_NE(avifCodecName(static_cast<avifCodecChoice>(99999), 0), nullptr);

  DecoderPtr decoder(avifDecoderCreate());
  ASSERT_NE(decoder, nullptr);
  EXPECT_EQ(
      avifDecoderSetSource(decoder.get(), static_cast<avifDecoderSource>(999)),
      AVIF_RESULT_INVALID_ARGUMENT);

  avifCropRect crop_rect = {0, 0, 1, 1};
  avifCleanApertureBox clap = {2, 1, 2, 1, 0, 1, 0, 1};
  EXPECT_EQ(avifCropRectConvertCleanApertureBox(
                &crop_rect, &clap, 2, 2, static_cast<avifPixelFormat>(99999),
                nullptr),
            AVIF_FALSE);
  EXPECT_EQ(avifCleanApertureBoxConvertCropRect(
                &clap, &crop_rect, 2, 2, static_cast<avifPixelFormat>(99999),
                nullptr),
            AVIF_FALSE);

  // Invalid enum values in struct fields must also be rejected safely without
  // UB or OOB accesses.
  auto write_invalid_enum = [](auto* dst, uint32_t raw_value) {
    static_assert(sizeof(*dst) == sizeof(raw_value));
    std::memcpy(dst, &raw_value, sizeof(raw_value));
  };

  ImagePtr image(avifImageCreate(4, 4, 8, AVIF_PIXEL_FORMAT_YUV420));
  ASSERT_NE(image, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
            AVIF_RESULT_OK);

  avifRGBImage rgb;
  avifRGBImageSetDefaults(&rgb, image.get());
  write_invalid_enum(&rgb.format, 123456);
  EXPECT_EQ(avifRGBImagePixelSize(&rgb), 0u);
  EXPECT_EQ(avifRGBImageAllocatePixels(&rgb), AVIF_RESULT_INVALID_ARGUMENT);
  rgb.format = AVIF_RGB_FORMAT_RGBA;
  ASSERT_EQ(avifRGBImageAllocatePixels(&rgb), AVIF_RESULT_OK);
  write_invalid_enum(&rgb.format, 123456);
  EXPECT_EQ(avifImageYUVToRGB(image.get(), &rgb), AVIF_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(avifImageRGBToYUV(image.get(), &rgb), AVIF_RESULT_INVALID_ARGUMENT);
  rgb.format = AVIF_RGB_FORMAT_RGBA;
  write_invalid_enum(&rgb.chromaUpsampling, 999);
  EXPECT_EQ(avifImageYUVToRGB(image.get(), &rgb), AVIF_RESULT_INVALID_ARGUMENT);
  rgb.chromaUpsampling = AVIF_CHROMA_UPSAMPLING_AUTOMATIC;
  write_invalid_enum(&rgb.chromaDownsampling, 999);
  EXPECT_EQ(avifImageRGBToYUV(image.get(), &rgb), AVIF_RESULT_INVALID_ARGUMENT);

  write_invalid_enum(&image->yuvRange, 999);
  EXPECT_EQ(avifImageYUVToRGB(image.get(), &rgb), AVIF_RESULT_INVALID_ARGUMENT);
  image->yuvRange = AVIF_RANGE_FULL;
  avifRGBImageFreePixels(&rgb);

  write_invalid_enum(&image->yuvFormat, 99999);
  EXPECT_EQ(avifImagePlaneWidth(image.get(), 1), 0u);
  EXPECT_EQ(avifImagePlaneHeight(image.get(), 1), 0u);
  EXPECT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_YUV),
            AVIF_RESULT_INVALID_ARGUMENT);
  ImagePtr dst(avifImageCreateEmpty());
  ASSERT_NE(dst, nullptr);
  EXPECT_EQ(avifImageCopy(dst.get(), image.get(), AVIF_PLANES_YUV),
            AVIF_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(avifImageSetViewRect(dst.get(), image.get(), &crop_rect),
            AVIF_RESULT_INVALID_ARGUMENT);
  EXPECT_EQ(avifImageScale(image.get(), 2, 2, nullptr),
            AVIF_RESULT_INVALID_ARGUMENT);

  write_invalid_enum(&decoder->requestedSource, 999);
  EXPECT_EQ(avifDecoderParse(decoder.get()), AVIF_RESULT_INVALID_ARGUMENT);
  decoder->requestedSource = AVIF_DECODER_SOURCE_AUTO;
  write_invalid_enum(&decoder->codecChoice, 999);
  EXPECT_EQ(avifDecoderParse(decoder.get()), AVIF_RESULT_INVALID_ARGUMENT);
  decoder->codecChoice = AVIF_CODEC_CHOICE_AUTO;

  EncoderPtr encoder(avifEncoderCreate());
  ASSERT_NE(encoder, nullptr);
  write_invalid_enum(&encoder->codecChoice, 999);
  AvifRwData output;
  image->yuvFormat = AVIF_PIXEL_FORMAT_YUV420;
  EXPECT_EQ(avifEncoderWrite(encoder.get(), image.get(), &output),
            AVIF_RESULT_INVALID_ARGUMENT);

  encoder->codecChoice = AVIF_CODEC_CHOICE_AUTO;
  image->gainMap = avifGainMapCreate();
  ASSERT_NE(image->gainMap, nullptr);
  image->gainMap->image = avifImageCreate(2, 2, 8, AVIF_PIXEL_FORMAT_YUV400);
  ASSERT_NE(image->gainMap->image, nullptr);
  ASSERT_EQ(avifImageAllocatePlanes(image->gainMap->image, AVIF_PLANES_YUV),
            AVIF_RESULT_OK);
  write_invalid_enum(&image->gainMap->altYUVRange, 999);
  EXPECT_EQ(avifEncoderWrite(encoder.get(), image.get(), &output),
            AVIF_RESULT_INVALID_ARGUMENT);
}

TEST(ImageTest, AvifBoolNonOneTruthy) {
  {
    ImagePtr image(avifImageCreate(4, 4, 8, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    // Non-1 truthy avifBool values must be treated as true when freeing owned
    // planes on destroy/free. Under ASan/LSan this detects leaked buffers.
    image->imageOwnsYUVPlanes = 2;
    image->imageOwnsAlphaPlane = 2;
  }

  {
    // Pre-existing Y plane owned with non-1 truthy imageOwnsYUVPlanes must
    // allow allocating remaining U/V planes cleanly instead of rejecting mixed
    // planes.
    ImagePtr partial(avifImageCreate(4, 4, 8, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(partial, nullptr);
    partial->yuvPlanes[AVIF_CHAN_Y] = static_cast<uint8_t*>(avifAlloc(4 * 4));
    ASSERT_NE(partial->yuvPlanes[AVIF_CHAN_Y], nullptr);
    partial->yuvRowBytes[AVIF_CHAN_Y] = 4;
    partial->imageOwnsYUVPlanes = 2;
    EXPECT_EQ(avifImageAllocatePlanes(partial.get(), AVIF_PLANES_YUV),
              AVIF_RESULT_OK);
    EXPECT_NE(partial->yuvPlanes[AVIF_CHAN_U], nullptr);
    EXPECT_NE(partial->yuvPlanes[AVIF_CHAN_V], nullptr);
    partial->imageOwnsYUVPlanes = 2;
  }

  {
    // Non-1 truthy alphaPremultiplied must trigger unpremultiplication when
    // converting to unpremultiplied RGB.
    ImagePtr image(avifImageCreate(2, 2, 8, AVIF_PIXEL_FORMAT_YUV444));
    ASSERT_NE(image, nullptr);
    image->yuvRange = AVIF_RANGE_FULL;
    image->matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601;
    image->alphaPremultiplied = 2;
    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    for (uint32_t y = 0; y < image->height; ++y) {
      std::memset(
          image->yuvPlanes[AVIF_CHAN_Y] + y * image->yuvRowBytes[AVIF_CHAN_Y],
          128, image->width);
      std::memset(
          image->yuvPlanes[AVIF_CHAN_U] + y * image->yuvRowBytes[AVIF_CHAN_U],
          128, image->width);
      std::memset(
          image->yuvPlanes[AVIF_CHAN_V] + y * image->yuvRowBytes[AVIF_CHAN_V],
          128, image->width);
      std::memset(image->alphaPlane + y * image->alphaRowBytes, 128,
                  image->width);
    }
    AvifRgbImage rgb(image.get(), 8, AVIF_RGB_FORMAT_RGBA);
    rgb.alphaPremultiplied = AVIF_FALSE;
    ASSERT_EQ(avifImageYUVToRGB(image.get(), &rgb), AVIF_RESULT_OK);
    EXPECT_GT(rgb.pixels[0], 240);
  }
}

TEST(ImageTest, AllocatePlanesDepthAndDimensions) {
  for (uint32_t bad_depth : {0u, 17u, 32u}) {
    for (avifPlanesFlag planes :
         {AVIF_PLANES_YUV, AVIF_PLANES_A, AVIF_PLANES_ALL}) {
      TestAllocation(4, 4, bad_depth, AVIF_PIXEL_FORMAT_YUV420, planes, false);
    }
  }
  for (uint32_t depth : {1u, 7u, 8u}) {
    ImagePtr image(avifImageCreate(4, 4, depth, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->yuvRowBytes[AVIF_CHAN_Y], 4u);
    EXPECT_EQ(image->alphaRowBytes, 4u);
  }
  {
    ImagePtr image(avifImageCreate(4, 4, 10, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(image, nullptr);
    ASSERT_EQ(avifImageAllocatePlanes(image.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_OK);
    EXPECT_EQ(image->yuvRowBytes[AVIF_CHAN_Y], 8u);
    EXPECT_EQ(image->alphaRowBytes, 8u);
  }
  {
    ImagePtr overflow(avifImageCreate(std::numeric_limits<uint32_t>::max(),
                                      std::numeric_limits<uint32_t>::max(), 8,
                                      AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(overflow, nullptr);
    EXPECT_EQ(avifImageAllocatePlanes(overflow.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_INVALID_ARGUMENT);
  }
  {
    ImagePtr overflow(avifImageCreate(std::numeric_limits<uint32_t>::max(), 1,
                                      10, AVIF_PIXEL_FORMAT_YUV420));
    ASSERT_NE(overflow, nullptr);
    EXPECT_EQ(avifImageAllocatePlanes(overflow.get(), AVIF_PLANES_ALL),
              AVIF_RESULT_INVALID_ARGUMENT);
  }
  TestAllocation(32769, 1, 8, AVIF_PIXEL_FORMAT_YUV420, AVIF_PLANES_ALL, true);
  TestAllocation(65536, 1, 10, AVIF_PIXEL_FORMAT_YUV444, AVIF_PLANES_ALL, true);
  TestAllocation(1, 32769, 8, AVIF_PIXEL_FORMAT_YUV420, AVIF_PLANES_ALL, true);
}

}  // namespace
}  // namespace avif

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  if (argc != 2) {
    std::cerr << "There must be exactly one argument containing the path to "
                 "the test data folder"
              << std::endl;
    return 1;
  }
  avif::data_path = argv[1];
  return RUN_ALL_TESTS();
}
