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

#![allow(clippy::disallowed_methods, clippy::disallowed_macros)]

mod utils;

use crabby_avif::decoder::{Decoder, IO};
#[cfg(feature = "png")]
use crabby_avif::utils::reader::png::PngReader;
#[cfg(feature = "png")]
use crabby_avif::utils::reader::Config;
#[cfg(feature = "png")]
use crabby_avif::utils::reader::Reader;
use crabby_avif::{AvifError, AvifResult};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use utils::*;

struct TrackingAllocator;

static MAX_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` allocator while recording max allocation size.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MAX_ALLOC_BYTES.fetch_max(layout.size(), Ordering::Relaxed);
        // SAFETY: Same invariants as `GlobalAlloc::alloc` for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Same invariants as `GlobalAlloc::dealloc` for `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        MAX_ALLOC_BYTES.fetch_max(new_size, Ordering::Relaxed);
        // SAFETY: Same invariants as `GlobalAlloc::realloc` for `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

#[test]
fn iloc_extents() -> AvifResult<()> {
    let mut decoder = get_decoder("sacre_coeur_2extents.avif");
    assert!(decoder.parse().is_ok());
    if !HAS_DECODER {
        return Ok(());
    }
    assert!(decoder.next_image().is_ok());
    #[cfg(feature = "png")]
    {
        let decoded = decoder.image().expect("image was none");
        // sacre_coeur_2extents.avif was generated with
        //   avifenc --lossless --ignore-exif --ignore-xmp --ignore-icc sacre_coeur.png
        // so pixels can be compared byte by byte.
        let mut png_reader = PngReader::create(&get_test_file("sacre_coeur.png"))?;
        let (mut png_image, _, _) = png_reader.read_frame(&Config {
            yuv_format: Some(decoded.yuv_format),
            depth: Some(decoded.depth),
            matrix_coefficients: Some(decoded.matrix_coefficients),
            ..Default::default()
        })?;
        // PngReader sets these to Unspecified if there is no CICP info in the file.
        png_image.color_primaries = decoded.color_primaries;
        png_image.transfer_characteristics = decoded.transfer_characteristics;
        assert!(are_images_equal(decoded, &png_image)?);
    }
    Ok(())
}

#[test]
fn nth_image_max_extent() {
    let mut decoder = get_decoder("sacre_coeur_2extents.avif");
    assert!(decoder.parse().is_ok());

    let max_extent = decoder.nth_image_max_extent(0).unwrap();
    assert_eq!(max_extent.offset, 290);
    assert_eq!(max_extent.size, 1000 + 1 + 5778); // '\0' in the middle.
}

#[test]
fn multi_extent_iloc_does_not_upfront_allocate_when_size_hint_zero() {
    struct ZeroSizeHintIO {
        data: Vec<u8>,
    }

    impl IO for ZeroSizeHintIO {
        fn read(&mut self, offset: u64, max_read_size: usize) -> AvifResult<&[u8]> {
            let start = usize::try_from(offset).map_err(|_| AvifError::IoError)?;
            if start >= self.data.len() {
                return Ok(&[]);
            }
            let len = std::cmp::min(max_read_size, self.data.len() - start);
            Ok(&self.data[start..start + len])
        }

        fn size_hint(&self) -> u64 {
            0
        }

        fn persistent(&self) -> bool {
            false
        }
    }

    let decoder_for = |filename: &str| {
        let data = std::fs::read(get_test_file(filename)).expect("Unable to read test file");
        let mut decoder = Decoder::default();
        decoder.set_io(Box::new(ZeroSizeHintIO { data }));
        decoder
    };

    MAX_ALLOC_BYTES.store(0, Ordering::SeqCst);

    // Files whose multi-extent items are read during parse() (Exif metadata, av01 without colr
    // triggering sequence header CICP harvesting, or primary grid item).
    for filename in [
        "iloc_multi_extent_exif_2gb.avif",
        "iloc_multi_extent_exif_1_5gb.avif",
        "iloc_multi_extent_av01_2gb.avif",
        "iloc_multi_extent_grid_2gb.avif",
    ] {
        let mut decoder = decoder_for(filename);
        assert_eq!(decoder.parse(), Err(AvifError::TruncatedData), "{filename}");
    }

    // Primary av01 item with a colr box: parse() succeeds, and prepare_sample() runs in
    // next_image().
    let mut decoder = decoder_for("iloc_multi_extent_av01_colr_2gb.avif");
    assert_eq!(decoder.parse(), Ok(()));
    if HAS_DECODER {
        assert_eq!(decoder.next_image(), Err(AvifError::TruncatedData));
    }
    assert!(
        MAX_ALLOC_BYTES.load(Ordering::SeqCst) < 1024 * 1024,
        "unexpected large allocation: {} bytes",
        MAX_ALLOC_BYTES.load(Ordering::SeqCst)
    );
}
