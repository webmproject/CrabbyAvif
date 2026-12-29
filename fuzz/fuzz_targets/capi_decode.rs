// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#![no_main]
#![deny(unsafe_op_in_unsafe_fn)]

use crabby_avif::capi::decoder::*;
use crabby_avif::capi::image::*;
use crabby_avif::capi::io::avifROData;
use crabby_avif::capi::reformat::*;
use crabby_avif::capi::types::*;
use libfuzzer_sys::fuzz_target;

const MAX_INPUT_SIZE: usize = 1024 * 1024;
const MAX_FRAMES: u32 = 8;
const MAX_RGB_PIXELS: u64 = 16 << 20;

struct DecoderGuard(*mut avifDecoder);

impl Drop for DecoderGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned by `crabby_avifDecoderCreate` and is owned by this guard.
            unsafe {
                crabby_avifDecoderDestroy(self.0);
            }
        }
    }
}

/// # Safety
///
/// `image` must be either null or a valid, aligned pointer to an initialized `avifImage` whose
/// plane buffers remain valid and unaliased for the duration of this call.
unsafe fn convert_to_rgb(image: *const avifImage, max_threads: i32) {
    if image.is_null() {
        return;
    }
    // SAFETY: Caller guarantees non-null `image` points to a valid initialized `avifImage`.
    let img = unsafe { &*image };
    if img.width == 0
        || img.height == 0
        || !matches!(img.depth, 8 | 10 | 12 | 16)
        || img.yuvPlanes[0].is_null()
    {
        return;
    }
    if u64::from(img.width) * u64::from(img.height) > MAX_RGB_PIXELS {
        return;
    }
    let mut rgb = avifRGBImage {
        width: 0,
        height: 0,
        depth: 0,
        format: Default::default(),
        chroma_upsampling: Default::default(),
        chroma_downsampling: Default::default(),
        ignore_alpha: false,
        alpha_premultiplied: false,
        is_float: false,
        max_threads: 1,
        pixels: std::ptr::null_mut(),
        row_bytes: 0,
    };
    // SAFETY: `&mut rgb` is a valid writable `avifRGBImage` and `image` is valid per caller contract.
    unsafe {
        crabby_avifRGBImageSetDefaults(&mut rgb, image);
    }
    rgb.max_threads = max_threads;
    // SAFETY: `&mut rgb` is a valid `avifRGBImage` initialized by `crabby_avifRGBImageSetDefaults`.
    if unsafe { crabby_avifRGBImageAllocatePixels(&mut rgb) } == avifResult::Ok {
        // SAFETY: `image` is valid per caller contract and `rgb` has allocated pixel buffers.
        let _ = unsafe { crabby_avifImageYUVToRGB(image, &mut rgb) };
        // SAFETY: `rgb.pixels` was allocated by `crabby_avifRGBImageAllocatePixels` above.
        unsafe {
            crabby_avifRGBImageFreePixels(&mut rgb);
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_SIZE {
        return;
    }

    let ro = avifROData {
        data: data.as_ptr(),
        size: data.len(),
    };
    // SAFETY: `ro` points to `data`, which remains live for the duration of the call.
    unsafe {
        let _ = crabby_avifPeekCompatibleFileType(&ro);
    }

    for codec_choice in [avifCodecChoice::Dav1d, avifCodecChoice::Native] {
        let guard = DecoderGuard(crabby_avifDecoderCreate());
        if guard.0.is_null() {
            return;
        }
        {
            // SAFETY: `guard.0` is non-null and uniquely owned by `guard`; the mutable reference
            // ends before any FFI call uses `guard.0`.
            let dec = unsafe { &mut *guard.0 };
            dec.codecChoice = codec_choice.into();
            dec.allowProgressive = AVIF_TRUE;
            dec.allowSampleTransform = AVIF_TRUE;
            dec.maxThreads = 2;
            dec.strictFlags = AVIF_STRICT_DISABLED;
            dec.imageContentToDecode = AVIF_IMAGE_CONTENT_ALL;
        }

        // SAFETY: `guard.0` is a valid decoder and `data` outlives `guard`.
        if unsafe { crabby_avifDecoderSetIOMemory(guard.0, data.as_ptr(), data.len()) }
            != avifResult::Ok
        {
            continue;
        }
        // SAFETY: `guard.0` is a valid decoder with memory IO configured above.
        if unsafe { crabby_avifDecoderParse(guard.0) } != avifResult::Ok {
            continue;
        }
        for _ in 0..MAX_FRAMES {
            // SAFETY: `guard.0` is a valid parsed decoder.
            if unsafe { crabby_avifDecoderNextImage(guard.0) } != avifResult::Ok {
                break;
            }
            // SAFETY: `guard.0` is a valid decoder and no mutable references to it exist.
            let image_ptr = unsafe { (*guard.0).image };
            // SAFETY: `image_ptr` is owned by `guard.0` and remains valid until the next decode
            // call or decoder destruction.
            unsafe {
                convert_to_rgb(image_ptr, 2);
            }
            if !image_ptr.is_null() {
                // SAFETY: `image_ptr` is non-null and points to `guard.0`'s decoded image.
                let gain_map_ptr = unsafe { (*image_ptr).gainMap };
                if !gain_map_ptr.is_null() {
                    // SAFETY: `gain_map_ptr` is non-null and points to `guard.0`'s gain map, whose
                    // `image` pointer remains valid until the next decode call or destruction.
                    unsafe {
                        convert_to_rgb((*gain_map_ptr).image, 2);
                    }
                }
            }
        }
    }
});
