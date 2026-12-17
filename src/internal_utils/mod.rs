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

// Same as vec![] but returns an error if the allocation fails.
macro_rules! try_vec_exact {
    () => {
        Ok::<_, $crate::AvifError>(Vec::new())
    };
    ($elem:expr; $n:expr) => {{
        let n = $n;
        match $crate::internal_utils::create_vec_exact(n) {
            Ok(mut vec) => {
                #[allow(clippy::disallowed_methods)]
                vec.resize(n, $elem);
                Ok::<_, $crate::AvifError>(vec)
            }
            Err(err) => Err(err),
        }
    }};
    ($($x:expr),+ $(,)?) => {{
        let items = [$($x),+];
        match $crate::internal_utils::create_vec_exact(items.len()) {
            Ok(mut vec) => {
                vec.extend(items);
                Ok::<_, $crate::AvifError>(vec)
            }
            Err(err) => Err(err),
        }
    }};
}

// Unsafe is required by `DecoderRawIO::create` to wrap a caller-owned raw byte pointer from the
// C API into a slice.
#[allow(unsafe_code)]
pub mod io;
#[forbid(unsafe_code)]
pub mod sampletransform;
#[forbid(unsafe_code)]
pub mod stream;

use crate::parser::mp4box::*;
use crate::utils::*;
use crate::*;

use std::num::NonZero;
use std::ops::Range;

/// Fixed 4-byte ISOBMFF FourCC code stored inline without heap allocation.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FourCC(pub [u8; 4]);

impl From<[u8; 4]> for FourCC {
    fn from(bytes: [u8; 4]) -> Self {
        Self(bytes)
    }
}

impl From<&[u8; 4]> for FourCC {
    fn from(bytes: &[u8; 4]) -> Self {
        Self(*bytes)
    }
}

impl PartialEq<[u8; 4]> for FourCC {
    fn eq(&self, other: &[u8; 4]) -> bool {
        self.0 == *other
    }
}

impl PartialEq<&[u8; 4]> for FourCC {
    fn eq(&self, other: &&[u8; 4]) -> bool {
        self.0 == **other
    }
}

impl std::fmt::Display for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use std::fmt::Write;
        for &byte in &self.0 {
            let ch = if byte.is_ascii() && !byte.is_ascii_control() { byte as char } else { '?' };
            f.write_char(ch)?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("FourCC")
            .field(&format_args!("\"{self}\""))
            .finish()
    }
}

macro_rules! conversion_function {
    ($func:ident, $to: ident, $from:ty) => {
        pub(crate) fn $func(value: $from) -> AvifResult<$to> {
            $to::try_from(value).map_err(AvifError::map_unknown_error)
        }
    };
}

conversion_function!(usize_from_u64, usize, u64);
conversion_function!(usize_from_u32, usize, u32);
conversion_function!(usize_from_u16, usize, u16);
conversion_function!(usize_from_u8, usize, u8);
#[cfg(feature = "android_mediacodec")]
conversion_function!(usize_from_isize, usize, isize);
conversion_function!(u64_from_usize, u64, usize);
conversion_function!(u32_from_usize, u32, usize);
#[cfg(feature = "encoder")]
conversion_function!(u16_from_usize, u16, usize);
#[cfg(feature = "encoder")]
conversion_function!(u8_from_usize, u8, usize);
conversion_function!(u32_from_u64, u32, u64);
conversion_function!(u32_from_i32, u32, i32);
conversion_function!(i32_from_u32, i32, u32);
#[cfg(feature = "encoder")]
conversion_function!(u16_from_u32, u16, u32);
#[cfg(feature = "encoder")]
conversion_function!(u8_from_u32, u8, u32);
#[cfg(any(feature = "capi", feature = "android_mediacodec"))]
conversion_function!(isize_from_u32, isize, u32);
conversion_function!(isize_from_usize, isize, usize);
#[cfg(feature = "android_mediacodec")]
conversion_function!(i32_from_usize, i32, usize);
conversion_function!(i32_from_i64, i32, i64);

macro_rules! clamp_function {
    ($func:ident, $type:ty) => {
        pub(crate) fn $func(value: $type, low: $type, high: $type) -> $type {
            if value < low {
                low
            } else if value > high {
                high
            } else {
                value
            }
        }
    };
}

clamp_function!(clamp_u16, u16);
clamp_function!(clamp_f32, f32);
clamp_function!(clamp_i32, i32);

macro_rules! round2_function {
    ($func:ident, $type:ty) => {
        pub(crate) fn $func(value: $type) -> $type {
            if value % 2 == 0 || value == <$type>::MAX {
                value
            } else {
                value + 1
            }
        }
    };
}

#[cfg(feature = "capi")]
round2_function!(round2_u32, u32);
round2_function!(round2_usize, usize);

// Returns the colr nclx property. Returns an error if there are multiple ones.
pub(crate) fn find_nclx(properties: &[ItemProperty]) -> AvifResult<Option<&Nclx>> {
    let mut single_nclx: Option<&Nclx> = None;
    for property in properties {
        if let ItemProperty::ColorInformation(ColorInformation::Nclx(nclx)) = property {
            if single_nclx.is_some() {
                return AvifError::bmff_parse_failed("multiple nclx were found");
            }
            single_nclx = Some(nclx);
        }
    }
    Ok(single_nclx)
}

// Returns the colr icc property. Returns an error if there are multiple ones.
pub(crate) fn find_icc_shared(
    properties: &[ItemProperty],
) -> AvifResult<Option<&std::sync::Arc<Vec<u8>>>> {
    let mut single_icc: Option<&std::sync::Arc<Vec<u8>>> = None;
    for property in properties {
        if let ItemProperty::ColorInformation(ColorInformation::Icc(icc)) = property {
            if single_icc.is_some() {
                return AvifError::bmff_parse_failed("multiple icc were found");
            }
            single_icc = Some(icc);
        }
    }
    Ok(single_icc)
}

// Returns the colr icc property. Returns an error if there are multiple ones.
pub(crate) fn find_icc(properties: &[ItemProperty]) -> AvifResult<Option<&Vec<u8>>> {
    Ok(find_icc_shared(properties)?.map(std::sync::Arc::as_ref))
}

pub(crate) fn check_limits(
    width: u32,
    height: u32,
    size_limit: Option<NonZero<u32>>,
    dimension_limit: Option<NonZero<u32>>,
) -> bool {
    if height == 0 {
        return false;
    }
    if let Some(limit) = size_limit {
        if width > limit.get() / height {
            return false;
        }
    }
    if let Some(limit) = dimension_limit {
        if width > limit.get() || height > limit.get() {
            return false;
        }
    }
    true
}

fn limited_to_full(min: i32, max: i32, full: i32, v: u16) -> u16 {
    let v = v as i32;
    clamp_i32(
        (((v - min) * full) + ((max - min) / 2)) / (max - min),
        0,
        full,
    ) as u16
}

pub(crate) fn limited_to_full_y(depth: u8, v: u16) -> u16 {
    match depth {
        8 => limited_to_full(16, 235, 255, v),
        10 => limited_to_full(64, 940, 1023, v),
        12 => limited_to_full(256, 3760, 4095, v),
        _ => 0,
    }
}

// TODO: b/342251590 - Do not request allocations of more than what is allowed in Chromium's
// partition allocator. This is the allowed limit in the chromium fuzzers. The value comes
// from:
// https://source.chromium.org/chromium/chromium/src/+/main:base/allocator/partition_allocator/src/partition_alloc/partition_alloc_constants.h;l=433-440;drc=c0265133106c7647e90f9aaa4377d28190b1a6a9.
// Requesting an allocation larger than this value will cause the fuzzers to crash instead of
// returning null. Remove this check once that behavior is fixed.
const MAX_ALLOCATION_SIZE: usize = 2_145_386_496;

fn check_allocation_size<T>(count: usize) -> AvifResult<()> {
    let allocation_size = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| AvifError::map_out_of_memory(()))?;
    if allocation_size >= MAX_ALLOCATION_SIZE {
        return AvifError::out_of_memory();
    }
    Ok(())
}

pub(crate) fn create_vec_exact<T>(size: usize) -> AvifResult<Vec<T>> {
    let mut v = Vec::<T>::new();
    v.try_reserve_vec_exact(size)?;
    Ok(v)
}

#[cfg(test)]
pub(crate) fn assert_eq_f32_array(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert!((a[i] - b[i]).abs() <= f32::EPSILON);
    }
}

pub(crate) fn check_slice_range(len: usize, range: &Range<usize>) -> AvifResult<()> {
    if range.start > range.end || range.end > len {
        return AvifError::no_content();
    }
    Ok(())
}

#[cfg(any(feature = "jpegxl", all(test, feature = "avm")))]
pub(crate) fn are_planes_equal(image1: &Image, image2: &Image, plane: Plane) -> AvifResult<bool> {
    if !image1.has_same_properties_and_cicp(image2)
        || image1.has_plane(plane) != image2.has_plane(plane)
    {
        return Ok(false);
    }
    if !image1.has_plane(plane) {
        return Ok(true);
    }
    let width = image1.width(plane);
    let height = image1.height(plane);
    for y in 0..height as u32 {
        if image1.depth > 8 {
            let row1 = image1
                .row16(plane, y)?
                .get(..width)
                .ok_or(AvifError::NoContent)?;
            let row2 = image2
                .row16(plane, y)?
                .get(..width)
                .ok_or(AvifError::NoContent)?;
            if row1 != row2 {
                return Ok(false);
            }
        } else {
            let row1 = image1
                .row(plane, y)?
                .get(..width)
                .ok_or(AvifError::NoContent)?;
            let row2 = image2
                .row(plane, y)?
                .get(..width)
                .ok_or(AvifError::NoContent)?;
            if row1 != row2 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[cfg(any(feature = "jpegxl", all(test, feature = "avm")))]
pub(crate) fn are_images_equal(image1: &Image, image2: &Image) -> AvifResult<bool> {
    for plane in image::ALL_PLANES {
        if !are_planes_equal(image1, image2, plane)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(crate) const AUXI_ALPHA_URN: &str = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";

pub(crate) fn is_auxiliary_type_alpha(aux_type: &str) -> bool {
    aux_type == AUXI_ALPHA_URN || aux_type == "urn:mpeg:hevc:2015:auxid:1"
}

pub(crate) fn validate_grid_image_dimensions(image: &Image, grid: &Grid) -> AvifResult<()> {
    if checked_mul!(image.width, grid.columns)? < grid.width
        || checked_mul!(image.height, grid.rows)? < grid.height
    {
        return AvifError::invalid_image_grid(
            "Grid image tiles do not completely cover the image (HEIF (ISO/IEC 23008-12:2017), \
                        Section 6.6.2.3.1)",
        );
    }
    if checked_mul!(image.width, grid.columns)? < grid.width
        || checked_mul!(image.height, grid.rows)? < grid.height
    {
        return AvifError::invalid_image_grid(
            "Grid image tiles do not completely cover the image (HEIF (ISO/IEC 23008-12:2017), \
                    Section 6.6.2.3.1)",
        );
    }
    if checked_mul!(image.width, grid.columns - 1)? >= grid.width
        || checked_mul!(image.height, grid.rows - 1)? >= grid.height
    {
        return AvifError::invalid_image_grid(
            "Grid image tiles in the rightmost column and bottommost row do not overlap the \
                     reconstructed image grid canvas. See MIAF (ISO/IEC 23000-22:2019), Section \
                     7.3.11.4.2, Figure 2",
        );
    }
    // ISO/IEC 23000-22:2019, Section 7.3.11.4.2:
    //   - the tile_width shall be greater than or equal to 64, and should be a multiple of 64
    //   - the tile_height shall be greater than or equal to 64, and should be a multiple of 64
    // The "should" part is ignored here.
    if image.width < 64 || image.height < 64 {
        return AvifError::invalid_image_grid(format!(
            "Grid image tile width ({}) or height ({}) cannot be smaller than 64. See MIAF \
                     (ISO/IEC 23000-22:2019), Section 7.3.11.4.2",
            image.width, image.height
        ));
    }
    // ISO/IEC 23000-22:2019, Section 7.3.11.4.2:
    //   - when the images are in the 4:2:2 chroma sampling format the horizontal tile offsets
    //     and widths, and the output width, shall be even numbers;
    //   - when the images are in the 4:2:0 chroma sampling format both the horizontal and
    //     vertical tile offsets and widths, and the output width and height, shall be even
    //     numbers.
    // Do not perform this validation when HEIC is enabled. There are several HEIC files in the
    // wild which do not conform to this constraint.
    if !cfg!(feature = "heic")
        && (((image.yuv_format == PixelFormat::Yuv420 || image.yuv_format == PixelFormat::Yuv422)
            && (grid.width % 2 != 0 || image.width % 2 != 0))
            || (image.yuv_format == PixelFormat::Yuv420
                && (grid.height % 2 != 0 || image.height % 2 != 0)))
    {
        return AvifError::invalid_image_grid(format!(
            "Grid image width ({}) or height ({}) or tile width ({}) or height ({}) shall be \
                    even if chroma is subsampled in that dimension. See MIAF \
                    (ISO/IEC 23000-22:2019), Section 7.3.11.4.2",
            grid.width, grid.height, image.width, image.height
        ));
    }
    Ok(())
}

#[cfg(feature = "encoder")]
pub(crate) fn floor_log2(n: u32) -> u32 {
    if n == 0 {
        0
    } else {
        31 - n.leading_zeros()
    }
}

// Checks if the given pointer and size can be safely used to create a slice with
// std::slice::from_raw_parts: https://doc.rust-lang.org/std/slice/fn.from_raw_parts.html#safety
#[cfg(feature = "capi")]
pub(crate) fn check_slice_from_raw_parts_safety(data: *const u8, size: usize) -> bool {
    !data.is_null() && size <= isize::MAX as usize
}

#[derive(Debug)]
pub struct PointerSlice<T> {
    ptr: *mut [T],
}

// Unsafe is required by `PointerSlice` to wrap raw pixel buffer pointers from the C API and C
// codec wrappers into bounds-checked slices.
#[allow(unsafe_code)]
impl<T> PointerSlice<T> {
    /// # Safety
    ///
    /// When `ptr` is non-null, properly aligned for `T`, and `size > 0` with
    /// `size * size_of::<T>() <= isize::MAX as usize`:
    /// - `ptr` must point to a single allocated object containing at least `size` initialized
    ///   elements of type `T`.
    /// - That allocation must remain live and valid for the lifetime of the returned
    ///   `PointerSlice<T>` (and any clones created via [`Self::shallow_clone`]).
    /// - While any shared reference produced from this `PointerSlice<T>` is live, the underlying
    ///   memory must not be mutated; while any mutable reference produced from this
    ///   `PointerSlice<T>` is live, the underlying memory must not be accessed through any other
    ///   pointer or `PointerSlice<T>`.
    pub unsafe fn create(ptr: *mut T, size: usize) -> AvifResult<Self> {
        if ptr.is_null() || !ptr.is_aligned() || size == 0 {
            return AvifError::no_content();
        }
        // Ensure that the total byte length does not exceed `isize::MAX`.
        let byte_size = size
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(AvifError::NoContent)?;
        let _ = isize_from_usize(byte_size)?;
        Ok(Self {
            ptr: std::ptr::slice_from_raw_parts_mut(ptr, size),
        })
    }
    pub fn shallow_clone(&self) -> Self {
        Self { ptr: self.ptr }
    }

    pub fn slice(&self, range: Range<usize>) -> AvifResult<&[T]> {
        check_slice_range(self.ptr.len(), &range)?;
        // SAFETY: `Self::create` verified that `self.ptr` is non-null, aligned for `T`, and has a
        // byte size `<= isize::MAX`, and `check_slice_range` verified
        // `range.start <= range.end <= self.ptr.len()`. By the safety contract of `Self::create`,
        // `range` lies within a single live allocation of initialized `T` elements that is not
        // concurrently mutated while `&self` is borrowed.
        Ok(unsafe {
            std::slice::from_raw_parts((self.ptr as *const T).add(range.start), range.len())
        })
    }

    pub fn slice_mut(&mut self, range: Range<usize>) -> AvifResult<&mut [T]> {
        check_slice_range(self.ptr.len(), &range)?;
        // SAFETY: `Self::create` verified that `self.ptr` is non-null, aligned for `T`, and has a
        // byte size `<= isize::MAX`, and `check_slice_range` verified
        // `range.start <= range.end <= self.ptr.len()`. By the safety contract of `Self::create`,
        // `range` lies within a single live allocation of initialized `T` elements, and
        // `&mut self` together with caller exclusivity guarantees unique mutable access.
        Ok(unsafe {
            std::slice::from_raw_parts_mut((self.ptr as *mut T).add(range.start), range.len())
        })
    }

    pub fn ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn ptr_mut(&mut self) -> *mut T {
        self.ptr as *mut T
    }

    pub fn is_empty(&self) -> bool {
        self.ptr.is_empty()
    }
}

#[allow(dead_code)]
pub(crate) trait TryClone: Sized {
    fn try_clone(&self) -> AvifResult<Self>;
}

impl<T: Copy> TryClone for Vec<T> {
    fn try_clone(&self) -> AvifResult<Vec<T>> {
        let mut vec: Vec<T> = create_vec_exact(self.len())?;
        vec.try_extend_from_slice(self.as_slice())?;
        Ok(vec)
    }
}

impl TryClone for String {
    fn try_clone(&self) -> AvifResult<String> {
        let mut string: String = String::new();
        string
            .try_reserve_exact(self.len())
            .map_err(AvifError::map_out_of_memory)?;
        string.push_str(self);
        Ok(string)
    }
}

// Same as [].to_vec() but returns an error if the allocation fails.
#[allow(dead_code)]
pub(crate) trait SliceExtension<T> {
    fn try_to_vec(self) -> AvifResult<Vec<T>>
    where
        T: Copy;
}

impl<T> SliceExtension<T> for &[T] {
    fn try_to_vec(self) -> AvifResult<Vec<T>>
    where
        T: Copy,
    {
        let mut vec: Vec<T> = create_vec_exact(self.len())?;
        vec.try_extend_from_slice(self)?;
        Ok(vec)
    }
}

// Same as Iterator::collect() into a Vec<T> but returns an error if the allocation fails.
pub(crate) trait IteratorExtension<T> {
    fn try_collect(self) -> AvifResult<Vec<T>>;
}

impl<T, I: Iterator<Item = T>> IteratorExtension<T> for I {
    fn try_collect(self) -> AvifResult<Vec<T>> {
        let mut vec: Vec<T> = create_vec_exact(self.size_hint().0)?;
        for item in self {
            vec.try_push(item)?;
        }
        Ok(vec)
    }
}

// Same as Vec.push(), Vec.extend_from_slice(), Vec.reserve(), and Vec.reserve_exact()
// but enforces the allocation size limit and maps allocation failures to AvifError::OutOfMemory.
pub(crate) trait VecExtension<T> {
    fn try_reserve_vec(&mut self, additional: usize) -> AvifResult<()>;
    fn try_reserve_vec_exact(&mut self, additional: usize) -> AvifResult<()>;
    fn try_push(&mut self, value: T) -> AvifResult<()>;
    fn try_extend_from_slice(&mut self, value: &[T]) -> AvifResult<()>
    where
        T: Copy;
    #[cfg(any(feature = "native_av1", test))]
    #[allow(dead_code)] // Used in a follow-up change.
    fn try_resize(&mut self, new_len: usize, value: T) -> AvifResult<()>
    where
        T: Copy;
}

impl<T> VecExtension<T> for Vec<T> {
    fn try_reserve_vec(&mut self, additional: usize) -> AvifResult<()> {
        let required_capacity = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| AvifError::map_out_of_memory(()))?;
        if required_capacity <= self.capacity() {
            return Ok(());
        }
        check_allocation_size::<T>(required_capacity)?;
        // If amortized doubling would exceed the allocation limit, grow geometrically capped at
        // `MAX_ALLOCATION_SIZE - 1` instead of falling back to exact single-element growth.
        let doubled_capacity = self.capacity().saturating_mul(2);
        if doubled_capacity > required_capacity
            && check_allocation_size::<T>(doubled_capacity).is_err()
        {
            let max_count = match std::mem::size_of::<T>() {
                0 => usize::MAX,
                size => (MAX_ALLOCATION_SIZE - 1) / size,
            };
            let target_cap = self
                .capacity()
                .saturating_add((self.capacity() / 4).max(1))
                .min(max_count)
                .max(required_capacity);
            let target_additional = target_cap - self.len();
            #[allow(clippy::disallowed_methods)]
            return self
                .try_reserve_exact(target_additional)
                .or_else(|_| self.try_reserve_exact(additional))
                .map_err(AvifError::map_out_of_memory);
        }
        #[allow(clippy::disallowed_methods)]
        self.try_reserve(additional)
            .map_err(AvifError::map_out_of_memory)
    }

    fn try_reserve_vec_exact(&mut self, additional: usize) -> AvifResult<()> {
        let required_capacity = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| AvifError::map_out_of_memory(()))?;
        if required_capacity <= self.capacity() {
            return Ok(());
        }
        check_allocation_size::<T>(required_capacity)?;
        #[allow(clippy::disallowed_methods)]
        self.try_reserve_exact(additional)
            .map_err(AvifError::map_out_of_memory)
    }

    fn try_push(&mut self, value: T) -> AvifResult<()> {
        self.try_reserve_vec(1)?;
        #[allow(clippy::disallowed_methods)]
        self.push(value);
        Ok(())
    }

    fn try_extend_from_slice(&mut self, value: &[T]) -> AvifResult<()>
    where
        T: Copy,
    {
        self.try_reserve_vec(value.len())?;
        #[allow(clippy::disallowed_methods)]
        self.extend_from_slice(value);
        Ok(())
    }

    #[cfg(any(feature = "native_av1", test))]
    #[allow(dead_code)] // Used in a follow-up change.
    fn try_resize(&mut self, new_len: usize, value: T) -> AvifResult<()>
    where
        T: Copy,
    {
        if new_len > self.len() {
            self.try_reserve_vec_exact(new_len - self.len())?;
        }
        #[allow(clippy::disallowed_methods)]
        self.resize(new_len, value);
        Ok(())
    }
}

#[cfg(any(feature = "native_av1", test))]
#[allow(dead_code)] // Used in a follow-up change.
pub(crate) trait VecDequeExtension<T> {
    fn try_push_back(&mut self, value: T) -> AvifResult<()>;
    fn try_insert(&mut self, index: usize, value: T) -> AvifResult<()>;
}

#[cfg(any(feature = "native_av1", test))]
#[allow(dead_code)] // Used in a follow-up change.
fn try_reserve_vec_deque_one<T>(deque: &mut std::collections::VecDeque<T>) -> AvifResult<()> {
    let required_capacity = deque
        .len()
        .checked_add(1)
        .ok_or_else(|| AvifError::map_out_of_memory(()))?;
    if required_capacity <= deque.capacity() {
        return Ok(());
    }
    check_allocation_size::<T>(required_capacity)?;
    let doubled_capacity = deque.capacity().saturating_mul(2);
    if doubled_capacity > required_capacity && check_allocation_size::<T>(doubled_capacity).is_err()
    {
        let max_count = match std::mem::size_of::<T>() {
            0 => usize::MAX,
            size => (MAX_ALLOCATION_SIZE - 1) / size,
        };
        let target_cap = deque
            .capacity()
            .saturating_add((deque.capacity() / 4).max(1))
            .min(max_count)
            .max(required_capacity);
        let target_additional = target_cap - deque.len();
        return deque
            .try_reserve_exact(target_additional)
            .or_else(|_| deque.try_reserve_exact(1))
            .map_err(AvifError::map_out_of_memory);
    }
    deque.try_reserve(1).map_err(AvifError::map_out_of_memory)
}

#[cfg(any(feature = "native_av1", test))]
impl<T> VecDequeExtension<T> for std::collections::VecDeque<T> {
    fn try_push_back(&mut self, value: T) -> AvifResult<()> {
        try_reserve_vec_deque_one(self)?;
        self.push_back(value);
        Ok(())
    }

    fn try_insert(&mut self, index: usize, value: T) -> AvifResult<()> {
        if index > self.len() {
            return AvifError::invalid_argument();
        }
        try_reserve_vec_deque_one(self)?;
        self.insert(index, value);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::reversed_empty_ranges)]
    fn test_check_slice_range() {
        assert!(check_slice_range(10, &(0..0)).is_ok());
        assert!(check_slice_range(10, &(0..5)).is_ok());
        assert!(check_slice_range(10, &(0..10)).is_ok());
        assert!(check_slice_range(10, &(5..10)).is_ok());
        assert!(check_slice_range(10, &(10..10)).is_ok());
        assert!(check_slice_range(0, &(0..0)).is_ok());

        // Inverted ranges (start > end) must fail.
        assert!(check_slice_range(10, &(5..2)).is_err());
        assert!(check_slice_range(10, &(10..0)).is_err());
        assert!(check_slice_range(0, &(1..0)).is_err());

        // Out of bounds ranges must fail.
        assert!(check_slice_range(10, &(0..11)).is_err());
        assert!(check_slice_range(10, &(10..11)).is_err());
        assert!(check_slice_range(10, &(11..12)).is_err());
        assert!(check_slice_range(0, &(0..1)).is_err());
    }

    #[test]
    #[allow(unsafe_code)]
    fn test_pointer_slice_safety_checks_and_slicing() {
        let mut aligned = [10u16, 20, 30, 40];

        // Null pointer and zero size are rejected before dereferencing.
        assert!(unsafe { PointerSlice::<u16>::create(std::ptr::null_mut(), 4) }.is_err());
        assert!(unsafe { PointerSlice::<u16>::create(aligned.as_mut_ptr(), 0) }.is_err());

        // Unaligned pointer for u16 is rejected.
        let unaligned_ptr = (aligned.as_mut_ptr() as *mut u8).wrapping_add(1) as *mut u16;
        assert!(unsafe { PointerSlice::<u16>::create(unaligned_ptr, 1) }.is_err());

        // Element count <= isize::MAX whose byte length exceeds isize::MAX is rejected.
        let too_many_u16 = (isize::MAX as usize / std::mem::size_of::<u16>()) + 1;
        assert!(
            unsafe { PointerSlice::<u16>::create(aligned.as_mut_ptr(), too_many_u16) }.is_err()
        );
        assert!(unsafe { PointerSlice::<u16>::create(aligned.as_mut_ptr(), usize::MAX) }.is_err());

        // Valid creation, pointer accessors, and subrange slicing.
        let base_ptr = aligned.as_mut_ptr();
        // SAFETY: `aligned` is a live array of 4 initialized `u16` elements outliving `ps`.
        let mut ps = unsafe { PointerSlice::create(base_ptr, aligned.len()) }.unwrap();
        assert!(!ps.is_empty());
        assert_eq!(ps.ptr(), base_ptr as *const u16);
        assert_eq!(ps.ptr_mut(), base_ptr);
        assert_eq!(ps.slice(1..3).unwrap(), &[20, 30]);
        assert_eq!(ps.slice(4..4).unwrap(), &[]);
        assert!(ps.slice(2..5).is_err());

        ps.slice_mut(1..3).unwrap().copy_from_slice(&[200, 300]);
        assert_eq!(ps.slice(0..4).unwrap(), &[10, 200, 300, 40]);
    }

    #[test]
    fn test_allocation_size_limit() -> AvifResult<()> {
        assert_eq!(
            create_vec_exact::<u8>(MAX_ALLOCATION_SIZE),
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            try_vec_exact![0u8; MAX_ALLOCATION_SIZE],
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            create_vec_exact::<u32>(usize::MAX / 2),
            Err(AvifError::OutOfMemory)
        );

        let mut vec: Vec<u8> = Vec::new();
        assert_eq!(
            vec.try_reserve_vec_exact(MAX_ALLOCATION_SIZE),
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            vec.try_reserve_vec(MAX_ALLOCATION_SIZE),
            Err(AvifError::OutOfMemory)
        );

        let mut vec_u32: Vec<u32> = Vec::new();
        assert_eq!(
            vec_u32.try_reserve_vec(MAX_ALLOCATION_SIZE / 4),
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            vec_u32.try_reserve_vec_exact(MAX_ALLOCATION_SIZE / 4),
            Err(AvifError::OutOfMemory)
        );

        let mut non_empty: Vec<u8> = try_vec_exact![1, 2, 3]?;
        assert_eq!(
            non_empty.try_reserve_vec_exact(MAX_ALLOCATION_SIZE - non_empty.len()),
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            non_empty.try_reserve_vec(MAX_ALLOCATION_SIZE - non_empty.len()),
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            non_empty.try_reserve_vec_exact(usize::MAX),
            Err(AvifError::OutOfMemory)
        );
        assert_eq!(
            non_empty.try_reserve_vec(usize::MAX),
            Err(AvifError::OutOfMemory)
        );

        non_empty.try_resize(5, 9)?;
        assert_eq!(non_empty, [1, 2, 3, 9, 9]);
        non_empty.try_resize(2, 0)?;
        assert_eq!(non_empty, [1, 2]);
        assert_eq!(
            vec_u32.try_resize(MAX_ALLOCATION_SIZE / 4, 0),
            Err(AvifError::OutOfMemory)
        );

        let mut deque = std::collections::VecDeque::new();
        deque.try_push_back(10u32)?;
        deque.try_push_back(30u32)?;
        deque.try_insert(1, 20u32)?;
        assert_eq!(deque.iter().copied().collect::<Vec<_>>(), [10, 20, 30]);
        assert_eq!(deque.try_insert(4, 40u32), AvifError::invalid_argument());

        #[allow(dead_code)]
        struct Oversized([u8; MAX_ALLOCATION_SIZE]);
        let mut huge_deque: std::collections::VecDeque<Oversized> =
            std::collections::VecDeque::new();
        assert_eq!(
            try_reserve_vec_deque_one(&mut huge_deque),
            Err(AvifError::OutOfMemory)
        );
        Ok(())
    }

    #[test]
    fn fourcc() {
        let from_array = FourCC::from(*b"avif");
        let from_ref = FourCC::from(b"avif");
        assert_eq!(from_array, from_ref);
        assert_eq!(from_array, *b"avif");
        assert_eq!(from_array, b"avif");
        assert_ne!(from_array, *b"avis");
        assert_ne!(from_array, b"avis");
        assert_eq!(FourCC::default(), *b"\0\0\0\0");

        assert_eq!(format!("{from_array}"), "avif");
        assert_eq!(format!("{from_array:?}"), "FourCC(\"avif\")");

        let space = FourCC(*b"uri ");
        assert_eq!(format!("{space}"), "uri ");
        assert_eq!(format!("{space:?}"), "FourCC(\"uri \")");

        let non_printable = FourCC([0x00, 0x1f, 0x7f, 0x80]);
        assert_eq!(format!("{non_printable}"), "????");
        assert_eq!(format!("{non_printable:?}"), "FourCC(\"????\")");

        let high_byte = FourCC([b'a', 0xff, b'b', 0x0a]);
        assert_eq!(format!("{high_byte}"), "a?b?");
    }
}
