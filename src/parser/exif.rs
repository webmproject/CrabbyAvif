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

use crate::internal_utils::stream::*;
#[cfg(any(feature = "png", feature = "jpeg", feature = "capi"))]
use crate::internal_utils::*;
use crate::parser::mp4box::BoxSize;
use crate::*;

pub(crate) fn parse_exif_tiff_header_offset(stream: &mut IStream) -> AvifResult<u32> {
    const TIFF_HEADER_BE: u32 = 0x4D4D002A; // MM0* (read as a big endian u32)
    const TIFF_HEADER_LE: u32 = 0x49492A00; // II*0 (read as a big endian u32)
    let mut expected_offset: u32 = 0;
    let mut size = u32::try_from(stream.bytes_left()?).unwrap_or(u32::MAX);
    while size > 0 {
        let value = stream
            .read_u32()
            .map_err(AvifError::map_invalid_exif_payload)?;
        if value == TIFF_HEADER_BE || value == TIFF_HEADER_LE {
            stream.rewind(4)?;
            return Ok(expected_offset);
        }
        stream.rewind(3)?;
        checked_decr!(size, 1);
        checked_incr!(expected_offset, 1);
    }
    // Could not find the TIFF header.
    AvifError::invalid_exif_payload()
}

pub(crate) fn parse(stream: &mut IStream) -> AvifResult<()> {
    // unsigned int(32) exif_tiff_header_offset;
    let offset = stream
        .read_u32()
        .map_err(AvifError::map_invalid_exif_payload)?;

    let bytes_left = stream.bytes_left()?;
    let mut sub_stream = stream.sub_stream(&BoxSize::FixedSize(bytes_left))?;
    let expected_offset = parse_exif_tiff_header_offset(&mut sub_stream)?;
    if offset != expected_offset {
        return AvifError::invalid_exif_payload();
    }
    stream.rewind(bytes_left)?;
    Ok(())
}

#[cfg(any(feature = "png", feature = "jpeg", feature = "capi"))]
pub(crate) fn get_orientation_offset(exif: &[u8]) -> AvifResult<Option<usize>> {
    let mut temp_stream = IStream::create(exif);
    let tiff_offset = usize_from_u32(parse_exif_tiff_header_offset(&mut temp_stream)?)?;
    let tiff_data = exif
        .get(tiff_offset..)
        .ok_or(AvifError::InvalidExifPayload)?;
    let little_endian = tiff_data.first() == Some(&b'I');
    let mut stream = IStream::create(tiff_data);
    stream
        .skip(4)
        .map_err(AvifError::map_invalid_exif_payload)?; // skip tiff header

    let read_u16 = |stream: &mut IStream| -> AvifResult<u16> {
        (if little_endian { stream.read_u16_le() } else { stream.read_u16() })
            .map_err(AvifError::map_invalid_exif_payload)
    };
    let read_u32 = |stream: &mut IStream| -> AvifResult<u32> {
        (if little_endian { stream.read_u32_le() } else { stream.read_u32() })
            .map_err(AvifError::map_invalid_exif_payload)
    };

    let offset_to_0th_ifd = read_u32(&mut stream)?;
    stream.offset = usize_from_u32(offset_to_0th_ifd)?;

    let field_count = read_u16(&mut stream)?;
    for _ in 0..field_count {
        let tag = read_u16(&mut stream)?;
        let field_type = read_u16(&mut stream)?;
        let count = read_u32(&mut stream)?;
        let value_offset = read_u16(&mut stream)?;
        stream
            .skip(2)
            .map_err(AvifError::map_invalid_exif_payload)?;

        // Orientation tag is 0x0112, type is SHORT (3), count is 1.
        if tag == 0x0112 && field_type == 3 && count == 1 && (1..=8).contains(&value_offset) {
            // Offset to the least meaningful byte of value_offset.
            // In a 12-byte field, the value/offset starts at byte 8.
            // If it fits in 2 or 4 bytes, it's stored directly there.
            // Our stream.offset is at the end of the 12-byte field (after skip(2)).
            return Ok(Some(
                tiff_offset + stream.offset - if little_endian { 4 } else { 3 },
            ));
        }
    }
    Ok(None)
}

/// Parses the Exif orientation tag and returns `(irot_angle, imir_axis)`.
/// Returns `Err(AvifError::InvalidExifPayload)` if the Exif payload is invalid or truncated,
/// and `Ok((None, None))` if no valid orientation tag is present or the orientation is 1.
#[cfg(any(feature = "jpeg", feature = "capi"))]
pub(crate) fn parse_orientation(exif: &[u8]) -> AvifResult<(Option<u8>, Option<u8>)> {
    let Some(offset) = get_orientation_offset(exif)? else {
        return Ok((None, None));
    };
    let orientation = exif.get(offset).ok_or(AvifError::InvalidExifPayload)?;
    Ok(match orientation {
        2 => (None, Some(1)),
        3 => (Some(2), None),
        4 => (None, Some(0)),
        5 => (Some(1), Some(0)),
        6 => (Some(3), None),
        7 => (Some(3), Some(0)),
        8 => (Some(1), None),
        _ => (None, None),
    })
}

/// The return value is a tuple containing (irot_angle, imir_axis).
#[cfg(feature = "jpeg")]
pub(crate) fn get_orientation(exif: &[u8]) -> AvifResult<(Option<u8>, Option<u8>)> {
    Ok(parse_orientation(exif).unwrap_or((None, None)))
}

#[cfg(feature = "png")]
pub(crate) fn set_orientation(exif: &mut [u8], orientation: u8) -> AvifResult<()> {
    match get_orientation_offset(exif)? {
        Some(offset) => {
            *exif.get_mut(offset).ok_or(AvifError::InvalidExifPayload)? = orientation;
            Ok(())
        }
        None => {
            if orientation == 1 {
                Ok(())
            } else {
                Err(AvifError::NotImplemented)
            }
        }
    }
}

// Searches for the HDR headroom in the Exif metadata for JPEGs captured on iPhones.
// References:
// https://developer.apple.com/documentation/appkit/applying-apple-hdr-effect-to-your-photos
// https://www.media.mit.edu/pia/Research/deepview/exif.html
// https://www.cipa.jp/std/documents/download_e.html?CIPA_DC-008-2024-E
// https://exiftool.org/TagNames/EXIF.html
// Exif metadata consists of a list of IFDs (Image File Directory), each containing a list of tags.
// The first IFD (IFD0) is expected to contain a tag called ExifOffset (id 0x8769) which contains
// the offset to another IFD, the Exif IFD.
// The Exif IFD is expected to contain a tag called MakerNotes (id 0x927c) which contains an offset
// to proprietary notes data specific to the camera vendor. In the case of Apple, it consists of a
// header starting with 'Apple iOS'  etc. followed by another IFD. This last IFD contains the tags
// 33 and 48 which are used to compute the headroom.
#[cfg(feature = "jpeg")]
pub(crate) fn apple_headroom(exif: &[u8]) -> AvifResult<Option<f64>> {
    if exif.is_empty() {
        return Ok(None);
    }
    let tiff_offset = match parse_exif_tiff_header_offset(&mut IStream::create(exif)) {
        Ok(offset) => offset as usize,
        Err(_) => return Ok(None),
    };
    let tiff_data = exif
        .get(tiff_offset..)
        .ok_or(AvifError::InvalidExifPayload)?;
    if tiff_data.len() < 8 {
        return Ok(None);
    }

    let read_u16 = |stream: &mut IStream, is_big_endian: bool| -> AvifResult<u16> {
        if is_big_endian {
            stream.read_u16()
        } else {
            stream.read_u16_le()
        }
    };
    let read_u32 = |stream: &mut IStream, is_big_endian: bool| -> AvifResult<u32> {
        if is_big_endian {
            stream.read_u32()
        } else {
            stream.read_u32_le()
        }
    };

    let mut is_big_endian = *tiff_data.first().ok_or(AvifError::InvalidExifPayload)? == b'M';
    let mut stream = IStream::create(tiff_data);
    stream.skip(4)?; // skip tiff header
    let mut offset_to_ifd = read_u32(&mut stream, is_big_endian)?;
    let mut maker33: Option<f64> = None;
    let mut maker48: Option<f64> = None;
    let mut in_apple_maker_notes = false;

    let mut num_ifds = 0;
    while offset_to_ifd != 0 && num_ifds < 3 {
        num_ifds += 1;
        stream.offset = offset_to_ifd as usize;
        let mut offset_to_next_ifd_already_set = false;
        let field_count = read_u16(&mut stream, is_big_endian)?;
        for _ in 0..field_count {
            let tag_id = read_u16(&mut stream, is_big_endian)?;
            let data_format = read_u16(&mut stream, is_big_endian)?;
            stream.skip_u32()?; // num_components.
            let tag_data = read_u32(&mut stream, is_big_endian)?;

            if tag_id == 0x8769 {
                // Exif Offset
                stream.rewind(4)?;
                break;
            } else if tag_id == 0x927c {
                // Maker Notes
                let maker_notes_offset = tag_data as usize;
                if tiff_data.len() >= maker_notes_offset + 14 {
                    let maker_tag = tiff_data
                        .get(maker_notes_offset..maker_notes_offset + 14)
                        .ok_or(AvifError::InvalidExifPayload)?;
                    if maker_tag == b"Apple iOS\0\0\x01MM" {
                        offset_to_ifd = (maker_notes_offset + 14) as u32;
                        in_apple_maker_notes = true;
                        offset_to_next_ifd_already_set = true;
                        is_big_endian = true;
                        break;
                    }
                }
            } else if in_apple_maker_notes && (tag_id == 33 || tag_id == 48) && data_format == 10 {
                let start_of_maker_notes = offset_to_ifd as usize - 14;
                let tmp_offset = start_of_maker_notes + tag_data as usize;
                if tiff_data.len() >= tmp_offset + 8 {
                    let mut rational_stream = IStream::create(
                        tiff_data
                            .get(tmp_offset..)
                            .ok_or(AvifError::InvalidExifPayload)?,
                    );
                    let numerator = i32_from_u32(read_u32(&mut rational_stream, is_big_endian)?)?;
                    let denominator = read_u32(&mut rational_stream, is_big_endian)?;
                    if denominator != 0 {
                        let v = numerator as f64 / denominator as f64;
                        if tag_id == 33 {
                            maker33 = Some(v);
                        } else {
                            maker48 = Some(v);
                        }
                    }
                }
            }
        }

        if !offset_to_next_ifd_already_set {
            if stream.bytes_left()? < 4 {
                offset_to_ifd = 0;
            } else {
                offset_to_ifd = read_u32(&mut stream, is_big_endian)?;
            }
        }
    }

    if maker33.is_none() && maker48.is_none() {
        return Ok(None);
    }
    let m33 = maker33.unwrap_or(0.0);
    let m48 = maker48.unwrap_or(0.0);

    Ok(Some(if m33 < 1.0 {
        if m48 <= 0.01 {
            -20.0 * m48 + 1.8
        } else {
            -0.101 * m48 + 1.601
        }
    } else if m48 <= 0.01 {
        -70.0 * m48 + 3.0
    } else {
        -0.303 * m48 + 2.303
    }))
}

#[cfg(all(test, feature = "png"))]
mod tests {
    use super::*;

    // Little endian TIFF header followed by a 0th IFD containing an orientation tag.
    const EXIF: [u8; 26] = [
        b'I', b'I', 42, 0, // TIFF header
        8, 0, 0, 0, // Offset to the 0th IFD
        1, 0, // Number of directory entries
        0x12, 0x01, // Tag: Orientation
        3, 0, // Type: SHORT
        1, 0, 0, 0, // Count
        6, 0, 0, 0, // Value
        0, 0, 0, 0, // Offset to the next IFD
    ];
    const ORIENTATION_OFFSET: usize = 18;

    #[test]
    fn orientation_offset() {
        assert_eq!(get_orientation_offset(&EXIF), Ok(Some(ORIENTATION_OFFSET)));
        // The offset to the next IFD is not needed.
        assert_eq!(
            get_orientation_offset(&EXIF[..22]),
            Ok(Some(ORIENTATION_OFFSET))
        );
    }

    #[test]
    fn orientation_offset_truncated_exif() {
        for size in 0..22 {
            assert_eq!(
                get_orientation_offset(&EXIF[..size]),
                Err(AvifError::InvalidExifPayload),
                "size {size}"
            );
        }
    }

    #[test]
    fn orientation_offset_invalid_ifd_offset() {
        let mut exif = EXIF;
        exif[4] = 0xFF; // Offset to the 0th IFD beyond the end of the Exif payload.
        assert_eq!(
            get_orientation_offset(&exif),
            Err(AvifError::InvalidExifPayload)
        );
    }

    #[test]
    fn set_orientation_truncated_exif() {
        let mut exif = EXIF[..20].to_vec();
        assert_eq!(
            set_orientation(&mut exif, 1),
            Err(AvifError::InvalidExifPayload)
        );
        assert_eq!(exif, EXIF[..20]);
    }
}
