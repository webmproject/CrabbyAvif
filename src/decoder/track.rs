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

use crate::internal_utils::*;
use crate::parser::mp4box::ItemProperty;
use crate::parser::mp4box::MetaBox;
use crate::*;

use std::num::NonZero;
use std::sync::OnceLock;

#[derive(Debug, Default)]
pub struct Track {
    pub id: u32,
    pub aux_for_id: Vec<u32>,
    pub prem_by_id: Option<u32>,
    pub media_timescale: u32,
    pub media_duration: u64,
    pub track_duration: u64,
    pub segment_duration: u64,
    pub is_repeating: bool,
    pub width: u32,
    pub height: u32,
    pub sample_table: Option<SampleTable>,
    pub elst_seen: bool,
    pub meta: Option<MetaBox>,
    pub handler_type: FourCC,
}

impl Track {
    pub(crate) fn check_limits(
        &self,
        size_limit: Option<NonZero<u32>>,
        dimension_limit: Option<NonZero<u32>>,
    ) -> bool {
        check_limits(self.width, self.height, size_limit, dimension_limit)
    }

    fn has_av1_samples(&self) -> bool {
        if let Some(sample_table) = &self.sample_table {
            self.id != 0 && !sample_table.chunk_offsets.is_empty() && sample_table.has_av1_sample()
        } else {
            false
        }
    }
    pub(crate) fn is_video_handler(&self) -> bool {
        // Handler types known to be associated with video content.
        self.handler_type == b"pict" || self.handler_type == b"vide" || self.handler_type == b"auxv"
    }
    pub(crate) fn is_aux(&self, primary_track_id: u32) -> bool {
        self.is_video_handler()
            && self.has_av1_samples()
            && self.aux_for_id.contains(&primary_track_id)
    }
    pub(crate) fn is_color(&self) -> bool {
        self.is_video_handler() && self.has_av1_samples() && self.aux_for_id.is_empty()
    }

    pub(crate) fn is_auxiliary_alpha(&self) -> bool {
        if let Some(properties) = self.get_properties() {
            if let Some(aux_type) = find_property!(properties, AuxiliaryType) {
                return is_auxiliary_type_alpha(aux_type);
            }
        }
        true // Assume alpha if no type is present
    }

    pub(crate) fn get_properties(&self) -> Option<&Vec<ItemProperty>> {
        self.sample_table.as_ref()?.get_properties()
    }

    pub(crate) fn repetition_count(&self) -> AvifResult<RepetitionCount> {
        if !self.elst_seen {
            return Ok(RepetitionCount::Unknown);
        }
        if self.is_repeating {
            if self.track_duration == u64::MAX {
                // If isRepeating is true and the track duration is unknown/indefinite, then set the
                // repetition count to infinite(Section 9.6.1 of ISO/IEC 23008-12 Part 12).
                return Ok(RepetitionCount::Infinite);
            } else {
                // Section 9.6.1. of ISO/IEC 23008-12 Part 12: 1, the entire edit list is repeated a
                // sufficient number of times to equal the track duration.
                //
                // Since libavif uses repetitionCount (which is 0-based), we subtract the value by 1
                // to derive the number of repetitions.
                assert!(self.segment_duration != 0);
                // We specifically check for trackDuration == 0 here and not when it is actually
                // read in order to accept files which inadvertently has a trackDuration of 0
                // without any edit lists.
                if self.track_duration == 0 {
                    return AvifError::bmff_parse_failed("invalid track duration 0");
                }
                let repetition_count: u64 = self.track_duration.div_ceil(self.segment_duration) - 1;
                return if repetition_count > i32::MAX as u64 {
                    Ok(RepetitionCount::Infinite)
                } else {
                    Ok(RepetitionCount::Finite(repetition_count as u32))
                };
            }
        }
        Ok(RepetitionCount::Finite(0))
    }

    pub(crate) fn image_timing(&self, image_index: u32) -> AvifResult<ImageTiming> {
        let sample_table = self.sample_table.as_ref().ok_or(AvifError::NoContent)?;
        let (pts_in_timescales, duration_in_timescales) =
            sample_table.image_timing_values(image_index)?;
        let mut image_timing = ImageTiming {
            timescale: self.media_timescale as u64,
            pts_in_timescales,
            duration_in_timescales,
            ..ImageTiming::default()
        };
        if image_timing.timescale > 0 {
            image_timing.pts =
                image_timing.pts_in_timescales as f64 / image_timing.timescale as f64;
            image_timing.duration =
                image_timing.duration_in_timescales as f64 / image_timing.timescale as f64;
        } else {
            image_timing.pts = 0.0;
            image_timing.duration = 0.0;
        }
        Ok(image_timing)
    }
}

#[derive(Debug)]
pub struct TimeToSample {
    pub sample_count: u32,
    pub sample_delta: u32,
}

// Section 8.7.4.3 of ISO/IEC 14496-12.
#[derive(Debug)]
pub struct SampleToChunk {
    pub first_chunk: u32, // 1-based
    pub samples_per_chunk: u32,
    pub sample_description_index: u32, // 1-based
}

#[derive(Debug, Default)]
pub struct SampleDescription {
    pub format: FourCC,
    pub properties: Vec<ItemProperty>,
}

impl SampleDescription {
    pub(crate) fn is_supported_format(&self) -> bool {
        match &self.format.0 {
            b"av01" => true,
            #[cfg(feature = "avm")]
            b"av02" => true,
            #[cfg(feature = "heic")]
            b"hvc1" => true,
            #[cfg(feature = "jpegxl")]
            b"hxlS" => true,
            _ => false,
        }
    }
}

#[derive(Debug)]
pub enum SampleSize {
    FixedSize(u32),
    Sizes(Vec<u32>),
}

impl Default for SampleSize {
    fn default() -> Self {
        Self::FixedSize(0)
    }
}

#[derive(Debug)]
struct TimingRun {
    start_sample: u64,
    start_pts: u64,
    sample_delta: u32,
}

#[derive(Debug)]
pub(crate) struct TimingIndex {
    runs: Vec<TimingRun>,
    overflow_at_sample: Option<u64>,
}

impl TimingIndex {
    fn build(time_to_sample: &[TimeToSample]) -> AvifResult<Self> {
        let mut runs = Vec::new();
        let mut max_index: u32 = 0;
        let mut pts: u64 = 0;
        let mut overflow_at_sample = None;
        let last_idx = time_to_sample.len().saturating_sub(1);
        for (i, tts) in time_to_sample.iter().enumerate() {
            if tts.sample_count == 0 && i < last_idx {
                continue;
            }
            let start_sample = u64::from(max_index);
            let Some(next_max_index) = max_index.checked_add(tts.sample_count) else {
                overflow_at_sample = Some(start_sample);
                break;
            };
            max_index = next_max_index;
            runs.try_push(TimingRun {
                start_sample,
                start_pts: pts,
                sample_delta: tts.sample_delta,
            })?;
            if i < last_idx {
                let count = u64::from(tts.sample_count);
                let delta = u64::from(tts.sample_delta);
                let Some(next_pts) = count
                    .checked_mul(delta)
                    .and_then(|add| pts.checked_add(add))
                else {
                    overflow_at_sample = Some(u64::from(max_index));
                    break;
                };
                pts = next_pts;
            }
        }
        Ok(Self {
            runs,
            overflow_at_sample,
        })
    }

    fn query(&self, image_index: u32) -> AvifResult<(u64, u64)> {
        let index = u64::from(image_index);
        if let Some(limit) = self.overflow_at_sample {
            if index >= limit {
                return AvifError::bmff_parse_failed("pts or sample count overflow");
            }
        }
        let pos = self.runs.partition_point(|run| run.start_sample <= index);
        let run = self
            .runs
            .get(pos.saturating_sub(1))
            .ok_or_else(|| AvifError::BmffParseFailed("empty timing index".into()))?;
        let remaining = index
            .checked_sub(run.start_sample)
            .ok_or_else(|| AvifError::BmffParseFailed("invalid timing index".into()))?;
        let delta = u64::from(run.sample_delta);
        let add = remaining
            .checked_mul(delta)
            .ok_or_else(|| AvifError::BmffParseFailed("pts overflow".into()))?;
        let pts = run
            .start_pts
            .checked_add(add)
            .ok_or_else(|| AvifError::BmffParseFailed("pts overflow".into()))?;
        Ok((pts, delta))
    }
}

#[derive(Debug, Default)]
pub struct SampleTable {
    pub chunk_offsets: Vec<u64>,
    pub sample_to_chunk: Vec<SampleToChunk>,
    pub sample_size: SampleSize,
    pub sync_samples: Vec<u32>,
    pub time_to_sample: Vec<TimeToSample>,
    pub sample_descriptions: Vec<SampleDescription>,
    pub(crate) timing_index: OnceLock<TimingIndex>,
}

impl SampleTable {
    pub(crate) fn has_av1_sample(&self) -> bool {
        self.sample_descriptions
            .iter()
            .any(|x| x.is_supported_format())
    }

    // Returns the number of samples in `chunk_index` while advancing a monotonic `cursor`.
    pub(crate) fn next_chunk_sample_count(
        sample_to_chunk: &[SampleToChunk],
        cursor: &mut usize,
        chunk_index: usize,
    ) -> u32 {
        let one_based = (chunk_index as u64).saturating_add(1);
        while let Some(next) = cursor
            .checked_add(1)
            .and_then(|next_idx| sample_to_chunk.get(next_idx))
        {
            if u64::from(next.first_chunk) <= one_based {
                *cursor += 1;
            } else {
                break;
            }
        }
        match sample_to_chunk.get(*cursor) {
            Some(entry) if u64::from(entry.first_chunk) <= one_based => entry.samples_per_chunk,
            _ => 0,
        }
    }

    pub(crate) fn get_properties(&self) -> Option<&Vec<ItemProperty>> {
        Some(
            &self
                .sample_descriptions
                .iter()
                .find(|x| x.is_supported_format())?
                .properties,
        )
    }

    pub(crate) fn sample_size(&self, index: usize) -> AvifResult<usize> {
        usize_from_u32(match &self.sample_size {
            SampleSize::FixedSize(size) => *size,
            SampleSize::Sizes(sizes) => {
                let Some(&size) = sizes.get(index) else {
                    return AvifError::bmff_parse_failed("not enough sampel sizes in the table");
                };
                size
            }
        })
    }

    // Computes `(pts_in_timescales, duration_in_timescales)` via binary search over cumulative
    // non-zero `time_to_sample` prefix runs in O(log M) per query.
    pub(crate) fn image_timing_values(&self, image_index: u32) -> AvifResult<(u64, u64)> {
        if self.time_to_sample.is_empty() {
            return Ok((u64::from(image_index), 1));
        }
        if let Some(index) = self.timing_index.get() {
            return index.query(image_index);
        }
        let built = TimingIndex::build(&self.time_to_sample)?;
        self.timing_index.get_or_init(|| built).query(image_index)
    }
}

/// cbindgen:rename-all=CamelCase
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ImageTiming {
    pub timescale: u64,
    pub pts: f64,
    pub pts_in_timescales: u64,
    pub duration: f64,
    pub duration_in_timescales: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_image_delta(table: &SampleTable, index: usize) -> AvifResult<u32> {
        let mut max_index: u32 = 0;
        for (i, tts) in table.time_to_sample.iter().enumerate() {
            checked_incr!(max_index, tts.sample_count);
            if index < max_index as usize || i == table.time_to_sample.len() - 1 {
                return Ok(tts.sample_delta);
            }
        }
        Ok(1)
    }

    fn reverse_scan_sample_count_of_chunk(table: &SampleTable, chunk_index: u32) -> u32 {
        for entry in table.sample_to_chunk.iter().rev() {
            if entry.first_chunk <= chunk_index + 1 {
                return entry.samples_per_chunk;
            }
        }
        0
    }

    #[test]
    fn image_timing_values_matches_linear_delta_sum() -> AvifResult<()> {
        let cases = [
            vec![],
            vec![TimeToSample {
                sample_count: 10,
                sample_delta: 33,
            }],
            vec![TimeToSample {
                sample_count: 0,
                sample_delta: 42,
            }],
            vec![
                TimeToSample {
                    sample_count: 0,
                    sample_delta: 99,
                },
                TimeToSample {
                    sample_count: 3,
                    sample_delta: 10,
                },
                TimeToSample {
                    sample_count: 0,
                    sample_delta: 77,
                },
                TimeToSample {
                    sample_count: 2,
                    sample_delta: 25,
                },
                TimeToSample {
                    sample_count: 0,
                    sample_delta: 88,
                },
            ],
        ];
        for time_to_sample in cases {
            let table = SampleTable {
                time_to_sample,
                ..SampleTable::default()
            };
            let mut expected_pts = 0u64;
            for idx in 0..10u32 {
                let expected_dur = u64::from(linear_image_delta(&table, idx as usize)?);
                assert_eq!(
                    table.image_timing_values(idx)?,
                    (expected_pts, expected_dur)
                );
                expected_pts += expected_dur;
            }
        }
        Ok(())
    }

    #[test]
    fn image_timing_values_overflow_and_max_index() -> AvifResult<()> {
        let overflowing = SampleTable {
            time_to_sample: vec![
                TimeToSample {
                    sample_count: u32::MAX,
                    sample_delta: 10,
                },
                TimeToSample {
                    sample_count: 1,
                    sample_delta: 20,
                },
            ],
            ..SampleTable::default()
        };
        assert_eq!(overflowing.image_timing_values(0)?, (0, 10));
        assert_eq!(
            overflowing.image_timing_values(u32::MAX - 1)?,
            ((u64::from(u32::MAX) - 1) * 10, 10)
        );
        assert!(matches!(
            overflowing.image_timing_values(u32::MAX),
            Err(AvifError::BmffParseFailed(_))
        ));

        let max_vals = SampleTable {
            time_to_sample: vec![TimeToSample {
                sample_count: u32::MAX,
                sample_delta: u32::MAX,
            }],
            ..SampleTable::default()
        };
        assert_eq!(
            max_vals.image_timing_values(u32::MAX)?,
            (
                u64::from(u32::MAX) * u64::from(u32::MAX),
                u64::from(u32::MAX)
            )
        );
        Ok(())
    }

    #[test]
    fn chunk_sample_count_cursor_matches_reverse_scan() {
        let table = SampleTable {
            sample_to_chunk: vec![
                SampleToChunk {
                    first_chunk: 1,
                    samples_per_chunk: 3,
                    sample_description_index: 1,
                },
                SampleToChunk {
                    first_chunk: 3,
                    samples_per_chunk: 1,
                    sample_description_index: 1,
                },
                SampleToChunk {
                    first_chunk: 6,
                    samples_per_chunk: 4,
                    sample_description_index: 1,
                },
            ],
            ..SampleTable::default()
        };
        let expected_counts = [3, 3, 1, 1, 1, 4, 4, 4, 4, 4];
        let mut cursor = 0usize;
        for (chunk_index, &expected_literal) in expected_counts.iter().enumerate() {
            let expected_reverse = reverse_scan_sample_count_of_chunk(&table, chunk_index as u32);
            let actual = SampleTable::next_chunk_sample_count(
                &table.sample_to_chunk,
                &mut cursor,
                chunk_index,
            );
            assert_eq!(actual, expected_literal);
            assert_eq!(actual, expected_reverse);
        }

        // Empty sample_to_chunk and edge cases.
        let empty = SampleTable::default();
        let mut cursor = 0usize;
        assert_eq!(
            SampleTable::next_chunk_sample_count(&empty.sample_to_chunk, &mut cursor, 0),
            0
        );

        let gap_and_adjacent = SampleTable {
            sample_to_chunk: vec![
                SampleToChunk {
                    first_chunk: 2,
                    samples_per_chunk: 5,
                    sample_description_index: 1,
                },
                SampleToChunk {
                    first_chunk: 3,
                    samples_per_chunk: 0,
                    sample_description_index: 1,
                },
                SampleToChunk {
                    first_chunk: u32::MAX,
                    samples_per_chunk: 7,
                    sample_description_index: 1,
                },
            ],
            ..SampleTable::default()
        };
        let mut cursor = 0usize;
        assert_eq!(
            SampleTable::next_chunk_sample_count(&gap_and_adjacent.sample_to_chunk, &mut cursor, 0),
            0
        );
        assert_eq!(
            SampleTable::next_chunk_sample_count(&gap_and_adjacent.sample_to_chunk, &mut cursor, 1),
            5
        );
        assert_eq!(
            SampleTable::next_chunk_sample_count(&gap_and_adjacent.sample_to_chunk, &mut cursor, 2),
            0
        );
        assert_eq!(
            SampleTable::next_chunk_sample_count(
                &gap_and_adjacent.sample_to_chunk,
                &mut cursor,
                (u32::MAX - 2) as usize,
            ),
            0
        );
        assert_eq!(
            SampleTable::next_chunk_sample_count(
                &gap_and_adjacent.sample_to_chunk,
                &mut cursor,
                (u32::MAX - 1) as usize,
            ),
            7
        );

        // Max cursor/chunk_index do not overflow.
        let mut max_cursor = usize::MAX;
        assert_eq!(
            SampleTable::next_chunk_sample_count(
                &gap_and_adjacent.sample_to_chunk,
                &mut max_cursor,
                usize::MAX,
            ),
            0
        );
    }

    #[test]
    fn repetition_count_indefinite_and_large_duration() -> AvifResult<()> {
        let mut track = Track {
            elst_seen: true,
            is_repeating: true,
            segment_duration: 1,
            track_duration: u64::MAX,
            ..Track::default()
        };
        assert_eq!(track.repetition_count()?, RepetitionCount::Infinite);

        // Largest finite value representable in C API's int32_t repetitionCount.
        track.track_duration = (i32::MAX as u64) + 1;
        assert_eq!(
            track.repetition_count()?,
            RepetitionCount::Finite(i32::MAX as u32)
        );

        // Values > i32::MAX must clamp to Infinite instead of wrapping negative in C API.
        for track_duration in [
            (i32::MAX as u64) + 2,
            u64::from(u32::MAX) - 1,
            u64::from(u32::MAX),
            u64::from(u32::MAX) + 1,
            u64::MAX - 1,
        ] {
            track.track_duration = track_duration;
            assert_eq!(
                track.repetition_count()?,
                RepetitionCount::Infinite,
                "track_duration={track_duration:#x}"
            );
        }

        // CBMC counterexample: track_dur=18446744073709547392, seg_dur=8589934464.
        track.track_duration = 18_446_744_073_709_547_392;
        track.segment_duration = 8_589_934_464;
        assert_eq!(track.repetition_count()?, RepetitionCount::Infinite);
        Ok(())
    }

    #[test]
    fn image_timing_values_large_alternating_table() -> AvifResult<()> {
        const FRAMES: u32 = 60_000;
        let mut time_to_sample = Vec::with_capacity(FRAMES as usize * 2);
        for i in 0..FRAMES {
            time_to_sample.push(TimeToSample {
                sample_count: 0,
                sample_delta: 999,
            });
            time_to_sample.push(TimeToSample {
                sample_count: 1,
                sample_delta: if i % 2 == 0 { 10 } else { 20 },
            });
        }
        let table = SampleTable {
            time_to_sample,
            ..SampleTable::default()
        };
        let start = std::time::Instant::now();
        for i in 0..FRAMES {
            let expected_pts = u64::from(i / 2) * 30 + u64::from(i % 2) * 10;
            let expected_delta = if i % 2 == 0 { 10 } else { 20 };
            assert_eq!(
                table.image_timing_values(i)?,
                (expected_pts, expected_delta)
            );
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "60000 image_timing_values queries took {elapsed:?}, expected sub-quadratic scaling"
        );
        Ok(())
    }
}
