// Copyright 2026 Google LLC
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

//! Output sink: optional film grain, crop and downscale of the finished
//! rows produced by the decoding pipeline.

use crate::decoder::av1::decode::{PlaneRows, RowSink};
use crate::decoder::av1::dsp::film_grain::FilmGrain;
use crate::decoder::av1::error::{Error, Result};
use crate::decoder::av1::pixel::Pixel;
use crate::decoder::av1::scale::PlaneScaler;
use crate::internal_utils::{create_vec_exact, TryClone, VecExtension};
use crate::AvifResult;

/// A plane of output samples.
#[cfg_attr(test, derive(Clone))]
#[derive(Debug, PartialEq, Eq)]
pub struct Plane<T> {
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    /// Index of sample (0, 0) in `data` (0 for the planes produced by the
    /// decoder).
    pub offset: usize,
    pub data: Vec<T>,
}

impl<T: Copy> TryClone for Plane<T> {
    fn try_clone(&self) -> AvifResult<Self> {
        Ok(Self {
            width: self.width,
            height: self.height,
            stride: self.stride,
            offset: self.offset,
            data: self.data.try_clone()?,
        })
    }
}

impl<T: Copy + Default> Plane<T> {
    pub fn new(width: usize, height: usize) -> Result<Self> {
        let len = width.checked_mul(height).ok_or(Error::OutOfMemory)?;
        Ok(Self {
            width,
            height,
            stride: width,
            offset: 0,
            data: try_vec_exact!(T::default(); len)?,
        })
    }

    /// The samples from (0, 0) on, rows `stride` apart.
    pub fn samples(&self) -> &[T] {
        &self.data[self.offset..]
    }

    pub fn samples_mut(&mut self) -> &mut [T] {
        &mut self.data[self.offset..]
    }

    pub fn row(&self, y: usize) -> &[T] {
        let i = self.offset + y * self.stride;
        &self.data[i..i + self.width]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        let i = self.offset + y * self.stride;
        &mut self.data[i..i + self.width]
    }
}

/// Crop rectangle of one plane (in plane samples).
#[derive(Clone, Copy, Debug, Default)]
pub struct PlaneCrop {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

pub struct OutputSink<T: Pixel> {
    crops: [PlaneCrop; 3],
    out_dims: [(usize, usize); 3],
    scalers: [Option<Box<PlaneScaler>>; 3],
    scale_row: Vec<u16>,
    pub planes: Vec<Plane<T>>,
    grain: Option<Box<GrainStage<T>>>,
    /// The output planes are the whole frame (no crop or scaling), so
    /// grain is applied in place there instead of in `GrainStage::buf`.
    grain_in_place: bool,
    /// The output is the whole frame (no crop or scaling).
    full: bool,
    /// Next row expected per plane.
    next_y: [usize; 3],
}

struct GrainStage<T> {
    fg: FilmGrain,
    frame_w: usize,
    frame_h: usize,
    sub_y: usize,
    num_planes: usize,
    /// Buffered full-width rows per plane, starting at luma row `y0`.
    buf: [Vec<T>; 3],
    widths: [usize; 3],
    y0: usize,
    rows: usize,
}

impl<T: Pixel> GrainStage<T> {
    fn apply_to_planes(&mut self, planes: &mut [Plane<T>], chunk: usize) {
        let sub_y = self.sub_y;
        let y0 = self.y0;
        match planes {
            [p0] => {
                let strides = [p0.stride];
                let off = y0 * strides[0];
                let mut refs = [&mut p0.samples_mut()[off..]];
                self.fg
                    .apply_band(&mut refs, &strides, y0, chunk, self.frame_w, self.frame_h);
            }
            [p0, p1, p2] => {
                let strides = [p0.stride, p1.stride, p2.stride];
                let off0 = y0 * strides[0];
                let off1 = (y0 >> sub_y) * strides[1];
                let off2 = (y0 >> sub_y) * strides[2];
                let mut refs = [
                    &mut p0.samples_mut()[off0..],
                    &mut p1.samples_mut()[off1..],
                    &mut p2.samples_mut()[off2..],
                ];
                self.fg
                    .apply_band(&mut refs, &strides, y0, chunk, self.frame_w, self.frame_h);
            }
            _ => {}
        }
    }
}

impl<T: Pixel> OutputSink<T> {
    /// `plane_dims`: full frame plane sizes; `crops`: crop per plane;
    /// `out_dims`: output size per plane (equal to the crop size if no
    /// scaling).
    pub fn new(
        plane_dims: &[(usize, usize)],
        crops: [PlaneCrop; 3],
        out_dims: [(usize, usize); 3],
        grain: Option<(FilmGrain, usize)>,
    ) -> Result<Self> {
        let np = plane_dims.len();
        if np != 1 && np != 3 {
            return Err(Error::Invalid("unexpected plane count"));
        }
        let mut scalers = [None, None, None];
        let mut full = true;
        let mut max_scale_w = 0usize;
        for p in 0..np {
            let c = crops[p];
            let (ow, oh) = out_dims[p];
            let (w, h) = plane_dims[p];
            if ow != c.w || oh != c.h {
                scalers[p] = Some(Box::new(PlaneScaler::new(c.w, c.h, ow, oh)?));
                max_scale_w = max_scale_w.max(c.w);
                full = false;
            } else if c.x0 != 0 || c.y0 != 0 || c.w != w || c.h != h {
                full = false;
            }
        }
        // When `full` is set, `decode_frame` hands its planes to
        // `finish` instead of calling `push` (unless superres is active,
        // in which case `forward` allocates on first use).
        let planes = if full {
            Vec::new()
        } else {
            let mut v = create_vec_exact(np)?;
            for &(ow, oh) in &out_dims[..np] {
                v.try_push(Plane::new(ow, oh)?)?;
            }
            v
        };
        let grain_in_place = full && grain.is_some();
        let grain = match grain {
            Some((fg, sub_y)) => {
                let mut buf: [Vec<T>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut widths = [0usize; 3];
                for (p, &(w, _)) in plane_dims.iter().enumerate() {
                    widths[p] = w;
                    if !grain_in_place {
                        let len = w.checked_mul(96).ok_or(Error::OutOfMemory)?;
                        buf[p] = try_vec_exact!(T::default(); len)?;
                    }
                }
                Some(Box::new(GrainStage {
                    fg,
                    frame_w: plane_dims[0].0,
                    frame_h: plane_dims[0].1,
                    sub_y,
                    num_planes: np,
                    buf,
                    widths,
                    y0: 0,
                    rows: 0,
                }))
            }
            None => None,
        };
        let scale_row =
            if max_scale_w > 0 { try_vec_exact!(0u16; max_scale_w)? } else { Vec::new() };
        Ok(Self {
            next_y: [0; 3],
            crops,
            out_dims,
            scalers,
            scale_row,
            planes,
            grain,
            grain_in_place,
            full,
        })
    }

    fn forward(&mut self, bands: &[PlaneRows<'_, T>]) -> Result<()> {
        if self.planes.is_empty() {
            let mut v = create_vec_exact(bands.len())?;
            for &(ow, oh) in &self.out_dims[..bands.len()] {
                v.try_push(Plane::new(ow, oh)?)?;
            }
            self.planes = v;
        }
        for (p, b) in bands.iter().enumerate() {
            self.next_y[p] = b.y0 + b.h;
            let c = self.crops[p];
            for i in 0..b.h {
                let y = b.y0 + i;
                if y < c.y0 || y >= c.y0 + c.h {
                    continue;
                }
                let row = &b.data[i * b.stride + c.x0..i * b.stride + c.x0 + c.w];
                let out = &mut self.planes[p];
                match &mut self.scalers[p] {
                    Some(s) => {
                        let ow = out.width;
                        let scaled_in = &mut self.scale_row[..c.w];
                        for (d, v) in scaled_in.iter_mut().zip(row) {
                            *d = v.to_u16();
                        }
                        s.push_row(scaled_in, |oy, r| {
                            let dst = &mut out.data[oy * ow..(oy + 1) * ow];
                            for (d, &v) in dst.iter_mut().zip(r.iter()) {
                                *d = T::from_i32(v as i32);
                            }
                        });
                    }
                    None => out.row_mut(y - c.y0).copy_from_slice(row),
                }
            }
        }
        Ok(())
    }
}

impl<T: Pixel> RowSink<T> for OutputSink<T> {
    fn wants_frame(&self) -> bool {
        // Full frame output without scaling (`grain_in_place` without
        // grain).
        self.full
    }

    fn wants_rows_final(&self) -> bool {
        self.full && self.grain.is_some()
    }

    fn finish(&mut self, mut planes: Vec<Plane<T>>) -> Result<()> {
        debug_assert!(self.full);
        if let Some(g) = self.grain.as_mut() {
            // Rows not yet handled by `rows_final` (all of them if the
            // decoder did not call it).
            if g.y0 < g.frame_h {
                let chunk = g.frame_h - g.y0;
                g.apply_to_planes(&mut planes, chunk);
                g.y0 = g.frame_h;
            }
        }
        self.planes = planes;
        Ok(())
    }

    fn rows_final(&mut self, planes: &mut [&mut [T]], strides: &[usize], y_end: usize) {
        if !self.full {
            return;
        }
        let Some(g) = self.grain.as_mut() else {
            return;
        };
        // Film grain works on 32 luma row blocks.
        let y_end = y_end.min(g.frame_h);
        if y_end <= g.y0 {
            return;
        }
        let chunk = if y_end == g.frame_h { y_end - g.y0 } else { (y_end - g.y0) / 32 * 32 };
        if chunk == 0 {
            return;
        }
        let sub_y = g.sub_y;
        let y0 = g.y0;
        match planes {
            [p0] => {
                let mut refs = [&mut p0[y0 * strides[0]..]];
                g.fg.apply_band(&mut refs, strides, y0, chunk, g.frame_w, g.frame_h);
            }
            [p0, p1, p2] => {
                let mut refs = [
                    &mut p0[y0 * strides[0]..],
                    &mut p1[(y0 >> sub_y) * strides[1]..],
                    &mut p2[(y0 >> sub_y) * strides[2]..],
                ];
                g.fg.apply_band(&mut refs, strides, y0, chunk, g.frame_w, g.frame_h);
            }
            _ => return,
        }
        g.y0 += chunk;
    }

    fn push(&mut self, bands: &[PlaneRows<'_, T>]) -> Result<()> {
        let Some(g) = self.grain.as_mut() else {
            return self.forward(bands);
        };
        if self.grain_in_place {
            // Output planes are the full frame: copy the rows there and
            // apply the grain in place to every complete 32 row block.
            self.forward(bands)?;
            let OutputSink { planes, grain, .. } = self;
            let g = grain.as_mut().unwrap();
            g.rows += bands[0].h;
            let end = g.y0 + g.rows == g.frame_h;
            let chunk = if end { g.rows } else { g.rows / 32 * 32 };
            if chunk == 0 {
                return Ok(());
            }
            g.apply_to_planes(planes, chunk);
            g.y0 += chunk;
            g.rows -= chunk;
            return Ok(());
        }
        // Append to the grain buffer. Film grain works on 32 luma row
        // blocks: when output starts in the middle of the frame (region
        // decode), rows up to the next multiple of 32 are dropped (they are
        // above the requested region).
        let mut skip = 0;
        if g.rows == 0 && bands[0].y0 != g.y0 {
            g.y0 = bands[0].y0;
            skip = (32 - g.y0 % 32) % 32;
            skip = skip.min(bands[0].h);
            g.y0 += skip;
        }
        let luma_h = bands[0].h - skip;
        for (p, b) in bands.iter().enumerate() {
            let w = g.widths[p];
            let sy = if p > 0 { g.sub_y } else { 0 };
            let pskip = skip >> sy;
            let at = (g.rows >> sy) * w;
            let h = b.h - pskip;
            let need = h
                .checked_mul(w)
                .and_then(|n| at.checked_add(n))
                .ok_or(Error::OutOfMemory)?;
            if g.buf[p].len() < need {
                g.buf[p].try_resize(need, T::default())?;
            }
            for i in 0..h {
                let si = (i + pskip) * b.stride;
                g.buf[p][at + i * w..at + (i + 1) * w].copy_from_slice(&b.data[si..si + w]);
            }
        }
        g.rows += luma_h;
        // Process complete 32-row chunks (or everything at the frame end).
        let end = g.y0 + g.rows == g.frame_h;
        let chunk = if end { g.rows } else { g.rows / 32 * 32 };
        if chunk == 0 {
            return Ok(());
        }
        let np = g.num_planes;
        let sub_y = g.sub_y;
        let y0 = g.y0;
        let widths = g.widths;
        let frame_w = g.frame_w;
        let frame_h = g.frame_h;
        match &mut g.buf[..np] {
            [b0] => {
                let mut refs = [&mut b0[..]];
                g.fg.apply_band(&mut refs, &widths[..1], y0, chunk, frame_w, frame_h);
            }
            [b0, b1, b2] => {
                let mut refs = [&mut b0[..], &mut b1[..], &mut b2[..]];
                g.fg.apply_band(&mut refs, &widths[..3], y0, chunk, frame_w, frame_h);
            }
            _ => return Err(Error::Invalid("unexpected plane count")),
        }
        let mut out_bands = [(0usize, 0usize, 0usize); 3];
        for p in 0..np {
            let sy = if p > 0 { sub_y } else { 0 };
            let py0 = y0 >> sy;
            let py1 = if end { (y0 + chunk + sy) >> sy } else { (y0 + chunk) >> sy };
            out_bands[p] = (py0, py1 - py0, widths[p]);
        }
        let bufs = std::mem::take(&mut g.buf);
        let fwd_res = {
            let make_row = |p: usize| PlaneRows {
                y0: out_bands[p].0,
                h: out_bands[p].1,
                w: out_bands[p].2,
                data: &bufs[p][..],
                stride: out_bands[p].2,
            };
            if np == 1 {
                self.forward(&[make_row(0)])
            } else {
                self.forward(&[make_row(0), make_row(1), make_row(2)])
            }
        };
        let g = self.grain.as_mut().unwrap();
        g.buf = bufs;
        fwd_res?;
        // Drop the forwarded rows.
        for (p, b) in g.buf[..np].iter_mut().enumerate() {
            let sy = if p > 0 { sub_y } else { 0 };
            let w = widths[p];
            let drop = out_bands[p].1 * w;
            let keep = ((g.rows >> sy) * w).saturating_sub(drop);
            b.copy_within(drop..drop + keep, 0);
        }
        g.y0 += chunk;
        g.rows -= chunk;
        Ok(())
    }
}
