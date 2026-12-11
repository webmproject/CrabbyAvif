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
use crate::*;

#[forbid(unsafe_code)]
pub mod clap;
#[forbid(unsafe_code)]
pub mod error;
// Unsafe is required by `Pixels::from_raw_pointer_and_size` to wrap raw pixel buffer pointers
// from the C API and C codec wrappers into `PointerSlice`.
#[allow(unsafe_code)]
pub mod pixels;
pub mod reader;
pub mod writer;

// Some HEIF fractional fields can be negative, hence Fraction and UFraction.
// The denominator is always unsigned.

/// cbindgen:field-names=[n,d]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Fraction(pub i32, pub u32);

/// cbindgen:field-names=[n,d]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct UFraction(pub u32, pub u32);

impl Fraction {
    pub(crate) fn is_valid(&self) -> AvifResult<()> {
        match self.1 {
            0 => AvifError::invalid_argument(),
            _ => Ok(()),
        }
    }

    pub(crate) fn as_f64(&self) -> AvifResult<f64> {
        self.is_valid()?;
        Ok(self.0 as f64 / self.1 as f64)
    }
}

impl UFraction {
    pub(crate) fn is_valid(&self) -> AvifResult<()> {
        match self.1 {
            0 => AvifError::invalid_argument(),
            _ => Ok(()),
        }
    }

    fn from_f64(v: f64, max_n: u32) -> Option<Self> {
        if v.is_nan() || v < 0.0 || v > max_n as f64 {
            return None;
        }
        let max_d = if v == 0.0 { u32::MAX } else { (max_n as f64 / v).floor() as u32 };

        // Find the best approximation of v as a fraction using continued fractions:
        // https://en.wikipedia.org/wiki/Continued_fraction
        let mut d = 1u32;
        let mut prev_d = 0u32;
        let mut current_v = v - v.floor();
        // Most numbers should converge in less than ~20 iterations. The golden ratio is the worst
        // case and takes 39 iterations.
        for _ in 0..39 {
            let n_double = d as f64 * v;
            let n = n_double.round() as u32;
            if (n_double - n as f64).abs() == 0.0 {
                return Some(UFraction(n, d));
            }
            if current_v == 0.0 {
                return Some(UFraction(n, d));
            }
            current_v = 1.0 / current_v;
            let new_d = prev_d as f64 + current_v.floor() * d as f64;
            if new_d > max_d as f64 {
                return Some(UFraction(n, d));
            }
            prev_d = d;
            d = new_d as u32;
            current_v -= current_v.floor();
        }
        let n = (d as f64 * v).round() as u32;
        Some(UFraction(n, d))
    }
}

impl From<f32> for UFraction {
    fn from(v: f32) -> Self {
        UFraction::from_f64(v as f64, u32::MAX).unwrap_or_default()
    }
}

impl From<f64> for UFraction {
    fn from(v: f64) -> Self {
        UFraction::from_f64(v, u32::MAX).unwrap_or_default()
    }
}

impl From<f32> for Fraction {
    fn from(v: f32) -> Self {
        Fraction::from(v as f64)
    }
}

impl From<f64> for Fraction {
    fn from(v: f64) -> Self {
        match UFraction::from_f64(v.abs(), i32::MAX as u32) {
            Some(uf) => {
                let mut n = uf.0 as i32;
                if v < 0.0 {
                    n *= -1;
                }
                Fraction(n, uf.1)
            }
            None => Fraction::default(),
        }
    }
}

// 'clap' fractions do not follow this pattern: both numerators and denominators
// are used as i32, but they are signalled as u32 according to the specification
// as of 2024. This may be fixed in later versions of the specification, see
// https://github.com/AOMediaCodec/libavif/pull/1749#discussion_r1391612932.
/// cbindgen:field-names=[n,d]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct IFraction(pub i32, pub i32);

impl TryFrom<UFraction> for IFraction {
    type Error = AvifError;

    fn try_from(uf: UFraction) -> AvifResult<IFraction> {
        Ok(IFraction(uf.0 as i32, i32_from_u32(uf.1)?))
    }
}

impl IFraction {
    // This function is not used in all configurations.
    #[allow(dead_code)]
    pub(crate) fn is_valid(&self) -> AvifResult<()> {
        match self.1 {
            0 => AvifError::invalid_argument(),
            _ => Ok(()),
        }
    }

    fn gcd(a: i32, b: i32) -> i64 {
        let mut a = (a as i64).abs();
        let mut b = (b as i64).abs();
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    pub(crate) fn simplified(n: i32, d: i32) -> Self {
        let mut fraction = IFraction(n, d);
        fraction.simplify();
        fraction
    }

    pub(crate) fn simplify(&mut self) {
        let gcd = Self::gcd(self.0, self.1);
        if gcd > 1 {
            self.0 = (self.0 as i64 / gcd) as i32;
            self.1 = (self.1 as i64 / gcd) as i32;
        }
    }

    pub(crate) fn get_i32(&self) -> i32 {
        assert!(self.1 != 0);
        self.0 / self.1
    }

    pub(crate) fn get_u32(&self) -> AvifResult<u32> {
        u32_from_i32(self.get_i32())
    }

    pub(crate) fn is_integer(&self) -> bool {
        self.0 % self.1 == 0
    }

    fn common_denominator(&mut self, val: &mut IFraction) -> AvifResult<()> {
        self.simplify();
        if self.1 == val.1 {
            return Ok(());
        }
        let self_d = self.1;
        self.0 = self
            .0
            .checked_mul(val.1)
            .ok_or(AvifError::UnknownError("".into()))?;
        self.1 = self
            .1
            .checked_mul(val.1)
            .ok_or(AvifError::UnknownError("".into()))?;
        val.0 = val
            .0
            .checked_mul(self_d)
            .ok_or(AvifError::UnknownError("".into()))?;
        val.1 = val
            .1
            .checked_mul(self_d)
            .ok_or(AvifError::UnknownError("".into()))?;
        Ok(())
    }

    pub(crate) fn add(&mut self, val: &IFraction) -> AvifResult<()> {
        let mut val = *val;
        val.simplify();
        self.common_denominator(&mut val)?;
        self.0 = self
            .0
            .checked_add(val.0)
            .ok_or(AvifError::UnknownError("".into()))?;
        self.simplify();
        Ok(())
    }

    pub(crate) fn sub(&mut self, val: &IFraction) -> AvifResult<()> {
        let mut val = *val;
        val.simplify();
        self.common_denominator(&mut val)?;
        self.0 = self
            .0
            .checked_sub(val.0)
            .ok_or(AvifError::UnknownError("".into()))?;
        self.simplify();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fraction_from_float_edge_cases() {
        assert_eq!(UFraction::from(0.0f32), UFraction(0, 1));
        assert_eq!(UFraction::from(0.0f64), UFraction(0, 1));
        assert_eq!(UFraction::from(-1.0f64), UFraction(0, 0));
        assert_eq!(UFraction::from(f64::NAN), UFraction(0, 0));
        assert_eq!(UFraction::from(f64::INFINITY), UFraction(0, 0));
        assert_eq!(Fraction::from(0.0f64), Fraction(0, 1));
        assert_eq!(Fraction::from(-1.5f32), Fraction(-3, 2));
        assert_eq!(Fraction::from(-1.5f64), Fraction(-3, 2));
        let log2_1_9 = Fraction::from(1.9f64.log2());
        assert!(log2_1_9.0 > 0 && log2_1_9.1 > 0);
        assert!(((log2_1_9.0 as f64 / log2_1_9.1 as f64) - 1.9f64.log2()).abs() < 1e-9);
        let near_neg_one = Fraction::from(-(2_147_483_648.0 / 2_147_483_649.0));
        assert!(near_neg_one.0 < 0 && near_neg_one.1 > 0);
        assert_eq!(Fraction::from(f64::NAN), Fraction(0, 0));
        assert_eq!(Fraction::from(f64::NEG_INFINITY), Fraction(0, 0));
    }

    #[test]
    fn ifraction_gcd_i32_min() {
        assert_eq!(IFraction::simplified(i32::MIN, 1), IFraction(i32::MIN, 1));
        assert_eq!(IFraction::simplified(1, i32::MIN), IFraction(1, i32::MIN));
        assert_eq!(
            IFraction::simplified(i32::MIN, 2),
            IFraction(i32::MIN / 2, 1)
        );
        assert_eq!(IFraction::simplified(i32::MIN, i32::MIN), IFraction(-1, -1));
        assert_eq!(IFraction::simplified(i32::MIN, 0), IFraction(-1, 0));
        assert_eq!(IFraction::simplified(0, i32::MIN), IFraction(0, -1));

        let mut f = IFraction(i32::MIN + 1, 1);
        assert!(f.sub(&IFraction(1, 1)).is_ok());
        assert_eq!(f, IFraction(i32::MIN, 1));

        let mut g = IFraction(i32::MIN + 1, 1);
        assert!(g.add(&IFraction(-1, 1)).is_ok());
        assert_eq!(g, IFraction(i32::MIN, 1));
    }
}
