//! Rules that one backend's result must satisfy for any input, checked against
//! an `f64` / `i64` reference and the scalar backend.
//!
//! Shared by `tests/differential.rs` and the fuzz targets in `fuzz/`, so no
//! rule may assume nicely distributed data.
//!
//! Integer kernels must be exact. A floating-point sum is checked according to
//! what its terms allow, whatever order the kernel adds them in:
//!
//! * a NaN term (NaN input, `inf * 0`, `inf - inf`) makes the result NaN;
//! * otherwise, if every finite term and their sum stay far below `f32::MAX`,
//!   terms that overflow f32 decide the result: `+inf` or `-inf` when they
//!   share a sign, a non-finite value when both signs occur (see
//!   [`expect_sum`]); with no such terms the result must lie within a rounding
//!   bound of the reference;
//! * otherwise partial sums may overflow in an order-dependent way, and only
//!   the NaN rule applies.

#![allow(dead_code)]

use neondist::{Kernels, bf16, f16};

const EPS: f64 = f32::EPSILON as f64;
/// Largest absolute rounding error of one operation in the f32 subnormal range.
const SUBNORMAL_ULP: f64 = 1.401_298_464_324_817e-45;
/// Below this, no order of adding the terms can overflow f32.
const SAFE: f64 = 1e37;
/// Above this, a term overflows f32 even when fused with a partial sum below `SAFE`.
const OVERFLOWS: f64 = 2.0 * f32::MAX as f64;
/// Squared norms at least this large are normal f32 numbers with full precision.
const NORMAL_NORM: f64 = 1e-30;

/// A floating-point element type with the three kernels that take it.
pub trait Float: Copy {
    const NAME: &'static str;
    fn widen(self) -> f64;
    /// `[dot, l2sq, cosine]` computed by `k`.
    fn run(k: &Kernels, a: &[Self], b: &[Self]) -> [f32; 3];
    /// Checks of further kernels that take this type.
    fn check_more(_k: &Kernels, _a: &[Self], _b: &[Self]) -> Result<(), String> {
        Ok(())
    }
}

impl Float for f32 {
    const NAME: &'static str = "f32";
    fn widen(self) -> f64 {
        self as f64
    }
    fn run(k: &Kernels, a: &[Self], b: &[Self]) -> [f32; 3] {
        [k.dot_f32(a, b), k.l2sq_f32(a, b), k.cosine_f32(a, b)]
    }
    fn check_more(k: &Kernels, a: &[Self], b: &[Self]) -> Result<(), String> {
        check_f32_f64(k, a, b)
    }
}

/// `2^e` for a normal `f64` exponent, built from its bits.
///
/// `f64::powi` does not promise an exact result, and Miri deliberately adds
/// error to it.
pub fn pow2(e: i32) -> f64 {
    assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Exact value of an `f16`, in software.
///
/// `half` converts with F16C instructions when they are enabled, which Miri
/// cannot run; the tests convert in software so that Miri can check the AVX2
/// kernels.
pub fn f16_to_f64(h: f16) -> f64 {
    let bits = h.to_bits();
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f64;
    match exp {
        0 => sign * man * pow2(-24),
        0x1f if man == 0.0 => sign * f64::INFINITY,
        0x1f => f64::NAN,
        e => sign * (1024.0 + man) * pow2(e - 25),
    }
}

/// `f32` to the nearest `f16` (ties to even), in software; see [`f16_to_f64`].
pub fn f16_from_f32(x: f32) -> f16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    let round = |value: u32, shift: u32| {
        let rem = value & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let q = value >> shift;
        if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        }
    };
    let out = if exp == 0xff {
        0x7c00
            | if man != 0 {
                0x200 | (man >> 13) as u16
            } else {
                0
            }
    } else {
        let e = exp - 127 + 15;
        if e >= 0x1f {
            0x7c00
        } else if e <= 0 {
            if e < -10 {
                0
            } else {
                round(man | 0x80_0000, (14 - e) as u32) as u16
            }
        } else {
            // A carry out of the mantissa correctly moves into the exponent.
            round(((e as u32) << 23) | man, 13) as u16
        }
    };
    f16::from_bits(sign | out)
}

impl Float for f16 {
    const NAME: &'static str = "f16";
    fn widen(self) -> f64 {
        f16_to_f64(self)
    }
    fn run(k: &Kernels, a: &[Self], b: &[Self]) -> [f32; 3] {
        [k.dot_f16(a, b), k.l2sq_f16(a, b), k.cosine_f16(a, b)]
    }
}

impl Float for bf16 {
    const NAME: &'static str = "bf16";
    fn widen(self) -> f64 {
        self.to_f64()
    }
    fn run(k: &Kernels, a: &[Self], b: &[Self]) -> [f32; 3] {
        [k.dot_bf16(a, b), k.l2sq_bf16(a, b), k.cosine_bf16(a, b)]
    }
}

/// What an f32 sum of some terms must come out as, whatever the order.
#[derive(Debug, Clone, Copy)]
enum Expect {
    Nan,
    PosInf,
    NegInf,
    /// `+inf`, `-inf` or NaN, depending on the order of additions.
    NotFinite,
    Near {
        value: f64,
        bound: f64,
    },
    Unconstrained,
}

/// Classifies the terms of a sum (computed exactly in f64 from f32 inputs).
///
/// An infinite input gives an infinite term in every order. A finite term too
/// large for f32 is different: a separate multiply rounds it to infinity, but
/// a fused multiply-add rounds only `x * y + s`, so `fma(x, y, +inf)` is
/// `+inf` even when `x * y` is a huge negative number. With overflowing terms
/// of both signs the result is therefore some non-finite value whose sign
/// depends on the order.
fn expect_sum(terms: impl Iterator<Item = f64>) -> Expect {
    let (mut nan, mut ambiguous) = (false, false);
    let (mut inf_pos, mut inf_neg, mut over_pos, mut over_neg) = (false, false, false, false);
    let (mut n, mut sum, mut abs) = (0_usize, 0.0_f64, 0.0_f64);
    for t in terms {
        n += 1;
        if t.is_nan() {
            nan = true;
        } else if t.is_infinite() {
            *(if t > 0.0 { &mut inf_pos } else { &mut inf_neg }) = true;
        } else if t.abs() > OVERFLOWS {
            *(if t > 0.0 {
                &mut over_pos
            } else {
                &mut over_neg
            }) = true;
        } else if t.abs() >= SAFE {
            ambiguous = true;
        } else {
            sum += t;
            abs += t.abs();
        }
    }
    let (pos, neg) = (inf_pos || over_pos, inf_neg || over_neg);
    if nan {
        Expect::Nan
    } else if ambiguous || abs >= SAFE {
        Expect::Unconstrained
    } else if inf_pos && inf_neg && !over_pos && !over_neg {
        Expect::Nan
    } else if pos && neg {
        Expect::NotFinite
    } else if pos {
        Expect::PosInf
    } else if neg {
        Expect::NegInf
    } else {
        let steps = (n + 8) as f64;
        Expect::Near {
            value: sum,
            bound: steps * (EPS * abs + SUBNORMAL_ULP),
        }
    }
}

fn check_sum(what: &str, got: f32, want: Expect) -> Result<(), String> {
    let ok = match want {
        Expect::Nan => got.is_nan(),
        Expect::PosInf => got == f32::INFINITY,
        Expect::NegInf => got == f32::NEG_INFINITY,
        Expect::NotFinite => !got.is_finite(),
        Expect::Near { value, bound } => (got as f64 - value).abs() <= bound,
        Expect::Unconstrained => true,
    };
    if ok {
        Ok(())
    } else {
        Err(format!("{what}: got {got:e}, want {want:?}"))
    }
}

/// Checks `dot`, `l2sq` and `cosine` of backend `k` on one pair of vectors.
pub fn check_float<T: Float>(k: &Kernels, a: &[T], b: &[T]) -> Result<(), String> {
    let x: Vec<f64> = a.iter().map(|v| v.widen()).collect();
    let y: Vec<f64> = b.iter().map(|v| v.widen()).collect();
    let [dot, l2sq, cos] = T::run(k, a, b);
    let ctx = |op: &str| format!("{} {op}_{} n={}", k.name(), T::NAME, a.len());
    let any_nan = x.iter().chain(&y).any(|v| v.is_nan());

    let pairs = || x.iter().zip(&y);
    check_sum(&ctx("dot"), dot, expect_sum(pairs().map(|(p, q)| p * q)))?;
    check_sum(
        &ctx("l2sq"),
        l2sq,
        expect_sum(pairs().map(|(p, q)| (p - q) * (p - q))),
    )?;

    let ab = expect_sum(pairs().map(|(p, q)| p * q));
    let aa = expect_sum(x.iter().map(|p| p * p));
    let bb = expect_sum(y.iter().map(|q| q * q));
    let in_range = (0.0..=2.0).contains(&cos);
    let ok = match (ab, aa, bb) {
        _ if any_nan => cos.is_nan(),
        (
            Expect::Near { value: ab, .. },
            Expect::Near { value: aa, .. },
            Expect::Near { value: bb, .. },
        ) => {
            if aa == 0.0 && bb == 0.0 {
                cos == 0.0
            } else if (aa == 0.0 && bb >= NORMAL_NORM) || (bb == 0.0 && aa >= NORMAL_NORM) {
                cos == 1.0
            } else if aa >= NORMAL_NORM && bb >= NORMAL_NORM {
                let want = (1.0 - ab / (aa.sqrt() * bb.sqrt())).clamp(0.0, 2.0);
                let steps = (x.len() + 8) as f64;
                (cos as f64 - want).abs() <= 4.0 * steps * EPS + 1e-6
            } else {
                in_range
            }
        }
        _ => cos.is_nan() || in_range,
    };
    if !ok {
        return Err(format!(
            "{}: got {cos:e}, sums ab={ab:?} aa={aa:?} bb={bb:?}",
            ctx("cosine")
        ));
    }
    T::check_more(k, a, b)
}

/// `f64` unit roundoff.
const EPS64: f64 = f64::EPSILON / 2.0;

/// What an `f64` sum of terms must come out as, whatever the order. The terms
/// are products or squared differences of `f32` values: none can overflow
/// `f64`, and neither can their sum, so only infinite and NaN terms decide a
/// non-finite result. The reference sum is compensated (`TwoSum`), far more
/// accurate than the kernel.
fn expect_wide(terms: impl Iterator<Item = f64>) -> Expect {
    let (mut nan, mut pos, mut neg) = (false, false, false);
    let (mut n, mut hi, mut lo, mut abs) = (0_usize, 0.0_f64, 0.0_f64, 0.0_f64);
    for t in terms {
        n += 1;
        if t.is_nan() {
            nan = true;
        } else if t == f64::INFINITY {
            pos = true;
        } else if t == f64::NEG_INFINITY {
            neg = true;
        } else {
            let s = hi + t;
            let bp = s - hi;
            lo += (hi - (s - bp)) + (t - bp);
            hi = s;
            abs += t.abs();
        }
    }
    if nan || (pos && neg) {
        Expect::Nan
    } else if pos {
        Expect::PosInf
    } else if neg {
        Expect::NegInf
    } else {
        Expect::Near {
            value: hi + lo,
            bound: (n + 8) as f64 * EPS64 * abs,
        }
    }
}

fn check_wide(what: &str, got: f64, want: Expect) -> Result<(), String> {
    let ok = match want {
        Expect::Nan => got.is_nan(),
        Expect::PosInf => got == f64::INFINITY,
        Expect::NegInf => got == f64::NEG_INFINITY,
        Expect::Near { value, bound } => (got - value).abs() <= bound,
        Expect::NotFinite => !got.is_finite(),
        Expect::Unconstrained => true,
    };
    if ok {
        Ok(())
    } else {
        Err(format!("{what}: got {got:e}, want {want:?}"))
    }
}

/// Checks the `f32` kernels that accumulate in `f64`. Their sums follow from
/// the terms alone, so infinities and NaN are fully determined.
pub fn check_f32_f64(k: &Kernels, a: &[f32], b: &[f32]) -> Result<(), String> {
    let ctx = |op: &str| format!("{} {op}_f32_f64 n={}", k.name(), a.len());
    let x: Vec<f64> = a.iter().map(|&v| v as f64).collect();
    let y: Vec<f64> = b.iter().map(|&v| v as f64).collect();
    let pairs = || x.iter().zip(&y);
    // Products of f32 values are exact in f64. A difference is not always
    // exact; the kernel rounds it as this reference does, then squares it.
    check_wide(
        &ctx("dot"),
        k.dot_f32_f64(a, b),
        expect_wide(pairs().map(|(p, q)| p * q)),
    )?;
    let l2 = expect_wide(pairs().map(|(p, q)| (p - q) * (p - q)));
    let l2 = match l2 {
        // Squaring a rounded difference adds up to one more rounding per term.
        Expect::Near { value, bound } => Expect::Near {
            value,
            bound: 2.0 * bound,
        },
        other => other,
    };
    check_wide(&ctx("l2sq"), k.l2sq_f32_f64(a, b), l2)?;

    let cos = k.cosine_f32_f64(a, b);
    let any_nan = x.iter().chain(&y).any(|v| v.is_nan());
    let ab = expect_wide(pairs().map(|(p, q)| p * q));
    let aa = expect_wide(x.iter().map(|p| p * p));
    let bb = expect_wide(y.iter().map(|q| q * q));
    let ok = match (ab, aa, bb) {
        _ if any_nan => cos.is_nan(),
        (
            Expect::Near { value: ab, .. },
            Expect::Near { value: aa, .. },
            Expect::Near { value: bb, .. },
        ) => {
            if aa == 0.0 && bb == 0.0 {
                cos == 0.0
            } else if aa == 0.0 || bb == 0.0 {
                cos == 1.0
            } else {
                let want = (1.0 - ab / (aa.sqrt() * bb.sqrt())).clamp(0.0, 2.0);
                let steps = (x.len() + 8) as f64;
                (cos - want).abs() <= 4.0 * steps * EPS64 + 1e-15
            }
        }
        // An infinite norm: the result is NaN or lies in [0, 2].
        _ => cos.is_nan() || (0.0..=2.0).contains(&cos),
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{}: got {cos:e}, sums ab={ab:?} aa={aa:?} bb={bb:?}",
            ctx("cosine")
        ))
    }
}

/// Checks the `i8` kernels of backend `k`: sums exact, cosine bit-identical to scalar.
pub fn check_i8(k: &Kernels, a: &[i8], b: &[i8]) -> Result<(), String> {
    let ctx = |op: &str| format!("{} {op}_i8 n={}", k.name(), a.len());
    let dot: i64 = a.iter().zip(b).map(|(&x, &y)| x as i64 * y as i64).sum();
    let l2sq: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64 - y as i64).pow(2) as u64)
        .sum();
    let got = k.dot_i8(a, b);
    if got != dot {
        return Err(format!("{}: got {got}, want {dot}", ctx("dot")));
    }
    let got = k.l2sq_i8(a, b);
    if got != l2sq {
        return Err(format!("{}: got {got}, want {l2sq}", ctx("l2sq")));
    }
    let (got, want) = (k.cosine_i8(a, b), Kernels::scalar().cosine_i8(a, b));
    if got.to_bits() != want.to_bits() {
        return Err(format!("{}: got {got:e}, scalar {want:e}", ctx("cosine")));
    }
    Ok(())
}

/// Checks `hamming_bits` of backend `k`: exact.
pub fn check_bits(k: &Kernels, a: &[u8], b: &[u8]) -> Result<(), String> {
    let want: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x ^ y).count_ones() as u64)
        .sum();
    let got = k.hamming_bits(a, b);
    if got == want {
        Ok(())
    } else {
        Err(format!(
            "{} hamming_bits n={}: got {got}, want {want}",
            k.name(),
            a.len()
        ))
    }
}
