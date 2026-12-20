//! Portable reference kernels.
//!
//! Floating-point loops add sequentially in `f32`; without fast-math the
//! compiler cannot reorder them, so they stay scalar and serve as the naive
//! baseline in benchmarks. Integer loops may be auto-vectorised by LLVM.

use core::slice;

use half::{bf16, f16};

use crate::{cosine_from_parts, cosine_from_parts_f64};

/// # Safety
/// `a` and `b` must be valid for `n` reads.
unsafe fn pair<'a, T>(a: *const T, b: *const T, n: usize) -> (&'a [T], &'a [T]) {
    // SAFETY: guaranteed by the caller.
    unsafe { (slice::from_raw_parts(a, n), slice::from_raw_parts(b, n)) }
}

pub(crate) unsafe fn dot<T: Copy + Into<f32>>(a: *const T, b: *const T, n: usize) -> f32 {
    let (a, b) = unsafe { pair(a, b, n) };
    a.iter()
        .zip(b)
        .fold(0.0, |s, (&x, &y)| s + x.into() * y.into())
}

pub(crate) unsafe fn l2sq<T: Copy + Into<f32>>(a: *const T, b: *const T, n: usize) -> f32 {
    let (a, b) = unsafe { pair(a, b, n) };
    a.iter().zip(b).fold(0.0, |s, (&x, &y)| {
        let d = x.into() - y.into();
        s + d * d
    })
}

pub(crate) unsafe fn cosine<T: Copy + Into<f32>>(a: *const T, b: *const T, n: usize) -> f32 {
    let (a, b) = unsafe { pair(a, b, n) };
    let (mut ab, mut aa, mut bb) = (0.0_f32, 0.0_f32, 0.0_f32);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x.into(), y.into());
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    cosine_from_parts(ab as f64, aa as f64, bb as f64)
}

pub(crate) unsafe fn dot_i8(a: *const i8, b: *const i8, n: usize) -> i64 {
    let (a, b) = unsafe { pair(a, b, n) };
    a.iter().zip(b).map(|(&x, &y)| x as i64 * y as i64).sum()
}

pub(crate) unsafe fn l2sq_i8(a: *const i8, b: *const i8, n: usize) -> u64 {
    let (a, b) = unsafe { pair(a, b, n) };
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = (x as i64 - y as i64).unsigned_abs();
            d * d
        })
        .sum()
}

pub(crate) unsafe fn cosine_i8(a: *const i8, b: *const i8, n: usize) -> f32 {
    let (a, b) = unsafe { pair(a, b, n) };
    let (mut ab, mut aa, mut bb) = (0_i64, 0_i64, 0_i64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as i64, y as i64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    cosine_from_parts(ab as f64, aa as f64, bb as f64)
}

pub(crate) unsafe fn hamming_bits(a: *const u8, b: *const u8, n: usize) -> u64 {
    let (a, b) = unsafe { pair(a, b, n) };
    let (wa, ra) = a.as_chunks::<8>();
    let (wb, rb) = b.as_chunks::<8>();
    let words = wa
        .iter()
        .zip(wb)
        .map(|(x, y)| (u64::from_ne_bytes(*x) ^ u64::from_ne_bytes(*y)).count_ones() as u64);
    let bytes = ra.iter().zip(rb).map(|(x, y)| (x ^ y).count_ones() as u64);
    words.sum::<u64>() + bytes.sum::<u64>()
}

/// # Safety
/// `a` and `b` must be valid for `n` reads.
pub(crate) unsafe fn dot_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    let (a, b) = unsafe { pair(a, b, n) };
    // The product of two f32 values is exact in f64, so each step rounds
    // once. Not `sum()`, which starts from -0.0: the SIMD kernels start from
    // +0.0, and an all-zero sum must have the same sign on every backend.
    a.iter()
        .zip(b)
        .fold(0.0, |s, (&x, &y)| s + x as f64 * y as f64)
}

/// # Safety
/// `a` and `b` must be valid for `n` reads.
pub(crate) unsafe fn l2sq_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    let (a, b) = unsafe { pair(a, b, n) };
    a.iter().zip(b).fold(0.0, |s, (&x, &y)| {
        let d = x as f64 - y as f64;
        s + d * d
    })
}

/// # Safety
/// `a` and `b` must be valid for `n` reads.
pub(crate) unsafe fn cosine_f32_f64(a: *const f32, b: *const f32, n: usize) -> f64 {
    let (a, b) = unsafe { pair(a, b, n) };
    let (mut ab, mut aa, mut bb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    cosine_from_parts_f64(ab, aa, bb)
}

x4_by_pairs! {
    dot_f32_f64_x4(f32) -> f64 = dot_f32_f64;
    l2sq_f32_f64_x4(f32) -> f64 = l2sq_f32_f64;
    cosine_f32_f64_x4(f32) -> f64 = cosine_f32_f64;
    dot_f32_x4(f32) -> f32 = dot::<f32>;
    l2sq_f32_x4(f32) -> f32 = l2sq::<f32>;
    cosine_f32_x4(f32) -> f32 = cosine::<f32>;
    dot_f16_x4(f16) -> f32 = dot::<f16>;
    l2sq_f16_x4(f16) -> f32 = l2sq::<f16>;
    cosine_f16_x4(f16) -> f32 = cosine::<f16>;
    dot_bf16_x4(bf16) -> f32 = dot::<bf16>;
    l2sq_bf16_x4(bf16) -> f32 = l2sq::<bf16>;
    cosine_bf16_x4(bf16) -> f32 = cosine::<bf16>;
    dot_i8_x4(i8) -> i64 = dot_i8;
    l2sq_i8_x4(i8) -> u64 = l2sq_i8;
    cosine_i8_x4(i8) -> f32 = cosine_i8;
    hamming_bits_x4(u8) -> u64 = hamming_bits;
}
