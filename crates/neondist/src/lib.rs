//! Pure-Rust SIMD kernels for vector distances.
//!
//! `neondist` computes inner products, squared Euclidean distances, cosine
//! distances and Hamming distances between two equal-length vectors, or
//! between every row of one matrix and every row of another, using
//! hand-written NEON kernels on AArch64 (Apple Silicon, Graviton, Ampere) and
//! AVX2 + FMA + F16C kernels on x86-64, with a portable scalar fallback.
//!
//! The kernel set is chosen once at run time from the CPU's features; see
//! [`Kernels`] to inspect the choice, force a backend, or compare backends.
//!
//! ```
//! let a = [1.0_f32, 2.0, 3.0, 4.0];
//! let b = [4.0_f32, 3.0, 2.0, 1.0];
//! assert_eq!(neondist::dot_f32(&a, &b), 20.0);
//! assert_eq!(neondist::l2sq_f32(&a, &b), 20.0);
//!
//! // Pick the backend explicitly, for example to benchmark against scalar code.
//! let scalar = neondist::Kernels::scalar();
//! assert_eq!(scalar.dot_f32(&a, &b), 20.0);
//! println!("active backend: {}", neondist::Kernels::best().name());
//!
//! // Two queries against three rows, all of 2 dimensions, stored row after row.
//! let queries = [1.0_f32, 0.0, 0.0, 1.0];
//! let rows = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
//! let mut out = [0.0_f32; 2 * 3];
//! neondist::dot_f32_matrix(&queries, &rows, 2, &mut out);
//! assert_eq!(out, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
//! ```
//!
//! # Conventions
//!
//! * Every pairwise function panics if the two slices have different lengths.
//! * The `*_matrix` functions give, for every pair of rows, the same bits as
//!   the pairwise function on that pair, whatever the shapes.
//! * Floating-point kernels accumulate in `f32`; `f16` and `bf16` inputs are
//!   widened to `f32` exactly before arithmetic. Results can differ from a
//!   sequential sum in the last bits because SIMD kernels add in a different
//!   order.
//! * The `*_f32_f64` kernels widen `f32` inputs to `f64` and accumulate in
//!   `f64`. A product of two `f32` values is exact in `f64` and no finite
//!   input can overflow, so their error is that of an `f64` sum: use them for
//!   long vectors or sums with heavy cancellation.
//! * Integer kernels are exact for any length: lanes are widened to 64 bits
//!   before they can overflow.
//! * Cosine distance is `1 - cos(a, b)`, clamped to `[0, 2]`. It is `0` when
//!   both vectors are zero and `1` when exactly one is.

#![warn(missing_docs)]

/// Defines `*_x4` kernels that make four calls to a pairwise kernel: the
/// portable form, and the form for backends without a dedicated kernel.
macro_rules! x4_by_pairs {
    ($( $name:ident($T:ty) -> $R:ty = $pair:expr; )*) => {$(
        pub(crate) unsafe fn $name(q: *const $T, r: *const $T, stride: usize, n: usize) -> [$R; 4] {
            // SAFETY: the caller guarantees four rows of `n` elements, `stride` apart.
            [0, 1, 2, 3].map(|k| unsafe { $pair(q, r.add(k * stride), n) })
        }
    )*};
}

mod dispatch;
mod scalar;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

pub use dispatch::Kernels;
pub use half::{bf16, f16};

/// Builds `1 - ab / (|a| |b|)` from the three accumulated sums.
#[inline]
pub(crate) fn cosine_from_parts(ab: f64, aa: f64, bb: f64) -> f32 {
    cosine_from_parts_f64(ab, aa, bb) as f32
}

/// [`cosine_from_parts`] without the final rounding to `f32`.
#[inline]
pub(crate) fn cosine_from_parts_f64(ab: f64, aa: f64, bb: f64) -> f64 {
    // A NaN input makes `ab` NaN. Test it first: the zero-norm cases below
    // would otherwise return 1 when the other vector is zero.
    if ab.is_nan() || aa.is_nan() || bb.is_nan() {
        return f64::NAN;
    }
    if aa == 0.0 && bb == 0.0 {
        return 0.0;
    }
    if aa == 0.0 || bb == 0.0 {
        return 1.0;
    }
    (1.0 - ab / (aa.sqrt() * bb.sqrt())).clamp(0.0, 2.0)
}

macro_rules! free_fns {
    ($( $(#[$doc:meta])* $name:ident($T:ty) -> $R:ty; )*) => {$(
        $(#[$doc])*
        ///
        /// Uses [`Kernels::best`]. Panics if the slices differ in length.
        #[inline]
        pub fn $name(a: &[$T], b: &[$T]) -> $R {
            Kernels::best().$name(a, b)
        }
    )*};
}

free_fns! {
    /// Inner product of two `f32` vectors.
    dot_f32(f32) -> f32;
    /// Squared Euclidean distance between two `f32` vectors.
    l2sq_f32(f32) -> f32;
    /// Cosine distance between two `f32` vectors.
    cosine_f32(f32) -> f32;
    /// Inner product of two `f16` vectors, accumulated in `f32`.
    dot_f16(f16) -> f32;
    /// Squared Euclidean distance between two `f16` vectors, accumulated in `f32`.
    l2sq_f16(f16) -> f32;
    /// Cosine distance between two `f16` vectors, accumulated in `f32`.
    cosine_f16(f16) -> f32;
    /// Inner product of two `bf16` vectors, accumulated in `f32`.
    dot_bf16(bf16) -> f32;
    /// Squared Euclidean distance between two `bf16` vectors, accumulated in `f32`.
    l2sq_bf16(bf16) -> f32;
    /// Cosine distance between two `bf16` vectors, accumulated in `f32`.
    cosine_bf16(bf16) -> f32;
    /// Exact inner product of two `i8` vectors.
    dot_i8(i8) -> i64;
    /// Exact squared Euclidean distance between two `i8` vectors.
    l2sq_i8(i8) -> u64;
    /// Cosine distance between two `i8` vectors (sums are exact, the final
    /// division is done in `f64`).
    cosine_i8(i8) -> f32;
    /// Number of differing bits between two bit-packed vectors.
    hamming_bits(u8) -> u64;
    /// Inner product of two `f32` vectors, accumulated in `f64`.
    dot_f32_f64(f32) -> f64;
    /// Squared Euclidean distance between two `f32` vectors, accumulated in `f64`.
    l2sq_f32_f64(f32) -> f64;
    /// Cosine distance between two `f32` vectors, accumulated in `f64`.
    cosine_f32_f64(f32) -> f64;
}

macro_rules! free_matrix_fns {
    ($( $(#[$doc:meta])* $name:ident($T:ty) -> $R:ty; )*) => {$(
        $(#[$doc])*
        ///
        #[doc = concat!("Uses [`Kernels::best`]; see [`Kernels::", stringify!($name), "`] for the layout and panics.")]
        #[inline]
        pub fn $name(a: &[$T], b: &[$T], dim: usize, out: &mut [$R]) {
            Kernels::best().$name(a, b, dim, out)
        }
    )*};
}

free_matrix_fns! {
    /// Inner products between every row of `a` and every row of `b` (`f32`).
    dot_f32_matrix(f32) -> f32;
    /// Squared Euclidean distances between every row of `a` and every row of `b` (`f32`).
    l2sq_f32_matrix(f32) -> f32;
    /// Cosine distances between every row of `a` and every row of `b` (`f32`).
    cosine_f32_matrix(f32) -> f32;
    /// Inner products between every row of `a` and every row of `b` (`f16`).
    dot_f16_matrix(f16) -> f32;
    /// Squared Euclidean distances between every row of `a` and every row of `b` (`f16`).
    l2sq_f16_matrix(f16) -> f32;
    /// Cosine distances between every row of `a` and every row of `b` (`f16`).
    cosine_f16_matrix(f16) -> f32;
    /// Inner products between every row of `a` and every row of `b` (`bf16`).
    dot_bf16_matrix(bf16) -> f32;
    /// Squared Euclidean distances between every row of `a` and every row of `b` (`bf16`).
    l2sq_bf16_matrix(bf16) -> f32;
    /// Cosine distances between every row of `a` and every row of `b` (`bf16`).
    cosine_bf16_matrix(bf16) -> f32;
    /// Exact inner products between every row of `a` and every row of `b` (`i8`).
    dot_i8_matrix(i8) -> i64;
    /// Exact squared Euclidean distances between every row of `a` and every row of `b` (`i8`).
    l2sq_i8_matrix(i8) -> u64;
    /// Cosine distances between every row of `a` and every row of `b` (`i8`).
    cosine_i8_matrix(i8) -> f32;
    /// Hamming distances between every row of `a` and every row of `b`
    /// (bit-packed, `dim` in bytes).
    hamming_bits_matrix(u8) -> u64;
    /// Inner products between every row of `a` and every row of `b` (`f32`, accumulated in `f64`).
    dot_f32_f64_matrix(f32) -> f64;
    /// Squared Euclidean distances between every row of `a` and every row of `b` (`f32`, accumulated in `f64`).
    l2sq_f32_f64_matrix(f32) -> f64;
    /// Cosine distances between every row of `a` and every row of `b` (`f32`, accumulated in `f64`).
    cosine_f32_f64_matrix(f32) -> f64;
}
