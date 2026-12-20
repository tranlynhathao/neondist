//! Run-time selection of a kernel table.
//!
//! Each backend is a `static` table of `unsafe fn` pointers. A table that
//! needs CPU features is only handed out by [`Kernels::available`] after those
//! features were detected, which is what makes the safe methods sound.

use std::sync::OnceLock;

use half::{bf16, f16};

pub(crate) type FloatFn<T> = unsafe fn(*const T, *const T, usize) -> f32;
pub(crate) type DotI8Fn = unsafe fn(*const i8, *const i8, usize) -> i64;
pub(crate) type L2I8Fn = unsafe fn(*const i8, *const i8, usize) -> u64;
pub(crate) type BitsFn = unsafe fn(*const u8, *const u8, usize) -> u64;
pub(crate) type WideFn = unsafe fn(*const f32, *const f32, usize) -> f64;
/// One query against four rows `stride` elements apart, `n` elements each.
pub(crate) type X4Fn<T, R> = unsafe fn(*const T, *const T, usize, usize) -> [R; 4];

/// Bytes of `b` rows kept in cache while every row of `a` runs against them:
/// the L1 data cache of nearly every current core (32 KB or more). With 32
/// queries on the M1, the f32 and i8 kernels ran about 1.5 times as fast with
/// blocks of 32 to 96 KB as with 192 KB blocks, which only fit in L2; f16 and
/// bf16 ran about as fast (docs/perf-log/2026-12-20_apple-m1_matrix).
const BLOCK_BYTES: usize = 32 * 1024;

/// A set of distance kernels for one instruction-set backend.
///
/// Obtain one with [`Kernels::best`] (what the free functions use),
/// [`Kernels::scalar`], [`Kernels::by_name`] or [`Kernels::available`].
///
/// | name           | needs                         |
/// |----------------|-------------------------------|
/// | `scalar`       | nothing                       |
/// | `neon`         | AArch64 Advanced SIMD         |
/// | `neon-dotprod` | AArch64 Advanced SIMD + `dotprod` (ARMv8.2; all Apple M-series) |
/// | `neon-fhm`     | `neon-dotprod` + `fhm` (FMLAL; all Apple M-series) |
/// | `avx2`         | x86-64 AVX2 + FMA + F16C      |
///
/// `neon-dotprod` differs from `neon` only in the `i8` kernels, and
/// `neon-fhm` from `neon-dotprod` only in the `f16` dot and cosine kernels,
/// which return the same bits.
pub struct Kernels {
    pub(crate) name: &'static str,
    pub(crate) dot_f32: FloatFn<f32>,
    pub(crate) l2sq_f32: FloatFn<f32>,
    pub(crate) cosine_f32: FloatFn<f32>,
    pub(crate) dot_f16: FloatFn<f16>,
    pub(crate) l2sq_f16: FloatFn<f16>,
    pub(crate) cosine_f16: FloatFn<f16>,
    pub(crate) dot_bf16: FloatFn<bf16>,
    pub(crate) l2sq_bf16: FloatFn<bf16>,
    pub(crate) cosine_bf16: FloatFn<bf16>,
    pub(crate) dot_i8: DotI8Fn,
    pub(crate) l2sq_i8: L2I8Fn,
    pub(crate) cosine_i8: FloatFn<i8>,
    pub(crate) hamming_bits: BitsFn,
    pub(crate) dot_f32_f64: WideFn,
    pub(crate) l2sq_f32_f64: WideFn,
    pub(crate) cosine_f32_f64: WideFn,
    pub(crate) dot_f32_x4: X4Fn<f32, f32>,
    pub(crate) l2sq_f32_x4: X4Fn<f32, f32>,
    pub(crate) cosine_f32_x4: X4Fn<f32, f32>,
    pub(crate) dot_f16_x4: X4Fn<f16, f32>,
    pub(crate) l2sq_f16_x4: X4Fn<f16, f32>,
    pub(crate) cosine_f16_x4: X4Fn<f16, f32>,
    pub(crate) dot_bf16_x4: X4Fn<bf16, f32>,
    pub(crate) l2sq_bf16_x4: X4Fn<bf16, f32>,
    pub(crate) cosine_bf16_x4: X4Fn<bf16, f32>,
    pub(crate) dot_i8_x4: X4Fn<i8, i64>,
    pub(crate) l2sq_i8_x4: X4Fn<i8, u64>,
    pub(crate) cosine_i8_x4: X4Fn<i8, f32>,
    pub(crate) hamming_bits_x4: X4Fn<u8, u64>,
    // The same four f32 results, computed in a way that suits rows read from
    // main memory rather than from cache (see `all_pairs`).
    pub(crate) dot_f32_x4_stream: X4Fn<f32, f32>,
    pub(crate) l2sq_f32_x4_stream: X4Fn<f32, f32>,
    pub(crate) cosine_f32_x4_stream: X4Fn<f32, f32>,
    pub(crate) dot_f32_f64_x4: X4Fn<f32, f64>,
    pub(crate) l2sq_f32_f64_x4: X4Fn<f32, f64>,
    pub(crate) cosine_f32_f64_x4: X4Fn<f32, f64>,
}

impl core::fmt::Debug for Kernels {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Kernels").field("name", &self.name).finish()
    }
}

pub(crate) static SCALAR: Kernels = Kernels {
    name: "scalar",
    dot_f32: crate::scalar::dot::<f32>,
    l2sq_f32: crate::scalar::l2sq::<f32>,
    cosine_f32: crate::scalar::cosine::<f32>,
    dot_f16: crate::scalar::dot::<f16>,
    l2sq_f16: crate::scalar::l2sq::<f16>,
    cosine_f16: crate::scalar::cosine::<f16>,
    dot_bf16: crate::scalar::dot::<bf16>,
    l2sq_bf16: crate::scalar::l2sq::<bf16>,
    cosine_bf16: crate::scalar::cosine::<bf16>,
    dot_i8: crate::scalar::dot_i8,
    l2sq_i8: crate::scalar::l2sq_i8,
    cosine_i8: crate::scalar::cosine_i8,
    hamming_bits: crate::scalar::hamming_bits,
    dot_f32_f64: crate::scalar::dot_f32_f64,
    l2sq_f32_f64: crate::scalar::l2sq_f32_f64,
    cosine_f32_f64: crate::scalar::cosine_f32_f64,
    dot_f32_x4: crate::scalar::dot_f32_x4,
    l2sq_f32_x4: crate::scalar::l2sq_f32_x4,
    cosine_f32_x4: crate::scalar::cosine_f32_x4,
    dot_f16_x4: crate::scalar::dot_f16_x4,
    l2sq_f16_x4: crate::scalar::l2sq_f16_x4,
    cosine_f16_x4: crate::scalar::cosine_f16_x4,
    dot_bf16_x4: crate::scalar::dot_bf16_x4,
    l2sq_bf16_x4: crate::scalar::l2sq_bf16_x4,
    cosine_bf16_x4: crate::scalar::cosine_bf16_x4,
    dot_i8_x4: crate::scalar::dot_i8_x4,
    l2sq_i8_x4: crate::scalar::l2sq_i8_x4,
    cosine_i8_x4: crate::scalar::cosine_i8_x4,
    hamming_bits_x4: crate::scalar::hamming_bits_x4,
    dot_f32_x4_stream: crate::scalar::dot_f32_x4,
    l2sq_f32_x4_stream: crate::scalar::l2sq_f32_x4,
    cosine_f32_x4_stream: crate::scalar::cosine_f32_x4,
    dot_f32_f64_x4: crate::scalar::dot_f32_f64_x4,
    l2sq_f32_f64_x4: crate::scalar::l2sq_f32_f64_x4,
    cosine_f32_f64_x4: crate::scalar::cosine_f32_f64_x4,
};

/// Fills `out[i * n + j]` with the result for row `i` of `a` and row `j` of
/// `b`, after checking the shapes; `name` is the public method's name.
///
/// Rows of `b` are taken in blocks of about `BLOCK_BYTES` that stay in cache
/// while every row of `a` runs against them, four rows per call; the last
/// rows of a block that do not fill a group of four use `pair`. The first row
/// of `a` reads each block from memory and uses `stream`, the others find it
/// in cache and use `cached`: on the M1, four concurrent row streams from
/// DRAM were slower than two, while from cache four were faster. All three
/// kernels give the same bits.
#[inline]
fn all_pairs<T, R: Copy>(
    name: &str,
    (a, b, dim, out): (&[T], &[T], usize, &mut [R]),
    (stream, cached): (X4Fn<T, R>, X4Fn<T, R>),
    pair: unsafe fn(*const T, *const T, usize) -> R,
) {
    assert!(dim > 0, "neondist::{name}: dim must be positive");
    assert!(
        a.len() % dim == 0 && b.len() % dim == 0,
        "neondist::{name}: input lengths must be multiples of dim"
    );
    let (m, n) = (a.len() / dim, b.len() / dim);
    assert!(
        m.checked_mul(n) == Some(out.len()),
        "neondist::{name}: out must hold one result per pair of rows"
    );
    let block = (BLOCK_BYTES / (dim * size_of::<T>())).max(4) & !3;
    let (a, b) = (a.as_ptr(), b.as_ptr());
    for j0 in (0..n).step_by(block) {
        let j1 = n.min(j0 + block);
        for (i, row) in out.chunks_exact_mut(n).enumerate() {
            // SAFETY: row `i < m` of `a` and rows `j < n` of `b` lie inside the
            // slices (checked above), and this table was only reachable after
            // its CPU features were detected.
            unsafe {
                let q = a.add(i * dim);
                let x4 = if i == 0 { stream } else { cached };
                let mut j = j0;
                while j + 4 <= j1 {
                    row[j..j + 4].copy_from_slice(&x4(q, b.add(j * dim), dim, dim));
                    j += 4;
                }
                for (j, o) in row.iter_mut().enumerate().take(j1).skip(j) {
                    *o = pair(q, b.add(j * dim), dim);
                }
            }
        }
    }
}

macro_rules! matrix_methods {
    ($( $(#[$doc:meta])* $name:ident: $pair:ident, $stream:ident, $x4:ident ($T:ty) -> $R:ty; )*) => {$(
        $(#[$doc])*
        ///
        /// `a` holds `m` rows and `b` holds `n` rows of `dim` elements each,
        /// stored row after row. `out[i * n + j]` receives the result for row
        /// `i` of `a` and row `j` of `b`, bit-identical to the pairwise
        #[doc = concat!("[`Kernels::", stringify!($pair), "`] on that pair")]
        /// (a NaN result is NaN in both, though Rust does not fix its payload).
        ///
        /// # Panics
        ///
        /// If `dim` is zero, if `a.len()` or `b.len()` is not a multiple of
        /// `dim`, or if `out.len()` is not `m * n`.
        #[inline]
        pub fn $name(&self, a: &[$T], b: &[$T], dim: usize, out: &mut [$R]) {
            all_pairs(
                stringify!($name),
                (a, b, dim, out),
                (self.$stream, self.$x4),
                self.$pair,
            );
        }
    )*};
}

macro_rules! methods {
    ($( $(#[$doc:meta])* $name:ident($T:ty) -> $R:ty; )*) => {$(
        $(#[$doc])*
        ///
        /// # Panics
        ///
        /// If `a` and `b` have different lengths.
        #[inline]
        pub fn $name(&self, a: &[$T], b: &[$T]) -> $R {
            assert_eq!(
                a.len(),
                b.len(),
                concat!("neondist::", stringify!($name), ": slices differ in length")
            );
            // SAFETY: both pointers are valid for `a.len()` reads, and this
            // table was only reachable after its CPU features were detected.
            unsafe { (self.$name)(a.as_ptr(), b.as_ptr(), a.len()) }
        }
    )*};
}

impl Kernels {
    methods! {
        /// Inner product of two `f32` vectors.
        dot_f32(f32) -> f32;
        /// Squared Euclidean distance between two `f32` vectors.
        l2sq_f32(f32) -> f32;
        /// Cosine distance `1 - cos(a, b)` between two `f32` vectors.
        cosine_f32(f32) -> f32;
        /// Inner product of two `f16` vectors, accumulated in `f32`.
        dot_f16(f16) -> f32;
        /// Squared Euclidean distance between two `f16` vectors.
        l2sq_f16(f16) -> f32;
        /// Cosine distance between two `f16` vectors.
        cosine_f16(f16) -> f32;
        /// Inner product of two `bf16` vectors, accumulated in `f32`.
        dot_bf16(bf16) -> f32;
        /// Squared Euclidean distance between two `bf16` vectors.
        l2sq_bf16(bf16) -> f32;
        /// Cosine distance between two `bf16` vectors.
        cosine_bf16(bf16) -> f32;
        /// Exact inner product of two `i8` vectors.
        dot_i8(i8) -> i64;
        /// Exact squared Euclidean distance between two `i8` vectors.
        l2sq_i8(i8) -> u64;
        /// Cosine distance between two `i8` vectors.
        cosine_i8(i8) -> f32;
        /// Number of differing bits between two bit-packed vectors.
        hamming_bits(u8) -> u64;
        /// Inner product of two `f32` vectors, accumulated in `f64`.
        ///
        /// Each product is exact in `f64`, so the error is that of an `f64`
        /// sum: at most about `n * 2^-53 * Σ|a·b|` for `n` elements.
        dot_f32_f64(f32) -> f64;
        /// Squared Euclidean distance between two `f32` vectors, with the
        /// differences taken and the squares accumulated in `f64`.
        l2sq_f32_f64(f32) -> f64;
        /// Cosine distance between two `f32` vectors, with the three sums
        /// accumulated in `f64`; `0` when both are zero, `1` when exactly one
        /// is, NaN if an input has NaN.
        cosine_f32_f64(f32) -> f64;
    }

    matrix_methods! {
        /// Inner products between every row of `a` and every row of `b`.
        dot_f32_matrix: dot_f32, dot_f32_x4_stream, dot_f32_x4(f32) -> f32;
        /// Squared Euclidean distances between every row of `a` and every row of `b`.
        l2sq_f32_matrix: l2sq_f32, l2sq_f32_x4_stream, l2sq_f32_x4(f32) -> f32;
        /// Cosine distances between every row of `a` and every row of `b`.
        cosine_f32_matrix: cosine_f32, cosine_f32_x4_stream, cosine_f32_x4(f32) -> f32;
        /// Inner products between every row of `a` and every row of `b`.
        dot_f16_matrix: dot_f16, dot_f16_x4, dot_f16_x4(f16) -> f32;
        /// Squared Euclidean distances between every row of `a` and every row of `b`.
        l2sq_f16_matrix: l2sq_f16, l2sq_f16_x4, l2sq_f16_x4(f16) -> f32;
        /// Cosine distances between every row of `a` and every row of `b`.
        cosine_f16_matrix: cosine_f16, cosine_f16_x4, cosine_f16_x4(f16) -> f32;
        /// Inner products between every row of `a` and every row of `b`.
        dot_bf16_matrix: dot_bf16, dot_bf16_x4, dot_bf16_x4(bf16) -> f32;
        /// Squared Euclidean distances between every row of `a` and every row of `b`.
        l2sq_bf16_matrix: l2sq_bf16, l2sq_bf16_x4, l2sq_bf16_x4(bf16) -> f32;
        /// Cosine distances between every row of `a` and every row of `b`.
        cosine_bf16_matrix: cosine_bf16, cosine_bf16_x4, cosine_bf16_x4(bf16) -> f32;
        /// Exact inner products between every row of `a` and every row of `b`.
        dot_i8_matrix: dot_i8, dot_i8_x4, dot_i8_x4(i8) -> i64;
        /// Exact squared Euclidean distances between every row of `a` and every row of `b`.
        l2sq_i8_matrix: l2sq_i8, l2sq_i8_x4, l2sq_i8_x4(i8) -> u64;
        /// Cosine distances between every row of `a` and every row of `b`.
        cosine_i8_matrix: cosine_i8, cosine_i8_x4, cosine_i8_x4(i8) -> f32;
        /// Hamming distances between every row of `a` and every row of `b`
        /// (bit-packed, `dim` in bytes).
        hamming_bits_matrix: hamming_bits, hamming_bits_x4, hamming_bits_x4(u8) -> u64;
        /// Inner products between every row of `a` and every row of `b`,
        /// accumulated in `f64` as in [`Kernels::dot_f32_f64`].
        dot_f32_f64_matrix: dot_f32_f64, dot_f32_f64_x4, dot_f32_f64_x4(f32) -> f64;
        /// Squared Euclidean distances between every row of `a` and every
        /// row of `b`, accumulated in `f64` as in [`Kernels::l2sq_f32_f64`].
        l2sq_f32_f64_matrix: l2sq_f32_f64, l2sq_f32_f64_x4, l2sq_f32_f64_x4(f32) -> f64;
        /// Cosine distances between every row of `a` and every row of `b`,
        /// accumulated in `f64` as in [`Kernels::cosine_f32_f64`].
        cosine_f32_f64_matrix: cosine_f32_f64, cosine_f32_f64_x4, cosine_f32_f64_x4(f32) -> f64;
    }

    /// The backend's name, e.g. `"neon-fhm"`.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The portable scalar kernels. Always available.
    pub fn scalar() -> &'static Kernels {
        &SCALAR
    }

    /// Every backend this CPU can run, from the most portable to the fastest.
    pub fn available() -> Vec<&'static Kernels> {
        #[allow(unused_mut)]
        let mut out = vec![&SCALAR];

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            out.push(&crate::aarch64::NEON);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                out.push(&crate::aarch64::NEON_DOTPROD);
                if std::arch::is_aarch64_feature_detected!("fhm") {
                    out.push(&crate::aarch64::NEON_FHM);
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            out.push(&crate::x86_64::AVX2);
        }

        out
    }

    /// The backend with the given name, if this CPU can run it.
    pub fn by_name(name: &str) -> Option<&'static Kernels> {
        Self::available()
            .into_iter()
            .find(|k| k.name.eq_ignore_ascii_case(name.trim()))
    }

    /// The fastest available backend, chosen on first use and cached.
    ///
    /// Setting the environment variable `NEONDIST_BACKEND` to a backend name
    /// (for example `scalar`) before the first call forces that backend; an
    /// unknown or unsupported name is ignored.
    pub fn best() -> &'static Kernels {
        static BEST: OnceLock<&'static Kernels> = OnceLock::new();
        BEST.get_or_init(|| {
            std::env::var("NEONDIST_BACKEND")
                .ok()
                .and_then(|want| Self::by_name(&want))
                .unwrap_or_else(|| {
                    *Self::available()
                        .last()
                        .expect("scalar is always available")
                })
        })
    }
}
